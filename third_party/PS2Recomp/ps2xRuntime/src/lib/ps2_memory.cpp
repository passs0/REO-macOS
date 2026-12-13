#include "parent_natural_runtime.h"
#include "pre_entry_control_journal.h"
#include "parent_context_lifecycle.h"
#include "ps2_parent_access_hooks.h"
#include "palette_dma_origin.h"
#include "resident_vif_live_hooks.h"
#include "resident_wait_integration.h"
#include "gs_backend_route.h"
#include "gs_priv_atomic.h"
#include <mutex>
#include "runtime/ps2_memory.h"
#include "ipu/ps2_ipu.h"
#include "ipu/ps2_ipu_native.h"
#include "ps2_log.h"
#include "Kernel/Syscalls/Interrupt.h"
#include <atomic>
#include <iostream>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <vector>
#include "native_movie_image.inl"
#include "async_vif1.h"
#include "ps2_runtime.h"
#include <condition_variable>
#include <deque>
#include <thread>
#include <unordered_map>
extern uint32_t ps2IoRegLockDepth() noexcept;
// Private profiling linkage. Disabled runs allocate no timing scope.
void* reoBeginVifWorkerTiming();
void reoEndVifWorkerTiming(void*);

namespace reo_async_vif {
namespace {
thread_local const PS2Memory* executing=nullptr;
struct Work {std::function<void()> call;size_t bytes;uint64_t serial;};
struct State {
    PS2Memory& memory;PS2Runtime* runtime;
    std::mutex mutex;std::condition_variable wake,done;
    std::deque<Work> queue;std::exception_ptr failure;
    bool stopping=false;size_t bytes=0;uint64_t submitted=0,finished=0,waits=0;
    uint64_t transfers=0,transferNs=0;
    std::thread worker; // Start only after every field observed by run() is initialized.
    State(PS2Memory& m,PS2Runtime* r):memory(m),runtime(r),worker([this]{run();}){}
    void run() {
        executing=&memory;
        for(;;) {
            Work item;
            {std::unique_lock<std::mutex> lock(mutex);wake.wait(lock,[&]{return stopping||!queue.empty();});
                if(stopping)break;item=std::move(queue.front());queue.pop_front();}
            const auto began=std::chrono::steady_clock::now();
            try{
                std::unique_ptr<void,void(*)(void*)> timing(item.bytes?reoBeginVifWorkerTiming():nullptr,reoEndVifWorkerTiming);
                item.call();
            }
            catch(...){std::lock_guard<std::mutex> lock(mutex);failure=std::current_exception();stopping=true;queue.clear();done.notify_all();break;}
            {std::lock_guard<std::mutex> lock(mutex);bytes-=item.bytes;finished=item.serial;
                if(item.bytes){++transfers;transferNs+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-began).count();}
                done.notify_all();}
        }
        executing=nullptr;done.notify_all();
    }
    bool append(std::function<void()> call,size_t size,bool onlyIfPending=false) {
        std::lock_guard<std::mutex> lock(mutex);
        if(failure)std::rethrow_exception(failure);
        if(stopping)return true; // Cancellation never publishes a successful completion.
        if(onlyIfPending&&finished==submitted)return false;
        if(queue.size()>=4096||size>16u*1024u*1024u||bytes>16u*1024u*1024u-size)
            throw std::runtime_error("VIF1 worker owned FIFO capacity exceeded");
        bytes+=size;queue.push_back({std::move(call),size,++submitted});wake.notify_one();return true;
    }
    void stop(){std::lock_guard<std::mutex> lock(mutex);stopping=true;queue.clear();wake.notify_all();done.notify_all();}
};
std::mutex statesMutex;
std::unordered_map<PS2Memory*,std::shared_ptr<State>> states;
std::shared_ptr<State> find(PS2Memory& memory) {
    if(!requested())return {};
    std::lock_guard<std::mutex> lock(statesMutex);auto it=states.find(&memory);return it==states.end()?nullptr:it->second;
}
}
bool requested() noexcept {static const bool value=[]{const char* s=std::getenv("REO_VIF1_ASYNC");return s&&s[0]=='1'&&!s[1];}();return value;}
bool onWorker(const PS2Memory& memory)noexcept{return executing==&memory;}
void attach(PS2Memory& memory,PS2Runtime* runtime) {
    if(!requested())return;
    const char* resident=std::getenv("REO_VIF1_GPU_RESIDENT");
    if(resident&&resident[0]=='1')throw std::runtime_error("Async VIF1 cannot share a GPU-resident VU bank");
    std::lock_guard<std::mutex> lock(statesMutex);
    if(!states.count(&memory)){states.emplace(&memory,std::make_shared<State>(memory,runtime));std::fprintf(stderr,"[VIF1-ASYNC] enabled: owned FIFO, actual completion publication\n");}
}
bool active(PS2Memory& memory){return bool(find(memory));}
bool enqueue(PS2Memory& memory,std::function<void()> call,size_t bytes) {
    if(onWorker(memory))return false;const auto state=find(memory);return state&&state->append(std::move(call),bytes);
}
// REO_VIF1_EARLY_PUBLISH=1 (experiment): publish the DMA completion as soon as the owned
// transfer copy is queued instead of after the worker processed it, so the game can build
// its next frame while VU1 still works on the current one (as PS2 DMA overlaps the EE).
bool earlyPublication() noexcept {
    static const bool value=[]{const char* v=std::getenv("REO_VIF1_EARLY_PUBLISH");return v&&v[0]=='1'&&!v[1];}();
    return value;
}
bool deferPublication(PS2Memory& memory,std::function<void()> call) {
    if(earlyPublication())return false;
    if(onWorker(memory))return false;const auto state=find(memory);return state&&state->append(std::move(call),0,true);
}
bool queueRegisterWrite(PS2Memory& memory,uint32_t address,uint32_t value) {
    if(address<0x10003c00u||address>=0x10003e00u||onWorker(memory))return false;
    const auto state=find(memory);if(!state)return false;
    return state->append([&memory,address,value]{memory.writeIORegister(address,value);},0,true);
}
void drain(PS2Memory& memory) {
    if(onWorker(memory))return;const auto state=find(memory);if(!state)return;
    std::unique_lock<std::mutex> lock(state->mutex);const uint64_t cut=state->submitted;
    if(state->failure)std::rethrow_exception(state->failure);
    if(state->finished>=cut||state->stopping)return;
    if(ps2IoRegLockDepth()!=0)throw std::logic_error("Async VIF1 wait attempted under IO ownership");
    ++state->waits;
    // Reacquisition must occur AFTER dropping the FIFO mutex, so an IRQ guest
    // entering a barrier cannot block the releasing guest's admission.
    lock.unlock();
    {PS2Runtime::GuestExecutionReleaseScope release(state->runtime);
        lock.lock();state->done.wait(lock,[&]{return state->finished>=cut||state->stopping||state->failure;});lock.unlock();}
    std::lock_guard<std::mutex> result(state->mutex);if(state->failure)std::rethrow_exception(state->failure);
}
void beforeAccess(PS2Memory& memory,uint32_t address,bool write) {
    if(!requested()||onWorker(memory)||ps2IsScratchpadAddress(address))return;
    const uint32_t a=address&0x1fffffffu;
    const bool bank=a>=PS2_VU1_CODE_BASE&&a<PS2_VU1_DATA_BASE+PS2_VU1_DATA_SIZE;
    const bool d1write=write&&a>=0x10009000u&&a<0x10009090u;
    const bool path3=write&&((a>=0x1000a000u&&a<0x1000a090u)||(a>=0x10006000u&&a<0x10007000u));
    // CSR/IMR/SIGLBL status and acknowledgments must remain usable while GS
    // SIGNAL backpressure is holding the producer; draining them can deadlock.
    const bool display=a>=0x12000000u&&a<0x12001000u;
    if(bank||d1write||path3||display)drain(memory);
}
void beforeRegisterRead(PS2Memory& memory,uint32_t a) {
    if(!requested()||onWorker(memory))return;
    if((a>=0x10003c00u&&a<0x10003e00u)||(a>=0x10003000u&&a<0x10003100u))drain(memory);
}
void check(PS2Memory& memory){const auto s=find(memory);if(s){std::lock_guard<std::mutex> lock(s->mutex);if(s->failure)std::rethrow_exception(s->failure);}}
void requestStop(PS2Memory& memory){if(const auto s=find(memory))s->stop();}
void shutdown(PS2Memory& memory) {
    std::shared_ptr<State> s;{std::lock_guard<std::mutex> lock(statesMutex);const auto it=states.find(&memory);if(it==states.end())return;s=it->second;states.erase(it);}
    s->stop();if(s->worker.joinable())s->worker.join();
    std::fprintf(stderr,"[VIF1-ASYNC] stopped submitted=%llu completed=%llu transfers=%llu processing_ms=%.3f waits=%llu failed=%u\n",(unsigned long long)s->submitted,(unsigned long long)s->finished,(unsigned long long)s->transfers,s->transferNs/1e6,(unsigned long long)s->waits,unsigned(bool(s->failure)));
}
}

namespace
{
    inline void inRange(uint32_t offset, size_t bytes, size_t regionSize, const char *op, uint32_t address)
    {
        if (static_cast<uint64_t>(offset) + static_cast<uint64_t>(bytes) > static_cast<uint64_t>(regionSize))
        {
            throw std::runtime_error(std::string(op) + " out-of-bounds at address: 0x" + std::to_string(address));
        }
    }

    template <typename T>
    inline T loadScalar(const uint8_t *base, uint32_t offset, size_t regionSize, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        T value{};
        std::memcpy(&value, base + offset, sizeof(T));
        return value;
    }

    template <typename T>
    inline void storeScalar(uint8_t *base, uint32_t offset, size_t regionSize, T value, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        std::memcpy(base + offset, &value, sizeof(T));
    }

    inline bool isGsPrivReg(uint32_t addr)
    {
        return addr >= PS2_GS_PRIV_REG_BASE && addr < PS2_GS_PRIV_REG_BASE + PS2_GS_PRIV_REG_SIZE;
    }

    inline uint64_t *gsRegPtr(GSRegisters &gs, uint32_t addr)
    {
        // Support both 64-bit base offsets and +4 dword aliases.
        uint32_t off = (addr - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        switch (off)
        {
        case 0x0000:
            return &gs.pmode;
        case 0x0010:
            return &gs.smode1;
        case 0x0020:
            return &gs.smode2;
        case 0x0030:
            return &gs.srfsh;
        case 0x0040:
            return &gs.synch1;
        case 0x0050:
            return &gs.synch2;
        case 0x0060:
            return &gs.syncv;
        case 0x0070:
            return &gs.dispfb1;
        case 0x0080:
            return &gs.display1;
        case 0x0090:
            return &gs.dispfb2;
        case 0x00A0:
            return &gs.display2;
        case 0x00B0:
            return &gs.extbuf;
        case 0x00C0:
            return &gs.extdata;
        case 0x00D0:
            return &gs.extwrite;
        case 0x00E0:
            return &gs.bgcolor;
        case 0x1000:
            return &gs.csr;
        case 0x1010:
            return &gs.imr;
        case 0x1040:
            return &gs.busdir;
        case 0x1080:
            return &gs.siglblid;
        default:
            return nullptr;
        }
    }

}

// Helpers for GS VRAM addressing (PSMCT32 path).
static inline uint32_t gs_vram_offset(uint32_t basePage, uint32_t x, uint32_t y, uint32_t fbw)
{
    // basePage is in 2048-byte units; fbw is in blocks of 64 pixels.
    uint32_t strideBytes = fbw * 64 * 4;
    return basePage * 2048 + y * strideBytes + x * 4;
}

PS2Memory::PS2Memory()
    : m_rdram(nullptr), m_scratchpad(nullptr), iop_ram(nullptr), m_seenGifCopy(false), m_gsVRAM(nullptr)
{
    ps2SetScratchpadHostPtr(nullptr);
}

PS2Memory::~PS2Memory()
{
    reo_async_vif::shutdown(*this);
    if (m_rdram)
    {
        delete[] m_rdram;
        m_rdram = nullptr;
    }

    if (m_scratchpad)
    {
        ps2SetScratchpadHostPtr(nullptr);
        delete[] m_scratchpad;
        m_scratchpad = nullptr;
    }

    if (m_gsVRAM)
    {
        delete[] m_gsVRAM;
        m_gsVRAM = nullptr;
    }

    if (m_vu1Code)
    {
        delete[] m_vu1Code;
        m_vu1Code = nullptr;
    }
    if (m_vu1Data)
    {
        delete[] m_vu1Data;
        m_vu1Data = nullptr;
    }

    if (iop_ram)
    {
        delete[] iop_ram;
        iop_ram = nullptr;
    }
}

// m_ioRegisters (std::unordered_map) is read and written from the guest threads, the
// interrupt/vsync worker and DMA processing. Unsynchronized inserts/rehashes corrupted the
// host heap (intermittent AV in an unrelated map). Recursive: these paths nest.
static std::recursive_mutex g_ioRegMutex;
namespace
{
    thread_local uint32_t t_ioRegLockDepth = 0;
    // Includes every recursive acquisition, not merely the innermost DMA
    // callback. A guest backedge must never release its CPU while any of these
    // scopes is live: an interrupt can immediately read these same registers.
    class IoRegLockScope
    {
        std::lock_guard<std::recursive_mutex> lock;
    public:
        IoRegLockScope() : lock(g_ioRegMutex) { ++t_ioRegLockDepth; }
        ~IoRegLockScope() { --t_ioRegLockDepth; }
        IoRegLockScope(const IoRegLockScope&) = delete;
        IoRegLockScope& operator=(const IoRegLockScope&) = delete;
    };
}
uint32_t ps2IoRegLockDepth() noexcept { return t_ioRegLockDepth; }
namespace reo_native_movie {
void publishWithActualIoLock(const std::function<void()>& publication){IoRegLockScope lock;publication();}
}

namespace ps2_ipu_native {
static void requireActualEe(PS2Runtime& runtime){
    if(reo_parent_natural::currentRuntime()!=&runtime||!reo_parent_natural::currentContext()||
       !ps2ActualGuestExecutionDepth(&runtime)||ps2IoRegLockDepth())
        throw std::invalid_argument("Native compressed IPU control lacks actual EE ownership outside IO lock");
}
void attach(PS2Runtime& runtime,const Binding& binding){
    requireActualEe(runtime);if(binding.runtime!=&runtime)throw std::invalid_argument("Native compressed IPU foreign Runtime binding");
    IoRegLockScope lock;
    if(!detail::hostMatches(runtime.memory().getRDRAM()))throw std::invalid_argument("Native compressed IPU is not this Runtime's real input");
    detail::attachLocked(binding);
}
void detach(PS2Runtime& runtime,void* owner,uint64_t generation){IoRegLockScope lock;detail::detachLocked(runtime,owner,generation);}
bool cursor(PS2Runtime& runtime,void* owner,uint64_t generation,Cursor& result){requireActualEe(runtime);IoRegLockScope lock;return detail::cursorLocked(runtime,owner,generation,result);}
void thresholds(PS2Runtime& runtime,void* owner,uint64_t generation,uint32_t& th0,uint32_t& th1){requireActualEe(runtime);IoRegLockScope lock;detail::thresholdsLocked(runtime,owner,generation,th0,th1);}
bool advanceTo(PS2Runtime& runtime,void* owner,uint64_t generation,uint64_t bit){requireActualEe(runtime);IoRegLockScope lock;return detail::advanceToLocked(runtime,owner,generation,bit);}
void rethrowOwnedAccessFailure(PS2Runtime& runtime,uint32_t address){
    address&=0x1fffffffu;
    if(!ps2_ipu::isIpuRegister(address)&&!(address>=0x1000b000u&&address<=0x1000b480u))return;
    bool owned;{IoRegLockScope lock;owned=detail::ownsRuntime(runtime);}
    if(owned){runtime.requestStop();throw;}
}
}

bool PS2Memory::initialize(size_t ramSize)
{
    if (ramSize != PS2_RAM_SIZE && ramSize != 2u * PS2_RAM_SIZE) return false;
    reo_async_vif::shutdown(*this);
    // Reset the actual resident owner while the old RAM/SPR allocation still
    // exists. Refused ownership transfer must leave its sources allocated.
    reo_resident_live::beforeColdReset(*this);
    auto cleanup = [this]()
    {
        delete[] m_rdram;
        delete[] m_scratchpad;
        delete[] iop_ram;
        delete[] m_gsVRAM;
        delete[] m_vu1Code;
        delete[] m_vu1Data;
        m_rdram = nullptr;
        m_scratchpad = nullptr;
        ps2SetScratchpadHostPtr(nullptr);
        iop_ram = nullptr;
        m_gsVRAM = nullptr;
        m_vu1Code = nullptr;
        m_vu1Data = nullptr;
    };

    cleanup();
    ps2RamBackingBytes = static_cast<uint32_t>(ramSize);
    m_seenGifCopy = false;
    m_dmaStartCount.store(0, std::memory_order_relaxed);
    m_gifCopyCount.store(0, std::memory_order_relaxed);
    m_gsWriteCount.store(0, std::memory_order_relaxed);
    m_vifWriteCount.store(0, std::memory_order_relaxed);
    m_codeRegions.clear();
    m_path3Masked = false;
    m_path3MaskedFifo.clear();
    m_vif1PendingPath2ImageQwc = 0u;
    m_vif1PendingPath2DirectHl = false;

    try
    {
        // Allocate main RAM
        m_rdram = new uint8_t[ramSize];
        std::memset(m_rdram, 0, ramSize);

        // Allocate scratchpad
        m_scratchpad = new uint8_t[PS2_SCRATCHPAD_SIZE];
        std::memset(m_scratchpad, 0, PS2_SCRATCHPAD_SIZE);
        ps2SetScratchpadHostPtr(m_scratchpad);

        {
            ps2_ipu::Host ipuHost;
            ipuHost.readIo = [this](uint32_t a) -> uint32_t
            {
                auto it = m_ioRegisters.find(a);
                return it != m_ioRegisters.end() ? it->second : 0u;
            };
            ipuHost.writeIo = [this](uint32_t a, uint32_t v) { m_ioRegisters[a] = v; };
            ipuHost.mem = [this](uint32_t addr, uint32_t size) -> uint8_t *
            {
                if (addr & 0x80000000u) // DMA address in scratchpad
                {
                    const uint32_t off = addr & (PS2_SCRATCHPAD_SIZE - 1u);
                    return (off + size <= PS2_SCRATCHPAD_SIZE) ? m_scratchpad + off : nullptr;
                }
                const uint32_t off = addr & 0x1FFFFFFFu;
                return (off + size <= ps2RamBackingBytes) ? m_rdram + off : nullptr;
            };
            ipuHost.dmaComplete = [this](uint32_t channel)
            {
                constexpr uint32_t D_STAT = 0x1000E010u;
                uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
                dstat |= (1u << channel);
                if (((dstat & 0x3FFu) & ((dstat >> 16) & 0x3FFu)) != 0u)
                    dstat |= (1u << 31);
                m_ioRegisters[D_STAT] = dstat;
                ps2_syscalls::raiseDmacCompletion(channel);
            };
            ps2_ipu::setHost(ipuHost);
        }

        // Initialize EE TLB entries (R5900 has 48 entries).
        m_tlbEntries.assign(48, TLBEntry{0, 0, 0, false});

        // Allocate IOP RAM
        iop_ram = new uint8_t[2 * 1024 * 1024]; // 2MB

        // Initialize IOP RAM with zeros
        std::memset(iop_ram, 0, 2 * 1024 * 1024);

        // Initialize I/O registers
        m_ioRegisters.clear();

        // Initialize GS registers
        memset(&gs_regs, 0, sizeof(gs_regs));
        gs_regs.dispfb1 = (0ULL << 0) | (10ULL << 9) | (0ULL << 15) | (0ULL << 32) | (0ULL << 43);
        gs_regs.display1 = (0ULL << 0) | (0ULL << 12) | (0ULL << 23) | (0ULL << 27) | (639ULL << 32) | (447ULL << 44);
        gs_regs.dispfb2 = gs_regs.dispfb1;
        gs_regs.display2 = gs_regs.display1;

        // Allocate GS VRAM (4MB)
        m_gsVRAM = new uint8_t[PS2_GS_VRAM_SIZE];
        std::memset(m_gsVRAM, 0, PS2_GS_VRAM_SIZE);

        m_vu1Code = new uint8_t[PS2_VU1_CODE_SIZE];
        m_vu1Data = new uint8_t[PS2_VU1_DATA_SIZE];
        std::memset(m_vu1Code, 0, PS2_VU1_CODE_SIZE);
        std::memset(m_vu1Data, 0, PS2_VU1_DATA_SIZE);

        // Initialize VIF registers
        memset(&vif0_regs, 0, sizeof(vif0_regs));
        memset(&vif1_regs, 0, sizeof(vif1_regs));

        // Initialize DMA registers
        memset(dma_regs, 0, sizeof(dma_regs));

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error initializing PS2 memory: " << e.what() << std::endl;
        cleanup();
        return false;
    }
}

bool PS2Memory::isScratchpad(uint32_t address) const
{
    return ps2IsScratchpadAddress(address);
}

uint32_t PS2Memory::translateAddress(uint32_t virtualAddress)
{
    if (isScratchpad(virtualAddress))
    {
        return ps2ScratchpadOffset(virtualAddress);
    }

    // EE uncached aliases of main RAM (per PS2 memory map):
    //   0x20000000-0x3FFFFFFF -> 32MB mirror of RDRAM
    // This includes the accelerated window rooted at 0x30100000.
    if (virtualAddress >= 0x20000000u && virtualAddress < 0x40000000u)
    {
        return virtualAddress & ps2RamBackingMask();
    }

    // KSEG0/KSEG1 direct-mapped window.
    if (virtualAddress >= 0x80000000 && virtualAddress < 0xC0000000)
    {
        return virtualAddress & 0x1FFFFFFF;
    }

    // In this runtime, low segments are treated as physical-style addresses already.
    if (virtualAddress < 0x80000000)
    {
        return virtualAddress;
    }

    // KSEG2/KSEG3 are TLB mapped.
    if (virtualAddress >= 0xC0000000)
    {
        for (const auto &entry : m_tlbEntries)
        {
            if (entry.valid)
            {
                // PageMask uses bits [24:13]. Build an address-level mask (plus 4KB base page bits).
                const uint32_t mask = entry.mask & 0x01FFE000u;
                const uint32_t compareMask = ~(mask | 0xFFFu);
                if ((virtualAddress & compareMask) == (entry.vpn & compareMask))
                {
                    // TLB hit
                    const uint32_t pageOffsetMask = mask | 0xFFFu;
                    const uint32_t physBase = entry.pfn << 12;
                    return physBase | (virtualAddress & pageOffsetMask);
                }
            }
        }
        throw std::runtime_error("TLB miss for address: 0x" + std::to_string(virtualAddress));
    }

    return virtualAddress;
}

bool PS2Memory::tlbRead(uint32_t index, uint32_t &vpn, uint32_t &pfn, uint32_t &mask, bool &valid) const
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    const TLBEntry &entry = m_tlbEntries[index];
    vpn = entry.vpn;
    pfn = entry.pfn;
    mask = entry.mask;
    valid = entry.valid;
    return true;
}

bool PS2Memory::tlbWrite(uint32_t index, uint32_t vpn, uint32_t pfn, uint32_t mask, bool valid)
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    TLBEntry &entry = m_tlbEntries[index];
    entry.vpn = vpn & 0xFFFFF000u;
    entry.pfn = pfn & 0x000FFFFFu;
    entry.mask = mask & 0x01FFE000u;
    entry.valid = valid;
    return true;
}

int32_t PS2Memory::tlbProbe(uint32_t vpn) const
{
    const uint32_t normalizedVpn = vpn & 0xFFFFF000u;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_tlbEntries.size()); ++i)
    {
        const TLBEntry &entry = m_tlbEntries[i];
        if (!entry.valid)
        {
            continue;
        }

        const uint32_t mask = entry.mask & 0x01FFE000u;
        const uint32_t compareMask = ~(mask | 0xFFFu);
        if ((normalizedVpn & compareMask) == (entry.vpn & compareMask))
        {
            return static_cast<int32_t>(i);
        }
    }

    return -1;
}

uint8_t PS2Memory::read8(uint32_t address)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,false);
    uint8_t residentValue{};
    if(reo_resident_live::readMapped(*this,address,&residentValue,sizeof(residentValue)))return residentValue;
    if (isGsPrivReg(address)) {
        auto* reg = gsRegPtr(gs_regs, address);
        return reg ? uint8_t(gsPrivLoad(*reg) >> ((address&7u)*8)) : 0;
    }
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return m_scratchpad[physAddr];
    }
    if (physAddr < ps2RamBackingBytes)
    {
        return m_rdram[physAddr];
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 3) * 8;
        return static_cast<uint8_t>((value >> shift) & 0xFF);
    }

    return 0;
}

uint16_t PS2Memory::read16(uint32_t address)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,false);
    uint16_t residentValue{};
    if(reo_resident_live::readMapped(*this,address,&residentValue,sizeof(residentValue)))return residentValue;
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address)) {
        auto* reg = gsRegPtr(gs_regs, address);
        return reg ? uint16_t(gsPrivLoad(*reg) >> ((address&7u)*8)) : 0;
    }
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read16 scratchpad", address);
    }
    if (physAddr < ps2RamBackingBytes)
    {
        return loadScalar<uint16_t>(m_rdram, physAddr, ps2RamBackingBytes, "read16 rdram", address);
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 2) * 8;
        return static_cast<uint16_t>((value >> shift) & 0xFFFF);
    }

    return 0;
}

uint32_t PS2Memory::read32(uint32_t address)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,false);
    uint32_t residentValue{};
    if(reo_resident_live::readMapped(*this,address,&residentValue,sizeof(residentValue)))return residentValue;
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        uint64_t *reg = gsRegPtr(gs_regs, address);
        if (!reg)
            return 0;
        uint32_t off = address & 7;
        uint64_t val = gsPrivLoad(*reg);
        return (uint32_t)(val >> (off * 8));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read32 scratchpad", address);
    }
    if (physAddr < ps2RamBackingBytes)
    {
        return loadScalar<uint32_t>(m_rdram, physAddr, ps2RamBackingBytes, "read32 rdram", address);
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        return readIORegister(physAddr);
    }

    return 0;
}

uint64_t PS2Memory::read64(uint32_t address)
{
    if(!isScratchpad(address))reo_async_vif::beforeRegisterRead(*this,address&0x1fffffffu);
    reo_resident_live::beforeResidentMemoryAccess(*this,address,false);
    uint64_t residentValue{};
    if(reo_resident_live::readMapped(*this,address,&residentValue,sizeof(residentValue)))return residentValue;
    IoRegLockScope ioLock;
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        uint64_t *reg = gsRegPtr(gs_regs, address);
        return reg ? gsPrivLoad(*reg) : 0;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read64 scratchpad", address);
    }
    if (physAddr < ps2RamBackingBytes)
    {
        return loadScalar<uint64_t>(m_rdram, physAddr, ps2RamBackingBytes, "read64 rdram", address);
    }

    // 64-bit IO read: compose from the two adjacent 32-bit IO register slots
    // to avoid any side-effects from read32 handlers.
    if (address >= PS2_IO_BASE && address < (PS2_IO_BASE + PS2_IO_SIZE))
    {
        if (ps2_ipu::isIpuRegister(address))
        {
            const uint32_t ipuLo = ps2_ipu::read32(address);
            const uint32_t ipuHi = ps2_ipu::read32(address + 4u);
            return static_cast<uint64_t>(ipuLo) | (static_cast<uint64_t>(ipuHi) << 32);
        }
        uint32_t lo = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t hi = m_ioRegisters.count(address + 4) ? m_ioRegisters[address + 4] : 0u;
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
    return (uint64_t)read32(address) | ((uint64_t)read32(address + 4) << 32);
}

__m128i PS2Memory::read128(uint32_t address)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,false);
    __m128i residentValue{};
    if(reo_resident_live::readMapped(*this,address,&residentValue,sizeof(residentValue)))return residentValue;
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit read at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "read128 scratchpad", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]));
    }
    if (physAddr < ps2RamBackingBytes)
    {
        inRange(physAddr, sizeof(__m128i), ps2RamBackingBytes, "read128 rdram", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]));
    }

    // 128-bit reads are primarily for quad-word loads in the EE, which are only valid for RAM areas
    // Return zeroes for unsupported areas
    return _mm_setzero_si128();
}

void PS2Memory::write8(uint32_t address, uint8_t value)
{
    if(!isScratchpad(address))reo_async_vif::beforeRegisterRead(*this,address&0x1fffffffu);
    bool deferredIo = false; uint32_t deferredAddress = 0, deferredValue = 0;
    [&]() {
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if(reo_resident_live::writeMapped(*this,address,&value,sizeof(value)))return;
    if (isGsPrivReg(address) && gs_backend_bridge::active() &&
        (((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1000u ||
         ((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1010u)) {
        const auto offset=address-PS2_GS_PRIV_REG_BASE;
        gs_backend_bridge::writeFrontendPrivileged(gs_regs,offset,1,value);
        return;
    }
    IoRegLockScope ioLock;
    if (isGsPrivReg(address)) {
        if (auto* reg = gsRegPtr(gs_regs, address)) {
            const auto offset = address-PS2_GS_PRIV_REG_BASE;
            const auto merged = gsPrivWriteLane(*reg,address&7u,1,value,(offset&~7u)==0x1000);
            if (m_hwBridge.onGsRegWrite) m_hwBridge.onGsRegWrite(offset,merged,m_hwBridge.user);
            gs_backend_bridge::notifyPrivileged(offset,1,value);
        }
        return;
    }
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        m_scratchpad[physAddr] = value;
    }
    else if (physAddr < ps2RamBackingBytes)
    {
        reo_parent_natural::beforeActualPreEntryRuntimeRamWrite(m_rdram,physAddr,&value,sizeof(value));
        m_rdram[physAddr] = value;
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        // IO registers - handle byte writes by modifying the appropriate byte in the word
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 3) * 8;
        uint32_t mask = ~(0xFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        // Write the merged word after the IO lock is released, exactly as a 32-bit store
        // does: writeIORegister may wait for the async VIF1 worker, never under the lock.
        deferredIo = true; deferredAddress = regAddr; deferredValue = newValue;
    }

    }();
    if (deferredIo) writeIORegister(deferredAddress, deferredValue);
    reo_resident_live::finishResidentMemoryWrite(*this);
}

void PS2Memory::write16(uint32_t address, uint16_t value)
{
    if(!isScratchpad(address))reo_async_vif::beforeRegisterRead(*this,address&0x1fffffffu);
    bool deferredIo = false; uint32_t deferredAddress = 0, deferredValue = 0;
    [&]() {
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if(reo_resident_live::writeMapped(*this,address,&value,sizeof(value)))return;
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit write at address: 0x" + std::to_string(address));
    }
    if (isGsPrivReg(address) && gs_backend_bridge::active() &&
        (((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1000u ||
         ((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1010u)) {
        const auto offset=address-PS2_GS_PRIV_REG_BASE;
        gs_backend_bridge::writeFrontendPrivileged(gs_regs,offset,2,value);
        return;
    }
    IoRegLockScope ioLock;


    if (isGsPrivReg(address)) {
        if (auto* reg = gsRegPtr(gs_regs, address)) {
            const auto offset = address-PS2_GS_PRIV_REG_BASE;
            const auto merged = gsPrivWriteLane(*reg,address&7u,2,value,(offset&~7u)==0x1000);
            if (m_hwBridge.onGsRegWrite) m_hwBridge.onGsRegWrite(offset,merged,m_hwBridge.user);
            gs_backend_bridge::notifyPrivileged(offset,2,value);
        }
        return;
    }
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write16 scratchpad", address);
    }
    else if (physAddr < ps2RamBackingBytes)
    {
        reo_parent_natural::beforeActualPreEntryRuntimeRamWrite(m_rdram,physAddr,&value,sizeof(value));
        storeScalar<uint16_t>(m_rdram, physAddr, ps2RamBackingBytes, value, "write16 rdram", address);
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 2) * 8;
        uint32_t mask = ~(0xFFFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        // Write the merged word after the IO lock is released, exactly as a 32-bit store
        // does: writeIORegister may wait for the async VIF1 worker, never under the lock.
        deferredIo = true; deferredAddress = regAddr; deferredValue = newValue;
    }

    }();
    if (deferredIo) writeIORegister(deferredAddress, deferredValue);
    reo_resident_live::finishResidentMemoryWrite(*this);
}

void PS2Memory::write32(uint32_t address, uint32_t value)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if(reo_resident_live::writeMapped(*this,address,&value,sizeof(value)))return;
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address) && gs_backend_bridge::active() &&
        (((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1000u ||
         ((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1010u)) {
        const auto offset=address-PS2_GS_PRIV_REG_BASE;
        gs_backend_bridge::writeFrontendPrivileged(gs_regs,offset,4,value);
        return;
    }
    if (isGsPrivReg(address))
    {
        uint64_t *reg = gsRegPtr(gs_regs, address);
        if (reg)
        {
            uint32_t off = address & 7;
            const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
            if (regOff == 0x1000u && off == 0u)
            {
                // CSR low dword: bits 0..1 are write-one-to-clear status bits.
                constexpr uint32_t kW1cMask = 0x3u;
                gsPrivUpdate(*reg, [value](uint64_t current) {
                    uint32_t oldLow = static_cast<uint32_t>(current);
                    uint32_t mergedLow = (oldLow & kW1cMask) | (value & ~kW1cMask);
                    current = (current & 0xFFFFFFFF00000000ull) | mergedLow;
                    return current & ~static_cast<uint64_t>(value & kW1cMask);
                });
            }
            else
            {
                uint64_t mask = 0xFFFFFFFFULL << (off * 8);
                uint64_t newVal = gsPrivUpdate(*reg, [=](uint64_t old) {
                    return (old & ~mask) | (uint64_t(value) << (off * 8));
                });

                // Notify hardware bridge of GS register write
                if (m_hwBridge.onGsRegWrite)
                {
                    uint32_t gsOffset = address - PS2_GS_PRIV_REG_BASE;
                    m_hwBridge.onGsRegWrite(gsOffset, newVal, m_hwBridge.user);
                }
            }
        }
        gs_backend_bridge::notifyPrivileged(address - PS2_GS_PRIV_REG_BASE, 4, value);
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write32 scratchpad", address);
    }
    else if (physAddr < ps2RamBackingBytes)
    {
        // Check if this might be code modification
        markModified(address, 4);

        reo_parent_natural::beforeActualPreEntryRuntimeRamWrite(m_rdram,physAddr,&value,sizeof(value));
        storeScalar<uint32_t>(m_rdram, physAddr, ps2RamBackingBytes, value, "write32 rdram", address);
    }
    else if (physAddr >= PS2_IO_BASE && physAddr < PS2_IO_BASE + PS2_IO_SIZE)
    {
        writeIORegister(physAddr, value);
    }
}

void PS2Memory::write64(uint32_t address, uint64_t value)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if(reo_resident_live::writeMapped(*this,address,&value,sizeof(value)))return;
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address) && gs_backend_bridge::active() &&
        (((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1000u ||
         ((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1010u)) {
        const auto offset=address-PS2_GS_PRIV_REG_BASE;
        gs_backend_bridge::writeFrontendPrivileged(gs_regs,offset,8,value);
        return;
    }
    if (isGsPrivReg(address))
    {
        uint64_t *reg = gsRegPtr(gs_regs, address);
        if (reg)
        {
            const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
            if (regOff == 0x1000u)
            {
                // CSR: bits 0..1 are write-one-to-clear status bits.
                constexpr uint64_t kW1cMask = 0x3ull;
                gsPrivUpdate(*reg, [value](uint64_t old) {
                    return ((old & kW1cMask) | (value & ~kW1cMask)) & ~(value & kW1cMask);
                });
            }
            else
            {
                gsPrivStore(*reg, value);
            }

            // Notify hardware bridge of GS register write
            if (m_hwBridge.onGsRegWrite)
            {
                uint32_t gsOffset = address - PS2_GS_PRIV_REG_BASE;
                m_hwBridge.onGsRegWrite(gsOffset, value, m_hwBridge.user);
            }
        }
        gs_backend_bridge::notifyPrivileged(address - PS2_GS_PRIV_REG_BASE, 8, value);
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write64 scratchpad", address);
    }
    else if (physAddr < ps2RamBackingBytes)
    {
        markModified(address, 8);
        reo_parent_natural::beforeActualPreEntryRuntimeRamWrite(m_rdram,physAddr,&value,sizeof(value));
        storeScalar<uint64_t>(m_rdram, physAddr, ps2RamBackingBytes, value, "write64 rdram", address);
    }
    else
    {
        write32(address, (uint32_t)value);
        write32(address + 4, (uint32_t)(value >> 32));
    }
}

void PS2Memory::write128(uint32_t address, __m128i value)
{
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if(reo_resident_live::writeMapped(*this,address,&value,sizeof(value)))return;
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit write at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "write128 scratchpad", address);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]), value);
    }
    else if (physAddr < ps2RamBackingBytes)
    {
        markModified(address, 16);
        inRange(physAddr, sizeof(__m128i), ps2RamBackingBytes, "write128 rdram", address);
        reo_parent_natural::beforeActualPreEntryRuntimeRamWrite(m_rdram,physAddr,&value,sizeof(value));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]), value);
    }
    else
    {
        // Non-RAM 128-bit stores are modeled as two 64-bit stores.
        uint64_t lo = _mm_extract_epi64(value, 0);
        uint64_t hi = _mm_extract_epi64(value, 1);

        write64(address, lo);
        write64(address + 8, hi);
    }
}

bool PS2Memory::writeIORegister(uint32_t address, uint32_t value)
{
    if(reo_async_vif::queueRegisterWrite(*this,address,value))return true;
    const bool accepted=[&]() -> bool {
    reo_resident_live::beforeResidentMemoryAccess(*this,address,true);
    if (isGsPrivReg(address) && gs_backend_bridge::active() &&
        (((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1000u ||
         ((address-PS2_GS_PRIV_REG_BASE)&~7u)==0x1010u)) {
        const auto offset=address-PS2_GS_PRIV_REG_BASE;
        gs_backend_bridge::writeFrontendPrivileged(gs_regs,offset,4,value);
        m_gsWriteCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    IoRegLockScope ioLock;    if (address == 0x1000F000u) // INTC_STAT: write-1-to-clear
    {
        m_intcStat.fetch_and(~value, std::memory_order_relaxed);
        return true;
    }


    if (isGsPrivReg(address))
    {
        m_ioRegisters[address] = value;
        if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            const uint32_t off = address & 7u;
            const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
            if (regOff == 0x1000u && off == 0u)
            {
                constexpr uint32_t kW1cMask = 0x3u;
                gsPrivUpdate(*reg, [value](uint64_t current) {
                    uint32_t oldLow = static_cast<uint32_t>(current);
                    uint32_t mergedLow = (oldLow & kW1cMask) | (value & ~kW1cMask);
                    current = (current & 0xFFFFFFFF00000000ull) | mergedLow;
                    return current & ~static_cast<uint64_t>(value & kW1cMask);
                });
            }
            else
            {
                const uint64_t mask = 0xFFFFFFFFull << (off * 8u);
                gsPrivUpdate(*reg, [=](uint64_t old) {
                    return (old & ~mask) | (static_cast<uint64_t>(value) << (off * 8u));
                });
            }
        }
        gs_backend_bridge::notifyPrivileged(address - PS2_GS_PRIV_REG_BASE, 4, value);
        m_gsWriteCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (ps2_ipu::isIpuRegister(address))
    {
        ps2_ipu::write32(address, value);
        return true;
    }

    if (address >= 0x10002000 && address <= 0x10002030)
    {
        if (address == 0x10002010)
        {
            m_ioRegisters[address] = value & ~(1u << 31);
            if (value & (1u << 30))
            {
                m_ioRegisters[0x10002000] = 0;
                m_ioRegisters[0x10002020] = 0;
                m_ioRegisters[0x10002030] = 0;
            }
        }
        else
        {
            m_ioRegisters[address] = value;
        }
        return true;
    }

    if (address == 0x1000E010u)
    {
        const uint32_t current = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t status = current & 0x3FFu;
        uint32_t mask = (current >> 16) & 0x3FFu;

        // D_STAT low bits are W1C status, high bits [16..25] toggle masks on write-one.
        status &= ~(value & 0x3FFu);
        mask ^= ((value >> 16) & 0x3FFu);

        uint32_t next = (current & ~((0x3FFu) | (0x3FFu << 16) | (1u << 31)));
        next |= status | (mask << 16);
        if ((status & mask) != 0u)
            next |= (1u << 31);
        m_ioRegisters[address] = next;
        return true;
    }

    m_ioRegisters[address] = value;

    if (address >= 0x10003C00u && address < 0x10003E00u)
    {
        m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);

        if(reo_resident_live::writeControlMmio(*this,address,value))return true;
        switch (address)
        {
        case 0x10003C10u:     // VIF1_FBRST
            if(value&1u)reo_resident_live::resetVifControls(*this);
            if (value & 0x1u) // RST
            {
                std::memset(&vif1_regs, 0, sizeof(vif1_regs));
                m_vif1PendingPath2ImageQwc = 0u;
                m_vif1PendingPath2DirectHl = false;
            }
            if (value & 0x8u) // STC
            {
                vif1_regs.stat &= ~((1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13));
            }
            break;
        case 0x10003C30u:
            vif1_regs.mark = value & 0xFFFFu;
            vif1_regs.stat &= ~(1u << 6); // clear MRK flag on CPU write
            break;
        case 0x10003C40u:
            vif1_regs.cycle = value & 0xFFFFu;
            reo_resident_live::control(*this,32,&vif1_regs.cycle,4);
            break;
        case 0x10003C50u:
            vif1_regs.mode = value & 0x3u;
            reo_resident_live::control(*this,36,&vif1_regs.mode,4);
            break;
        case 0x10003C60u:
            vif1_regs.num = value & 0xFFu;
            break;
        case 0x10003C70u:
            vif1_regs.mask = value;
            reo_resident_live::control(*this,40,&vif1_regs.mask,4);
            break;
        case 0x10003C80u:
            vif1_regs.code = value;
            break;
        case 0x10003C90u:
            vif1_regs.itops = value & 0x3FFu;
            break;
        case 0x10003CA0u:
            vif1_regs.base = value & 0x3FFu;
            break;
        case 0x10003CB0u:
            vif1_regs.ofst = value & 0x3FFu;
            break;
        case 0x10003CC0u:
            vif1_regs.tops = value & 0x3FFu;
            break;
        case 0x10003CD0u:
            vif1_regs.itop = value & 0x3FFu;
            break;
        case 0x10003CE0u:
            vif1_regs.top = value & 0x3FFu;
            break;
        default:
            break;
        }

        return true;
    }

    if (address >= 0x10003800u && address < 0x10003A00u)
    {
        m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (address >= 0x10008000 && address < 0x1000F000)
    {
        if ((address & 0xFF) == 0x00 && (value & 0x100))
        {
            const auto dctrlIt = m_ioRegisters.find(0x1000E000u);
            const bool dmacEnabled = (dctrlIt == m_ioRegisters.end()) || ((dctrlIt->second & 0x1u) != 0u);
            if (!dmacEnabled)
            {
                return true;
            }

            const uint32_t channelBase = address & 0xFFFFFF00;
            const uint32_t madr = m_ioRegisters[channelBase + 0x10];
            const uint32_t qwc = m_ioRegisters[channelBase + 0x20];
            const uint32_t tadr = m_ioRegisters[channelBase + 0x30];
            m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);

            // Notify hardware bridge of DMA start
            if (m_hwBridge.onDmaStart && m_rdram)
            {
                m_hwBridge.onDmaStart(channelBase, madr, qwc, tadr, m_rdram, m_hwBridge.user);
            }

            if ((channelBase == 0x1000D000u || channelBase == 0x1000D400u) && m_rdram && m_scratchpad)
            {
                // Scratchpad DMA: channel 8 fromSPR (SPR -> RAM), channel 9 toSPR (RAM -> SPR).
                // Normal and chain modes, completed at kick. CRI uses these channels
                // to save and restore its scratchpad working area.
                const bool fromSpr = channelBase == 0x1000D000u;
                const uint32_t chan = fromSpr ? 8u : 9u;
                uint32_t sadr = m_ioRegisters[channelBase + 0x80] & (PS2_SCRATCHPAD_SIZE - 16u);
                uint32_t curMadr = madr;
                uint32_t curTadr = tadr;
                uint32_t lastTagUpper = value & 0xFFFF0000u;
                auto ramPtr = [&](uint32_t a, uint32_t bytes) -> uint8_t *
                {
                    const uint32_t off = a & 0x1FFFFFF0u;
                    return (off + bytes <= ps2RamBackingBytes) ? m_rdram + off : nullptr;
                };
                auto copyQw = [&](uint32_t ramAddr, uint32_t count)
                {
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        uint8_t *ram = ramPtr(ramAddr + i * 16u, 16u);
                        uint8_t *spr = m_scratchpad + sadr;
                        if (ram)
                        {
                            const uint32_t actualRamOffset=uint32_t(ram-m_rdram);
                            if (fromSpr)
                            {
                                ps2ParentBeforeScratchpadRead(m_rdram,sadr,16u);
                                ps2ParentBeforeFastWrite(m_rdram,actualRamOffset,16u);
                                std::memcpy(ram, spr, 16);
                            }
                            else
                            {
                                ps2ParentBeforeFastRead(m_rdram,actualRamOffset,16u);
                                ps2ParentBeforeScratchpadWrite(m_rdram,sadr,16u);
                                std::memcpy(spr, ram, 16);
                            }
                        }
                        sadr = (sadr + 16u) & (PS2_SCRATCHPAD_SIZE - 16u);
                    }
                };
                const uint32_t mode = (value >> 2) & 3u;
                uint32_t totalQw = 0;
                if (qwc & 0xFFFFu)
                {
                    copyQw(curMadr, qwc & 0xFFFFu);
                    curMadr += (qwc & 0xFFFFu) * 16u;
                    totalQw += qwc & 0xFFFFu;
                }
                if (mode == 1u)
                {
                    for (int guard = 0; guard < 4096; ++guard)
                    {
                        uint64_t tag = 0;
                        if (fromSpr)
                        {
                            // Destination chain: tags come from the SPR stream.
                            std::memcpy(&tag, m_scratchpad + sadr, 8);
                            sadr = (sadr + 16u) & (PS2_SCRATCHPAD_SIZE - 16u);
                        }
                        else
                        {
                            const uint8_t *t = ramPtr(curTadr, 16u);
                            if (!t)
                                break;
                            std::memcpy(&tag, t, 8);
                        }
                        const uint32_t tq = static_cast<uint32_t>(tag & 0xFFFFu);
                        const uint32_t id = static_cast<uint32_t>((tag >> 28) & 7u);
                        const bool irq = ((tag >> 31) & 1u) != 0u;
                        const uint32_t addr = static_cast<uint32_t>(tag >> 32) & 0xFFFFFFF0u;
                        lastTagUpper = static_cast<uint32_t>(tag) & 0xFFFF0000u;
                        bool end = false;
                        if (fromSpr)
                        {
                            // dest chain ids: 0 cnts, 1 cnt, 7 end (data to ADDR)
                            copyQw(addr, tq);
                            curMadr = addr + tq * 16u;
                            end = (id == 7u);
                        }
                        else
                        {
                            uint32_t data = curTadr + 16u;
                            switch (id)
                            {
                            case 0: data = addr; end = true; break;              // refe
                            case 1: curTadr = data + tq * 16u; break;             // cnt
                            case 2: curTadr = addr; break;                        // next
                            case 3: case 4: data = addr; curTadr += 16u; break;   // ref, refs
                            default: end = true; break;                           // call/ret/end
                            }
                            copyQw(data, tq);
                            curMadr = data + tq * 16u;
                        }
                        totalQw += tq;
                        if (end || (irq && (value & 0x80u)))
                            break;
                    }
                }
                m_ioRegisters[channelBase + 0x10] = curMadr;
                m_ioRegisters[channelBase + 0x20] = 0u;
                m_ioRegisters[channelBase + 0x30] = curTadr;
                m_ioRegisters[channelBase + 0x80] = sadr;
                m_ioRegisters[channelBase] = (value & 0xFEFFu) | lastTagUpper;
                static const bool s_sprLog = std::getenv("REO_SPR_LOG") != nullptr;
                static std::atomic<int> s_sprLogs[2]{};
                if (s_sprLog && (qwc & 0xFFFFu) != 1024u && s_sprLogs[fromSpr ? 0 : 1].fetch_add(1) < 300)
                    std::fprintf(stderr, "[SPR-DMA] ch%u mode %u madr 0x%08X qwc %u tadr 0x%08X sadr 0x%04X -> %u qw\n",
                                 chan, mode, madr, qwc & 0xFFFFu, tadr, m_ioRegisters[channelBase + 0x80], totalQw);
                constexpr uint32_t D_STAT = 0x1000E010u;
                uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
                dstat |= (1u << chan);
                if (((dstat & 0x3FFu) & ((dstat >> 16) & 0x3FFu)) != 0u)
                    dstat |= (1u << 31);
                m_ioRegisters[D_STAT] = dstat;
                ps2_syscalls::raiseDmacCompletion(chan);
                return true;
            }

            if (channelBase == 0x1000B000u || channelBase == 0x1000B400u)
            {
                ps2_ipu::dmaKick(channelBase); // IPU FROM/TO channels (ipu/ps2_ipu.cpp)
                return true;
            }

            if ((channelBase == 0x1000A000 || channelBase == 0x10009000) && m_gsVRAM)
            {
                const uint64_t movieSubmissionBefore=reo_native_movie::submitted(*this);
                auto enqueueTransfer = [&](uint32_t srcAddr, uint32_t qwCount)
                {
                    if (qwCount == 0)
                        return;
                    const bool scratch = isScratchpad(srcAddr);
                    PendingTransfer pt;
                    pt.fromScratchpad = scratch;
                    pt.srcAddr = srcAddr;
                    pt.qwc = qwCount;
                    if (channelBase == 0x1000A000)
                        m_pendingGifTransfers.push_back(pt);
                    else if (channelBase == 0x10009000)
                        m_pendingVif1Transfers.push_back(pt);
                };

                uint32_t chcr = value;
                uint32_t mode = (chcr >> 2) & 0x3;
                // CHCR[31:16] (TAG) holds bits 31:16 of the last DMAtag read; its bit 31 is
                // the tag's IRQ flag, which DMAC end handlers test (SLUS-20765 0x18D160).
                uint32_t lastTagUpper = value & 0xFFFF0000u;

                if (mode == 0 && qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }
                else if (mode == 1)
                {
                    uint32_t tagAddr = m_ioRegisters[channelBase + 0x30];
                    uint32_t asr0 = m_ioRegisters[channelBase + 0x40];
                    uint32_t asr1 = m_ioRegisters[channelBase + 0x50];
                    uint32_t asp = (chcr >> 4) & 0x3u;
                    const bool tieEnabled = (chcr & (1u << 7)) != 0u;
                    const int kMaxChainTags = 4096;
                    std::vector<uint8_t> chainBuf;
                    // Capacity hint per channel (GIF/VIF1): one allocation per kick
                    // instead of repeated grow-and-copy while a room frame's chain
                    // (hundreds of KiB) is appended tag by tag. Contents unchanged.
                    thread_local size_t t_chainBytesHint[2]{};
                    size_t& chainBytesHint = t_chainBytesHint[channelBase == 0x10009000u ? 1 : 0];
                    chainBuf.reserve(chainBytesHint);
                    reo_native_movie::Chain movieChain;
                    reo_palette_origin::Spans chainOrigins;
                    reo_parent_natural::Origins parentOrigins;

                    auto appendData = [&](uint32_t srcAddr, uint32_t qwCount)
                    {
                        const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
                        uint32_t bytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
                        const bool scratch = isScratchpad(srcAddr);
                        uint32_t src = 0; 
                        src = translateAddress(srcAddr); 
                        const uint8_t *base2;
                        uint32_t maxSz2;
                        if (scratch)
                        {
                            base2 = m_scratchpad;
                            maxSz2 = PS2_SCRATCHPAD_SIZE;
                        }
                        else
                        {
                            base2 = m_rdram;
                            maxSz2 = ps2RamBackingBytes;
                        }
                        if (src >= maxSz2)
                            return;
                        if (src + bytes > maxSz2)
                            bytes = maxSz2 - src;
                        if (bytes == 0)
                            return;
                        if(channelBase==0x1000A000u&&movieChain.append(*this,srcAddr,bytes,scratch,chainBuf))return;
                        if(channelBase==0x10009000u)reo_palette_origin::append(chainOrigins,this,uint32_t(chainBuf.size()),src,bytes,scratch);
                        if(channelBase!=0x10009000u||!reo_parent_natural::appendActualParserBytes(m_rdram,chainBuf,parentOrigins,src,bytes,scratch))
                            chainBuf.insert(chainBuf.end(), base2 + src, base2 + src + bytes);
                    };

                    auto appendCompactVif1TagData = [&](uint32_t localTagAddr, uint32_t qwCount)
                    {
                        uint32_t tagPhys = 0u;
                        const bool tagScratch = isScratchpad(localTagAddr); 
                        tagPhys = translateAddress(localTagAddr);
                        
                        const uint8_t *localBase = tagScratch ? m_scratchpad : m_rdram;
                        const uint32_t localMax = tagScratch ? PS2_SCRATCHPAD_SIZE : ps2RamBackingBytes;
                        if (tagPhys + 16u > localMax)
                            return;

                        // VIF1 packet helpers embed 8 bytes of VIF stream in the DMAtag's upper half.
                        { reo_palette_origin::append(chainOrigins,this,uint32_t(chainBuf.size()),tagPhys+8u,8u,tagScratch);
                        if(!reo_parent_natural::appendActualParserBytes(m_rdram,chainBuf,parentOrigins,tagPhys+8u,8u,tagScratch))
                            chainBuf.insert(chainBuf.end(), localBase + tagPhys + 8u, localBase + tagPhys + 16u); }
                        appendData(localTagAddr + 16u, qwCount);
                    };
                    // With CHCR.TTE the upper 64 bits of *every* VIF DMAtag (two VIFcodes) go to the
                    // VIF before the tag's data -- including REF/REFE/REFS tags, whose data lives
                    // elsewhere, and tags with QWC=0. (SLUS-20765 texture uploads: DIRECTHL in a
                    // REF tag precedes the image data; dropping it misparsed the stream.)
                    const bool vifTte = (channelBase == 0x10009000u) && ((value & 0x40u) != 0u);
                    auto appendVifTagUpper = [&](uint32_t localTagAddr)
                    {
                        const bool tagScratch = isScratchpad(localTagAddr);
                        const uint32_t tagPhys = translateAddress(localTagAddr);
                        const uint8_t *localBase = tagScratch ? m_scratchpad : m_rdram;
                        const uint32_t localMax = tagScratch ? PS2_SCRATCHPAD_SIZE : ps2RamBackingBytes;
                        if (tagPhys + 16u <= localMax)
                            { reo_palette_origin::append(chainOrigins,this,uint32_t(chainBuf.size()),tagPhys+8u,8u,tagScratch);
                        if(!reo_parent_natural::appendActualParserBytes(m_rdram,chainBuf,parentOrigins,tagPhys+8u,8u,tagScratch))
                            chainBuf.insert(chainBuf.end(), localBase + tagPhys + 8u, localBase + tagPhys + 16u); }
                    };

                    int tagsProcessed = 0;
                    // [probe-vif1-walk] bounded tracer: capture walk start + last tag for the VIF1 census
                    const uint32_t probeWalkStartTadr = tagAddr;
                    uint64_t probeLastTag = 0;
                    uint32_t probeLastId = 0, probeLastQwc = 0;
                    int probeLastIrq = 0;

                    while (tagsProcessed < kMaxChainTags)
                    {
                        const uint32_t currentTagAddr = tagAddr;
                        const bool tagInSPR = isScratchpad(tagAddr);
                        uint32_t physTag = 0;
                        try
                        {
                            physTag = translateAddress(tagAddr);
                        }
                        catch (...)
                        {
                            break;
                        }
                        const uint8_t *tagBase;
                        uint32_t tagMax;
                        if (tagInSPR)
                        {
                            tagBase = m_scratchpad;
                            tagMax = PS2_SCRATCHPAD_SIZE;
                        }
                        else
                        {
                            tagBase = m_rdram;
                            tagMax = ps2RamBackingBytes;
                        }
                        if (physTag + 16 > tagMax)
                            break;

                        const uint8_t *tp = tagBase + physTag;
                        uint64_t tag = loadScalar<uint64_t>(tp, 0, 16, "dma chain tag", tagAddr);
                        uint16_t tagQwc = static_cast<uint16_t>(tag & 0xFFFF);
                        uint32_t id = static_cast<uint32_t>((tag >> 28) & 0x7);
                        const bool irq = ((tag >> 31) & 0x1ull) != 0ull;
                        lastTagUpper = static_cast<uint32_t>(tag) & 0xFFFF0000u;
                        probeLastTag = tag; probeLastId = id; probeLastQwc = tagQwc; probeLastIrq = irq ? 1 : 0;
                        uint32_t addr = static_cast<uint32_t>((tag >> 32) & 0x7FFFFFFF);
                        ++tagsProcessed;

                        uint32_t dataAddr = 0;
                        bool hasPayload = (tagQwc > 0);
                        bool endChain = false;

                        switch (id)
                        {
                        case 0:
                            dataAddr = addr;
                            tagAddr = tagAddr + 16;
                            endChain = true;
                            break;
                        case 1:
                            dataAddr = tagAddr + 16;
                            tagAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
                            break;
                        case 2:
                            dataAddr = tagAddr + 16;
                            tagAddr = addr;
                            break;
                        case 3:
                        case 4:
                            dataAddr = addr;
                            tagAddr = tagAddr + 16;
                            break;
                        case 5:
                            dataAddr = tagAddr + 16;
                            {
                                const uint32_t retAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
                                if (asp == 0u)
                                {
                                    asr0 = retAddr;
                                    asp = 1u;
                                }
                                else if (asp == 1u)
                                {
                                    asr1 = retAddr;
                                    asp = 2u;
                                }
                            }
                            tagAddr = addr;
                            break;
                        case 6:
                            dataAddr = tagAddr + 16;
                            if (asp == 2u)
                            {
                                tagAddr = asr1;
                                asp = 1u;
                            }
                            else if (asp == 1u)
                            {
                                tagAddr = asr0;
                                asp = 0u;
                            }
                            else
                            {
                                endChain = true;
                            }
                            break;
                        case 7:
                            dataAddr = tagAddr + 16;
                            endChain = true;
                            break;
                        default:
                            hasPayload = false;
                            endChain = true;
                            break;
                        }

                        if (vifTte && id <= 7u)
                        {
                            appendVifTagUpper(currentTagAddr);
                            if (hasPayload)
                                appendData(dataAddr, tagQwc);
                        }
                        else if (hasPayload)
                        {
                            const bool compactVif1LocalPayload =
                                (channelBase == 0x10009000u) &&
                                (id == 1u || id == 2u || id == 5u || id == 6u || id == 7u);
                            if (compactVif1LocalPayload)
                                appendCompactVif1TagData(currentTagAddr, tagQwc);
                            else
                                appendData(dataAddr, tagQwc);
                        }
                        if (irq && tieEnabled)
                            endChain = true;
                        if (endChain)
                            break;
                    }

                    if (channelBase == 0x10009000u)
                    {
                        // [probe-vif1-walk] one line per VIF1 chain walk (few/sec during load); the
                        // top31 of the terminal tag's upper half is what the guest's completion gate
                        // (FUN_0018d160) requires set. Print rate is env-gated (REO_PROBE_VIF1_TRACE:
                        // off|every|r16|r64; unset or off by default) so unconditional prints never
                        // perturb the pacing being measured.
                        static const int s_probeMode = [] {
                            const char *e = std::getenv("REO_PROBE_VIF1_TRACE");
                            if (!e || !*e) return 0;
                            if (e[0]=='o' || e[0]=='O') return 0; // "off"
                            if (e[0]=='e' || e[0]=='E') return 1; // "every"
                            if (e[0]=='1') return 1;
                            if (e[0]=='r' || e[0]=='R') // documented r16 / r64 rates
                            {
                                if (e[1]=='1' && e[2]=='6' && !e[3]) return 16;
                                if (e[1]=='6' && e[2]=='4' && !e[3]) return 64;
                                return 0;
                            }
                            return 0; // unknown values are off, never "every"
                        }();
                        static std::atomic<int> s_probeSeq{0};
                        const int seq = s_probeSeq.fetch_add(1, std::memory_order_relaxed);
                        if (s_probeMode != 0 && (s_probeMode == 1 || (seq % s_probeMode) == 0))
                            std::fprintf(stderr,
                                "[probe-vif1-walk] tadr0=0x%08X tadr1=0x%08X tags=%d tag=0x%08X%08X id=%u qwc=%u irq=%d tie=%d top31=%d chcr=0x%08X\n",
                                probeWalkStartTadr, tagAddr, tagsProcessed,
                                static_cast<unsigned>((probeLastTag >> 32) & 0xFFFFFFFFull),
                                static_cast<unsigned>(probeLastTag & 0xFFFFFFFFull),
                                probeLastId, probeLastQwc, probeLastIrq, tieEnabled ? 1 : 0,
                                static_cast<int>((lastTagUpper >> 31) & 1u), chcr);
                    }

                    m_ioRegisters[channelBase + 0x30] = tagAddr;
                    m_ioRegisters[channelBase + 0x40] = asr0;
                    m_ioRegisters[channelBase + 0x50] = asr1;
                    chcr = (chcr & ~(0x3u << 4)) | ((asp & 0x3u) << 4);
                    m_ioRegisters[channelBase + 0x00] = chcr;

                    // Track recent chain sizes; decay slowly so one huge load frame
                    // does not pin a large reservation forever.
                    chainBytesHint = std::max(chainBuf.size(), chainBytesHint - chainBytesHint / 8u);
                    const bool hasMovieImages=movieChain.hasImages();
                    if(channelBase==0x1000A000u&&hasMovieImages) {
                        if(m_path3Masked)throw std::runtime_error("Owned movie IMAGE cannot lose source identity in masked PATH3 storage");
                        movieChain.bind(*this,chainBuf);
                    }
                    if (!chainBuf.empty()||hasMovieImages)
                    {
                        PendingTransfer pt;
                        pt.fromScratchpad = false;
                        pt.srcAddr = 0;
                        pt.qwc = 0;
                        pt.chainData = std::move(chainBuf);
                        if(channelBase==0x10009000u)reo_palette_origin::bind(this,pt.chainData.data(),uint32_t(pt.chainData.size()),std::move(chainOrigins));
                        if(channelBase==0x10009000u)reo_parent_natural::bindActualParserBytes(m_rdram,pt.chainData.data(),uint32_t(pt.chainData.size()),parentOrigins);
                        if (channelBase == 0x1000A000)
                        {
                            m_pendingGifTransfers.push_back(std::move(pt));
                        }
                        else if (channelBase == 0x10009000)
                        {
                            m_pendingVif1Transfers.push_back(std::move(pt));
                        }
                    }
                    // else if (channelBase == 0x10009000u)
                    // {

                    // }
                }
                else if (qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }

                const bool autoProcessTransfers =
                    (channelBase == 0x1000A000u) ? (m_gifPacketCallback || m_gifArbiter != nullptr) : true;
                if (autoProcessTransfers)
                {
                    processPendingTransfers();
                }
                auto publishFinalTag=[this,channelBase,value,lastTagUpper,autoProcessTransfers] {
                    IoRegLockScope publicationLock;
                    if(autoProcessTransfers)m_ioRegisters[channelBase]=(value&0xFEFFu)|lastTagUpper;
                    if(channelBase==0x10009000u)ps2_syscalls::raiseDmacCompletion(1u);
                };
                if(channelBase==0x1000A000u&&reo_native_movie::submitted(*this)!=movieSubmissionBefore)
                    reo_native_movie::queueDmaPublication(*this,publishFinalTag,true);
                else if(channelBase==0x10009000u&&reo_async_vif::deferPublication(*this,publishFinalTag)){}
                else if(channelBase!=0x10009000u || !reo_resident_live::deferResidentDmaPublication(*this,publishFinalTag))publishFinalTag();
            }
        }
        return true;
    }

    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10000200 && address < 0x10000300)
        {
            return true;
        }
        if (address >= 0x10000000 && address < 0x10000100)
        {
            return true;
        }
    }

    return false;

    }();
    reo_resident_live::finishResidentMemoryWrite(*this);
    return accepted;
}

void reoAsyncProbeKickDone(uint64_t processNs) noexcept; // resident_vif_live_hooks.cpp (REO_ASYNC_PROBE)
void PS2Memory::processPendingTransfers()
{
    IoRegLockScope ioLock;
    const bool hadGif = !m_pendingGifTransfers.empty();
    for (size_t idx = 0; idx < m_pendingGifTransfers.size(); ++idx)
    {
        auto &p = m_pendingGifTransfers[idx];
        if(reo_native_movie::submitChain(*this,p.chainData.data()))continue;
        if (!p.chainData.empty())
        {
            m_seenGifCopy = true;
            m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
            submitGifPacket(GifPathId::Path3, p.chainData.data(), static_cast<uint32_t>(p.chainData.size()), false);
        }
        else if (p.qwc > 0)
        {
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            uint32_t srcPhys = 0;
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                if (srcPhys + sizeBytes <= PS2_SCRATCHPAD_SIZE && sizeBytes >= 16)
                {
                    m_seenGifCopy = true;
                    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
                    submitGifPacket(GifPathId::Path3, m_scratchpad + srcPhys, sizeBytes, false);
                }
            }
            else if (srcPhys < ps2RamBackingBytes)
            {
                if (static_cast<uint64_t>(srcPhys) + sizeBytes > ps2RamBackingBytes)
                    sizeBytes = ps2RamBackingBytes - srcPhys;
                if (sizeBytes >= 16)
                {
                    m_seenGifCopy = true;
                    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
                    if(reo_native_movie::submitDirect(*this,p.srcAddr,sizeBytes,m_path3Masked))continue;
                    submitGifPacket(GifPathId::Path3, m_rdram + srcPhys, sizeBytes, false);
                }
            }
        }
    }
    m_pendingGifTransfers.clear();

    const bool hadVif1 = !m_pendingVif1Transfers.empty();
    static const bool s_asyncProbe=[]{const char* v=std::getenv("REO_ASYNC_PROBE");return v&&*v=='1';}();
    const auto vifProbeStart=s_asyncProbe&&hadVif1?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    struct VifProbeEnd{bool on;std::chrono::steady_clock::time_point start;~VifProbeEnd(){if(on)reoAsyncProbeKickDone(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count()));}}
        vifProbeEnd{s_asyncProbe&&hadVif1,vifProbeStart};
    // Snapshot-owned chain bytes only. Source-origin callbacks read guest RAM
    // and are deliberately kept on their original synchronous path.
    bool queuedVif=false;
    if(hadVif1&&reo_async_vif::active(*this)&&!reo_async_vif::onWorker(*this)&&
       !reo_palette_origin::enabled()&&!reo_parent_natural::findActualOwnerTarget(m_rdram)&&
       !reo_native_movie::ownsDma(*this)&&
       std::all_of(m_pendingVif1Transfers.begin(),m_pendingVif1Transfers.end(),[](const auto& p){return !p.chainData.empty();})) {
        auto owned=std::move(m_pendingVif1Transfers);size_t bytes=0;for(const auto& p:owned)bytes+=p.chainData.size();
        queuedVif=reo_async_vif::enqueue(*this,[this,owned=std::move(owned)]{
            for(const auto& p:owned)processVIF1Data(p.chainData.data(),uint32_t(p.chainData.size()));
            if(m_gifArbiter)m_gifArbiter->drain();
        },bytes);
        m_pendingVif1Transfers.clear();
    }
    for (auto &p : m_pendingVif1Transfers)
    {
        if (!p.chainData.empty())
        {
            processVIF1Data(p.chainData.data(), static_cast<uint32_t>(p.chainData.size()));
        }
        else if (p.qwc > 0)
        {
            uint32_t srcPhys = 0;
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                if (srcPhys + sizeBytes <= PS2_SCRATCHPAD_SIZE && sizeBytes > 0u)
                {
                    std::vector<uint8_t> actualParser;reo_parent_natural::Origins actualOrigins;
                    if(reo_parent_natural::appendActualParserBytes(m_rdram,actualParser,actualOrigins,srcPhys,sizeBytes,true)){
                        reo_parent_natural::bindActualParserBytes(m_rdram,actualParser.data(),sizeBytes,actualOrigins);
                        processVIF1Data(actualParser.data(),sizeBytes);
                    }else processVIF1Data(m_scratchpad+srcPhys,sizeBytes);
                }
            }
            else if (srcPhys < ps2RamBackingBytes)
            {
                if (srcPhys + sizeBytes > ps2RamBackingBytes)
                    sizeBytes = ps2RamBackingBytes - srcPhys;
                if (sizeBytes > 0)
                {
                    std::vector<uint8_t> actualParser;reo_parent_natural::Origins actualOrigins;
                    if(reo_parent_natural::appendActualParserBytes(m_rdram,actualParser,actualOrigins,srcPhys,sizeBytes,false)){
                        reo_parent_natural::bindActualParserBytes(m_rdram,actualParser.data(),sizeBytes,actualOrigins);
                        processVIF1Data(actualParser.data(),sizeBytes);
                    }else processVIF1Data(srcPhys,sizeBytes);
                }
            }
        }
    }
    m_pendingVif1Transfers.clear();

    if(!queuedVif)reo_resident_live::drainTail(*this);
    if (m_gifArbiter&&!queuedVif)
        m_gifArbiter->drain();
    if(hadVif1&&!queuedVif)reo_resident_live::barrier(*this,reo_resident_live::Barrier::DmaComplete);

    auto publishChannels=[this,hadGif,hadVif1] {
        IoRegLockScope publicationLock;
    static constexpr uint32_t GIF_CHANNEL = 0x1000A000;
    static constexpr uint32_t VIF1_CHANNEL = 0x10009000;
    static constexpr uint32_t D_STAT = 0x1000E010u;

    auto raiseDStatChannel = [&](uint32_t channelBit)
    {
        uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
        dstat |= (1u << channelBit);

        const uint32_t status = dstat & 0x3FFu;
        const uint32_t mask = (dstat >> 16) & 0x3FFu;
        if ((status & mask) != 0u)
            dstat |= (1u << 31);
        else
            dstat &= ~(1u << 31);

        m_ioRegisters[D_STAT] = dstat;
    };

    if (hadGif)
    {
        raiseDStatChannel(2u); // GIF channel
        m_ioRegisters[GIF_CHANNEL + 0x00] &= ~0x100u;
        m_ioRegisters[GIF_CHANNEL + 0x20] = 0;
        ps2_syscalls::raiseDmacCompletion(2u);
    }
    if (hadVif1)
    {
        raiseDStatChannel(1u); // VIF1 channel
        m_ioRegisters[VIF1_CHANNEL + 0x00] &= ~0x100u;
        m_ioRegisters[VIF1_CHANNEL + 0x20] = 0;
    }
    };
    if(hadGif&&reo_native_movie::ownsDma(*this))reo_native_movie::queueDmaPublication(*this,publishChannels,false);
    else if(hadVif1&&reo_async_vif::deferPublication(*this,publishChannels)){}
    else if(!hadVif1 || !reo_resident_live::deferResidentDmaPublication(*this,publishChannels))publishChannels();

}

void PS2Memory::flushMaskedPath3Packets(bool drainImmediately)
{
    if (m_path3Masked || m_path3MaskedFifo.empty())
        return;

    auto emit = [&](const uint8_t *packetData, uint32_t packetSize)
    {
        if (m_gifArbiter)
            m_gifArbiter->submit(GifPathId::Path3, packetData, packetSize, false);
        else if (m_gifPacketCallback)
            m_gifPacketCallback(packetData, packetSize);
    };

    for (const auto &packet : m_path3MaskedFifo)
    {
        if (packet.size() >= 16u)
            emit(packet.data(), static_cast<uint32_t>(packet.size()));
    }
    m_path3MaskedFifo.clear();

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->drain();
}

void PS2Memory::submitGifPacket(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool drainImmediately, bool path2DirectHl)
{
    if (!data || sizeBytes < 16)
        return;

    if (pathId == GifPathId::Path3)
    {
        if (m_path3Masked)
        {
            m_path3MaskedFifo.emplace_back(data, data + sizeBytes);
            return;
        }
        flushMaskedPath3Packets(false);
    }

    if (m_gifArbiter)
        m_gifArbiter->submit(pathId, data, sizeBytes, path2DirectHl);
    else if (m_gifPacketCallback)
        m_gifPacketCallback(data, sizeBytes);

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->drain();
}

void PS2Memory::processGIFPacket(uint32_t srcPhysAddr, uint32_t qwCount)
{
    if (!m_rdram || qwCount == 0)
        return;
    const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
    uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
    if (srcPhysAddr >= ps2RamBackingBytes)
        return;
    if (static_cast<uint64_t>(srcPhysAddr) + static_cast<uint64_t>(sizeBytes) > static_cast<uint64_t>(ps2RamBackingBytes))
        sizeBytes = ps2RamBackingBytes - srcPhysAddr;
    if (sizeBytes < 16)
        return;
    m_seenGifCopy = true;
    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
    submitGifPacket(GifPathId::Path3, m_rdram + srcPhysAddr, sizeBytes);
}

void PS2Memory::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (m_gifArbiter)
        submitGifPacket(GifPathId::Path3, data, sizeBytes);
    else if (m_gifPacketCallback && data && sizeBytes >= 16)
        m_gifPacketCallback(data, sizeBytes);
}

int PS2Memory::pollDmaRegisters()
{
    return 0;
}

// [probe-vif1] Narrowly scoped observational snapshot (see ps2_memory.h). This
// must never grow special cases: any barrier or side effect here would make
// the bounded probes perturb the exact state they are capturing.
uint32_t PS2Memory::peekStoredIORegister(uint32_t address)
{
    IoRegLockScope ioLock;
    const auto found = m_ioRegisters.find(address);
    return found == m_ioRegisters.end() ? 0u : found->second;
}

uint32_t PS2Memory::readIORegister(uint32_t address)
{
    reo_async_vif::beforeRegisterRead(*this,address);
    if(reo_resident_live::fixtureRawIoPeekActive()) {
        IoRegLockScope fixturePeekLock;
        const auto found=m_ioRegisters.find(address);
        return found==m_ioRegisters.end()?0u:found->second;
    }
    if(address==0x10003C00u || address==0x10009000u || address==0x10009020u)
        reo_resident_live::barrier(*this,reo_resident_live::Barrier::GuestRead);
    uint32_t residentControl=0;
    if(reo_resident_live::readControlMmio(*this,address,residentControl))return residentControl;
    IoRegLockScope ioLock;
    if (ps2_ipu::isIpuRegister(address))
    {
        return ps2_ipu::read32(address);
    }
    if (address == 0x1000F000u) // INTC_STAT
    {
        return m_intcStat.load(std::memory_order_relaxed);
    }

    if (isGsPrivReg(address))
    {
        if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            const uint32_t off = address & 7u;
            return static_cast<uint32_t>((gsPrivLoad(*reg) >> (off * 8u)) & 0xFFFFFFFFull);
        }
        return 0u;
    }

    if (address >= 0x10002000 && address <= 0x10002030)
    {
        uint32_t val = 0;
        switch (address)
        {
        case 0x10002000:
            val = m_ioRegisters[address];
            break;
        case 0x10002010:
            val = m_ioRegisters[address] & ~(1u << 31);
            break;
        case 0x10002020:
        case 0x10002030:
            val = m_ioRegisters[address];
            break;
        default:
            val = 0;
            break;
        }
        return val;
    }
    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10000000 && address < 0x10000100)
        {
            if ((address & 0xF) == 0x00)
            {
                return 0;
            }
        }

        if (address >= 0x10008000 && address < 0x1000F000)
        {
            if ((address & 0xFF) == 0x00)
            {
                // Native compressed transport can be backpressured. Its real
                // IPU DMA engine exclusively owns STR/QWC/completion; reading
                // CHCR must never pretend that an unaccepted copy completed.
                if((address==0x1000b000u||address==0x1000b400u)&&ps2_ipu_native::detail::ownsMemory(m_rdram))
                    return m_ioRegisters[address];
                if(address==0x1000a000u&&reo_native_movie::ownsDma(*this))return m_ioRegisters[address];
                if(address==0x10009000u&&reo_async_vif::active(*this))return m_ioRegisters[address];
                uint32_t channelStatus = m_ioRegisters[address] & ~0x100u;
                m_ioRegisters[address] = channelStatus;
                return channelStatus;
            }
        }

        if (address >= 0x10000200 && address < 0x10000300)
        {
            return 0;
        }

        if (address >= 0x1000F200 && address <= 0x1000F260)
        {
            if (address == 0x1000F230)
            {
                return 0x60000;
            }
            if (address == 0x1000F240)
            {
                return 0xF0000002;
            }
            return 0;
        }
    }

    auto it = m_ioRegisters.find(address);
    if (it != m_ioRegisters.end())
    {
        return it->second;
    }

    return 0;
}

void PS2Memory::registerCodeRegion(uint32_t start, uint32_t end)
{
    if (end <= start)
    {
        std::cerr << "Ignoring invalid code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    if ((end - start) > ps2RamBackingBytes)
    {
        std::cerr << "Ignoring oversized code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    for (const auto &existing : m_codeRegions)
    {
        if (existing.start == start && existing.end == end)
        {
            return;
        }
    }

    CodeRegion region;
    region.start = start;
    region.end = end;

    size_t sizeInWords = (end - start + 3u) / 4u;
    region.modified.resize(sizeInWords, false);

    m_codeRegions.push_back(region);
    RUNTIME_LOG("Registered code region: " << std::hex << start << " - " << end << std::dec);
}

bool PS2Memory::isAddressInRegion(uint32_t address, const CodeRegion &region)
{
    return (address >= region.start && address < region.end);
}

bool PS2Memory::isCodeAddress(uint32_t address) const
{
    for (const auto &region : m_codeRegions)
    {
        if (address >= region.start && address < region.end)
        {
            return true;
        }
    }
    return false;
}

void PS2Memory::markModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = true;
                RUNTIME_LOG("Marked code at " << std::hex << addr << std::dec << " as modified");
            }
        }
    }
}

bool PS2Memory::isCodeModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return false;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (const auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size() && region.modified[bitIndex])
            {
                return true; // Found modified code
            }
        }
    }

    return false; // No modifications found
}

void PS2Memory::clearModifiedFlag(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = false;
            }
        }
    }
}
