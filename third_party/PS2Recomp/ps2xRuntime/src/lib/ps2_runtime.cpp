#include "parent_natural_runtime.h"
#include "parent_context_lifecycle.h"
#include "ipu/ps2_ipu_native.h"
#include "native_movie_image.h"
#include "pre_entry_control_journal.h"
#include "resident_vif_live_hooks.h"
#include "async_vif1.h"
#include "resident_wait_integration.h"
#include "gpu_fresh_observer.h"
#include "gpu_resume_observer.h"
#include "pose_origin_capture.h"
#include "vif_launch_overhead.h"
#include "vu_cost_attribution.h"
#include <memory>
#include "gs_priv_atomic.h"
#include "gpu_display_transport.h"
#include "ps2_runtime.h"
#include "gs_sound_ram_profile.h"
#include "ps2_debug_panel.h"
#include "Kernel/Syscalls/Interrupt.h"
#include "Kernel/Syscalls/Helpers/CriAudio.h"
#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
extern "C" void *GetWindowHandle(void);
// raylib's GetWindowHandle returns the GLFW window's NSWindow on macOS.
// The game is launched by the launcher; make it the active app (keyboard focus and
// GameController input are delivered only to the active app), then enter fullscreen.
static void reoMacActivate(void *window)
{
    using SendId = void *(*)(void *, SEL);
    using SendObj = void (*)(void *, SEL, void *);
    using SendBool = void (*)(void *, SEL, signed char);
    void *app = reinterpret_cast<SendId>(objc_msgSend)((void *)objc_getClass("NSApplication"), sel_registerName("sharedApplication"));
    if (!app)
        return;
    if (reinterpret_cast<signed char (*)(void *, SEL, SEL)>(objc_msgSend)(app, sel_registerName("respondsToSelector:"), sel_registerName("activate")))
        reinterpret_cast<void (*)(void *, SEL)>(objc_msgSend)(app, sel_registerName("activate"));
    else
        reinterpret_cast<SendBool>(objc_msgSend)(app, sel_registerName("activateIgnoringOtherApps:"), 1);
    if (window)
        reinterpret_cast<SendObj>(objc_msgSend)(window, sel_registerName("makeKeyAndOrderFront:"), nullptr);
}
static void reoMacNativeFullscreen()
{
    void *window = GetWindowHandle();
    if (!window)
        return;
    reoMacActivate(window);
    using Send = void (*)(void *, SEL, void *);
    reinterpret_cast<Send>(objc_msgSend)(window, sel_registerName("toggleFullScreen:"), nullptr);
}
#endif
#include "ps2_log.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "game_overrides.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_gs_gpu.h"
#include "ThreadNaming.h"
#include "Kernel/Stubs/Audio.h"
#include "Kernel/Stubs/GS.h"
#include "Kernel/Stubs/MPEG.h"
#include "ps2_host_backend.h"
#include "ps2_guest_sched.h"
#include "rlgl.h"
#include <functional>
#include <condition_variable>
#include <mutex>

#include <iostream>
#include <fstream>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <chrono>
#include <atomic>
#include <thread>
#include <exception>
#include <stdexcept>
#include <unordered_map>
#include <sstream>
#include "source_instruction_access.hpp"

// Private runtime linkage: do not change the headers included by generated code.
bool reoCurrentGuestThreadTerminated() noexcept;

namespace ps2_stubs
{
    void resetSifState();
}

#define ELF_MAGIC 0x464C457F // "\x7FELF" in little endian
#define ET_EXEC 2            // Executable file
#define EM_MIPS 8            // MIPS architecture
#define PT_LOAD 1            // Loadable segment

static constexpr int FB_WIDTH = 640;
static constexpr int FB_HEIGHT = 512;
static constexpr int DEFAULT_DISPLAY_HEIGHT = 448;
static constexpr uint32_t DEFAULT_FB_SIZE = FB_WIDTH * FB_HEIGHT * 4;
static constexpr uint32_t DEFAULT_FB_ADDR = (PS2_RAM_SIZE - DEFAULT_FB_SIZE - 0x10000u);
#if defined(PLATFORM_VITA)
static constexpr int HOST_WINDOW_WIDTH = 960;
static constexpr int HOST_WINDOW_HEIGHT = 544;
#else
static constexpr int HOST_WINDOW_WIDTH = FB_WIDTH;
static constexpr int HOST_WINDOW_HEIGHT = DEFAULT_DISPLAY_HEIGHT;
#endif
static constexpr int kDebugPanelWidth = 340;
struct ElfHeader
{
    uint32_t magic;
    uint8_t elf_class;
    uint8_t endianness;
    uint8_t version;
    uint8_t os_abi;
    uint8_t abi_version;
    uint8_t padding[7];
    uint16_t type;
    uint16_t machine;
    uint32_t version2;
    uint32_t entry;
    uint32_t phoff;
    uint32_t shoff;
    uint32_t flags;
    uint16_t ehsize;
    uint16_t phentsize;
    uint16_t phnum;
    uint16_t shentsize;
    uint16_t shnum;
    uint16_t shstrndx;
};

struct ProgramHeader
{
    uint32_t type;
    uint32_t offset;
    uint32_t vaddr;
    uint32_t paddr;
    uint32_t filesz;
    uint32_t memsz;
    uint32_t flags;
    uint32_t align;
};


extern std::atomic<uint32_t> g_gifSubmitsByPath[4];
uint32_t ps2GsDebugGifPackets();
uint32_t ps2GsDebugVertexKicks();
uint32_t ps2GsDebugImageCalls();
uint32_t ps2GsDebugImageRejected();
uint32_t ps2GsDebugImageBytes();
extern std::atomic<uint32_t> g_pxCalls, g_pxScissor, g_pxAlpha;

extern std::atomic<uint64_t> g_dbgSpritePx[6];
uint64_t ps2GsVblankSeq(); // ps2_gs_gpu.cpp: vblank display snapshots taken (D40)
uint64_t ps2GsCopiedFrameTick(); // Tick belonging to the immutable pixels copied on this host thread.
uint64_t ps2GsWaitVblank(uint64_t seenSeq, int timeoutMs); // ps2_gs_gpu.cpp (D44)
uint64_t ps2GsDisplayRepeats(); // ps2_gs_gpu.cpp: REO_DISPLAY_RATE in-between presents
void ps2GsRequestWorkerStop(); // Shutdown signal only; safe from guest/IRQ code.
bool ps2GsBackendFailureActive();       // ps2_gs_gpu.cpp: first graphics backend error latched.
const char* ps2GsBackendFailureMessage(); // Into the latched first-error text; "" when none.
void ps2GsJoinWorker();        // Host coordinator only, without guest/IO locks.
void ps2GsJoinRasterWorkers(); // After GS jobs have finished.
bool ps2GsProducerPacePending() noexcept; // Query only; never releases CPU inside MMIO.
void ps2GsWaitProducerPace(); // Dispatcher boundary, with guest execution released.
bool ps2GsBackedgePaceEnabled() noexcept;
void ps2GsWaitProducerPaceAtBackedge();
uint32_t ps2IoRegLockDepth() noexcept;
void ps2InstallModalRender(void *nativeWindow, void (*render)()); // Kernel/Host/Win32ModalRender.cpp (D42)
void *ps2PresentationWindow(void *nativeWindow, int width, int height); // Kernel/Host/Win32ModalRender.cpp
namespace ps2_syscalls
{
    void joinInterruptWorker();
    void finishRuntimeStop();
    void prepareRuntimeWorkers();
    void requestRuntimeWorkerStop();
    extern std::atomic<uint32_t> g_dbgDmacRaised[16];
    extern std::atomic<uint32_t> g_dbgDmacHandled[16];
}
namespace ps2_ipu
{
    extern std::atomic<uint32_t> g_dbgCsc;
    extern std::atomic<uint32_t> g_dbgBdec;
}
namespace ps2_sched
{
    namespace
    {
        constexpr int kMaxTid = 256;
        std::atomic<int> g_priority[kMaxTid];
        std::atomic<uint8_t> g_suspended[kMaxTid];
        std::atomic<uint8_t> g_waiting[kMaxTid]; // runnable, waiting for the guest lock
        std::atomic<int> g_waitingGuests{0};
        std::atomic<int> g_waitingWorkers{0}; // non-guest host threads waiting for the lock
        std::atomic<bool> g_shutdown{false};
        thread_local int t_tid = -1;
        // Long busy-waits (see spinYield): preemption checks since this thread last
        // acquired the CPU, and whether it last gave the CPU up because of spinning.
        thread_local uint32_t t_spinChecks = 0u;
        thread_local bool t_spinYielded = false;
        std::atomic<int> g_lastGuestOwner{-1}; // spin count survives re-acquires (syscalls) until another guest runs
        // When the current owner took the CPU over from another guest thread (host clock).
        std::atomic<int64_t> g_ownerSinceNs{0};
        constexpr int64_t kRotateAfterNs = 2'000'000; // equal-priority rotation after 2 ms

        int64_t nowNs()
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }
    }
    // Heartbeat diagnostics: spin rotations, and CPU acquisitions per guest thread.
    std::atomic<uint32_t> g_spinYields{0u};
    std::atomic<R5900Context *> g_threadCtx[256];
    std::atomic<uint32_t> g_acquires[256];
    // Heartbeat: host time each guest thread spent holding / waiting for the CPU.
    std::atomic<int64_t> g_ownNs[256];
    std::atomic<int64_t> g_waitNs[256];
    namespace
    {
        thread_local int64_t t_ownStart = 0;
    }
    namespace
    {
        constexpr uint32_t kSpinChecksBeforeRotate = 2048u; // x64 back-edges ~ 131k iterations
        std::mutex g_wakeMutex;
        std::condition_variable g_wake;

        bool validTid(int tid) { return tid >= 0 && tid < kMaxTid; }

        void notifyAll()
        {
            std::lock_guard<std::mutex> lock(g_wakeMutex);
            g_wake.notify_all();
        }

        // Another runnable guest thread of the same or higher priority is waiting.
        bool equalOrHigherWaiter(int tid)
        {
            if (g_waitingGuests.load(std::memory_order_acquire) == 0)
                return false;
            const int mine = g_priority[tid].load(std::memory_order_relaxed);
            for (int i = 0; i < kMaxTid; ++i)
            {
                if (i != tid && g_waiting[i].load(std::memory_order_relaxed) &&
                    !g_suspended[i].load(std::memory_order_relaxed) &&
                    g_priority[i].load(std::memory_order_relaxed) <= mine)
                    return true;
            }
            return false;
        }

        // Another eligible waiter must run before `tid`.
        bool higherWaiter(int tid)
        {
            if (g_waitingWorkers.load(std::memory_order_acquire) > 0)
                return true;
            if (g_waitingGuests.load(std::memory_order_acquire) == 0)
                return false;
            const int mine = g_priority[tid].load(std::memory_order_relaxed);
            for (int i = 0; i < kMaxTid; ++i)
            {
                if (i != tid && g_waiting[i].load(std::memory_order_relaxed) &&
                    !g_suspended[i].load(std::memory_order_relaxed) &&
                    g_priority[i].load(std::memory_order_relaxed) < mine)
                    return true;
            }
            return false;
        }
    }

    void setCurrentThread(int tid) { t_tid = validTid(tid) ? tid : -1; }
    // Heartbeat: "prio/suspended/waiting" for a guest thread.
    std::string debugState(int tid)
    {
        if (!validTid(tid))
            return "-";
        return std::to_string(g_priority[tid].load()) + "/" + std::to_string(g_suspended[tid].load()) + "/" +
               std::to_string(g_waiting[tid].load());
    }
    int debugWaitingWorkers() { return g_waitingWorkers.load(); }
    int debugLastOwner() { return g_lastGuestOwner.load(); }
    int currentThread() { return t_tid; }

    void setPriority(int tid, int priority)
    {
        if (!validTid(tid))
            return;
        g_priority[tid].store(priority, std::memory_order_release);
        notifyAll();
    }

    void setSuspended(int tid, bool suspended)
    {
        if (!validTid(tid))
            return;
        g_suspended[tid].store(suspended ? 1u : 0u, std::memory_order_release);
        notifyAll();
    }

    void forget(int tid)
    {
        if (!validTid(tid))
            return;
        g_suspended[tid].store(0u, std::memory_order_release);
        notifyAll();
    }

    // A guest thread that keeps busy-waiting without blocking also lets equal-priority
    // waiters run. The EE kernel does not time-slice, but games busy-wait on work done by
    // an equal-priority thread they just woke (SLUS-20765: CRI's server handshake
    // FUN_0012aa60 spins at priority 1 for worker 7 raised to 1, D34); on hardware such a
    // loop exits through its iteration limit, here it would starve the worker for minutes.
    bool spinYield(int tid)
    {
        // Opt-in (REO_SPIN_ROTATE=1): rotating equal priorities breaks CRI's global priority
        // lock (FUN_0012a968/0x12a9f0 save one priority globally), see D34.
        static const bool s_enabled = std::getenv("REO_SPIN_ROTATE") != nullptr;
        if (!s_enabled || !validTid(tid))
            return false;
        ++t_spinChecks;
        if (nowNs() - g_ownerSinceNs.load(std::memory_order_relaxed) < kRotateAfterNs &&
            t_spinChecks < kSpinChecksBeforeRotate)
            return false;
        if (!equalOrHigherWaiter(tid))
            return false;
        t_spinChecks = 0u;
        t_spinYielded = true;
        g_spinYields.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    bool outranks(int target, int self)
    {
        if (!validTid(target) || !validTid(self) || target == self)
            return false;
        return !g_suspended[target].load(std::memory_order_acquire) &&
               g_priority[target].load(std::memory_order_relaxed) < g_priority[self].load(std::memory_order_relaxed);
    }

    void awaitQueued(int target, int timeoutUs)
    {
        if (!validTid(target))
            return;
        const int64_t deadline = nowNs() + static_cast<int64_t>(timeoutUs) * 1000;
        while (!g_waiting[target].load(std::memory_order_acquire) && nowNs() < deadline)
            std::this_thread::yield();
    }

    bool mustYield(int tid)
    {
        if (!validTid(tid))
            return false;
        if (g_suspended[tid].load(std::memory_order_acquire))
            return true;
        return higherWaiter(tid);
    }

    // Blocks until the calling host thread may run guest code, then holds `mutex`.
    template <typename Mutex>
    void acquire(Mutex &mutex)
    {
        const int tid = t_tid;
        if (!validTid(tid))
        {
            g_waitingWorkers.fetch_add(1, std::memory_order_acq_rel);
            mutex.lock();
            g_waitingWorkers.fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        const int64_t waitStart = nowNs();
        g_waiting[tid].store(1u, std::memory_order_release);
        g_waitingGuests.fetch_add(1, std::memory_order_acq_rel);
        static const bool s_rotate = std::getenv("REO_SPIN_ROTATE") != nullptr;
        if (s_rotate && !t_spinYielded && g_lastGuestOwner.load(std::memory_order_relaxed) == tid &&
            nowNs() - g_ownerSinceNs.load(std::memory_order_relaxed) >= kRotateAfterNs &&
            equalOrHigherWaiter(tid))
        {
            t_spinYielded = true; // held the CPU too long across syscalls: rotate
            g_spinYields.fetch_add(1u, std::memory_order_relaxed);
        }
        if (t_spinYielded)
        {
            // Gave the CPU up for spinning: let the waiting thread take it first.
            t_spinYielded = false;
            notifyAll();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        for (;;)
        {
            mutex.lock();
            // A stopped/suspended sleeper must reacquire its scope to unwind.
            // No guest code is dispatched after its caller checks runtime stop.
            if (g_shutdown.load(std::memory_order_acquire) || !mustYield(tid) ||
                reoCurrentGuestThreadTerminated())
                break;
            mutex.unlock();
            notifyAll();
            std::unique_lock<std::mutex> lock(g_wakeMutex);
            g_wake.wait_for(lock, std::chrono::milliseconds(1));
        }
        g_waitingGuests.fetch_sub(1, std::memory_order_acq_rel);
        g_waiting[tid].store(0u, std::memory_order_release);
        if (g_lastGuestOwner.exchange(tid, std::memory_order_acq_rel) != tid)
        {
            t_spinChecks = 0u;
            g_ownerSinceNs.store(nowNs(), std::memory_order_relaxed);
        }
        g_acquires[tid].fetch_add(1u, std::memory_order_relaxed);
        t_ownStart = nowNs();
        g_waitNs[tid].fetch_add(t_ownStart - waitStart, std::memory_order_relaxed);
    }

    void released()
    {
        if (validTid(t_tid) && t_ownStart != 0)
        {
            g_ownNs[t_tid].fetch_add(nowNs() - t_ownStart, std::memory_order_relaxed);
            t_ownStart = 0;
        }
        notifyAll();
    }
}

namespace
{
    constexpr uint32_t kGuestHeapDefaultBase = 0x00100000u;
    constexpr uint32_t kGuestHeapDefaultAlignment = 16u;
    constexpr uint32_t kGuestHeapSafetyPad = 0x1000u;
    constexpr uint32_t kGuestHeapHardLimit = 0x01F00000u;
    // Async callback stacks (INTC/DMAC handlers, alarms, GS vsync callbacks) are carved
    // downward from here. On hardware handlers run on the kernel stack in kernel RAM; the
    // EE kernel region 0x00042000-0x00070000 (above the HLE pools in State.h) is not used
    // by games. Carving from the top of RAM overlapped the main thread's stack once
    // SetupThread places it at the top (SLUS-20765: vblank handler frames overwrote the
    // main thread's saved ra -> jump to 0x1).
    constexpr uint32_t kAsyncCallbackStackFloor = 0x00042000u;
    constexpr uint32_t kAsyncCallbackStackTop = 0x00070000u; // SLUS-20765 installs kernel patches at 0x74000-0x77000

    constexpr uint32_t COP0_CAUSE_EXCCODE_MASK = 0x0000007Cu;
    constexpr uint32_t COP0_CAUSE_BD = 0x80000000u;
    constexpr uint32_t COP0_STATUS_EXL = 0x00000002u;
    constexpr uint32_t COP0_STATUS_BEV = 0x00400000u;
    constexpr uint32_t EXCEPTION_VECTOR_GENERAL = 0x80000080u;
    constexpr uint32_t EXCEPTION_VECTOR_TLB_REFILL = 0x80000000u;
    constexpr uint32_t EXCEPTION_VECTOR_BOOT = 0xBFC00200u;

    struct HostFrameProbePoint
    {
        uint32_t x;
        uint32_t y;
    };

    constexpr HostFrameProbePoint kGhostProbePoints[] = {
        {220u, 176u},
        {260u, 208u},
        {320u, 208u},
        {260u, 240u},
        {320u, 240u},
        {260u, 272u},
        {320u, 272u},
    };

    uint32_t sampleHostFramePixel(const std::vector<uint8_t> &pixels,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t x,
                                  uint32_t y)
    {
        if (x >= width || y >= height)
        {
            return 0u;
        }

        const size_t offset = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 4u;
        if (offset + 4u > pixels.size())
        {
            return 0u;
        }

        return static_cast<uint32_t>(pixels[offset + 0u]) |
               (static_cast<uint32_t>(pixels[offset + 1u]) << 8) |
               (static_cast<uint32_t>(pixels[offset + 2u]) << 16) |
               (static_cast<uint32_t>(pixels[offset + 3u]) << 24);
    }

    struct DispatchHistory
    {
        std::array<uint32_t, 64> pcs{};
        uint32_t next = 0u;
        bool wrapped = false;
    };

    thread_local DispatchHistory g_dispatchHistory;
    thread_local std::unordered_map<PS2Runtime *, uint32_t> g_guestExecutionDepths;

    void pushDispatchPc(uint32_t pc)
    {
        DispatchHistory &h = g_dispatchHistory;
        h.pcs[h.next] = pc;
        h.next = (h.next + 1u) % static_cast<uint32_t>(h.pcs.size());
        if (h.next == 0u)
        {
            h.wrapped = true;
        }
    }

    std::string formatDispatchHistory()
    {
        const DispatchHistory &h = g_dispatchHistory;
        const uint32_t count = h.wrapped ? static_cast<uint32_t>(h.pcs.size()) : h.next;
        if (count == 0u)
        {
            return "(empty)";
        }

        std::ostringstream oss;
        bool first = true;
        for (uint32_t i = 0u; i < count; ++i)
        {
            const uint32_t idx = (h.next + h.pcs.size() - count + i) % static_cast<uint32_t>(h.pcs.size());
            if (!first)
            {
                oss << " -> ";
            }
            first = false;
            oss << "0x" << std::hex << h.pcs[idx];
        }
        return oss.str();
    }

    uint32_t selectDispatchRecoveryPc(const PS2Runtime *runtime)
    {
        const DispatchHistory &h = g_dispatchHistory;
        const uint32_t count = h.wrapped ? static_cast<uint32_t>(h.pcs.size()) : h.next;
        if (count == 0u)
        {
            return 0u;
        }

        uint32_t firstHigh = 0u;
        for (uint32_t step = 1u; step <= count; ++step)
        {
            const uint32_t idx = (h.next + h.pcs.size() - step) % static_cast<uint32_t>(h.pcs.size());
            const uint32_t pc = h.pcs[idx];
            if (pc < 0x00100000u)
            {
                continue;
            }
            if (runtime && !runtime->hasFunction(pc))
            {
                continue;
            }

            if (firstHigh == 0u)
            {
                firstHigh = pc;
                continue;
            }

            return pc;
        }

        return firstHigh;
    }

    uint32_t selectExceptionVector(const R5900Context *ctx, bool tlbRefill)
    {
        if (ctx->cop0_status & COP0_STATUS_BEV)
        {
            return EXCEPTION_VECTOR_BOOT;
        }
        return tlbRefill ? EXCEPTION_VECTOR_TLB_REFILL : EXCEPTION_VECTOR_GENERAL;
    }

    void raiseCop0Exception(R5900Context *ctx, uint32_t exceptionCode, bool tlbRefill = false)
    {
        if (ctx->in_delay_slot)
        {
            ctx->cop0_epc = ctx->branch_pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~COP0_CAUSE_EXCCODE_MASK) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK) |
                              COP0_CAUSE_BD;
        }
        else
        {
            ctx->cop0_epc = ctx->pc;
            ctx->cop0_cause = (ctx->cop0_cause & ~(COP0_CAUSE_EXCCODE_MASK | COP0_CAUSE_BD)) |
                              ((exceptionCode << 2) & COP0_CAUSE_EXCCODE_MASK);
        }

        ctx->cop0_status |= COP0_STATUS_EXL;
        ctx->pc = selectExceptionVector(ctx, tlbRefill);
        ctx->in_delay_slot = false;
    }

    std::filesystem::path normalizeAbsolutePath(const std::filesystem::path &path)
    {
        if (path.empty())
        {
            return {};
        }

#if defined(PLATFORM_VITA)
        const std::string generic = path.generic_string();
        const std::size_t colon = generic.find(':');
        if (colon != std::string::npos && colon != 0u)
        {
            const std::size_t slash = generic.find_first_of("/\\");
            if (slash == std::string::npos || colon < slash)
            {
                return path.lexically_normal();
            }
        }
#endif

        std::error_code ec;
        const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
        if (ec)
        {
            return path.lexically_normal();
        }
        return absolute.lexically_normal();
    }

    PS2Runtime::IoPaths &runtimeIoPaths()
    {
        static PS2Runtime::IoPaths paths = []()
        {
            PS2Runtime::IoPaths defaults;
            std::error_code ec;
            const std::filesystem::path cwd = std::filesystem::current_path(ec);
            defaults.elfDirectory = ec ? std::filesystem::path(".") : cwd.lexically_normal();
            defaults.hostRoot = defaults.elfDirectory;
            defaults.cdRoot = defaults.elfDirectory;
            defaults.mcRoot = defaults.elfDirectory / "mc0";
            return defaults;
        }();

        return paths;
    }

    uint32_t readGuestU32Wrapped(const uint8_t *rdram, uint32_t addr)
    {
        if (!rdram)
        {
            return 0;
        }

        uint32_t value = 0;
        value |= static_cast<uint32_t>(rdram[(addr + 0u) & PS2_RAM_MASK]) << 0;
        value |= static_cast<uint32_t>(rdram[(addr + 1u) & PS2_RAM_MASK]) << 8;
        value |= static_cast<uint32_t>(rdram[(addr + 2u) & PS2_RAM_MASK]) << 16;
        value |= static_cast<uint32_t>(rdram[(addr + 3u) & PS2_RAM_MASK]) << 24;
        return value;
    }

    uint64_t readGuestU64Wrapped(const uint8_t *rdram, uint32_t addr)
    {
        const uint64_t lo = readGuestU32Wrapped(rdram, addr);
        const uint64_t hi = readGuestU32Wrapped(rdram, addr + 4u);
        return lo | (hi << 32);
    }

    uint32_t selectStackRecoveryPc(const uint8_t *rdram, const R5900Context *ctx, const PS2Runtime *runtime)
    {
        if (!rdram || !ctx || !runtime)
        {
            return 0u;
        }

        const uint32_t sp = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0));
        constexpr uint32_t kScanBytes = 0x200u;

        for (uint32_t offset = 0u; offset < kScanBytes; offset += 8u)
        {
            const uint32_t slotAddr = sp + offset;
            const uint32_t ra32 = static_cast<uint32_t>(readGuestU64Wrapped(rdram, slotAddr));
            if (ra32 < 0x00100000u)
            {
                continue;
            }
            if (!runtime->hasFunction(ra32))
            {
                continue;
            }
            return ra32;
        }

        for (uint32_t offset = 0u; offset < kScanBytes; offset += 4u)
        {
            const uint32_t slotAddr = sp + offset;
            const uint32_t ra32 = readGuestU32Wrapped(rdram, slotAddr);
            if (ra32 < 0x00100000u)
            {
                continue;
            }
            if (!runtime->hasFunction(ra32))
            {
                continue;
            }
            return ra32;
        }

        return 0u;
    }

    std::string readGuestPrintableString(const uint8_t *rdram, uint32_t addr, size_t maxLen)
    {
        std::string out;
        if (!rdram || maxLen == 0)
        {
            return out;
        }

        out.reserve(std::min<size_t>(maxLen, 64));
        for (size_t i = 0; i < maxLen; ++i)
        {
            const char ch = static_cast<char>(rdram[(addr + static_cast<uint32_t>(i)) & PS2_RAM_MASK]);
            if (ch == '\0')
            {
                break;
            }
            if (ch >= 0x20 && ch < 0x7F)
            {
                out.push_back(ch);
            }
            else
            {
                out.push_back('.');
            }
        }
        return out;
    }
}

PS2Runtime::GuestExecutionScope::GuestExecutionScope(PS2Runtime *runtime) noexcept
    : m_runtime(runtime)
{
    if (m_runtime)
    {
        m_runtime->enterGuestExecution();
    }
}

PS2Runtime::GuestExecutionScope::~GuestExecutionScope()
{
    if (m_runtime)
    {
        m_runtime->leaveGuestExecution();
    }
}

PS2Runtime::GuestExecutionReleaseScope::GuestExecutionReleaseScope(PS2Runtime *runtime) noexcept
    : m_runtime(runtime)
{
    if (m_runtime)
    {
        m_depth = m_runtime->releaseGuestExecution();
    }
}

PS2Runtime::GuestExecutionReleaseScope::~GuestExecutionReleaseScope()
{
    if (m_runtime && m_depth != 0u)
    {
        m_runtime->reacquireGuestExecution(m_depth);
    }
}

// Append beside g_guestExecutionDepths in the runtime implementation.
// This observes the current thread's actual held GuestExecutionScope.
uint32_t ps2ActualGuestExecutionDepth(PS2Runtime* runtime)noexcept {
    const auto found=g_guestExecutionDepths.find(runtime);
    return found==g_guestExecutionDepths.end()?0u:found->second;
}

// Implementation-only isolated fixture inspection, no public/PCH layout.
uint32_t ps2ResidentWaitFixtureGuestDepth(PS2Runtime* runtime) {
    const char* value=std::getenv("REO_RESIDENT_WAIT_TEST");
    if(!value || std::strcmp(value,"1"))throw std::logic_error("Guest depth inspection is unavailable in production");
    const auto found=g_guestExecutionDepths.find(runtime);
    return found==g_guestExecutionDepths.end()?0u:found->second;
}

std::atomic<uint32_t> g_presentRunHist[8]; // [present] heartbeat (see UploadFrame)
std::atomic<uint32_t> g_modalPresents{0u}; // frames drawn from the Win32 modal timer (D42)
std::atomic<int64_t> g_lastSwapUs{0}; // [present] log: duration of the last EndDrawing (swap)

static void UploadFrame(Texture2D &tex, PS2Runtime *rt, uint32_t &outWidth, uint32_t &outHeight)
{
    // If the hardware bridge provides a rendered framebuffer, use it
    if (rt->hwBridgeVt().getFramebuffer)
    {
        int fbW = 0, fbH = 0;
        const uint32_t *fb = rt->hwBridgeVt().getFramebuffer(&fbW, &fbH, rt->m_hwBridgeVt.user);
        if (fb && fbW > 0 && fbH > 0)
        {
            int copyW = std::min(fbW, (int)FB_WIDTH);
            int copyH = std::min(fbH, (int)FB_HEIGHT);
            std::vector<uint8_t> scratch(FB_WIDTH * FB_HEIGHT * 4, 0);
            for (int y = 0; y < copyH; ++y)
            {
                std::memcpy(&scratch[y * FB_WIDTH * 4], &fb[y * fbW], copyW * 4);
            }
            UpdateTexture(tex, scratch.data());
            outWidth = copyW;
            outHeight = copyH;
            return;
        }
    }

    static uint64_t s_lastPresentationTick = std::numeric_limits<uint64_t>::max();
    static bool s_hasLatchedInitialFrame = false;
    static uint32_t s_lastDisplayFbp = std::numeric_limits<uint32_t>::max();
    static uint32_t s_lastSourceFbp = std::numeric_limits<uint32_t>::max();
    static bool s_lastPreferred = false;
    static uint32_t s_lastWidth = 0u;
    static uint32_t s_lastHeight = 0u;

    const uint64_t currentTick = ps2_syscalls::GetCurrentVSyncTick();
    static uint64_t s_lastVblankSeq = ~0ull;
    if (!s_hasLatchedInitialFrame || currentTick != s_lastPresentationTick || ps2GsVblankSeq() != s_lastVblankSeq)
    {
        rt->gs().latchHostPresentationFrame();
        s_lastPresentationTick = currentTick;
        s_lastVblankSeq = ps2GsVblankSeq();
        s_hasLatchedInitialFrame = true;
    }

    std::vector<uint8_t> scratch;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    bool usedPreferredDisplaySource = false;
    if (!rt->gs().copyLatchedHostPresentationFrame(scratch,
                                                   width,
                                                   height,
                                                   &displayFbp,
                                                   &sourceFbp,
                                                   &usedPreferredDisplaySource))
    {
        Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, BLACK); // no frame latched yet (was MAGENTA: purple first frame)
        UpdateTexture(tex, blank.data);
        UnloadImage(blank);
        outWidth = FB_WIDTH;
        outHeight = DEFAULT_DISPLAY_HEIGHT;
        return;
    }

    PS2_IF_AGRESSIVE_LOGS({
        static uint32_t s_uploadDebugCount = 0u;
        if (s_uploadDebugCount < 128u ||
            displayFbp != s_lastDisplayFbp ||
            sourceFbp != s_lastSourceFbp ||
            usedPreferredDisplaySource != s_lastPreferred ||
            width != s_lastWidth ||
            height != s_lastHeight)
        {
            std::cout << "[frame:upload] idx=" << s_uploadDebugCount
                      << " tick=" << currentTick
                      << " displayFbp=" << displayFbp
                      << " sourceFbp=" << sourceFbp
                      << " size=" << width << "x" << height
                      << " preferred=" << static_cast<uint32_t>(usedPreferredDisplaySource ? 1u : 0u)
                      << std::endl;
        }
        static uint32_t s_probeDebugCount = 0u;
        if (s_probeDebugCount < 32u ||
            displayFbp != s_lastDisplayFbp ||
            sourceFbp != s_lastSourceFbp ||
            usedPreferredDisplaySource != s_lastPreferred)
        {
            std::cout << "[frame:probe] idx=" << s_probeDebugCount
                      << " tick=" << currentTick
                      << " displayFbp=" << displayFbp
                      << " sourceFbp=" << sourceFbp
                      << " preferred=" << static_cast<uint32_t>(usedPreferredDisplaySource ? 1u : 0u);
            for (const auto &probe : kGhostProbePoints)
            {
                if (probe.x >= width || probe.y >= height)
                {
                    continue;
                }

                const uint32_t pixel = sampleHostFramePixel(scratch, width, height, probe.x, probe.y);
                std::cout << " host[" << probe.x << "," << probe.y << "]=0x"
                          << std::hex << pixel << std::dec;
            }
            std::cout << std::endl;
            ++s_probeDebugCount;
        }
        ++s_uploadDebugCount;
    });
    s_lastDisplayFbp = displayFbp;
    s_lastSourceFbp = sourceFbp;
    s_lastPreferred = usedPreferredDisplaySource;
    s_lastWidth = width;
    s_lastHeight = height;

    std::vector<uint8_t> uploadBuffer(DEFAULT_FB_SIZE, 0u);
    if (!scratch.empty() && width != 0u && height != 0u)
    {
        const uint32_t copyWidth = std::min<uint32_t>(width, FB_WIDTH);
        const uint32_t copyHeight = std::min<uint32_t>(height, FB_HEIGHT);
        const size_t srcRowBytes = static_cast<size_t>(width) * 4u;
        const size_t dstRowBytes = static_cast<size_t>(FB_WIDTH) * 4u;
        const size_t copyRowBytes = static_cast<size_t>(copyWidth) * 4u;
        for (uint32_t y = 0; y < copyHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * srcRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * dstRowBytes;
            if (srcOffset + copyRowBytes > scratch.size() ||
                dstOffset + copyRowBytes > uploadBuffer.size())
            {
                break;
            }
            std::memcpy(uploadBuffer.data() + dstOffset, scratch.data() + srcOffset, copyRowBytes);
        }
    }

    {
        // Deinterlace (D41): with SMODE2.INT the game alternates field content every vblank
        // (half-line offsets, per-field effects, flashing text). A TV integrates consecutive
        // fields; REO_DEINTERLACE=1 presents the average of this and the previous field.
        // Opt-in: the field alternation users saw was a present race (D41, fixed by taking
        // the display snapshot after the VBLANK handler's flip); blending would only grey
        // out genuine 60 Hz effects.
        static const bool s_deinterlace = []() {
            const char *e = std::getenv("REO_DEINTERLACE");
            return e && e[0] == '1';
        }();
        static std::vector<uint8_t> s_prevField;
        const bool interlaced = (gsPrivLoad(rt->memory().gs().smode2) & 1ull) != 0ull;
        if (s_deinterlace && interlaced && s_prevField.size() == uploadBuffer.size())
        {
            for (size_t i = 0; i < uploadBuffer.size(); ++i)
            {
                const uint8_t cur = uploadBuffer[i];
                uploadBuffer[i] = static_cast<uint8_t>((cur + s_prevField[i] + 1u) >> 1);
                s_prevField[i] = cur;
            }
        }
        else
        {
            s_prevField = uploadBuffer;
        }
    }
    UpdateTexture(tex, uploadBuffer.data());
    {
        // [present] heartbeat: how many window frames each distinct image stayed on screen
        // (a 29.97 fps movie on a 60 Hz present should be all 2s; 1s/3s are stutter).
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < scratch.size(); i += 4093u)
            h = (h ^ scratch[i]) * 1099511628211ull;
        // REO_PRESENT_DUMP_AT=<host s>: dump presented frames for field/flip inspection.
        // REO_PRESENT_DUMP_COUNT optionally extends the default four-frame burst (0..600).
        // A JSONL sidecar records the host capture time and observed scanout state. The
        // sequence is observed here, not a claim that it identifies the exact VRAM latch.
        {
            static const double s_dumpAt = []() {
                const char *e = std::getenv("REO_PRESENT_DUMP_AT");
                return e ? std::atof(e) : -1.0;
            }();
            static const int s_dumpCount = []() {
                const char *e = std::getenv("REO_PRESENT_DUMP_COUNT");
                return e ? std::clamp(std::atoi(e), 0, 600) : 4;
            }();
            static const auto s_start = std::chrono::steady_clock::now();
            static int s_dumped = 0;
            if (s_dumpAt >= 0.0 && s_dumped < s_dumpCount &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - s_start).count() >= s_dumpAt)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "present_%d.bmp", s_dumped);
                const auto captureTime = std::chrono::steady_clock::now();
                const auto captureNs = std::chrono::duration_cast<std::chrono::nanoseconds>(captureTime.time_since_epoch()).count();
                const uint64_t captureTick = ps2_syscalls::GetCurrentVSyncTick();
                const uint64_t observedSeq = ps2GsVblankSeq();
                if (FILE *f = std::fopen(name, "wb"))
                {
                    const uint32_t rowBytes = width * 4u, dataBytes = rowBytes * height;
                    uint8_t hdr[54] = {'B', 'M'};
                    auto put32 = [&](int o, uint32_t v) { std::memcpy(hdr + o, &v, 4); };
                    put32(2, 54u + dataBytes); put32(10, 54); put32(14, 40); put32(18, width);
                    put32(22, static_cast<uint32_t>(-static_cast<int32_t>(height)));
                    hdr[26] = 1; hdr[28] = 32; put32(34, dataBytes);
                    std::fwrite(hdr, 1, 54, f);
                    // Write whole rows: per-pixel fwrite substantially distorts a burst.
                    std::vector<uint8_t> bgraRow(rowBytes);
                    for (uint32_t y = 0; y < height; ++y)
                    {
                        for (uint32_t x = 0; x < width; ++x)
                        {
                            const uint8_t *px = scratch.data() + (static_cast<size_t>(y) * width + x) * 4u;
                            const size_t off = static_cast<size_t>(x) * 4u;
                            bgraRow[off] = px[2]; bgraRow[off + 1u] = px[1];
                            bgraRow[off + 2u] = px[0]; bgraRow[off + 3u] = 255u;
                        }
                        std::fwrite(bgraRow.data(), 1, rowBytes, f);
                    }
                    std::fclose(f);
                }
                if (FILE *metadata = std::fopen("present_dump.jsonl", "ab"))
                {
                    std::fprintf(metadata,
                                 "{\"image\":\"%s\",\"ns\":%lld,\"elapsed\":%.6f,\"tick\":%llu,\"observed_seq\":%llu,\"frame_tick\":%llu,\"width\":%u,\"height\":%u,\"fbp\":%u,\"src\":%u,\"preferred\":%d}\n",
                                 name, static_cast<long long>(captureNs), std::chrono::duration<double>(captureTime - s_start).count(),
                                 static_cast<unsigned long long>(captureTick), static_cast<unsigned long long>(observedSeq),
                                 static_cast<unsigned long long>(ps2GsCopiedFrameTick()),
                                 width, height, displayFbp, sourceFbp, usedPreferredDisplaySource ? 1 : 0);
                    std::fclose(metadata);
                }
                std::fprintf(stderr, "[present-dump] %s %ux%u tick=%llu displayFbp=%u sourceFbp=%u preferred=%d\n", name, width, height,
                             static_cast<unsigned long long>(ps2_syscalls::GetCurrentVSyncTick()), displayFbp, sourceFbp,
                             usedPreferredDisplaySource ? 1 : 0);
                ++s_dumped;
            }
        }
        // REO_PRESENT_LOG=<from s>,<to s>: one line per present (tick, buffers, brightness,
        // hash) to find single-frame flicker at transitions (D44).
        {
            static double s_logFrom = -1.0, s_logTo = -1.0;
            static bool s_parsed = false;
            if (!s_parsed)
            {
                s_parsed = true;
                if (const char *e = std::getenv("REO_PRESENT_LOG"))
                    std::sscanf(e, "%lf,%lf", &s_logFrom, &s_logTo);
            }
            static const auto s_t0 = std::chrono::steady_clock::now();
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - s_t0).count();
            if (s_logFrom >= 0.0 && t >= s_logFrom && t <= s_logTo)
            {
                uint64_t sum = 0;
                uint64_t hh = 1469598103934665603ull;
                for (size_t i = 0; i + 3 < scratch.size(); i += 4u * 7u)
                {
                    sum += scratch[i] + scratch[i + 1] + scratch[i + 2];
                    hh = (hh ^ scratch[i] ^ (scratch[i + 1] << 8) ^ (scratch[i + 2] << 16)) * 1099511628211ull;
                }
                const size_t n = std::max<size_t>(1, scratch.size() / (4u * 7u));
                static uint32_t s_lastPkts = 0, s_lastPrims = 0;
                const uint32_t pkts = ps2GsDebugGifPackets(), prims = ps2GsDebugVertexKicks();
                std::fprintf(stderr, "[present-gs] dpkts=%u dprims=%u\n", pkts - s_lastPkts, prims - s_lastPrims);
                s_lastPkts = pkts;
                s_lastPrims = prims;
                std::fprintf(stderr, "[present] seq=%llu swapus=%lld t=%.3f tick=%llu frame_tick=%llu fbp=%u src=%u pref=%d %ux%u luma=%llu hash=%08llx\n",
                             static_cast<unsigned long long>(ps2GsVblankSeq()), static_cast<long long>(g_lastSwapUs.load()), t,
                             static_cast<unsigned long long>(ps2_syscalls::GetCurrentVSyncTick()),
                             static_cast<unsigned long long>(ps2GsCopiedFrameTick()), displayFbp, sourceFbp,
                             usedPreferredDisplaySource ? 1 : 0, width, height,
                             static_cast<unsigned long long>(sum / (3u * n)), static_cast<unsigned long long>(hh & 0xFFFFFFFFull));
            }
        }
        static uint64_t s_lastHash = 0;
        static uint32_t s_run = 0;
        if (h == s_lastHash)
            ++s_run;
        else
        {
            if (s_run >= 1u)
                g_presentRunHist[std::min<uint32_t>(s_run, 7u)].fetch_add(1u, std::memory_order_relaxed);
            s_lastHash = h;
            s_run = 1u;
        }
    }
    outWidth = width;
    outHeight = height;
}

PS2Runtime::PS2Runtime()
{
    ps2_sched::g_shutdown.store(false, std::memory_order_release);
    std::memset(&m_cpuContext, 0, sizeof(m_cpuContext));

    // R0 is always zero in MIPS
    m_cpuContext.r[0] = _mm_set1_epi32(0);

    // VU0 VF00 is a hardware constant (0, 0, 0, 1), not an all-zero vector.
    m_cpuContext.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);

    // Stack pointer (SP) and global pointer (GP) will be set by the loaded ELF

    m_functionTable.clear();

    m_loadedModules.clear();
    m_guestHeapBlocks.clear();
    m_guestHeapBase = kGuestHeapDefaultBase;
    m_guestHeapEnd = kGuestHeapDefaultBase;
    m_guestHeapLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    m_guestHeapSuggestedBase = kGuestHeapDefaultBase;
    m_guestHeapConfigured = false;
    m_asyncCallbackStackFloor = kAsyncCallbackStackFloor;
    m_asyncCallbackStackTop = kAsyncCallbackStackTop;
    reo_parent_natural::registerActualRuntimeContextStorage(*this);
    try{reo_parent_natural::registerActualPreEntryControlRuntime(*this);}
    catch(...){reo_parent_natural::beginActualRuntimeContextStop(*this);reo_parent_natural::finishActualRuntimeContextStopAfterGsJoin(*this);throw;}
}

PS2Runtime::~PS2Runtime()
{
    // Keep this outside the legacy cleanup catch: failed stopping/joining is
    // fail-closed, never permission to destroy memory still owned by a worker.
    if (!externalWorkerResetAllowed())
    {
        try { requestStop(); }
        catch (...) { std::terminate(); }
        joinExternalWorkersOrTerminate();
    }
    try
    {
        requestStop();
        reo_parent_natural::beginActualRuntimeContextStop(*this);
        reo_parent_natural::stopActualPreEntryControlRuntime(*this);
        ps2_syscalls::joinInterruptWorker();
        ps2_syscalls::joinAllGuestHostThreads();
        reo_async_vif::shutdown(m_memory);
        ps2GsJoinWorker();
        ps2GsJoinRasterWorkers();
        reo_native_movie::releaseImageProviderAfterGsJoin(*this);
        reo_resident_live::releaseAfterGsStop(m_memory);
        reo_parent_natural::finishActualRuntimeContextStopAfterGsJoin(*this);
        ps2_syscalls::finishRuntimeStop();
        ps2_cri_audio::shutdown();
#if defined(PLATFORM_VITA)
        m_audioBackend.stopAll();
        m_audioBackend.setAudioReady(false);
#else
        if (IsAudioDeviceReady())
        {
            CloseAudioDevice();
            m_audioBackend.setAudioReady(false);
        }
#endif
        if (IsWindowReady())
        {
            reo_gpu_present::publishTarget({});
            CloseWindow();
        }

        m_loadedModules.clear();

        m_functionTable.clear();
    }
    catch (const std::exception &e)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "[~PS2Runtime] cleanup exception: unknown" << std::endl;
    }
}

bool PS2Runtime::syncCoreSubsystems()
{
    uint8_t *const rdram = m_memory.getRDRAM();
    uint8_t *const gsVram = m_memory.getGSVRAM();
    if (!rdram || !gsVram)
    {
        return false;
    }

    if (m_boundRdram == rdram && m_boundGSVram == gsVram)
    {
        return true;
    }

    reo_async_vif::drain(m_memory);
    reo_resident_live::beforeColdReset(m_memory);
    m_gs.init(gsVram, static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &m_memory.gs());
    m_gifArbiter.setProcessPacketFn([this](const uint8_t *data, uint32_t size)
                                    { m_gs.processGIFPacket(data, size); });
    m_memory.setGifArbiter(&m_gifArbiter);
    reo_native_movie::bindImageArbiter(*this,m_memory,m_gifArbiter);
    m_memory.setVu1MscalCallback([this](uint32_t startPC, uint32_t itop)
                                 {
                                     // The live architectural state is passed so the
                                     // CPU->GPU import and the GPU->CPU restore use the
                                     // current interpreter carry, never the stale
                                     // bindCold() boot snapshot.
                                     if(reo_resident_live::launch(m_memory,m_vu1.state(),false,startPC,itop))return;
                                     const auto proofCapture=reo_gpu_resume_observer::begin(m_memory.getVU1Code(),m_memory.getVU1Data(),
                                         &m_vu1.state(),sizeof(m_vu1.state()),startPC,m_memory.vif1_regs.top,itop,false,
                                         &m_memory.vif1_regs,sizeof(m_memory.vif1_regs));
                                     reo_gpu_fresh_observer::record(m_memory.getVU1Code(),m_memory.getVU1Data(),
                                         &m_vu1.state(),sizeof(m_vu1.state()),startPC,m_memory.vif1_regs.top,itop);
                                     if (vif_launch_overhead::active()) {
                                         vif_launch_overhead::LaunchScope launch(&m_memory, m_memory.getVU1Code(),
                                             PS2_VU1_CODE_SIZE, startPC, 65536, itop);
                                         m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                             m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                             m_gs, &m_memory, startPC, itop, 65536);
                                         launch.returned = true;
                                     } else {
                                         m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                             m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                             m_gs, &m_memory, startPC, itop, 65536);
                                     }
                                     reo_gpu_resume_observer::finish(proofCapture,m_memory.getVU1Code(),m_memory.getVU1Data(),
                                         &m_vu1.state(),sizeof(m_vu1.state()),&m_memory.vif1_regs,sizeof(m_memory.vif1_regs));
                                 });
    m_memory.setVu1MscntCallback([this](uint32_t itop)
                                 {
                                     // GPU continuation uses its resident PC, never stale m_vu1.state().pc.
                                     // A CPU fallback continuation first gets the GPU-exported state
                                     // restored into m_vu1 through the same live reference.
                                     if(reo_resident_live::launch(m_memory,m_vu1.state(),true,0,itop))return;
                                     const auto proofCapture=reo_gpu_resume_observer::begin(m_memory.getVU1Code(),m_memory.getVU1Data(),
                                         &m_vu1.state(),sizeof(m_vu1.state()),m_vu1.state().pc,m_memory.vif1_regs.top,itop,true,
                                         &m_memory.vif1_regs,sizeof(m_memory.vif1_regs));
                                     if (vif_launch_overhead::active()) {
                                         vif_launch_overhead::LaunchScope launch(&m_memory, m_memory.getVU1Code(),
                                             PS2_VU1_CODE_SIZE, m_vu1.state().pc, 65536, itop);
                                         m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                             m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                             m_gs, &m_memory, itop, 65536);
                                         launch.returned = true;
                                     } else {
                                         m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
                                             m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
                                             m_gs, &m_memory, itop, 65536);
                                     }
                                     reo_gpu_resume_observer::finish(proofCapture,m_memory.getVU1Code(),m_memory.getVU1Data(),
                                         &m_vu1.state(),sizeof(m_vu1.state()),&m_memory.vif1_regs,sizeof(m_memory.vif1_regs));
                                 });
    m_iop.init(rdram);
    m_iop.reset();
    m_vu1.reset();
    reo_async_vif::attach(m_memory,this);
    reo_resident_live::attachWaitRuntime(m_memory,this);
    reo_resident_live::bindCold(m_memory,m_gifArbiter,m_vu1.state());

    m_boundRdram = rdram;
    m_boundGSVram = gsVram;
    return true;
}

void PS2Runtime::replayResidentLaunch(const reo_resident_live::RetainedLaunchFailure &retained,
                                      reo_resident_live::ReplayLaunchDiagnostic &diag)
{
    // Exactly-once CPU replay of a verifier-refused launch's program body.
    // The retained snapshot is the owner's PRE-dispatch device bank capture
    // (memcpy ABI identical to the import/export handoff state), so restoring
    // it reproduces exactly the interpreter state the refused kernel was
    // recorded to consume. The program then runs through the same
    // execute/resume calls the MSCAL/MSCNT CPU fallback uses.
    //
    // Recovery is bound to the rejected launch's exact image: the owner
    // recorded the certified image's FNV-1a digest at enqueue, so the live
    // VU code bank must digest-match before the replay runs. A mismatch
    // (a different image was uploaded in between) is a strict stop — the
    // replay never runs against "whichever image is uploaded now".
    static_assert(PS2_VU1_CODE_SIZE == reo_resident_live::CodeBytes,
                  "VU1 code bank size must match the certified image size");
    const uint8_t* codeBank = m_memory.getVU1Code();
    if (codeBank)
    {
        uint64_t live = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < reo_resident_live::CodeBytes; ++i)
        { live ^= codeBank[i]; live *= 0x100000001b3ull; }
        if (retained.imageDigest && live != retained.imageDigest)
            throw std::runtime_error("Resident replay image digest mismatch: "
                                     "the live VU code bank is not the refused launch's certified image");
    }
    std::memcpy(&m_vu1.state(), retained.state.data(), retained.state.size());
    std::memcpy(m_memory.getVU1Data(), retained.data.data(), retained.data.size());
    // Restore the launch-time VIF controls (ROW/COL/cycle/mode/mask, the
    // owner's retained 48-byte controls block) so the replayed body runs with
    // the same VIF control state the refused kernel was dispatched under —
    // not only the VU registers and data bank.
    {
        auto& regs = m_memory.vif1_regs;
        std::memcpy(regs.row, retained.controls.data(), 16);
        std::memcpy(regs.col, retained.controls.data() + 16, 16);
        std::memcpy(&regs.cycle, retained.controls.data() + 32, 4);
        std::memcpy(&regs.mode, retained.controls.data() + 36, 4);
        std::memcpy(&regs.mask, retained.controls.data() + 40, 4);
    }
    // The CPU interpreter's XTOP instruction reads m_memory.vif1_regs.top
    // (the VIF parser's chronological TOP), but the kernel that was refused
    // dispatched against the launch's recorded TOP (retained.push[2]): if the
    // VIF parser has advanced since dispatch, a replay that reads the live
    // parser TOP would consume from the wrong input address. Restore the
    // launch's TOP — and TOPS (the queue-top register — same field in PS2
    // register layout) — for the duration of the replay, then unwind the
    // parser state so the chronology outside the replay is unchanged.
    const uint32_t savedTop = m_memory.vif1_regs.top;
    const uint32_t savedTops = m_memory.vif1_regs.tops;
    m_memory.vif1_regs.top = retained.push[2] & 1023u;
    m_memory.vif1_regs.tops = retained.push[2] & 1023u; // TOPS upper-bits cleared; the launch's tag window only
    reo_resident_live::armReplayCapture();
    const uint32_t operation = retained.push[4];
    if (operation == 0u)
    {
        // Fresh MSCAL: explicit start PC.
        m_vu1.execute(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
            m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
            m_gs, &m_memory, retained.push[0], retained.push[3] & 1023u, 65536);
    }
    else
    {
        // MSCNT continuation: resumes from the restored resident PC.
        m_vu1.resume(m_memory.getVU1Code(), PS2_VU1_CODE_SIZE,
            m_memory.getVU1Data(), PS2_VU1_DATA_SIZE,
            m_gs, &m_memory, retained.push[3] & 1023u, 65536);
    }
    reo_resident_live::sampleReplayCapture(diag);
    diag.armed = retained.available;
    // Unwind the parser state to its pre-replay chronology so future
    // guest-side UNPACKs / MSCNTs see the unchanged TOP/TOPS state. The
    // interpreter may have mutated them during ITS XTOP/MTC0/-equivalent
    // instructions; saving-and-restoring is the only safe way to keep the
    // replay's VIF timeline local.
    m_memory.vif1_regs.top = savedTop;
    m_memory.vif1_regs.tops = savedTops;
}

bool PS2Runtime::initialize(const char *title, size_t ramBackingBytes)
{
    // The SDK has one process GS/backing geometry. A foreign initializer must
    // not replace global RAM geometry before it reaches GS::init's guard.
    auto profileControl=gs_backend_bridge::acquireGlobalGsControlV1();
    if(profileControl.status!=gs_backend_bridge::SoundRamProfileStatusV1::ok)return false;
    if (!externalWorkerResetAllowed()) return false;
    try
    {
        if (!m_memory.initialize(ramBackingBytes))
        {
            std::cerr << "Failed to initialize PS2 memory" << std::endl;
            return false;
        }

        if (!syncCoreSubsystems())
        {
            std::cerr << "Failed to bind runtime core subsystems" << std::endl;
            return false;
        }

#if defined(PLATFORM_VITA)
        InitWindow(HOST_WINDOW_WIDTH, HOST_WINDOW_HEIGHT, title); // raylib vita does not support audio
#else
        // REO_HEADLESS: skip GL window/audio entirely so the runtime can
        // execute game logic when no display is available (remote/asleep
        // monitor). The GS rasterizer renders to an in-memory framebuffer;
        // only final presentation needs GL. Set env REO_HEADLESS to enable.
        if (std::getenv("REO_HEADLESS"))
        {
            std::cerr << "[REO_HEADLESS] Skipping GL window init (logic-only mode)" << std::endl;
        }
        else
        {
            SetConfigFlags(FLAG_WINDOW_RESIZABLE);
            const char *panelEnv = std::getenv("REO_DEBUG_PANEL");
            const bool panel = !reo_gpu_present::requested() && !(panelEnv && panelEnv[0] == '0');
#ifdef __APPLE__
            auto dimension = [](const char* name, int fallback) {
                const char* value = std::getenv(name);
                if (!value) return fallback;
                char* end = nullptr;
                const long parsed = std::strtol(value, &end, 10);
                return end != value && !*end && parsed >= 256 && parsed <= 7680 ? int(parsed) : fallback;
            };
            InitWindow(dimension("REO_WINDOW_WIDTH", HOST_WINDOW_WIDTH) + (panel ? kDebugPanelWidth : 0),
                       dimension("REO_WINDOW_HEIGHT", HOST_WINDOW_HEIGHT), title);
            const char* full = std::getenv("REO_FULLSCREEN");
            // Native macOS fullscreen: the window gets its own Space, as other Mac games do.
            if (full && *full == '1') reoMacNativeFullscreen();
            else reoMacActivate(GetWindowHandle());
#else
            InitWindow(HOST_WINDOW_WIDTH + (panel ? kDebugPanelWidth : 0), HOST_WINDOW_HEIGHT, title);
#endif
            SetExitKey(KEY_NULL); // Closing the OS window (including Alt+F4) owns exit.
            if (reo_gpu_present::requested())
            {
                const char* filter = std::getenv("REO_DISPLAY_FILTER");
                reo_gpu_present::publishTarget({reinterpret_cast<uintptr_t>(
                    ps2PresentationWindow(GetWindowHandle(), GetRenderWidth(), GetRenderHeight())),
                    uint32_t(GetRenderWidth()), uint32_t(GetRenderHeight()),
                    filter && std::strcmp(filter, "linear") == 0});
            }
            InitAudioDevice();
            m_audioBackend.setAudioReady(IsAudioDeviceReady());
            // Presentation is paced by the guest vsync clock in run() (one present per
            // vblank); raylib's own limiter beat against it and showed a movie frame for 1 or
            // 3 window frames about once a second (D40).
            SetTargetFPS(0);
        }
#endif

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed to initialize PS2 runtime: " << e.what() << std::endl;
    }
    catch (...)
    {
        std::cerr << "Failed to initialize PS2 runtime: unknown exception" << std::endl;
    }

    return false;
}

bool PS2Runtime::loadELF(const std::string &elfPath)
{
    if (!externalWorkerResetAllowed()) return false;
    configureIoPathsFromElf(elfPath);

    std::ifstream file(elfPath, std::ios::binary);
    if (!file)
    {
        std::cerr << "Failed to open ELF file: " << elfPath << std::endl;
        return false;
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < static_cast<std::streamoff>(sizeof(ElfHeader)))
    {
        std::cerr << "ELF file is too small: " << elfPath << std::endl;
        return false;
    }
    file.seekg(0, std::ios::beg);

    ElfHeader header{};
    if (!file.read(reinterpret_cast<char *>(&header), sizeof(header)))
    {
        std::cerr << "Failed to read ELF header from: " << elfPath << std::endl;
        return false;
    }

    if (header.magic != ELF_MAGIC)
    {
        std::cerr << "Invalid ELF magic number" << std::endl;
        return false;
    }

    if (header.elf_class != 1u || header.endianness != 1u)
    {
        std::cerr << "Unsupported ELF format (expected 32-bit little-endian)." << std::endl;
        return false;
    }

    if (header.machine != EM_MIPS || header.type != ET_EXEC)
    {
        std::cerr << "Not a MIPS executable ELF file" << std::endl;
        return false;
    }

    if (header.phnum != 0u && header.phentsize < sizeof(ProgramHeader))
    {
        std::cerr << "Unsupported ELF program-header entry size: " << header.phentsize << std::endl;
        return false;
    }

    const uint64_t programHeaderTableEnd =
        static_cast<uint64_t>(header.phoff) +
        static_cast<uint64_t>(header.phnum) * static_cast<uint64_t>(header.phentsize);
    if (programHeaderTableEnd > static_cast<uint64_t>(fileSize))
    {
        std::cerr << "ELF program-header table is out of range." << std::endl;
        return false;
    }

    m_cpuContext.pc = header.entry;
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);

    uint32_t maxLoadedRdramEnd = kGuestHeapDefaultBase;
    uint32_t moduleBase = std::numeric_limits<uint32_t>::max();
    uint32_t moduleEnd = 0u;
    bool loadedAnySegment = false;

    for (uint16_t i = 0; i < header.phnum; i++)
    {
        const uint64_t phOffset =
            static_cast<uint64_t>(header.phoff) +
            static_cast<uint64_t>(i) * static_cast<uint64_t>(header.phentsize);
        if (phOffset + sizeof(ProgramHeader) > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF program header " << i << " is out of range." << std::endl;
            return false;
        }

        ProgramHeader ph{};
        file.seekg(static_cast<std::streamoff>(phOffset), std::ios::beg);
        if (!file.read(reinterpret_cast<char *>(&ph), sizeof(ph)))
        {
            std::cerr << "Failed to read ELF program header " << i << std::endl;
            return false;
        }

        if (ph.type != PT_LOAD || ph.memsz == 0u)
        {
            continue;
        }

        if (ph.filesz > ph.memsz)
        {
            std::cerr << "ELF segment " << i << " has filesz > memsz." << std::endl;
            return false;
        }

        const uint64_t segmentFileEnd = static_cast<uint64_t>(ph.offset) + static_cast<uint64_t>(ph.filesz);
        if (segmentFileEnd > static_cast<uint64_t>(fileSize))
        {
            std::cerr << "ELF segment " << i << " exceeds file bounds." << std::endl;
            return false;
        }

        const bool scratch =
            ph.vaddr >= PS2_SCRATCHPAD_BASE &&
            ph.vaddr < (PS2_SCRATCHPAD_BASE + PS2_SCRATCHPAD_SIZE);

        uint32_t physAddr = 0u;
        try
        {
            physAddr = m_memory.translateAddress(ph.vaddr);
        }
        catch (const std::exception &e)
        {
            std::cerr << "Failed to translate ELF segment " << i
                      << " virtual address 0x" << std::hex << ph.vaddr
                      << std::dec << ": " << e.what() << std::endl;
            return false;
        }
        const uint64_t regionSize = scratch ? static_cast<uint64_t>(PS2_SCRATCHPAD_SIZE)
                                            : static_cast<uint64_t>(PS2_RAM_SIZE);
        const uint64_t segmentMemEnd = static_cast<uint64_t>(physAddr) + static_cast<uint64_t>(ph.memsz);
        if (segmentMemEnd > regionSize)
        {
            std::cerr << "ELF segment " << i << " exceeds "
                      << (scratch ? "scratchpad" : "RDRAM")
                      << " bounds (vaddr=0x" << std::hex << ph.vaddr
                      << " memsz=0x" << ph.memsz << std::dec << ")." << std::endl;
            return false;
        }

        uint8_t *destBase = scratch ? m_memory.getScratchpad() : m_memory.getRDRAM();
        if (!destBase)
        {
            std::cerr << "ELF segment " << i << " has no destination memory backing." << std::endl;
            return false;
        }

        uint8_t *dest = destBase + physAddr;
        if (ph.filesz > 0u)
        {
            file.seekg(static_cast<std::streamoff>(ph.offset), std::ios::beg);
            if (!file.read(reinterpret_cast<char *>(dest), ph.filesz))
            {
                std::cerr << "Failed to read ELF segment " << i << " payload." << std::endl;
                return false;
            }
        }

        if (ph.memsz > ph.filesz)
        {
            std::memset(dest + ph.filesz, 0, ph.memsz - ph.filesz);
        }

        RUNTIME_LOG("Loading segment: 0x" << std::hex << ph.vaddr
                                          << " - 0x" << (static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz))
                                          << " (filesz: 0x" << ph.filesz
                                          << ", memsz: 0x" << ph.memsz << ")"
                                          << std::dec << std::endl);

        if (!scratch)
        {
            maxLoadedRdramEnd = std::max(maxLoadedRdramEnd, static_cast<uint32_t>(segmentMemEnd));
        }

        if (ph.flags & 0x1u) // PF_X
        {
            const uint64_t execEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz);
            if (execEnd <= std::numeric_limits<uint32_t>::max())
            {
                m_memory.registerCodeRegion(ph.vaddr, static_cast<uint32_t>(execEnd));
            }
        }

        loadedAnySegment = true;
        moduleBase = std::min(moduleBase, ph.vaddr);
        const uint64_t segmentVirtualEnd = static_cast<uint64_t>(ph.vaddr) + static_cast<uint64_t>(ph.memsz);
        const uint32_t clampedVirtualEnd =
            (segmentVirtualEnd > std::numeric_limits<uint32_t>::max())
                ? std::numeric_limits<uint32_t>::max()
                : static_cast<uint32_t>(segmentVirtualEnd);
        moduleEnd = std::max(moduleEnd, clampedVirtualEnd);
    }

    if (!loadedAnySegment)
    {
        std::cerr << "ELF contains no loadable PT_LOAD segments." << std::endl;
        return false;
    }

    if (maxLoadedRdramEnd > PS2_RAM_SIZE)
    {
        maxLoadedRdramEnd = PS2_RAM_SIZE;
    }

    const uint32_t paddedEnd = (maxLoadedRdramEnd > (PS2_RAM_SIZE - kGuestHeapSafetyPad))
                                   ? PS2_RAM_SIZE
                                   : (maxLoadedRdramEnd + kGuestHeapSafetyPad);
    const uint32_t suggestedHeapBase = alignGuestHeapValue(paddedEnd, kGuestHeapDefaultAlignment);
    {
        std::lock_guard<std::mutex> lock(m_guestHeapMutex);
        if (!m_guestHeapConfigured)
        {
            const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
            m_guestHeapSuggestedBase = std::min(suggestedHeapBase, hardLimit);
            m_guestHeapBase = m_guestHeapSuggestedBase;
            m_guestHeapEnd = m_guestHeapSuggestedBase;
            m_guestHeapLimit = hardLimit;
        }
    }
    {
        std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
        m_asyncCallbackStackFloor = kAsyncCallbackStackFloor;
        m_asyncCallbackStackTop = kAsyncCallbackStackTop;
    }

    LoadedModule module;
    module.name = elfPath.substr(elfPath.find_last_of("/\\") + 1);
    module.baseAddress = (moduleBase == std::numeric_limits<uint32_t>::max()) ? 0x00100000u : moduleBase;
    module.size = (moduleEnd > module.baseAddress) ? static_cast<size_t>(moduleEnd - module.baseAddress) : 0u;
    module.active = true;

    m_loadedModules.push_back(module);

    ps2_game_overrides::applyMatching(*this, elfPath, m_cpuContext.pc);

    RUNTIME_LOG("ELF file loaded successfully. Entry point: 0x" << std::hex << m_cpuContext.pc << std::dec);
    return true;
}

const PS2Runtime::IoPaths &PS2Runtime::getIoPaths()
{
    return runtimeIoPaths();
}

void PS2Runtime::setIoPaths(const IoPaths &paths)
{
    IoPaths normalized = paths;
    normalized.elfPath = normalizeAbsolutePath(normalized.elfPath);
    normalized.elfDirectory = normalizeAbsolutePath(normalized.elfDirectory);
    normalized.hostRoot = normalizeAbsolutePath(normalized.hostRoot);
    normalized.cdRoot = normalizeAbsolutePath(normalized.cdRoot);
    normalized.mcRoot = normalizeAbsolutePath(normalized.mcRoot);
    normalized.cdImage = normalizeAbsolutePath(normalized.cdImage);

    if (normalized.elfDirectory.empty() && !normalized.elfPath.empty())
    {
        normalized.elfDirectory = normalized.elfPath.parent_path();
    }

    if (normalized.hostRoot.empty())
    {
        normalized.hostRoot = normalized.elfDirectory;
    }
    if (normalized.cdRoot.empty())
    {
        normalized.cdRoot = normalized.elfDirectory;
    }
    if (normalized.mcRoot.empty())
    {
        normalized.mcRoot = normalized.elfDirectory / "mc0";
    }

    runtimeIoPaths() = normalized;
}

void PS2Runtime::configureIoPathsFromElf(const std::string &elfPath)
{
    IoPaths paths = runtimeIoPaths();
    paths.elfPath = normalizeAbsolutePath(std::filesystem::path(elfPath));
    if (!paths.elfPath.empty())
    {
        paths.elfDirectory = paths.elfPath.parent_path();
    }

    if (!paths.elfDirectory.empty())
    {
        paths.hostRoot = paths.elfDirectory;
        paths.cdRoot = paths.elfDirectory;
        paths.mcRoot = paths.elfDirectory / "mc0";
    }

    setIoPaths(paths);
}

void PS2Runtime::registerFunction(uint32_t address, RecompiledFunction func)
{
    m_functionTable[address] = func;
}

void PS2Runtime::registerOverlayFunction(uint32_t base, uint32_t magic, uint32_t idOffset, uint32_t overlayId,
                                         uint32_t address, RecompiledFunction func)
{
    OverlaySlot *slot = nullptr;
    for (auto &s : m_overlaySlots)
    {
        if (s.base == base)
        {
            slot = &s;
            break;
        }
    }
    if (!slot)
    {
        m_overlaySlots.push_back(OverlaySlot{});
        slot = &m_overlaySlots.back();
        slot->base = base;
        slot->end = base;
        slot->magic = magic;
        slot->idOffset = idOffset;
    }
    if (address + 4u > slot->end)
        slot->end = address + 4u;
    slot->functions[(static_cast<uint64_t>(overlayId) << 32) | address] = func;
}

uint32_t ps2GsDebugGifPackets();
uint32_t ps2GsDebugVertexKicks();

// Host debug side panel (ps2_debug_panel.h). Kept out of PS2Runtime so its layout
// (compiled into every generated function) does not change.
static std::function<void(std::string &)> g_debugPanelProvider;

void ps2SetDebugPanelProvider(std::function<void(std::string &)> provider)
{
    g_debugPanelProvider = std::move(provider);
}

static void ps2DrawDebugPanel(PS2Runtime &rt, int x0, int width, uint32_t presentWidth, uint32_t presentHeight)
{
    std::string text;
    char line[160];
    auto add = [&](const char *fmt, auto... args)
    {
        std::snprintf(line, sizeof(line), fmt, args...);
        text += line;
        text += '\n';
    };
    add("FPS %d   vsync %llu", GetFPS(), static_cast<unsigned long long>(ps2_syscalls::GetCurrentVSyncTick()));
    add("dma %llu  gif %llu", static_cast<unsigned long long>(rt.memory().dmaStartCount()),
        static_cast<unsigned long long>(rt.memory().gifCopyCount()));
    add("gsPkts %u  prims %u", ps2GsDebugGifPackets(), ps2GsDebugVertexKicks());
    {
        auto& pr = rt.memory().gs();
        add("PMODE %04llx SMODE2 %llx", static_cast<unsigned long long>(gsPrivLoad(pr.pmode) & 0xFFFF),
            static_cast<unsigned long long>(gsPrivLoad(pr.smode2)));
        add("DISPFB1 %llx", static_cast<unsigned long long>(gsPrivLoad(pr.dispfb1)));
        add("DISPLAY1 %llx", static_cast<unsigned long long>(gsPrivLoad(pr.display1)));
    }
    add("present %ux%u", presentWidth, presentHeight);
    if (g_debugPanelProvider)
        g_debugPanelProvider(text);
    text += "\n[F1] hide panel";

    DrawRectangle(x0, 0, width, GetScreenHeight(), Color{24, 24, 32, 255});
    int y = 8;
    size_t start = 0;
    while (start <= text.size())
    {
        size_t end = text.find('\n', start);
        if (end == std::string::npos)
            end = text.size();
        const std::string l = text.substr(start, end - start);
        DrawText(l.c_str(), x0 + 8, y, 16, Color{200, 220, 200, 255});
        y += 19;
        start = end + 1;
    }
}

const PS2Runtime::RecompiledFunction *PS2Runtime::findOverlayFunction(uint32_t address) const
{
    if (m_overlaySlots.empty())
        return nullptr;
    const uint8_t *rdram = const_cast<PS2Memory &>(m_memory).getRDRAM();
    if (!rdram)
        return nullptr;
    for (const auto &s : m_overlaySlots)
    {
        if (address < s.base || address >= s.end)
            continue;
        uint32_t magic = 0, id = 0;
        std::memcpy(&magic, rdram + (s.base & PS2_RAM_MASK), 4);
        if (magic != s.magic)
            continue;
        std::memcpy(&id, rdram + ((s.base + s.idOffset) & PS2_RAM_MASK), 4);
        auto it = s.functions.find((static_cast<uint64_t>(id) << 32) | address);
        if (it != s.functions.end())
            return &it->second;
        // Slot ranges can overlap (a large overlay at one base covers another base);
        // keep looking: the address may belong to the overlay resident in a later slot.
    }
    return nullptr;
}

bool PS2Runtime::hasFunction(uint32_t address) const
{
    if (findOverlayFunction(address))
        return true;
    auto it = m_functionTable.find(address);
    if (it != m_functionTable.end())
    {
        return true;
    }

    return false;
}

PS2Runtime::RecompiledFunction PS2Runtime::lookupFunction(uint32_t address)
{
    pushDispatchPc(address);

    if (const RecompiledFunction *ovl = findOverlayFunction(address))
        return *ovl;

    auto it = m_functionTable.find(address);
    if (it != m_functionTable.end())
    {
        return it->second;
    }

    std::cerr << "Warning: Function at address 0x" << std::hex << address << std::dec << " not found" << std::endl;

    static RecompiledFunction defaultFunction = [](uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t ra = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0)) : 0u;
        const uint32_t sp = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)) : 0u;
        const uint32_t gp = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[28], 0)) : 0u;
        const uint32_t a0 = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[4], 0)) : 0u;
        const uint32_t a1 = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[5], 0)) : 0u;
        const uint32_t v0 = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[2], 0)) : 0u;
        const uint32_t v1 = ctx ? static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0)) : 0u;

        if (ctx && runtime)
        {
            thread_local uint32_t s_recoverCount = 0u;
            thread_local bool s_loggedContext = false;
            const uint32_t pc = ctx->pc;
            const bool hasPcFunction = runtime->hasFunction(pc);

            if (!hasPcFunction && s_recoverCount < 8192u)
            {
                if (!s_loggedContext)
                {
                    std::ostringstream stackDump;
                    if (rdram)
                    {
                        stackDump << " [stack]";
                        for (uint32_t off = 0u; off < 0x40u; off += 4u)
                        {
                            const uint32_t slot = readGuestU32Wrapped(rdram, sp + off);
                            stackDump << " +" << std::hex << off << "=0x" << slot;
                        }
                    }
                    std::cerr << "[dispatch:first-bad-pc] bad=0x" << std::hex << pc
                              << " ra=0x" << ra
                              << " sp=0x" << sp
                              << " gp=0x" << gp
                              << " v0=0x" << v0
                              << " v1=0x" << v1
                              << " a0=0x" << a0
                              << " a1=0x" << a1
                              << " trace=" << formatDispatchHistory()
                              << stackDump.str()
                              << std::dec << std::endl;
                    s_loggedContext = true;
                }

                uint32_t recoveryPc = 0u;
                if (ra != 0u && runtime->hasFunction(ra))
                {
                    recoveryPc = ra;
                }

                if (recoveryPc == 0u)
                {
                    recoveryPc = selectStackRecoveryPc(rdram, ctx, runtime);
                }

                if (recoveryPc == 0u)
                {
                    recoveryPc = selectDispatchRecoveryPc(runtime);
                }

                if (recoveryPc != 0u && recoveryPc != pc)
                {
                    if (s_recoverCount < 256u)
                    {
                        std::cerr << "[dispatch:recover-pc] bad=0x" << std::hex << pc
                                  << " ra=0x" << ra
                                  << " fallback=0x" << recoveryPc
                                  << " sp=0x" << sp
                                  << std::dec << std::endl;
                    }
                    ++s_recoverCount;
                    ctx->pc = recoveryPc;
                    return;
                }
            }

            if (hasPcFunction)
            {
                s_recoverCount = 0u;
                s_loggedContext = false;
            }
            else if (pc < 0x00100000u && ra == pc && s_recoverCount < 4096u)
            {
                uint32_t recoveryPc = selectStackRecoveryPc(rdram, ctx, runtime);
                if (recoveryPc == 0u)
                {
                    recoveryPc = selectDispatchRecoveryPc(runtime);
                }
                if (recoveryPc != 0u && recoveryPc != pc)
                {
                    if (s_recoverCount < 128u)
                    {
                        std::cerr << "[dispatch:recover-low-pc] bad=0x" << std::hex << pc
                                  << " ra=0x" << ra
                                  << " fallback=0x" << recoveryPc
                                  << " sp=0x" << sp
                                  << std::dec << std::endl;
                    }
                    ++s_recoverCount;
                    ctx->pc = recoveryPc;
                    return;
                }
            }
        }

        std::ostringstream oss;
        oss << "Error: Called unimplemented function at address 0x" << std::hex << (ctx ? ctx->pc : 0u)
            << " ra=0x" << ra
            << " sp=0x" << sp
            << " gp=0x" << gp
            << " a0=0x" << a0
            << " hostTid=" << std::this_thread::get_id()
            << " pcTrace=" << formatDispatchHistory()
            << std::dec;

        static std::mutex s_defaultFnLogMutex;
        {
            std::lock_guard<std::mutex> lock(s_defaultFnLogMutex);
            std::cerr << oss.str() << std::endl;
        }

        runtime->requestStop();
    };

    return defaultFunction;
}

void PS2Runtime::SignalException(R5900Context *ctx, PS2Exception exception)
{
    if (exception == EXCEPTION_INTEGER_OVERFLOW)
    {
        HandleIntegerOverflow(ctx);
        return;
    }

    raiseCop0Exception(ctx, static_cast<uint32_t>(exception),
                       exception == EXCEPTION_TLB_REFILL);
}

void PS2Runtime::executeVU0Microprogram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    reo_source_instrumentation::rejectOwnedCpuGraphics(this);
    // If the hardware bridge provides a VU handler, use it
    if (m_hwBridgeVt.onVuStart)
    {
        m_hwBridgeVt.onVuStart(0, address, rdram, ctx, m_hwBridgeVt.user);
        return;
    }

    static std::unordered_map<uint32_t, int> seen;
    int &count = seen[address];
    if (count < 3)
    {
        RUNTIME_LOG("[VU0] microprogram @0x" << std::hex << address
                                             << " pc=0x" << ctx->pc
                                             << " ra=0x" << static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0))
                                             << std::dec << std::endl);
    }
    ++count;

    // Seed status so dependent code sees success.
    ctx->vu0_clip_flags = 0;
    ctx->vu0_clip_flags2 = 0;
    ctx->vu0_mac_flags = 0;
    ctx->vu0_status = 0;
    ctx->vu0_q = 1.0f;
}

void PS2Runtime::vu0StartMicroProgram(uint8_t *rdram, R5900Context *ctx, uint32_t address)
{
    // VCALLMS and VCALLMSR both route here.
    executeVU0Microprogram(rdram, ctx, address);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx)
{
    handleSyscall(rdram, ctx, 0);
}

void PS2Runtime::handleSyscall(uint8_t *rdram, R5900Context *ctx, uint32_t encodedSyscallId)
{
    if (ctx->in_delay_slot)
    {
        throw std::runtime_error("Attempted to execute a syscall inside a branch delay slot! "
                                 "This breaks the atomic basic block model and is structurally unsupported by the emulator.");
    }

    // Diagnostic: a syscall must not change the caller's $ra/$sp (only $v0/$v1 and the
    // documented outputs). Log any that does; silent otherwise.
    struct RaSpGuard
    {
        R5900Context *c;
        uint32_t num, ra, sp, pc;
        int exceptions;
        ~RaSpGuard()
        {
            if (std::uncaught_exceptions() > exceptions)
                return;
            const uint32_t ra2 = static_cast<uint32_t>(_mm_extract_epi32(c->r[31], 0)), sp2 = static_cast<uint32_t>(_mm_extract_epi32(c->r[29], 0));
            if (ra2 != ra || sp2 != sp)
            {
                static std::atomic<uint32_t> logs{0};
                if (logs.fetch_add(1) < 32u)
                    std::cerr << "[syscall:ra/sp changed] num=0x" << std::hex << num << " pc=0x" << pc
                              << " ra 0x" << ra << "->0x" << ra2 << " sp 0x" << sp << "->0x" << sp2
                              << std::dec << std::endl;
            }
        }
    } raSpGuard{ctx, encodedSyscallId ? encodedSyscallId : static_cast<uint32_t>(_mm_extract_epi32(ctx->r[3], 0)), static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0)),
                static_cast<uint32_t>(_mm_extract_epi32(ctx->r[29], 0)), ctx->pc, std::uncaught_exceptions()};

    // Try immediate first
    if (encodedSyscallId != 0 && ps2_syscalls::dispatchNumericSyscall(encodedSyscallId, rdram, ctx, this))
    {
        return;
    }

    // Try $v1 (standard)
    const uint32_t syscallFromV1 = getRegU32(ctx, 3); // $v1
    if (ps2_syscalls::dispatchNumericSyscall(syscallFromV1, rdram, ctx, this))
    {
        return;
    }

    // Try $v0 (negative syscalls)
    const uint32_t syscallFromV0 = getRegU32(ctx, 2); // $v0 (some ABIs)
    if (syscallFromV0 != syscallFromV1 &&
        ps2_syscalls::dispatchNumericSyscall(syscallFromV0, rdram, ctx, this))
    {
        // The EE ABI passes the number in $v1; reaching here means $v1 held an unknown
        // syscall and an unrelated $v0 value was dispatched instead (D38). Make it visible.
        static std::atomic<uint32_t> s_v0Fallbacks{0u};
        if (s_v0Fallbacks.fetch_add(1u, std::memory_order_relaxed) < 16u)
            std::fprintf(stderr, "[syscall] unknown $v1=0x%x at pc=0x%x ra=0x%x; dispatched $v0=0x%x instead\n",
                         syscallFromV1, ctx->pc, getRegU32(ctx, 31), syscallFromV0);
        return;
    }

    // God help you
    ps2_syscalls::TODO(rdram, ctx, this, encodedSyscallId);
}

void PS2Runtime::handleBreak(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_BREAKPOINT);
}

void PS2Runtime::handleTrap(uint8_t *rdram, R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_TRAP);
}

void PS2Runtime::handleTLBR(uint8_t *rdram, R5900Context *ctx)
{
    uint32_t vpn = 0;
    uint32_t pfn = 0;
    uint32_t mask = 0;
    bool valid = false;

    const uint32_t index = ctx->cop0_index & 0x3Fu;
    if (!m_memory.tlbRead(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Preserve low ASID bits in EntryHi.
    ctx->cop0_entryhi = (ctx->cop0_entryhi & 0x00000FFFu) | (vpn & 0xFFFFF000u);
    ctx->cop0_entrylo0 = (ctx->cop0_entrylo0 & ~0x03FFFFC2u) |
                         ((pfn & 0x000FFFFFu) << 6) |
                         (valid ? 0x2u : 0u);
    ctx->cop0_pagemask = mask & 0x01FFE000u;
}

void PS2Runtime::handleTLBWI(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t index = ctx->cop0_index & 0x3Fu;
    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(index, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
    }
}

void PS2Runtime::handleTLBWR(uint8_t *rdram, R5900Context *ctx)
{
    const uint32_t entryCount = static_cast<uint32_t>(m_memory.tlbEntryCount());
    if (entryCount == 0)
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    const uint32_t wired = std::min(ctx->cop0_wired, entryCount - 1);
    uint32_t random = ctx->cop0_random % entryCount;
    if (random < wired)
    {
        random = wired;
    }

    const uint32_t vpn = ctx->cop0_entryhi & 0xFFFFF000u;
    const uint32_t pfn = (ctx->cop0_entrylo0 >> 6) & 0x000FFFFFu;
    const uint32_t mask = ctx->cop0_pagemask & 0x01FFE000u;
    const bool valid = (ctx->cop0_entrylo0 & 0x2u) != 0u;

    if (!m_memory.tlbWrite(random, vpn, pfn, mask, valid))
    {
        raiseCop0Exception(ctx, EXCEPTION_RESERVED_INSTRUCTION);
        return;
    }

    // Keep COP0 bookkeeping in sync with the selected slot.
    ctx->cop0_index = (ctx->cop0_index & ~0x3Fu) | (random & 0x3Fu);
    ctx->cop0_random = (random <= wired) ? (entryCount - 1) : (random - 1);
}

void PS2Runtime::handleTLBP(uint8_t *rdram, R5900Context *ctx)
{
    const int32_t index = m_memory.tlbProbe(ctx->cop0_entryhi & 0xFFFFF000u);
    if (index >= 0)
    {
        ctx->cop0_index = (ctx->cop0_index & ~0x8000003Fu) |
                          (static_cast<uint32_t>(index) & 0x3Fu);
    }
    else
    {
        // MIPS sets probe failure bit (P) in Index[31].
        ctx->cop0_index |= 0x80000000u;
    }
}

void PS2Runtime::clearLLBit(R5900Context *ctx)
{
    // LL/SC reservation is tracked separately from COP0 Status.
    ctx->llbit = 0;
    ctx->lladdr = 0;
}

uint32_t PS2Runtime::alignGuestHeapValue(uint32_t value, uint32_t alignment)
{
    if (alignment == 0)
    {
        return value;
    }

    const uint32_t mask = alignment - 1u;
    if (value > (std::numeric_limits<uint32_t>::max() - mask))
    {
        return std::numeric_limits<uint32_t>::max();
    }
    return (value + mask) & ~mask;
}

bool PS2Runtime::isGuestHeapAlignmentValid(uint32_t alignment)
{
    return alignment != 0u && (alignment & (alignment - 1u)) == 0u;
}

uint32_t PS2Runtime::normalizeGuestHeapAlignment(uint32_t alignment)
{
    if (!isGuestHeapAlignmentValid(alignment))
    {
        return kGuestHeapDefaultAlignment;
    }
    return std::max(alignment, kGuestHeapDefaultAlignment);
}

uint32_t PS2Runtime::clampGuestHeapBase(uint32_t guestBase) const
{
    uint32_t normalized = guestBase;
    if (normalized >= PS2_RAM_SIZE)
    {
        normalized &= PS2_RAM_MASK;
    }
    const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    return std::min(normalized, hardLimit);
}

uint32_t PS2Runtime::clampGuestHeapLimit(uint32_t guestLimit) const
{
    const uint32_t hardLimit = std::min(kGuestHeapHardLimit, PS2_RAM_SIZE);
    if (guestLimit == 0u || guestLimit > hardLimit)
    {
        return hardLimit;
    }
    return guestLimit;
}

void PS2Runtime::resetGuestHeapLocked(uint32_t guestBase, uint32_t guestLimit)
{
    uint32_t base = alignGuestHeapValue(clampGuestHeapBase(guestBase), kGuestHeapDefaultAlignment);
    uint32_t limit = clampGuestHeapLimit(guestLimit);
    if (base == 0u)
    {
        const uint32_t fallbackBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
        base = alignGuestHeapValue(clampGuestHeapBase(fallbackBase), kGuestHeapDefaultAlignment);
    }

    if (limit <= base)
    {
        base = alignGuestHeapValue(clampGuestHeapBase(m_guestHeapSuggestedBase), kGuestHeapDefaultAlignment);
        limit = clampGuestHeapLimit(0u);
    }

    if (limit <= base)
    {
        base = 0u;
        limit = 0u;
    }

    m_guestHeapBlocks.clear();
    if (limit > base)
    {
        m_guestHeapBlocks.push_back({base, limit - base, true});
    }

    m_guestHeapBase = base;
    m_guestHeapEnd = base;
    m_guestHeapLimit = limit;
    m_guestHeapConfigured = true;
}

void PS2Runtime::ensureGuestHeapInitializedLocked()
{
    if (m_guestHeapConfigured)
    {
        return;
    }

    const uint32_t suggested = (m_guestHeapSuggestedBase == 0u) ? kGuestHeapDefaultBase : m_guestHeapSuggestedBase;
    resetGuestHeapLocked(suggested, clampGuestHeapLimit(0u));
}

int32_t PS2Runtime::findGuestHeapBlockIndexLocked(uint32_t guestAddr) const
{
    const uint32_t normalizedAddr = guestAddr & PS2_RAM_MASK;
    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock &block = m_guestHeapBlocks[i];
        if (!block.free && block.addr == normalizedAddr)
        {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

uint32_t PS2Runtime::allocateGuestBlockLocked(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    if (size > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    for (size_t i = 0; i < m_guestHeapBlocks.size(); ++i)
    {
        const GuestHeapBlock block = m_guestHeapBlocks[i];
        if (!block.free)
        {
            continue;
        }

        const uint64_t blockStart = block.addr;
        const uint64_t blockEnd = blockStart + static_cast<uint64_t>(block.size);
        const uint32_t alignedAddr = alignGuestHeapValue(block.addr, normalizedAlignment);
        if (alignedAddr < block.addr)
        {
            continue;
        }

        const uint64_t alignedStart = alignedAddr;
        if (alignedStart > blockEnd)
        {
            continue;
        }

        const uint64_t allocEnd = alignedStart + static_cast<uint64_t>(allocSize);
        if (allocEnd > blockEnd)
        {
            continue;
        }

        const uint32_t prefixSize = static_cast<uint32_t>(alignedStart - blockStart);
        const uint32_t suffixSize = static_cast<uint32_t>(blockEnd - allocEnd);

        std::vector<GuestHeapBlock> replacement;
        replacement.reserve(3);
        if (prefixSize > 0u)
        {
            replacement.push_back({block.addr, prefixSize, true});
        }
        replacement.push_back({alignedAddr, allocSize, false});
        if (suffixSize > 0u)
        {
            replacement.push_back({static_cast<uint32_t>(allocEnd), suffixSize, true});
        }

        m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
        m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i),
                                 replacement.begin(),
                                 replacement.end());

        m_guestHeapEnd = std::max(m_guestHeapEnd, static_cast<uint32_t>(allocEnd));
        return alignedAddr;
    }

    return 0u;
}

void PS2Runtime::coalesceGuestHeapLocked()
{
    if (m_guestHeapBlocks.empty())
    {
        return;
    }

    size_t i = 1;
    while (i < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &prev = m_guestHeapBlocks[i - 1];
        GuestHeapBlock &curr = m_guestHeapBlocks[i];
        const uint64_t prevEnd = static_cast<uint64_t>(prev.addr) + static_cast<uint64_t>(prev.size);
        if (prev.free && curr.free && prevEnd == curr.addr)
        {
            prev.size += curr.size;
            m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
}

void PS2Runtime::freeGuestBlockLocked(uint32_t guestAddr)
{
    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return;
    }

    m_guestHeapBlocks[static_cast<size_t>(index)].free = true;
    coalesceGuestHeapLocked();
}

void PS2Runtime::configureGuestHeap(uint32_t guestBase, uint32_t guestLimit)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    uint32_t normalizedBase = alignGuestHeapValue(clampGuestHeapBase(guestBase), kGuestHeapDefaultAlignment);
    if (normalizedBase == 0u)
    {
        normalizedBase = (m_guestHeapSuggestedBase != 0u) ? m_guestHeapSuggestedBase : kGuestHeapDefaultBase;
    }
    m_guestHeapSuggestedBase = normalizedBase;
    resetGuestHeapLocked(normalizedBase, guestLimit);
}

uint32_t PS2Runtime::guestMalloc(uint32_t size, uint32_t alignment)
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    return allocateGuestBlockLocked(size, alignment);
}

uint32_t PS2Runtime::guestCalloc(uint32_t count, uint32_t size, uint32_t alignment)
{
    if (count == 0u || size == 0u)
    {
        return 0u;
    }
    if (count > (std::numeric_limits<uint32_t>::max() / size))
    {
        return 0u;
    }

    const uint32_t totalSize = count * size;
    const uint32_t guestAddr = guestMalloc(totalSize, alignment);
    if (guestAddr != 0u)
    {
        uint8_t *rdram = m_memory.getRDRAM();
        if (rdram)
        {
            uint32_t physAddr = guestAddr & PS2_RAM_MASK;
            if (physAddr + totalSize <= PS2_RAM_SIZE)
                reo_source_instrumentation::fillBytes(rdram + physAddr, 0, totalSize);
        }
    }

    return guestAddr;
}

uint32_t PS2Runtime::guestRealloc(uint32_t guestAddr, uint32_t newSize, uint32_t alignment)
{
    if (guestAddr == 0u)
    {
        return guestMalloc(newSize, alignment);
    }
    if (newSize == 0u)
    {
        guestFree(guestAddr);
        return 0u;
    }

    if (newSize > (std::numeric_limits<uint32_t>::max() - (kGuestHeapDefaultAlignment - 1u)))
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t requestedSize = alignGuestHeapValue(newSize, kGuestHeapDefaultAlignment);

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();

    const int32_t index = findGuestHeapBlockIndexLocked(guestAddr);
    if (index < 0)
    {
        return 0u;
    }

    const size_t blockIndex = static_cast<size_t>(index);
    const uint32_t oldAddr = m_guestHeapBlocks[blockIndex].addr;
    const uint32_t oldSize = m_guestHeapBlocks[blockIndex].size;

    if (requestedSize <= oldSize)
    {
        if (requestedSize < oldSize)
        {
            const uint32_t tailAddr = oldAddr + requestedSize;
            const uint32_t tailSize = oldSize - requestedSize;
            m_guestHeapBlocks[blockIndex].size = requestedSize;
            m_guestHeapBlocks.insert(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u),
                                     GuestHeapBlock{tailAddr, tailSize, true});
            coalesceGuestHeapLocked();
        }
        return oldAddr;
    }

    if (blockIndex + 1u < m_guestHeapBlocks.size())
    {
        GuestHeapBlock &next = m_guestHeapBlocks[blockIndex + 1u];
        const uint64_t blockEnd = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].addr) +
                                  static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size);
        if (next.free && blockEnd == next.addr)
        {
            const uint64_t combined = static_cast<uint64_t>(m_guestHeapBlocks[blockIndex].size) +
                                      static_cast<uint64_t>(next.size);
            if (combined >= requestedSize)
            {
                const uint32_t extraNeeded = requestedSize - m_guestHeapBlocks[blockIndex].size;
                m_guestHeapBlocks[blockIndex].size = requestedSize;
                if (next.size == extraNeeded)
                {
                    m_guestHeapBlocks.erase(m_guestHeapBlocks.begin() + static_cast<std::ptrdiff_t>(blockIndex + 1u));
                }
                else
                {
                    next.addr += extraNeeded;
                    next.size -= extraNeeded;
                }
                m_guestHeapEnd = std::max(m_guestHeapEnd, oldAddr + requestedSize);
                return oldAddr;
            }
        }
    }

    const uint32_t newAddr = allocateGuestBlockLocked(newSize, normalizedAlignment);
    if (newAddr == 0u)
    {
        return 0u;
    }

    uint8_t *rdram = m_memory.getRDRAM();
    if (rdram)
    {
        const uint32_t copyBytes = std::min(oldSize, newSize);
        uint32_t dstPhys = newAddr & PS2_RAM_MASK;
        uint32_t srcPhys = oldAddr & PS2_RAM_MASK;
        if (dstPhys + copyBytes <= PS2_RAM_SIZE && srcPhys + copyBytes <= PS2_RAM_SIZE)
            reo_source_instrumentation::moveBytes(rdram + dstPhys, rdram + srcPhys, copyBytes);
    }

    freeGuestBlockLocked(oldAddr);
    return newAddr;
}

void PS2Runtime::guestFree(uint32_t guestAddr)
{
    if (guestAddr == 0u)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    ensureGuestHeapInitializedLocked();
    freeGuestBlockLocked(guestAddr);
}

uint32_t PS2Runtime::guestHeapBase() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_guestHeapConfigured ? m_guestHeapBase : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::guestHeapEnd() const
{
    std::lock_guard<std::mutex> lock(m_guestHeapMutex);
    return m_guestHeapConfigured ? m_guestHeapEnd : m_guestHeapSuggestedBase;
}

uint32_t PS2Runtime::reserveAsyncCallbackStack(uint32_t size, uint32_t alignment)
{
    if (size == 0u)
    {
        return 0u;
    }

    const uint32_t normalizedAlignment = normalizeGuestHeapAlignment(alignment);
    const uint32_t allocSize = alignGuestHeapValue(size, kGuestHeapDefaultAlignment);
    if (allocSize == 0u)
    {
        return 0u;
    }

    std::lock_guard<std::mutex> lock(m_asyncCallbackStackMutex);
    uint32_t top = m_asyncCallbackStackTop;
    if (top > PS2_RAM_SIZE)
    {
        top = PS2_RAM_SIZE;
    }
    top &= ~(kGuestHeapDefaultAlignment - 1u);

    if (top <= allocSize)
    {
        return 0u;
    }

    uint32_t base = top - allocSize;
    base &= ~(normalizedAlignment - 1u);
    if (base < m_asyncCallbackStackFloor || base >= top)
    {
        // Callers then fall back to the top of RAM, which overlaps the main stack.
        std::cerr << "[asyncStack] region exhausted (size 0x" << std::hex << allocSize
                  << ", top 0x" << top << ", floor 0x" << m_asyncCallbackStackFloor << std::dec << ")" << std::endl;
        return 0u;
    }

    m_asyncCallbackStackTop = base;
    return top - 0x10u;
}

void PS2Runtime::dispatchLoop(uint8_t *rdram, R5900Context *ctx)
{
    reo_parent_natural::AccessScope parentAccess(this,ctx);
    uint32_t lastPc = std::numeric_limits<uint32_t>::max();
    uint32_t samePcCount = 0;
    constexpr uint32_t kSamePcYieldInterval = 0x4000u;

    // The main guest thread holds the guest lock for the whole loop and gives it up only
    // when it blocks (syscalls) or must yield (ps2_guest_sched.h).
    if (ps2_sched::currentThread() < 0)
    {
        ps2_sched::setCurrentThread(1);
    }
    GuestExecutionScope guestExecution(this);
    reo_source_instrumentation::EntryScope sourceEntry(this,ctx);

    while (!isStopRequested())
    {
        if (ps2GsProducerPacePending())
        {
            // The previous function/override and all MMIO callbacks have
            // returned, so no IO mutex is carried into this wait.
            GuestExecutionReleaseScope releaseCpu(this);
            ps2GsWaitProducerPace();
        }
        if (isStopRequested()) break;
        const uint32_t pc = reo_source_instrumentation::readField(*ctx,&ctx->pc);

        if (pc == lastPc)
        {
            ++samePcCount;
            if ((samePcCount % kSamePcYieldInterval) == 0u)
            {
                PS2_IF_AGRESSIVE_LOGS({
                    RUNTIME_LOG("CPU is doing some work at PC 0x" << std::hex << pc << ". PC not updating.");
                });
                std::this_thread::yield();
            }
        }
        else
        {
            samePcCount = 0;
            lastPc = pc;
        }

        m_debugPc.store(pc, std::memory_order_relaxed);
        m_debugRa.store(reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,31), std::memory_order_relaxed);
        m_debugSp.store(reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,29), std::memory_order_relaxed);
        m_debugGp.store(reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,28), std::memory_order_relaxed);

        RecompiledFunction fn = lookupFunction(pc);
        const uint32_t dispatchedPc = pc;
        const uint32_t dispatchedRa = reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,31);

        if (ps2_sched::mustYield(ps2_sched::currentThread()))
        {
            GuestExecutionReleaseScope yieldCpu(this);
        }
        fn(rdram, ctx, this);

        if (reo_source_instrumentation::readField(*ctx,&ctx->pc) == 0u)
        {
            const uint32_t ra = reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,31);
            const uint32_t sp = reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,29);
            const uint32_t gp = reo_source_instrumentation::sourceGprRead<uint32_t>(ctx,28);
            std::cerr << "[dispatch:pc-zero] from=0x" << std::hex << dispatchedPc
                      << " fromRa=0x" << dispatchedRa
                      << " ra=0x" << ra
                      << " sp=0x" << sp
                      << " gp=0x" << gp
                      << " trace=" << formatDispatchHistory()
                      << std::dec << std::endl;

            // PC=0 means this guest thread returned (usually via jr $ra with RA=0).
            // Do not request a global runtime stop here: other guest threads may still run.
            break;
        }
    }
}

void PS2Runtime::enterGuestExecution()
{
    uint32_t &depth = g_guestExecutionDepths[this];
    if (depth != 0u)
    {
        m_guestExecutionMutex.lock(); // nested scope on the thread that already runs
        ++depth;
        return;
    }
    m_guestExecutionWaiters.fetch_add(1u, std::memory_order_acq_rel);
    ps2_sched::acquire(m_guestExecutionMutex);
    m_guestExecutionWaiters.fetch_sub(1u, std::memory_order_acq_rel);
    ++depth;
}

void PS2Runtime::leaveGuestExecution()
{
    auto it = g_guestExecutionDepths.find(this);
    if (it == g_guestExecutionDepths.end() || it->second == 0u)
    {
        return;
    }

    --it->second;
    m_guestExecutionMutex.unlock();
    if (it->second == 0u)
    {
        g_guestExecutionDepths.erase(it);
        ps2_sched::released();
    }
}

uint32_t PS2Runtime::releaseGuestExecution()
{
    auto it = g_guestExecutionDepths.find(this);
    if (it == g_guestExecutionDepths.end() || it->second == 0u)
    {
        return 0u;
    }

    const uint32_t depth = it->second;
    for (uint32_t i = 0; i < depth; ++i)
    {
        m_guestExecutionMutex.unlock();
    }
    g_guestExecutionDepths.erase(it);
    ps2_sched::released();
    return depth;
}

void PS2Runtime::reacquireGuestExecution(uint32_t depth)
{
    if (depth == 0u)
    {
        return;
    }

    uint32_t &heldDepth = g_guestExecutionDepths[this];
    m_guestExecutionWaiters.fetch_add(1u, std::memory_order_acq_rel);
    ps2_sched::acquire(m_guestExecutionMutex);
    m_guestExecutionWaiters.fetch_sub(1u, std::memory_order_acq_rel);
    ++heldDepth;
    for (uint32_t i = 1; i < depth; ++i)
    {
        m_guestExecutionMutex.lock();
        ++heldDepth;
    }
}

bool PS2Runtime::shouldPreemptGuestExecution()
{
    // Generated loop back-edges must unwind even when no higher-priority
    // guest is runnable; otherwise a busy guest can outlive its runtime.
    if (isStopRequested()) return true;
    if (ps2GsBackedgePaceEnabled() && ps2GsProducerPacePending() &&
        ps2IoRegLockDepth() == 0u)
    {
        // Wait in place, retaining the native call stack and guest PC. Returning
        // early at a callee's entry PC can be mistaken for completion by the
        // generated call wrapper. The IO-depth guard also covers recursive
        // byte/halfword DMA writes and any backedge inside a bridge callback.
        // IRQ/alarm execution has no producer debt and never enters this path.
        {
            GuestExecutionReleaseScope releaseCpu(this);
            ps2GsWaitProducerPaceAtBackedge();
        }
        if (isStopRequested()) return true;
    }
    // Scheduler yields must also preserve the native call stack: a backedge to
    // a callee's entry is indistinguishable from completion to generated callers.
    // Keep EE priority/suspension admission in acquire(), without time-slicing.
    thread_local uint32_t s_backEdgeCounter = 0u;
    if (++s_backEdgeCounter < 64u)
    {
        return false;
    }
    s_backEdgeCounter = 0u;
    ps2_syscalls::serviceNestedDmac(m_memory.getRDRAM(), this);
    const int tid = ps2_sched::currentThread();
    if (ps2_sched::mustYield(tid) || ps2_sched::spinYield(tid))
    {
        { GuestExecutionReleaseScope yieldCpu(this); }
        // A dying thread must still unwind, including one suspended at yield.
        return isStopRequested() || reoCurrentGuestThreadTerminated();
    }
    return false;
}

uint8_t PS2Runtime::Load8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read8(vaddr);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint16_t PS2Runtime::Load16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read16(vaddr);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint32_t PS2Runtime::Load32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read32(vaddr);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

uint64_t PS2Runtime::Load64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr)
{
    try
    {
        return m_memory.read64(vaddr);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        return 0;
    }
}

void PS2Runtime::Load128Into(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, __m128i *out)
{
    try
    {
        *out = m_memory.read128(vaddr);
        return;
    }
    catch (const std::exception &)
    {
        static std::atomic<uint32_t> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 16) {
            std::fprintf(stderr, "[Load128:address-error] vaddr=0x%08X pc=0x%08X ra=0x%08X\n", vaddr,
                         ctx->pc, getRegU32(ctx, 31));
            std::fflush(stderr);
        }
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_LOAD);
        *out = _mm_setzero_si128();
    }
}

void PS2Runtime::Store8(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint8_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 1u, value, 0u, "WRITE8", ctx);
    try
    {
        m_memory.write8(vaddr, value);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store16(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint16_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 2u, value, 0u, "WRITE16", ctx);
    try
    {
        m_memory.write16(vaddr, value);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

namespace
{
    // Stages: XGKICK preparation/submission; PATH1 GS copy/queue acquisition/condition wait.
    // The last three are nested submission costs, never added to VU wall time again.
    struct VifKickVuWork {
        uint64_t calls = 0, ns = 0, cycles = 0, capped = 0;
        uint64_t stageNs[5]{}, stageCalls[5]{}, stageBytes[5]{};
        uint64_t peakQueueBytes = 0;
        uint64_t matchedLaunches = 0, matchedBlocks = 0, matchedPairs = 0;
        uint64_t nativeLoops=0,nativeVertices=0,nativePairs=0;
        uint64_t nativeAttempts=0,nativeAttemptNs=0;
    };
    thread_local VifKickVuWork* t_vifKickVuWork = nullptr;
    struct VifKickWriteTiming
    {
        using Clock = std::chrono::steady_clock;
        struct Config {
            bool enabled = false, overhead = false, programCosts = false;
            double after = 0, until = 0;
            int64_t minUs = 20000;
            uint32_t limit = 64;
            Clock::time_point epoch{};
        };
        static const Config& config()
        {
            static const Config cfg = [] {
                Config c;
                const char* at = std::getenv("REO_VIF_KICK_TIMING_AT");
                if (!at || !*at) return c;
                c.enabled = true;
                c.programCosts=vu_cost_attribution::configured();
                if (const char* value = std::getenv("REO_VIF_LAUNCH_OVERHEAD")) c.overhead = std::strcmp(value, "1") == 0;
                c.after = std::max(0.0, std::atof(at));
                if (const char* v = std::getenv("REO_VIF_KICK_TIMING_UNTIL")) c.until = std::max(0.0, std::atof(v));
                if (const char* v = std::getenv("REO_VIF_KICK_TIMING_MIN_US")) c.minUs = std::max<int64_t>(0, std::strtoll(v, nullptr, 10));
                if (const char* v = std::getenv("REO_VIF_KICK_TIMING_LIMIT")) c.limit = uint32_t(std::min(512ul, std::strtoul(v, nullptr, 10)));
                c.epoch = Clock::now();
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(c.epoch.time_since_epoch()).count();
                std::fprintf(stderr, "[VIF-KICK-TIMING-CONFIG] epoch_ns=%lld after=%.6f until=%.6f min_us=%lld limit=%u scope=write32 admission_excluded=1\n",
                    static_cast<long long>(ns), c.after, c.until, static_cast<long long>(c.minUs), c.limit);
                return c;
            }();
            return cfg;
        }
        static std::atomic<uint32_t>& records() { static std::atomic<uint32_t> count{0}; return count; }
        Clock::time_point start{};
        uint32_t pc = 0, ra = 0, ioDepth = 0;
        int tid = -1;
        bool active = false;
        VifKickVuWork work{};
        VifKickVuWork* previousWork = nullptr;
        std::unique_ptr<vif_launch_overhead::DmaScope> overhead;
        std::unique_ptr<vu_cost_attribution::DmaScope> programCosts;
        VifKickWriteTiming(uint32_t address, uint32_t value, const R5900Context* ctx)
        {
            const auto& c = config(); // First Store32 arms the epoch, including boot writes.
            if (!c.enabled || !c.limit || (address & 0x1FFFFFFFu) != 0x10009000u || !(value & 0x100u) ||
                records().load(std::memory_order_relaxed) >= c.limit) return;
            start = Clock::now();
            const double elapsed = std::chrono::duration<double>(start-c.epoch).count();
            if (elapsed < c.after || (c.until > 0 && elapsed > c.until)) return;
            active = true;
            previousWork = t_vifKickVuWork;
            t_vifKickVuWork = &work;
            if(c.programCosts) {
                try { programCosts=std::make_unique<vu_cost_attribution::DmaScope>(true); }
                catch (...) {} // Diagnostic allocation cannot fail the guest store.
            }
            if (c.overhead) {
                try { overhead = std::make_unique<vif_launch_overhead::DmaScope>(); }
                catch (...) {} // Optional diagnostic allocation cannot fail the guest write.
            }
            tid = ps2_sched::currentThread(); ioDepth = ps2IoRegLockDepth();
            if (ctx) { pc = ctx->pc; ra = static_cast<uint32_t>(_mm_extract_epi32(ctx->r[31], 0)); }
        }
        ~VifKickWriteTiming()
        {
            if (!active) return;
            t_vifKickVuWork = previousWork;
            const auto end = Clock::now();
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(end-start).count();
            const auto& c = config();
            if (us < c.minUs) return;
            const uint32_t n = records().fetch_add(1, std::memory_order_relaxed);
            if (n >= c.limit) return;
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
            std::fprintf(stderr, "[VIF-KICK-TIMING] n=%u elapsed=%.6f ns=%lld duration_us=%lld tid=%d pc=%08x ra=%08x io_depth=%u vu_calls=%llu vu_us=%llu vu_cycles=%llu vu_capped=%llu xgkick_calls=%llu xgkick_bytes=%llu xgkick_prep_us=%llu xgkick_submit_us=%llu vu_non_xgkick_us=%llu path1_copy_calls=%llu path1_copy_us=%llu path1_lock_us=%llu path1_queue_wait_us=%llu path1_peak_queue_bytes=%llu vu_matched_launches=%llu vu_matched_blocks=%llu vu_matched_pairs=%llu vu_native_loops=%llu vu_native_vertices=%llu vu_native_pairs=%llu vu_native_attempts=%llu vu_native_attempt_us=%llu\n",
                n, std::chrono::duration<double>(start-c.epoch).count(), static_cast<long long>(ns),
                static_cast<long long>(us), tid, pc, ra, ioDepth,
                static_cast<unsigned long long>(work.calls), static_cast<unsigned long long>(work.ns / 1000u),
                static_cast<unsigned long long>(work.cycles), static_cast<unsigned long long>(work.capped),
                static_cast<unsigned long long>(work.stageCalls[0]), static_cast<unsigned long long>(work.stageBytes[1]),
                static_cast<unsigned long long>(work.stageNs[0]/1000u), static_cast<unsigned long long>(work.stageNs[1]/1000u),
                static_cast<unsigned long long>((work.ns>=work.stageNs[0]+work.stageNs[1]?work.ns-work.stageNs[0]-work.stageNs[1]:0)/1000u),
                static_cast<unsigned long long>(work.stageCalls[2]), static_cast<unsigned long long>(work.stageNs[2]/1000u),
                static_cast<unsigned long long>(work.stageNs[3]/1000u), static_cast<unsigned long long>(work.stageNs[4]/1000u),
                static_cast<unsigned long long>(work.peakQueueBytes),
                static_cast<unsigned long long>(work.matchedLaunches),
                static_cast<unsigned long long>(work.matchedBlocks),
                static_cast<unsigned long long>(work.matchedPairs),
                static_cast<unsigned long long>(work.nativeLoops),
                static_cast<unsigned long long>(work.nativeVertices),
                static_cast<unsigned long long>(work.nativePairs),
                static_cast<unsigned long long>(work.nativeAttempts),
                static_cast<unsigned long long>(work.nativeAttemptNs / 1000u));
            if (overhead) overhead->complete(n, uint64_t(ns), uint64_t(us));
            if(programCosts)programCosts->complete(n);
        }
    };

    bool vifBoundaryYieldEnabled()
    {
        static const bool enabled = [] {
            const char* value = std::getenv("REO_VIF_BOUNDARY_YIELD");
            const bool selected = value && std::strcmp(value, "1") == 0;
            if (selected)
                std::fprintf(stderr, "[VIF-BOUNDARY-CONFIG] enabled=1 channel=10009000 str=00000100 guest_only=1 io_depth_guard=1 higher_priority_only=1 forced_unwind=0 gs_debt_settlement=0\n");
            return selected;
        }();
        return enabled;
    }

    void vifBoundaryAdmission(PS2Runtime* runtime)
    {
        const int tid = ps2_sched::currentThread();
        if (tid < 1 || ps2IoRegLockDepth() != 0u || runtime->isStopRequested()) return;
        if (!ps2_sched::mustYield(tid)) return;
        // This is outside the completed memory callback, never inside the VIF
        // parser or an IO-held DMA callback. Keep the native stack and guest PC
        // intact; existing priority admission runs the waiting IRQ/guest first.
        PS2Runtime::GuestExecutionReleaseScope releaseCpu(runtime);
    }
}

void* reoBeginVifWorkerTiming() {
    if(!VifKickWriteTiming::config().enabled)return nullptr;
    return new VifKickWriteTiming(0x10009000u,0x100u,nullptr);
}
void reoEndVifWorkerTiming(void* scope) {delete static_cast<VifKickWriteTiming*>(scope);}

bool ps2VifKickVuProfileActive() noexcept { return t_vifKickVuWork != nullptr; }
void ps2VifKickVuProfileRecord(uint64_t ns, uint32_t cycles, bool capped) noexcept
{
    vif_launch_overhead::recordVu(ns, cycles, capped);
    if (auto* work = t_vifKickVuWork) {
        ++work->calls; work->ns += ns; work->cycles += cycles; work->capped += unsigned(capped);
    }
}

// One record per run; no clocks, per-pair hooks, allocation or atomics.
void ps2VifKickVuSpecializedRecord(bool selected, uint64_t blocks, uint64_t pairs) noexcept
{
    if (auto* work = t_vifKickVuWork) {
        work->matchedLaunches += unsigned(selected);
        work->matchedBlocks += blocks;
        work->matchedPairs += pairs;
    }
}

// One native geometry record per completed VU run; no per-pair clocks/atomics.
void ps2VifKickVuNativeGeometryRecord(uint64_t loops,uint64_t vertices,uint64_t pairs) noexcept {
    if(auto* work=t_vifKickVuWork){work->nativeLoops+=loops;work->nativeVertices+=vertices;work->nativePairs+=pairs;}
}

void ps2VifKickVuNativeGeometryTimingRecord(uint64_t attempts,uint64_t ns) noexcept {
    if(auto* work=t_vifKickVuWork){work->nativeAttempts+=attempts;work->nativeAttemptNs+=ns;}
}

// Private implementation-only hook. No clocks, allocation or logging here.
void ps2VifKickStageRecord(unsigned stage,uint64_t ns,uint64_t bytes,uint64_t queueBytes) noexcept
{
    vif_launch_overhead::recordStage(stage, ns, bytes);
    vu_cost_attribution::recordStage(stage,ns);
    if(auto* work=t_vifKickVuWork;work && stage<5u) {
        work->stageNs[stage]+=ns; ++work->stageCalls[stage]; work->stageBytes[stage]+=bytes;
        work->peakQueueBytes=std::max(work->peakQueueBytes,queueBytes);
    }
}

void PS2Runtime::Store32(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint32_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 4u, value, 0u, "WRITE32", ctx);
    const bool vifKickBoundary = (vaddr & 0x1FFFFFFFu) == 0x10009000u &&
        (value & 0x100u) != 0u && ps2_sched::currentThread() >= 1 &&
        ps2IoRegLockDepth() == 0u && vifBoundaryYieldEnabled();
    try
    {
        if (vifKickBoundary)
        {
            vifBoundaryAdmission(this);
            if (isStopRequested()) return;
        }
        {
            VifKickWriteTiming timing(vaddr, value, ctx);
            PoseOriginScope poseOrigin(m_memory,ctx,vaddr,value);
            m_memory.write32(vaddr, value);
        }
        if (vifKickBoundary) vifBoundaryAdmission(this);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store64(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, uint64_t value)
{
    ps2TraceGuestWrite(rdram, vaddr, 8u, value, 0u, "WRITE64", ctx);
    try
    {
        m_memory.write64(vaddr, value);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

void PS2Runtime::Store128From(uint8_t *rdram, R5900Context *ctx, uint32_t vaddr, const __m128i *valuePtr)
{
    const __m128i value = _mm_loadu_si128(valuePtr);
    alignas(16) uint64_t _parts[2];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(_parts), value);
    ps2TraceGuestWrite(rdram, vaddr, 16u, _parts[0], _parts[1], "WRITE128", ctx);
    try
    {
        m_memory.write128(vaddr, value);
    }
    catch (const std::exception &)
    {
        ps2_ipu_native::rethrowOwnedAccessFailure(*this,vaddr);
        reo_native_movie::rethrowOwnedAccessFailure(*this,vaddr);
        reo_parent_natural::rethrowOwnedSourceFailure(this);
        SignalException(ctx, EXCEPTION_ADDRESS_ERROR_STORE);
    }
}

bool PS2Runtime::registerExternalWorker(std::shared_ptr<ExternalWorker> worker) noexcept
{
    if (!worker) return false;
    try
    {
        std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
        if (m_externalWorkersSealed || m_stopRequested.load(std::memory_order_acquire))
            return false;
        if (!m_externalWorkers) m_externalWorkers = std::make_shared<ExternalWorkerList>();
        for (const auto &existing : *m_externalWorkers)
            if (existing.get() == worker.get()) return false;
        m_externalWorkers->push_back(std::move(worker));
        return true;
    }
    catch (...) { return false; }
}

PS2Runtime::PreRunSetupLease::PreRunSetupLease(PreRunSetupLease&& other) noexcept
    : m_runtime(other.m_runtime)
{
    other.m_runtime = nullptr;
}

PS2Runtime::PreRunSetupLease::~PreRunSetupLease()
{
    if (m_runtime) m_runtime->releasePreRunSetup();
}

PS2Runtime::PreRunSetupLease PS2Runtime::acquirePreRunSetup() noexcept
{
    std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
    if (m_externalWorkersSealed || m_stopRequested.load(std::memory_order_acquire) ||
        m_preRunSetupCount == size_t(-1)) return {};
    ++m_preRunSetupCount;
    return PreRunSetupLease(this);
}

void PS2Runtime::releasePreRunSetup() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
        --m_preRunSetupCount;
    }
    m_preRunSetupChanged.notify_all();
}

bool PS2Runtime::externalWorkerResetAllowed()
{
    std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
    return m_preRunSetupCount == 0 && (!m_externalWorkers || m_externalWorkers->empty());
}

void PS2Runtime::beginExternalWorkerRun()
{
    std::unique_lock<std::mutex> lock(m_externalWorkersMutex);
    // A setup token holds no mutex across initialization hooks. Wait here,
    // releasing the registration mutex, before any run can seal publication.
    m_preRunSetupChanged.wait(lock, [this] { return m_preRunSetupCount == 0; });
    if (m_externalWorkersSealed && m_externalWorkers && !m_externalWorkers->empty())
        throw std::logic_error("An attached external worker runtime cannot restart");
    m_externalWorkersSealed = true;
    // Serialized with requestStop: never reset a worker's stop after it has
    // been signalled. No-worker runtimes retain their existing restart behavior.
    m_stopRequested.store(false, std::memory_order_relaxed);
}

void PS2Runtime::joinExternalWorkersOrTerminate() noexcept
{
    try
    {
        std::shared_ptr<const ExternalWorkerList> workers;
        {
            std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
            m_externalWorkersSealed = true;
            workers = m_externalWorkers;
        }
        if (!workers || workers->empty()) return;
        if (ps2ActualGuestExecutionDepth(this) != 0u) std::terminate();
        // A concurrent requestStop may still be signalling its snapshot. Stop
        // methods are idempotent/concurrent-safe, so join never waits for an
        // unsignalled worker and no registry lock is held across user code.
        for (const auto &worker : *workers) worker->requestStop();
        for (const auto &worker : *workers)
            if (!worker->join()) std::terminate();
    }
    catch (...) { std::terminate(); }
}

void PS2Runtime::requestStop()
{
    std::shared_ptr<const ExternalWorkerList> workers;
    {
        std::lock_guard<std::mutex> lock(m_externalWorkersMutex);
        if (m_stopRequested.exchange(true, std::memory_order_acq_rel)) return;
        m_externalWorkersSealed = true;
        workers = m_externalWorkers;
    }
    if (workers)
        for (const auto &worker : *workers) worker->requestStop();
    ps2_sched::g_shutdown.store(true, std::memory_order_release);
    ps2_sched::notifyAll();
    // Cancel GS waits before waking guest scopes that need the CPU to unwind.
    ps2GsRequestWorkerStop();
    reo_async_vif::requestStop(m_memory);
    ps2_syscalls::requestRuntimeWorkerStop();
}

bool PS2Runtime::isStopRequested() const
{
    return m_stopRequested.load(std::memory_order_relaxed);
}

void PS2Runtime::HandleIntegerOverflow(R5900Context *ctx)
{
    raiseCop0Exception(ctx, EXCEPTION_INTEGER_OVERFLOW);
}

void PS2Runtime::run()
{
    beginExternalWorkerRun();
    // Early setup failures must still stop/join external runtime owners. The
    // separate game-thread guard below is declared after its captured locals.
    struct ExternalWorkerRunUnwind
    {
        PS2Runtime &runtime;
        int exceptions = std::uncaught_exceptions();
        ~ExternalWorkerRunUnwind() noexcept
        {
            if (std::uncaught_exceptions() <= exceptions) return;
            try
            {
                runtime.requestStop();
                runtime.joinExternalWorkersOrTerminate();
            }
            catch (...) { std::terminate(); }
        }
    } externalWorkerRunUnwind{*this};
    ps2_sched::g_shutdown.store(false, std::memory_order_release);
    ps2_syscalls::prepareRuntimeWorkers();
    ps2_stubs::resetSifState();
    ps2_syscalls::resetSoundDriverRpcState(this);
    ps2_stubs::resetAudioStubState();
    ps2_stubs::resetGsSyncVCallbackState();
    ps2_stubs::resetMpegStubState();
    ps2_syscalls::initializeGuestKernelState(m_memory.getRDRAM());
    m_cpuContext.r[4] = _mm_setzero_si128();
    m_cpuContext.r[5] = _mm_setzero_si128();
    m_cpuContext.r[29] = _mm_set_epi64x(0, static_cast<int64_t>(PS2_RAM_SIZE - 0x10u));
    m_debugPc.store(m_cpuContext.pc, std::memory_order_relaxed);
    m_debugRa.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)), std::memory_order_relaxed);
    m_debugSp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[29], 0)), std::memory_order_relaxed);
    m_debugGp.store(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[28], 0)), std::memory_order_relaxed);

    RUNTIME_LOG("Starting execution at address 0x" << std::hex << m_cpuContext.pc << std::dec);

    const bool reoHeadless = (std::getenv("REO_HEADLESS") != nullptr);
    const bool residentPresent = !reoHeadless && reo_gpu_present::active();

    // A blank image to use as a framebuffer
    Texture2D frameTex{};
    bool linearDisplay = [] {
        const char *value = std::getenv("REO_DISPLAY_FILTER");
        return value && std::strcmp(value, "linear") == 0;
    }();
    if (!reoHeadless && !residentPresent)
    {
        Image blank = GenImageColor(FB_WIDTH, FB_HEIGHT, BLANK);
        frameTex = LoadTextureFromImage(blank);
        UnloadImage(blank);
        SetTextureFilter(frameTex, linearDisplay ? TEXTURE_FILTER_BILINEAR : TEXTURE_FILTER_POINT);
    }

    // Draws the current frame (normal loop) or, from the Win32 modal move/resize timer,
    // draws and swaps without polling events (D42).
    // Presentation accounting, kept separate: `presentAttempts` counts every
    // loop-pass presentFrame call; `presentSuccesses` counts only confirmed
    // presentation points (a completed buffer swap, or a native-resident
    // target publish for a visible window). Guest updates are measured by the
    // [perf] vsync/snapshot counters, never inferred from the present rate.
    uint64_t presentAttempts = 0;
    // REO_DISPLAY_RATE: in-between presents are issued by the GS worker (ps2_gs_gpu.cpp).
    uint64_t presentSuccesses = 0;
    std::function<void(bool)> presentFrame = [&](bool modal)
    {
        if (residentPresent)
        {
            // Native GS owner presents directly. Polling remains on the window
            // thread; no OpenGL frame upload, draw, swap, or host pixel work.
            if (!modal) PollInputEvents();
            if (!modal && IsKeyPressed(KEY_F2)) linearDisplay = !linearDisplay;
            const bool minimized = IsWindowMinimized();
            reo_gpu_present::publishTarget({reinterpret_cast<uintptr_t>(
                ps2PresentationWindow(GetWindowHandle(), GetRenderWidth(), GetRenderHeight())),
                minimized ? 0u : uint32_t(std::max(0, GetRenderWidth())),
                minimized ? 0u : uint32_t(std::max(0, GetRenderHeight())), linearDisplay});
            // Confirmed presentation point for the resident route: a publish
            // that reached the native owner for a visible (not minimized)
            // window. Minimized publishes pace the loop but present nothing.
            if (!minimized) ++presentSuccesses;
            return;
        }
        uint32_t presentWidth = FB_WIDTH;
        uint32_t presentHeight = DEFAULT_DISPLAY_HEIGHT;
        UploadFrame(frameTex, this, presentWidth, presentHeight);
        if (!modal && IsKeyPressed(KEY_F2))
        {
            linearDisplay = !linearDisplay;
            SetTextureFilter(frameTex, linearDisplay ? TEXTURE_FILTER_BILINEAR : TEXTURE_FILTER_POINT);
        }

        static bool s_panelOn = []
        {
            const char *e = std::getenv("REO_DEBUG_PANEL");
            return !(e && e[0] == '0');
        }();
        if (IsKeyPressed(KEY_F1))
            s_panelOn = !s_panelOn;
        const int panelWidth = s_panelOn ? kDebugPanelWidth : 0;

        BeginDrawing();
        ClearBackground(BLACK);
        const float srcWidth = static_cast<float>(std::max<uint32_t>(1u, presentWidth));
        const float srcHeight = static_cast<float>(std::max<uint32_t>(1u, presentHeight));
        const float screenWidth = static_cast<float>(std::max(1, GetScreenWidth() - panelWidth));
        const float screenHeight = static_cast<float>(GetScreenHeight());
        const float scale = std::min(screenWidth / srcWidth, screenHeight / srcHeight);
        const float dstWidth = srcWidth * scale;
        const float dstHeight = srcHeight * scale;
        const Rectangle srcRect{0.0f, 0.0f, srcWidth, srcHeight};
        const Rectangle dstRect{
            (screenWidth - dstWidth) * 0.5f,
            (screenHeight - dstHeight) * 0.5f,
            dstWidth,
            dstHeight};
        DrawTexturePro(frameTex, srcRect, dstRect, Vector2{0.0f, 0.0f}, 0.0f, WHITE);
        if (panelWidth > 0)
            ps2DrawDebugPanel(*this, static_cast<int>(screenWidth), panelWidth, presentWidth, presentHeight);
        if (modal)
        {
            // Inside Windows' modal move/resize loop: draw and swap only. EndDrawing()
            // would poll events and steal the modal loop's mouse messages (D42).
            rlDrawRenderBatchActive();
            SwapScreenBuffer();
        }
        else
        {
            const auto swapStart = std::chrono::steady_clock::now();
            EndDrawing();
            g_lastSwapUs.store(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - swapStart).count());
            // Confirmed presentation point for the GL route: the buffer swap
            // completed inside EndDrawing().
            ++presentSuccesses;
        }
    };
    static std::function<void(bool)> *s_presentFrame = nullptr;
    struct PresentFrameLifetime
    {
        std::function<void(bool)> *&target;
        ~PresentFrameLifetime() noexcept { target = nullptr; }
    } presentFrameLifetime{s_presentFrame};
    s_presentFrame = &presentFrame;
    if (!reoHeadless)
        ps2InstallModalRender(GetWindowHandle(), []() {
            if (s_presentFrame)
            {
                g_modalPresents.fetch_add(1u, std::memory_order_relaxed);
                (*s_presentFrame)(true);
            }
        });

    g_activeThreads.store(1, std::memory_order_relaxed);
    std::atomic<bool> gameThreadFinished{false};

    std::thread gameThread;
    // All lambda captures (including gameThreadFinished/presentation state)
    // precede this guard and therefore remain alive until its join completes.
    struct GameThreadRunUnwind
    {
        PS2Runtime &runtime;
        std::thread &game;
        int exceptions = std::uncaught_exceptions();
        ~GameThreadRunUnwind() noexcept
        {
            if (std::uncaught_exceptions() <= exceptions) return;
            try
            {
                runtime.requestStop();
                runtime.joinExternalWorkersOrTerminate();
                if (game.joinable()) game.join();
            }
            catch (...) { std::terminate(); }
        }
    } gameThreadRunUnwind{*this, gameThread};
    gameThread = std::thread([&]()
                           {
        ThreadNaming::SetCurrentThreadName("GameThread");
        try
        {
            dispatchLoop(m_memory.getRDRAM(), &m_cpuContext);
            uint32_t pc = m_debugPc.load(std::memory_order_relaxed);
            RUNTIME_LOG("Game thread returned. PC=0x" << std::hex << pc
                      << " RA=0x" << static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)) << std::dec << std::endl);
        }
        catch (const reo_parent_natural::OwnedSourceFailure &e)
        {
            requestStop();std::cerr << "Owned source failure: " << e.what() << std::endl;
        }
        catch (const std::exception &e)
        {
            std::cerr << "Error during program execution: " << e.what() << std::endl;
        }
        catch (...)
        {
            std::cerr << "Error during program execution: unknown exception" << std::endl;
        }
        g_activeThreads.fetch_sub(1, std::memory_order_relaxed);
        gameThreadFinished.store(true, std::memory_order_release); });

    ps2_syscalls::EnsureVSyncWorkerRunning(m_memory.getRDRAM(), this);

    // Diagnostic host-loop iteration counter. This counts present-loop wakes,
    // NOT guest vblank ticks; guest cadence is measured separately below via
    // GetCurrentVSyncTick deltas in [perf].
    uint64_t hostLoop = 0;
    bool graphicsFailureReported = false;
    while (!isStopRequested() && g_activeThreads.load(std::memory_order_relaxed) > 0)
    {
        try{reo_async_vif::check(m_memory);}catch(const std::exception& e){
            std::cerr<<"[run] VIF1 worker failure: "<<e.what()<<std::endl;requestStop();break;}
        // A stopped graphics worker is a runtime failure, never a silent spin:
        // report the latched first backend error and shut down in order
        // instead of iterating the host loop millions of times and exiting
        // as if nothing happened.
        if (!graphicsFailureReported && ps2GsBackendFailureActive())
        {
            graphicsFailureReported = true;
            RUNTIME_LOG("[run] graphics backend failure: " << ps2GsBackendFailureMessage()
                      << "; orderly shutdown requested" << std::endl);
            requestStop();
            break;
        }
#ifdef REO_DIAG_LOGS
        // Heartbeat output is collected in a local buffer and written once: std::cerr is
        // unbuffered, and dozens of small writes per heartbeat stalled this (present) thread
        // ~50 ms once a second (D44). Only this block writes to the buffer (redirecting
        // std::cerr itself raced with other threads and hung).
        std::ostringstream heartbeatOut;
        {
            hostLoop++;
            // Heap-free histograms (fixed open-addressing tables) of the live PC and its caller.
            struct HotHist
            {
                std::array<uint32_t, 256> key{}, count{};
                void add(uint32_t k)
                {
                    for (uint32_t i = 0, h = (k * 2654435761u) >> 24; i < 256u; ++i, h = (h + 1u) & 255u)
                    {
                        if (count[h] == 0u || key[h] == k) { key[h] = k; ++count[h]; return; }
                    }
                }
                std::vector<std::pair<uint32_t, uint32_t>> sorted() const
                {
                    std::vector<std::pair<uint32_t, uint32_t>> v;
                    for (size_t i = 0; i < 256u; ++i)
                        if (count[i]) v.emplace_back(key[i], count[i]);
                    std::sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.second > b.second; });
                    return v;
                }
                void clear() { count.fill(0u); }
            };
            static HotHist s_pcHist, s_raHist;
            s_pcHist.add(m_cpuContext.pc);
            s_raHist.add(static_cast<uint32_t>(_mm_extract_epi32(m_cpuContext.r[31], 0)));
            // REO_PEEK=0xADDR[,0xADDR...]: watch guest words every tick and print a
            // line whenever any of them changes (with the live PC at that moment).
            {
                static const std::vector<uint32_t> s_peek = []() {
                    std::vector<uint32_t> v;
                    if (const char *e = std::getenv("REO_PEEK"))
                    {
                        std::string s(e);
                        size_t p = 0;
                        while (p < s.size() && v.size() < 16)
                        {
                            const size_t q = s.find(',', p);
                            v.push_back(static_cast<uint32_t>(std::strtoul(s.substr(p, q - p).c_str(), nullptr, 0)));
                            p = (q == std::string::npos) ? s.size() : q + 1;
                        }
                    }
                    return v;
                }();
                static std::vector<uint32_t> s_last;
                if (!s_peek.empty())
                {
                    const uint8_t *rd = m_memory.getRDRAM();
                    std::vector<uint32_t> cur;
                    cur.reserve(s_peek.size());
                    for (uint32_t a : s_peek)
                    {
                        uint32_t val = 0;
                        std::memcpy(&val, rd + (a & 0x1FFFFFFu), 4);
                        cur.push_back(val);
                    }
                    if (cur != s_last)
                    {
                        heartbeatOut << "[peek] hostLoop=" << std::dec << hostLoop << " pc=0x" << std::hex << m_cpuContext.pc;
                        for (size_t i = 0; i < s_peek.size(); ++i)
                            heartbeatOut << " [0x" << s_peek[i] << "]=0x" << cur[i];
                        heartbeatOut << std::dec << std::endl;
                        s_last = std::move(cur);
                    }
                }
            }
            if ((hostLoop % 60) == 0)
            {
                uint8_t *rd = m_memory.getRDRAM();
                auto rd32 = [&](uint32_t a) { uint32_t v = 0; std::memcpy(&v, rd + (a & 0x1FFFFFFu), 4); return v; };
                // active task count at 0x341640 (256 x 16-byte entries, [0]=active flag)
                int tasks = 0;
                for (int i = 0; i < 256; ++i) if (rd32(0x341640u + i * 16u)) ++tasks;

                const auto v = s_pcHist.sorted();
                heartbeatOut << "[hot] hostLoop=" << std::dec << hostLoop << " top:";
                for (size_t i = 0; i < 10 && i < v.size(); ++i)
                    heartbeatOut << " 0x" << std::hex << v[i].first << "(" << std::dec << v[i].second << ")";
                heartbeatOut << std::hex
                          << " | tasks=" << std::dec << tasks
                          << " loop@316598=" << rd32(0x316598u)
                          << " vblank@3445E8=" << rd32(0x3445E8u)
                          << " st@2B0EC0=" << rd32(0x2B0EC0u)
                          << " dma=" << m_memory.dmaStartCount()
                          << " gif=" << m_memory.gifCopyCount()
                          << " path1/2/3=" << g_gifSubmitsByPath[1].load() << "/" << g_gifSubmitsByPath[2].load()
                          << "/" << g_gifSubmitsByPath[3].load()
                          << " gsPkts=" << ps2GsDebugGifPackets() << " prims=" << ps2GsDebugVertexKicks()
                          << " img=" << ps2GsDebugImageCalls() << "/rej=" << ps2GsDebugImageRejected()
                          << "/bytes=" << ps2GsDebugImageBytes()
                          << " px=" << g_pxCalls.load() << "/sc=" << g_pxScissor.load() << "/at=" << g_pxAlpha.load()
                          << " spinY=" << ps2_sched::g_spinYields.load() << " acq1/5/6/7=" << ps2_sched::g_acquires[1].load()
                          << "/" << ps2_sched::g_acquires[5].load() << "/" << ps2_sched::g_acquires[6].load()
                          << "/" << ps2_sched::g_acquires[7].load()
                          << " t1=" << ps2_sched::debugState(1) << " t7=" << ps2_sched::debugState(7)
                          << " ww=" << ps2_sched::debugWaitingWorkers();
                for (int t : {5, 6, 7})
                    if (R5900Context *c = ps2_sched::g_threadCtx[t].load())
                        heartbeatOut << " pc" << t << "=0x" << std::hex << c->pc << "/ra=0x"
                                  << static_cast<uint32_t>(_mm_extract_epi32(c->r[31], 0)) << std::dec
                          << std::endl;
                {
                    // [perf]: per heartbeat (60 host-loop iterations): monotonic
                    // wall clock, host ms for this window, guest vblank cadence
                    // (GetCurrentVSyncTick), completed display-snapshot sequence
                    // and presents split into attempts vs confirmed successes —
                    // each reported separately so gameplay pace is never
                    // inferred from the present loop rate.
                    static int64_t s_lastNs = 0;
                    static int64_t s_startNs = 0;
                    static uint64_t s_lastVsync = 0;
                    static uint64_t s_lastSnap = 0;
                    static uint64_t s_lastPresent = 0;
                    static uint64_t s_lastAttempt = 0;
                    static uint32_t s_lastCsc = 0, s_lastBdec = 0;
                    static int64_t s_lastOwn[8] = {}, s_lastWait[8] = {};
                    const int64_t nowHost = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now().time_since_epoch())
                                                .count();
                    if (!s_startNs) s_startNs = nowHost;
                    const uint64_t vsyncNow = ps2_syscalls::GetCurrentVSyncTick();
                    const uint64_t snapNow = ps2GsVblankSeq();
                    const uint32_t csc = ps2_ipu::g_dbgCsc.load(), bdec = ps2_ipu::g_dbgBdec.load();
                    const uint64_t loopNow = hostLoop;
                    heartbeatOut << "[perf] hostLoop=" << loopNow
                              << " elapsedms=" << (nowHost - s_startNs) / 1000000
                              << " hostms=" << (s_lastNs ? (nowHost - s_lastNs) / 1000000 : 0)
                              << " vsync=" << vsyncNow << "(+" << (vsyncNow - s_lastVsync) << ")"
                              << " snap=" << snapNow << "(+" << (snapNow - s_lastSnap) << ")"
                              << " presentTry=+" << (presentAttempts - s_lastAttempt)
                              << " repeats=" << ps2GsDisplayRepeats()
                              << " presentOk=+" << (presentSuccesses - s_lastPresent)
                              << " csc=" << (csc - s_lastCsc) << " bdec=" << (bdec - s_lastBdec) << " own/wait ms:";
                    for (int t : {1, 5, 6, 7})
                    {
                        const int64_t own = ps2_sched::g_ownNs[t].load(), wait = ps2_sched::g_waitNs[t].load();
                        heartbeatOut << " t" << t << "=" << (own - s_lastOwn[t]) / 1000000 << "/" << (wait - s_lastWait[t]) / 1000000;
                        s_lastOwn[t] = own;
                        s_lastWait[t] = wait;
                    }
                    static uint32_t s_lastRaised[16] = {}, s_lastHandled[16] = {};
                    heartbeatOut << " dmac raised/handled:";
                    for (int ch : {0, 1, 2, 3, 4, 8, 9})
                    {
                        const uint32_t ra = ps2_syscalls::g_dbgDmacRaised[ch].load(), ha = ps2_syscalls::g_dbgDmacHandled[ch].load();
                        heartbeatOut << " ch" << ch << "=" << (ra - s_lastRaised[ch]) << "/" << (ha - s_lastHandled[ch]);
                        s_lastRaised[ch] = ra;
                        s_lastHandled[ch] = ha;
                    }
                    static uint64_t s_lastSpr[6] = {};
                    heartbeatOut << " sprKpx(untex/pt/bil/pt1:1/bil1:1/abe):";
                    for (int i = 0; i < 6; ++i)
                    {
                        const uint64_t v = g_dbgSpritePx[i].load();
                        heartbeatOut << (i ? "/" : " ") << (v - s_lastSpr[i]) / 1000;
                        s_lastSpr[i] = v;
                    }
                    {
                        static uint32_t s_lastRuns[8] = {};
                        heartbeatOut << " modalPresents=" << g_modalPresents.load();
                        heartbeatOut << " present-runs(1..7+):";
                        for (int i = 1; i < 8; ++i)
                        {
                            const uint32_t v = g_presentRunHist[i].load();
                            heartbeatOut << (i > 1 ? "/" : " ") << (v - s_lastRuns[i]);
                            s_lastRuns[i] = v;
                        }
                    }
                    heartbeatOut << std::endl;
                    s_lastNs = nowHost;
                    s_lastVsync = vsyncNow;
                    s_lastSnap = snapNow;
                    s_lastPresent = presentSuccesses;
                    s_lastAttempt = presentAttempts;
                    s_lastCsc = csc;
                    s_lastBdec = bdec;
                }
                s_pcHist.clear();
                const auto r = s_raHist.sorted();
                heartbeatOut << "[hot-ra]";
                for (size_t i = 0; i < 6 && i < r.size(); ++i)
                    heartbeatOut << " 0x" << std::hex << r[i].first << "(" << std::dec << r[i].second << ")";
                heartbeatOut << std::endl;
                s_raHist.clear();
            }
        }
        {
            const std::string text = heartbeatOut.str();
            if (!text.empty())
                std::fwrite(text.data(), 1, text.size(), stderr);
        }
#endif
        if (reoHeadless)
        {
            // No GL: just pace the loop so the game threads run in real time.
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }

        // One present per guest vblank (D40): wait until the vsync tick advances (bounded so
        // the window stays responsive when the guest clock is not running).
        {
            static uint64_t s_presentedSeq = 0;
            s_presentedSeq = ps2GsWaitVblank(s_presentedSeq, 50);
        }

        ++presentAttempts;
        presentFrame(false);

        if (WindowShouldClose())
        {
            RUNTIME_LOG("[run] window close requested, breaking out of loop");
            requestStop();
            break;
        }
    }

    requestStop();

    // The loop can exit while the failure went unnoticed only if guest threads
    // already died for the same cause; the first backend error is still the
    // authoritative report and must be visible either way.
    if (!graphicsFailureReported && ps2GsBackendFailureActive())
    {
        graphicsFailureReported = true;
        RUNTIME_LOG("[run] graphics backend failure: " << ps2GsBackendFailureMessage()
                  << "; orderly shutdown requested" << std::endl);
        requestStop();
    }

    const auto joinDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!gameThreadFinished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < joinDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (gameThread.joinable())
    {
        if (gameThreadFinished.load(std::memory_order_acquire))
        {
            gameThread.join();
        }
        else
        {
            std::cerr << "[run] game thread still stopping after 2 seconds; preserving runtime until joined" << std::endl;
            gameThread.join();
        }
    }

    const auto workerDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (g_activeThreads.load(std::memory_order_relaxed) > 0 &&
           std::chrono::steady_clock::now() < workerDeadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (g_activeThreads.load(std::memory_order_relaxed) > 0)
    {
        requestStop();
        const auto finalWorkerDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (g_activeThreads.load(std::memory_order_relaxed) > 0 &&
               std::chrono::steady_clock::now() < finalWorkerDeadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    if (g_activeThreads.load(std::memory_order_relaxed) > 0)
        std::cerr << "[run] guest workers still stopping; preserving runtime until joined" << std::endl;
    ps2_syscalls::joinInterruptWorker();
    ps2_syscalls::joinAllGuestHostThreads();
    joinExternalWorkersOrTerminate();
    reo_async_vif::shutdown(m_memory);
    ps2GsJoinWorker();
    ps2GsJoinRasterWorkers();
    ps2_syscalls::finishRuntimeStop();

    s_presentFrame = nullptr;
    if (!reoHeadless)
    {
        // The GS owner has already joined and retired every GPU image/fence.
        reo_gpu_present::publishTarget({});
        if (frameTex.id) UnloadTexture(frameTex);
        CloseWindow();
    }

    const int remainingThreads = g_activeThreads.load(std::memory_order_relaxed);
    RUNTIME_LOG("[run] exiting loop, activeThreads=" << remainingThreads);
    if (remainingThreads > 0)
    {
        std::cerr << "[run] warning: " << remainingThreads
                  << " guest worker thread(s) still active during shutdown." << std::endl;
    }
}
