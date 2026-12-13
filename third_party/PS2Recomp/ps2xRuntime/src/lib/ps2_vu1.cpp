#include "vu_whole_program.h"
#include "runtime/ps2_vu1.h"
#include "vu_specialized_route.h"
#include "vu_native_geometry_route.h"
#include "vu_program_collection.h"
#include "vif_launch_overhead.h"
#include "vu_cost_attribution.h"
#include <stdexcept>
#include "runtime/ps2_gs_gpu.h"
#include "runtime/ps2_gif_arbiter.h"
#include "runtime/ps2_memory.h"
#include "ps2_log.h"
#include "resident_vif_commands.h"
#include <atomic>
#include <array>
#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <memory>
#include <filesystem>
#include <iostream>
#include <limits>
#include <vector>

#if defined(_M_X64) || defined(_M_IX86) || defined(__SSE2__)
#include <emmintrin.h>
#define REO_VU_PACKED_SSE2 1
#endif

bool ps2VifKickVuProfileActive() noexcept;
void ps2VifKickStageRecord(unsigned,uint64_t,uint64_t,uint64_t) noexcept;
void ps2VifKickVuProfileRecord(uint64_t ns, uint32_t cycles, bool capped) noexcept;
void ps2VifKickVuSpecializedRecord(bool selected, uint64_t blocks, uint64_t pairs) noexcept;
void ps2VifKickVuNativeGeometryRecord(uint64_t loops,uint64_t vertices,uint64_t pairs) noexcept;
void ps2VifKickVuNativeGeometryTimingRecord(uint64_t attempts,uint64_t ns) noexcept;

namespace
{
#if defined(REO_VU_PACKED_SSE2)
    // Preserve the original scalar path for all nonfinite inputs, including
    // NaN payload/operand selection. Finite operations retain separate rounding.
    inline bool vuPackedFinite(__m128 value)
    {
        const __m128i exponent=_mm_set1_epi32(0x7F800000);
        const __m128i bits=_mm_and_si128(_mm_castps_si128(value),exponent);
        return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(bits,exponent)))==0;
    }
    inline void vuPackedDest(float* dst,__m128 result,uint8_t dest)
    {
        if(dest==15) { _mm_storeu_ps(dst,result);return; }
        alignas(16) static constexpr uint32_t masks[16][4]={
            {0,0,0,0},{0,0,0,~0u},{0,0,~0u,0},{0,0,~0u,~0u},
            {0,~0u,0,0},{0,~0u,0,~0u},{0,~0u,~0u,0},{0,~0u,~0u,~0u},
            {~0u,0,0,0},{~0u,0,0,~0u},{~0u,0,~0u,0},{~0u,0,~0u,~0u},
            {~0u,~0u,0,0},{~0u,~0u,0,~0u},{~0u,~0u,~0u,0},{~0u,~0u,~0u,~0u}};
        const __m128 mask=_mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(masks[dest])));
        const __m128 previous=_mm_loadu_ps(dst);
        _mm_storeu_ps(dst,_mm_or_ps(_mm_and_ps(mask,result),_mm_andnot_ps(mask,previous)));
    }
    inline bool vuPackedBroadcast(float* dst,const float* src,float scalar,const float* acc,uint8_t dest)
    {
        const __m128 source=_mm_loadu_ps(src),broadcast=_mm_set1_ps(scalar);
        if(!vuPackedFinite(source)||!vuPackedFinite(broadcast)) return false;
        __m128 accumulator;
        if(acc) {accumulator=_mm_loadu_ps(acc);if(!vuPackedFinite(accumulator)) return false;}
        // Baseline MSVC MADDbc/MADDAbc: broadcast*source, then product+ACC.
        // MULA's x lane has reversed multiply operands; finite inputs have the
        // same bits in both orders. Nonfinite values stay on the scalar path.
        __m128 result=_mm_mul_ps(broadcast,source);
        if(acc) result=_mm_add_ps(result,accumulator);
        vuPackedDest(dst,result,dest);return true;
    }
#endif
    std::atomic<uint32_t> s_debugVu1XgkickCount{0};
    std::atomic<uint32_t> s_debugVu1RunCount{0};

    // Opt-in timing of a complete synchronous call, without instruction logging.
    struct VuRunTiming
    {
        using Clock = std::chrono::steady_clock;
        struct Config { bool enabled=false; double after=0, until=0; uint32_t limit=64; int64_t minUs=10000; };
        static const Config& config()
        {
            static const Config value=[] {
                Config c;
                const char* at=std::getenv("REO_VU1_TIMING_AT");
                if(!at || !*at) return c;
                const char* dump=std::getenv("REO_VU1_DUMP");
                if(dump && *dump) return c; // Keep file-capture overhead out of this measurement.
                c.enabled=true;c.after=std::max(0.0,std::atof(at));
                if(const char* v=std::getenv("REO_VU1_TIMING_UNTIL")) c.until=std::max(0.0,std::atof(v));
                if(const char* v=std::getenv("REO_VU1_TIMING_LIMIT")) c.limit=std::min(512ul,std::strtoul(v,nullptr,10));
                if(const char* v=std::getenv("REO_VU1_TIMING_MIN_US")) c.minUs=std::max<int64_t>(0,std::strtoll(v,nullptr,10));
                return c;
            }();
            return value;
        }
        static std::atomic<uint32_t>& records() { static std::atomic<uint32_t> count{0};return count; }
        Clock::time_point started{};
        double elapsed=0;
        uint32_t startPC=0,startKicks=0;
        bool active=false;
        bool kickProfile=false;
        Clock::time_point kickStart{};
        bool programCost=false;
        uint32_t profileStartPC=0u;
        vu_cost_attribution::Snapshot costStart{};
        explicit VuRunTiming(uint32_t pc)
        {
            kickProfile=ps2VifKickVuProfileActive();
            if(kickProfile) {
                kickStart=Clock::now();
                programCost=vu_cost_attribution::active();
                if(programCost){profileStartPC=pc;costStart=vu_cost_attribution::beginLaunch();}
            }
            const auto& c=config();
            if(!c.enabled || !c.limit || records().load(std::memory_order_relaxed)>=c.limit) return;
            static const auto epoch=[] {
                const auto value=Clock::now();
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
                const auto& settings=config();
                std::fprintf(stderr,"[VU1-TIMING-CONFIG] epoch_ns=%lld after=%.6f until=%.6f limit=%u min_us=%lld\n",
                    static_cast<long long>(ns),settings.after,settings.until,settings.limit,static_cast<long long>(settings.minUs));
                return value;
            }();
            started=Clock::now();elapsed=std::chrono::duration<double>(started-epoch).count();
            if(elapsed<c.after || (c.until>0 && elapsed>c.until)) return;
            active=true;startPC=pc;startKicks=s_debugVu1XgkickCount.load(std::memory_order_relaxed);
        }
        void finish(uint32_t cycles,uint32_t maxCycles,const VU1State& state,bool ended,bool bounds,
            const vu_specialized::Program* selected,uint64_t unknownPrefix,uint64_t nativeNs,
            uint64_t nativePairs,uint64_t matchedPairs,uint64_t nativeLoops,uint64_t attempts) const
        {
            if(kickProfile) {
                const uint64_t wallNs=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-kickStart).count());
                ps2VifKickVuProfileRecord(wallNs,cycles,!ended && !bounds && cycles==maxCycles);
                if(programCost)vu_cost_attribution::recordRun(selected,unknownPrefix,profileStartPC,costStart,
                    wallNs,nativeNs,cycles,nativePairs,matchedPairs,nativeLoops,attempts);
            }
            if(!active) return;
            const auto& c=config();
            const auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-started).count();
            const bool exhausted=!ended && !bounds && cycles==maxCycles;
            if(us<c.minUs && !(exhausted && maxCycles>=65536u)) return;
            const uint32_t index=records().fetch_add(1,std::memory_order_relaxed);
            if(index>=c.limit) return;
            const uint32_t kicks=s_debugVu1XgkickCount.load(std::memory_order_relaxed)-startKicks;
            std::fprintf(stderr,"[VU1-TIMING] n=%u elapsed=%.6f wall_us=%lld cycles=%u max_cycles=%u start_pc=%04x end_pc=%04x ended=%u ebit=%u exhausted=%u stop=%s xgkick=%u\n",
                index,elapsed,static_cast<long long>(us),cycles,maxCycles,startPC,state.pc,unsigned(ended),unsigned(state.ebit),unsigned(exhausted),
                ended?"e_delay":bounds?"code_bounds":"max_cycles",kicks);
        }
    };

    // Opt-in original-input capture. Files are bounded independently of a corrupt
    // interpreter's computed GIF length, and are never submitted to the GS.
    struct VuTraceRecord { uint32_t pc, lower, upper; int32_t vi[16]; };
    struct VuCapture
    {
        std::filesystem::path base;
        std::vector<VuTraceRecord> trace;
        bool active = false;
        struct StagedInput {
            std::array<uint8_t,16384> code{},data{};
            VU1State state{};
            std::array<uint32_t,10> meta{};
        };
        std::unique_ptr<StagedInput> staged;
        std::filesystem::path stagedDirectory;
        uint32_t hitPC=0u,firstHitPair=0u,observedPairs=0u,completedPairs=0u,endPC=0u,outputLimit=0u;
        bool hit=false,complete=false,finishedE=false,finishedBounds=false,finishedCap=false;
        struct HitConfig { bool configured=false,valid=false;uint32_t pc=0u,attemptLimit=65536u; };
        static const HitConfig& hitConfig() {
            static const HitConfig c=[] {
                HitConfig result;
                const char* text=std::getenv("REO_VU1_DUMP_HIT_PC");
                if(!text)return result;
                result.configured=true;
                char* end=nullptr;errno=0;
                const unsigned long value=std::strtoul(text,&end,0);
                result.valid=*text && end && !*end && !errno && value<=16376u && !(value&7u);
                result.pc=static_cast<uint32_t>(value);
                // Require the existing exact external image filter; a PC alone
                // cannot distinguish unrelated microprograms at the same address.
                const char* image=std::getenv("REO_VU1_DUMP_CODE_IMAGE");
                if(!image||!*image)result.valid=false;
                if(const char* attempts=std::getenv("REO_VU1_DUMP_HIT_SCAN_LIMIT")) {
                    errno=0;end=nullptr;const unsigned long n=std::strtoul(attempts,&end,0);
                    if(!*attempts||!end||*end||errno||!n||n>262144u)result.valid=false;
                    else result.attemptLimit=static_cast<uint32_t>(n);
                }
                std::fprintf(stderr,"[VU1-CAPTURE-HIT-CONFIG] valid=%u pc=%04x scan_limit=%u trace_limit=1024\n",
                    unsigned(result.valid),result.pc,result.attemptLimit);
                return result;
            }();
            return c;
        }
        static bool claim(std::atomic<uint32_t>& count,uint32_t limit,uint32_t& index) noexcept {
            uint32_t value=count.load(std::memory_order_relaxed);
            while(value<limit) {
                if(count.compare_exchange_weak(value,value+1u,std::memory_order_relaxed)) {
                    index=value;return true;
                }
            }
            return false;
        }
        static bool write(const std::filesystem::path& path, const void* bytes, size_t size)
        {
            if (FILE* out = std::fopen(path.string().c_str(), "wb")) {
                const bool written=std::fwrite(bytes,1,size,out)==size;
                const bool closed=std::fclose(out)==0;
                return written&&closed;
            }
            return false;
        }
        // Optional immutable external image filter. Configuration/file IO occurs
        // only after DUMP is enabled; no diagnostic image enters the GS/runtime.
        static bool exactImageAllowed(const uint8_t* code,uint32_t codeSize)
        {
            struct Filter { bool configured=false,valid=false;std::array<uint8_t,16384> image{}; };
            static const Filter filter=[] {
                Filter result;
                const char* path=std::getenv("REO_VU1_DUMP_CODE_IMAGE");
                if(!path)return result; // Unset retains existing capture behavior.
                result.configured=true;
                if(*path)if(FILE* file=std::fopen(path,"rb")) {
                    const size_t bytes=std::fread(result.image.data(),1,result.image.size(),file);
                    const int trailing=std::fgetc(file);
                    result.valid=bytes==result.image.size()&&trailing==EOF&&!std::ferror(file);
                    if(std::fclose(file)!=0)result.valid=false;
                }
                if(!result.valid)
                    std::fprintf(stderr,"[VU1-CAPTURE-FILTER] invalid configured image; capture disabled\n");
                return result;
            }();
            return !filter.configured || (filter.valid&&code&&codeSize==filter.image.size()&&
                std::memcmp(code,filter.image.data(),filter.image.size())==0);
        }
        VuCapture(uint8_t* code, uint32_t codeSize, uint8_t* data, uint32_t dataSize,
                  const VU1State& state, PS2Memory* memory, uint32_t maxCycles)
        {
            // Launch-time option, cached like the other dump settings below: this
            // constructor runs on every VU1 launch (~1.3k/s in a room), and a CRT
            // getenv here was ~10% of the guest thread (2026-10-18 profile).
            static const std::string s_dumpDir = [] {
                const char* value = std::getenv("REO_VU1_DUMP");
                return std::string(value ? value : "");
            }();
            if (s_dumpDir.empty()) return;
            const char* dir = s_dumpDir.c_str();
            const auto& hitSettings=hitConfig();
            if(hitSettings.configured) {
                if(!hitSettings.valid || !code || codeSize>16384u ||
                   hitSettings.pc+8u>codeSize || !data || !dataSize || dataSize>16384u)return;
                // Original-only capture work must not contaminate explicit VIF
                // profile/overhead windows. This affects HIT_PC mode only.
                if(ps2VifKickVuProfileActive()||vif_launch_overhead::active())return;
            }
            // Full image comparison precedes program/gate/bounded quota use.
            if(!exactImageAllowed(code,codeSize))return;
            // Character geometry (original descriptor 0x230640) uses a different
            // microprogram from the static room. Filter before arming/budget so
            // room draws cannot exhaust a requested weighted-program capture.
            // This identifies the program; actor ownership is checked offline
            // against the original actor/geometry/allocator pointer chain.
            if (const char* program = std::getenv("REO_VU1_DUMP_PROGRAM"))
            {
                if (std::strcmp(program, "weighted") == 0)
                {
                    if (!code || codeSize < 8u) return;
                    uint32_t firstPair[2];
                    std::memcpy(firstPair, code, sizeof(firstPair));
                    if (firstPair[0] != 0x01E10003u || firstPair[1] != 0x000002FFu)
                        return;
                }
                else if (*program)
                    return; // Unknown opt-in filter must not silently capture everything.
            }
            uint32_t limit = 128;
            if (const char* value = std::getenv("REO_VU1_DUMP_LIMIT"))
                limit = std::min(512ul, std::strtoul(value, nullptr, 10));
            if (!limit) return;
            // Observe original RAM only. As with VIF diagnostics, once the
            // gate/time condition arms, later phase changes do not disarm it.
            // No clocks/configuration are touched when DUMP is unset above.
            static const auto first = std::chrono::steady_clock::now();
            static const double afterSeconds = [] {
                const char* value = std::getenv("REO_VU1_DUMP_AT");
                return value ? std::max(0.0, std::atof(value)) : 0.0;
            }();
            static const bool hasGate = std::getenv("REO_VU1_DUMP_GATE") != nullptr;
            static const uint32_t gate = [] {
                const char* value = std::getenv("REO_VU1_DUMP_GATE");
                return value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : 0u;
            }();
            static const uint32_t gateMask = [] {
                const char* value = std::getenv("REO_VU1_DUMP_MASK");
                return value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : 0xFFFFFFFFu;
            }();
            static const uint32_t gateValue = [] {
                const char* value = std::getenv("REO_VU1_DUMP_VALUE");
                return value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : 0u;
            }();
            static std::atomic<bool> armed{false};
            if (!armed.load(std::memory_order_relaxed))
            {
                if (afterSeconds > 0.0 &&
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - first).count() < afterSeconds)
                    return;
                if (hasGate)
                {
                    if (!memory || !memory->getRDRAM() || gate > PS2_RAM_SIZE - sizeof(uint32_t))
                        return;
                    uint32_t word = 0;
                    std::memcpy(&word, memory->getRDRAM() + gate, sizeof(word));
                    if ((word & gateMask) != (gateValue & gateMask))
                        return;
                }
                armed.store(true, std::memory_order_relaxed);
            }
            if(hitSettings.configured) {
                // Nonhits consume only the separate bounded scan-attempt budget.
                // Output quota is reserved after the full original call finishes.
                if(s_debugVu1RunCount.load(std::memory_order_relaxed)>=limit)return;
                static std::atomic<uint32_t> scanAttempts{0u};
                uint32_t scanIndex=0u;
                if(!claim(scanAttempts,hitSettings.attemptLimit,scanIndex))return;
                try {
                    staged=std::make_unique<StagedInput>();
                    std::memcpy(staged->code.data(),code,codeSize);
                    std::memcpy(staged->data.data(),data,dataSize);
                    std::memcpy(&staged->state,&state,sizeof(state));
                    staged->meta={0x31555652u,1u,codeSize,dataSize,maxCycles,
                        memory?memory->vif1_regs.top:0u,memory?memory->vif1_regs.tops:0u,
                        state.itop,uint32_t(sizeof(VU1State)),uint32_t(sizeof(VuTraceRecord))};
                    stagedDirectory=dir;
                    trace.reserve(1024u);
                    hitPC=hitSettings.pc;outputLimit=limit;active=true;
                } catch (...) { staged.reset();active=false; }
                return; // Staged original input has not been published yet.
            }
            // Pre-gate microprogram calls must not consume the bounded budget.
            const uint32_t index = s_debugVu1RunCount.fetch_add(1, std::memory_order_relaxed);
            if (index >= limit) return;
            std::error_code error;
            std::filesystem::create_directories(dir, error);
            if (error) return;
            char name[40]; std::snprintf(name, sizeof(name), "vu1-run-%04u", index);
            base = std::filesystem::path(dir) / name;
            write(base.string()+".code.bin", code, std::min(codeSize, 16384u));
            write(base.string()+".data.bin", data, std::min(dataSize, 16384u));
            write(base.string()+".state.bin", &state, sizeof(state));
            const uint32_t meta[] = {0x31555652u, 1, codeSize, dataSize, maxCycles,
                memory ? memory->vif1_regs.top : 0, memory ? memory->vif1_regs.tops : 0,
                state.itop, uint32_t(sizeof(VU1State)), uint32_t(sizeof(VuTraceRecord))};
            write(base.string()+".meta.bin", meta, sizeof(meta));
            trace.reserve(1024); active = true;
        }
        void step(const VU1State& state, uint32_t lower, uint32_t upper)
        {
            if (!active) return;
            if(staged) {
                // Detect before the trace cap: clipping can start after thousands
                // of original pairs, beyond the first1024 trace records.
                if(!hit && state.pc==hitPC) {hit=true;firstHitPair=observedPairs;}
                ++observedPairs;
            }
            if(trace.size()>=1024u)return;
            VuTraceRecord record{state.pc, lower, upper, {}};
            std::memcpy(record.vi, state.vi, sizeof(record.vi)); trace.push_back(record);
        }
        void finish(uint32_t pairs,uint32_t maxPairs,const VU1State& state,bool ended,bool bounds) noexcept {
            if(!staged)return;
            complete=true;completedPairs=pairs;endPC=state.pc;
            finishedE=ended;finishedBounds=bounds;finishedCap=!ended&&!bounds&&pairs==maxPairs;
        }
        ~VuCapture() noexcept
        {
            if(!staged) {
                if(active)write(base.string()+".trace.bin",trace.data(),trace.size()*sizeof(VuTraceRecord));
                return;
            }
            // Never publish input or consume output quota for a nonhit or an
            // exception-unwound incomplete original call. No guest side effects.
            if(!active||!hit||!complete)return;
            try {
                std::error_code error;
                std::filesystem::create_directories(stagedDirectory,error);
                if(error)return;
                uint32_t index=0u;
                if(!claim(s_debugVu1RunCount,outputLimit,index))return;
                char name[40];std::snprintf(name,sizeof(name),"vu1-run-%04u",index);
                base=stagedDirectory/name;
                bool ok=write(base.string()+".code.bin",staged->code.data(),staged->meta[2]);
                ok=write(base.string()+".data.bin",staged->data.data(),staged->meta[3])&&ok;
                ok=write(base.string()+".state.bin",&staged->state,sizeof(staged->state))&&ok;
                ok=write(base.string()+".meta.bin",staged->meta.data(),sizeof(staged->meta))&&ok;
                ok=write(base.string()+".trace.bin",trace.data(),trace.size()*sizeof(VuTraceRecord))&&ok;
                // Marker is LAST and only follows successful start-input files.
                // HIT1,v1,PC,zero-based first pair,observed/completed pairs,
                // endPC,E/bounds/cap flags,tracecount,original entryPC.
                const uint32_t marker[]={0x31544948u,1u,hitPC,firstHitPair,observedPairs,
                    completedPairs,endPC,uint32_t(finishedE),uint32_t(finishedBounds),
                    uint32_t(finishedCap),uint32_t(trace.size()),staged->state.pc};
                if(ok)ok=write(base.string()+".hit.bin",marker,sizeof(marker));
                if(!ok)std::fprintf(stderr,"[VU1-CAPTURE-HIT] incomplete output index=%u pc=%04x\n",index,hitPC);
            } catch (...) {
                std::fprintf(stderr,"[VU1-CAPTURE-HIT] output failed pc=%04x\n",hitPC);
            }
        }
    };
}

// Instruction field extraction helpers
static inline uint8_t DEST(uint32_t i) { return (uint8_t)((i >> 21) & 0xF); }
static inline uint8_t FT(uint32_t i) { return (uint8_t)((i >> 16) & 0x1F); }
static inline uint8_t FS(uint32_t i) { return (uint8_t)((i >> 11) & 0x1F); }
static inline uint8_t FD(uint32_t i) { return (uint8_t)((i >> 6) & 0x1F); }
static inline uint8_t BC(uint32_t i) { return (uint8_t)(i & 0x3); }

// Lower instruction field helpers
static inline uint8_t LIT(uint32_t i) { return (uint8_t)((i >> 16) & 0xF); }
static inline uint8_t LIS(uint32_t i) { return (uint8_t)((i >> 11) & 0xF); }
static inline uint8_t LID(uint32_t i) { return (uint8_t)((i >> 6) & 0xF); }
static inline int16_t IMM11(uint32_t i) { return (int16_t)(int32_t)((int32_t)(i << 21) >> 21); }
static inline int16_t IMM15(uint32_t i)
{
    uint32_t lo11 = i & 0x7FF;
    uint32_t hi4 = (i >> 21) & 0xF;
    uint32_t raw = (hi4 << 11) | lo11;
    return (int16_t)(int32_t)((int32_t)(raw << 17) >> 17);
}

VU1Interpreter::VU1Interpreter()
{
    reset();
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f; // VF0.w = 1.0
    m_state.q = 1.0f;
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return vf[bc & 3];
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8)
        dst[0] = result[0]; // x
    if (dest & 0x4)
        dst[1] = result[1]; // y
    if (dest & 0x2)
        dst[2] = result[2]; // z
    if (dest & 0x1)
        dst[3] = result[3]; // w
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t itop,
                             uint32_t maxCycles)
{
    m_state.pc = startPC;
    m_state.ebit = false;
    m_state.itop = itop;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t itop, uint32_t maxCycles)
{
    m_state.ebit = false;
    m_state.itop = itop;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

namespace {
// Opt-in VU1 program census (REO_VU_CENSUS_AT=<seconds>, REO_VU_CENSUS_SECONDS=<window, default 10>).
// Per code image: launches, wall time, executed pairs, pairs handled by specialised/native blocks.
// Prints the top programs once after the window. Off (one cached check) when unset.
struct VuCensus {
    struct Stats { uint64_t launches=0, ns=0, pairs=0, matched=0; bool specialized=false, native=false; };
    double at=-1, seconds=10;
    std::chrono::steady_clock::time_point epoch=std::chrono::steady_clock::now();
    std::unordered_map<uint64_t, Stats> stats;
    bool printed=false;
    static VuCensus& get() {
        static VuCensus c=[] {
            VuCensus v;
            if (const char* e=std::getenv("REO_VU_CENSUS_AT")) v.at=std::max(0.0, std::atof(e));
            if (const char* e=std::getenv("REO_VU_CENSUS_SECONDS")) v.seconds=std::max(1.0, std::atof(e));
            return v;
        }();
        return c;
    }
    double now() const { return std::chrono::duration<double>(std::chrono::steady_clock::now()-epoch).count(); }
    bool active() { if (at<0 || printed) return false; const double t=now(); if (t<at) return false;
        if (t>=at+seconds) { report(); return false; } return true; }
    void report() {
        printed=true;
        std::vector<std::pair<uint64_t, Stats>> rows(stats.begin(), stats.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b){ return a.second.ns>b.second.ns; });
        uint64_t total=0; for (const auto& r : rows) total+=r.second.ns;
        std::fprintf(stderr, "[VU-CENSUS] window=%.1fs programs=%zu totalMs=%.1f\n", seconds, rows.size(), total/1e6);
        for (size_t i=0; i<rows.size() && i<20; ++i) {
            const auto& s=rows[i].second;
            std::fprintf(stderr, "[VU-CENSUS] image=%016llx launches=%llu ms=%.2f share=%.1f%% pairs=%llu matched=%.1f%% specialized=%d native=%d\n",
                (unsigned long long)rows[i].first, (unsigned long long)s.launches, s.ns/1e6, total?100.0*s.ns/total:0.0,
                (unsigned long long)s.pairs, s.pairs?100.0*s.matched/s.pairs:0.0, s.specialized?1:0, s.native?1:0);
        }
    }
};
struct VuCensusScope {
    bool on; uint64_t key=0; const uint32_t& cycles; const uint64_t& matched; const void* spec; const void* nat;
    std::chrono::steady_clock::time_point t0;
    VuCensusScope(const uint8_t* code, uint32_t size, const uint32_t& c, const uint64_t& m, const void* s, const void* n)
        : on(VuCensus::get().active()), cycles(c), matched(m), spec(s), nat(n) {
        if (!on) return;
        uint64_t h=1469598103934665603ull; for (uint32_t i=0; i<size; ++i) { h^=code[i]; h*=1099511628211ull; }
        key=h; t0=std::chrono::steady_clock::now();
    }
    ~VuCensusScope() {
        if (!on) return;
        auto& s=VuCensus::get().stats[key];
        ++s.launches; s.ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count());
        s.pairs+=cycles; s.matched+=matched; s.specialized|=spec!=nullptr; s.native|=nat!=nullptr;
    }
};
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    {
        vif_launch_overhead::ProgramObserverScope observation(vif_launch_overhead::active());
        vu_program_collection::recordLaunch(memory, vuCode, codeSize, m_state.pc, maxCycles, m_state.itop);
    }
    VuRunTiming timing(m_state.pc);
    VuCapture capture(vuCode, codeSize, vuData, dataSize, m_state, memory, maxCycles);
    bool branchPending = false;
    uint32_t branchTarget = 0;
    bool ended=false,bounds=false;
    uint32_t cycle=0;
    uint64_t matchedBlocks=0, matchedPairs=0;
    uint64_t nativeLoops=0,nativeVertices=0,nativePairs=0;
    uint64_t nativeAttempts=0,nativeAttemptNs=0;
    const auto* specializedProgram = vu_specialized::selectProgram(
        vuCode, codeSize, vuData, dataSize, capture.active);
    const auto* nativeProgram=vu_native_geometry::selectProgram(
        specializedProgram,vuCode,codeSize,vuData,dataSize,&m_state,capture.active);
    VuCensusScope census(vuCode, codeSize, cycle, matchedPairs, specializedProgram, nativeProgram);
    // Whole-program AOT (tools/vu_whole_aot, merged from m2-vu-whole-private-basic-proposal) is consulted ONLY for
    // images without a specialized/native table, so existing native kernels keep their path. selectProgram requires
    // exact image, registered entry, inactive capture and state/code/data disjointness; otherwise the interpreter runs.
#if defined(REO_GAME_FILE2)
    // File #2: its default whole programs are replay-validated byte for byte against this
    // interpreter and run faster than its specialized blocks. Native kernels keep priority.
    const bool wholeFirst = !nativeProgram;
#else
    // REO_VU_WHOLE_FIRST=1 (File #1): a validated default whole program runs before the
    // specialized blocks and native kernels of the same image; without one, unchanged.
    static const bool wholeFirstAll = [] { const char* v = std::getenv("REO_VU_WHOLE_FIRST"); return v && v[0] == '1' && !v[1]; }();
    const bool wholeFirst = wholeFirstAll || !specializedProgram;
#endif
    if (wholeFirst)
    {
        if (const auto* wholeProgram = vu_whole_program::selectProgram(
                vuCode, codeSize, vuData, dataSize, m_state.pc, capture.active, &m_state))
        {
            vu_whole_program::Invocation wholeInvocation{m_state, vuData, dataSize, gs, memory, maxCycles, this,
                +[](void* instance, uint32_t upper) { static_cast<VU1Interpreter*>(instance)->execUpper(upper); },
                +[](void* instance, uint32_t lower, uint8_t* data, uint32_t bytes, GS& output, PS2Memory* owner, uint32_t upper) {
                    static_cast<VU1Interpreter*>(instance)->execLower(lower, data, bytes, output, owner, upper);
                }};
            const auto result = wholeProgram->execute(wholeInvocation);
            if (result.bounds && m_state.pc < codeSize && (m_state.pc & 7u) == 0)
                throw std::logic_error("VU whole executor omitted a valid aligned CFG target");
            if (result.executedPairs > maxCycles || (result.ended && result.bounds) ||
                (!result.ended && !result.bounds && result.executedPairs < maxCycles))
                throw std::logic_error("VU whole executor violated complete launch contract");
            cycle = result.executedPairs;            // census: all pairs ran compiled
            matchedPairs = result.executedPairs;
            if (timing.kickProfile) ps2VifKickVuSpecializedRecord(false, 0, 0);
            timing.finish(result.executedPairs, maxCycles, m_state, result.ended, result.bounds, nullptr, 0, 0, 0, 0, 0, 0);
            capture.finish(result.executedPairs, maxCycles, m_state, result.ended, result.bounds);
            reo_resident_live::recordReplayFinish(result.executedPairs, maxCycles, m_state, result.ended, result.bounds);
            return;
        }
    }
    if (!specializedProgram)
    {
        for (; cycle < maxCycles; ++cycle)
        {
            if (m_state.pc + 8 > codeSize)
            {
                bounds=true;
                break;
            }

            uint32_t lower, upper;
            std::memcpy(&lower, vuCode + m_state.pc, 4);
            std::memcpy(&upper, vuCode + m_state.pc + 4, 4);
            capture.step(m_state, lower, upper);

            bool eBit = (upper >> 30) & 1;
            const uint32_t instructionPC = m_state.pc;
            // The upper I flag makes the lower word a literal, not an instruction.
            // The paired upper operation consumes the previous value of I.
            // Actual upper NOP: secondary table row 11, column 3. Retain
            // I/E flags and all pair scheduling even when its handler is skipped.
            if ((upper & 0x7FFu) != 0x2FFu)
                execUpper(upper);
            if ((upper & 0x80000000u) != 0)
                std::memcpy(&m_state.i, &lower, 4);
            else if (lower != 0x8000033Cu)
                execLower(lower, vuData, dataSize, gs, memory, upper);

            // execLower marks taken branches in bit31; real micro-PCs are 14 bits.
            // Apply a previous branch after this delay pair, including a new branch
            // in the delay slot, whose own target applies after the following pair.
            const bool newBranch = (m_state.pc & 0x80000000u) != 0;
            const uint32_t newTarget = m_state.pc & 0x3FFFu;

            // Enforce VF0 invariant
            m_state.vf[0][0] = 0.0f;
            m_state.vf[0][1] = 0.0f;
            m_state.vf[0][2] = 0.0f;
            m_state.vf[0][3] = 1.0f;
            // Enforce VI0 invariant
            m_state.vi[0] = 0;

            uint32_t nextPC = branchPending ? branchTarget : instructionPC + 8;
            if (nextPC >= codeSize)
                nextPC = 0;
            m_state.pc = nextPC;
            branchPending = newBranch;
            branchTarget = newTarget;

            if (m_state.ebit)
            {
                // A branch in the final E delay pair leaves its target as resume PC.
                if (branchPending) m_state.pc = branchTarget;
                ended=true;
                break;
            }

            if (eBit)
                m_state.ebit = true;
        }
    }
    else
    {
        vu_specialized::Invocation invocation{
            m_state, vuData, dataSize, gs, memory, branchPending, branchTarget, maxCycles, this,
            +[](void* interpreter, uint32_t upper) {
                static_cast<VU1Interpreter*>(interpreter)->execUpper(upper);
            },
            +[](void* interpreter, uint32_t lower, uint8_t* data, uint32_t bytes,
                GS& output, PS2Memory* owner, uint32_t upper) {
                static_cast<VU1Interpreter*>(interpreter)->execLower(lower, data, bytes, output, owner, upper);
            }
        };
        for (; cycle < maxCycles; ++cycle)
        {
            if (m_state.pc + 8 > codeSize)
            {
                bounds=true;
                break;
            }

            // Optional per-game semantic loop. One image/pointer selection per launch;
            // no indirect callback for ordinary PCs and no fixedBlock ABI changes.
            if(nativeProgram && !branchPending && !m_state.ebit && m_state.pc<codeSize && !(m_state.pc&7u))
            {
                const auto* loop=nativeProgram->entryLoops[m_state.pc>>3];
                if(loop && maxCycles-cycle>=loop->minPairs)
                {
                    invocation.remainingPairs=maxCycles-cycle;
                    std::chrono::steady_clock::time_point nativeStarted{};
                    if(timing.kickProfile) nativeStarted=std::chrono::steady_clock::now();
                    const auto result=loop->execute(invocation);
                    if(timing.kickProfile) {
                        ++nativeAttempts;
                        nativeAttemptNs+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now()-nativeStarted).count());
                    }
                    if(result.pairs)
                    {
                        if(result.pairs>invocation.remainingPairs || !result.vertices ||
                           branchPending || m_state.ebit ||
                           !vu_native_geometry::exitAllowed(*loop,m_state.pc,branchTarget))
                            throw std::logic_error("VU native geometry loop violated complete-prefix contract");
                        ++nativeLoops;nativeVertices+=result.vertices;nativePairs+=result.pairs;
                        ++matchedBlocks;matchedPairs+=result.pairs;
                        cycle+=result.pairs-1u;continue;
                    }
                    if(result.vertices)throw std::logic_error("VU native zero-pair refusal returned vertices");
                    // Zero must leave all state/data/branch untouched; independently tested
                    // before adoption. Never execute a generic duplicate after positive work.
                }
            }

            // Nullable indexed lookup: no indirect call for generic PCs.
            if (!branchPending && !m_state.ebit && m_state.pc < codeSize && !(m_state.pc & 7u))
            {
                const auto* block = specializedProgram->entryBlocks[m_state.pc >> 3];
                if (block && maxCycles - cycle >= block->instructionPairs)
                {
                    invocation.remainingPairs = maxCycles - cycle;
                    const uint32_t consumed = block->execute(invocation);
                    if (consumed != block->instructionPairs)
                        throw std::logic_error("VU specialized block violated complete-pair contract");
                    ++matchedBlocks; matchedPairs += consumed;
                    cycle += consumed - 1u;
                    continue;
                }
            }

            uint32_t lower, upper;
            std::memcpy(&lower, vuCode + m_state.pc, 4);
            std::memcpy(&upper, vuCode + m_state.pc + 4, 4);
            capture.step(m_state, lower, upper);

            bool eBit = (upper >> 30) & 1;
            const uint32_t instructionPC = m_state.pc;
            // The upper I flag makes the lower word a literal, not an instruction.
            // The paired upper operation consumes the previous value of I.
            // Actual upper NOP: secondary table row 11, column 3. Retain
            // I/E flags and all pair scheduling even when its handler is skipped.
            if ((upper & 0x7FFu) != 0x2FFu)
                execUpper(upper);
            if ((upper & 0x80000000u) != 0)
                std::memcpy(&m_state.i, &lower, 4);
            else if (lower != 0x8000033Cu)
                execLower(lower, vuData, dataSize, gs, memory, upper);

            // execLower marks taken branches in bit31; real micro-PCs are 14 bits.
            // Apply a previous branch after this delay pair, including a new branch
            // in the delay slot, whose own target applies after the following pair.
            const bool newBranch = (m_state.pc & 0x80000000u) != 0;
            const uint32_t newTarget = m_state.pc & 0x3FFFu;

            // Enforce VF0 invariant
            m_state.vf[0][0] = 0.0f;
            m_state.vf[0][1] = 0.0f;
            m_state.vf[0][2] = 0.0f;
            m_state.vf[0][3] = 1.0f;
            // Enforce VI0 invariant
            m_state.vi[0] = 0;

            uint32_t nextPC = branchPending ? branchTarget : instructionPC + 8;
            if (nextPC >= codeSize)
                nextPC = 0;
            m_state.pc = nextPC;
            branchPending = newBranch;
            branchTarget = newTarget;

            if (m_state.ebit)
            {
                // A branch in the final E delay pair leaves its target as resume PC.
                if (branchPending) m_state.pc = branchTarget;
                ended=true;
                break;
            }

            if (eBit)
                m_state.ebit = true;
        }
    }
    if (timing.kickProfile) ps2VifKickVuSpecializedRecord(specializedProgram != nullptr, matchedBlocks, matchedPairs);
    if(timing.kickProfile)ps2VifKickVuNativeGeometryRecord(nativeLoops,nativeVertices,nativePairs);
    if(timing.kickProfile)ps2VifKickVuNativeGeometryTimingRecord(nativeAttempts,nativeAttemptNs);
    uint64_t unknownPrefix=0u;
    if(timing.programCost && !specializedProgram && vuCode && codeSize>=8u)
        std::memcpy(&unknownPrefix,vuCode,sizeof(unknownPrefix)); // Diagnostic bucket, never admission identity.
    timing.finish(cycle+(ended?1u:0u),maxCycles,m_state,ended,bounds,specializedProgram,
        unknownPrefix,nativeAttemptNs,nativePairs,matchedPairs,nativeLoops,nativeAttempts);
    capture.finish(cycle+(ended?1u:0u),maxCycles,m_state,ended,bounds);
    // Verifier-rejection replay capture: mirror the certified kernel's
    // observable run envelope (executed count, end reason, final PC).
    reo_resident_live::recordReplayFinish(cycle+(ended?1u:0u),maxCycles,m_state,ended,bounds);
}

// ============================================================================
// Upper instructions (FMAC pipeline)
// ============================================================================
void VU1Interpreter::execUpper(uint32_t instr)
{
    uint8_t dest = DEST(instr);
    uint8_t ft = FT(instr);
    uint8_t fs = FS(instr);
    uint8_t fd = FD(instr);
    uint8_t op = instr & 0x3F;

    float *vd = m_state.vf[fd];
    const float *vs = m_state.vf[fs];
    const float *vt = m_state.vf[ft];
    float result[4];

#if defined(REO_VU_PACKED_SSE2)
    if(op>=0x08u&&op<=0x0Bu)
    {
        if(vuPackedBroadcast(vd,vs,vt[op&3u],m_state.acc,dest)) return;
    }
    else if(op>=0x3Cu)
    {
        const unsigned row=(instr>>6)&31u;
        if((row==2u||row==6u)&&vuPackedBroadcast(m_state.acc,vs,vt[op&3u],row==2u?m_state.acc:nullptr,dest)) return;
    }
#endif

    // Upper opcode decoding (bits 5:0 of upper word)
    switch (op)
    {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03: // ADDbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07: // SUBbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x08:
    case 0x09:
    case 0x0A:
    case 0x0B: // MADDbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] + vs[c] * bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x0C:
    case 0x0D:
    case 0x0E:
    case 0x0F: // MSUBbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] - vs[c] * bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x10:
    case 0x11:
    case 0x12:
    case 0x13: // MAXbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > bc) ? vs[c] : bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x14:
    case 0x15:
    case 0x16:
    case 0x17: // MINIbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < bc) ? vs[c] : bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x18:
    case 0x19:
    case 0x1A:
    case 0x1B: // MULbc
    {
        float bc = broadcast(vt, op & 3);
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * bc;
        applyDest(vd, result, dest);
        return;
    }
    case 0x1C: // MULq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * m_state.q;
        applyDest(vd, result, dest);
        return;
    case 0x1D: // MAXi
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > m_state.i) ? vs[c] : m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x1E: // MULi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x1F: // MINIi
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < m_state.i) ? vs[c] : m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x20: // ADDq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + m_state.q;
        applyDest(vd, result, dest);
        return;
    case 0x21: // MADDq
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] + vs[c] * m_state.q;
        applyDest(vd, result, dest);
        return;
    case 0x22: // ADDi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x23: // MADDi
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] + vs[c] * m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x24: // SUBq
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - m_state.q;
        applyDest(vd, result, dest);
        return;
    case 0x25: // MSUBq
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] - vs[c] * m_state.q;
        applyDest(vd, result, dest);
        return;
    case 0x26: // SUBi
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x27: // MSUBi
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] - vs[c] * m_state.i;
        applyDest(vd, result, dest);
        return;
    case 0x28: // ADD
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] + vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x29: // MADD
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] + vs[c] * vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2A: // MUL
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] * vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2B: // MAX
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] > vt[c]) ? vs[c] : vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2C: // SUB
        for (int c = 0; c < 4; c++)
            result[c] = vs[c] - vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2D: // MSUB
        for (int c = 0; c < 4; c++)
            result[c] = m_state.acc[c] - vs[c] * vt[c];
        applyDest(vd, result, dest);
        return;
    case 0x2E: // OPMSUB
        result[0] = m_state.acc[0] - vs[1] * vt[2];
        result[1] = m_state.acc[1] - vs[2] * vt[0];
        result[2] = m_state.acc[2] - vs[0] * vt[1];
        result[3] = 0.0f;
        applyDest(vd, result, dest);
        return;
    case 0x2F: // MINI
        for (int c = 0; c < 4; c++)
            result[c] = (vs[c] < vt[c]) ? vs[c] : vt[c];
        applyDest(vd, result, dest);
        return;

    // Secondary table row is bits10:6, column is the low two opcode bits.
    case 0x3C: case 0x3D: case 0x3E: case 0x3F:
    {
        const unsigned row = (instr >> 6) & 31, column = instr & 3;
        if (row <= 3 || row == 6)
        {
            const float scalar = vt[column];
            for (unsigned c=0; c<4; ++c)
                result[c] = row==0 ? vs[c]+scalar : row==1 ? vs[c]-scalar :
                            row==2 ? m_state.acc[c]+vs[c]*scalar :
                            row==3 ? m_state.acc[c]-vs[c]*scalar : vs[c]*scalar;
            applyDestAcc(result,dest); return;
        }
        if (row == 4 || row == 5)
        {
            static constexpr unsigned shifts[4]={0,4,12,15};
            const float scale = float(uint32_t(1)<<shifts[column]);
            for (unsigned c=0; c<4; ++c)
            {
                if (row==4) { int32_t value; std::memcpy(&value,&vs[c],4); result[c]=float(value)/scale; }
                else
                {
                    const double scaled=double(vs[c])*scale;
                    const int32_t value=scaled>=2147483648.0 ? INT32_MAX :
                        scaled<-2147483648.0 ? INT32_MIN : int32_t(scaled);
                    std::memcpy(&result[c],&value,4);
                }
            }
            applyDest(m_state.vf[ft],result,dest); return;
        }
        if (row==7)
        {
            if (column==3)
            {
                const float limit=std::fabs(vt[3]); uint32_t flags=0;
                for(unsigned c=0;c<3;++c) {
                    if(vs[c]>limit) flags|=1u<<(c*2);
                    if(vs[c]<-limit) flags|=2u<<(c*2);
                }
                m_state.clip=((m_state.clip<<6)|flags)&0xFFFFFFu; return;
            }
            if (column==1) {
                for(unsigned c=0;c<4;++c) result[c]=std::fabs(vs[c]);
                applyDest(m_state.vf[ft],result,dest); return;
            }
            const float scalar=column==0 ? m_state.q : m_state.i;
            for(unsigned c=0;c<4;++c) result[c]=vs[c]*scalar;
            applyDestAcc(result,dest); return;
        }
        if (row==8 || row==9)
        {
            const float scalar=column<2 ? m_state.q : m_state.i;
            for(unsigned c=0;c<4;++c)
                result[c]=(column&1) ? m_state.acc[c]+(row==8?1.0f:-1.0f)*vs[c]*scalar :
                                       vs[c]+(row==8?scalar:-scalar);
            applyDestAcc(result,dest); return;
        }
        if (row==10 && column<3)
        {
            for(unsigned c=0;c<4;++c)
                result[c]=column==0 ? vs[c]+vt[c] : column==1 ? m_state.acc[c]+vs[c]*vt[c] : vs[c]*vt[c];
            applyDestAcc(result,dest); return;
        }
        if (row==11 && column<3)
        {
            if(column==2) {
                result[0]=vs[1]*vt[2];result[1]=vs[2]*vt[0];result[2]=vs[0]*vt[1];
                applyDestAcc(result,dest&14); return;
            }
            for(unsigned c=0;c<4;++c)
                result[c]=column==0 ? vs[c]-vt[c] : m_state.acc[c]-vs[c]*vt[c];
            applyDestAcc(result,dest); return;
        }
        return; // row11/column3 is the actual upper NOP.
    }

    default:
        // NOP / unimplemented upper
        return;
    }
}

// ============================================================================
// Lower instructions
// ============================================================================
void VU1Interpreter::execLower(uint32_t instr, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t upperInstr)
{
    (void)upperInstr;
    if (!vuData || dataSize < 16u) return;

    uint8_t opHi = (instr >> 25) & 0x7F;

    // The lower instruction encoding uses bits 31:25 for the primary opcode
    switch (opHi)
    {
    case 0x00: // LQ (Load Quadword from VU data memory)
    {
        uint8_t it = FT(instr);
        uint8_t is = LIS(instr);
        uint8_t dest = (instr >> 21) & 0xF;
        int16_t imm = IMM11(instr);
        uint32_t addr = ((uint32_t)(int32_t)(m_state.vi[is] + imm)) * 16u;
        addr &= (dataSize - 1);
        if (addr + 16 <= dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, vuData + addr, 16);
            applyDest(m_state.vf[it], tmp, dest);
        }
        return;
    }
    case 0x01: // SQ (Store Quadword to VU data memory)
    {
        uint8_t is = FS(instr);
        uint8_t it = LIT(instr);
        uint8_t dest = (instr >> 21) & 0xF;
        int16_t imm = IMM11(instr);
        uint32_t addr = ((uint32_t)(int32_t)(m_state.vi[it] + imm)) * 16u;
        addr &= (dataSize - 1);
        if (addr + 16 <= dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, vuData + addr, 16);
            if (dest & 0x8)
                tmp[0] = m_state.vf[is][0];
            if (dest & 0x4)
                tmp[1] = m_state.vf[is][1];
            if (dest & 0x2)
                tmp[2] = m_state.vf[is][2];
            if (dest & 0x1)
                tmp[3] = m_state.vf[is][3];
            std::memcpy(vuData + addr, tmp, 16);
        }
        return;
    }
    case 0x04: // ILW (Integer Load Word from VU data memory)
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        uint8_t dest = (instr >> 21) & 0xF;
        int16_t imm = IMM11(instr);
        uint32_t addr = ((uint32_t)(int32_t)(m_state.vi[is] + imm)) * 16u;
        addr &= (dataSize - 1);
        if (addr + 16 <= dataSize)
        {
            int comp = 0;
            if (dest & 0x8)
                comp = 0;
            else if (dest & 0x4)
                comp = 1;
            else if (dest & 0x2)
                comp = 2;
            else
                comp = 3;
            uint32_t v;
            std::memcpy(&v, vuData + addr + comp * 4, 4);
            if (it != 0)
                m_state.vi[it] = (int32_t)(int16_t)(v & 0xFFFF);
        }
        return;
    }
    case 0x05: // ISW (Integer Store Word to VU data memory)
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        uint8_t dest = (instr >> 21) & 0xF;
        int16_t imm = IMM11(instr);
        uint32_t addr = ((uint32_t)(int32_t)(m_state.vi[is] + imm)) * 16u;
        addr &= (dataSize - 1);
        if (addr + 16 <= dataSize)
        {
            uint32_t val = (uint32_t)(uint16_t)(m_state.vi[it] & 0xFFFF);
            if (dest & 0x8)
                std::memcpy(vuData + addr + 0, &val, 4);
            if (dest & 0x4)
                std::memcpy(vuData + addr + 4, &val, 4);
            if (dest & 0x2)
                std::memcpy(vuData + addr + 8, &val, 4);
            if (dest & 0x1)
                std::memcpy(vuData + addr + 12, &val, 4);
        }
        return;
    }
    case 0x08: // IADDIU
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        int16_t imm = (int16_t)(instr & 0x7FF) | ((instr >> 10) & 0x7800);
        if (it != 0)
            m_state.vi[it] = (int16_t)(m_state.vi[is] + imm);
        return;
    }
    case 0x09: // ISUBIU
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        int16_t imm = (int16_t)(instr & 0x7FF) | ((instr >> 10) & 0x7800);
        if (it != 0)
            m_state.vi[it] = (int16_t)(m_state.vi[is] - imm);
        return;
    }
    case 0x10: // FCEQ
    {
        uint32_t imm24 = instr & 0xFFFFFF;
        if (1 != 0)
            m_state.vi[1] = ((m_state.clip & 0xFFFFFF) == imm24) ? 1 : 0;
        return;
    }
    case 0x11: // FCSET
    {
        m_state.clip = instr & 0xFFFFFF;
        return;
    }
    case 0x12: // FCAND
    {
        uint32_t imm24 = instr & 0xFFFFFF;
        if (1 != 0)
            m_state.vi[1] = ((m_state.clip & imm24) != 0) ? 1 : 0;
        return;
    }
    case 0x13: // FCOR
    {
        uint32_t imm24 = instr & 0xFFFFFF;
        if (1 != 0)
            m_state.vi[1] = ((m_state.clip | imm24) == 0xFFFFFF) ? 1 : 0;
        return;
    }
    case 0x14: // FSEQ
    {
        uint16_t imm12 = instr & 0xFFF;
        if (1 != 0)
            m_state.vi[1] = ((m_state.status & 0xFFF) == imm12) ? 1 : 0;
        return;
    }
    case 0x15: // FSSET
    {
        m_state.status = (instr >> 6) & 0xFC0;
        return;
    }
    case 0x16: // FSAND
    {
        uint16_t imm12 = instr & 0xFFF;
        if (1 != 0)
            m_state.vi[1] = (int32_t)(m_state.status & imm12);
        return;
    }
    case 0x17: // FSOR
    {
        uint16_t imm12 = instr & 0xFFF;
        if (1 != 0)
            m_state.vi[1] = ((m_state.status | imm12) == 0xFFF) ? 1 : 0;
        return;
    }
    case 0x1A: // FMAND
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        if (it != 0)
            m_state.vi[it] = (int32_t)(m_state.mac & (uint32_t)(uint16_t)m_state.vi[is]);
        return;
    }
    case 0x18: // FMEQ
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        if (it != 0)
            m_state.vi[it] = ((m_state.mac & 0xFFFF) == (uint32_t)(uint16_t)m_state.vi[is]) ? 1 : 0;
        return;
    }
    case 0x1B: // FMOR
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        if (it != 0)
            m_state.vi[it] = (int32_t)(m_state.mac | (uint32_t)(uint16_t)m_state.vi[is]);
        return;
    }
    case 0x1C: // FCGET
    {
        const uint8_t it=LIT(instr);
        if(it) m_state.vi[it]=int32_t(m_state.clip&0xFFFu);
        return;
    }
    case 0x20: // B (unconditional branch)
    {
        int16_t imm = IMM11(instr);
        uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
        // run() executes the paired delay instruction before this target.
        m_state.pc = target | 0x80000000u;
        return;
    }
    case 0x21: // BAL (Branch and link)
    {
        uint8_t it = LIT(instr);
        int16_t imm = IMM11(instr);
        uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
        if (it != 0)
            m_state.vi[it] = (int32_t)((m_state.pc + 16) / 8);
        m_state.pc = target | 0x80000000u;
        return;
    }
    case 0x24: // JR
    {
        uint8_t is = LIS(instr);
        uint32_t target = ((uint32_t)(uint16_t)m_state.vi[is] * 8u) & 0x3FFF;
        m_state.pc = target | 0x80000000u;
        return;
    }
    case 0x25: // JALR
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        uint32_t target = ((uint32_t)(uint16_t)m_state.vi[is] * 8u) & 0x3FFF;
        if (it != 0)
            m_state.vi[it] = (int32_t)((m_state.pc + 16) / 8);
        m_state.pc = target | 0x80000000u;
        return;
    }
    case 0x28: // IBEQ
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] == (int16_t)m_state.vi[it])
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }
    case 0x29: // IBNE
    {
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] != (int16_t)m_state.vi[it])
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }
    case 0x2C: // IBLTZ
    {
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] < 0)
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }
    case 0x2D: // IBGTZ
    {
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] > 0)
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }
    case 0x2E: // IBLEZ
    {
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] <= 0)
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }
    case 0x2F: // IBGEZ
    {
        uint8_t is = LIS(instr);
        int16_t imm = IMM11(instr);
        if ((int16_t)m_state.vi[is] >= 0)
        {
            uint32_t target = (m_state.pc + 8 + imm * 8) & 0x3FFF;
            m_state.pc = target | 0x80000000u;
        }
        return;
    }

    case 0x40: // Lower special (opcode in bits 5:0)
    {
        uint8_t funct = instr & 0x3F;
        uint8_t it = LIT(instr);
        uint8_t is = LIS(instr);
        uint8_t id = LID(instr);
        uint8_t dest = (instr >> 21) & 0xF;

        switch (funct)
        {
        case 0x30: // IADD
            if (id != 0)
                m_state.vi[id] = (int16_t)(m_state.vi[is] + m_state.vi[it]);
            return;
        case 0x31: // ISUB
            if (id != 0)
                m_state.vi[id] = (int16_t)(m_state.vi[is] - m_state.vi[it]);
            return;
        case 0x32: // IADDI
        {
            int16_t imm5 = int16_t(int32_t(instr << 21) >> 27);
            if (it != 0)
                m_state.vi[it] = (int16_t)(m_state.vi[is] + imm5);
            return;
        }
        case 0x34: // IAND
            if (id != 0)
                m_state.vi[id] = m_state.vi[is] & m_state.vi[it];
            return;
        case 0x35: // IOR
            if (id != 0)
                m_state.vi[id] = m_state.vi[is] | m_state.vi[it];
            return;

        case 0x3C: case 0x3D: case 0x3E: case 0x3F:
        {
            const uint8_t vft=FT(instr), vfs=FS(instr);
            const uint16_t selector=instr&0x7FF;
            switch(selector)
            {
            case 0x33C: // MOVE
            case 0x33D: // MR32
            {
                float tmp[4];
                for(unsigned c=0;c<4;++c) tmp[c]=m_state.vf[vfs][(c+(selector==0x33D))&3];
                applyDest(m_state.vf[vft],tmp,dest); return;
            }
            case 0x3FD: // MFIR
            {
                const int32_t value=int16_t(m_state.vi[is]);float scalar;
                std::memcpy(&scalar,&value,4);float tmp[4]={scalar,scalar,scalar,scalar};
                applyDest(m_state.vf[vft],tmp,dest);return;
            }
            case 0x3FC: // MTIR
            {
                uint32_t value;std::memcpy(&value,&m_state.vf[vfs][(instr>>21)&3],4);
                if(it) m_state.vi[it]=int16_t(value);return;
            }
            case 0x37C: case 0x37E: // LQI / LQD
            {
                if(selector==0x37E && is) m_state.vi[is]=int16_t(m_state.vi[is]-1);
                const uint32_t addr=(uint32_t(uint16_t(m_state.vi[is]))*16u)&(dataSize-1);
                float tmp[4];std::memcpy(tmp,vuData+addr,16);applyDest(m_state.vf[vft],tmp,dest);
                if(selector==0x37C && is) m_state.vi[is]=int16_t(m_state.vi[is]+1);return;
            }
            case 0x37D: case 0x37F: // SQI / SQD
            {
                if(selector==0x37F && it) m_state.vi[it]=int16_t(m_state.vi[it]-1);
                const uint32_t addr=(uint32_t(uint16_t(m_state.vi[it]))*16u)&(dataSize-1);
                for(unsigned c=0;c<4;++c) if(dest&(8u>>c))
                    std::memcpy(vuData+addr+c*4,&m_state.vf[vfs][c],4);
                if(selector==0x37D && it) m_state.vi[it]=int16_t(m_state.vi[it]+1);return;
            }
            case 0x3FE: case 0x3FF: // ILWR / ISWR
            {
                const uint32_t addr=(uint32_t(uint16_t(m_state.vi[is]))*16u)&(dataSize-1);
                for(unsigned c=0;c<4;++c) if(dest&(8u>>c)) {
                    if(selector==0x3FE) { uint16_t value;std::memcpy(&value,vuData+addr+c*4,2);
                        if(it) m_state.vi[it]=int16_t(value); }
                    else { const uint32_t value=uint16_t(m_state.vi[it]);
                        std::memcpy(vuData+addr+c*4,&value,4); }
                }
                return;
            }
            case 0x3BC: case 0x3BD: case 0x3BE: // DIV / SQRT / RSQRT
            {
                const float numerator=m_state.vf[vfs][(instr>>21)&3];
                const float value=m_state.vf[vft][(instr>>23)&3];
                if(selector==0x3BD) m_state.q=std::sqrt(std::fabs(value));
                else { const float denominator=selector==0x3BE ? std::sqrt(std::fabs(value)) : value;
                    m_state.q=denominator!=0 ? numerator/denominator :
                        std::copysign(std::numeric_limits<float>::max(),numerator*std::copysign(1.0f,denominator)); }
                return;
            }
            case 0x3BF: case 0x7BF: return; // WAITQ / WAITP; arithmetic is synchronous.
            case 0x67C: // MFP
            {
                float tmp[4]={m_state.p,m_state.p,m_state.p,m_state.p};
                applyDest(m_state.vf[vft],tmp,dest);return;
            }
            case 0x6BC: // XTOP
                if(it) m_state.vi[it]=int16_t(memory ? memory->vif1_regs.top : 0);return;
            case 0x6BD: // XITOP
                if(it) m_state.vi[it]=int16_t(m_state.itop);return;
            case 0x73C: case 0x73D: case 0x73E: case 0x73F: // ESADD/ERSADD/ELENG/ERLENG
            {
                const float* v=m_state.vf[vfs];const float square=v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
                const float value=(selector&2) ? std::sqrt(square) : square;
                m_state.p=(selector&1) ? (value!=0 ? 1.0f/value : std::numeric_limits<float>::max()) : value;
                return;
            }
            case 0x77E: // ESUM
                {const float* v=m_state.vf[vfs];m_state.p=v[0]+v[1]+v[2]+v[3];return;}
            case 0x7BD: // ERSQRT
            {
                // VU EFU leaves negative inputs unchanged and preserves zero.
                float value=m_state.vf[vfs][(instr>>21)&3];
                if(value>=0) {
                    value=std::sqrt(value);
                    if(value!=0) value=1.0f/value;
                }
                m_state.p=value;return;
            }
            case 0x7BC: case 0x7BE: // ESQRT / ERCPR
            {
                const float value=m_state.vf[vfs][(instr>>21)&3];
                m_state.p=selector==0x7BC ? std::sqrt(std::fabs(value)) :
                    (value!=0 ? 1.0f/value : std::numeric_limits<float>::max());return;
            }
        case 0x6FC: // XGKICK - send GIF packet from VU1 data memory
        {
            if (!vuData || dataSize < 16u)
                return;

            const bool stageProfile=ps2VifKickVuProfileActive();
            using StageClock=std::chrono::steady_clock;
            const auto prepBegin=stageProfile?StageClock::now():StageClock::time_point{};
            auto wrapOffset = [&](uint32_t off) -> uint32_t
            {
                return off % dataSize;
            };

            auto read64Wrap = [&](uint32_t off) -> uint64_t
            {
                uint8_t bytes[8];
                for (uint32_t i = 0; i < 8u; ++i)
                {
                    bytes[i] = vuData[wrapOffset(off + i)];
                }
                uint64_t value = 0;
                std::memcpy(&value, bytes, sizeof(value));
                return value;
            };

            uint32_t addr = ((uint32_t)(uint16_t)m_state.vi[is] & 0x3FFu) * 16u;
            addr = wrapOffset(addr);
            uint32_t pktOff = addr;
            uint32_t totalBytes = 0u;
            uint32_t chainTags = 0u;
            bool done = false;

            for (int safety = 0; safety < 256 && !done; ++safety)
            {
                ++chainTags;
                uint64_t tagLo = read64Wrap(pktOff);
                uint32_t nloop = (uint32_t)(tagLo & 0x7FFFu);
                uint8_t flg = (uint8_t)((tagLo >> 58) & 0x3u);
                uint32_t nreg = (uint32_t)((tagLo >> 60) & 0xFu);
                if (nreg == 0u)
                    nreg = 16u;
                bool eop = ((tagLo >> 15) & 0x1ull) != 0ull;

                uint32_t pktSize = 16u;
                if (flg == 0u)
                {
                    pktSize += nloop * nreg * 16u;
                }
                else if (flg == 1u)
                {
                    uint32_t regs = nloop * nreg;
                    pktSize += regs * 8u;
                    if ((regs & 1u) != 0u)
                        pktSize += 8u;
                }
                else if (flg >= 2u)
                {
                    pktSize += nloop * 16u;
                }

                if (pktSize == 0u)
                    break;

                totalBytes += pktSize;
                pktOff = wrapOffset(pktOff + pktSize);
                if (eop)
                    done = true;
            }

            if (totalBytes == 0u)
            {
                // Verifier-rejection replay capture: the kernel's emitOrderedXg
                // refuses a zero-total chain the CPU silently discards.
                reo_resident_live::recordReplayKick(unsigned(is),unsigned(m_state.vi[is] & 0xFFFFu),addr,0u,0u,false);
                return;
            }
            // Verifier-rejection replay capture: bounded XGKICK chain metrics
            // (kernel envelope: <=256 tags, <=16KiB total, EOP end).
            reo_resident_live::recordReplayKick(unsigned(is),unsigned(m_state.vi[is] & 0xFFFFu),addr,totalBytes,chainTags,done);

            const uint32_t debugIndex = s_debugVu1XgkickCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[vu1:xgkick] idx=" << debugIndex
                                                << " pc=0x" << std::hex << m_state.pc
                                                << " lower=0x" << instr
                                                << " is=" << std::dec << unsigned(is)
                                                << " vi=0x" << std::hex << m_state.vi[is]
                                                << " addr=0x" << std::hex << addr
                                                << " totalBytes=0x" << totalBytes
                                                << std::dec
                                                << " wrap=" << static_cast<uint32_t>((addr + totalBytes > dataSize) ? 1u : 0u)
                                                << " eop=" << static_cast<uint32_t>(done)
                                                << std::endl);
            }

            auto submitPacket=[&](const uint8_t* packet) {
                const auto submitBegin=stageProfile?StageClock::now():StageClock::time_point{};
                if(stageProfile) ps2VifKickStageRecord(0,uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(submitBegin-prepBegin).count()),0,0);
                if(memory) memory->submitGifPacket(GifPathId::Path1,packet,totalBytes);
                else gs.processGIFPacket(packet,totalBytes);
                if(stageProfile) ps2VifKickStageRecord(1,uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(StageClock::now()-submitBegin).count()),totalBytes,0);
            };
            if (addr + totalBytes <= dataSize)
            {
                submitPacket(vuData+addr);
            }
            else
            {
                std::vector<uint8_t> wrappedPacket(totalBytes);
                for (uint32_t i = 0; i < totalBytes; ++i)
                {
                    wrappedPacket[i] = vuData[wrapOffset(addr + i)];
                }

                submitPacket(wrappedPacket.data());
            }
            return;
        }
            default: return; // Remaining random/transcendental instructions are not implemented.
            }
        }
        default:
            return;
        }
    }
    default:
        break;
    }
}
