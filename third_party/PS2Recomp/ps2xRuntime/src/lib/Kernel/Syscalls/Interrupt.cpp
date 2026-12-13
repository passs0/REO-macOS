#include "vblank_music_diag.h"
#include "resident_wait_integration.h"
#include "gs_priv_atomic.h"
#include "Common.h"
#include "Interrupt.h"
#include "ps2_guest_sched.h"
#include "ps2_log.h"
#include "Stubs/GS.h"
#include <algorithm>
#include <atomic>
#include <cstdio>

// Runtime fast-forward set by the game layer (reo_hw_bridge.cpp: the network connecting
// screen runs the game's own timed waits fast). 0 or 1: normal speed.
std::atomic<int> g_reoTurboFactor{0};
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "source_instruction_access.hpp"
#include "irq_cpu_control.h"
#include "irq_cpu_game_receiver.h"

void ps2GsMarkVsync();       // ps2_gs_gpu.cpp: GS worker pacing (D39)
void ps2GsSnapshotDisplay(); // ps2_gs_gpu.cpp: post-flip display snapshot for present (D41)

namespace ps2_syscalls
{
    // [perf] heartbeat: DMA completions raised / delivered to a game handler, per channel.
    std::atomic<uint32_t> g_dbgDmacRaised[16];
    std::atomic<uint32_t> g_dbgDmacHandled[16];

    namespace interrupt_state
    {
        constexpr uint32_t kIntcVblankStart = 2u;
        constexpr uint32_t kIntcVblankEnd = 3u;
        constexpr auto kVblankPeriod = std::chrono::microseconds(16667);
        constexpr int kMaxCatchupTicks = 4;

        std::mutex g_irq_handler_mutex;
        std::mutex g_irq_worker_mutex;
        std::condition_variable g_irq_worker_cv;
        std::mutex g_vsync_flag_mutex;
        std::condition_variable g_vsync_cv;
        std::atomic<bool> g_irq_worker_stop{false};
        std::atomic<bool> g_irq_worker_running{false};
        std::thread g_irq_worker;
        uint32_t g_enabled_intc_mask = 0xFFFFFFFFu;
        uint32_t g_enabled_dmac_mask = 0xFFFFFFFFu;
        std::atomic<uint32_t> g_pending_dmac_mask{0u};
        std::atomic<uint32_t> g_pending_intc_mask{0u};
        uint8_t *g_irq_worker_rdram = nullptr;
        uint64_t g_vsync_tick_counter = 0u;
        VSyncFlagRegistration g_vsync_registration{};
    }

    using namespace interrupt_state;
    thread_local bool t_isIrqWorker = false;
    // Wake metadata only; never a Memory/Runtime callback from the GS owner.
    std::atomic<bool> g_residentCompletionDirty{false};
    std::atomic<PS2Runtime*> g_residentCompletionOwner{nullptr};
    bool residentCompletionOwnerReady(PS2Runtime* runtime)noexcept {
        return runtime && g_residentCompletionOwner.load(std::memory_order_acquire)==runtime &&
            g_irq_worker_running.load(std::memory_order_acquire) && !g_irq_worker_stop.load(std::memory_order_acquire);
    }
    void notifyResidentCompletionOwner()noexcept {
        const char* mode=std::getenv("REO_VIF1_GPU_ASYNC_DMA");
        const char* wait=std::getenv("REO_VIF1_GPU_WAIT_RELEASE");
        if(!mode || std::strcmp(mode,"1") || !wait || std::strcmp(wait,"1"))return;
        // Pair with the wait mutex so a completion cannot miss wait admission.
        {std::lock_guard<std::mutex> guard(g_irq_worker_mutex);g_residentCompletionDirty.store(true,std::memory_order_release);}
        g_irq_worker_cv.notify_all();
    }
    static bool serviceResidentCompletionOwner(PS2Runtime* runtime) {
        if(!runtime || runtime->isStopRequested())return false;
        try {return reo_resident_live::serviceReadyResidentCompletions(runtime->memory());}
        catch(const std::exception& error) {
            std::fprintf(stderr,"[RESIDENT-DMA-COMPLETION-FAIL] %s\n",error.what());
            runtime->requestStop();return false;
        }
        catch(...) {
            std::fputs("[RESIDENT-DMA-COMPLETION-FAIL] unknown worker result\n",stderr);
            runtime->requestStop();return false;
        }
    }

    // Called only after interrupt/alarm/guest workers have joined. These
    // registries and order counters are TU-local in Helpers/Runtime.h;
    // clearing Lifecycle.cpp's copies does not retire the actual handlers.
    void resetInterruptHandlerRegistry()
    {
        std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
        g_intcHandlers.clear();
        g_dmacHandlers.clear();
        g_nextIntcHandlerId = g_nextDmacHandlerId = 1;
        g_intc_head_order = g_dmac_head_order = 0;
        g_intc_tail_order = g_dmac_tail_order = 1000;
        g_enabled_intc_mask = g_enabled_dmac_mask = 0xFFFFFFFFu;
        g_pending_dmac_mask.store(0u, std::memory_order_release);
        g_pending_intc_mask.store(0u, std::memory_order_release);
    }

    // Opt-in evidence for host backpressure: distinguish waiting for the guest
    // CPU from work performed while an original IRQ handler owns it. Declare
    // before GuestExecutionScope so reporting happens after CPU release.
    class ScopedIrqTiming
    {
    public:
        ScopedIrqTiming(const char* kind, uint32_t handler, uint32_t cause)
            : m_kind(kind), m_handler(handler), m_cause(cause)
        {
            static const bool enabled = std::getenv("REO_IRQ_TIMING_LOG") != nullptr;
            m_enabled = enabled;
            if (m_enabled)
            {
                using Clock = std::chrono::steady_clock;
                static const auto epoch = Clock::now();
                static const double afterSeconds = [] {
                    const char* value = std::getenv("REO_IRQ_TIMING_AT");
                    return value ? std::max(0.0, std::strtod(value, nullptr)) : 0.0;
                }();
                m_start = Clock::now();
                m_enabled = std::chrono::duration<double>(m_start - epoch).count() >= afterSeconds;
            }
        }
        void acquired()
        {
            if (m_enabled) m_acquired = std::chrono::steady_clock::now();
        }
        ~ScopedIrqTiming()
        {
            if (!m_enabled || m_acquired == std::chrono::steady_clock::time_point{}) return;
            const auto end = std::chrono::steady_clock::now();
            const auto waitUs = std::chrono::duration_cast<std::chrono::microseconds>(m_acquired - m_start).count();
            const auto holdUs = std::chrono::duration_cast<std::chrono::microseconds>(end - m_acquired).count();
            if (waitUs < 25000 && holdUs < 25000) return;
            static std::atomic<uint32_t> reports{0};
            if (reports.fetch_add(1, std::memory_order_relaxed) >= 128u) return;
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
            std::fprintf(stderr, "[IRQ-TIMING] kind=%s handler=%08x cause=%u waitUs=%lld holdUs=%lld ns=%lld\n",
                         m_kind, m_handler, m_cause, static_cast<long long>(waitUs),
                         static_cast<long long>(holdUs), static_cast<long long>(ns));
        }
    private:
        const char* m_kind;
        uint32_t m_handler, m_cause;
        bool m_enabled = false;
        std::chrono::steady_clock::time_point m_start{}, m_acquired{};
    };

    static void writeGuestU32NoThrow(uint8_t *rdram, uint32_t addr, uint32_t value)
    {
        if (addr == 0u)
        {
            return;
        }

        uint8_t *dst = getMemPtr(rdram, addr);
        if (!dst)
        {
            return;
        }
        std::memcpy(dst, &value, sizeof(value));
    }

    static void writeGuestU64NoThrow(uint8_t *rdram, uint32_t addr, uint64_t value)
    {
        if (addr == 0u)
        {
            return;
        }

        uint8_t *dst = getMemPtr(rdram, addr);
        if (!dst)
        {
            return;
        }
        std::memcpy(dst, &value, sizeof(value));
    }

    static uint32_t readGuestU32NoThrow(uint8_t *rdram, uint32_t addr)
    {
        if (addr == 0u)
        {
            return 0u;
        }

        uint8_t *src = getMemPtr(rdram, addr);
        if (!src)
        {
            return 0u;
        }

        uint32_t value = 0u;
        std::memcpy(&value, src, sizeof(value));
        return value;
    }

    // Nesting depth of DMAC delivery inside a busy-waiting handler (serviceNestedDmac).
    thread_local int t_nestedDmacDepth = 0;

    static uint32_t getAsyncHandlerStackTop(PS2Runtime *runtime)
    {
        constexpr uint32_t kAsyncHandlerStackSize = 0x4000u;
        thread_local PS2Runtime *s_cachedRuntime = nullptr;
        thread_local uint32_t s_cachedStackTop = 0u;
        thread_local uint32_t s_nestedStackTop = 0u;

        if (runtime == nullptr)
        {
            return PS2_RAM_SIZE - 0x10u;
        }

        // A nested handler must not reuse the interrupted handler's stack.
        if (t_nestedDmacDepth > 0)
        {
            if (s_nestedStackTop == 0u)
                s_nestedStackTop = runtime->reserveAsyncCallbackStack(kAsyncHandlerStackSize, 16u);
            if (s_nestedStackTop != 0u)
                return s_nestedStackTop;
        }

        if (s_cachedRuntime != runtime || s_cachedStackTop == 0u)
        {
            s_cachedRuntime = runtime;
            s_cachedStackTop = runtime->reserveAsyncCallbackStack(kAsyncHandlerStackSize, 16u);
        }

        return (s_cachedStackTop != 0u) ? s_cachedStackTop : (PS2_RAM_SIZE - 0x10u);
    }

    static void dispatchIntcHandlersForCause(uint8_t *rdram, PS2Runtime *runtime, uint32_t cause)
    {
        if (!rdram || !runtime)
        {
            return;
        }

        std::vector<IrqHandlerInfo> handlers;
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (cause < 32u && (g_enabled_intc_mask & (1u << cause)) == 0u)
            {
                return;
            }

            handlers.reserve(g_intcHandlers.size());
            for (const auto &[id, info] : g_intcHandlers)
            {
                (void)id;
                if (!info.enabled)
                {
                    continue;
                }
                if (info.cause != cause)
                {
                    continue;
                }
                if (info.handler == 0u)
                {
                    continue;
                }
                handlers.push_back(info);
            }
            std::sort(handlers.begin(), handlers.end(), [](const IrqHandlerInfo &a, const IrqHandlerInfo &b)
                      { return a.order < b.order; });
        }

        for (const IrqHandlerInfo &info : handlers)
        {
            if (!runtime->hasFunction(info.handler))
            {
                if (cause == kIntcVblankStart)
                {
                    PS2_IF_AGRESSIVE_LOGS({
                        static std::atomic<uint32_t> s_missingHandlerLogCount{0u};
                        const uint32_t logIndex = s_missingHandlerLogCount.fetch_add(1u, std::memory_order_relaxed);
                        if (logIndex < 32u)
                        {
                            auto flags = std::cout.flags();
                            std::cout << "[INTC:missing] cause=" << cause
                                      << " handler=0x" << std::hex << info.handler
                                      << std::dec
                                      << " id=" << info.id
                                      << std::endl;
                            std::cout.flags(flags);
                        }
                    });
                }
                continue;
            }

            try
            {
                R5900Context irqCtx{};
                irqCtx.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
                irqCtx.r[28] = _mm_set_epi64x(0,int64_t(int32_t(info.gp)));
                irqCtx.r[29] = _mm_set_epi64x(0,int64_t(int32_t(getAsyncHandlerStackTop(runtime))));
                irqCtx.r[31] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.r[4] = _mm_set_epi64x(0,int64_t(int32_t(cause)));
                irqCtx.r[5] = _mm_set_epi64x(0,int64_t(int32_t(info.arg)));
                irqCtx.r[6] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.r[7] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.pc = info.handler;

                // A handler runs atomically with respect to guest threads, as on hardware:
                // the running thread yields at its next preemption point (ps2_guest_sched.h)
                // instead of executing in parallel (concurrent handlers broke the LIFO nesting
                // of CRI ADX SVM locks: "svm_unlock: lock type miss match").
                ScopedIrqTiming irqTiming("INTC", info.handler, cause);
                PS2Runtime::GuestExecutionScope interruptExecution(runtime);
                irqTiming.acquired();
                reo_source_instrumentation::EntryScope sourceEntry(runtime,&irqCtx);
                if(cause==kIntcVblankStart) ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::HandlerBegin,info.handler,cause);
                while (reo_source_instrumentation::readField(irqCtx,&irqCtx.pc) != 0u && runtime && !runtime->isStopRequested() &&
                       (!t_isIrqWorker || !g_irq_worker_stop.load(std::memory_order_acquire)))
                {
                    PS2Runtime::RecompiledFunction step = runtime->lookupFunction(reo_source_instrumentation::readField(irqCtx,&irqCtx.pc));
                    if (!step)
                    {
                        break;
                    }
                    step(rdram, &irqCtx, runtime);
                }
                if(cause==kIntcVblankStart) ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::HandlerEnd,info.handler,cause,irqCtx.pc);
            }
            catch (const ThreadExitException &)
            {
            }
            catch (const reo_parent_natural::OwnedSourceFailure &e)
            {
                runtime->requestStop();std::cerr << "[IRQ] owned source failure: " << e.what() << std::endl;return;
            }
            catch (const std::exception &e)
            {
                static uint32_t warnCount = 0;
                if (warnCount < 8u)
                {
                    std::cerr << "[INTC] handler 0x" << std::hex << info.handler
                              << " threw exception: " << e.what() << std::dec << std::endl;
                    ++warnCount;
                }
            }
        }
    }

    void dispatchDmacHandlersForCause(uint8_t *rdram, PS2Runtime *runtime, uint32_t cause)
    {
        if (!rdram || !runtime)
        {
            return;
        }

        std::vector<IrqHandlerInfo> handlers;
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (cause < 32u && (g_enabled_dmac_mask & (1u << cause)) == 0u)
            {
                // [probe-vif1-dispatch] bounded, observational: report ch1 dispatch attempts
                // while the guest mask is disabled. Reaches the census only when explicitly
                // enabled (REO_PROBE_VIF1_TRACE: off|every|r16|r64; unset or off by default).
                static std::atomic<int> s_vif1MaskDisabledLogs{0};
                static const int s_probeMode = [] {
                    const char *e = std::getenv("REO_PROBE_VIF1_TRACE");
                    if (!e || !*e) return 0; // unset or empty: off (default)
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
                if (cause == 1u && s_probeMode != 0 && s_vif1MaskDisabledLogs.fetch_add(1) < 16)
                    std::fprintf(stderr, "[probe-vif1-dispatch] ch1 dispatch skipped, enabledMask=0x%08X\n",
                                 g_enabled_dmac_mask);
                return;
            }

            handlers.reserve(g_dmacHandlers.size());
            for (const auto &[id, info] : g_dmacHandlers)
            {
                (void)id;
                if (!info.enabled)
                {
                    continue;
                }
                if (info.cause != cause)
                {
                    continue;
                }
                if (info.handler == 0u)
                {
                    continue;
                }
                handlers.push_back(info);
            }
            std::sort(handlers.begin(), handlers.end(), [](const IrqHandlerInfo &a, const IrqHandlerInfo &b)
                      { return a.order < b.order; });
        }
        if (!handlers.empty() && cause < 16u)
            g_dbgDmacHandled[cause].fetch_add(1u, std::memory_order_relaxed);

        for (const IrqHandlerInfo &info : handlers)
        {
            if (!runtime->hasFunction(info.handler))
            {
                continue;
            }

            try
            {
                auto actualOwner=reo_parent_natural::findActualOwnerTarget(rdram);
                if(actualOwner&&(actualOwner->ownsAnySource()||actualOwner->readyForSelection())){
                    if(info.handler!=0x18d160u||!reo_parent_natural::OriginalCpuIrqControlCoverageImplemented)
                        throw reo_parent_natural::OwnedSourceFailure("Original CPU integer IRQ route remains source-gated");
                    reo_irq_integer::requireRegisteredOriginalCpuIrqGameReceiver(*runtime,info.handler);
                    ScopedIrqTiming irqTiming("DMAC",info.handler,cause);PS2Runtime::GuestExecutionScope interruptExecution(runtime);irqTiming.acquired();
                    struct ActualIrqTask {int prior=ps2_sched::currentThread();ActualIrqTask(){ps2_sched::setCurrentThread(0);}~ActualIrqTask(){ps2_sched::setCurrentThread(prior);}} actualIrqTask;
                    auto initializer=std::shared_ptr<const reo_parent_natural::IrqInitializer>(new reo_parent_natural::IrqInitializer(*runtime,rdram,uint32_t(info.id),info.handler,cause,info.gp,info.arg,getAsyncHandlerStackTop(runtime)));
                    auto& child=initializer->context();reo_source_instrumentation::EntryScope sourceEntry(runtime,&child);
                    reo_irq_integer::runRegisteredOriginalCpuIrq(initializer,actualOwner);continue;
                }
                R5900Context irqCtx{};
                irqCtx.vu0_vf[0] = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
                irqCtx.r[28] = _mm_set_epi64x(0,int64_t(int32_t(info.gp)));
                irqCtx.r[29] = _mm_set_epi64x(0,int64_t(int32_t(getAsyncHandlerStackTop(runtime))));
                irqCtx.r[31] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.r[4] = _mm_set_epi64x(0,int64_t(int32_t(cause)));
                irqCtx.r[5] = _mm_set_epi64x(0,int64_t(int32_t(info.arg)));
                irqCtx.r[6] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.r[7] = _mm_set_epi64x(0,int64_t(int32_t(0u)));
                irqCtx.pc = info.handler;

                ScopedIrqTiming irqTiming("DMAC", info.handler, cause);
                PS2Runtime::GuestExecutionScope interruptExecution(runtime); // atomic, see INTC
                irqTiming.acquired();
                if (cause == 1u && info.handler == 0x18d160u)
                {
                    // [probe-vif1-dispatch] one line per VIF1 completion dispatch, captured
                    // after guest execution ownership so CHCR is exactly the value the guest
                    // gate (FUN_0018d160) re-reads. Reaches the census only when explicitly
                    // enabled (REO_PROBE_VIF1_TRACE: off|every|r16|r64; unset or off by
                    // default). The snapshot accessor is pure observation: no barrier, no
                    // register mutation, no completion delivery, no map insertion.
                    static const int s_probeMode = [] {
                        const char *e = std::getenv("REO_PROBE_VIF1_TRACE");
                        if (!e || !*e) return 0; // unset or empty: off (default)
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
                        std::fprintf(stderr, "[probe-vif1-dispatch] ch1 dispatch chcr=0x%08X nEnabledHandlers=%d\n",
                                     runtime->memory().peekStoredIORegister(0x10009000u),
                                     static_cast<int>(handlers.size()));
                }
                reo_source_instrumentation::EntryScope sourceEntry(runtime,&irqCtx);
                while (reo_source_instrumentation::readField(irqCtx,&irqCtx.pc) != 0u && runtime && !runtime->isStopRequested() &&
                       (!t_isIrqWorker || !g_irq_worker_stop.load(std::memory_order_acquire)))
                {
                    PS2Runtime::RecompiledFunction step = runtime->lookupFunction(reo_source_instrumentation::readField(irqCtx,&irqCtx.pc));
                    if (!step)
                    {
                        break;
                    }
                    step(rdram, &irqCtx, runtime);
                }
            }
            catch (const ThreadExitException &)
            {
            }
            catch (const reo_parent_natural::OwnedSourceFailure &e)
            {
                runtime->requestStop();std::cerr << "[IRQ] owned source failure: " << e.what() << std::endl;return;
            }
            catch (const std::exception &e)
            {
                static uint32_t warnCount = 0;
                if (warnCount < 8u)
                {
                    std::cerr << "[DMAC] handler 0x" << std::hex << info.handler
                              << " threw exception: " << e.what() << std::dec << std::endl;
                    ++warnCount;
                }
            }
        }
    }

    static uint64_t signalVSyncFlag(uint8_t *rdram)
    {
        VSyncFlagRegistration reg{};
        uint64_t tickValue = 0u;
        {
            std::lock_guard<std::mutex> lock(g_vsync_flag_mutex);
            reg = g_vsync_registration;
            // One-shot: callers register stack locals and return once the flag is set
            // (SLUS-20765 libgraph wait-vsync 0x114B40: SetVSyncFlag(&flag, &count) on
            // its own frame). Writing them again on later vblanks corrupted whatever
            // frame reused that stack (saved ra -> 1, jump to PC 0x1).
            g_vsync_registration = {};
            tickValue = ++g_vsync_tick_counter;
        }

        g_vsync_cv.notify_all();

        if (reg.flagAddr != 0u)
        {
            writeGuestU32NoThrow(rdram, reg.flagAddr, 1u);
        }
        if (reg.tickAddr != 0u)
        {
            writeGuestU64NoThrow(rdram, reg.tickAddr, tickValue);
        }
        return tickValue;
    }

    // True on the interrupt worker thread.

    // The EE takes INTC (INT0) and DMAC (INT1) on separate lines. SLUS-20765's VBLANK
    // handler (FUN_0019f600 -> FUN_001a0350 -> FUN_0018d650) busy-waits for a frame-busy flag
    // that its DMAC completion handler clears. With one worker delivering every interrupt in
    // sequence, a DMA completing just after VBLANK began could never be delivered (D35).
    bool serviceNestedDmac(uint8_t *rdram, PS2Runtime *runtime)
    {
        if (!t_isIrqWorker || t_nestedDmacDepth > 0 || !rdram || !runtime)
            return false;
        ++t_nestedDmacDepth;
        // A VBlank handler can itself await the just-finished DMA. Publish the
        // actual ready receipt before reading DMAC masks, on this same joined
        // worker, so hardware completion is not stranded behind that handler.
        const bool residentServiced=serviceResidentCompletionOwner(runtime);
        uint32_t pending = g_pending_dmac_mask.exchange(0u, std::memory_order_acq_rel);
        if (pending == 0u) {--t_nestedDmacDepth;return residentServiced;}
        for (; pending != 0u; pending &= pending - 1u)
        {
            uint32_t channel = 0u;
            while (((pending >> channel) & 1u) == 0u)
                ++channel;
            dispatchDmacHandlersForCause(rdram, runtime, channel);
        }
        --t_nestedDmacDepth;
        return true;
    }

    // Keep the post-flip queue marker before any woken guest can submit its
    // next drawing. The marker only snapshots registers/enqueues zero bytes;
    // rasterization, draining and producer pacing remain on their usual paths.
    static void dispatchVblankStartAndCapture(uint8_t *rdram, PS2Runtime *runtime,
                                              void (*between)(void *) = nullptr, void *user = nullptr)
    {
        if (!rdram || !runtime) return;
        // VBLANK measures admission and the entire atomic boundary. Nested INTC
        // timings measure individual handlers, not a fresh admission wait.
        ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::AdmissionBegin);
        ScopedIrqTiming timing("VBLANK", 0u, kIntcVblankStart);
        PS2Runtime::GuestExecutionScope execution(runtime);
        timing.acquired();
        ps2_vblank_music_diag::guestSnapshot(ps2_vblank_music_diag::Kind::Admitted,rdram);
        if (runtime->isStopRequested()) return;
        serviceResidentCompletionOwner(runtime);
        if (runtime->isStopRequested()) return;
        dispatchIntcHandlersForCause(rdram, runtime, kIntcVblankStart);
        ps2_vblank_music_diag::guestSnapshot(ps2_vblank_music_diag::Kind::HandlersDone,rdram);
        if (between) between(user); // Used only by the opt-in isolated fixture.
        if (!runtime->isStopRequested()) ps2GsSnapshotDisplay();
        ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::CaptureQueued);
    }

    // Private fixture entry: exercise the real handler registry, guest scheduler
    // and GS queue. The legacy branch deterministically exposes the old gap;
    // neither it nor the callback is reachable from the production IRQ loop.
    bool RunVblankCaptureFixtureBoundary(uint8_t *rdram, PS2Runtime *runtime, bool legacy,
                                         void (*between)(void *), void *user)
    {
        const char *enabled = std::getenv("REO_VBLANK_CAPTURE_TEST");
        if (!enabled || std::strcmp(enabled, "1") != 0 || !rdram || !runtime) return false;
        if (legacy)
        {
            dispatchIntcHandlersForCause(rdram, runtime, kIntcVblankStart);
            if (between) between(user);
            if (!runtime->isStopRequested()) ps2GsSnapshotDisplay();
        }
        else dispatchVblankStartAndCapture(rdram, runtime, between, user);
        return true;
    }

    static void interruptWorkerMain(uint8_t *rdram, PS2Runtime *runtime)
    {
        g_currentThreadId = -1;
        t_isIrqWorker = true;

        using clock = std::chrono::steady_clock;
        auto nextTick = clock::now() + kVblankPeriod;

        while (runtime != nullptr && !runtime->isStopRequested())
        {
            {
                std::unique_lock<std::mutex> lock(g_irq_worker_mutex);
                g_irq_worker_cv.wait_until(lock, nextTick, []()
                                           { return g_irq_worker_stop.load(std::memory_order_acquire) ||
                                                    g_pending_dmac_mask.load(std::memory_order_acquire) != 0u ||
                                                    g_pending_intc_mask.load(std::memory_order_acquire) != 0u ||
                                                    g_residentCompletionDirty.load(std::memory_order_acquire); });
                if (g_irq_worker_stop.load(std::memory_order_acquire))
                {
                    break;
                }
            }

            if(g_residentCompletionDirty.exchange(false,std::memory_order_acq_rel))serviceResidentCompletionOwner(runtime);
            if(runtime->isStopRequested())break;

            // DMA completion interrupts (D_STAT CIS): run the game's DMAC handlers.
            for (uint32_t pending = g_pending_dmac_mask.exchange(0u, std::memory_order_acq_rel); pending != 0u;
                 pending &= pending - 1u)
            {
                uint32_t channel = 0u;
                while (((pending >> channel) & 1u) == 0u)
                {
                    ++channel;
                }
                dispatchDmacHandlersForCause(rdram, runtime, channel);
            }

            // Asynchronous INTC causes (GS SIGNAL/FINISH, ...): latch INTC_STAT, run handlers.
            for (uint32_t pending = g_pending_intc_mask.exchange(0u, std::memory_order_acq_rel); pending != 0u;
                 pending &= pending - 1u)
            {
                uint32_t cause = 0u;
                while (((pending >> cause) & 1u) == 0u)
                {
                    ++cause;
                }
                runtime->memory().raiseIntc(cause);
                dispatchIntcHandlersForCause(rdram, runtime, cause);
            }

            // Test-only fast-forward (REO_TURBO=<factor>): shorter vblank period, e.g. to get
            // through timed boot logos. REO_TURBO_UNTIL=<guest addr> returns to normal speed
            // once that guest word becomes nonzero. Game state is not modified.
            static const int s_turbo = []() {
                const char *e = std::getenv("REO_TURBO");
                const int f = e ? std::atoi(e) : 1;
                return f > 1 ? std::min(f, 16) : 1;
            }();
            static const uint32_t s_turboUntil = []() {
                const char *e = std::getenv("REO_TURBO_UNTIL");
                return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 0)) : 0u;
            }();
            static bool s_turboOn = s_turbo > 1;
            if (s_turboOn && s_turboUntil != 0u && rdram)
            {
                uint32_t w = 0;
                std::memcpy(&w, rdram + (s_turboUntil & 0x1FFFFFCu), 4);
                if (w != 0u)
                {
                    s_turboOn = false;
                    std::fprintf(stderr, "[turbo] guest 0x%x became nonzero: normal speed\n", s_turboUntil);
                }
            }
            const int runtimeTurbo = std::clamp(g_reoTurboFactor.load(std::memory_order_relaxed), 1, 16);
            const auto period = s_turboOn ? kVblankPeriod / s_turbo
                                : runtimeTurbo > 1 ? kVblankPeriod / runtimeTurbo : kVblankPeriod;
            const auto now = clock::now();
            const auto diagnosticFirstDeadline=nextTick;
            int ticksToProcess = 0;
            while (now >= nextTick && ticksToProcess < kMaxCatchupTicks)
            {
                ++ticksToProcess;
                nextTick += period;
            }
            if(ps2_vblank_music_diag::enabled() && ticksToProcess) {
                const auto periodNs=std::chrono::duration_cast<std::chrono::nanoseconds>(period).count();
                const auto due=now>=diagnosticFirstDeadline ? uint64_t((now-diagnosticFirstDeadline)/period)+1u : 0u;
                ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::TickPlan,
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(diagnosticFirstDeadline.time_since_epoch()).count()),
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(nextTick.time_since_epoch()).count()),
                    uint64_t(periodNs),due,uint64_t(ticksToProcess));
            }
            if (ticksToProcess == 0)
            {
                continue;
            }
            ps2GsMarkVsync();

            for (int i = 0; i < ticksToProcess; ++i)
            {
                const uint64_t tickValue = signalVSyncFlag(rdram);
                ps2_vblank_music_diag::TickScope diagnosticTick(tickValue);
                ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::Flag,tickValue);
                ps2_stubs::dispatchGsSyncVCallback(rdram, runtime, tickValue);
                ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::GsCallbackDone,tickValue);
                // Latch INTC_STAT VBLANK_START bit — games busy-wait on it via
                // MMIO polling (0x1000F000 & 4) for frame pacing.
                if(ps2_vblank_music_diag::enabled()) {
                    const auto prior=runtime->memory().m_intcStat.fetch_or(1u<<kIntcVblankStart,std::memory_order_relaxed);
                    ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::IntcLatch,kIntcVblankStart,prior,prior|(1u<<kIntcVblankStart));
                } else runtime->memory().raiseIntc(kIntcVblankStart);
                gsPrivFieldTick(runtime->memory().gs()); // toggle GS_CSR FIELD + VSINT
                const auto vbStart = std::chrono::steady_clock::now();
                dispatchVblankStartAndCapture(rdram, runtime);
                {
                    // [vblank-slow]: VBLANK_START dispatch that took > 8 ms (it needs the guest
                    // lock); reports the guest thread that last owned the CPU (D44).
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - vbStart).count();
                    static std::atomic<int> s_slowLogs{0};
                    if (us > 8000 && s_slowLogs.fetch_add(1) < 200)
                        std::fprintf(stderr, "[vblank-slow] %lld us, lastOwner=%d tick=%llu catchup=%d\n", static_cast<long long>(us),
                                     ps2_sched::debugLastOwner(), static_cast<unsigned long long>(tickValue), ticksToProcess);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                runtime->memory().raiseIntc(kIntcVblankEnd);
                dispatchIntcHandlersForCause(rdram, runtime, kIntcVblankEnd);
            }
        }

        g_residentCompletionOwner.store(nullptr,std::memory_order_release);
        g_irq_worker_running.store(false, std::memory_order_release);
        g_irq_worker_cv.notify_all();
    }

    void raiseIntcInterrupt(uint32_t cause)
    {
        if (cause >= 32u)
            return;
        if(ps2_vblank_music_diag::enabled()) {
            const auto prior=g_pending_intc_mask.fetch_or(1u << cause,std::memory_order_acq_rel);
            ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::AsyncIntcRaise,cause,prior);
        } else g_pending_intc_mask.fetch_or(1u << cause, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lock(g_irq_worker_mutex);
        g_irq_worker_cv.notify_all();
    }

    void raiseDmacCompletion(uint32_t channel)
    {
        if (channel >= 32u)
            return;
        if (channel < 16u)
            g_dbgDmacRaised[channel].fetch_add(1u, std::memory_order_relaxed);
        g_pending_dmac_mask.fetch_or(1u << channel, std::memory_order_acq_rel);
        // Only wake the interrupt worker when an enabled handler exists for the channel (the
        // same test dispatch applies); the pending bit is still latched for the next tick.
        // libmpeg completes IPU/SPR DMAs ~25k times/s with these channels disabled (D37).
        {
            std::lock_guard<std::mutex> handlerLock(g_irq_handler_mutex);
            bool deliverable = false;
            if ((g_enabled_dmac_mask & (1u << channel)) != 0u)
            {
                for (const auto &[id, info] : g_dmacHandlers)
                {
                    (void)id;
                    if (info.enabled && info.cause == channel && info.handler != 0u)
                    {
                        deliverable = true;
                        break;
                    }
                }
            }
            if (!deliverable)
                return; // dispatch would find no handler: nothing to run now
        }
        std::lock_guard<std::mutex> lock(g_irq_worker_mutex);
        g_irq_worker_cv.notify_all();
    }

    static void ensureInterruptWorkerRunning(uint8_t *rdram, PS2Runtime *runtime)
    {
        if (!rdram || !runtime || runtime->isStopRequested())
        {
            return;
        }

        std::lock_guard<std::mutex> lock(g_irq_worker_mutex);
        if (runtime->isStopRequested() || g_irq_worker_running.load(std::memory_order_acquire))
        {
            return;
        }

        g_irq_worker_stop.store(false, std::memory_order_release);
        g_irq_worker_running.store(true, std::memory_order_release);
        try
        {
            // A completed predecessor still owns a join obligation. Its loop
            // has set running=false and no longer needs this mutex.
            if (g_irq_worker.joinable())
                g_irq_worker.join();
            g_irq_worker = std::thread(interruptWorkerMain, rdram, runtime);
            g_residentCompletionOwner.store(runtime,std::memory_order_release);
        }
        catch (...)
        {
            g_residentCompletionOwner.store(nullptr,std::memory_order_release);
            g_irq_worker_running.store(false, std::memory_order_release);
        }
    }

    void EnsureVSyncWorkerRunning(uint8_t *rdram, PS2Runtime *runtime)
    {
        ensureInterruptWorkerRunning(rdram, runtime);
    }

    uint64_t GetCurrentVSyncTick()
    {
        std::lock_guard<std::mutex> lock(g_vsync_flag_mutex);
        return g_vsync_tick_counter;
    }

    void stopInterruptWorker()
    {
        g_irq_worker_stop.store(true, std::memory_order_release);
        g_irq_worker_cv.notify_all();
        g_vsync_cv.notify_all();
    }

    void joinInterruptWorker()
    {
        stopInterruptWorker();
        std::thread worker;
        {
            std::lock_guard<std::mutex> lock(g_irq_worker_mutex);
            if (g_irq_worker.joinable())
            {
                if (g_irq_worker.get_id() == std::this_thread::get_id())
                    throw std::logic_error("IRQ worker cannot join itself");
                worker = std::move(g_irq_worker);
            }
        }
        if (worker.joinable())
            worker.join();
    }

    uint64_t WaitForNextVSyncTick(uint8_t *rdram, PS2Runtime *runtime)
    {
        ensureInterruptWorkerRunning(rdram, runtime);
        std::unique_lock<std::mutex> lock(g_vsync_flag_mutex);
        uint64_t current = g_vsync_tick_counter;
        waitReleasingGuest(runtime, lock, g_vsync_cv, [current, runtime]()
                           { return g_vsync_tick_counter > current || (runtime != nullptr && runtime->isStopRequested()); });
        return g_vsync_tick_counter;
    }

    void WaitVSyncTick(uint8_t *rdram, PS2Runtime *runtime)
    {
        (void)WaitForNextVSyncTick(rdram, runtime);
    }

    void SetVSyncFlag(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t flagAddr = getRegU32(ctx, 4);
        const uint32_t tickAddr = getRegU32(ctx, 5);

        {
            std::lock_guard<std::mutex> lock(g_vsync_flag_mutex);
            g_vsync_registration.flagAddr = flagAddr;
            g_vsync_registration.tickAddr = tickAddr;
        }

        writeGuestU32NoThrow(rdram, flagAddr, 0u);
        writeGuestU64NoThrow(rdram, tickAddr, 0u);
        ensureInterruptWorkerRunning(rdram, runtime);
        setReturnS32(ctx, KE_OK);
    }

    void EnableIntc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        if (cause < 32u)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            g_enabled_intc_mask |= (1u << cause);
        }
        if (cause == kIntcVblankStart || cause == kIntcVblankEnd)
        {
            PS2_IF_AGRESSIVE_LOGS({
                static std::atomic<uint32_t> s_enableLogCount{0u};
                const uint32_t logIndex = s_enableLogCount.fetch_add(1u, std::memory_order_relaxed);
                if (logIndex < 32u)
                {
                    RUNTIME_LOG("[EnableIntc] cause=" << cause);
                }
            });
        }
        setReturnS32(ctx, KE_OK);
    }

    void iEnableIntc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        EnableIntc(rdram, ctx, runtime);
    }

    void DisableIntc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        if (cause < 32u)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            g_enabled_intc_mask &= ~(1u << cause);
        }
        if (cause == kIntcVblankStart || cause == kIntcVblankEnd)
        {
            PS2_IF_AGRESSIVE_LOGS({
                static std::atomic<uint32_t> s_disableLogCount{0u};
                const uint32_t logIndex = s_disableLogCount.fetch_add(1u, std::memory_order_relaxed);
                if (logIndex < 32u)
                {
                    RUNTIME_LOG("[DisableIntc] cause=" << cause);
                }
            });
        }
        setReturnS32(ctx, KE_OK);
    }

    void iDisableIntc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        DisableIntc(rdram, ctx, runtime);
    }

    void AddIntcHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        IrqHandlerInfo info{};
        info.cause = getRegU32(ctx, 4);
        info.handler = getRegU32(ctx, 5);
        uint32_t next = getRegU32(ctx, 6);
        info.arg = getRegU32(ctx, 7);
        info.gp = getRegU32(ctx, 28);
        info.sp = getRegU32(ctx, 29);
        info.enabled = true;

        int handlerId = 0;
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            info.order = (next == 0) ? --g_intc_head_order : ++g_intc_tail_order;
            handlerId = g_nextIntcHandlerId++;
            info.id = handlerId;
            g_intcHandlers[handlerId] = info;
        }

        if (info.cause == kIntcVblankStart)
        {
            PS2_IF_AGRESSIVE_LOGS({
                static std::atomic<uint32_t> s_addHandlerLogCount{0u};
                const uint32_t logIndex = s_addHandlerLogCount.fetch_add(1u, std::memory_order_relaxed);
                if (logIndex < 32u)
                {
                    auto flags = std::cout.flags();
                    std::cout << "[AddIntcHandler] cause=" << info.cause
                              << " handler=0x" << std::hex << info.handler
                              << " arg=0x" << info.arg
                              << " gp=0x" << info.gp
                              << " sp=0x" << info.sp
                              << std::dec
                              << " id=" << handlerId
                              << std::endl;
                    std::cout.flags(flags);
                }
            });
        }

        ensureInterruptWorkerRunning(rdram, runtime);
        setReturnS32(ctx, handlerId);
    }

    void AddIntcHandler2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        AddIntcHandler(rdram, ctx, runtime);
    }

    void RemoveIntcHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        if (handlerId > 0)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            auto it = g_intcHandlers.find(handlerId);
            if (it != g_intcHandlers.end() && it->second.cause == cause)
            {
                g_intcHandlers.erase(it);
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void AddDmacHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        IrqHandlerInfo info{};
        info.cause = getRegU32(ctx, 4);
        info.handler = getRegU32(ctx, 5);
        uint32_t next = getRegU32(ctx, 6);
        info.arg = getRegU32(ctx, 7);
        info.gp = getRegU32(ctx, 28);
        info.sp = getRegU32(ctx, 29);
        info.enabled = true;

        int handlerId = 0;
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            info.order = (next == 0) ? --g_dmac_head_order : ++g_dmac_tail_order;
            handlerId = g_nextDmacHandlerId++;
            info.id = handlerId;
            g_dmacHandlers[handlerId] = info;
        }
        setReturnS32(ctx, handlerId);
    }

    void AddDmacHandler2(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        AddDmacHandler(rdram, ctx, runtime);
    }

    void RemoveDmacHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        if (handlerId > 0)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            auto it = g_dmacHandlers.find(handlerId);
            if (it != g_dmacHandlers.end() && it->second.cause == cause)
            {
                g_dmacHandlers.erase(it);
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void EnableIntcHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (auto it = g_intcHandlers.find(handlerId); it != g_intcHandlers.end())
            {
                it->second.enabled = true;
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void DisableIntcHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (auto it = g_intcHandlers.find(handlerId); it != g_intcHandlers.end())
            {
                it->second.enabled = false;
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void EnableDmacHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (auto it = g_dmacHandlers.find(handlerId); it != g_dmacHandlers.end())
            {
                it->second.enabled = true;
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void DisableDmacHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const int handlerId = static_cast<int>(getRegU32(ctx, 5));
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            if (auto it = g_dmacHandlers.find(handlerId); it != g_dmacHandlers.end())
            {
                it->second.enabled = false;
            }
        }
        setReturnS32(ctx, KE_OK);
    }

    void EnableDmac(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        if (cause < 32u)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            g_enabled_dmac_mask |= (1u << cause);
        }
        setReturnS32(ctx, KE_OK);
    }

    void iEnableDmac(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        EnableDmac(rdram, ctx, runtime);
    }

    void DisableDmac(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t cause = getRegU32(ctx, 4);
        if (cause < 32u)
        {
            std::lock_guard<std::mutex> lock(g_irq_handler_mutex);
            g_enabled_dmac_mask &= ~(1u << cause);
        }
        setReturnS32(ctx, KE_OK);
    }

    void iDisableDmac(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        DisableDmac(rdram, ctx, runtime);
    }
}

namespace reo_resident_live {
bool residentCompletionWorkerReady(PS2Runtime* runtime)noexcept {return ps2_syscalls::residentCompletionOwnerReady(runtime);}
void notifyResidentCompletionReady()noexcept {ps2_syscalls::notifyResidentCompletionOwner();}
}
