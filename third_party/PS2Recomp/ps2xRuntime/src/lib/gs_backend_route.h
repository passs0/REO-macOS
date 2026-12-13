#pragma once
#include "gpu_display_transport.h"
#include "resident_vif_commands.h"
// Private implementation API. This header changes no public runtime class layout.
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <vector>

struct GSRegisters;
class PS2Runtime;class GS;
#define PS2_RUNTIME_HAS_GS_SOUND_RAM_PROFILE 1

namespace gs_backend_bridge {
enum class Choice { Software, Parallel };
enum class State { Empty, Software, Accelerated, Failed, Stopped };
// Runtime GSRegisters order, NOT paraLLEl's 8192-byte privileged register layout.
using Privileged = std::array<uint64_t, 19>;
// Zero size with no payload means no new host picture; the worker retains its
// last publication. An intentional black picture carries pixels/a resident image.
struct Frame {
    std::vector<uint8_t> rgba;
    uint32_t width = 0, height = 0, displayFbp = 0, sourceFbp = 0;
    bool preferred = false;
    uint64_t tick = 0;
    std::optional<reo_gpu_present::Receipt> resident;
};
struct Capture { Privileged registers{}; uint64_t tick = 0; uint64_t epoch = 0; bool forceHostReadback = false; };
void validateCaptureFrame(const Capture&,const Frame&);
struct Init {
    const uint8_t* vram = nullptr;
    size_t vramSize = 0;
    Privileged registers{};
    // addr 0x60/61/62, issued by adapter only at real ordered GS completion.
    // In particular, paraLLEl's parser on_finish is insufficient on its own.
    std::function<void(uint8_t addr, uint64_t payload)> completedEvent;
};
// All execution calls are serialized by Route. init/close are lifecycle calls;
// adapters must permit serialized host thread handoff, or marshal internally.
// No backend callback may wait for guest execution or call a guest handler.
class Backend {
public:
    virtual ~Backend() = default;
    virtual bool init(const Init&, std::string& error) = 0;
    virtual void close() noexcept = 0;
    virtual void reset() = 0;
    virtual void rawGif(uint8_t path, const uint8_t*, size_t) = 0;
    virtual void directRegister(uint8_t, uint64_t) = 0;
    // Absolute GS offset (0x0000..0x1080), exact input width and input value.
    // In particular, do not substitute the merged CSR for a W1C write.
    virtual void privilegedWrite(uint32_t offset, uint8_t width, uint64_t input) = 0;
    virtual Frame capture(const Capture&) = 0;
    // Reads must synchronize relevant GPU work; flush() alone is not a fence.
    virtual void exportVram(size_t offset, uint8_t*, size_t) = 0;
    virtual uint32_t readTransfer(uint8_t*, uint32_t maxBytes) = 0;
    virtual bool clearContext(uint32_t context, uint32_t rgba, bool active) = 0;
    virtual void flush() = 0;
    virtual void residentFirstEntry(const std::shared_ptr<const reo_parent_natural::ColdEntry>&){throw std::runtime_error("Backend has no authentic first-entry owner");}
    virtual void residentParentControl(const std::function<void(reo_parent_natural::ControlTarget&)>&) {throw std::runtime_error("Backend has no actual parent control owner");}
    virtual void residentEnqueue(const reo_resident_live::Batch&) {throw std::runtime_error("Backend has no resident VIF provider");}
    virtual std::vector<reo_resident_live::Retired> residentRetire(reo_resident_live::Barrier,uint64_t,uint64_t) {throw std::runtime_error("Backend has no resident VIF retirement provider");}
    virtual void residentReadData(uint32_t,uint8_t*,uint32_t) {throw std::runtime_error("Backend has no resident VU bank read provider");}
    virtual void residentReadControls(uint32_t,uint8_t*,uint32_t) {throw std::runtime_error("Backend has no resident VIF controls read provider");}
    // Explicit synchronous CPU<->GPU ownership handoff through the resident
    // owner. Import applies the current CPU architectural state/data/controls
    // to the live GPU bank (creating it when none exists); export reads the
    // GPU-computed state/data/controls back after all enrolled work retired.
    // Both are epoch/generation-checked, never reuse the boot cold snapshot
    // and never bypass cold()'s reinit guard.
    virtual void residentImportHandoff(reo_resident_live::Handoff&) {throw std::runtime_error("Backend has no resident VIF handoff provider");}
    virtual void residentExportHandoff(reo_resident_live::Handoff&) {throw std::runtime_error("Backend has no resident VIF handoff provider");}
    virtual void residentPrepareGsReset(uint64_t) {}
    // Retained PRE-LAUNCH snapshot readback for verifier-rejection recovery.
    // Runs on the GS owner worker (the same device-serialized frontier as the
    // handoff wrappers); the actual readback/fence belongs to the semantic owner.
    // Returns ALL refused ordinals in the current receipt (or parked tail) as a
    // list; each entry carries its own pre-dispatch state/data/controls/push/
    // echo/status/bindingId/imageDigest. The list is ordered by ordinal.
    virtual void residentRetainFailedLaunch(std::vector<reo_resident_live::RetainedLaunchFailure>& out) {
        throw std::runtime_error("Backend has no retained pre-launch snapshot provider");
    }
    // Held-behind-SIGNAL visibility. A backend that parks submitted GIF work
    // behind an unacknowledged SIGNAL must report exactly what is parked:
    // packet bytes still awaiting a resumable feed (parked register lanes
    // count as zero bytes, matching their queue charge) and the number of
    // held lanes in strict arrival order. This is ownership data for the
    // runtime: with it the queue keeps byte accounting and completion
    // tracking on held work, so buffered packets are never mistaken for
    // processed work by drainers, pacing budgets or dependent completion
    // callbacks. Bytes drop to zero only at actual resume, RESET, epoch
    // cancellation or stop (never by omission of execution).
    virtual size_t heldGifBytes() const noexcept { return 0u; }
    virtual size_t heldGifCount() const noexcept { return 0u; }
    // Display rate above the guest vblank (REO_DISPLAY_RATE): present the last displayed
    // image again between vblanks. The presenter treats it as a repeat (camera warp).
    // Returns false when nothing was presented. Serialized like every other call.
    virtual bool presentRepeat() { return false; }
};
using Factory = std::function<std::unique_ptr<Backend>()>;
enum class SoundRamProfileStatusV1:std::uint8_t;
using SoundRamProfileProbeV1=bool (*)(Backend&) noexcept;
class FactorySnapshotV1;class SoundRamSelectionLeaseV1;
struct SoundRamProfileIdentityV1;struct SoundRamProfileResultV1;
class Route {
public:
    ~Route() { stop(); }
    bool start(Choice choice, const Init&, Factory factory, std::string& reason);
    void stop() noexcept;
    // Explicit recoverable control, before any selected backend effect.
    SoundRamProfileStatusV1 tryStopV1() noexcept;
    bool startRegisteredV1(Choice,const Init&,FactorySnapshotV1,std::string&);
    State state() const;
    bool accelerated() const { return state() == State::Accelerated; }
    std::string failure() const;
    bool gif(uint8_t path, const uint8_t*, size_t);
    bool reg(uint8_t, uint64_t);
    bool privileged(uint32_t offset, uint8_t width, uint64_t input);
    bool reset();
    bool capture(const Capture&, Frame&);
    bool exportVram(size_t offset, uint8_t*, size_t);
    bool readTransfer(uint8_t*, uint32_t maxBytes, uint32_t& count);
    bool clear(uint32_t context, uint32_t rgba, bool active, bool& result);
    bool flush();
    bool presentRepeat(bool& presented);
    bool residentFirstEntry(const std::shared_ptr<const reo_parent_natural::ColdEntry>&);
    bool residentParentControl(const std::function<void(reo_parent_natural::ControlTarget&)>&);
    bool residentEnqueue(const reo_resident_live::Batch&);
    bool residentRetire(reo_resident_live::Barrier,uint64_t epoch,uint64_t generation,std::vector<reo_resident_live::Retired>&);
    bool residentReadData(uint32_t offset,uint8_t*,uint32_t bytes);
    bool residentReadControls(uint32_t offset,uint8_t*,uint32_t bytes);
    bool residentImportHandoff(reo_resident_live::Handoff& handoff);
    bool residentExportHandoff(reo_resident_live::Handoff& handoff);
    bool residentPrepareGsReset(uint64_t epoch);
    bool residentRetainFailedLaunch(std::vector<reo_resident_live::RetainedLaunchFailure>& out);
    // Absolute accepted-vs-processed report, serialized with all execution:
    // the caller (the owning worker thread) samples this after each executed
    // queue item, so the runtime keeps ownership, byte accounting and
    // completion of parked work in step with the backend. Never throws for a
    // non-accelerated backend; a failed backend's regular contract applies.
    void heldReport(size_t& bytes, size_t& items);
private:
    friend class SoundRamSelectionLeaseV1;
    friend SoundRamProfileResultV1 acquireSoundRamProfileBeforeRunV1(PS2Runtime&) noexcept;
    SoundRamProfileResultV1 acquireProfileV1(SoundRamProfileIdentityV1,std::uint64_t=0) noexcept;
    SoundRamProfileStatusV1 reserveProfileControlV1(bool,std::uint64_t);
    void finishProfileControlV1(std::uint64_t,SoundRamProfileProbeV1) noexcept;
    bool startProfileV1(Choice,const Init&,Factory,std::uint64_t,SoundRamProfileProbeV1,std::string&);
    // Protected by short factory registry metadata lock, never held over GPU.
    std::uint64_t profilePinsV1_{},profileIncarnationV1_{},profileFactoryGenerationV1_{};
    bool profileTransitionV1_{};SoundRamProfileProbeV1 profileProbeV1_{};
    template<class F> bool execute(F&& fn) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == State::Failed) throw std::runtime_error(error_);
        if (state_ != State::Accelerated) return false;
        try { fn(*backend_); }
        catch (const std::exception& e) { error_ = e.what(); state_ = State::Failed; throw; }
        catch (...) { error_ = "GPU backend execution failed"; state_ = State::Failed; throw; }
        return true;
    }
    mutable std::mutex mutex_;
    // Producer selection must never wait behind a long owner-thread GPU call.
    std::atomic<State> state_{State::Empty};
    std::string error_;
    size_t vramSize_ = 0;
    std::unique_ptr<Backend> backend_;
};

// The existing arbiter invokes its callback synchronously on the submitting
// host thread. This scope carries its path into the copied GS queue item.
uint8_t currentPath();
class PathScope {
public:
    explicit PathScope(uint8_t path);
    ~PathScope();
    PathScope(const PathScope&) = delete;
    PathScope& operator=(const PathScope&) = delete;
private: uint8_t previous_;
};

// Factory registration happens before Runtime/GS init. Absence falls back at
// startup. Selecting another factory during an active session is unsupported.
void registerFactory(Factory);
Factory registeredFactory();
// Implemented in copied ps2_gs_gpu.cpp, behind its existing FIFO.
void notifyPrivileged(uint32_t offset, uint8_t width, uint64_t input);
// GPU CPU-MMIO entry. RESET commits its front epoch and FIFO insertion together.
void writeFrontendPrivileged(GSRegisters& registers, uint32_t offset, uint8_t width, uint64_t input);
void exportCpuVram(uint8_t* dst, size_t bytes);
bool active();
// nullopt: no current queue-owner epoch, or that owner was retired by CPU RESET.
std::optional<Privileged> peekEventFrontState();
// Fixture-only monotonic enqueue latch, enabled by REO_GS_BACKEND_ROUTE_TEST=1.
uint64_t debugControlQueuedCount();
} // namespace gs_backend_bridge
