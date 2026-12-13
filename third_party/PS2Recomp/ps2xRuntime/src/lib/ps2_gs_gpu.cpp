#include "resident_vif_live_hooks.h"
#include "parent_context_lifecycle.h"
#include "parent_source_failure.h"
#include "resident_fifo_reservation.h"
#include "vif_launch_overhead.h"
#include <cstdint>
void ps2GsRequestWorkerStop();
void ps2GsLatchBackendFailure(const char* what);
bool ps2GsBackendFailureActive();
const char* ps2GsBackendFailureMessage();
uint32_t ps2IoRegLockDepth() noexcept;
bool ps2VifKickVuProfileActive() noexcept;
void ps2VifKickStageRecord(unsigned,uint64_t,uint64_t,uint64_t) noexcept;
#include "gs_backend_route.h"
#include "gs_sound_ram_profile.h"
#include "ps2_runtime.h"
#include "gpu_display_transport.h"
#include "gs_priv_atomic.h"
#include "runtime/ps2_gs_gpu.h"
#include "runtime/ps2_gs_common.h"
#include "runtime/ps2_gs_psmct16.h"
#include "runtime/ps2_gs_psmct32.h"
#include "runtime/ps2_gs_psmt4.h"
#include "runtime/ps2_gs_psmt8.h"
#include "ps2_log.h"
#include "ps2_syscalls.h"
#include "ps2_guest_sched.h"
#include "Kernel/Syscalls/Interrupt.h"
#include "runtime/ps2_memory.h"
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <array>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <sstream>
#include <string>
#include <memory>
#include <thread>

// ---------------------------------------------------------------------------------------
// GS worker thread (default; REO_GS_THREAD=0 disables), in the spirit of PCSX2's MTGS. On the PS2
// the GS draws in parallel with the EE; here processGIFPacket()/writeRegister() normally
// run on the guest thread that kicked the DMA, holding the guest CPU and IO locks while
// rasterizing (D37). With the worker, those calls copy their input into an ordered queue
// and return; the worker replays them through the same methods. State access outside that
// stream drains first; host scanout instead reads an immutable frame published by the worker.
// GS processing only calls out to raiseIntcInterrupt()/GetCurrentVSyncTick(), so a drain
// cannot deadlock against the guest or IO locks its caller may hold.
namespace
{
    gs_backend_bridge::Route g_backendRoute;
    thread_local uint64_t t_backendEpoch = 0; // zero means no owner execution context.
    struct GsBackendEpochScope {
        uint64_t previous;
        explicit GsBackendEpochScope(uint64_t epoch) : previous(t_backendEpoch) { t_backendEpoch = epoch; }
        ~GsBackendEpochScope() { t_backendEpoch = previous; }
    };

    struct GsDisplayCapture
    {
        uint64_t epoch = 0;
        gs_backend_bridge::Privileged registers{};
        bool valid = false;
        uint64_t pmode = 0, smode2 = 0, dispfb1 = 0, dispfb2 = 0;
        uint64_t display1 = 0, display2 = 0, bgcolor = 0, mark = 0, tick = 0;
    };

    struct GsQueueItem
    {
        uint64_t epoch = gsPrivCurrentEpoch();
        std::function<void()> control;
        size_t chargedControlBytes=0;
        bool residentReserved=false;
        size_t queueBytes()const{return chargedControlBytes?chargedControlBytes:data.size();}
        uint8_t path = 3;
        bool isPacket = true;
        bool isDisplayCapture = false;
        uint8_t reg = 0;
        uint64_t value = 0;
        std::vector<uint8_t> data;
        GsDisplayCapture display;
    };

    struct GsAsync
    {
        std::mutex m;
        std::condition_variable work;    // worker: items available
        std::condition_variable drained; // producers/drainers: queue shrank or emptied
        std::deque<GsQueueItem> queue;
        size_t queuedBytes = 0;
        size_t residentOwnedBytes = 0;
        size_t backendHeldBytes = 0;  // packet bytes parked in the backend behind a SIGNAL ack
        size_t backendHeldItems = 0;  // held lanes, strict arrival order
        uint64_t enqueued = 0;  // items ever queued
        uint64_t completed = 0; // items ever processed; parked work does not complete
        uint64_t handed = 0;    // items ever popped for execution (>= completed while parked)
        uint64_t vsyncMark = 0; // `enqueued` at the latest vblank
        uint64_t prevVsyncMark = 0; // `enqueued` at the vblank before that
        uint64_t prev2VsyncMark = 0; // and the one before that (pacing slack, D44)
        // Display state captured at the latest vblank (D40): present shows exactly this
        // state instead of whatever the registers/queue hold when the window loop wakes.
        GsDisplayCapture vblankDisplay;
        GsDisplayCapture lastQueuedDisplay;
        uint64_t drawingSerial = 0, lastCaptureDrawingSerial = 0;
        uint64_t lastDrawingMark = 0;
        bool busy = false;
        bool started = false;
        bool stopping = false;
        std::thread worker;
    };

    GsAsync g_gsAsync;
    std::atomic<bool> g_gsStopRequested{false};
    std::mutex g_gsJoinMutex; // Serializes host joins, never held by the worker.
    GSRegisters *g_gsPrivRegs = nullptr; // set by GS::init; read at vblank (D40)
    GS *g_gsInstance = nullptr;
    struct PublishedDisplayFrame
    {
        uint64_t epoch = 0;
        std::vector<uint8_t> pixels;
        uint32_t width = 0, height = 0, displayFbp = 0, sourceFbp = 0;
        bool preferred = false;
        uint64_t tick = 0;
        std::optional<reo_gpu_present::Receipt> resident;
    };
    // Host presentation never takes the GS state lock or drains newer drawing.
    // The worker publishes pixels belonging to an ordered post-flip marker.
    std::mutex g_publishedDisplayMutex;
    std::shared_ptr<const PublishedDisplayFrame> g_publishedDisplay;
    std::mutex g_gpuPresentTargetMutex;
    reo_gpu_present::Target g_gpuPresentTarget{};
    std::atomic<bool> g_gpuPresentDiagnostic{false};
    std::atomic<uint64_t> g_vblankSeq{0u}; // display snapshots taken so far
    std::mutex g_vblankWaitMutex;
    std::condition_variable g_vblankCv; // present loop wakes on each snapshot (D44)
    // First graphics-backend error latch. The worker records only the FIRST
    // exception: later secondary errors (for example a movie FIFO reservation
    // made impossible by the already stopped worker) must never overwrite it.
    std::atomic_flag g_gsBackendFailureClaim = ATOMIC_FLAG_INIT;
    std::atomic<bool> g_gsBackendFailurePublished{false};
    char g_gsBackendFailureText[512] = {};
    thread_local bool t_isGsWorker = false;
    thread_local const GsDisplayCapture *t_displayCapture = nullptr;

    // Opt-in evidence only. Worker-owned state and data are captured at the
    // actual ordered publication marker; independent SHOT reads are not used.
    bool publicationProbeEnabled()
    {
        static const bool enabled = [] {
            const char *e = std::getenv("REO_GS_PUBLICATION_PROBE");
            return e && std::atoi(e) != 0;
        }();
        return enabled;
    }
    thread_local uint64_t t_publicationExecutingSerial = 0;

    struct PublicationCommand
    {
        uint64_t serial = 0, value = 0;
        uint8_t reg = 0;
        bool packet = false;
        bool capture = false;
        GsDisplayCapture display;
        uint32_t originalBytes = 0;
        std::vector<uint8_t> bytes;
    };
    struct PublicationEvidence
    {
        uint64_t serial = 0, tick = 0, mark = 0, previousMarkerSerial = 0, historyStartSerial = 0;
        int64_t ns = 0;
        double elapsed = 0, lamp = 0, mirror = 0, green = 0;
        uint32_t fbp = 0, source = 0, width = 0, height = 0;
        bool valid = false, preferred = false, truncated = false;
        uint64_t droppedCommands = 0, droppedBytes = 0;
        std::string state;
        std::vector<uint8_t> vram, rgba;
        std::deque<PublicationCommand> commands;
    };
    struct PublicationProbe
    {
        using Clock = std::chrono::steady_clock;
        Clock::time_point epoch = Clock::now();
        double at = 0, seconds = 20;
        unsigned dumps = 0, checks = 0;
        bool active = false, finished = false, waiting = false;
        uint32_t waitingFbp = 0;
        std::array<uint32_t, 2> fbps{0u, 112u};
        std::array<PublicationEvidence, 2> previous;
        std::array<bool, 2> havePrevious{false, false};
        std::deque<PublicationCommand> commands;
        uint64_t previousMarkerSerial = 0, recordingStartSerial = 0, lastDroppedSerial = 0, droppedCommands = 0, droppedBytes = 0;
        std::array<uint64_t, 256> rawRegisters{};
        std::array<bool, 256> rawRegisterSeen{};
        std::array<std::array<uint64_t, 2>, 16> packedRegisters{};
        std::array<bool, 16> packedRegisterSeen{};
        size_t commandBytes = 0;
        bool truncated = true; // Commands before the first selected marker are absent.
        std::filesystem::path directory;
        PublicationProbe()
        {
            if (const char *e = std::getenv("REO_GS_PUBLICATION_PROBE_AT")) at = std::max(0.0, std::strtod(e, nullptr));
            if (const char *e = std::getenv("REO_GS_PUBLICATION_PROBE_SECONDS")) seconds = std::clamp(std::strtod(e, nullptr), .001, 60.0);
            if (const char *e = std::getenv("REO_GS_PUBLICATION_PROBE_FBP0")) fbps[0] = uint32_t(std::strtoul(e, nullptr, 0));
            if (const char *e = std::getenv("REO_GS_PUBLICATION_PROBE_FBP1")) fbps[1] = uint32_t(std::strtoul(e, nullptr, 0));
            const char *dir = std::getenv("REO_GS_PUBLICATION_PROBE_DIR");
            directory = dir ? dir : ".";
            std::error_code error;
            std::filesystem::create_directories(directory, error);
            if (error) finished = true;
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(epoch.time_since_epoch()).count();
            std::fprintf(stderr, "[GS-PUB-PROBE-CONFIG] epoch_ns=%lld at=%.6f seconds=%.6f fbps=%u,%u max_checks=512 max_dumps=8 max_commands=4096 max_command_bytes=8388608 lamp_roi=.54,0,.70,.11 mirror_roi=.28,.15,.63,.29 lamp_drop=.80 mirror_drop=.55 green=.80 directory=%s error=%d\n",
                static_cast<long long>(ns), at, seconds, fbps[0], fbps[1], directory.string().c_str(), error.value());
        }
        static PublicationProbe &get() { static PublicationProbe probe; return probe; }
        void record(const GsQueueItem &item)
        {
            if (!active || finished) return;
            constexpr size_t byteLimit = 8u * 1024u * 1024u;
            PublicationCommand command;
            command.serial = t_publicationExecutingSerial;
            command.packet = item.isPacket; command.reg = item.reg; command.value = item.value;
            command.capture = item.isDisplayCapture; command.display = item.display;
            command.originalBytes = uint32_t(item.data.size());
            if (item.data.size() > byteLimit)
            {
                truncated = true; ++droppedCommands; droppedBytes += item.data.size();
                lastDroppedSerial = command.serial;
                return;
            }
            while (!commands.empty() && (commands.size() >= 4096u || commandBytes + item.data.size() > byteLimit))
            {
                commandBytes -= commands.front().bytes.size();
                droppedBytes += commands.front().originalBytes; ++droppedCommands;
                lastDroppedSerial = std::max(lastDroppedSerial, commands.front().serial);
                commands.pop_front(); truncated = true;
            }
            command.bytes = item.data;
            commandBytes += command.bytes.size(); commands.push_back(std::move(command));
        }
        static double roiLuma(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height,
                              double x0, double y0, double x1, double y1)
        {
            uint64_t sum = 0, count = 0;
            for (uint32_t y = uint32_t(height * y0); y < uint32_t(height * y1); ++y)
                for (uint32_t x = uint32_t(width * x0); x < uint32_t(width * x1); ++x)
                {
                    const size_t off = (size_t(y) * width + x) * 4u;
                    if (off + 3u >= pixels.size()) continue;
                    sum += 54u * pixels[off] + 183u * pixels[off + 1u] + 19u * pixels[off + 2u]; ++count;
                }
            return count ? double(sum) / double(count * 256u) : 0.0;
        }
        static double greenFraction(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
        {
            uint64_t green = 0, count = 0;
            for (uint32_t y = 0; y < height; y += 8u) for (uint32_t x = 0; x < width; x += 8u)
            {
                const size_t off = (size_t(y) * width + x) * 4u;
                if (off + 3u >= pixels.size()) continue;
                const unsigned r = pixels[off], g = pixels[off + 1u], b = pixels[off + 2u];
                green += g >= 60u && g * 2u > r * 3u && g * 2u > b * 3u; ++count;
            }
            return count ? double(green) / double(count) : 0.0;
        }
        static uint64_t hash(const std::vector<uint8_t> &bytes)
        {
            uint64_t value = 14695981039346656037ull;
            for (uint8_t byte : bytes) value = (value ^ byte) * 1099511628211ull;
            return value;
        }
        bool bytesFile(const std::string &name, const void *bytes, size_t size)
        {
            FILE *f = std::fopen((directory / name).string().c_str(), "wb");
            if (!f) return false;
            const bool wrote = size == 0u || std::fwrite(bytes, 1u, size, f) == size;
            const bool closed = std::fclose(f) == 0;
            return wrote && closed;
        }
        void save(const PublicationEvidence &e, const char *role)
        {
            if (dumps >= 8u) { finished = true; return; }
            char base[80]; std::snprintf(base, sizeof(base), "gs_pub_%u_%s_fbp%u_tick%llu", dumps++, role, e.fbp, static_cast<unsigned long long>(e.tick));
            const std::string prefix = base;
            bool ok = bytesFile(prefix + ".vram.bin", e.vram.data(), e.vram.size());
            ok = bytesFile(prefix + ".rgba.bin", e.rgba.data(), e.rgba.size()) && ok;
            std::ostringstream json;
            json << "{\"role\":\"" << role << "\",\"ns\":" << e.ns << ",\"elapsed\":" << e.elapsed
                 << ",\"tick\":" << e.tick << ",\"capture_mark\":" << e.mark << ",\"executing_serial\":" << e.serial
                 << ",\"previous_marker_serial\":" << e.previousMarkerSerial << ",\"fbp\":" << e.fbp << ",\"src\":" << e.source
                 << ",\"history_start_serial\":" << e.historyStartSerial << ",\"faithful_replay_proven\":false"
                 << ",\"valid\":" << e.valid << ",\"preferred\":" << e.preferred << ",\"width\":" << e.width << ",\"height\":" << e.height
                 << ",\"lamp_luma\":" << e.lamp << ",\"mirror_luma\":" << e.mirror << ",\"green_fraction\":" << e.green
                 << ",\"vram_fnv\":" << hash(e.vram) << ",\"rgba_fnv\":" << hash(e.rgba)
                 << ",\"history_truncated\":" << e.truncated << ",\"dropped_commands\":" << e.droppedCommands << ",\"dropped_bytes\":" << e.droppedBytes
                 << ",\"state\":" << e.state << ",\"commands\":[";
            std::vector<uint8_t> packetBytes;
            bool first = true;
            for (const auto &command : e.commands)
            {
                if (!first) json << ',';
                first = false;
                json << "{\"serial\":" << command.serial << ",\"packet\":" << command.packet << ",\"reg\":" << unsigned(command.reg)
                     << ",\"value\":" << command.value << ",\"offset\":" << packetBytes.size() << ",\"bytes\":" << command.bytes.size()
                     << ",\"original_bytes\":" << command.originalBytes << ",\"fnv\":" << hash(command.bytes)
                     << ",\"capture\":" << command.capture;
                if (command.capture)
                    json << ",\"display\":{\"valid\":" << command.display.valid << ",\"mark\":" << command.display.mark
                         << ",\"tick\":" << command.display.tick << ",\"pmode\":" << command.display.pmode
                         << ",\"smode2\":" << command.display.smode2 << ",\"dispfb1\":" << command.display.dispfb1
                         << ",\"dispfb2\":" << command.display.dispfb2 << ",\"display1\":" << command.display.display1
                         << ",\"display2\":" << command.display.display2 << ",\"bgcolor\":" << command.display.bgcolor << '}';
                json << '}';
                packetBytes.insert(packetBytes.end(), command.bytes.begin(), command.bytes.end());
            }
            json << "]}";
            ok = bytesFile(prefix + ".commands.bin", packetBytes.data(), packetBytes.size()) && ok;
            const std::string text = json.str(); ok = bytesFile(prefix + ".json", text.data(), text.size()) && ok;
            std::fprintf(stderr, "[GS-PUB-PROBE-DUMP] prefix=%s role=%s ns=%lld elapsed=%.6f tick=%llu serial=%llu mark=%llu fbp=%u src=%u valid=%u lamp=%.6f mirror=%.6f green=%.6f commands=%zu truncated=%u files_ok=%u\n",
                prefix.c_str(), role, static_cast<long long>(e.ns), e.elapsed, static_cast<unsigned long long>(e.tick),
                static_cast<unsigned long long>(e.serial), static_cast<unsigned long long>(e.mark), e.fbp, e.source, unsigned(e.valid),
                e.lamp, e.mirror, e.green, e.commands.size(), unsigned(e.truncated), unsigned(ok));
        }
        template<class MakeState>
        void inspect(const uint8_t *vram, uint32_t vramSize, const std::vector<uint8_t> &pixels,
                     uint32_t width, uint32_t height, uint32_t fbp, uint32_t source, bool preferred, bool valid,
                     const GsDisplayCapture &display, MakeState makeState)
        {
            if (finished) return;
            const auto now = Clock::now();
            const double elapsed = std::chrono::duration<double>(now - epoch).count();
            if (elapsed < at) return;
            if (elapsed >= at + seconds || ++checks > 512u)
            {
                std::fprintf(stderr, "[GS-PUB-PROBE-END] elapsed=%.6f checks=%u dumps=%u waiting=%u\n", elapsed, checks, dumps, unsigned(waiting));
                active = false; finished = true; commands.clear(); return;
            }
            active = true;
            const unsigned slot = fbp == fbps[0] ? 0u : fbp == fbps[1] ? 1u : 2u;
            const bool selected = slot < 2u && vram && vramSize;
            const double lamp = valid ? roiLuma(pixels, width, height, .54, 0, .70, .11) : 0;
            const double mirror = valid ? roiLuma(pixels, width, height, .28, .15, .63, .29) : 0;
            const double green = valid ? greenFraction(pixels, width, height) : 0;
            const bool bad = selected && ((!valid || green >= .80) ||
                (havePrevious[slot] && (lamp < previous[slot].lamp * .80 || mirror < previous[slot].mirror * .55)));
            const bool normal = selected && !bad && valid && lamp >= 20.0 && mirror >= 12.0 && green < .20;
            if (selected && (normal || bad))
            {
                PublicationEvidence evidence;
                evidence.serial = t_publicationExecutingSerial; evidence.tick = display.tick; evidence.mark = display.mark;
                evidence.previousMarkerSerial = previousMarkerSerial;
                evidence.historyStartSerial = havePrevious[slot] ? previous[slot].serial : recordingStartSerial;
                evidence.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
                evidence.elapsed = elapsed; evidence.lamp = lamp; evidence.mirror = mirror; evidence.green = green;
                evidence.fbp = fbp; evidence.source = source; evidence.width = width; evidence.height = height;
                evidence.valid = valid; evidence.preferred = preferred;
                evidence.truncated = !havePrevious[slot] || lastDroppedSerial > evidence.historyStartSerial;
                evidence.droppedCommands = droppedCommands; evidence.droppedBytes = droppedBytes;
                evidence.state = makeState(); evidence.vram.assign(vram, vram + vramSize); evidence.rgba = pixels;
                for (const auto &command : commands)
                    if (command.serial > evidence.historyStartSerial) evidence.commands.push_back(command);
                if (!waiting && bad)
                {
                    if (havePrevious[slot]) save(previous[slot], "previous_normal_same_fbp");
                    save(evidence, "bad"); waiting = true; waitingFbp = fbp;
                }
                else if (waiting && normal && fbp == waitingFbp)
                {
                    save(evidence, "next_normal_same_fbp"); waiting = false; active = false; finished = true;
                    std::fprintf(stderr, "[GS-PUB-PROBE-END] elapsed=%.6f checks=%u dumps=%u waiting=0\n", elapsed, checks, dumps);
                }
                if (normal) { previous[slot] = std::move(evidence); havePrevious[slot] = true; }
            }
            if (!recordingStartSerial) recordingStartSerial = t_publicationExecutingSerial;
            previousMarkerSerial = t_publicationExecutingSerial;
        }
    };
    template<class Callback> struct PublicationProbeExit
    {
        Callback callback;
        explicit PublicationProbeExit(Callback value) : callback(value) {}
        ~PublicationProbeExit() { callback(); }
    };
    uint32_t publicationFloatBits(const float &value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
    std::string publicationHexBytes(const void *data, size_t size)
    {
        static constexpr char digits[] = "0123456789abcdef";
        const auto *bytes = static_cast<const unsigned char *>(data);
        std::string result(size * 2u, '0');
        for (size_t i = 0; i < size; ++i)
        {
            result[i * 2u] = digits[bytes[i] >> 4u];
            result[i * 2u + 1u] = digits[bytes[i] & 15u];
        }
        return result;
    }
    thread_local uint64_t t_copiedFrameTick = 0;
    constexpr size_t kGsQueueMaxBytes = 64u * 1024u * 1024u;
    // Cached per GS session (GS::init resets it): this is evaluated for every
    // queued GS item, and a CRT getenv per packet was a measurable share of the
    // guest thread (2026-10-18 profile). Re-read at each session start so a
    // test or fixture that sets the variable before init still observes it.
    std::atomic<int> g_residentWaitSpaceCached{-1};
    bool residentWaitSpaceEnabled() {
        int cached=g_residentWaitSpaceCached.load(std::memory_order_relaxed);
        if(cached<0) {
            const char* value=std::getenv("REO_VIF1_GPU_WAIT_RELEASE");
            cached=(value && std::strcmp(value,"1")==0)?1:0;
            g_residentWaitSpaceCached.store(cached,std::memory_order_relaxed);
        }
        return cached!=0;
    }
    bool residentOrdinaryRoom(size_t bytes) {
        // Byte room counts queue bytes plus bytes the backend already holds
        // behind an unacknowledged SIGNAL: both are unprocessed work charged
        // against the same original ceiling.
        return reo_resident_live::FifoReservation::ordinaryRoom(g_gsAsync.queuedBytes + g_gsAsync.backendHeldBytes,g_gsAsync.residentOwnedBytes,bytes);
    }

    // GS_STATE_PACKET_CLASSIFIER_BEGIN
    // Deliberately narrower than a general GIF parser. A single exact PACKED
    // A+D tag may only write inert context state, never vertices or transfers.
    uint64_t gsStateLoad64(const uint8_t *data)
    {
        uint64_t value;
        std::memcpy(&value, data, sizeof(value));
        return value;
    }
    bool gsIsStateOnlyPacket(const uint8_t *data, size_t size)
    {
        if (!data || size < 32u || size > 272u || (size & 15u)) return false;
        const uint64_t tag = gsStateLoad64(data);
        const unsigned loops = unsigned(tag & 0x7fffu);
        constexpr uint64_t allowedTagBits = 0x100000000000ffffull; // NREG=1, EOP, NLOOP.
        if ((tag & ~allowedTagBits) || (tag >> 60u) != 1u || !(tag & 0x8000u) ||
            !loops || loops > 16u || size != 16u + size_t(loops) * 16u || gsStateLoad64(data + 8u) != 0xeull)
            return false;
        for (unsigned i = 0; i < loops; ++i)
        {
            // Upper address bits must be zero, rather than silently truncating
            // unknown A+D encodings as the general runtime parser currently does.
            const uint64_t address = gsStateLoad64(data + 24u + size_t(i) * 16u);
            switch (address)
            {
            case 0x18u: case 0x19u: // XYOFFSET1/2
            case 0x45u: case 0x46u: // DTHE / COLCLAMP
            case 0x4cu: case 0x4du: // FRAME1/2
            case 0x4eu: case 0x4fu: // ZBUF1/2
                break;
            default: return false;
            }
        }
        return true;
    }
    struct GsStatePacketStream
    {
        bool known = true;
        uint32_t pendingImageBytes = 0;
        const char *disabledReason = "none";
        void disable(const char *reason) { known = false; disabledReason = reason; }
        bool canBypass() const { return known && pendingImageBytes == 0u; }
        // Producer-owned under the queue mutex. Track the only packet-to-packet
        // payload continuation supported by processGIFPacket: fragmented IMAGE.
        // Any unproven parse disables this experiment until the next GS::init.
        void observe(const uint8_t *data, size_t size)
        {
            if (!known || size < 16u) return;
            if (!data) { disable("null-data"); return; }
            if (size > 16u * 1024u * 1024u) { disable("packet-size-limit"); return; }
            if (pendingImageBytes)
            {
                const size_t take = std::min<size_t>(pendingImageBytes, size);
                pendingImageBytes -= uint32_t(take); data += take; size -= take;
                if (size < 16u) return;
            }
            size_t offset = 0;
            unsigned tags = 0;
            while (offset + 16u <= size)
            {
                if (++tags > 4096u) { disable("tag-limit"); return; }
                const uint64_t tag = gsStateLoad64(data + offset);
                offset += 16u;
                const unsigned loops = unsigned(tag & 0x7fffu);
                const unsigned format = unsigned((tag >> 58u) & 3u);
                unsigned regs = unsigned(tag >> 60u);
                if (!regs) regs = 16u;
                size_t payload = 0;
                if (format == 0u) payload = size_t(loops) * regs * 16u;
                else if (format == 1u) payload = (size_t(loops) * regs * 8u + 15u) & ~size_t(15u);
                else if (format == 2u)
                {
                    payload = size_t(loops) * 16u;
                    if (payload > size - offset)
                    {
                        pendingImageBytes = uint32_t(payload - (size - offset));
                        return;
                    }
                }
                else { disable("disabled-format"); return; }
                if (payload > size - offset) { disable("fragmented-nonimage"); return; }
                offset += payload;
            }
            if (offset != size) disable("trailing-bytes");
        }
    };
    // GS_STATE_PACKET_CLASSIFIER_END

    GsStatePacketStream g_statePacketStream;
    uint64_t g_statePacketExemptions = 0;
    uint64_t g_statePacketCandidates = 0, g_statePacketImageBlocked = 0, g_statePacketUnknownBlocked = 0;
    bool g_statePacketStopReported = false;
    bool gsStatePacketNoPaceEnabled()
    {
        static const bool enabled = [] {
            const char *e = std::getenv("REO_GS_STATE_PACKET_NO_PACE");
            const bool on = e && std::atoi(e) != 0;
            if (on) std::fprintf(stderr, "[GS-STATE-PACKET-PACE] enabled=1 max_packet_bytes=272 whitelist=XYOFFSET1,XYOFFSET2,DTHE,COLCLAMP,FRAME1,FRAME2,ZBUF1,ZBUF2 byte_cap=67108864 fifo=1\n");
            return on;
        }();
        return enabled;
    }
    std::atomic<uint64_t> g_gsSessionGeneration{0u};
    struct GsProducerPaceDebt { uint64_t generation = 0, target = 0; };
    thread_local GsProducerPaceDebt t_gsProducerPaceDebt;
    unsigned gsDispatchPaceMode() noexcept
    {
        static const unsigned mode = [] {
            const char *e = std::getenv("REO_GS_DISPATCH_PACE");
            const int value = e ? std::atoi(e) : 0;
            const unsigned selected = value == 2 ? 2u : value != 0 ? 1u : 0u;
            if (selected) std::fprintf(stderr, "[GS-DISPATCH-PACE-CONFIG] enabled=1 mode=%u frozen_producer_target=1 boundary_wait=1 backedge_wait=%u io_depth_guard=1 forced_unwind=0 byte_cap=67108864 hard_cap_wait_remains=1\n", selected, unsigned(selected == 2u));
            return selected;
        }();
        return mode;
    }
    bool gsDispatchPaceEnabled() { return gsDispatchPaceMode() != 0u; }
    // Deterministic synchronization fixture only. No game run sets this flag.
    std::mutex g_dispatchTestGateMutex;
    std::condition_variable g_dispatchTestGateCv;
    bool g_dispatchTestGateClosed = false;
    std::atomic<bool> g_dispatchTestGateWaiting{false};
    bool gsDispatchTestGateEnabled()
    {
        static const bool enabled = [] {
            const char *e = std::getenv("REO_GS_DISPATCH_PACE_TEST_GATE");
            return e && std::atoi(e) != 0;
        }();
        return enabled;
    }

    struct GsWaitTimer
    {
        using Clock = std::chrono::steady_clock;
        Clock::time_point started{};
        bool enabled = false;
        GsWaitTimer()
        {
            static const bool logging = [] {
                const char *value = std::getenv("REO_GS_WAIT_LOG");
                return value && std::atoi(value) != 0;
            }();
            enabled = logging;
            if (enabled)
            {
                static const auto epoch = Clock::now();
                static const double at = [] {
                    const char *value = std::getenv("REO_GS_WAIT_AT");
                    const double parsed = value ? std::strtod(value, nullptr) : 0.0;
                    return parsed > 0.0 ? parsed : 0.0;
                }();
                started = Clock::now();
                enabled = std::chrono::duration<double>(started - epoch).count() >= at;
            }
        }
        // Caller holds the queue mutex, serializing the bounded sample count.
        void finish(const char *operation, uint64_t target, const char *item) const
        {
            if (!enabled) return;
            static unsigned samples = 0;
            if (samples >= 64) return;
            const auto now = Clock::now();
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - started).count();
            if (us <= 10000) return;
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
            std::fprintf(stderr, "[GS-WAIT] n=%u ns=%lld operation=%s wait_us=%lld queued_bytes=%zu enqueued=%llu completed=%llu target=%llu item=%s busy=%u\n",
                ++samples, static_cast<long long>(ns), operation, static_cast<long long>(us),
                g_gsAsync.queuedBytes, static_cast<unsigned long long>(g_gsAsync.enqueued),
                static_cast<unsigned long long>(g_gsAsync.completed), static_cast<unsigned long long>(target),
                item, unsigned(g_gsAsync.busy));
        }
    };

    bool gsThreadEnabled()
    {
        // On by default; REO_GS_THREAD=0 runs the GS synchronously on the kicking thread.
        static const bool on = []() {
            const char *e = std::getenv("REO_GS_THREAD");
            return !(e && e[0] == '0');
        }();
        return on;
    }

    // REO_DISPLAY_RATE=N (61..360): the GS worker, which owns the backend route, presents the
    // last displayed image again between queue items on a fixed grid of display intervals.
    // Slots within half an interval of a scanout capture are skipped, so presents total about
    // N per second. Repeats only re-show the last image (the presenter camera-warps them).
    std::chrono::microseconds displayRepeatInterval()
    {
        static const std::chrono::microseconds interval = [] {
            const char* v = std::getenv("REO_DISPLAY_RATE");
            const int rate = v ? std::atoi(v) : 0;
            return std::chrono::microseconds(rate > 60 && rate <= 360 ? 1000000 / rate : 0);
        }();
        return interval;
    }
    std::chrono::steady_clock::time_point g_nextRepeat{}, g_lastCapture{};
    std::atomic<uint64_t> g_displayRepeats{0};
    void presentRepeatIfDue()
    {
        const auto interval = displayRepeatInterval();
        if (interval.count() == 0 || !gs_backend_bridge::active()) return;
        const auto now = std::chrono::steady_clock::now();
        if (g_nextRepeat.time_since_epoch().count() == 0 || g_nextRepeat < now - interval) g_nextRepeat = now + interval;
        if (now < g_nextRepeat) return;
        g_nextRepeat += interval;
        if (now - g_lastCapture < interval / 2) return;
        bool presented = false;
        try { if (g_backendRoute.presentRepeat(presented) && presented) g_displayRepeats.fetch_add(1, std::memory_order_relaxed); }
        catch (...) {}  // a failed backend is reported by its regular path
    }

    void gsWorkerMain(GS *gs)
    {
        t_isGsWorker = true;
        for (;;)
        {
            presentRepeatIfDue();
            GsQueueItem item;
            {
                std::unique_lock<std::mutex> lock(g_gsAsync.m);
                if (displayRepeatInterval().count()) {
                    // Wake for the next repeat slot even when no GS work arrives.
                    while (!g_gsAsync.stopping && g_gsAsync.queue.empty()) {
                        if (g_gsAsync.work.wait_until(lock, g_nextRepeat) == std::cv_status::timeout) {
                            lock.unlock(); presentRepeatIfDue(); lock.lock();
                        }
                    }
                } else
                g_gsAsync.work.wait(lock, [] { return g_gsAsync.stopping || !g_gsAsync.queue.empty(); });
                if (g_gsAsync.stopping) break;
                item = std::move(g_gsAsync.queue.front());
                g_gsAsync.queue.pop_front();
                ++g_gsAsync.handed; // parked work keeps this serial open until the hold empties
                g_gsAsync.busy = true;
                if (publicationProbeEnabled()) t_publicationExecutingSerial = g_gsAsync.completed + 1u;
            }
            if (gsDispatchTestGateEnabled())
            {
                std::unique_lock<std::mutex> gateLock(g_dispatchTestGateMutex);
                if (g_dispatchTestGateClosed)
                {
                    g_dispatchTestGateWaiting.store(true, std::memory_order_release);
                    g_dispatchTestGateCv.wait(gateLock, [] {
                        return !g_dispatchTestGateClosed || g_gsStopRequested.load(std::memory_order_acquire);
                    });
                    g_dispatchTestGateWaiting.store(false, std::memory_order_release);
                }
            }
            if (publicationProbeEnabled()) (void)PublicationProbe::get();
            const GsBackendEpochScope ownerEpoch(item.epoch);
            try {
                if (item.control) item.control();
                else if (item.isDisplayCapture && gs_backend_bridge::active()) {
                    if (item.epoch != gsPrivCurrentEpoch()) {
                        // Still retire the queue marker below; obsolete scanout never reaches GPU/front state.
                    } else {
                        gs_backend_bridge::Frame gpu;
                        g_lastCapture = std::chrono::steady_clock::now();
                        g_backendRoute.capture({item.display.registers, item.display.tick, item.epoch, g_gpuPresentDiagnostic.exchange(false,std::memory_order_acq_rel)}, gpu);
                        // Empty captures deliberately retire a stale progressive marker.
                        // Keep the previous immutable picture; drawing and marker
                        // completion still retire through the normal FIFO below.
                        if (gpu.width || gpu.height || gpu.resident || !gpu.rgba.empty()) {
                            auto frame = std::make_shared<PublishedDisplayFrame>();
                            frame->resident = gpu.resident;
                            frame->pixels = std::move(gpu.rgba);
                            // Scanout RGB already includes the guest circuit merge. Host
                            // composition must not apply GS framebuffer alpha again.
                            if (!frame->resident) // Legacy/explicit diagnostic host pixels only.
                                for (size_t alpha = 3; alpha < frame->pixels.size(); alpha += 4)
                                    frame->pixels[alpha] = 255;
                            frame->width = gpu.width; frame->height = gpu.height;
                            frame->tick = gpu.tick; frame->displayFbp = gpu.displayFbp;
                            frame->sourceFbp = gpu.sourceFbp; frame->preferred = gpu.preferred;
                            frame->epoch = item.epoch;
                            std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
                            std::lock_guard<std::mutex> publishedLock(g_publishedDisplayMutex);
                            if (item.epoch == gsPrivCurrentEpoch())
                                g_publishedDisplay = (frame->resident || !frame->pixels.empty()) ? std::move(frame) : nullptr;
                        }
                    }
                }
                else if (item.isPacket && gs_backend_bridge::active())
                    g_backendRoute.gif(item.path, item.data.data(), item.data.size());
                else if (!item.isDisplayCapture && gs_backend_bridge::active())
                    g_backendRoute.reg(item.reg, item.value);
                else {
            if (item.isDisplayCapture)
            {
                t_displayCapture = &item.display;
                gs->latchHostPresentationFrame();
                t_displayCapture = nullptr;
                auto frame = std::make_shared<PublishedDisplayFrame>();
                frame->tick = item.display.tick;
                const bool valid = gs->copyLatchedHostPresentationFrame(frame->pixels, frame->width, frame->height,
                                                                        &frame->displayFbp, &frame->sourceFbp, &frame->preferred);
                std::lock_guard<std::mutex> publishedLock(g_publishedDisplayMutex);
                g_publishedDisplay = valid ? std::move(frame) : nullptr;
            }
            else if (item.isPacket)
                gs->processGIFPacket(item.data.data(), static_cast<uint32_t>(item.data.size()));
            else
                gs->writeRegister(item.reg, item.value);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[GS-BACKEND-FAIL] %s\n", e.what());
                ps2GsLatchBackendFailure(e.what());
                ps2GsRequestWorkerStop();
            } catch (...) { ps2GsLatchBackendFailure("unknown GPU backend exception"); ps2GsRequestWorkerStop(); }
            if (!item.control && !gs_backend_bridge::active() && publicationProbeEnabled() && !g_gsStopRequested.load(std::memory_order_relaxed)) PublicationProbe::get().record(item);
            // Held-work ownership sample: after the executed item, ask the
            // backend (Route-serialized, same worker thread) exactly how much
            // submitted work is still parked behind the SIGNAL. A nonzero hold
            // means this item (and every serial since the last clear) is NOT
            // processed yet: `completed` must not advance, so drainers,
            // pacing budgets and dependent completion callbacks can never
            // mistake a buffered packet for executed work.
            size_t heldNowBytes = 0, heldNowItems = 0;
            bool holdCleared = true; // software/unknown-backend paths hold nothing
            if (gs_backend_bridge::active() && !g_gsStopRequested.load(std::memory_order_relaxed)) {
                try {
                    g_backendRoute.heldReport(heldNowBytes, heldNowItems);
                    // Both bytes AND lanes must be zero: a held register lane
                    // (e.g. a pending SIGNAL) parks zero bytes but is still
                    // outstanding work. Claiming clearance on bytes alone would
                    // let a completion waiter see "done" while a SIGNAL is
                    // still awaiting acknowledgment.
                    holdCleared = heldNowBytes == 0u && heldNowItems == 0u;
                } catch (const std::exception& e) {
                    // The hold state is unverifiable: keep parked serials open
                    // (completion cannot be claimed) and stop via the latch.
                    holdCleared = false;
                    std::fprintf(stderr, "[GS-BACKEND-FAIL] %s\n", e.what());
                    ps2GsLatchBackendFailure(e.what());
                    ps2GsRequestWorkerStop();
                } catch (...) {
                    holdCleared = false;
                    ps2GsLatchBackendFailure("unknown GPU backend exception");
                    ps2GsRequestWorkerStop();
                }
            }
            {
                std::lock_guard<std::mutex> lock(g_gsAsync.m);
                g_gsAsync.busy = false;
                if (g_gsAsync.stopping) {g_gsAsync.queuedBytes=0;g_gsAsync.residentOwnedBytes=0;g_gsAsync.backendHeldBytes=0;g_gsAsync.backendHeldItems=0;}
                else {
                    if(item.residentReserved)g_gsAsync.residentOwnedBytes-=item.queueBytes();
                    g_gsAsync.queuedBytes-=item.queueBytes();
                    // Full clearance (ack resumed, RESET canceled, or no hold):
                    // every handed serial is finished exactly once, here.
                    if (holdCleared) g_gsAsync.completed = g_gsAsync.handed;
                    g_gsAsync.backendHeldBytes = holdCleared ? 0u : heldNowBytes;
                    g_gsAsync.backendHeldItems = holdCleared ? 0u : heldNowItems;
                }
            }
            g_gsAsync.drained.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock(g_gsAsync.m);
            g_gsAsync.busy = false;
            g_gsAsync.started = false;
            g_gsAsync.completed = g_gsAsync.enqueued;
            // Worker exit is the final cancellation of any parked work: the
            // retained ownership is released once, together with the old
            // completed==enqueued catch-up, so wakeups see a settled balance.
            g_gsAsync.backendHeldBytes = 0;
            g_gsAsync.backendHeldItems = 0;
        }
        t_isGsWorker = false;
        g_gsAsync.drained.notify_all();
    }

    // Queues the call for the worker; false = run it synchronously (disabled / on worker).
    bool gsEnqueue(GS *gs, GsQueueItem &&item)
    {
        // Discard after stop as handled; false would execute against guest RAM
        // synchronously while the host is joining and freeing that RAM.
        if (g_gsStopRequested.load(std::memory_order_acquire)) return true;
        if (t_isGsWorker || !gsThreadEnabled())
            return false;
        const GsWaitTimer waitTimer;
        const bool stageProfile=item.isPacket && item.path==1u && ps2VifKickVuProfileActive();
        using StageClock=std::chrono::steady_clock;
        const auto acquireBegin=stageProfile?StageClock::now():StageClock::time_point{};
        std::unique_lock<std::mutex> lock(g_gsAsync.m);
        if(stageProfile) ps2VifKickStageRecord(3,uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(StageClock::now()-acquireBegin).count()),0,g_gsAsync.queuedBytes);
        if (g_gsAsync.stopping) return true;
        if (!g_gsAsync.started)
        {
            g_gsAsync.started = true;
            g_gsAsync.worker = std::thread(gsWorkerMain, gs);
        }
        // Pacing: the GS may lag at most about one frame. A real EE cannot run ahead of the
        // GS because the game waits for GS completion; without this the guest queued ~23 s
        // of logo drawing and present (which drains) froze on a stale frame (D39).
        const uint64_t paceTarget = g_gsAsync.prev2VsyncMark;
        const bool dispatchExperiment = gsDispatchPaceEnabled();
        const bool stateExperiment = gsStatePacketNoPaceEnabled();
        const bool stateOnly = stateExperiment && item.isPacket && gsIsStateOnlyPacket(item.data.data(), item.data.size());
        if (stateOnly)
        {
            ++g_statePacketCandidates;
            if (!g_statePacketStream.known) ++g_statePacketUnknownBlocked;
            else if (g_statePacketStream.pendingImageBytes) ++g_statePacketImageBlocked;
        }
        const auto waitBegin=stageProfile?StageClock::now():StageClock::time_point{};
        const size_t ownedItemBytes=item.queueBytes();
        g_gsAsync.drained.wait(lock, [paceTarget, stateOnly, dispatchExperiment, ownedItemBytes] {
            // Two frames of slack (D44): with one, a heavy frame made the game thread wait
            // while holding the guest lock, delaying the VBLANK handler (present hitches).
            // IRQs keep advancing while this producer waits. Chasing a moving mark
            // could starve the producer forever, particularly during turbo boot.
            // Recheck continuation after each wake: another producer may have
            // queued a fragmented IMAGE while this producer awaited byte space.
            const bool exempt = stateOnly && g_statePacketStream.canBypass();
            // The byte budget counts queue bytes plus bytes already handed to
            // the backend but parked behind an unacknowledged SIGNAL there
            // (ownership moved at handover): both are unprocessed work the
            // guest must pace against, so a stall backs up the guest like the
            // hardware GIF FIFO does. Parked register lanes carry no bytes.
            const bool byteRoom = residentWaitSpaceEnabled()
                ? residentOrdinaryRoom(ownedItemBytes)
                : g_gsAsync.queuedBytes + g_gsAsync.backendHeldBytes < kGsQueueMaxBytes;
            return g_gsAsync.stopping || (byteRoom &&
                                         (dispatchExperiment || exempt || g_gsAsync.completed >= paceTarget));
        });
        if(stageProfile) ps2VifKickStageRecord(4,uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(StageClock::now()-waitBegin).count()),0,g_gsAsync.queuedBytes);
        if (g_gsAsync.stopping) return true;
        const bool exempt = stateOnly && g_statePacketStream.canBypass();
        waitTimer.finish("enqueue", paceTarget, exempt ? "state-packet" : item.isPacket ? "packet" : "register");
        if (stateExperiment && item.isPacket)
        {
            const bool wasKnown = g_statePacketStream.known;
            g_statePacketStream.observe(item.data.data(), item.data.size());
            if (wasKnown && !g_statePacketStream.known)
                std::fprintf(stderr, "[GS-STATE-PACKET-STREAM] disabled=1 ordinal=%llu reason=%s bytes=%zu\n",
                    static_cast<unsigned long long>(g_gsAsync.enqueued + 1u), g_statePacketStream.disabledReason, item.data.size());
        }
        if (exempt)
        {
            const uint64_t count = ++g_statePacketExemptions;
            if (count <= 8u || (count <= 4096u && count % 256u == 0u))
                std::fprintf(stderr, "[GS-STATE-PACKET-NOPACE] n=%llu ordinal=%llu completed=%llu target=%llu bytes=%zu queued_bytes=%zu\n",
                    static_cast<unsigned long long>(count), static_cast<unsigned long long>(g_gsAsync.enqueued + 1u),
                    static_cast<unsigned long long>(g_gsAsync.completed), static_cast<unsigned long long>(paceTarget),
                    item.data.size(), g_gsAsync.queuedBytes);
        }
        g_gsAsync.queuedBytes += item.data.size();
        ++g_gsAsync.enqueued;
        // Never wait for this target inside DMA/MMIO, which still owns the IO
        // mutex. Only the submitting guest producer receives debt. IRQ/alarm
        // workers, and guest audio threads without GS submissions, receive none.
        if (dispatchExperiment && ps2_sched::currentThread() >= 1 && g_gsAsync.completed < paceTarget)
        {
            const uint64_t generation = g_gsSessionGeneration.load(std::memory_order_relaxed);
            if (t_gsProducerPaceDebt.generation != generation) t_gsProducerPaceDebt = {generation, 0};
            t_gsProducerPaceDebt.target = std::max(t_gsProducerPaceDebt.target, paceTarget);
        }
        ++g_gsAsync.drawingSerial;
        g_gsAsync.lastDrawingMark = g_gsAsync.enqueued;
        const bool overhead = stageProfile && vif_launch_overhead::active();
        const auto pushBegin = overhead ? vif_launch_overhead::Clock::now() : vif_launch_overhead::Clock::time_point{};
        g_gsAsync.queue.push_back(std::move(item));
        lock.unlock();
        g_gsAsync.work.notify_one();
        if (overhead) vif_launch_overhead::recordStage(vif_launch_overhead::GsPushNotify, vif_launch_overhead::durationNs(pushBegin), 0);
        return true;
    }

    // Called once per vblank (interrupt worker): moves the pacing marks.
    void gsMarkVsyncImpl()
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        if (g_gsAsync.stopping) return;
        g_gsAsync.prev2VsyncMark = g_gsAsync.prevVsyncMark;
        g_gsAsync.prevVsyncMark = g_gsAsync.vsyncMark;
        // Capture-only work must not advance the guest drawing pacing target.
        // Physical queue positions still include captures for ordered drains.
        g_gsAsync.vsyncMark = g_gsAsync.lastDrawingMark;
    }

    bool sameDisplayCapture(const GsDisplayCapture &a, const GsDisplayCapture &b)
    {
        // Tick only changes pixels for the optional field-bob mode. Otherwise
        // identical registers and VRAM produce the same immutable scanout.
        static const bool fieldBob = std::getenv("REO_FIELD_BOB") != nullptr;
        const bool fieldParityMatters = (fieldBob || gs_backend_bridge::active()) && (b.smode2 & 1u);
        return a.valid && (!gs_backend_bridge::active() || (a.epoch == b.epoch && a.registers == b.registers)) && a.pmode == b.pmode && a.smode2 == b.smode2 &&
               a.dispfb1 == b.dispfb1 && a.dispfb2 == b.dispfb2 &&
               a.display1 == b.display1 && a.display2 == b.display2 &&
               a.bgcolor == b.bgcolor && (!fieldParityMatters || ((a.tick ^ b.tick) & 1u) == 0);
    }

    // Called after the game's VBLANK_START handlers ran (they flip DISPFB): captures the
    // display registers and the GS queue position for present (D40/D41). Taking it before
    // the handlers showed the pre-flip buffer while the game was already redrawing it.
    void gsSnapshotDisplayImpl()
    {
        if (g_gsStopRequested.load(std::memory_order_acquire)) return;
        const uint64_t captureTick = ps2_syscalls::GetCurrentVSyncTick();
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        if (g_gsAsync.stopping) return;
        if (g_gsPrivRegs)
        {
            auto &vb = g_gsAsync.vblankDisplay;
            static_assert(sizeof(vb.registers) == sizeof(GSRegisters), "Private GS register layout");
            {
                std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
                vb.registers = gsPrivSnapshot(*g_gsPrivRegs);
                vb.epoch = gsPrivCurrentEpoch();
            }
            vb.pmode = vb.registers[0];
            vb.smode2 = vb.registers[2];
            vb.dispfb1 = vb.registers[7];
            vb.dispfb2 = vb.registers[9];
            vb.display1 = vb.registers[8];
            vb.display2 = vb.registers[10];
            vb.bgcolor = vb.registers[14];
            vb.mark = g_gsAsync.enqueued;
            vb.tick = captureTick;
            vb.valid = true;
            if (gsThreadEnabled() && g_gsInstance)
            {
                // Cheap interrupt-side marker: no rasterization, pixel copy, or drain
                // while holding the guest CPU. Later drawing cannot pass this capture.
                if (!g_gsAsync.started)
                {
                    g_gsAsync.started = true;
                    g_gsAsync.worker = std::thread(gsWorkerMain, g_gsInstance);
                }
                const bool unchanged = g_gsAsync.lastCaptureDrawingSerial == g_gsAsync.drawingSerial &&
                                       sameDisplayCapture(g_gsAsync.lastQueuedDisplay, vb);
                if (!g_gsAsync.queue.empty() && g_gsAsync.queue.back().isDisplayCapture)
                {
                    // No intervening GS command: both markers see the same VRAM.
                    // Keep the latest display state without creating another item.
                    g_gsAsync.queue.back().display = vb;
                    g_gsAsync.queue.back().epoch = vb.epoch;
                    g_gsAsync.lastQueuedDisplay = vb;
                    g_gsAsync.lastCaptureDrawingSerial = g_gsAsync.drawingSerial;
                }
                else if (!unchanged)
                {
                    GsQueueItem item;
                    item.isPacket = false;
                    item.isDisplayCapture = true;
                    item.display = vb;
                    item.epoch = vb.epoch;
                    ++g_gsAsync.enqueued;
                    g_gsAsync.queue.push_back(std::move(item));
                    g_gsAsync.lastQueuedDisplay = vb;
                    g_gsAsync.lastCaptureDrawingSerial = g_gsAsync.drawingSerial;
                    g_gsAsync.work.notify_one();
                }
            }
            g_vblankSeq.fetch_add(1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> waitLock(g_vblankWaitMutex);
            }
            g_vblankCv.notify_all();
        }
    }

    // Waits until the first `target` queued GS calls have executed.
    void gsDrainTo(uint64_t target)
    {
        if (t_isGsWorker || !gsThreadEnabled())
            return;
        const GsWaitTimer waitTimer;
        std::unique_lock<std::mutex> lock(g_gsAsync.m);
        g_gsAsync.drained.wait(lock, [target] { return g_gsAsync.stopping || g_gsAsync.completed >= target; });
        waitTimer.finish("drain-to", target, "none");
    }

    // Waits until every GS call queued before this point has been executed (not until the
    // queue is empty: producers keep adding, which could starve a reader such as present).
    void gsDrain()
    {
        if (t_isGsWorker || !gsThreadEnabled())
            return;
        const GsWaitTimer waitTimer;
        std::unique_lock<std::mutex> lock(g_gsAsync.m);
        const uint64_t target = g_gsAsync.enqueued;
        g_gsAsync.drained.wait(lock, [target] { return g_gsAsync.stopping || g_gsAsync.completed >= target; });
        waitTimer.finish("drain", target, "none");
    }
}
#include <atomic>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>

namespace
{
    static constexpr uint32_t kDefaultDisplayWidth = 640u;
    static constexpr uint32_t kDefaultDisplayHeight = 448u;
    static constexpr uint32_t kHostFrameWidth = 640u;
    static constexpr uint32_t kHostFrameHeight = 512u;

    uint16_t encodeFramePixelPSMCT16(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
    {
        return static_cast<uint16_t>(((r >> 3) & 0x1Fu) |
                                     (((g >> 3) & 0x1Fu) << 5) |
                                     (((b >> 3) & 0x1Fu) << 10) |
                                     ((a >= 0x40u) ? 0x8000u : 0u));
    }

    uint32_t addrPSMCT16Family(uint32_t basePtr, uint32_t width, uint8_t psm, uint32_t x, uint32_t y)
    {
        switch (psm)
        {
        case GS_PSM_CT16:
            return GSPSMCT16::addrPSMCT16(basePtr, width, x, y);
        case GS_PSM_CT16S:
            return GSPSMCT16::addrPSMCT16S(basePtr, width, x, y);
        case GS_PSM_Z16:
            return GSPSMCT16::addrPSMZ16(basePtr, width, x, y);
        case GS_PSM_Z16S:
            return GSPSMCT16::addrPSMZ16S(basePtr, width, x, y);
        default:
            return 0u;
        }
    }

    static inline uint64_t loadLE64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }

    void decodeDisplaySize(uint64_t display64, uint32_t &outWidth, uint32_t &outHeight)
    {
        const uint32_t dx = static_cast<uint32_t>((display64 >> 0) & 0x0FFFu);
        const uint32_t dy = static_cast<uint32_t>((display64 >> 12) & 0x07FFu);
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);

        outWidth = (dw + 1u) / (magh + 1u);
        outHeight = dh + 1u;

        if (outWidth < 64u || outHeight < 64u)
        {
            outWidth = kDefaultDisplayWidth;
            outHeight = kDefaultDisplayHeight;
        }

        outWidth = std::min<uint32_t>(outWidth, kHostFrameWidth);
        outHeight = std::min<uint32_t>(outHeight, kHostFrameHeight);
    }

    GSFrameReg decodeDisplayFrame(uint64_t dispfb64)
    {
        GSFrameReg frame{};
        frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
        frame.fbw = static_cast<uint32_t>((dispfb64 >> 9) & 0x3Fu);
        frame.psm = static_cast<uint8_t>((dispfb64 >> 15) & 0x1Fu);
        return frame;
    }

    struct GSDisplayReadOrigin
    {
        uint32_t x = 0u;
        uint32_t y = 0u;
    };

    GSDisplayReadOrigin decodeDisplayReadOrigin(uint64_t dispfb64)
    {
        GSDisplayReadOrigin origin{};
        origin.x = static_cast<uint32_t>((dispfb64 >> 32) & 0x7FFu);
        origin.y = static_cast<uint32_t>((dispfb64 >> 43) & 0x7FFu);
        return origin;
    }

    bool hasDisplaySetup(uint64_t display64, const GSFrameReg &frame)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);
        return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
    }

    struct GSTransferTraversal
    {
        bool reverseX = false;
        bool reverseY = false;
    };

    GSTransferTraversal decodeTransferTraversal(uint8_t dir)
    {
        GSTransferTraversal traversal{};
        switch (dir & 0x3u)
        {
        case 1u:
            traversal.reverseY = true;
            break;
        case 2u:
            traversal.reverseX = true;
            break;
        case 3u:
            traversal.reverseX = true;
            traversal.reverseY = true;
            break;
        default:
            break;
        }
        return traversal;
    }

    uint32_t transferCoord(uint32_t start, uint32_t extent, uint32_t index, bool reverse)
    {
        if (reverse && extent != 0u)
        {
            return start + (extent - 1u - index);
        }
        return start + index;
    }

    struct GSPmodeState
    {
        bool enableCrt1 = false;
        bool enableCrt2 = false;
        bool mmod = false;
        bool amod = false;
        bool slbg = false;
        uint8_t alp = 0u;
    };

    GSPmodeState decodePmode(uint64_t pmode64)
    {
        GSPmodeState pmode{};
        pmode.enableCrt1 = (pmode64 & 0x1ull) != 0ull;
        pmode.enableCrt2 = (pmode64 & 0x2ull) != 0ull;
        pmode.mmod = ((pmode64 >> 5) & 0x1ull) != 0ull;
        pmode.amod = ((pmode64 >> 6) & 0x1ull) != 0ull;
        pmode.slbg = ((pmode64 >> 7) & 0x1ull) != 0ull;
        pmode.alp = static_cast<uint8_t>((pmode64 >> 8) & 0xFFu);
        return pmode;
    }

    struct GSSmode2State
    {
        bool interlaced = false;
        bool frameMode = true;
    };

    GSSmode2State decodeSMode2(uint64_t smode264)
    {
        GSSmode2State smode2{};
        smode2.interlaced = (smode264 & 0x1ull) != 0ull;
        smode2.frameMode = ((smode264 >> 1) & 0x1ull) != 0ull;
        return smode2;
    }

    void applyFieldPresentation(std::vector<uint8_t> &pixels, uint32_t width, uint32_t height, bool oddField)
    {
        if (pixels.empty() || width == 0u || height < 2u)
        {
            return;
        }

        const std::vector<uint8_t> source = pixels;
        for (uint32_t y = 0; y < height; ++y)
        {
            uint32_t sourceY = ((y >> 1u) << 1u) + (oddField ? 1u : 0u);
            if (sourceY >= height)
            {
                sourceY = height - 1u;
            }

            const uint8_t *srcRow = source.data() + (sourceY * kHostFrameWidth * 4u);
            uint8_t *dstRow = pixels.data() + (y * kHostFrameWidth * 4u);
            std::memcpy(dstRow, srcRow, width * 4u);
        }
    }

    void normalizePresentationAlpha(std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        if (pixels.empty() || width == 0u || height == 0u)
        {
            return;
        }

        for (uint32_t y = 0; y < height; ++y)
        {
            uint8_t *row = pixels.data() + (y * kHostFrameWidth * 4u);
            for (uint32_t x = 0; x < width; ++x)
            {
                row[x * 4u + 3u] = 255u;
            }
        }
    }

    uint8_t blendPresentationChannel(uint8_t src, uint8_t dst, uint32_t factor)
    {
        const int delta = static_cast<int>(src) - static_cast<int>(dst);
        return GSInternal::clampU8(static_cast<int>(dst) + ((delta * static_cast<int>(factor)) / 255));
    }

    uint32_t countNonBlackPixels(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        uint32_t count = 0u;
        for (uint32_t y = 0; y < height; ++y)
        {
            const uint8_t *row = pixels.data() + (y * kHostFrameWidth * 4u);
            for (uint32_t x = 0; x < width; ++x)
            {
                const uint8_t r = row[x * 4u + 0u];
                const uint8_t g = row[x * 4u + 1u];
                const uint8_t b = row[x * 4u + 2u];
                if (r != 0u || g != 0u || b != 0u)
                {
                    ++count;
                }
            }
        }
        return count;
    }

    bool clearFramebufferRect(uint8_t *vram,
                              uint32_t vramSize,
                              const GSContext &ctx,
                              uint32_t rgba)
    {
        if (!vram || vramSize == 0u || ctx.frame.fbw == 0u)
        {
            return false;
        }

        const uint32_t stride = GSInternal::fbStride(ctx.frame.fbw, ctx.frame.psm);
        if (stride == 0u)
        {
            return false;
        }

        const int x0 = std::max<int>(0, ctx.scissor.x0);
        const int x1 = std::max<int>(x0, ctx.scissor.x1);
        const int y0 = std::max<int>(0, ctx.scissor.y0);
        const int y1 = std::max<int>(y0, ctx.scissor.y1);
        const uint32_t base = ctx.frame.fbp * 8192u;

        uint8_t r = static_cast<uint8_t>(rgba & 0xFFu);
        uint8_t g = static_cast<uint8_t>((rgba >> 8) & 0xFFu);
        uint8_t b = static_cast<uint8_t>((rgba >> 16) & 0xFFu);
        uint8_t a = static_cast<uint8_t>((rgba >> 24) & 0xFFu);
        if ((ctx.fba & 0x1ull) != 0ull && ctx.frame.psm != GS_PSM_CT24)
        {
            a = static_cast<uint8_t>(a | 0x80u);
        }

        if (ctx.frame.psm == GS_PSM_CT32 || ctx.frame.psm == GS_PSM_CT24)
        {
            const uint32_t srcPixel =
                static_cast<uint32_t>(r) |
                (static_cast<uint32_t>(g) << 8) |
                (static_cast<uint32_t>(b) << 16) |
                (static_cast<uint32_t>(a) << 24);
            const uint32_t widthBlocks = (ctx.frame.fbw != 0u) ? ctx.frame.fbw : 1u;

            for (int y = y0; y <= y1; ++y)
            {
                for (int x = x0; x <= x1; ++x)
                {
                    const uint32_t off =
                        GSPSMCT32::addrPSMCT32(GSInternal::framePageBaseToBlock(ctx.frame.fbp),
                                               widthBlocks,
                                               static_cast<uint32_t>(x),
                                               static_cast<uint32_t>(y));
                    if (off + 4u > vramSize)
                    {
                        return true;
                    }

                    uint32_t pixel = srcPixel;
                    if (ctx.frame.fbmsk != 0u)
                    {
                        uint32_t existing = 0u;
                        std::memcpy(&existing, vram + off, sizeof(existing));
                        pixel = (pixel & ~ctx.frame.fbmsk) | (existing & ctx.frame.fbmsk);
                    }
                    std::memcpy(vram + off, &pixel, sizeof(pixel));
                }
            }
            return true;
        }

        if (ctx.frame.psm == GS_PSM_CT16 || ctx.frame.psm == GS_PSM_CT16S)
        {
            const uint16_t srcPixel = encodeFramePixelPSMCT16(r, g, b, a);
            const uint16_t mask = static_cast<uint16_t>(ctx.frame.fbmsk & 0xFFFFu);
            const uint32_t widthBlocks = (ctx.frame.fbw != 0u) ? ctx.frame.fbw : 1u;
            const uint32_t basePtr = GSInternal::framePageBaseToBlock(ctx.frame.fbp);

            for (int y = y0; y <= y1; ++y)
            {
                for (int x = x0; x <= x1; ++x)
                {
                    const uint32_t off = addrPSMCT16Family(basePtr,
                                                           widthBlocks,
                                                           ctx.frame.psm,
                                                           static_cast<uint32_t>(x),
                                                           static_cast<uint32_t>(y));
                    if (off + 2u > vramSize)
                    {
                        return true;
                    }

                    uint16_t pixel = srcPixel;
                    if (mask != 0u)
                    {
                        uint16_t existing = 0u;
                        std::memcpy(&existing, vram + off, sizeof(existing));
                        pixel = static_cast<uint16_t>((pixel & ~mask) | (existing & mask));
                    }
                    std::memcpy(vram + off, &pixel, sizeof(pixel));
                }
            }
            return true;
        }

        return false;
    }

    std::atomic<uint32_t> s_debugGifPacketCount{0};
    std::atomic<uint32_t> s_debugGsRegisterCount{0};
    std::atomic<uint32_t> s_debugGsPackedVertexCount{0};
    std::atomic<uint32_t> s_debugGsVertexKickCount{0};
    std::atomic<uint32_t> s_debugCopyRegCount{0};
    std::atomic<uint32_t> s_debugTexaWriteCount{0};
    std::atomic<uint32_t> s_debugCvFontUploadCount{0};
    std::atomic<uint32_t> s_debugLocalCopyCount{0};

    bool supportsFormatAwareLocalCopy(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        case GS_PSM_CT24:
        case GS_PSM_Z24:
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
        case GS_PSM_T8:
        case GS_PSM_T4:
            return true;
        default:
            return false;
        }
    }

    uint32_t readTransferPixel(const uint8_t *vram,
                               uint32_t vramSize,
                               uint32_t basePtr,
                               uint8_t widthBlocks,
                               uint8_t psm,
                               uint32_t x,
                               uint32_t y)
    {
        const uint32_t width = (widthBlocks != 0u) ? static_cast<uint32_t>(widthBlocks) : 1u;
        const uint32_t base = basePtr * 256u;

        switch (psm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        {
            const uint32_t off = GSPSMCT32::addrPSMCT32(basePtr, width, x, y);
            if (off + 4u > vramSize)
                return 0u;
            uint32_t value = 0u;
            std::memcpy(&value, vram + off, sizeof(value));
            return value;
        }
        case GS_PSM_CT24:
        case GS_PSM_Z24:
        {
            const uint32_t off = GSPSMCT32::addrPSMCT32(basePtr, width, x, y);
            if (off + 3u > vramSize)
                return 0u;
            return static_cast<uint32_t>(vram[off + 0u]) |
                   (static_cast<uint32_t>(vram[off + 1u]) << 8) |
                   (static_cast<uint32_t>(vram[off + 2u]) << 16);
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
        {
            const uint32_t off = addrPSMCT16Family(basePtr, width, psm, x, y);
            if (off + 2u > vramSize)
                return 0u;
            uint16_t value = 0u;
            std::memcpy(&value, vram + off, sizeof(value));
            return value;
        }
        case GS_PSM_T8:
        {
            const uint32_t off = GSPSMT8::addrPSMT8(basePtr, width, x, y);
            return (off < vramSize) ? vram[off] : 0u;
        }
        case GS_PSM_T4:
        {
            const uint32_t nibbleAddr = GSPSMT4::addrPSMT4(basePtr, width, x, y);
            const uint32_t byteOff = nibbleAddr >> 1;
            if (byteOff >= vramSize)
                return 0u;
            const int shift = static_cast<int>((nibbleAddr & 1u) << 2);
            return static_cast<uint32_t>((vram[byteOff] >> shift) & 0x0Fu);
        }
        default:
            return 0u;
        }
    }

    void writeTransferPixel(uint8_t *vram,
                            uint32_t vramSize,
                            uint32_t basePtr,
                            uint8_t widthBlocks,
                            uint8_t psm,
                            uint32_t x,
                            uint32_t y,
                            uint32_t value)
    {
        const uint32_t width = (widthBlocks != 0u) ? static_cast<uint32_t>(widthBlocks) : 1u;
        const uint32_t base = basePtr * 256u;

        switch (psm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        {
            const uint32_t off = GSPSMCT32::addrPSMCT32(basePtr, width, x, y);
            if (off + 4u > vramSize)
                return;
            std::memcpy(vram + off, &value, sizeof(value));
            return;
        }
        case GS_PSM_CT24:
        case GS_PSM_Z24:
        {
            const uint32_t off = GSPSMCT32::addrPSMCT32(basePtr, width, x, y);
            if (off + 3u > vramSize)
                return;
            vram[off + 0u] = static_cast<uint8_t>(value & 0xFFu);
            vram[off + 1u] = static_cast<uint8_t>((value >> 8) & 0xFFu);
            vram[off + 2u] = static_cast<uint8_t>((value >> 16) & 0xFFu);
            return;
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
        {
            const uint32_t off = addrPSMCT16Family(basePtr, width, psm, x, y);
            if (off + 2u > vramSize)
                return;
            const uint16_t value16 = static_cast<uint16_t>(value & 0xFFFFu);
            std::memcpy(vram + off, &value16, sizeof(value16));
            return;
        }
        case GS_PSM_T8:
        {
            const uint32_t off = GSPSMT8::addrPSMT8(basePtr, width, x, y);
            if (off < vramSize)
                vram[off] = static_cast<uint8_t>(value & 0xFFu);
            return;
        }
        case GS_PSM_T4:
        {
            const uint32_t nibbleAddr = GSPSMT4::addrPSMT4(basePtr, width, x, y);
            const uint32_t byteOff = nibbleAddr >> 1;
            if (byteOff >= vramSize)
                return;
            const uint8_t nibble = static_cast<uint8_t>(value & 0x0Fu);
            uint8_t &dst = vram[byteOff];
            if ((nibbleAddr & 1u) != 0u)
                dst = static_cast<uint8_t>((dst & 0x0Fu) | (nibble << 4));
            else
                dst = static_cast<uint8_t>((dst & 0xF0u) | nibble);
            return;
        }
        default:
            return;
        }
    }
}

// Diagnostic heartbeat accessors (ps2_runtime.cpp).
// GIF IMAGE data still owed by the last IMAGE tag. The GIF is a stream: a tag's NLOOP
// quadwords may arrive in later packets (separate DMA REF tags, later VIF1 DIRECTs).
static uint32_t s_gifPendingImageBytes = 0u;
static std::atomic<uint32_t> g_gsPacketsAccepted{0};
static std::atomic<uint32_t> g_gsPrimitivesDrawn{0};
static std::atomic<uint32_t> g_gsImageCalls{0}, g_gsImageRejected{0}, g_gsImageBytes{0};
uint32_t ps2GsDebugImageCalls() { return g_gsImageCalls.load(); }
uint32_t ps2GsDebugImageRejected() { return g_gsImageRejected.load(); }
uint32_t ps2GsDebugImageBytes() { return g_gsImageBytes.load(); }
uint32_t ps2GsDebugGifPackets() { return g_gsPacketsAccepted.load(std::memory_order_relaxed); }
uint32_t ps2GsDebugVertexKicks() { return g_gsPrimitivesDrawn.load(std::memory_order_relaxed); }

using namespace GSInternal;

// Runtime lifetime hooks intentionally stay private to the implementation.
bool ps2GsWorkerStopRequested()
{
    return g_gsStopRequested.load(std::memory_order_acquire);
}

void ps2GsSetDispatchTestGate(bool closed)
{
    if (!gsDispatchTestGateEnabled()) return;
    { std::lock_guard<std::mutex> lock(g_dispatchTestGateMutex); g_dispatchTestGateClosed = closed; }
    g_dispatchTestGateCv.notify_all();
}
bool ps2GsDispatchTestGateWaiting() noexcept
{
    return g_dispatchTestGateWaiting.load(std::memory_order_acquire);
}

// Debt query: TLS/atomic reads only, no waits, locks, or guest CPU release.
bool ps2GsProducerPacePending() noexcept
{
    if (t_gsProducerPaceDebt.generation != g_gsSessionGeneration.load(std::memory_order_acquire))
        t_gsProducerPaceDebt = {};
    return t_gsProducerPaceDebt.target != 0u && ps2_sched::currentThread() >= 1;
}

bool ps2GsBackedgePaceEnabled() noexcept { return gsDispatchPaceMode() == 2u; }

// Callers have already released guest execution, and mode2 backedges also
// prove that no recursive IO scope is live. Each producer waits for its own
// frozen debt; later IRQ/frame marks cannot extend this wait.
static void gsWaitProducerPace(const char* operation)
{
    if (!ps2GsProducerPacePending()) return;
    const auto debt = t_gsProducerPaceDebt;
    t_gsProducerPaceDebt = {};
    const GsWaitTimer waitTimer;
    std::unique_lock<std::mutex> lock(g_gsAsync.m);
    g_gsAsync.drained.wait(lock, [debt] {
        return g_gsAsync.stopping || g_gsAsync.completed >= debt.target ||
               debt.generation != g_gsSessionGeneration.load(std::memory_order_acquire);
    });
    waitTimer.finish(operation, debt.target, "producer");
}
void ps2GsWaitProducerPace() { gsWaitProducerPace("dispatcher"); }
void ps2GsWaitProducerPaceAtBackedge() { gsWaitProducerPace("backedge"); }

void ps2GsRequestWorkerStop()
{
    g_gsStopRequested.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        g_gsAsync.stopping = true;
        if (!g_statePacketStopReported && gsStatePacketNoPaceEnabled() &&
            (g_statePacketCandidates || !g_statePacketStream.known || g_statePacketStream.pendingImageBytes))
        {
            g_statePacketStopReported = true;
            std::fprintf(stderr, "[GS-STATE-PACKET-SUMMARY] candidates=%llu exempt_commits=%llu image_blocked_at_submission=%llu unknown_blocked_at_submission=%llu stream_known=%u pending_image_bytes=%u reason=%s enqueued=%llu completed=%llu\n",
                static_cast<unsigned long long>(g_statePacketCandidates), static_cast<unsigned long long>(g_statePacketExemptions),
                static_cast<unsigned long long>(g_statePacketImageBlocked), static_cast<unsigned long long>(g_statePacketUnknownBlocked),
                unsigned(g_statePacketStream.known), g_statePacketStream.pendingImageBytes, g_statePacketStream.disabledReason,
                static_cast<unsigned long long>(g_gsAsync.enqueued), static_cast<unsigned long long>(g_gsAsync.completed));
        }
        g_gsAsync.queue.clear();
        // Includes the item currently executing; completion handles stopped
        // accounting explicitly, so cancellation cannot underflow this value.
        g_gsAsync.queuedBytes = 0;
    }
    g_gsAsync.work.notify_all();
    g_gsAsync.drained.notify_all();
    if (gsDispatchTestGateEnabled())
    {
        { std::lock_guard<std::mutex> lock(g_dispatchTestGateMutex); }
        g_dispatchTestGateCv.notify_all();
    }
    // Pair with the wait mutex so a host waiter cannot miss the stop wake.
    { std::lock_guard<std::mutex> lock(g_vblankWaitMutex); }
    g_vblankCv.notify_all();
}

void ps2GsJoinWorker()
{
    // Audio external-worker drain must release its selection before GS join.
    // Never stop a working owner and then discover a retained backing lease.
    auto profileControl=gs_backend_bridge::acquireGlobalGsControlV1();
    if(profileControl.status!=gs_backend_bridge::SoundRamProfileStatusV1::ok)std::terminate();
    ps2GsRequestWorkerStop();
    if (t_isGsWorker) return; // Joining is owned by the host shutdown coordinator.
    std::lock_guard<std::mutex> joinLock(g_gsJoinMutex);
    std::thread worker;
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        worker = std::move(g_gsAsync.worker);
    }
    if (worker.joinable()) worker.join(); // Neither queue nor GS state mutex held.
    // Publication is metadata-only in native mode, but clear it before closing
    // the backend owner so no stale epoch/source survives device teardown.
    { std::lock_guard<std::mutex> publishedLock(g_publishedDisplayMutex); g_publishedDisplay.reset(); }
    if(g_backendRoute.tryStopV1()!=gs_backend_bridge::SoundRamProfileStatusV1::ok)std::terminate();
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        g_gsInstance = nullptr;
        g_gsPrivRegs = nullptr;
        g_gsAsync.busy = false;
        g_gsAsync.started = false;
    }
    g_gpuPresentDiagnostic.store(false,std::memory_order_release);
}

namespace {
 bool gsBackendControl(std::function<void()>);
 bool gsBackendTransfer(uint8_t*, uint32_t, uint32_t&);
 bool gsBackendClear(uint32_t, uint32_t, bool, bool&);
 void gsBackendReset();
 void gsBackendCompletedEvent(GSRegisters*, uint8_t, uint64_t);
}

namespace reo_gpu_present {
bool requested()noexcept {static const bool value=[](){const char* p=std::getenv("REO_GS_GPU_PRESENT");return p&&p[0]=='1';}();return value;}
bool active()noexcept {return requested()&&gs_backend_bridge::active();}
void publishTarget(Target value){std::lock_guard<std::mutex> lock(g_gpuPresentTargetMutex);g_gpuPresentTarget=value;}
Target target(){std::lock_guard<std::mutex> lock(g_gpuPresentTargetMutex);return g_gpuPresentTarget;}
bool currentEpoch(uint64_t epoch)noexcept{return epoch==gsPrivCurrentEpoch()&&!g_gsStopRequested.load(std::memory_order_acquire);}
bool publishedReceipt(Receipt& out){std::lock_guard<std::mutex> lock(g_publishedDisplayMutex);if(!active()||!g_publishedDisplay||!g_publishedDisplay->resident||g_publishedDisplay->epoch!=gsPrivCurrentEpoch())return false;out=*g_publishedDisplay->resident;return out.valid();}
void requestDiagnosticCapture()noexcept{g_gpuPresentDiagnostic.store(true,std::memory_order_release);}
}

GS::GS()
{
    reset();
}

void ps2GsTriangleBatchBarrier(GS*);

void GS::init(uint8_t *vram, uint32_t vramSize, GSRegisters *privRegs)
{
    auto profileControl=gs_backend_bridge::acquireGlobalGsControlV1();
    if(profileControl.status!=gs_backend_bridge::SoundRamProfileStatusV1::ok)throw std::logic_error("GS init refused by retained sound selection/control");
    // A new session cannot reuse a detached worker still bound to old RAM.
    ps2GsJoinWorker();
    ps2GsSetDispatchTestGate(false);
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        g_gsAsync.queue.clear();
        g_gsAsync.queuedBytes=0;g_gsAsync.residentOwnedBytes=0;
        g_gsAsync.enqueued = g_gsAsync.completed = g_gsAsync.handed = 0;
        g_gsAsync.backendHeldBytes = 0; g_gsAsync.backendHeldItems = 0;
        g_gsAsync.vsyncMark = g_gsAsync.prevVsyncMark = g_gsAsync.prev2VsyncMark = 0;
        g_gsAsync.drawingSerial = g_gsAsync.lastCaptureDrawingSerial = g_gsAsync.lastDrawingMark = 0;
        g_gsAsync.vblankDisplay = {}; g_gsAsync.lastQueuedDisplay = {};
        g_statePacketStream = {}; g_statePacketExemptions = 0;
        g_statePacketCandidates = g_statePacketImageBlocked = g_statePacketUnknownBlocked = 0;
        g_statePacketStopReported = false;
        g_gsSessionGeneration.fetch_add(1u, std::memory_order_release);
        g_residentWaitSpaceCached.store(-1, std::memory_order_relaxed); // re-read env for this session
        g_gsAsync.stopping = false;
        g_gsStopRequested.store(false, std::memory_order_release);
    }
    s_gifPendingImageBytes = 0;
    g_vblankSeq.store(0, std::memory_order_release);
    m_vram = vram;
    m_vramSize = vramSize;
    m_privRegs = privRegs;
    g_gsPrivRegs = privRegs;
    g_gsInstance = this;
    reset();
    gs_backend_bridge::Init initial{vram, vramSize, {}};
    if (privRegs) {
        std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
        g_gsPrivResetEpoch.fetch_add(1u, std::memory_order_release);
        initial.registers = gsPrivSnapshot(*privRegs);
    }
    initial.completedEvent = [privRegs](uint8_t addr, uint64_t payload) {
        gsBackendCompletedEvent(privRegs, addr, payload);
    };
    const char* requested = std::getenv("REO_GS_BACKEND");
    const bool gpuRequested = requested && std::string(requested) == "parallel";
    const char* legacy = std::getenv("REO_GFX");
    const bool bridgeSelected = legacy && std::string(legacy) == "bridge";
    std::string reason;
    g_backendRoute.startRegisteredV1(gpuRequested && gsThreadEnabled() && !bridgeSelected ? gs_backend_bridge::Choice::Parallel : gs_backend_bridge::Choice::Software,
                         initial, gs_backend_bridge::registeredFactoryV1(), reason);
    if (gpuRequested && !gsThreadEnabled()) reason = "GPU routing requires REO_GS_THREAD=1";
    if (gpuRequested && bridgeSelected) reason = "GPU routing cannot coexist with REO_GFX=bridge";
    std::fprintf(stderr, "[GS-BACKEND] requested=%s selected=%s reason=%s\n",
                 gpuRequested ? "parallel" : "software", gs_backend_bridge::active() ? "parallel" : "software", reason.c_str());
}

void GS::reset()
{
    gsBackendReset();
    ps2GsTriangleBatchBarrier(this);
    gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    {
        std::lock_guard<std::mutex> publishedLock(g_publishedDisplayMutex);
        g_publishedDisplay.reset();
    }
    {
        std::lock_guard<std::mutex> queueLock(g_gsAsync.m);
        g_gsAsync.lastQueuedDisplay.valid = false;
    }
    std::memset(m_ctx, 0, sizeof(m_ctx));
    m_prim = {};
    m_curR = 0x80;
    m_curG = 0x80;
    m_curB = 0x80;
    m_curA = 0x80;
    m_curQ = 1.0f;
    m_curS = 0.0f;
    m_curT = 0.0f;
    m_curU = 0;
    m_curV = 0;
    m_curFog = 0;
    m_prmodecont = true;
    m_pabe = false;
    m_texa = {0u, false, 0u};
    m_texclut = {0u, 0u, 0u};
    m_bitbltbuf = {};
    m_trxpos = {};
    m_trxreg = {};
    m_trxdir = 3;
    m_hwregX = 0;
    m_hwregY = 0;
    m_vtxCount = 0;
    m_vtxIndex = 0;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0;
    m_preferredDisplaySourceFrame = {};
    m_preferredDisplayDestFbp = 0;
    m_hasPreferredDisplaySource = false;
    m_hostPresentationFrame.clear();
    m_hostPresentationWidth = 0u;
    m_hostPresentationHeight = 0u;
    m_hostPresentationDisplayFbp = 0u;
    m_hostPresentationSourceFbp = 0u;
    m_hostPresentationUsedPreferred = false;
    m_hasHostPresentationFrame = false;

    for (int i = 0; i < 2; ++i)
    {
        m_ctx[i].frame.fbw = 10;
        m_ctx[i].scissor = {0, 639, 0, 447};
        m_ctx[i].xyoffset = {0, 0};
    }
}

GSContext &GS::activeContext()
{
    return m_ctx[m_prim.ctxt ? 1 : 0];
}

void GS::snapshotVRAM()
{
    if (gs_backend_bridge::active()) {
        auto buffer = std::make_shared<std::vector<uint8_t>>(m_vramSize);
        if (!gsBackendControl([buffer] {
            g_backendRoute.exportVram(0, buffer->data(), buffer->size());
        })) return;
        std::lock_guard<std::mutex> lock(m_snapshotMutex);
        m_displaySnapshot = std::move(*buffer);
        return;
    }
    ps2GsTriangleBatchBarrier(this);
    std::lock_guard<std::recursive_mutex> stateLock(m_stateMutex);
    if (ps2GsWorkerStopRequested()) return;
    if (!m_vram || m_vramSize == 0)
        return;
    std::lock_guard<std::mutex> lock(m_snapshotMutex);
    m_displaySnapshot.resize(m_vramSize);
    std::memcpy(m_displaySnapshot.data(), m_vram, m_vramSize);
}

const uint8_t *GS::lockDisplaySnapshot(uint32_t &outSize)
{
    gsDrain();
    m_snapshotMutex.lock();
    if (m_displaySnapshot.empty())
    {
        outSize = 0;
        return nullptr;
    }

    outSize = static_cast<uint32_t>(m_displaySnapshot.size());
    return m_displaySnapshot.data();
}

bool GS::getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const
{
    gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_hasPreferredDisplaySource)
    {
        outSource = {};
        outDestFbp = 0u;
        return false;
    }

    outSource = m_preferredDisplaySourceFrame;
    outDestFbp = m_preferredDisplayDestFbp;
    return true;
}

void GS::unlockDisplaySnapshot()
{
    m_snapshotMutex.unlock();
}

uint32_t GS::getLastDisplayBaseBytes() const
{
    gsDrain();
    return m_lastDisplayBaseBytes;
}

void GS::refreshDisplaySnapshot()
{
    ps2GsTriangleBatchBarrier(this);
    gsDrain();
    snapshotVRAM();
}

bool GS::copyFrameToHostRgbaUnlocked(const GSFrameReg &frame,
                                     uint32_t width,
                                     uint32_t height,
                                     std::vector<uint8_t> &outPixels,
                                     bool preserveAlpha,
                                     bool useLocalMemoryLayout,
                                     bool frameBaseIsPages,
                                     uint32_t sourceOriginX,
                                     uint32_t sourceOriginY) const
{
    if (ps2GsWorkerStopRequested() || !m_vram || m_vramSize == 0u)
    {
        return false;
    }

    outPixels.assign(kHostFrameWidth * kHostFrameHeight * 4u, 0u);

    const uint32_t baseBytes = frameBaseIsPages ? (frame.fbp * 8192u) : (frame.fbp * 256u);
    const uint32_t basePtr = frameBaseIsPages ? GSInternal::framePageBaseToBlock(frame.fbp) : frame.fbp;
    const uint32_t fbwBlocks = frame.fbw ? frame.fbw : (kHostFrameWidth / 64u);
    const uint32_t bytesPerPixel = (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S) ? 2u : 4u;
    const uint32_t strideBytes = fbwBlocks * 64u * bytesPerPixel;

    if (frame.psm == GS_PSM_CT32 || frame.psm == GS_PSM_CT24)
    {
        const uint32_t srcPixelBytes = (frame.psm == GS_PSM_CT24) ? 3u : 4u;
        if (useLocalMemoryLayout)
        {
            for (uint32_t y = 0; y < height; ++y)
            {
                if (ps2GsWorkerStopRequested()) return false;
                uint8_t *dstRow = outPixels.data() + (y * kHostFrameWidth * 4u);
                for (uint32_t x = 0; x < width; ++x)
                {
                    const uint32_t srcX = sourceOriginX + x;
                    const uint32_t srcY = sourceOriginY + y;
                    const uint32_t srcOff = GSPSMCT32::addrPSMCT32(basePtr, fbwBlocks, srcX, srcY);
                    if (srcOff + srcPixelBytes > m_vramSize)
                    {
                        return false;
                    }

                    dstRow[x * 4u + 0u] = m_vram[srcOff + 0u];
                    dstRow[x * 4u + 1u] = m_vram[srcOff + 1u];
                    dstRow[x * 4u + 2u] = m_vram[srcOff + 2u];
                    dstRow[x * 4u + 3u] =
                        (preserveAlpha && frame.psm != GS_PSM_CT24) ? m_vram[srcOff + 3u] : 255u;
                }
            }
            return true;
        }

        for (uint32_t y = 0; y < height; ++y)
        {
            if (ps2GsWorkerStopRequested()) return false;
            const uint32_t dstOff = y * kHostFrameWidth * 4u;
            uint8_t *dstRow = outPixels.data() + dstOff;
            for (uint32_t x = 0; x < width; ++x)
            {
                const uint32_t srcX = sourceOriginX + x;
                const uint32_t srcY = sourceOriginY + y;
                const uint32_t srcOff = baseBytes + (srcY * strideBytes) + (srcX * srcPixelBytes);
                if (srcOff + srcPixelBytes > m_vramSize)
                {
                    return false;
                }

                dstRow[x * 4u + 0u] = m_vram[srcOff + 0u];
                dstRow[x * 4u + 1u] = m_vram[srcOff + 1u];
                dstRow[x * 4u + 2u] = m_vram[srcOff + 2u];
                dstRow[x * 4u + 3u] =
                    (preserveAlpha && frame.psm != GS_PSM_CT24) ? m_vram[srcOff + 3u] : 255u;
            }
        }
        return true;
    }

    if (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S)
    {
        if (useLocalMemoryLayout)
        {
            for (uint32_t y = 0; y < height; ++y)
            {
                if (ps2GsWorkerStopRequested()) return false;
                const uint32_t dstOff = y * kHostFrameWidth * 4u;
                uint8_t *dst = outPixels.data() + dstOff;
                for (uint32_t x = 0; x < width; ++x)
                {
                    const uint32_t srcX = sourceOriginX + x;
                    const uint32_t srcY = sourceOriginY + y;
                    const uint32_t srcOff = addrPSMCT16Family(basePtr, fbwBlocks, frame.psm, srcX, srcY);
                    if (srcOff + sizeof(uint16_t) > m_vramSize)
                    {
                        return false;
                    }

                    uint16_t pixel = 0u;
                    std::memcpy(&pixel, m_vram + srcOff, sizeof(pixel));
                    const uint32_t r = pixel & 31u;
                    const uint32_t g = (pixel >> 5) & 31u;
                    const uint32_t b = (pixel >> 10) & 31u;
                    dst[x * 4u + 0u] = static_cast<uint8_t>((r << 3) | (r >> 2));
                    dst[x * 4u + 1u] = static_cast<uint8_t>((g << 3) | (g >> 2));
                    dst[x * 4u + 2u] = static_cast<uint8_t>((b << 3) | (b >> 2));
                    dst[x * 4u + 3u] = preserveAlpha ? ((pixel & 0x8000u) ? 0x80u : 0x00u) : 255u;
                }
            }
            return true;
        }

        for (uint32_t y = 0; y < height; ++y)
        {
            if (ps2GsWorkerStopRequested()) return false;
            const uint32_t dstOff = y * kHostFrameWidth * 4u;
            uint8_t *dst = outPixels.data() + dstOff;
            for (uint32_t x = 0; x < width; ++x)
            {
                const uint32_t srcX = sourceOriginX + x;
                const uint32_t srcY = sourceOriginY + y;
                const uint32_t srcOff = baseBytes + (srcY * strideBytes) + (srcX * 2u);
                if (srcOff + sizeof(uint16_t) > m_vramSize)
                {
                    return false;
                }

                uint16_t pixel = 0u;
                std::memcpy(&pixel, m_vram + srcOff, sizeof(pixel));
                const uint32_t r = pixel & 31u;
                const uint32_t g = (pixel >> 5) & 31u;
                const uint32_t b = (pixel >> 10) & 31u;
                dst[x * 4u + 0u] = static_cast<uint8_t>((r << 3) | (r >> 2));
                dst[x * 4u + 1u] = static_cast<uint8_t>((g << 3) | (g >> 2));
                dst[x * 4u + 2u] = static_cast<uint8_t>((b << 3) | (b >> 2));
                dst[x * 4u + 3u] = preserveAlpha ? ((pixel & 0x8000u) ? 0x80u : 0x00u) : 255u;
            }
        }
        return true;
    }

    return false;
}

void GS::latchHostPresentationFrame()
{
    ps2GsTriangleBatchBarrier(this);
    if (ps2GsWorkerStopRequested()) return;
    // In async mode the ordered GS marker owns the capture. The window uses the
    // latest completed immutable image, without waiting for this frame's drawing.
    if (gsThreadEnabled() && !t_isGsWorker)
        return;
    // Worker captures the registers from its ordered marker. The synchronous diagnostic
    // path retains its previous register-latch behavior and falls back to live registers.
    uint64_t vbPmode = 0, vbSmode2 = 0, vbDispfb1 = 0, vbDispfb2 = 0, vbDisplay1 = 0, vbDisplay2 = 0, vbBgcolor = 0;
    bool vbValid = false;
    uint64_t vbMark = 0;
    if (t_displayCapture)
    {
        const auto &vb = *t_displayCapture;
        vbValid = vb.valid;
        vbPmode = vb.pmode; vbSmode2 = vb.smode2; vbDispfb1 = vb.dispfb1; vbDispfb2 = vb.dispfb2;
        vbDisplay1 = vb.display1; vbDisplay2 = vb.display2; vbBgcolor = vb.bgcolor; vbMark = vb.mark;
    }
    else
    {
        std::lock_guard<std::mutex> lock(g_gsAsync.m);
        const auto &vb = g_gsAsync.vblankDisplay;
        if (vb.valid)
        {
            vbValid = true;
            vbPmode = vb.pmode; vbSmode2 = vb.smode2; vbDispfb1 = vb.dispfb1; vbDispfb2 = vb.dispfb2;
            vbDisplay1 = vb.display1; vbDisplay2 = vb.display2; vbBgcolor = vb.bgcolor; vbMark = vb.mark;
        }
    }
    if (vbValid)
        gsDrainTo(vbMark);
    else
        gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    // Destruction runs after every capture return, while the worker's state lock
    // and exact display marker are still held. Nothing is sampled when disabled.
    PublicationProbeExit publicationEvidence{[&] {
        if (!publicationProbeEnabled() || !t_isGsWorker || !t_displayCapture || ps2GsWorkerStopRequested()) return;
        auto &probe = PublicationProbe::get();
        probe.inspect(m_vram, m_vramSize, m_hostPresentationFrame,
                      m_hostPresentationWidth, m_hostPresentationHeight,
                      m_hostPresentationDisplayFbp, m_hostPresentationSourceFbp,
                      m_hostPresentationUsedPreferred, m_hasHostPresentationFrame,
                      *t_displayCapture, [&] {
            std::ostringstream state;
            auto member = [&](const char *name, auto value) { state << ",\"" << name << "\":" << +value; };
            auto frame = [&](const GSFrameReg &f) {
                state << "{\"fbp\":" << f.fbp;
                member("fbw", f.fbw); member("psm", f.psm); member("fbmsk", f.fbmsk); state << '}';
            };
            state << "{\"schema\":1,\"worker_marker_atomic\":true,\"contexts\":[";
            for (unsigned i = 0; i < 2u; ++i)
            {
                if (i) state << ',';
                const auto &c = m_ctx[i];
                state << "{\"frame\":"; frame(c.frame);
                state << ",\"scissor\":{\"x0\":" << c.scissor.x0;
                member("x1", c.scissor.x1); member("y0", c.scissor.y0); member("y1", c.scissor.y1); state << '}';
                state << ",\"tex0\":{\"tbp0\":" << c.tex0.tbp0;
                member("tbw", c.tex0.tbw); member("psm", c.tex0.psm); member("tw", c.tex0.tw); member("th", c.tex0.th);
                member("tcc", c.tex0.tcc); member("tfx", c.tex0.tfx); member("cbp", c.tex0.cbp);
                member("cpsm", c.tex0.cpsm); member("csm", c.tex0.csm); member("csa", c.tex0.csa); member("cld", c.tex0.cld); state << '}';
                state << ",\"xyoffset\":{\"ofx\":" << c.xyoffset.ofx; member("ofy", c.xyoffset.ofy); state << '}';
                member("zbuf", c.zbuf); member("tex1", c.tex1); member("clamp", c.clamp);
                member("alpha", c.alpha); member("test", c.test); member("fba", c.fba); state << '}';
            }
            state << "],\"prim\":{\"type\":" << +m_prim.type;
            member("iip", m_prim.iip); member("tme", m_prim.tme); member("fge", m_prim.fge); member("abe", m_prim.abe);
            member("aa1", m_prim.aa1); member("fst", m_prim.fst); member("ctxt", m_prim.ctxt); member("fix", m_prim.fix); state << '}';
            member("prmodecont", m_prmodecont); member("pabe", m_pabe);
            state << ",\"texa\":{\"ta0\":" << +m_texa.ta0; member("aem", m_texa.aem); member("ta1", m_texa.ta1); state << '}';
            state << ",\"texclut\":{\"cbw\":" << +m_texclut.cbw; member("cou", m_texclut.cou); member("cov", m_texclut.cov); state << '}';
            state << ",\"current\":{\"r\":" << +m_curR;
            member("g", m_curG); member("b", m_curB); member("a", m_curA);
            member("q_f32_bits", publicationFloatBits(m_curQ)); member("s_f32_bits", publicationFloatBits(m_curS));
            member("t_f32_bits", publicationFloatBits(m_curT)); member("u", m_curU); member("v", m_curV); member("fog", m_curFog); state << '}';
            // Raw object representation preserves all six historical slots without
            // evaluating floats in inactive/uninitialized slots. Padding and inactive
            // slots are explicitly not claimed to be initialized renderer state.
            state << ",\"vertex_storage\":{\"count\":" << m_vtxCount;
            member("index", m_vtxIndex); member("slots", kMaxVerts); member("stride", sizeof(GSVertex));
            state << ",\"inactive_or_padding_initialized\":false,\"hex\":\""
                  << publicationHexBytes(m_vtxQueue, sizeof(m_vtxQueue)) << "\",\"offsets\":{\"x\":" << offsetof(GSVertex, x);
            member("y", offsetof(GSVertex, y)); member("z", offsetof(GSVertex, z)); member("r", offsetof(GSVertex, r));
            member("g", offsetof(GSVertex, g)); member("b", offsetof(GSVertex, b)); member("a", offsetof(GSVertex, a));
            member("q", offsetof(GSVertex, q)); member("s", offsetof(GSVertex, s)); member("t", offsetof(GSVertex, t));
            member("u", offsetof(GSVertex, u)); member("v", offsetof(GSVertex, v)); member("fog", offsetof(GSVertex, fog)); state << "}}";
            state << ",\"transfer\":{\"sbp\":" << m_bitbltbuf.sbp;
            member("sbw", m_bitbltbuf.sbw); member("spsm", m_bitbltbuf.spsm); member("dbp", m_bitbltbuf.dbp);
            member("dbw", m_bitbltbuf.dbw); member("dpsm", m_bitbltbuf.dpsm);
            member("ssax", m_trxpos.ssax); member("ssay", m_trxpos.ssay); member("dsax", m_trxpos.dsax); member("dsay", m_trxpos.dsay);
            member("traversal", m_trxpos.dir); member("rrw", m_trxreg.rrw); member("rrh", m_trxreg.rrh);
            member("trxdir", m_trxdir); member("hwreg_x", m_hwregX); member("hwreg_y", m_hwregY);
            member("gif_pending_image_bytes", s_gifPendingImageBytes);
            member("local_to_host_read_pos", m_localToHostReadPos); member("local_to_host_bytes", m_localToHostBuffer.size());
            const size_t savedReadback = std::min<size_t>(m_localToHostBuffer.size(), 4096u);
            member("local_to_host_saved_bytes", savedReadback); member("local_to_host_truncated", savedReadback != m_localToHostBuffer.size());
            state << ",\"local_to_host_prefix_hex\":\"" << publicationHexBytes(m_localToHostBuffer.data(), savedReadback) << "\"}";
            state << ",\"preferred_display\":{\"has_source\":" << m_hasPreferredDisplaySource;
            member("dest_fbp", m_preferredDisplayDestFbp); member("last_base_bytes", m_lastDisplayBaseBytes);
            state << ",\"source_frame\":"; frame(m_preferredDisplaySourceFrame); state << '}';
            const auto &d = *t_displayCapture;
            state << ",\"captured_display\":{\"valid\":" << d.valid;
            member("pmode", d.pmode); member("smode2", d.smode2); member("dispfb1", d.dispfb1); member("dispfb2", d.dispfb2);
            member("display1", d.display1); member("display2", d.display2); member("bgcolor", d.bgcolor);
            member("mark", d.mark); member("tick", d.tick); state << '}';
            state << ",\"host_publication\":{\"valid\":" << m_hasHostPresentationFrame;
            member("width", m_hostPresentationWidth); member("height", m_hostPresentationHeight);
            member("display_fbp", m_hostPresentationDisplayFbp); member("source_fbp", m_hostPresentationSourceFbp);
            member("preferred", m_hostPresentationUsedPreferred); state << '}';
            // Raw incoming writes retain PRMODE/COLCLAMP/FOGCOL and registers the
            // runtime currently ignores. An unseen register is unknown, not zero.
            state << ",\"raw_register_writes\":[";
            bool first = true;
            for (unsigned i = 0; i < probe.rawRegisters.size(); ++i) if (probe.rawRegisterSeen[i])
            {
                if (!first) state << ',';
                first = false; state << "{\"reg\":" << i << ",\"value\":" << probe.rawRegisters[i] << '}';
            }
            state << "],\"packed_register_writes\":["; first = true;
            for (unsigned i = 0; i < probe.packedRegisters.size(); ++i) if (probe.packedRegisterSeen[i])
            {
                if (!first) state << ',';
                first = false; state << "{\"reg\":" << i << ",\"lo\":" << probe.packedRegisters[i][0]
                                     << ",\"hi\":" << probe.packedRegisters[i][1] << '}';
            }
            state << "],\"limitations\":[\"unseen raw writes are unknown\",\"inactive vertex slots and padding may be uninitialized\","
                     "\"derived rasterizer caches and display snapshot omitted\",\"privileged live registers outside marker omitted\","
                     "\"out-of-queue framebuffer clears are not command-recorded\",\"readback buffer saved only up to 4096 bytes\","
                     "\"dump I/O perturbs timing; use as content evidence only\"]}";
            return state.str();
        });
    }};
    if (!vbValid && m_privRegs)
    {
        vbPmode = gsPrivLoad(m_privRegs->pmode); vbSmode2 = gsPrivLoad(m_privRegs->smode2); vbDispfb1 = gsPrivLoad(m_privRegs->dispfb1);
        vbDispfb2 = gsPrivLoad(m_privRegs->dispfb2); vbDisplay1 = gsPrivLoad(m_privRegs->display1); vbDisplay2 = gsPrivLoad(m_privRegs->display2);
        vbBgcolor = gsPrivLoad(m_privRegs->bgcolor);
    }

    if (!m_privRegs || !m_vram || m_vramSize == 0u)
    {
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationDisplayFbp = 0u;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
        return;
    }

    const GSPmodeState pmode = decodePmode(vbPmode);
    const GSSmode2State smode2 = decodeSMode2(vbSmode2);
    // Field-mode "bob" (show only the current field's lines, doubled) alternates the picture
    // by one line every vsync on a progressive host display. Games that render full-height
    // frames look correct (and stable) without it, so it is opt-in: REO_FIELD_BOB=1.
    static const bool s_fieldBob = std::getenv("REO_FIELD_BOB") != nullptr;
    const bool applyFieldMode = s_fieldBob && smode2.interlaced && !smode2.frameMode;
    const bool oddField = ((t_displayCapture ? t_displayCapture->tick : ps2_syscalls::GetCurrentVSyncTick()) & 1ull) != 0ull;
    const GSFrameReg displayFrame1 = decodeDisplayFrame(vbDispfb1);
    const GSFrameReg displayFrame2 = decodeDisplayFrame(vbDispfb2);
    const GSDisplayReadOrigin displayOrigin1 = decodeDisplayReadOrigin(vbDispfb1);
    const GSDisplayReadOrigin displayOrigin2 = decodeDisplayReadOrigin(vbDispfb2);

    uint32_t width1 = 0u;
    uint32_t height1 = 0u;
    uint32_t width2 = 0u;
    uint32_t height2 = 0u;
    decodeDisplaySize(vbDisplay1, width1, height1);
    decodeDisplaySize(vbDisplay2, width2, height2);

    const bool validCrt1 = pmode.enableCrt1 && hasDisplaySetup(vbDisplay1, displayFrame1);
    const bool validCrt2 = pmode.enableCrt2 && hasDisplaySetup(vbDisplay2, displayFrame2);

    auto copyDisplaySource = [&](const GSFrameReg &displayFrame,
                                 const GSDisplayReadOrigin &displayOrigin,
                                 uint32_t width,
                                 uint32_t height,
                                 bool allowPreferred,
                                 bool preserveAlpha,
                                 GSFrameReg &selectedFrame,
                                 std::vector<uint8_t> &scratch,
                                 bool &usedPreferred) -> bool
    {
        selectedFrame = displayFrame;
        scratch.clear();
        usedPreferred = false;

        if (allowPreferred &&
            m_hasPreferredDisplaySource &&
            m_preferredDisplayDestFbp == displayFrame.fbp &&
            (m_preferredDisplaySourceFrame.fbw != 0u || m_preferredDisplaySourceFrame.fbp != displayFrame.fbp))
        {
            if (copyFrameToHostRgbaUnlocked(m_preferredDisplaySourceFrame,
                                            width,
                                            height,
                                            scratch,
                                            preserveAlpha,
                                            true,
                                            false,
                                            0u,
                                            0u))
            {
                selectedFrame = m_preferredDisplaySourceFrame;
                usedPreferred = true;
            }
        }

        if (scratch.empty() &&
            !copyFrameToHostRgbaUnlocked(displayFrame,
                                         width,
                                         height,
                                         scratch,
                                         preserveAlpha,
                                         true,
                                         true,
                                         displayOrigin.x,
                                         displayOrigin.y))
        {
            return false;
        }

        // Upstream fallback: a black FBP-0 display is replaced by a drawing context's frame.
        // During fades that is the buffer being drawn, so a half-drawn frame flashed in at
        // transitions (D44). Opt-in only (REO_BLACK_FRAME_FALLBACK=1).
        static const bool s_blackFallback = std::getenv("REO_BLACK_FRAME_FALLBACK") != nullptr;
        if (s_blackFallback && !usedPreferred && displayFrame.fbp == 0u && countNonBlackPixels(scratch, width, height) == 0u)
        {
            for (int contextIndex = 0; contextIndex < 2; ++contextIndex)
            {
                const GSFrameReg &candidate = m_ctx[contextIndex].frame;
                if (candidate.fbp == selectedFrame.fbp &&
                    candidate.fbw == selectedFrame.fbw &&
                    candidate.psm == selectedFrame.psm)
                {
                    continue;
                }

                std::vector<uint8_t> candidatePixels;
                if (!copyFrameToHostRgbaUnlocked(candidate,
                                                 width,
                                                 height,
                                                 candidatePixels,
                                                 preserveAlpha,
                                                 true,
                                                 true,
                                                 0u,
                                                 0u))
                {
                    continue;
                }

                if (countNonBlackPixels(candidatePixels, width, height) == 0u)
                {
                    continue;
                }

                selectedFrame = candidate;
                scratch.swap(candidatePixels);
                break;
            }
        }

        return true;
    };

    if (!validCrt1 && !validCrt2)
    {
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationDisplayFbp = 0u;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
        return;
    }

    if (validCrt1 && validCrt2)
    {
        // Both enabled CRTs often read the same surface. With no background
        // blending, src RGB == dst RGB and the compositor's delta is exactly
        // zero at every pixel, regardless of PMODE's alpha factor. A single
        // conversion therefore produces the same opaque host pixels.
        static const bool noPresentFastPath = std::getenv("REO_GS_NO_PRESENT_FASTPATH") != nullptr;
        if (!noPresentFastPath && !pmode.slbg &&
            displayFrame1.fbp == displayFrame2.fbp && displayFrame1.fbw == displayFrame2.fbw &&
            displayFrame1.psm == displayFrame2.psm &&
            displayOrigin1.x == displayOrigin2.x && displayOrigin1.y == displayOrigin2.y &&
            width1 == width2 && height1 == height2)
        {
            GSFrameReg selectedFrame{};
            std::vector<uint8_t> pixels;
            bool usedPreferred = false;
            if (copyDisplaySource(displayFrame1, displayOrigin1, width1, height1,
                                  false, false, selectedFrame, pixels, usedPreferred))
            {
                if (applyFieldMode)
                    applyFieldPresentation(pixels, width1, height1, oddField);
                m_hostPresentationFrame.swap(pixels);
                m_hostPresentationWidth = width1;
                m_hostPresentationHeight = height1;
                m_hostPresentationDisplayFbp = displayFrame1.fbp;
                m_hostPresentationSourceFbp = selectedFrame.fbp;
                m_hostPresentationUsedPreferred = false;
                m_hasHostPresentationFrame = true;
                return;
            }
        }
        GSFrameReg selectedFrame1{};
        GSFrameReg selectedFrame2{};
        std::vector<uint8_t> rc1;
        std::vector<uint8_t> rc2;
        bool usedPreferred1 = false;
        bool usedPreferred2 = false;

        const bool copiedCrt1 = copyDisplaySource(displayFrame1, displayOrigin1, width1, height1, false, true, selectedFrame1, rc1, usedPreferred1);
        const bool copiedCrt2 = copyDisplaySource(displayFrame2, displayOrigin2, width2, height2, false, true, selectedFrame2, rc2, usedPreferred2);

        if (copiedCrt1 && copiedCrt2)
        {
            const uint32_t width = std::max(width1, width2);
            const uint32_t height = std::max(height1, height2);
            const uint8_t bgR = static_cast<uint8_t>(vbBgcolor & 0xFFu);
            const uint8_t bgG = static_cast<uint8_t>((vbBgcolor >> 8) & 0xFFu);
            const uint8_t bgB = static_cast<uint8_t>((vbBgcolor >> 16) & 0xFFu);
            const uint8_t bgA = pmode.alp;

            std::vector<uint8_t> merged(kHostFrameWidth * kHostFrameHeight * 4u, 0u);
            for (uint32_t y = 0; y < height; ++y)
            {
                uint8_t *dstRow = merged.data() + (y * kHostFrameWidth * 4u);
                for (uint32_t x = 0; x < width; ++x)
                {
                    dstRow[x * 4u + 0u] = bgR;
                    dstRow[x * 4u + 1u] = bgG;
                    dstRow[x * 4u + 2u] = bgB;
                    dstRow[x * 4u + 3u] = bgA;
                }
            }

            if (!pmode.slbg)
            {
                for (uint32_t y = 0; y < height2; ++y)
                {
                    const uint8_t *srcRow = rc2.data() + (y * kHostFrameWidth * 4u);
                    uint8_t *dstRow = merged.data() + (y * kHostFrameWidth * 4u);
                    for (uint32_t x = 0; x < width2; ++x)
                    {
                        dstRow[x * 4u + 0u] = srcRow[x * 4u + 0u];
                        dstRow[x * 4u + 1u] = srcRow[x * 4u + 1u];
                        dstRow[x * 4u + 2u] = srcRow[x * 4u + 2u];
                        dstRow[x * 4u + 3u] = srcRow[x * 4u + 3u];
                    }
                }
            }

            for (uint32_t y = 0; y < height1; ++y)
            {
                const uint8_t *srcRow = rc1.data() + (y * kHostFrameWidth * 4u);
                uint8_t *dstRow = merged.data() + (y * kHostFrameWidth * 4u);
                for (uint32_t x = 0; x < width1; ++x)
                {
                    const uint8_t srcR = srcRow[x * 4u + 0u];
                    const uint8_t srcG = srcRow[x * 4u + 1u];
                    const uint8_t srcB = srcRow[x * 4u + 2u];
                    const uint8_t srcA = srcRow[x * 4u + 3u];
                    const uint8_t dstR = dstRow[x * 4u + 0u];
                    const uint8_t dstG = dstRow[x * 4u + 1u];
                    const uint8_t dstB = dstRow[x * 4u + 2u];
                    const uint8_t dstA = dstRow[x * 4u + 3u];
                    const uint32_t factor = pmode.mmod
                                                ? static_cast<uint32_t>(pmode.alp)
                                                : std::min<uint32_t>(255u, static_cast<uint32_t>(srcA) * 2u);

                    dstRow[x * 4u + 0u] = blendPresentationChannel(srcR, dstR, factor);
                    dstRow[x * 4u + 1u] = blendPresentationChannel(srcG, dstG, factor);
                    dstRow[x * 4u + 2u] = blendPresentationChannel(srcB, dstB, factor);
                    dstRow[x * 4u + 3u] = pmode.amod ? dstA : srcA;
                }
            }

            for (uint32_t y = 0; y < height; ++y)
            {
                uint8_t *row = merged.data() + (y * kHostFrameWidth * 4u);
                for (uint32_t x = 0; x < width; ++x)
                {
                    row[x * 4u + 3u] = 255u;
                }
            }

            if (applyFieldMode)
            {
                applyFieldPresentation(merged, width, height, oddField);
            }

            m_hostPresentationFrame.swap(merged);
            m_hostPresentationWidth = width;
            m_hostPresentationHeight = height;
            m_hostPresentationDisplayFbp = displayFrame1.fbp;
            m_hostPresentationSourceFbp = selectedFrame1.fbp;
            m_hostPresentationUsedPreferred = false;
            m_hasHostPresentationFrame = true;
            return;
        }
    }

    const GSFrameReg &displayFrame = validCrt1 ? displayFrame1 : displayFrame2;
    const uint32_t width = validCrt1 ? width1 : width2;
    const uint32_t height = validCrt1 ? height1 : height2;

    GSFrameReg selectedFrame = displayFrame;
    std::vector<uint8_t> scratch;
    bool usedPreferred = false;
    const GSDisplayReadOrigin &displayOrigin = validCrt1 ? displayOrigin1 : displayOrigin2;
    if (!copyDisplaySource(displayFrame, displayOrigin, width, height, true, false, selectedFrame, scratch, usedPreferred))
    {
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationDisplayFbp = displayFrame.fbp;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
        return;
    }

    if (applyFieldMode)
    {
        applyFieldPresentation(scratch, width, height, oddField);
    }

    normalizePresentationAlpha(scratch, width, height);

    m_hostPresentationFrame.swap(scratch);
    m_hostPresentationWidth = width;
    m_hostPresentationHeight = height;
    m_hostPresentationDisplayFbp = displayFrame.fbp;
    m_hostPresentationSourceFbp = selectedFrame.fbp;
    m_hostPresentationUsedPreferred = usedPreferred;
    m_hasHostPresentationFrame = true;
}

bool GS::copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp,
                                          uint32_t *outSourceFbp,
                                          bool *outUsedPreferred) const
{
    if (gsThreadEnabled() && !t_isGsWorker)
    {
        std::shared_ptr<const PublishedDisplayFrame> frame;
        {
            std::lock_guard<std::mutex> publishedLock(g_publishedDisplayMutex);
            frame = (g_publishedDisplay && !g_publishedDisplay->resident) ? g_publishedDisplay : nullptr;
        }
        if (gs_backend_bridge::active() && frame && frame->epoch != gsPrivCurrentEpoch()) frame.reset();
        outPixels = frame ? frame->pixels : std::vector<uint8_t>{};
        t_copiedFrameTick = frame ? frame->tick : 0;
        outWidth = frame ? frame->width : 0;
        outHeight = frame ? frame->height : 0;
        if (outDisplayFbp) *outDisplayFbp = frame ? frame->displayFbp : 0;
        if (outSourceFbp) *outSourceFbp = frame ? frame->sourceFbp : 0;
        if (outUsedPreferred) *outUsedPreferred = frame ? frame->preferred : false;
        return frame && !frame->pixels.empty();
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_hasHostPresentationFrame || m_hostPresentationFrame.empty())
    {
        outPixels.clear();
        outWidth = 0u;
        outHeight = 0u;
        if (outDisplayFbp)
            *outDisplayFbp = 0u;
        if (outSourceFbp)
            *outSourceFbp = 0u;
        if (outUsedPreferred)
            *outUsedPreferred = false;
        return false;
    }

    outWidth = m_hostPresentationWidth;
    outHeight = m_hostPresentationHeight;
    if (outDisplayFbp)
        *outDisplayFbp = m_hostPresentationDisplayFbp;
    if (outSourceFbp)
        *outSourceFbp = m_hostPresentationSourceFbp;
    if (outUsedPreferred)
        *outUsedPreferred = m_hostPresentationUsedPreferred;

    const size_t packedRowBytes = static_cast<size_t>(outWidth) * 4u;
    outPixels.assign(packedRowBytes * static_cast<size_t>(outHeight), 0u);
    if (outWidth != 0u && outHeight != 0u)
    {
        const size_t sourceRowBytes = static_cast<size_t>(kHostFrameWidth) * 4u;
        for (uint32_t y = 0; y < outHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * sourceRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * packedRowBytes;
            if (srcOffset + packedRowBytes > m_hostPresentationFrame.size() ||
                dstOffset + packedRowBytes > outPixels.size())
            {
                outPixels.clear();
                outWidth = 0u;
                outHeight = 0u;
                if (outDisplayFbp)
                    *outDisplayFbp = 0u;
                if (outSourceFbp)
                    *outSourceFbp = 0u;
                if (outUsedPreferred)
                    *outUsedPreferred = false;
                return false;
            }

            std::memcpy(outPixels.data() + dstOffset,
                        m_hostPresentationFrame.data() + srcOffset,
                        packedRowBytes);
        }
    }
    return true;
}

// Interrupt worker hooks (declared extern in Kernel/Syscalls/Interrupt.cpp).
void ps2GsMarkVsync() { gsMarkVsyncImpl(); }
void ps2GsSnapshotDisplay() { gsSnapshotDisplayImpl(); }
// Present loop (ps2_runtime.cpp): number of vblank display snapshots taken.
uint64_t ps2GsVblankSeq() { return g_vblankSeq.load(std::memory_order_acquire); }
// First graphics-backend failure, for the host coordinator's visible runtime
// failure (ps2_runtime.cpp). Exactly the first worker exception is kept.
void ps2GsLatchBackendFailure(const char* what)
{
    if (g_gsBackendFailureClaim.test_and_set(std::memory_order_acq_rel)) return;
    std::snprintf(g_gsBackendFailureText, sizeof(g_gsBackendFailureText), "%s",
                  what ? what : "unknown GPU backend exception");
    g_gsBackendFailurePublished.store(true, std::memory_order_release);
}
bool ps2GsBackendFailureActive() { return g_gsBackendFailurePublished.load(std::memory_order_acquire); }
const char* ps2GsBackendFailureMessage() { return g_gsBackendFailureText; }
// Present diagnostics: provenance of the immutable frame copied by this thread.
uint64_t ps2GsCopiedFrameTick() { return t_copiedFrameTick; }
// Blocks until a snapshot newer than `seenSeq` exists or `timeoutMs` passes (D44); waking on
// a condition variable avoids the coarse Windows sleep granularity that made presents jitter.
// REO_DISPLAY_RATE: one extra present of the last displayed image between guest vblanks.
uint64_t ps2GsDisplayRepeats() { return g_displayRepeats.load(std::memory_order_relaxed); }

bool ps2GsPresentRepeat()
{
    bool presented = false;
    if (ps2GsWorkerStopRequested()) return false;
    try { if (!g_backendRoute.presentRepeat(presented)) return false; }
    catch (...) { return false; }  // a failed backend is reported by its regular path
    return presented;
}

uint64_t ps2GsWaitVblank(uint64_t seenSeq, int timeoutMs)
{
    std::unique_lock<std::mutex> lock(g_vblankWaitMutex);
    g_vblankCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                        [seenSeq] { return ps2GsWorkerStopRequested() || g_vblankSeq.load(std::memory_order_acquire) != seenSeq; });
    return g_vblankSeq.load(std::memory_order_acquire);
}

void ps2GsTriangleBatchBegin(GS*);
void ps2GsTriangleBatchEnd(GS*);
void ps2GsTriangleBatchBarrier(GS*);
namespace {
struct GsTrianglePacketScope {
    GS* gs;
    explicit GsTrianglePacketScope(GS* value):gs(value){ps2GsTriangleBatchBegin(gs);}
    ~GsTrianglePacketScope(){ps2GsTriangleBatchEnd(gs);}
};
bool batchVertexRegister(uint8_t reg) {
    return reg==GS_REG_RGBAQ||reg==GS_REG_ST||reg==GS_REG_UV||reg==GS_REG_XYZF2||
           reg==GS_REG_XYZ2||reg==GS_REG_FOG||reg==GS_REG_XYZF3||reg==GS_REG_XYZ3;
}
}
void GS::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (ps2GsWorkerStopRequested()) return;
    if (data && sizeBytes >= 16 && gsThreadEnabled() && !t_isGsWorker)
    {
        GsQueueItem item;
        item.isPacket = true;
        item.path = gs_backend_bridge::currentPath();
        const bool stageProfile=item.path==1u && ps2VifKickVuProfileActive();
        using StageClock=std::chrono::steady_clock;
        const auto copyBegin=stageProfile?StageClock::now():StageClock::time_point{};
        item.data.assign(data, data + sizeBytes);
        if(stageProfile) ps2VifKickStageRecord(2,uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(StageClock::now()-copyBegin).count()),sizeBytes,0);
        if (gsEnqueue(this, std::move(item)))
            return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!data || sizeBytes < 16 || !m_vram)
        return;
    const GsTrianglePacketScope trianglePacket(this);
    g_gsPacketsAccepted.fetch_add(1, std::memory_order_relaxed);

    if (s_gifPendingImageBytes != 0u)
    {
        const uint32_t take = std::min(s_gifPendingImageBytes, sizeBytes);
        processImageData(data, take);
        s_gifPendingImageBytes -= take;
        if (take >= sizeBytes)
            return;
        data += take;
        sizeBytes -= take;
        if (sizeBytes < 16)
            return;
    }

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t packetIndex = s_debugGifPacketCount.fetch_add(1, std::memory_order_relaxed);
        if (packetIndex < 48u)
        {
            const uint64_t tagLo = loadLE64(data);
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;
            RUNTIME_LOG("[gs:gif] idx=" << packetIndex
                                        << " size=" << sizeBytes
                                        << " nloop=" << nloop
                                        << " flg=" << static_cast<uint32_t>(flg)
                                        << " nreg=" << nreg
                                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                                        << std::endl);
        }
    });

    if (sizeBytes >= 16)
    {
        const uint64_t tagLo = loadLE64(data);
        const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        if (flg == GIF_FMT_PACKED)
        {
            m_hwregX = 0;
            m_hwregY = 0;
        }
    }

    uint32_t offset = 0;
    while (offset + 16 <= sizeBytes)
    {
        if (ps2GsWorkerStopRequested()) return;
        uint64_t tagLo = loadLE64(data + offset);
        uint64_t tagHi = loadLE64(data + offset + 8);
        offset += 16;

        m_curQ = 1.0f;

        uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
        uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
        if (nreg == 0)
            nreg = 16;

        bool pre = ((tagLo >> 46) & 1) != 0;
        if (pre)
        {
            writeRegister(GS_REG_PRIM, (tagLo >> 47) & 0x7FF);
        }

        uint8_t regs[16];
        for (uint32_t i = 0; i < nreg; ++i)
            regs[i] = static_cast<uint8_t>((tagHi >> (i * 4)) & 0xF);

        if (flg == GIF_FMT_PACKED)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                if (ps2GsWorkerStopRequested()) return;
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 16 > sizeBytes)
                        return;
                    uint64_t lo = loadLE64(data + offset);
                    uint64_t hi = loadLE64(data + offset + 8);
                    offset += 16;
                    writeRegisterPacked(regs[r], lo, hi);
                }
            }
        }
        else if (flg == GIF_FMT_REGLIST)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                if (ps2GsWorkerStopRequested()) return;
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (offset + 8 > sizeBytes)
                        return;
                    writeRegister(regs[r], loadLE64(data + offset));
                    offset += 8;
                }
            }
            if ((nloop * nreg) & 1)
                offset += 8;
        }
        else if (flg == GIF_FMT_IMAGE)
        {
            uint32_t imageBytes = nloop * 16;
            if (offset + imageBytes > sizeBytes)
            {
                s_gifPendingImageBytes = offset + imageBytes - sizeBytes; // rest arrives later
                imageBytes = sizeBytes - offset;
            }
            if (imageBytes != 0u)
                processImageData(data + offset, imageBytes);
            offset += imageBytes;
        }
    }
}

void GS::writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi)
{
    if (ps2GsWorkerStopRequested()) return;
    if (publicationProbeEnabled() && t_isGsWorker && regDesc < 16u)
    {
        auto &probe = PublicationProbe::get();
        probe.packedRegisters[regDesc] = {lo, hi}; probe.packedRegisterSeen[regDesc] = true;
    }
    if(regDesc!=1&&regDesc!=2&&regDesc!=3&&regDesc!=4&&regDesc!=5&&regDesc!=0xA&&regDesc!=0xC&&regDesc!=0xD)
        ps2GsTriangleBatchBarrier(this);
    switch (regDesc)
    {
    case 0x00:
        writeRegister(GS_REG_PRIM, lo & 0x7FF);
        break;
    case 0x01:
        m_curR = static_cast<uint8_t>(lo & 0xFF);
        m_curG = static_cast<uint8_t>((lo >> 32) & 0xFF);
        m_curB = static_cast<uint8_t>(hi & 0xFF);
        m_curA = static_cast<uint8_t>((hi >> 32) & 0xFF);
        break;
    case 0x02:
    {
        uint32_t sBits = static_cast<uint32_t>(lo & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((lo >> 32) & 0xFFFFFFFF);
        uint32_t qBits = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case 0x03:
        m_curU = static_cast<uint16_t>(lo & 0xFFFFu);
        m_curV = static_cast<uint16_t>((lo >> 32) & 0xFFFFu);
        break;
    case 0x04:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>((hi >> 4) & 0xFFFFFF);
        uint8_t f = static_cast<uint8_t>((hi >> 36) & 0xFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf] idx=" << debugIndex
                                                    << " x=" << x
                                                    << " y=" << y
                                                    << " z=0x" << std::hex << z
                                                    << std::dec
                                                    << " fog=" << static_cast<uint32_t>(f)
                                                    << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = z;
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = f;
        vertexKick(!adk);
        break;
    }
    case 0x05:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz] idx=" << debugIndex
                                                   << " x=" << x
                                                   << " y=" << y
                                                   << " z=0x" << std::hex << z
                                                   << std::dec
                                                   << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                   << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                   << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = z;
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(!adk);
        break;
    }
    case 0x0A:
        m_curFog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        break;
    case 0x0C:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf3] idx=" << debugIndex
                                                     << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                     << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                     << " kick=0"
                                                     << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                     << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<uint32_t>((hi >> 4) & 0xFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        vertexKick(false);
        break;
    }
    case 0x0D:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz3] idx=" << debugIndex
                                                    << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                    << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                    << " kick=0"
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<uint32_t>(hi);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(false);
        break;
    }
    case 0x0E:
    {
        uint8_t addr = static_cast<uint8_t>(hi & 0xFF);
        writeRegister(addr, lo);
        break;
    }
    case 0x0F:
        break;
    default:
        writeRegister(regDesc, lo);
        break;
    }
}

void GS::writeRegister(uint8_t regAddr, uint64_t value)
{
    if (ps2GsWorkerStopRequested()) return;
    if (gsThreadEnabled() && !t_isGsWorker)
    {
        GsQueueItem item;
        item.isPacket = false;
        item.reg = regAddr;
        item.value = value;
        if (gsEnqueue(this, std::move(item)))
            return;
    }
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if(!batchVertexRegister(regAddr))ps2GsTriangleBatchBarrier(this);
    if (publicationProbeEnabled() && t_isGsWorker)
    {
        auto &probe = PublicationProbe::get();
        probe.rawRegisters[regAddr] = value; probe.rawRegisterSeen[regAddr] = true;
    }
    const bool interestingReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_RGBAQ ||
        regAddr == GS_REG_ST ||
        regAddr == GS_REG_UV ||
        regAddr == GS_REG_XYZ2 ||
        regAddr == GS_REG_XYZ3 ||
        regAddr == GS_REG_XYZF2 ||
        regAddr == GS_REG_XYZF3 ||
        regAddr == GS_REG_TEX0_1 ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX2_1 ||
        regAddr == GS_REG_TEX2_2 ||
        regAddr == GS_REG_TEXCLUT ||
        regAddr == GS_REG_TEXA ||
        regAddr == GS_REG_XYOFFSET_1 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_1 ||
        regAddr == GS_REG_SCISSOR_2 ||
        regAddr == GS_REG_FRAME_1 ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_ALPHA_1 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_1 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_BITBLTBUF ||
        regAddr == GS_REG_TRXPOS ||
        regAddr == GS_REG_TRXREG ||
        regAddr == GS_REG_TRXDIR;

    PS2_IF_AGRESSIVE_LOGS({
        if (interestingReg)
        {
            const uint32_t debugIndex = s_debugGsRegisterCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 128u)
            {
                RUNTIME_LOG("[gs:reg] idx=" << debugIndex
                                            << " reg=0x" << std::hex << static_cast<uint32_t>(regAddr)
                                            << " value=0x" << value
                                            << std::dec
                                            << std::endl);
            }
        }
    });

    const bool isCopyRelevantReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX1_2 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_PABE ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_2;
    PS2_IF_AGRESSIVE_LOGS({
        if (isCopyRelevantReg &&
            s_debugCopyRegCount.fetch_add(1u, std::memory_order_relaxed) < 64u)
        {
            RUNTIME_LOG("[gs:copy-reg] reg=0x"
                        << std::hex << static_cast<uint32_t>(regAddr)
                        << " value=0x" << value
                        << std::dec
                        << " primCtxt=" << static_cast<uint32_t>(m_prim.ctxt)
                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                        << std::endl);
        }
    });

    switch (regAddr)
    {
    case GS_REG_PRIM:
    {
        m_prim.type = static_cast<GSPrimType>(value & 0x7);
        m_prim.iip = ((value >> 3) & 1) != 0;
        m_prim.tme = ((value >> 4) & 1) != 0;
        m_prim.fge = ((value >> 5) & 1) != 0;
        m_prim.abe = ((value >> 6) & 1) != 0;
        m_prim.aa1 = ((value >> 7) & 1) != 0;
        m_prim.fst = ((value >> 8) & 1) != 0;
        m_prim.ctxt = ((value >> 9) & 1) != 0;
        m_prim.fix = ((value >> 10) & 1) != 0;
        m_vtxCount = 0;
        m_vtxIndex = 0;
        break;
    }
    case GS_REG_RGBAQ:
    {
        m_curR = static_cast<uint8_t>(value & 0xFF);
        m_curG = static_cast<uint8_t>((value >> 8) & 0xFF);
        m_curB = static_cast<uint8_t>((value >> 16) & 0xFF);
        m_curA = static_cast<uint8_t>((value >> 24) & 0xFF);
        uint32_t qBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case GS_REG_ST:
    {
        uint32_t sBits = static_cast<uint32_t>(value & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        break;
    }
    case GS_REG_UV:
    {
        m_curU = static_cast<uint16_t>(value & 0xFFFFu);
        m_curV = static_cast<uint16_t>((value >> 16) & 0xFFFFu);
        break;
    }
    case GS_REG_XYZF2:
    case GS_REG_XYZF3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<uint32_t>((value >> 32) & 0xFFFFFF);
        vtx.fog = static_cast<uint8_t>((value >> 56) & 0xFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vertexKick(regAddr == GS_REG_XYZF2);
        break;
    }
    case GS_REG_XYZ2:
    case GS_REG_XYZ3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<uint32_t>(value >> 32);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(regAddr == GS_REG_XYZ2);
        break;
    }
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    {
        int ci = (regAddr == GS_REG_TEX0_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.tbp0 = static_cast<uint32_t>(value & 0x3FFF);
        t.tbw = static_cast<uint8_t>((value >> 14) & 0x3F);
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.tw = static_cast<uint8_t>((value >> 26) & 0xF);
        t.th = static_cast<uint8_t>((value >> 30) & 0xF);
        t.tcc = static_cast<uint8_t>((value >> 34) & 0x1);
        t.tfx = static_cast<uint8_t>((value >> 35) & 0x3);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        break;
    }
    case GS_REG_CLAMP_1:
    case GS_REG_CLAMP_2:
    {
        int ci = (regAddr == GS_REG_CLAMP_2) ? 1 : 0;
        m_ctx[ci].clamp = value;
        break;
    }
    case GS_REG_FOG:
        m_curFog = static_cast<uint8_t>((value >> 56) & 0xFF);
        break;
    case GS_REG_TEX1_1:
    case GS_REG_TEX1_2:
    {
        int ci = (regAddr == GS_REG_TEX1_2) ? 1 : 0;
        m_ctx[ci].tex1 = value;
        break;
    }
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    {
        int ci = (regAddr == GS_REG_TEX2_2) ? 1 : 0;
        auto &t = m_ctx[ci].tex0;
        t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
        t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
        t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
        t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
        t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
        t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        break;
    }
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    {
        int ci = (regAddr == GS_REG_XYOFFSET_2) ? 1 : 0;
        m_ctx[ci].xyoffset.ofx = static_cast<uint16_t>(value & 0xFFFF);
        m_ctx[ci].xyoffset.ofy = static_cast<uint16_t>((value >> 32) & 0xFFFF);
        break;
    }
    case GS_REG_PRMODECONT:
        m_prmodecont = (value & 1) != 0;
        break;
    case GS_REG_PRMODE:
        if (!m_prmodecont)
        {
            m_prim.iip = ((value >> 3) & 1) != 0;
            m_prim.tme = ((value >> 4) & 1) != 0;
            m_prim.fge = ((value >> 5) & 1) != 0;
            m_prim.abe = ((value >> 6) & 1) != 0;
            m_prim.aa1 = ((value >> 7) & 1) != 0;
            m_prim.fst = ((value >> 8) & 1) != 0;
            m_prim.ctxt = ((value >> 9) & 1) != 0;
            m_prim.fix = ((value >> 10) & 1) != 0;
        }
        break;
    case GS_REG_TEXCLUT:
        m_texclut.cbw = static_cast<uint8_t>(value & 0x3Fu);
        m_texclut.cou = static_cast<uint8_t>((value >> 6) & 0x3Fu);
        m_texclut.cov = static_cast<uint16_t>((value >> 12) & 0x3FFu);
        break;
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    {
        int ci = (regAddr == GS_REG_SCISSOR_2) ? 1 : 0;
        m_ctx[ci].scissor.x0 = static_cast<uint16_t>(value & 0x7FF);
        m_ctx[ci].scissor.x1 = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_ctx[ci].scissor.y0 = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_ctx[ci].scissor.y1 = static_cast<uint16_t>((value >> 48) & 0x7FF);
        break;
    }
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    {
        int ci = (regAddr == GS_REG_ALPHA_2) ? 1 : 0;
        m_ctx[ci].alpha = value;
        break;
    }
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    {
        int ci = (regAddr == GS_REG_TEST_2) ? 1 : 0;
        m_ctx[ci].test = value;
        break;
    }
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    {
        int ci = (regAddr == GS_REG_FRAME_2) ? 1 : 0;
        m_ctx[ci].frame.fbp = static_cast<uint32_t>(value & 0x1FF);
        m_ctx[ci].frame.fbw = static_cast<uint32_t>((value >> 16) & 0x3F);
        m_ctx[ci].frame.psm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_ctx[ci].frame.fbmsk = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        break;
    }
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    {
        int ci = (regAddr == GS_REG_ZBUF_2) ? 1 : 0;
        m_ctx[ci].zbuf = value;
        break;
    }
    case GS_REG_FBA_1:
    case GS_REG_FBA_2:
    {
        int ci = (regAddr == GS_REG_FBA_2) ? 1 : 0;
        m_ctx[ci].fba = value;
        break;
    }
    case GS_REG_BITBLTBUF:
    {
        m_bitbltbuf.sbp = static_cast<uint32_t>(value & 0x3FFF);
        m_bitbltbuf.sbw = static_cast<uint8_t>((value >> 16) & 0x3F);
        m_bitbltbuf.spsm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_bitbltbuf.dbp = static_cast<uint32_t>((value >> 32) & 0x3FFF);
        m_bitbltbuf.dbw = static_cast<uint8_t>((value >> 48) & 0x3F);
        m_bitbltbuf.dpsm = static_cast<uint8_t>((value >> 56) & 0x3F);
        break;
    }
    case GS_REG_TRXPOS:
    {
        m_trxpos.ssax = static_cast<uint16_t>(value & 0x7FF);
        m_trxpos.ssay = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_trxpos.dsax = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_trxpos.dsay = static_cast<uint16_t>((value >> 48) & 0x7FF);
        m_trxpos.dir = static_cast<uint8_t>((value >> 59) & 0x3);
        break;
    }
    case GS_REG_TRXREG:
    {
        m_trxreg.rrw = static_cast<uint16_t>(value & 0xFFF);
        m_trxreg.rrh = static_cast<uint16_t>((value >> 32) & 0xFFF);
        break;
    }
    case GS_REG_TRXDIR:
    {
        m_trxdir = static_cast<uint32_t>(value & 0x3);
        m_hwregX = 0;
        m_hwregY = 0;

        if (m_trxdir == 2 && m_vram)
        {
            performLocalToLocalTransfer();
        }
        else if (m_trxdir == 1 && m_vram)
        {
            performLocalToHostToBuffer();
        }
        break;
    }
    case GS_REG_HWREG:
    {
        uint8_t buf[8];
        std::memcpy(buf, &value, 8);
        processImageData(buf, 8);
        break;
    }
    case GS_REG_PABE:
        m_pabe = (value & 1u) != 0u;
        break;
    case GS_REG_TEXFLUSH:
    case GS_REG_SCANMSK:
    case GS_REG_FOGCOL:
    case GS_REG_DIMX:
    case GS_REG_DTHE:
    case GS_REG_COLCLAMP:
    case GS_REG_MIPTBP1_1:
    case GS_REG_MIPTBP1_2:
    case GS_REG_MIPTBP2_1:
    case GS_REG_MIPTBP2_2:
        break;
    case GS_REG_TEXA:
    {
        m_texa.ta0 = static_cast<uint8_t>(value & 0xFFu);
        m_texa.aem = ((value >> 15) & 0x1u) != 0u;
        m_texa.ta1 = static_cast<uint8_t>((value >> 32) & 0xFFu);
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t texaIndex = s_debugTexaWriteCount.fetch_add(1u, std::memory_order_relaxed);
            if (texaIndex < 24u)
            {
                RUNTIME_LOG("[gs:texa] idx=" << texaIndex
                                             << " value=0x" << std::hex << value
                                             << " ta0=0x" << ((value >> 0) & 0xFFu)
                                             << " aem=" << ((value >> 15) & 0x1u)
                                             << " ta1=0x" << ((value >> 32) & 0xFFu)
                                             << std::dec
                                             << std::endl);
            }
        });
        break;
    }
    case GS_REG_SIGNAL:
        gsBackendCompletedEvent(m_privRegs, 0x60, value);
        break;
    case GS_REG_FINISH:
        gsBackendCompletedEvent(m_privRegs, 0x61, value);
        break;
    case GS_REG_LABEL:
        gsBackendCompletedEvent(m_privRegs, 0x62, value);
        break;
    case 0x59:
        if (m_privRegs)
            gsPrivStore(m_privRegs->dispfb1, value);
        break;
    case 0x5a:
        if (m_privRegs)
            gsPrivStore(m_privRegs->display1, value);
        break;
    case 0x5b:
        if (m_privRegs)
            gsPrivStore(m_privRegs->dispfb2, value);
        break;
    case 0x5c:
        if (m_privRegs)
            gsPrivStore(m_privRegs->display2, value);
        break;
    case 0x5f:
        if (m_privRegs)
            gsPrivStore(m_privRegs->bgcolor, value);
        break;
    default:
        break;
    }
}

void GS::performLocalToLocalTransfer()
{
    ps2GsTriangleBatchBarrier(this);
    if (ps2GsWorkerStopRequested()) return;
    if (!m_vram)
        return;

    uint32_t sbp = m_bitbltbuf.sbp;
    uint8_t sbw = m_bitbltbuf.sbw;
    uint8_t spsm = m_bitbltbuf.spsm;
    uint32_t dbp = m_bitbltbuf.dbp;
    uint8_t dbw = m_bitbltbuf.dbw;
    uint8_t dpsm = m_bitbltbuf.dpsm;

    if (sbw == 0)
        sbw = 1;
    if (dbw == 0)
        dbw = 1;

    const uint32_t rrw = m_trxreg.rrw;
    const uint32_t rrh = m_trxreg.rrh;
    const uint32_t ssax = m_trxpos.ssax;
    const uint32_t ssay = m_trxpos.ssay;
    const uint32_t dsax = m_trxpos.dsax;
    const uint32_t dsay = m_trxpos.dsay;
    const GSTransferTraversal traversal = decodeTransferTraversal(m_trxpos.dir);
    const bool formatAware = (spsm == dpsm) && supportsFormatAwareLocalCopy(spsm);

    if (rrw == 0u || rrh == 0u)
    {
        return;
    }

    PS2_IF_AGRESSIVE_LOGS({
        if ((spsm == GS_PSM_T4 || dpsm == GS_PSM_T4) &&
            s_debugLocalCopyCount.fetch_add(1u, std::memory_order_relaxed) < 96u)
        {
            RUNTIME_LOG("[gs:l2l] sbp=" << sbp
                                        << " dbp=" << dbp
                                        << " sbw=" << static_cast<uint32_t>(sbw)
                                        << " dbw=" << static_cast<uint32_t>(dbw)
                                        << " spsm=0x" << std::hex << static_cast<uint32_t>(spsm)
                                        << " dpsm=0x" << static_cast<uint32_t>(dpsm) << std::dec
                                        << " ss=(" << ssax << "," << ssay << ")"
                                        << " ds=(" << dsax << "," << dsay << ")"
                                        << " rr=(" << rrw << "," << rrh << ")"
                                        << " dir=" << static_cast<uint32_t>(m_trxpos.dir)
                                        << " formatAware=" << (formatAware ? 1 : 0) << std::endl);
        }
    });

    if (formatAware)
    {
        for (uint32_t row = 0; row < rrh; ++row)
        {
            if (ps2GsWorkerStopRequested()) return;
            const uint32_t srcY = transferCoord(ssay, rrh, row, traversal.reverseY);
            const uint32_t dstY = transferCoord(dsay, rrh, row, traversal.reverseY);
            for (uint32_t col = 0; col < rrw; ++col)
            {
                const uint32_t srcX = transferCoord(ssax, rrw, col, traversal.reverseX);
                const uint32_t dstX = transferCoord(dsax, rrw, col, traversal.reverseX);
                const uint32_t pixel =
                    readTransferPixel(m_vram, m_vramSize, sbp, sbw, spsm, srcX, srcY);
                writeTransferPixel(m_vram, m_vramSize, dbp, dbw, dpsm, dstX, dstY, pixel);
            }
        }
    }
    else
    {
        const uint32_t srcBase = sbp * 256u;
        const uint32_t dstBase = dbp * 256u;
        uint32_t srcBpp = bitsPerPixel(spsm) / 8u;
        uint32_t dstBpp = bitsPerPixel(dpsm) / 8u;
        if (srcBpp == 0)
            srcBpp = 4;
        if (dstBpp == 0)
            dstBpp = 4;
        const uint32_t srcStride = static_cast<uint32_t>(sbw) * 64u * srcBpp;
        const uint32_t dstStride = static_cast<uint32_t>(dbw) * 64u * dstBpp;
        const uint32_t copyBpp = (srcBpp < dstBpp) ? srcBpp : dstBpp;

        uint8_t pixelBytes[4] = {};
        for (uint32_t row = 0; row < rrh; ++row)
        {
            if (ps2GsWorkerStopRequested()) return;
            const uint32_t srcY = transferCoord(ssay, rrh, row, traversal.reverseY);
            const uint32_t dstY = transferCoord(dsay, rrh, row, traversal.reverseY);
            for (uint32_t col = 0; col < rrw; ++col)
            {
                const uint32_t srcX = transferCoord(ssax, rrw, col, traversal.reverseX);
                const uint32_t dstX = transferCoord(dsax, rrw, col, traversal.reverseX);
                const uint32_t srcOff = srcBase + srcY * srcStride + srcX * srcBpp;
                const uint32_t dstOff = dstBase + dstY * dstStride + dstX * dstBpp;
                if (srcOff + copyBpp > m_vramSize || dstOff + copyBpp > m_vramSize)
                {
                    continue;
                }

                std::memcpy(pixelBytes, m_vram + srcOff, copyBpp);
                std::memcpy(m_vram + dstOff, pixelBytes, copyBpp);
            }
        }
    }

    if (sbp == 0u && (dbp == 0u || dbp == 0x20u) && rrw >= 640u && rrh >= 512u)
    {
        m_lastDisplayBaseBytes = (dbp == 0x20u) ? 8192u : 0u;
        snapshotVRAM();
    }
}

void GS::vertexKick(bool drawing)
{
    ++m_vtxCount;
    ++m_vtxIndex;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t debugIndex = s_debugGsVertexKickCount.fetch_add(1, std::memory_order_relaxed);
        if (debugIndex < 96u)
        {
            RUNTIME_LOG("[gs:kick] idx=" << debugIndex
                                         << " drawing=" << static_cast<uint32_t>(drawing ? 1u : 0u)
                                         << " prim=" << static_cast<uint32_t>(m_prim.type)
                                         << " vtxCount=" << m_vtxCount
                                         << std::endl);
        }
    });

    int needed = 0;
    switch (m_prim.type)
    {
    case GS_PRIM_POINT:
        needed = 1;
        break;
    case GS_PRIM_LINE:
        needed = 2;
        break;
    case GS_PRIM_LINESTRIP:
        needed = 2;
        break;
    case GS_PRIM_TRIANGLE:
        needed = 3;
        break;
    case GS_PRIM_TRISTRIP:
        needed = 3;
        break;
    case GS_PRIM_TRIFAN:
        needed = 3;
        break;
    case GS_PRIM_SPRITE:
        needed = 2;
        break;
    default:
        return;
    }

    if (m_vtxCount < needed)
        return;

    if (drawing)
    {
        g_gsPrimitivesDrawn.fetch_add(1, std::memory_order_relaxed);
        m_rasterizer.drawPrimitive(this);
    }

    // ADC suppresses this primitive's rasterization, but still consumes its
    // vertices. Strips retain their latest vertices and fans their anchor;
    // leaving skipped vertices queued corrupts the next visible primitive.
    switch (m_prim.type)
    {
    case GS_PRIM_LINE:
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_SPRITE:
    case GS_PRIM_POINT:
        m_vtxCount = 0;
        break;
    case GS_PRIM_LINESTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxCount = 1;
        break;
    case GS_PRIM_TRISTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxCount = 2;
        break;
    case GS_PRIM_TRIFAN:
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxCount = 2;
        break;
    default:
        m_vtxCount = 0;
        break;
    }
}

void GS::processImageData(const uint8_t *data, uint32_t sizeBytes)
{
    ps2GsTriangleBatchBarrier(this);
    if (ps2GsWorkerStopRequested()) return;
    g_gsImageCalls.fetch_add(1, std::memory_order_relaxed);
    if (m_trxdir != 0 || !m_vram)
    {
        g_gsImageRejected.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    g_gsImageBytes.fetch_add(sizeBytes, std::memory_order_relaxed);

    uint32_t dbp = m_bitbltbuf.dbp;
    uint8_t dbw = m_bitbltbuf.dbw;
    uint8_t dpsm = m_bitbltbuf.dpsm;

    if (dbw == 0)
        dbw = 1;
    uint32_t base = dbp * 256u;
    uint32_t bpp = bitsPerPixel(dpsm);
    uint32_t stridePixels = static_cast<uint32_t>(dbw) * 64u;

    uint32_t rrw = m_trxreg.rrw;
    uint32_t rrh = m_trxreg.rrh;
    uint32_t dsax = m_trxpos.dsax;
    uint32_t dsay = m_trxpos.dsay;

    if (bpp == 4)
    {
        uint32_t widthBlocks = (dbw != 0) ? static_cast<uint32_t>(dbw) : 1u;
        uint32_t offset = 0;

        // T4 image uploads can be split across multiple GIF IMAGE packets.
        // Keep advancing from the previous HWREG position instead of restarting at (0, 0).
        auto writeT4Nibble = [&](uint8_t nibble, uint8_t srcByte, uint32_t srcLo, uint32_t srcHi)
        {
            if (m_hwregY >= rrh)
                return;

            const uint32_t vx = dsax + m_hwregX;
            const uint32_t vy = dsay + m_hwregY;
            const uint32_t nibbleAddr = GSPSMT4::addrPSMT4(dbp, widthBlocks, vx, vy);
            const uint32_t byteOff = nibbleAddr >> 1;

            if (byteOff < m_vramSize)
            {
                const int shift = static_cast<int>((nibbleAddr & 1u) << 2);
                uint8_t &b = m_vram[byteOff];
                b = static_cast<uint8_t>((b & (0xF0u >> shift)) | ((nibble & 0x0Fu) << shift));
            }
            ++m_hwregX;
            if (m_hwregX >= rrw)
            {
                m_hwregX = 0;
                ++m_hwregY;
            }
        };

        while (offset < sizeBytes && m_hwregY < rrh)
        {
            if (ps2GsWorkerStopRequested()) return;
            const uint8_t srcByte = data[offset++];
            const uint32_t srcLo = srcByte & 0x0Fu;
            const uint32_t srcHi = (srcByte >> 4) & 0x0Fu;
            const uint32_t xBefore = m_hwregX;

            writeT4Nibble(static_cast<uint8_t>(srcLo), srcByte, srcLo, srcHi);
            if ((xBefore + 1u) < rrw && m_hwregY < rrh)
            {
                writeT4Nibble(static_cast<uint8_t>(srcHi), srcByte, srcLo, srcHi);
            }
        }
    }
    else if (dpsm == GS_PSM_T8)
    {
        uint32_t offset = 0;
        while (offset < sizeBytes && m_hwregY < rrh)
        {
            if (ps2GsWorkerStopRequested()) return;
            uint32_t pixelsLeft = rrw - m_hwregX;
            uint32_t pixelsToCopy = std::min<uint32_t>(pixelsLeft, sizeBytes - offset);
            if (pixelsToCopy == 0)
            {
                break;
            }

            for (uint32_t i = 0; i < pixelsToCopy; ++i)
            {
                const uint32_t vx = dsax + m_hwregX + i;
                const uint32_t vy = dsay + m_hwregY;
                const uint32_t dst = GSPSMT8::addrPSMT8(dbp, dbw, vx, vy);
                if (dst < m_vramSize)
                {
                    m_vram[dst] = data[offset + i];
                }
            }

            offset += pixelsToCopy;
            m_hwregX += pixelsToCopy;
            if (m_hwregX >= rrw)
            {
                m_hwregX = 0;
                ++m_hwregY;
            }
        }
    }
    else if (dpsm == GS_PSM_CT24 || dpsm == GS_PSM_Z24)
    {
        uint32_t transferBpp = 3;

        uint32_t offset = 0;
        while (offset < sizeBytes && m_hwregY < rrh)
        {
            if (ps2GsWorkerStopRequested()) return;
            uint32_t pixelsLeft = rrw - m_hwregX;
            uint32_t srcBytesLeft = pixelsLeft * transferBpp;
            uint32_t bytesAvail = sizeBytes - offset;
            uint32_t pixelsToCopy = pixelsLeft;
            if (srcBytesLeft > bytesAvail)
                pixelsToCopy = bytesAvail / transferBpp;

            if (pixelsToCopy == 0)
                break;

            if (pixelsToCopy > 0)
            {
                for (uint32_t p = 0; p < pixelsToCopy; ++p)
                {
                    const uint32_t vx = dsax + m_hwregX + p;
                    const uint32_t vy = dsay + m_hwregY;
                    const uint32_t dstOff = GSPSMCT32::addrPSMCT32(dbp, dbw, vx, vy);
                    if (dstOff + 4u <= m_vramSize)
                    {
                        m_vram[dstOff + 0u] = data[offset + p * 3u + 0u];
                        m_vram[dstOff + 1u] = data[offset + p * 3u + 1u];
                        m_vram[dstOff + 2u] = data[offset + p * 3u + 2u];
                        m_vram[dstOff + 3u] = 0x80u;
                    }
                }
            }

            offset += pixelsToCopy * transferBpp;
            m_hwregX += pixelsToCopy;
            if (m_hwregX >= rrw)
            {
                m_hwregX = 0;
                ++m_hwregY;
            }
        }
    }
    else
    {
        uint32_t bytesPerPixel = bpp / 8u;
        if (bytesPerPixel == 0)
            bytesPerPixel = 4;
        uint32_t strideBytes = stridePixels * bytesPerPixel;
        uint32_t rowBytes = rrw * bytesPerPixel;

        uint32_t offset = 0;
        while (offset < sizeBytes && m_hwregY < rrh)
        {
            if (ps2GsWorkerStopRequested()) return;
            uint32_t dstY = dsay + m_hwregY;
            uint32_t pixelsLeft = rrw - m_hwregX;
            uint32_t bytesLeft = pixelsLeft * bytesPerPixel;
            uint32_t bytesAvail = sizeBytes - offset;
            if (bytesLeft > bytesAvail)
                bytesLeft = (bytesAvail / bytesPerPixel) * bytesPerPixel;

            uint32_t pixelsCopied = bytesLeft / bytesPerPixel;
            if ((dpsm == GS_PSM_CT32 || dpsm == GS_PSM_Z32) && pixelsCopied > 0)
            {
                for (uint32_t p = 0; p < pixelsCopied; ++p)
                {
                    const uint32_t vx = dsax + m_hwregX + p;
                    const uint32_t vy = dstY;
                    const uint32_t dstOff = GSPSMCT32::addrPSMCT32(dbp, dbw, vx, vy);
                    if (dstOff + 4u <= m_vramSize)
                        std::memcpy(m_vram + dstOff, data + offset + p * 4u, 4u);
                }
            }
            else
            {
                uint32_t dstOff = base + dstY * strideBytes + (dsax + m_hwregX) * bytesPerPixel;
                if (dstOff + bytesLeft <= m_vramSize && bytesLeft > 0)
                    std::memcpy(m_vram + dstOff, data + offset, bytesLeft);
            }

            offset += bytesLeft;
            m_hwregX += pixelsCopied;
            if (m_hwregX >= rrw)
            {
                m_hwregX = 0;
                ++m_hwregY;
            }
        }
    }
}

void GS::performLocalToHostToBuffer()
{
    ps2GsTriangleBatchBarrier(this);
    if (ps2GsWorkerStopRequested()) return;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0;
    if (!m_vram)
        return;

    uint32_t sbp = m_bitbltbuf.sbp;
    uint8_t sbw = m_bitbltbuf.sbw;
    uint8_t spsm = m_bitbltbuf.spsm;

    if (sbw == 0)
        sbw = 1;
    uint32_t base = sbp * 256u;
    uint32_t bpp = bitsPerPixel(spsm);
    uint32_t stridePixels = static_cast<uint32_t>(sbw) * 64u;

    uint32_t rrw = m_trxreg.rrw;
    uint32_t rrh = m_trxreg.rrh;
    uint32_t ssax = m_trxpos.ssax;
    uint32_t ssay = m_trxpos.ssay;

    if (bpp == 4)
    {
        uint32_t rowBytes = (rrw + 1u) / 2u;
        if (rowBytes == 0)
            rowBytes = 1;
        m_localToHostBuffer.reserve(rowBytes * rrh);
        uint32_t widthBlocks = static_cast<uint32_t>(sbw);
        for (uint32_t y = 0; y < rrh; ++y)
        {
            if (ps2GsWorkerStopRequested()) return;
            for (uint32_t x = 0; x < rrw; ++x)
            {
                uint32_t vx = ssax + x;
                uint32_t vy = ssay + y;
                uint32_t nibbleAddr = GSPSMT4::addrPSMT4(sbp, widthBlocks, vx, vy);
                uint32_t byteOff = nibbleAddr >> 1;
                uint8_t nibble = 0;
                if (byteOff < m_vramSize)
                {
                    int shift = static_cast<int>((nibbleAddr & 1u) << 2);
                    nibble = static_cast<uint8_t>((m_vram[byteOff] >> shift) & 0x0Fu);
                }
                if (x & 1u)
                    m_localToHostBuffer.back() = static_cast<uint8_t>((m_localToHostBuffer.back() & 0x0Fu) | (nibble << 4));
                else
                    m_localToHostBuffer.push_back(nibble);
            }
        }
    }
    else if (spsm == GS_PSM_T8)
    {
        m_localToHostBuffer.reserve(rrw * rrh);
        for (uint32_t y = 0; y < rrh; ++y)
        {
            if (ps2GsWorkerStopRequested()) return;
            for (uint32_t x = 0; x < rrw; ++x)
            {
                const uint32_t src = GSPSMT8::addrPSMT8(sbp, sbw, ssax + x, ssay + y);
                m_localToHostBuffer.push_back((src < m_vramSize) ? m_vram[src] : 0u);
            }
        }
    }
    else if (spsm == GS_PSM_CT24 || spsm == GS_PSM_Z24)
    {
        uint32_t transferBpp = 3;
        m_localToHostBuffer.reserve(rrw * rrh * transferBpp);

        for (uint32_t y = 0; y < rrh; ++y)
        {
            if (ps2GsWorkerStopRequested()) return;
            for (uint32_t x = 0; x < rrw; ++x)
            {
                uint32_t srcOff = GSPSMCT32::addrPSMCT32(sbp, sbw, ssax + x, ssay + y);
                if (srcOff + 4 <= m_vramSize)
                {
                    m_localToHostBuffer.push_back(m_vram[srcOff + 0]);
                    m_localToHostBuffer.push_back(m_vram[srcOff + 1]);
                    m_localToHostBuffer.push_back(m_vram[srcOff + 2]);
                }
            }
        }
    }
    else
    {
        uint32_t bytesPerPixel = bpp / 8u;
        if (bytesPerPixel == 0)
            bytesPerPixel = 4;
        uint32_t strideBytes = stridePixels * bytesPerPixel;
        uint32_t rowBytes = rrw * bytesPerPixel;
        m_localToHostBuffer.reserve(rowBytes * rrh);

        for (uint32_t y = 0; y < rrh; ++y)
        {
            if (ps2GsWorkerStopRequested()) return;
            if (spsm == GS_PSM_CT32 || spsm == GS_PSM_Z32)
            {
                for (uint32_t x = 0; x < rrw; ++x)
                {
                    const uint32_t srcOff = GSPSMCT32::addrPSMCT32(sbp, sbw, ssax + x, ssay + y);
                    if (srcOff + 4u <= m_vramSize)
                    {
                        m_localToHostBuffer.push_back(m_vram[srcOff + 0u]);
                        m_localToHostBuffer.push_back(m_vram[srcOff + 1u]);
                        m_localToHostBuffer.push_back(m_vram[srcOff + 2u]);
                        m_localToHostBuffer.push_back(m_vram[srcOff + 3u]);
                    }
                }
            }
            else
            {
                uint32_t srcOff = base + (ssay + y) * strideBytes + ssax * bytesPerPixel;
                if (srcOff + rowBytes <= m_vramSize)
                {
                    for (uint32_t i = 0; i < rowBytes; ++i)
                        m_localToHostBuffer.push_back(m_vram[srcOff + i]);
                }
            }
        }
    }
}

bool GS::clearFramebufferContext(uint32_t contextIndex, uint32_t rgba)
{
    bool gpuResult = false;
    if (gsBackendClear(contextIndex, rgba, false, gpuResult)) return gpuResult;
    ps2GsTriangleBatchBarrier(this);
    gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (ps2GsWorkerStopRequested()) return false;
    return clearFramebufferRect(m_vram, m_vramSize, m_ctx[(contextIndex != 0u) ? 1 : 0], rgba);
}

bool GS::clearActiveFramebuffer(uint32_t rgba)
{
    bool gpuResult = false;
    if (gsBackendClear(0, rgba, true, gpuResult)) return gpuResult;
    ps2GsTriangleBatchBarrier(this);
    gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (ps2GsWorkerStopRequested()) return false;
    return clearFramebufferRect(m_vram, m_vramSize, activeContext(), rgba);
}

uint32_t GS::consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    uint32_t gpuCount = 0;
    if (gsBackendTransfer(dst, maxBytes, gpuCount)) return gpuCount;
    ps2GsTriangleBatchBarrier(this);
    gsDrain();
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!dst || maxBytes == 0)
        return 0;
    size_t avail = m_localToHostBuffer.size() - m_localToHostReadPos;
    if (avail == 0)
        return 0;
    size_t toCopy = (avail < maxBytes) ? avail : static_cast<size_t>(maxBytes);
    std::memcpy(dst, m_localToHostBuffer.data() + m_localToHostReadPos, toCopy);
    m_localToHostReadPos += toCopy;
    return static_cast<uint32_t>(toCopy);
}

// Private copied-runtime glue. A queued control callback owns all inputs and
// outputs. Never capture a guest buffer or a caller's stack by reference.
namespace {
std::atomic<uint64_t> g_backendControlQueuedCount{0};
bool gsBackendRouteTestEnabled()
{
    static const bool enabled = [] {
        const char* value = std::getenv("REO_GS_BACKEND_ROUTE_TEST");
        return value && std::atoi(value) != 0;
    }();
    return enabled;
}
// Same guest-visible SIGNAL/FINISH/LABEL effects as the serial GS. A concrete
// adapter must deliver this at GPU completion, not on its parser callback.
// Atomic status/ID publication preserves concurrent guest acknowledgments.
void gsBackendCompletedEvent(GSRegisters* regs, uint8_t addr, uint64_t payload)
{
    if (!regs || ps2GsWorkerStopRequested()) return;
    std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
    if (gs_backend_bridge::active() && (!t_backendEpoch || t_backendEpoch != gsPrivCurrentEpoch())) return;
    const uint32_t id = uint32_t(payload), mask = uint32_t(payload >> 32);
    if (addr == 0x60) {
        gsPrivUpdate(regs->siglblid, [=](uint64_t old) {
            return (old & 0xFFFFFFFF00000000ull) | ((uint32_t(old)&~mask)|(id&mask));
        });
        gsPrivUpdate(regs->csr, [](uint64_t old) { return old|1u; });
        if (!(gsPrivLoad(regs->imr) & (1ull << 8))) ps2_syscalls::raiseIntcInterrupt(0u);
    } else if (addr == 0x61) {
        gsPrivUpdate(regs->csr, [](uint64_t old) { return old|2u; });
        if (!(gsPrivLoad(regs->imr) & (1ull << 9))) ps2_syscalls::raiseIntcInterrupt(0u);
    } else if (addr == 0x62) {
        gsPrivUpdate(regs->siglblid, [=](uint64_t old) {
            return (uint64_t((uint32_t(old>>32)&~mask)|(id&mask))<<32) | uint32_t(old);
        });
    }
}
struct GsBackendReply {
    std::atomic<bool> done{false};
    std::exception_ptr error;
};
std::shared_ptr<GsBackendReply> gsSubmitBackendControl(std::function<void()> fn)
{
    const uint64_t submittedEpoch = t_backendEpoch ? t_backendEpoch : gsPrivCurrentEpoch();
    auto reply = std::make_shared<GsBackendReply>();
    auto work = [reply, submittedEpoch, fn = std::move(fn)] {
        const GsBackendEpochScope ownerEpoch(submittedEpoch);
        try { fn(); } catch (...) { reply->error = std::current_exception(); }
        reply->done.store(true, std::memory_order_release);
        g_gsAsync.drained.notify_all();
    };
    if (t_isGsWorker || !gsThreadEnabled()) { work(); return reply; }
    std::unique_lock<std::mutex> lock(g_gsAsync.m);
    if (g_gsAsync.stopping) return reply;
    // Bounded control metadata charged as 16 bytes, and independent of drawing
    // pacing marks. A backend must not require an EE callback for completion.
    // Control metadata is never space-gated: the CSR acknowledgment, RESET and
    // stop route is what releases held work or tears state down, so byte
    // backpressure (including a full queue during a SIGNAL stall) must never
    // block control. The budget may transiently overflow by these bounded
    // 16-byte charges; the worker executes controls in FIFO order and never
    // waits while holding work parked.
    if (!g_gsAsync.started) {
        g_gsAsync.started = true;
        g_gsAsync.worker = std::thread(gsWorkerMain, g_gsInstance);
    }
    GsQueueItem item;
    item.epoch = submittedEpoch;
    item.isPacket = false;
    item.control = std::move(work);
    item.data.resize(16u);
    ++g_gsAsync.enqueued;
    g_gsAsync.queuedBytes += item.data.size();
    g_gsAsync.queue.push_back(std::move(item));
    if (gsBackendRouteTestEnabled())
        g_backendControlQueuedCount.fetch_add(1u, std::memory_order_release);
    lock.unlock();
    g_gsAsync.work.notify_one();
    return reply;
}
bool gsBackendControl(std::function<void()> fn)
{
    auto reply = gsSubmitBackendControl(std::move(fn));
    if (!reply->done.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(g_gsAsync.m);
        g_gsAsync.drained.wait(lock, [&] {
            return g_gsAsync.stopping || reply->done.load(std::memory_order_acquire);
        });
    }
    // On cancellation the callback might still execute until host join; all
    // callers below use shared owned storage, so this cannot access dead stack.
    if (!reply->done.load(std::memory_order_acquire)) return false;
    if (reply->error) {
        ps2GsRequestWorkerStop();
        std::rethrow_exception(reply->error);
    }
    return true;
}
} // close source-private namespace before global resident hook definitions
#include "resident_gs_worker.inl"
#include "parent_natural_worker.inl"
#include "native_movie_worker.inl"
namespace {
bool gsBackendTransfer(uint8_t* dst, uint32_t maxBytes, uint32_t& count)
{
    if (!gs_backend_bridge::active()) return false;
    if (!dst || !maxBytes) { count = 0; return true; }
    struct Result { std::vector<uint8_t> bytes; uint32_t count = 0; };
    auto result = std::make_shared<Result>();
    result->bytes.resize(maxBytes);
    const bool completed = gsBackendControl([result, maxBytes] {
        g_backendRoute.readTransfer(result->bytes.data(), maxBytes, result->count);
    });
    count = completed ? result->count : 0;
    if (count) std::memcpy(dst, result->bytes.data(), count);
    return true;
}
bool gsBackendClear(uint32_t context, uint32_t rgba, bool active, bool& result)
{
    if (!gs_backend_bridge::active()) return false;
    auto answer = std::make_shared<bool>(false);
    const bool completed = gsBackendControl([answer, context, rgba, active] {
        g_backendRoute.clear(context, rgba, active, *answer);
    });
    result = completed ? *answer : false;
    return true;
}
void gsBackendReset()
{
    if (!gs_backend_bridge::active()) return;
    reo_resident_live::beforeGsReset();
    gsBackendControl([] { g_backendRoute.residentPrepareGsReset(gsPrivCurrentEpoch());g_backendRoute.reset(); });
}
}
namespace gs_backend_bridge {
SoundRamProfileResultV1 acquireSoundRamProfileBeforeRunV1(PS2Runtime& runtime) noexcept {
    try {
        auto setup=runtime.acquirePreRunSetup();
        if(!setup||ps2ActualGuestExecutionDepth(&runtime)!=0u||ps2IoRegLockDepth()!=0u)
            return {SoundRamProfileStatusV1::unavailable,{}};
        auto control=acquireGlobalGsControlV1();
        if(control.status!=SoundRamProfileStatusV1::ok)return {control.status,{}};
        const auto permit=control.control.profilePermitV1();
        if(!permit)return {SoundRamProfileStatusV1::busy,{}};
        const auto identity=SoundRamProfileIdentityV1{&runtime,runtime.memory().getRDRAM(),runtime.memory().getIOPRAM(),runtime.memory().getGSVRAM(),&runtime.gs()};
        if(!identity.ee||!identity.iop||!identity.vram||ps2RamBackingBytes!=PS2_RAM_SIZE||g_gsInstance!=identity.gs)
            return {SoundRamProfileStatusV1::foreign_runtime,{}};
        struct Reply {std::mutex mutex;bool cancelled{};SoundRamProfileResultV1 result;};
        auto result=std::make_shared<Reply>();
        // Owned result survives a cancelled waiter. No raw Runtime access on
        // the queued owner; a late cancelled reply releases its temporary pin
        // before actual GS worker join, never after caller storage destruction.
        bool complete=false;
        try{complete=gsBackendControl([result,identity,permit]{
            // Cancellation handshake is metadata-only. The probe is pure,
            // bounded, allocation-free, and Route uses try_lock, never GPU work.
            std::lock_guard lock(result->mutex);if(result->cancelled)return;
            if(g_gsInstance!=identity.gs||ps2GsWorkerStopRequested())return;
            result->result=g_backendRoute.acquireProfileV1(identity,permit);
        });}catch(...){complete=false;}
        if(!complete){
            SoundRamSelectionLeaseV1 abandoned;
            {std::lock_guard lock(result->mutex);result->cancelled=true;abandoned=std::move(result->result.lease);}
            return {SoundRamProfileStatusV1::unavailable,{}};
        }
        return std::move(result->result);
    }catch(const std::bad_alloc&){return {SoundRamProfileStatusV1::allocation_failed,{}};}
    catch(...){return {SoundRamProfileStatusV1::unavailable,{}};}
}
} // namespace gs_backend_bridge

namespace gs_backend_bridge {
uint64_t debugControlQueuedCount()
{
    return g_backendControlQueuedCount.load(std::memory_order_acquire);
}
bool active()
{
    const auto state = g_backendRoute.state();
    // Failed is still GPU-owned. Do not run the stale software renderer.
    return state == State::Accelerated || state == State::Failed;
}
void notifyPrivileged(uint32_t offset, uint8_t width, uint64_t input)
{
    if (!active()) return;
    gsSubmitBackendControl([offset, width, input] {
        try { g_backendRoute.privileged(offset, width, input); }
        catch (const std::exception& e) {
            ps2GsLatchBackendFailure(e.what());
            ps2GsRequestWorkerStop();
        }
        catch (...) {
            ps2GsLatchBackendFailure("unknown GPU backend exception (notifyPrivileged)");
            ps2GsRequestWorkerStop();
        }
    });
}
void writeFrontendPrivileged(GSRegisters& registers, uint32_t offset, uint8_t width, uint64_t input)
{
    if (!active()) return; // CPU-MMIO caller uses the software path in that case.
    const bool reset = (gsPrivCsrInput(offset, width, input) & (uint64_t(1) << 9u)) != 0;
    if (!reset) {
        bool interrupt = false;
        if (offset >= 0x1000u && offset < 0x1008u) gsPrivCpuCsrWrite(registers, offset, width, input);
        else if (offset >= 0x1010u && offset < 0x1018u) interrupt = gsPrivCpuImrWrite(registers, offset, width, input);
        if (interrupt) ps2_syscalls::raiseIntcInterrupt(0u);
        notifyPrivileged(offset, width, input);
        return;
    }
    // A selected natural source owner must finish its ledger/bank carry before
    // this genuine EE writer returns and can issue a new-epoch source event.
    auto* sourceRuntime = reo_parent_natural::currentRuntime();
    auto sourceTarget = sourceRuntime ?
        reo_parent_natural::findActualOwnerTarget(sourceRuntime->memory().getRDRAM()) : nullptr;
    const bool waitSourceCarry = sourceTarget && sourceTarget->ownsAnySource();
    try {
    if(waitSourceCarry && (!ps2ActualGuestExecutionDepth(sourceRuntime) || ps2IoRegLockDepth()!=0))
        throw std::logic_error("Owned GS reset requires genuine guest execution outside IO ownership");
    auto sourceReply = waitSourceCarry ? std::make_shared<GsBackendReply>() : nullptr;
    // Retire actual old-epoch resident work BEFORE acquiring front/FIFO locks.
    reo_resident_live::beforeGsReset();
    // CPU RESET must precede every new-epoch capture/command in the FIFO. Reserve
    // space before the front lock; the worker can retire old GPU work meanwhile.
    // This private entry is CPU MMIO, never a backend event callback.
    if (t_isGsWorker) throw std::logic_error("GPU front RESET requires CPU producer context");
    GsQueueItem item;
    item.isPacket = false;
    item.data.resize(16u);
    item.control = [offset, width, input, sourceReply, sourceTarget] {
        try {
            g_backendRoute.residentPrepareGsReset(t_backendEpoch);
            if(sourceReply)g_backendRoute.residentParentControl([&](reo_parent_natural::ControlTarget& actual){
                if(&actual!=sourceTarget.get()||actual.epoch()!=t_backendEpoch)
                    throw std::runtime_error("GS reset did not carry the exact selected source owner");
                actual.requireHealthy();
            });
            g_backendRoute.privileged(offset, width, input);
        } catch (const std::exception& e) {
            ps2GsLatchBackendFailure(e.what());
            if(sourceReply)sourceReply->error=std::current_exception();
            ps2GsRequestWorkerStop();
        } catch (...) {
            ps2GsLatchBackendFailure("unknown GPU backend exception (writeFrontendPrivileged)");
            if(sourceReply)sourceReply->error=std::current_exception();
            ps2GsRequestWorkerStop();
        }
        if(sourceReply)sourceReply->done.store(true,std::memory_order_release);
    };
    std::unique_lock<std::mutex> queueLock(g_gsAsync.m);
    // Privileged CPU stores (the CSR acknowledgment that releases held work,
    // and GS RESET that cancels it) are never space-gated: byte backpressure
    // must not block the exact item that unstalls the backend. The budget may
    // transiently overflow by this bounded 16-byte charge.
    if (g_gsAsync.stopping) {
        if(waitSourceCarry)throw std::runtime_error("Owned GS reset was cancelled before queue admission");
        return;
    }
    if (!g_gsAsync.started) {
        g_gsAsync.started = true;
        g_gsAsync.worker = std::thread(gsWorkerMain, g_gsInstance);
    }
    {
        std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
        gsPrivCpuCsrWriteLocked(registers, offset, width, input);
        item.epoch = gsPrivCurrentEpoch();
        ++g_gsAsync.enqueued;
        g_gsAsync.queuedBytes += item.data.size();
        g_gsAsync.queue.push_back(std::move(item));
    }
    if (gsBackendRouteTestEnabled()) g_backendControlQueuedCount.fetch_add(1u, std::memory_order_release);
    queueLock.unlock();
    g_gsAsync.work.notify_one();
    if(sourceReply){
        // The real owner control never calls guest code. Keep genuine EE
        // ownership across this rare reset, allowing no new source writer to
        // race bank retagging. No source/protocol/IO/front/FIFO lock is held.
        std::unique_lock<std::mutex> resetWait(g_gsAsync.m);
        g_gsAsync.drained.wait(resetWait,[&]{return g_gsAsync.stopping||sourceReply->done.load(std::memory_order_acquire);});
        resetWait.unlock();
        if(!sourceReply->done.load(std::memory_order_acquire))
            throw std::runtime_error("Owned GS reset was cancelled before actual source completion");
        if(sourceReply->error)std::rethrow_exception(sourceReply->error);
    }
    reo_resident_live::afterGsReset(gsPrivCurrentEpoch());
    } catch (const std::exception& e) {
        ps2GsLatchBackendFailure(e.what());
        if(waitSourceCarry)reo_parent_natural::throwOwnedSourceFailure(sourceRuntime);
        throw;
    } catch (...) {
        ps2GsLatchBackendFailure("unknown GPU backend exception (writeFrontendPrivileged reset)");
        if(waitSourceCarry)reo_parent_natural::throwOwnedSourceFailure(sourceRuntime);
        throw;
    }
}
void exportCpuVram(uint8_t* dst, size_t bytes)
{
    if (!active() || !dst || !bytes) return;
    auto buffer = std::make_shared<std::vector<uint8_t>>(bytes);
    if (gsBackendControl([buffer] {
        g_backendRoute.exportVram(0, buffer->data(), buffer->size());
    })) std::memcpy(dst, buffer->data(), bytes);
}
}

namespace gs_backend_bridge {
void publishCompletedEvent(GSRegisters* regs, uint8_t addr, uint64_t payload) {
    gsBackendCompletedEvent(regs, addr, payload);
}
void publishPrivilegedReset(const Privileged&) {
    // CPU front already applied RESET immediately. Never overwrite it from queued GPU state.
}
std::optional<Privileged> peekEventFrontState() {
    std::lock_guard<std::mutex> frontLock(g_gsPrivFrontMutex);
    if (!g_gsPrivRegs || !t_backendEpoch || t_backendEpoch != gsPrivCurrentEpoch()) return std::nullopt;
    return gsPrivSnapshot(*g_gsPrivRegs);
}
}
