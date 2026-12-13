#include "../../../vblank_music_diag.h"
#include "CriAudio.h"
#include "CriAudioDispatch.h"
#include "ReoSoundBanks.h"
#include "ReoSoundBanksLegacy.h"
#include "ps2_host_backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

// Private diagnostic bridge; no runtime header or public layout changes.
namespace ps2_reo_sound { void reportAudioPaths(); }

float reoAudioMasterGain();
void reoAudioResetStreams();
void reoAudioPoll();
float reoAudioStreamGain(uint32_t handle);

namespace ps2_cri_audio {
bool nativeSoundRamSelectedV1() noexcept {
    return backend_detail::registry.ram_capture.load(std::memory_order_acquire);
}
NativeSoundRamCallV1::NativeSoundRamCallV1(const SoundCall& call,PS2Runtime* runtime,std::uint8_t* ram,NativeSoundRamUseV1 use)noexcept
    :call_(&call),binding_(call.binding_),selected_(binding_&&binding_->ram_capture.abi_version!=0) {
    if(!selected_){status_=call.status()==BankStatusV2::ok?BankStatusV2::unsupported:call.status();return;}
    if(!call.admitted_||call.status()!=BankStatusV2::ok||!runtime||binding_->runtime!=runtime||ram!=runtime->memory().getRDRAM()){
        status_=BankStatusV2::foreign_runtime;return;
    }
    begun_=true;SoundCallScope scope(call);
    auto& api=binding_->ram_capture;
    finish(NativeSoundRamStageV1::begin,api.begin(binding_->registration.owner.get(),call,runtime,ram,use,token_));
}
NativeSoundRamCallV1::~NativeSoundRamCallV1(){
    if(begun_){SoundCallScope scope(*call_);binding_->ram_capture.end(binding_->registration.owner.get(),*call_,token_);}
}
BankStatusV2 NativeSoundRamCallV1::finish(NativeSoundRamStageV1 stage,BankStatusV2 result)noexcept {
    status_=result;
    if(result!=BankStatusV2::ok&&begun_){SoundCallScope scope(*call_);binding_->ram_capture.report(binding_->registration.owner.get(),*call_,token_,{stage,result});}
    return result;
}
BankStatusV2 NativeSoundRamCallV1::read(std::span<const NativeSoundRamReadV1> reads)noexcept {
    if(status_!=BankStatusV2::ok)return status_;SoundCallScope scope(*call_);
    return finish(NativeSoundRamStageV1::read,binding_->ram_capture.read_batch(binding_->registration.owner.get(),*call_,token_,reads));
}
BankStatusV2 NativeSoundRamCallV1::control(std::span<const NativeSoundRamControlOpV1> ops,NativeSoundRamControlV1 kind)noexcept {
    if(status_!=BankStatusV2::ok)return status_;SoundCallScope scope(*call_);
    return finish(NativeSoundRamStageV1::control,binding_->ram_capture.control_batch(binding_->registration.owner.get(),*call_,token_,kind,ops));
}
BankStatusV2 NativeSoundRamCallV1::write(std::span<const NativeSoundRamWriteV1> writes,NativeSoundRamControlV1 kind)noexcept {
    if(writes.size()>16)return finish(NativeSoundRamStageV1::control,BankStatusV2::capacity);
    NativeSoundRamControlOpV1 ops[16]{};std::size_t n=0;
    for(const auto& w:writes)ops[n++]={NativeSoundRamControlKindV1::write,w.space,w.address,w.source,w.source.size()};
    return control({ops,n},kind);
}
BankStatusV2 NativeSoundRamCallV1::zero(NativeSoundRamSpaceV1 space,std::uint32_t at,std::size_t n,NativeSoundRamControlV1 kind)noexcept {
    NativeSoundRamControlOpV1 op{NativeSoundRamControlKindV1::zero,space,at,{},n};return control({&op,1},kind);
}
BankStatusV2 NativeSoundRamCallV1::forward(NativeSoundRamSpaceV1 srcSpace,std::uint32_t src,NativeSoundRamSpaceV1 dstSpace,std::uint32_t dst,std::size_t n)noexcept {
    if(status_!=BankStatusV2::ok)return status_;SoundCallScope scope(*call_);
    // Call sites preserve their own source limits: RPC clamps to1MiB, while
    // qualified IOP status transfers retain their original full transfer size.
    return finish(NativeSoundRamStageV1::transport,binding_->ram_capture.copy_forward(binding_->registration.owner.get(),*call_,token_,srcSpace,src,dstSpace,dst,n));
}
BankStatusV2 NativeSoundRamCallV1::snapshot(std::uint32_t at,std::size_t n,NativeSoundRamPacketV1& out)noexcept {
    if(status_!=BankStatusV2::ok)return status_;
    if(n>binding_->ram_capture.max_packet_bytes)return finish(NativeSoundRamStageV1::snapshot,BankStatusV2::capacity);
    SoundCallScope scope(*call_);NativeSoundRamPacketV1 staged;
    auto status=binding_->ram_capture.snapshot_packet(binding_->registration.owner.get(),*call_,token_,at,n,staged);
    if(status==BankStatusV2::ok&&(staged.bytes!=n||(n&&!staged.data)))status=BankStatusV2::invalid_input;
    if(status==BankStatusV2::ok)out=staged;return finish(NativeSoundRamStageV1::snapshot,status);
}
BankStatusV2 NativeSoundRamCallV1::log(NativeSoundRamPacketV1 packet)noexcept {
    if(status_!=BankStatusV2::ok)return status_;SoundCallScope scope(*call_);
    auto result=binding_->ram_capture.log_owned_packet(binding_->registration.owner.get(),*call_,token_,packet);
    // Diagnostic failure never turns a captured valid packet into gameplay
    // failure. Report it explicitly, without claiming an export was saved.
    if(result!=BankStatusV2::ok)binding_->ram_capture.report(binding_->registration.owner.get(),*call_,token_,{NativeSoundRamStageV1::log,result});
    return result;
}

namespace {void resetLegacyState();}
SoundCall::SoundCall(SoundCall&& other) noexcept
    :binding_(std::move(other.binding_)),status_(other.status_),legacy_(other.legacy_),admitted_(std::exchange(other.admitted_,false)),setup_(std::exchange(other.setup_,false)),control_(std::exchange(other.control_,false)) {
    other.status_=BankStatusV2::closed;other.legacy_=false;
}
SoundCall& SoundCall::operator=(SoundCall&& other) noexcept {
    if(this!=&other){release();binding_=std::move(other.binding_);status_=other.status_;legacy_=other.legacy_;admitted_=std::exchange(other.admitted_,false);setup_=std::exchange(other.setup_,false);control_=std::exchange(other.control_,false);other.status_=BankStatusV2::closed;other.legacy_=false;}return *this;
}
void SoundCall::release() noexcept {
    if(admitted_)binding_->release();
    if(control_){std::lock_guard<std::mutex> lock(backend_detail::registry.mutex);--backend_detail::registry.controls;}
    admitted_=control_=false;binding_.reset();status_=BankStatusV2::closed;legacy_=setup_=false;
}
SoundCall::~SoundCall(){release();}
SoundCallScope::SoundCallScope(const SoundCall& call) noexcept:previous_(backend_detail::active_call) {
    if(call.admitted_)backend_detail::active_call=call.binding_.get();
}
SoundCallScope::~SoundCallScope(){backend_detail::active_call=previous_;}
SoundCall acquireSoundCall(PS2Runtime* runtime) noexcept {
    using namespace backend_detail;SoundCall call;std::shared_ptr<Binding> binding;Mode mode;bool joint=false;
    {std::unique_lock<std::mutex> lock(registry.mutex);
        while(registry.boot_resetting)registry.changed.wait(lock);
        if(registry.mode==Mode::unselected)registry.mode=Mode::legacy;
        mode=registry.mode;joint=registry.joint_banks;if(mode==Mode::native)binding=registry.binding.lock();
    }
    if(mode==Mode::legacy || (mode==Mode::native&&!joint)) {call.legacy_=true;call.status_=BankStatusV2::ok;return call;}
    call.binding_=std::move(binding);
    if(!call.binding_)return call;
    if(runtime&&call.binding_->runtime!=runtime){call.status_=BankStatusV2::foreign_runtime;return call;}
    call.admitted_=call.binding_->acquire();if(call.admitted_)call.status_=BankStatusV2::ok;
    return call;
}
SoundCall acquireSoundControlCall(PS2Runtime* runtime) noexcept {
    using namespace backend_detail;SoundCall call;std::shared_ptr<Binding> binding;Mode mode;bool joint=false;
    {std::unique_lock<std::mutex> lock(registry.mutex);
        while(registry.boot_resetting)registry.changed.wait(lock);
        mode=registry.mode;joint=registry.joint_banks;if(mode==Mode::native)binding=registry.binding.lock();
        if(mode==Mode::unselected){
            if(registry.installing||registry.controls==UINT64_MAX)return call;
            ++registry.controls;call.control_=true;call.legacy_=true;call.status_=BankStatusV2::ok;return call;
        }
    }
    if(mode!=Mode::native||!joint){call.legacy_=true;call.status_=BankStatusV2::ok;return call;}
    call.binding_=std::move(binding);if(!call.binding_)return call;
    if(!runtime||call.binding_->runtime!=runtime){call.status_=BankStatusV2::foreign_runtime;return call;}
    call.admitted_=call.binding_->acquire();if(call.admitted_)call.status_=BankStatusV2::ok;return call;
}
bool withAudioSetupBeforeRun(PS2Runtime& runtime,AudioSetupOperationV2 operation,void* context) noexcept {
    if(!operation)return false;
    auto setup=runtime.acquirePreRunSetup();if(!setup)return false;
    {std::unique_lock<std::mutex> lock(backend_detail::registry.mutex);
        while(backend_detail::registry.boot_resetting)backend_detail::registry.changed.wait(lock);
        if(backend_detail::registry.mode!=backend_detail::Mode::unselected||backend_detail::registry.installing||backend_detail::registry.controls)return false;
        backend_detail::registry.boot_resetting=true;
    }
    backend_detail::BootResetReservation reservation;
    SoundCall call;call.legacy_=call.setup_=true;call.status_=BankStatusV2::ok;
    operation(context,call);return true;
}
bool coversSoundRpcV2(std::uint32_t sid,std::uint32_t rpc) noexcept {
    const auto query=rpc&0xFFu;
    return (sid==0&&rpc==0)||(sid==1&&(query==4||query==6||query==0x0C||rpc==0x10||rpc==0x12||rpc==0x13));
}
BankStatusV2 SoundCall::ensure_output() const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;
    SoundCallScope scope(*this);
    if(legacy_)ensureHostOutput();else {auto& r=binding_->registration;r.api.ensure_host_output(r.owner.get());}
    return BankStatusV2::ok;
}
BankStatusV2 SoundCall::reset_pcm() const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_){if(setup_)resetLegacyState();else reset();}
    else {auto& r=binding_->registration;r.api.reset(r.owner.get());}
    return BankStatusV2::ok;
}
BankStatusV2 SoundCall::submit_bank(unsigned port,const std::uint8_t* hd,std::size_t hn,const std::uint8_t* bd,std::size_t bn,const std::uint8_t* tq,std::size_t tn) const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_)return ps2_reo_sound::legacy_detail::submitBank(port,hd,hn,bd,bn,tq,tn)?BankStatusV2::ok:BankStatusV2::rejected;
    return binding_->banks.submit_bank(binding_->registration.owner.get(),port,hd,hn,bd,bn,tq,tn);
}
BankStatusV2 SoundCall::submit_packet(const std::uint8_t* ram,std::size_t rn,const std::uint8_t* packet,std::size_t pn) const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_)return ps2_reo_sound::legacy_detail::submitPacket(ram,rn,packet,pn)?BankStatusV2::ok:BankStatusV2::rejected;
    return binding_->banks.submit_packet(binding_->registration.owner.get(),ram,rn,packet,pn);
}
BankStatusV2 SoundCall::mix(float* out,unsigned frames) const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_){ps2_reo_sound::legacy_detail::mix(out,frames);return BankStatusV2::ok;}
    return binding_->banks.mix(binding_->registration.owner.get(),out,frames);
}
BankStatusV2 SoundCall::reset_banks() const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_){ps2_reo_sound::legacy_detail::reset();return BankStatusV2::ok;}
    return binding_->banks.reset(binding_->registration.owner.get());
}
BankQueryV2 SoundCall::pending_loads() const {
    if(status_!=BankStatusV2::ok)return {status_,0};if(control_)return {BankStatusV2::unsupported,0};SoundCallScope scope(*this);
    if(legacy_)return {BankStatusV2::ok,ps2_reo_sound::legacy_detail::pendingLoads()};
    return binding_->banks.pending_loads(binding_->registration.owner.get());
}
BankQueryV2 SoundCall::port_state(unsigned port,std::uint32_t& count) const {
    if(status_!=BankStatusV2::ok)return {status_,0};if(control_)return {BankStatusV2::unsupported,0};SoundCallScope scope(*this);
    if(legacy_)return {BankStatusV2::ok,ps2_reo_sound::legacy_detail::portState(port,count)};
    std::uint32_t staged{};auto result=binding_->banks.port_state(binding_->registration.owner.get(),port,staged);
    if(result.status==BankStatusV2::ok)count=staged;return result;
}
BankQueryV2 SoundCall::se_state(unsigned port,unsigned index,unsigned group) const {
    if(status_!=BankStatusV2::ok)return {status_,0};if(control_)return {BankStatusV2::unsupported,0};SoundCallScope scope(*this);
    if(legacy_)return {BankStatusV2::ok,ps2_reo_sound::legacy_detail::seState(port,index,group)};
    return binding_->banks.se_state(binding_->registration.owner.get(),port,index,group);
}
BankStatusV2 SoundCall::report_audio_paths() const {
    if(status_!=BankStatusV2::ok)return status_;if(control_)return BankStatusV2::unsupported;SoundCallScope scope(*this);
    if(legacy_){ps2_reo_sound::legacy_detail::reportAudioPaths();return BankStatusV2::ok;}
    return binding_->banks.report_audio_paths(binding_->registration.owner.get());
}
bool resetBanksBeforeRuntimeRun(PS2Runtime& runtime) noexcept {
    auto setup=runtime.acquirePreRunSetup();if(!setup)return false;
    {std::unique_lock<std::mutex> lock(backend_detail::registry.mutex);
        while(backend_detail::registry.boot_resetting)backend_detail::registry.changed.wait(lock);
        if(backend_detail::registry.mode!=backend_detail::Mode::unselected||backend_detail::registry.installing||backend_detail::registry.controls)return false;
        backend_detail::registry.boot_resetting=true;
    }
    backend_detail::BootResetReservation reservation;
    try{ps2_reo_sound::legacy_detail::reset();return true;}catch(...){return false;}
}

namespace {
constexpr uint32_t outputRate=48000;
struct Channel { std::deque<int16_t> pcm; uint64_t queued=0, consumed=0, producerNs=0; uint32_t producerReports=0; };
struct Voice {
    uint32_t left=0,right=0,channels=0,frequency=48000,volume=256;
    float mixerGain=1;
    bool playing=false,draining=false; double phase=0; // draining: stopped by the game, plays out accepted PCM
    uint64_t drainLeft=0; // samples still owed by a drain: only PCM queued when the game stopped the voice
    uint64_t lateSamples=0, skippedSamples=0, startNs=0, firstNs=0, startByte=0;
    bool firstReported=false;
    uint64_t pathActive=0,pathValid=0,pathSignal=0,pathSkipped=0;
    uint64_t reportedActive=0,reportedValid=0,reportedSignal=0,reportedSkipped=0;
};
std::mutex mutex;
std::unordered_map<uint32_t,Channel> channels;
std::unordered_map<uint32_t,Voice> voices;
std::unordered_set<uint32_t> pausedMidStream;
AudioStream stream{};
bool ready=false;
bool externalClock=false;
uint64_t outputFrames=0, signalFrames=0, underrunFrames=0;
auto lastTick=std::chrono::steady_clock::now();
auto lastReport=lastTick;
uint64_t lastFrames=0,lastSignal=0,lastUnderrun=0;
const bool syncLog=std::getenv("REO_CRI_SYNC_LOG")!=nullptr;
const bool pathLog=std::getenv("REO_AUDIO_PATH_LOG")!=nullptr;
const auto pathEpoch=std::chrono::steady_clock::now();
const double pathAfterSeconds=[] {
    const char* value=std::getenv("REO_AUDIO_PATH_AT");
    return value ? std::max(0.0,std::atof(value)) : 0.0;
}();
uint32_t pathReports=0;
uint64_t clockNs() { return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); }

// Called by raylib's audio thread. Its sample requests provide the playback clock.
void renderLocked(float* dst, unsigned frames) {
    if (dst) std::fill(dst,dst+frames*2,0.0f);
    for(auto& entry:voices) entry.second.mixerGain=reoAudioStreamGain(entry.first);
    for (unsigned i=0;i<frames;++i) {
        float l=0,r=0; bool starved=false;
        for (auto& entry:voices) {
            Voice& v=entry.second;
            if (!v.playing || !v.left || !v.channels) continue;
            if (pathLog) ++v.pathActive;
            auto li=channels.find(v.left), ri=channels.find(v.right);
            // Silence still occupies device time. If the producer misses a
            // deadline, discard that interval when its PCM arrives instead of
            // permanently moving this voice behind the picture. Skip stereo
            // pairs together and count real bytes so SJX replies remain valid.
            while (v.lateSamples && li!=channels.end() && !li->second.pcm.empty() &&
                (v.channels==1 || (ri!=channels.end() && !ri->second.pcm.empty()))) {
                li->second.pcm.pop_front();li->second.consumed+=2;
                if(v.channels>1){ri->second.pcm.pop_front();ri->second.consumed+=2;}
                --v.lateSamples;++v.skippedSamples;
                if (v.drainLeft) --v.drainLeft;
                if (pathLog) ++v.pathSkipped;
            }
            // A paused voice consumes nothing on hardware, so its producer stops once the
            // ring fills. Here the producer keeps refilling a draining voice; ending the
            // drain only on an empty queue let paused music play on forever (issue #72).
            if (v.draining && (v.drainLeft==0 || li==channels.end() || li->second.pcm.empty() ||
                (v.channels>1 && (ri==channels.end() || ri->second.pcm.empty())))) {
                v.draining=false;v.playing=false;v.lateSamples=0;v.phase=0;continue; // drained: really stop
            }
            if (li==channels.end() || li->second.pcm.empty() ||
                (v.channels>1 && (ri==channels.end() || ri->second.pcm.empty()))) {
                starved=true;v.phase+=v.frequency/static_cast<double>(outputRate);
                const auto missed=static_cast<uint64_t>(v.phase);v.lateSamples+=missed;v.phase-=missed;continue;
            }
            if (syncLog && !v.firstNs) v.firstNs=clockNs();
            if (pathLog) {
                ++v.pathValid;
                v.pathSignal += v.volume != 0 && (li->second.pcm.front() != 0 ||
                    (v.channels > 1 && ri->second.pcm.front() != 0));
            }
            const float gain=std::min(v.volume,256u)/256.0f/32768.0f*v.mixerGain;
            l+=li->second.pcm.front()*gain;
            r+=(v.channels>1?ri->second.pcm.front():li->second.pcm.front())*gain;
            v.phase+=v.frequency/static_cast<double>(outputRate);
            while (v.phase>=1.0) {
                if (li->second.pcm.empty() || (v.channels>1 && ri->second.pcm.empty())) break;
                li->second.pcm.pop_front(); li->second.consumed+=2;
                if (v.channels>1) { ri->second.pcm.pop_front();ri->second.consumed+=2; }
                if (v.drainLeft) --v.drainLeft;
                v.phase-=1.0;
            }
        }
        if (dst) { dst[i*2]=std::clamp(l,-1.0f,1.0f); dst[i*2+1]=std::clamp(r,-1.0f,1.0f); }
        ++outputFrames;
        signalFrames+=(l!=0 || r!=0);
        underrunFrames+=starved;
    }
}
void callback(void* buffer, unsigned frames) { render(static_cast<float*>(buffer),frames); }
void ensureOutput() {
    if (ready || !IsAudioDeviceReady()) return;
    // Callback streams bypass the source ring; device buffering sets latency.
    SetAudioStreamBufferSizeDefault(512);
    stream=LoadAudioStream(outputRate,32,2);
    if (!IsAudioStreamValid(stream)) return;
    SetAudioStreamCallback(stream,callback);
    ready=true;
    PlayAudioStream(stream);
    std::fprintf(stderr,"[CRI-AUDIO] output ready: signed PCM16 -> stereo float32, 48000 Hz\n");
}
void tickLocked() {
    reoAudioPoll();
    const auto now=std::chrono::steady_clock::now();
    if (syncLog) for (auto& entry:voices) {
        auto& v=entry.second;
        if (v.firstNs && !v.firstReported) {
            std::fprintf(stderr,"[CRI-SYNC] first voice=%x ns=%llu startDelayMs=%.3f startByte=%llu\n",entry.first,
                static_cast<unsigned long long>(v.firstNs),(v.firstNs-v.startNs)/1000000.0,
                static_cast<unsigned long long>(v.startByte));
            v.firstReported=true;
        }
    }
    if (!ready && !externalClock) {
        // Deterministic wall-clock progress for headless tests; retains PCM rate,
        // stereo pairing and fractional frames rather than assuming ADX bytes.
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(now-lastTick).count();
        const uint64_t n=std::min<uint64_t>(outputRate/4,static_cast<uint64_t>(std::max<int64_t>(0,ns))*outputRate/1000000000ull);
        if (n) { renderLocked(nullptr,static_cast<unsigned>(n));lastTick+=std::chrono::nanoseconds(n*1000000000ull/outputRate); }
    }
    if (now-lastReport>=std::chrono::seconds(1)) {
        size_t queued=0;for(const auto& c:channels) queued+=c.second.pcm.size();
        std::fprintf(stderr,"[CRI-AUDIO] frames=%llu signal=%llu underrun=%llu queuedSamples=%zu host=%d\n",
          static_cast<unsigned long long>(outputFrames-lastFrames),static_cast<unsigned long long>(signalFrames-lastSignal),
          static_cast<unsigned long long>(underrunFrames-lastUnderrun),queued,ready?1:0);
        ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::AudioReport,outputFrames,signalFrames,underrunFrames);
        lastReport=now;lastFrames=outputFrames;lastSignal=signalFrames;lastUnderrun=underrunFrames;
        // This existing guest-side report path is never entered by the device
        // callback. Per-voice counters distinguish missing PCM from valid silence.
        if (pathLog && pathReports < 96u && std::chrono::duration<double>(now-pathEpoch).count() >= pathAfterSeconds) {
            ++pathReports;
            const uint64_t ns = clockNs();
            unsigned rows=0,omitted=0;
            for (auto& entry : voices) {
                auto& v = entry.second;
                const uint64_t active = v.pathActive - v.reportedActive;
                const uint64_t valid = v.pathValid - v.reportedValid;
                const uint64_t signal = v.pathSignal - v.reportedSignal;
                const uint64_t skipped = v.pathSkipped - v.reportedSkipped;
                v.reportedActive=v.pathActive;v.reportedValid=v.pathValid;
                v.reportedSignal=v.pathSignal;v.reportedSkipped=v.pathSkipped;
                if (!active && !skipped) continue;
                if (rows++ >= 16u) { ++omitted;continue; }
                const auto left = channels.find(v.left), right = channels.find(v.right);
                std::fprintf(stderr,"[AUDIO-PATH] cri voice=%x left=%x right=%x frequency=%u channels=%u playing=%u activeFrames=%llu validFrames=%llu silentFrames=%llu starvedFrames=%llu signalFrames=%llu skippedSamples=%llu queuedLeft=%zu queuedRight=%zu ns=%llu\n",
                    entry.first,v.left,v.right,v.frequency,v.channels,v.playing?1u:0u,
                    static_cast<unsigned long long>(active),static_cast<unsigned long long>(valid),
                    static_cast<unsigned long long>(valid-signal),static_cast<unsigned long long>(active-valid),
                    static_cast<unsigned long long>(signal),static_cast<unsigned long long>(skipped),
                    left==channels.end()?0:left->second.pcm.size(),right==channels.end()?0:right->second.pcm.size(),
                    static_cast<unsigned long long>(ns));
            }
            if (omitted) std::fprintf(stderr,"[AUDIO-PATH] cri omittedRows=%u ns=%llu\n",omitted,static_cast<unsigned long long>(ns));
            ps2_reo_sound::reportAudioPaths();
        }
        if (syncLog) for (const auto& entry:voices) {
            const auto& v=entry.second;if(!v.playing) continue;
            const auto c=channels.find(v.left);
            std::fprintf(stderr,"[CRI-SYNC] position voice=%x ns=%llu pcmSeconds=%.6f elapsed=%.6f skipped=%llu late=%llu\n",entry.first,
                static_cast<unsigned long long>(clockNs()),c==channels.end()?0.0:(c->second.consumed-v.startByte)/(2.0*v.frequency),
                (clockNs()-v.startNs)/1000000000.0,static_cast<unsigned long long>(v.skippedSamples),static_cast<unsigned long long>(v.lateSamples));
        }
    }
}
}
void ensureHostOutput() { if(backend_detail::invoke_void<&BackendApiV1::ensure_host_output>())return; reoAudioPoll();ensureOutput(); }
void render(float* dst,unsigned frames) {
    auto call=backend_detail::acquire();
    if(call.native){
        if(call.admitted){
            backend_detail::Scope scope(backend_detail::active_call,call.binding.get());auto& r=call.binding->registration;
            if(call.binding->render_admitted){
                // Transfer, do not reacquire, this complete render's lease.
                SoundCall sound;sound.binding_=call.binding;sound.status_=BankStatusV2::ok;sound.admitted_=std::exchange(call.admitted,false);
                call.binding->render_admitted(r.owner.get(),sound,dst,frames);
                // SoundCall owns the transferred count through bank completion.
            }else r.api.render(r.owner.get(),dst,frames);
        }
        else if(dst)std::fill(dst,dst+static_cast<size_t>(frames)*2,0.0f);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        externalClock=true;
        renderLocked(dst,frames);
    }
    // Keep the independent bank lock outside the CRI queue lock. Stream pause or
    // reset must not erase separately playing menu/character voices.
    ps2_reo_sound::mix(dst,frames);
    const float master=reoAudioMasterGain();
    if (dst) for (unsigned i=0;i<frames*2;++i) dst[i]=std::clamp(dst[i]*master,-1.0f,1.0f);
}
bool queue(uint32_t key,const uint8_t* bytes,uint32_t length,uint64_t& endByte) {
    auto call=backend_detail::acquire();
    if(call.native){
        if(!call.admitted||!key||!bytes||!length||(length&1)||length>0x4000)return false;
        backend_detail::Scope scope(backend_detail::active_call,call.binding.get());auto& r=call.binding->registration;
        uint64_t acceptedEnd=endByte;const bool accepted=r.api.queue(r.owner.get(),key,bytes,length,acceptedEnd);
        if(accepted)endByte=acceptedEnd;
        return accepted;
    }
    if (!key || !bytes || !length || (length&1) || length>0x4000) return false;
    ensureOutput();
    std::unique_lock<std::mutex> lock(mutex);tickLocked();
    auto& c=channels[key];
    if(c.pcm.size()+length/2>outputRate*2) return false;
    for(uint32_t i=0;i<length;i+=2) { int16_t x;std::memcpy(&x,bytes+i,2);c.pcm.push_back(x); }
    // Diagnostic capture runs on the guest producer, never the audio callback.
    // Bounded to eight seconds per channel; files stay in the smoke directory.
    if (std::getenv("REO_CRI_PCM_DUMP") && c.queued < outputRate*2u*8u) {
        char name[64];std::snprintf(name,sizeof(name),"cri-pcm-%08x.raw",key);
        if (FILE* f=std::fopen(name,c.queued?"ab":"wb")) {
            std::fwrite(bytes,1,std::min<uint64_t>(length,outputRate*2u*8u-c.queued),f);
            std::fclose(f);
        }
    }
    c.queued+=length;endByte=c.queued;
    ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::PcmPush,key,length,c.queued,c.consumed,c.pcm.size(),outputFrames);
    static const bool producerLog = std::getenv("REO_CRI_PRODUCER_LOG") != nullptr;
    if (producerLog) {
        const uint64_t now = clockNs();
        const uint64_t gapUs = c.producerNs ? (now - c.producerNs) / 1000u : 0;
        c.producerNs = now;
        if (c.producerReports < 64u && (c.producerReports < 3u || gapUs >= 40000u)) {
            ++c.producerReports;
            const size_t available = c.pcm.size();
            const uint64_t consumedByte = c.consumed;
            lock.unlock(); // Never hold the audio queue mutex while writing this diagnostic.
            std::fprintf(stderr, "[CRI-PRODUCER] key=%x bytes=%u queuedSamples=%zu consumedByte=%llu endByte=%llu gapUs=%llu ns=%llu\n",
                key, length, available, static_cast<unsigned long long>(consumedByte),
                static_cast<unsigned long long>(endByte), static_cast<unsigned long long>(gapUs),
                static_cast<unsigned long long>(now));
        }
    }
    return true;
}
void configure(uint32_t voice,uint32_t left,uint32_t right,uint32_t nch,uint32_t freq,uint32_t vol,bool playing) {
    if(backend_detail::invoke_void<&BackendApiV1::configure>(voice,left,right,nch,freq,vol,playing))return;
    ensureOutput();std::lock_guard<std::mutex> lock(mutex);tickLocked();
    auto& v=voices[voice];
    // The RNA state is re-applied every tick and still says "playing" until the PS2RNA
    // stop command arrives; a mid-stream pause must hold until that stop or a resume.
    if (pausedMidStream.count(voice)) playing=false;
    if (playing) v.draining=false;
    else if (v.draining) playing=true; // drain() requested: keep playing until the queue empties
    v.left=left;v.right=right;v.channels=std::min(nch,2u);
    v.frequency=std::clamp(freq?freq:48000u,8000u,96000u);v.volume=vol;
    if (playing!=v.playing) { v.lateSamples=0;v.skippedSamples=0; }
    if (playing && !v.playing) {
        for (const uint32_t key : {left, right}) {
            const auto channel = channels.find(key);
            if (channel != channels.end()) {
                channel->second.producerNs = 0;
                channel->second.producerReports = 0;
            }
        }
    }
    if (syncLog && playing!=v.playing) {
        v.startNs=clockNs();v.firstNs=0;v.firstReported=false;
        const auto c=channels.find(left);v.startByte=c==channels.end()?0:c->second.consumed;
        const auto rightChannel = channels.find(right);
        std::fprintf(stderr,"[CRI-SYNC] play voice=%x enabled=%u ns=%llu queuedLeft=%zu startByte=%llu left=%x right=%x channels=%u frequency=%u volume=%u queuedRight=%zu\n",voice,playing?1:0,
            static_cast<unsigned long long>(v.startNs),c==channels.end()?0:c->second.pcm.size(),static_cast<unsigned long long>(v.startByte),
            left,right,v.channels,v.frequency,v.volume,rightChannel==channels.end()?0:rightChannel->second.pcm.size());
    }
    if(playing!=v.playing) ps2_vblank_music_diag::note(ps2_vblank_music_diag::Kind::Voice,voice,left,right,v.channels,v.frequency,playing?1u:0u,channels.find(left)==channels.end()?0u:channels.find(left)->second.consumed,outputFrames);
    v.playing=playing;
}
// Natural end of a stream: play out the PCM already queued for this voice, then stop (renderLocked).
// configure(playing=false) alone remains an immediate pause/stop that retains or discards nothing.
void drain(uint32_t voice) {
    if(backend_detail::invoke_void<&BackendApiV1::drain>(voice))return;
    std::lock_guard<std::mutex> lock(mutex);
    if (pausedMidStream.erase(voice)) return; // a real pause: stop now, keep the queue for the resume
    auto it=voices.find(voice);
    if (it==voices.end() || !it->second.playing) return;
    const auto li=channels.find(it->second.left);
    if (li==channels.end() || li->second.pcm.empty()) return;
    it->second.draining=true;it->second.lateSamples=0;
    it->second.drainLeft=li->second.pcm.size(); // later producer PCM waits for a resume
}
// The game paused this voice while its stream was still decoding (ADXT status PLAYING),
// not at the end of a clip. On hardware the voice stops at once; the next stop request
// must not drain the queued PCM, which belongs to the resumed stream.
// The PS2RNA stop command follows a frame later; stop the host voice now, so a stream the
// game starts and pauses at once (to prime it) is never heard.
// Legacy host mixer only; a selected native audio backend owns its own voice state.
void pauseNow(uint32_t voice,bool paused) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!paused) { pausedMidStream.erase(voice);return; } // resumed before the stop arrived
    pausedMidStream.insert(voice);
    const auto it=voices.find(voice);
    if (it!=voices.end()) { it->second.playing=false;it->second.draining=false;it->second.lateSamples=0; }
}
size_t queuedSamples(uint32_t key) { const auto selected=backend_detail::invoke_result<&BackendApiV1::queued_samples>(size_t(0),key);if(selected.native)return selected.value; std::lock_guard<std::mutex> lock(mutex);auto i=channels.find(key);return i==channels.end()?0:i->second.pcm.size(); }
uint64_t consumed(uint32_t key) { const auto selected=backend_detail::invoke_result<&BackendApiV1::consumed>(uint64_t(0),key);if(selected.native)return selected.value; std::lock_guard<std::mutex> lock(mutex);tickLocked();auto i=channels.find(key);return i==channels.end()?0:i->second.consumed; }
void discard(uint32_t key) { if(backend_detail::invoke_void<&BackendApiV1::discard>(key))return; std::lock_guard<std::mutex> lock(mutex);auto i=channels.find(key);if(i!=channels.end()){i->second.pcm.clear();i->second.consumed=i->second.queued;} }
// RNA destruction is an immediate lifecycle boundary, not a natural-end drain.
// Keep shared channel queues and other voices intact; ring ownership is separate.
void release(uint32_t voice) {
    if(backend_detail::invoke_void<&BackendApiV1::release>(voice))return;
    std::lock_guard<std::mutex> lock(mutex);
    voices.erase(voice);pausedMidStream.erase(voice);
}
namespace {
void resetLegacyState() { std::lock_guard<std::mutex> lock(mutex);reoAudioResetStreams();channels.clear();voices.clear();pausedMidStream.clear();externalClock=false;lastTick=std::chrono::steady_clock::now(); }
}
bool resetBeforeRuntimeRun(PS2Runtime& runtime) noexcept {
    auto setup=runtime.acquirePreRunSetup();
    if(!setup)return false;
    {
        std::unique_lock<std::mutex> lock(backend_detail::registry.mutex);
        while(backend_detail::registry.boot_resetting)backend_detail::registry.changed.wait(lock);
        if(backend_detail::registry.mode!=backend_detail::Mode::unselected || backend_detail::registry.installing||backend_detail::registry.controls)return false;
        backend_detail::registry.boot_resetting=true;
    }
    backend_detail::BootResetReservation reservation;
    resetLegacyState(); // Never hold registry/runtime locks across host hooks.
    return true;
}
void reset() { if(backend_detail::invoke_void<&BackendApiV1::reset>())return; resetLegacyState(); }
void shutdown() {
    bool native=false;auto binding=backend_detail::shutdown_binding(native);
    if(native){if(binding)(void)binding->shutdown();return;}
    if (ready && IsAudioDeviceReady()) { StopAudioStream(stream);UnloadAudioStream(stream); }
    ready=false;stream={};reset();
    ps2_reo_sound::reset();
}
}
