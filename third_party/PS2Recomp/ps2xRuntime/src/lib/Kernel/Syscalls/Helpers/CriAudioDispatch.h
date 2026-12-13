#pragma once
// Private implementation: included once by CriAudio.cpp, never by a backend.
#include "CriAudioBackend.h"
#include "CriAudioRamCapture.h"
#include <atomic>
#include "ps2_runtime.h"
#include <condition_variable>
#include <mutex>
#include <utility>

#if !defined(PS2_RUNTIME_HAS_EXTERNAL_WORKERS) || !PS2_RUNTIME_HAS_EXTERNAL_WORKERS
#error PCM backend dispatch requires matching external-worker runtime headers
#endif

namespace ps2_cri_audio {
namespace backend_detail {
struct Binding;
inline thread_local Binding* active_call{};
inline thread_local Binding* active_lifecycle{};
struct Scope {
    Binding*& slot;Binding* previous;
    Scope(Binding*& value,Binding* current) noexcept:slot(value),previous(value){slot=current;}
    ~Scope(){slot=previous;}
};
struct Binding {
    BackendRegistrationV1 registration;
    PS2Runtime* runtime{};
    BankApiV2 banks;
    AdmittedRenderV2 render_admitted{};
    NativeSoundRamApiV1 ram_capture;
    std::mutex mutex;std::condition_variable changed;
    std::uint64_t calls{};
    bool published=false,accepting=true,stop_called=false,stop_inflight=false,shutdown_started=false,shutdown_done=false,joining=false,joined=false;
    explicit Binding(BackendRegistrationV1 value,PS2Runtime& identity,const BankApiV2& bank_api,AdmittedRenderV2 admitted_render,const NativeSoundRamApiV1& capture)
        :registration(std::move(value)),runtime(&identity),banks(bank_api),render_admitted(admitted_render),ram_capture(capture){}
    bool acquire() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if(!accepting)return false;
        ++calls;return true;
    }
    bool publish() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if(!accepting)return false;
        published=true;return true;
    }
    void release() noexcept {
        {std::lock_guard<std::mutex> lock(mutex);--calls;}
        changed.notify_all();
    }
    void stop() noexcept {
        bool signal=false;
        {std::lock_guard<std::mutex> lock(mutex);accepting=false;if(!stop_called){stop_called=true;signal=published;stop_inflight=signal;}}
        if(signal){
            {Scope scope(active_lifecycle,this);registration.api.request_stop(registration.owner.get());}
            {std::lock_guard<std::mutex> lock(mutex);stop_inflight=false;}
            changed.notify_all();
        }
    }
    bool shutdown() noexcept {
        stop();
        // A callback/producer cannot wait for its own facade lease. Closing
        // admission is still immediate; the runtime owner completes shutdown.
        if(active_call==this||active_lifecycle==this)return false;
        {std::unique_lock<std::mutex> lock(mutex);
            while(stop_inflight)changed.wait(lock);
            while(shutdown_started&&!shutdown_done)changed.wait(lock);
            if(shutdown_done)return true;
            if(!published){shutdown_done=true;return true;}
            shutdown_started=true;
            while(calls)changed.wait(lock);
        }
        {Scope scope(active_lifecycle,this);registration.api.shutdown(registration.owner.get());}
        {std::lock_guard<std::mutex> lock(mutex);shutdown_done=true;}
        changed.notify_all();return true;
    }
    bool join() noexcept {
        stop();
        if(active_call==this||active_lifecycle==this)return false;
        if(!shutdown())return false;
        {std::unique_lock<std::mutex> lock(mutex);
            while(joining)changed.wait(lock);
            if(joined)return true;
            if(!published){joined=true;return true;}
            joining=true;
        }
        bool success;
        {Scope scope(active_lifecycle,this);success=registration.api.join(registration.owner.get());}
        {std::lock_guard<std::mutex> lock(mutex);joining=false;joined=success;}
        changed.notify_all();return success;
    }
};
enum class Mode { unselected, legacy, native };
struct Registry {std::mutex mutex;std::condition_variable changed;Mode mode=Mode::unselected;bool installing=false,boot_resetting=false,joint_banks=false;std::atomic<bool> ram_capture{};std::uint64_t controls{};std::weak_ptr<Binding> binding;};
inline Registry registry;
struct Worker final:PS2Runtime::ExternalWorker {
    std::shared_ptr<Binding> binding;
    explicit Worker(std::shared_ptr<Binding> value):binding(std::move(value)){}
    void requestStop() noexcept override {binding->stop();}
    bool join() noexcept override {return binding->join();}
};
struct BootResetReservation {
    ~BootResetReservation(){
        {std::lock_guard<std::mutex> lock(registry.mutex);registry.boot_resetting=false;}
        registry.changed.notify_all();
    }
};
struct Reservation {
    ~Reservation(){std::lock_guard<std::mutex> lock(registry.mutex);registry.installing=false;}
};
struct Call {
    const bool native;
    std::shared_ptr<Binding> binding;
    bool admitted;
    Call(Mode mode,std::shared_ptr<Binding> value) noexcept:native(mode==Mode::native),binding(std::move(value)),admitted(native&&binding&&binding->acquire()){}
    ~Call(){if(admitted)binding->release();}
    Call(const Call&)=delete;Call& operator=(const Call&)=delete;
};
inline Call acquire() noexcept {
    Mode mode;std::shared_ptr<Binding> binding;
    {std::unique_lock<std::mutex> lock(registry.mutex);
        while(registry.boot_resetting)registry.changed.wait(lock);
        if(registry.mode==Mode::unselected)registry.mode=Mode::legacy;
        mode=registry.mode;if(mode==Mode::native)binding=registry.binding.lock();
    }
    return Call(mode,std::move(binding));
}
template<auto Member,class... Args>bool invoke_void(Args&&... args) noexcept {
    auto call=acquire();if(!call.native)return false;
    if(call.admitted){Scope scope(active_call,call.binding.get());auto& r=call.binding->registration;
        (r.api.*Member)(r.owner.get(),std::forward<Args>(args)...);}
    return true;
}
template<class T>struct Result {bool native;T value;};
template<auto Member,class T,class... Args>Result<T> invoke_result(T stopped,Args&&... args) noexcept {
    auto call=acquire();if(!call.native)return {false,stopped};
    if(!call.admitted)return {true,stopped};
    Scope scope(active_call,call.binding.get());auto& r=call.binding->registration;
    return {true,(r.api.*Member)(r.owner.get(),std::forward<Args>(args)...)};
}
inline std::shared_ptr<Binding> shutdown_binding(bool& native) noexcept {
    std::shared_ptr<Binding> value;
    {std::unique_lock<std::mutex> lock(registry.mutex);
        while(registry.boot_resetting)registry.changed.wait(lock);
        if(registry.mode==Mode::unselected)registry.mode=Mode::legacy;
        native=registry.mode==Mode::native;if(native)value=registry.binding.lock();
    }
    return value;
}
inline bool complete(const BackendApiV1& a) noexcept {
    return a.abi_version==backendAbiVersionV1&&a.structure_bytes==sizeof(BackendApiV1)&&
        a.capabilities==backendRequiredCapabilitiesV1&&a.ensure_host_output&&a.queue&&a.configure&&a.consumed&&a.render&&
        a.discard&&a.drain&&a.release&&a.queued_samples&&a.reset&&a.shutdown&&a.request_stop&&a.join;
}
} // namespace backend_detail

namespace backend_detail {
inline BackendInstallStatusV1 install(PS2Runtime& runtime,BackendRegistrationV1 registration,const BankApiV2& banks={},AdmittedRenderV2 render_admitted=nullptr,const NativeSoundRamApiV1& capture={}) noexcept {
    using namespace backend_detail;
    if(!complete(registration.api))return BackendInstallStatusV1::invalid_api;
    if(!registration.owner)return BackendInstallStatusV1::invalid_owner;
    {std::lock_guard<std::mutex> lock(registry.mutex);
        if(registry.mode==Mode::legacy)return BackendInstallStatusV1::legacy_in_use;
        if(registry.mode==Mode::native)return BackendInstallStatusV1::native_in_use;
        if(registry.installing||registry.boot_resetting||registry.controls)return BackendInstallStatusV1::installation_busy;
        registry.installing=true;
    }
    Reservation reservation;
    try {
        auto binding=std::make_shared<Binding>(std::move(registration),runtime,banks,render_admitted,capture);
        auto worker=std::make_shared<Worker>(binding);
        if(!runtime.registerExternalWorker(worker))return BackendInstallStatusV1::runtime_rejected;
        {std::lock_guard<std::mutex> lock(registry.mutex);
            if(registry.mode!=Mode::unselected)return BackendInstallStatusV1::publication_lost;
            if(!binding->publish())return BackendInstallStatusV1::runtime_rejected;
            registry.binding=binding;registry.joint_banks=render_admitted!=nullptr;registry.mode=Mode::native;registry.ram_capture.store(capture.abi_version!=0,std::memory_order_release);
        }
        return BackendInstallStatusV1::installed;
    }catch(...){return BackendInstallStatusV1::allocation_failed;}
}
} // namespace backend_detail
BackendInstallStatusV1 installBackendBeforeRunV1(PS2Runtime& runtime,BackendRegistrationV1 registration) noexcept {
    return backend_detail::install(runtime,std::move(registration));
}
BackendInstallStatusV1 installBackendBeforeRunV2(PS2Runtime& runtime,BackendRegistrationV2 registration) noexcept {
    auto& a=registration.api;auto& b=a.banks;
    if(a.abi_version!=backendAbiVersionV2||a.structure_bytes!=sizeof(a)||a.capabilities!=backendRequiredCapabilitiesV2||
       !backend_detail::complete(a.pcm)||!a.render_admitted||!b.submit_bank||!b.submit_packet||!b.mix||!b.reset||
       !b.pending_loads||!b.port_state||!b.se_state||!b.report_audio_paths)return BackendInstallStatusV1::invalid_api;
    return backend_detail::install(runtime,{a.pcm,std::move(registration.owner)},b,a.render_admitted);
}
BackendInstallStatusV1 installBackendWithNativeSoundRamBeforeRunV1(PS2Runtime& runtime,BackendRegistrationV2 registration,NativeSoundRamApiV1 capture) noexcept {
    auto& a=registration.api;auto& b=a.banks;
    if(a.abi_version!=backendAbiVersionV2||a.structure_bytes!=sizeof(a)||a.capabilities!=backendRequiredCapabilitiesV2||
       !backend_detail::complete(a.pcm)||!a.render_admitted||!b.submit_bank||!b.submit_packet||!b.mix||!b.reset||
       !b.pending_loads||!b.port_state||!b.se_state||!b.report_audio_paths||
       capture.abi_version!=nativeSoundRamAbiVersionV1||capture.structure_bytes!=sizeof(capture)||
       capture.capabilities!=nativeSoundRamCapabilitiesV1||!capture.max_packet_bytes||capture.max_packet_bytes>(1u<<20)||
       !capture.begin||!capture.end||!capture.read_batch||!capture.control_batch||!capture.copy_forward||
       !capture.snapshot_packet||!capture.log_owned_packet||!capture.report)return BackendInstallStatusV1::invalid_api;
    // This NEW companion alone requires phase ownership through registration
    // AND publication. Actual beginRun waits the allocation-free lease, so no
    // guest RPC can observe old false selection then the new binding. Old V1/V2
    // admission and the no-companion legacy path are deliberately unchanged.
    auto setup=runtime.acquirePreRunSetup();if(!setup)return BackendInstallStatusV1::runtime_rejected;
    return backend_detail::install(runtime,{a.pcm,std::move(registration.owner)},b,a.render_admitted,capture);
}
BackendStatusV1 backendStatusV1() noexcept {
    using namespace backend_detail;
    BackendStatusV1 out;std::shared_ptr<Binding> binding;Mode mode;
    {std::lock_guard<std::mutex> lock(registry.mutex);mode=registry.mode;if(mode==Mode::native)binding=registry.binding.lock();}
    if(mode==Mode::unselected)return out;
    if(mode==Mode::legacy){out.selection=BackendSelectionV1::legacy;return out;}
    if(!binding){out.selection=BackendSelectionV1::native_expired;return out;}
    {std::lock_guard<std::mutex> lock(binding->mutex);
        out.selection=binding->joined?BackendSelectionV1::native_joined:binding->accepting?BackendSelectionV1::native_running:BackendSelectionV1::native_stopping;
        out.capabilities=binding->registration.api.capabilities;out.active_calls=binding->calls;
        out.runtime_worker_registered=true;out.shutdown_called=binding->shutdown_done;
    }
    return out;
}
} // namespace ps2_cri_audio
