#pragma once

#include "ps2_syscalls.h"
namespace ps2_cri_audio {class SoundCall;class NativeSoundRamCallV1;}

namespace ps2_syscalls
{
    void SifStopModule(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifLoadModule(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    bool hleSignalSema(uint32_t semaId);
    void SifInitRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifBindRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifCallRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRegisterRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifCheckStatRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifSetRpcQueue(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRemoveRpcQueue(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void SifRemoveRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    // Explicit native-source adapter operation. Replays only muted voice
    // metadata in the actual RNA container order. Never consumes/queues PCM,
    // updates a progress clock or enables an original source. The subsequent
    // PCM order copy remains the authority for successfully registered routes.
    enum class RnaMetadataStatusV1 : uint32_t {
        ok, control_refused, unselected, invalid_metadata, playing_legacy, failed
    };
    struct RnaMetadataResultV1 {
        RnaMetadataStatusV1 status{RnaMetadataStatusV1::control_refused};
        uint32_t rows{}, requests{}, bad_handle{};
    };
    RnaMetadataResultV1 refreshMutedRnaMetadataV1(PS2Runtime*) noexcept;
    void noteDtxSifDmaTransfer(uint8_t *rdram, uint32_t srcAddr, uint32_t dstAddr, uint32_t sizeBytes);
    bool handleSoundDriverRpcService(uint8_t *rdram, PS2Runtime *runtime,
                                     uint32_t sid, uint32_t rpcNum,
                                     uint32_t sendBuf, uint32_t sendSize,
                                     uint32_t recvBuf, uint32_t recvSize,
                                     uint32_t &resultPtr,
                                     bool &signalNowaitCompletion);
    // True means the address overlaps the sound IOP arena; null ptr means invalid bounds.
    bool describeSoundDriverIopTransfer(PS2Runtime*,uint32_t,uint32_t,bool&);
    bool prepareSoundDriverStatusTransferCaptured(uint32_t,uint32_t,PS2Runtime*,ps2_cri_audio::NativeSoundRamCallV1&);
    bool resolveSoundDriverIopTransfer(PS2Runtime *runtime, uint32_t addr, uint32_t size, uint8_t *&ptr);
    void prepareSoundDriverStatusTransfer(uint8_t *rdram, uint32_t srcAddr, uint32_t size);
    void prepareSoundDriverStatusTransfer(uint8_t *rdram, uint32_t srcAddr, uint32_t size,PS2Runtime* runtime);
    void prepareSoundDriverStatusTransfer(uint8_t *rdram,uint32_t srcAddr,uint32_t size,PS2Runtime* runtime,const ps2_cri_audio::SoundCall& audio);
    void finalizeSoundDriverStatusTransfer(uint8_t *rdram, uint32_t srcAddr, uint32_t dstAddr, uint32_t size);
    void sceSifCallRpc(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceSifSendCmd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
    void sceRpcGetPacket(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime);
}
