#pragma once
#include <cstdint>
#include <cstddef>
class PS2Runtime;
namespace ps2_cri_audio {
// Only explicit runtime initialization may reset unselected legacy state without
// selecting it. False requires the caller to use ordinary public reset().
bool resetBeforeRuntimeRun(PS2Runtime& runtime) noexcept;
// Shared host stream also clocks bank voices before the first CRI PCM arrives.
void ensureHostOutput();
// Planar signed 16-bit PCM. Keys are opaque SJRMT stream handles.
bool queue(uint32_t key, const uint8_t* bytes, uint32_t length, uint64_t& endByte);
void configure(uint32_t voice, uint32_t left, uint32_t right, uint32_t channels,
               uint32_t frequency, uint32_t volume, bool playing);
uint64_t consumed(uint32_t key);
// Device callback supplies exact frame requests; a zero-frame call selects
// that clock for deterministic headless playback checks as well.
void render(float* stereo, unsigned frames);
void discard(uint32_t key);
void drain(uint32_t voice);
// The game paused this voice mid-stream: stop it now, keep its queued PCM for the resume,
// and do not drain it when the PS2RNA stop command arrives. paused=false: the game resumed
// the stream before that stop arrived.
void pauseNow(uint32_t voice, bool paused);
// Remove one destroyed RNA voice, including pending drain/playback state.
void release(uint32_t voice);
size_t queuedSamples(uint32_t key);
void reset();
void shutdown();
}
