/* Doosha: portable, zero-dependency 48 kHz neural TTS engine in C.
 * Works on ARM64 (NEON), x86_64 (SSE/AVX), RISC-V, WebAssembly, Linux, macOS, Windows. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DOOSHA_SAMPLE_RATE 48000

typedef struct Doosha Doosha;

/* Streaming audio callback: receives int16 mono PCM at 48 kHz. Return 0 to continue, non-zero to stop. */
typedef int (*doosha_audio_cb)(const int16_t *pcm, int num_samples, void *userdata);

/* Load from file paths (model.bin + tokens.txt). Returns NULL on error. */
Doosha *doosha_open(const char *model_path, const char *tokens_path);

/* Load from memory buffers. Buffers may be freed after this call returns. */
Doosha *doosha_open_mem(const void *model_buf, size_t model_len, const char *tokens_txt, size_t tokens_len);

/* Swap the voice prompt at runtime from a .voice (DV01) file or buffer. Returns 1 on success, 0 on error. */
int doosha_set_voice(Doosha *d, const char *voice_path);
int doosha_set_voice_mem(Doosha *d, const void *buf, size_t len);

/* Set FlowLM sampling temperature (default 0.50; clamped to [0.05, 1.50]). */
void doosha_set_temp(Doosha *d, float temp);

/* Reset cross-sentence KV context back to the voice prompt. */
void doosha_reset(Doosha *d);

/* Synthesize text (UTF-8) and stream 48 kHz int16 PCM chunks to cb.
 * seed = 0 uses an internal counter. Returns total samples generated, or -1 on error. */
int64_t doosha_say(Doosha *d, const char *text, uint64_t seed, doosha_audio_cb cb, void *userdata);

/* Free all resources. */
void doosha_close(Doosha *d);

#ifdef __cplusplus
}
#endif
