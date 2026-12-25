// TensorFold C ABI, exported by libmlxtf (Metal) and libvulkantf (Vulkan). Usage rules: bindings/README.md.
#ifndef TENSORFOLD_H
#define TENSORFOLD_H

#include <stddef.h>
#include <stdint.h>

// Compare with tensorfold_abi_version() before any other call. It changes when a struct or a function here does.
#define TENSORFOLD_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TensorfoldEngine TensorfoldEngine;

// What tensorfold_generate returns; tensorfold_error_text() words each one.
enum {
    TENSORFOLD_OK = 0,
    TENSORFOLD_NO_ENGINE = -1,
    TENSORFOLD_NO_MEMORY = -2,
    TENSORFOLD_TOKENIZER_FAILED = -3,
    TENSORFOLD_ENGINE_FAILED = -4,
    TENSORFOLD_NO_PROMPT = -5,
    TENSORFOLD_TOO_LONG = -6,
    TENSORFOLD_BAD_IMAGE = -7,
    TENSORFOLD_BAD_OPTION = -8,
    TENSORFOLD_NO_VISION = -10
};

// Start from TENSORFOLD_OPTIONS_DEFAULT. A zeroed struct is refused: top_p and repetition_penalty must be above 0.
typedef struct TensorfoldOptions {
    uint32_t max_tokens;
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint64_t seed;
    uint8_t enable_thinking;
    uint8_t use_chat_template;
    uint8_t stop_on_eos;
    uint8_t _pad;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    uint32_t _reserved;
} TensorfoldOptions;

// Greedy, up to 256 tokens, the prompt as given. A NULL options pointer means the same.
#define TENSORFOLD_OPTIONS_DEFAULT { 256, 0.0f, 1.0f, 0, 0.0f, 42, 0, 0, 1, 0, 1.0f, 0.0f, 0.0f, 0 }

// completion_tokens counts the tokens given to on_token; the times and rates cover all the engine's work.
typedef struct TensorfoldStats {
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    uint32_t rounds;
    uint32_t drafts_accepted;
    uint32_t drafts_proposed;
    uint32_t cached_tokens;
    double prefill_ms;
    double decode_ms;
    double total_ms;
    double tok_per_sec;
} TensorfoldStats;

// Return 0 to end the reply. Copy utf8 before returning: it has no final NUL and may hold part of a character.
typedef uint8_t (*TensorfoldTokenCallback)(void *user_data, uint32_t token_id, const char *utf8, size_t utf8_len);

uint32_t tensorfold_abi_version(void);
const char *tensorfold_version(void);

// "metal" or "vulkan".
const char *tensorfold_backend(void);
const char *tensorfold_error_text(int32_t code);

// max_context 0 means 8192; draft_path may be NULL. On failure returns NULL and sets *error to a static name.
TensorfoldEngine *tensorfold_open(
    const char *model_path,
    const char *draft_path,
    uint32_t max_context,
    const char **error
);

// NULL is ignored. No other call may be using the engine.
void tensorfold_close(TensorfoldEngine *engine);

const char *tensorfold_device_name(TensorfoldEngine *engine);
const char *tensorfold_arch_name(TensorfoldEngine *engine);
uint8_t tensorfold_has_vision(TensorfoldEngine *engine);

// Calls on_token on this thread, in order, before it returns. One call at a time per engine; at most 64 images.
int32_t tensorfold_generate(
    TensorfoldEngine *engine,
    const char *prompt,
    size_t prompt_len,
    const char *const *image_paths,
    uint32_t num_images,
    const TensorfoldOptions *options,
    TensorfoldTokenCallback on_token,
    void *user_data,
    TensorfoldStats *stats
);

typedef char tensorfold_options_size_check[sizeof(TensorfoldOptions) == 56 ? 1 : -1];
typedef char tensorfold_stats_size_check[sizeof(TensorfoldStats) == 56 ? 1 : -1];

#ifdef __cplusplus
}
#endif

#endif
