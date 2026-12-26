// Compiles only where a compiler and its flags lay out version 1 of the ABI as every binding expects.
#include "tensorfold.h"

#define CHECK(name, truth) typedef char check_##name[(truth) ? 1 : -1]
#define FIELD(struct_type, type, name, at) \
    CHECK(struct_type##_##name, \
        offsetof(struct_type, name) == (at) && sizeof(((struct_type *)0)->name) == sizeof(type))

CHECK(version, TENSORFOLD_ABI_VERSION == 1);
CHECK(OK, TENSORFOLD_OK == 0);
CHECK(NO_ENGINE, TENSORFOLD_NO_ENGINE == -1);
CHECK(NO_MEMORY, TENSORFOLD_NO_MEMORY == -2);
CHECK(TOKENIZER_FAILED, TENSORFOLD_TOKENIZER_FAILED == -3);
CHECK(ENGINE_FAILED, TENSORFOLD_ENGINE_FAILED == -4);
CHECK(NO_PROMPT, TENSORFOLD_NO_PROMPT == -5);
CHECK(TOO_LONG, TENSORFOLD_TOO_LONG == -6);
CHECK(BAD_IMAGE, TENSORFOLD_BAD_IMAGE == -7);
CHECK(BAD_OPTION, TENSORFOLD_BAD_OPTION == -8);
CHECK(NO_VISION, TENSORFOLD_NO_VISION == -10);

struct options_alignment { char first; TensorfoldOptions second; };
CHECK(options_alignment, offsetof(struct options_alignment, second) == 8);
CHECK(TensorfoldOptions, sizeof(TensorfoldOptions) == 56);
FIELD(TensorfoldOptions, uint32_t, max_tokens, 0);
FIELD(TensorfoldOptions, float, temperature, 4);
FIELD(TensorfoldOptions, float, top_p, 8);
FIELD(TensorfoldOptions, uint32_t, top_k, 12);
FIELD(TensorfoldOptions, float, min_p, 16);
FIELD(TensorfoldOptions, uint64_t, seed, 24);
FIELD(TensorfoldOptions, uint8_t, enable_thinking, 32);
FIELD(TensorfoldOptions, uint8_t, use_chat_template, 33);
FIELD(TensorfoldOptions, uint8_t, stop_on_eos, 34);
FIELD(TensorfoldOptions, uint8_t, _pad, 35);
FIELD(TensorfoldOptions, float, repetition_penalty, 36);
FIELD(TensorfoldOptions, float, frequency_penalty, 40);
FIELD(TensorfoldOptions, float, presence_penalty, 44);
FIELD(TensorfoldOptions, uint32_t, _reserved, 48);

struct stats_alignment { char first; TensorfoldStats second; };
CHECK(stats_alignment, offsetof(struct stats_alignment, second) == 8);
CHECK(TensorfoldStats, sizeof(TensorfoldStats) == 56);
FIELD(TensorfoldStats, uint32_t, prompt_tokens, 0);
FIELD(TensorfoldStats, uint32_t, completion_tokens, 4);
FIELD(TensorfoldStats, uint32_t, rounds, 8);
FIELD(TensorfoldStats, uint32_t, drafts_accepted, 12);
FIELD(TensorfoldStats, uint32_t, drafts_proposed, 16);
FIELD(TensorfoldStats, uint32_t, cached_tokens, 20);
FIELD(TensorfoldStats, double, prefill_ms, 24);
FIELD(TensorfoldStats, double, decode_ms, 32);
FIELD(TensorfoldStats, double, total_ms, 40);
FIELD(TensorfoldStats, double, tok_per_sec, 48);

// A second declaration of another type is an error, so each of these repeats the header's.
extern TensorfoldTokenCallback tensorfold_check_callback;
extern uint8_t (*tensorfold_check_callback)(void *, uint32_t, const char *, size_t);
uint32_t tensorfold_abi_version(void);
const char *tensorfold_version(void);
const char *tensorfold_backend(void);
const char *tensorfold_error_text(int32_t);
TensorfoldEngine *tensorfold_open(const char *, const char *, uint32_t, const char **);
void tensorfold_close(TensorfoldEngine *);
const char *tensorfold_device_name(TensorfoldEngine *);
const char *tensorfold_arch_name(TensorfoldEngine *);
uint8_t tensorfold_has_vision(TensorfoldEngine *);
int32_t tensorfold_generate(
    TensorfoldEngine *,
    const char *,
    size_t,
    const char *const *,
    uint32_t,
    const TensorfoldOptions *,
    TensorfoldTokenCallback,
    void *,
    TensorfoldStats *
);
