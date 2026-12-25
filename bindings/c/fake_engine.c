// The functions of tensorfold.h with a script for a model, so tests of a binding need no GPU.
#include "tensorfold.h"

#include <string.h>

struct TensorfoldEngine {
    unsigned generated;
};

typedef struct Piece {
    uint32_t token_id;
    const char *bytes;
    size_t len;
} Piece;

#define PIECE(token_id, bytes) { token_id, bytes, sizeof(bytes) - 1 }

// A smiley split across two tokens, an empty piece, a NUL, and an accented letter split across the last two.
static const Piece script[] = {
    PIECE(101, "Hello"),
    PIECE(4294967295u, ", "),
    PIECE(7, "\xf0\x9f"),
    PIECE(8, "\x98\x80"),
    PIECE(9, ""),
    PIECE(10, "\0"),
    PIECE(11, " w\xc3"),
    PIECE(12, "\xb6rld"),
};

static TensorfoldEngine only_engine;

uint32_t tensorfold_abi_version(void) {
    return TENSORFOLD_ABI_VERSION;
}

const char *tensorfold_version(void) {
    return "9.9.9";
}

const char *tensorfold_backend(void) {
    return "fake";
}

const char *tensorfold_error_text(int32_t code) {
    return code == TENSORFOLD_ENGINE_FAILED ? "the engine failed" : "another failure";
}

// The path "/missing" does not open.
TensorfoldEngine *tensorfold_open(
    const char *model_path,
    const char *draft_path,
    uint32_t max_context,
    const char **error
) {
    (void)draft_path;
    (void)max_context;
    const int missing = model_path == NULL || strcmp(model_path, "/missing") == 0;
    if (error != NULL) *error = missing ? "FileNotFound" : NULL;
    return missing ? NULL : &only_engine;
}

void tensorfold_close(TensorfoldEngine *engine) {
    if (engine != NULL) engine->generated = 0;
}

const char *tensorfold_device_name(TensorfoldEngine *engine) {
    (void)engine;
    return "Fake GPU";
}

const char *tensorfold_arch_name(TensorfoldEngine *engine) {
    (void)engine;
    return "script";
}

uint8_t tensorfold_has_vision(TensorfoldEngine *engine) {
    (void)engine;
    return 0;
}

// The prompt "fail" fails after two tokens. Each piece is wiped after its call, as a binding must have copied it.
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
) {
    static const TensorfoldOptions defaults = TENSORFOLD_OPTIONS_DEFAULT;
    if (engine == NULL) return TENSORFOLD_NO_ENGINE;
    if (options == NULL) options = &defaults;
    if (!(options->top_p > 0 && options->top_p <= 1)) return TENSORFOLD_BAD_OPTION;
    if (prompt == NULL || prompt_len == 0) return TENSORFOLD_NO_PROMPT;
    if (image_paths != NULL && num_images > 0) return TENSORFOLD_NO_VISION;

    const int fails = prompt_len == 4 && memcmp(prompt, "fail", 4) == 0;
    uint32_t delivered = 0;
    while (delivered < sizeof script / sizeof script[0] && delivered < options->max_tokens) {
        if (fails && delivered == 2) return TENSORFOLD_ENGINE_FAILED;
        const Piece *piece = &script[delivered++];
        char scratch[8];
        memcpy(scratch, piece->bytes, piece->len);
        const uint8_t more = on_token == NULL || on_token(user_data, piece->token_id, scratch, piece->len);
        memset(scratch, 'X', sizeof scratch);
        if (!more) break;
    }
    engine->generated += delivered;
    if (stats != NULL) {
        memset(stats, 0, sizeof *stats);
        stats->prompt_tokens = (uint32_t)prompt_len;
        stats->completion_tokens = delivered;
        stats->tok_per_sec = 250.25;
    }
    return TENSORFOLD_OK;
}
