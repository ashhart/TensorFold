// The functions of tensorfold.h with a script for a model, so tests of a binding need no GPU.
#include "tensorfold.h"

#include <inttypes.h>
#include <stdio.h>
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

static int is(const char *prompt, size_t prompt_len, const char *word) {
    return prompt_len == strlen(word) && memcmp(prompt, word, prompt_len) == 0;
}

// Every option in the header's order, as this compiler reads them.
static size_t print_options(const TensorfoldOptions *o, char *out, size_t size) {
    const int len = snprintf(
        out, size, "%" PRIu32 " %g %g %" PRIu32 " %g %" PRIu64 " %d %d %d %d %g %g %g %" PRIu32,
        o->max_tokens, o->temperature, o->top_p, o->top_k, o->min_p, o->seed,
        o->enable_thinking, o->use_chat_template, o->stop_on_eos, o->_pad,
        o->repetition_penalty, o->frequency_penalty, o->presence_penalty, o->_reserved
    );
    return len > 0 && (size_t)len < size ? (size_t)len : 0;
}

// "fail" fails after two tokens, "forever" repeats the script until a stop, and "options" prints the options.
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
    // It can read one image, and has no vision encoder for it.
    for (uint32_t i = 0; image_paths != NULL && i < num_images; i++) {
        if (strcmp(image_paths[i], "/image.png") != 0) return TENSORFOLD_BAD_IMAGE;
    }
    if (image_paths != NULL && num_images > 0) return TENSORFOLD_NO_VISION;

    char text[256];
    const Piece report = { 1, text, print_options(options, text, sizeof text) };
    const int reports = is(prompt, prompt_len, "options");
    const int fails = is(prompt, prompt_len, "fail");
    const int endless = is(prompt, prompt_len, "forever");
    const Piece *pieces = reports ? &report : script;
    const size_t count = reports ? 1 : sizeof script / sizeof script[0];
    uint32_t delivered = 0;
    while ((endless || delivered < count) && delivered < options->max_tokens) {
        if (fails && delivered == 2) return TENSORFOLD_ENGINE_FAILED;
        const Piece *piece = &pieces[delivered++ % count];
        char scratch[sizeof text];  // wiped after the call, as a binding must have copied it
        memcpy(scratch, piece->bytes, piece->len);
        const uint8_t more = on_token == NULL || on_token(user_data, piece->token_id, scratch, piece->len);
        memset(scratch, 'X', sizeof scratch);
        if (!more) break;
    }
    engine->generated += delivered;
    if (stats != NULL) {
        *stats = (TensorfoldStats){ (uint32_t)prompt_len, delivered, 3, 4, 5, 6, 7.5, 8.5, 9.5, 250.25 };
    }
    return TENSORFOLD_OK;
}
