// Prints a reply as it is written: example MODEL PROMPT. Build and link lines are in bindings/README.md.
#include "tensorfold.h"

#include <stdio.h>
#include <string.h>

// Ends the reply when the output is gone, for example a closed pipe.
static uint8_t print_token(void *user_data, uint32_t token_id, const char *utf8, size_t utf8_len) {
    FILE *out = user_data;
    (void)token_id;
    return fwrite(utf8, 1, utf8_len, out) == utf8_len && fflush(out) == 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL PROMPT\n", argv[0]);
        return 2;
    }
    if (tensorfold_abi_version() != TENSORFOLD_ABI_VERSION) {
        fprintf(stderr, "the library speaks another version of tensorfold.h\n");
        return 1;
    }
    const char *error = NULL;
    TensorfoldEngine *engine = tensorfold_open(argv[1], NULL, 0, &error);
    if (engine == NULL) {
        fprintf(stderr, "could not open %s: %s\n", argv[1], error);
        return 1;
    }
    fprintf(stderr, "%s on %s\n", tensorfold_arch_name(engine), tensorfold_device_name(engine));

    TensorfoldOptions options = TENSORFOLD_OPTIONS_DEFAULT;
    options.use_chat_template = 1;
    TensorfoldStats stats;
    int32_t code = tensorfold_generate(
        engine, argv[2], strlen(argv[2]), NULL, 0, &options, print_token, stdout, &stats
    );
    tensorfold_close(engine);
    if (code != TENSORFOLD_OK) {
        fprintf(stderr, "\n%s\n", tensorfold_error_text(code));
        return 1;
    }
    fprintf(stderr, "\n%u tokens, %.1f tokens/s\n", (unsigned)stats.completion_tokens, stats.tok_per_sec);
    return ferror(stdout) ? 1 : 0;
}
