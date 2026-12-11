// C entry of libtfqwen4.a (zig/qwen4_app_lib.zig). Set TF_QWEN4_EXPERT_CACHE_MB (and any opt-in TF_QWEN4_* mode)
// in the environment (setenv) before the first call. Optional: TF_QWEN4_SYSTEM, a system message that heads every
// chat conversation (unset: none).
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct {
    double load_seconds, prefill_seconds, decode_seconds, decode_tokens_per_second;
    uint32_t generated;
    int32_t error_code;
    char error_name[64];
    // chat turns only: tokens prefilled this turn, tokens the stream holds after it, prefill rate
    uint32_t prompt_tokens, context_tokens;
    double prefill_tokens_per_second;
} TFQwen4Stats;
// Greedy decode of `max_new` tokens after `prompt`; returns 0 on success, else stats->error_name names the error.
// Loads the model on every call (the exactness check against the server's greedy reference).
int tf_qwen4_greedy(const char *model_dir, const uint32_t *prompt, size_t prompt_len, uint32_t *out, size_t max_new,
                    size_t context, TFQwen4Stats *stats);

// Chat session: the model and one stream of `context` tokens stay loaded until tf_qwen4_close. Not thread-safe:
// call one session from one thread (or a serial queue) at a time.
typedef struct TFQwen4Session TFQwen4Session;
// A complete UTF-8 piece of the reply (not NUL-terminated); return nonzero to stop the turn.
typedef int (*TFQwen4Piece)(void *user, const char *utf8, size_t len);
// Loads tokenizer.json, chat_template.jinja (or tokenizer-compat/chat_template.jinja) and the weights; NULL on
// failure (stats->error_name says why). stats->load_seconds is set.
TFQwen4Session *tf_qwen4_open(const char *model_dir, size_t context, TFQwen4Stats *stats);
// One turn: renders the conversation with the Qwen4 chat template (thinking off), prefills only the tokens the
// stream has not seen, and streams the reply through `piece` until <|im_end|>/EOS, `max_new` tokens or a nonzero
// return from `piece`. temperature <= 0 is greedy (else top-k 20, top-p 0.95). Returns 0 on success; on failure the
// user message is dropped and the next turn re-prefills the conversation (error "ContextFull": start a new chat).
int tf_qwen4_chat(TFQwen4Session *session, const char *text, size_t text_len, size_t max_new, float temperature,
                  TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// The result of the tool call the last reply asked for: the turn after that reply, streamed as tf_qwen4_chat streams. Do not call tf_qwen4_prime
// between the call and its result. Fails (error "Qwen4NoToolCall") when the last message is not a reply.
int tf_qwen4_tool_result(TFQwen4Session *session, const char *text, size_t text_len, size_t max_new,
                         float temperature, TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
// Optional, after tf_qwen4_open, tf_qwen4_reset or a turn: prefills what the next turn starts with whatever the user
// says (the system message TF_QWEN4_SYSTEM of a new conversation, the closing ids of the last reply, the opening of
// the user message), so that turn prefills only the user's message. Returns 0 on success, also when there was
// nothing to prefill (stats->prompt_tokens is then 0). Same thread rule as the other session calls.
int tf_qwen4_prime(TFQwen4Session *session, TFQwen4Stats *stats);
// Forgets the conversation; the model stays loaded. Returns 0 on success.
int tf_qwen4_reset(TFQwen4Session *session);
void tf_qwen4_close(TFQwen4Session *session);
// The 4-bit decode GEMV on this GPU, no model load: the lane-per-group kernels checked bit for bit against the
// 32-lane one, then a GEMV4 line per decode shape on stderr (each kernel's GPU time a dispatch, and variants with
// constant weights or only the reads, to show where the time goes). Returns 0 on success.
int tf_qwen4_gemv_bench(TFQwen4Stats *stats);
// The expert cache's flash read speed, no GPU work: QWEN4_FLASH lines on stderr. Returns 0 on success.
int tf_qwen4_flash_bench(const char *model_dir, TFQwen4Stats *stats);
