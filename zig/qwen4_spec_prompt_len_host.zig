//! Host root for Qwen4 drafts after prompts of 1 + K tokens, in Debug and ReleaseSafe.
test {
    _ = @import("src/families/qwen4/spec_prompt_len_test.zig");
}
