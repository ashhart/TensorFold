//! ERNIE 5.5's chat template, served when the checkpoint ships none (the release ships encoding_ernie.py instead).
pub const model_type = "ernie5_5_moe";
pub const source = @embedFile("chat_template.jinja");
/// Chats and their text as the release's encoding_ernie.py renders them (records' gen_cases.py wrote them).
pub const cases = @embedFile("fixtures/chat_cases.json");
/// The release's tokenizer cut small, and chats with the ids its tokenizer gave them (template_test.zig's).
pub const mini_tokenizer = @embedFile("fixtures/mini_tokenizer.json");
pub const mini_cases = @embedFile("fixtures/mini_cases.json");
