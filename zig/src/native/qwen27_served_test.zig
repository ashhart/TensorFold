//! Reply-cache unit tests extracted from qwen27_served.zig.
const served = @import("qwen27_served.zig");
const reply = @import("qwen27_reply.zig");
const slot_state = @import("qwen27_slots.zig");

test "qwen27 reply cache: warm work preserves both client histories within rounded budgets" {
    try @import("qwen27_reply_cache_test.zig").exercise(reply.keepEnd, slot_state.opening);
}

test "qwen27 reply cache: three reasoning-free turns resume with a full 16 GiB cache" {
    try @import("qwen27_reply_cache_test.zig").fullCache(reply.keepEnd, slot_state.opening);
}

test "a reply's end is born with its request's prompt, and remote only with TF_PREFILL_KEEP" {
    try @import("qwen27_reply_cache_test.zig").born(served.keepEnd);
}

test "qwen27 reply cache: multimodal reply-end reuse, replacement/removal miss and salt isolation" {
    try @import("qwen27_reply_cache_test.zig").multimodal(reply.keepEnd);
}
