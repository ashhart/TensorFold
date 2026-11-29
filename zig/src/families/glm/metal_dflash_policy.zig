//! GLM's DFlash2 hand-over policy on Metal: which streams draft with DFlash2 and which with the MTP head.
const std = @import("std");

/// Prompts past this length draft with the MTP head instead.
pub const default_max_ctx = 32768;

/// TF_GLM_DFLASH_MAX_CTX, read once at load: prompts past it draft with the MTP head (0: no cap).
pub fn maxCtx() !u64 {
    return @import("sys").environment.read(u64, "TF_GLM_DFLASH_MAX_CTX", default_max_ctx);
}

/// Which streams DFlash2 drafts for: prompts within `max_ctx`; longer prompts use the MTP head.
pub const Policy = struct {
    max_ctx: u64 = default_max_ctx,

    pub fn ok(p: Policy, len: u64) bool {
        return p.max_ctx == 0 or len <= p.max_ctx;
    }
};

test "TF_GLM_DFLASH_MAX_CTX: unset keeps 32768, 0 caps nothing, junk is refused by name" {
    const t = std.testing;
    const env = @import("sys").environment;
    try t.expectEqual(default_max_ctx, try env.value(u64, "TF_GLM_DFLASH_MAX_CTX", null, default_max_ctx));
    try t.expectEqual(default_max_ctx, try env.value(u64, "TF_GLM_DFLASH_MAX_CTX", "  ", default_max_ctx));
    try t.expectEqual(@as(u64, 0), try env.value(u64, "TF_GLM_DFLASH_MAX_CTX", "0", default_max_ctx));
    try t.expectError(error.InvalidEnvironment, env.value(u64, "TF_GLM_DFLASH_MAX_CTX", "abc", default_max_ctx));
    try t.expect((Policy{ .max_ctx = 0 }).ok(1_000_000)); // 0 drafts DFlash2 at every length
    try t.expect((Policy{}).ok(default_max_ctx));
    try t.expect(!(Policy{}).ok(default_max_ctx + 1));
}
