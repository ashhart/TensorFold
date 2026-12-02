//! A start that doubles every forward (a verify mode, a planted fault) must not define a cost table.
const std = @import("std");
const sys = @import("sys");

/// The switches whose run doubles the work: a verify mode's reference kernel, or a fault's second, flipped forward.
pub const names = [_][:0]const u8{
    "TF_QWEN_PROMPT_SPLITK_VERIFY",
    "TF_QWEN_LAZY_SAVE_VERIFY",
    "TF_FLASHNEXT_VERIFY_HOST_LOGITS",
};

/// Whether this process is a control run, so a timed table would price the copy and not the path.
pub fn active() bool {
    inline for (names) |name| {
        if (sys.environment.read(bool, name, false) catch false) return true;
    }
    return false;
}

test "a control switch is read as the engine reads its flags" {
    try std.testing.expectEqual(@as(usize, 3), names.len);
    try std.testing.expectEqual(@as(?u64, 1), try sys.environment.parse("TF_QWEN_PROMPT_SPLITK_VERIFY", "1"));
}
