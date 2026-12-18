//! Memory-affecting Metal plan flags, with the same defaults as serve.
const std = @import("std");
pub const Start = struct {
    context: ?i64 = null,
    lanes: u32 = 8,
    lanes_fixed: bool = false,
    parallel_named: bool = false,
    prompt_cache_gib: ?f64 = null,
    pub fn parse(s: *Start, flag: []const u8, value: []const u8) bool {
        if (std.mem.eql(u8, flag, "--context")) {
            const n = std.fmt.parseInt(i64, value, 10) catch return false;
            if (n < 0) return false;
            s.context = n;
        } else if (std.mem.eql(u8, flag, "--parallel")) {
            s.parallel_named = true;
            switch (@import("core").parallel.parse(value) orelse return false) {
                .auto => {
                    s.lanes = 8;
                    s.lanes_fixed = false;
                },
                .fixed => |n| {
                    if (n > 128) return false; // Qwen4 Metal's ceiling
                    s.lanes = n;
                    s.lanes_fixed = true;
                },
            }
        } else if (std.mem.eql(u8, flag, "--prompt-cache-gib")) {
            const g = std.fmt.parseFloat(f64, value) catch return false;
            if (!std.math.isFinite(g) or g < 0 or g >= 0x1p34) return false;
            s.prompt_cache_gib = g;
        } else return false;
        return true;
    }
};
