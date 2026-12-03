//! AGX Thor (sm_110, unified memory): pre-touch pass scratch at load instead of on the first prompt.
//! Zero-fills every scratch buffer except the uploaded RoPE table once on compute capability 11.0;
//! any other GPU or TF_THOR_TOUCH=0 leaves the buffers untouched (bit-identical behavior).
const std = @import("std");
const cuda = @import("cuda");

pub const capability: u32 = 110;
pub const touch_env = "TF_THOR_TOUCH";

pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub fn touch(d: *const cuda.Driver, stream: cuda.Stream, bufs: []const cuda.DeviceBuffer, keep: u64) !void {
    if ((try d.capability(0)) != capability) return;
    if (!wanted(if (std.c.getenv(touch_env)) |v| std.mem.span(v) else null)) return;
    var bytes: usize = 0;
    for (bufs) |b| if (b.ptr != keep) {
        try b.fill8(0, stream.handle);
        bytes += b.len;
    };
    try stream.synchronize();
    std.log.info("thor: pass scratch touched at load ({d} MiB; {s}=0 leaves it to the first prompt)", .{ bytes >> 20, touch_env });
}

test "TF_THOR_TOUCH: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}
