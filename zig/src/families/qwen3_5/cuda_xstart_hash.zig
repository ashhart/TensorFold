//! TF_X_START_HASH: hashes of the loaded weights, the proof that a load switch moved the same bytes.
const std = @import("std");
const cuda = @import("cuda");

/// Device bytes [ptr, ptr + len) read back through a pinned buffer and hashed (xxh3-64); one line on stderr.
pub fn device(d: *const cuda.Driver, what: []const u8, ptr: u64, len: usize) !void {
    try d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize");
    var buf = try cuda.HostBuffer.alloc(d, 256 << 20);
    defer buf.free();
    var h = std.hash.XxHash3.init(0);
    var at: usize = 0;
    while (at < len) {
        const n = @min(len - at, buf.bytes.len);
        try d.check(d.api.cuMemcpyDtoH_v2(buf.bytes.ptr, ptr + at, n), "cuMemcpyDtoH");
        h.update(buf.bytes[0..n]);
        at += n;
    }
    std.debug.print("[x-start] hash {s}: {d} bytes xxh3 {x:0>16}\n", .{ what, len, h.final() });
}

/// Host bytes hashed the same way, `a` then `b`.
pub fn host(what: []const u8, a: []const u8, b: []const u8) void {
    var h = std.hash.XxHash3.init(0);
    h.update(a);
    h.update(b);
    std.debug.print("[x-start] hash {s}: {d} bytes xxh3 {x:0>16}\n", .{ what, a.len + b.len, h.final() });
}
