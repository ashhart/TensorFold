//! State manifests name all prefix/part pages and the exact family state needed at a page edge.
const std = @import("std");
pub const Ref = extern struct { name: [32]u8, bytes: u64 };
pub const Header = extern struct { prefix: u32, parts: u32, saved: u64, shared: u32, reserved: u32 = 0 };
pub const Part = extern struct { base: u32, count: u32, bytes: u64 };
pub const View = struct { header: Header, descriptors: []Part };
pub fn parse(a: std.mem.Allocator, bytes: []const u8, prefix: usize, parts: usize, legacy: bool, pages: usize, page_bytes: u64) !View {
    if (bytes.len < @sizeOf(Header)) return error.Corrupt;
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    if (h.prefix != prefix or h.parts != parts or h.reserved != 0 or h.shared > 1 or (!legacy and h.saved != 0)) return error.Corrupt;
    const start = try std.math.add(usize, @sizeOf(Header), try std.math.mul(usize, parts, @sizeOf(Part)));
    if (start != bytes.len) return error.Corrupt;
    const ps = try a.alloc(Part, parts);
    errdefer a.free(ps);
    var n = prefix;
    for (ps, 0..) |*p, i| {
        const off = @sizeOf(Header) + i * @sizeOf(Part);
        p.* = std.mem.bytesToValue(Part, bytes[off..][0..@sizeOf(Part)]);
        if (p.bytes > try std.math.mul(u64, p.count, page_bytes)) return error.Corrupt;
        n = try std.math.add(usize, n, p.count);
    }
    if (n != pages) return error.Corrupt;
    return .{ .header = h, .descriptors = ps };
}
