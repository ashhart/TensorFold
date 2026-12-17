const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Options = struct {
    version: u32 = 3,
    spec: u32 = 3,
    alignment: u32 = 32,
    mode: []const u8 = "project",
    rank: u32 = 1,
    hook: ?[]const u8 = "residual_stream_post_layer",
    alpha: f32 = 1,
    ids: [2]u32 = .{ 7, 2 },
    vectors: [2][4]f32 = .{ .{ 0.5, -0.5, 0.5, -0.5 }, .{ 1, -0.0, 0, 0 } },
    overlap: bool = false,
    reverse_offsets: bool = false,
    hash: bool = true,
    corrupt_hash: bool = false,
    duplicate_key: bool = false,
    extra_array: bool = false,
};

const Writer = struct {
    allocator: Allocator,
    bytes: std.ArrayList(u8) = .empty,

    fn uint(w: *Writer, comptime T: type, value: T) !void {
        var raw: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &raw, value, .little);
        try w.bytes.appendSlice(w.allocator, &raw);
    }

    fn string(w: *Writer, value: []const u8) !void {
        try w.uint(u64, value.len);
        try w.bytes.appendSlice(w.allocator, value);
    }

    fn number(w: *Writer, key: []const u8, kind: u32, value: u32) !void {
        try w.string(key);
        try w.uint(u32, kind);
        try w.uint(u32, value);
    }

    fn text(w: *Writer, key: []const u8, value: []const u8) !void {
        try w.string(key);
        try w.uint(u32, 8);
        try w.string(value);
    }
};

pub fn make(allocator: Allocator, o: Options) ![]u8 {
    var w: Writer = .{ .allocator = allocator };
    errdefer w.bytes.deinit(allocator);
    try w.bytes.appendSlice(allocator, "GGUF");
    try w.uint(u32, o.version);
    try w.uint(u64, 2);
    try w.uint(u64, 6 + @as(u64, @intFromBool(o.hook != null)) + @intFromBool(o.hash) +
        @intFromBool(o.duplicate_key) + @intFromBool(o.extra_array));
    try w.number("general.alignment", 4, o.alignment);
    try w.number("glp_steer.spec_version", 4, o.spec);
    try w.text("glp_steer.mode", o.mode);
    try w.number("glp_steer.rank", 4, o.rank);
    try w.number("glp_steer.alpha", 6, @bitCast(o.alpha));
    try w.text("general.name", "original synthetic steering fixture");
    if (o.hook) |hook| try w.text("glp_steer.hook_point", hook);
    var raw: [2][16]u8 = undefined;
    for (o.vectors, 0..) |vector, i| for (vector, 0..) |x, j| {
        std.mem.writeInt(u32, raw[i][j * 4 ..][0..4], @bitCast(x), .little);
    };
    if (o.hash) {
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        const first: usize = if (o.ids[0] < o.ids[1]) 0 else 1;
        hash.update(&raw[first]);
        hash.update(&raw[1 - first]);
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        if (o.corrupt_hash) digest[0] ^= 1;
        const hex = std.fmt.bytesToHex(digest, .lower);
        try w.text("glp_steer.content_sha256", &hex);
    }
    if (o.duplicate_key) try w.number("glp_steer.rank", 4, 1);
    if (o.extra_array) {
        try w.string("general.tags");
        try w.uint(u32, 9);
        try w.uint(u32, 8);
        try w.uint(u64, 2);
        try w.string("synthetic");
        try w.string("host");
    }
    const alignment: usize = if (o.alignment > 0 and o.alignment <= 65536 and
        std.math.isPowerOfTwo(o.alignment)) o.alignment else 32;
    const stride = std.mem.alignForward(usize, 16, alignment);
    for (o.ids, 0..) |id, i| {
        var name: [32]u8 = undefined;
        try w.string(try std.fmt.bufPrint(&name, "direction.{d}", .{id}));
        try w.uint(u32, 1);
        try w.uint(u64, 4);
        try w.uint(u32, 0);
        const slot = if (o.reverse_offsets) 1 - i else i;
        try w.uint(u64, if (o.overlap) 0 else slot * stride);
    }
    const start = std.mem.alignForward(usize, w.bytes.items.len, alignment);
    try w.bytes.appendNTimes(allocator, 0, start - w.bytes.items.len + stride + 16);
    for (raw, 0..) |vector, i| {
        const slot = if (o.reverse_offsets) 1 - i else i;
        @memcpy(w.bytes.items[start + slot * stride ..][0..16], &vector);
    }
    return w.bytes.toOwnedSlice(allocator);
}
