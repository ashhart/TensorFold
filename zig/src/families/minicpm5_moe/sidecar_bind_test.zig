//! A real TFQ v6 sidecar (container, scales, words and XXH64) bound at a 128-wide MiniCPM5 geometry, and its faults.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");
const sidecars = @import("sidecars.zig");
const synthetic = @import("synthetic.zig");
const format = @import("tfq3_format").tfq6;

const rate_x2: u32 = 9;

fn geometry() cfg.Config {
    var c = synthetic.tiny();
    c.hidden = 128;
    c.moe_inter = 128;
    c.experts = 2;
    c.top_k = 1;
    return c;
}

const Spec = struct { name: []const u8, rows: u32, cols: u32 };

/// A valid shard of `specs`: finite scales of one, deterministic words, every tensor's XXH64 filled in.
fn shard(a: std.mem.Allocator, specs: []const Spec) ![]u8 {
    var words: u64 = 0;
    var scales: u64 = 0;
    for (specs) |s| {
        words += try format.tensorU32Words(s.rows, s.cols, rate_x2);
        scales += format.matScales(s.rows, s.cols);
    }
    const off_scales = format.align_16k;
    const off_weights = format.alignUp16k(off_scales + scales * 2);
    const bytes = try a.alloc(u8, @intCast(format.alignUp16k(off_weights + words * 4)));
    @memset(bytes, 0);
    const h: format.Tfp6Header = .{ .magic = format.magic_tfp6, .version = format.format_version, .num_tensors = @intCast(specs.len), .flags = 0, .off_meta = 64, .off_scales = off_scales, .off_su_sv = off_weights, .off_weights = off_weights, .total_scale_halfs = scales, .total_weight_words = words };
    @memcpy(bytes[0..64], std.mem.asBytes(&h));
    var w: u64 = 0;
    var sc: u32 = 0;
    for (specs, 0..) |s, i| {
        var m = std.mem.zeroes(format.Tfp6TensorMeta);
        @memcpy(m.name[0..s.name.len], s.name);
        m.r = s.rows;
        m.c = s.cols;
        m.rate_x2 = rate_x2;
        m.sc_off = sc;
        m.su_off = format.no_vec;
        m.sv_off = format.no_vec;
        m.word_off = w;
        m.word_count = try format.tensorU32Words(s.rows, s.cols, rate_x2);
        const body = bytes[@intCast(off_weights + w * 4)..][0..@intCast(m.word_count * 4)];
        for (body, 0..) |*b, j| b.* = @truncate(j *% 131 +% i);
        m.weight_xxh64 = std.hash.XxHash64.hash(0, body);
        for (0..@intCast(format.matScales(s.rows, s.cols))) |j| std.mem.writeInt(u16, bytes[@intCast(off_scales + (sc + j) * 2)..][0..2], 0x3c00, .little);
        @memcpy(bytes[64 + i * 128 ..][0..128], std.mem.asBytes(&m));
        w += m.word_count;
        sc += @intCast(format.matScales(s.rows, s.cols));
    }
    return bytes;
}

fn specsFor(a: std.mem.Allocator, c: cfg.Config, inter_override: ?u32) ![]Spec {
    var out: std.ArrayList(Spec) = .empty;
    for (0..c.experts + 1) |e| {
        const prefix = if (e == c.experts) "shared" else try std.fmt.allocPrint(a, "e{d:0>3}", .{e});
        const inter = if (e == 1) inter_override orelse c.moe_inter else c.moe_inter;
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.gate", .{prefix}), .rows = inter, .cols = c.hidden });
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.up", .{prefix}), .rows = inter, .cols = c.hidden });
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.down", .{prefix}), .rows = c.hidden, .cols = inter });
    }
    return out.items;
}

test "sidecar bind: every routed eNNN and the shared slot bind at the config's widths, and admission's header check agrees" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = geometry();
    const bytes = try shard(a, try specsFor(a, c, null));
    const layer = try sidecars.bind(a, bytes, c);
    try std.testing.expectEqual(@as(usize, 2), layer.routed.len);
    try std.testing.expectEqualStrings("e001.down", layer.routed[1].down.nameSlice());
    try std.testing.expectEqualStrings("shared.up", layer.shared.?.up.nameSlice());
    const h = std.mem.bytesToValue(format.Tfp6Header, bytes[0..64]);
    try std.testing.expectEqual(names.sidecarTensors(c), h.num_tensors);
    try std.testing.expect(sidecars.fits(h, bytes.len));
    try std.testing.expect(!sidecars.fits(h, h.off_weights + h.total_weight_words * 4 - 1));
}

test "sidecar bind: a flipped word, a wrong width, a missing shared slot and an extra expert are refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = geometry();
    const flipped = try shard(a, try specsFor(a, c, null));
    const h = std.mem.bytesToValue(format.Tfp6Header, flipped[0..64]);
    flipped[@intCast(h.off_weights)] ^= 1;
    try std.testing.expectError(error.Tfq6ChecksumMismatch, sidecars.bind(a, flipped, c));
    try std.testing.expectError(error.InvalidTfq6Geometry, sidecars.bind(a, try shard(a, try specsFor(a, c, 256)), c));
    const no_shared = try specsFor(a, c, null);
    try std.testing.expectError(error.InvalidTfq6ExpertCount, sidecars.bind(a, try shard(a, no_shared[0 .. no_shared.len - 3]), c));
    var three = c;
    three.experts = 3;
    try std.testing.expectError(error.InvalidTfq6ExpertCount, sidecars.bind(a, try shard(a, try specsFor(a, c, null)), three));
}
