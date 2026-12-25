//! A small routed Qwen4 pack for device gates: numeric dense tensors beside random TFP6 expert sidecars.
const std = @import("std");
const cfg = @import("config.zig");
const format = @import("core").tfq6_format;
const layout = @import("metal_tfq6_layout.zig");
const Meta = format.Tfp6TensorMeta;
const names = [_][]const u8{ "gate", "up", "down" };

/// The native engine's fixture as a routed pack that keeps its lexical layer, with `context` positions.
pub fn config(a: std.mem.Allocator, context: usize) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("fixtures/native-dense.json"), .{});
    var object = doc.object;
    try object.put(mem, "model_type", .{ .string = "qwen4_moe" });
    _ = object.swapRemove("intermediate_size");
    const geometry = @import("moe_geometry.zig");
    const fields = [_]struct { []const u8, usize }{
        .{ "num_experts", geometry.experts },                .{ "num_experts_per_tok", geometry.top },
        .{ "moe_intermediate_size", geometry.intermediate }, .{ "shared_expert_intermediate_size", geometry.intermediate },
        .{ "max_position_embeddings", context },
    };
    for (fields) |f| try object.put(mem, f[0], .{ .integer = @intCast(f[1]) });
    return std.json.Stringify.valueAlloc(a, std.json.Value{ .object = object }, .{});
}

/// Writes the pack into `dir`; `seed` picks the experts' codes and scales, the other tensors are fixed.
pub fn write(dir: std.Io.Dir, io: std.Io, a: std.mem.Allocator, context: usize, seed: u64) !void {
    const text = try config(a, context);
    defer a.free(text);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        try @import("reader_fixture.zig").writeRoutedValues(dir, io, arena.allocator(), &c, false, true);
    }
    for (0..c.layers) |layer| {
        const bytes = try sidecar(a, &c, seed +% layer);
        defer a.free(bytes);
        var buf: [48]u8 = undefined;
        try dir.writeFile(io, .{ .sub_path = try layout.shardName(&buf, layer), .data = bytes });
    }
}

/// One layer's A8 experts then the shared expert, whose rates cycle through every width the released packs use.
pub fn sidecar(a: std.mem.Allocator, c: *const cfg.Config, seed: u64) ![]u8 {
    var prng: std.Random.DefaultPrng = .init(seed);
    const rng = prng.random();
    const metas = try a.alloc(Meta, (c.experts + 1) * names.len);
    defer a.free(metas);
    const hidden: u32 = @intCast(c.hidden);
    const inter: u32 = @intCast(c.intermediate);
    const vectors = hidden + inter;
    const scales_each: u32 = @intCast(format.matScales(hidden, inter));
    var words: u64 = 0;
    for (metas, 0..) |*m, i| {
        const expert = i / names.len;
        const j = i % names.len;
        m.* = std.mem.zeroes(Meta);
        _ = if (expert == c.experts) try std.fmt.bufPrint(&m.name, "shared.{s}", .{names[j]}) else try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ expert, names[j] });
        m.r = if (j == 2) hidden else inter;
        m.c = if (j == 2) inter else hidden;
        m.rate_x2 = @intCast(3 + expert % 10);
        m.flags = format.flag_a8_hadamard | format.flag_has_su | format.flag_has_sv;
        m.sc_off = @as(u32, @intCast(i)) * scales_each;
        m.su_off = @as(u32, @intCast(i)) * vectors;
        m.sv_off = m.su_off + m.c;
        m.word_off = words;
        m.word_count = try format.tensorU32Words(m.r, m.c, m.rate_x2);
        words += m.word_count;
    }
    const scales = metas.len * scales_each;
    const signs = metas.len * vectors;
    const off_scales = format.alignUp16k(@sizeOf(format.Tfp6Header) + metas.len * @sizeOf(Meta));
    const off_su_sv = format.alignUp16k(off_scales + scales * 2);
    const off_weights = format.alignUp16k(off_su_sv + signs * 2);
    const out = try a.alloc(u8, @intCast(format.alignUp16k(off_weights + words * 4)));
    errdefer a.free(out);
    @memset(out, 0);
    for (0..scales) |i| half(out, off_scales, i, 0.002 + rng.float(f32) * 0.004);
    for (0..signs) |i| half(out, off_su_sv, i, 0.75 + rng.float(f32) * 0.5);
    const codes = out[@intCast(off_weights)..][0..@intCast(words * 4)];
    rng.bytes(codes);
    for (metas) |*m| m.weight_xxh64 = std.hash.XxHash64.hash(0, codes[@intCast(m.word_off * 4)..][0..@intCast(m.word_count * 4)]);
    const header: format.Tfp6Header = .{
        .magic = format.magic_tfp6,
        .version = format.format_version,
        .num_tensors = @intCast(metas.len),
        .flags = format.flag_a8_hadamard,
        .off_meta = @sizeOf(format.Tfp6Header),
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales,
        .total_weight_words = words,
    };
    @memcpy(out[0..@sizeOf(format.Tfp6Header)], std.mem.asBytes(&header));
    @memcpy(out[@sizeOf(format.Tfp6Header)..][0 .. metas.len * @sizeOf(Meta)], std.mem.sliceAsBytes(metas));
    return out;
}
fn half(out: []u8, base: u64, i: usize, v: f32) void {
    std.mem.writeInt(u16, out[@intCast(base + i * 2)..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
}

test "Qwen4 TFP6 device fixture: the sidecar passes the production shard checks and binds every expert" {
    const a = std.testing.allocator;
    const text = try config(a, 512);
    defer a.free(text);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 512), c.context);
    try std.testing.expect(c.ple_count > 0);
    const bytes = try sidecar(a, &c, 1);
    defer a.free(bytes);
    const width: u32 = @intCast(c.intermediate);
    const views = try @import("core").tfq6_moe_layout.read(a, bytes, .{ .experts = @intCast(c.experts), .hidden = @intCast(c.hidden), .intermediate = width, .shared_intermediate = width });
    defer views.deinit(a);
    for (views.routed) |e| for ([_]*align(1) const Meta{ e.gate, e.up, e.down }) |m| {
        _ = try layout.descriptor(m);
    };
    _ = try layout.descriptor(views.shared.?.down);
}
