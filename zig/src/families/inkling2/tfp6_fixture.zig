//! Synthetic Inkling 2 TFQ6 expert shards for host tests: valid A8 gate/up/down projections with S_u/S_v and checksums.
const std = @import("std");
const shards = @import("tfp6_shards.zig");

const format = shards.format;

pub const Spec = struct {
    experts: u32 = 4,
    hidden: u32 = 256,
    inter: u32 = 128,
    seed: u64 = 0x1E6,
    all_rates: bool = false,
    /// Flags every projection carries; dropping the A8 bit makes an A16 shard.
    flags: u32 = format.flag_has_su | format.flag_has_sv | format.flag_a8_hadamard,
    /// Extra routed experts written beyond `experts`, to plant a count mismatch.
    extra: u32 = 0,
};

/// A complete shard of `s.experts + s.extra` experts, each `eNNN.gate`, `eNNN.up` and `eNNN.down`.
pub fn build(a: std.mem.Allocator, s: Spec) ![]u8 {
    var prng = std.Random.DefaultPrng.init(s.seed);
    const rng = prng.random();
    const count = s.experts + s.extra;
    const total: usize = @as(usize, count) * 3;
    const metas = try a.alloc(format.Tfp6TensorMeta, total);
    defer a.free(metas);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(a);
    var vectors: std.ArrayList(u16) = .empty;
    defer vectors.deinit(a);
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    const rates = [_]u32{ 3, 5, 8, 9, 11, 12 };
    var mi: usize = 0;
    for (0..count) |e| {
        const Proj = struct { suffix: []const u8, r: u32, c: u32 };
        const projs = [_]Proj{
            .{ .suffix = "gate", .r = s.inter, .c = s.hidden },
            .{ .suffix = "up", .r = s.inter, .c = s.hidden },
            .{ .suffix = "down", .r = s.hidden, .c = s.inter },
        };
        for (projs, 0..) |p, j| {
            const rate = if (s.all_rates) @as(u32, @intCast(3 + (e + j) % 10)) else rates[(e + j) % rates.len];
            const wc: usize = @intCast(try format.tensorU32Words(p.r, p.c, rate));
            const w_off: u64 = words.items.len;
            for (0..wc) |_| try words.append(a, rng.int(u32));
            const sc_off: u32 = @intCast(scales.items.len);
            for (0..@as(usize, @intCast(format.matScales(p.r, p.c)))) |_| try scales.append(a, half(0.02 + rng.float(f32) * 0.05));
            const su_off: u32 = @intCast(vectors.items.len);
            for (0..p.c) |_| try vectors.append(a, half(0.75 + rng.float(f32) * 0.5));
            const sv_off: u32 = @intCast(vectors.items.len);
            for (0..p.r) |_| try vectors.append(a, half(0.75 + rng.float(f32) * 0.5));
            var m = std.mem.zeroes(format.Tfp6TensorMeta);
            _ = try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ e, p.suffix });
            m.r = p.r;
            m.c = p.c;
            m.rate_x2 = rate;
            m.flags = s.flags;
            m.sc_off = sc_off;
            m.su_off = su_off;
            m.sv_off = sv_off;
            m.word_off = w_off;
            m.word_count = wc;
            m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words.items[@intCast(w_off)..][0..wc]));
            metas[mi] = m;
            mi += 1;
        }
    }
    const off_meta: u64 = 64;
    const off_scales = format.alignUp16k(off_meta + @as(u64, total) * @sizeOf(format.Tfp6TensorMeta));
    const off_su_sv = format.alignUp16k(off_scales + @as(u64, scales.items.len) * 2);
    const off_weights = format.alignUp16k(off_su_sv + @as(u64, vectors.items.len) * 2);
    const size: usize = @intCast(format.alignUp16k(off_weights + @as(u64, words.items.len) * 4));
    const buf = try a.alloc(u8, size);
    @memset(buf, 0);
    const header: format.Tfp6Header = .{
        .magic = format.magic_tfp6,
        .version = format.format_version,
        .num_tensors = @intCast(total),
        .flags = s.flags & format.flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.items.len,
        .total_weight_words = words.items.len,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&header));
    @memcpy(buf[@intCast(off_meta)..][0 .. total * @sizeOf(format.Tfp6TensorMeta)], std.mem.sliceAsBytes(metas));
    @memcpy(buf[@intCast(off_scales)..][0 .. scales.items.len * 2], std.mem.sliceAsBytes(scales.items));
    @memcpy(buf[@intCast(off_su_sv)..][0 .. vectors.items.len * 2], std.mem.sliceAsBytes(vectors.items));
    @memcpy(buf[@intCast(off_weights)..][0 .. words.items.len * 4], std.mem.sliceAsBytes(words.items));
    return buf;
}

fn half(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// Writes `moe_L{NN}.tffp6` for each of `layers` layers into `dir`, each from its own seed.
pub fn writeLayers(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, layers: u32, s: Spec) !void {
    for (0..layers) |i| {
        var spec = s;
        spec.seed = s.seed +% i;
        const bytes = try build(a, spec);
        defer a.free(bytes);
        var name: [32]u8 = undefined;
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "moe_L{d:0>2}.tffp6", .{i}), .data = bytes });
    }
}
