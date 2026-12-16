//! Host contract tests for zero-copy Metal safetensors routed experts (ModelOpt NVFP4, Block-FP8 [128,128]).
const std = @import("std");
const cfg = @import("config.zig");
const sf = @import("safetensors_moe.zig");
const cuda_sf = @import("cuda_safetensors_experts.zig");
const lay = @import("metal_sf_layout.zig");
const ref = @import("metal_sf_reference.zig");
const core = @import("core");
const st = core.safetensors;
const quant = core.quant;

const a = std.testing.allocator;
const ns = "model.language_model.";
const g35: lay.Geometry = .{ .layers = 40, .experts = 256, .top = 8, .hidden = 2048, .intermediate = 512 };

fn gib(buf: []u8, bytes: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{d:.2}", .{@as(f64, @floatFromInt(bytes)) / (1 << 30)});
}

test "Qwen4 Metal safetensors experts: 35B NVFP4 and Block-FP8 routed bytes are exact and match the CUDA formulas" {
    const nv = try lay.routedBytes(.nvfp4, g35, .f32);
    try std.testing.expectEqual(@as(u64, 16_106_127_360), nv.codes);
    try std.testing.expectEqual(@as(u64, 2_013_265_920), nv.scales);
    try std.testing.expectEqual(@as(u64, 122_880), nv.globals);
    try std.testing.expectEqual(@as(u64, 18_119_516_160), nv.total);
    var b: [32]u8 = undefined;
    try std.testing.expectEqualStrings("16.88", try gib(&b, nv.total));
    const f8 = try lay.routedBytes(.fp8_block128, g35, .f32);
    try std.testing.expectEqual(@as(u64, 32_212_254_720), f8.codes);
    try std.testing.expectEqual(@as(u64, 7_864_320), f8.scales);
    try std.testing.expectEqual(@as(u64, 0), f8.globals);
    try std.testing.expectEqual(@as(u64, 32_220_119_040), f8.total);
    try std.testing.expectEqualStrings("30.01", try gib(&b, f8.total));
    try std.testing.expectEqual(@as(u64, 32_216_186_880), (try lay.routedBytes(.fp8_block128, g35, .bf16)).total);

    var c: cfg.Config = undefined;
    c.layers = g35.layers;
    c.experts = g35.experts;
    c.top_k = g35.top;
    c.hidden = g35.hidden;
    c.intermediate = g35.intermediate;
    try std.testing.expectEqual(g35, lay.Geometry.of(&c));
    for ([_]usize{ 1, 64, 4096 }) |rows| {
        const plan = (try cuda_sf.planLayout(rows, 256, 1024)).total;
        const stage = 32 * (512 * 1024 + 512 * 128);
        try std.testing.expectEqual(nv.total, try cuda_sf.deviceBytes(.nvfp4, &c, rows, 1024) - plan - stage);
        try std.testing.expectEqual(f8.total, try cuda_sf.deviceBytes(.fp8_block128, &c, rows, 1024) - plan);
    }

    for ([_]sf.Format{ .none, .bf16_stacked, .bf16_stacked_weight, .bf16_per_expert }) |fmt| {
        try std.testing.expectError(error.Qwen4MetalExpertFormat, lay.routedBytes(fmt, g35, .f32));
    }
    try std.testing.expectError(error.Qwen4MetalExpertFormat, lay.routedBytes(.fp8_block128, g35, .f8_e4m3));
    var odd = g35;
    odd.intermediate = 544;
    _ = try lay.routedBytes(.nvfp4, odd, .f32);
    try std.testing.expectError(error.Qwen4MetalExpertGeometry, lay.routedBytes(.fp8_block128, odd, .f32));
    odd = g35;
    odd.top = 257;
    try std.testing.expectError(error.Qwen4MetalExpertGeometry, lay.routedBytes(.nvfp4, odd, .f32));
    odd = g35;
    odd.hidden = 2047;
    try std.testing.expectError(error.Qwen4MetalExpertGeometry, lay.routedBytes(.nvfp4, odd, .f32));
}

test "Qwen4 Metal safetensors experts: routing plan layout bounds grouped items and aligns every section" {
    const decode = try lay.planLayout(1, 256, 8);
    try std.testing.expectEqual(@as(usize, 8), decode.pairs);
    try std.testing.expectEqual(@as(usize, 8), decode.item_cap);
    try std.testing.expectEqual(@as(u64, 0), decode.counts);
    try std.testing.expectEqual(@as(u64, 1024), decode.offsets);
    try std.testing.expectEqual(@as(u64, 2064), decode.members);
    try std.testing.expectEqual(@as(u64, 2096), decode.items);
    try std.testing.expectEqual(@as(u64, 2192), decode.total);
    const wide = try lay.planLayout(4096, 256, 8);
    try std.testing.expectEqual(@as(usize, 8192 + 192), wide.item_cap);
    for ([_]u64{ wide.offsets, wide.members, wide.items, wide.total }) |o| try std.testing.expect(o % lay.section == 0);
    try std.testing.expectEqual(wide.items + 12 * wide.item_cap, wide.total);
    try std.testing.expectError(error.Qwen4RouterShape, lay.planLayout(0, 256, 8));
    try std.testing.expectError(error.Qwen4RouterShape, lay.planLayout(1, 4, 8));
    try std.testing.expectError(error.Qwen4RouterShape, lay.planLayout(std.math.maxInt(u32), 256, 8));
}

const PlanBufs = struct {
    counts: []u32,
    offsets: []u32,
    members: []u32,
    items: []ref.Item,

    fn init(rows: usize, experts: usize, top: usize) !PlanBufs {
        const l = try lay.planLayout(rows, experts, top);
        return .{
            .counts = try a.alloc(u32, experts),
            .offsets = try a.alloc(u32, experts + 1),
            .members = try a.alloc(u32, l.pairs),
            .items = try a.alloc(ref.Item, l.item_cap),
        };
    }

    fn plan(p: PlanBufs) ref.Plan {
        return .{ .counts = p.counts, .offsets = p.offsets, .members = p.members, .items = p.items };
    }

    fn deinit(p: PlanBufs) void {
        a.free(p.counts);
        a.free(p.offsets);
        a.free(p.members);
        a.free(p.items);
    }
};

fn randomIds(rng: std.Random, ids: []u32, top: usize, experts: usize) void {
    var r: usize = 0;
    while (r < ids.len) : (r += top) {
        for (0..top) |i| {
            pick: while (true) {
                const e = rng.uintLessThan(u32, @intCast(experts));
                for (ids[r..][0..i]) |prior| if (prior == e) continue :pick;
                ids[r + i] = e;
                break;
            }
        }
    }
}

fn checkPlan(p: ref.Plan, ids: []const u32) !void {
    var seen = try a.alloc(bool, ids.len);
    defer a.free(seen);
    @memset(seen, false);
    for (p.counts, 0..) |c, e| {
        try std.testing.expectEqual(p.offsets[e] + c, p.offsets[e + 1]);
        const run = p.members[p.offsets[e]..p.offsets[e + 1]];
        for (run, 0..) |m, i| {
            try std.testing.expectEqual(@as(u32, @intCast(e)), ids[m]);
            if (i > 0) try std.testing.expect(run[i - 1] < m);
            try std.testing.expect(!seen[m]);
            seen[m] = true;
        }
    }
    try std.testing.expectEqual(@as(u32, @intCast(ids.len)), p.offsets[p.counts.len]);
    var covered: usize = 0;
    for (p.items[0..p.n_items], 0..) |it, i| {
        try std.testing.expect(it.len >= 1 and it.len <= lay.group);
        try std.testing.expect(it.start >= p.offsets[it.expert] and it.start + it.len <= p.offsets[it.expert + 1]);
        if (i > 0) try std.testing.expectEqual(if (p.items[i - 1].expert == it.expert) p.items[i - 1].start + lay.group else p.offsets[it.expert], it.start);
        covered += it.len;
    }
    try std.testing.expectEqual(ids.len, covered);
}

test "Qwen4 Metal safetensors experts: the host routing plan groups pairs by expert in pair order and covers each once" {
    var prng: std.Random.DefaultPrng = .init(0x7695);
    const rng = prng.random();
    for ([_][3]usize{ .{ 1, 256, 8 }, .{ 37, 256, 8 }, .{ 300, 16, 4 }, .{ 5, 8, 8 } }) |shape| {
        const bufs = try PlanBufs.init(shape[0], shape[1], shape[2]);
        defer bufs.deinit();
        const ids = try a.alloc(u32, shape[0] * shape[2]);
        defer a.free(ids);
        randomIds(rng, ids, shape[2], shape[1]);
        var p = bufs.plan();
        try ref.buildPlan(ids, shape[0], shape[2], shape[1], &p);
        try checkPlan(p, ids);
    }
    // Every used expert's count is 1 mod 4: the item count reaches its capacity exactly.
    for ([_][4]usize{ .{ 4, 8, 2, 8 }, .{ 10, 4, 2, 8 } }) |shape| {
        const bufs = try PlanBufs.init(shape[0], shape[1], shape[2]);
        defer bufs.deinit();
        const ids = try a.alloc(u32, shape[0] * shape[2]);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i % shape[1]);
        var p = bufs.plan();
        try ref.buildPlan(ids, shape[0], shape[2], shape[1], &p);
        try checkPlan(p, ids);
        try std.testing.expectEqual(shape[3], p.n_items);
        try std.testing.expectEqual(p.items.len, p.n_items);
    }
    const bufs = try PlanBufs.init(2, 8, 2);
    defer bufs.deinit();
    @memset(bufs.counts, 0xAAAA_AAAA);
    @memset(bufs.members, 0xAAAA_AAAA);
    var p = bufs.plan();
    try std.testing.expectError(error.Qwen4RouterExpert, ref.buildPlan(&.{ 0, 1, 2, 8 }, 2, 2, 8, &p));
    try std.testing.expectError(error.Qwen4RouterExpert, ref.buildPlan(&.{ 0, 1, 3, 3 }, 2, 2, 8, &p));
    try std.testing.expectError(error.Qwen4RouterShape, ref.buildPlan(&.{ 0, 1, 3 }, 2, 2, 8, &p));
    try std.testing.expectError(error.Qwen4RouterShape, ref.buildPlan(&.{ 0, 1, 3, 4 }, 2, 2, 7, &p));
    for (bufs.counts) |v| try std.testing.expectEqual(@as(u32, 0xAAAA_AAAA), v);
    for (bufs.members) |v| try std.testing.expectEqual(@as(u32, 0xAAAA_AAAA), v);
}

/// Random E4M3 bytes without the two NaN codes.
fn randomCodes(rng: std.Random, dst: []u8) void {
    rng.bytes(dst);
    for (dst) |*b| if (b.* & 0x7f == 0x7f) {
        b.* ^= 1;
    };
}

test "Qwen4 Metal safetensors experts: binary64 dequant matches the core NVFP4 and Block-FP8 references bit for bit" {
    var prng: std.Random.DefaultPrng = .init(0x4e56);
    const rng = prng.random();
    var codes: [128 * 64]u8 = undefined;
    var scales: [128 * 128 / 16]u8 = undefined;
    rng.bytes(&codes);
    randomCodes(rng, &scales);
    const nv: ref.Proj = .{ .fmt = .nvfp4, .n = 128, .k = 128, .weight = &codes, .scale = &scales, .global = 0.375 };
    var got: [128 * 128]f64 = undefined;
    var want: [128 * 128]f64 = undefined;
    try nv.dequant(&got);
    try quant.nvfp4.reference(.{
        .weight = .{ .dtype = .u8, .rank = 2, .shape = .{ 128, 64, 1, 1, 1 }, .bytes = &codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 128, 8, 1, 1, 1 }, .bytes = &scales },
        .global = &.{0.375},
    }, &want);
    try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(&got), std.mem.sliceAsBytes(&want)));

    var f8codes: [128 * 256]u8 = undefined;
    randomCodes(rng, &f8codes);
    const inv = [_]f32{ 0.0078125, -3.5 };
    // A [256, 384] projection has a 2 x 3 scale grid, so a transposed block index reads the wrong scale.
    const wide = try a.alloc(u8, 256 * 384);
    defer a.free(wide);
    randomCodes(rng, wide);
    const grid = [_]f32{ 0.0078125, -3.5, 0.375, 2, -0.0625, 1.25 };
    var grid16: [6]u16 = undefined;
    for (grid, &grid16) |v, *h| h.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    const got8 = try a.alloc(f64, wide.len);
    defer a.free(got8);
    const want8 = try a.alloc(f64, wide.len);
    defer a.free(want8);
    for ([_]st.DType{ .f32, .bf16 }) |dt| {
        const sb: []const u8 = if (dt == .f32) std.mem.sliceAsBytes(&grid) else std.mem.sliceAsBytes(&grid16);
        const f8: ref.Proj = .{ .fmt = .fp8_block128, .n = 256, .k = 384, .weight = wide, .scale = sb, .scale_dtype = dt };
        try f8.dequant(got8);
        try quant.fp8.reference(.{
            .weight = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 256, 384, 1, 1, 1 }, .bytes = wide },
            .scale_inv = .{ .dtype = dt, .rank = 2, .shape = .{ 2, 3, 1, 1, 1 }, .bytes = sb },
        }, want8);
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(got8), std.mem.sliceAsBytes(want8)));
    }

    // Hand values: byte 0xF2 holds e2m1 2 (1.0) low and 0xF (-6) high; E4M3 0x38 is 1.0, 0x40 is 2.0.
    var hc: [16]u8 = @splat(0);
    hc[0] = 0xF2;
    hc[8] = 0x07;
    const hs = [_]u8{ 0x38, 0x40 };
    const hand: ref.Proj = .{ .fmt = .nvfp4, .n = 1, .k = 32, .weight = &hc, .scale = &hs, .global = 0.25 };
    try std.testing.expectEqual(@as(f64, 0.25), hand.at(0, 0));
    try std.testing.expectEqual(@as(f64, -1.5), hand.at(0, 1));
    try std.testing.expectEqual(@as(f64, 3), hand.at(0, 16));
    var one8: [128 * 256]u8 = @splat(0);
    one8[0] = 0x38;
    one8[1] = 0xC0;
    one8[128] = 0x40;
    const half_one = [_]f32{ 0.5, 1 };
    const hand8: ref.Proj = .{ .fmt = .fp8_block128, .n = 128, .k = 256, .weight = &one8, .scale = std.mem.sliceAsBytes(&half_one), .scale_dtype = .f32 };
    try std.testing.expectEqual(@as(f64, 0.5), hand8.at(0, 0));
    try std.testing.expectEqual(@as(f64, -1), hand8.at(0, 1));
    try std.testing.expectEqual(@as(f64, 2), hand8.at(0, 128));

    var bad = nv;
    bad.global = 0;
    try std.testing.expectError(error.Qwen4MetalExpertValue, bad.check());
    bad.global = std.math.inf(f32);
    try std.testing.expectError(error.Qwen4MetalExpertValue, bad.check());
    var nan_scales = scales;
    nan_scales[17] = 0xff;
    bad = nv;
    bad.scale = &nan_scales;
    try std.testing.expectError(error.Qwen4MetalExpertValue, bad.check());
    bad = nv;
    bad.weight = codes[1..];
    try std.testing.expectError(error.Qwen4MetalExpertTensor, bad.check());
    var nan_codes = f8codes;
    nan_codes[999] = 0x7f;
    const f8nan: ref.Proj = .{ .fmt = .fp8_block128, .n = 128, .k = 256, .weight = &nan_codes, .scale = std.mem.sliceAsBytes(&inv), .scale_dtype = .f32 };
    try std.testing.expectError(error.Qwen4MetalExpertValue, f8nan.check());
    const nan_inv = [_]f32{ 1, std.math.nan(f32) };
    const f8bad: ref.Proj = .{ .fmt = .fp8_block128, .n = 128, .k = 256, .weight = &f8codes, .scale = std.mem.sliceAsBytes(&nan_inv), .scale_dtype = .f32 };
    try std.testing.expectError(error.Qwen4MetalExpertValue, f8bad.check());
    const bf: ref.Proj = .{ .fmt = .bf16_per_expert, .n = 1, .k = 32, .weight = &hc, .scale = &hs };
    try std.testing.expectError(error.Qwen4MetalExpertTensor, bf.check());
}

test {
    _ = @import("metal_sf_map_test.zig");
}
