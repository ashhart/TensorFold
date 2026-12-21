//! Host and fake-driver tests for Gemma 4 26B-A4B MoE CUDA, Blackwell sm_120 flags, and Wave 3 fused head argmax.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const fwd = @import("cuda_forward.zig");
const moe = @import("cuda_moe.zig");
const t = std.testing;

const Call = struct {
    func: usize,
    gx: u32,
    gy: u32,
    bx: u32,
    shared: u32,
    pdl: bool,
    a0: u64 = 0,
    a4: u64 = 0,
};

const Recorder = struct {
    var calls: [32]Call = undefined;
    var count: usize = 0;

    fn reset() void {
        count = 0;
    }

    fn readU64Unaligned(args: ?[*]?*anyopaque, idx: usize) u64 {
        const ptr = args.?[idx] orelse return 0;
        return std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(ptr))[0..8]);
    }

    fn push(func: abi.Function, gx: u32, gy: u32, bx: u32, shared: u32, pdl: bool, args: ?[*]?*anyopaque) void {
        if (count >= calls.len) unreachable;
        const fid = @intFromPtr(func);
        calls[count] = .{
            .func = fid,
            .gx = gx,
            .gy = gy,
            .bx = bx,
            .shared = shared,
            .pdl = pdl,
            .a0 = if (args != null) readU64Unaligned(args, 0) else 0,
            .a4 = if (args != null and fid == 102) readU64Unaligned(args, 4) else 0,
        };
        count += 1;
    }

    fn launchPlain(f: abi.Function, gx: u32, gy: u32, _: u32, bx: u32, _: u32, _: u32, shared: u32, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        push(f, gx, gy, bx, shared, false, args);
        return 0;
    }

    fn launchEx(c: *const abi.LaunchConfig, f: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        var pdl = false;
        if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| {
            if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl = true;
        };
        push(f, c.grid_x, c.grid_y, c.block_x, c.shared_bytes, pdl, args);
        return 0;
    }
};

fn fakeDriver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Recorder.launchPlain;
    d.api.cuLaunchKernelEx = Recorder.launchEx;
    return d;
}

fn fnId(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}

fn fakeKernels(d: *const cuda.Driver, cap: u32, sms: usize) kern.Kernels {
    const flags = moe.blackwellFlags(cap);
    var k: kern.Kernels = undefined;
    k.cap = cap;
    k.affine.volta = null;
    k.affine.mlp128 = false;
    k.affine.pdl = flags.gb10;
    k.affine.pdl_split = flags.pdl_split;
    k.affine.half_prompt = flags.half_prompt;
    k.affine.wide_verify = flags.wide_verify;
    k.affine.gemv_blocks = 2 * sms;
    k.affine.group_fn = fnId(d, 10);
    k.affine.verify_fn = fnId(d, 11);
    k.affine.verify64_fn = fnId(d, 12);
    k.affine.verify128_fn = fnId(d, 13);
    k.affine.gemv_fn = fnId(d, 14);
    k.affine.split_fn = fnId(d, 15);
    k.affine.seg_fn = fnId(d, 16);
    k.affine.many_fn = fnId(d, 17);
    k.affine.prefill_fn = fnId(d, 18);
    k.affine.prefill22_fn = fnId(d, 19);
    k.affine.prefill2_fn = null;
    k.affine.split = if (flags.gb10) null else .{
        .work = .{ .d = d, .ptr = 0x8000_0000, .len = 4 * 384 * 16 * 64 * 4, .borrowed = true },
        .tickets = .{ .d = d, .ptr = 0x8800_0000, .len = 4 * 192 * 4, .borrowed = true },
    };
    k.wide.pdl = flags.gb10;
    k.wide.sms = sms;
    k.wide.split = if (flags.gb10) null else .{
        .work = .{ .d = d, .ptr = 0x9000_0000, .len = 384 * 16 * 64 * 4, .borrowed = true },
        .tickets = .{ .d = d, .ptr = 0x9800_0000, .len = 192 * 4, .borrowed = true },
    };
    for (0..cuda.qlinear.tile_widths.len) |i| {
        k.wide.gemv_fns[i] = fnId(d, 20 + i);
        k.wide.split_fns[i] = fnId(d, 30 + i);
        k.wide.prefill_fns[i] = fnId(d, 40 + i);
        k.wide.gemv_blocks[i] = 2 * sms;
    }
    k.moe.prep_fn = fnId(d, 100);
    k.moe.router_bf16_fn = fnId(d, 101);
    k.moe.topk_fn = fnId(d, 102);
    k.moe.up_w1_fn = fnId(d, 103);
    k.moe.up_w4_fn = fnId(d, 104);
    k.moe.down_w1_fn = fnId(d, 105);
    k.moe.down_w4_fn = fnId(d, 106);
    k.moe.pre_up_fn = fnId(d, 107);
    k.moe.pre_down_fn = fnId(d, 108);
    k.moe.combine_tail_fn = fnId(d, 109);
    k.moe.head_part_fn = fnId(d, 110);
    k.moe.head_reduce_fn = fnId(d, 111);
    k.moe.pack_fn = fnId(d, 112);
    k.moe.plan = .{
        .plan_small = fnId(d, 120),
        .plan_wm = fnId(d, 121),
        .plan_rows_wm = fnId(d, 122),
        .plan_rows = fnId(d, 123),
        .plan_rank = fnId(d, 124),
        .plan_offsets = fnId(d, 125),
        .plan_scatter = fnId(d, 126),
        .plan_rank_rows = fnId(d, 127),
        .plan_scatter_rows = fnId(d, 128),
    };
    k.moe.sms = sms;
    k.moe.resident_w1 = .{ 16 * sms, 16 * sms };
    k.moe.resident_w4 = .{ 4 * sms, 4 * sms };
    k.moe.head_blocks = @min(moe.max_head_blocks, 2 * sms);
    return k;
}

test "Blackwell sm_120 flags unlock split-K PDL, half_prompt, wide_verify and 2048 solo while keeping GB10 untouched" {
    const f120 = moe.blackwellFlags(120);
    try t.expect(!f120.gb10 and f120.sm120 and f120.half_prompt and f120.wide_verify and f120.pdl_split);
    try t.expectEqual(@as(usize, 2048), f120.default_chunk_solo);
    const f121 = moe.blackwellFlags(121);
    try t.expect(f121.gb10 and !f121.sm120 and !f121.half_prompt and !f121.wide_verify and !f121.pdl_split);
    try t.expectEqual(@as(usize, 512), f121.default_chunk_solo);
    for ([_]u32{ 80, 89, 90 }) |cap| {
        const f = moe.blackwellFlags(cap);
        try t.expect(!f.gb10 and !f.sm120 and !f.half_prompt and !f.wide_verify and !f.pdl_split);
        try t.expectEqual(@as(usize, 512), f.default_chunk_solo);
    }
}

test "26B-A4B MoE admission accepts 4-bit g64 experts with affine or BF16 router and refuses non-4-bit experts" {
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/config_26b_a4b.json"));
    try t.expect(c.geo.isMoe());
    try t.expectError(error.GemmaMoeNotServed, c.requireDense());
    try wts.requireMoeAffine(c);
    c.widths.router[0] = null;
    try wts.requireMoeAffine(c);
    c.widths.router[0] = cfg.widths.fast;
    try wts.requireMoeAffine(c);
    c.widths.expert_up[5] = .{ .bits = 8, .group = 64 };
    try t.expectError(error.GemmaMoeExpertWidthNotServed, wts.requireMoeAffine(c));
    c.widths.expert_up[5] = cfg.widths.fast;
    c.widths.expert_down[29] = .{ .bits = 6, .group = 64 };
    try t.expectError(error.GemmaMoeExpertWidthNotServed, wts.requireMoeAffine(c));
}

test "26B-A4B MoE openPagedBytesCap accounts for MoE scratch and sm_120 2048 solo prompt budget" {
    const c = try cfg.parse(t.allocator, @embedFile("fixtures/config_26b_a4b.json"));
    var layers: [cfg.moe26b.layers]wts.Layer = undefined;
    var w: wts.Weights = .{ .gpa = t.allocator, .config = c, .layers = &layers };
    var d: cuda.Driver = undefined;
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const b121 = try fwd.Model.openPagedBytesCap(t.allocator, &d, s, &w, 4096, 1, false, 121);
    const b120 = try fwd.Model.openPagedBytesCap(t.allocator, &d, s, &w, 4096, 1, false, 120);
    try t.expect(b120 > b121);
    const stream_512 = fwd.Model.streamBytes(cfg.moe26b, cfg.moe26b.layers, 4096, cfg.window + 512);
    const stream_2048 = fwd.Model.streamBytes(cfg.moe26b, cfg.moe26b.layers, 4096, cfg.window + 2048);
    try t.expect(stream_2048 > stream_512);
    try t.expect(b121 > stream_512 + 128 * cfg.vocab * 2);
}

test "Gemma 4 router host reference: tie to lower id, softmax shift invariance, renorm and per_expert_scale" {
    try t.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(2816.0)), moe.rootSize(2816), 2e-4);
    var scores: [128]f32 = @splat(-5.0);
    var scales: [128]f32 = @splat(1.0);
    scores[10] = 3.0;
    scores[3] = 3.0;
    scores[77] = 2.5;
    scores[2] = 2.0;
    scores[99] = 1.5;
    scores[5] = 1.0;
    scores[120] = 0.5;
    scores[0] = 0.25;
    scores[127] = 0.25;
    for (&scales, 0..) |*sc, i| sc.* = 1.0 + 0.01 * @as(f32, @floatFromInt(i));
    var picks: [8]i32 = undefined;
    var weights: [8]f32 = undefined;
    moe.routeHost(&scores, &scales, &picks, &weights);
    try t.expectEqualSlices(i32, &.{ 3, 10, 77, 2, 99, 5, 120, 0 }, &picks);
    var unscaled: f32 = 0;
    for (picks, weights) |id, wt| unscaled += wt / scales[@intCast(id)];
    try t.expectApproxEqAbs(@as(f32, 1.0), unscaled, 1e-6);
    var shifted: [128]f32 = undefined;
    for (&shifted, scores) |*dst, v| dst.* = v + 1000.0;
    var picks2: [8]i32 = undefined;
    var weights2: [8]f32 = undefined;
    moe.routeHost(&shifted, &scales, &picks2, &weights2);
    try t.expectEqualSlices(i32, &picks, &picks2);
    for (weights, weights2) |a, b| try t.expectApproxEqAbs(a, b, 1e-6);
}

test "sm_120 projectMany fuses Q+K+V and Gate+Up into one PDL gemvSeg launch for rows<=16 and uses cluster32 for 17..32" {
    const d = fakeDriver();
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const k = fakeKernels(&d, 120, 170);
    var m: fwd.Model = undefined;
    const mk = struct {
        fn proj(n: usize, kk: usize, tag: u64) wts.Proj {
            return .{ .a4 = .{ .w = tag, .s = tag + 1, .b = tag + 2, .n = n, .k = kk, .npad = (n + 127) / 128 * 128 } };
        }
    }.proj;
    const qkv = [_]wts.Proj{ mk(4096, 2816, 0x1000), mk(2048, 2816, 0x2000), mk(2048, 2816, 0x3000) };
    const gu = [_]wts.Proj{ mk(2112, 2816, 0x4000), mk(2112, 2816, 0x5000) };
    Recorder.reset();
    try m.projectMany(&k, s, &qkv, 0x100, 0x200, &.{ 0x10000, 0x20000, 0x30000 }, 1, false);
    try t.expectEqual(@as(usize, 1), Recorder.count);
    try t.expectEqual(@as(usize, 16), Recorder.calls[0].func);
    try t.expectEqual(@as(u32, 64 * 4 + 32 * 4 + 32 * 4), Recorder.calls[0].gx);
    try t.expect(Recorder.calls[0].pdl);
    Recorder.reset();
    try m.projectMany(&k, s, &gu, 0x100, 0x200, &.{ 0x40000, 0x50000 }, 16, false);
    try t.expectEqual(@as(usize, 1), Recorder.count);
    try t.expectEqual(@as(usize, 16), Recorder.calls[0].func);
    try t.expectEqual(@as(u32, 2 * 33 * 4), Recorder.calls[0].gx);
    try t.expect(Recorder.calls[0].pdl);
    Recorder.reset();
    try m.projectMany(&k, s, &gu, 0x100, 0x200, &.{ 0x40000, 0x50000 }, 24, false);
    try t.expectEqual(@as(usize, 2), Recorder.count);
    for (Recorder.calls[0..2]) |c| {
        try t.expectEqual(@as(usize, 11), c.func);
        try t.expect(c.pdl);
    }
}

test "26B-A4B MoE runLayer dispatches M=1 fused-plan w1/w4, B=16 plan+w4, and pp2048 64-pair prompt tiles" {
    try t.expectEqual(@as(usize, 1), moe.selectDecodeWarps(8, 22, 170));
    try t.expectEqual(@as(usize, 4), moe.selectDecodeWarps(8, 88, 170));
    try t.expectEqual(@as(usize, 4), moe.selectDecodeWarps(128, 22, 170));
    const d = fakeDriver();
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const k = fakeKernels(&d, 120, 170);
    var m: fwd.Model = undefined;
    m.geo = cfg.moe26b;
    m.s.h = .{ 0x1000, 0x2000 };
    m.s.y = 0x3000;
    m.s.n = 0x4000;
    m.s.xs = 0x5000;
    m.s.moe = .{
        .router_in = 0x6000,
        .router_xs = 0x6100,
        .moe_in = 0x6200,
        .scores = 0x6300,
        .picks = 0x6400,
        .wts = 0x6500,
        .mid = 0x6600,
        .out = 0x6700,
        .plan = .{ .members = 0x7000, .items = 0x7100, .counts = 0x7200, .rank = 0x7300, .hist = 0x7400 },
    };
    var l: wts.Layer = undefined;
    l.post_feedforward = 0x8000;
    l.scalar = 0x8100;
    l.moe = .{
        .router = .{ .an = .{ .w = 0x9000, .s = 0x9100, .b = 0x9200, .n = 128, .k = 2816, .npad = 128, .bits = 8 } },
        .router_scale = 0x9300,
        .per_expert_scale = 0x9400,
        .experts_up = 0x9500,
        .experts_down = 0x9600,
        .pre_ff_2 = 0x9700,
        .post_ff_1 = 0x9800,
        .post_ff_2 = 0x9900,
    };
    // M=1 decode: 6 launches (prep, router affine8 split, fused topk+plan, up_w1, down_w4, combine_tail)
    Recorder.reset();
    try moe.runLayer(&m, &k, s, l, 0xA000, 1, false);
    try t.expectEqual(@as(usize, 6), Recorder.count);
    try t.expectEqual(@as(usize, 100), Recorder.calls[0].func);
    try t.expectEqual(@as(usize, 34), Recorder.calls[1].func);
    try t.expectEqual(@as(usize, 102), Recorder.calls[2].func);
    try t.expectEqual(@as(u64, 0x7000), Recorder.calls[2].a4);
    try t.expectEqual(@as(usize, 103), Recorder.calls[3].func);
    try t.expectEqual(@as(u32, 176), Recorder.calls[3].gx);
    try t.expectEqual(@as(u32, 32), Recorder.calls[3].bx);
    try t.expectEqual(@as(usize, 106), Recorder.calls[4].func);
    try t.expectEqual(@as(u32, 176), Recorder.calls[4].gx);
    try t.expectEqual(@as(u32, 128), Recorder.calls[4].bx);
    try t.expectEqual(@as(usize, 109), Recorder.calls[5].func);
    // B=16 decode with BF16 router: 7 launches (prep, router_bf16, topk w/o fused plan, plan_wm, up_w4, down_w4, tail)
    l.moe.?.router = .{ .bf = .{ .n = 128, .k = 2816, .w = 0x9A00 } };
    Recorder.reset();
    try moe.runLayer(&m, &k, s, l, 0xA000, 16, false);
    try t.expectEqual(@as(usize, 7), Recorder.count);
    try t.expectEqual(@as(usize, 101), Recorder.calls[1].func);
    try t.expectEqual(@as(u64, 0), Recorder.calls[2].a4);
    try t.expectEqual(@as(usize, 121), Recorder.calls[3].func);
    try t.expectEqual(@as(usize, 104), Recorder.calls[4].func);
    try t.expectEqual(@as(usize, 106), Recorder.calls[5].func);
    try t.expectEqual(@as(usize, 109), Recorder.calls[6].func);
    // pp2048 prompt with 8-bit router: prep, affine8_prefill, topk, wide plan (3), pre_up, pre_down, tail (9)
    l.moe.?.router = .{ .an = .{ .w = 0x9000, .s = 0x9100, .b = 0x9200, .n = 128, .k = 2816, .npad = 128, .bits = 8 } };
    Recorder.reset();
    try moe.runLayer(&m, &k, s, l, 0xA000, 2048, true);
    try t.expectEqual(@as(usize, 9), Recorder.count);
    try t.expectEqual(@as(usize, 44), Recorder.calls[1].func);
    try t.expectEqual(@as(usize, 124), Recorder.calls[3].func);
    try t.expectEqual(@as(usize, 125), Recorder.calls[4].func);
    try t.expectEqual(@as(usize, 126), Recorder.calls[5].func);
    try t.expectEqual(@as(usize, 107), Recorder.calls[6].func);
    try t.expectEqual(moe.prefill_smem, Recorder.calls[6].shared);
    try t.expectEqual(@as(usize, 108), Recorder.calls[7].func);
    try t.expectEqual(moe.prefill_smem, Recorder.calls[7].shared);
    try t.expectEqual(@as(usize, 109), Recorder.calls[8].func);
    try t.expectEqual(@as(u32, 2048), Recorder.calls[8].gx);
}

test "Wave 3 fused V=262,144 lm_head + softcap + argmax triggers on greedy rows 1..16 and skips logits" {
    const d = fakeDriver();
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    const k = fakeKernels(&d, 120, 170);
    var w: wts.Weights = .{ .gpa = t.allocator, .config = try cfg.parse(t.allocator, @embedFile("fixtures/config_26b_a4b.json")) };
    w.head = .{ .a4 = .{ .w = 0xB000, .s = 0xB100, .b = 0xB200, .n = cfg.vocab, .k = 2816, .npad = cfg.vocab } };
    var m: fwd.Model = undefined;
    m.w = &w;
    m.s.head_picks = 0xC000;
    m.argmax_to = 0xD000;
    try t.expect(m.usesFusedHeadArgmax(false, 0, 1, 1));
    try t.expect(m.usesFusedHeadArgmax(false, 0, 16, 16));
    try t.expect(!m.usesFusedHeadArgmax(false, 0, 17, 17));
    try t.expect(!m.usesFusedHeadArgmax(true, 0, 1, 1));
    try t.expect(!m.usesFusedHeadArgmax(false, 1, 1, 2));
    m.argmax_to = 0;
    try t.expect(!m.usesFusedHeadArgmax(false, 0, 1, 1));
    m.argmax_to = 0xD000;
    w.head = .{ .an = .{ .w = 0, .s = 0, .b = 0, .n = cfg.vocab, .k = 2816, .npad = cfg.vocab, .bits = 8 } };
    try t.expect(!m.usesFusedHeadArgmax(false, 0, 1, 1));
    w.head = .{ .a4 = .{ .w = 0xB000, .s = 0xB100, .b = 0xB200, .n = cfg.vocab, .k = 2816, .npad = cfg.vocab } };
    Recorder.reset();
    try k.moe.headArgmax(s, 0x4000, 0x5000, w.head.a4, 0xC000, 0xD000, 16, cfg.softcap, true);
    try t.expectEqual(@as(usize, 2), Recorder.count);
    try t.expectEqual(@as(usize, 110), Recorder.calls[0].func);
    try t.expectEqual(@as(u32, 340), Recorder.calls[0].gx);
    try t.expectEqual(@as(u32, 128), Recorder.calls[0].bx);
    try t.expectEqual(moe.head_smem, Recorder.calls[0].shared);
    try t.expect(Recorder.calls[0].pdl);
    try t.expectEqual(@as(usize, 111), Recorder.calls[1].func);
    try t.expectEqual(@as(u32, 16), Recorder.calls[1].gx);
    try t.expectEqual(@as(u32, 256), Recorder.calls[1].bx);
}
