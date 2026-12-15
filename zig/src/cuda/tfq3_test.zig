//! Host launch-contract tests for TFQ3 dense, fused SwiGLU, grouped MoE, and PDL dispatch.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const stream_ = @import("stream.zig");
const grouped = @import("grouped.zig");
const tfq3 = @import("tfq3.zig");

const Driver = driver.Driver;
const Stream = stream_.Stream;
const DenseWeight = tfq3.DenseWeight;
const MoeLayer = tfq3.MoeLayer;
const Kernels = tfq3.Kernels;

const Tag = enum(usize) {
    fwht_x = 1,
    fwht_y = 2,
    sk8_3 = 10,
    sk8_4 = 11,
    sk8_5 = 12,
    fused_3 = 20,
    fused_4 = 21,
    fused_5 = 22,
    p64_3 = 30,
    p64_4 = 31,
    p64_5 = 32,
    swiglu_3 = 40,
    swiglu_4 = 41,
    swiglu_5 = 42,
    moe_gu = 50,
    moe_down = 51,
    mgrp_gu_3 = 60,
    mgrp_gu_4 = 61,
    mgrp_gu_5 = 62,
    mgrp_dn_3 = 70,
    mgrp_dn_4 = 71,
    mgrp_dn_5 = 72,
    plan_small = 80,
    plan_rows = 81,
    plan_rank = 82,
    plan_offsets = 83,
    plan_scatter = 84,
    plan_rank_rows = 85,
    plan_scatter_rows = 86,
    shipped = 90,
};

const Rec = struct { tag: usize, gx: u32, gy: u32, gz: u32, bx: u32, pdl: bool, arg8: u64 = 0, arg9: u64 = 0 };

const Trace = struct {
    var recs: [64]Rec = undefined;
    var len: usize = 0;

    fn reset() void {
        len = 0;
    }

    fn readU64(args: ?[*]?*anyopaque, idx: usize) u64 {
        const list = args orelse return 0;
        const ptr = list[idx] orelse return 0;
        return @as(*align(1) const u64, @ptrCast(ptr)).*;
    }

    fn plain(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const tag = @intFromPtr(f);
        recs[len] = .{ .tag = tag, .gx = gx, .gy = gy, .gz = gz, .bx = bx, .pdl = false };
        if (tag >= @backingInt(Tag.mgrp_dn_3) and tag <= @backingInt(Tag.mgrp_dn_5)) {
            recs[len].arg8 = readU64(args, 8);
            recs[len].arg9 = readU64(args, 9);
        }
        len += 1;
        return abi.success;
    }

    fn ex(lc: *const abi.LaunchConfig, f: abi.Function, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        var has_pdl = false;
        if (lc.attrs) |attrs| {
            for (attrs[0..lc.num_attrs]) |attr| {
                if (attr.id == .programmatic_stream_serialization and attr.value.int == 1) has_pdl = true;
            }
        }
        const tag = @intFromPtr(f);
        recs[len] = .{ .tag = tag, .gx = lc.grid_x, .gy = lc.grid_y, .gz = lc.grid_z, .bx = lc.block_x, .pdl = has_pdl };
        if (tag >= @backingInt(Tag.mgrp_dn_3) and tag <= @backingInt(Tag.mgrp_dn_5)) {
            recs[len].arg8 = readU64(args, 8);
            recs[len].arg9 = readU64(args, 9);
        }
        len += 1;
        return abi.success;
    }
};

fn fnOf(drv: *const Driver, t: Tag) @import("module.zig").Function {
    return .{ .d = drv, .handle = @ptrFromInt(@backingInt(t)) };
}

/// The shipped image's functions all carry `.shipped`: an opt-in launcher reaching one shows in its trace.
fn shippedKernels(d: *Driver) Kernels {
    d.* = undefined;
    d.api.cuLaunchKernel = Trace.plain;
    d.api.cuLaunchKernelEx = Trace.ex;
    const f = fnOf(d, .shipped);
    return .{
        .d = d,
        .mod_dense = undefined,
        .mod_moe = undefined,
        .mod_tfq4 = undefined,
        .fwht_x = f,
        .fwht_x_off = f,
        .fwht_y = f,
        .wmma_sk8 = @splat(f),
        .wmma_fused = @splat(f),
        .wmma_prefill64 = @splat(f),
        .wmma_rowtp = @splat(f),
        .moe_gu = f,
        .moe_gu_softcap = f,
        .moe_down = f,
        .moe_own_picks = f,
        .moe4_gu = f,
        .moe4_gu_softcap = f,
        .moe4_down = f,
        .xrot = .{ .d = d, .ptr = 0x1000_0000, .len = 2048 * 4096 * 2 },
        .xrot_elems = 2048 * 4096,
        .yr = .{ .d = d, .ptr = 0x2000_0000, .len = 64 * 34816 * 8 * 4 },
        .yr_elems = 64 * 34816 * 8,
        .act_rot = .{ .d = d, .ptr = 0x3000_0000, .len = 64 * 8 * 2048 * 2 },
        .act_rot_elems = 64 * 8 * 2048,
    };
}

fn fakeKernels(d: *Driver, pdl: bool) Kernels {
    var k = shippedKernels(d);
    k.opt = .{
        .mod = undefined,
        .mod_experts = undefined,
        .router = .{
            .plan_small = fnOf(d, .plan_small),
            .plan_rows = fnOf(d, .plan_rows),
            .plan_rank = fnOf(d, .plan_rank),
            .plan_offsets = fnOf(d, .plan_offsets),
            .plan_scatter = fnOf(d, .plan_scatter),
            .plan_rank_rows = fnOf(d, .plan_rank_rows),
            .plan_scatter_rows = fnOf(d, .plan_scatter_rows),
        },
        .pdl = pdl,
        .fwht_x = fnOf(d, .fwht_x),
        .fwht_y = fnOf(d, .fwht_y),
        .wmma_sk8 = .{ fnOf(d, .sk8_3), fnOf(d, .sk8_4), fnOf(d, .sk8_5) },
        .wmma_fused = .{ fnOf(d, .fused_3), fnOf(d, .fused_4), fnOf(d, .fused_5) },
        .wmma_prefill64 = .{ fnOf(d, .p64_3), fnOf(d, .p64_4), fnOf(d, .p64_5) },
        .wmma_prefill64_swiglu = .{ fnOf(d, .swiglu_3), fnOf(d, .swiglu_4), fnOf(d, .swiglu_5) },
        .moe_gu = fnOf(d, .moe_gu),
        .moe_down = fnOf(d, .moe_down),
        .moe_grouped_gateup = .{ fnOf(d, .mgrp_gu_3), fnOf(d, .mgrp_gu_4), fnOf(d, .mgrp_gu_5) },
        .moe_grouped_down = .{ fnOf(d, .mgrp_dn_3), fnOf(d, .mgrp_dn_4), fnOf(d, .mgrp_dn_5) },
        .plan_buf = .{ .d = d, .ptr = 0x4000_0000, .len = tfq3.planBytes(2048, grouped.max_experts) },
        .plan_pairs = 2048,
        .plan_experts = grouped.max_experts,
    };
    return k;
}

test "CUDA TFQ3: the shipped Kernels hold no opt-in image, and opt-in launchers refuse without one" {
    var d: Driver = undefined;
    const k = shippedKernels(&d);
    try std.testing.expect(k.opt == null);
    const s: Stream = .{ .d = &d, .handle = null };
    const w: DenseWeight = .{ .words = 0x100, .scales = 0x200, .tables = 0x300, .n = 16384, .k = 4096, .bits = 4 };
    const layer: MoeLayer = .{ .weights = 0x10, .scales = 0x20, .metas = 0x30, .tables = 0x40, .experts = 256, .dims = 4096, .inter = 2048 };
    Trace.reset();
    try std.testing.expectError(error.Tfq3OptNotLoaded, k.denseMany(s, &.{.{ .w = w, .out = 0x1000, .ldo = 16384 }}, 0x8000, 4096, 64));
    try std.testing.expectError(error.Tfq3OptNotLoaded, k.densePromptMany(s, &.{.{ .w = w, .out = 0x1000, .ldo = 16384 }}, 0x8000, 4096, 64));
    try std.testing.expectError(error.Tfq3OptNotLoaded, k.denseSwiglu(s, w, w, 0x8000, 4096, 0x9000, 16384, 64, 7.0, 2, false));
    try std.testing.expectError(error.Tfq3OptNotLoaded, k.moeGrouped(s, layer, 0x5000, 4096, 0x6000, 9, 0x7000, 9, 64, 8, 7.0, 0, true, null));
    try std.testing.expectEqual(@as(usize, 0), Trace.len);
}

test "CUDA TFQ3: DenseWeight.sliceRows preserves alignment and computes exact word and scale offsets" {
    const base: DenseWeight = .{ .words = 0x10000, .scales = 0x20000, .tables = 0x30000, .n = 248320, .k = 5120, .bits = 4 };
    const first = try base.sliceRows(0, 98304);
    try std.testing.expectEqual(@as(u32, 98304), first.n);
    try std.testing.expectEqual(@as(u32, 0), first.row_off);
    try std.testing.expectEqual(base.words, first.words);
    const tail = try base.sliceRows(247936, 384);
    try std.testing.expectEqual(@as(u32, 384), tail.n);
    try std.testing.expectEqual(@as(u32, 247936), tail.row_off);
    try std.testing.expectEqual(base.scales + @as(u64, 247936 / 128) * (5120 / 128) * 2, tail.scales);
    try std.testing.expectError(error.Tfq3Shape, base.sliceRows(64, 128));
    try std.testing.expectError(error.Tfq3Shape, base.sliceRows(248320, 128));
}

test "CUDA TFQ3: planBytes and carvePlan produce 256-byte-aligned disjoint slices covering small and wide plans" {
    const p1 = tfq3.carvePlan(0x10000, 512, 257);
    try std.testing.expect(p1.members % 256 == 0 and p1.items % 256 == 0 and p1.counts % 256 == 0);
    try std.testing.expect(p1.rank % 256 == 0 and p1.hist % 256 == 0);
    try std.testing.expect(p1.members < p1.items and p1.items < p1.counts and p1.counts < p1.rank and p1.rank < p1.hist);
    try std.testing.expect(p1.hist - 0x10000 < tfq3.planBytes(512, 257));
    try std.testing.expect(tfq3.planBytes(18432, 257) > tfq3.planBytes(512, 257));
}

test "CUDA TFQ3: MoE dispatches rows < 4 to decode matvec and rows >= 4 to grouped 64-row Tensor Core kernels" {
    var d: Driver = undefined;
    const k = fakeKernels(&d, true);
    const s: Stream = .{ .d = &d, .handle = null };
    const layer: MoeLayer = .{ .weights = 0x10, .scales = 0x20, .metas = 0x30, .tables = 0x40, .experts = 256, .dims = 4096, .inter = 2048, .bits_mask = 0b011 };

    Trace.reset();
    try k.moeGrouped(s, layer, 0x5000, 4096, 0x6000, 9, 0x7000, 9, 1, 8, 7.0, 0, true, null);
    try std.testing.expectEqual(@as(usize, 3), Trace.len);
    try std.testing.expectEqual(@backingInt(Tag.fwht_x), Trace.recs[0].tag);
    try std.testing.expectEqual(@backingInt(Tag.moe_gu), Trace.recs[1].tag);
    try std.testing.expectEqual(@backingInt(Tag.moe_down), Trace.recs[2].tag);
    try std.testing.expect(Trace.recs[0].pdl and Trace.recs[1].pdl and Trace.recs[2].pdl);

    Trace.reset();
    try k.moeGrouped(s, layer, 0x5000, 4096, 0x6000, 9, 0x7000, 9, 16, 8, 7.0, 0, true, null);
    // 144 pairs (small router: 1 launch) + fwht_x + 3b/4b gateup+down (5b skipped by bits_mask).
    try std.testing.expectEqual(@as(usize, 6), Trace.len);
    try std.testing.expectEqual(@backingInt(Tag.fwht_x), Trace.recs[0].tag);
    try std.testing.expectEqual(@backingInt(Tag.plan_small), Trace.recs[1].tag);
    try std.testing.expect(!Trace.recs[1].pdl);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_gu_3), Trace.recs[2].tag);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_dn_3), Trace.recs[3].tag);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_gu_4), Trace.recs[4].tag);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_dn_4), Trace.recs[5].tag);
    const want_items: u32 = @intCast(grouped.maxItems(144, 257, 64));
    try std.testing.expectEqual(@as(u32, 16), Trace.recs[2].gx);
    try std.testing.expectEqual(want_items, Trace.recs[2].gy);
    try std.testing.expectEqual(@as(u32, 32), Trace.recs[3].gx);
    try std.testing.expectEqual(want_items, Trace.recs[3].gy);
    try std.testing.expect(Trace.recs[2].pdl and Trace.recs[3].pdl);
    try std.testing.expectEqual(@as(u64, 0), Trace.recs[3].arg8);
}

test "CUDA TFQ3: moeGrouped uses external full-chunk plan, wide router, and forwards optional routing weights" {
    var d: Driver = undefined;
    const k = fakeKernels(&d, false);
    const s: Stream = .{ .d = &d, .handle = null };
    const layer: MoeLayer = .{ .weights = 0x10, .scales = 0x20, .metas = 0x30, .tables = 0x40, .experts = 256, .dims = 4096, .inter = 2048, .bits_mask = 0b010 };
    const ext: tfq3.GroupedScratch = .{
        .router = &k.opt.?.router,
        .plan = tfq3.carvePlan(0x5000_0000, 2048 * 9, 257),
        .act_rot = 0x6000_0000,
        .act_rot_elems = 2048 * 9 * 2048,
        .route_experts = 257,
        .wts = 0x7777_0000,
    };

    Trace.reset();
    try k.moeGrouped(s, layer, 0x5000, 4096, 0x6000, 9, 0x7000, 9, 2048, 8, 7.0, 0, true, ext);
    // 2048 rows in ONE chunk: fwht_x + wide router (rank, offsets, scatter) + 4b gateup + 4b down.
    try std.testing.expectEqual(@as(usize, 6), Trace.len);
    try std.testing.expectEqual(@backingInt(Tag.fwht_x), Trace.recs[0].tag);
    try std.testing.expectEqual(@backingInt(Tag.plan_rank), Trace.recs[1].tag);
    try std.testing.expectEqual(@backingInt(Tag.plan_offsets), Trace.recs[2].tag);
    try std.testing.expectEqual(@backingInt(Tag.plan_scatter), Trace.recs[3].tag);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_gu_4), Trace.recs[4].tag);
    try std.testing.expectEqual(@backingInt(Tag.mgrp_dn_4), Trace.recs[5].tag);
    try std.testing.expect(!Trace.recs[4].pdl and !Trace.recs[5].pdl);
    try std.testing.expectEqual(@as(u64, 0x7777_0000), Trace.recs[5].arg8);
    try std.testing.expectEqual(@as(u64, 0x7000), Trace.recs[5].arg9);
}

test "CUDA TFQ3: denseMany shares one fwht_x and denseSwiglu launches fused prefill64 SwiGLU kernel" {
    var d: Driver = undefined;
    const k = fakeKernels(&d, true);
    const s: Stream = .{ .d = &d, .handle = null };
    const wg: DenseWeight = .{ .words = 0x100, .scales = 0x200, .tables = 0x300, .n = 16384, .k = 4096, .bits = 4 };
    const wu: DenseWeight = .{ .words = 0x400, .scales = 0x500, .tables = 0x300, .n = 16384, .k = 4096, .bits = 4 };
    const w3: DenseWeight = .{ .words = 0x600, .scales = 0x700, .tables = 0x300, .n = 16384, .k = 4096, .bits = 3 };

    try std.testing.expect(tfq3.canFuseSwiglu(wg, wu, 48));
    try std.testing.expect(!tfq3.canFuseSwiglu(wg, wu, 47));
    try std.testing.expect(!tfq3.canFuseSwiglu(wg, w3, 64));

    Trace.reset();
    try k.densePromptMany(s, &.{ .{ .w = wg, .out = 0x1000, .ldo = 16384 }, .{ .w = w3, .out = 0x2000, .ldo = 16384 } }, 0x8000, 4096, 64);
    try std.testing.expectEqual(@as(usize, 3), Trace.len);
    try std.testing.expectEqual(@backingInt(Tag.fwht_x), Trace.recs[0].tag);
    try std.testing.expectEqual(@backingInt(Tag.p64_4), Trace.recs[1].tag);
    try std.testing.expectEqual(@backingInt(Tag.p64_3), Trace.recs[2].tag);
    try std.testing.expect(Trace.recs[0].pdl and Trace.recs[1].pdl and Trace.recs[2].pdl);

    Trace.reset();
    try k.denseSwiglu(s, wg, wu, 0x8000, 4096, 0x9000, 16384, 128, 7.0, 2, false);
    try std.testing.expectEqual(@as(usize, 2), Trace.len);
    try std.testing.expectEqual(@backingInt(Tag.fwht_x), Trace.recs[0].tag);
    try std.testing.expectEqual(@backingInt(Tag.swiglu_4), Trace.recs[1].tag);
    try std.testing.expectEqual(@as(u32, 128), Trace.recs[1].gx);
    try std.testing.expectEqual(@as(u32, 2), Trace.recs[1].gy);
    try std.testing.expect(Trace.recs[1].pdl);
}

test "CUDA TFQ3: denseMany keeps main split-K at both decode and prompt-sized windows" {
    var d: Driver = undefined;
    const k = fakeKernels(&d, false);
    const stream: Stream = .{ .d = &d, .handle = null };
    const w: DenseWeight = .{ .words = 1, .scales = 2, .tables = 3, .n = 16384, .k = 4096, .bits = 4 };
    for ([_]usize{ 1, 32, 64 }) |rows| {
        Trace.reset();
        try k.denseMany(stream, &.{.{ .w = w, .out = 0x1000, .ldo = 16384 }}, 0x8000, 4096, rows);
        try std.testing.expectEqual(@as(usize, 3), Trace.len);
        try std.testing.expectEqual(@backingInt(Tag.sk8_4), Trace.recs[1].tag);
        try std.testing.expectEqual(@backingInt(Tag.fwht_y), Trace.recs[2].tag);
    }
    var shifted = w;
    shifted.k_sign_off = 128;
    try std.testing.expect(!tfq3.canFuseSwiglu(shifted, shifted, 64));
}

test "CUDA TFQ3: all nine fused dense SwiGLU and grouped MoE symbols dispatch across 3/4/5-bit widths" {
    var d: Driver = undefined;
    const k = fakeKernels(&d, true);
    const s: Stream = .{ .d = &d, .handle = null };
    for ([_]u8{ 3, 4, 5 }, [_]Tag{ .swiglu_3, .swiglu_4, .swiglu_5 }) |bits, want_tag| {
        const wg: DenseWeight = .{ .words = 0x100, .scales = 0x200, .tables = 0x300, .n = 16384, .k = 4096, .bits = bits };
        const wu: DenseWeight = .{ .words = 0x400, .scales = 0x500, .tables = 0x300, .n = 16384, .k = 4096, .bits = bits };
        Trace.reset();
        try k.denseSwiglu(s, wg, wu, 0x8000, 4096, 0x9000, 16384, 64, 7.0, 2, false);
        try std.testing.expectEqual(@as(usize, 2), Trace.len);
        try std.testing.expectEqual(@backingInt(want_tag), Trace.recs[1].tag);
    }
    const all_bits: MoeLayer = .{ .weights = 0x10, .scales = 0x20, .metas = 0x30, .tables = 0x40, .experts = 256, .dims = 4096, .inter = 2048, .bits_mask = 0b111 };
    Trace.reset();
    try k.moeGrouped(s, all_bits, 0x5000, 4096, 0x6000, 9, 0x7000, 9, 16, 8, 7.0, 0, true, null);
    try std.testing.expectEqual(@as(usize, 8), Trace.len);
    const want_moe = [_]Tag{ .mgrp_gu_3, .mgrp_dn_3, .mgrp_gu_4, .mgrp_dn_4, .mgrp_gu_5, .mgrp_dn_5 };
    for (want_moe, 0..) |tag, idx| {
        try std.testing.expectEqual(@backingInt(tag), Trace.recs[2 + idx].tag);
    }
}
