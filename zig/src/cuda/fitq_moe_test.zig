//! Host unit tests for FITQ routed-expert planning, mixed-code grouping, and tile selection.
const std = @import("std");
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");
const moe = @import("fitq_moe.zig");
const rules = @import("fitq_moe_rules.zig");

const Code = host.Code;
const Matrix = host.Matrix;

fn testMatrix(code: Code, n: u32, k: u32, rot_in: u32) Matrix {
    return .{ .code = code, .w = 256, .n = n, .k = k, .srow = 512, .osign = 1024, .rot_in = rot_in, .rot_out = 128, .unit = 0.5 };
}

test "FITQ moe: kindOf refuses mismatched codes, shapes, blocks, or unshared signs" {
    const a = testMatrix(.t3, 1280, 2560, 512);
    try std.testing.expectEqual(@as(u32, 512), (try moe.kindOf(&.{ a, a }, &.{ 64, 64 }, true)).rot_in);
    var b = a;
    b.code = .t4;
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{ a, b }, &.{ 64, 64 }, true));
    b = a;
    b.rot_in = 256;
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{ a, b }, &.{ 64, 64 }, true));
    b = a;
    b.n = 1264;
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{ a, b }, &.{ 64, 64 }, true));
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{ a, a }, &.{ 64, 128 }, true));
    try std.testing.expectEqual(@as(u32, 640), (try moe.kindOf(&.{ a, a }, &.{ 64, 128 }, false)).n / 2);
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{a}, &.{0}, false));
    try std.testing.expectError(error.FitqShape, moe.kindOf(&.{}, &.{}, false));
}

test "FITQ moe: mixed code grouping, plan-inside, and compact 1D chunking rules" {
    const a = testMatrix(.t2, 1280, 2560, 512);
    var b = a;
    b.code = .t3;
    var c = a;
    c.code = .t4;
    try std.testing.expectEqual(Code.t2, (try moe.kindShape(&.{ a, b, c }, &.{ 64, 64, 64 }, true)).code);
    var d = b;
    d.rot_in = 256;
    try std.testing.expectError(error.FitqShape, moe.kindShape(&.{ a, d }, &.{ 64, 64 }, true));
    var codes_out: [moe.mix_max]Code = undefined;
    var of: [5]u8 = undefined;
    try std.testing.expectEqual(@as(u8, 3), try rules.codeGroups(&.{ b, a, b, c, a }, &codes_out, &of));
    try std.testing.expectEqualSlices(Code, &.{ .t3, .t2, .t4 }, codes_out[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 0, 2, 1 }, &of);
    try std.testing.expectEqual(@as(u8, 1), try rules.codeGroups(&.{ a, a }, &codes_out, of[0..2]));
    const kd: moe.Kind = .{ .code = .t2, .n = 1280, .k = 2560, .rot_in = 512 };
    const dk: moe.Kind = .{ .code = .t2, .n = 2560, .k = 640, .rot_in = 128 };
    var l: moe.Layer = .{ .experts = 512, .gu = kd, .dn = dk, .width = 640, .dims = 2560 };
    try std.testing.expect(moe.plansItself(l, 1, 11));
    l.mix = .{ .gu = @splat(.t2), .ngu = 2, .dn = @splat(.t3), .ndn = 1, .gu_of = 256, .dn_of = 768 };
    try std.testing.expect(moe.plansItself(l, 1, 11));
    try std.testing.expect(moe.plansItself(l, 8, 11));
    try std.testing.expect(!moe.plansItself(l, 9, 11));
    try std.testing.expectEqual(@as(u32, 1), rules.mix10Chunk(400, 222));
    try std.testing.expectEqual(@as(u32, 2), rules.mix10Chunk(800, 222));
    try std.testing.expectEqual(@as(u32, 4), rules.mix10Chunk(3200, 222));
    try std.testing.expectEqual(@as(u32, 110), rules.mix10Chunks(110, 7, 1));
    try std.testing.expectEqual(@as(u32, 447), rules.mix10Chunks(880, 7, 2));
    try std.testing.expectEqual(@as(u32, 64), rules.vm10MaxRows(7, 1));
    try std.testing.expectEqual(@as(u32, 128), rules.vm10MaxRows(7, 2));
    try std.testing.expectEqual(@as(u32, 32), rules.vm10MaxRows(2, 1));
    try std.testing.expectEqual(@as(u32, 64), rules.vm10MaxRows(2, 2));
    try std.testing.expectEqual(@as(usize, 2 * moe.mix_max * 100 * 12 + 2 * moe.mix_max * 8), rules.mixBytes(100));
    try std.testing.expect(rules.moePipeOn());
    try std.testing.expect(rules.moeSelfplanOn());
}

test "FITQ moe: weight descriptors, item bounds, and Grouped refusal" {
    const w = try moe.weight(testMatrix(.t4, 2560, 640, 128));
    try std.testing.expectEqual(host.scale(0.5, 128, 128), w.g);
    try std.testing.expectEqual(Code.t4.centre(), w.c);
    try std.testing.expectEqual(@as(i32, 128), w.bo);
    try std.testing.expectEqual(@as(usize, 16 * 11 / 16 + 16 * 11), moe.items(16, 11, 512));
    try std.testing.expectEqual(@as(usize, 513 + 136 * 11 / 16), moe.items(136, 11, 512));
    const ex = @import("experts.zig");
    const l: ex.Layer = .{ .format = .fitq, .up = 0, .down = 0, .width = 640, .dims = 2560, .experts = 512 };
    const p: grouped.Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    try std.testing.expectError(error.FitqRunsWholeLayers, (ex.Grouped{}).decode(undefined, .up, .{ .x = 0, .stride = 2560 }, l, p, 0, 0, 0, 0, -1));
    try std.testing.expectError(error.FitqRunsWholeLayers, (ex.Grouped{}).prompt(undefined, .down_f32, .{ .x = 0, .stride = 640 }, l, p, 0, 0, 0, 0, -1));
    try std.testing.expectEqual(@as(usize, 128), ex.promptTile(.fitq));
    try std.testing.expectEqual(@as(usize, 64), ex.promptTile(.nvfp4));
}

test "FITQ moe: prompt, quarter, and verify crossovers across ranks and codes" {
    const a = testMatrix(.t4, 1280, 2560, 512);
    var b = a;
    b.code = .t3;
    var p8 = a;
    p8.code = .plain8;
    try std.testing.expectEqual(@as(u32, 55), rules.layerPromptPairs(&.{ a, a }, &.{ a, a }, 2560, 640));
    try std.testing.expectEqual(@as(u32, 69), rules.layerPromptPairs(&.{ b, b }, &.{ a, a }, 2560, 640));
    try std.testing.expectEqual(@as(u32, 64), rules.layerPromptPairs(&.{ b, p8 }, &.{ a, a }, 2560, 640));
    try std.testing.expectEqual(@as(u32, 7168), rules.itemRowsAt(2560, 640));
    try std.testing.expectEqual([2]u32{ 25, 156 }, rules.layerQuarterPairs(&.{ a, a }, &.{ a, a }, 2560, 640));
    try std.testing.expectEqual([2]u32{ 28, 156 }, rules.layerQuarterPairs(&.{ b, b }, &.{ a, a }, 2560, 640));
    try std.testing.expectEqual([2]u32{ 23, 156 }, rules.quarterPairs(.t6, 2304, 1152).?);
    const k: moe.Kind = .{ .code = .t4, .n = 1280, .k = 2560, .rot_in = 512 };
    const l: moe.Layer = .{ .experts = 512, .gu = k, .dn = k, .width = 640, .dims = 2560, .prompt_pairs = 69, .item_from = 7168, .quarter_from = 28, .quarter_upto = 156, .verify_upto = 448 };
    try std.testing.expectEqual(@as(usize, 16), moe.tileFor(l, 1303, 11));
    try std.testing.expectEqual(@as(usize, 64), moe.tileFor(l, 1304, 11));
    try std.testing.expectEqual(@as(usize, 64), moe.tileFor(l, 4468, 11));
    try std.testing.expectEqual(@as(usize, 128), moe.tileFor(l, 4469, 11));
    try std.testing.expectEqual(@as(usize, 256), moe.tileFor(l, 7168, 11));
    var half = l;
    half.experts = 256;
    half.ranks = 2;
    try std.testing.expectEqual(@as(usize, 16), moe.tileFor(half, 1303, 11));
    try std.testing.expectEqual(@as(usize, 64), moe.tileFor(half, 1304, 11));
    try std.testing.expectEqual(@as(usize, 128), moe.tileFor(half, 4469, 11));
    try std.testing.expectEqual(@as(u32, 448), rules.layerVerifyRows(&.{ b, b }, &.{ a, a }, 2560));
    var t6 = a;
    t6.code = .t6;
    try std.testing.expectEqual(@as(u32, 256), rules.layerVerifyRows(&.{ b, b }, &.{ t6, a }, 2560));
    try std.testing.expect(moe.verifyCall(l, 448, 821));
    try std.testing.expect(!moe.verifyCall(l, 449, 821));
}

test "FITQ moe: capTileForSmem fits 66 KiB 128-row on 99 KiB consumer GPUs and preserves legacy fallback" {
    const t = std.testing;
    const smem_48k: u32 = 48 * 1024;
    const smem_99k: u32 = 99 * 1024;
    const smem_150k: u32 = 150 * 1024;
    const smem_163k: u32 = 163 * 1024;
    const smem_227k: u32 = 227 * 1024;

    // Quarter (48 KiB) and compact 128-row (66 KiB) fit 99 KiB GPUs; legacy 144/161 KiB do not.
    try t.expect(host.prompt_quarter_shared <= smem_48k);
    try t.expect(host.prompt_compact_shared <= smem_99k);
    try t.expect(!host.promptCompactFits(smem_48k) and host.promptCompactFits(smem_99k));
    try t.expect(!host.promptFits(smem_99k) and !host.itemFits(smem_99k));
    try t.expect(host.promptFits(smem_150k) and !host.itemFits(smem_150k));
    try t.expect(host.promptFits(smem_163k) and host.itemFits(smem_163k));

    // Default (pre_opt=true): 99 KiB consumer GPUs keep prompt_tile (128-row compact); 48 KiB downgrades to 64.
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.item_tile, smem_99k));
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.prompt_tile, smem_99k));
    try t.expectEqual(moe.quarter_tile, moe.capTileForSmem(moe.quarter_tile, smem_99k));
    try t.expectEqual(moe.tile, moe.capTileForSmem(moe.tile, smem_99k));
    try t.expectEqual(moe.quarter_tile, moe.capTileForSmem(moe.prompt_tile, smem_48k));

    // Legacy (pre_opt=false): 99 KiB GPUs downgrade item_tile and prompt_tile to quarter_tile.
    try t.expectEqual(moe.quarter_tile, rules.capTileForSmemWith(moe.item_tile, smem_99k, false));
    try t.expectEqual(moe.quarter_tile, rules.capTileForSmemWith(moe.prompt_tile, smem_99k, false));

    // 150 KiB GPU: item_tile downgrades to prompt_tile; prompt_tile unchanged.
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.item_tile, smem_150k));
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.prompt_tile, smem_150k));

    // sm_80 (163 KiB) and sm_90/sm_100 (227 KiB): 100% identical to uncapped tiles.
    for ([_]u32{ smem_163k, smem_227k }) |smem| {
        try t.expectEqual(moe.item_tile, moe.capTileForSmem(moe.item_tile, smem));
        try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.prompt_tile, smem));
        try t.expectEqual(moe.quarter_tile, moe.capTileForSmem(moe.quarter_tile, smem));
        try t.expectEqual(moe.tile, moe.capTileForSmem(moe.tile, smem));
    }

    // Planted check: uncapped tileFor picks prompt_tile / item_tile at 4469 / 7168 rows; 99 KiB keeps prompt_tile.
    const k: moe.Kind = .{ .code = .t4, .n = 1280, .k = 2560, .rot_in = 512 };
    const l: moe.Layer = .{ .experts = 512, .gu = k, .dn = k, .width = 640, .dims = 2560, .prompt_pairs = 69, .item_from = 7168, .quarter_from = 28, .quarter_upto = 156 };
    try t.expectEqual(moe.prompt_tile, moe.tileFor(l, 4469, 11));
    try t.expectEqual(moe.item_tile, moe.tileFor(l, 7168, 11));
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.tileFor(l, 4469, 11), smem_99k));
    try t.expectEqual(moe.prompt_tile, moe.capTileForSmem(moe.tileFor(l, 7168, 11), smem_99k));

    // Work.init allocates w.nseg = rules.items(cap, slots, experts) at tile=16, which always covers quarter_tile.
    for ([_]struct { rows: usize, slots: usize, experts: usize }{
        .{ .rows = 4096, .slots = 11, .experts = 512 },
        .{ .rows = 8192, .slots = 11, .experts = 512 },
        .{ .rows = 4096, .slots = 11, .experts = 256 },
        .{ .rows = 8192, .slots = 9, .experts = 384 },
    }) |c| {
        const w_nseg = rules.items(c.rows, c.slots, c.experts);
        const q_nseg = grouped.maxItems(c.rows * c.slots, c.experts + 1, moe.quarter_tile);
        try t.expect(q_nseg > 0 and q_nseg <= w_nseg);
    }
}

test "FITQ moe: TOK=16 eligibility bounds, plain8 guard, and sm_86 SMEM fit" {
    const t = std.testing;
    try t.expect(!rules.tok16Fits(1, 8, 256));
    try t.expect(rules.tok16Fits(2, 8, 256));
    try t.expect(rules.tok16Fits(8, 8, 256));
    try t.expect(rules.tok16Fits(16, 8, 256));
    try t.expect(rules.tok16Fits(128, 8, 256));
    try t.expect(rules.tok16Fits(320, 8, 256));
    try t.expect(!rules.tok16Fits(321, 8, 256));
    try t.expect(!rules.tok16Fits(2048, 8, 256));
    try t.expect(!rules.sideHasPlain8(&.{ .t3, .t4, .t5, .t6 }));
    try t.expect(rules.sideHasPlain8(&.{ .t4, .plain8 }));
    try t.expect(moe.pre4_t16_shared <= 48 * 1024);
    try t.expect(moe.pre4_w3_t6_shared <= 48 * 1024);
    try t.expect(rules.tok16SelfPlanFits(10, 8, 256, false, 2048, 256));
    try t.expect(rules.tok16SelfPlanFits(16, 8, 256, false, 2048, 256));
    try t.expect(rules.tok16SelfPlanFits(128, 8, 256, false, 2048, 256));
    try t.expect(rules.tok16SelfPlanFits(320, 8, 256, false, 2048, 256));
    try t.expect(!rules.tok16SelfPlanFits(321, 8, 256, false, 2048, 256));
    try t.expect(!rules.tok16SelfPlanFits(16, 8, 256, true, 2048, 256));
    try t.expect(!rules.tok16SelfPlanFits(16, 8, 512, false, 2048, 256));
    try t.expect(!rules.tok16SelfPlanFits(4, 8, 256, false, 512, 128));
}

test "fitq moe: runTok16 self-plan raises quarter-tile nitems to tile-16 bound" {
    const t = std.testing;
    const mix = @import("fitq_moe_mix.zig");
    const nseg_q64: u32 = @intCast(grouped.maxItems(80 * 9, 128 + 1, moe.quarter_tile));
    const nseg_t16: u32 = @intCast(grouped.maxItems(80 * 9, 128 + 1, moe.tile));
    try t.expect(nseg_t16 > nseg_q64);

    const p_in: moe.PlanArgs = .{
        .items = 0x1000,
        .counts = 0x2000,
        .members = 0x3000,
        .nitems = @intCast(nseg_q64),
        .slots = 9,
        .experts = 128,
        .tok = 0x4000,
        .sidx = 0x5000,
        .picks = 0x6000,
        .npairs = 80 * 9,
    };

    const p_self = mix.tok16TabPlan(p_in, nseg_t16, true);
    try t.expectEqual(@as(i32, @intCast(nseg_t16)), p_self.nitems);
    try t.expectEqual(p_in.picks, p_self.picks);
    try t.expectEqual(p_in.npairs, p_self.npairs);

    const p_table = mix.tok16TabPlan(p_in, nseg_t16, false);
    try t.expectEqual(@as(i32, @intCast(nseg_q64)), p_table.nitems);
}

fn fitqStubApiFn(comptime FnPtr: type) FnPtr {
    const abi = @import("abi.zig");
    const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const P = info.param_types;
    const R = info.return_type.?;
    const ret: R = if (R == abi.Result) abi.error_not_found else @compileError("unexpected abi return type");
    return switch (P.len) {
        0 => &struct {
            fn f() callconv(.c) R {
                return ret;
            }
        }.f,
        1 => &struct {
            fn f(_: P[0].?) callconv(.c) R {
                return ret;
            }
        }.f,
        2 => &struct {
            fn f(_: P[0].?, _: P[1].?) callconv(.c) R {
                return ret;
            }
        }.f,
        3 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?) callconv(.c) R {
                return ret;
            }
        }.f,
        4 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?) callconv(.c) R {
                return ret;
            }
        }.f,
        5 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?) callconv(.c) R {
                return ret;
            }
        }.f,
        11 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?, _: P[6].?, _: P[7].?, _: P[8].?, _: P[9].?, _: P[10].?) callconv(.c) R {
                return ret;
            }
        }.f,
        else => @compileError("unhandled abi.Api arity"),
    };
}

fn fitqStubDriver() @import("driver.zig").Driver {
    const abi = @import("abi.zig");
    var api: abi.Api = undefined;
    const info = @typeInfo(abi.Api).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = fitqStubApiFn(T);
    }
    return .{ .lib = undefined, .api = api, .func_name = null, .write_value32 = null };
}

test "fitq moe work: Work.init zeros ks_cnt on device via memset without host H2D transfer and frees on failure" {
    const t = std.testing;
    const abi = @import("abi.zig");
    const Fake = struct {
        var allocs: usize = 0;
        var frees: usize = 0;
        var h2d_calls: usize = 0;
        var memset_calls: usize = 0;
        var last_memset_ptr: abi.DevicePtr = 0;
        var last_memset_val: u8 = 0xff;
        var last_memset_len: usize = 0;
        var fail_memset: bool = false;
        fn devAlloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            allocs += 1;
            out.* = 0x200000;
            return abi.success;
        }
        fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            frees += 1;
            return abi.success;
        }
        fn h2d(_: abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
            h2d_calls += 1;
            return abi.success;
        }
        fn memsetD8(dst: abi.DevicePtr, val: u8, n: usize) callconv(.c) abi.Result {
            memset_calls += 1;
            last_memset_ptr = dst;
            last_memset_val = val;
            last_memset_len = n;
            return if (fail_memset) abi.error_not_ready else abi.success;
        }
    };
    Fake.allocs = 0;
    Fake.frees = 0;
    Fake.h2d_calls = 0;
    Fake.memset_calls = 0;
    Fake.fail_memset = false;

    var d = fitqStubDriver();
    d.api.cuMemAlloc_v2 = Fake.devAlloc;
    d.api.cuMemFree_v2 = Fake.devFree;
    d.api.cuMemcpyHtoD_v2 = Fake.h2d;
    d.api.cuMemsetD8_v2 = Fake.memsetD8;

    var work = try moe.Work.init(&d, 4, 2, 8, 64, 64);
    try t.expectEqual(@as(usize, 1), Fake.allocs);
    try t.expectEqual(@as(usize, 0), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 1), Fake.memset_calls);
    try t.expectEqual(work.at(.ks_cnt), Fake.last_memset_ptr);
    try t.expectEqual(@as(u8, 0), Fake.last_memset_val);
    try t.expectEqual(@as(usize, 1024 * 4), Fake.last_memset_len);
    work.free();
    try t.expectEqual(@as(usize, 1), Fake.frees);

    // Failed device memset releases the newly allocated workspace cleanly.
    Fake.fail_memset = true;
    try t.expectError(error.NotReady, moe.Work.init(&d, 4, 2, 8, 64, 64));
    try t.expectEqual(@as(usize, 2), Fake.allocs);
    try t.expectEqual(@as(usize, 2), Fake.frees);
}

test "fitq moe work: Owned.init WFE waiter drains pending marker strictly before stream destroy" {
    const t = std.testing;
    const abi = @import("abi.zig");
    const host_wait = @import("host_wait.zig");
    const HostBuffer = @import("memory.zig").HostBuffer;
    const Stream = @import("stream.zig").Stream;
    const Order = struct {
        var mem: [64]u8 align(16) = @splat(0);
        var destroyed: bool = false;
        var sync_after_destroy: usize = 0;
        var syncs: usize = 0;
        var freed: usize = 0;
        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) abi.Result {
            out.* = &mem;
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            freed += 1;
            return abi.success;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            if (destroyed) sync_after_destroy += 1;
            syncs += 1;
            return abi.success;
        }
        fn destroy(_: abi.Stream) callconv(.c) abi.Result {
            destroyed = true;
            return abi.success;
        }
    };
    Order.destroyed = false;
    Order.sync_after_destroy = 0;
    Order.syncs = 0;
    Order.freed = 0;

    var d = fitqStubDriver();
    d.api.cuMemHostAlloc = Order.hostAlloc;
    d.api.cuMemFreeHost = Order.hostFree;
    d.api.cuStreamSynchronize = Order.sync;
    d.api.cuStreamDestroy_v2 = Order.destroy;
    {
        var s: Stream = .{ .d = &d, .handle = @ptrFromInt(0xd1) };
        defer s.deinit();
        var waiter: host_wait.Waiter = .{};
        defer waiter.deinit();
        waiter.buf = try HostBuffer.alloc(&d, 64);
        waiter.pending = s;
    }
    try t.expectEqual(@as(usize, 0), Order.sync_after_destroy);
    try t.expectEqual(@as(usize, 1), Order.syncs);
    try t.expectEqual(@as(usize, 1), Order.freed);
}
