//! NemoChonk FITQ 2.0 row and chunk invariance: exact decode, FP16 NAX dense, and BF16 gate.
const std = @import("std");
const metal = @import("metal");
const nc = @import("nc_fitq2");
const common = @import("metal_nemochonk_fitq2_common.zig");
const ref = @import("metal_nemochonk_fitq2_ref.zig");
const rig_ = @import("rig.zig");
const mref = @import("metal_nemochonk_fitq2_moe_ref.zig");
const Desc = @import("tensorfold").fitq2_moe_metal.ExpertDesc;

const kf = nc.kf;
const k16 = nc.k16;
const k16m = nc.k16m;

fn runExact(a: std.mem.Allocator, shared: *common.Shared, fx: *const ref.PackedDense, x: []const u16, rows: u32, out: []u8) !void {
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const ws = try rig.input(fx.streams);
    const wsr = try rig.input(fx.s_row);
    const wso = try rig.input(fx.out_signs);
    const wsi = try rig.input(if (fx.sign_in) |si| si else &.{});
    const xr = try rig.input(std.mem.sliceAsBytes(x));
    const yr = try rig.output(out.len);
    const es = try common.exactScratch(&rig);
    const w: kf.DenseW = .{
        .streams = common.ref(ws),
        .s_row = common.ref(wsr),
        .sign_in = if (fx.sign_in != null) common.ref(wsi) else null,
        .out_signs = common.ref(wso),
        .n = fx.n,
        .k = fx.k,
        .code = fx.code,
        .rot_in = fx.rot_in,
        .rot_out = fx.rot_out,
    };
    const pass = rig.begin();
    shared.exact.resetInd(pass.e, es);
    shared.exact.dense(pass.e, common.ref(xr), w, common.ref(yr), rows, fx.k, fx.n, 0, true, 0.0, 5, es);
    try rig.finish(pass);
    @memcpy(out, yr.buf.contents()[yr.off..][0..out.len]);
}

fn runPrefill(a: std.mem.Allocator, shared: *common.Shared, fx: *const ref.PackedDense, x: []const u16, rows: u32, out: []u8) !void {
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const ws = try rig.input(fx.streams);
    const wsr = try rig.input(fx.s_row);
    const wso = try rig.input(fx.out_signs);
    const wsi = try rig.input(if (fx.sign_in) |si| si else &.{});
    const xr = try rig.input(std.mem.sliceAsBytes(x));
    const yr = try rig.output(out.len);
    const es = try common.exactScratch(&rig);
    const w: kf.DenseW = .{
        .streams = common.ref(ws),
        .s_row = common.ref(wsr),
        .sign_in = if (fx.sign_in != null) common.ref(wsi) else null,
        .out_signs = common.ref(wso),
        .n = fx.n,
        .k = fx.k,
        .code = fx.code,
        .rot_in = fx.rot_in,
        .rot_out = fx.rot_out,
    };
    const pass = rig.begin();
    const px = k16.prepX(&shared.fp16, pass.e, common.ref(xr), rows, fx.k, fx.k, false, 0.0, es);
    _ = k16.densePrepared(&shared.fp16, pass.e, px, w, common.ref(yr), rows, fx.n, 0, false, es);
    try rig.finish(pass);
    @memcpy(out, yr.buf.contents()[yr.off..][0..out.len]);
}

fn runGate(a: std.mem.Allocator, shared: *common.Shared, w: []const u16, x: []const u16, n: u32, k: u32, rows: u32, out: []u8) !void {
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const wr = try rig.input(std.mem.sliceAsBytes(w));
    const xr = try rig.input(std.mem.sliceAsBytes(x));
    const yr = try rig.output(out.len);
    const es = try common.exactScratch(&rig);
    const pass = rig.begin();
    const px = k16.prepX(&shared.fp16, pass.e, common.ref(xr), rows, k, k, false, 0.0, es);
    _ = k16.gatePrepared(&shared.fp16, pass.e, px, common.ref(wr), common.ref(yr), rows, n, k, n, es);
    try rig.finish(pass);
    @memcpy(out, yr.buf.contents()[yr.off..][0..out.len]);
}

fn diffBits(a: []const u8, b: []const u8) usize {
    var n: usize = 0;
    for (a, b) |x, y| if (x != y) {
        n += 1;
    };
    return n;
}

fn makeX(a: std.mem.Allocator, rows: usize, k: usize, seed: u32) ![]u16 {
    const x = try a.alloc(u16, rows * k);
    var st = seed;
    for (x) |*v| {
        const r = ref.randNext(&st);
        v.* = ref.bf16OfF32(@as(f32, @floatFromInt(@as(i32, @intCast(r % 17)) - 8)) * 0.125);
    }
    return x;
}

fn exactInvariance(a: std.mem.Allocator, shared: *common.Shared) !usize {
    var bad: usize = 0;
    for ([_]u32{ 12, 14 }) |code| {
        var fx = try ref.makePackedDense(a, 128, 256, code, 128, 128, 0x31 + code, true);
        defer fx.deinit(a);
        const x = try makeX(a, 31, 256, 0xabcdef);
        defer a.free(x);
        const one = try a.alloc(u8, 31 * 128 * 4);
        defer a.free(one);
        try runExact(a, shared, &fx, x, 31, one);
        const split = try a.alloc(u8, 31 * 128 * 4);
        defer a.free(split);
        try runExact(a, shared, &fx, x, 30, split[0 .. 30 * 128 * 4]);
        try runExact(a, shared, &fx, x[30 * 256 ..][0..256], 1, split[30 * 128 * 4 ..][0 .. 128 * 4]);
        const single = try a.alloc(u8, 31 * 128 * 4);
        defer a.free(single);
        for (0..31) |r| {
            try runExact(a, shared, &fx, x[r * 256 ..][0..256], 1, single[r * 128 * 4 ..][0 .. 128 * 4]);
        }
        const d1 = diffBits(one, split);
        const d2 = diffBits(one, single);
        if (d1 != 0 or d2 != 0) {
            bad += 1;
            std.debug.print("FAIL nemochonk fitq2 decode invariance code={d}: 30+1={d} 31x1={d}\n", .{ code, d1, d2 });
        }
    }
    if (bad == 0) std.debug.print("PASS nemochonk fitq2 decode invariance: 31 rows vs 30+1 vs 31 single rows, diff_bits==0 (fq5 and fq6)\n", .{});
    return bad;
}

fn denseChunkInvariance(a: std.mem.Allocator, shared: *common.Shared, total: u32, chunk: u32) !usize {
    var bad: usize = 0;
    for ([_]u32{ 12, 14 }) |code| {
        var fx = try ref.makePackedDense(a, 64, 256, code, 128, 128, 0x1234 + code, true);
        defer fx.deinit(a);
        const x = try makeX(a, total, 256, 0x55550000 + total);
        defer a.free(x);
        const one = try a.alloc(u8, @as(usize, total) * 64 * 2);
        defer a.free(one);
        try runPrefill(a, shared, &fx, x, total, one);
        const parts = try a.alloc(u8, @as(usize, total) * 64 * 2);
        defer a.free(parts);
        var r0: u32 = 0;
        while (r0 < total) : (r0 += chunk) {
            const ch = @min(chunk, total - r0);
            try runPrefill(a, shared, &fx, x[@as(usize, r0) * 256 ..][0 .. @as(usize, ch) * 256], ch, parts[@as(usize, r0) * 64 * 2 ..][0 .. @as(usize, ch) * 64 * 2]);
        }
        const d = diffBits(one, parts);
        if (d != 0) {
            bad += 1;
            std.debug.print("FAIL nemochonk fitq2 prefill dense chunk invariance code={d} rows={d} chunks={d}: diff={d}\n", .{ code, total, chunk, d });
        }
    }
    return bad;
}

fn gateChunkInvariance(a: std.mem.Allocator, shared: *common.Shared, total: u32, chunk: u32) !usize {
    var bad: usize = 0;
    const n: u32 = 64;
    const k: u32 = 256;
    const w = try a.alloc(u16, @as(usize, n) * k);
    defer a.free(w);
    var st: u32 = 0x7777;
    for (w) |*v| v.* = ref.bf16OfF32(@as(f32, @floatFromInt(@as(i32, @intCast(ref.randNext(&st) % 2001)) - 1000)) / 1000.0);
    const x = try makeX(a, total, k, 0x8888);
    defer a.free(x);
    const one = try a.alloc(u8, @as(usize, total) * n * 4);
    defer a.free(one);
    try runGate(a, shared, w, x, n, k, total, one);
    const parts = try a.alloc(u8, @as(usize, total) * n * 4);
    defer a.free(parts);
    var r0: u32 = 0;
    while (r0 < total) : (r0 += chunk) {
        const ch = @min(chunk, total - r0);
        try runGate(a, shared, w, x[@as(usize, r0) * k ..][0 .. @as(usize, ch) * k], n, k, ch, parts[@as(usize, r0) * n * 4 ..][0 .. @as(usize, ch) * n * 4]);
    }
    const d = diffBits(one, parts);
    if (d != 0) {
        bad += 1;
        std.debug.print("FAIL nemochonk fitq2 prefill gate chunk invariance rows={d} chunks={d}: diff={d}\n", .{ total, chunk, d });
    }
    return bad;
}

pub fn run(a: std.mem.Allocator, shared: *common.Shared, only: ?[]const u8, seed: u64) !usize {
    _ = seed;
    if (only) |needle| if (std.mem.indexOf(u8, needle, "nemochonk fitq2") == null) return 0;
    var bad: usize = 0;
    bad += try exactInvariance(a, shared);
    if (!shared.hasTensor()) return bad;
    for ([_]u32{ 128, 192 }) |total| {
        bad += try denseChunkInvariance(a, shared, total, 64);
        bad += try gateChunkInvariance(a, shared, total, 64);
        bad += try moeChunkInvariance(a, shared, total, 64);
    }
    if (bad == 0) std.debug.print("PASS nemochonk fitq2 prefill chunk invariance: dense, gate and routed MoE 1x128 vs 2x64 and 1x192 vs 3x64, diff_bits==0\n", .{});
    return bad;
}

fn descs(gu: metal.Buffer, dn: metal.Buffer, mf: *const mref.MoeFixture, wg: usize, sg: usize) void {
    const gd = gu.slice(Desc, @intCast(mf.experts));
    const dd = dn.slice(Desc, @intCast(mf.experts));
    for (0..mf.experts) |i| {
        gd[i] = .{ .w_off = wg + mf.gu_w_off[i], .s_off = sg + mf.gu_s_off[i], .sin_off = 0, .sout_off = sg + mf.gu_sout_off[i], .slab_idx = 0 };
        dd[i] = .{ .w_off = wg + mf.dn_w_off[i], .s_off = sg + mf.dn_s_off[i], .sin_off = sg + mf.dn_sin_off[i], .sout_off = sg + mf.dn_sout_off[i], .slab_idx = 0 };
    }
}

fn runMoeChunk(a: std.mem.Allocator, shared: *common.Shared, mf: *const mref.MoeFixture, x: []const u16, rows: u32, topk: u32, tids: []const u32, out: []u8) !void {
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const xr = try rig.input(std.mem.sliceAsBytes(x));
    const tr = try rig.input(std.mem.sliceAsBytes(tids));
    const wr = try rig.input(mf.w_slab);
    const sr = try rig.input(mf.s_slab);
    const signr = try rig.input(mf.shared_sign);
    const gu_buf = try shared.device.buffer(@as(usize, mf.experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer gu_buf.deinit();
    const dn_buf = try shared.device.buffer(@as(usize, mf.experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer dn_buf.deinit();
    descs(gu_buf, dn_buf, mf, wr.off, sr.off);
    const outr = try rig.output(out.len);
    const es = try common.exactScratch(&rig);
    const layout = k16m.layout(es, rows, topk, mf.inter, mf.latent);
    const mw: kf.MoeW = .{
        .w_slab0 = wr.buf,
        .w_slab1 = wr.buf,
        .s_slab = sr.buf,
        .gu_descs = gu_buf,
        .dn_descs = dn_buf,
        .shared_gu_sign_in = common.ref(signr),
        .inter = mf.inter,
        .latent = mf.latent,
        .experts = mf.experts,
        .code = 9,
    };
    if (!k16m.canMoe(&shared.moe, &mw, rows, topk, es)) return error.CannotRunMoeChunk;
    const pass = rig.begin();
    k16m.bucketOnly(&shared.exact, pass.e, &mw, layout, common.ref(tr), topk, es);
    k16m.splitOnly(&shared.moe, pass.e, &mw, layout, topk);
    k16m.moeChunk(&shared.fp16, &shared.moe, &shared.exact, pass.e, &mw, common.ref(xr), common.ref(tr), common.ref(outr), rows, topk, 16.0, es);
    try rig.finish(pass);
    @memcpy(out, outr.buf.contents()[outr.off..][0..out.len]);
}

fn moeChunkInvariance(a: std.mem.Allocator, shared: *common.Shared, total: u32, chunk: u32) !usize {
    const topk: u32 = 2;
    const latent: u32 = 256;
    var mf = try mref.makeMoe(a, 4, latent, 512, 9, 0x900d + total);
    defer mf.deinit();
    const x = try makeX(a, total, latent, 0x5151 + total);
    defer a.free(x);
    const pairs = @as(usize, total) * topk;
    const tids = try a.alloc(u32, pairs);
    defer a.free(tids);
    for (0..pairs) |i| tids[i] = if (i < 150) 0 else 1;
    const one = try a.alloc(u8, pairs * latent * 2);
    defer a.free(one);
    try runMoeChunk(a, shared, &mf, x, total, topk, tids, one);
    const parts = try a.alloc(u8, pairs * latent * 2);
    defer a.free(parts);
    var r0: u32 = 0;
    while (r0 < total) : (r0 += chunk) {
        const ch = @min(chunk, total - r0);
        const p0 = @as(usize, r0) * topk;
        try runMoeChunk(a, shared, &mf, x[@as(usize, r0) * latent ..][0 .. @as(usize, ch) * latent], ch, topk, tids[p0..][0 .. @as(usize, ch) * topk], parts[p0 * latent * 2 ..][0 .. @as(usize, ch) * topk * latent * 2]);
    }
    const d = diffBits(one, parts);
    if (d != 0) std.debug.print("FAIL nemochonk fitq2 prefill moe chunk invariance rows={d} chunks={d}: diff={d}\n", .{ total, chunk, d });
    return if (d == 0) 0 else 1;
}
