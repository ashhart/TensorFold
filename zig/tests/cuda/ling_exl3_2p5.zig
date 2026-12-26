//! `ling-exl3-2p5`: synthetic 2.5 bpw (halves=5) EXL3 dense + grouped MoE parity for mul1 and mcg (TP=1 & TP=2).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ling = @import("ling_cuda");
const check = @import("check.zig");

const ef = core.exl3_format;
const fixture = core.checkpoint_fixture;
const mcg_val = std.mem.toBytes(@as(u32, 0xCBAC1FED));
const mul1_val = std.mem.toBytes(@as(u32, 0x83DCD12D));

fn bfToF64(u: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, u) << 16)));
}

fn f32ToBf(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn silu(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Host f64 matrix W [k][n] from EXL3 trellis + suh/svh: diag(suh) @ H @ Wq @ H @ diag(svh).
fn dequant(a: std.mem.Allocator, cb: ef.Codebook, trellis: []const i16, suh: []const f16, svh: []const f16, k: usize, n: usize) ![]f64 {
    const wq = try a.alloc(f16, k * n);
    defer a.free(wq);
    ef.unpack(.{ .halves = 5 }, cb, trellis, k / 16, n / 16, wq);
    const wf = try a.alloc(f64, k * n);
    for (wf, wq) |*d, v| d.* = @floatCast(v);
    ef.rotate(wf, k, n, 0);
    ef.rotate(wf, k, n, 1);
    for (0..k) |r| {
        const sr: f64 = @floatCast(suh[r]);
        for (0..n) |c| wf[r * n + c] *= sr * @as(f64, @floatCast(svh[c]));
    }
    return wf;
}

const SynthMat = struct { trellis: []i16, suh: []f16, svh: []f16, wf: []f64 };

fn makeMat(a: std.mem.Allocator, rng: std.Random, cb: ef.Codebook, n: usize, k: usize, scale: f64) !SynthMat {
    const words: usize = 5 * 8;
    const trellis = try a.alloc(i16, (k / 16) * (n / 16) * words);
    for (trellis) |*t| t.* = rng.int(i16);
    const suh = try a.alloc(f16, k);
    for (suh) |*s| s.* = @floatCast(scale * (if (rng.boolean()) @as(f64, 1.0) else -1.0));
    const svh = try a.alloc(f16, n);
    for (svh) |*s| s.* = @floatCast(0.5 + 0.5 * rng.float(f64));
    const wf = try dequant(a, cb, trellis, suh, svh, k, n);
    return .{ .trellis = trellis, .suh = suh, .svh = svh, .wf = wf };
}

fn addMat(a: std.mem.Allocator, entries: *std.ArrayList(fixture.Entry), name: []const u8, m: SynthMat, n: usize, k: usize, cb: ef.Codebook) !void {
    const sh_t = try a.dupe(usize, &.{ k / 16, n / 16, 40 });
    const sh_u = try a.dupe(usize, &.{k});
    const sh_v = try a.dupe(usize, &.{n});
    const sh_1 = try a.dupe(usize, &.{1});
    try entries.appendSlice(a, &.{
        .{ .name = try std.fmt.allocPrint(a, "{s}.trellis", .{name}), .dtype = "I16", .shape = sh_t, .bytes = std.mem.sliceAsBytes(m.trellis) },
        .{ .name = try std.fmt.allocPrint(a, "{s}.suh", .{name}), .dtype = "F16", .shape = sh_u, .bytes = std.mem.sliceAsBytes(m.suh) },
        .{ .name = try std.fmt.allocPrint(a, "{s}.svh", .{name}), .dtype = "F16", .shape = sh_v, .bytes = std.mem.sliceAsBytes(m.svh) },
        .{
            .name = try std.fmt.allocPrint(a, "{s}.{s}", .{ name, if (cb == .mcg) "mcg" else "mul1" }),
            .dtype = "I32",
            .shape = sh_1,
            .bytes = if (cb == .mcg) &mcg_val else &mul1_val,
        },
    });
}

fn matmulRef(x: []const u16, wf: []const f64, rows: usize, k: usize, n: usize, out: []f64) void {
    for (0..rows) |r| {
        for (0..n) |c| {
            var s: f64 = 0;
            for (0..k) |j| s += bfToF64(x[r * k + j]) * wf[j * n + c];
            out[r * n + c] = s;
        }
    }
}

fn maxRel(got_bf: []const u16, want: []const f64) f64 {
    var worst: f64 = 0;
    var scale: f64 = 1e-6;
    for (want) |w| scale = @max(scale, @abs(w));
    for (got_bf, want) |g, w| worst = @max(worst, @abs(bfToF64(g) - w) / scale);
    return worst;
}

fn runOne(gpu: check.Gpu, s: cuda.Stream, m: *const ling.graph.Modules, pack: *const cuda.modelopt.Packer, cb: ef.Codebook) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(if (cb == .mcg) 0x25c9 else 0x25a1);
    const rng = prng.random();

    const D: usize = 256;
    const K: usize = 512;
    const N: usize = 256;
    const I: usize = 256;
    const E: usize = 4;
    const lim: f32 = 10.0;

    const lin = try makeMat(a, rng, cb, N, K, 0.25);
    var eg: [E]SynthMat = undefined;
    var eu: [E]SynthMat = undefined;
    var ed: [E]SynthMat = undefined;
    for (0..E) |e| {
        eg[e] = try makeMat(a, rng, cb, I, D, 0.4);
        eu[e] = try makeMat(a, rng, cb, I, D, 0.4);
        ed[e] = try makeMat(a, rng, cb, D, I, 0.25);
    }

    var entries: std.ArrayList(fixture.Entry) = .empty;
    try addMat(a, &entries, "dense_proj", lin, N, K, cb);
    for (0..E) |e| {
        try addMat(a, &entries, try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.gate_proj", .{e}), eg[e], I, D, cb);
        try addMat(a, &entries, try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.up_proj", .{e}), eu[e], I, D, cb);
        try addMat(a, &entries, try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.down_proj", .{e}), ed[e], D, I, cb);
    }

    const dir = if (cb == .mcg) "/tmp/tf_ling_exl3_2p5_mcg" else "/tmp/tf_ling_exl3_2p5_mul1";
    std.Io.Dir.cwd().createDirPath(gpu.io, dir) catch {};
    var out_dir = try std.Io.Dir.cwd().openDir(gpu.io, dir, .{});
    defer out_dir.close(gpu.io);
    try fixture.write(a, gpu.io, out_dir, "model.safetensors", entries.items);
    var ck = try core.Checkpoint.openModel(gpu.gpa, gpu.io, dir);
    defer ck.close();

    var cfg: ling.config.Config = std.mem.zeroes(ling.config.Config);
    cfg.quant = .exl3;
    cfg.codebook = if (cb == .mcg) .mcg else .mul1;
    var store: ling.weights.Store = .{ .gpa = gpu.gpa, .d = gpu.d };
    defer store.deinit();
    var rd: ling.weights.proj.Reader = .{ .gpa = gpu.gpa, .stream = s, .pack = pack, .ck = &ck, .c = &cfg, .store = &store };

    // 1. Dense linear (TP=1 and TP=2 row/col cuts) at decode (4 rows) and prompt (32 rows).
    const w_full = try rd.linear("dense_proj", N, K);
    const w_out0 = try ling.weights.cuts.linear(&rd, "dense_proj", N, K, .{ .out = &.{.{ .lo = 0, .hi = N / 2 }} });
    const w_out1 = try ling.weights.cuts.linear(&rd, "dense_proj", N, K, .{ .out = &.{.{ .lo = N / 2, .hi = N }} });
    const w_in0 = try ling.weights.cuts.linear(&rd, "dense_proj", N, K, .{ .in = .{ .lo = 0, .hi = K / 2 } });
    const w_in1 = try ling.weights.cuts.linear(&rd, "dense_proj", N, K, .{ .in = .{ .lo = K / 2, .hi = K } });

    var d_x = try cuda.DeviceBuffer.alloc(gpu.d, 32 * K * 2);
    defer d_x.free();
    var d_y = try cuda.DeviceBuffer.alloc(gpu.d, 32 * N * 2);
    defer d_y.free();
    var d_y2 = try cuda.DeviceBuffer.alloc(gpu.d, 32 * N * 2);
    defer d_y2.free();
    var d_part = try cuda.DeviceBuffer.alloc(gpu.d, 1024);
    defer d_part.free();

    const hx = try a.alloc(u16, 32 * K);
    for (hx) |*v| v.* = f32ToBf(@floatCast((rng.float(f64) - 0.5) * 1.5));
    try d_x.upload(0, std.mem.sliceAsBytes(hx));

    for ([_]struct { rows: usize, prompt: bool }{ .{ .rows = 4, .prompt = false }, .{ .rows = 32, .prompt = true } }) |tc| {
        const ops: ling.graph.Ops = .{ .m = m, .s = s, .prompt = tc.prompt, .part = d_part.ptr };
        const ref = try a.alloc(f64, tc.rows * N);
        matmulRef(hx[0 .. tc.rows * K], lin.wf, tc.rows, K, N, ref);

        try ops.mm(w_full, d_x.ptr, K, tc.rows, d_y.ptr);
        try s.synchronize();
        const got = try a.alloc(u16, tc.rows * N);
        try d_y.download(0, std.mem.sliceAsBytes(got));
        const err_tp1 = maxRel(got, ref);

        // TP=2 output-sliced: rank 0 [0..N/2), rank 1 [N/2..N).
        try ops.mm(w_out0, d_x.ptr, K, tc.rows, d_y.ptr);
        try ops.mm(w_out1, d_x.ptr, K, tc.rows, d_y2.ptr);
        try s.synchronize();
        const g0 = try a.alloc(u16, tc.rows * (N / 2));
        const g1 = try a.alloc(u16, tc.rows * (N / 2));
        try d_y.download(0, std.mem.sliceAsBytes(g0));
        try d_y2.download(0, std.mem.sliceAsBytes(g1));
        const joined = try a.alloc(u16, tc.rows * N);
        for (0..tc.rows) |r| {
            @memcpy(joined[r * N ..][0 .. N / 2], g0[r * (N / 2) ..][0 .. N / 2]);
            @memcpy(joined[r * N + N / 2 ..][0 .. N / 2], g1[r * (N / 2) ..][0 .. N / 2]);
        }
        const err_out = maxRel(joined, ref);

        // TP=2 input-sliced: rank 0 K[0..K/2) + rank 1 K[K/2..K).
        var hx0 = try a.alloc(u16, tc.rows * (K / 2));
        var hx1 = try a.alloc(u16, tc.rows * (K / 2));
        for (0..tc.rows) |r| {
            @memcpy(hx0[r * (K / 2) ..][0 .. K / 2], hx[r * K ..][0 .. K / 2]);
            @memcpy(hx1[r * (K / 2) ..][0 .. K / 2], hx[r * K + K / 2 ..][0 .. K / 2]);
        }
        var d_x0 = try cuda.DeviceBuffer.alloc(gpu.d, hx0.len * 2);
        defer d_x0.free();
        var d_x1 = try cuda.DeviceBuffer.alloc(gpu.d, hx1.len * 2);
        defer d_x1.free();
        try d_x0.upload(0, std.mem.sliceAsBytes(hx0));
        try d_x1.upload(0, std.mem.sliceAsBytes(hx1));
        try ops.mm(w_in0, d_x0.ptr, K / 2, tc.rows, d_y.ptr);
        try ops.mm(w_in1, d_x1.ptr, K / 2, tc.rows, d_y2.ptr);
        try ops.add(d_y.ptr, d_y2.ptr, d_y.ptr, tc.rows * N);
        try s.synchronize();
        try d_y.download(0, std.mem.sliceAsBytes(got));
        const err_in = maxRel(got, ref);
        std.debug.print("RESULT ling-exl3-2p5 {t} dense rows={d} prompt={}: tp1={d:.5} tp2_out={d:.5} tp2_in={d:.5}\n", .{ cb, tc.rows, tc.prompt, err_tp1, err_out, err_in });
        try check.expect(err_tp1 < 0.02 and err_out < 0.02 and err_in < 0.02, "{t} 2.5bpw dense rows={d} within tolerance", .{ cb, tc.rows });
    }

    // 2. Grouped MoE experts (TP=1 and TP=2 width-cut) with Ling clamp order (after=true, limit=10).
    const r_tp1 = try rd.experts(0, E, I, D, lim, null, 0, 1);
    const r_r0 = try rd.experts(0, E, I, D, lim, .{ .lo = 0, .hi = I / 2 }, 0, 2);
    const r_r1 = try rd.experts(0, E, I, D, lim, .{ .lo = I / 2, .hi = I }, 1, 2);
    try check.expect(r_tp1 == .grouped and r_r0 == .grouped and r_r1 == .grouped, "2.5bpw experts loaded grouped", .{});

    const slots: usize = 3; // 2 routed + 1 shared sentinel (E)
    const rows: usize = 8;
    const pairs = rows * slots;
    const hxm = try a.alloc(u16, rows * D);
    for (hxm) |*v| v.* = f32ToBf(@floatCast((rng.float(f64) - 0.5) * 4.0));
    const hpick = try a.alloc(i32, pairs);
    for (0..rows) |r| {
        hpick[r * slots + 0] = @intCast((r * 2) % E);
        hpick[r * slots + 1] = @intCast((r * 2 + 1) % E);
        hpick[r * slots + 2] = @intCast(E);
    }

    var d_xm = try cuda.DeviceBuffer.alloc(gpu.d, rows * D * 2);
    defer d_xm.free();
    try d_xm.upload(0, std.mem.sliceAsBytes(hxm));
    var d_pick = try cuda.DeviceBuffer.alloc(gpu.d, pairs * 4);
    defer d_pick.free();
    try d_pick.upload(0, std.mem.sliceAsBytes(hpick));
    var d_act = try cuda.DeviceBuffer.alloc(gpu.d, pairs * I * 2);
    defer d_act.free();
    var d_ey = try cuda.DeviceBuffer.alloc(gpu.d, pairs * D * 2);
    defer d_ey.free();
    var d_ey1 = try cuda.DeviceBuffer.alloc(gpu.d, pairs * D * 2);
    defer d_ey1.free();
    const max_items = cuda.grouped.maxItems(pairs, E + 1, 16);
    var d_mem = try cuda.DeviceBuffer.alloc(gpu.d, pairs * 4);
    defer d_mem.free();
    var d_it = try cuda.DeviceBuffer.alloc(gpu.d, max_items * 12);
    defer d_it.free();
    var d_cnt = try cuda.DeviceBuffer.alloc(gpu.d, 8);
    defer d_cnt.free();
    var d_rnk = try cuda.DeviceBuffer.alloc(gpu.d, pairs * 4);
    defer d_rnk.free();
    var d_hst = try cuda.DeviceBuffer.alloc(gpu.d, 4);
    defer d_hst.free();
    const plan: cuda.grouped.Plan = .{ .members = d_mem.ptr, .items = d_it.ptr, .counts = d_cnt.ptr, .rank = d_rnk.ptr, .hist = d_hst.ptr };

    try m.router.route(s, d_pick.ptr, pairs, E + 1, 16, plan);
    const g = m.grouped();
    const skip: i32 = @intCast(E);

    // Host reference per routed pair.
    const ref_m = try a.alloc(f64, pairs * D);
    @memset(ref_m, 0);
    const gv = try a.alloc(f64, I);
    const uv = try a.alloc(f64, I);
    const act = try a.alloc(f64, I);
    for (0..pairs) |p| {
        const ex_id = hpick[p];
        if (ex_id >= E) continue;
        const e: usize = @intCast(ex_id);
        const r = p / slots;
        matmulRef(hxm[r * D ..][0..D], eg[e].wf, 1, D, I, gv);
        matmulRef(hxm[r * D ..][0..D], eu[e].wf, 1, D, I, uv);
        for (0..I) |j| {
            const sg = silu(gv[j]);
            act[j] = @min(sg, @as(f64, lim)) * std.math.clamp(uv[j], -@as(f64, lim), @as(f64, lim));
        }
        for (0..D) |c| {
            var acc: f64 = 0;
            for (0..I) |j| acc += act[j] * ed[e].wf[j * D + c];
            ref_m[p * D + c] = acc;
        }
    }

    try d_ey.fill8(0, s.handle);
    try g.decode(s, .up, .{ .x = d_xm.ptr, .stride = D, .slots = slots }, r_tp1.grouped, plan, d_act.ptr, max_items, pairs, 16, skip);
    try g.decode(s, .down_bf16, .{ .x = d_act.ptr, .stride = I }, r_tp1.grouped, plan, d_ey.ptr, max_items, pairs, 16, skip);
    try s.synchronize();
    const got_m = try a.alloc(u16, pairs * D);
    try d_ey.download(0, std.mem.sliceAsBytes(got_m));
    const err_moe1 = maxRel(got_m, ref_m);

    // TP=2 routed MoE: rank 0 [0..I/2) + rank 1 [I/2..I).
    try d_ey.fill8(0, s.handle);
    try d_ey1.fill8(0, s.handle);
    try g.decode(s, .up, .{ .x = d_xm.ptr, .stride = D, .slots = slots }, r_r0.grouped, plan, d_act.ptr, max_items, pairs, 16, skip);
    try g.decode(s, .down_bf16, .{ .x = d_act.ptr, .stride = I / 2 }, r_r0.grouped, plan, d_ey.ptr, max_items, pairs, 16, skip);
    try g.decode(s, .up, .{ .x = d_xm.ptr, .stride = D, .slots = slots }, r_r1.grouped, plan, d_act.ptr, max_items, pairs, 16, skip);
    try g.decode(s, .down_bf16, .{ .x = d_act.ptr, .stride = I / 2 }, r_r1.grouped, plan, d_ey1.ptr, max_items, pairs, 16, skip);
    const ops_d: ling.graph.Ops = .{ .m = m, .s = s, .prompt = false, .part = d_part.ptr };
    try ops_d.add(d_ey.ptr, d_ey1.ptr, d_ey.ptr, pairs * D);
    try s.synchronize();
    try d_ey.download(0, std.mem.sliceAsBytes(got_m));
    const err_moe2 = maxRel(got_m, ref_m);

    std.debug.print("RESULT ling-exl3-2p5 {t} moe (limit=10, after=true): tp1={d:.5} tp2={d:.5}\n", .{ cb, err_moe1, err_moe2 });
    try check.expect(err_moe1 < 0.02 and err_moe2 < 0.02, "{t} 2.5bpw grouped MoE within tolerance", .{cb});
}

pub fn run(gpu: check.Gpu) !void {
    var m = try ling.graph.Modules.load(gpu.d, gpu.ctx);
    defer m.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var pack = try cuda.modelopt.Packer.load(gpu.d);
    defer pack.unload();
    try runOne(gpu, s, &m, &pack, .mul1);
    try runOne(gpu, s, &m, &pack, .mcg);
    check.pass("ling-exl3-2p5: 2.5 bpw (halves=5) mul1 & mcg dense + grouped MoE match f64 at TP=1 and TP=2", .{});
}

/// Smoke-load a real Ling-3.3 DSpark checkpoint directory on GPU at rank/world.
pub fn runDsparkLoad(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    if (rest.len < 2) return error.MissingArgument;
    const cfg_path = rest[0];
    const ds_dir = rest[1];
    const rank: u32 = if (rest.len > 2) try std.fmt.parseInt(u32, rest[2], 10) else 0;
    const world: u32 = if (rest.len > 3) try std.fmt.parseInt(u32, rest[3], 10) else 1;
    const raw = try std.Io.Dir.cwd().readFileAlloc(gpu.io, cfg_path, gpu.gpa, .limited(8 << 20));
    defer gpu.gpa.free(raw);
    var why: ling.config.Why = .{};
    const tc = try ling.config.parse(gpu.gpa, raw, &why);
    var m = try ling.graph.Modules.load(gpu.d, gpu.ctx);
    defer m.deinit();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var pack = try cuda.modelopt.Packer.load(gpu.d);
    defer pack.unload();
    const t0 = check.now(gpu.io);
    var w = try ling.dspark_weights.load(gpu.gpa, gpu.io, gpu.d, s, &m, &pack, ds_dir, &tc, rank, world);
    defer w.deinit();
    const dt_ms = @as(f64, @floatFromInt(check.now(gpu.io) - t0)) / 1e6;
    var bytes: u64 = 0;
    for (w.store.buffers.items) |b| bytes += b.len;
    const est = try ling.dspark_weights.rankBytes(gpu.gpa, gpu.io, ds_dir, &tc, world);
    std.debug.print("RESULT ling-dspark-load rank={d}/{d}: {d}L {d}E block={d} window={d} conf={} gpu_mib={d:.1} est_mib={d:.1} in {d:.1} ms\n", .{ rank, world, w.c.layers, w.c.experts, w.c.block, w.c.window, w.has_conf, @as(f64, @floatFromInt(bytes)) / (1 << 20), @as(f64, @floatFromInt(est)) / (1 << 20), dt_ms });
    check.pass("ling-dspark-load: loaded {s} cleanly on rank {d}/{d}", .{ ds_dir, rank, world });
}
