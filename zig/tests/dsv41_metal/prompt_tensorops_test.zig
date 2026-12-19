//! Non-contract h5 TensorOps projection and paired tiny-EXL3 prompt checks.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");
const testing = std.testing;
const ex = @import("exl3_proj").exl3_projection;
const moe = pkg.exl3_lane.x3_to_moe;
const prompt_rows: u32 = 64;
const steps = 4;
const limit: u32 = 1280;
const prompt_opts: pkg.prompt.Opts = .{ .chunk = 64, .head_rows = 128, .taps_rows = 128, .seg_min = 2 };
fn bf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
fn toBf(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
const Projection = struct { max_abs: f64, bound: f64 };
fn projectH5(device: mtl.Device, queue: mtl.Queue, exact: *const ex.Pipelines, tensor: *const moe.Pipelines, book: ex.format.Codebook, aligned4: bool, bm: u32, rows: u32, experts: u32) !Projection {
    const k = 256;
    const n = 256;
    try testing.expectEqual(bm, moe.chooseTileM(rows, experts));
    const width = ex.format.Width{ .halves = 5 };
    const tile_bytes = width.tileWords() * 2;
    const n_stride = tile_bytes + if (aligned4) @as(usize, 0) else 2;
    const k_stride = (n / 16) * n_stride;
    const storage = (k / 16 - 1) * k_stride + (n / 16 - 1) * n_stride + tile_bytes;
    const tb = try device.buffer(storage + 16, mtl.ResourceOptions.shared);
    defer tb.deinit();
    const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
    defer su.deinit();
    const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    defer sv.deinit();
    const xb = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const picks = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer picks.deinit();
    const desc_b = try device.buffer(experts * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer desc_b.deinit();
    const y_ref = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_got = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer y_got.deinit();
    const scratch = try device.buffer(try ex.scratchBytes(k, n, rows), mtl.ResourceOptions.shared);
    defer scratch.deinit();
    var prng = std.Random.DefaultPrng.init(0x5000 + bm + @intFromBool(aligned4) + 2 * @as(u64, @backingInt(book)));
    const rng = prng.random();
    for (tb.slice(u16, (storage + 16) / 2)) |*w| w.* = rng.int(u16);
    for (su.slice(u16, k)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (sv.slice(u16, n)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (xb.slice(u16, rows * k)) |*v| v.* = toBf(rng.float(f32) * 2 - 1);
    for (picks.slice(u32, rows), 0..) |*v, i| v.* = @intCast(i % experts);
    const m = ex.Matrix{
        .trellis = .{ .buffer = tb, .offset = if (aligned4) 0 else 2 },
        .suh = .{ .buffer = su },
        .svh = .{ .buffer = sv },
        .k = k,
        .n = n,
        .width = width,
        .codebook = book,
        .tile_k_stride = k_stride,
        .tile_n_stride = n_stride,
    };
    const ds = desc_b.slice(ex.ExpertDescriptor, experts);
    const one = try ex.descriptor(m);
    for (ds) |*d| d.* = one;
    const xv = ex.View{ .buffer = xb };
    const scratch_v = ex.View{ .buffer = scratch };
    const rr = ex.Rows{ .count = rows, .x_stride = k, .y_stride = n };
    const exact_pass = fixture.Pass.begin(queue);
    ex.useMatrix(exact_pass.e, m);
    try ex.encode(exact, exact_pass.e, m, xv, .{ .buffer = y_ref }, scratch_v, rr);
    try exact_pass.finish();
    const tensor_pass = fixture.Pass.begin(queue);
    for ([_]mtl.Buffer{ tb, su, sv, desc_b }) |b| tensor_pass.e.useResource(b, mtl.ResourceUsage.read);
    moe.encodeProjection(tensor, tensor_pass.e, .{ .buffer = desc_b }, .{ .buffer = picks }, xv, .{ .buffer = y_got }, rows, experts, 1, k, n, k, 0);
    try tensor_pass.finish();
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    const got = y_got.slice(u16, rows * n);
    const want = y_ref.slice(u16, rows * n);
    for (got, want) |g, w| {
        const gf = bf16(g);
        const wf = bf16(w);
        try testing.expect(std.math.isFinite(gf) and std.math.isFinite(wf));
        max_abs = @max(max_abs, @abs(gf - wf));
        max_ref = @max(max_ref, @abs(wf));
    }
    const depth = @as(f64, @floatFromInt(k + 32));
    const u = std.math.ldexp(@as(f64, 1.0), -24);
    const gamma = depth * u / (1.0 - depth * u);
    const bound = (gamma + std.math.ldexp(@as(f64, 1.0), -7)) * @max(1.0, max_ref);
    return .{ .max_abs = max_abs, .bound = bound };
}
test "h5 tensorops projection matches exl3_projection for mul1 and mcg, aligned4 and unaligned tiles at BM16 and BM32" {
    const device = try mtl.Device.init();
    defer device.deinit();
    try testing.expect(device.tensorUnits());
    const queue = try pkg.boot.openQueue(device, true);
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var tensor = try moe.Pipelines.load(device);
    defer tensor.deinit();
    for ([_]ex.format.Codebook{ .mul1, .mcg }) |book| {
        for ([_]bool{ true, false }) |aligned4| {
            for ([_]u32{ 16, 32 }) |bm| {
                const r = try projectH5(device, queue, &exact, &tensor, book, aligned4, bm, if (bm == 16) 120 else 512, if (bm == 16) 8 else 4);
                std.debug.print("PASS h5 {s} {s} BM={d}: max_abs {e:.3} higham {e:.3}\n", .{ @tagName(book), if (aligned4) "aligned4" else "unaligned", bm, r.max_abs, r.bound });
                try testing.expect(r.max_abs <= r.bound);
            }
        }
    }
}
const Run = struct {
    slot: pkg.kv.Slot,
    tail: pkg.prompt.Tail,
    p: pkg.prompt.Prompt,
    fn init(f: *ff.Fwd) !Run {
        const c = &f.r.c;
        var slot = try pkg.kv.Slot.init(f.a, f.r.device, c, limit);
        errdefer slot.deinit();
        var tail = try pkg.prompt.Tail.init(f.r.device, c, try pkg.prompt.tailRows(c, prompt_opts));
        errdefer tail.deinit();
        const p = try pkg.prompt.Prompt.init(f.r.device, c, prompt_opts, limit);
        return .{ .slot = slot, .tail = tail, .p = p };
    }
    fn deinit(r: *Run) void {
        r.p.deinit();
        r.tail.deinit();
        r.slot.deinit();
    }
};
fn env(f: *ff.Fwd, p: *const pkg.pipelines.Pipelines) pkg.prompt.Env {
    return .{ .c = &f.r.c, .p = p, .tables = &f.r.tables, .model = f.model(), .lookup = f.lookup(), .queue = f.r.queue };
}
fn decode(f: *ff.Fwd, p: *const pkg.pipelines.Pipelines, slot: *const pkg.kv.Slot, hist: []const u32, pos: u32) ![]const f32 {
    const c = &f.r.c;
    const look = c.engram_max_ngram - 1;
    try pkg.forward.prepare(&f.b, c, hist[pos..][0..1], hist[pos -| look..pos], f.lookup());
    try f.r.s.writeRows(c, pos, 1);
    var cx = f.r.ctx(slot, pos, 1);
    cx.p = p;
    const pass = fixture.Pass.begin(f.r.queue);
    try pkg.forward.encode(&cx, pass.e, f.model(), &f.b);
    try pass.finish();
    return f.b.logitsOf(c, 1);
}
fn argmax(v: []const f32) u32 {
    var best: usize = 0;
    for (v[1..], 1..) |x, i| if (x > v[best]) {
        best = i;
    };
    return @intCast(best);
}
fn finite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}
fn runCase(f: *ff.Fwd, pipes: *const pkg.pipelines.Pipelines, run: *Run, hist: []u32, logits: []f32, used: []u32) !void {
    try run.p.run(env(f, pipes), &run.slot, &run.tail, hist[0..prompt_rows]);
    const c = &f.r.c;
    const v = c.vocab;
    const last = run.p.logits(c)[(run.p.head - 1) * v ..][0..v];
    try testing.expect(finite(last));
    @memcpy(logits[0..v], last);
    var next = argmax(last);
    for (0..steps) |s| {
        const pos = prompt_rows + @as(u32, @intCast(s));
        used[s] = next;
        hist[pos] = next;
        const got = try decode(f, pipes, &run.slot, hist, pos);
        try testing.expect(finite(got));
        @memcpy(logits[(s + 1) * v ..][0..v], got);
        next = argmax(got);
    }
}
test "paired tiny EXL3 prompts match with TensorOps prefill off and on, with zero MoE fallback" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    c.layers = 1;
    c.compress_ratios = pkg.host.config.Ids.of(&.{1});
    c.kv_sources = pkg.host.config.Ids.of(&.{0});
    c.index_sources = pkg.host.config.Ids.of(&.{0});
    c.candidate_source = 0;
    c.engram_layers = pkg.host.config.Ids.of(&.{});
    c.dspark_targets = pkg.host.config.Ids.of(&.{});
    const f = try ff.Fwd.initWith(a, testing.io, c, limit, 0x51);
    defer f.deinit();
    const device = f.r.device;
    try testing.expect(device.tensorUnits());
    const off_x3 = if (f.r.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    try testing.expect(off_x3.tensorops_moe == null);
    var on = try pkg.pipelines.Pipelines.loadWith(a, device, &f.r.c, .{ .prefill_tensorops = .turbo });
    defer on.deinit();
    const on_x3 = if (on.x3) |*q| q else return error.Exl3PipelinesMissing;
    try testing.expect(on_x3.tensorops_moe != null);
    const xw = f.r.layers[0].x3 orelse return error.Exl3LayerMissing;
    const tables = xw.experts;
    const descs: [*]const ex.ExpertDescriptor = @ptrCast(@alignCast(tables.gate.buf.contents() + tables.gate.off));
    const mul1: u32 = @backingInt(ex.format.Codebook.mul1);
    var seen5 = false;
    var seen6 = false;
    for (0..tables.count) |i| {
        const d = descs[i];
        if (d.halves == 5 and d.codebook == mul1) seen5 = true;
        if (d.halves == 6) seen6 = true;
    }
    try testing.expect(seen5 and seen6);
    try testing.expect(pkg.exl3_lane.canTensorOpsMoE(on_x3, tables, c.hidden, c.expert_width, c.topk, 16));
    const hist = try ff.ids(a, &f.r.c, prompt_rows + steps, 0x52);
    defer a.free(hist);
    const v = f.r.c.vocab;
    const off_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(off_logits);
    const on_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(on_logits);
    var off_used: [steps]u32 = undefined;
    var on_used: [steps]u32 = undefined;
    var off_run = try Run.init(f);
    defer off_run.deinit();
    var on_run = try Run.init(f);
    defer on_run.deinit();
    try runCase(f, &f.r.p, &off_run, hist, off_logits, &off_used);
    moe.resetStats();
    try runCase(f, &on, &on_run, hist, on_logits, &on_used);
    const stats = moe.stats();
    try testing.expect(stats.tensorops > 0);
    try testing.expectEqual(@as(u64, 0), stats.fallback);
    try testing.expect(finite(off_logits) and finite(on_logits));
    var max_abs: f64 = 0;
    var sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (off_logits, on_logits) |x, y| {
        const d = x - y;
        max_abs = @max(max_abs, @abs(d));
        sq += d * d;
        ref_sq += y * y;
    }
    const rel_rms = @sqrt(sq / @max(ref_sq, 1e-30));
    try testing.expectEqualSlices(u32, &off_used, &on_used);
    try testing.expect(max_abs <= 1e-5);
    try testing.expect(rel_rms <= 1e-6);
    std.debug.print("PASS paired prompt: h5/h6, {d} tensorops MoE, 0 fallbacks, max_abs {e:.6}, rel_rms {e:.6}\n", .{ stats.tensorops, max_abs, rel_rms });
}
