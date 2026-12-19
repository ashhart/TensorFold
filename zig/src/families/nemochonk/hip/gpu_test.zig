//! NemoChonk's GPU checks on the real 3.12 bpw quant (TF_NEMOCHONK_EXL3): one MoE layer in float64, the forward.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const ffn = @import("ffn.zig");
const forward = @import("forward.zig");

const fmt = core.exl3_format;
const gpa = std.testing.allocator;
const io = std.testing.io;

/// One device with every kernel loaded, a stream and an arena: what a NemoChonk round runs on.
const Gpu = struct {
    r: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    l: hip.Launcher,
    arena: hip.Arena,

    fn open(arena_bytes: usize) !*Gpu {
        const g = try gpa.create(Gpu);
        errdefer gpa.destroy(g);
        g.r = try hip.Runtime.open();
        g.ctx = try hip.Context.init(&g.r, 0);
        g.stream = try hip.Stream.init(&g.r);
        g.l = try hip.Launcher.load(&g.r, .{}, hip.kernels.images);
        g.arena = try hip.Arena.init(&g.r, arena_bytes);
        return g;
    }

    fn close(g: *Gpu) void {
        g.arena.deinit();
        g.l.unload();
        g.stream.deinit();
        g.ctx.deinit();
        g.r.close();
        gpa.destroy(g);
    }

    fn ops(g: *Gpu) hip.ops.Ops {
        return .{ .l = &g.l, .bf16 = hip.Caps.of(hip.kernels.arch).?.act == .bf16, .stream = g.stream.handle, .arena = &g.arena };
    }

    fn upload(g: *Gpu, host: anytype) !hip.memory.DeviceBuffer {
        return hip.memory.DeviceBuffer.fromHost(&g.r, std.mem.sliceAsBytes(host));
    }

    fn download(g: *Gpu, comptime T: type, ptr: u64, n: usize) ![]T {
        const out = try gpa.alloc(T, n);
        errdefer gpa.free(out);
        const b: hip.memory.DeviceBuffer = .{ .r = &g.r, .ptr = @ptrFromInt(ptr), .len = n * @sizeOf(T) };
        try b.download(0, std.mem.sliceAsBytes(out));
        return out;
    }
};

fn checkpointDir() ?[]const u8 {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return null);
    return if (dir.len == 0) null else dir;
}

fn act(bits: u16, bf16: bool) f64 {
    if (bf16) return @as(f32, @bitCast(@as(u32, bits) << 16));
    return @as(f16, @bitCast(bits));
}

/// One trellis matrix [k, n] decoded in float64 by exl3_format, the host reference's weights.
const Dense = struct {
    w: []f64,
    k: usize,
    n: usize,

    fn of(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8) !Dense {
        var buf: [192]u8 = undefined;
        const tr = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{stem}));
        const k = tr.shape[0] * 16;
        const n = tr.shape[1] * 16;
        const words = try a.alloc(i16, tr.numel());
        @memcpy(std.mem.sliceAsBytes(words), tr.bytes);
        const suh = try a.alloc(f16, k);
        @memcpy(std.mem.sliceAsBytes(suh), (try ck.get(try std.fmt.bufPrint(&buf, "{s}.suh", .{stem}))).bytes);
        const svh = try a.alloc(f16, n);
        @memcpy(std.mem.sliceAsBytes(svh), (try ck.get(try std.fmt.bufPrint(&buf, "{s}.svh", .{stem}))).bytes);
        const w = try a.alloc(f64, k * n);
        const scratch = try a.alloc(f64, 2 * k * n);
        fmt.dequantize(.{ .halves = @intCast(tr.shape[2] / 8) }, .mul1, words, k / 16, n / 16, suh, svh, w, scratch);
        a.free(scratch);
        return .{ .w = w, .k = k, .n = n };
    }

    fn apply(m: Dense, a: std.mem.Allocator, x: []const f64) ![]f64 {
        const y = try a.alloc(f64, m.n);
        @memset(y, 0);
        for (x, 0..) |xv, i| for (y, m.w[i * m.n ..][0..m.n]) |*o, wv| {
            o.* += xv * wv;
        };
        return y;
    }
};

fn relu2(x: []f64, c: f64) void {
    for (x) |*v| {
        const t = @max(c * std.math.tanh(v.* / c), 0);
        v.* = t * t;
    }
}

fn rmsNorm(x: []f64, w: []const f32, eps: f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, w) |*v, g| v.* *= inv * g;
}

fn floats(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, name: []const u8) ![]f32 {
    const t = try core.quant.convert.float32(a, try ck.get(name));
    const v = try a.alloc(f32, t.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(v), t.bytes);
    return v;
}

fn rel(want: []const f64, got: []const f32) struct { err: f64, cos: f64 } {
    var e: f64 = 0;
    var nw: f64 = 0;
    var ng: f64 = 0;
    var dot: f64 = 0;
    for (want, got) |w, g| {
        e += (g - w) * (g - w);
        nw += w * w;
        ng += @as(f64, g) * g;
        dot += w * g;
    }
    return .{ .err = @sqrt(e / nw), .cos = dot / @sqrt(nw * ng) };
}

test "NemoChonk MoE layer: routed (VRAM and host tiers) and shared experts equal the float64 formula" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(256 << 20);
    defer g.close();
    // half the experts on the device, half read from host memory
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = c.experts / 2, .blocks = first + 1 });
    defer w.deinit();
    const m = w.layers[first].ffn.moe;
    const sh = ffn.Shape.of(&c);
    const o = g.ops();
    const rows = 2;
    var rng = std.Random.DefaultPrng.init(0x4E43);
    const s = try gpa.alloc(f32, rows * weights.streams * sh.d);
    defer gpa.free(s);
    for (s) |*v| v.* = rng.random().floatNorm(f32);
    const xf = try gpa.alloc(u16, rows * sh.d);
    defer gpa.free(xf);
    for (xf) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    var ds = try g.upload(s);
    defer ds.free();
    var dxf = try g.upload(xf);
    defer dxf.free();
    const x_sc = try ffn.shortcut(o, m, sh, @intFromPtr(ds.ptr), rows);
    var route: ffn.Route = undefined;
    const u = try ffn.moe(o, m, sh, x_sc, .{ .ptr = @intFromPtr(dxf.ptr), .kind = x_sc.kind }, rows, &route);
    try g.stream.synchronize();
    const bf = o.bf16;
    const xs = try g.download(u16, x_sc.ptr, rows * sh.d);
    defer gpa.free(xs);
    const pick = try g.download(i32, route.pick, rows * sh.top_k);
    defer gpa.free(pick);
    const wts = try g.download(f32, route.wts, rows * sh.top_k);
    defer gpa.free(wts);
    const got = try g.download(f32, u.ptr, rows * sh.d);
    defer gpa.free(got);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var name_buf: [160]u8 = undefined;
    const stem = try std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.ffn", .{c.blocks()[first].block_idx});
    const stem_len = stem.len;
    var nb: [192]u8 = undefined;
    const gate = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.gate.weight", .{stem}));
    const bias = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.router_biases", .{stem}));
    const lnorm = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_norm.weight", .{stem}));
    const x = try a.alloc([]f64, rows);
    const zsum = try a.alloc([]f64, rows);
    for (0..rows) |r| {
        x[r] = try a.alloc(f64, sh.d);
        for (x[r], xs[r * sh.d ..][0..sh.d]) |*v, b| v.* = act(b, bf);
        zsum[r] = try a.alloc(f64, sh.latent);
        @memset(zsum[r], 0);
        // the router in float64 against the device's picks and weights
        var score: [1024]f64 = undefined;
        var sum: f64 = 0;
        for (0..sh.experts) |e| {
            var l: f64 = 0;
            for (x[r], gate[e * sh.d ..][0..sh.d]) |xv, gv| l += xv * gv;
            score[e] = 1 / (1 + @exp(-l));
        }
        for (pick[r * sh.top_k ..][0..sh.top_k]) |p| sum += score[@intCast(p)];
        for (pick[r * sh.top_k ..][0..sh.top_k], wts[r * sh.top_k ..][0..sh.top_k], 0..) |p, wv, j| {
            try std.testing.expectApproxEqRel(score[@intCast(p)] / sum * sh.scale, @as(f64, wv), 1e-4);
            if (j > 0) try std.testing.expect(score[@intCast(pick[r * sh.top_k + j - 1])] + bias[@intCast(pick[r * sh.top_k + j - 1])] >= score[@intCast(p)] + bias[@intCast(p)] - 1e-6);
        }
    }
    const down = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_down_proj", .{stem}));
    const z = try a.alloc([]f64, rows);
    for (0..rows) |r| z[r] = try down.apply(a, x[r]);
    for (0..rows) |r| for (0..sh.top_k) |j| {
        const e: usize = @intCast(pick[r * sh.top_k + j]);
        const w1 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1", .{ stem[0..stem_len], e }));
        const h = try w1.apply(a, z[r]);
        relu2(h, sh.clamp);
        const w2 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2", .{ stem[0..stem_len], e }));
        const y = try w2.apply(a, h);
        for (zsum[r], y) |*acc, v| acc.* += v * wts[r * sh.top_k + j];
        a.free(w1.w);
        a.free(w2.w);
    };
    const up = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_up_proj", .{stem}));
    const s1 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.shared_w1", .{stem}));
    const s2 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.shared_w2", .{stem}));
    var worst_err: f64 = 0;
    var worst_cos: f64 = 1;
    for (0..rows) |r| {
        rmsNorm(zsum[r], lnorm, sh.eps);
        const want = try up.apply(a, zsum[r]);
        const xff = try a.alloc(f64, sh.d);
        for (xff, xf[r * sh.d ..][0..sh.d]) |*v, b| v.* = act(b, true);
        const hs = try s1.apply(a, xff);
        relu2(hs, sh.clamp);
        for (want, try s2.apply(a, hs)) |*v, add| v.* += add;
        const q = rel(want, got[r * sh.d ..][0..sh.d]);
        worst_err = @max(worst_err, q.err);
        worst_cos = @min(worst_cos, q.cos);
    }
    std.debug.print("  nemochonk MoE block {d}: worst relative rms error {e:.3}, worst cosine {d:.6}\n", .{ c.blocks()[first].block_idx, worst_err, worst_cos });
    // bf16 activations at z, the expert hidden, the routed sum and the latent norm: a few 1e-3
    try std.testing.expect(worst_err < 2e-2 and worst_cos > 0.9998);
}

test "NemoChonk forward without mixers: every block and the head give finite logits, the same bits twice" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const g = try Gpu.open(512 << 20);
    defer g.close();
    var free: usize = 0;
    var total: usize = 0;
    try hip.runtime.check(g.r.api.hipMemGetInfo(&free, &total));
    // trunk, head and slack first, the rest split evenly over the MoE layers (2,378,760 bytes an expert)
    const room = free -| (6 << 30);
    const resident = @min(c.experts, room / (2378760 * @as(usize, c.num_moe)));
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = resident });
    defer w.deinit();
    const tokens = [_]u32{ 1, 1000, 22 };
    const rows = tokens.len;
    const x = try gpa.alloc(f32, rows * c.hidden);
    defer gpa.free(x);
    try forward.embedRows(&w, &tokens, c.hidden, x);
    var dx = try g.upload(x);
    defer dx.free();
    var ds = try hip.memory.DeviceBuffer.alloc(&g.r, rows * weights.streams * c.hidden * 4);
    defer ds.free();
    var first: []f32 = &.{};
    defer gpa.free(first);
    for (0..2) |pass| {
        g.arena.reset();
        const o = g.ops();
        try forward.begin(o, @intFromPtr(ds.ptr), @intFromPtr(dx.ptr), rows, c.hidden);
        const lg = try forward.run(o, &w, &c, @intFromPtr(ds.ptr), rows);
        try g.stream.synchronize();
        const got = try g.download(f32, lg.ptr, rows * c.vocab);
        if (pass == 0) {
            first = got;
            for (got) |v| try std.testing.expect(std.math.isFinite(v));
        } else {
            defer gpa.free(got);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(first), std.mem.sliceAsBytes(got));
        }
    }
    std.debug.print("  nemochonk forward without mixers: {d} experts a layer resident, {d} logits a row finite\n", .{ resident, c.vocab });
}
