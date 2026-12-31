//! Qwen3.6-35B-A3B (qwen3_5_moe) Living Weights host pocket math, layout, link checks, and MoE backward (#1802).
const std = @import("std");
const living = @import("living");
const core = @import("core");

const Allocator = std.mem.Allocator;

/// Living Weights family descriptor for Qwen3.6-35B-A3B (gated SwiGLU shared expert, 4-bit groups of 64).
pub const family: living.Family = living.families.qwen3_5_moe;

pub const max_pocket: usize = 128;
pub const group_size: usize = 64;

/// Builds the qwen3_5_moe pocket layout: every layer carries a gated shared-expert pocket; all but last learn.
pub fn layout(hidden: usize, layers: usize, shared_width: usize, pocket_written: usize) !living.Layout {
    if (layers < 2 or layers > living.family.max_layers or pocket_written >= shared_width) return error.BadConfig;
    var every: living.Layers = .empty;
    for (0..layers) |l| every.set(l);
    return .fromExperts(hidden, shared_width - pocket_written, layers, every);
}

/// Exact FP32 reference forward for the gated shared-expert pocket (matches Metal GPU and trainer forward).
pub fn forwardPocketRef(
    x_bf16: []const u16,
    gate: []const f32,
    up: []const f32,
    down: []const f32,
    shared_gate_logit: []const f32,
    row_scales: []const f32,
    y_bf16: []u16,
    rows: usize,
    hidden: usize,
    used: usize,
) void {
    if (used == 0) return;
    for (0..rows) |r| {
        const rs = row_scales[r];
        if (rs == 0.0) continue;
        const g_shared = 1.0 / (1.0 + @exp(-shared_gate_logit[r]));
        const xr = x_bf16[r * hidden ..][0..hidden];
        const yr = y_bf16[r * hidden ..][0..hidden];
        var z_buf: [max_pocket]f32 = undefined;
        for (0..used) |q| {
            var sg: f32 = 0.0;
            var su: f32 = 0.0;
            const gr = gate[q * hidden ..][0..hidden];
            const ur = up[q * hidden ..][0..hidden];
            for (0..hidden) |i| {
                const xv: f32 = @bitCast(@as(u32, xr[i]) << 16);
                sg += xv * gr[i];
                su += xv * ur[i];
            }
            const silu_g = sg / (1.0 + @exp(-sg));
            z_buf[q] = rs * g_shared * silu_g * su;
        }
        for (0..hidden) |j| {
            var acc: f32 = 0.0;
            for (0..used) |q| acc += z_buf[q] * down[q * hidden + j];
            const prev: f32 = @bitCast(@as(u32, yr[j]) << 16);
            yr[j] = core.bf16_round.bits(prev + acc);
        }
    }
}

/// Packed 4-bit MLX affine group-64 matrix [rows, cols] read in place without unpacking full expert tables.
pub const PackedQ4 = struct {
    words: []const u32,
    scales: []const u16,
    biases: []const u16,
    rows: usize,
    cols: usize,

    pub inline fn get(self: PackedQ4, r: usize, c: usize) f64 {
        const w = self.words[r * (self.cols / 8) + (c / 8)];
        const code: u4 = @truncate(w >> @intCast((c % 8) * 4));
        const g = r * (self.cols / group_size) + (c / group_size);
        const s: f32 = @bitCast(@as(u32, self.scales[g]) << 16);
        const b: f32 = @bitCast(@as(u32, self.biases[g]) << 16);
        return @as(f64, s) * @as(f64, @floatFromInt(code)) + @as(f64, b);
    }
};

/// Packed group-64 MoE layer with routed experts, router, and gated shared expert for exact backward checks.
pub const MoeLayer = struct {
    hidden: usize,
    inter: usize,
    experts: usize,
    topk: usize,
    router: []const f64, // [experts, hidden]
    shared_gate_w: []const f64, // [hidden]
    shared_gate: PackedQ4, // [inter, hidden]
    shared_up: PackedQ4, // [inter, hidden]
    shared_down: PackedQ4, // [hidden, inter]
    routed_gate: []const PackedQ4, // [experts] of [inter, hidden]
    routed_up: []const PackedQ4, // [experts] of [inter, hidden]
    routed_down: []const PackedQ4, // [experts] of [hidden, inter]
};

inline fn silu64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

inline fn siluDeriv64(x: f64) f64 {
    const sig = 1.0 / (1.0 + @exp(-x));
    return sig * (1.0 + x * (1.0 - sig));
}

fn matvecPacked(m: PackedQ4, x: []const f64, out: []f64) void {
    for (0..m.rows) |r| {
        var acc: f64 = 0.0;
        for (0..m.cols) |c| acc += m.get(r, c) * x[c];
        out[r] = acc;
    }
}

fn matvecPackedTAdd(m: PackedQ4, dy: []const f64, scale: f64, dx: []f64) void {
    for (0..m.rows) |r| {
        const d = dy[r] * scale;
        for (0..m.cols) |c| dx[c] += m.get(r, c) * d;
    }
}

/// Exact float64 forward for one Qwen3.6-35B-A3B MoE row reading packed group-64 expert tables in place.
pub fn moeForwardExact(a: Allocator, layer: MoeLayer, x: []const f64, out: []f64) !void {
    const h = layer.hidden;
    const inter = layer.inter;
    const logits = try a.alloc(f64, layer.experts);
    defer a.free(logits);
    for (0..layer.experts) |e| {
        var s: f64 = 0.0;
        for (0..h) |i| s += layer.router[e * h + i] * x[i];
        logits[e] = s;
    }
    const order = try a.alloc(usize, layer.experts);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const Cmp = struct {
        v: []const f64,
        fn less(ctx: @This(), lhs: usize, rhs: usize) bool {
            return ctx.v[lhs] > ctx.v[rhs];
        }
    };
    std.mem.sort(usize, order, Cmp{ .v = logits }, Cmp.less);

    var max_l: f64 = -std.math.inf(f64);
    for (order[0..layer.topk]) |e| max_l = @max(max_l, logits[e]);
    const probs = try a.alloc(f64, layer.topk);
    defer a.free(probs);
    var denom: f64 = 0.0;
    for (order[0..layer.topk], 0..) |e, k| {
        probs[k] = @exp(logits[e] - max_l);
        denom += probs[k];
    }
    for (probs) |*p| p.* /= denom;

    @memset(out, 0.0);
    const gv = try a.alloc(f64, inter);
    defer a.free(gv);
    const uv = try a.alloc(f64, inter);
    defer a.free(uv);
    const act = try a.alloc(f64, inter);
    defer a.free(act);
    const ey = try a.alloc(f64, h);
    defer a.free(ey);

    for (order[0..layer.topk], 0..) |e, k| {
        matvecPacked(layer.routed_gate[e], x, gv);
        matvecPacked(layer.routed_up[e], x, uv);
        for (0..inter) |j| act[j] = silu64(gv[j]) * uv[j];
        matvecPacked(layer.routed_down[e], act, ey);
        for (0..h) |i| out[i] += probs[k] * ey[i];
    }

    var sg_logit: f64 = 0.0;
    for (0..h) |i| sg_logit += layer.shared_gate_w[i] * x[i];
    const sg = 1.0 / (1.0 + @exp(-sg_logit));
    matvecPacked(layer.shared_gate, x, gv);
    matvecPacked(layer.shared_up, x, uv);
    for (0..inter) |j| act[j] = silu64(gv[j]) * uv[j];
    matvecPacked(layer.shared_down, act, ey);
    for (0..h) |i| out[i] += sg * ey[i];
}

pub const BackwardFlags = struct {
    include_router_gate: bool = true,
    include_shared_gate: bool = true,
};

/// Exact MoE backward reading packed group-64 tables in place, including routing and shared-expert gate Jacobians.
pub fn moeBackwardExact(
    a: Allocator,
    layer: MoeLayer,
    x: []const f64,
    dy: []const f64,
    dx: []f64,
    flags: BackwardFlags,
) !void {
    const h = layer.hidden;
    const inter = layer.inter;
    @memset(dx, 0.0);

    const logits = try a.alloc(f64, layer.experts);
    defer a.free(logits);
    for (0..layer.experts) |e| {
        var s: f64 = 0.0;
        for (0..h) |i| s += layer.router[e * h + i] * x[i];
        logits[e] = s;
    }
    const order = try a.alloc(usize, layer.experts);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const Cmp = struct {
        v: []const f64,
        fn less(ctx: @This(), lhs: usize, rhs: usize) bool {
            return ctx.v[lhs] > ctx.v[rhs];
        }
    };
    std.mem.sort(usize, order, Cmp{ .v = logits }, Cmp.less);

    var max_l: f64 = -std.math.inf(f64);
    for (order[0..layer.topk]) |e| max_l = @max(max_l, logits[e]);
    const probs = try a.alloc(f64, layer.topk);
    defer a.free(probs);
    var denom: f64 = 0.0;
    for (order[0..layer.topk], 0..) |e, k| {
        probs[k] = @exp(logits[e] - max_l);
        denom += probs[k];
    }
    for (probs) |*p| p.* /= denom;

    const gv = try a.alloc(f64, inter);
    defer a.free(gv);
    const uv = try a.alloc(f64, inter);
    defer a.free(uv);
    const act = try a.alloc(f64, inter);
    defer a.free(act);
    const ey = try a.alloc(f64, h);
    defer a.free(ey);
    const dact = try a.alloc(f64, inter);
    defer a.free(dact);
    const dg = try a.alloc(f64, inter);
    defer a.free(dg);
    const du = try a.alloc(f64, inter);
    defer a.free(du);
    const dprobs = try a.alloc(f64, layer.topk);
    defer a.free(dprobs);

    // 1. Routed expert backward reading packed group-64 tables in place + per-expert d_p_k = dy . y_k.
    for (order[0..layer.topk], 0..) |e, k| {
        matvecPacked(layer.routed_gate[e], x, gv);
        matvecPacked(layer.routed_up[e], x, uv);
        for (0..inter) |j| act[j] = silu64(gv[j]) * uv[j];
        matvecPacked(layer.routed_down[e], act, ey);
        var dp: f64 = 0.0;
        for (0..h) |i| dp += dy[i] * ey[i];
        dprobs[k] = dp;

        @memset(dact, 0.0);
        matvecPackedTAdd(layer.routed_down[e], dy, probs[k], dact);
        for (0..inter) |j| {
            dg[j] = dact[j] * uv[j] * siluDeriv64(gv[j]);
            du[j] = dact[j] * silu64(gv[j]);
        }
        matvecPackedTAdd(layer.routed_gate[e], dg, 1.0, dx);
        matvecPackedTAdd(layer.routed_up[e], du, 1.0, dx);
    }

    // 2. Top-k softmax routing gate Jacobian: d_logit_k = p_k * (d_p_k - sum_j p_j * d_p_j).
    if (flags.include_router_gate) {
        var dot_pd: f64 = 0.0;
        for (0..layer.topk) |k| dot_pd += probs[k] * dprobs[k];
        for (order[0..layer.topk], 0..) |e, k| {
            const dl = probs[k] * (dprobs[k] - dot_pd);
            for (0..h) |i| dx[i] += dl * layer.router[e * h + i];
        }
    }

    // 3. Gated shared expert backward + shared-expert gate sigmoid Jacobian.
    var sg_logit: f64 = 0.0;
    for (0..h) |i| sg_logit += layer.shared_gate_w[i] * x[i];
    const sg = 1.0 / (1.0 + @exp(-sg_logit));
    matvecPacked(layer.shared_gate, x, gv);
    matvecPacked(layer.shared_up, x, uv);
    for (0..inter) |j| act[j] = silu64(gv[j]) * uv[j];
    matvecPacked(layer.shared_down, act, ey);

    @memset(dact, 0.0);
    matvecPackedTAdd(layer.shared_down, dy, sg, dact);
    for (0..inter) |j| {
        dg[j] = dact[j] * uv[j] * siluDeriv64(gv[j]);
        du[j] = dact[j] * silu64(gv[j]);
    }
    matvecPackedTAdd(layer.shared_gate, dg, 1.0, dx);
    matvecPackedTAdd(layer.shared_up, du, 1.0, dx);

    if (flags.include_shared_gate) {
        var dot_sy: f64 = 0.0;
        for (0..h) |i| dot_sy += dy[i] * ey[i];
        const d_sg_logit = dot_sy * sg * (1.0 - sg);
        for (0..h) |i| dx[i] += d_sg_logit * layer.shared_gate_w[i];
    }
}

/// The layout config.json in `dir` gives for qwen3_5_moe (text_config keys, excluding any written pocket width).
pub fn layoutOf(a: Allocator, io: std.Io, dir: []const u8) !living.Layout {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    var doc = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.BadConfig;
    const text = living.families.scoped(family, doc.value.object) orelse return error.BadConfig;
    const k = family.keys;
    const int = living.families.intField;
    return layout(
        int(text, k.hidden) orelse return error.BadConfig,
        int(text, k.layers) orelse return error.BadConfig,
        int(text, k.width) orelse return error.BadConfig,
        int(text, k.pocket) orelse 0,
    );
}

/// First file a lesson rewrites (config, index, shared-expert shards) that shares storage via a link, or null.
pub fn linked(arena: Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    try names.appendSlice(arena, &.{ "config.json", "model.safetensors.index.json" });
    const text = d.readFileAlloc(io, "model.safetensors.index.json", arena, .limited(1 << 26)) catch |e| switch (e) {
        error.FileNotFound => return core.shard_edit.linked(arena, io, dir),
        else => return e,
    };
    const index = try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{});
    const map = try core.safetensors.index.weightMap(index);
    var it = map.iterator();
    while (it.next()) |kv| {
        if (family.expertLayer(kv.key_ptr.*) == null) continue;
        for (names.items) |n| {
            if (std.mem.eql(u8, n, kv.value_ptr.string)) break;
        } else try names.append(arena, kv.value_ptr.string);
    }
    for (names.items) |n| {
        const info = d.statFile(io, n, .{ .follow_symlinks = false }) catch |e| if (e == error.FileNotFound) continue else return e;
        if (info.kind == .sym_link or info.nlink > 1) return try arena.dupe(u8, n);
    }
    return null;
}

fn makeTestPackedQ4(a: Allocator, rows: usize, cols: usize, rng: std.Random) !struct {
    m: PackedQ4,
    w: []u32,
    s: []u16,
    b: []u16,
} {
    const w = try a.alloc(u32, rows * (cols / 8));
    errdefer a.free(w);
    const s = try a.alloc(u16, rows * (cols / group_size));
    errdefer a.free(s);
    const b = try a.alloc(u16, rows * (cols / group_size));
    errdefer a.free(b);
    for (w) |*x| x.* = rng.int(u32);
    for (s, b) |*sv, *bv| {
        sv.* = core.bf16_round.bits(0.015 + rng.float(f32) * 0.02);
        bv.* = core.bf16_round.bits(-0.12 - rng.float(f32) * 0.05);
    }
    return .{ .m = .{ .words = w, .scales = s, .biases = b, .rows = rows, .cols = cols }, .w = w, .s = s, .b = b };
}

test "qwen3_5_moe pocket: layout and layoutOf parse text_config shared_expert_intermediate_size" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cfg =
        \\{"model_type":"qwen3_5_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40,"shared_expert_intermediate_size":576,"tensorfold_learned_neurons":64}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const lay = try layoutOf(a, io, dir);
    try std.testing.expectEqual(@as(usize, 2048), lay.hidden);
    try std.testing.expectEqual(@as(usize, 512), lay.width);
    try std.testing.expect(lay.widen.isSet(39) and !lay.learn.isSet(39) and lay.learn.isSet(8));
    try std.testing.expectError(error.BadConfig, layout(2048, 1, 512, 0));
    try std.testing.expectError(error.BadConfig, layout(2048, 40, 64, 64));
}

test "qwen3_5_moe pocket: linked refuses shard path traversal and flags symlinked shared-expert shards" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "target.safetensors", .data = "x" });
    try tmp.dir.symLink(io, "target.safetensors", "victim.safetensors", .{});
    const root_dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_dir);
    const model = try std.fs.path.join(a, &.{ root_dir, "model" });
    defer a.free(model);
    const bad = [_][]const u8{
        "{\"weight_map\":{\"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight\":\"/etc/passwd\"}}",
    };
    for (bad) |idx| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = idx });
        try std.testing.expectError(error.BadIndex, linked(arena.allocator(), io, model));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model/real.safetensors", .data = "ok" });
    try tmp.dir.symLink(io, "real.safetensors", "model/link.safetensors", .{});
    const sym_idx =
        \\{"weight_map":{"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight":"link.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = sym_idx });
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    try std.testing.expectEqualStrings("link.safetensors", (try linked(arena.allocator(), io, model)).?);
}

test "qwen3_5_moe pocket: forwardPocketRef preserves untaught 0-ULP no-op, row isolation, and batch invariance" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x1802_cafe);
    const rng = prng.random();
    const rows: usize = 6;
    const hidden: usize = 64;
    const used: usize = 4;
    const x = try a.alloc(u16, rows * hidden);
    defer a.free(x);
    const y0 = try a.alloc(u16, rows * hidden);
    defer a.free(y0);
    const y_nop = try a.alloc(u16, rows * hidden);
    defer a.free(y_nop);
    const y_batch = try a.alloc(u16, rows * hidden);
    defer a.free(y_batch);
    const gate = try a.alloc(f32, used * hidden);
    defer a.free(gate);
    const up = try a.alloc(f32, used * hidden);
    defer a.free(up);
    const down = try a.alloc(f32, used * hidden);
    defer a.free(down);
    for (x) |*v| v.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 1.5);
    for (y0) |*v| v.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 2.0);
    for (gate) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (up) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (down) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    const logits = [_]f32{ -1.2, 0.0, 0.7, 1.5, -0.3, 0.9 };
    const scales = [_]f32{ 1.0, 0.0, 0.5, 1.0, 0.0, 0.25 };

    @memcpy(y_nop, y0);
    forwardPocketRef(x, gate, up, down, &logits, &scales, y_nop, rows, hidden, 0);
    try std.testing.expectEqualSlices(u16, y0, y_nop);

    @memcpy(y_batch, y0);
    forwardPocketRef(x, gate, up, down, &logits, &scales, y_batch, rows, hidden, used);
    // Untaught rows (scale == 0) stay bit-identical to initial output.
    try std.testing.expectEqualSlices(u16, y0[hidden .. 2 * hidden], y_batch[hidden .. 2 * hidden]);
    try std.testing.expectEqualSlices(u16, y0[4 * hidden .. 5 * hidden], y_batch[4 * hidden .. 5 * hidden]);
    // Every single-row invocation matches its slice in the 6-row batch bit for bit.
    var y_one: [hidden]u16 = undefined;
    for (0..rows) |r| {
        @memcpy(&y_one, y0[r * hidden ..][0..hidden]);
        forwardPocketRef(x[r * hidden ..][0..hidden], gate, up, down, logits[r .. r + 1], scales[r .. r + 1], &y_one, 1, hidden, used);
        try std.testing.expectEqualSlices(u16, &y_one, y_batch[r * hidden ..][0..hidden]);
    }
}

test "qwen3_5_moe pocket: exact group-64 MoE backward matches float64 central FD and catches missing gate Jacobians" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x1802_fd64);
    const rng = prng.random();
    const hidden: usize = 64;
    const inter: usize = 64;
    const experts: usize = 8;
    const topk: usize = 4;

    const router = try a.alloc(f64, experts * hidden);
    for (router) |*v| v.* = (rng.float(f64) - 0.5) * 1.4;
    const shared_gate_w = try a.alloc(f64, hidden);
    for (shared_gate_w) |*v| v.* = (rng.float(f64) - 0.5) * 1.4;
    const sg = try makeTestPackedQ4(a, inter, hidden, rng);
    const su = try makeTestPackedQ4(a, inter, hidden, rng);
    const sd = try makeTestPackedQ4(a, hidden, inter, rng);
    const rg = try a.alloc(PackedQ4, experts);
    const ru = try a.alloc(PackedQ4, experts);
    const rd = try a.alloc(PackedQ4, experts);
    for (0..experts) |e| {
        rg[e] = (try makeTestPackedQ4(a, inter, hidden, rng)).m;
        ru[e] = (try makeTestPackedQ4(a, inter, hidden, rng)).m;
        rd[e] = (try makeTestPackedQ4(a, hidden, inter, rng)).m;
    }
    const layer: MoeLayer = .{
        .hidden = hidden,
        .inter = inter,
        .experts = experts,
        .topk = topk,
        .router = router,
        .shared_gate_w = shared_gate_w,
        .shared_gate = sg.m,
        .shared_up = su.m,
        .shared_down = sd.m,
        .routed_gate = rg,
        .routed_up = ru,
        .routed_down = rd,
    };

    const x = try a.alloc(f64, hidden);
    const dir = try a.alloc(f64, hidden);
    const dy = try a.alloc(f64, hidden);
    for (x) |*v| v.* = (rng.float(f64) - 0.5) * 1.2;
    for (dir) |*v| v.* = (rng.float(f64) - 0.5) * 1.0;
    for (dy) |*v| v.* = (rng.float(f64) - 0.5) * 1.0;

    const eps: f64 = 1e-6;
    const x_plus = try a.alloc(f64, hidden);
    const x_minus = try a.alloc(f64, hidden);
    for (0..hidden) |i| {
        x_plus[i] = x[i] + eps * dir[i];
        x_minus[i] = x[i] - eps * dir[i];
    }
    const y_plus = try a.alloc(f64, hidden);
    const y_minus = try a.alloc(f64, hidden);
    try moeForwardExact(a, layer, x_plus, y_plus);
    try moeForwardExact(a, layer, x_minus, y_minus);
    var fd: f64 = 0.0;
    for (0..hidden) |i| fd += dy[i] * (y_plus[i] - y_minus[i]) / (2.0 * eps);

    const dx = try a.alloc(f64, hidden);
    try moeBackwardExact(a, layer, x, dy, dx, .{});
    var exact: f64 = 0.0;
    for (0..hidden) |i| exact += dx[i] * dir[i];
    const rel_exact = @abs(exact - fd) / @max(@abs(fd), 1e-12);
    try std.testing.expect(rel_exact < 1e-6);

    // Planted controls: omitting router or shared-expert gate Jacobians must fail directional slope check.
    try moeBackwardExact(a, layer, x, dy, dx, .{ .include_router_gate = false });
    var no_router: f64 = 0.0;
    for (0..hidden) |i| no_router += dx[i] * dir[i];
    try std.testing.expect(@abs(no_router - fd) / @max(@abs(fd), 1e-12) > 0.01);

    try moeBackwardExact(a, layer, x, dy, dx, .{ .include_shared_gate = false });
    var no_shared: f64 = 0.0;
    for (0..hidden) |i| no_shared += dx[i] * dir[i];
    try std.testing.expect(@abs(no_shared - fd) / @max(@abs(fd), 1e-12) > 0.01);

    try moeBackwardExact(a, layer, x, dy, dx, .{ .include_router_gate = false, .include_shared_gate = false });
    var no_both: f64 = 0.0;
    for (0..hidden) |i| no_both += dx[i] * dir[i];
    try std.testing.expect(@abs(no_both - fd) / @max(@abs(fd), 1e-12) > 0.15);
}
