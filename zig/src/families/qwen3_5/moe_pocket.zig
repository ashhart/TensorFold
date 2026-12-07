//! Qwen3.6-35B-A3B (qwen3_5_moe) Living Weights gated shared-expert pocket & exact group-64 MoE backward (#1802).
const std = @import("std");
const mtl = @import("metal");
const living = @import("living");
const core = @import("core");
const ks = @import("kernel_sources");

const Allocator = std.mem.Allocator;

/// Living Weights family descriptor for Qwen3.6-35B-A3B (gated SwiGLU shared expert, 4-bit groups of 64).
pub const family: living.Family = .{
    .model_type = "qwen3_5_moe",
    .names = .{
        .layers = "language_model.model.layers.",
        .expert = "mlp.shared_expert.",
        .inputs = &.{ "gate_proj", "up_proj" },
    },
    .neuron = .{ .act = .swiglu, .gated = true, .margin = 0.5, .sharp = 16 },
    .quant = .{ .bits = 4, .group = 64 },
    .keys = .{ .scope = "text_config", .width = "shared_expert_intermediate_size" },
    .experts = .every,
};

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

pub const LayerDevice = struct {
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    cap: usize,
    used: usize = 0,

    pub fn deinit(self: LayerDevice) void {
        self.gate.deinit();
        self.up.deinit();
        self.down.deinit();
    }
};

/// Metal GPU runtime for Qwen3.6-35B-A3B gated shared-expert pockets (0 dispatches when untaught).
pub const Pockets = struct {
    a: Allocator,
    device: mtl.Device,
    hidden: usize,
    layers: []?LayerDevice,
    in_pipe: ?mtl.Pipeline = null,
    out_pipe: ?mtl.Pipeline = null,
    z_scratch: ?mtl.Buffer = null,
    max_rows: usize = 0,

    pub fn init(a: Allocator, device: mtl.Device, hidden: usize, num_layers: usize) !Pockets {
        const layers = try a.alloc(?LayerDevice, num_layers);
        @memset(layers, null);
        return .{ .a = a, .device = device, .hidden = hidden, .layers = layers };
    }

    pub fn deinit(self: *Pockets) void {
        for (self.layers) |*slot| if (slot.*) |d| {
            d.deinit();
            slot.* = null;
        };
        if (self.z_scratch) |b| b.deinit();
        if (self.in_pipe) |p| p.deinit();
        if (self.out_pipe) |p| p.deinit();
        self.a.free(self.layers);
        self.* = undefined;
    }

    fn ensurePipelines(self: *Pockets, rows: usize) !void {
        if (self.in_pipe == null) {
            const lib = try mtl.Library.fromSource(self.device, ks.qwen3_5_moe_pocket, mtl.CompileOptions.mlx());
            defer lib.deinit();
            self.in_pipe = try mtl.Pipeline.init(self.device, lib, "tf_q35_moe_pocket_in", false);
            errdefer {
                self.in_pipe.?.deinit();
                self.in_pipe = null;
            }
            self.out_pipe = try mtl.Pipeline.init(self.device, lib, "tf_q35_moe_pocket_out", false);
        }
        if (rows > self.max_rows) {
            const next = try self.device.buffer(@max(rows * max_pocket * 4, 256), mtl.ResourceOptions.shared);
            if (self.z_scratch) |old| old.deinit();
            self.z_scratch = next;
            self.max_rows = rows;
        }
    }

    pub fn set(self: *Pockets, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        if (layer >= self.layers.len or self.hidden == 0 or gate.len % self.hidden != 0) return error.BadPocket;
        const cap = gate.len / self.hidden;
        if (cap == 0 or cap > max_pocket or up.len != gate.len or down.len != gate.len or used > cap) return error.BadPocket;
        const nbytes = gate.len * 4;
        const gb = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer gb.deinit();
        const ub = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer ub.deinit();
        const db = try self.device.buffer(nbytes, mtl.ResourceOptions.shared);
        errdefer db.deinit();
        @memcpy(gb.contents()[0..nbytes], std.mem.sliceAsBytes(gate));
        @memcpy(ub.contents()[0..nbytes], std.mem.sliceAsBytes(up));
        @memcpy(db.contents()[0..nbytes], std.mem.sliceAsBytes(down));
        if (self.layers[layer]) |old| old.deinit();
        self.layers[layer] = .{ .gate = gb, .up = ub, .down = db, .cap = cap, .used = used };
    }

    /// Encodes gated shared-expert pocket add; returns false and encodes nothing when untaught (`used == 0`).
    pub fn encodeAdd(
        self: *Pockets,
        enc: mtl.ComputeEncoder,
        layer: usize,
        x_bf16: mtl.Buffer,
        y_bf16: mtl.Buffer,
        shared_gate_logit: mtl.Buffer,
        row_scales: mtl.Buffer,
        rows: u32,
    ) !bool {
        if (layer >= self.layers.len or rows == 0) return false;
        const p = self.layers[layer] orelse return false;
        if (p.used == 0) return false;
        try self.ensurePipelines(rows);
        const dims = [4]u32{ rows, @intCast(self.hidden), @intCast(p.used), 0 };
        const z = self.z_scratch.?;

        enc.setPipeline(self.in_pipe.?);
        enc.setBuffer(x_bf16, 0, 0);
        enc.setBuffer(p.gate, 0, 1);
        enc.setBuffer(p.up, 0, 2);
        enc.setBuffer(shared_gate_logit, 0, 3);
        enc.setBuffer(row_scales, 0, 4);
        enc.setBuffer(z, 0, 5);
        enc.setValue(dims, 6);
        enc.dispatchThreads(mtl.Size.of(p.used * 32, rows, 1), mtl.Size.of(32, 1, 1));
        enc.barrier();

        enc.setPipeline(self.out_pipe.?);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(p.down, 0, 1);
        enc.setBuffer(y_bf16, 0, 2);
        enc.setValue(dims, 3);
        enc.dispatchThreads(mtl.Size.of(self.hidden, rows, 1), mtl.Size.of(@min(self.hidden, 256), 1, 1));
        return true;
    }
};
