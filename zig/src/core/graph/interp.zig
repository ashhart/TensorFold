//! Deterministic FP64 exact reference interpreter for Block-Graph IR (0-ULP oracle for fusion & Myelin passes).
const std = @import("std");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;

pub const Env = struct {
    gpa: Allocator,
    slots: [][]f64,

    pub fn init(gpa: Allocator, g: *const ir.Graph) !Env {
        const slots = try gpa.alloc([]f64, g.tensors.items.len);
        errdefer gpa.free(slots);
        var built: usize = 0;
        errdefer for (slots[0..built]) |s| gpa.free(s);
        for (g.tensors.items, 0..) |t, i| {
            slots[i] = try gpa.alloc(f64, t.elemCount());
            @memset(slots[i], 0.0);
            built += 1;
        }
        return .{ .gpa = gpa, .slots = slots };
    }

    pub fn deinit(e: *Env) void {
        for (e.slots) |s| e.gpa.free(s);
        e.gpa.free(e.slots);
        e.* = undefined;
    }

    pub fn set(e: *Env, tid: ir.TensorId, data: []const f64) void {
        @memcpy(e.slots[tid], data);
    }

    pub fn get(e: *const Env, tid: ir.TensorId) []const f64 {
        return e.slots[tid];
    }
};

/// Executes every node in `g` in strict deterministic FP64 order, populating all outputs in `env`.
pub fn eval(g: *const ir.Graph, env: *Env) !void {
    for (g.nodes.items) |node| {
        const out_t = g.tensors.items[node.out];
        const dst = env.slots[node.out];
        switch (node.op) {
            .rms_norm => |o| evalRmsNorm(env.slots[o.x], env.slots[o.w], dst, out_t.rows, out_t.cols, o.eps),
            .add => |o| {
                const a = env.slots[o.a];
                const b = env.slots[o.b];
                for (a, b, dst) |av, bv, *dv| dv.* = av + bv;
            },
            .add_rms_norm => |o| {
                const a = env.slots[o.a];
                const b = env.slots[o.b];
                const res = env.slots[node.aux_out.?];
                for (a, b, res) |av, bv, *rv| rv.* = av + bv;
                evalRmsNorm(res, env.slots[o.w], dst, out_t.rows, out_t.cols, o.eps);
            },
            .linear => |o| {
                const x_t = g.tensors.items[o.x];
                const x = env.slots[o.x];
                const w = env.slots[o.w];
                const k: usize = x_t.cols;
                const n: usize = o.out_cols;
                for (0..x_t.rows) |r| {
                    for (0..n) |j| {
                        var acc: f64 = 0.0;
                        for (0..k) |c| acc += x[r * k + c] * w[j * k + c];
                        dst[r * n + j] = acc;
                    }
                }
            },
            .silu_mul => |o| {
                const gate = env.slots[o.gate];
                const up = env.slots[o.up];
                for (gate, up, dst) |gv, uv, *dv| {
                    const silu = gv / (1.0 + @exp(-gv));
                    dv.* = silu * uv;
                }
            },
            .rope_apply => |o| {
                const x = env.slots[o.x];
                const hd: usize = o.head_dim;
                const half = hd / 2;
                const heads = out_t.cols / hd;
                for (0..out_t.rows) |r| {
                    for (0..heads) |h| {
                        const base = r * out_t.cols + h * hd;
                        for (0..half) |i| {
                            const exp_term = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd));
                            const angle = @as(f64, @floatFromInt(@as(usize, o.pos) + r)) * std.math.pow(f64, o.theta, exp_term);
                            const cs = @cos(angle);
                            const sn = @sin(angle);
                            const x0 = x[base + i];
                            const x1 = x[base + half + i];
                            dst[base + i] = x0 * cs - x1 * sn;
                            dst[base + half + i] = x0 * sn + x1 * cs;
                        }
                    }
                }
            },
            .attn_dot => |o| try evalAttention(env.gpa, g, o, node.out, env.slots),
            .kda_decay_step => |o| {
                const st = env.slots[o.state];
                const k = env.slots[o.k];
                const v = env.slots[o.v];
                for (st, k, v, dst) |sv, kv, vv, *dv| dv.* = sv * o.decay + kv * vv;
            },
        }
    }
}

pub const AttentionError = error{InvalidAttentionShape} || Allocator.Error;

/// Scaled-dot-product softmax attention over every query row, head and visible key, in a fixed FP64 order.
pub fn evalAttention(gpa: Allocator, g: *const ir.Graph, o: AttnOp, out: ir.TensorId, slots: []const []f64) AttentionError!void {
    const q_t = g.tensors.items[o.q];
    const k_t = g.tensors.items[o.k];
    const v_t = g.tensors.items[o.v];
    const out_t = g.tensors.items[out];
    const hd: usize = o.head_dim;
    if (hd == 0 or q_t.cols % hd != 0 or k_t.cols % hd != 0 or k_t.cols == 0) return error.InvalidAttentionShape;
    if (v_t.cols != k_t.cols or v_t.rows != k_t.rows or k_t.rows == 0) return error.InvalidAttentionShape;
    if (out_t.rows != q_t.rows or out_t.cols != q_t.cols) return error.InvalidAttentionShape;
    if (o.causal and k_t.rows < q_t.rows) return error.InvalidAttentionShape;
    const q_heads = q_t.cols / hd;
    const kv_heads = k_t.cols / hd;
    if (q_heads % kv_heads != 0) return error.InvalidAttentionShape;
    const group = q_heads / kv_heads;
    const q_cols: usize = q_t.cols;
    const kv_cols: usize = k_t.cols;
    const keys: usize = k_t.rows;
    const q = slots[o.q];
    const k = slots[o.k];
    const v = slots[o.v];
    const dst = slots[out];
    const w = try gpa.alloc(f64, keys);
    defer gpa.free(w);
    for (0..q_t.rows) |r| {
        const visible = if (o.causal) r + 1 + (keys - q_t.rows) else keys;
        for (0..q_heads) |h| {
            const qh = q[r * q_cols + h * hd ..][0..hd];
            const kv_off = (h / group) * hd;
            var max_s = -std.math.inf(f64);
            for (0..visible) |j| {
                const kh = k[j * kv_cols + kv_off ..][0..hd];
                var dot: f64 = 0.0;
                for (qh, kh) |qv, kv| dot += qv * kv;
                w[j] = dot * o.scale;
                max_s = @max(max_s, w[j]);
            }
            var denom: f64 = 0.0;
            for (w[0..visible]) |*wj| {
                wj.* = @exp(wj.* - max_s);
                denom += wj.*;
            }
            const oh = dst[r * q_cols + h * hd ..][0..hd];
            @memset(oh, 0.0);
            for (w[0..visible], 0..) |wj, j| {
                const vh = v[j * kv_cols + kv_off ..][0..hd];
                for (oh, vh) |*ov, vv| ov.* += wj * vv;
            }
            for (oh) |*ov| ov.* /= denom;
        }
    }
}

pub const AttnOp = @FieldType(ir.Op, "attn_dot");

fn evalRmsNorm(x: []const f64, w: []const f64, dst: []f64, rows: u32, cols: u32, eps: f64) void {
    const c: usize = cols;
    for (0..rows) |r| {
        const xr = x[r * c ..][0..c];
        const dr = dst[r * c ..][0..c];
        var ss: f64 = 0.0;
        for (xr) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(c)) + eps);
        for (xr, w, dr) |v, wv, *dv| dv.* = v * inv * wv;
    }
}
