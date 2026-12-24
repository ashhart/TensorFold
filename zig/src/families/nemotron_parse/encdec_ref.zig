//! A float64 host reference of transformers' Parse v1.2/2.0 forward, each weight read by its tensor-map name.
const std = @import("std");
const erf = @import("act_ref").erf;
const encdec = @import("encdec.zig");
const schema = @import("encdec_schema.zig");
const Config = encdec.Config;
const Allocator = std.mem.Allocator;

/// The projector's three LayerNorms are built with eps 1e-6, whatever the config says.
pub const projector_eps: f64 = 1e-6;

/// float64 tensors by transformers name; `read` keeps every name looked up, so tests prove the map is used whole.
pub const Weights = struct {
    a: Allocator,
    map: std.StringHashMapUnmanaged([]const f64) = .empty,
    read: std.StringHashMapUnmanaged(void) = .empty,

    pub fn deinit(w: *Weights) void {
        w.read.deinit(w.a);
        w.map.deinit(w.a);
    }
    pub fn get(w: *Weights, name: []const u8, len: usize) ![]const f64 {
        const entry = w.map.getEntry(name) orelse return error.MissingParseTensor;
        if (entry.value_ptr.len != len) return error.BadParseTensor;
        try w.read.put(w.a, entry.key_ptr.*, {});
        return entry.value_ptr.*;
    }
    pub fn maybe(w: *Weights, name: []const u8, len: usize) !?[]const f64 {
        if (!w.map.contains(name)) return null;
        return try w.get(name, len);
    }
    fn at(w: *Weights, comptime fmt: []const u8, args: anytype, len: usize) ![]const f64 {
        var buf: [192]u8 = undefined;
        return w.get(try std.fmt.bufPrint(&buf, fmt, args), len);
    }
};

/// x W^T + b row by row, products summed in input order, the bias added last.
pub fn linear(out: []f64, x: []const f64, rows: usize, k: usize, w: []const f64, b: ?[]const f64, n: usize) void {
    for (0..rows) |r| for (0..n) |j| {
        var acc: f64 = 0;
        for (0..k) |i| acc += x[r * k + i] * w[j * k + i];
        out[r * n + j] = if (b) |bias| acc + bias[j] else acc;
    };
}

/// torch's LayerNorm: biased variance, (x - mean) / sqrt(var + eps) * weight + bias.
pub fn layerNorm(x: []f64, rows: usize, n: usize, g: []const f64, b: []const f64, eps: f64) void {
    const count: f64 = @floatFromInt(n);
    for (0..rows) |r| {
        const row = x[r * n ..][0..n];
        var sum: f64 = 0;
        for (row) |v| sum += v;
        const mean = sum / count;
        var sq: f64 = 0;
        for (row) |v| sq += (v - mean) * (v - mean);
        const inv = 1 / @sqrt(sq / count + eps);
        for (row, g, b) |*v, gi, bi| v.* = (v.* - mean) * inv * gi + bi;
    }
}

/// ACT2FN["gelu"]: the exact erf form, never the tanh approximation.
pub fn gelu(x: f64) f64 {
    return 0.5 * x * (1 + erf(x * std.math.sqrt1_2));
}

/// softmax(q k^T head_dim^-0.5) v per head over [rows, heads * dh]; a causal row t sees keys 0..t.
pub fn attend(a: Allocator, out: []f64, q: []const f64, k: []const f64, v: []const f64, tq: usize, tk: usize, heads: usize, dh: usize, causal: bool) !void {
    const width = heads * dh;
    const scale = std.math.pow(f64, @floatFromInt(dh), -0.5);
    const p = try a.alloc(f64, tk);
    defer a.free(p);
    for (0..heads) |h| for (0..tq) |t| {
        const keys = if (causal) t + 1 else tk;
        var top = -std.math.inf(f64);
        for (0..keys) |j| {
            var dot: f64 = 0;
            for (0..dh) |i| dot += q[t * width + h * dh + i] * k[j * width + h * dh + i];
            p[j] = dot * scale;
            top = @max(top, p[j]);
        }
        var sum: f64 = 0;
        for (p[0..keys]) |*s| {
            s.* = @exp(s.* - top);
            sum += s.*;
        }
        for (0..dh) |i| {
            var acc: f64 = 0;
            for (0..keys) |j| acc += p[j] / sum * v[j * width + h * dh + i];
            out[t * width + h * dh + i] = acc;
        }
    };
}

/// _image_to_patches: [3, H, W] to [rows * cols, 3 * p * p] in (channel, row, column) order.
pub fn patchify(out: []f64, pixels: []const f64, h: usize, w: usize, p: usize) void {
    const cols = w / p;
    for (0..h / p) |r| for (0..cols) |c| for (0..3) |ch| for (0..p) |y| for (0..p) |x| {
        out[(r * cols + c) * 3 * p * p + (ch * p + y) * p + x] = pixels[ch * h * w + (r * p + y) * w + c * p + x];
    };
}

/// Bilinear source taps with half-pixel centres, clamped, in float32 as torch's CPU kernel computes them.
const Tap = struct { lo: usize, hi: usize, l0: f64, l1: f64 };
fn tap(in: usize, out: usize, i: usize) Tap {
    const scale = @as(f32, @floatFromInt(in)) / @as(f32, @floatFromInt(out));
    const src = @max(scale * (@as(f32, @floatFromInt(i)) + 0.5) - 0.5, 0);
    const lo = @min(@as(usize, @intFromFloat(@floor(src))), in - 1);
    const l1 = @min(@max(src - @as(f32, @floatFromInt(lo)), 0), 1);
    return .{ .lo = lo, .hi = lo + @intFromBool(lo < in - 1), .l0 = 1 - l1, .l1 = l1 };
}

/// _interpolate_position_embedding: the side-square table resized to the longer grid side, then cropped.
pub fn positions(out: []f64, table: []const f64, side: usize, hidden: usize, gh: usize, gw: usize) void {
    const m = @max(gh, gw);
    for (0..gh) |y| for (0..gw) |x| {
        const ty = tap(side, m, y);
        const tx = tap(side, m, x);
        for (0..hidden) |ch| {
            const top = tx.l0 * table[(ty.lo * side + tx.lo) * hidden + ch] + tx.l1 * table[(ty.lo * side + tx.hi) * hidden + ch];
            const bottom = tx.l0 * table[(ty.hi * side + tx.lo) * hidden + ch] + tx.l1 * table[(ty.hi * side + tx.hi) * hidden + ch];
            out[(y * gw + x) * hidden + ch] = ty.l0 * top + ty.l1 * bottom;
        }
    };
}

/// The tower and projector for one [3, H, W] page: projector rows [grid h * (grid w / 4) + 1, text width].
pub fn encode(a: Allocator, c: *const Config, w: *Weights, pixels: []const f64, size: encdec.Size) ![]f64 {
    const v = c.vision;
    const g = try c.grid(size);
    const n = g.h * g.w;
    const rows = v.prefix() + n;
    const x = try a.alloc(f64, rows * v.hidden);
    defer a.free(x);
    @memcpy(x[0 .. v.prefix() * v.hidden], try w.get(schema.vision ++ "embeddings.cls_register_token", v.prefix() * v.hidden));
    const flat = try a.alloc(f64, n * 3 * v.patch * v.patch);
    defer a.free(flat);
    patchify(flat, pixels, size.h, size.w, v.patch);
    const body = x[v.prefix() * v.hidden ..];
    linear(body, flat, n, 3 * v.patch * v.patch, try w.get(schema.vision ++ "embeddings.patch_projection.weight", v.hidden * flat.len / n), null, v.hidden);
    const pos = try a.alloc(f64, n * v.hidden);
    defer a.free(pos);
    positions(pos, try w.get(schema.vision ++ "embeddings.position_embedding", v.side * v.side * v.hidden), v.side, v.hidden, g.h, g.w);
    for (body, pos) |*b, p| b.* += p;
    for (0..v.layers) |i| try towerBlock(a, c, w, x, rows, i);
    return project(a, c, w, x, g);
}

fn towerBlock(a: Allocator, c: *const Config, w: *Weights, x: []f64, rows: usize, i: usize) !void {
    const v = c.vision;
    const d = v.hidden;
    const s = schema.layer;
    const h = try a.alloc(f64, rows * @max(d, v.ffn) * 4);
    defer a.free(h);
    const n1 = h[0 .. rows * d];
    const q = h[rows * d ..][0 .. rows * d];
    const k = h[2 * rows * d ..][0 .. rows * d];
    const val = h[3 * rows * d ..][0 .. rows * d];
    @memcpy(n1, x);
    layerNorm(n1, rows, d, try w.at(s ++ "{d}.norm1.weight", .{i}, d), try w.at(s ++ "{d}.norm1.bias", .{i}, d), v.eps);
    const outs = [_][]f64{ q, k, val };
    inline for (.{ "q", "k", "v" }, 0..) |name, j| {
        const stem = s ++ "{d}.attention." ++ name ++ "_proj.";
        linear(outs[j], n1, rows, d, try w.at(stem ++ "weight", .{i}, d * d), try w.at(stem ++ "bias", .{i}, d), d);
    }
    try attend(a, n1, q, k, val, rows, rows, v.heads, v.headDim(), false);
    linear(q, n1, rows, d, try w.at(s ++ "{d}.attention.o_proj.weight", .{i}, d * d), try w.at(s ++ "{d}.attention.o_proj.bias", .{i}, d), d);
    try residual(w, x, q, rows, d, s ++ "{d}.layer_scale1.lambda1", i);
    @memcpy(n1, x);
    layerNorm(n1, rows, d, try w.at(s ++ "{d}.norm2.weight", .{i}, d), try w.at(s ++ "{d}.norm2.bias", .{i}, d), v.eps);
    const mid = h[rows * d ..][0 .. rows * v.ffn];
    linear(mid, n1, rows, d, try w.at(s ++ "{d}.mlp.fc1.weight", .{i}, v.ffn * d), try w.at(s ++ "{d}.mlp.fc1.bias", .{i}, v.ffn), v.ffn);
    for (mid) |*m| m.* = gelu(m.*);
    linear(n1, mid, rows, v.ffn, try w.at(s ++ "{d}.mlp.fc2.weight", .{i}, d * v.ffn), try w.at(s ++ "{d}.mlp.fc2.bias", .{i}, d), d);
    try residual(w, x, n1, rows, d, s ++ "{d}.layer_scale2.lambda1", i);
}

/// x += LayerScale(y); transformers' saved lambda rows scale y, NVIDIA's files have none (identity).
fn residual(w: *Weights, x: []f64, y: []const f64, rows: usize, d: usize, comptime fmt: []const u8, i: usize) !void {
    var buf: [192]u8 = undefined;
    const lambda = try w.maybe(try std.fmt.bufPrint(&buf, fmt, .{i}), d);
    for (0..rows) |r| for (0..d) |j| {
        x[r * d + j] += if (lambda) |l| y[r * d + j] * l[j] else y[r * d + j];
    };
}

/// NemotronParseMultiModalProjector: conv1, LN, conv2 merging four columns, LN; then the summary row.
fn project(a: Allocator, c: *const Config, w: *Weights, x: []const f64, g: encdec.Size) ![]f64 {
    const v = c.vision;
    const d = c.text.hidden;
    const p = schema.projector;
    const n = g.h * g.w;
    const f1 = try a.alloc(f64, n * d);
    defer a.free(f1);
    linear(f1, x[v.prefix() * v.hidden ..], n, v.hidden, try w.get(p ++ "conv1.weight", d * v.hidden), try w.get(p ++ "conv1.bias", d), d);
    layerNorm(f1, n, d, try w.get(p ++ "layer_norm1.weight", d), try w.get(p ++ "layer_norm1.bias", d), projector_eps);
    const merged = g.w / 4;
    const out = try a.alloc(f64, (g.h * merged + 1) * d);
    errdefer a.free(out);
    const k2 = try w.get(p ++ "conv2.weight", d * d * 4);
    for (0..g.h) |r| for (0..merged) |m| for (0..d) |o| {
        var acc: f64 = 0;
        for (0..d) |i| for (0..4) |t| {
            acc += k2[(o * d + i) * 4 + t] * f1[(r * g.w + 4 * m + t) * d + i];
        };
        out[(r * merged + m) * d + o] = acc;
    };
    layerNorm(out, g.h * merged, d, try w.get(p ++ "layer_norm2.weight", d), try w.get(p ++ "layer_norm2.bias", d), projector_eps);
    const rows = v.summaryRows();
    const summary = try a.alloc(f64, rows.len * v.hidden);
    defer a.free(summary);
    for (rows, 0..) |row, i| @memcpy(summary[i * v.hidden ..][0..v.hidden], x[row * v.hidden ..][0..v.hidden]);
    const last = out[g.h * merged * d ..];
    linear(last, summary, 1, summary.len, try w.get(p ++ "sum_proj.weight", d * summary.len), try w.get(p ++ "sum_proj.bias", d), d);
    layerNorm(last, 1, d, try w.get(p ++ "layer_norm3.weight", d), try w.get(p ++ "layer_norm3.bias", d), projector_eps);
    return out;
}

/// The decoder over prompt ids against the projector rows: logits [ids.len, vocab].
pub fn decode(a: Allocator, c: *const Config, w: *Weights, ids: []const u32, cross: []const f64) ![]f64 {
    const t = c.text;
    const d = t.hidden;
    const rows = ids.len;
    const keys = cross.len / d;
    const x = try a.alloc(f64, rows * d);
    defer a.free(x);
    const embed = try w.get(schema.decoder ++ "embed_tokens.weight", t.vocab * d);
    const scale = @sqrt(@as(f64, @floatFromInt(d)));
    for (ids, 0..) |id, r| {
        if (id >= t.vocab) return error.TokenPastVocabulary;
        for (0..d) |j| x[r * d + j] = embed[id * d + j] * scale;
    }
    layerNorm(x, rows, d, try w.get(schema.decoder ++ "layernorm_embedding.weight", d), try w.get(schema.decoder ++ "layernorm_embedding.bias", d), t.eps);
    const scratch = try a.alloc(f64, @max((3 * rows + 2 * @max(rows, keys)) * d, rows * (d + t.ffn)));
    defer a.free(scratch);
    for (0..t.layers) |i| {
        try attention(a, c, w, x, null, scratch, i, "self_attn");
        try attention(a, c, w, x, cross, scratch, i, "encoder_attn");
        const h = scratch[0 .. rows * d];
        const mid = scratch[rows * d ..][0 .. rows * t.ffn];
        @memcpy(h, x);
        layerNorm(h, rows, d, try w.at(schema.decoder ++ "layers.{d}.final_layer_norm.weight", .{i}, d), try w.at(schema.decoder ++ "layers.{d}.final_layer_norm.bias", .{i}, d), t.eps);
        linear(mid, h, rows, d, try w.at(schema.decoder ++ "layers.{d}.fc1.weight", .{i}, t.ffn * d), try w.at(schema.decoder ++ "layers.{d}.fc1.bias", .{i}, t.ffn), t.ffn);
        for (mid) |*m| m.* = gelu(m.*);
        linear(h, mid, rows, t.ffn, try w.at(schema.decoder ++ "layers.{d}.fc2.weight", .{i}, d * t.ffn), try w.at(schema.decoder ++ "layers.{d}.fc2.bias", .{i}, d), d);
        for (x, h) |*xi, hi| xi.* += hi;
    }
    layerNorm(x, rows, d, try w.get(schema.decoder ++ "layer_norm.weight", d), try w.get(schema.decoder ++ "layer_norm.bias", d), t.eps);
    const logits = try a.alloc(f64, rows * t.vocab);
    linear(logits, x, rows, d, if (c.tied) embed else try w.get(schema.head, t.vocab * d), null, t.vocab);
    return logits;
}

/// One pre-norm attention sublayer with its residual: causal self-attention, or cross-attention to `cross`.
fn attention(a: Allocator, c: *const Config, w: *Weights, x: []f64, cross: ?[]const f64, scratch: []f64, i: usize, comptime name: []const u8) !void {
    const t = c.text;
    const d = t.hidden;
    const rows = x.len / d;
    const src = cross orelse x;
    const keys = src.len / d;
    const h = scratch[0 .. rows * d];
    const q = scratch[rows * d ..][0 .. rows * d];
    const o = scratch[2 * rows * d ..][0 .. rows * d];
    const k = scratch[3 * rows * d ..][0 .. keys * d];
    const v = scratch[3 * rows * d + keys * d ..][0 .. keys * d];
    const kv_src = if (cross == null) h else src;
    const stem = schema.decoder ++ "layers.{d}." ++ name;
    @memcpy(h, x);
    layerNorm(h, rows, d, try w.at(stem ++ "_layer_norm.weight", .{i}, d), try w.at(stem ++ "_layer_norm.bias", .{i}, d), t.eps);
    linear(q, h, rows, d, try w.at(stem ++ ".q_proj.weight", .{i}, d * d), try w.at(stem ++ ".q_proj.bias", .{i}, d), d);
    linear(k, kv_src, keys, d, try w.at(stem ++ ".k_proj.weight", .{i}, d * d), try w.at(stem ++ ".k_proj.bias", .{i}, d), d);
    linear(v, kv_src, keys, d, try w.at(stem ++ ".v_proj.weight", .{i}, d * d), try w.at(stem ++ ".v_proj.bias", .{i}, d), d);
    try attend(a, o, q, k, v, rows, keys, t.heads, t.headDim(), cross == null);
    linear(h, o, rows, d, try w.at(stem ++ ".out_proj.weight", .{i}, d * d), try w.at(stem ++ ".out_proj.bias", .{i}, d), d);
    for (x, h) |*xi, hi| xi.* += hi;
}

/// The whole model: page pixels and prompt ids to logits, caller-owned.
pub fn forward(a: Allocator, c: *const Config, w: *Weights, pixels: []const f64, size: encdec.Size, ids: []const u32) ![]f64 {
    const cross = try encode(a, c, w, pixels, size);
    defer a.free(cross);
    return decode(a, c, w, ids, cross);
}
