//! Dory 1.0 weights on Metal: BF16 checkpoints, EXL3-K4 + 128x128 Block-FP8 checkpoints, and ref.Weights fixtures.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ck = @import("../../core/checkpoint_metal.zig");
const exl3 = @import("../../core/exl3_projection.zig");
const config = @import("config.zig");
const ref = @import("ref.zig");

const Config = config.Config;
const bfr = core.bf16_round;

pub const Tensor = ck.Tensor;

/// A BF16 [n, k] row-major matrix at `off` in `buf`.
pub const Dense = struct {
    buf: mtl.Buffer,
    off: usize,
    n: usize,
    k: usize,
};

/// Row-local EXL3 embedding table: trellis [vocab/16, hidden/16, 8*halves], suh [vocab], svh [hidden].
pub const Exl3Embed = struct {
    trellis: mtl.Buffer,
    trellis_off: usize,
    suh: mtl.Buffer,
    suh_off: usize,
    svh: mtl.Buffer,
    svh_off: usize,
    vocab: usize,
    hidden: usize,
    halves: u32,
    codebook: u32,
};

pub const Embed = union(enum) {
    bf16: Dense,
    exl3: Exl3Embed,
};

pub const Linear = union(enum) {
    bf16: Dense,
    exl3: exl3.Matrix,

    pub fn n(l: Linear) usize {
        return switch (l) {
            .bf16 => |d| d.n,
            .exl3 => |m| m.n,
        };
    }

    pub fn k(l: Linear) usize {
        return switch (l) {
            .bf16 => |d| d.k,
            .exl3 => |m| m.k,
        };
    }
};

/// 128x128 OCP E4M3FN Block-FP8 LM head weight + F32/BF16/F16 scale_inv [n/128, k/128].
pub const Fp8Head = struct {
    w: ck.Tensor,
    scale: ck.Tensor,
    n: usize,
    k: usize,
    scale_dtype: u32,
};

/// EXL3 LM head matrix with folded FP32 output scale svh_eff = svh * logit_scale / std.
pub const Exl3Head = struct {
    matrix: exl3.Matrix,
    svh_eff: mtl.Buffer, // fp32 [vocab]
};

pub const Head = union(enum) {
    bf16: Dense,
    fp8: Fp8Head,
    exl3: Exl3Head,
};

pub const Attn = struct {
    alpha: mtl.Buffer, // bf16 [D]
    alpha_off: usize,
    q: Linear,
    k: Linear,
    v: Linear,
    g: Linear,
    o: Linear,
    qs: mtl.Buffer, // fp32 [Q]: (sqk * f.sqk)^2
    sg: mtl.Buffer, // fp32 [Q]: (s_gate * f.gate)^2
    shared_qkvg_suh: bool = false,
};

pub const Mlp = struct {
    alpha: mtl.Buffer, // bf16 [D]
    alpha_off: usize,
    gate: Linear,
    up: Linear,
    down: Linear,
    su_g: mtl.Buffer, // fp32 [F]: suv_gate * f.suv
    su_u: mtl.Buffer, // fp32 [F]: suv_up * f.suv
    shared_gu_suh: bool = false,
};

pub const Sub = union(enum) {
    attn: Attn,
    mlp: Mlp,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: Embed,
    head: Head,
    logit_eff: mtl.Buffer, // fp32 [V]: logit_scale * f.logit
    subs: []Sub,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    owned_bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.owned.items) |buf| buf.deinit();
        w.owned.deinit(w.gpa);
        w.gpa.free(w.subs);
        w.* = undefined;
    }

    pub fn hasExl3Linear(w: *const Weights) bool {
        if (w.head == .exl3) return true;
        for (w.subs) |s| switch (s) {
            .attn => |a| if (a.q == .exl3 or a.k == .exl3 or a.v == .exl3 or a.g == .exl3 or a.o == .exl3) return true,
            .mlp => |p| if (p.gate == .exl3 or p.up == .exl3 or p.down == .exl3) return true,
        };
        return false;
    }

    /// True when the model has EXL3 matrices that use Metal 3 simdgroup_matrix pipelines.
    pub fn needsExl3M3(w: *const Weights, has_nax: bool) bool {
        if (!w.hasExl3Linear()) return false;
        if (!has_nax) return true;
        const isNaxMcg = struct {
            fn f(m: exl3.Matrix) bool {
                return (m.width.halves == 6 or m.width.halves == 8 or m.width.halves == 10) and m.codebook == .mcg;
            }
        }.f;
        if (w.head == .exl3 and !isNaxMcg(w.head.exl3.matrix)) return true;
        for (w.subs) |s| switch (s) {
            .attn => |a| {
                if (a.q == .exl3 and !isNaxMcg(a.q.exl3)) return true;
                if (a.k == .exl3 and !isNaxMcg(a.k.exl3)) return true;
                if (a.v == .exl3 and !isNaxMcg(a.v.exl3)) return true;
                if (a.g == .exl3 and !isNaxMcg(a.g.exl3)) return true;
                if (a.o == .exl3 and !isNaxMcg(a.o.exl3)) return true;
            },
            .mlp => |p| {
                if (p.gate == .exl3 and !isNaxMcg(p.gate.exl3)) return true;
                if (p.up == .exl3 and !isNaxMcg(p.up.exl3)) return true;
                if (p.down == .exl3 and !isNaxMcg(p.down.exl3)) return true;
            },
        };
        return false;
    }

    pub fn setResident(w: *Weights, hook: ?mtl.ResidencySet.Follow) void {
        if (hook) |f| {
            for (w.owned.items) |buf| f.join(f.ctx, buf);
        }
    }

    fn allocShared(w: *Weights, device: mtl.Device, bytes: usize) !mtl.Buffer {
        const buf = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        try w.owned.append(w.gpa, buf);
        w.owned_bytes += buf.length();
        return buf;
    }

    fn uploadBf16FromF64(w: *Weights, device: mtl.Device, vals: []const f64) !mtl.Buffer {
        const buf = try w.allocShared(device, vals.len * 2);
        const dst = buf.slice(u16, vals.len);
        for (dst, vals) |*o, v| o.* = bfr.bits(@floatCast(v));
        return buf;
    }

    fn scaleVecFromBf16(w: *Weights, device: mtl.Device, src: []const u16, f: anytype) !mtl.Buffer {
        const buf = try w.allocShared(device, src.len * 4);
        const dst = buf.slice(f32, src.len);
        for (dst, src) |*o, u| o.* = f.at(bfr.value(u));
        return buf;
    }

    fn scaleVecFromF64(w: *Weights, device: mtl.Device, src: []const f64, f: anytype) !mtl.Buffer {
        const buf = try w.allocShared(device, src.len * 4);
        const dst = buf.slice(f32, src.len);
        for (dst, src) |*o, v| o.* = f.at(bfr.value(bfr.bits(@floatCast(v))));
        return buf;
    }

    fn onesVecF32(w: *Weights, device: mtl.Device, len: usize) !mtl.Buffer {
        const buf = try w.allocShared(device, len * 4);
        @memset(buf.slice(f32, len), 1.0);
        return buf;
    }

    fn foldedSvhVec(w: *Weights, device: mtl.Device, svh_f16: []const u16, logit_eff: ?[]const f32) !mtl.Buffer {
        const buf = try w.allocShared(device, svh_f16.len * 4);
        const dst = buf.slice(f32, svh_f16.len);
        if (logit_eff) |le| {
            for (dst, svh_f16, le) |*o, sv_u16, sc| {
                const sv: f32 = @floatCast(@as(f16, @bitCast(sv_u16)));
                o.* = sv * sc;
            }
        } else {
            for (dst, svh_f16) |*o, sv_u16| {
                o.* = @floatCast(@as(f16, @bitCast(sv_u16)));
            }
        }
        return buf;
    }
};

const Square = struct {
    f: f32,
    fn at(s: Square, v: f32) f32 {
        const t = v * s.f;
        return t * t;
    }
};

const Times = struct {
    f: f32,
    fn at(s: Times, v: f32) f32 {
        return v * s.f;
    }
};

fn require(t: Tensor, dtype: ck.DType, dims: []const usize) !void {
    if (t.dtype != dtype or t.rank != dims.len or t.rank > t.shape.len) return error.UnexpectedDoryTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedDoryTensor;
    var bytes: usize = dtype.size();
    for (dims) |d| bytes = std.math.mul(usize, bytes, d) catch return error.UnexpectedDoryTensor;
    if (t.bytes != bytes) return error.UnexpectedDoryTensor;
}

const LoadedExl3 = struct {
    matrix: exl3.Matrix,
    suh_host: []const u16,
    svh_host: []const u16,
};

const Reader = struct {
    ckpt: *const ck.Checkpoint,
    used: usize = 0,
    buf: [256]u8 = undefined,

    fn has(r: *Reader, comptime fmt: []const u8, args: anytype) !bool {
        const name = try std.fmt.bufPrint(&r.buf, fmt, args);
        return r.ckpt.has(name);
    }

    fn get(r: *Reader, dtype: ck.DType, dims: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        const name = try std.fmt.bufPrint(&r.buf, fmt, args);
        const t = r.ckpt.get(name) catch |err| {
            std.log.err("dory: missing tensor {s}", .{name});
            return err;
        };
        require(t, dtype, dims) catch |err| {
            std.log.err("dory: tensor {s} is not {s}{any}", .{ name, @tagName(dtype), dims });
            return err;
        };
        r.used += 1;
        return t;
    }

    fn getAny(r: *Reader, comptime fmt: []const u8, args: anytype) !Tensor {
        const name = try std.fmt.bufPrint(&r.buf, fmt, args);
        const t = r.ckpt.get(name) catch |err| {
            std.log.err("dory: missing tensor {s}", .{name});
            return err;
        };
        r.used += 1;
        return t;
    }

    fn bf16(r: *Reader, dims: []const usize, comptime fmt: []const u8, args: anytype) !Tensor {
        return r.get(.bf16, dims, fmt, args);
    }

    fn dense(r: *Reader, n: usize, k: usize, comptime fmt: []const u8, args: anytype) !Dense {
        const t = try r.bf16(&.{ n, k }, fmt, args);
        return .{ .buf = t.buffer, .off = t.offset, .n = n, .k = k };
    }

    fn codebookTag(r: *Reader, base: []const u8) !exl3.format.Codebook {
        if (try r.has("{s}.mcg", .{base})) {
            _ = try r.get(.i32, &.{}, "{s}.mcg", .{base});
            return .mcg;
        }
        if (try r.has("{s}.mul1", .{base})) {
            _ = try r.get(.i32, &.{}, "{s}.mul1", .{base});
            return .mul1;
        }
        return .inst3;
    }

    fn exl3Trellis(r: *Reader, rows16: usize, cols16: usize, base: []const u8) !struct { t: Tensor, halves: u16 } {
        const t = try r.getAny("{s}.trellis", .{base});
        if (t.dtype != .i16 or t.rank != 3 or t.shape[0] != rows16 or t.shape[1] != cols16 or t.shape[2] == 0 or t.shape[2] % 8 != 0) {
            std.log.err("dory: bad EXL3 trellis {s}: dtype={s} shape={any}", .{ base, @tagName(t.dtype), t.shape[0..t.rank] });
            return error.UnexpectedDoryTensor;
        }
        const expected = std.math.mul(usize, std.math.mul(usize, rows16, cols16) catch return error.UnexpectedDoryTensor, t.shape[2] * 2) catch return error.UnexpectedDoryTensor;
        if (t.bytes != expected) return error.UnexpectedDoryTensor;
        const halves = t.shape[2] / 8;
        if (halves < 2 or halves > 16) return error.UnsupportedExl3Width;
        return .{ .t = t, .halves = @intCast(halves) };
    }

    fn exl3Linear(r: *Reader, n: usize, k: usize, comptime fmt: []const u8, args: anytype) !LoadedExl3 {
        if (k % 128 != 0 or n % 128 != 0) return error.UnsupportedExl3Shape;
        var base_buf: [224]u8 = undefined;
        const base = try std.fmt.bufPrint(&base_buf, fmt, args);
        const tr = try r.exl3Trellis(k / 16, n / 16, base);
        const su = try r.get(.f16, &.{k}, "{s}.suh", .{base});
        const sv = try r.get(.f16, &.{n}, "{s}.svh", .{base});
        const cb = try r.codebookTag(base);
        if (tr.halves % 2 == 1 and cb == .mcg) return error.UnsupportedExl3Width; // mcg half steps are qualified on DeepSeek-V4.1 only
        const m: exl3.Matrix = .{
            .trellis = .{ .buffer = tr.t.buffer, .offset = tr.t.offset },
            .suh = .{ .buffer = su.buffer, .offset = su.offset },
            .svh = .{ .buffer = sv.buffer, .offset = sv.offset },
            .k = k,
            .n = n,
            .width = .{ .halves = tr.halves },
            .codebook = cb,
            .suh_format = .f16,
            .svh_format = .f16,
        };
        try m.validate();
        return .{ .matrix = m, .suh_host = su.host(u16), .svh_host = sv.host(u16) };
    }

    fn exl3Embed(r: *Reader, vocab: usize, hidden: usize) !Exl3Embed {
        if (vocab % 16 != 0 or hidden % 128 != 0) return error.UnsupportedExl3Shape;
        const base = "backbone.embeddings";
        const tr = try r.exl3Trellis(vocab / 16, hidden / 16, base);
        const su = try r.get(.f16, &.{vocab}, "{s}.suh", .{base});
        const sv = try r.get(.f16, &.{hidden}, "{s}.svh", .{base});
        const cb = try r.codebookTag(base);
        return .{
            .trellis = tr.t.buffer,
            .trellis_off = tr.t.offset,
            .suh = su.buffer,
            .suh_off = su.offset,
            .svh = sv.buffer,
            .svh_off = sv.offset,
            .vocab = vocab,
            .hidden = hidden,
            .halves = tr.halves,
            .codebook = @intCast(@backingInt(cb)),
        };
    }

    fn fp8Head(r: *Reader, vocab: usize, hidden: usize) !Fp8Head {
        if (vocab % 128 != 0 or hidden % 128 != 0) return error.UnsupportedShapes;
        const w = try r.get(.f8_e4m3, &.{ vocab, hidden }, "lm_head.weight", .{});
        const sc = try r.getAny("lm_head.weight_scale_inv", .{});
        const nb = vocab / 128;
        const kb = hidden / 128;
        const code: u32 = switch (sc.dtype) {
            .f32 => 0,
            .bf16 => 1,
            .f16 => 2,
            else => return error.UnexpectedDoryTensor,
        };
        try require(sc, sc.dtype, &.{ nb, kb });
        return .{ .w = w, .scale = sc, .n = vocab, .k = hidden, .scale_dtype = code };
    }
};

/// Load a Metal checkpoint into Weights; refuses unsupported quants or leftover tensors.
pub fn load(gpa: std.mem.Allocator, device: mtl.Device, ckpt: *const ck.Checkpoint, c: Config) !Weights {
    if (c.quant != .bf16 and c.quant != .exl3) return error.UnsupportedDoryMetalQuantization;
    var w: Weights = .{
        .gpa = gpa,
        .embed = undefined,
        .head = undefined,
        .logit_eff = undefined,
        .subs = try gpa.alloc(Sub, c.sublayers),
    };
    errdefer w.deinit();

    var r: Reader = .{ .ckpt = ckpt };
    const f = c.factors();
    const d = c.hidden;
    const inter = c.intermediate;
    const qd = c.qDim();
    const kvd = c.kvDim();

    if (c.quant == .exl3 and try r.has("backbone.embeddings.trellis", .{})) {
        w.embed = .{ .exl3 = try r.exl3Embed(c.vocab, d) };
    } else {
        w.embed = .{ .bf16 = try r.dense(c.vocab, d, "backbone.embeddings.weight", .{}) };
    }

    for (w.subs, 0..) |*sub, i| {
        const pre = "backbone.layers.{d}.";
        if (c.kinds[i] == .mlp) {
            const alpha = try r.bf16(&.{d}, pre ++ "mlp_alpha", .{i});
            const suv_g = try r.bf16(&.{inter}, pre ++ "mixer.suv_gate", .{i});
            const suv_u = try r.bf16(&.{inter}, pre ++ "mixer.suv_up", .{i});
            if (c.quant == .exl3) {
                const gate = try r.exl3Linear(inter, d, pre ++ "mixer.gate_proj", .{i});
                const up = try r.exl3Linear(inter, d, pre ++ "mixer.up_proj", .{i});
                const down = try r.exl3Linear(d, inter, pre ++ "mixer.down_proj", .{i});
                sub.* = .{ .mlp = .{
                    .alpha = alpha.buffer,
                    .alpha_off = alpha.offset,
                    .gate = .{ .exl3 = gate.matrix },
                    .up = .{ .exl3 = up.matrix },
                    .down = .{ .exl3 = down.matrix },
                    .su_g = try w.scaleVecFromBf16(device, suv_g.host(u16), Times{ .f = f.suv }),
                    .su_u = try w.scaleVecFromBf16(device, suv_u.host(u16), Times{ .f = f.suv }),
                    .shared_gu_suh = std.mem.eql(u16, gate.suh_host, up.suh_host),
                } };
            } else {
                const gate = try r.dense(inter, d, pre ++ "mixer.gate_proj.weight", .{i});
                const up = try r.dense(inter, d, pre ++ "mixer.up_proj.weight", .{i});
                const down = try r.dense(d, inter, pre ++ "mixer.down_proj.weight", .{i});
                sub.* = .{ .mlp = .{
                    .alpha = alpha.buffer,
                    .alpha_off = alpha.offset,
                    .gate = .{ .bf16 = gate },
                    .up = .{ .bf16 = up },
                    .down = .{ .bf16 = down },
                    .su_g = try w.scaleVecFromBf16(device, suv_g.host(u16), Times{ .f = f.suv }),
                    .su_u = try w.scaleVecFromBf16(device, suv_u.host(u16), Times{ .f = f.suv }),
                } };
            }
        } else {
            const alpha = try r.bf16(&.{d}, pre ++ "attn_alpha", .{i});
            const sqk = try r.bf16(&.{qd}, pre ++ "mixer.sqk", .{i});
            const s_gate = try r.bf16(&.{qd}, pre ++ "mixer.s_gate", .{i});
            if (c.quant == .exl3) {
                const q = try r.exl3Linear(qd, d, pre ++ "mixer.q_proj", .{i});
                const k = try r.exl3Linear(kvd, d, pre ++ "mixer.k_proj", .{i});
                const v = try r.exl3Linear(kvd, d, pre ++ "mixer.v_proj", .{i});
                const g = try r.exl3Linear(qd, d, pre ++ "mixer.g_proj", .{i});
                const o = try r.exl3Linear(d, qd, pre ++ "mixer.o_proj", .{i});
                const shared_suh = std.mem.eql(u16, q.suh_host, k.suh_host) and
                    std.mem.eql(u16, q.suh_host, v.suh_host) and
                    std.mem.eql(u16, q.suh_host, g.suh_host);
                sub.* = .{ .attn = .{
                    .alpha = alpha.buffer,
                    .alpha_off = alpha.offset,
                    .q = .{ .exl3 = q.matrix },
                    .k = .{ .exl3 = k.matrix },
                    .v = .{ .exl3 = v.matrix },
                    .g = .{ .exl3 = g.matrix },
                    .o = .{ .exl3 = o.matrix },
                    .qs = try w.scaleVecFromBf16(device, sqk.host(u16), Square{ .f = f.sqk }),
                    .sg = try w.scaleVecFromBf16(device, s_gate.host(u16), Square{ .f = f.gate }),
                    .shared_qkvg_suh = shared_suh,
                } };
            } else {
                const q = try r.dense(qd, d, pre ++ "mixer.q_proj.weight", .{i});
                const k = try r.dense(kvd, d, pre ++ "mixer.k_proj.weight", .{i});
                const v = try r.dense(kvd, d, pre ++ "mixer.v_proj.weight", .{i});
                const g = try r.dense(qd, d, pre ++ "mixer.g_proj.weight", .{i});
                const o = try r.dense(d, qd, pre ++ "mixer.o_proj.weight", .{i});
                sub.* = .{ .attn = .{
                    .alpha = alpha.buffer,
                    .alpha_off = alpha.offset,
                    .q = .{ .bf16 = q },
                    .k = .{ .bf16 = k },
                    .v = .{ .bf16 = v },
                    .g = .{ .bf16 = g },
                    .o = .{ .bf16 = o },
                    .qs = try w.scaleVecFromBf16(device, sqk.host(u16), Square{ .f = f.sqk }),
                    .sg = try w.scaleVecFromBf16(device, s_gate.host(u16), Square{ .f = f.gate }),
                } };
            }
        }
    }

    if (c.quant == .exl3 and try r.has("lm_head.trellis", .{})) {
        const eh = try r.exl3Linear(c.vocab, d, "lm_head", .{});
        if (try r.has("lm_head.logit_scale", .{})) {
            const logit_scale = try r.bf16(&.{c.vocab}, "lm_head.logit_scale", .{});
            w.logit_eff = try w.scaleVecFromBf16(device, logit_scale.host(u16), Times{ .f = f.logit });
            const svh_eff = try w.foldedSvhVec(device, eh.svh_host, w.logit_eff.slice(f32, c.vocab));
            w.head = .{ .exl3 = .{ .matrix = eh.matrix, .svh_eff = svh_eff } };
        } else {
            w.logit_eff = try w.onesVecF32(device, c.vocab);
            const svh_eff = try w.foldedSvhVec(device, eh.svh_host, null);
            w.head = .{ .exl3 = .{ .matrix = eh.matrix, .svh_eff = svh_eff } };
        }
    } else {
        if (c.quant == .exl3 and try r.has("lm_head.weight_scale_inv", .{})) {
            w.head = .{ .fp8 = try r.fp8Head(c.vocab, d) };
        } else {
            w.head = .{ .bf16 = try r.dense(c.vocab, d, "lm_head.weight", .{}) };
        }
        const logit_scale = try r.bf16(&.{c.vocab}, "lm_head.logit_scale", .{});
        w.logit_eff = try w.scaleVecFromBf16(device, logit_scale.host(u16), Times{ .f = f.logit });
    }

    if (r.used != ckpt.tensors.count()) {
        std.log.err("dory: checkpoint has {d} unused tensors", .{ckpt.tensors.count() -| r.used});
        return error.UnusedDoryTensors;
    }
    return w;
}

/// Upload a ref.Weights fixture directly to Metal buffers for GPU parity checks against ref.zig.
pub fn fromRef(gpa: std.mem.Allocator, device: mtl.Device, c: Config, rw: *const ref.Weights) !Weights {
    var w: Weights = .{
        .gpa = gpa,
        .embed = undefined,
        .head = undefined,
        .logit_eff = undefined,
        .subs = try gpa.alloc(Sub, c.sublayers),
    };
    errdefer w.deinit();

    const f = c.factors();
    const d = c.hidden;
    w.embed = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, rw.embed), .off = 0, .n = c.vocab, .k = d } };
    for (w.subs, rw.subs) |*sub, rs| {
        switch (rs) {
            .mlp => |rm| {
                sub.* = .{ .mlp = .{
                    .alpha = try w.uploadBf16FromF64(device, rm.alpha),
                    .alpha_off = 0,
                    .gate = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, rm.gate.w), .off = 0, .n = rm.gate.n, .k = rm.gate.k } },
                    .up = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, rm.up.w), .off = 0, .n = rm.up.n, .k = rm.up.k } },
                    .down = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, rm.down.w), .off = 0, .n = rm.down.n, .k = rm.down.k } },
                    .su_g = try w.scaleVecFromF64(device, rm.suv_gate, Times{ .f = f.suv }),
                    .su_u = try w.scaleVecFromF64(device, rm.suv_up, Times{ .f = f.suv }),
                } };
            },
            .attn => |ra| {
                sub.* = .{ .attn = .{
                    .alpha = try w.uploadBf16FromF64(device, ra.alpha),
                    .alpha_off = 0,
                    .q = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, ra.q.w), .off = 0, .n = ra.q.n, .k = ra.q.k } },
                    .k = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, ra.k.w), .off = 0, .n = ra.k.n, .k = ra.k.k } },
                    .v = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, ra.v.w), .off = 0, .n = ra.v.n, .k = ra.v.k } },
                    .g = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, ra.g.w), .off = 0, .n = ra.g.n, .k = ra.g.k } },
                    .o = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, ra.o.w), .off = 0, .n = ra.o.n, .k = ra.o.k } },
                    .qs = try w.scaleVecFromF64(device, ra.sqk, Square{ .f = f.sqk }),
                    .sg = try w.scaleVecFromF64(device, ra.s_gate, Square{ .f = f.gate }),
                } };
            },
        }
    }
    w.head = .{ .bf16 = .{ .buf = try w.uploadBf16FromF64(device, rw.head), .off = 0, .n = c.vocab, .k = d } };
    w.logit_eff = try w.scaleVecFromF64(device, rw.logit_scale, Times{ .f = f.logit });
    return w;
}
