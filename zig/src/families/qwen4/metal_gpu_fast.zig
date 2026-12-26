//! Fast Metal BF16 projection batching, fused HC boundaries, and fused routed EXL3 MoE helpers for Qwen4.
const std = @import("std");
const core = @import("core");
const Bf16Mod = @import("metal_bf16.zig");
const HcI8Mod = @import("metal_hc32_prefill.zig");
const Exl3I8Mod = @import("metal_int8_prefill.zig");

pub fn Int8Prefill(comptime M: type) type {
    const HcI8 = if (@hasDecl(M, "Pipeline")) HcI8Mod.Kernels(M) else void;
    const Exl3I8 = if (@hasDecl(M, "Pipeline")) Exl3I8Mod.Kernels(M) else void;
    return struct {
        hc: ?HcI8 = null,
        exl3: ?Exl3I8 = null,
        pub fn wantsMoe(s: *const @This()) bool {
            if (comptime Exl3I8 == void) return false;
            return if (s.exl3) |*k| k.moe_enabled else false;
        }
        pub fn deinit(s: *@This()) void {
            if (comptime HcI8 != void) if (s.hc) |*k| k.deinit();
            if (comptime Exl3I8 != void) if (s.exl3) |*k| k.deinit();
        }
    };
}

pub const Int8Flags = struct {
    hc: bool = false,
    hc_cache: bool = true,
    dense: bool = false,
    moe: bool = false,
    pub fn any(f: Int8Flags) bool {
        return f.hc or f.dense or f.moe;
    }
};

pub fn readInt8Flags(env: anytype) !Int8Flags {
    return .{
        .hc = try env.read(bool, "TF_QWEN4_HC_INT8", false),
        .hc_cache = try env.read(bool, "TF_QWEN4_HC_CACHE", true),
        .dense = try env.read(bool, "TF_QWEN4_INT8_DENSE", false),
        .moe = try env.read(bool, "TF_QWEN4_INT8_MOE", false),
    };
}

/// Feature-specific gate for opt-in NAX INT8 prefill: requires tensor units and Metal 4, not metal4_kernels.
fn int8Capable(g: anytype) bool {
    const M = @TypeOf(g.*).Metal;
    if (comptime !@hasDecl(M, "Device") or !@hasDecl(M.Device, "tensorUnits")) return false;
    if (!g.backend.device.tensorUnits()) return false;
    if (comptime @hasDecl(M.Device, "hasMetal4")) return g.backend.device.hasMetal4();
    return true;
}

pub fn enableInt8Prefill(g: anytype, a: std.mem.Allocator, hc: bool, hc_cache: bool, dense: bool, moe: bool) void {
    const M = @TypeOf(g.*).Metal;
    if (comptime !@hasDecl(M, "Pipeline")) return;
    const ready = int8Capable(g);
    if (hc and g.int8_prefill.hc == null) g.int8_prefill.hc = HcI8Mod.Kernels(M).load(a, g.backend.device, ready, hc_cache);
    if ((dense or moe) and g.int8_prefill.exl3 == null) g.int8_prefill.exl3 = Exl3I8Mod.Kernels(M).load(a, g.backend.device, ready, dense, moe);
}

pub fn projectExl3(g: anytype, w: anytype, x: anytype, y: anytype) !void {
    const M = @TypeOf(g.*).Metal;
    const enc = try g.encoder();
    if (comptime @hasDecl(M, "Pipeline")) if (g.int8_prefill.exl3) |*ex_i8| {
        if (ex_i8.encodeDense(enc, w.weight, w.scales, w.biases, x.buffer, x.offset, y.buffer, y.offset, x.rows, @intCast(w.params.k), @intCast(w.params.n), w.exl3_halves, w.exl3_codebook == .mul1)) return;
    };
    const exl3 = if (g.exl3) |*v| v else return error.Qwen4RoutedLayer;
    return exl3.project(enc, w, x, y);
}

fn enabled(g: anytype) bool {
    const M = @TypeOf(g.*).Metal;
    const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits");
    if (comptime @hasDecl(@TypeOf(g.*), "has_clef") and @TypeOf(g.*).has_clef) {
        if (g.clef != null) return g.bf16 != null;
    }
    return if (has_m4) g.backend.metal4_kernels and g.backend.device.tensorUnits() else false;
}

pub fn projectPair(g: anytype, w0: anytype, w1: anytype, x: anytype, y0: anytype, y1: anytype) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    if (w0.isFitq() and w1.isFitq()) {
        if (comptime @hasField(G, "fitq2") and @TypeOf(g.fitq2) != ?void) if (g.fitq2) |*f2| {
            if (comptime @hasField(@TypeOf(f2.*), "nax") and @TypeOf(f2.nax) != ?void) if (f2.nax) |*nax| {
                const n0 = w0.fitq_name orelse return false;
                const n1 = w1.fitq_name orelse return false;
                const e0 = nax.denseEntry(n0) orelse return false;
                const e1 = nax.denseEntry(n1) orelse return false;
                if (x.rows == 0 or x.rows > nax.max_rows or x.width != e0.k or x.width != e1.k) return false;
                if (y0.rows != x.rows or y0.width != e0.n or y1.rows != x.rows or y1.width != e1.n) return error.Qwen4ProjectionShape;
                const enc = try g.encoder();
                if (x.rows == 1) {
                    const b0 = @TypeOf(nax.*).denseSplitBytes(e0);
                    const inline_ok = @TypeOf(nax.*).canInlineSplit(e0) and @TypeOf(nax.*).canInlineSplit(e1);
                    if (inline_ok) {
                        nax.encodeDenseM1Split(enc, n0, x.buffer, x.offset, nax.dense_sums_off, false);
                        nax.encodeDenseM1Split(enc, n1, x.buffer, x.offset, nax.dense_sums_off + b0, false);
                    } else {
                        if (e0.rot_in != e1.rot_in or e0.sign_in_off != e1.sign_in_off) return false;
                        nax.encodeDenseRotH16(enc, n0, x, true);
                        nax.encodeDenseM1Split(enc, n0, nax.scratch, nax.dense_xrot_off, nax.dense_sums_off, true);
                        nax.encodeDenseM1Split(enc, n1, nax.scratch, nax.dense_xrot_off, nax.dense_sums_off + b0, true);
                    }
                    enc.barrier();
                    nax.encodeDenseM1Epi(enc, n0, nax.dense_sums_off, y0.buffer, y0.offset, y0.width, 0);
                    nax.encodeDenseM1Epi(enc, n1, nax.dense_sums_off + b0, y1.buffer, y1.offset, y1.width, 0);
                    enc.barrier();
                    return true;
                }
                if (e0.rot_in != e1.rot_in or e0.sign_in_off != e1.sign_in_off) return false;
                nax.encodeDenseRotH16(enc, n0, x, true);
                if (x.rows >= 17) {
                    nax.encodeDenseP64Prerot(enc, n0, x.rows, y0.buffer, y0.offset, y0.width, 0, false);
                    nax.encodeDenseP64Prerot(enc, n1, x.rows, y1.buffer, y1.offset, y1.width, 0, true);
                } else {
                    nax.encodeDenseM16Prerot(enc, n0, x.rows, y0.buffer, y0.offset, y0.width, 0, true);
                    nax.encodeDenseM16Prerot(enc, n1, x.rows, y1.buffer, y1.offset, y1.width, 0, true);
                }
                return true;
            };
        };
        return false;
    }
    if (w0.isFitq() or w1.isFitq()) return false;
    if (w0.exl3_halves != 0 or w1.exl3_halves != 0) return false;
    if (comptime @hasDecl(@TypeOf(w0), "isUtq")) if (w0.isUtq() or w1.isUtq()) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(@TypeOf(g.*).Metal);
    var p0 = w0.params;
    var p1 = w1.params;
    p0.rows = @intCast(x.rows);
    p1.rows = @intCast(x.rows);
    if (!Bf16.canHandle(p0, x.offset) or !Bf16.canHandle(p1, x.offset)) return false;
    if (y0.rows != x.rows or y0.width != w0.params.n or y1.rows != x.rows or y1.width != w1.params.n) return error.Qwen4ProjectionShape;
    const enc = try g.encoder();
    fast.encode(enc, p0, x.buffer, x.offset, w0.weight, y0.buffer, y0.offset, y0.width, 0, false);
    fast.encode(enc, p1, x.buffer, x.offset, w1.weight, y1.buffer, y1.offset, y1.width, 0, false);
    enc.barrier();
    return true;
}

pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (x.rows == 0 or x.rows > G.projection_rows) return false;
    var has_fitq = false;
    var total_n: usize = 0;
    for (matrices) |m| {
        if (m.exl3_halves != 0 or m.params.k != @as(c_int, @intCast(x.width))) return false;
        if (m.isFitq()) has_fitq = true else if (!Bf16.canHandle(m.params, x.offset)) return false;
        total_n += @intCast(m.params.n);
    }
    if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
    if (has_fitq) {
        if (comptime @hasField(G, "fitq2") and @TypeOf(g.fitq2) != ?void) if (g.fitq2) |*f2| {
            if (comptime @hasField(@TypeOf(f2.*), "nax") and @TypeOf(f2.nax) != ?void) if (f2.nax) |*nax| {
                if (x.rows > nax.max_rows) return false;
                var first_name: ?[]const u8 = null;
                var shared_rot: u32 = 0;
                var shared_sign: u64 = 0;
                var all_inline_r1 = (x.rows == 1);
                for (matrices) |m| if (m.isFitq()) {
                    const nm = m.fitq_name orelse return false;
                    const e = nax.denseEntry(nm) orelse return false;
                    if (e.k != x.width) return false;
                    if (!@TypeOf(nax.*).canInlineSplit(e)) all_inline_r1 = false;
                    if (first_name == null) {
                        first_name = nm;
                        shared_rot = e.rot_in;
                        shared_sign = e.sign_in_off;
                    } else if (!all_inline_r1 and (e.rot_in != shared_rot or e.sign_in_off != shared_sign)) return false;
                };
                const enc = try g.encoder();
                if (x.rows == 1 and all_inline_r1) {
                    var col_b: usize = 0;
                    var sum_off = nax.dense_sums_off;
                    for (matrices) |m| {
                        if (m.isFitq()) {
                            const nm = m.fitq_name.?;
                            nax.encodeDenseM1Split(enc, nm, x.buffer, x.offset, sum_off, false);
                            sum_off += @TypeOf(nax.*).denseSplitBytes(nax.denseEntry(nm).?);
                        } else {
                            var p = m.params;
                            p.rows = 1;
                            fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col_b, false);
                        }
                        col_b += @intCast(m.params.n);
                    }
                    enc.barrier();
                    var col_e: usize = 0;
                    var epi_off = nax.dense_sums_off;
                    for (matrices) |m| {
                        if (m.isFitq()) {
                            const nm = m.fitq_name.?;
                            nax.encodeDenseM1Epi(enc, nm, epi_off, out.buffer, out.offset, out.width, col_e);
                            epi_off += @TypeOf(nax.*).denseSplitBytes(nax.denseEntry(nm).?);
                        }
                        col_e += @intCast(m.params.n);
                    }
                    enc.barrier();
                    return true;
                }
                nax.encodeDenseRotH16(enc, first_name.?, x, false);
                var col_b: usize = 0;
                for (matrices) |m| {
                    if (!m.isFitq()) {
                        var p = m.params;
                        p.rows = @intCast(x.rows);
                        fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col_b, false);
                    }
                    col_b += @intCast(m.params.n);
                }
                enc.barrier();
                if (x.rows == 1) {
                    var sum_off = nax.dense_sums_off;
                    for (matrices) |m| if (m.isFitq()) {
                        const nm = m.fitq_name.?;
                        nax.encodeDenseM1Split(enc, nm, nax.scratch, nax.dense_xrot_off, sum_off, true);
                        sum_off += @TypeOf(nax.*).denseSplitBytes(nax.denseEntry(nm).?);
                    };
                    enc.barrier();
                    var col_e: usize = 0;
                    var epi_off = nax.dense_sums_off;
                    for (matrices) |m| {
                        if (m.isFitq()) {
                            const nm = m.fitq_name.?;
                            nax.encodeDenseM1Epi(enc, nm, epi_off, out.buffer, out.offset, out.width, col_e);
                            epi_off += @TypeOf(nax.*).denseSplitBytes(nax.denseEntry(nm).?);
                        }
                        col_e += @intCast(m.params.n);
                    }
                    enc.barrier();
                    return true;
                }
                var col_f: usize = 0;
                for (matrices) |m| {
                    if (m.isFitq()) {
                        if (x.rows >= 17) {
                            nax.encodeDenseP64Prerot(enc, m.fitq_name.?, x.rows, out.buffer, out.offset, out.width, col_f, false);
                        } else {
                            nax.encodeDenseM16Prerot(enc, m.fitq_name.?, x.rows, out.buffer, out.offset, out.width, col_f, true);
                        }
                    }
                    col_f += @intCast(m.params.n);
                }
                if (x.rows >= 17) enc.barrier();
                return true;
            };
        };
        return false;
    }
    const enc = try g.encoder();
    var col: usize = 0;
    for (matrices) |m| {
        var p = m.params;
        p.rows = @intCast(x.rows);
        fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
        col += @intCast(m.params.n);
    }
    enc.barrier();
    return true;
}

pub fn hcFused(g: anytype, hc: anytype, h: anytype, normed: anytype, low: anytype, mixed: anytype, inject_out: anytype, eps: f32) !bool {
    const G = @TypeOf(g.*);
    if (comptime @hasDecl(G.Metal, "Pipeline")) if (g.int8_prefill.hc) |*hc_i8| {
        const down_ok = hc.down.exl3_halves == 0 and (hc.down.params.format == .bf16 or hc.down.params.format == .f16);
        const up_ok = hc.up.exl3_halves == 0 and (hc.up.params.format == .bf16 or hc.up.params.format == .f16);
        if (hc.norm.prepared and down_ok and up_ok) {
            const iw = if (inject_out != null) (hc.inject orelse return error.Qwen4InjectionMissing) else null;
            const inj_ok = if (iw) |m| (m.exl3_halves == 0 and m.params.format == hc.down.params.format) else true;
            if (inj_ok and hc_i8.encodeBoundary(
                try g.encoder(),
                h.rows,
                g.c.hidden,
                g.c.streams,
                low.width,
                eps,
                .{ .buf = h.buffer, .off = h.offset },
                hc.norm.buffer,
                hc.down.weight,
                hc.up.weight,
                if (iw) |m| m.weight else null,
                hc.down.params.format == .f16,
                hc.up.params.format == .f16,
                low.buffer,
                low.offset,
                mixed.buffer,
                mixed.offset,
                if (inject_out) |inj| .{ .buf = inj.buffer, .off = inj.offset } else null,
            )) return true;
        }
    };
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (!hc.norm.prepared or h.rows == 0 or h.rows > G.projection_rows) return false;
    if ((h.offset & 7) != 0 or (normed.offset & 15) != 0 or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    if (hc.down.exl3_halves != 0 or hc.up.exl3_halves != 0 or hc.down.isFitq() or hc.up.isFitq()) return false;
    var down_p = hc.down.params;
    down_p.rows = @intCast(h.rows);
    var up_p = hc.up.params;
    up_p.rows = @intCast(h.rows);
    if (!Bf16.canHandle(down_p, normed.offset) or !Bf16.canHandle(up_p, low.offset)) return false;
    var inj_p: core.weight_only.Params = undefined;
    if (inject_out != null) {
        const iw = hc.inject orelse return error.Qwen4InjectionMissing;
        if (iw.exl3_halves != 0 or iw.isFitq()) return false;
        inj_p = iw.params;
        inj_p.rows = @intCast(h.rows);
        if (!Bf16.canHandle(inj_p, normed.offset)) return false;
    }
    const enc = try g.encoder();
    fast.hcNormFused(enc, h.rows, g.c.hidden, g.c.streams, eps, h.buffer, h.offset, hc.norm.buffer, normed.buffer, normed.offset);
    if (inject_out) |inj| {
        fast.encodeHcDownInject(enc, down_p, inj_p, normed.buffer, normed.offset, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
    } else {
        fast.encodeAct(enc, down_p, normed.buffer, normed.offset, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
    }
    fast.hcUpMix(enc, h.rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, normed.buffer, normed.offset, mixed.buffer, mixed.offset);
    return true;
}

pub fn embedBroadcast(g: anytype, src: anytype, dst: anytype, hidden: usize, streams: usize) !bool {
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    if ((hidden & 7) != 0 or (src.offset & 15) != 0 or (dst.offset & 15) != 0 or src.rows == 0) return false;
    fast.embedBroadcast(try g.encoder(), src.buffer, src.offset, dst.buffer, dst.offset, src.rows, hidden, streams);
    return true;
}

pub fn hcWritebackNorm(g: anytype, h: anytype, branch: anytype, injection: anytype, next_norm: anytype, eps: f32) !bool {
    const G = @TypeOf(g.*);
    if (comptime @hasDecl(G.Metal, "Pipeline")) if (g.int8_prefill.hc) |*hc_i8| {
        if (next_norm.prepared and hc_i8.encodeWritebackPre(try g.encoder(), h.rows, g.c.hidden, g.c.streams, @intFromBool(g.rounding == .hf), eps, h.buffer, h.offset, branch.buffer, branch.offset, injection.buffer, injection.offset)) return true;
    };
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const pn = g.pre_normed orelse return false;
    if (!next_norm.prepared or h.rows == 0 or h.rows > g.pre_normed_rows) return false;
    if ((h.offset & 7) != 0 or (branch.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
    fast.hcWritebackNorm(
        try g.encoder(),
        h.rows,
        g.c.hidden,
        g.c.streams,
        @intFromBool(g.rounding == .hf),
        eps,
        h.buffer,
        h.offset,
        branch.buffer,
        branch.offset,
        injection.buffer,
        injection.offset,
        next_norm.buffer,
        pn,
    );
    return true;
}

pub fn hcFusedPreNormed(g: anytype, hc: anytype, rows: usize, low: anytype, mixed: anytype, inject_out: anytype) !bool {
    const G = @TypeOf(g.*);
    if (comptime @hasDecl(G.Metal, "Pipeline")) if (g.int8_prefill.hc) |*hc_i8| if (hc_i8.pre_h != null) {
        const down_ok = hc.down.exl3_halves == 0 and (hc.down.params.format == .bf16 or hc.down.params.format == .f16);
        const up_ok = hc.up.exl3_halves == 0 and (hc.up.params.format == .bf16 or hc.up.params.format == .f16);
        if (hc.norm.prepared and down_ok and up_ok) {
            const iw = if (inject_out != null) (hc.inject orelse return error.Qwen4InjectionMissing) else null;
            const inj_ok = if (iw) |m| (m.exl3_halves == 0 and m.params.format == hc.down.params.format) else true;
            if (inj_ok and hc_i8.encodeBoundary(
                try g.encoder(),
                rows,
                g.c.hidden,
                g.c.streams,
                low.width,
                g.c.eps,
                null,
                hc.norm.buffer,
                hc.down.weight,
                hc.up.weight,
                if (iw) |m| m.weight else null,
                hc.down.params.format == .f16,
                hc.up.params.format == .f16,
                low.buffer,
                low.offset,
                mixed.buffer,
                mixed.offset,
                if (inject_out) |inj| .{ .buf = inj.buffer, .off = inj.offset } else null,
            )) return true;
        }
        hc_i8.pre_h = null;
        return false;
    };
    if (!enabled(g)) return false;
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    const pn = g.pre_normed orelse return false;
    if (rows == 0 or rows > g.pre_normed_rows or rows > G.projection_rows or (low.offset & 15) != 0 or (g.c.hidden & 3) != 0) return false;
    if (hc.down.exl3_halves != 0 or hc.up.exl3_halves != 0 or hc.down.isFitq() or hc.up.isFitq()) return false;
    var down_p = hc.down.params;
    down_p.rows = @intCast(rows);
    var up_p = hc.up.params;
    up_p.rows = @intCast(rows);
    if (!Bf16.canHandle(down_p, 0) or !Bf16.canHandle(up_p, low.offset)) return false;
    var inj_p: core.weight_only.Params = undefined;
    if (inject_out != null) {
        const iw = hc.inject orelse return error.Qwen4InjectionMissing;
        if (iw.exl3_halves != 0 or iw.isFitq()) return false;
        inj_p = iw.params;
        inj_p.rows = @intCast(rows);
        if (!Bf16.canHandle(inj_p, 0)) return false;
    }
    const enc = try g.encoder();
    if (inject_out) |inj| {
        fast.encodeHcDownInject(enc, down_p, inj_p, pn, 0, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
    } else {
        fast.encodeAct(enc, down_p, pn, 0, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
    }
    fast.hcUpMix(enc, rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, pn, 0, mixed.buffer, mixed.offset);
    return true;
}

pub fn routedFused(
    g: anytype,
    layer: usize,
    router_w: anytype,
    shared_router_w: anytype,
    dense: anytype,
    x: anytype,
    logits: anytype,
    shared_gate: anytype,
    shared_g: anytype,
    shared_u: anytype,
    shared_act: anytype,
    shared: anytype,
    picks: anytype,
    weights: anytype,
    y: anytype,
) !bool {
    if (!enabled(g)) return false;
    const G = @TypeOf(g.*);
    if (comptime @hasField(G, "fitq2") and @TypeOf(g.fitq2) != ?void) if (g.fitq2) |*f2| {
        if (comptime @hasField(@TypeOf(f2.*), "nax") and @TypeOf(f2.nax) != ?void) if (f2.nax) |*nax| {
            const fast = if (g.bf16) |*f| f else return false;
            const Bf16 = Bf16Mod.Kernels(G.Metal);
            if (!nax.canForward(layer, x.rows) or x.rows > G.projection_rows) return false;
            if (router_w.exl3_halves != 0 or shared_router_w.exl3_halves != 0 or dense.gate.exl3_halves != 0 or dense.up.exl3_halves != 0 or dense.down.exl3_halves != 0) return false;
            if (router_w.isFitq() or shared_router_w.isFitq()) return false;
            var rp, var srp = .{ router_w.params, shared_router_w.params };
            rp.rows = @intCast(x.rows);
            srp.rows = @intCast(x.rows);
            if (!Bf16.canHandle(rp, x.offset) or !Bf16.canHandle(srp, x.offset)) return false;
            if (dense.gate.isFitq() or dense.up.isFitq() or dense.down.isFitq()) {
                if (x.rows != 1 or g.c.experts > 256) return false;
                if (!dense.gate.isFitq() or !dense.up.isFitq() or !dense.down.isFitq()) return false;
                const gn = dense.gate.fitq_name orelse return false;
                const un = dense.up.fitq_name orelse return false;
                const dn = dense.down.fitq_name orelse return false;
                if (!nax.canSharedR1(gn, un, dn, g.c.intermediate)) return false;
                const enc = try g.encoder();
                if (fast.q8 == null and nax.canFusedRouter(g, 1, x.offset, 0, 0)) {
                    nax.encodeFusedRouterTopk(enc, g, x, router_w, shared_router_w, picks, weights, shared_gate, false);
                    nax.encodeRotGuIn(enc, g, layer, x, false);
                    nax.encodeSharedGuSwigluR1(enc, gn, un, dn, x, true);
                } else {
                    fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
                    fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
                    nax.encodeSharedGuSwigluR1(enc, gn, un, dn, x, true);
                    nax.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, true);
                }
                nax.encodeGuSwigluR1(enc, g, layer, picks, false);
                nax.encodeSharedDownR1(enc, dn, shared, true);
                nax.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
                return true;
            }
            var gp, var up, var dp = .{ dense.gate.params, dense.up.params, dense.down.params };
            gp.rows = @intCast(x.rows);
            up.rows = @intCast(x.rows);
            dp.rows = @intCast(x.rows);
            if (!Bf16.canHandle(gp, x.offset) or !Bf16.canHandle(up, x.offset) or !Bf16.canHandle(dp, shared_act.offset) or gp.n != up.n or gp.k != up.k) return false;
            const enc = try g.encoder();
            if (fast.q8 == null and nax.canFusedRouter(g, x.rows, x.offset, 0, 0)) {
                nax.encodeFusedRouterTopk(enc, g, x, router_w, shared_router_w, picks, weights, shared_gate, false);
                fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
                if (x.rows == 1) {
                    nax.encodeRotGuIn(enc, g, layer, x, false);
                    fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                    nax.encodeGuSwigluR1(enc, g, layer, picks, true);
                    nax.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
                    return true;
                }
                nax.encodeBucket(enc, g, x.rows, picks, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                nax.encodeMultiMatmulsAndCombine(enc, g, layer, x, shared_gate, shared, picks, weights, y, true);
                return true;
            }
            if (x.rows == 1 and g.c.experts <= 256) {
                fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
                fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
                nax.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, false);
                fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
                nax.encodeGuSwigluR1(enc, g, layer, picks, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                nax.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
                return true;
            }
            fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
            fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
            fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
            nax.encodeRouteAndBucket(enc, g, x.rows, logits, picks, weights, false);
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
            nax.encodeMultiMatmulsAndCombine(enc, g, layer, x, shared_gate, shared, picks, weights, y, true);
            return true;
        };
        return false;
    };
    if (comptime !@hasDecl(core, "exl3_projection")) return false;
    const exw = if (g.exl3) |*v| v else return false;
    if (comptime !@hasField(@TypeOf(exw.*), "nax_moe")) return false;
    const ex = if (exw.nax_moe) |*nax| nax else return false;
    if (ex.isStreaming()) {
        if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > G.projection_rows) return false;
        const cmd = g.backend.commands orelse return false;
        const Bf16 = Bf16Mod.Kernels(G.Metal);
        const fast_opt = if (g.bf16) |*f| f else null;
        // CB #1 (open): fused router+topk when eligible (matches resident bits), else projectPair + route.
        const use_fused_router = fast_opt != null and fast_opt.?.q8 == null and
            router_w.exl3_halves == 0 and shared_router_w.exl3_halves == 0 and
            ex.canFusedRouter(g, x.rows, x.offset, 0, 0);
        var did_bucket = false;
        if (use_fused_router) {
            const enc0 = try cmd.encoder();
            ex.encodeFusedRouterTopk(enc0, g, x, router_w, shared_router_w, picks, weights, shared_gate, true);
        } else {
            if (!(try g.projectPair(router_w, shared_router_w, x, logits, shared_gate))) {
                try g.project(router_w, x, logits);
                try g.project(shared_router_w, x, shared_gate);
            }
            const enc0 = try cmd.encoder();
            did_bucket = ex.canRouteBucket(g, layer, x.rows);
            if (did_bucket) {
                ex.encodeRouteBucket(enc0, g, x.rows, logits, picks, weights, true);
            } else {
                ex.encodeRoute(enc0, g, x.rows, logits, picks, weights, true);
            }
        }
        const route_cb = (cmd.active orelse return false).retain();
        defer route_cb.release();
        try g.flush();
        // CB #2: shared_expert runs concurrently on GPU while CPU waits for CB #1 and streams missed LRU experts.
        var fused_shared = false;
        if (fast_opt) |fast| {
            if (dense.gate.exl3_halves == 0 and dense.up.exl3_halves == 0 and dense.down.exl3_halves == 0) {
                var gp = dense.gate.params;
                var up = dense.up.params;
                var dp = dense.down.params;
                gp.rows = @intCast(x.rows);
                up.rows = @intCast(x.rows);
                dp.rows = @intCast(x.rows);
                if (Bf16.canHandle(gp, x.offset) and Bf16.canHandle(up, x.offset) and Bf16.canHandle(dp, shared_act.offset) and gp.n == up.n and gp.k == up.k) {
                    const enc1 = try cmd.encoder();
                    fast.encodeGuSwiglu(enc1, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
                    fast.encode(enc1, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                    fused_shared = true;
                }
            }
        }
        if (!fused_shared) {
            const sg = shared_g orelse return error.Qwen4RoutedLayer;
            const su = shared_u orelse return error.Qwen4RoutedLayer;
            if (!(try g.projectPair(dense.gate, dense.up, x, sg, su))) {
                try g.project(dense.gate, x, sg);
                try g.project(dense.up, x, su);
            }
            try g.swiglu(sg, su, shared_act);
            try g.project(dense.down, shared_act, shared);
        }
        try g.flush();
        // Wait only for CB #1 (route) while CB #2 (shared_expert) runs; ensureActive is disjoint from CB #2.
        try cmd.waitOnly(route_cb);
        try ex.ensureActive(layer, picks.buffer, picks.offset, x.rows * g.c.top_k, g.c.experts);
        // CB #3 (open): MoE matmuls + combine run after CB #2 in queue order.
        const enc2 = try cmd.encoder();
        ex.useWeightResources(enc2, layer);
        if (did_bucket) {
            if (!ex.canGuFused(g, layer, x.rows)) ex.encodeRotGuIn(enc2, g, layer, x, picks, true);
        } else {
            ex.encodePreMatmul(enc2, g, layer, x, picks, true);
        }
        ex.encodeMatmulsAndCombine(enc2, g, layer, x, shared_gate, shared, picks, weights, y);
        return true;
    }
    const fast = if (g.bf16) |*f| f else return false;
    const Bf16 = Bf16Mod.Kernels(G.Metal);
    if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > G.projection_rows) return false;
    if (router_w.exl3_halves != 0 or shared_router_w.exl3_halves != 0 or dense.gate.exl3_halves != 0 or dense.up.exl3_halves != 0 or dense.down.exl3_halves != 0) return false;
    if (router_w.isFitq() or shared_router_w.isFitq() or dense.gate.isFitq() or dense.up.isFitq() or dense.down.isFitq()) return false;
    var rp = router_w.params;
    var srp = shared_router_w.params;
    var gp = dense.gate.params;
    var up = dense.up.params;
    var dp = dense.down.params;
    rp.rows = @intCast(x.rows);
    srp.rows = @intCast(x.rows);
    gp.rows = @intCast(x.rows);
    up.rows = @intCast(x.rows);
    dp.rows = @intCast(x.rows);
    if (!Bf16.canHandle(rp, x.offset) or !Bf16.canHandle(srp, x.offset) or !Bf16.canHandle(gp, x.offset) or !Bf16.canHandle(up, x.offset) or !Bf16.canHandle(dp, shared_act.offset) or gp.n != up.n or gp.k != up.k) return false;
    const enc = try g.encoder();
    if (fast.q8 == null and ex.canFusedRouter(g, x.rows, x.offset, 0, 0)) {
        ex.encodeFusedRouterTopk(enc, g, x, router_w, shared_router_w, picks, weights, shared_gate, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        if (x.rows == 1 and ex.canFusedR1(g, layer, 1)) {
            ex.encodeRotGuIn(enc, g, layer, x, picks, false);
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
            ex.encodeGuSwigluR1(enc, g, layer, picks, true);
            ex.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
            return true;
        }
        ex.encodePreMatmul(enc, g, layer, x, picks, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
        ex.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
        ex.encodeDown(enc, g, layer, x.rows, picks, true);
        ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        return true;
    }
    if (x.rows == 1 and g.c.experts <= 256) {
        fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
        fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
        ex.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, false);
        fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
        if (ex.canFusedR1(g, layer, 1)) {
            ex.encodeGuSwigluR1(enc, g, layer, picks, false);
            fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
            ex.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
            return true;
        }
        ex.encodeGu(enc, g, layer, x, picks, true);
        ex.encodeSwigluRot(enc, g, layer, x.rows, picks, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodeDown(enc, g, layer, x.rows, picks, true);
        ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        return true;
    }
    fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
    fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
    fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
    if (ex.canRouteBucket(g, layer, x.rows)) {
        ex.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        if (!ex.canGuFused(g, layer, x.rows)) ex.encodeRotGuIn(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    } else {
        ex.encodeRoute(enc, g, x.rows, logits, picks, weights, false);
        fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
        ex.encodePreMatmul(enc, g, layer, x, picks, true);
        ex.encodeGu(enc, g, layer, x, picks, true);
    }
    ex.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
    ex.encodeDown(enc, g, layer, x.rows, picks, true);
    ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
    return true;
}

pub fn enableQ8(comptime Bf16: type, comptime Q8: type, g: anytype, a: std.mem.Allocator) void {
    if (comptime Bf16 != void) if (g.bf16) |*b| {
        b.enableQ8(a, g.backend.device);
        return;
    };
    if (comptime Q8 != void) if (g.q8 == null) {
        g.q8 = Q8.load(a, g.backend.device);
    };
}
