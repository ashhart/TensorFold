//! FITQ 2.0 Metal Qwen4 dispatch helpers extracted from metal_gpu.zig and metal_gpu_fast.zig.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const Reader = @import("reader.zig").Reader;

pub fn openReader(
    comptime Fitq2: type,
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    c: *const cfg.Config,
    shared: @import("weights.zig").SharedExpert,
    p: *cfg.Problem,
) !Reader {
    if (try core.checkpoint.fitq_model.format.v2.isDir(io, dir)) {
        if (Fitq2 == void) return error.MissingFitq;
        return @import("metal_fitq2.zig").openReader(a, io, dir, c, p);
    }
    return Reader.openLayout(a, io, dir, c, shared, p);
}

pub fn bytes(
    comptime Fitq2: type,
    a: std.mem.Allocator,
    reader: *Reader,
    c: *const cfg.Config,
    rows: usize,
) !usize {
    if (Fitq2 == void) return error.MissingFitq;
    return Fitq2.bytes(a, reader, c, rows);
}

pub fn loadFitq(g: anytype, a: std.mem.Allocator, reader: *Reader, rows: usize, p: *cfg.Problem) !void {
    const Fitq2 = @TypeOf(g.*).Fitq2Weights;
    if (Fitq2 == void) return error.MissingFitq;
    g.fitq2 = try Fitq2.load(a, reader, g, rows, p);
}

pub fn project(g: anytype, w: anytype, x: anytype, y: anytype) !void {
    const Fitq2 = @TypeOf(g.*).Fitq2Weights;
    if (Fitq2 == void) return error.MissingFitq;
    const f2 = if (g.fitq2) |*v| v else return error.MissingFitq;
    return f2.project(g, w, x, y);
}

pub fn projectPair(g: anytype, w0: anytype, w1: anytype, x: anytype, y0: anytype, y1: anytype) !bool {
    const G = @TypeOf(g.*);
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

pub fn projectPacked(g: anytype, fast: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    const G = @TypeOf(g.*);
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

pub fn routedFused(
    comptime Bf16: type,
    g: anytype,
    layer: usize,
    router_w: anytype,
    shared_router_w: anytype,
    dense: anytype,
    x: anytype,
    logits: anytype,
    shared_gate: anytype,
    shared_act: anytype,
    shared: anytype,
    picks: anytype,
    weights: anytype,
    y: anytype,
) !?bool {
    const G = @TypeOf(g.*);
    if (comptime @hasField(G, "fitq2") and @TypeOf(g.fitq2) != ?void) if (g.fitq2) |*f2| {
        if (comptime @hasField(@TypeOf(f2.*), "nax") and @TypeOf(f2.nax) != ?void) if (f2.nax) |*nax| {
            const fast = if (g.bf16) |*f| f else return false;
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
    return null;
}
