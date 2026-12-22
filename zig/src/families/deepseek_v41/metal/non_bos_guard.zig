//! Select bias by absolute position using the existing Metal route kernel, preserving image flags.
const mtl = @import("metal");
const g = @import("glue.zig");

pub const Selection = struct { masked: g.Ref, original_rows: u64, experts: u32, image_bias: bool };

fn plus(r: g.Ref, bytes: usize) g.Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub fn decode(x: anytype, w: anytype) g.Route {
    const s = x.s;
    var r: g.Route = .{ .logits = s.logits, .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = s.image, .picks = s.picks, .weights = s.wts };
    if (w.non_bos_bias) |b| {
        var original_rows: u64 = 0;
        if (x.segs.len == 0) {
            if (x.p0 == 0) original_rows = 1;
        } else for (x.segs) |seg| {
            if (seg.p0 == 0 and seg.n > 0) original_rows |= @as(u64, 1) << @intCast(seg.r0);
        }
        r.guard = .{ .masked = .{ .buf = b }, .original_rows = original_rows, .experts = x.c.experts, .image_bias = w.gate_bvl != null };
    }
    return r;
}

pub fn prompt(x: anytype, w: anytype, start: u32) g.Route {
    const s = x.s;
    const c = x.c;
    var r: g.Route = .{ .logits = x.at(s.logits, start, 4 * c.experts), .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = x.at(s.image, start, 1), .picks = x.at(s.picks, start, 4 * c.topk), .weights = x.at(s.wts, start, 4 * c.topk) };
    if (w.non_bos_bias) |b| r.guard = .{ .masked = .{ .buf = b }, .original_rows = @intFromBool(start == 0), .experts = c.experts, .image_bias = w.gate_bvl != null };
    return r;
}

pub fn encode(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, r: g.Route, rows: u32, topk: u32, scale: f32) void {
    const guard = @import("dsv41").non_bos_guard;
    const selection = r.guard.?;
    var first: u32 = 0;
    while (first < rows) {
        const end = guard.span(rows, first, selection.original_rows);
        const part = slice(r, first, topk);
        g.route(pipe, e, part, end - first, topk, scale);
        first = end;
    }
}

pub fn slice(r: g.Route, first: u32, topk: u32) g.Route {
    const selection = r.guard.?;
    const original = first < 64 and selection.original_rows & (@as(u64, 1) << @intCast(first)) != 0;
    var part = r;
    part.guard = null;
    part.logits = plus(r.logits, @as(usize, first) * selection.experts * 4);
    part.picks = plus(r.picks, @as(usize, first) * topk * 4);
    part.weights = plus(r.weights, @as(usize, first) * topk * 4);
    part.image = plus(r.image, first);
    if (!original) part.bias = selection.masked;
    if (!selection.image_bias) part.bias_vl = part.bias;
    return part;
}
