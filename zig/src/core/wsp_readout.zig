//! Opt-in WSP readout_only taps in core: dot, cosine or projection reads of one layer's hidden rows; null is off.
const std = @import("std");
const wsp = @import("lanes").wsp;

/// How a probe turns one hidden row into a number; every sum adds exact f32 products in f64 in channel order.
pub const Mode = enum(u8) {
    /// bias + sum(w[i] * x[i]), the same bits as `wsp.score` gives for the same row and probe.
    dot,
    /// sum(w[i] * x[i]) / (|w| * |x|), held to [-1, 1]; a probe bias is refused and an all-zero row has no angle.
    cosine,
    /// sum(w[i] * x[i]) / |w|, the row's signed length along the probe; a probe bias is refused.
    projection,
};

/// A readout_only probe set as core takes it: the request's readout, its mode, and the flag stated explicitly.
pub const Descriptor = struct {
    /// Must be true: core only reads hidden rows, so a descriptor that could steer is refused, never run.
    readout_only: bool,
    mode: Mode = .dot,
    readout: wsp.Readout,
};

/// A descriptor admitted against one engine's depth and hidden width; it borrows the probes' weights.
pub const Plan = struct {
    layer: u32,
    width: u32,
    mode: Mode,
    probes: []const wsp.Probe,
    /// Each probe's weight norm sqrt(sum(w[i] * w[i])), worked out once at admission.
    norms: [wsp.max_probes]f64,

    /// Refuses a descriptor that is not readout_only, fails `wsp.Readout.check`, or cannot score in its mode.
    pub fn init(d: Descriptor, layers: u32, hidden: u32) !Plan {
        if (!d.readout_only) return error.WspNotReadoutOnly;
        try d.readout.check(layers, hidden);
        var p: Plan = .{ .layer = d.readout.layer, .width = hidden, .mode = d.mode, .probes = d.readout.probes, .norms = @splat(0) };
        for (d.readout.probes, p.norms[0..d.readout.probes.len]) |probe, *norm| {
            if (d.mode != .dot and probe.bias != 0) return error.WspBiasMode;
            norm.* = @sqrt(squares(probe.weights));
            if (d.mode != .dot and norm.* == 0) return error.WspZeroProbe;
        }
        return p;
    }
};

/// Sums one hidden row fed in channel-ordered chunks; any split of a row gives the bits a whole-row read gives.
pub const Accumulator = struct {
    plan: *const Plan,
    dots: [wsp.max_probes]f64 = @splat(0),
    row_squares: f64 = 0,
    at: u32 = 0,

    pub fn init(plan: *const Plan) Accumulator {
        var acc: Accumulator = .{ .plan = plan };
        acc.reset();
        return acc;
    }

    /// Drops any partial row; each probe's sum starts at its bias, as `wsp.score` starts.
    pub fn reset(acc: *Accumulator) void {
        for (acc.plan.probes, acc.dots[0..acc.plan.probes.len]) |p, *d| d.* = p.bias;
        acc.row_squares = 0;
        acc.at = 0;
    }

    /// Adds the row's next channels; a chunk past the width or holding a non-finite value changes nothing.
    pub fn feed(acc: *Accumulator, chunk: []const f32) !void {
        try acc.feedAny(f32, chunk);
    }

    /// The same over BF16 channels as engines keep rows; each value widens to f32 exactly.
    pub fn feedBf16(acc: *Accumulator, chunk: []const u16) !void {
        try acc.feedAny(u16, chunk);
    }

    fn feedAny(acc: *Accumulator, comptime T: type, chunk: []const T) !void {
        if (chunk.len > acc.plan.width - acc.at) return error.WspProbeWidth;
        for (chunk) |v| if (!std.math.isFinite(widen(v))) return error.WspNonFiniteRow;
        const end = acc.at + chunk.len;
        for (acc.plan.probes, acc.dots[0..acc.plan.probes.len]) |p, *d| {
            for (chunk, p.weights[acc.at..end]) |v, w| d.* += @as(f64, widen(v)) * @as(f64, w);
        }
        if (acc.plan.mode == .cosine) {
            for (chunk) |v| acc.row_squares += @as(f64, widen(v)) * @as(f64, widen(v));
        }
        acc.at = @intCast(end);
    }

    /// Each probe's value into `out` once every channel is in; a short row or wrong `out` keeps the partial row.
    pub fn finish(acc: *Accumulator, out: []f64) !void {
        const n = acc.plan.probes.len;
        if (out.len != n) return error.WspOutput;
        if (acc.at != acc.plan.width) return error.WspShortRow;
        defer acc.reset(); // a finished row starts the next, a refused zero cosine row included
        const row_norm = @sqrt(acc.row_squares);
        if (acc.plan.mode == .cosine and row_norm == 0) return error.WspZeroRow;
        for (out, acc.dots[0..n], acc.plan.norms[0..n]) |*o, dot, norm| o.* = switch (acc.plan.mode) {
            .dot => dot,
            .projection => dot / norm,
            .cosine => std.math.clamp(dot / (norm * row_norm), -1, 1),
        };
    }
};

/// One whole row's values into `out`: a single `feed` then `finish`, so it matches any chunked read of the row.
pub fn readRow(plan: *const Plan, row: []const f32, out: []f64) !void {
    try readAny(f32, plan, row, out);
}

/// The same over a BF16 row.
pub fn readRowBf16(plan: *const Plan, row: []const u16, out: []f64) !void {
    try readAny(u16, plan, row, out);
}

fn readAny(comptime T: type, plan: *const Plan, row: []const T, out: []f64) !void {
    if (row.len != plan.width) return error.WspProbeWidth;
    var acc = Accumulator.init(plan);
    try acc.feedAny(T, row);
    try acc.finish(out);
}

/// One probe value the sink keeps: the token, layer and probe it came from, and how it was scored.
pub const Reading = struct {
    token: u64,
    layer: u32,
    probe: u8,
    mode: Mode,
    value: f64,
};

/// A bounded ring of readings over caller-owned slots: it never allocates, and once full it overwrites the oldest.
pub const Sink = struct {
    slots: []Reading,
    start: usize = 0,
    len: usize = 0,
    /// Every reading ever pushed, whether still kept or since overwritten.
    pushed: u64 = 0,
    /// Readings overwritten because the ring was full; clear() keeps it, as it keeps `pushed`.
    overwritten: u64 = 0,

    pub fn init(slots: []Reading) !Sink {
        if (slots.len == 0) return error.WspSinkCapacity;
        return .{ .slots = slots };
    }

    pub fn push(s: *Sink, r: Reading) void {
        if (s.len < s.slots.len) {
            s.slots[(s.start + s.len) % s.slots.len] = r;
            s.len += 1;
        } else {
            s.slots[s.start] = r;
            s.start = (s.start + 1) % s.slots.len;
            s.overwritten += 1;
        }
        s.pushed += 1;
    }

    /// Readings overwritten because the ring was full.
    pub fn dropped(s: *const Sink) u64 {
        return s.overwritten;
    }

    /// The i-th kept reading, oldest first.
    pub fn get(s: *const Sink, i: usize) ?Reading {
        if (i >= s.len) return null;
        return s.slots[(s.start + i) % s.slots.len];
    }

    /// Copies one layer's kept readings, oldest first, into `out` and returns how many; the rest do not fit.
    pub fn layerReadings(s: *const Sink, layer: u32, out: []Reading) usize {
        var n: usize = 0;
        for (0..s.len) |i| {
            const r = s.get(i).?;
            if (r.layer != layer) continue;
            if (n == out.len) break;
            out[n] = r;
            n += 1;
        }
        return n;
    }

    /// Forgets the kept readings; the lifetime `pushed` and `dropped()` counts carry on.
    pub fn clear(s: *Sink) void {
        s.start = 0;
        s.len = 0;
    }
};

/// The serving hook: a null plan or another layer reads nothing; a refused row pushes nothing.
pub fn tap(plan: ?*const Plan, sink: *Sink, token: u64, layer: u32, row: []const f32) !void {
    try tapAny(f32, plan, sink, token, layer, row);
}

/// The same over a BF16 row.
pub fn tapBf16(plan: ?*const Plan, sink: *Sink, token: u64, layer: u32, row: []const u16) !void {
    try tapAny(u16, plan, sink, token, layer, row);
}

fn tapAny(comptime T: type, plan: ?*const Plan, sink: *Sink, token: u64, layer: u32, row: []const T) !void {
    const p = plan orelse return;
    if (layer != p.layer) return;
    var values: [wsp.max_probes]f64 = undefined;
    const n = p.probes.len;
    try readAny(T, p, row, values[0..n]);
    for (values[0..n], 0..) |v, i| sink.push(.{ .token = token, .layer = layer, .probe = @intCast(i), .mode = p.mode, .value = v });
}

fn widen(v: anytype) f32 {
    return if (@TypeOf(v) == u16) @bitCast(@as(u32, v) << 16) else v;
}

fn squares(values: []const f32) f64 {
    var sum: f64 = 0;
    for (values) |v| sum += @as(f64, v) * @as(f64, v);
    return sum;
}

// A null plan costs one pointer and one compare: an optional pointer carries no tag.
comptime {
    std.debug.assert(@sizeOf(?*const Plan) == @sizeOf(*const Plan));
}
