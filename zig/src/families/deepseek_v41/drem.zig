//! DREM, opt-in and off by default: in-graph masking of a verify window's doomed draft rows (host contract).
const std = @import("std");
const coal4 = @import("coal4.zig");

pub const Config = struct {
    /// Off unless asked for: every row keeps its routed experts at every layer.
    on: bool = false,
    /// The layer whose output the probe reads; doomed rows drop routed experts only in the layers after it.
    probe_layer: u32 = 15,
    /// A draft row scoring below this is doomed, and so is every row under it; NaN never dooms.
    threshold: f32 = 0.0,
};

pub const Error = error{ DremShape, Coal4Shape, Coal4Pick };

/// A linear survival probe on the probe layer's output; its weights come from calibration and none ship here.
pub const Probe = struct {
    weights: []const f32,
    bias: f32,
};

/// Each row's survival score, `bias + sum(weights[i] * hidden[i])` in index order, from `hidden` [rows, dim].
pub fn scores(p: Probe, hidden: []const f32, out: []f32) error{DremShape}!void {
    const dim = p.weights.len;
    if (dim == 0 or hidden.len % dim != 0 or hidden.len / dim != out.len) return error.DremShape;
    for (out, 0..) |*s, r| {
        var acc: f32 = 0.0;
        for (p.weights, hidden[r * dim ..][0..dim]) |w, h| acc += w * h;
        s.* = p.bias + acc;
    }
}

/// Parents as the window's rows hold them: row 0 is the pending token (-1), every other row follows its parent.
pub fn checkParents(parents: []const i32) error{DremShape}!void {
    if (parents.len == 0 or parents[0] != -1) return error.DremShape;
    for (parents[1..], 1..) |q, r| if (q < 0 or q >= r) return error.DremShape;
}

/// Mark doomed rows: a low score, or any doomed ancestor, since a row attends its ancestors' later-layer keys.
pub fn plan(cfg: Config, row_scores: []const f32, parents: []const i32, doomed: []bool) error{DremShape}!u32 {
    try checkParents(parents);
    if (row_scores.len != parents.len or doomed.len != parents.len) return error.DremShape;
    @memset(doomed, false);
    if (!cfg.on) return 0;
    var n: u32 = 0;
    for (1..parents.len) |r| {
        doomed[r] = row_scores[r] < cfg.threshold or doomed[@intCast(parents[r])];
        n += @intFromBool(doomed[r]);
    }
    return n;
}

/// Whether a layer drops doomed rows' experts: on, and after the probe layer, whose output the probe reads.
pub fn applies(cfg: Config, layer: u32) bool {
    return cfg.on and layer > cfg.probe_layer;
}

/// Doomed rows' routed slots take the drop marker and weight 0 and the shared slot stays; run before Coal4.
pub fn apply(cfg: Config, layer: u32, doomed: []const bool, w: coal4.Window) Error!u32 {
    try coal4.check(w);
    if (doomed.len != w.rows or (doomed.len > 0 and doomed[0])) return error.DremShape;
    if (!applies(cfg, layer)) return 0;
    var dropped: u32 = 0;
    for (doomed, 0..) |d, r| if (d) for (r * w.slots..r * w.slots + w.k) |i| {
        if (w.pick[i] == w.drop()) continue;
        w.pick[i] = w.drop();
        w.wts[i] = 0.0;
        dropped += 1;
    };
    return dropped;
}

/// The rows a window may keep: its accepted path up to the first doomed row, whose keys and pick are not exact.
pub fn kept(doomed: []const bool, path: []const u32) error{DremShape}![]const u32 {
    if (path.len == 0 or path[0] != 0 or doomed.len == 0 or doomed[0]) return error.DremShape;
    for (path, 0..) |row, i| {
        if (row >= doomed.len) return error.DremShape;
        if (doomed[row]) return path[0..i];
    }
    return path;
}
