//! Certified top-k screening of a BF16 lm_head through a proxy: prune rows that cannot reach the exact top-k.
const std = @import("std");
const cert = @import("certificate.zig");

pub const max_k = 64;
pub const invalid_token = std.math.maxInt(u32);

/// `.bf16` rounds each exact f32 logit to BF16 before ranking, as a BF16 logits buffer does.
pub const LogitFormat = enum { f32, bf16 };

/// Why a screen gave up; anything but `.none` means the caller must run the full exact scan.
pub const Fallback = enum {
    none,
    nonfinite_input,
    nonfinite_proxy,
    invalid_certificate,
    range,
    budget,
    bound_violation,
};

pub const Error = error{ BadK, BadShape };

pub const Params = struct { k: usize, max_suspects: usize, format: LogitFormat = .f32 };

/// Proxy scores are f32-accumulated ⟨x, ŵ_i⟩; residual and norm come from `certificate.certify`.
pub const Inputs = struct {
    x: []const f32,
    proxy_scores: []const f32,
    residual: []const f32,
    norm: []const f32,
};

/// Row-major `[vocab][dim]` BF16 lm_head words.
pub const Matrix = struct { weights: []const u16, dim: usize, vocab: usize };

pub const Interval = struct { lower: f64, upper: f64 };

pub const Screen = struct {
    suspects: []u32,
    cutoff: f64,
    cutoff_row: u32,
    x_norm: f64,
    fallback: Fallback,
    pruned_rows: usize,
    evaluated_rows: usize,
};

pub const Entry = struct { token: u32 = invalid_token, score: f32 = 0 };

/// Exact top-k as a full scan reports it: any non-finite logit empties it (mask 1 NaN, 2 +inf, 4 -inf).
pub const TopK = struct {
    count: usize = 0,
    nonfinite: u32 = 0,
    entries: [max_k]Entry = @splat(.{}),

    pub fn slice(self: *const TopK) []const Entry {
        return self.entries[0..self.count];
    }
};

pub const Result = struct { top: TopK, screen: Screen, fallback_full_scan: bool };

pub const Verdict = struct {
    identical: bool,
    mismatches: usize,
    count: usize,
    fallback_full_scan: bool,
    fallback: Fallback,
    pruned_rows: usize,
    evaluated_rows: usize,
};

/// Exact ranking: higher score first, then the lower token id.
pub fn before(a: Entry, b: Entry) bool {
    return a.score > b.score or (a.score == b.score and a.token < b.token);
}

/// The format's value of an f64 bound: monotone, and equal to the ranked logit for every f32 input.
pub fn key(v: f64, format: LogitFormat) f64 {
    return switch (format) {
        .f32 => v,
        .bf16 => cert.bf16(cert.toBf16(@floatCast(v))),
    };
}

/// A row may be pruned only when its upper bound ranks strictly below the cutoff; equality stays a suspect.
pub fn prunes(upper: f64, cutoff: f64, format: LogitFormat) bool {
    return key(upper, format) < key(cutoff, format);
}

/// The ranked logit of one row: the exact f32 logit, rounded to BF16 for `.bf16`.
pub fn rankedLogit(x: []const f32, row: []const u16, format: LogitFormat) f32 {
    const z = cert.exactLogit(x, row);
    return switch (format) {
        .f32 => z,
        .bf16 => cert.bf16(cert.toBf16(z)),
    };
}

const Bound = union(enum) { ok: Interval, refused: Fallback };

/// `[lower, upper]` holds the exact f32 logit: ‖x‖·r_i plus the exact and proxy dot-product slack.
pub fn interval(dim: usize, x_norm: f64, score: f32, residual: f32, norm: f32) Bound {
    if (!std.math.isFinite(score)) return .{ .refused = .nonfinite_proxy };
    if (!std.math.isFinite(residual) or !std.math.isFinite(norm) or !(residual >= 0) or !(norm >= 0))
        return .{ .refused = .invalid_certificate };
    const r: f64 = residual;
    const w_norm: f64 = norm;
    const proxy_norm = cert.up(w_norm + r);
    const fits = cert.fitsF32(dim, x_norm, w_norm) and cert.fitsF32(dim, x_norm, proxy_norm);
    if (!fits) return .{ .refused = .range };
    const spread = cert.up(cert.up(x_norm * r) + cert.dotSlack(dim, x_norm, w_norm));
    const radius = cert.up(spread + cert.dotSlack(dim, x_norm, proxy_norm));
    if (!std.math.isFinite(radius)) return .{ .refused = .range };
    const s: f64 = score;
    return .{ .ok = .{ .lower = cert.down(s - radius), .upper = cert.up(s + radius) } };
}

fn check(p: Params, in: Inputs, out: []const u32) Error!void {
    if (p.k == 0 or p.k > max_k) return error.BadK;
    const vocab = in.proxy_scores.len;
    if (in.residual.len != vocab or in.norm.len != vocab or vocab > invalid_token) return error.BadShape;
    if (out.len < @min(p.max_suspects, vocab)) return error.BadShape;
}

fn refuse(s: *Screen, why: Fallback, vocab: usize) Screen {
    s.fallback = why;
    s.suspects = s.suspects[0..0];
    s.pruned_rows = 0;
    s.evaluated_rows = vocab;
    return s.*;
}

const Anchor = struct { lower: f64, row: u32 };

fn ahead(a: Anchor, b: Anchor) bool {
    return a.lower > b.lower or (a.lower == b.lower and a.row < b.row);
}

/// Writes the ascending suspect rows `{ i : key(upper_i) >= key(k-th largest lower) }` into `out`.
pub fn screen(p: Params, in: Inputs, out: []u32) Error!Screen {
    try check(p, in, out);
    const vocab = in.proxy_scores.len;
    const dim = in.x.len;
    var s = Screen{
        .suspects = out[0..0],
        .cutoff = -std.math.inf(f64),
        .cutoff_row = invalid_token,
        .x_norm = 0,
        .fallback = .none,
        .pruned_rows = 0,
        .evaluated_rows = vocab,
    };
    s.x_norm = cert.normUp(in.x) orelse return refuse(&s, .nonfinite_input, vocab);
    var top: [max_k]Anchor = undefined;
    var held: usize = 0;
    for (in.proxy_scores, in.residual, in.norm, 0..) |score, r, n, i| {
        const b = switch (interval(dim, s.x_norm, score, r, n)) {
            .ok => |b| b,
            .refused => |why| return refuse(&s, why, vocab),
        };
        // Any non-finite ranked row invalidates the full result, including rows the screen would prune.
        if (p.format == .bf16 and
            (!std.math.isFinite(key(b.lower, .bf16)) or !std.math.isFinite(key(b.upper, .bf16))))
            return refuse(&s, .range, vocab);
        const item = Anchor{ .lower = b.lower, .row = @intCast(i) };
        if (held == p.k and !ahead(item, top[p.k - 1])) continue;
        var at = @min(held, p.k - 1);
        while (at > 0 and ahead(item, top[at - 1])) : (at -= 1) top[at] = top[at - 1];
        top[at] = item;
        held = @min(held + 1, p.k);
    }
    if (held == p.k) {
        s.cutoff = top[p.k - 1].lower;
        s.cutoff_row = top[p.k - 1].row;
    }
    var count: usize = 0;
    for (in.proxy_scores, in.residual, in.norm, 0..) |score, r, n, i| {
        const b = interval(dim, s.x_norm, score, r, n).ok;
        if (prunes(b.upper, s.cutoff, p.format)) continue;
        if (count == p.max_suspects) return refuse(&s, .budget, vocab);
        out[count] = @intCast(i);
        count += 1;
    }
    s.suspects = out[0..count];
    s.evaluated_rows = count;
    s.pruned_rows = vocab - count;
    return s;
}

fn push(top: *TopK, k: usize, item: Entry) void {
    if (!std.math.isFinite(item.score)) {
        top.nonfinite |= if (std.math.isNan(item.score)) @as(u32, 1) else if (item.score > 0) @as(u32, 2) else 4;
        return;
    }
    if (top.count == k and !before(item, top.entries[k - 1])) return;
    var at = @min(top.count, k - 1);
    while (at > 0 and before(item, top.entries[at - 1])) : (at -= 1) top.entries[at] = top.entries[at - 1];
    top.entries[at] = item;
    top.count = @min(top.count + 1, k);
}

fn finish(top: *TopK) void {
    if (top.nonfinite == 0) return;
    top.count = 0;
    top.entries = @splat(.{});
}

fn checkMatrix(m: Matrix, x: []const f32) Error!void {
    const cells = std.math.mul(usize, m.vocab, m.dim) catch return error.BadShape;
    if (m.weights.len != cells or x.len != m.dim or m.vocab > invalid_token) return error.BadShape;
}

/// The full-vocabulary exact reference: every row's ranked logit, top-k by `before`.
pub fn exactTopK(m: Matrix, x: []const f32, k: usize, format: LogitFormat) Error!TopK {
    if (k == 0 or k > max_k) return error.BadK;
    try checkMatrix(m, x);
    var top = TopK{};
    for (0..m.vocab) |i| {
        const z = rankedLogit(x, m.weights[i * m.dim ..][0..m.dim], format);
        push(&top, k, .{ .token = @intCast(i), .score = z });
    }
    finish(&top);
    return top;
}

/// Screens, then evaluates only the suspects exactly; any refusal or out-of-interval logit runs the full scan.
pub fn certifiedTopK(p: Params, m: Matrix, in: Inputs, scratch: []u32) Error!Result {
    try checkMatrix(m, in.x);
    if (in.proxy_scores.len != m.vocab) return error.BadShape;
    var s = try screen(p, in, scratch);
    if (s.fallback == .none) {
        var top = TopK{};
        for (s.suspects) |row| {
            const w = m.weights[row * m.dim ..][0..m.dim];
            const z: f64 = cert.exactLogit(in.x, w);
            const b = interval(m.dim, s.x_norm, in.proxy_scores[row], in.residual[row], in.norm[row]).ok;
            if (!(b.lower <= z and z <= b.upper)) {
                _ = refuse(&s, .bound_violation, m.vocab);
                break;
            }
            push(&top, p.k, .{ .token = row, .score = rankedLogit(in.x, w, p.format) });
        } else {
            finish(&top);
            return .{ .top = top, .screen = s, .fallback_full_scan = false };
        }
    }
    return .{ .top = try exactTopK(m, in.x, p.k, p.format), .screen = s, .fallback_full_scan = true };
}

/// Positions whose token or logit bits differ, plus one each for a different count or non-finite mask.
pub fn mismatchCount(got: *const TopK, want: *const TopK) usize {
    var mismatches: usize = @intFromBool(got.nonfinite != want.nonfinite);
    for (got.entries, want.entries) |a, b| {
        const a_bits: u32 = @bitCast(a.score);
        const b_bits: u32 = @bitCast(b.score);
        mismatches += @intFromBool(a.token != b.token or a_bits != b_bits);
    }
    return mismatches + @intFromBool(got.count != want.count);
}

/// Runs the certified path and the full exact scan; identical means equal ids, logit bits, count and mask.
pub fn exactTopKVerify(p: Params, m: Matrix, in: Inputs, scratch: []u32) Error!Verdict {
    const got = try certifiedTopK(p, m, in, scratch);
    const want = try exactTopK(m, in.x, p.k, p.format);
    const mismatches = mismatchCount(&got.top, &want);
    return .{
        .identical = mismatches == 0,
        .mismatches = mismatches,
        .count = want.count,
        .fallback_full_scan = got.fallback_full_scan,
        .fallback = got.screen.fallback,
        .pruned_rows = got.screen.pruned_rows,
        .evaluated_rows = got.screen.evaluated_rows,
    };
}
