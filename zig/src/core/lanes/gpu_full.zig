//! Host reference of tf_sample_full, the Metal engine's draw for rows tf_gpu_sample would cut to 1,024 candidates.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sampling = @import("sampling.zig").Sampling;
const rule = @import("gpu_rule.zig");
const select = @import("gpu_select.zig");
const bounded = @import("gpu_bounded.zig");
const grammar = @import("grammar.zig");

/// Tokens this far (in logits / T) below the row's max never win the race: its noise spans under 19.5.
pub const never: f32 = 24.0;

const below_one: f32 = @bitCast(@as(u32, 0x3F7F_FFFF));

/// A place in the (value desc, id asc) order.
pub const Mark = struct { key: u32, id: u32 };

/// Past every token.
pub const end = Mark{ .key = 0, .id = 0xFFFF_FFFF };

/// Before every token.
const start = Mark{ .key = 0xFFFF_FFFF, .id = 0xFFFF_FFFF };

/// A row's kept tokens: those at or above `lo`, at or before `top` (top_k) and at or before `cut` (top_p).
pub const Plan = struct { inv_t: f32, m: f32, lo: f32, top: Mark = end, cut: Mark = end };

/// Whether the Metal engine draws with tf_sample_full: top_k off, or above the candidates tf_gpu_sample keeps.
pub fn fullVocabulary(s: Sampling) bool {
    return s.top_k == 0 or s.top_k > rule.candidates;
}

/// One row's draw as the Metal engine draws it: argmax, tf_gpu_sample for top_k 1 to 1,024, else tf_sample_full.
pub fn draw(gpa: Allocator, logits: []const f32, s: ?Sampling, position: u32, ids: ?[]const u32) !u32 {
    if (s) |st| {
        if (fullVocabulary(st)) return sample(gpa, logits, st, position, ids);
        if (bounded.sampleRule(logits, st, position, ids)) |tok| return tok;
    }
    return rule.sample(gpa, logits, s, position, ids);
}

/// tf_sample_full's draw of one row: bounded single-pass fast path, else the full plan and race at `position`.
pub fn sample(gpa: Allocator, logits: []const f32, s: Sampling, position: u32, ids: ?[]const u32) !u32 {
    if (bounded.sample(logits, s, position, ids, null)) |tok| return tok;
    return race(logits, try plan(gpa, logits, s), s.seed, position, ids);
}

/// Keep tf_uniform below 1: its top value rounds to 1.0, a +inf score that would win from anywhere in the vocabulary.
pub fn raceUniform(seed: u64, position: u32, id: u32) f32 {
    return @min(rule.uniform24(seed, position, id), below_one);
}

fn atOrBefore(k: u32, i: u32, m: Mark) bool {
    return k > m.key or (k == m.key and i <= m.id);
}

fn after(k: u32, i: u32, m: Mark) bool {
    return k < m.key or (k == m.key and i > m.id);
}

fn beats(s: f32, k: u32, i: u32, bs: f32, bk: u32, bi: u32) bool {
    return s > bs or (s == bs and (k > bk or (k == bk and i < bi)));
}

fn markOf(c: rule.Cand) Mark {
    return .{ .key = rule.key(c.v), .id = c.i };
}

/// The kept set for `logits` under `s`, found as tf_sample_full finds it.
pub fn plan(gpa: Allocator, logits: []const f32, s: Sampling) !Plan {
    const r = rule.rule(s);
    const inv_t = r.inv_t;
    var m = -std.math.inf(f32);
    for (logits) |l| m = @max(m, l * inv_t);
    const min_log = r.min_log;
    var p = Plan{ .inv_t = inv_t, .m = m, .lo = @max(m + min_log, m - never) };
    const top_p = r.top_p;
    var kept: [rule.candidates]rule.Cand = undefined;
    const head = if (top_p > 0.0 and top_p < 1.0) select.top(logits, inv_t, @min(logits.len, rule.candidates), &kept) else kept[0..0];
    if (s.top_k != 0 and s.top_k < logits.len) {
        if (s.top_k <= head.len) p.top = markOf(head[s.top_k - 1]) else {
            const order = try gpa.alloc(rule.Cand, logits.len);
            defer gpa.free(order);
            for (order, logits, 0..) |*c, l, i| c.* = .{ .v = l * inv_t, .i = @intCast(i) };
            p.top = markOf(select.nth(order, s.top_k - 1));
        }
    }
    if (top_p > 0.0 and top_p < 1.0) p.cut = nucleus(logits, p, head, top_p);
    return p;
}

/// The nucleus's last token: tf_gpu_sample's sequential sum over `head`, the order's first 1,024, extended past them.
pub fn nucleus(logits: []const f32, p: Plan, head: []const rule.Cand, top_p: f32) Mark {
    const norm = mass(logits, p, 1.0, -std.math.inf(f32), start, p.top, end, false);
    const n = @min(head.len, rule.candidates);
    var cum: f32 = 0.0;
    for (head[0..n]) |c| {
        cum += @exp(c.v - p.m) / norm;
        if (cum >= top_p) return markOf(c);
    }
    return extend(logits, p, norm, top_p, cum, markOf(head[n - 1]));
}

/// The first place past `b` whose prefix reaches top_p, found by bits of key then id; `end` when none can win.
fn extend(logits: []const f32, p: Plan, norm: f32, top_p: f32, cum: f32, b: Mark) Mark {
    if (!(cum + mass(logits, p, norm, p.lo, b, p.top, end, false) >= top_p)) return end;
    var key: u32 = 0;
    var bit: u6 = 32;
    while (bit > 0) {
        bit -= 1;
        const cand = key | @as(u32, 1) << @intCast(bit);
        if (cum + mass(logits, p, norm, p.lo, b, p.top, .{ .key = cand, .id = 0xFFFF_FFFF }, false) >= top_p) key = cand;
    }
    var id: u32 = 0;
    bit = @intCast(32 - @clz(@as(u32, @intCast(logits.len - 1))));
    while (bit > 0) {
        bit -= 1;
        const cand = id | @as(u32, 1) << @intCast(bit);
        if (cand >= logits.len) continue;
        if (cum + mass(logits, p, norm, p.lo, b, p.top, .{ .key = key, .id = cand }, true) < top_p) id = cand;
    }
    return .{ .key = key, .id = id };
}

/// The kernel's mass(): exp(v - m) / norm over tokens >= `lo`, after `b`, inside `top` and `cut`, in its order.
fn mass(logits: []const f32, p: Plan, norm: f32, lo: f32, b: Mark, top: Mark, cut: Mark, strict: bool) f32 {
    var lanes: [1024]f32 = @splat(0.0);
    for (logits, 0..) |l, i| {
        const v = l * p.inv_t;
        if (!(v >= lo)) continue;
        const k = rule.key(v);
        const id: u32 = @intCast(i);
        const inside = if (strict) k > cut.key or (k == cut.key and id < cut.id) else atOrBefore(k, id, cut);
        if (after(k, id, b) and atOrBefore(k, id, top) and inside) lanes[i % 1024] += @exp(v - p.m) / norm;
    }
    return rule.lanesSum(&lanes);
}

/// The race over a plan's kept tokens (value - log(-log(u))), ties to the earlier token in the order.
pub fn race(logits: []const f32, p: Plan, seed: u64, position: u32, ids: ?[]const u32) u32 {
    var bs = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xFFFF_FFFF;
    for (logits, 0..) |l, i| {
        const v = l * p.inv_t;
        if (!(v >= p.lo)) continue;
        const k = rule.key(v);
        const id: u32 = @intCast(i);
        if (!atOrBefore(k, id, p.top) or !atOrBefore(k, id, p.cut)) continue;
        const score = v - @log(-@log(raceUniform(seed, position, if (ids) |map| map[i] else id)));
        if (beats(score, k, id, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = id;
        }
    }
    const pick = @min(bi, logits.len - 1);
    return if (ids) |map| map[pick] else @intCast(pick);
}

/// Sampling when `s` is set with positive temperature; null selects greedy decoding.
pub fn activeSampling(s: ?Sampling) ?Sampling {
    const t = s orelse return null;
    return if (t.temperature > 0) t else null;
}

/// GPU-style greedy argmax over f32 logits: ignores NaNs, starts at -inf, keeps the lower id on ties.
pub fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn firstLargest(comptime T: type, logits: []const T, mask: []const u32) u32 {
    var best: ?usize = null;
    var best_v: f32 = 0;
    for (logits, 0..) |w, id| {
        if (mask.len > 0 and !grammar.allows(mask, id)) continue;
        const v: f32 = if (T == u16) bf16ToF32(w) else w;
        if (best == null or v > best_v) {
            best = id;
            best_v = v;
        }
    }
    return @intCast(best orelse 0);
}

fn copyMasked(comptime T: type, logits: []const T, values: []f32, mask: []const u32) void {
    for (logits, values, 0..) |w, *v, id| {
        const raw: f32 = if (T == u16) bf16ToF32(w) else w;
        v.* = if (mask.len > 0 and !grammar.allows(mask, id)) -std.math.inf(f32) else raw;
    }
}

/// Host draw matching `gpu_rule`/`gpu_full.draw`, or first-largest masked argmax when greedy.
pub fn drawHost(comptime T: type, gpa: Allocator, logits: []const T, values: []f32, s: ?Sampling, position: u64, mask: []const u32) !u32 {
    const t = activeSampling(s) orelse return firstLargest(T, logits, mask);
    if (T == f32 and mask.len == 0) return draw(gpa, logits, t, @intCast(position), null);
    copyMasked(T, logits, values, mask);
    return draw(gpa, values, t, @intCast(position), null);
}

/// Host draw matching `gpu_full.sample`, or first-largest masked argmax when greedy.
pub fn sampleHost(comptime T: type, gpa: Allocator, logits: []const T, values: []f32, s: ?Sampling, position: u64, mask: []const u32) !u32 {
    const t = activeSampling(s) orelse return firstLargest(T, logits, mask);
    if (T == f32 and mask.len == 0) return sample(gpa, logits, t, @intCast(position), null);
    copyMasked(T, logits, values, mask);
    return sample(gpa, values, t, @intCast(position), null);
}

/// Host draw matching `gpu_full.sample`, or `gpu_argmax` / `greedy` when greedy.
pub fn sampleGreedyHost(comptime T: type, gpa: Allocator, logits: []const T, values: []f32, s: ?Sampling, gpu_argmax: ?u32, position: u64, mask: []const u32) !u32 {
    const t = activeSampling(s);
    if (t == null and mask.len == 0) {
        if (gpu_argmax) |tok| return tok;
        if (T == f32) return greedy(logits);
    }
    if (T == f32 and mask.len == 0) {
        const st = t.?;
        if (bounded.sample(logits, st, @intCast(position), null, gpu_argmax)) |tok| return tok;
        return race(logits, try plan(gpa, logits, st), st.seed, @intCast(position), null);
    }
    copyMasked(T, logits, values, mask);
    if (t) |st| return sample(gpa, values, st, @intCast(position), null);
    return greedy(values);
}

/// Fixed ring mapping monotonic draw handles (`>= 1`) to drawn token IDs.
pub const AnswerRing = struct {
    pub const Entry = struct { handle: u64 = 0, token: u32 = 0 };
    entries: [4096]Entry = @splat(.{}),
    next: u64 = 0,

    pub fn push(r: *AnswerRing, token: u32) error{Overflow}!u64 {
        r.next = try std.math.add(u64, r.next, 1);
        r.entries[r.next % r.entries.len] = .{ .handle = r.next, .token = token };
        return r.next;
    }

    pub fn read(r: *const AnswerRing, handle: u64) ?u32 {
        const value = r.entries[handle % r.entries.len];
        if (handle == 0 or value.handle != handle) return null;
        return value.token;
    }
};
