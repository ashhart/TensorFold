//! Opt-in Qwen4 Metal GPU-resident keyed-noise coupled sampling and verification ABI + exact CPU oracle.
const std = @import("std");

pub const switch_name = "TF_QWEN4_METAL_GPU_SAMPLE_VERIFY";
pub const source = @embedFile("../../../kernels/metal/qwen4/coupled_verify.metal");
pub const kernel_penalties = "q4_coupled_apply_penalties";
pub const kernel_sample = "q4_coupled_sample_rows";
pub const kernel_accept = "q4_coupled_accept_windows";

pub const tg_size: usize = 256;
pub const nsg: usize = tg_size / 32;
pub const max_window_tokens: usize = 16;
pub const nan_sentinel: u32 = 0xFFFF_FFFF;
/// Fixed bytes the opt-in path holds per verify row: its parameters, draft token, window and result.
pub const row_bytes: usize = @sizeOf(RowParams) + 4 + @sizeOf(VerifyWindow) + @sizeOf(VerifyResult);

/// Whether this process opted in; a malformed value is refused here as at Metal drawer startup.
pub fn requested() !bool {
    return @import("sys").environment.read(bool, switch_name, false);
}
pub const never: f32 = 24.0;
const below_one: f32 = @bitCast(@as(u32, 0x3F7F_FFFF));

pub const PenaltyEntry = extern struct {
    row: u32,
    tok: u32,
    count: u32,
    pad: u32 = 0,
    presence: f32 = 0.0,
    frequency: f32 = 0.0,
    repetition: f32 = 1.0,
    pad2: f32 = 0.0,
};

pub const RowParams = extern struct {
    seed_lo: u32 = 0,
    seed_hi: u32 = 0,
    stream_lo: u32 = 0,
    stream_hi: u32 = 0,
    abs_pos: u32 = 0,
    top_k: u32 = 0,
    is_greedy: u32 = 1,
    pad: u32 = 0,
    inv_t: f32 = 1.0,
    top_p: f32 = 1.0,
    min_log: f32 = -std.math.inf(f32),
    pad2: f32 = 0.0,

    pub fn fromRule(seed: u64, stream_id: u64, abs_pos: u32, temperature: f64, top_k: u32, top_p: f64, min_p: f64) RowParams {
        if (!(temperature > 0.0)) {
            return .{
                .seed_lo = @truncate(seed),
                .seed_hi = @truncate(seed >> 32),
                .stream_lo = @truncate(stream_id),
                .stream_hi = @truncate(stream_id >> 32),
                .abs_pos = abs_pos,
                .top_k = 0,
                .is_greedy = 1,
                .inv_t = 1.0,
                .top_p = 1.0,
                .min_log = -std.math.inf(f32),
            };
        }
        const inv_t: f32 = @floatCast(1.0 / @max(temperature, 1e-6));
        const min_log: f32 = if (min_p > 0.0) @floatCast(@log(min_p)) else -std.math.inf(f32);
        return .{
            .seed_lo = @truncate(seed),
            .seed_hi = @truncate(seed >> 32),
            .stream_lo = @truncate(stream_id),
            .stream_hi = @truncate(stream_id >> 32),
            .abs_pos = abs_pos,
            .top_k = top_k,
            .is_greedy = 0,
            .inv_t = inv_t,
            .top_p = @floatCast(top_p),
            .min_log = min_log,
        };
    }

    pub fn fromSampling(sampling: anytype, stream_id: u64, abs_pos: u32) RowParams {
        if (@typeInfo(@TypeOf(sampling)) == .optional) {
            if (sampling) |s| {
                return fromRule(s.seed, stream_id, abs_pos, s.temperature, s.top_k, s.top_p, s.min_p);
            }
            return .{ .stream_lo = @truncate(stream_id), .stream_hi = @truncate(stream_id >> 32), .abs_pos = abs_pos, .is_greedy = 1 };
        }
        return fromRule(sampling.seed, stream_id, abs_pos, sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p);
    }

    pub fn seedValue(r: RowParams) u64 {
        return @as(u64, r.seed_lo) | (@as(u64, r.seed_hi) << 32);
    }

    pub fn streamValue(r: RowParams) u64 {
        return @as(u64, r.stream_lo) | (@as(u64, r.stream_hi) << 32);
    }
};

pub const VerifyWindow = extern struct {
    row_offset: u32,
    draft_offset: u32,
    draft_count: u32,
    pad: u32 = 0,
};

pub const VerifyResult = extern struct {
    accepted_count: u32 = 0,
    committed_count: u32 = 0,
    bonus_token: u32 = nan_sentinel,
    status: u32 = 0,
    committed_tokens: [max_window_tokens]u32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(PenaltyEntry) == 32);
    std.debug.assert(@sizeOf(RowParams) == 48);
    std.debug.assert(@sizeOf(VerifyWindow) == 16);
    std.debug.assert(@sizeOf(VerifyResult) == 80);
    std.debug.assert(row_bytes == 148);
}

/// The `max_total_threads_per_threadgroup` the source declares on `kernel`; null when it declares none.
pub fn maxThreads(kernel: []const u8) ?usize {
    const name = std.mem.indexOf(u8, source, kernel) orelse return null;
    const attr = "max_total_threads_per_threadgroup(";
    const at = std.mem.lastIndexOf(u8, source[0..name], attr) orelse return null;
    const between = source[at..name];
    if (std.mem.indexOf(u8, between, "]]") == null or std.mem.indexOfScalar(u8, between, ';') != null) return null;
    const rest = source[at + attr.len ..];
    const digits = rest[0 .. std.mem.indexOfScalar(u8, rest, ')') orelse return null];
    return std.fmt.parseInt(usize, digits, 10) catch null;
}

/// One recorded dispatch: threads or threadgroups, its grid and its threadgroup size.
pub const Launch = struct { kernel: []const u8, groups: bool, grid: [3]usize, tg: [3]usize };

/// A dispatch the kernels are written for: `count` entries, rows or windows across x, and the declared bounds.
pub fn checkLaunch(l: Launch, count: usize) error{Qwen4CoupledLaunch}!void {
    const bad = error.Qwen4CoupledLaunch;
    const limit = maxThreads(l.kernel) orelse return bad;
    if (count == 0 or l.grid[0] != count or l.grid[1] != 1 or l.grid[2] != 1) return bad;
    if (l.tg[0] == 0 or l.tg[1] != 1 or l.tg[2] != 1 or l.tg[0] > limit) return bad;
    if (std.mem.eql(u8, l.kernel, kernel_penalties)) {
        if (l.groups) return bad;
    } else if (std.mem.eql(u8, l.kernel, kernel_sample)) {
        if (!l.groups or l.tg[0] != tg_size) return bad;
    } else if (std.mem.eql(u8, l.kernel, kernel_accept)) {
        if (!l.groups or l.tg[0] > 32) return bad;
    } else return bad;
}

pub fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

pub fn keyBase(seed: u64, stream_id: u64, abs_pos: u32) u64 {
    var h = mix64(seed +% 0x9E3779B97F4A7C15);
    if (stream_id != 0) {
        h = mix64(h ^ (stream_id *% 0x9E3779B97F4A7C15 +% 0x2545F4914F6CDD1D));
    }
    return mix64(h ^ (@as(u64, abs_pos) *% 0xD1B54A32D192ED03));
}

pub fn keyBits(seed: u64, stream_id: u64, abs_pos: u32, vocab_id: u32) u64 {
    return mix64(keyBase(seed, stream_id, abs_pos) ^ @as(u64, vocab_id));
}

pub fn uniform24(seed: u64, stream_id: u64, abs_pos: u32, vocab_id: u32) f32 {
    @setFloatMode(.strict);
    const x = keyBits(seed, stream_id, abs_pos, vocab_id);
    const top: u32 = @intCast(x >> 40);
    const u: f32 = (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
    return @min(u, below_one);
}

pub fn bf16ToF32(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

pub fn f32ToBf16(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7fc0;
    const b: u32 = @bitCast(x);
    return @intCast((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

pub fn applyPenaltyWord(word: u16, p: PenaltyEntry) u16 {
    @setFloatMode(.strict);
    var x = bf16ToF32(word);
    if (!std.math.isFinite(x)) return word;
    if (p.repetition != 1.0) {
        x = if (x > 0.0) x / p.repetition else x * p.repetition;
    }
    x = x - (p.presence + p.frequency * @as(f32, @floatFromInt(p.count)));
    return f32ToBf16(x);
}

pub fn applyPenaltiesBf16(logits: []u16, vocab: usize, entries: []const PenaltyEntry) void {
    for (entries) |p| {
        const idx = @as(usize, p.row) * vocab + @as(usize, p.tok);
        logits[idx] = applyPenaltyWord(logits[idx], p);
    }
}

pub const StagedPenalties = struct {
    items: std.ArrayList(PenaltyEntry) = .empty,
    counts: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty,

    pub fn deinit(self: *StagedPenalties, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa);
        self.counts.deinit(gpa);
    }

    pub fn clear(self: *StagedPenalties) void {
        self.items.clearRetainingCapacity();
    }

    pub fn len(self: *const StagedPenalties) usize {
        return self.items.items.len;
    }

    pub fn slice(self: *const StagedPenalties) []const PenaltyEntry {
        return self.items.items;
    }

    fn isActive(p: anytype) bool {
        return p.presence != 0.0 or p.frequency != 0.0 or p.repetition != 1.0;
    }

    fn bump(gpa: std.mem.Allocator, counts: *std.AutoArrayHashMapUnmanaged(u32, u32), tok: u32, delta: i2) !void {
        const gop = try counts.getOrPut(gpa, tok);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* = if (delta > 0) gop.value_ptr.* + 1 else gop.value_ptr.* - 1;
    }

    fn loadWindow(self: *StagedPenalties, gpa: std.mem.Allocator, stream: anytype, cache_len: usize, next: u32) !void {
        self.counts.clearRetainingCapacity();
        const context = stream.context.items;
        if (cache_len < stream.prompt_len or cache_len > context.len) return error.PenaltyPositionOutOfStep;
        for (context[stream.prompt_len..cache_len]) |tok| try bump(gpa, &self.counts, tok, 1);
        try bump(gpa, &self.counts, next, 1);
    }

    fn emitRow(self: *StagedPenalties, gpa: std.mem.Allocator, row_idx: u32, p: anytype, path: []const u32) !void {
        for (path) |tok| try bump(gpa, &self.counts, tok, 1);
        defer for (path) |tok| bump(gpa, &self.counts, tok, -1) catch unreachable;
        try self.items.ensureUnusedCapacity(gpa, self.counts.count());
        for (self.counts.keys(), self.counts.values()) |tok, cnt| if (cnt > 0) {
            self.items.appendAssumeCapacity(.{
                .row = row_idx,
                .tok = tok,
                .count = cnt,
                .presence = p.presence,
                .frequency = p.frequency,
                .repetition = p.repetition,
            });
        };
    }

    pub fn stageOne(self: *StagedPenalties, gpa: std.mem.Allocator, stream: anytype, cache_len: usize, fed: u32, row_idx: u32) !void {
        if (!isActive(stream.penalties)) return;
        try self.loadWindow(gpa, stream, cache_len, fed);
        try self.emitRow(gpa, row_idx, stream.penalties, &.{});
    }

    pub fn stageWindow(self: *StagedPenalties, gpa: std.mem.Allocator, w: anytype, drafts: []const u32, first_row: usize) !void {
        if (!isActive(w.stream.penalties)) return;
        const rows = w.rows();
        if (rows > 256 or drafts.len + 1 != rows or w.positions.len != rows) return error.PenaltyWindowOutOfStep;
        if (w.positions[0] == 0) return error.PenaltyPositionOutOfStep;
        try self.loadWindow(gpa, w.stream, @intCast(w.positions[0] - 1), w.pending);
        var path_buf: [256]u32 = undefined;
        for (0..rows) |r| {
            var n: usize = 0;
            var cur = r;
            while (cur > 0) {
                path_buf[n] = drafts[cur - 1];
                n += 1;
                cur = if (w.parents) |ps| @intCast(ps[cur]) else cur - 1;
            }
            std.mem.reverse(u32, path_buf[0..n]);
            try self.emitRow(gpa, @intCast(first_row + r), w.stream.penalties, path_buf[0..n]);
        }
    }
};

pub const Mark = struct { key: u32, id: u32 };
pub const mark_end: Mark = .{ .key = 0, .id = 0xFFFF_FFFF };
pub const mark_start: Mark = .{ .key = 0xFFFF_FFFF, .id = 0xFFFF_FFFF };

pub fn orderKey(v: f32) u32 {
    const b: u32 = @bitCast(v);
    return if (b & 0x8000_0000 != 0) ~b else b | 0x8000_0000;
}

fn atOrBefore(k: u32, id: u32, m: Mark) bool {
    return k > m.key or (k == m.key and id <= m.id);
}

fn afterMark(k: u32, id: u32, m: Mark) bool {
    return k < m.key or (k == m.key and id > m.id);
}

fn beats(s: f32, k: u32, i: u32, bs: f32, bk: u32, bi: u32) bool {
    return s > bs or (s == bs and (k > bk or (k == bk and i < bi)));
}

pub fn fixedGroupSum(lanes: *const [tg_size]f32) f32 {
    @setFloatMode(.strict);
    var z: f32 = 0.0;
    for (0..nsg) |sg| {
        var simd: [32]f32 = lanes[sg * 32 ..][0..32].*;
        var off: usize = 16;
        while (off > 0) : (off /= 2) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = simd[l] + simd[l ^ off];
            simd = next;
        }
        z += simd[0];
    }
    return z;
}

const Cand = struct { key: u32, v: f32, id: u32 };

fn candBetter(_: void, a: Cand, b: Cand) bool {
    return a.key > b.key or (a.key == b.key and a.id < b.id);
}

fn massOracle(logits: []const u16, inv_t: f32, m: f32, norm: f32, lo: f32, b: Mark, top: Mark, cut: Mark, strict: bool) f32 {
    @setFloatMode(.strict);
    var lanes: [tg_size]f32 = @splat(0.0);
    for (logits, 0..) |word, idx| {
        const v = bf16ToF32(word) * inv_t;
        if (!(v >= lo)) continue;
        const k = orderKey(v);
        const id: u32 = @intCast(idx);
        const inside = if (strict) (k > cut.key or (k == cut.key and id < cut.id)) else atOrBefore(k, id, cut);
        if (afterMark(k, id, b) and atOrBefore(k, id, top) and inside) {
            lanes[idx % tg_size] += @exp(v - m) / norm;
        }
    }
    return fixedGroupSum(&lanes);
}

fn extendOracle(logits: []const u16, inv_t: f32, m: f32, norm: f32, lo: f32, top_p: f32, cum: f32, b: Mark, top: Mark) Mark {
    @setFloatMode(.strict);
    if (!(cum + massOracle(logits, inv_t, m, norm, lo, b, top, mark_end, false) >= top_p)) return mark_end;
    var key: u32 = 0;
    var bit: u6 = 32;
    while (bit > 0) {
        bit -= 1;
        const cand = key | (@as(u32, 1) << @intCast(bit));
        if (cum + massOracle(logits, inv_t, m, norm, lo, b, top, .{ .key = cand, .id = 0xFFFF_FFFF }, false) >= top_p) key = cand;
    }
    var id: u32 = 0;
    if (logits.len > 1) {
        var id_bit: u6 = @intCast(32 - @clz(@as(u32, @intCast(logits.len - 1))));
        while (id_bit > 0) {
            id_bit -= 1;
            const cand = id | (@as(u32, 1) << @intCast(id_bit));
            if (cand >= logits.len) continue;
            if (cum + massOracle(logits, inv_t, m, norm, lo, b, top, .{ .key = key, .id = cand }, true) < top_p) id = cand;
        }
    }
    return .{ .key = key, .id = id };
}

pub fn sampleRowOracle(gpa: std.mem.Allocator, logits: []const u16, cfg: RowParams) !u32 {
    @setFloatMode(.strict);
    if (logits.len == 0) return error.Qwen4DrawShape;
    var best_val: f32 = -std.math.inf(f32);
    var best_id: u32 = 0xFFFF_FFFF;
    for (logits, 0..) |word, idx| {
        const raw_v = bf16ToF32(word);
        if (std.math.isNan(raw_v)) return nan_sentinel;
        const id: u32 = @intCast(idx);
        if (cfg.is_greedy != 0) {
            if (raw_v > best_val or (raw_v == best_val and id < best_id)) {
                best_val = raw_v;
                best_id = id;
            }
        } else {
            const sv = raw_v * cfg.inv_t;
            if (std.math.isNan(sv)) return nan_sentinel;
            if (sv > best_val or (sv == best_val and id < best_id)) {
                best_val = sv;
                best_id = id;
            }
        }
    }
    if (cfg.is_greedy != 0 or !std.math.isFinite(best_val)) {
        return if (best_id < logits.len) best_id else 0;
    }
    const marks = try cutsOracle(gpa, logits, cfg, best_val);
    const seed = cfg.seedValue();
    const stream_id = cfg.streamValue();
    var bs: f32 = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xFFFF_FFFF;
    for (logits, 0..) |word, idx| {
        const v = bf16ToF32(word) * cfg.inv_t;
        if (!(v >= marks.lo)) continue;
        const k = orderKey(v);
        const id: u32 = @intCast(idx);
        if (!atOrBefore(k, id, marks.top) or !atOrBefore(k, id, marks.cut)) continue;
        const u = uniform24(seed, stream_id, cfg.abs_pos, id);
        const score = v - @log(-@log(u));
        if (beats(score, k, id, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = id;
        }
    }
    return @min(bi, @as(u32, @intCast(logits.len - 1)));
}

/// A sampled row's masks: the min-p floor `lo`, the top-k mark (by sorted rank) and the top-p cut.
pub const Cuts = struct { lo: f32, top: Mark, cut: Mark };

/// The masks of a non-greedy row whose largest scaled logit `m` is finite.
pub fn cutsOracle(gpa: std.mem.Allocator, logits: []const u16, cfg: RowParams, m: f32) !Cuts {
    @setFloatMode(.strict);
    const lo = @max(m + cfg.min_log, m - never);
    const need_sort = (cfg.top_k != 0 and cfg.top_k < logits.len) or (cfg.top_p > 0.0 and cfg.top_p < 1.0);
    var sorted: []Cand = &.{};
    defer if (sorted.len > 0) gpa.free(sorted);
    if (need_sort) {
        sorted = try gpa.alloc(Cand, logits.len);
        for (sorted, logits, 0..) |*c, word, idx| {
            const sv = bf16ToF32(word) * cfg.inv_t;
            c.* = .{ .key = orderKey(sv), .v = sv, .id = @intCast(idx) };
        }
        std.mem.sort(Cand, sorted, {}, candBetter);
    }
    const top: Mark = if (cfg.top_k != 0 and cfg.top_k < logits.len)
        .{ .key = sorted[cfg.top_k - 1].key, .id = sorted[cfg.top_k - 1].id }
    else
        mark_end;
    var cut: Mark = mark_end;
    if (cfg.top_p > 0.0 and cfg.top_p < 1.0) {
        const norm = massOracle(logits, cfg.inv_t, m, 1.0, -std.math.inf(f32), mark_start, top, mark_end, false);
        const want = if (cfg.top_k != 0 and cfg.top_k < tg_size) @min(@as(usize, cfg.top_k), logits.len) else @min(tg_size, logits.len);
        var cum: f32 = 0.0;
        var keep: usize = 0;
        for (sorted[0..want], 0..) |c, j| {
            cum += @exp(c.v - m) / norm;
            if (cum >= cfg.top_p) {
                keep = j + 1;
                break;
            }
        }
        const last: Mark = if (keep > 0)
            .{ .key = sorted[keep - 1].key, .id = sorted[keep - 1].id }
        else
            .{ .key = sorted[want - 1].key, .id = sorted[want - 1].id };
        if (keep > 0 or (cfg.top_k != 0 and cfg.top_k <= want)) {
            cut = last;
        } else {
            cut = extendOracle(logits, cfg.inv_t, m, norm, lo, cfg.top_p, cum, last, top);
        }
    }
    return .{ .lo = lo, .top = top, .cut = cut };
}

pub fn acceptWindowOracle(sampled: []const u32, drafts: []const u32, vocab: u32) VerifyResult {
    var res: VerifyResult = .{};
    if (drafts.len >= max_window_tokens or sampled.len < drafts.len + 1) {
        res.status = 2;
        return res;
    }
    for (sampled[0 .. drafts.len + 1]) |tok| {
        if (tok >= vocab) {
            res.status = 1;
            return res;
        }
    }
    var accepted: u32 = 0;
    for (drafts, 0..) |d_tok, k| {
        const s_tok = sampled[k];
        res.committed_tokens[k] = s_tok;
        if (s_tok == d_tok) {
            accepted = @intCast(k + 1);
        } else {
            break;
        }
    }
    if (accepted == drafts.len) {
        res.committed_tokens[accepted] = sampled[accepted];
    }
    res.accepted_count = accepted;
    res.committed_count = accepted + 1;
    res.bonus_token = res.committed_tokens[accepted];
    res.status = 0;
    return res;
}
