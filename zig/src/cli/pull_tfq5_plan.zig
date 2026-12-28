//! TFQ5 (`tfq-profiles-v1`) profile resolution, GiB budget planning, 128-aligned TP byte ranges, and XXH64 checks.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const manifest = @import("pull_tfq5_manifest.zig");

pub const schema_version = manifest.schema_version;
pub const block_align = manifest.block_align;
pub const align_16k = manifest.align_16k;
pub const TpDim = manifest.TpDim;
pub const FileEntry = manifest.FileEntry;
pub const RateEntry = manifest.RateEntry;
pub const TensorEntry = manifest.TensorEntry;
pub const PresetEntry = manifest.PresetEntry;
pub const Manifest = manifest.Manifest;
pub const ShardTensorInput = manifest.ShardTensorInput;
pub const writeTfp5Shard = manifest.writeTfp5Shard;
pub const max_run_bytes: u64 = 16 << 20;

/// One node's Tensor-Parallel rank and world (`--node R/N`).
pub const NodeSpec = struct {
    rank: u32 = 0,
    world: u32 = 1,

    pub fn parse(text: []const u8) !NodeSpec {
        const slash = std.mem.indexOfScalar(u8, text, '/') orelse return error.BadTfq5Node;
        const r = std.fmt.parseInt(u32, text[0..slash], 10) catch return error.BadTfq5Node;
        const w = std.fmt.parseInt(u32, text[slash + 1 ..], 10) catch return error.BadTfq5Node;
        if (w == 0 or r >= w) return error.BadTfq5Node;
        return .{ .rank = r, .world = w };
    }
};

pub const TpSlice = struct {
    tp_dim: TpDim,
    br0: u32,
    br1: u32,
    bc0: u32,
    bc1: u32,
    r_local: u32,
    c_local: u32,
    orig_r_local: u32,
    orig_c_local: u32,
    nbr_total: u32,
    nbc_total: u32,

    pub fn isFull(sl: TpSlice) bool {
        return sl.br0 == 0 and sl.br1 == sl.nbr_total and sl.bc0 == 0 and sl.bc1 == sl.nbc_total;
    }
};

/// Computes exact 128-aligned Col-TP or Row-TP super-block bounds for `(rank, world)`.
pub fn computeTpSlice(r: u32, c: u32, orig_r: u32, orig_c: u32, tp_dim: TpDim, node: NodeSpec) !TpSlice {
    if (r == 0 or c == 0 or (r % block_align) != 0 or (c % block_align) != 0) return error.InvalidTfq5Geometry;
    if (node.world > 1 and node.rank >= node.world) return error.BadTfq5Node;
    const nbr = r / block_align;
    const nbc = c / block_align;
    if (node.world <= 1 or tp_dim == .none) {
        return .{ .tp_dim = .none, .br0 = 0, .br1 = nbr, .bc0 = 0, .bc1 = nbc, .r_local = r, .c_local = c, .orig_r_local = orig_r, .orig_c_local = orig_c, .nbr_total = nbr, .nbc_total = nbc };
    }
    if (tp_dim == .col) {
        if (nbr < node.world) {
            return .{ .tp_dim = .none, .br0 = 0, .br1 = nbr, .bc0 = 0, .bc1 = nbc, .r_local = r, .c_local = c, .orig_r_local = orig_r, .orig_c_local = orig_c, .nbr_total = nbr, .nbc_total = nbc };
        }
        const br0: u32 = @intCast((@as(u64, nbr) * node.rank) / node.world);
        const br1: u32 = @intCast((@as(u64, nbr) * (@as(u64, node.rank) + 1)) / node.world);
        const r_loc = (br1 - br0) * block_align;
        const hi = @min(orig_r, br1 * block_align);
        const lo = br0 * block_align;
        return .{ .tp_dim = .col, .br0 = br0, .br1 = br1, .bc0 = 0, .bc1 = nbc, .r_local = r_loc, .c_local = c, .orig_r_local = if (hi > lo) hi - lo else 0, .orig_c_local = orig_c, .nbr_total = nbr, .nbc_total = nbc };
    }
    if (nbc < node.world) {
        return .{ .tp_dim = .none, .br0 = 0, .br1 = nbr, .bc0 = 0, .bc1 = nbc, .r_local = r, .c_local = c, .orig_r_local = orig_r, .orig_c_local = orig_c, .nbr_total = nbr, .nbc_total = nbc };
    }
    const bc0: u32 = @intCast((@as(u64, nbc) * node.rank) / node.world);
    const bc1: u32 = @intCast((@as(u64, nbc) * (@as(u64, node.rank) + 1)) / node.world);
    const c_loc = (bc1 - bc0) * block_align;
    const hi = @min(orig_c, bc1 * block_align);
    const lo = bc0 * block_align;
    return .{ .tp_dim = .row, .br0 = 0, .br1 = nbr, .bc0 = bc0, .bc1 = bc1, .r_local = r, .c_local = c_loc, .orig_r_local = orig_r, .orig_c_local = if (hi > lo) hi - lo else 0, .nbr_total = nbr, .nbc_total = nbc };
}

pub const ProfileSpec = union(enum) {
    budget_gib: f64,
    uniform_rate_x2: u8,
    preset: []const u8,
};

/// Parses `--tfq` / `--tfq5`: RAM budget (`512g`), grade (`45`/`tfq-40`), rate (`2.5b`), or tier (`ultra`..`micro`).
pub fn parseProfileSpec(raw: []const u8) !ProfileSpec {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0 or s.len > 64) return error.BadTfq5Profile;
    for (s) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_')) return error.BadTfq5Profile;
    }
    if (parseSuffixNum(s, &.{ "gib", "gb", "g" })) |v| {
        if (!std.math.isFinite(v) or v <= 0.0) return error.BadTfq5Profile;
        return .{ .budget_gib = v };
    }
    if (parseSuffixNum(s, &.{ "bpw", "b" })) |v| {
        const scaled = v * 2.0;
        const x2_f = @round(scaled);
        if (!std.math.isFinite(v) or !std.math.isFinite(scaled) or x2_f < 3.0 or x2_f > 10.0 or @abs(x2_f - scaled) > 1e-4) {
            return error.BadTfq5Profile;
        }
        return .{ .uniform_rate_x2 = @intFromFloat(x2_f) };
    }
    const stripped = stripTfqPrefix(s);
    if (std.mem.indexOf(u8, s, "..") != null or stripped.len == 0) return error.BadTfq5Profile;
    if (isAllDigits(stripped)) {
        return .{ .uniform_rate_x2 = parseCodecGrade(stripped) orelse return error.BadTfq5Profile };
    }
    return .{ .preset = stripped };
}

fn stripTfqPrefix(s: []const u8) []const u8 {
    if (s.len > 4 and std.ascii.eqlIgnoreCase(s[0..3], "tfq") and (s[3] == '-' or s[3] == '_')) {
        return s[4..];
    }
    return s;
}

fn isAllDigits(s: []const u8) bool {
    for (s) |ch| if (!std.ascii.isDigit(ch)) return false;
    return s.len > 0;
}

fn parseCodecGrade(s: []const u8) ?u8 {
    if (s.len != 2 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[1])) return null;
    const g = std.fmt.parseInt(u8, s, 10) catch return null;
    if (g < 15 or g > 50 or (g % 5) != 0) return null;
    return g / 5;
}

fn parseSuffixNum(s: []const u8, suffixes: []const []const u8) ?f64 {
    for (suffixes) |suf| {
        if (s.len <= suf.len) continue;
        const head = std.mem.trimEnd(u8, s[0 .. s.len - suf.len], " \t");
        if (head.len == 0) continue;
        if (!std.ascii.eqlIgnoreCase(s[s.len - suf.len ..], suf)) continue;
        return std.fmt.parseFloat(f64, head) catch null;
    }
    return null;
}

pub const Allocation = struct {
    rates: []u8,
    estimated_bytes: u64,
    avg_bpw: f64,
    budget_exceeded: bool = false,
};

/// Exact payload byte cost (weights + scales + su + sv + block_meta) of tensor slice at `rate`.
pub fn tensorSliceBytes(t: TensorEntry, re: RateEntry, node: NodeSpec) !u64 {
    const sl = try computeTpSlice(t.r, t.c, t.orig_r, t.orig_c, t.tp_dim, node);
    const nbr_loc: u64 = sl.br1 - sl.br0;
    const nbc_loc: u64 = sl.bc1 - sl.bc0;
    var w_bytes: u64 = 0;
    var bm_bytes: u64 = 0;
    if (re.per_rowblk_rate) {
        for (re.rowblk_rates[sl.br0..sl.br1]) |rb| {
            w_bytes = try addU64(w_bytes, try mulU64(nbc_loc * 256, @as(u64, rb) * 4));
        }
        bm_bytes = try addU64(manifest.align8(nbr_loc), try mulU64(nbr_loc + 1, 8));
    } else {
        w_bytes = try mulU64(try mulU64(nbr_loc, nbc_loc), 256 * @as(u64, re.rate_x2) * 4);
    }
    const sc_bytes = try mulU64(try mulU64(nbr_loc, nbc_loc), 2);
    const su_bytes: u64 = if (re.su_byte_off != null) @as(u64, sl.c_local) * 2 else 0;
    const sv_bytes: u64 = if (re.sv_byte_off != null) @as(u64, sl.r_local) * 2 else 0;
    return try addU64(try addU64(try addU64(try addU64(w_bytes, sc_bytes), su_bytes), sv_bytes), bm_bytes);
}

/// Resolves preset, uniform rate (`3.0b`), or GiB budget (`96g`) to per-tensor `rate_x2` assignments.
pub fn resolveAllocation(a: Allocator, m: Manifest, profile_str: []const u8, node: NodeSpec) !Allocation {
    const spec = try parseProfileSpec(profile_str);
    const chosen = try a.alloc(u8, m.tensors.len);
    const meta_bytes = try addU64(64, try mulU64(@as(u64, m.tensors.len), 128));
    var fixed: u64 = try addU64(manifest.align16k(meta_bytes), 2 * align_16k);
    if (m.tables) |tb| fixed = try addU64(fixed, tb.bytes);
    for (m.residuals) |rs| fixed = try addU64(fixed, rs.bytes);

    switch (spec) {
        .uniform_rate_x2 => |r2| {
            var total = fixed;
            for (m.tensors, 0..) |t, i| {
                const re = t.findRate(r2) orelse return error.RateNotAvailable;
                chosen[i] = re.rate_x2;
                total = try addU64(total, try tensorSliceBytes(t, re, node));
            }
            return .{ .rates = chosen, .estimated_bytes = total, .avg_bpw = avgBpw(m, chosen) };
        },
        .preset => |pname| {
            const pr = findPreset(m.profiles, pname) orelse return error.UnknownTfq5Profile;
            var total = fixed;
            for (m.tensors, 0..) |t, i| {
                const r2 = pickPresetRate(t, pr, m.num_layers);
                chosen[i] = r2;
                total = try addU64(total, try tensorSliceBytes(t, t.findRate(r2).?, node));
            }
            return .{ .rates = chosen, .estimated_bytes = total, .avg_bpw = avgBpw(m, chosen) };
        },
        .budget_gib => |gib| return solveBudget(a, m, gib, fixed, chosen, node),
    }
}

fn solveBudget(a: Allocator, m: Manifest, target_gib: f64, fixed: u64, chosen: []u8, node: NodeSpec) !Allocation {
    const scaled_budget = @round(target_gib * @as(f64, @floatFromInt(@as(u64, 1) << 30)));
    const max_u64_f: f64 = @floatFromInt(std.math.maxInt(u64));
    const budget_bytes: u64 = if (scaled_budget <= 0.0)
        0
    else if (!std.math.isFinite(scaled_budget) or scaled_budget >= max_u64_f)
        std.math.maxInt(u64)
    else
        @intFromFloat(scaled_budget);
    const idx = try a.alloc(usize, m.tensors.len);
    var cur = fixed;
    for (m.tensors, 0..) |t, i| {
        idx[i] = 0;
        chosen[i] = t.rates[0].rate_x2;
        cur = try addU64(cur, try tensorSliceBytes(t, t.rates[0], node));
    }
    const exceeded = cur > budget_bytes;
    while (!exceeded) {
        var best_i: ?usize = null;
        var best_eff: f64 = -1.0;
        var best_delta: u64 = 0;
        for (m.tensors, 0..) |t, i| {
            if (idx[i] + 1 >= t.rates.len) continue;
            const lo = t.rates[idx[i]];
            const hi = t.rates[idx[i] + 1];
            const b_lo = try tensorSliceBytes(t, lo, node);
            const b_hi = try tensorSliceBytes(t, hi, node);
            const delta: u64 = if (b_hi > b_lo) b_hi - b_lo else 1;
            if (delta > budget_bytes - cur) continue;
            const d_snr = if (hi.snr_db > lo.snr_db and lo.snr_db > 0.0) (hi.snr_db - lo.snr_db) else (6.0206 * @max(0.05, hi.bpw - lo.bpw));
            const params = @as(f64, @floatFromInt(@as(u64, t.orig_r) * t.orig_c));
            const eff = (d_snr * params * sensitivity(t, m.num_layers)) / @as(f64, @floatFromInt(delta));
            if (best_i == null or eff > best_eff or (eff == best_eff and delta < best_delta)) {
                best_i = i;
                best_eff = eff;
                best_delta = delta;
            }
        }
        const bi = best_i orelse break;
        idx[bi] += 1;
        chosen[bi] = m.tensors[bi].rates[idx[bi]].rate_x2;
        cur += best_delta;
    }
    return .{ .rates = chosen, .estimated_bytes = cur, .avg_bpw = avgBpw(m, chosen), .budget_exceeded = exceeded };
}

fn sensitivity(t: TensorEntry, num_layers: u32) f64 {
    const base: f64 = if (std.ascii.eqlIgnoreCase(t.role, "head"))
        1.65
    else if (std.ascii.eqlIgnoreCase(t.role, "embed"))
        1.60
    else if (std.ascii.eqlIgnoreCase(t.role, "attn"))
        1.45
    else if (std.ascii.eqlIgnoreCase(t.role, "down"))
        1.30
    else if (std.ascii.eqlIgnoreCase(t.role, "gate") or std.ascii.eqlIgnoreCase(t.role, "moe"))
        1.05
    else if (std.ascii.eqlIgnoreCase(t.role, "up"))
        1.00
    else
        1.10;
    if (t.layer_idx) |li| {
        if (num_layers > 0 and (li <= 1 or @as(u64, li) + 2 >= num_layers)) return base * 1.35;
    }
    return base;
}

fn pickPresetRate(t: TensorEntry, pr: PresetEntry, num_layers: u32) u8 {
    if (pr.prefer_mixed) if (t.findRate(0) != null) return 0;
    var want: u8 = pr.default_rate_x2;
    var explicit = false;
    for (pr.tensor_rates) |tr| if (std.mem.eql(u8, tr.name, t.name)) {
        want = tr.rate_x2;
        explicit = true;
        break;
    };
    if (!explicit) {
        for (pr.role_rates) |rr| if (std.ascii.eqlIgnoreCase(rr.role, t.role)) {
            want = rr.rate_x2;
            break;
        };
        if (pr.boundary_boost_x2 > 0 and num_layers > 2) {
            if (t.layer_idx) |li| if (li == 0 or @as(u64, li) + 1 == num_layers) {
                want = @min(@as(u8, 10), want +| pr.boundary_boost_x2);
            };
        }
    }
    if (want == 0) if (t.findRate(0) != null) return 0;
    var has_uni = false;
    for (t.rates) |re| if (re.rate_x2 > 0) {
        has_uni = true;
        break;
    };
    const want_f: f64 = @floatFromInt(want);
    var best: RateEntry = t.rates[0];
    var best_set = false;
    for (t.rates) |re| {
        if (has_uni and re.rate_x2 == 0) continue;
        if (!best_set) {
            best = re;
            best_set = true;
            continue;
        }
        const d_re = @abs(re.bpw * 2.0 - want_f);
        const d_be = @abs(best.bpw * 2.0 - want_f);
        if (d_re < d_be or (d_re == d_be and re.bpw * 2.0 >= want_f and best.bpw * 2.0 < want_f)) best = re;
    }
    return best.rate_x2;
}

fn findPreset(profiles: []const PresetEntry, name: []const u8) ?PresetEntry {
    const key = stripTfqPrefix(name);
    for (profiles) |p| if (std.ascii.eqlIgnoreCase(p.name, key)) return p;
    // Same-tier legacy aliases only; never silently downgrade to a lower quality tier.
    const alts: []const []const u8 = if (std.ascii.eqlIgnoreCase(key, "pro"))
        &.{"high"}
    else if (std.ascii.eqlIgnoreCase(key, "high"))
        &.{"pro"}
    else if (std.ascii.eqlIgnoreCase(key, "micro"))
        &.{"tiny"}
    else if (std.ascii.eqlIgnoreCase(key, "tiny"))
        &.{"micro"}
    else if (std.ascii.eqlIgnoreCase(key, "mid") or std.ascii.eqlIgnoreCase(key, "home"))
        &.{ "balanced", "home" }
    else if (std.ascii.eqlIgnoreCase(key, "balanced"))
        &.{ "home", "mid" }
    else
        &.{};
    for (alts) |alt| {
        for (profiles) |p| if (std.ascii.eqlIgnoreCase(p.name, alt)) return p;
    }
    return null;
}

fn avgBpw(m: Manifest, chosen: []const u8) f64 {
    var tot_p: f64 = 0.0;
    var weighted: f64 = 0.0;
    for (m.tensors, chosen) |t, r2| {
        const p: f64 = @floatFromInt(@as(u64, t.orig_r) * t.orig_c);
        tot_p += p;
        weighted += t.findRate(r2).?.bpw * p;
    }
    return if (tot_p > 0.0) weighted / tot_p else 0.0;
}

pub const ByteRange = struct { off: u64, len: u64 };

pub const TensorRangePlan = struct {
    slice: TpSlice,
    words: []ByteRange,
    scales: []ByteRange,
    su: ?ByteRange,
    sv: ?ByteRange,
    words_total: u64,
    scales_total: u64,
};

/// Computes exact coalesced HTTP `Range:` slices for one tensor at `(rate, node)`.
pub fn planTensorRanges(a: Allocator, t: TensorEntry, re: RateEntry, node: NodeSpec) !TensorRangePlan {
    const sl = try computeTpSlice(t.r, t.c, t.orig_r, t.orig_c, t.tp_dim, node);
    const nbc_loc: u64 = sl.bc1 - sl.bc0;
    var raw_w: std.ArrayList(ByteRange) = .empty;
    var raw_sc: std.ArrayList(ByteRange) = .empty;
    var w_tot: u64 = 0;
    var sc_tot: u64 = 0;
    for (sl.br0..sl.br1) |br| {
        const blk_b: u64 = 256 * @as(u64, if (re.per_rowblk_rate) re.rowblk_rates[br] else re.rate_x2) * 4;
        const w_rel: u64 = if (re.per_rowblk_rate)
            try addU64(try mulU64(re.rowblk_word_offs[br], 4), try mulU64(@as(u64, sl.bc0), blk_b))
        else
            try mulU64(try addU64(try mulU64(@as(u64, br), sl.nbc_total), sl.bc0), blk_b);
        const w_off = try addU64(re.words_byte_off, w_rel);
        const w_len = try mulU64(nbc_loc, blk_b);
        _ = try addU64(w_off, w_len);
        try raw_w.append(a, .{ .off = w_off, .len = w_len });
        w_tot = try addU64(w_tot, w_len);

        const sc_rel = try mulU64(try addU64(try mulU64(@as(u64, br), sl.nbc_total), sl.bc0), 2);
        const sc_off = try addU64(re.scales_byte_off, sc_rel);
        const sc_len = try mulU64(nbc_loc, 2);
        _ = try addU64(sc_off, sc_len);
        try raw_sc.append(a, .{ .off = sc_off, .len = sc_len });
        sc_tot = try addU64(sc_tot, sc_len);
    }
    const su_r: ?ByteRange = if (re.su_byte_off) |off| blk: {
        const su_off = try addU64(off, @as(u64, sl.bc0) * block_align * 2);
        const su_len: u64 = @as(u64, sl.c_local) * 2;
        _ = try addU64(su_off, su_len);
        break :blk .{ .off = su_off, .len = su_len };
    } else null;
    const sv_r: ?ByteRange = if (re.sv_byte_off) |off| blk: {
        const sv_off = try addU64(off, @as(u64, sl.br0) * block_align * 2);
        const sv_len: u64 = @as(u64, sl.r_local) * 2;
        _ = try addU64(sv_off, sv_len);
        break :blk .{ .off = sv_off, .len = sv_len };
    } else null;
    return .{
        .slice = sl,
        .words = try coalesceRanges(a, raw_w.items, max_run_bytes),
        .scales = try coalesceRanges(a, raw_sc.items, max_run_bytes),
        .su = su_r,
        .sv = sv_r,
        .words_total = w_tot,
        .scales_total = sc_tot,
    };
}

/// Coalesces zero-gap adjacent byte ranges while each run stays `<= max_len`.
pub fn coalesceRanges(a: Allocator, in: []const ByteRange, max_len: u64) ![]ByteRange {
    var out: std.ArrayList(ByteRange) = .empty;
    for (in) |r| {
        if (r.len == 0) continue;
        if (out.items.len > 0) {
            const last = &out.items[out.items.len - 1];
            const last_end = std.math.add(u64, last.off, last.len) catch null;
            const next_len = std.math.add(u64, last.len, r.len) catch null;
            if (last_end != null and last_end.? == r.off and next_len != null and next_len.? <= max_len) {
                last.len = next_len.?;
                continue;
            }
        }
        try out.append(a, r);
    }
    return out.items;
}

fn addU64(x: u64, y: u64) error{InvalidTfq5Manifest}!u64 {
    return std.math.add(u64, x, y) catch error.InvalidTfq5Manifest;
}

fn mulU64(x: u64, y: u64) error{InvalidTfq5Manifest}!u64 {
    return std.math.mul(u64, x, y) catch error.InvalidTfq5Manifest;
}

/// Exact XXH64 hash matching `tfq_profiles.py` (`seed = 0`).
pub fn xxh64(data: []const u8) u64 {
    return std.hash.XxHash64.hash(0, data);
}

/// Verifies `data` against the manifest's XXH64 hash; a part the manifest gives no hash for is refused, not trusted.
pub fn verifyHash(data: []const u8, expected: ?u64) !u64 {
    const got = xxh64(data);
    const exp = expected orelse return error.ChecksumMissing;
    if (got != exp) return error.ChecksumMismatch;
    return got;
}

/// `len` bytes at `off` of a verified whole part, refused when the manifest's ranges fall outside it.
pub fn cut(whole: []const u8, off: u64, len: u64) ![]const u8 {
    if (off > whole.len or len > whole.len - off) return error.InvalidTfq5Manifest;
    return whole[@intCast(off)..][0..@intCast(len)];
}

/// This node's block scales (2 bytes a block, rows of `nbc_total`) cut from the whole tensor's verified scales.
pub fn localScales(a: Allocator, whole: []const u8, sl: TpSlice) ![]u8 {
    if (whole.len != @as(u64, sl.nbr_total) * sl.nbc_total * 2) return error.InvalidTfq5Manifest;
    const row: usize = @as(usize, sl.bc1 - sl.bc0) * 2;
    const out = try a.alloc(u8, (sl.br1 - sl.br0) * row);
    for (sl.br0..sl.br1, 0..) |br, i| @memcpy(out[i * row ..][0..row], whole[(br * sl.nbc_total + sl.bc0) * 2 ..][0..row]);
    return out;
}

/// Strictly verifies pulled TFQ5 weight bytes against `weight_xxh64`, `block_xxh64`, or `rowblk_xxh64`.
pub fn verifyTensorWords(w_bytes: []const u8, re: RateEntry, sl: TpSlice) !u64 {
    var expected_len: u64 = 0;
    const nbc_loc: u64 = sl.bc1 - sl.bc0;
    for (sl.br0..sl.br1) |br| {
        const rb: u64 = if (re.per_rowblk_rate) re.rowblk_rates[br] else re.rate_x2;
        expected_len += nbc_loc * 256 * rb * 4;
    }
    if (w_bytes.len != expected_len) return error.ChecksumMismatch;
    const local_hash = xxh64(w_bytes);
    if (sl.isFull()) if (re.weight_xxh64) |exp| {
        if (local_hash != exp) return error.ChecksumMismatch;
        return local_hash;
    };
    if (re.block_xxh64.len == @as(usize, sl.nbr_total) * sl.nbc_total) {
        var pos: usize = 0;
        for (sl.br0..sl.br1) |br| {
            const blk_b: usize = 256 * @as(usize, if (re.per_rowblk_rate) re.rowblk_rates[br] else re.rate_x2) * 4;
            for (sl.bc0..sl.bc1) |bc| {
                const exp = re.block_xxh64[br * sl.nbc_total + bc];
                if (xxh64(w_bytes[pos .. pos + blk_b]) != exp) return error.ChecksumMismatch;
                pos += blk_b;
            }
        }
        return local_hash;
    }
    if (re.rowblk_xxh64.len == sl.nbr_total and sl.bc0 == 0 and sl.bc1 == sl.nbc_total) {
        var pos: usize = 0;
        for (sl.br0..sl.br1) |br| {
            const rb_b: usize = @as(usize, sl.nbc_total) * 256 * @as(usize, if (re.per_rowblk_rate) re.rowblk_rates[br] else re.rate_x2) * 4;
            if (xxh64(w_bytes[pos .. pos + rb_b]) != re.rowblk_xxh64[br]) return error.ChecksumMismatch;
            pos += rb_b;
        }
        return local_hash;
    }
    return error.ChecksumMissing; // no whole, block or row-block hash covers these bytes
}
