//! Myelin schedule genome: canonical DNA, validation, candidate generation, and disk serialization.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Phase = enum(u8) { decode = 0, prefill = 1 };

/// A projection shape and serving context that Myelin optimizes independently.
pub const ShapeKey = struct {
    n: u32,
    k: u32,
    bits: u8 = 4,
    group: u16 = 64,
    sk: u8 = 1,
    skip: u32 = 0,
    cut: [2]u32 = .{ 0, 0 },
    output_f32: bool = false,
    phase: Phase = .decode,
    external_sums: bool = true,

    pub fn tileCount(s: ShapeKey) usize {
        if (s.skip == 0) return (@as(usize, s.n) + 31) / 32;
        const half = @as(usize, s.n) / 64;
        return 2 * (half -| @as(usize, s.skip));
    }

    pub fn groupCount(s: ShapeKey) usize {
        return if (s.cut[1] > 0) @as(usize, s.cut[1]) else @as(usize, s.k) / @as(usize, s.group);
    }

    /// Bytes read for weights and scale/bias metadata per call (for roofline math).
    pub fn weightBytes(s: ShapeKey) u64 {
        const tiles = s.tileCount();
        const cols = @min(@as(u64, s.n), @as(u64, tiles) * 32);
        const groups = @as(u64, s.groupCount());
        const elems = cols * groups * @as(u64, s.group);
        return (elems * @as(u64, s.bits)) / 8 + cols * groups * 4;
    }

    pub fn formatLabel(s: ShapeKey, buf: []u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s} {d}x{d} q{d}g{d} sk{d}{s}", .{
            if (s.phase == .prefill) "prefill" else "decode",
            s.n,
            s.k,
            s.bits,
            s.group,
            s.sk,
            if (s.external_sums) "" else " noxs",
        }) catch "shape";
    }
};

/// Evolvable Metal schedule parameters for tf_lane_reg; defaults equal the static baseline byte for byte.
pub const Genome = struct {
    rm: u8 = 1,
    sg_m: u8 = 1,
    tn: u8 = 1,
    pf: u8 = 1,
    unroll: u8 = 0,
    swizzle: u8 = 1,
    inline_sums: bool = false,
    max_tg: bool = false,
    long_dispatch: bool = false,
    compact_m1: bool = false,
    sk_override: u8 = 0,

    pub fn baseline(long_prompt: bool) Genome {
        return .{ .long_dispatch = long_prompt };
    }

    pub fn eql(a: Genome, b: Genome) bool {
        return std.meta.eql(a, b);
    }

    /// Packs all 11 genes losslessly into a non-zero u32 fingerprint for O(1) visited-set dedup.
    pub fn pack(g: Genome) u32 {
        const rm_b: u32 = if (g.rm == 4) 2 else if (g.rm == 2) 1 else 0;
        const sg_b: u32 = if (g.sg_m == 4) 2 else if (g.sg_m == 2) 1 else 0;
        const tn_b: u32 = if (g.tn == 4) 2 else if (g.tn == 2) 1 else 0;
        const pf_b: u32 = @min(g.pf, 2);
        const ur_b: u32 = if (g.unroll == 4) 2 else if (g.unroll == 2) 1 else 0;
        const sw_b: u32 = if (g.swizzle == 8) 3 else if (g.swizzle == 4) 2 else if (g.swizzle == 2) 1 else 0;
        const sk_b: u32 = switch (g.sk_override) {
            1 => 1,
            2 => 2,
            4 => 3,
            8 => 4,
            else => 0,
        };
        return 0x8000_0000 | rm_b | (sg_b << 2) | (tn_b << 4) | (pf_b << 6) | (ur_b << 8) | (sw_b << 10) |
            (@as(u32, @intFromBool(g.inline_sums)) << 12) |
            (@as(u32, @intFromBool(g.max_tg)) << 13) |
            (@as(u32, @intFromBool(g.long_dispatch)) << 14) |
            (@as(u32, @intFromBool(g.compact_m1)) << 15) |
            (sk_b << 16);
    }

    pub fn effectiveSk(g: Genome, key: ShapeKey) u8 {
        return if (g.sk_override > 0) g.sk_override else key.sk;
    }

    /// The serial rm for an install's `row_mult` (= rm * sg_m, rowBlocks); null unless rm is 1, 2 or 4.
    pub fn rmFor(row_mult: u8, sg_m: u8) ?u8 {
        if (sg_m == 0 or row_mult % sg_m != 0) return null;
        const rm = row_mult / sg_m;
        return if (rm == 1 or rm == 2 or rm == 4) rm else null;
    }

    /// Total 16-row blocks processed per threadgroup (serial rm * cooperative sg_m).
    pub fn rowBlocks(g: Genome) u8 {
        return g.rm * g.sg_m;
    }

    /// Strict bit-identity holds whenever split-K is unchanged from the baseline kernel.
    pub fn bitExact(g: Genome, key: ShapeKey) bool {
        return g.sk_override == 0 or g.sk_override == key.sk;
    }

    pub fn isValid(g: Genome, key: ShapeKey, allow_sk: bool) bool {
        if (key.bits != 4 and key.bits != 8) return false;
        if (key.group != 64 or key.n == 0 or key.n % 32 != 0) return false;
        if (g.rm != 1 and g.rm != 2 and g.rm != 4) return false;
        if (g.sg_m != 1 and g.sg_m != 2 and g.sg_m != 4) return false;
        if (g.tn != 1 and g.tn != 2 and g.tn != 4) return false;
        if (g.rm > 1 and g.sg_m > 1) return false;
        if (g.sg_m > 1 and g.tn > 1 and !(g.tn == 2 and key.phase == .prefill and g.pf <= 1)) return false;
        if (g.rm > 1 and g.tn > 1 and !(g.rm == 2 and g.tn == 2 and key.phase == .prefill and g.pf <= 1)) return false;
        if (g.tn == 4 and !(g.rm == 1 and g.sg_m == 1 and ((g.compact_m1 and g.pf == 0) or (!g.compact_m1 and g.pf <= 1)))) return false;
        if (g.pf > 2) return false;
        if (g.unroll != 0 and g.unroll != 2 and g.unroll != 4) return false;
        if (g.swizzle != 1 and g.swizzle != 2 and g.swizzle != 4 and g.swizzle != 8) return false;
        if (g.tn > 1 and key.tileCount() < g.tn) return false;
        if (g.sk_override != 0 and !allow_sk) return false;
        const sk = g.effectiveSk(key);
        if (sk != 1 and sk != 2 and sk != 4 and sk != 8) return false;
        if (@as(usize, sk) * @as(usize, g.sg_m) * 32 > 1024) return false;
        const gn = key.groupCount();
        if (gn < sk) return false;
        if (g.sg_m > 1) {
            const w_tg = @as(usize, sk) * 32 * (if (key.bits == 8) @as(usize, 96) else 64) * 2; // w_shared[2] at any tn
            const part_tg = @as(usize, @max(sk -| 1, 1)) * @as(usize, g.sg_m) * 16 * 32 * 4;
            if (w_tg + part_tg > 30000) return false;
        }
        if (g.compact_m1) {
            if (g.rm != 1 or g.sg_m != 1 or key.phase != .decode) return false;
        }
        if (g.inline_sums) {
            if (g.rm != 1 or g.sg_m != 1 or key.external_sums or key.phase == .prefill) return false;
            const gps = (gn + sk - 1) / sk;
            const xs_rows: usize = if (g.compact_m1) 1 else 16;
            const xs_bytes = @as(usize, sk) * gps * xs_rows * 4;
            const part_bytes = @as(usize, @max(sk -| 1, 1)) * xs_rows * 32 * 4;
            if (xs_bytes + part_bytes > 30000) return false;
        }
        if (key.phase == .decode and (g.rm > 1 or g.sg_m > 1 or g.swizzle > 1 or g.long_dispatch)) return false;
        return true;
    }

    pub fn formatDna(g: Genome, buf: []u8) []const u8 {
        var pos: usize = 0;
        if (g.sg_m > 1 and g.tn > 1) {
            pos += (std.fmt.bufPrint(buf[pos..], "SGM{d}·TN{d}·PF{d}", .{ g.sg_m, g.tn, g.pf }) catch return "dna").len;
        } else if (g.sg_m > 1) {
            pos += (std.fmt.bufPrint(buf[pos..], "SGM{d}·PF{d}", .{ g.sg_m, g.pf }) catch return "dna").len;
        } else {
            pos += (std.fmt.bufPrint(buf[pos..], "RM{d}·TN{d}·PF{d}", .{ g.rm, g.tn, g.pf }) catch return "dna").len;
        }
        if (g.unroll > 1) pos += (std.fmt.bufPrint(buf[pos..], "·U{d}", .{g.unroll}) catch return buf[0..pos]).len;
        if (g.swizzle > 1) pos += (std.fmt.bufPrint(buf[pos..], "·SWZ{d}", .{g.swizzle}) catch return buf[0..pos]).len;
        if (g.inline_sums) pos += (std.fmt.bufPrint(buf[pos..], "·IXS", .{}) catch return buf[0..pos]).len;
        if (g.compact_m1) pos += (std.fmt.bufPrint(buf[pos..], "·M1", .{}) catch return buf[0..pos]).len;
        if (g.max_tg) pos += (std.fmt.bufPrint(buf[pos..], "·MTG", .{}) catch return buf[0..pos]).len;
        if (g.long_dispatch) pos += (std.fmt.bufPrint(buf[pos..], "·LONG", .{}) catch return buf[0..pos]).len;
        if (g.sk_override > 0) pos += (std.fmt.bufPrint(buf[pos..], "·SK{d}", .{g.sk_override}) catch return buf[0..pos]).len;
        return buf[0..pos];
    }

    /// Generates row-width-aware stage-1 candidates for a shape, excluding the incumbent.
    pub fn stage1Candidates(key: ShapeKey, base: Genome, last_rows: u32, allow_sk: bool, out: []Genome) usize {
        var n: usize = 0;
        if (key.phase == .prefill) {
            for ([_]Genome{
                withField(base, .{ .pf = 0 }),
                withField(base, .{ .pf = 0, .swizzle = 2 }),
                withField(base, .{ .pf = 0, .swizzle = 4 }),
                withField(base, .{ .pf = 0, .max_tg = true }),
                withField(base, .{ .swizzle = 2 }),
                withField(base, .{ .swizzle = 4 }),
                withField(base, .{ .max_tg = true }),
                withField(base, .{ .pf = 2 }),
                withField(base, .{ .tn = 2, .pf = 0 }),
                withField(base, .{ .tn = 2 }),
                withField(base, .{ .tn = 2, .max_tg = true }),
                withField(base, .{ .sg_m = 2, .tn = 2 }),
                withField(base, .{ .sg_m = 4, .tn = 2 }),
                withField(base, .{ .rm = 2, .tn = 2 }),
                withField(base, .{ .tn = 4, .pf = 0 }),
                withField(base, .{ .rm = 2 }),
                withField(base, .{ .rm = 4 }),
                withField(base, .{ .sg_m = 2 }),
                withField(base, .{ .sg_m = 4 }),
            }) |c| n = pushUnique(out, n, c, base, key, allow_sk);
            if (allow_sk) {
                for ([_]u8{ 1, 2, 4 }) |sk| {
                    n = pushUnique(out, n, withField(base, .{ .sk_override = sk }), base, key, allow_sk);
                }
            }
        } else if (last_rows <= 1) {
            if (!key.external_sums) {
                n = pushUnique(out, n, withField(base, .{ .tn = 4, .inline_sums = true, .compact_m1 = true, .pf = 0 }), base, key, allow_sk);
                n = pushUnique(out, n, withField(base, .{ .tn = 2, .inline_sums = true, .compact_m1 = true }), base, key, allow_sk);
                n = pushUnique(out, n, withField(base, .{ .inline_sums = true, .compact_m1 = true }), base, key, allow_sk);
                n = pushUnique(out, n, withField(base, .{ .inline_sums = true, .compact_m1 = true, .pf = 0 }), base, key, allow_sk);
            }
            for ([_]Genome{
                withField(base, .{ .tn = 4, .compact_m1 = true, .pf = 0 }),
                withField(base, .{ .tn = 4, .compact_m1 = true, .pf = 0, .max_tg = true }),
                withField(base, .{ .tn = 2, .compact_m1 = true }),
                withField(base, .{ .tn = 2, .compact_m1 = true, .pf = 0 }),
                withField(base, .{ .tn = 2, .compact_m1 = true, .max_tg = true }),
                withField(base, .{ .compact_m1 = true }),
                withField(base, .{ .compact_m1 = true, .pf = 0 }),
                withField(base, .{ .compact_m1 = true, .max_tg = true }),
                withField(base, .{ .compact_m1 = true, .pf = 0, .max_tg = true }),
                withField(base, .{ .tn = 2 }),
                withField(base, .{ .pf = 0 }),
                withField(base, .{ .max_tg = true }),
            }) |c| n = pushUnique(out, n, c, base, key, allow_sk);
            if (allow_sk) {
                for ([_]u8{ 1, 2, 4, 8 }) |sk| {
                    n = pushUnique(out, n, withField(base, .{ .sk_override = sk, .compact_m1 = true }), base, key, allow_sk);
                    n = pushUnique(out, n, withField(base, .{ .sk_override = sk, .tn = 2, .compact_m1 = true }), base, key, allow_sk);
                }
            }
        } else {
            if (!key.external_sums) {
                n = pushUnique(out, n, withField(base, .{ .tn = 2, .inline_sums = true }), base, key, allow_sk);
                n = pushUnique(out, n, withField(base, .{ .inline_sums = true }), base, key, allow_sk);
                n = pushUnique(out, n, withField(base, .{ .inline_sums = true, .pf = 0 }), base, key, allow_sk);
            }
            for ([_]Genome{
                withField(base, .{ .tn = 4 }),
                withField(base, .{ .tn = 4, .pf = 0 }),
                withField(base, .{ .tn = 4, .max_tg = true }),
                withField(base, .{ .tn = 2 }),
                withField(base, .{ .tn = 2, .pf = 0 }),
                withField(base, .{ .tn = 2, .pf = 2 }),
                withField(base, .{ .tn = 2, .max_tg = true }),
                withField(base, .{ .tn = 2, .unroll = 2 }),
                withField(base, .{ .pf = 0 }),
                withField(base, .{ .pf = 2 }),
                withField(base, .{ .max_tg = true }),
                withField(base, .{ .unroll = 2 }),
                withField(base, .{ .unroll = 4 }),
            }) |c| n = pushUnique(out, n, c, base, key, allow_sk);
            if (allow_sk) {
                for ([_]u8{ 1, 2, 4, 8 }) |sk| {
                    n = pushUnique(out, n, withField(base, .{ .sk_override = sk, .tn = 2 }), base, key, allow_sk);
                    n = pushUnique(out, n, withField(base, .{ .sk_override = sk }), base, key, allow_sk);
                }
            }
        }
        return n;
    }

    /// Breeds novel schedules by crossing structural tiling genes with scheduling genes from two winners.
    pub fn crossoverBreed(key: ShapeKey, a: Genome, b: Genome, allow_sk: bool, out: []Genome) usize {
        var n: usize = 0;
        if (a.eql(b)) return 0;
        const c1: Genome = .{
            .rm = a.rm,
            .sg_m = a.sg_m,
            .tn = a.tn,
            .compact_m1 = a.compact_m1,
            .inline_sums = a.inline_sums,
            .pf = b.pf,
            .unroll = b.unroll,
            .swizzle = b.swizzle,
            .max_tg = b.max_tg,
            .long_dispatch = b.long_dispatch,
            .sk_override = a.sk_override,
        };
        const c2: Genome = .{
            .rm = b.rm,
            .sg_m = b.sg_m,
            .tn = b.tn,
            .compact_m1 = b.compact_m1,
            .inline_sums = b.inline_sums,
            .pf = a.pf,
            .unroll = a.unroll,
            .swizzle = a.swizzle,
            .max_tg = a.max_tg,
            .long_dispatch = a.long_dispatch,
            .sk_override = b.sk_override,
        };
        const c3: Genome = .{
            .rm = a.rm,
            .sg_m = a.sg_m,
            .tn = a.tn,
            .compact_m1 = a.compact_m1 or b.compact_m1,
            .inline_sums = a.inline_sums or b.inline_sums,
            .pf = b.pf,
            .unroll = if (a.unroll > 1) a.unroll else b.unroll,
            .swizzle = @max(a.swizzle, b.swizzle),
            .max_tg = a.max_tg or b.max_tg,
            .long_dispatch = a.long_dispatch or b.long_dispatch,
            .sk_override = if (a.sk_override > 0) a.sk_override else b.sk_override,
        };
        for ([_]Genome{ c1, c2, c3 }) |cand| {
            if (!cand.eql(a) and !cand.eql(b)) n = pushUnique(out, n, cand, a, key, allow_sk);
        }
        return n;
    }

    /// Generates stage-2 crossover children and local mutations around the current winning genome.
    pub fn stage2Mutations(key: ShapeKey, best: Genome, runner_up: ?Genome, last_rows: u32, allow_sk: bool, out: []Genome) usize {
        var n: usize = 0;
        if (runner_up) |ru| n += crossoverBreed(key, best, ru, allow_sk, out[n..]);
        for ([_]u8{ 0, 1, 2 }) |pf| {
            var c = best;
            c.pf = pf;
            n = pushUnique(out, n, c, best, key, allow_sk);
        }
        for ([_]u8{ 0, 2, 4 }) |u| {
            var c = best;
            c.unroll = u;
            n = pushUnique(out, n, c, best, key, allow_sk);
        }
        for ([_]bool{ false, true }) |mtg| {
            var c = best;
            c.max_tg = mtg;
            n = pushUnique(out, n, c, best, key, allow_sk);
        }
        if (best.rm == 1 and best.sg_m == 1) {
            var c_tn = best;
            c_tn.tn = if (best.tn == 2) 1 else 2;
            n = pushUnique(out, n, c_tn, best, key, allow_sk);
        }
        if (key.phase == .prefill) {
            for ([_]u8{ 1, 2, 4, 8 }) |sw| {
                var c = best;
                c.swizzle = sw;
                n = pushUnique(out, n, c, best, key, allow_sk);
            }
        } else {
            if (last_rows <= 1) {
                var c_m1 = best;
                c_m1.compact_m1 = !best.compact_m1;
                n = pushUnique(out, n, c_m1, best, key, allow_sk);
            }
            if (!key.external_sums) {
                var c_ix = best;
                c_ix.inline_sums = !best.inline_sums;
                n = pushUnique(out, n, c_ix, best, key, allow_sk);
            }
        }
        return n;
    }

    const Patch = struct {
        rm: ?u8 = null,
        sg_m: ?u8 = null,
        tn: ?u8 = null,
        pf: ?u8 = null,
        unroll: ?u8 = null,
        swizzle: ?u8 = null,
        inline_sums: ?bool = null,
        max_tg: ?bool = null,
        long_dispatch: ?bool = null,
        compact_m1: ?bool = null,
        sk_override: ?u8 = null,
    };

    fn withField(base: Genome, p: Patch) Genome {
        var c = base;
        if (p.rm) |v| c.rm = v;
        if (p.sg_m) |v| c.sg_m = v;
        if (p.tn) |v| c.tn = v;
        if (p.pf) |v| c.pf = v;
        if (p.unroll) |v| c.unroll = v;
        if (p.swizzle) |v| c.swizzle = v;
        if (p.inline_sums) |v| c.inline_sums = v;
        if (p.max_tg) |v| c.max_tg = v;
        if (p.long_dispatch) |v| c.long_dispatch = v;
        if (p.compact_m1) |v| c.compact_m1 = v;
        if (p.sk_override) |v| c.sk_override = v;
        return c;
    }

    fn pushUnique(out: []Genome, count: usize, cand: Genome, skip: Genome, key: ShapeKey, allow_sk: bool) usize {
        if (count >= out.len) return count;
        if (cand.eql(skip) or !cand.isValid(key, allow_sk)) return count;
        for (out[0..count]) |existing| if (existing.eql(cand)) return count;
        out[count] = cand;
        return count + 1;
    }
};

/// Serialized record saved to disk in the persistent evolved kernel cache.
pub const CacheEntry = struct {
    suggestion: bool = false,
    key: ShapeKey,
    genome: Genome,
    baseline_us: f64,
    evolved_us: f64,
    gain_pct: f64,
    bit_exact: bool,
};

pub fn writeCacheLine(writer: anytype, entry: CacheEntry) !void {
    try writer.print(
        "v3 {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} | {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} | {d:.3} {d:.3} {d:.2} {d}\n",
        .{
            entry.key.n,
            entry.key.k,
            entry.key.bits,
            entry.key.group,
            entry.key.sk,
            entry.key.skip,
            entry.key.cut[0],
            entry.key.cut[1],
            @intFromBool(entry.key.output_f32),
            @backingInt(entry.key.phase),
            @intFromBool(entry.key.external_sums),
            entry.genome.rm,
            entry.genome.sg_m,
            entry.genome.tn,
            entry.genome.pf,
            entry.genome.unroll,
            entry.genome.swizzle,
            @intFromBool(entry.genome.inline_sums),
            @intFromBool(entry.genome.max_tg),
            @intFromBool(entry.genome.long_dispatch),
            @intFromBool(entry.genome.compact_m1),
            entry.genome.sk_override,
            entry.baseline_us,
            entry.evolved_us,
            entry.gain_pct,
            @intFromBool(entry.bit_exact),
        },
    );
}

pub fn parseCacheLine(line: []const u8) ?CacheEntry {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "v3 ")) return null;
    var it = std.mem.tokenizeAny(u8, trimmed[3..], " |");
    const n = parseInt(u32, it.next()) orelse return null;
    const k = parseInt(u32, it.next()) orelse return null;
    const bits = parseInt(u8, it.next()) orelse return null;
    const group = parseInt(u16, it.next()) orelse return null;
    const sk = parseInt(u8, it.next()) orelse return null;
    const skip = parseInt(u32, it.next()) orelse return null;
    const c0 = parseInt(u32, it.next()) orelse return null;
    const c1 = parseInt(u32, it.next()) orelse return null;
    const f32_out = (parseInt(u8, it.next()) orelse return null) != 0;
    const ph_raw = parseInt(u8, it.next()) orelse return null;
    const phase: Phase = if (ph_raw == 1) .prefill else if (ph_raw == 0) .decode else return null;
    const ext = (parseInt(u8, it.next()) orelse return null) != 0;
    const rm = parseInt(u8, it.next()) orelse return null;
    const sg_m = parseInt(u8, it.next()) orelse return null;
    const tn = parseInt(u8, it.next()) orelse return null;
    const pf = parseInt(u8, it.next()) orelse return null;
    const unroll = parseInt(u8, it.next()) orelse return null;
    const swizzle = parseInt(u8, it.next()) orelse return null;
    const inline_sums = (parseInt(u8, it.next()) orelse return null) != 0;
    const max_tg = (parseInt(u8, it.next()) orelse return null) != 0;
    const long_dispatch = (parseInt(u8, it.next()) orelse return null) != 0;
    const compact_m1 = (parseInt(u8, it.next()) orelse return null) != 0;
    const sk_override = parseInt(u8, it.next()) orelse return null;
    const base_us = parseFloat(it.next()) orelse return null;
    const evo_us = parseFloat(it.next()) orelse return null;
    const gain_pct = parseFloat(it.next()) orelse return null;
    const exact = (parseInt(u8, it.next()) orelse return null) != 0;
    return .{
        .key = .{ .n = n, .k = k, .bits = bits, .group = group, .sk = sk, .skip = skip, .cut = .{ c0, c1 }, .output_f32 = f32_out, .phase = phase, .external_sums = ext },
        .genome = .{ .rm = rm, .sg_m = sg_m, .tn = tn, .pf = pf, .unroll = unroll, .swizzle = swizzle, .inline_sums = inline_sums, .max_tg = max_tg, .long_dispatch = long_dispatch, .compact_m1 = compact_m1, .sk_override = sk_override },
        .baseline_us = base_us,
        .evolved_us = evo_us,
        .gain_pct = gain_pct,
        .bit_exact = exact,
    };
}

fn parseInt(comptime T: type, tok: ?[]const u8) ?T {
    return std.fmt.parseInt(T, tok orelse return null, 10) catch null;
}

fn parseFloat(tok: ?[]const u8) ?f64 {
    return std.fmt.parseFloat(f64, tok orelse return null) catch null;
}

pub const PolicyCache = struct {
    commit_every: u32,
    gain_pct: f64,
};

pub fn writePolicyLine(writer: anytype, p: PolicyCache) !void {
    try writer.print("p1 {d} {d:.2}\n", .{ p.commit_every, p.gain_pct });
}

pub fn parsePolicyLine(line: []const u8) ?PolicyCache {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "p1 ")) return null;
    var it = std.mem.tokenizeScalar(u8, trimmed[3..], ' ');
    const ce = parseInt(u32, it.next()) orelse return null;
    const gain = parseFloat(it.next()) orelse return null;
    if (ce != 0 and ce != 4 and ce != 8 and ce != 16 and ce != 32) return null;
    return .{ .commit_every = ce, .gain_pct = gain };
}

pub fn cacheIdentityHash(a: Allocator, device: []const u8, model_dir: []const u8, allow_sk: bool) ![]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold-myelin-v3\n");
    h.update(device);
    h.update("\n");
    h.update(model_dir);
    h.update(if (allow_sk) "\nsk=1\n" else "\nsk=0\n");
    var digest: [32]u8 = undefined;
    h.final(&digest);
    const hex = std.fmt.bytesToHex(digest[0..8], .lower);
    return a.dupe(u8, &hex);
}

test "myelin genome: validation, candidate generation, and cache round-trip" {
    const prefill_key = ShapeKey{ .n = 34816, .k = 5120, .bits = 4, .group = 64, .sk = 1, .phase = .prefill, .external_sums = true };
    const decode_key = ShapeKey{ .n = 5120, .k = 6144, .bits = 4, .group = 64, .sk = 4, .phase = .decode, .external_sums = false };
    try std.testing.expect((Genome{ .rm = 4, .swizzle = 4, .long_dispatch = true }).isValid(prefill_key, false));
    try std.testing.expect(!(Genome{ .rm = 4, .tn = 2 }).isValid(prefill_key, false));
    try std.testing.expect(!(Genome{ .rm = 4 }).isValid(decode_key, false));
    try std.testing.expect((Genome{ .inline_sums = true, .max_tg = true }).isValid(decode_key, false));
    try std.testing.expect(!(Genome{ .sk_override = 2 }).isValid(decode_key, false));
    try std.testing.expect((Genome{ .sk_override = 2 }).isValid(decode_key, true));

    var cands: [32]Genome = undefined;
    const np = Genome.stage1Candidates(prefill_key, Genome.baseline(false), 512, false, &cands);
    try std.testing.expect(np >= 8);
    for (cands[0..np]) |c| try std.testing.expect(c.bitExact(prefill_key));

    const nd = Genome.stage1Candidates(decode_key, Genome.baseline(false), 1, false, &cands);
    try std.testing.expect(nd >= 6);
    try std.testing.expect(cands[0].inline_sums);

    const nb = Genome.stage1Candidates(decode_key, Genome.baseline(false), 16, false, &cands);
    try std.testing.expect(nb >= 6);
    for (cands[0..nb]) |c| try std.testing.expect(!c.compact_m1);

    var bred: [8]Genome = undefined;
    const n_bred = Genome.crossoverBreed(decode_key, .{ .tn = 2, .compact_m1 = true }, .{ .pf = 0, .max_tg = true, .unroll = 4 }, false, &bred);
    try std.testing.expect(n_bred >= 2);

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const orig = CacheEntry{ .key = prefill_key, .genome = .{ .rm = 4, .pf = 2, .unroll = 2, .swizzle = 4, .max_tg = true, .long_dispatch = true }, .baseline_us = 900.5, .evolved_us = 310.25, .gain_pct = 65.55, .bit_exact = true };
    try writeCacheLine(&out.writer, orig);
    const parsed = parseCacheLine(out.written()) orelse return error.ParseFailed;
    try std.testing.expectEqualDeep(orig.key, parsed.key);
    try std.testing.expectEqualDeep(orig.genome, parsed.genome);
    try std.testing.expect(parsed.bit_exact);
}

test "myelin genome: a two-simdgroup schedule is admitted only where both its shared weight buffers fit a threadgroup" {
    const q8 = ShapeKey{ .n = 10240, .k = 5120, .bits = 8, .group = 64, .sk = 4, .phase = .prefill, .external_sums = true };
    var q4 = q8;
    q4.bits = 4;
    var q8_sk2 = q8;
    q8_sk2.sk = 2;
    // 8-bit at K split 4: 2 * 4 * 32 * 96 shared bytes and 12,288 of partials is the 36,864 Metal refuses to build
    try std.testing.expect(!(Genome{ .sg_m = 2, .pf = 0 }).isValid(q8, false));
    try std.testing.expect((Genome{ .sg_m = 2, .pf = 0 }).isValid(q8_sk2, false));
    try std.testing.expect((Genome{ .sg_m = 2, .pf = 0 }).isValid(q4, false));
    try std.testing.expect((Genome{ .rm = 2, .pf = 0 }).isValid(q8, false));
}

test "myelin genome: an install's row_mult maps to the rm that gives it back" {
    for ([_][2]u8{ .{ 1, 1 }, .{ 2, 1 }, .{ 4, 1 }, .{ 2, 2 }, .{ 4, 2 }, .{ 8, 2 }, .{ 4, 4 }, .{ 8, 4 }, .{ 16, 4 } }) |c| {
        const rm = Genome.rmFor(c[0], c[1]) orelse return error.Refused;
        try std.testing.expectEqual(c[0], (Genome{ .rm = rm, .sg_m = c[1] }).rowBlocks());
    }
    for ([_][2]u8{ .{ 0, 1 }, .{ 3, 1 }, .{ 8, 1 }, .{ 1, 2 }, .{ 6, 2 }, .{ 2, 0 } }) |c| try std.testing.expectEqual(@as(?u8, null), Genome.rmFor(c[0], c[1]));
}
