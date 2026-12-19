//! FITQ A8 kernels' host side without a device: code types, kernel-order sizes, segment table, and split plans.
const std = @import("std");

/// The eight FITQ matrix encodings decoded by the CUDA kernels (SPEC §6.1, §6.4-6.6, plus plain8).
pub const Code = enum(u8) {
    t2,
    t2p5,
    t3,
    t3p5,
    t4,
    t5,
    t6,
    plain8,

    /// u32 words per 16 x 16 tile (SPEC §6.1; plain8: 256 bytes = 64 words).
    pub fn words(c: Code) u32 {
        return switch (c) {
            .t2 => 16,
            .t2p5 => 20,
            .t3 => 24,
            .t3p5 => 28,
            .t4 => 32,
            .t5 => 40,
            .t6 => 48,
            .plain8 => 64,
        };
    }

    /// 256 x the centre of the value plane (SPEC §6.1; plain8: 128).
    pub fn centre256(c: Code) i32 {
        return switch (c) {
            .t2, .t2p5, .t3 => 32347,
            .t3p5 => 5376,
            .t4 => 7296,
            .t5 => 29312,
            .t6 => 28800,
            .plain8 => 32768,
        };
    }

    /// The centre in fp32 (exact: c256 < 2^16).
    pub fn centre(c: Code) f32 {
        return @as(f32, @floatFromInt(c.centre256())) / 256.0;
    }

    /// Split-trellis V=4 codes (t3p5..t6): fast zero-sum u4v path (Matrix.vsum, Kernels.decode4) and 2-stage PIPE1.
    pub fn fq10(c: Code) bool {
        return c == .t3p5 or c == .t4 or c == .t5 or c == .t6;
    }

    /// Whether this code's fast u4v decode path reads per-row value sums (Matrix.vsum).
    pub fn hasVsum(c: Code) bool {
        return c.fq10();
    }

    /// Parse a packed record's FITQ code name (`t2`..`t6`), case-sensitive.
    pub fn parse(text: []const u8) ?Code {
        inline for (comptime std.enums.values(Code)) |c| {
            if (c != .plain8 and std.mem.eql(u8, text, @tagName(c))) return c;
        }
        return null;
    }

    /// Canonical display name (`t2`..`t6`, `plain8`).
    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    /// Whether a CLI or config string names `c`.
    pub fn called(c: Code, text: []const u8) bool {
        return std.mem.eql(u8, text, @tagName(c));
    }
};

/// Token rows a single decode launch takes at most (two n8 tiles).
pub const decode_rows = 16;
/// Largest K: the decode path's zero row for empty token slots holds 32768 bytes.
pub const max_k = 32768;
/// Largest input Hadamard block (powers of two up to 8192).
pub const max_rot_in = 8192;
/// Largest output Hadamard block (epilogue holds 128 rows per warp).
pub const max_rot_out = 128;
/// Warps per decode CTA (4 warps for all FITQ codes).
pub const decode_warps = 4;
/// fitq_gpre.cuh PreCfg::SMEM: two stages of 128 x 256 decoded bytes and 128 token rows of 320 bytes (144 KiB).
pub const prompt_shared: u32 = 2 * 128 * 256 + 2 * 128 * (256 + 64);

/// Prompt path runs where a block may opt into 144 KiB (sm_80's 163 KiB, not 99 KiB GPUs).
pub fn promptFits(smem_optin: u32) bool {
    return smem_optin >= prompt_shared;
}

/// Whether a 33-64-row decode launch reads each weight tile once (_8p) instead of twice (_8).
pub fn decodesOnceRead(segs: []const Seg, sms: u32) bool {
    if (segs.len == 0) return false;
    for (segs) |s| if (s.nks > 2) return false;
    const last = segs[segs.len - 1];
    return last.unit0 + last.units >= @as(i32, @intCast(sms));
}

/// fitq_dec64.cuh d64_smem: staged k-tiles fitting 48 KiB (3..8 stages) or [64][128] int32 sums plane, plus 16 bytes.
pub fn onceReadShared(c: Code) u32 {
    const stage = c.words() * 128 + 64 * 64;
    const stages = std.math.clamp(48 * 1024 / stage, 3, 8);
    return @max(stages * stage, 64 * 128 * 4) + 16;
}

/// fitq_gpre.cuh PreOnce::SMEM: decode-once prompt kernel shared bytes (132 KiB).
pub const prompt_once_shared: u32 = @max(2 * (128 * 128 + 256 * (128 + 64)), 256 * 132 * 4);

/// Decode-once chunk count (twice the 256-column chunks) and table bytes for `blocks` 128-row blocks of width `k`.
pub fn onceChunks(k: u32) u32 {
    return 2 * ((k + 255) / 256);
}
pub fn onceBytes(blocks: u32, k: u32) usize {
    return @as(usize, blocks) * onceChunks(k) * 128 * 128;
}

/// fitq_gpre.cuh PreItem::SMEM: 256-token item kernel shared bytes (161 KiB, sm_80 opt-in).
pub const prompt_item_shared: u32 = 2 * 128 * 256 + 2 * 256 * (128 + 64) + 256 * 4;

/// Whether a block may opt into prompt_item_shared.
pub fn itemFits(smem_optin: u32) bool {
    return smem_optin >= prompt_item_shared;
}

/// fitq_gpre.cuh PreCfg4::SMEM: XOR-swizzled 64-token item kernel shared bytes (48 KiB, 3 CTAs/SM on sm_80).
pub const prompt_quarter_shared: u32 = 2 * 128 * 128 + 2 * 64 * 128;

/// fitq_gpre.cuh PreCfg8s::SMEM: compact 48.5 KiB 128-token kernel (occ=2 on sm_80 and 99 KiB sm_86/89/120).
pub const prompt_compact_shared: u32 = 2 * 128 * 128 + 2 * 128 * 64 + 128 * 4;

/// Whether a block may opt into prompt_compact_shared (66 KiB shared memory, sm_80+).
pub fn promptCompactFits(smem_optin: u32) bool {
    return smem_optin >= prompt_compact_shared;
}

pub const Error = error{ FitqShape, FitqPromptNeedsSm80 };

fn pow2(v: u32) bool {
    return v != 0 and v & (v - 1) == 0;
}

/// Rows rounded up to the 128-row block.
pub fn rows128(n: u32) u32 {
    return (n + 127) / 128 * 128;
}

/// Int8 row pitch for K columns: K rounded up to the 64-column k-tile.
pub fn rowPitch(k: u32) u32 {
    return (k + 63) / 64 * 64;
}

/// Bytes of a matrix in kernel order: every (128-row, 64-column) warp tile, tails zero-padded.
pub fn layout(code: Code, n: u32, k: u32) Error!usize {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0 or k > max_k) return error.FitqShape;
    return @as(usize, rows128(n) / 128) * ((k + 63) / 64) * code.words() * 32 * 4;
}

/// Bytes of the file's part read by repack (`streams` for packed, `u8` for plain8).
pub fn fileBytes(code: Code, n: u32, k: u32) usize {
    return @as(usize, n / 16) * (k / 16) * code.words() * 4;
}

/// Split-K scratch of one segment: int32 [128][rows128(n)].
pub fn accBytes(n: u32) usize {
    return @as(usize, 8 * decode_rows) * rows128(n) * 4;
}

/// Arrival counters of one segment: u32 [4][rows128(n) / 128].
pub fn countBytes(n: u32) usize {
    return @as(usize, 4 * (rows128(n) / 128)) * 4;
}

/// Split-K scratch of a narrow-driver segment of `nks` splits: one [16][rows128(n)] int32 slot per split.
pub fn narrowAccBytes(n: u32, nks: u32) usize {
    return @as(usize, @max(nks, 1)) * decode_rows * rows128(n) * 4;
}

/// Maximum split-K slices for warp-partitioned-N decode (fitq_dec_wn.cuh).
pub const wn_max_splits: u32 = 32;

/// Whether `code` is served by the warp-partitioned-N 1..8 row decode kernel (fitq_dec_wn.cuh).
pub fn wnCode(code: Code) bool {
    return code == .t4 or code == .t5 or code == .t6;
}

/// Split-K count for narrow_wn (128t, MB=4 -> up to 4*sms CTAs) on `blocks` 128-row blocks.
pub fn wnSplits(kt: u32, blocks: u32, sms: u32) u32 {
    if (blocks == 0 or sms == 0 or kt < 8) return 1;
    const slots = 4 * sms;
    if (blocks >= slots) return 1;
    return @max(1, @min(wn_max_splits, @min(slots / blocks, kt / 4)));
}

/// Split-K scratch bytes needed by narrow_wn for a matrix of `n` rows and `k` cols on `sms` SMs (0 when unsplit).
pub fn wnAccBytes(code: Code, n: u32, k: u32, sms: u32) usize {
    if (!wnCode(code)) return 0;
    const nb = rows128(n) / 128;
    const f = wnSplits((k + 63) / 64, nb, sms);
    return if (f > 1) narrowAccBytes(n, f) else 0;
}

/// Split-K scratch bytes for one dense segment, covering both standard decode and narrow_wn splits.
pub fn segAccBytes(code: Code, n: u32, k: u32, sms: u32) usize {
    return @max(accBytes(n), wnAccBytes(code, n, k, sms));
}

/// Plan narrow_wn segments with exact K split count `f` (clamped to 1..kt per segment).
pub fn planWn(segs: []Seg, f: u32) Plan {
    var p: Plan = .{ .units = 0, .blocks = 0 };
    for (segs) |*s| {
        const kt: u32 = @intCast(s.kt);
        const nks: u32 = @max(1, @min(f, kt));
        s.nks = @intCast(nks);
        s.kts = @intCast((kt + nks - 1) / nks);
        const b: u32 = @intCast(@divExact(s.n128, 128));
        s.unit0 = @intCast(p.units);
        s.units = @intCast(b * nks);
        s.b0 = @intCast(p.blocks);
        p.units += b * nks;
        p.blocks += b;
    }
    return p;
}

/// Epilogue scale g = unit / (127 sqrt(rot_in) sqrt(rot_out)), formed in fp64 and rounded once to fp32.
pub fn scale(unit: f64, rot_in: u32, rot_out: u32) f32 {
    const d = 127.0 * @sqrt(@as(f64, @floatFromInt(rot_in))) * @sqrt(@as(f64, @floatFromInt(rot_out)));
    return @floatCast(unit / d);
}

/// One repacked matrix on device: tiles, scales, signs, blocks, and optional per-row value sums.
pub const Matrix = struct {
    code: Code,
    w: u64,
    n: u32,
    k: u32,
    srow: u64,
    osign: u64 = 0,
    rot_in: u32,
    rot_out: u32 = 1,
    unit: f64,
    vsum: u64 = 0,
};

/// Producer output: int8 rows [rows][ldx] (16-byte aligned, ldx >= rowPitch(k)), absmax and sums per row.
pub const Rows = struct { xq: u64, ldx: u32, amax: u64, sum: u64, tok_in: u64 = 0 };

/// Output rows bf16 [rows][ldo] (8-byte aligned, ldo % 4 == 0) and split-K scratch (accBytes/countBytes).
pub const Out = struct { y: u64, ldo: u32, acc: u64, cnt: u64 };

/// fitq_common.cuh's Seg, field for field.
pub const Seg = extern struct {
    w: u64,
    kt: i32,
    kts: i32,
    nks: i32,
    n: i32,
    n128: i32,
    ntok: i32,
    tok_in: u64,
    xq: u64,
    ldx: i32,
    xamax: u64,
    xsum: u64,
    acc: u64,
    cnt: u64,
    out: u64,
    ldo: i32,
    srow: u64,
    osign: u64,
    bo: i32,
    g: f32,
    c: f32,
    unit0: i32,
    units: i32,
    b0: i32,
};

/// Maximum segments carried by value in one decode launch (fitq_common.cuh SEG_TAB).
pub const seg_tab = 5;

/// fitq_common.cuh's SegTab: `segs` (1..seg_tab) in launch order, trailing slots zeroed.
pub const SegTab = extern struct {
    s: [seg_tab]Seg,

    pub fn of(segs: []const Seg) Error!SegTab {
        if (segs.len == 0 or segs.len > seg_tab) return error.FitqShape;
        var t = std.mem.zeroes(SegTab);
        @memcpy(t.s[0..segs.len], segs);
        return t;
    }
};

/// fitq_rot.cu RotMulti256: up to 4 (in, isign) -> (xq, xamax, xsum) rot_256_8 slots in one launch.
pub const RotMulti256 = extern struct {
    in: [4]u64 = @splat(0),
    isign: [4]u64 = @splat(0),
    xq: [4]u64 = @splat(0),
    xamax: [4]u64 = @splat(0),
    xsum: [4]u64 = @splat(0),
    n: i32 = 0,
    ldi: i32 = 0,
    d: i32 = 0,
    ldq: i32 = 0,
};

/// fitq_u4.cuh's VsTab: segment i's per-row value sums (Matrix.vsum, non-zero, 16-byte aligned).
pub const VsTab = extern struct {
    p: [seg_tab]u64,

    pub fn of(vs: []const u64) Error!VsTab {
        if (vs.len == 0 or vs.len > seg_tab) return error.FitqShape;
        var t = std.mem.zeroes(VsTab);
        for (vs, t.p[0..vs.len]) |v, *p| {
            if (v == 0 or v % 16 != 0) return error.FitqShape;
            p.* = v;
        }
        return t;
    }
};

comptime {
    std.debug.assert(@sizeOf(Seg) == 144);
    std.debug.assert(@offsetOf(Seg, "tok_in") == 32 and @offsetOf(Seg, "xamax") == 56 and @offsetOf(Seg, "srow") == 104);
    std.debug.assert(@offsetOf(Seg, "bo") == 120 and @offsetOf(Seg, "b0") == 140);
}

/// Build a segment for matrix `m` reading rows `x` into `o`; split fields are filled by plan().
pub fn segment(m: Matrix, x: Rows, o: Out) Error!Seg {
    _ = try layout(m.code, m.n, m.k);
    if (!pow2(m.rot_in) or m.rot_in > max_rot_in or m.k % m.rot_in != 0) return error.FitqShape;
    if (!pow2(m.rot_out) or m.rot_out > max_rot_out or m.n % m.rot_out != 0 or (m.rot_out > 1) != (m.osign != 0)) return error.FitqShape;
    if (m.w % 16 != 0 or m.srow % 8 != 0 or m.osign % 4 != 0 or m.vsum % 16 != 0) return error.FitqShape;
    if (m.vsum != 0 and !m.code.hasVsum()) return error.FitqShape;
    if (x.xq % 16 != 0 or x.ldx % 16 != 0 or x.ldx < rowPitch(m.k) or x.amax % 4 != 0 or x.sum % 4 != 0) return error.FitqShape;
    if (o.y % 8 != 0 or o.ldo % 4 != 0 or o.ldo < m.n or o.acc % 16 != 0 or o.cnt % 4 != 0) return error.FitqShape;
    if (!(m.unit > 0) or !std.math.isFinite(m.unit)) return error.FitqShape;
    return .{
        .w = m.w,
        .kt = @intCast((m.k + 63) / 64),
        .kts = @intCast((m.k + 63) / 64),
        .nks = 1,
        .n = @intCast(m.n),
        .n128 = @intCast(rows128(m.n)),
        .ntok = 0,
        .tok_in = x.tok_in,
        .xq = x.xq,
        .ldx = @intCast(x.ldx),
        .xamax = x.amax,
        .xsum = x.sum,
        .acc = o.acc,
        .cnt = o.cnt,
        .out = o.y,
        .ldo = @intCast(o.ldo),
        .srow = m.srow,
        .osign = m.osign,
        .bo = @intCast(m.rot_out),
        .g = scale(m.unit, m.rot_in, m.rot_out),
        .c = m.code.centre(),
        .unit0 = 0,
        .units = 0,
        .b0 = 0,
    };
}

/// K splits from (N, K) and SM count only (`force` > 0 sets it; int32 sums preserve bits across splits).
pub fn split(s: *Seg, sms: u32, force: u32) void {
    const kt: u32 = @intCast(s.kt);
    const nb: u32 = @intCast(@divExact(s.n128, 128));
    var nks: u32 = @max(1, @min((2 * sms + nb - 1) / nb, kt / (8 * decode_warps)));
    if (force > 0) nks = @max(1, @min(force, if (kt / decode_warps > 0) kt / decode_warps else 1));
    const kts = (kt + nks - 1) / nks;
    s.kts = @intCast(kts);
    s.nks = @intCast((kt + kts - 1) / kts);
}

/// Wave-matched K-split count (1..8) for `blocks` 128-row blocks over `slots` active CTA slots.
pub fn bestWaveSplit(blocks: u32, kt: u32, slots: u32) ?u32 {
    if (blocks == 0 or slots == 0 or kt < 64) return null;
    const max_f: u32 = @min(8, kt / 32);
    if (max_f <= 1) return null;
    var best_f: u32 = 1;
    var best_work: u64 = std.math.maxInt(u64);
    var f: u32 = 1;
    while (f <= max_f) : (f += 1) {
        const kts = (kt + f - 1) / f;
        const nks = (kt + kts - 1) / kts;
        const units: u64 = @as(u64, blocks) * nks;
        const waves: u64 = (units + slots - 1) / slots;
        const work: u64 = waves * kts + if (nks > 1) @as(u64, 2) * nks else 0;
        if (work < best_work) {
            best_work = work;
            best_f = nks;
        }
    }
    return best_f;
}

/// Totals of a planned table: decode units and prompt 128-row blocks.
pub const Plan = struct { units: u32, blocks: u32 };

/// Fill every segment's split and its first decode unit and prompt block, in table order.
pub fn plan(segs: []Seg, sms: u32, force: u32) Plan {
    var p: Plan = .{ .units = 0, .blocks = 0 };
    for (segs) |*s| {
        split(s, sms, force);
        const nb: u32 = @intCast(@divExact(s.n128, 128));
        s.unit0 = @intCast(p.units);
        s.units = @intCast(nb * @as(u32, @intCast(s.nks)));
        s.b0 = @intCast(p.blocks);
        p.units += nb * @as(u32, @intCast(s.nks));
        p.blocks += nb;
    }
    return p;
}

/// Warps per narrow-driver CTA (fitq_narrow.cuh NARROW_WARPS); one CTA per SM.
pub const narrow_warps = 8;
/// Minimum k-tiles per split for a whole-CTA narrow unit (fitq_narrow.cuh NARROW_CTA_KTS).
pub const narrow_cta_kts = 16;
const narrow_half_kts = 4;

/// Whether a decode launch of `blocks` 128-row blocks in `nseg` segments takes the narrow driver.
pub fn narrowFits(blocks: u32, nseg: usize, sms: u32) bool {
    return blocks < sms and nseg == 1;
}

/// Minimum decode rows at which a narrow launch of `code` takes the narrow driver.
pub fn narrowFrom(code: Code) ?u32 {
    return switch (code) {
        .t3 => 4,
        .t5, .t6 => 5,
        .t3p5, .t4 => 9,
        .t2, .t2p5, .plain8 => 1,
    };
}

const narrow_card_bpns = 1330;
const narrow_merge_ns = 2300;

fn narrowKtNs(code: Code) u64 {
    return switch (code) {
        .t2 => 71,
        .t2p5 => 84,
        .t3 => 91,
        .t3p5 => 135,
        .t4 => 145,
        .plain8 => 163,
        .t5 => 165,
        .t6 => 185,
    };
}

fn narrowCost(kt: u32, nb: u32, ctas: u32, code: Code, f: u32) ?u64 {
    const kts = (kt + f - 1) / f;
    const nks = (kt + kts - 1) / kts;
    const whole = kts >= narrow_cta_kts;
    if (nb * nks > (if (whole) ctas else 2 * ctas)) return null;
    const unit = @as(u64, kts) * narrowKtNs(code) * @as(u64, if (whole) 1 else 2);
    const card = @as(u64, nb) * kt * code.words() * 128 / narrow_card_bpns;
    return @max(unit, card) + if (nks > 1) @as(u64, narrow_merge_ns) else 0;
}

/// Narrow-driver K split count minimizing narrowCost from 1..narrowSplitsMost.
pub fn narrowSplits(kt: u32, nb: u32, ctas: u32, code: Code) u32 {
    return narrowSplitsUpTo(kt, nb, ctas, code, narrowSplitsMost(kt, nb, ctas));
}

/// Narrow-driver K splits over 1..`most` splits.
pub fn narrowSplitsUpTo(kt: u32, nb: u32, ctas: u32, code: Code, most: u32) u32 {
    var best: u32 = 1;
    var best_ns: u64 = narrowCost(kt, nb, ctas, code, 1) orelse std.math.maxInt(u64);
    var f: u32 = 2;
    while (f <= most) : (f += 1) {
        const ns = narrowCost(kt, nb, ctas, code, f) orelse continue;
        if (ns < best_ns) {
            best = f;
            best_ns = ns;
        }
    }
    return best;
}

/// Upper bound on narrow-driver splits for `nb` blocks on `ctas` CTAs.
pub fn narrowSplitsMost(kt: u32, nb: u32, ctas: u32) u32 {
    return @max(1, @min(2 * ctas / nb, kt / narrow_half_kts));
}

/// plan() for the narrow driver on `ctas` CTAs.
pub fn planNarrow(segs: []Seg, code: Code, ctas: u32) Plan {
    var nb: u32 = 0;
    for (segs) |s| nb += @intCast(@divExact(s.n128, 128));
    return planNarrowSplits(segs, narrowSplits(@intCast(segs[0].kt), nb, ctas, code));
}

/// Narrow-driver segments with K split into `f` parts each.
pub fn planNarrowSplits(segs: []Seg, f: u32) Plan {
    var p: Plan = .{ .units = 0, .blocks = 0 };
    for (segs) |*s| {
        const kt: u32 = @intCast(s.kt);
        const kts = (kt + f - 1) / f;
        s.kts = @intCast(kts);
        s.nks = @intCast((kt + kts - 1) / kts);
        const b: u32 = @intCast(@divExact(s.n128, 128));
        s.unit0 = @intCast(p.units);
        s.units = @intCast(b * @as(u32, @intCast(s.nks)));
        s.b0 = @intCast(p.blocks);
        p.units += b * @as(u32, @intCast(s.nks));
        p.blocks += b;
    }
    return p;
}

/// Producer values per thread for fused row kernels (fitq_fuse).
pub fn perThread(rot_in: u32, d: u32) Error!u32 {
    if (!pow2(rot_in) or rot_in > max_rot_in or d == 0 or d % 16 != 0 or d % rot_in != 0 or d > max_k) return error.FitqShape;
    if (rot_in == 8192) return if (d == 8192) 16 else return error.FitqShape;
    if (rot_in == 4096) return if (d == 4096) 32 else 128;
    if (rot_in == 2048 and d == 2048) return 16;
    if (rot_in < 2048 and d <= 8192) return 8;
    return if (d <= 16384) 64 else 128;
}

/// Widest D served by an instance of `e` values per thread.
pub fn widest(e: u32) u32 {
    return switch (e) {
        8 => 8192,
        16 => 2048,
        32 => 4096,
        64 => 16384,
        else => max_k,
    };
}

/// Standalone producer (tf_fitq_rot) values per thread for (rot_in, D).
pub fn rotValues(rot_in: u32, d: u32) Error!u32 {
    const e = try perThread(rot_in, d);
    if (rot_in == 8192 or rot_in == 4096 or (rot_in == 2048 and d == 2048)) return e;
    if (d <= 8192 and (rot_in == 2048 or d < 4096)) return 8;
    if (rot_in < 2048 and d <= 16384) return 16;
    return e;
}

/// Widest D served by standalone tf_fitq_rot for `e` values per thread at block `bs`.
pub fn rotWidest(e: u32, bs: u32) u32 {
    if (bs == 8192 and e == 16) return 8192;
    return if (e == 16 and bs < 2048) 16384 else widest(e);
}

/// Threads per producer block: whole warps of `e` values each covering D.
pub fn rotThreads(d: u32, e: u32) u32 {
    return (d + 32 * e - 1) / (32 * e) * 32;
}

/// Dynamic shared bytes of a producer launch (fitq_rot.cuh rot_smem).
pub fn rotShared(d: u32, rot_in: u32, e: u32) u32 {
    if (rot_in == 32 * e and e >= 64) return (d / rot_in) * 32 * (e + 4) * 4;
    return if (32 * e < rot_in) rotThreads(d, e) * e * 4 else 0;
}

/// Words and bytes of spread-producer scratch (fitq_rot.cuh ROT_SPREAD_SLOTS).
pub const rot_spread_words = 64;
pub const rot_spread_bytes = decode_rows * rot_spread_words * 4;

/// Spread producer (one CTA per Hadamard block) values per thread for `rows` rows of D at `rot_in`.
pub fn rotSpread(rot_in: u32, d: u32, rows: u32) ?u32 {
    if (rows == 0 or rows > decode_rows or d % rot_in != 0 or d / rot_in > 32) return null;
    if (rot_in == 2048 and d >= 6144) return 8;
    if (rot_in == 512 and (d >= 16384 or (d >= 8192 and rows <= 8))) return 8;
    return null;
}

/// Dynamic shared bytes of a spread producer launch: one block's exchange.
pub fn rotSpreadShared(rot_in: u32, e: u32) u32 {
    return if (32 * e < rot_in) rot_in * 4 else 0;
}

test {
    _ = @import("fitq_plan_test.zig");
}
