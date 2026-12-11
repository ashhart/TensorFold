//! Shared FITQ dense projection planning rules: coalescing spans and split-K selection.
const std = @import("std");
const host = @import("fitq_plan.zig");
const fitq = @import("fitq.zig");

const Kernels = fitq.Kernels;
const Code = host.Code;
const Seg = host.Seg;

/// Maximum matrices grouped into one dense Call (each GPU launch holds at most host.seg_tab = 5 segments).
pub const most: usize = 8;
/// Decode rows at most that take wideSplit.
pub const wide_rows: u32 = 4;
/// Rows at most a launch takes a single decode kernel before switching to IMMA prompt / promptOnce.
pub const decode_chunk_rows: u32 = 4 * host.decode_rows;
/// Rows from which a launch may pre-decode weights once via Kernels.promptOnce.
pub const once_rows: u32 = 1024;
/// Maximum 128-row output blocks eligible for wideSplit / waveSplit.
pub const narrow_blocks_cap: u32 = 24;

/// A repacked FITQ matrix paired with its input sign vector (0 when rot_in == 1).
pub const Mat = struct { m: host.Matrix, isign: u64 = 0 };
/// A group of same-input dense projections into bf16 outputs; `max_rows` caps promptOnce sizing (0: kit.cap).
pub const Call = struct {
    ms: [most]Mat = undefined,
    outs: [most]u64 = undefined,
    ldo: [most]u32 = undefined,
    n: usize = 0,
    max_rows: u32 = 0,
    pub fn add(c: *Call, mat: Mat, out: u64, ldo: u32) !void {
        if (c.n == most) return error.FitqShape;
        c.ms[c.n] = mat;
        c.outs[c.n] = out;
        c.ldo[c.n] = ldo;
        c.n += 1;
    }
    pub fn of(mat: Mat, out: u64, ldo: u32) !Call {
        var c: Call = .{};
        try c.add(mat, out, ldo);
        return c;
    }
};
/// Members [at, end) of a Call's sorted order belonging to one launch (<= host.seg_tab); `produce`: run producer first.
pub const Span = struct { at: usize, end: usize, produce: bool };
fn sameInput(a: Mat, b: Mat) bool {
    return a.m.k == b.m.k and a.isign == b.isign and a.m.rot_in == b.m.rot_in;
}
fn sameLaunch(a: Mat, b: Mat) bool {
    return sameInput(a, b) and a.m.code == b.m.code;
}

fn lessMember(c: Call, i: usize, j: usize) bool {
    const a = c.ms[i];
    const b = c.ms[j];
    if (a.m.k != b.m.k) return a.m.k < b.m.k;
    if (a.isign != b.isign) return a.isign < b.isign;
    if (a.m.rot_in != b.m.rot_in) return a.m.rot_in < b.m.rot_in;
    if (a.m.code != b.m.code) return @backingInt(a.m.code) < @backingInt(b.m.code);
    return i < j;
}

/// Group `c`'s members by input group (k, isign, rot_in) then code, splitting runs longer than host.seg_tab.
pub fn spans(c: Call, order: *[most]usize, out: *[most]Span) usize {
    for (order[0..c.n], 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order[0..c.n], c, lessMember);
    var count: usize = 0;
    var at: usize = 0;
    while (at < c.n) : (count += 1) {
        const f = c.ms[order[at]];
        var end = at + 1;
        while (end < c.n and end - at < host.seg_tab and sameLaunch(f, c.ms[order[end]])) end += 1;
        out[count] = .{ .at = at, .end = end, .produce = at == 0 or !sameInput(f, c.ms[order[at - 1]]) };
        at = end;
    }
    return count;
}

pub fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Coalesced/narrow/u4v/IMMA-prompt dense dispatch.
pub fn optOn() bool {
    return true;
}

pub fn preOptOn() bool {
    return true;
}

/// Compact dense 8u/16u wave/occ decode and compact PreOnce128 prefill.
pub fn p4On() bool {
    return true;
}

/// Rows from which compact 48 KiB decode-once prefill beats on-the-fly decode.
pub fn onceCompactFits(blocks: u32, rows: u32) bool {
    return rows >= 384 and blocks >= 8;
}

/// Whether `blocks` 128-row blocks benefit from Kernels.promptOnce at `rows` rows on `sms` SMs.
pub fn onceFits(blocks: u32, rows: u32, sms: u32) bool {
    if (rows < once_rows or blocks == 0 or sms == 0) return false;
    const w256 = (@as(u64, blocks) * ((rows + 255) / 256) + sms - 1) / sms;
    const w128 = (@as(u64, blocks) * ((rows + 127) / 128) + sms - 1) / sms;
    return 3 * w256 < 2 * w128;
}

/// Narrow-driver segment for plain8 at 5..16 rows where whole-CTA splitting differs from 1..4 rows, else null.
pub fn narrowRows(seg: Seg, code: Code, sms: u32) ?Seg {
    if (code != .plain8) return null;
    const kt: u32 = @intCast(seg.kt);
    const nb: u32 = @intCast(@divExact(seg.n128, 128));
    const whole = @max(1, kt / host.narrow_cta_kts);
    var s = seg;
    _ = host.planNarrowSplits((&s)[0..1], host.narrowSplitsUpTo(kt, nb, sms, code, @min(whole, host.narrowSplitsMost(kt, nb, sms))));
    return if (s.nks == seg.nks and s.kts == seg.kts) null else s;
}

fn narrowBlocks(segs: []const Seg) u32 {
    if (segs.len != 1) return 0;
    const nb: u32 = @intCast(@divExact(segs[0].n128, 128));
    return if (nb > narrow_blocks_cap) 0 else nb;
}

/// One-wave split count for narrow single-segment launches on `ntx` decode instance (0: keep default plan).
pub fn waveSplit(k: *const Kernels, segs: []const Seg, code: Code, ntx: u32) u32 {
    const nb = narrowBlocks(segs);
    if (nb == 0) return 0;
    const sh = k.splitShape(code, ntx);
    const f = @min(sh.slots / nb, @as(u32, @intCast(segs[0].kt)) / sh.min_kts);
    return if (f > @as(u32, @intCast(segs[0].nks))) f else 0;
}

/// Forced split count for 1..4 row wideSplit on narrow single-segment launches (0: keep default plan).
pub fn wideSplit(segs: []const Seg, sms: u32) u32 {
    const nb = narrowBlocks(segs);
    if (nb == 0) return 0;
    return (2 * sms + nb - 1) / nb;
}
