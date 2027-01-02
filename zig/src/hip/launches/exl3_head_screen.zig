//! Certified-lossless LM-head screen launches: 4b+4b pack, Stage 1 screen+bounds, pick, mark, Stage 2 refine, argmax.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const exl3 = @import("exl3.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Widest K, most rows a screen launch takes, most blocks a row pick holds, and most blocks a pick ranks.
pub const most_k: usize = 4096;
pub const most_rows: usize = 32;
pub const most_hot: usize = 64;
pub const most_blocks: usize = 2048;

/// Matches HeadScreenPackArgs in head_screen_exact.hpp.
pub const PackArgs = extern struct {
    w: u64,
    svh: u64,
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
    wsq: u64,
    g: c_int,
    n_groups: c_int,
    n: c_int,
};

/// Matches HeadScreenArgs in head_screen_exact.hpp.
pub const ScreenArgs = extern struct {
    xh: u64,
    codes: u64,
    scales: u64,
    enorm: u64,
    y: u64,
    y_f32: u64,
    bmax: u64,
    bub: u64,
    xstats: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Matches HeadScreenMarkArgs in head_screen_exact.hpp.
pub const MarkArgs = extern struct {
    y: u64,
    list0: u64,
    bub4: u64,
    best_val: u64,
    need_s2: u64,
    k_req: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    m: c_int,
    n: c_int,
    hot: c_int,
};

/// Matches HeadScreenRefineArgs in head_screen_exact.hpp.
pub const RefineArgs = extern struct {
    xh: u64,
    codes2: u64,
    scales2: u64,
    enorm6: u64,
    enorm4: u64,
    xstats: u64,
    y_f32: u64,
    need_s2: u64,
    best_val: u64,
    y: u64,
    surv_list: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Device pointers of a built exact screen persistent planes and error norms.
pub const Planes = struct {
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
};

/// One EXL3 head projection targeted by load-time screen build and exact block-list rescoring.
pub const Head = struct {
    t: exl3.Trellis,
    svh: u64,
    y: u64,
    n: usize,
};

pub const Fns = struct {
    dequant: [exl3.widths.len]Function,
    pack: Function,
    /// Stage 1 4-bit screen: [1 row, up to 4 rows, up to 8 rows] (SIMT) + gfx12 FP16 WMMA (1..16, 17..32 rows).
    screen: [3]Function,
    screen_w12: Function,
    screen_w12_m32: Function,
    pick: Function,
    mark: Function,
    tp_tighten: Function,
    /// Stage 2 +4-bit refinement: [1, 4, 8, 16, 32 rows].
    refine: [5]Function,
    argmax: Function,
    argmax_pair: Function,
    tp_argmax_merge: Function,

    pub fn load(m: Module) Error!Fns {
        var dq: [exl3.widths.len]Function = undefined;
        inline for (exl3.widths, 0..) |k2, i| {
            dq[i] = try m.function(std.fmt.comptimePrint("tf_exl3_head_screen_dequant_k{d}", .{k2}));
        }
        return .{
            .dequant = dq,
            .pack = try m.function("tf_exl3_head_screen_pack"),
            .screen = .{
                try m.function("tf_exl3_head_screen_m1"),
                try m.function("tf_exl3_head_screen_m4"),
                try m.function("tf_exl3_head_screen_m8"),
            },
            .screen_w12 = try m.function("tf_exl3_head_screen_w12"),
            .screen_w12_m32 = try m.function("tf_exl3_head_screen_w12_m32"),
            .pick = try m.function("tf_exl3_head_screen_pick"),
            .mark = try m.function("tf_exl3_head_screen_mark"),
            .tp_tighten = try m.function("tf_exl3_head_screen_tp_tighten"),
            .refine = .{
                try m.function("tf_exl3_head_screen_refine_m1"),
                try m.function("tf_exl3_head_screen_refine_m4"),
                try m.function("tf_exl3_head_screen_refine_m8"),
                try m.function("tf_exl3_head_screen_refine_m16"),
                try m.function("tf_exl3_head_screen_refine_m32"),
            },
            .argmax = try m.function("tf_exl3_head_screen_argmax"),
            .argmax_pair = try m.function("tf_exl3_head_screen_argmax_pair"),
            .tp_argmax_merge = try m.function("tf_exl3_head_screen_tp_argmax_merge"),
        };
    }
};

/// Bytes of Plane 1 (4-bit) codes, Plane 2 (4-bit residual) codes, steps, and per-column error norms for [k, n].
pub fn code4Bytes(k: usize, n: usize) usize {
    return (k / 32) * n * 16;
}
pub fn scaleBytes(k: usize, n: usize) usize {
    return (k / 128) * n * 2;
}
pub fn enormBytes(n: usize) usize {
    return n * 4;
}
pub fn wsqBytes(n: usize) usize {
    return 3 * n * 4;
}
pub fn bub4Bytes(rows: usize, n: usize) usize {
    return rows * (n / 128) * 4 * 4;
}
pub fn xstatsBytes(rows: usize, k: usize) usize {
    return rows * (1 + k / 32) * 4;
}

/// Whether a [k, n] head takes a screen.
pub fn fits(k: usize, n: usize) bool {
    return k > 0 and k % 128 == 0 and k <= most_k and n > 0 and n % 128 == 0 and n / 128 <= most_blocks and n <= std.math.maxInt(c_int);
}

/// Whether a screen launch takes `rows` rows of a [k, n] head.
pub fn takes(rows: usize, k: usize, n: usize) bool {
    return rows > 0 and rows <= most_rows and fits(k, n) and (rows <= 4 or (k / 128) % 2 == 0);
}

/// Pack K-group `g` of w [128, n] fp32 into Plane 1 (4-bit) + Plane 2 (4-bit residual) and update error norms.
pub fn pack(l: *const Launcher, a: PackArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.n <= 0 or @mod(a.n, 128) != 0) return invalid("exl3 head screen pack");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3.screen.pack, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Direct 1-pass dequant+FWHT of K-group `g` into w [128, n] fp32 (0-ULP match to linear(eye, ones_svh)).
pub fn dequant(l: *const Launcher, t: exl3.Trellis, w: u64, g: usize, n: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const wi = exl3.widthIndex(t.halves) orelse return invalid("exl3 head screen dequant width");
    if (n == 0 or n % 128 != 0 or n > std.math.maxInt(c_int)) return invalid("exl3 head screen dequant shape");
    var args: Args = .{};
    try args.add(t.words);
    try args.add(@as(c_longlong, @intCast(t.stride_k)));
    try args.add(@as(c_longlong, @intCast(t.stride_nb)));
    try args.add(w);
    try args.add(@as(c_int, @intCast(g)));
    try args.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.screen.dequant[wi], dim(n / 128, 8, 1), dim(32, 1, 1), 0, s, &args);
}

/// Build a trellis head 4b+4b planes and certified L2 residual bounds via 1-pass dequant without an identity matrix.
pub fn buildDirect(l: *const Launcher, w: u64, wsq: u64, head: Head, p: Planes, k: usize, s: S) Error!void {
    const n = head.n;
    if (!fits(k, n)) return invalid("exl3 head screen build");
    const ng = k / 128;
    for (0..ng) |g| {
        try dequant(l, head.t, w, g, n, s);
        try pack(l, .{
            .w = w,
            .svh = head.svh,
            .codes4 = p.codes4,
            .scales4 = p.scales4,
            .codes2 = p.codes2,
            .scales2 = p.scales2,
            .enorm4 = p.enorm4,
            .enorm6 = p.enorm6,
            .wsq = wsq,
            .g = @intCast(g),
            .n_groups = @intCast(ng),
            .n = @intCast(n),
        }, s);
    }
}

/// Build a trellis head 4b+4b planes and certified L2 residual bounds (delegates to direct 1-pass dequant).
pub fn build(l: *const Launcher, _: u64, w: u64, wsq: u64, _: u64, head: Head, p: Planes, k: usize, s: S) Error!void {
    return buildDirect(l, w, wsq, head, p, k, s);
}

/// Stage 1 4-bit screen: SIMT for M <= 4, gfx12 FP16 WMMA for M = 5..32.
pub fn screen(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (a.m > 4) return screenW12(l, a, s);
    return screenSimt(l, a, s);
}

/// Stage 1 (gfx12 FP16 WMMA variant): v_wmma_f32_16x16x16_f16 over codes4, batch-invariant across M=1..32.
pub fn screenW12(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.k <= 0 or a.n <= 0) return invalid("exl3 head screen shape");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = if (rows > 16) l.exl3.screen.screen_w12_m32 else l.exl3.screen.screen_w12;
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Stage 1 SIMT 4-bit screen (M <= 8).
pub fn screenSimt(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.k <= 0 or a.n <= 0) return invalid("exl3 head screen shape");
    const rows: usize = @intCast(a.m);
    if (rows > 8 or !takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.screen.screen[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Each row `hot` best blocks of bmax [rows, nb] into list [rows, hot].
pub fn pick(l: *const Launcher, bmax: u64, list: u64, rows: usize, nb: usize, hot: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (rows == 0 or rows > most_rows or nb == 0 or nb > most_blocks or hot == 0 or hot > most_hot) return invalid("exl3 head screen pick");
    var a: Args = .{};
    try a.add(bmax);
    try a.add(list);
    try a.add(@as(c_int, @intCast(nb)));
    try a.add(@as(c_int, @intCast(hot)));
    try l.go(l.exl3.screen.pick, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Find exact best_val per row over rescored list0 and mark non-done waves needing Stage 2 refinement.
pub fn mark(l: *const Launcher, a: MarkArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.m > most_rows or a.n <= 0 or @mod(a.n, 128) != 0 or @divExact(a.n, 128) > most_blocks or a.hot <= 0 or a.hot > most_hot) {
        return invalid("exl3 head screen mark");
    }
    var args: Args = .{};
    try args.add(a);
    const grid_x: usize = if (a.flags != 0) 32 else 1;
    try l.go(l.exl3.screen.mark, dim(grid_x, 1, 1), dim(512, 1, 1), 0, s, &args);
}

/// Stage 2: refine only waves flagged in need_s2 using Plane 2 (+4-bit residual), writing surv_list[b] = b or -1.
pub fn refine(l: *const Launcher, a: RefineArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.k <= 0 or a.n <= 0) return invalid("exl3 head screen refine");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen refine");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.screen.refine[if (rows == 1) 0 else if (rows <= 4) 1 else if (rows <= 8) 2 else if (rows <= 16) 3 else 4];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Exact EXL3 linear restricted to the `blocks` 128-column blocks named at `list` (entries < 0 skipped).
pub fn project(l: *const Launcher, xh: u64, head: Head, y_kind: c_int, rows: usize, k: usize, list: u64, blocks: usize, s: S) Error!void {
    return exl3.linearList(l, xh, head.t, head.svh, head.y, y_kind, rows, k, head.n, list, blocks, s);
}

/// Fast 1-launch exact argmax over the rescored blocks (`list0` + non-negative `surv_list`).
pub fn argmax(l: *const Launcher, y: u64, list0: u64, surv_list: u64, y_kind: c_int, rows: usize, vocab: usize, hot: usize, out: u64, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or vocab == 0 or vocab % 128 != 0 or vocab / 128 > most_blocks or hot == 0) return invalid("exl3 head_screen_argmax");
    var args: Args = .{};
    try args.add(y);
    try args.add(list0);
    try args.add(surv_list);
    try args.add(y_kind);
    try args.add(@as(c_int, @intCast(vocab)));
    try args.add(@as(c_int, @intCast(vocab / 128)));
    try args.add(@as(c_int, @intCast(hot)));
    try args.add(out);
    try l.go(l.exl3.screen.argmax, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &args);
}

/// Tighten per-row `best_val` across all gathered ranks and recompute local `need_s2` before Stage 2 refine.
pub fn tpTighten(l: *const Launcher, gathered_best: u64, bub4: u64, list0: u64, best_val: u64, need_s2: u64, rows: usize, nb: usize, hot: usize, world: usize, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or rows > most_rows or nb == 0 or nb > most_blocks or hot == 0 or hot > most_hot or world == 0) {
        return invalid("exl3 head_screen_tp_tighten");
    }
    var args: Args = .{};
    try args.add(gathered_best);
    try args.add(bub4);
    try args.add(list0);
    try args.add(best_val);
    try args.add(need_s2);
    try args.add(@as(c_int, @intCast(rows)));
    try args.add(@as(c_int, @intCast(nb)));
    try args.add(@as(c_int, @intCast(hot)));
    try args.add(@as(c_int, @intCast(world)));
    try l.go(l.exl3.screen.tp_tighten, dim(1, 1, 1), dim(512, 1, 1), 0, s, &args);
}

/// Local exact screened argmax writing `(float_bits(val), vocab_offset + local_idx)` pairs for multi-rank merge.
pub fn argmaxPair(l: *const Launcher, y: u64, list0: u64, surv_list: u64, y_kind: c_int, rows: usize, vocab: usize, hot: usize, vocab_offset: usize, out_pairs: u64, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or vocab == 0 or vocab % 128 != 0 or vocab / 128 > most_blocks or hot == 0) return invalid("exl3 head_screen_argmax_pair");
    var args: Args = .{};
    try args.add(y);
    try args.add(list0);
    try args.add(surv_list);
    try args.add(y_kind);
    try args.add(@as(c_int, @intCast(vocab)));
    try args.add(@as(c_int, @intCast(vocab / 128)));
    try args.add(@as(c_int, @intCast(hot)));
    try args.add(@as(c_int, @intCast(vocab_offset)));
    try args.add(out_pairs);
    try l.go(l.exl3.screen.argmax_pair, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &args);
}

/// Merge gathered per-rank `(val, global_idx)` pairs into exact global argmax token ids.
pub fn tpArgmaxMerge(l: *const Launcher, gathered_pairs: u64, rows: usize, world: usize, out: u64, s: S) Error!void {
    if (!l.dense.wmma12 or rows == 0 or world == 0) return invalid("exl3 head_screen_tp_argmax_merge");
    var args: Args = .{};
    try args.add(gathered_pairs);
    try args.add(@as(c_int, @intCast(rows)));
    try args.add(@as(c_int, @intCast(world)));
    try args.add(out);
    try l.go(l.exl3.screen.tp_argmax_merge, dim(1, 1, 1), dim(32, 1, 1), 0, s, &args);
}

test "exl3 head screen: argument structs match the kernel layouts and shapes validate" {
    try std.testing.expectEqual(@as(usize, 9 * 8 + 4 * 4), @sizeOf(PackArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 4 * 4), @sizeOf(ScreenArgs));
    try std.testing.expectEqual(@as(usize, 7 * 8 + 4 * 4), @sizeOf(MarkArgs));
    try std.testing.expectEqual(@as(usize, 11 * 8 + 4 * 4), @sizeOf(RefineArgs));
    try std.testing.expect(fits(2048, 248320) and takes(8, 2048, 248320) and !takes(8, 1152, 1024) and takes(4, 1152, 1024));
    try std.testing.expect(takes(32, 2048, 248320) and !takes(33, 2048, 248320));
    try std.testing.expect(!fits(2048, 248320 + 64) and !fits(8192, 1024) and !fits(2048, 128 * 2049));
    try std.testing.expectEqual(@as(usize, 2048 / 32 * 248320 * 16), code4Bytes(2048, 248320));
    try std.testing.expectEqual(@as(usize, 2048 / 128 * 248320 * 2), scaleBytes(2048, 248320));
    try std.testing.expectEqual(@as(usize, 248320 * 4), enormBytes(248320));
    try std.testing.expectEqual(@as(usize, 3 * 248320 * 4), wsqBytes(248320));
    try std.testing.expectEqual(@as(usize, 8 * (248320 / 128) * 16), bub4Bytes(8, 248320));
    try std.testing.expectEqual(@as(usize, 8 * (1 + 2048 / 32) * 4), xstatsBytes(8, 2048));
}
