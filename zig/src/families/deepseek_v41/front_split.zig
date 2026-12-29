//! TF_DSV41_FRONT_SPLIT: two ranks share what both compute alike before the attention, and mHC's sums by output.

const std = @import("std");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const Arg = calls.Arg;
const E = block.Emitter;

/// The combined mhc_wkv mode leaves wq_a whole and gathers KV on the store stream.
pub const Mode = enum(u8) { off, probe, mhc, wkv, all, mhc_wkv };

/// Set once at startup (serve_knobs_apply.zig), after both ranks agreed; outside block.Options, which names sessions.
pub var mode: Mode = .off;

/// Rows a split window holds at most; wider ones run whole.
pub const rows_max: i64 = 16;
/// Bytes a row the coefficients take behind an exchange: rank 0's comb [16], rank 1's pre [4] and post [4], fp32.
pub const tail_bytes: i64 = 64;

pub fn read() !Mode {
    return @fromBackingInt(@intCast(try @import("sys").environment.read(u8, "TF_DSV41_FRONT_SPLIT", 0)));
}

/// What a decode window's emission carries between its sites.
pub const State = struct {
    /// a decode window of at most `rows_max` rows whose settings allow the split
    on: bool = false,
    /// the layer's FFN site may leave its coefficients behind the MoE exchange (no Engram block reads them next)
    ffn: bool = false,
    /// the receive buffer that holds the current coefficients behind its rows; null: "w.c<i>"
    from: ?[]const u8 = null,
};

/// Why this configuration cannot split; null: it can.
pub fn problem(cfg: *const @import("config.zig").Config, o: block.Options) ?[]const u8 {
    if (o.world != 2) return "it needs exactly two ranks";
    if (o.format != .exl3) return "it needs the EXL3 checkpoint";
    if (!o.r1 or !o.kv_norm_store or cfg.head_dim != 512) return "it needs TF_DSV41_R1=1 and TF_DSV41_KV_NORM_STORE=1";
    if (!o.mhc_defer or o.mhc_defer_hold or o.coef_late) return "it needs TF_DSV41_MHC_DEFER=1 without _DEFER_AT and _COEF_LATE";
    if (o.front_stage) return "a front stage hands its coefficients on";
    if ((cfg.q_lora + cfg.head_dim) % 256 != 0) return "the projections' blocks do not halve";
    return null;
}

/// The state a decode window over `cfg` starts with.
pub fn begin(e: *const E) State {
    return .{ .on = mode != .off and e.n <= rows_max and !e.o.trace and problem(e.cfg, e.o) == null };
}

fn takes(m: Mode) bool {
    return mode == m or mode == .all or (mode == .mhc_wkv and (m == .mhc or m == .wkv));
}

/// `wkv` is shared and `wq_a` stays whole: the halves are gathered beside the attention, on the store's stream.
fn kvOnly() bool {
    return mode == .wkv or mode == .mhc_wkv;
}

/// Layer `L` computes only this rank's blocks of `wkv` (and with `all` of `wq_a`).
pub fn splits(e: *const E, L: u32) bool {
    if (!takes(.wkv)) return false;
    return projections(e, L) and (mode == .all or !indexer(e, L));
}

fn indexer(e: *const E, L: u32) bool {
    const md = e.cfg.mode(L);
    return md == .full or md == .reindex;
}

/// Both projections are trellises, and no reader of the query rows needs them packed.
fn projections(e: *const E, L: u32) bool {
    if (!e.cfg.isBackbone(L) or problem(e.cfg, e.o) != null) return false;
    var nb: [3][48]u8 = undefined;
    for ([_][]const u8{ "wq_a", "wkv", "ix_wq_b" }, 0..) |name, i| {
        const w = std.fmt.bufPrint(&nb[i], "L{d}.attn.{s}", .{ L, name }) catch return false;
        if (e.w.plain(w)) return false;
    }
    return true;
}

/// This rank's part of the front: columns [lo, hi) of wq_a's and wkv's outputs laid side by side.
fn owned(e: *const E) [2]i64 {
    const q: i64 = e.cfg.q_lora;
    const all = q + e.cfg.head_dim;
    const r: i64 = e.o.rank;
    if (kvOnly()) return .{ q + r * @divExact(e.cfg.head_dim, 2), q + (r + 1) * @divExact(e.cfg.head_dim, 2) };
    return .{ r * @divExact(all, 2), (r + 1) * @divExact(all, 2) };
}

/// Columns a rank adds to the front's exchange.
fn shared(e: *const E) i64 {
    return @divExact(if (kvOnly()) @as(i64, e.cfg.head_dim) else @as(i64, e.cfg.q_lora) + e.cfg.head_dim, 2);
}

/// Projection `i` (0: wq_a, 1: wkv) of the front: the columns of its output this rank computes.
pub fn columns(e: *const E, i: usize) [2]i64 {
    const at: i64 = if (i == 0) 0 else e.cfg.q_lora;
    const n: i64 = if (i == 0) e.cfg.q_lora else e.cfg.head_dim;
    if (kvOnly() and i == 0) return .{ 0, n };
    const o = owned(e);
    return .{ @max(0, @min(n, o[0] - at)), @max(0, @min(n, o[1] - at)) };
}

pub const Front = struct { qa: Arg, kv: Arg, late: bool = false };

/// The x group `ps` (wq_a, wkv): whole, or this rank's blocks at the whole group's K split, then the exchange.
pub fn front(e: *E, L: u32, ps: []const E.Proj, qa: Arg, kv: Arg) !Front {
    if (!e.fs.on or !splits(e, L) or ps.len != 2) {
        try e.fused("x", ps);
        if (e.fs.on and mode == .probe and projections(e, L)) try gather(e, try e.buf("L.fs.probe", .{}, .bf16, &.{ e.n, 2 * shared(e) }));
        return .{ .qa = qa, .kv = kv };
    }
    const c = shared(e);
    const part = try e.buf("L.fs.part", .{}, .bf16, &.{ e.n, c });
    var own: [2]E.Proj = undefined;
    var n: usize = 0;
    for (ps, 0..) |p, i| {
        const cols = columns(e, i);
        if (cols[1] <= cols[0]) continue;
        own[n] = p;
        own[n].n = @intCast(cols[1] - cols[0]);
        own[n].lo = @intCast(cols[0]);
        own[n].split = @import("dsv41_kernels").dense.plan(p.k, p.n);
        if (mode == .all or i == 1) {
            const at: i64 = if (i == 0) 0 else e.cfg.q_lora;
            own[n].y = part;
            own[n].col = @intCast(at + cols[0] - owned(e)[0]);
        }
        n += 1;
    }
    try e.fused("x", own[0..n]);
    if (kvOnly()) return .{ .qa = qa, .kv = kv, .late = true };
    const w = 2 * c;
    const out = try e.buf("L.fs.x", .{}, .bf16, &.{ e.n, w });
    try gather(e, out);
    return .{
        .qa = try e.view(out.t.role, .bf16, &.{ e.n, e.cfg.q_lora }, &.{ w, 1 }, 0),
        .kv = try e.view(out.t.role, .bf16, &.{ e.n, e.cfg.head_dim }, &.{ w, 1 }, 2 * @as(i64, e.cfg.q_lora)),
    };
}

/// Every rank's part gathered, then put in column order into `out`.
pub fn gather(e: *E, out: Arg) !void {
    const c = shared(e);
    try e.glue("front_gather", &.{
        try e.buf("L.fs.part", .{}, .bf16, &.{ e.n, c }),
        try e.buf("L.fs.recv", .{}, .bf16, &.{ e.o.world, e.n, c }),
        out,
    });
}

/// The runner's side of `gather`: one all-gather and the copy into rows.
pub fn runGather(comm: anytype, k: anytype, stream: anytype, addrs: [3]u64, rows: usize, cols: usize) !void {
    const W: usize = comm.world();
    try comm.allGather(addrs[0], addrs[1], rows * cols, .bf16, stream);
    try k.gatherCols(addrs[1], W, rows, cols, addrs[2]);
}

// mHC by output ------------------------------------------------------------------------------------------------------

/// The kernel part of a boundary site this rank runs (1: mixing outputs, 2: pre and post); 0: the whole site.
pub fn mhcPart(e: *const E, attn: bool, boundary: bool) i64 {
    if (!e.fs.on or !takes(.mhc) or !boundary or !(attn or e.fs.ffn)) return 0;
    return 1 + @as(i64, e.o.rank);
}

fn floats(e: *E, role: []const u8, cols: i64, at: i64) !Arg {
    return e.view(.{ .buf = role }, .f32, &.{ e.n, cols }, &.{ cols, 1 }, at);
}

/// Where a split site's coefficients (pre, post, comb) go: its own behind the send rows, the rest where none reads.
pub fn sent(e: *E, attn: bool, spare: [3]Arg) ![3]Arg {
    const role = if (attn) "L.part" else "L.moe";
    const at = 2 * e.n * @as(i64, e.cfg.hidden);
    if (e.o.rank == 0) return .{ spare[0], spare[1], try floats(e, role, 16, at) };
    return .{ try floats(e, role, 4, at), try floats(e, role, 4, at + 16 * e.n), spare[2] };
}

/// The coefficients (pre, post, comb) in receive buffer `role`, each behind its owner's rows.
pub fn received(e: *E, role: []const u8) ![3]Arg {
    const rows = 2 * e.n * @as(i64, e.cfg.hidden);
    const second = rows + tail_bytes * e.n + rows;
    return .{ try floats(e, role, 4, second), try floats(e, role, 4, second + 16 * e.n), try floats(e, role, 16, rows) };
}

/// The gathered partials [W, n, D] of `role`; behind each rank's rows its coefficients when a split site sent them.
pub fn partials(e: *E, role: []const u8) !Arg {
    const D: i64 = e.cfg.hidden;
    const from = e.fs.from orelse return e.buf("{s}", .{role}, .bf16, &.{ e.o.world, e.n, D });
    if (!std.mem.eql(u8, from, role)) return error.BadSplit;
    return e.view(.{ .buf = role }, .bf16, &.{ e.o.world, e.n, D }, &.{ e.n * (D + tail_bytes / 2), D, 1 }, 0);
}

/// The arguments of the exchange of "L.<send>" into `role`: with a split site before it, joined and with its tail.
pub fn exchange(e: *E, send: []const u8, role: []const u8) ![2]Arg {
    var cols: i64 = e.cfg.hidden;
    if (e.fs.from) |from| {
        if (!std.mem.eql(u8, from, role)) return error.BadSplit;
        @import("block_moe.zig").awaitCoefs(e);
        cols += tail_bytes / 2;
    }
    return .{ try e.buf("{s}", .{send}, .bf16, &.{ e.n, cols }), try e.buf("{s}", .{role}, .bf16, &.{ e.o.world, e.n, cols }) };
}

/// What decides, window by window, whether a site splits: ranks that differ here would send exchanges of two sizes.
const decides = [_][:0]const u8{
    "TF_DSV41_R1",                "TF_DSV41_KV_NORM_STORE",  "TF_DSV41_MHC_DEFER",      "TF_DSV41_MHC_DEFER_AT",
    "TF_DSV41_MHC_DEFER_AT_ROWS", "TF_DSV41_COEF_LATE",      "TF_DSV41_MHC_PROJ_DEFER", "TF_DSV41_MHC_PROJ_MIN_ROWS",
    "TF_DSV41_MHC_PFDEC",         "TF_DSV41_MHC_SITE_ROWS",  "TF_DSV41_MHC_TAIL",       "TF_DSV41_RMS_FOLD",
    "TF_DSV41_BRANCHES",          "TF_DSV41_BRANCHES_ROWS",  "TF_DSV41_FLOAT_LINEAR",   "TF_DSV41_LAYER_HASH",
    "TF_DSV41_KV_SPLIT",          "TF_DSV41_KV_SPLIT_EARLY",
};

/// A boot frame of those settings' texts (unset is not empty), which both ranks compare while the split is on.
pub fn settingsWire(get: *const fn ([:0]const u8) ?[]const u8) [2]i64 {
    var h = std.hash.Wyhash.init(750);
    for (decides) |name| {
        const v = get(name);
        h.update(if (v == null) "-" else "=");
        h.update(v orelse "");
        h.update("\x00");
    }
    return .{ 0x44535634_53504c54, @bitCast(h.final()) };
}

/// Logs what the setting does here, or why the windows stay whole; the setting is refused with no reason to stay whole.
pub fn install(cfg: *const @import("config.zig").Config, o: block.Options, rank: u32) !void {
    mode = try read();
    if (mode == .off or rank != 0 or @import("builtin").is_test) return;
    const log = std.log.scoped(.dsv41);
    if (problem(cfg, o)) |why| return log.warn("front split: TF_DSV41_FRONT_SPLIT={t} has no effect, {s}", .{ mode, why });
    log.info("front split: {t}, windows of up to {d} rows, wider ones whole; the compressor stays whole on both ranks", .{ mode, rows_max });
}

/// The whole windows' roles beside the split ones': a rank's own blocks alone would size a form too small.
pub fn planWhole(f: anytype, p: anytype, buckets: []const u32) !void {
    if (mode == .off or problem(f.cfg, f.opts) != null) return;
    const now = mode;
    mode = .off;
    defer mode = now;
    const a = f.arena.allocator();
    for (buckets) |n| if (n <= rows_max) try p.add(try block.emit(a, f.cfg, f.widths, f.opts, try f.backbone(a), n, f.opts.limit - n, true));
}

pub const Proj = struct {
    w: []const u8,
    x: Arg,
    y: Arg,
    col: usize = 0,
    k: usize,
    n: usize,
    /// the first of the `n` columns in the whole projection (a part of one: whole 128-column blocks)
    lo: usize = 0,
    /// the K split and warps of the whole group a part belongs to
    split: ?[2]usize = null,
};
