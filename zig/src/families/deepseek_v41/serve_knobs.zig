//! The served engine knobs the Zig engine reads under their shared names; every rank reads the same environment.
const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel

const Config = @import("config.zig").Config;
const knob_types = @import("knob_types.zig");
const PfDense = knob_types.PfDense;

pub const Error = error{BadTable};

/// Reads one setting; null when unset or empty (the environment in `env`, a fixture in tests).
pub const Get = *const fn ([]const u8) ?[]const u8;

/// TF_DSV41_PF_DENSE (off | fused; 0 / no / false = off): the fused path's settings, null when off.
pub fn pfDense(a: std.mem.Allocator, io: std.Io, get: Get) !?*const PfDense {
    return pfDenseWithDefault(a, io, get, false);
}

/// Default-on fused dense prefill on EXL3 packs; release FP8 keeps it off unless explicitly set (then refused).
pub fn pfDenseFor(a: std.mem.Allocator, io: std.Io, get: Get, format: @import("config.zig").Format) !?*const PfDense {
    return pfDenseWithDefault(a, io, get, format != .release_fp8);
}

fn pfDenseWithDefault(a: std.mem.Allocator, io: std.Io, get: Get, default_on: bool) !?*const PfDense {
    if (!try @import("sys").environment.value(bool, "TF_DSV41_PF_DENSE", get("TF_DSV41_PF_DENSE"), default_on)) return null;
    const p = try a.create(PfDense);
    errdefer a.destroy(p);
    p.* = .{ .override = if (get("TF_DSV41_PF_DENSE_CFG")) |raw| try PfDense.parseOverride(raw) else null };
    if (try @import("sys").environment.path("TF_DSV41_PF_DENSE_TABLE", get("TF_DSV41_PF_DENSE_TABLE"))) |path| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)) catch |e| {
            if (!quiet) std.log.warn("TF_DSV41_PF_DENSE_TABLE={s}: {t}", .{ path, e });
            return e;
        };
        p.entries = PfDense.parseTable(a, bytes) catch |e| {
            if (!quiet) std.log.warn("TF_DSV41_PF_DENSE_TABLE={s}: not a pfdense tuning table ({t})", .{ path, e });
            return e;
        };
    }
    return p;
}

/// pf4k.TARGET: the only prefill segment above 3,840 rows (requires RING=8192 AOT cubins).
pub const pf4k_rows: u32 = 4096;
/// Largest 16-aligned wide encoder segment keeping RING=4096 (0 new Triton AOT cubins, exact 48-SM pfdense waves).
pub const wide_rows: u32 = 3840;

/// TF_DSV41_PF_4K ("0" or "1"): 4,096-row prefill segments, refused without TF_DSV41_PF_4K_MEMORY_OK=1.
pub fn pf4k(get: Get) !bool {
    if (!try @import("sys").environment.value(bool, "TF_DSV41_PF_4K", get("TF_DSV41_PF_4K"), false)) return false;
    if (!try @import("sys").environment.value(bool, "TF_DSV41_PF_4K_MEMORY_OK", get("TF_DSV41_PF_4K_MEMORY_OK"), false)) {
        if (!quiet) std.log.warn("TF_DSV41_PF_4K=1 requires TF_DSV41_PF_4K_MEMORY_OK=1", .{});
        return error.InvalidEnvironment;
    }
    return true;
}

/// A prompt segment's rows: min(TF_DSV41_PREFILL_CHUNK, _ROWS) on the 16-row grid, 32-2,048; 4,096 under PF_4K.
pub fn prefillRows(get: Get) !?u32 {
    const big = try pf4k(get);
    var rows: ?u32 = null;
    for ([_][:0]const u8{ "TF_DSV41_PREFILL_CHUNK", "TF_DSV41_PREFILL_ROWS" }) |name| {
        const v = (try @import("sys").environment.value(?u64, name, get(name), null)) orelse continue;
        if ((big and v != pf4k_rows) or v < 32 or (v > 3840 and !big) or v % 16 != 0) {
            if (!quiet) std.log.warn("{s}={d}: expected multiples of 16 in 32..3840, or exactly 4096 with TF_DSV41_PF_4K=1", .{ name, v });
            return error.InvalidEnvironment;
        }
        rows = if (rows) |r| @min(r, @as(u32, @intCast(v))) else @intCast(v);
    }
    return if (big) pf4k_rows else rows;
}

/// TF_DSV41_PF_OVERLAP (unset / 0 / 1: off): a prefill segment's two exchanges a layer in this many row pieces (2-8).
pub fn pfOverlap(get: Get) !i64 {
    const v = try @import("sys").environment.value(i64, "TF_DSV41_PF_OVERLAP", get("TF_DSV41_PF_OVERLAP"), 0);
    return if (v < 2) 0 else v;
}

/// TF_DSV41_MHC_SITE_ROWS (unset / 0 off, else 256-4,096, a multiple of 16): a prefill boundary site's rows a piece.
pub fn mhcSiteRows(get: Get) !i64 {
    return @import("sys").environment.value(i64, "TF_DSV41_MHC_SITE_ROWS", get("TF_DSV41_MHC_SITE_ROWS"), 0);
}

/// TF_DSV41_GM_GU2 (0 / 1, with TF_DSV41_GM_V2=1): wide segment routed gate / up at x3gm's 128-member tile.
pub fn gmGu2(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_GM_GU2", get("TF_DSV41_GM_GU2"), false);
}

/// Served default: enable 128-member GU2 for wide segments when x3gm v2 (.one) is active; explicit env wins.
pub fn gmGu2For(get: Get, gm_v2: knob_types.GmMode) !bool {
    if (get("TF_DSV41_GM_GU2") != null) return gmGu2(get);
    return gm_v2 == .one;
}

/// Wide transient encoder workspace rows: 4,096 under explicit PF_4K=1, 3,840 auto for cone/replay, 0 on opt-out.
pub fn widePrefillRows(
    get: Get,
    format: @import("config.zig").Format,
    gm_v2: knob_types.GmMode,
    mode: PrefillMode,
    pf4k_on: bool,
    explicit_rows: ?u32,
) u32 {
    if (pf4k_on) return pf4k_rows;
    if (get("TF_DSV41_PF_4K") != null or explicit_rows != null) return 0;
    if ((mode == .cone or mode == .replay) and (format == .release_fp8 or gm_v2 != .off)) return wide_rows;
    return 0;
}

/// TF_DSV41_PF_OVERLAP_SITE (0 / 1, with PF_OVERLAP >= 2): every exchange piece forked, the next site in pieces.
pub fn pfOverlapSite(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PF_OVERLAP_SITE", get("TF_DSV41_PF_OVERLAP_SITE"), false);
}

/// TF_DSV41_PF_TBO (ours; 0 / 1, default 0): CED encoder segments two at a time on two streams (block_prefill.emitTbo).
pub fn pfTbo(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PF_TBO", get("TF_DSV41_PF_TBO"), false);
}

/// TF_DSV41_PF_TBO_GM_SMS (under TF_DSV41_PF_TBO): the SMs x3gm's persistent grid covers at most, 8-48; 0: every SM.
pub const tbo_gm_sms: u32 = 0;
pub fn pfTboGmSms(get: Get) !u32 {
    return @import("sys").environment.value(u32, "TF_DSV41_PF_TBO_GM_SMS", get("TF_DSV41_PF_TBO_GM_SMS"), tbo_gm_sms);
}

/// TF_DSV41_STREAM_RB (unset / 0 off, 1, 2 or 4): the stream top-k's twin: 1 `_stream_pf`, 2 / 4 `_stream_rb<N>`.
pub fn streamRb(get: Get) !i64 {
    return @import("sys").environment.value(i64, "TF_DSV41_STREAM_RB", get("TF_DSV41_STREAM_RB"), 0);
}

/// TF_DSV41_INDEX_BOUND (0 by default): decode windows' dense index scores as `_scores_b` (block.Options.index_bound).
pub fn indexBound(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_INDEX_BOUND", get("TF_DSV41_INDEX_BOUND"), false);
}

/// TF_DSV41_INDEX_TP_SHARD (default 1 on TP > 1): shard streamed index top-k across TP ranks, then all-gather.
pub fn indexTpShardFor(get: Get, world: u32) !bool {
    const on = try @import("sys").environment.value(bool, "TF_DSV41_INDEX_TP_SHARD", get("TF_DSV41_INDEX_TP_SHARD"), true);
    return world > 1 and on;
}

/// TF_DSV41_PREFETCH_AHEAD (raw parser; unset -> false).
pub fn prefetchAhead(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PREFETCH_AHEAD", get("TF_DSV41_PREFETCH_AHEAD"), false);
}

/// Served prefill default: overlap next prompt segment's Engram reads unless TF_DSV41_PREFETCH_AHEAD=0.
pub fn prefetchAheadDefault(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PREFETCH_AHEAD", get("TF_DSV41_PREFETCH_AHEAD"), true);
}

/// TF_DSV41_KV_NORM_STORE=1: KV-only RMS + SWA RoPE/FP8 store, default off.
pub fn kvNormStore(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_KV_NORM_STORE", get("TF_DSV41_KV_NORM_STORE"), false);
}

/// TF_DSV41_FLOAT_LINEAR=1: a projection a pack keeps as a float matrix alone is planned and run as one; default off.
pub fn floatLinear(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_FLOAT_LINEAR", get("TF_DSV41_FLOAT_LINEAR"), false);
}

/// TF_DSV41_ROUTER_GROUP_ROT=1: histogram grouping + input rotation, default off.
pub fn routerGroupRot(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_ROUTER_GROUP_ROT", get("TF_DSV41_ROUTER_GROUP_ROT"), false);
}

/// TF_DSV41_X3LD_EPI (unset / 0 off, 1 on, else refused): the decode MoE's expert epilogues in x3ld's tail.
pub fn x3ldEpi(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_X3LD_EPI", get("TF_DSV41_X3LD_EPI"), false);
}

/// TF_DSV41_CUDA_FUSE_DEC (0 / unset off, 1 on): opt-in native CUDA Engram _fuse_dec epilogue.
pub fn cudaFuseDec(get: Get) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_CUDA_FUSE_DEC", get("TF_DSV41_CUDA_FUSE_DEC"), false);
}

/// Keep losslessly packed copies of router gates (bit 0) or mHC mixers (bit 1).
pub fn pack12(get: Get) !u2 {
    return @intCast(try @import("sys").environment.value(u32, "TF_DSV41_PACK12", get("TF_DSV41_PACK12"), 0));
}

/// The decode R1 set (ATTN_SPLIT=4 and seven switches at 1), or TF_DSV41_R1 (wins): R1 runs whole or not at all.
pub fn r1(get: Get) !bool {
    if (get("TF_DSV41_R1")) |v| return @import("sys").environment.value(bool, "TF_DSV41_R1", v, false);
    const names = [_][]const u8{ "TF_DSV41_ATTN_SPLIT", "TF_DSV41_ATTN_ROPE", "TF_DSV41_MHC_TAIL", "TF_DSV41_MHC_DEFER", "TF_DSV41_MOE_BF16", "TF_DSV41_PRUNE_KIT", "TF_DSV41_RG_PRUNE", "TF_DSV41_RMS_FOLD" };
    var set: usize = 0;
    var served: usize = 0;
    for (names, 0..) |n, i| if (get(n)) |raw| {
        set += 1;
        if (std.mem.eql(u8, std.mem.trim(u8, raw, " "), if (i == 0) "4" else "1")) served += 1;
    };
    if (served == names.len) return true;
    if (set > 0) if (!quiet) std.log.warn("decode R1: {d} of its {d} Python knobs at the reference's values; Zig runs R1 whole (TF_DSV41_R1=1, or all of ATTN_SPLIT=4 ATTN_ROPE MHC_TAIL MHC_DEFER MOE_BF16 PRUNE_KIT RG_PRUNE RMS_FOLD = 1) or not at all: off", .{ served, names.len });
    return false;
}

/// TF_DSV41_MHC_PFDEC: unset / 0 off, else the fewest rows (1-64) a window's mixing mHC sites take mhc_pf at.
pub fn mhcPfRows(get: Get) !i64 {
    return @import("sys").environment.value(i64, "TF_DSV41_MHC_PFDEC", get("TF_DSV41_MHC_PFDEC"), 0);
}

/// TF_DSV41_INDEX_BUDGET_MIB (1-4,096): the indexer's scores and sort keys a launch; prefill row blocks follow it.
pub fn indexBudget(get: Get) !?i64 {
    const v = (try @import("sys").environment.value(?i64, "TF_DSV41_INDEX_BUDGET_MIB", get("TF_DSV41_INDEX_BUDGET_MIB"), null)) orelse return null;
    return v << 20;
}

/// block_prefill's stream threshold (TF_DSV41_INDEX_STREAM_MIN, 4,096 visible keys): the emitter's constant.
pub const stream_min: i64 = 4096;

/// The long-prompt stream top-k's scratch the buffer plan holds for `limit` positions and `rows`-row segments.
pub fn streamScratch(cfg: *const Config, limit: i64, rows: i64) u64 {
    const longpf = @import("longpf.zig");
    const k: i64 = cfg.index_topk;
    if (rows <= 16 or @popCount(k) != 1) return 0;
    var most: i64 = 0;
    for (0..cfg.layers) |i| {
        const L: u32 = @intCast(i);
        if (cfg.mode(L) != .full or !cfg.isIndexSource(L) or cfg.isCandidateSource(L)) continue;
        const keys = @divFloor(limit, cfg.compressRatio(L));
        if (keys < stream_min) continue;
        most = @max(most, longpf.plan(rows, keys, k) * longpf.splits(keys) * 2 * k * 8);
    }
    return @intCast(most);
}

pub const PrefillMode = enum { full, replay, cone };

/// TF_DSV41_PREFILL=cone's refusals: the setting, by name, that cone mode leaves out; else null.
pub fn coneRefusal(own_prefill: bool, tail: PromptTail, pf4k_on: bool, tbo_on: bool) ?[]const u8 {
    _ = pf4k_on;
    if (!own_prefill) return "TF_DSV41_OWN_PREFILL=0";
    if (tail != .verify) return "TF_DSV41_PROMPT_TAIL=prefill";
    if (tbo_on) return "TF_DSV41_PF_TBO=1";
    return null;
}

/// TF_DSV41_PREFILL: the prompt's prefill mode (full | replay | cone, ced.zig); unset is `full`.
pub fn prefillMode(get: Get) !PrefillMode {
    return @fromBackingInt(@intCast(try @import("sys").environment.value(u8, "TF_DSV41_PREFILL", get("TF_DSV41_PREFILL"), 0)));
}

/// Served default: exact CED suffix cone when compatible and unset; explicit TF_DSV41_PREFILL always wins.
pub fn prefillModeFor(get: Get, own_prefill: bool, tail: PromptTail, pf4k_on: bool, tbo_on: bool, staged: bool) !PrefillMode {
    if (get("TF_DSV41_PREFILL") != null) return prefillMode(get);
    if (!staged and coneRefusal(own_prefill, tail, pf4k_on, tbo_on) == null) return .cone;
    return .full;
}

/// Where a served prompt's last token runs (TF_DSV41_PROMPT_TAIL): `verify` as a decode row (default), or `prefill`.
pub const PromptTail = enum { verify, prefill };

pub fn promptTail(get: Get) !PromptTail {
    return @fromBackingInt(@intCast(try @import("sys").environment.value(u8, "TF_DSV41_PROMPT_TAIL", get("TF_DSV41_PROMPT_TAIL"), 0)));
}

/// A prompt of `n` rows in `tail`'s shape: the rows through the prefill, then the rows of one decode window.
pub fn promptSplit(n: usize, tail: PromptTail) struct { prefill: usize, window: usize } {
    return switch (tail) {
        .prefill => .{ .prefill = n, .window = 0 },
        .verify => .{ .prefill = n -| 1, .window = @min(n, 1) },
    };
}

pub fn env(name: []const u8) ?[]const u8 {
    var buf: [64]u8 = undefined;
    if (name.len >= buf.len) return null;
    @memcpy(buf[0..name.len], name);
    buf[name.len] = 0;
    const v = @import("sys").environment.Process.get(.{}, buf[0..name.len :0]) orelse return null;
    return if (std.mem.trim(u8, v, " \t\r\n").len == 0) null else v;
}
