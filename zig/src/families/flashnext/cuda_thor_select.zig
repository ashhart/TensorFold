//! AGX Thor's (sm_110) QSA block selection for prompt rows (thor_select.cu): fn_qsa_select's lists, bit for bit, as a
//! radix select with each row's keys in registers (three digit steps instead of four passes over the scores in memory;
//! the chosen blocks placed by warp ballots). Same arguments as fn_qsa_select, one CTA a row; the CTA's size and keys a
//! thread follow the widest row's complete blocks, which changes no list. The default on compute capability 11.0 for
//! attnRows calls of min_rows rows or more (prompt passes); TF_THOR_SELECT=0, shared decode rounds, any other GPU or
//! build keep fn_qsa_select.
const std = @import("std");
const cuda = @import("cuda");
const thor_scores = @import("cuda_thor_scores.zig");

pub const env = "TF_THOR_SELECT";
pub const v15_select_bf16_env = "TF_THOR_V15_SELECT_BF16";
pub const v15_master_env = "TF_THOR_V15";
pub const v17_dsa_fused_topk_env = "TF_THOR_V17_DSA_FUSED_TOPK";
pub const v17_qsa_blk16_env = "TF_THOR_V17_QSA_BLK16";
pub const capability = 110;
/// attnRows calls from this many rows: a prompt pass (shared decode rounds keep fn_qsa_select).
pub const min_rows = 256;

/// A launch config: threads a CTA and keys a thread (a tile of threads x kpt blocks; a wider row is read in tiles).
pub const Config = struct { threads: u32, kpt: u32, symbol: [:0]const u8, bf16_symbol: [:0]const u8, bf16_v17_symbol: [:0]const u8, bf16_blk16_symbol: [:0]const u8, bf16_blk16_hybrid_symbol: [:0]const u8 };
pub const configs = [_]Config{
    .{ .threads = 128, .kpt = 8, .symbol = "tf_thor_select_128_8", .bf16_symbol = "tf_thor_select_bf16_128_8", .bf16_v17_symbol = "tf_thor_select_bf16_v17_128_8", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_128_8", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_128_8" },
    .{ .threads = 128, .kpt = 16, .symbol = "tf_thor_select_128_16", .bf16_symbol = "tf_thor_select_bf16_128_16", .bf16_v17_symbol = "tf_thor_select_bf16_v17_128_16", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_128_16", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_128_16" },
    .{ .threads = 256, .kpt = 16, .symbol = "tf_thor_select_256_16", .bf16_symbol = "tf_thor_select_bf16_256_16", .bf16_v17_symbol = "tf_thor_select_bf16_v17_256_16", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_256_16", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_256_16" },
    .{ .threads = 256, .kpt = 32, .symbol = "tf_thor_select_256_32", .bf16_symbol = "tf_thor_select_bf16_256_32", .bf16_v17_symbol = "tf_thor_select_bf16_v17_256_32", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_256_32", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_256_32" },
    .{ .threads = 512, .kpt = 32, .symbol = "tf_thor_select_512_32", .bf16_symbol = "tf_thor_select_bf16_512_32", .bf16_v17_symbol = "tf_thor_select_bf16_v17_512_32", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_512_32", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_512_32" },
    .{ .threads = 512, .kpt = 64, .symbol = "tf_thor_select_512_64", .bf16_symbol = "tf_thor_select_bf16_512_64", .bf16_v17_symbol = "tf_thor_select_bf16_v17_512_64", .bf16_blk16_symbol = "tf_thor_select_bf16_blk16_512_64", .bf16_blk16_hybrid_symbol = "tf_thor_select_bf16_blk16_hybrid_512_64" },
};

/// The config for rows of up to `blocks` complete blocks (the Thor Python recipe's choice).
pub fn pick(blocks: usize) usize {
    return if (blocks <= 1024) 0 else if (blocks <= 2048) 1 else if (blocks <= 4096) 2 else if (blocks <= 8192) 3 else if (blocks <= 16384) 4 else 5;
}

/// On unless TF_THOR_SELECT=0 (the kill switch: fn_qsa_select).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// V15-P3c BF16 radix select toggle: TF_THOR_V15_SELECT_BF16=1 (or TF_THOR_V15=1 unless explicitly =0).
pub fn bf16Wanted(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| {
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
    }
    const m = master orelse return false;
    return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true") or std.ascii.eqlIgnoreCase(m, "on");
}

pub const ThorSelect = struct {
    mod: cuda.Module,
    fns: [configs.len]cuda.Function,
    fns_bf16: ?[configs.len]cuda.Function = null,
    fns_bf16_v17: ?[configs.len]cuda.Function = null,
    fns_bf16_blk16: ?[configs.len]cuda.Function = null,
    fns_bf16_blk16_hybrid: ?[configs.len]cuda.Function = null,
    v18_tail_exact: usize = 0,

    /// The kernels on compute capability 11.0 unless TF_THOR_SELECT=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorSelect {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_select.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_select);
        errdefer mod.unload();
        var fns: [configs.len]cuda.Function = undefined;
        for (configs, &fns) |c, *f| f.* = try mod.function(c.symbol);
        var fns_bf16: ?[configs.len]cuda.Function = null;
        const spec_bf16 = if (std.c.getenv(v15_select_bf16_env)) |v| std.mem.span(v) else null;
        const mast_v15 = if (std.c.getenv(v15_master_env)) |v| std.mem.span(v) else null;
        if (bf16Wanted(spec_bf16, mast_v15)) {
            var tmp: [configs.len]cuda.Function = undefined;
            var all_ok = true;
            for (configs, &tmp) |c, *f| {
                f.* = mod.function(c.bf16_symbol) catch {
                    all_ok = false;
                    break;
                };
            }
            if (all_ok) fns_bf16 = tmp;
        }
        var fns_bf16_v17: ?[configs.len]cuda.Function = null;
        if (fns_bf16 != null and thor_scores.v17FusedTopkWanted(if (std.c.getenv(v17_dsa_fused_topk_env)) |v| std.mem.span(v) else null)) {
            var tmp17: [configs.len]cuda.Function = undefined;
            var ok17 = true;
            for (configs, &tmp17) |c, *f| {
                f.* = mod.function(c.bf16_v17_symbol) catch {
                    ok17 = false;
                    break;
                };
            }
            if (ok17) fns_bf16_v17 = tmp17;
        }
        var fns_bf16_blk16: ?[configs.len]cuda.Function = null;
        if (fns_bf16 != null and thor_scores.v17FusedTopkWanted(if (std.c.getenv(v17_qsa_blk16_env)) |v| std.mem.span(v) else null)) {
            var tmpb: [configs.len]cuda.Function = undefined;
            var okb = true;
            for (configs, &tmpb) |c, *f| {
                f.* = mod.function(c.bf16_blk16_symbol) catch {
                    okb = false;
                    break;
                };
            }
            if (okb) fns_bf16_blk16 = tmpb;
        }
        var fns_bf16_blk16_hybrid: ?[configs.len]cuda.Function = null;
        const v18_tail_exact: usize = if (fns_bf16 != null)
            thor_scores.v18HybridTailExact(
                if (std.c.getenv(thor_scores.v18_qsa_hybrid_env)) |v| std.mem.span(v) else null,
                if (std.c.getenv(thor_scores.v18_qsa_tail_exact_env)) |v| std.mem.span(v) else null,
            )
        else
            0;
        if (v18_tail_exact > 0) {
            var tmph: [configs.len]cuda.Function = undefined;
            var okh = true;
            for (configs, &tmph) |c, *f| {
                f.* = mod.function(c.bf16_blk16_hybrid_symbol) catch {
                    okh = false;
                    break;
                };
            }
            if (okh) fns_bf16_blk16_hybrid = tmph;
        }
        return .{ .mod = mod, .fns = fns, .fns_bf16 = fns_bf16, .fns_bf16_v17 = fns_bf16_v17, .fns_bf16_blk16 = fns_bf16_blk16, .fns_bf16_blk16_hybrid = fns_bf16_blk16_hybrid, .v18_tail_exact = v18_tail_exact };
    }

    pub fn unload(t: *ThorSelect) void {
        t.mod.unload();
    }

    pub fn hasBf16(t: ThorSelect) bool {
        return t.fns_bf16 != null;
    }

    /// fn_qsa_select's launch with its arguments `a` for `rows` rows, the widest of them `blocks` complete blocks.
    pub fn run(t: ThorSelect, stream: cuda.Stream, a: *cuda.Args, rows: usize, blocks: usize) !void {
        const i = pick(blocks);
        try cuda.launch.launch(t.fns[i], .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = configs[i].threads } }, stream, a);
    }

    /// V15-P3c BF16 radix select launch (paired strictly with `tf_thor_scores_bf16` on unpaged caches,
    /// or V17 L2-hot strip-paired 2-CTA/SM scores + L2-discard select when `TF_THOR_V17_DSA_FUSED_TOPK=1`).
    pub fn runBf16(t: ThorSelect, stream: cuda.Stream, a: *cuda.Args, rows: usize, blocks: usize) !void {
        if (t.v18_tail_exact > 0) if (t.fns_bf16_blk16_hybrid) |fnsh| {
            if (rows >= 16) {
                if (a.integer(0)) |sc_arg| if (a.integer(1)) |pos_arg| if (a.integer(2)) |ids_arg| if (a.integer(3)) |nkr_arg| if (a.integer(4)) |spr_arg| if (a.integer(5)) |nb_u| if (a.integer(6)) |idw_u| if (a.integer(7)) |top_u| if (a.integer(8)) |ratio_u| {
                    const i = pick(blocks);
                    const idw_i32: c_int = @bitCast(@as(u32, @truncate(idw_u)));
                    const nb_i32: c_int = @bitCast(@as(u32, @truncate(nb_u)));
                    const top_i32: c_int = @bitCast(@as(u32, @truncate(top_u)));
                    const ratio_i32: c_int = @bitCast(@as(u32, @truncate(ratio_u)));
                    const exact_from = thor_scores.hybridExactFromPos(stream, t.v18_tail_exact);
                    var ha: cuda.Args = .{};
                    ha.add(sc_arg);
                    ha.add(pos_arg);
                    ha.add(ids_arg);
                    ha.add(nkr_arg);
                    ha.add(spr_arg);
                    ha.add(nb_i32);
                    ha.add(idw_i32);
                    ha.add(top_i32);
                    ha.add(ratio_i32);
                    ha.add(@as(c_int, @intCast(rows)));
                    ha.add(exact_from);
                    const groups: usize = (rows + 15) / 16;
                    const exact_cap: usize = @min(rows, ((t.v18_tail_exact + 15) & ~@as(usize, 15)) + 16);
                    try cuda.launch.launch(fnsh[i], .{ .grid = .{ .x = @intCast(groups + exact_cap) }, .block = .{ .x = configs[i].threads } }, stream, &ha);
                    return;
                };
            }
        };
        if (t.fns_bf16_blk16) |fnsb| {
            if (rows >= 16) {
                if (a.integer(0)) |sc_arg| if (a.integer(1)) |pos_arg| if (a.integer(2)) |ids_arg| if (a.integer(3)) |nkr_arg| if (a.integer(4)) |spr_arg| if (a.integer(5)) |nb_u| if (a.integer(6)) |idw_u| if (a.integer(7)) |top_u| if (a.integer(8)) |ratio_u| {
                    const i = pick(blocks);
                    const idw_i32: c_int = @bitCast(@as(u32, @truncate(idw_u)));
                    const nb_i32: c_int = @bitCast(@as(u32, @truncate(nb_u)));
                    const top_i32: c_int = @bitCast(@as(u32, @truncate(top_u)));
                    const ratio_i32: c_int = @bitCast(@as(u32, @truncate(ratio_u)));
                    var ba: cuda.Args = .{};
                    ba.add(sc_arg);
                    ba.add(pos_arg);
                    ba.add(ids_arg);
                    ba.add(nkr_arg);
                    ba.add(spr_arg);
                    ba.add(nb_i32);
                    ba.add(idw_i32);
                    ba.add(top_i32);
                    ba.add(ratio_i32);
                    ba.add(@as(c_int, @intCast(rows)));
                    const groups: u32 = @intCast((rows + 15) / 16);
                    try cuda.launch.launch(fnsb[i], .{ .grid = .{ .x = groups }, .block = .{ .x = configs[i].threads } }, stream, &ba);
                    return;
                };
            }
        }
        if (t.fns_bf16_v17) |fns17| {
            if (a.integer(0)) |sc_arg| if (a.integer(1)) |pos_arg| if (a.integer(2)) |ids_arg| if (a.integer(3)) |nkr_arg| if (a.integer(4)) |spr_arg| if (a.integer(5)) |nb_u| if (a.integer(6)) |idw_u| if (a.integer(7)) |top_u| if (a.integer(8)) |ratio_u| {
                const nb: usize = @intCast(nb_u);
                if (thor_scores.takePendingV17(stream, sc_arg, nb, rows, blocks)) |pend| {
                    const i = pick(blocks);
                    const idw_i32: c_int = @bitCast(@as(u32, @truncate(idw_u)));
                    const nb_i32: c_int = @bitCast(@as(u32, @truncate(nb_u)));
                    const top_i32: c_int = @bitCast(@as(u32, @truncate(top_u)));
                    const ratio_i32: c_int = @bitCast(@as(u32, @truncate(ratio_u)));
                    // Keep working SC strip <= 16 MiB (512 rows = 8 MiB @ 32K, 16 MiB @ 64K = exact 4 strips & 40-CTA waves!).
                    const sub_env: usize = if (std.c.getenv("TF_THOR_V17_TOPK_SUB")) |sv|
                        std.math.clamp(std.fmt.parseInt(usize, std.mem.span(sv), 10) catch 512, 64, 2048)
                    else
                        (if (nb * 2 * 512 <= 16 * 1024 * 1024) @as(usize, 512) else 256);
                    const sub: usize = @min(rows, sub_env);
                    var r0: usize = 0;
                    while (r0 < rows) : (r0 += sub) {
                        const cur = @min(sub, rows - r0);
                        try thor_scores.runV17Strip(pend, stream, r0, cur);
                        var sa: cuda.Args = .{};
                        sa.add(sc_arg);
                        sa.add(pos_arg);
                        sa.add(ids_arg);
                        sa.add(nkr_arg);
                        sa.add(spr_arg);
                        sa.add(nb_i32);
                        sa.add(idw_i32);
                        sa.add(top_i32);
                        sa.add(ratio_i32);
                        sa.add(@as(c_int, @intCast(r0)));
                        try cuda.launch.launch(fns17[i], .{ .grid = .{ .x = @intCast(cur) }, .block = .{ .x = configs[i].threads } }, stream, &sa);
                    }
                    return;
                }
            };
        }
        const fns = t.fns_bf16 orelse return error.MissingThorSelectBf16;
        const i = pick(blocks);
        try cuda.launch.launch(fns[i], .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = configs[i].threads } }, stream, a);
    }
};

test "TF_THOR_SELECT: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!bf16Wanted(null, null));
    try std.testing.expect(bf16Wanted("1", null));
    try std.testing.expect(bf16Wanted(null, "1"));
    try std.testing.expect(!bf16Wanted("0", "1"));
}

test "a picked config's tile holds its widest row up to 32,768 blocks; wider rows take the widest config" {
    for ([_]usize{ 1, 1024, 1025, 2048, 2049, 4096, 8192, 8193, 16384, 16385, 32768 }) |b| {
        const c = configs[pick(b)];
        try std.testing.expect(c.threads * c.kpt >= b);
    }
    try std.testing.expectEqual(@as(usize, configs.len - 1), pick(1 << 20));
}
