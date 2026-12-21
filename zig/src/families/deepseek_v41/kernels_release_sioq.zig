//! Launches of the SiOQ v0.9.3 CPT-I8 CurveTQ + DynaMoE Hot MXFP4 expert kernels (dsv41_sioq_cpt.cu, sm_121a).
const std = @import("std");
const cuda = @import("cuda");

pub const HotExpertPtrs = extern struct {
    w1p: u64 = 0,
    w1s: u64 = 0,
    w3p: u64 = 0,
    w3s: u64 = 0,
    w2p: u64 = 0,
    w2s: u64 = 0,
};

/// Per-local-slot cold MixedK / elided-w2 metadata entry (16 B, matches CUDA `struct CptExpertMeta`). `data_off ==
pub const CptExpertMeta = extern struct {
    data_off: u64 = 0,
    scale_off: u32 = 0,
    rate_q4: u16 = 0,
    flags: u16 = 0,
};

pub const CPT_EXPERT_ELIDED_OFF: u64 = std.math.maxInt(u64);

pub const CptUp = extern struct {
    w1: u64,
    s1: u64,
    w3: u64,
    s3: u64,
    x: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    act_out: u64,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    topk: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    state_bits_w1: u32,
    state_bits_w3: u32,
    cb_w1: u32,
    cb_w3: u32,
    limit: f32,
    scale_modes_packed: u32 = 0,
    hq_codes: u64 = 0,
    hq_scales: u64 = 0,
    meta_w1: u64 = 0,
    meta_w3: u64 = 0,
    scale_mult_w1: f32 = 1.0,
    scale_mult_w3: f32 = 1.0,
    xq_codes: u64 = 0,
    xq_scales: u64 = 0,
};

pub const CptDown = extern struct {
    w2: u64,
    s2: u64,
    act: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    hot_table: u64 = 0,
    part: u64,
    per_expert_data: u64,
    per_expert_scale: u32,
    hidden: u32,
    inter: u32,
    nslots: u32,
    rate_q4: u32,
    state_bits: u32,
    cb: u32,
    scale_mode: u32 = 0,
    meta_w2: u64 = 0,
    scale_mult_w2: f32 = 1.0,
    pad0: u32 = 0,
    act_q_codes: u64 = 0,
    act_q_scales: u64 = 0,
};

pub const HotGateUp = extern struct {
    x: u64,
    x_ld: i64,
    xs: u64,
    xs_ld: i64,
    hot_table: u64,
    wts: u64,
    pair_tok: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    codes: u64,
    scales: u64,
    n: c_int,
    k: c_int,
    topk: c_int,
    nslots: c_int,
};

pub const HotDown = extern struct {
    x: u64,
    xs: u64,
    hot_table: u64,
    offs: u64,
    active: u64,
    nactive: u64,
    part: u64,
    n: c_int,
    k: c_int,
    nslots: c_int,
    pad0: c_int = 0,
};

pub const Tally = extern struct {
    offs: u64,
    active: u64,
    nactive: u64,
    tally: u64,
    layer: u32,
    nslots: u32,
};

comptime {
    std.debug.assert(@sizeOf(HotExpertPtrs) == 48);
    std.debug.assert(@sizeOf(CptExpertMeta) == 16);
    std.debug.assert(@offsetOf(CptExpertMeta, "data_off") == 0);
    std.debug.assert(@offsetOf(CptExpertMeta, "scale_off") == 8);
    std.debug.assert(@offsetOf(CptExpertMeta, "rate_q4") == 12);
    std.debug.assert(@offsetOf(CptExpertMeta, "flags") == 14);
    std.debug.assert(@sizeOf(CptUp) == 224);
    std.debug.assert(@sizeOf(CptDown) == 136);
    std.debug.assert(@sizeOf(HotGateUp) == 112);
    std.debug.assert(@sizeOf(HotDown) == 72);
    std.debug.assert(@sizeOf(Tally) == 40);
    // P14: GB10 sm_121a hard opt-in shared memory ceiling (101,376 B).
    const gb10_max_smem: u32 = 101_376;
    std.debug.assert(hotTile(2, .decode).smem <= gb10_max_smem);
    std.debug.assert(hotTile(1, .decode).smem <= gb10_max_smem);
    std.debug.assert(hotTile(2, .prompt).smem <= gb10_max_smem);
    std.debug.assert(hotTile(1, .prompt).smem <= gb10_max_smem);
    std.debug.assert(hotTileR4(2).smem <= gb10_max_smem);
    std.debug.assert(hotTileR4(1).smem <= gb10_max_smem);
}

/// A staged hot MXFP4 pair tile (mirrors release_moe_tile.cuh ExCfg<BM, BN, NB, 4>).
pub const HotTile = struct { pairs: u32, cols: u32, threads: u32, smem: u32 };
pub const HotSize = enum { decode, prompt };

pub fn hotTile(nb: u32, size: HotSize) HotTile {
    const bm: u32 = if (size == .decode) 16 else 64;
    const bn: u32 = if (size == .decode) 32 else 64;
    const kg: u32 = 4;
    const stage = (bm * 32 * kg + nb * bn * 16 * kg + bm * kg + nb * bn * kg + 127) & ~@as(u32, 127);
    return .{ .pairs = bm, .cols = bn, .threads = if (size == .decode) 32 else 128, .smem = 4 * stage + bm * 16 };
}

/// High-occupancy R4 prefill hot MXFP4 tile (mirrors HotExCfgR4 in dsv41_sioq_cpt.cu): - gateup (nb=2): BM=64, BN=64,
pub fn hotTileR4(nb: u32) HotTile {
    const bm: u32 = 64;
    const bn: u32 = if (nb == 2) 64 else 128;
    const kg: u32 = 2;
    const st: u32 = if (nb == 2) 3 else 4;
    const stage = (bm * 32 * kg + nb * bn * 16 * kg + bm * kg + nb * bn * kg + 127) & ~@as(u32, 127);
    return .{
        .pairs = bm,
        .cols = bn,
        .threads = if (nb == 2) 128 else 256,
        .smem = st * stage + bm * 16,
    };
}

fn optionalFunction(m: cuda.Module, name: [:0]const u8) ?cuda.Function {
    var f: cuda.abi.Function = null;
    if (m.d.api.cuModuleGetFunction(&f, m.handle, name.ptr) != cuda.abi.success) return null;
    return .{ .d = m.d, .handle = f };
}

pub const Functions = struct {
    cpt_gateup: cuda.Function,
    cpt_down: cuda.Function,
    cpt_gateup_cta: ?cuda.Function = null,
    cpt_down_cta: ?cuda.Function = null,
    cpt_gateup_fp8: cuda.Function,
    cpt_down_fp8: cuda.Function,
    cpt_gateup_fp8_cta: ?cuda.Function = null,
    cpt_down_fp8_cta: ?cuda.Function = null,
    cpt_gateup_dec: cuda.Function,
    cpt_gateup_dec1: cuda.Function,
    cpt_gateup_dec_fp8: ?cuda.Function = null,
    cpt_gateup_dec1_fp8: ?cuda.Function = null,
    cpt_down_dec: cuda.Function,
    cpt_down_dec1: cuda.Function,
    cpt_down_dec_fp8: ?cuda.Function = null,
    hot_gateup: cuda.Function,
    hot_down: cuda.Function,
    hot_gateup_cta: cuda.Function,
    hot_down_cta: cuda.Function,
    hot_gateup_pf: cuda.Function,
    hot_down_pf: cuda.Function,
    hot_gateup_pf_r4: ?cuda.Function = null,
    hot_down_pf_r4: ?cuda.Function = null,
    tally: cuda.Function,

    pub fn resolve(m: cuda.Module) !Functions {
        const f: Functions = .{
            .cpt_gateup = try m.function("tf_dsv41_sioq_cpt_gateup"),
            .cpt_down = try m.function("tf_dsv41_sioq_cpt_down"),
            .cpt_gateup_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_cta"),
            .cpt_down_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_down_cta"),
            .cpt_gateup_fp8 = try m.function("tf_dsv41_sioq_cpt_gateup_fp8"),
            .cpt_down_fp8 = try m.function("tf_dsv41_sioq_cpt_down_fp8"),
            .cpt_gateup_fp8_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_fp8_cta"),
            .cpt_down_fp8_cta = optionalFunction(m, "tf_dsv41_sioq_cpt_down_fp8_cta"),
            .cpt_gateup_dec = try m.function("tf_dsv41_sioq_cpt_gateup_dec"),
            .cpt_gateup_dec1 = try m.function("tf_dsv41_sioq_cpt_gateup_dec1"),
            .cpt_gateup_dec_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_dec_fp8"),
            .cpt_gateup_dec1_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_gateup_dec1_fp8"),
            .cpt_down_dec = try m.function("tf_dsv41_sioq_cpt_down_dec"),
            .cpt_down_dec1 = try m.function("tf_dsv41_sioq_cpt_down_dec1"),
            .cpt_down_dec_fp8 = optionalFunction(m, "tf_dsv41_sioq_cpt_down_dec_fp8"),
            .hot_gateup = try m.function("tf_dsv41_sioq_hot_gateup"),
            .hot_down = try m.function("tf_dsv41_sioq_hot_down"),
            .hot_gateup_cta = try m.function("tf_dsv41_sioq_hot_gateup_cta"),
            .hot_down_cta = try m.function("tf_dsv41_sioq_hot_down_cta"),
            .hot_gateup_pf = try m.function("tf_dsv41_sioq_hot_gateup_pf"),
            .hot_down_pf = try m.function("tf_dsv41_sioq_hot_down_pf"),
            .hot_gateup_pf_r4 = optionalFunction(m, "tf_dsv41_sioq_hot_gateup_pf_r4"),
            .hot_down_pf_r4 = optionalFunction(m, "tf_dsv41_sioq_hot_down_pf_r4"),
            .tally = try m.function("tf_dsv41_sioq_tally"),
        };
        const gu_pf_smem = hotTile(2, .prompt).smem;
        const dn_pf_smem = hotTile(1, .prompt).smem;
        if (gu_pf_smem > 48 * 1024) try f.hot_gateup_pf.allowDynamicShared(gu_pf_smem);
        if (dn_pf_smem > 48 * 1024) try f.hot_down_pf.allowDynamicShared(dn_pf_smem);
        if (f.hot_gateup_pf_r4) |fr4| {
            const smem = hotTileR4(2).smem;
            if (smem > 48 * 1024) try fr4.allowDynamicShared(smem);
        }
        if (f.hot_down_pf_r4) |fr4| {
            const smem = hotTileR4(1).smem;
            if (smem > 48 * 1024) try fr4.allowDynamicShared(smem);
        }
        return f;
    }
};

pub const cfg = @import("kernels_release_sioq_cfg.zig");
pub const min_prompt_window_rows = cfg.min_prompt_window_rows;
pub const default_prompt_window_rows = cfg.default_prompt_window_rows;
pub const max_prompt_window_rows = cfg.max_prompt_window_rows;
pub const parseCptScaleMult = cfg.parseCptScaleMult;
pub const cptScaleMult = cfg.cptScaleMult;
pub const parseBoolFlagDefault = cfg.parseBoolFlagDefault;
pub const parseBoolFlag = cfg.parseBoolFlag;
pub const hotCpAsyncEnabled = cfg.hotCpAsyncEnabled;
pub const cptDownDec1Enabled = cfg.cptDownDec1Enabled;
pub const cptPfCtaEnabled = cfg.cptPfCtaEnabled;
pub const cpt_pf_cta_max_grid = cfg.cpt_pf_cta_max_grid;
pub const cptFp8CtaEnabled = cfg.cptFp8CtaEnabled;
pub const cptFp8DecEnabled = cfg.cptFp8DecEnabled;
pub const cpt_fp8_gu_cta_max_grid = cfg.cpt_fp8_gu_cta_max_grid;
pub const cpt_fp8_dn_cta_max_grid = cfg.cpt_fp8_dn_cta_max_grid;
pub const cptFp8CtaGridX = cfg.cptFp8CtaGridX;
pub const hotPfCpAsyncEnabled = cfg.hotPfCpAsyncEnabled;
pub const hot_pf_r4_gateup_max_grid = cfg.hot_pf_r4_gateup_max_grid;
pub const hot_pf_r4_down_max_grid = cfg.hot_pf_r4_down_max_grid;
pub const hotPfR4GridX = cfg.hotPfR4GridX;
pub const cptPfCtaGridX = cfg.cptPfCtaGridX;
pub const parsePromptWindowRows = cfg.parsePromptWindowRows;
pub const promptWindowRows = cfg.promptWindowRows;

pub const Ops = struct {
    f: *const Functions,
    s: cuda.Stream,

    pub fn cptGateUp(o: Ops, p: CptUp, max_active: u32, n_rows: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        // Decode kernels initialize shared LUT from cb_w1 only; prevent silent W3 codebook mismatch.
        if (p.cb_w1 != p.cb_w3) return error.Shape;
        // FP8 prefill kernel requires state_bits == 12; generic prefill kernel uses i8 LUT only.
        if (p.cb_w1 == 2 and (p.state_bits_w1 != 12 or p.state_bits_w3 != 12)) return error.Shape;
        if (max_active == 0) return;
        const win_rows = promptWindowRows();
        var lp = p;
        const sm = cptScaleMult();
        if (sm[0] != 1.0) lp.scale_mult_w1 *= sm[0];
        if (sm[1] != 1.0) lp.scale_mult_w3 *= sm[1];
        const expert_minor = (lp.meta_w1 != 0 or lp.meta_w3 != 0);
        const dec_gx: u32 = if (expert_minor) max_active else lp.inter / 32;
        const dec_gy: u32 = if (expert_minor) lp.inter / 32 else max_active;
        var args: cuda.Args = .{};
        args.add(lp);
        if (n_rows <= 1) {
            if (lp.cb_w1 == 2 and lp.state_bits_w1 == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_gateup_dec1_fp8) |f_d1| {
                    try cuda.launch.launch(f_d1, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 128 },
                        .pdl = false,
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_dec1, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 128 },
            }, o.s, &args);
        } else if (n_rows <= win_rows) {
            if (lp.cb_w1 == 2 and lp.state_bits_w1 == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_gateup_dec_fp8) |f_d| {
                    try cuda.launch.launch(f_d, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 64 },
                        .pdl = false,
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_dec, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (lp.cb_w1 == 2 and lp.cb_w3 == 2 and lp.state_bits_w1 == 12 and lp.state_bits_w3 == 12) {
            if (cptFp8CtaEnabled() and lp.xq_codes != 0 and lp.xq_scales != 0 and lp.hq_codes != 0 and lp.hq_scales != 0) {
                if (o.f.cpt_gateup_fp8_cta) |f_fp8_cta| {
                    try cuda.launch.launch(f_fp8_cta, .{
                        .grid = .{ .x = cptFp8CtaGridX(lp.inter, 64, max_active, n_rows, lp.topk, cpt_fp8_gu_cta_max_grid) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup_fp8, .{
                .grid = .{ .x = lp.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            if (cptPfCtaEnabled() and n_rows > 4) {
                if (o.f.cpt_gateup_cta) |f_cta| {
                    try cuda.launch.launch(f_cta, .{
                        .grid = .{ .x = cptPfCtaGridX(lp.inter, max_active, n_rows, lp.topk) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_gateup, .{
                .grid = .{ .x = lp.inter / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn cptDown(o: Ops, p: CptDown, max_active: u32, n_rows: u32, topk: u32) !void {
        if (p.hidden == 0 or p.inter == 0 or (p.hidden & 127) != 0 or (p.inter & 127) != 0) return error.Shape;
        if (p.cb == 2 and p.state_bits != 12) return error.Shape;
        if (max_active == 0) return;
        const win_rows = promptWindowRows();
        var lp = p;
        const sm = cptScaleMult();
        if (sm[2] != 1.0) lp.scale_mult_w2 *= sm[2];
        const expert_minor = (lp.meta_w2 != 0);
        const dec_gx: u32 = if (expert_minor) max_active else lp.hidden / 32;
        const dec_gy: u32 = if (expert_minor) lp.hidden / 32 else max_active;
        var args: cuda.Args = .{};
        args.add(lp);
        if (n_rows <= 1 and cptDownDec1Enabled()) {
            try cuda.launch.launch(o.f.cpt_down_dec1, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 128 },
            }, o.s, &args);
        } else if (n_rows <= win_rows) {
            if (lp.cb == 2 and lp.state_bits == 12 and cptFp8DecEnabled()) {
                if (o.f.cpt_down_dec_fp8) |f_d| {
                    try cuda.launch.launch(f_d, .{
                        .grid = .{ .x = dec_gx, .y = dec_gy },
                        .block = .{ .x = 64 },
                        .pdl = false,
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down_dec, .{
                .grid = .{ .x = dec_gx, .y = dec_gy },
                .block = .{ .x = 64 },
            }, o.s, &args);
        } else if (lp.cb == 2 and lp.state_bits == 12) {
            if (cptFp8CtaEnabled() and lp.act_q_codes != 0 and lp.act_q_scales != 0) {
                if (o.f.cpt_down_fp8_cta) |f_fp8_cta| {
                    try cuda.launch.launch(f_fp8_cta, .{
                        .grid = .{ .x = cptFp8CtaGridX(lp.hidden, 128, max_active, n_rows, topk, cpt_fp8_dn_cta_max_grid) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down_fp8, .{
                .grid = .{ .x = lp.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        } else {
            if (cptPfCtaEnabled() and n_rows > 4) {
                if (o.f.cpt_down_cta) |f_cta| {
                    try cuda.launch.launch(f_cta, .{
                        .grid = .{ .x = cptPfCtaGridX(lp.hidden, max_active, n_rows, topk) },
                        .block = .{ .x = 256 },
                    }, o.s, &args);
                    return;
                }
            }
            try cuda.launch.launch(o.f.cpt_down, .{
                .grid = .{ .x = lp.hidden / 64, .y = max_active },
                .block = .{ .x = 256 },
            }, o.s, &args);
        }
    }

    pub fn hotGateUp(o: Ops, p: HotGateUp, max_active: u32, n_rows: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (hotCpAsyncEnabled()) {
            if (n_rows <= 16) {
                const t = hotTile(2, .decode);
                const blocks: u64 = @intCast(@divExact(p.n, 32));
                const grid_x: u32 = @intCast(@max(1, @min(@as(u64, max_active) * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_gateup_cta, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            } else {
                if (hotPfCpAsyncEnabled()) {
                    if (o.f.hot_gateup_pf_r4) |f_r4| {
                        const t = hotTileR4(2);
                        const grid_x = hotPfR4GridX(@intCast(p.n), max_active, n_rows, @intCast(@max(p.topk, 1)), 2);
                        try cuda.launch.launch(f_r4, .{
                            .grid = .{ .x = grid_x },
                            .block = .{ .x = t.threads },
                            .shared = t.smem,
                        }, o.s, &args);
                        return;
                    }
                }
                const t = hotTile(2, .prompt);
                const blocks: u64 = (@as(u64, @intCast(p.n)) + t.cols - 1) / t.cols;
                const pairs: u64 = @as(u64, n_rows) * @as(u64, @intCast(@max(p.topk, 1)));
                const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + max_active;
                const grid_x: u32 = @intCast(@max(1, @min(max_rtiles * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_gateup_pf, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            }
            return;
        }
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        try cuda.launch.launch(o.f.hot_gateup, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn hotDown(o: Ops, p: HotDown, max_active: u32, n_rows: u32, topk: u32) !void {
        if (p.n <= 0 or p.k <= 0 or @rem(p.n, 32) != 0 or @rem(p.k, 32) != 0) return error.Shape;
        if (max_active == 0) return;
        var args: cuda.Args = .{};
        args.add(p);
        if (hotCpAsyncEnabled()) {
            if (n_rows <= 16) {
                const t = hotTile(1, .decode);
                const blocks: u64 = @intCast(@divExact(p.n, 32));
                const grid_x: u32 = @intCast(@max(1, @min(@as(u64, max_active) * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_down_cta, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            } else {
                if (hotPfCpAsyncEnabled()) {
                    if (o.f.hot_down_pf_r4) |f_r4| {
                        const t = hotTileR4(1);
                        const grid_x = hotPfR4GridX(@intCast(p.n), max_active, n_rows, topk, 1);
                        try cuda.launch.launch(f_r4, .{
                            .grid = .{ .x = grid_x },
                            .block = .{ .x = t.threads },
                            .shared = t.smem,
                        }, o.s, &args);
                        return;
                    }
                }
                const t = hotTile(1, .prompt);
                const blocks: u64 = (@as(u64, @intCast(p.n)) + t.cols - 1) / t.cols;
                const pairs: u64 = @as(u64, n_rows) * @as(u64, @max(topk, 1));
                const max_rtiles: u64 = (pairs + t.pairs - 1) / t.pairs + max_active;
                const grid_x: u32 = @intCast(@max(1, @min(max_rtiles * blocks, 4096)));
                try cuda.launch.launch(o.f.hot_down_pf, .{
                    .grid = .{ .x = grid_x },
                    .block = .{ .x = t.threads },
                    .shared = t.smem,
                }, o.s, &args);
            }
            return;
        }
        const warps: u64 = @as(u64, max_active) * @as(u64, @intCast(@divExact(p.n, 32)));
        const grid_x: u32 = @intCast(@max(1, @min((warps + 3) / 4, 4096)));
        try cuda.launch.launch(o.f.hot_down, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
        }, o.s, &args);
    }

    pub fn tally(o: Ops, p: Tally) !void {
        var args: cuda.Args = .{};
        args.add(p);
        try cuda.launch.launch(o.f.tally, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
        }, o.s, &args);
    }
};

test {
    _ = @import("kernels_release_sioq_test.zig");
}
