//! Flash Next CUDA module ownership and optional expert staging are kept together.
const std = @import("std");
const cuda = @import("cuda");
const tk = @import("cuda_tile_kernels.zig");
const state = @import("cuda_batch_state.zig");
const cubin_qmm = state.cubin_qmm;
const qmm_smem = state.qmm_smem;
const chain_tpr_smem = state.chain_tpr_smem;
const gdn_fused_smem = state.gdn_fused_smem;
const Heads = @import("cuda_heads.zig").Heads;
const wt = @import("cuda_prompt_wt.zig");
const thor_gdn = @import("cuda_thor_gdn.zig");
const thor_hc = @import("cuda_thor_hc.zig");
const thor_select = @import("cuda_thor_select.zig");
const thor_attn = @import("cuda_thor_attn.zig");
const fa4_union = @import("cuda_fa4_union.zig");
const thor_scores = @import("cuda_thor_scores.zig");
const kv_nvfp4 = @import("cuda_kv_nvfp4.zig");
const gdn_recover = @import("cuda_gdn_recover.zig");
const thor_attn_lanes = @import("cuda_thor_attn_lanes.zig");

pub const has_thor_exl3_prefill = @hasDecl(cuda, "thor_exl3_prefill");
pub const ThorExl3Prefill = if (has_thor_exl3_prefill) blk: {
    if (@hasDecl(cuda.thor_exl3_prefill, "Prefill")) break :blk cuda.thor_exl3_prefill.Prefill;
    if (@hasDecl(cuda.thor_exl3_prefill, "ThorExl3Prefill")) break :blk cuda.thor_exl3_prefill.ThorExl3Prefill;
    break :blk cuda.thor_exl3_prefill.Kernels;
} else struct {
    pub fn unload(_: *@This()) void {}
};

/// The DeltaNet kernels of one head geometry: the full heads', or their `_h8` twins' (8 key and 24 value heads).
pub const Gdn = struct {
    front: cuda.Function,
    chain: cuda.Function,
    chain_to: cuda.Function,
    chain_tpr: cuda.Function,
    /// front + chain + gated norm in one kernel a value head (prompt passes of 64 rows or more).
    fused: cuda.Function,
    norm: cuda.Function,

    /// The entry point of `field` for the full heads (suffix "") or a twin set (suffix "_h8").
    pub fn symbol(comptime field: []const u8, comptime suffix: [:0]const u8) [:0]const u8 {
        const names = .{ .front = "fn_gdn_front", .chain = "fn_gdn_rows", .chain_to = "fn_gdn_rows_to", .chain_tpr = "fn_gdn_chain_tpr", .fused = "fn_gdn_fused", .norm = "fn_gdn_norm" };
        return @field(names, field) ++ suffix;
    }

    fn load(m: cuda.Module, comptime suffix: [:0]const u8) !Gdn {
        var g: Gdn = undefined;
        inline for (@typeInfo(Gdn).@"struct".field_names) |name| @field(g, name) = try m.function(symbol(name, suffix));
        try g.chain_tpr.allowDynamicShared(chain_tpr_smem);
        try g.fused.allowDynamicShared(gdn_fused_smem);
        return g;
    }
};

/// The prompt pass's kernel forms, each switch read once at load: the pass and the disk key read these.
pub const Forms = struct {
    gdn_fused: bool = true, // TF_FLASHNEXT_GDN_FUSED
    gdn_chain_tpr: bool = false, // TF_FLASHNEXT_GDN_CHAIN_TPR
    hc_fuse: bool = true, // TF_FLASHNEXT_HC_FUSE
    in_pass: bool = true, // TF_FLASHNEXT_KEEP_INPASS
    readout_rows: usize = 64, // TF_FLASHNEXT_READOUT_ROWS (maxInt: never)
    fact_rows: usize = 64, // TF_FLASHNEXT_FACT_ROWS (maxInt: never)
    readout_fused: bool = true, // TF_FLASHNEXT_READOUT_FUSED

    pub fn resolve() Forms {
        return .{
            .gdn_fused = @import("cuda_gdn_fused.zig").on(),
            .gdn_chain_tpr = @import("cuda_gdn.zig").chainTpr(),
            .hc_fuse = @import("cuda_batch_hc.zig").on(),
            .in_pass = @import("cuda_lanes_snap.zig").keepInPass(),
            .readout_rows = @import("cuda_chunk.zig").readoutTileRows(),
            .fact_rows = @import("cuda_nvfp4_tile.zig").factRows(),
            .readout_fused = @import("readout_fused.zig").on(),
        };
    }
};

pub const v165_late_roll_v4_env = "TF_THOR_V165_LATE_ROLL_V4";

pub fn v165LateRollV4For(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

fn v165LateRollV4Enabled() bool {
    const raw = if (std.c.getenv(v165_late_roll_v4_env)) |v| std.mem.span(v) else null;
    return v165LateRollV4For(raw);
}

fn currentSmCount(d: *const cuda.Driver) !c_int {
    var device: cuda.abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
    return sms;
}

pub const Kernels = struct {
    forms: Forms = .{},
    qmm: cuda.Module,
    experts: cuda.Module,
    rows: cuda.Module,
    batch: cuda.Module,
    /// The core's expert plan and its rows kernels.
    router: cuda.grouped.Router,
    moe: cuda.experts.RowsExperts,
    lane: cuda.Function,
    lane32: ?cuda.Function = null,
    lane48: ?cuda.Function = null,
    /// The prompt tiles that keep #952's bits (cuda_tile_kernels.zig).
    tiles: tk.TileKernels,
    /// qmmf's lane, BF16 projections from qmmf.prompt_rows rows on its 128-row tile (TF_FLASHNEXT_PROMPT_BF16=0: off).
    native_lane: cuda.qmmf.Lane,
    nvfp4: cuda.experts.Nvfp4Experts,
    /// Block-FP8 routed experts (the MTP head of NVIDIA's NVFP4 checkpoint; cuda_moe_native.zig).
    fp8: cuda.experts.Fp8Experts,
    /// TFQ3 routed experts (3/4/5-bit 2D-FWHT) when serving a TFQ3 checkpoint.
    tfq3: ?cuda.tfq3.Kernels = null,
    /// TFQ5 routed experts (1.5..5.0 bpw Gaussian Trellis) when serving a TFQ5 checkpoint.
    tfq5: ?cuda.tfq5.Kernels = null,
    /// EXL3 dense & routed expert kernels (loaded when serving an EXL3 checkpoint).
    exl3_linear: ?cuda.exl3.Linear = null,
    exl3_experts: ?cuda.exl3_experts.Experts = null,
    thor_exl3_prefill: ?ThorExl3Prefill = null,
    expert_tile: ?cuda.experts_tile.Tile = null,
    /// The DeltaNet kernels for the whole layer's heads and for a rank's half under the head split (gdnSet).
    gdn: Gdn,
    gdn_h8: Gdn,
    /// TF_FLASHNEXT_KEEP_LATE (whole heads only): the front into a stream's pending-row log, the chain with them.
    front_log: cuda.Function,
    chain_late: cuda.Function,
    /// A shared pass's lanes in one launch a DeltaNet step (TF_FLASHNEXT_GDN_LANES).
    lanes_keep: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_shift: cuda.Function,
    /// A rolled-back lane's conv windows and n-gram tail in one launch (pending rows).
    late_roll: cuda.Function,
    late_roll_lanes: ?cuda.Function = null,
    sum: cuda.Function,
    moe_sum: cuda.Function,
    copy_cols: cuda.Function,
    ep_picks: cuda.Function,
    shift: cuda.Function,
    /// Each sparse row's top blocks (attention._select / _select_tiles), native.
    select: cuda.Function,
    select_lanes: cuda.Function,
    /// AGX Thor (default on cc 11.0; TF_THOR_SELECT=0 keeps fn_qsa_select): bit-exact radix select.
    thor_select: ?thor_select.ThorSelect = null,
    /// AGX Thor (cc 11.0; TF_THOR_*=0 kill switches): tcgen05 routed experts, DeltaNet, HC, attn, scores, opt-in FA4 union.
    thor: ?cuda.thor_experts.Thor = null,
    thor_gdn: ?thor_gdn.ThorGdn = null,
    thor_hc: ?thor_hc.ThorHc = null,
    thor_attn: ?thor_attn.ThorAttn = null,
    fa4_union: ?fa4_union.Fa4Union = null,
    attn_prof: ?fa4_union.Prof = null,
    thor_scores: ?thor_scores.ThorScores = null,
    kv_nvfp4: ?kv_nvfp4.KvNvfp4 = null,
    gdn_recover: ?gdn_recover.RecoverSsm = null,
    thor_attn_lanes: ?thor_attn_lanes.AttnLanes64 = null,
    /// Minimum row count for bit-exact writeback+normalize fusion (cc 11.0 default 1; TF_THOR_HC_FUSE_DEC=0 keeps 64).
    hc_fuse_min: usize = 64,
    /// AGX Thor prompt MoE slot format & lean writebacks (also used on 35B dims=2048 where thor_hc is null).
    thor_moe_slots: thor_hc.Slots = .fp32,
    thor_hc_lean: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        // the setting's words 0, 1 and 2 are Mode's off, up and both, in order
        const tile_mode: cuda.experts_tile.Mode = @fromBackingInt(@intCast(try @import("sys").environment.read(u32, "TF_FLASHNEXT_PROMPT_EXPERT_TILE", 0)));
        var k: Kernels = undefined;
        k.forms = Forms.resolve();
        k.tfq3 = null;
        k.tfq5 = null;
        k.exl3_linear = null;
        k.exl3_experts = null;
        k.thor_exl3_prefill = null;
        k.expert_tile = null;
        k.thor_select = null;
        k.thor = null;
        k.thor_gdn = null;
        k.thor_hc = null;
        k.thor_attn = null;
        k.fa4_union = null;
        k.attn_prof = null;
        k.thor_scores = null;
        k.kv_nvfp4 = null;
        k.gdn_recover = null;
        k.thor_attn_lanes = null;
        k.qmm = try cuda.Module.load(d, cuda.kernels.qmm);
        errdefer k.qmm.unload();
        k.experts = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.experts.unload();
        k.rows = try cuda.Module.load(d, cuda.kernels.experts_rows);
        errdefer k.rows.unload();
        k.batch = try cuda.Module.load(d, cuda.kernels.flashnext_batch);
        errdefer k.batch.unload();
        k.lane = try k.qmm.function(cubin_qmm);
        try k.lane.allowDynamicShared(qmm_smem);
        k.lane32 = null;
        k.lane48 = null;
        const head2_tile = if (std.c.getenv("TF_THOR_HEAD2_TILE")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        if (head2_tile) {
            const ct = @import("cuda_tiles.zig");
            if (k.qmm.function(ct.cubin_qmm32)) |fn32| {
                if (k.qmm.function(ct.cubin_qmm48)) |fn48| {
                    fn32.allowDynamicShared(ct.qmm32_smem) catch {};
                    fn48.allowDynamicShared(ct.qmm48_smem) catch {};
                    k.lane32 = fn32;
                    k.lane48 = fn48;
                } else |_| {}
            } else |_| {}
        }
        k.tiles = try tk.TileKernels.load(d);
        errdefer k.tiles.unload();
        k.router = try cuda.grouped.Router.resolve(k.experts);
        k.moe = try cuda.experts.RowsExperts.resolve(k.rows);
        const cur_cap = try d.currentCapability();
        if (cur_cap == 110 and std.c.getenv("TF_FLASHNEXT_FACT_ROWS") == null) k.forms.fact_rows = 64;
        k.hc_fuse_min = if (cur_cap == 110 and (if (std.c.getenv("TF_THOR_HC_FUSE_DEC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true)) 1 else 64;
        k.native_lane = try cuda.qmmf.Lane.load(d, cur_cap / 10); // the current device: its tiles
        errdefer k.native_lane.unload();
        const bf16 = try @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_BF16", true);
        if (bf16) try k.native_lane.loadPrompt(d); // the shapes qmmf-prompt-bench times
        const sms = try currentSmCount(d);
        k.nvfp4 = try cuda.experts.Nvfp4Experts.load(d, @intCast(sms));
        errdefer k.nvfp4.unload();
        k.fp8 = try cuda.experts.Fp8Experts.load(d, @intCast(sms));
        errdefer k.fp8.unload();
        if (tile_mode != .off) k.expert_tile = try cuda.experts_tile.Tile.load(d, @intCast(sms), tile_mode);
        errdefer if (k.expert_tile) |*tile| tile.unload();
        k.sum = try k.batch.function("fn_sum_slices");
        k.moe_sum = try k.batch.function("fn_moe_sum");
        k.copy_cols = try k.batch.function("fn_copy_cols");
        k.ep_picks = try k.batch.function("fn_ep_picks");
        k.shift = try k.batch.function("fn_shift_window");
        k.select = try k.batch.function("fn_qsa_select");
        k.select_lanes = try k.batch.function("fn_qsa_select_lanes");
        const gdn_sfx: [:0]const u8 = if (@import("cuda_gdn.zig").nv == 32) "_v32" else "";
        const gdn_h8_sfx: [:0]const u8 = if (@import("cuda_gdn.zig").nv == 32) "_h8_v16" else "_h8";
        k.gdn = try Gdn.load(k.batch, gdn_sfx);
        k.gdn_h8 = try Gdn.load(k.batch, gdn_h8_sfx);
        k.front_log = try k.batch.function("fn_gdn_front_log" ++ gdn_sfx);
        k.chain_late = try k.batch.function("fn_gdn_rows_late" ++ gdn_sfx);
        k.lanes_keep = try k.batch.function("fn_gdn_lanes_keep" ++ gdn_sfx);
        k.lanes_front = try k.batch.function("fn_gdn_lanes_front" ++ gdn_sfx);
        k.lanes_chain = try k.batch.function("fn_gdn_lanes_chain" ++ gdn_sfx);
        k.lanes_shift = try k.batch.function("fn_gdn_lanes_shift" ++ gdn_sfx);
        k.late_roll = try k.batch.function("fn_late_roll");
        const use_late_roll_v4 = v165LateRollV4Enabled();
        k.late_roll_lanes = if (use_late_roll_v4) blk: {
            if (k.batch.function("fn_late_roll_lanes_v165")) |f| {
                std.log.info("batched rollback: uint4 vectorized fn_late_roll_lanes_v165 ({s}=1)", .{v165_late_roll_v4_env});
                break :blk f;
            } else |_| {}
            break :blk k.batch.function("fn_late_roll_lanes") catch null;
        } else k.batch.function("fn_late_roll_lanes") catch null;
        k.thor_select = try thor_select.ThorSelect.load(d);
        errdefer if (k.thor_select) |*t| t.unload();
        if (k.thor_select != null) std.log.info("prompt QSA selection: thor radix select from {d} rows (cc 11.0 default; {s}=0 keeps fn_qsa_select)", .{ thor_select.min_rows, thor_select.env });
        k.thor = try cuda.thor_experts.Thor.load(d, @intCast(sms));
        errdefer if (k.thor) |*t| t.unload();
        if (k.thor) |*t| {
            const two_rows = try t.twoFrom(wt.slots, wt.experts_n + 1);
            std.log.info("routed NVFP4 experts: thor tcgen05 W4A16, {d} D parts, variant {s} ({s}=0 keeps portable)", .{ t.parts, @tagName(t.variant), cuda.thor_experts.Thor.env });
            if (t.one != null) std.log.info("thor experts: two tiles/unit from {d} rows, one below ({s})", .{ two_rows, cuda.thor_experts.Thor.two_rows_env });
            if (t.ek_store) |es| std.log.info("thor experts: gate-up SwiGLU store {s} ({s}=cols kill switch)", .{ @tagName(es), cuda.thor_experts.Thor.ek_store_env });
            if (t.w4a4 != null) std.log.info("thor experts: native tcgen05 W4A4 from {d} rows ({s}=0 disables)", .{ cuda.thor_experts.Thor.w4a4_min_rows, cuda.thor_experts.Thor.w4a4_env });
            if (t.hasW4A4Y16V12()) std.log.info("thor experts (v12): native pre-packed UP-B8 + DN_Y16_v12 (tile={d}, {s}=0 keeps v11)", .{ t.w4_tile, cuda.thor_experts.Thor.v12_moe_env });
            if (t.exp != null) std.log.info("thor experts: expert-persistent lossless W4A16 from {d} rows ({s}=0 disables)", .{ cuda.thor_experts.Thor.exp_min_rows, cuda.thor_experts.Thor.exp_env });
        }
        k.thor_gdn = try thor_gdn.ThorGdn.load(d);
        errdefer if (k.thor_gdn) |*t| t.unload();
        if (k.thor_gdn != null) {
            std.log.info("prompt DeltaNet: thor tcgen05 chunked delta rule (cc 11.0 default; {s}=0 keeps fn_gdn_fused)", .{thor_gdn.env});
        }
        k.thor_hc = try thor_hc.ThorHc.load(d);
        errdefer if (k.thor_hc) |*t| t.unload();
        k.thor_hc_lean = cur_cap == 110 and thor_hc.wanted(if (std.c.getenv(thor_hc.lean_env)) |v| std.mem.span(v) else null);
        k.thor_moe_slots = if (cur_cap == 110) try thor_hc.slotsFrom(if (std.c.getenv(thor_hc.slots_env)) |v| std.mem.span(v) else null) else .fp32;
        if (k.thor_hc != null) std.log.info("prompt hyper-connection read-out: thor tcgen05 from {d} rows (cc 11.0 default; {s}=0 keeps lane)", .{ thor_hc.min_rows, thor_hc.env });
        if (k.thor_hc) |*h| {
            if (h.slots == .bf16) {
                const y16 = if (k.thor) |*t| try t.useY16() else false;
                if (y16) {
                    std.log.info("prompt MoE combine: bf16 routed slots ({s}=fp32 kill switch; store {s})", .{ thor_hc.slots_env, @tagName(k.thor.?.y16_store) });
                } else {
                    h.slots = .fp32;
                    k.thor_moe_slots = .fp32;
                }
            }
        } else if (cur_cap == 110 and wt.dims == 2048 and k.thor_moe_slots == .bf16) {
            const y16 = if (k.thor) |*t| try t.useY16() else false;
            if (y16) {
                std.log.info("prompt MoE combine (35B): bf16 routed slots ({s}=fp32 kill switch; store {s})", .{ thor_hc.slots_env, @tagName(k.thor.?.y16_store) });
            } else k.thor_moe_slots = .fp32;
        }
        k.thor_attn = try thor_attn.ThorAttn.load(d);
        errdefer if (k.thor_attn) |*t| t.unload();
        if (k.thor_attn) |ta| {
            if (ta.tc_fwd != null) {
                std.log.info("prompt attention rows: thor tcgen05 16-row union QSA {s} (fp8={s}, {s}=0/1; {s}=0 keeps {s})", .{ thor_attn.tc_d8_symbol, @tagName(ta.effectiveFp8Mode()), thor_attn.v12_mxf8_hv_env, thor_attn.tc_env, thor_attn.symbol });
            } else {
                std.log.info("prompt attention rows: thor row attention {s} (cc 11.0 default; {s}=0 keeps fn_attn_fused)", .{ thor_attn.symbol, thor_attn.env });
            }
        }
        k.fa4_union = try fa4_union.Fa4Union.load(d);
        errdefer if (k.fa4_union) |*t| t.unload();
        if (k.fa4_union) |fu| std.log.info("prompt attention rows: FA4 union forward ({s}=1; warm {d:.1} ms)", .{ fa4_union.env, fu.warm_ms });
        k.attn_prof = try fa4_union.Prof.init(d);
        errdefer if (k.attn_prof) |*p| p.deinit();
        if (k.attn_prof != null) std.log.info("{s}=1: per-launch attention events", .{fa4_union.prof_env});
        k.thor_scores = try thor_scores.ThorScores.load(d);
        errdefer if (k.thor_scores) |*t| t.unload();
        if (k.thor_scores != null) std.log.info("prompt indexer scores: thor tcgen05 {s} from {d} rows (cc 11.0 default; {s}=0 keeps qsa_tile)", .{ thor_scores.symbol, thor_scores.min_rows, thor_scores.env });
        k.kv_nvfp4 = try kv_nvfp4.KvNvfp4.load(d);
        errdefer if (k.kv_nvfp4) |*t| t.unload();
        if (k.kv_nvfp4 != null) std.log.info("KV cache: native sm_110a NVFP4 (gs=16, 144 B/head, 3.56x K+V compression; {s}=0 keeps bf16)", .{kv_nvfp4.env});
        k.gdn_recover = try gdn_recover.RecoverSsm.load(d);
        errdefer if (k.gdn_recover) |*t| t.unload();
        if (k.gdn_recover) |r| std.log.info("speculative DeltaNet: Thor bit-exact Rank-1 RecoverSSM (zero spare state, commit>{d}; {s}=0 disables)", .{ r.store_above, gdn_recover.env });
        k.thor_attn_lanes = try thor_attn_lanes.AttnLanes64.load(d);
        errdefer if (k.thor_attn_lanes) |*t| t.unload();
        if (k.thor_attn_lanes != null) std.log.info("shared attention: Thor 64-lane mixed contiguous+paged NVFP4 ({s}=0 disables)", .{thor_attn_lanes.env});
        return k;
    }

    /// A native projection over m rows on the lane (its 128-row tile for BF16 from qmmf.prompt_rows rows).
    pub fn nativeMatmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
        return k.native_lane.matmulOut(s, x, ldx, m, w, y, out, part);
    }

    /// TF_FLASHNEXT_PROFILE=1: each chunk's wall time (synchronized) and its host n-gram gather on stderr.
    pub fn profile() bool {
        // the startup check refused every malformed value already, so a plain default stands here
        return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROFILE", false) catch false;
    }

    /// The DeltaNet kernels for a layer's heads `h`: the full set, or the `_h8` twins for half; any other is refused.
    pub fn gdnSet(k: *const Kernels, h: Heads) error{RowShape}!*const Gdn {
        if (h.eql(.full)) return &k.gdn;
        if (h.eql(.half)) return &k.gdn_h8;
        return error.RowShape;
    }

    pub fn loadTfq3(k: *Kernels, d: *const cuda.Driver) !void {
        if (k.tfq3 == null) {
            var tk_mod = try cuda.tfq3.Kernels.load(d);
            errdefer tk_mod.unload();
            try tk_mod.reserve(512 * 2560, 0, 64 * 10 * 640);
            k.tfq3 = tk_mod;
        }
        if (k.tfq5 == null) {
            var tk5 = try cuda.tfq5.Kernels.load(d);
            errdefer tk5.unload();
            try tk5.reserveMoe(64 * 10 * 640);
            k.tfq5 = tk5;
        }
    }

    pub fn loadExl3(k: *Kernels, d: *const cuda.Driver) !void {
        if (k.exl3_linear == null) k.exl3_linear = try cuda.exl3.Linear.load(d);
        if (k.exl3_experts == null) k.exl3_experts = try cuda.exl3_experts.Experts.load(d);
        if (comptime has_thor_exl3_prefill) {
            if (k.thor_exl3_prefill == null) {
                k.thor_exl3_prefill = try ThorExl3Prefill.load(d);
            }
        }
    }

    pub fn deinit(k: *Kernels) void {
        if (k.thor_attn_lanes) |*t| t.unload();
        if (k.gdn_recover) |*t| t.unload();
        if (k.kv_nvfp4) |*t| t.unload();
        if (k.thor_scores) |*t| t.unload();
        if (k.attn_prof) |*p| p.deinit();
        if (k.fa4_union) |*t| t.unload();
        if (k.thor_attn) |*t| t.unload();
        if (k.thor_hc) |*t| t.unload();
        if (k.thor_gdn) |*t| t.unload();
        if (k.thor) |*t| t.unload();
        if (k.thor_select) |*t| t.unload();
        if (k.thor_exl3_prefill) |*t| t.unload();
        if (k.exl3_experts) |*t| t.unload();
        if (k.exl3_linear) |*t| t.unload();
        if (k.tfq5) |*t| t.unload();
        if (k.tfq3) |*t| t.unload();
        if (k.expert_tile) |*tile| tile.unload();
        k.fp8.unload();
        k.nvfp4.unload();
        k.native_lane.unload();
        k.batch.unload();
        k.rows.unload();
        k.experts.unload();
        k.tiles.unload();
        k.qmm.unload();
    }
};

test "a split layer's DeltaNet launches, the rollback replay's front and chain too, take the _h8 twins; a whole one today's" {
    const want = [_][:0]const u8{ "fn_gdn_front_h8", "fn_gdn_rows_h8", "fn_gdn_rows_to_h8", "fn_gdn_chain_tpr_h8", "fn_gdn_fused_h8", "fn_gdn_norm_h8" };
    const names = @typeInfo(Gdn).@"struct".field_names;
    inline for (names, want) |field, name| {
        try std.testing.expectEqualStrings(name, Gdn.symbol(field, "_h8"));
        try std.testing.expectEqualStrings(name[0 .. name.len - 3], Gdn.symbol(field, ""));
    }
    var driver: cuda.Driver = undefined;
    var k: Kernels = undefined;
    inline for (names, 0..) |field, i| {
        @field(k.gdn, field) = .{ .d = &driver, .handle = @ptrFromInt(0x100 + i) };
        @field(k.gdn_h8, field) = .{ .d = &driver, .handle = @ptrFromInt(0x200 + i) };
    }
    const half = try k.gdnSet(.half);
    const full = try k.gdnSet(.full);
    try std.testing.expectEqual(k.gdn_h8.front.handle, half.front.handle);
    try std.testing.expectEqual(k.gdn_h8.chain.handle, half.chain.handle);
    try std.testing.expectEqual(k.gdn.front.handle, full.front.handle);
    try std.testing.expectEqual(k.gdn.chain.handle, full.chain.handle);
    inline for (names) |field| try std.testing.expect(@field(half, field).handle != @field(full, field).handle);
    try std.testing.expectError(error.RowShape, k.gdnSet(.{ .nk = 4, .nv = 12, .q = 6, .kv = 1 }));
}

var caps_attribute_device: ?cuda.abi.Device = null;
var caps_ordinal_zero_queries: usize = 0;

fn capsCurrentDevice(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
    out.* = 7;
    return 0;
}

fn capsOrdinalDevice(out: *cuda.abi.Device, ordinal: c_int) callconv(.c) cuda.abi.Result {
    std.debug.assert(ordinal == 0);
    caps_ordinal_zero_queries += 1;
    out.* = 0;
    return 0;
}

fn capsAttribute(out: *c_int, attribute: cuda.abi.DeviceAttribute, device: cuda.abi.Device) callconv(.c) cuda.abi.Result {
    std.debug.assert(attribute == .multiprocessor_count);
    caps_attribute_device = device;
    out.* = switch (device) {
        0 => 11,
        7 => 73,
        else => 0,
    };
    return 0;
}

test "Flash Next expert caps: SM count follows the current context" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = capsCurrentDevice;
    d.api.cuDeviceGet = capsOrdinalDevice;
    d.api.cuDeviceGetAttribute = capsAttribute;
    caps_attribute_device = null;
    caps_ordinal_zero_queries = 0;
    const sms = try currentSmCount(&d);
    try std.testing.expectEqual(@as(c_int, 73), sms);
    try std.testing.expectEqual(@as(cuda.abi.Device, 7), caps_attribute_device.?);
    try std.testing.expectEqual(@as(usize, 0), caps_ordinal_zero_queries);
}

test "V16.5 TF_THOR_V165_LATE_ROLL_V4 env parsing defaults OFF and accepts 1/true/on" {
    const t = std.testing;
    try t.expect(!v165LateRollV4For(null));
    try t.expect(!v165LateRollV4For(""));
    try t.expect(!v165LateRollV4For("0"));
    try t.expect(!v165LateRollV4For("false"));
    try t.expect(!v165LateRollV4For("off"));
    try t.expect(v165LateRollV4For("1"));
    try t.expect(v165LateRollV4For("true"));
    try t.expect(v165LateRollV4For("TRUE"));
    try t.expect(v165LateRollV4For("on"));
    try t.expect(v165LateRollV4For(" 1 \n"));
}

test {
    _ = gdn_recover;
    _ = thor_attn_lanes;
}
