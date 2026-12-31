const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next CUDA module ownership and optional expert staging are kept together.
        const std = @import("std");
        const cuda = @import("cuda");
        const tk = @import("cuda_tile_kernels.zig");
        const state = @import("cuda_batch_state.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const cubin_qmm = state.cubin_qmm;
        const qmm_smem = state.qmm_smem;
        const chain_tpr_smem = state.chain_tpr_smem;
        const gdn_fused_smem = state.gdn_fused_smem;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        /// The DeltaNet kernels of one head geometry: the full heads', or their `_h8` twins'.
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

        /// Resolved once with the other kernel forms; malformed values were refused during startup.
        fn routedPlan() bool {
            return @import("sys").environment.read(bool, "TF_FLASHNEXT_ROUTED_PLAN", false) catch false;
        }

        /// Opt-in parallel-V bit-exact GDN prefill chain (`fn_gdn_chain_v8`, Qwen4-35B-A3B).
        pub const GdnVsplit = struct {
            mod: cuda.Module,
            chain_v8: cuda.Function,

            pub fn load(d: *const cuda.Driver) !GdnVsplit {
                const vs = @import("cuda_gdn_vsplit.zig");
                var mod = try cuda.Module.load(d, cuda.kernels.flashnext_gdn_vsplit);
                errdefer mod.unload();
                const chain_v8 = try mod.function(vs.symbol);
                try chain_v8.allowDynamicShared(vs.smem_bytes);
                return .{ .mod = mod, .chain_v8 = chain_v8 };
            }

            pub fn deinit(v: *GdnVsplit) void {
                v.mod.unload();
            }
        };

        /// The prompt pass's kernel forms, each switch read once at load: the pass and the disk key read these.
        pub const Forms = struct {
            gdn_fused: bool = true, // TF_FLASHNEXT_GDN_FUSED
            gdn_vsplit: bool = false, // TF_FLASHNEXT_GDN_VSPLIT
            qsa_int8: bool = false, // TF_FLASHNEXT_QSA_INT8
            routed_plan: bool = false, // TF_FLASHNEXT_ROUTED_PLAN
            gdn_chain_tpr: bool = false, // TF_FLASHNEXT_GDN_CHAIN_TPR
            hc_fuse: bool = true, // TF_FLASHNEXT_HC_FUSE
            in_pass: bool = true, // TF_FLASHNEXT_KEEP_INPASS
            readout_rows: usize = 64, // TF_FLASHNEXT_READOUT_ROWS (maxInt: never)
            fact_rows: usize = 64, // TF_FLASHNEXT_FACT_ROWS (maxInt: never)
            readout_fused: bool = true, // TF_FLASHNEXT_READOUT_FUSED
            tfq3_mma: bool = false, // TF_FLASHNEXT_TFQ3_MMA
            tfq5_mma: bool = false, // TF_FLASHNEXT_TFQ5_MMA

            pub fn resolve() Forms {
                return .{
                    .gdn_fused = @import("cuda_gdn_fused.zig").NS(S).on(),
                    .gdn_vsplit = @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_VSPLIT", false) catch false,
                    .qsa_int8 = @import("cuda_qsa_int8.zig").NS(S).on(),
                    .routed_plan = routedPlan(),
                    .gdn_chain_tpr = @import("cuda_gdn.zig").NS(S).chainTpr(),
                    .hc_fuse = @import("cuda_batch_hc.zig").NS(S).on(),
                    .in_pass = @import("cuda_lanes_snap.zig").NS(S).keepInPass(),
                    .readout_rows = @import("cuda_chunk.zig").NS(S).readoutTileRows(),
                    .fact_rows = @import("cuda_nvfp4_tile.zig").factRows(),
                    .readout_fused = @import("readout_fused.zig").on(),
                    .tfq3_mma = @import("sys").environment.read(bool, "TF_FLASHNEXT_TFQ3_MMA", false) catch false,
                    .tfq5_mma = @import("sys").environment.read(bool, "TF_FLASHNEXT_TFQ5_MMA", false) catch false,
                };
            }

            /// Routed TFQ3 MoE: grouped MMA when opted in on a layer without TFQ4 rows, else scalar kernels.
            pub fn tfq3Mma(f: Forms, has_tfq4: bool) bool {
                return f.tfq3_mma and !has_tfq4;
            }
        };

        fn currentSmCount(d: *const cuda.Driver) !c_int {
            var device: cuda.abi.Device = 0;
            try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
            var sms: c_int = 0;
            try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
            return sms;
        }

        pub const Kernels = struct {
            forms: Forms = .{},
            pdl: bool = false,
            qmm: cuda.Module,
            experts: cuda.Module,
            rows: cuda.Module,
            batch: cuda.Module,
            batch_h4: cuda.Module,
            /// The core's expert plan and its rows kernels.
            router: cuda.grouped.Router,
            moe: cuda.experts.RowsExperts,
            lane: cuda.Function,
            /// The prompt tiles that keep #952's bits (cuda_tile_kernels.zig).
            tiles: tk.TileKernels,
            /// qmmf's lane, BF16 projections from qmmf.prompt_rows rows on its 128-row tile.
            native_lane: cuda.qmmf.Lane,
            /// Same-input BF16/FP4/FP8 grouped projections on native_lane's module.
            native_group: ?cuda.qmmf_group.Group = null,
            /// MLX 8-bit group-32 kernels for native TFQ3 non-MoE projections.
            affine8_mod: cuda.Module,
            affine_prefill_mod: cuda.Module,
            affine4_pack_mod: cuda.Module,
            affine_n: cuda.qlinear.AffineNKernels,
            nvfp4: cuda.experts.Nvfp4Experts,
            /// Block-FP8 routed experts (the MTP head of NVIDIA's NVFP4 checkpoint; cuda_moe_native.zig).
            fp8: cuda.experts.Fp8Experts,
            /// Fused BF16 routed experts for the qwen4_moe MTP head.
            bf16: ?cuda.experts.Bf16Experts = null,
            /// TFQ3 routed experts (3/4/5-bit 2D-FWHT) when serving a TFQ3 checkpoint.
            tfq3: ?cuda.tfq3.Kernels = null,
            /// Opt-in grouped FP16 MMA TFQ3 routed MoE kernels (TF_FLASHNEXT_TFQ3_MMA).
            tfq3_mma: ?cuda.tfq3.moe_mma.Kernels = null,
            /// Grouped TFQ3 routed experts for passes past the per-pair kernels' row count.
            tfq3_experts: ?cuda.tfq3_groups.Experts = null,
            /// TFQ5 routed experts (1.5..5.0 bpw Gaussian Trellis) when serving a TFQ5 checkpoint.
            tfq5: ?cuda.tfq5.Kernels = null,
            /// GPTQ int4 routed experts when serving a GPTQ int4 checkpoint (cuda_int4_moe.zig).
            int4: ?cuda.int4.Kernels = null,
            /// EXL3 routed experts (1..8 bpw trellis) when serving an EXL3 checkpoint.
            exl3: ?cuda.exl3_experts.Experts = null,
            /// TFQ5 routed experts grouped by expert for passes over cuda.tfq5_prompt.max_pair_rows rows.
            tfq5_grouped: ?cuda.tfq5_prompt.Grouped = null,
            expert_tile: ?cuda.experts_tile.Tile = null,
            /// Opt-in parallel-V bit-exact GDN prefill chain (TF_FLASHNEXT_GDN_VSPLIT=1, Qwen4-35B-A3B).
            gdn_vsplit: ?GdnVsplit = null,
            /// Opt-in 0-ULP two-pass INT8-g16 QSA block selector (TF_FLASHNEXT_QSA_INT8=1, sm_80+).
            qsa_int8: ?@import("cuda_qsa_int8.zig").NS(S).Kernels = null,
            /// The DeltaNet kernels for full heads, half heads (_h8), and TP=4 quarter heads (batch_h4).
            gdn: Gdn,
            gdn_h8: Gdn,
            gdn_h4: Gdn,
            gdn_prompt: ?cuda.Function = null,
            /// TF_FLASHNEXT_KEEP_LATE (whole heads only): the front into a pending-row log and ReplaySSM chains.
            front_log: cuda.Function,
            chain_late: cuda.Function,
            chain_late_2: cuda.Function,
            /// A shared pass's lanes in one launch a DeltaNet step (TF_FLASHNEXT_GDN_LANES).
            lanes_keep: cuda.Function,
            lanes_front: cuda.Function,
            lanes_chain: cuda.Function,
            lanes_shift: cuda.Function,
            ple_shift_lanes: cuda.Function,
            copy_taps_lanes: cuda.Function,
            /// A rolled-back lane's conv windows and n-gram tail in one launch (pending rows).
            late_roll: cuda.Function,
            sum: cuda.Function,
            moe_sum: cuda.Function,
            copy_cols: cuda.Function,
            ep_picks: cuda.Function,
            shift: cuda.Function,
            /// Each sparse row's top blocks (attention._select / _select_tiles), native.
            select: cuda.Function,
            select_lanes: cuda.Function,
            /// fn_qsa_select over a cluster of CTAs a row (sm_90 on): a few long rows, the same ids.
            select_cl: ?cuda.Function,

            pub fn load(d: *const cuda.Driver) !Kernels {
                if (!cuda.kernels.available) return error.BuiltWithoutKernels;
                // the setting's words 0, 1 and 2 are Mode's off, up and both, in order
                const tile_mode: cuda.experts_tile.Mode = @fromBackingInt(@intCast(try @import("sys").environment.read(u32, "TF_FLASHNEXT_PROMPT_EXPERT_TILE", 0)));
                var k: Kernels = undefined;
                k.forms = Forms.resolve();
                k.tfq3 = null;
                k.tfq3_mma = null;
                k.tfq3_experts = null;
                k.tfq5 = null;
                k.int4 = null;
                k.exl3 = null;
                k.pdl = try @import("cuda_pdl.zig").read(d);
                k.tfq5_grouped = null;
                k.expert_tile = null;
                k.gdn_vsplit = null;
                k.native_group = null;
                k.gdn_prompt = null;
                const none_mod: cuda.Module = .{ .d = d, .handle = null };
                const none_fn: cuda.Function = .{ .d = d, .handle = null };
                const cap = try d.currentCapability();
                k.qmm = if (cap >= 80 and cuda.kernels.qmm.len > 0) try cuda.Module.load(d, cuda.kernels.qmm) else none_mod;
                errdefer if (k.qmm.handle != null) k.qmm.unload();
                k.experts = try cuda.Module.load(d, cuda.kernels.experts);
                errdefer k.experts.unload();
                k.rows = if (cap >= 80 and cuda.kernels.experts_rows.len > 0) try cuda.Module.load(d, cuda.kernels.experts_rows) else none_mod;
                errdefer if (k.rows.handle != null) k.rows.unload();
                k.batch = try cuda.Module.load(d, if (flashnext_geom.isQwen4Moe(S)) cuda.kernels.flashnext_batch_qwen4 else cuda.kernels.flashnext_batch);
                errdefer k.batch.unload();
                const h4_img = if (flashnext_geom.isQwen4Moe(S)) cuda.kernels.flashnext_batch_qwen4_h4 else cuda.kernels.flashnext_batch_h4;
                k.batch_h4 = if (cap == 70 and h4_img.len > 0) try cuda.Module.load(d, h4_img) else none_mod;
                errdefer if (k.batch_h4.handle != null) k.batch_h4.unload();
                if (k.qmm.handle != null) {
                    k.lane = try k.qmm.function(cubin_qmm);
                    try k.lane.allowDynamicShared(qmm_smem);
                } else {
                    k.lane = none_fn;
                }
                k.tiles = try tk.TileKernels.load(d, flashnext_geom.isQwen4Moe(S));
                errdefer k.tiles.unload();
                k.router = try cuda.grouped.Router.resolve(k.experts);
                if (k.rows.handle != null) {
                    k.moe = try cuda.experts.RowsExperts.resolve(k.rows);
                } else {
                    k.moe = .{ .up_fn = none_fn, .down_fn = none_fn, .up_idx_fn = none_fn, .down_idx_fn = none_fn };
                }
                k.native_lane = try cuda.qmmf.Lane.load(d, cap / 10); // the current device: its tiles
                errdefer k.native_lane.unload();
                k.native_lane.pdl = k.pdl;
                k.native_group = try cuda.qmmf_group.Group.load(&k.native_lane);
                const bf16 = try @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_BF16", true);
                if (bf16) try k.native_lane.loadPrompt(d); // the shapes qmmf-prompt-bench times
                const sms = try currentSmCount(d);
                const have_affine = cap >= 80 and cuda.kernels.affine8.len > 0 and cuda.kernels.affine_prefill.len > 0;
                k.affine8_mod = if (have_affine) try cuda.Module.load(d, cuda.kernels.affine8) else none_mod;
                errdefer if (k.affine8_mod.handle != null) k.affine8_mod.unload();
                k.affine_prefill_mod = if (have_affine) try cuda.Module.load(d, cuda.kernels.affine_prefill) else none_mod;
                errdefer if (k.affine_prefill_mod.handle != null) k.affine_prefill_mod.unload();
                k.affine4_pack_mod = if (have_affine) try cuda.Module.load(d, cuda.kernels.affine4_pack) else none_mod;
                errdefer if (k.affine4_pack_mod.handle != null) k.affine4_pack_mod.unload();
                if (have_affine) {
                    k.affine_n = try cuda.qlinear.AffineNKernels.resolveWithSplit(d, k.affine8_mod, k.affine_prefill_mod, k.affine4_pack_mod, @intCast(sms), cap == 121, true);
                } else {
                    k.affine_n = .{
                        .gemv_fns = @splat(none_fn),
                        .split_fns = @splat(none_fn),
                        .prefill_fns = @splat(none_fn),
                        .g32_gemv_fns = @splat(none_fn),
                        .g32_split_fns = @splat(none_fn),
                        .g32_prefill_fns = @splat(none_fn),
                        .g32_prefill_fold_fns = @splat(none_fn),
                        .pack4_fn = none_fn,
                        .pack8_fn = none_fn,
                        .pack8_g32_fn = none_fn,
                        .packn_fn = none_fn,
                        .widen_fn = none_fn,
                        .scales_fn = none_fn,
                        .gemv_blocks = @splat(0),
                        .g32_gemv_blocks = @splat(0),
                        .sms = 0,
                        .split = null,
                        .pdl = false,
                    };
                }
                errdefer if (k.affine8_mod.handle != null) k.affine_n.deinit();
                k.nvfp4 = try cuda.experts.Nvfp4Experts.load(d, @intCast(sms));
                errdefer k.nvfp4.unload();
                if (cuda.kernels.fp8_experts.len > 0) {
                    k.fp8 = try cuda.experts.Fp8Experts.load(d, @intCast(sms));
                } else {
                    k.fp8 = .{ .mod = none_mod, .fns = @splat(@splat(none_fn)), .resident = @splat(@splat(0)) };
                }
                errdefer if (k.fp8.mod.handle != null) k.fp8.unload();
                k.bf16 = if (flashnext_geom.isQwen4Moe(S) and cuda.kernels.experts_bf16.len > 0) try cuda.experts.Bf16Experts.load(d, @intCast(sms)) else null;
                errdefer if (k.bf16) |*b| b.unload();
                if (tile_mode != .off) k.expert_tile = try cuda.experts_tile.Tile.load(d, @intCast(sms), tile_mode);
                errdefer if (k.expert_tile) |*tile| tile.unload();
                if (k.forms.gdn_vsplit and flashnext_geom.isQwen4Moe(S)) k.gdn_vsplit = try GdnVsplit.load(d);
                errdefer if (k.gdn_vsplit) |*v| v.deinit();
                if (cap >= 80 and k.forms.qsa_int8 and cuda.kernels.flashnext_qsa_int8.len > 0) k.qsa_int8 = try @import("cuda_qsa_int8.zig").NS(S).Kernels.load(d);
                errdefer if (k.qsa_int8) |*q| q.deinit();
                k.sum = try k.batch.function("fn_sum_slices");
                k.moe_sum = try k.batch.function("fn_moe_sum");
                k.copy_cols = try k.batch.function("fn_copy_cols");
                k.ep_picks = try k.batch.function("fn_ep_picks");
                k.shift = try k.batch.function("fn_shift_window");
                k.select = try k.batch.function("fn_qsa_select");
                k.select_lanes = try k.batch.function("fn_qsa_select_lanes");
                k.select_cl = if (cap >= 90) try k.batch.function("fn_qsa_select_cl") else null;
                k.gdn = try Gdn.load(k.batch, "");
                k.gdn_h8 = try Gdn.load(k.batch, "_h8");
                if (k.batch_h4.handle != null) {
                    k.gdn_h4 = try Gdn.load(k.batch_h4, "");
                } else {
                    inline for (@typeInfo(Gdn).@"struct".field_names) |f| @field(k.gdn_h4, f) = none_fn;
                }
                k.gdn_prompt = try k.batch.function("fn_gdn_rows_prompt");
                k.front_log = try k.batch.function("fn_gdn_front_log");
                k.chain_late = try k.batch.function("fn_gdn_rows_late");
                k.chain_late_2 = try k.batch.function("fn_gdn_rows_late_2");
                k.lanes_keep = try k.batch.function("fn_gdn_lanes_keep");
                k.lanes_front = try k.batch.function("fn_gdn_lanes_front");
                k.lanes_chain = try k.batch.function("fn_gdn_lanes_chain");
                k.lanes_shift = try k.batch.function("fn_gdn_lanes_shift");
                k.ple_shift_lanes = try k.batch.function("fn_ple_shift_lanes");
                k.copy_taps_lanes = try k.batch.function("fn_copy_taps_lanes");
                k.late_roll = try k.batch.function("fn_late_roll");
                return k;
            }

            /// A native projection over m rows on the lane (its 128-row tile for BF16 from qmmf.prompt_rows rows).
            pub fn nativeMatmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
                return k.native_lane.matmulOut(s, x, ldx, m, w, y, out, part);
            }

            /// Resident native projection (`qmmf` or g32 `affine8`) over m rows into BF16/FP32 `y`.
            pub fn projectionMatmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: @import("cuda_prompt_wt.zig").NS(S).Q4, y: u64, part: u64, out: cuda.qmmf.Out) !void {
                if (w.native) |native| return k.nativeMatmul(s, x, ldx, m, native, y, part, out);
                if (w.affine8) |a8| {
                    if (k.affine_n.g32_gemv_fns[0].handle == null) return error.UnsupportedQuantization;
                    return k.affine_n.matmulG32(s, x, ldx, a8, y, m, out == .f32);
                }
                return error.UnexpectedTensor;
            }

            /// TF_FLASHNEXT_PROFILE=1: each chunk's wall time (synchronized) and its host n-gram gather on stderr.
            pub fn profile() bool {
                // the startup check refused every malformed value already, so a plain default stands here
                return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROFILE", false) catch false;
            }

            /// TF_FLASHNEXT_ROUND_PROFILE=1: each pass time by part on the stream clock (cuda_round_prof.zig).
            pub fn roundProfile() bool {
                return @import("sys").environment.read(bool, "TF_FLASHNEXT_ROUND_PROFILE", false) catch false;
            }

            /// The DeltaNet kernels for a layer's heads `h`: full, `_h8` for half, or `batch_h4` for quarter.
            pub fn gdnSet(k: *const Kernels, h: Heads) error{RowShape}!*const Gdn {
                if (h.eql(.full)) return &k.gdn;
                if (h.eql(.half)) return &k.gdn_h8;
                if (h.eql(.quarter)) return if (k.gdn_h4.front.handle != null) &k.gdn_h4 else error.RowShape;
                return error.RowShape;
            }

            pub fn loadTfq3(k: *Kernels, d: *const cuda.Driver) !void {
                if (k.tfq3 == null) {
                    var tk_mod = try cuda.tfq3.Kernels.load(d);
                    errdefer tk_mod.unload();
                    if (try @import("sys").environment.read(bool, "TF_GLM_TFQ3_GROUPED_MOE", false)) try tk_mod.loadOpt(k.pdl);
                    const xrot_rows: usize = if (k.forms.tfq3_mma) blk: {
                        const chunks = @import("cuda_chunk.zig").NS(S);
                        const busy = chunks.chunkRows() catch state.default_chunk;
                        const solo = chunks.soloRows(busy, true) catch busy;
                        break :blk @max(@as(usize, 512), solo);
                    } else state.default_chunk;
                    // default prompt chunk's rotated rows at the checkpoint's width
                    try tk_mod.reserve(@max(xrot_rows, state.default_chunk) * wt.dims, 0, 64 * 10 * wt.moe_w);
                    k.tfq3_experts = try cuda.tfq3_groups.Experts.resolve(&tk_mod);
                    if (k.forms.tfq3_mma) k.tfq3_mma = try cuda.tfq3.moe_mma.Kernels.resolve(tk_mod.mod_moe);
                    k.tfq3 = tk_mod;
                }
                if (k.tfq5 == null) {
                    var tk5 = try cuda.tfq5.Kernels.load(d);
                    errdefer tk5.unload();
                    try tk5.reserveMoe(64 * 10 * 640);
                    k.tfq5_grouped = try cuda.tfq5_prompt.Grouped.init(tk5.mod);
                    k.tfq5 = tk5;
                }
            }

            /// The int4 routed experts' kernels, loaded for a GPTQ int4 checkpoint; one boot line says what they took.
            pub fn loadInt4(k: *Kernels, d: *const cuda.Driver, world: usize) !void {
                if (k.int4 != null) return;
                var ik = try cuda.int4.Kernels.load(d);
                errdefer ik.deinit();
                std.log.info("flashnext: int4 routed experts: decode forms; tensor parallel: {s}", .{
                    if (world == 1) "not in use" else "refused (--tp 1 only)",
                });
                k.int4 = ik;
            }

            pub fn loadExl3(k: *Kernels, d: *const cuda.Driver) !void {
                if (k.exl3 == null) {
                    k.exl3 = try cuda.exl3_experts.Experts.load(d);
                }
            }

            pub fn deinit(k: *Kernels) void {
                if (k.int4) |*t| t.deinit();
                if (k.exl3) |*e| e.unload();
                if (k.tfq5) |*t| t.unload();
                if (k.tfq3) |*t| t.unload();
                if (k.qsa_int8) |*q| q.deinit();
                if (k.gdn_vsplit) |*v| v.deinit();
                if (k.expert_tile) |*tile| tile.unload();
                if (k.bf16) |*b| b.unload();
                if (k.fp8.mod.handle != null) k.fp8.unload();
                k.nvfp4.unload();
                if (k.affine8_mod.handle != null) {
                    k.affine_n.deinit();
                    k.affine4_pack_mod.unload();
                    k.affine_prefill_mod.unload();
                    k.affine8_mod.unload();
                }
                k.native_lane.unload();
                if (k.batch_h4.handle != null) k.batch_h4.unload();
                k.batch.unload();
                if (k.rows.handle != null) k.rows.unload();
                k.experts.unload();
                k.tiles.unload();
                if (k.qmm.handle != null) k.qmm.unload();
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
                @field(k.gdn_h4, field) = .{ .d = &driver, .handle = @ptrFromInt(0x300 + i) };
            }
            const half = try k.gdnSet(.half);
            const full = try k.gdnSet(.full);
            const quarter = try k.gdnSet(.quarter);
            try std.testing.expectEqual(k.gdn_h8.front.handle, half.front.handle);
            try std.testing.expectEqual(k.gdn_h8.chain.handle, half.chain.handle);
            try std.testing.expectEqual(k.gdn_h4.front.handle, quarter.front.handle);
            try std.testing.expectEqual(k.gdn_h4.chain.handle, quarter.chain.handle);
            try std.testing.expectEqual(k.gdn.front.handle, full.front.handle);
            try std.testing.expectEqual(k.gdn.chain.handle, full.chain.handle);
            inline for (names) |field| {
                try std.testing.expect(@field(half, field).handle != @field(full, field).handle);
                try std.testing.expect(@field(quarter, field).handle != @field(half, field).handle);
            }
            try std.testing.expectError(error.RowShape, k.gdnSet(.{ .nk = 2, .nv = 6, .q = 3, .kv = 1 }));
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

        test {
            _ = @import("cuda_int4_experts.zig").NS(S);
        }
    };
}
