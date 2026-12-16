//! AGX Thor's (sm_110) routed NVFP4 experts on tcgen05 (thor_experts.cu): production's sm_110 formula, W4A16, on the
//! packed blocks every NVFP4 kernel reads. It takes every call of a layer it qualifies for, decode and prompt alike, so a
//! row's bits never depend on the call; `TF_THOR_EXPERTS=0` keeps the portable kernels, and any other GPU never loads it.
const std = @import("std");
const abi = @import("abi.zig");
const experts = @import("experts.zig");
const grouped = @import("grouped.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const memory = @import("memory.zig");
const graph_ = @import("graph.zig");
const stream_ = @import("stream.zig");
const driver_ = @import("driver.zig");

const Function = module.Function;
const Module = module.Module;
const Stream = stream_.Stream;
const Event = stream_.Event;

pub const Thor = struct {
    mod: Module,
    fns: [4]Function, // gate-up and fp32 down on 16-pair items, then on 64-pair items
    sms: usize,
    parts: usize,
    smem16: u32 = smem(16), // dynamic shared bytes of the 16-pair entries (a variant's own stages and stage size)
    smem64: u32 = smem(64), // dynamic shared bytes of the 64-pair entries (useTwoTiles: smemTwo())
    tiles64: usize = 1, // channel tiles a unit of the 64-pair entries (useTwoTiles: 2)
    variant: Variant = .base, // the p1 kernel's variant (parts 1); base on parts 2
    /// Its 64-pair entries gather their rows by TMA (useTma): each prompt call passes the rows' tensor map, encoded here.
    rows_map: ?Encode = null,
    /// meb (keepOne): mea's one-tile 64-pair entries, for prompt calls under `two_items` items (twoFrom); `fns` takes two
    /// channel tiles a unit. null: every prompt call takes `fns`.
    one: ?[2]Function = null,
    two_items: usize = 0,
    /// useY16: the variant's 64-pair fp32 down entries with the sums stored as bf16 slots (V_Y16): [0] one-tile, [1] fns.
    y16: ?[2]Function = null,
    y16_store: Y16Store = default_y16_store,
    /// useEkStore: the store of the two-tile gate-up entry in `fns` (mek: _ekp or _ek); null: the variant's own entry.
    ek_store: ?EkStore = null,
    /// Expert-persistent lossless W4A16 entries (chunked per-expert items, TPU=4 N=96 UP, TPU=8 N=128 DOWN, L2-cached W).
    exp: ?Exp = null,
    /// Native sm_110a tcgen05 W4A4 entries (kind::mxf4nvf4.block_scale.block16, 1,030 TFLOPS); gated on --mxfp8 / TF_THOR_MOE_W4A4.
    w4a4: ?W4A4 = null,
    /// High-batch G=8/PARTS=2 (KPP=8 bit-exact) 36 KiB bulk + dynamic work-stealing W4A16 entries (NMAX=32 and NMAX=64).
    b36_32: ?B36 = null,
    b36_64: ?B36 = null,
    /// 256-byte zero-initialized self-resetting dynamic CTA work-stealing counter `[next_u, done_ctas]`.
    dyn_ctr: ?memory.DeviceBuffer = null,
    /// Max tokens per grouped expert item for Exp (caps Zipfian hot-expert tail stragglers; default 384 = lcm(64,96,128)).
    exp_tile: usize = default_exp_tile,
    /// Max tokens per grouped expert item for W4A4 (default 512 = 4 full N=128 chunks -> balanced Zipfian load + high W_up reuse).
    w4_tile: usize = default_w4_tile,
    /// Optional override for tf_thor_down_w4a4_sum_dyn channel-group TPU (0: L2-adaptive from M).
    w4_sum_tpu: i32 = 0,
    /// v12 Track M2 native pre-packed tcgen05 MoE entries (UP-B8 + token-banded L2-co-resident DN_SUM, 0 unpack warps).
    w4_v12: ?W4V12 = null,
    /// v13 Track V13-F4 2-CTA Cluster TMA Multicast MoE entries (`__cluster_dims__(2,1,1)`, 10 TPC pairs, DN_Y8, B=4/TPU=4 DN_SUM).
    w4_v13: ?W4V13 = null,
    /// v13 Track V13-F4 unified native pre-packed W4A16 decode & medium-batch entries (eliminates +17.3 GiB duplicate BLK=576!).
    nat_decode: ?NativeDecode = null,
    /// 24 MiB L2 persisting window driver hook for pinning X_q during UP-v13 (optional; no-op if driver lacks symbol).
    stream_set_attr: ?StreamSetAttr = null,
    max_l2_window_bytes: usize = 0,
    v13_l2_pin: bool = false,
    /// 256 KiB persistent device worklist buffer for token-banded DN_SUM (`band_offs[0..64)` + `band_items[64..)`).
    band_buf: ?memory.DeviceBuffer = null,
    /// Lazy per-layer native packed weight cache keyed by `(l.up, l.down)` or `(l.up_scale, l.down_scale)` (freed in `unload`).
    native_cache: ?*NativeCache = null,
    /// Optional override for token-band count in DN_SUM v12/v13 (0: auto ceil(M / 8192)).
    dn_bands: i32 = 0,
    /// Optional per-band sub-item split cap in band_bounds (default 1024; 0: 1 item per expert per band).
    dn_band_tile: i32 = 1024,
    dn_band_tile_set: bool = false,
    /// DN_SUM v12/v13 launch schedule: 0 = single 20-CTA cg-outer/band-inner launch, 1 = cg launches, 2 = cg*B epoch launches.
    dn_v12_mode: u8 = 0,
    /// V15-P1 2-CTA Cluster Epoch-Synchronized L2-Fit DN_SUM toggle (`TF_THOR_V15_MOE_DN_SUM=1` or `TF_THOR_V15=1`).
    v15_dn_sum_on: bool = false,
    /// V15.1 single-band (B=1, 1.0x W_down) FP32 DN_SUM toggle (`TF_THOR_V151_MOE_DN_SUM_B1=1`, default OFF).
    v151_dn_sum_b1_on: bool = false,
    /// V15.1 single-band (B=1, 1.0x W_down) native Blackwell BF16x2 REDG DN_SUM toggle (`TF_THOR_V151_MOE_DN_SUM_BF16=1`, default OFF).
    v151_dn_sum_bf16_on: bool = false,
    /// V16-P3c-MoE lossless SMEM bank-fix + balanced L2-pinned UP-v16 toggle (`TF_THOR_V16_MOE_UP_BANKFIX=1` / `TF_THOR_V16_UP_BANKFIX=1`, default OFF).
    v16_up_bankfix_on: bool = false,
    /// V16-P3c-MoE X_q persisting L2 window cap during UP-v16 (`TF_THOR_V16_UP_L2_PIN_MB`, default 16 MiB so 11.25 MiB W_up + 4 MiB XSF fit in 16 MiB normal L2!).
    v16_up_l2_pin_bytes: usize = v16_default_up_l2_pin_bytes,
    /// V16.1 L2-resident <= 16 MiB FP32 scratch tile -> BF16 flush+zero DN_SUM toggle (`TF_THOR_V161_MOE_DN_L2SUM=1`, default OFF).
    v161_dn_l2sum_on: bool = false,
    /// V16.1 requested token band count (`TF_THOR_V161_L2SUM_BANDS`, default 2; auto-scaled up so tile stays <= 16 MiB).
    v161_l2sum_bands: usize = v161_l2sum_default_bands,
    /// V16.1 requested col-group count (`TF_THOR_V161_L2SUM_CG`, default 8 -> 256 cols/tile).
    v161_l2sum_cg: usize = v161_l2sum_default_cg,
    /// V16.1 optional loop order override (`TF_THOR_V161_L2SUM_ORDER=cg` for cg-outer, default band-outer).
    v161_l2sum_cg_outer: bool = false,
    /// V16.2 strictly deterministic Q23.40 int64 L2-resident MoE down scratch (`TF_THOR_V162_L2SUM_DET=1`, default OFF).
    v162_dn_l2sum_det_on: bool = false,
    /// V16.2 requested token band count (`TF_THOR_V162_L2SUM_BANDS`, default 1 -> auto-scales to <= 16 MiB tile).
    v162_l2sum_bands: usize = v162_l2sum_default_bands,
    /// V16.2 requested col-group count (`TF_THOR_V162_L2SUM_CG`, default 8 -> 256 cols/tile).
    v162_l2sum_cg: usize = v162_l2sum_default_cg,
    /// V16.2 optional loop order override (`TF_THOR_V162_L2SUM_ORDER=cg` for cg-outer, default band-outer).
    v162_l2sum_cg_outer: bool = false,
    /// V16.2 CUDA Graph capture around (band_bounds + tile_zero + epochs*(down_l2det + flush_zero)) (`TF_THOR_V162_L2SUM_GRAPH`, default ON when L2SUM_DET=1).
    v162_l2sum_graph: bool = true,
    /// Lazy per-(stream, layer, ptrs, n) CUDA Graph cache for V16.2 L2SUM_DET (null when OFF; freed in `unload`).
    l2det_graphs: ?*L2DetGraphCache = null,
    /// V17 MoE UP V2 toggle (`TF_THOR_V17_MOE_UP_V2=1`, default OFF): 0-SMEM inv_e4m3, 0-conflict epi/SFPROD, PROTO-1 L2 hints.
    v17_up_v2_on: bool = false,
    /// V17 UP V2 L2 evict_last row cap for X_q (`TF_THOR_V17_UP_XQ_KEEP_MB`, default 12 MiB; 0 = stream all X_q evict_first).
    v17_up_xq_keep_mb: usize = v17_up_default_xq_keep_mb,
    /// Opt-in V17 Zero-Y16 vectorized 128-bit REDG L2-striped MoE S2 (`TF_THOR_V17_L2_MOE_PAIR=1`, default OFF).
    v17_l2_moe_pair_on: bool = false,
    /// V17 L2 S2 reduction mode (`TF_THOR_V17_L2_MOE_MODE`: f16 | pair4_f16 | pair4_bf16 | f32).
    v17_l2_moe_mode: V17L2Mode = .f16,
    /// Optional explicit band count (`TF_THOR_V17_L2_MOE_BANDS`, 0 = auto target <= 16 MiB tile).
    v17_l2_moe_bands: usize = 0,
    /// Column-group count (`TF_THOR_V17_L2_MOE_CG`, 0 = mode default: f16=4, f32/pair4=8).
    v17_l2_moe_cg: usize = 0,
    /// Epoch loop order (`TF_THOR_V17_L2_MOE_ORDER=cg` for cg-outer; default band-outer).
    v17_l2_moe_cg_outer: bool = false,
    /// Graphed epoch loop for V17 L2Pair (`TF_THOR_V17_L2_MOE_GRAPH`, default true when opted in).
    v17_l2_moe_graph: bool = true,
    /// Optional persisting L2 pin on <=16 MiB accumulator tile (`TF_THOR_V17_L2_MOE_PIN`, default false: -8 ms faster & PROTO-1 clean).
    v17_l2_moe_pin: bool = false,
    /// Scoreboard-safe post-STG `discard.global.L2` inside S2/fold (`TF_THOR_V17_L2_DISCARD`, default true when L2_MOE_PAIR=1).
    v17_l2_discard: bool = true,
    /// V18 Track 1 100% Deterministic W-Resident-SMEM 128-bit Vector L2-Folded MoE S2 (`TF_THOR_V18_MOE_S2_DET=1`, default OFF).
    v18_s2_det_on: bool = false,
    /// V18 S2 deterministic accumulator mode (`TF_THOR_V18_MOE_S2_MODE`: v4f32 | v4f16, default v4f32).
    v18_s2_mode: V18DetMode = .v4f32,
    /// V18 S2 fixed-point shift override (`TF_THOR_V18_MOE_S2_Q16_SHIFT`, 0 = auto: v4f32=13, v4f16=5).
    v18_s2_q_shift: u5 = 0,
    /// V18 S2 L2 scratch tile cap in MiB (`TF_THOR_V18_MOE_S2_TILE_MB`, default 24; clamped 8..32).
    v18_s2_tile_mb: usize = v18_s2_default_tile_mb,
    /// V18 S2 explicit band count override (`TF_THOR_V18_MOE_S2_BANDS`, 0 = auto).
    v18_s2_bands: usize = 0,
    /// V18 S2 explicit col-group count override (`TF_THOR_V18_MOE_S2_CG`, 0 = mode default: v4f32=4, v4f16=4).
    v18_s2_cg: usize = 0,
    /// V18 S2 epoch loop order (`TF_THOR_V18_MOE_S2_ORDER=cg` for cg-outer; default band-outer).
    v18_s2_cg_outer: bool = false,
    /// V18 S2 CUDA Graph capture around epoch loop (`TF_THOR_V18_MOE_S2_GRAPH`, default true when S2_DET=1).
    v18_s2_graph: bool = true,
    /// V18 S2 post-STG `discard.global.L2` (`TF_THOR_V18_MOE_S2_DISCARD`, default true when S2_DET=1).
    v18_s2_discard: bool = true,
    /// V18 S2 L2-hot `evict_last` Y_sum handoff mode (`TF_THOR_V18_MOE_S2_L2HOT_LAST`: 0=off, 1=last band, 2=all).
    v18_s2_l2hot_mode: u8 = 0,

    pub const Exp = struct { up: Function, down: Function, down16: Function };
    pub const B36 = struct { up: Function, down: Function, down16: Function };
    pub const W4A4 = struct {
        quant: Function,
        up: Function,
        down: Function,
        down16: Function,
        up_dyn: ?Function = null,
        down_dyn: ?Function = null,
        down16_dyn: ?Function = null,
        down_sum_dyn: ?Function = null,
    };
    pub const W4V12 = struct {
        pack_up: Function,
        pack_down: Function,
        band_bounds: Function,
        up_v12: Function,
        down_sum_v12: Function,
        down_y16_v12: ?Function = null,
    };
    pub const W4V13 = struct {
        up_v13: Function,
        down_y16_v13: Function,
        down_sum_v15: ?Function = null,
        down_sum_bf16_v151: ?Function = null,
        up_v16: ?Function = null,
        down_sum_l2tile_v161: ?Function = null,
        f32_tile_zero_v161: ?Function = null,
        f32_tile_to_bf16_zero_v161: ?Function = null,
        down_sum_l2det_v162: ?Function = null,
        i64_tile_to_bf16_zero_v162: ?Function = null,
        up_v17: ?Function = null,
        down_l2f16_v17: ?Function = null,
        down_l2pair4_f16_v17: ?Function = null,
        down_l2pair4_bf16_v17: ?Function = null,
        down_l2f32_v17: ?Function = null,
        fold_l2f16_v17: ?Function = null,
        fold_l2pair4_f16_v17: ?Function = null,
        fold_l2pair4_bf16_v17: ?Function = null,
        fold_l2f32_v17: ?Function = null,
        l2_discard_v17: ?Function = null,
        down_v18_det_v4f32: ?Function = null,
        down_v18_det_v4f16: ?Function = null,
        fold_v18_det_v4f32: ?Function = null,
        fold_v18_det_v4f16: ?Function = null,
    };
    pub const NativeDecode = struct {
        up16: Function,
        down16: Function,
        down16_16: Function,
        up32: Function,
        down32: Function,
        down32_16: Function,
        up64: Function,
        down64: Function,
        down64_16: Function,
    };
    const cu_stream_attr_access_policy_window: c_int = 1;
    const cu_access_property_normal: c_int = 0;
    const cu_access_property_persisting: c_int = 2;
    const cu_limit_persisting_l2_cache_size: c_int = 6;
    const cu_dev_attr_max_persisting_l2_cache_size: c_int = 108;
    const cu_dev_attr_max_access_policy_window_size: c_int = 109;
    const AccessPolicyWindow = extern struct {
        base_ptr: ?*anyopaque = null,
        num_bytes: usize = 0,
        hit_ratio: f32 = 0.0,
        hit_prop: c_int = cu_access_property_normal,
        miss_prop: c_int = cu_access_property_normal,
    };
    const StreamAttrValue = extern union {
        pad: [64]u8,
        window: AccessPolicyWindow,
    };
    const StreamSetAttr = *const fn (abi.Stream, c_int, *const StreamAttrValue) callconv(.c) abi.Result;
    const CtxSetLimit = *const fn (c_int, usize) callconv(.c) abi.Result;
    const DeviceGetAttrRaw = *const fn (*c_int, c_int, abi.Device) callconv(.c) abi.Result;
    pub const W4Scratch = struct {
        act_q: u64,
        act_sf: u64,
        x_q: u64,
        x_sf: u64,
        x_invgs: u64,
    };
    pub const NativeLayer = struct {
        src_up: u64,
        src_down: u64,
        src_up_scale: u64 = 0,
        src_down_scale: u64 = 0,
        w_up_fp4: memory.DeviceBuffer,
        w_up_sfa: memory.DeviceBuffer,
        w_dn_fp4: memory.DeviceBuffer,
        w_dn_sfa: memory.DeviceBuffer,
        tmx_w_up: TensorMap,
        tmx_w_dn: TensorMap,
        experts: usize,
        dims: usize,
        width: usize,

        pub fn free(self: *NativeLayer) void {
            self.w_dn_sfa.free();
            self.w_dn_fp4.free();
            self.w_up_sfa.free();
            self.w_up_fp4.free();
        }
    };
    pub const NativeCache = struct {
        d: *const driver_.Driver,
        len: usize = 0,
        entries: [64]NativeLayer = undefined,

        pub fn find(self: *const NativeCache, src_up: u64, src_down: u64) ?*const NativeLayer {
            for (self.entries[0..self.len]) |*e| {
                if (src_up != 0 and src_down != 0 and e.src_up == src_up and e.src_down == src_down) return e;
            }
            return null;
        }

        /// Lookup by legacy `(l.up, l.down)` OR by scale pointers `(l.up_scale, l.down_scale)` — remains valid
        /// even after `prepackNativeConsume` frees the duplicate 17.3 GiB BLK=576 `up`/`down` buffers!
        pub fn findLayer(self: *const NativeCache, l: experts.Layer) ?*const NativeLayer {
            for (self.entries[0..self.len]) |*e| {
                if (l.up != 0 and l.down != 0 and e.src_up == l.up and e.src_down == l.down) return e;
                if (l.up_scale != 0 and l.down_scale != 0 and e.src_up_scale == l.up_scale and e.src_down_scale == l.down_scale) return e;
            }
            return null;
        }

        pub fn deinit(self: *NativeCache) void {
            for (self.entries[0..self.len]) |*e| e.free();
            self.len = 0;
        }
    };

    pub const L2DetGraphKey = struct {
        stream: u64,
        act_q: u64,
        w_dn_sfa: u64,
        dn_scale: u64,
        items_ptr: u64,
        counts_ptr: u64,
        members_ptr: u64,
        wts: u64,
        out_sum: u64,
        n: u32,
        dims: u32,
        width: u32,
        experts: u32,
        items: u32,
        band_tile: i32,
        skip: i32,
        slots: u16,
        bands: u8,
        tpu: u8,
        cg_outer: bool,
        shared_bf16: u64 = 0,
        is_v17: bool = false,
        v17_mode: u8 = 0,
        v17_discard: bool = false,
        is_v18: bool = false,
        v18_mode: u8 = 0,
        v18_q_shift: u8 = 0,
        v18_l2hot_mode: u8 = 0,
        ext_hash0: u64 = 0,
        ext_hash1: u64 = 0,
    };

    pub const V18DetMode = enum(u8) {
        v4f32 = 0,
        v4f16 = 1,

        pub fn elemBytes(self: V18DetMode) usize {
            return switch (self) {
                .v4f32 => 4,
                .v4f16 => 2,
            };
        }

        pub fn defaultCg(self: V18DetMode) usize {
            return switch (self) {
                .v4f32 => 4, // B=3 C=4 (21.3 MiB L2 tile, fastest lossless v4f32 at -35 ms vs L1A!)
                .v4f16 => 4, // B=2 C=4 (16.0 MiB L2 tile, fastest 100% DET at 2,153 ms / -80 ms vs L1A!)
            };
        }

        pub fn defaultShift(self: V18DetMode) u5 {
            return switch (self) {
                .v4f32 => 10, // Q10.10: +-1024/expert, step 1/1024 (0.000977), 21-bit exact lossless (no outlier clip)
                .v4f16 => 5,  // Q3.5:  +-8/expert,   step 1/32   (0.03125), 9-bit exact in FP16
            };
        }
    };

    /// Clean Combiner / Worker-B handoff descriptor emitted after each deterministic `(band, cg)` tile in
    /// `runW4A4V18DetStage2WithConsumer`: lets downstream `hc_wb_moe_sum` consume L2-hot scratch or band-complete
    /// `Y_sum` directly without extra DRAM round-trips.
    pub const V18BandReadyDesc = struct {
        stream: Stream,
        scratch_ptr: u64,
        out_sum_bf16: u64,
        shared_bf16: u64,
        row_lo: usize,
        band_rows: usize,
        col_lo: usize,
        tile_cols: usize,
        n: usize,
        dims: usize,
        mode: V18DetMode,
        q_shift: u5,
        band_complete: bool,
        is_final_epoch: bool,
        band_idx: usize = 0,
        bands: usize = 1,
    };

    pub const V17L2Mode = enum(u8) {
        f16 = 0,
        pair4_f16 = 1,
        pair4_bf16 = 2,
        f32 = 3,

        pub fn elemBytes(self: V17L2Mode) usize {
            return switch (self) {
                .f16 => 2,
                .f32 => 4,
                .pair4_f16, .pair4_bf16 => 8,
            };
        }

        pub fn defaultCg(self: V17L2Mode) usize {
            return switch (self) {
                .f16 => 4,
                .f32, .pair4_f16, .pair4_bf16 => 8,
            };
        }
    };
    pub const max_l2det_graphs: usize = 128;
    pub const v191_hc_graph_cache_env = "TF_THOR_V191_HC_GRAPH_CACHE";
    pub fn v191MaxL2DetGraphsFrom(v: ?[]const u8) usize {
        const s = v orelse return max_l2det_graphs;
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return max_l2det_graphs;
        if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) return 512;
        const n = std.fmt.parseInt(usize, t, 10) catch return max_l2det_graphs;
        return @min(@max(n, max_l2det_graphs), @as(usize, 2048));
    }
    pub const L2DetGraphCache = struct {
        gpa: std.mem.Allocator,
        max_graphs: usize = max_l2det_graphs,
        map: std.AutoHashMapUnmanaged(L2DetGraphKey, graph_.Exec) = .empty,

        pub fn deinit(self: *L2DetGraphCache) void {
            var it = self.map.valueIterator();
            while (it.next()) |exec| exec.deinit();
            self.map.deinit(self.gpa);
        }

        pub fn clear(self: *L2DetGraphCache, s: Stream) void {
            s.synchronize() catch {};
            var it = self.map.valueIterator();
            while (it.next()) |exec| exec.deinit();
            self.map.clearRetainingCapacity();
        }
    };

    pub const exp_env = "TF_THOR_EXPERTS_EXP";
    pub const w4a4_env = "TF_THOR_MOE_W4A4";
    pub const v12_moe_env = "TF_THOR_V12_MOE";
    pub const moe_v12_env = "TF_THOR_MOE_V12";
    pub const v13_moe2cta_env = "TF_THOR_V13_F4_MOE2CTA";
    pub const v15_moe_dn_sum_env = "TF_THOR_V15_MOE_DN_SUM";
    pub const v151_moe_dn_sum_b1_env = "TF_THOR_V151_MOE_DN_SUM_B1";
    pub const v151_moe_dn_sum_bf16_env = "TF_THOR_V151_MOE_DN_SUM_BF16";
    pub const v16_moe_up_bankfix_env = "TF_THOR_V16_MOE_UP_BANKFIX";
    pub const v16_up_bankfix_env = "TF_THOR_V16_UP_BANKFIX";
    pub const v16_up_l2_pin_mb_env = "TF_THOR_V16_UP_L2_PIN_MB";
    pub const v161_moe_dn_l2sum_env = "TF_THOR_V161_MOE_DN_L2SUM";
    pub const v161_l2sum_bands_env = "TF_THOR_V161_L2SUM_BANDS";
    pub const v161_l2sum_cg_env = "TF_THOR_V161_L2SUM_CG";
    pub const v161_l2sum_order_env = "TF_THOR_V161_L2SUM_ORDER";
    pub const v161_l2sum_min_rows: usize = 2048;
    pub const v161_l2sum_default_bands: usize = 2;
    pub const v161_l2sum_default_cg: usize = 8;
    pub const v161_l2sum_max_tile_bytes: usize = @as(usize, 16) << 20;
    pub const v162_moe_dn_l2sum_det_env = "TF_THOR_V162_L2SUM_DET";
    pub const v162_l2sum_bands_env = "TF_THOR_V162_L2SUM_BANDS";
    pub const v162_l2sum_cg_env = "TF_THOR_V162_L2SUM_CG";
    pub const v162_l2sum_order_env = "TF_THOR_V162_L2SUM_ORDER";
    pub const v162_l2sum_graph_env = "TF_THOR_V162_L2SUM_GRAPH";
    pub const v162_l2sum_default_bands: usize = 1;
    pub const v162_l2sum_default_cg: usize = 8;
    pub const v17_moe_up_v2_env = "TF_THOR_V17_MOE_UP_V2";
    pub const v17_up_xq_keep_mb_env = "TF_THOR_V17_UP_XQ_KEEP_MB";
    pub const v17_up_default_xq_keep_mb: usize = 16;
    pub const v17_l2_moe_pair_env = "TF_THOR_V17_L2_MOE_PAIR";
    pub const v17_l2_moe_mode_env = "TF_THOR_V17_L2_MOE_MODE";
    pub const v17_l2_moe_bands_env = "TF_THOR_V17_L2_MOE_BANDS";
    pub const v17_l2_moe_cg_env = "TF_THOR_V17_L2_MOE_CG";
    pub const v17_l2_moe_order_env = "TF_THOR_V17_L2_MOE_ORDER";
    pub const v17_l2_moe_graph_env = "TF_THOR_V17_L2_MOE_GRAPH";
    pub const v17_l2_moe_pin_env = "TF_THOR_V17_L2_MOE_PIN";
    pub const v17_l2_discard_env = "TF_THOR_V17_L2_DISCARD";
    pub const v17_l2_moe_default_cg: usize = 4;
    pub const v17_l2_moe_target_tile_bytes: usize = @as(usize, 16) << 20;
    pub const v13_native_decode_env = "TF_THOR_V13_NATIVE_DECODE";
    pub const v13_l2_pin_env = "TF_THOR_V13_MOE_L2_PIN";
    pub const dn_bands_env = "TF_THOR_DN_BANDS";
    pub const dn_band_tile_env = "TF_THOR_DN_BAND_TILE";
    pub const dn_v12_mode_env = "TF_THOR_DN_V12_MODE";
    pub const b36_env = "TF_THOR_EXPERTS_B36";
    pub const exp_tile_env = "TF_THOR_EXP_TILE";
    pub const w4_tile_env = "TF_THOR_W4_TILE";
    pub const w4_sum_tpu_env = "TF_THOR_W4_SUM_TPU";
    pub const default_exp_tile: usize = 384;
    pub const default_w4_tile: usize = 768;
    pub const default_w4_tile_v12: usize = 1536;
    pub const exp_min_rows: usize = 2048;
    pub const w4a4_min_rows: usize = 1024;
    pub const b36_min_rows: usize = 32;
    pub const b36_max_rows: usize = 256;
    pub const b36_32_threads: u32 = 736;
    pub const b36_64_threads: u32 = 864;
    pub const b36_up32_smem: u32 = 196608;
    pub const b36_dn32_smem: u32 = 217088;
    pub const b36_64_smem: u32 = 212992;
    pub const nat16_threads: u32 = 864;
    pub const nat32_threads: u32 = 736;
    pub const nat64_threads: u32 = 864;
    pub const nat16_smem: u32 = 8 * 18432 + 6 * 8192; // 196,608 B (192 KiB <= 227 KiB)
    pub const nat32_up_smem: u32 = 6 * 18432 + 4 * 16384; // 176,128 B (172 KiB <= 227 KiB)
    pub const nat32_dn_smem: u32 = 8 * 18432 + 3 * 16384; // 196,608 B (192 KiB <= 227 KiB)
    pub const nat64_smem: u32 = 5 * 18432 + 3 * 32768; // 190,464 B (186 KiB <= 227 KiB)
    pub const exp_threads: u32 = 608;
    pub const exp_up_smem: u32 = 172032; // 8 * 12288 + 16 * 4608
    pub const exp_dn_smem: u32 = 204800; // 8 * 16384 + 16 * 4608
    pub const w4_up_threads: u32 = 768;
    pub const w4_dn_threads: u32 = 480;
    pub const w4_up_smem: u32 = 227328; // 8*16384 + 3*(16384+2048) + 2*2048 + 2*18432 (222 KiB exact ABI)
    pub const w4_dn_smem: u32 = 184320; // 2 * 2 * 18432 + 2 * 18432 + 4 * 18432
    pub const w4_dn_dyn_smem: u32 = 221184; // 2 * 2 * 18432 + 2 * 2 * 18432 + 4 * 18432
    pub const w4_up12_threads: u32 = 640; // 20 warps (5/sub-part -> 96 regs!): 16 EPI (EPI0=0) + WPROD + BPROD + SFPROD + MMAW
    pub const w4_dn12_threads: u32 = 608; // 19 warps: 16 EPI (EPI0=0) + WPROD + BPROD + MMAW (0 unpack warps)
    pub const w4_up12_smem: u32 = 217088; // 8*16384 + 4*16384 + 4*2048 + 2*2048 + 4096 + 4096 (212 KiB exact)
    pub const w4_dn12_smem: u32 = 184320; // 2*2*18432 + 3*2*18432 (180 KiB exact)
    pub const w4_up13_threads: u32 = 640; // 2-CTA cluster (__cluster_dims__(2,1,1))
    pub const w4_dn13_threads: u32 = 608; // 2-CTA cluster (__cluster_dims__(2,1,1))
    pub const w4_up13_smem: u32 = 217088; // 212 KiB exact
    pub const w4_up16_smem: u32 = 217216; // +128 B over UP13 for bank-staggered epi_q_sm (4,160 B) & epi_sf_sm (4,160 B)
    pub const w4_dn13_smem: u32 = 184320; // 180 KiB exact
    pub const w4_dn18_smem: u32 = 221184; // 216.0 KiB: DN18_SWT=4 W-resident SMEM (all nt<=4 W2 tiles resident)
    pub const v18_dn_max_tpu: usize = 4;
    pub const v18_moe_s2_det_env = "TF_THOR_V18_MOE_S2_DET";
    pub const v18_moe_s2_mode_env = "TF_THOR_V18_MOE_S2_MODE";
    pub const v18_moe_s2_q_shift_env = "TF_THOR_V18_MOE_S2_Q16_SHIFT";
    pub const v18_moe_s2_tile_mb_env = "TF_THOR_V18_MOE_S2_TILE_MB";
    pub const v18_moe_s2_bands_env = "TF_THOR_V18_MOE_S2_BANDS";
    pub const v18_moe_s2_cg_env = "TF_THOR_V18_MOE_S2_CG";
    pub const v18_moe_s2_order_env = "TF_THOR_V18_MOE_S2_ORDER";
    pub const v18_moe_s2_graph_env = "TF_THOR_V18_MOE_S2_GRAPH";
    pub const v18_moe_s2_discard_env = "TF_THOR_V18_MOE_S2_DISCARD";
    pub const v18_moe_s2_l2hot_env = "TF_THOR_V18_MOE_S2_L2HOT_LAST";
    pub const v18_s2_default_tile_mb: usize = 24;
    pub const v13_l2_pin_bytes: usize = 24 << 20; // 24 MiB persisting L2 window for X_q during UP-v13
    pub const v16_default_up_l2_pin_bytes: usize = 16 << 20; // 16 MiB X_q pin leaving 16 MiB normal L2 for 11.25 MiB W_up + 4 MiB XSF
    pub const band_buf_bytes: usize = 256 * 1024;
    pub const max_band_items: usize = (band_buf_bytes - 256) / 16;

    /// The entries of a variant: D parts a stage (1: the tensor core sums 128 inputs a part, 2: 64).
    pub fn symbols(parts: usize) [4][:0]const u8 {
        return if (parts == 1)
            .{ "tf_thor_up16_p1", "tf_thor_down16_p1", "tf_thor_up64_p1", "tf_thor_down64_p1" }
        else
            .{ "tf_thor_up16_p2", "tf_thor_down16_p2", "tf_thor_up64_p2", "tf_thor_down64_p2" };
    }
    pub const threads = 896; // 16 decode warps, 8 sum + epilogue warps, a weight copy warp, two row gather warps, an MMA warp
    pub const capability = 110;
    pub const env = "TF_THOR_EXPERTS";
    pub const parts_env = "TF_THOR_EXPERTS_PARTS";
    pub const default_parts = 1;
    pub const variant_env = "TF_THOR_EXPERTS_VARIANT";

    /// Variants of the parts-1 kernel (thor_experts.cu VAR). mek (default): meb's decode plans and calls under
    /// default_two_rows rows, two-tile prompt calls with gate-up summed over all of K (V_KA, paired store _ekp).
    /// TF_THOR_EXPERTS_VARIANT=meb keeps base's bits on every call; =mea keeps one tile a unit; =me keeps cp.async.
    pub const Variant = enum { base, x, g, m, gm, e, ge, me, gme, mea, meb, mek };
    pub const default_variant: Variant = .mek;
    pub const two_rows_env = "TF_THOR_EXPERTS_TWO_ROWS";
    pub const default_two_rows = 2048;

    pub fn twoRowsFrom(value: ?[]const u8) !usize {
        const v = value orelse return default_two_rows;
        return std.fmt.parseInt(usize, v, 10) catch error.BadThorTwoRows;
    }

    pub fn twoItems(rows: usize, slots: usize, buckets: usize) usize {
        return if (rows == 0) 0 else grouped.maxItems(rows * slots, buckets, 64);
    }

    pub fn twoFrom(t: *Thor, slots: usize, buckets: usize) !usize {
        const rows = try twoRowsFrom(if (std.c.getenv(two_rows_env)) |v| std.mem.span(v) else null);
        t.two_items = twoItems(rows, slots, buckets);
        return rows;
    }

    pub fn oneTile(t: *const Thor, tile: usize, items: usize) bool {
        return t.one != null and tile == 64 and items < t.two_items;
    }

    pub fn variantFrom(value: ?[]const u8) !Variant {
        const v = value orelse return default_variant;
        return std.meta.stringToEnum(Variant, v) orelse error.BadThorVariant;
    }

    pub fn variantSymbols(v: Variant) [4][:0]const u8 {
        return switch (v) {
            .base => symbols(1),
            .x => .{ "tf_thor_up16_p1_x", "tf_thor_down16_p1_x", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .g => .{ "tf_thor_up16_p1_g", "tf_thor_down16_p1_g", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .m => .{ "tf_thor_up16_p1_m", "tf_thor_down16_p1_m", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .gm => .{ "tf_thor_up16_p1_gm", "tf_thor_down16_p1_gm", "tf_thor_up64_p1_x", "tf_thor_down64_p1_x" },
            .e => .{ "tf_thor_up16_p1_e", "tf_thor_down16_p1_e", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .ge => .{ "tf_thor_up16_p1_ge", "tf_thor_down16_p1_ge", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .me => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .gme => .{ "tf_thor_up16_p1_gme", "tf_thor_down16_p1_gme", "tf_thor_up64_p1_e", "tf_thor_down64_p1_e" },
            .mea => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_ea", "tf_thor_down64_p1_ea" },
            .meb => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_eb", "tf_thor_down64_p1_eb" },
            .mek => .{ "tf_thor_up16_p1_me", "tf_thor_down16_p1_me", "tf_thor_up64_p1_ek", "tf_thor_down64_p1_eb" },
        };
    }

    pub fn variantTma(v: Variant) bool {
        return v == .mea or v == .meb or v == .mek;
    }

    pub fn variantTwo(v: Variant) bool {
        return v == .meb or v == .mek;
    }

    pub fn useTwoTiles(t: *Thor) !void {
        t.smem64 = smemTwo();
        t.tiles64 = 2;
        for (t.fns[2..]) |*f| try f.allowDynamicShared(t.smem64);
    }

    pub fn keepOne(t: *Thor) !void {
        const names = variantSymbols(.mea);
        var one: [2]Function = .{ try t.mod.function(names[2]), try t.mod.function(names[3]) };
        for (&one) |*f| try f.allowDynamicShared(smem(64));
        t.one = one;
    }

    pub const y16_store_env = "TF_THOR_Y16_STORE";
    pub const Y16Store = enum { pairs, lanes };
    pub const default_y16_store: Y16Store = .pairs;

    pub fn y16StoreFrom(value: ?[]const u8) !Y16Store {
        const v = value orelse return default_y16_store;
        return std.meta.stringToEnum(Y16Store, v) orelse error.BadThorY16Store;
    }

    pub fn y16Symbols(v: Variant, store: Y16Store) ?[2][:0]const u8 {
        const one: [:0]const u8 = if (store == .pairs) "tf_thor_down64_p1_ea16p" else "tf_thor_down64_p1_ea16";
        const two: [:0]const u8 = if (store == .pairs) "tf_thor_down64_p1_eb16p" else "tf_thor_down64_p1_eb16";
        return switch (v) {
            .mea => .{ one, one },
            .meb, .mek => .{ one, two },
            else => null,
        };
    }

    pub fn useY16(t: *Thor) !bool {
        return t.useY16Store(try y16StoreFrom(if (std.c.getenv(y16_store_env)) |v| std.mem.span(v) else null));
    }

    pub fn useY16Store(t: *Thor, store: Y16Store) !bool {
        if (t.parts != 1) return false;
        const names = y16Symbols(t.variant, store) orelse return false;
        var f: [2]Function = .{ try t.mod.function(names[0]), try t.mod.function(names[1]) };
        try f[0].allowDynamicShared(smem(64));
        try f[1].allowDynamicShared(t.smem64);
        t.y16 = f;
        t.y16_store = store;
        return true;
    }

    pub const ek_store_env = "TF_THOR_EK_STORE";
    pub const EkStore = enum { pairs, cols };
    pub const default_ek_store: EkStore = .pairs;

    pub fn ekStoreFrom(value: ?[]const u8) !EkStore {
        const v = value orelse return default_ek_store;
        return std.meta.stringToEnum(EkStore, v) orelse error.BadThorEkStore;
    }

    pub fn ekSymbol(v: Variant, store: EkStore) ?[:0]const u8 {
        if (v != .mek) return null;
        return if (store == .pairs) "tf_thor_up64_p1_ekp" else "tf_thor_up64_p1_ek";
    }

    pub fn useEkStore(t: *Thor, store: EkStore) !bool {
        if (t.parts != 1 or t.tiles64 != 2) return false;
        const name = ekSymbol(t.variant, store) orelse return false;
        var f = try t.mod.function(name);
        try f.allowDynamicShared(t.smem64);
        t.fns[2] = f;
        t.ek_store = store;
        return true;
    }

    /// Dynamic shared bytes of the two-tile 64-pair entries (_eb): 6 stages of 2 x (4 x 4 x 576) weight bytes + 64 x 256 rows.
    pub fn smemTwo() u32 {
        return 6 * @as(u32, 2 * 4 * 4 * 576 + 64 * 256);
    }

    /// A CUtensorMap (cuda.h: 16 opaque words, 128-byte aligned), passed by value to a V_TMA entry.
    pub const TensorMap = extern struct { words: [16]u64 align(128) };
    pub const Encode = *const fn (*TensorMap, c_uint, u32, ?*anyopaque, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_uint, c_uint, c_uint, c_uint) callconv(.c) c_int;
    pub const map_rows: u64 = 1 << 20;

    pub fn useTma(t: *Thor, d: *const driver_.Driver) !void {
        var lib = d.lib;
        t.rows_map = lib.lookup(Encode, "cuTensorMapEncodeTiled") orelse return error.MissingSymbol;
    }

    pub fn rowsMap(enc: Encode, x: u64, stride: usize, k: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ k, map_rows };
        const strides = [1]u64{stride * 2};
        const box = [2]u32{ 64, 1 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 9, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 9, 2, @ptrFromInt(x), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    pub fn rowsMapFp4(enc: Encode, xq: u64, row_bytes: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ row_bytes, map_rows };
        const strides = [1]u64{row_bytes};
        const box = [2]u32{ 128, 1 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 0, 2, @ptrFromInt(xq), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    /// 2D TMA box={128,128} tensor map for contiguous permuted act_q [rows, row_bytes] (2 ops/chunk vs 64 gather4s!).
    pub fn rowsMapFp4Box128(enc: Encode, xq: u64, row_bytes: usize, rows: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ row_bytes, @max(rows, 1) };
        const strides = [1]u64{row_bytes};
        const box = [2]u32{ 128, 128 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_UINT8 0, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 0, 2, @ptrFromInt(xq), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    /// 2D TMA box={128,128} SWIZZLE_128B tensor map for native pre-packed W_fp4 [E * T * 128, nst * 128].
    pub fn weightMapFp4(enc: Encode, w_fp4: u64, row_bytes: usize, total_rows: usize) !TensorMap {
        return rowsMapFp4Box128(enc, w_fp4, row_bytes, total_rows);
    }

    pub fn w4a4Wanted() bool {
        if (std.c.getenv(w4a4_env)) |v| return enabled(std.mem.span(v));
        // Default ON when --mxfp8 (TF_THOR_DENSE_MXFP8=1), OFF on --exact (strictly lossless BF16/W4A16).
        const mx = if (std.c.getenv("TF_THOR_DENSE_MXFP8")) |v| std.mem.span(v) else return false;
        return enabled(mx) and !std.mem.eql(u8, mx, "");
    }

    /// Pure helper for v12 native pre-packed MoE toggle (`TF_THOR_V12_MOE=0/1` master, `TF_THOR_MOE_V12` alias).
    pub fn moeV12WantedFor(v12_v: ?[]const u8, legacy_v: ?[]const u8, w4a4_on: bool) bool {
        if (v12_v) |v| return enabled(v);
        if (legacy_v) |v| return enabled(v);
        return w4a4_on;
    }

    /// v12 native pre-packed MoE toggle (`TF_THOR_V12_MOE=0` cleanly falls back to legacy BLK=576 v11).
    pub fn moeV12Wanted() bool {
        const v12_v = if (std.c.getenv(v12_moe_env)) |v| std.mem.span(v) else null;
        const leg_v = if (std.c.getenv(moe_v12_env)) |v| std.mem.span(v) else null;
        return moeV12WantedFor(v12_v, leg_v, w4a4Wanted());
    }

    /// Pure helper for v13 2-CTA cluster MoE toggle (`TF_THOR_V13_F4_MOE2CTA` or `TF_THOR_V13=1`).
    pub fn moeV13WantedFor(v13_v: ?[]const u8, master_v: ?[]const u8) bool {
        if (v13_v) |v| return enabled(v) and !std.mem.eql(u8, v, "");
        const m = master_v orelse return false;
        return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true");
    }

    /// Pure helper for V15-P1 2-CTA Cluster DN_SUM toggle (`TF_THOR_V15_MOE_DN_SUM` or `TF_THOR_V15=1`).
    pub fn moeV15DnSumWantedFor(spec: ?[]const u8, master: ?[]const u8) bool {
        if (spec) |v| return enabled(v) and !std.mem.eql(u8, v, "");
        const m = master orelse return false;
        return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true");
    }

    pub fn moeV15DnSumWanted() bool {
        const spec = if (std.c.getenv(v15_moe_dn_sum_env)) |v| std.mem.span(v) else null;
        const mast = if (std.c.getenv("TF_THOR_V15")) |v| std.mem.span(v) else null;
        return moeV15DnSumWantedFor(spec, mast);
    }

    /// Pure helper for opt-in V15.1 MoE DN_SUM flags (default OFF when unset).
    pub fn moeV151OptInFor(v: ?[]const u8) bool {
        const s = v orelse return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
    }

    pub fn moeV151DnSumB1Wanted() bool {
        const spec = if (std.c.getenv(v151_moe_dn_sum_b1_env)) |v| std.mem.span(v) else null;
        return moeV151OptInFor(spec);
    }

    pub fn moeV151DnSumBf16Wanted() bool {
        const spec = if (std.c.getenv(v151_moe_dn_sum_bf16_env)) |v| std.mem.span(v) else null;
        return moeV151OptInFor(spec);
    }

    pub fn hasW4A4SumBf16V151(t: *const Thor) bool {
        return t.w4_v13 != null and t.w4_v13.?.down_sum_bf16_v151 != null;
    }

    /// Pure helper for opt-in V16 MoE flags with optional alias (default OFF when both unset; primary overrides alias).
    pub fn moeV16OptInFor(primary: ?[]const u8, alias: ?[]const u8) bool {
        if (primary) |s| return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
        if (alias) |s| return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
        return false;
    }

    /// Opt-in V16-P3c-MoE lossless SMEM bank-fix + L2-balanced UP-v16 toggle (`TF_THOR_V16_MOE_UP_BANKFIX=1` or `TF_THOR_V16_UP_BANKFIX=1`, default OFF).
    pub fn moeV16UpBankfixWanted() bool {
        const primary = if (std.c.getenv(v16_moe_up_bankfix_env)) |v| std.mem.span(v) else null;
        const alias = if (std.c.getenv(v16_up_bankfix_env)) |v| std.mem.span(v) else null;
        return moeV16OptInFor(primary, alias);
    }

    /// Pure parser for `TF_THOR_V16_UP_L2_PIN_MB` (default 16 MiB, clamped to [0, 24] MiB).
    pub fn v16UpL2PinBytesFrom(v: ?[]const u8) usize {
        const s = v orelse return v16_default_up_l2_pin_bytes;
        const mb = std.fmt.parseInt(usize, s, 10) catch return v16_default_up_l2_pin_bytes;
        const clamped: usize = @min(mb, 24);
        return clamped << 20;
    }

    /// Pure opt-in parser for `TF_THOR_V161_MOE_DN_L2SUM` (default OFF when unset/0/false).
    pub fn moeV161DnL2SumWantedFor(v: ?[]const u8) bool {
        const s = v orelse return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
    }

    pub fn moeV161DnL2SumWanted() bool {
        const spec = if (std.c.getenv(v161_moe_dn_l2sum_env)) |v| std.mem.span(v) else null;
        return moeV161DnL2SumWantedFor(spec);
    }

    /// Pure parser for `TF_THOR_V161_L2SUM_BANDS` (default 2, clamped to [1, 16]).
    pub fn v161L2SumBandsFrom(v: ?[]const u8) usize {
        const s = v orelse return v161_l2sum_default_bands;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return v161_l2sum_default_bands;
        return @max(@as(usize, 1), @min(@as(usize, 16), parsed));
    }

    /// Pure parser for `TF_THOR_V161_L2SUM_CG` (default 8 -> 256 cols/tile, clamped to [2, 16]).
    pub fn v161L2SumCgFrom(v: ?[]const u8) usize {
        const s = v orelse return v161_l2sum_default_cg;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return v161_l2sum_default_cg;
        return @max(@as(usize, 2), @min(@as(usize, 16), parsed));
    }

    /// Pure parser for `TF_THOR_V161_L2SUM_ORDER` ("cg"/"1" for cg-outer; default false = band-outer).
    pub fn v161L2SumCgOuterFrom(v: ?[]const u8) bool {
        const s = v orelse return false;
        return std.ascii.eqlIgnoreCase(s, "cg") or std.mem.eql(u8, s, "1");
    }

    pub const L2SumPlan = struct {
        bands: usize,
        num_cgs: usize,
        tpu: usize,
        cg_cols: usize,
        max_band_rows: usize,
        tile_bytes: usize,
        fits_l2: bool,
    };

    /// Computes auto-scaled `(bands, num_cgs, tpu, max_band_rows, tile_bytes)` so the FP32 scratch tile stays
    /// `<= 16.0 MiB` (`< 32 MiB` Thor L2) and aliases safely inside the unused second half of `s.moe_f32` (`<= n*dims*2`).
    pub fn l2SumPlan(n: usize, dims: usize, req_bands: usize, req_cg: usize) L2SumPlan {
        const tiles = @max(@as(usize, 1), dims / 128);
        const max_tpu = @max(@as(usize, 1), tiles / 2);
        const cg_clamped = @max(@as(usize, 2), @min(tiles, req_cg));
        const tpu = @max(@as(usize, 1), @min(max_tpu, (tiles + cg_clamped - 1) / cg_clamped));
        const num_cgs = (tiles + tpu - 1) / tpu;
        const cg_cols = tpu * 128;
        const row_bytes = cg_cols * 4;
        const max_rows_l2 = @max(@as(usize, 1), v161_l2sum_max_tile_bytes / row_bytes);
        const min_bands_l2 = if (n == 0) @as(usize, 1) else (n + max_rows_l2 - 1) / max_rows_l2;
        const base_bands = @max(@as(usize, 1), @max(req_bands, min_bands_l2));
        const bands = if (n == 0) @as(usize, 1) else @min(@as(usize, 16), @min(n, base_bands));
        const max_band_rows = if (n == 0) @as(usize, 0) else (n + bands - 1) / bands;
        const tile_bytes = max_band_rows * row_bytes;
        return .{
            .bands = bands,
            .num_cgs = num_cgs,
            .tpu = tpu,
            .cg_cols = cg_cols,
            .max_band_rows = max_band_rows,
            .tile_bytes = tile_bytes,
            .fits_l2 = tile_bytes <= v161_l2sum_max_tile_bytes,
        };
    }

    /// Exact token-row partition `[lo, hi)` for band `b` matching CUDA `moe_band_bounds_impl` (`floor(b * M / nb)`).
    pub fn bandRowRange(n: usize, bands: usize, b: usize) struct { lo: usize, hi: usize } {
        const nb = @max(@as(usize, 1), bands);
        const lo: usize = @intCast((@as(u64, @intCast(b)) * @as(u64, @intCast(n))) / @as(u64, @intCast(nb)));
        const hi: usize = if (b + 1 >= nb) n else @intCast((@as(u64, @intCast(b + 1)) * @as(u64, @intCast(n))) / @as(u64, @intCast(nb)));
        return .{ .lo = lo, .hi = hi };
    }

    /// Pure opt-in parser for `TF_THOR_V162_L2SUM_DET` (default OFF when unset/0/false).
    pub fn moeV162DnL2SumDetWantedFor(v: ?[]const u8) bool {
        const s = v orelse return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
    }

    pub fn moeV162DnL2SumDetWanted() bool {
        const spec = if (std.c.getenv(v162_moe_dn_l2sum_det_env)) |v| std.mem.span(v) else null;
        return moeV162DnL2SumDetWantedFor(spec);
    }

    /// Pure parser for `TF_THOR_V162_L2SUM_BANDS` (default 1 -> auto-scales up so int64 tile stays <= 16 MiB).
    pub fn v162L2SumBandsFrom(v: ?[]const u8) usize {
        const s = v orelse return v162_l2sum_default_bands;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return v162_l2sum_default_bands;
        return @max(@as(usize, 1), @min(@as(usize, 16), parsed));
    }

    /// Pure parser for `TF_THOR_V162_L2SUM_CG` (default 8 -> 256 cols/tile, clamped to [4, 16] so `tile_bytes <= n*dims*2`).
    pub fn v162L2SumCgFrom(v: ?[]const u8) usize {
        const s = v orelse return v162_l2sum_default_cg;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return v162_l2sum_default_cg;
        return @max(@as(usize, 4), @min(@as(usize, 16), parsed));
    }

    /// Pure parser for `TF_THOR_V162_L2SUM_ORDER` ("cg"/"1" for cg-outer; default false = band-outer).
    pub fn v162L2SumCgOuterFrom(v: ?[]const u8) bool {
        return v161L2SumCgOuterFrom(v);
    }

    /// Pure parser for `TF_THOR_V162_L2SUM_GRAPH` (default ON when unset; "0"/"false"/"off" disables graph capture).
    pub fn v162L2SumGraphWantedFor(v: ?[]const u8) bool {
        return enabled(v);
    }

    /// Computes auto-scaled `(bands, num_cgs, tpu, max_band_rows, tile_bytes)` for V16.2 deterministic Q23.40 int64
    /// scratch tile (`8 B/elem`, `<= 16.0 MiB` Thor L2 window, guaranteed `<= n * dims * 2` inside unused 2nd half of `s.moe_f32`).
    pub fn l2SumDetPlan(n: usize, dims: usize, req_bands: usize, req_cg: usize) L2SumPlan {
        const tiles = @max(@as(usize, 1), dims / 128);
        const max_tpu = @max(@as(usize, 1), tiles / 4);
        const cg_clamped = @max(@as(usize, 4), @min(tiles, req_cg));
        const tpu = @max(@as(usize, 1), @min(max_tpu, (tiles + cg_clamped - 1) / cg_clamped));
        const num_cgs = (tiles + tpu - 1) / tpu;
        const cg_cols = tpu * 128;
        const row_bytes = cg_cols * 8;
        const max_rows_l2 = @max(@as(usize, 1), v161_l2sum_max_tile_bytes / row_bytes);
        const min_bands_l2 = if (n == 0) @as(usize, 1) else (n + max_rows_l2 - 1) / max_rows_l2;
        const base_bands = @max(@as(usize, 1), @max(req_bands, min_bands_l2));
        const bands = if (n == 0) @as(usize, 1) else @min(@as(usize, 16), @min(n, base_bands));
        const max_band_rows = if (n == 0) @as(usize, 0) else (n + bands - 1) / bands;
        const tile_bytes = max_band_rows * row_bytes;
        return .{
            .bands = bands,
            .num_cgs = num_cgs,
            .tpu = tpu,
            .cg_cols = cg_cols,
            .max_band_rows = max_band_rows,
            .tile_bytes = tile_bytes,
            .fits_l2 = tile_bytes <= v161_l2sum_max_tile_bytes,
        };
    }

    pub fn moeV17UpV2WantedFor(v: ?[]const u8) bool {
        return moeV151OptInFor(v);
    }

    pub fn moeV17UpV2Wanted() bool {
        const spec = if (std.c.getenv(v17_moe_up_v2_env)) |v| std.mem.span(v) else null;
        return moeV17UpV2WantedFor(spec);
    }

    pub fn v17UpXqKeepMbFrom(v: ?[]const u8) usize {
        const s = v orelse return v17_up_default_xq_keep_mb;
        const mb = std.fmt.parseInt(usize, s, 10) catch return v17_up_default_xq_keep_mb;
        return @min(@as(usize, 24), mb);
    }

    pub fn moeV17L2PairWantedFor(v: ?[]const u8) bool {
        return moeV151OptInFor(v);
    }

    pub fn moeV17L2PairWanted() bool {
        const spec = if (std.c.getenv(v17_l2_moe_pair_env)) |v| std.mem.span(v) else null;
        return moeV17L2PairWantedFor(spec);
    }

    pub fn v17L2MoeBandsFrom(v: ?[]const u8) usize {
        const s = v orelse return 0;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return 0;
        return @min(@as(usize, 16), parsed);
    }

    pub fn v17L2MoeModeFrom(v: ?[]const u8) V17L2Mode {
        const s = v orelse return .f16;
        if (std.ascii.eqlIgnoreCase(s, "pair4_f16") or std.ascii.eqlIgnoreCase(s, "p4f16")) return .pair4_f16;
        if (std.ascii.eqlIgnoreCase(s, "pair4_bf16") or std.ascii.eqlIgnoreCase(s, "pair4") or std.ascii.eqlIgnoreCase(s, "p4bf16")) return .pair4_bf16;
        if (std.ascii.eqlIgnoreCase(s, "f32") or std.ascii.eqlIgnoreCase(s, "fp32")) return .f32;
        return .f16;
    }

    pub fn v17L2MoeCgFrom(v: ?[]const u8) usize {
        const s = v orelse return 0;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return 0;
        if (parsed == 0) return 0;
        return @max(@as(usize, 1), @min(@as(usize, 16), parsed));
    }

    /// Computes auto-scaled `(bands, num_cgs, tpu, max_band_rows, tile_bytes)` for V17-v2 vectorized 128-bit REDG
    /// L2-striped MoE S2 (`f16`: 2B, `f32`: 4B, `pair4_*`: 8B), strictly bounded by `min(16 MiB, n*dims*2)` so the
    /// scratch tile fits inside the unused 2nd half of `s.moe_f32` (`0` extra VRAM, `0` OOB for all `n >= 2048`).
    pub fn l2PairV17Plan(n: usize, dims: usize, mode: V17L2Mode, req_bands: usize, req_cg: usize) L2SumPlan {
        const tiles = @max(@as(usize, 1), dims / 128);
        const eff_cg = if (req_cg == 0) mode.defaultCg() else req_cg;
        const cg_clamped = @max(@as(usize, 1), @min(tiles, eff_cg));
        const tpu = @max(@as(usize, 1), @min(tiles, (tiles + cg_clamped - 1) / cg_clamped));
        const num_cgs = (tiles + tpu - 1) / tpu;
        const cg_cols = tpu * 128;
        const row_bytes = cg_cols * mode.elemBytes();
        const scratch_cap = if (n == 0) v161_l2sum_max_tile_bytes else @min(v161_l2sum_max_tile_bytes, n * dims * 2);
        const cap_bytes: usize = @max(row_bytes, scratch_cap);
        const max_rows_l2 = @max(@as(usize, 1), cap_bytes / row_bytes);
        const min_bands_l2 = if (n == 0) @as(usize, 1) else (n + max_rows_l2 - 1) / max_rows_l2;
        const base_bands = @max(@as(usize, 1), @max(req_bands, min_bands_l2));
        const bands = if (n == 0) @as(usize, 1) else @min(@as(usize, 16), @min(n, base_bands));
        const max_band_rows = if (n == 0) @as(usize, 0) else (n + bands - 1) / bands;
        const tile_bytes = max_band_rows * row_bytes;
        return .{
            .bands = bands,
            .num_cgs = num_cgs,
            .tpu = tpu,
            .cg_cols = cg_cols,
            .max_band_rows = max_band_rows,
            .tile_bytes = tile_bytes,
            .fits_l2 = tile_bytes <= v161_l2sum_max_tile_bytes,
        };
    }

    pub fn moeV18S2DetWantedFor(v: ?[]const u8) bool {
        return moeV151OptInFor(v);
    }

    pub fn moeV18S2DetWanted() bool {
        const spec = if (std.c.getenv(v18_moe_s2_det_env)) |v| std.mem.span(v) else null;
        return moeV18S2DetWantedFor(spec);
    }

    pub fn v18S2ModeFrom(v: ?[]const u8) V18DetMode {
        const s = v orelse return .v4f32;
        if (std.ascii.eqlIgnoreCase(s, "v4f16") or std.ascii.eqlIgnoreCase(s, "f16")) return .v4f16;
        return .v4f32;
    }

    pub fn v18S2QShiftFrom(v: ?[]const u8) u5 {
        const s = v orelse return 0;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return 0;
        if (parsed == 0) return 0;
        return @intCast(@max(@as(usize, 3), @min(@as(usize, 16), parsed)));
    }

    pub fn v18S2TileMbFrom(v: ?[]const u8) usize {
        const s = v orelse return v18_s2_default_tile_mb;
        const parsed = std.fmt.parseInt(usize, s, 10) catch return v18_s2_default_tile_mb;
        return @max(@as(usize, 8), @min(@as(usize, 32), parsed));
    }

    pub fn v18S2L2HotModeFrom(v: ?[]const u8) u8 {
        const s = v orelse return 0;
        if (std.ascii.eqlIgnoreCase(s, "all") or std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "last")) return 1;
        return 0;
    }

    /// Computes auto-scaled `(bands, num_cgs, tpu, max_band_rows, tile_bytes)` for V18 W-resident deterministic S2.
    /// Enforces `tpu <= v18_dn_max_tpu (4)` so all W2 tiles stay 100% resident in SMEM (`DN18_SWT=4`) and strictly
    /// bounds `tile_bytes <= min(tile_mb<<20, avail_2nd_half)` (0 extra VRAM, 0 OOB for all `n >= 2048`).
    /// Returns true iff every band start `bandRowRange(n, bands, b).lo` is a multiple of 128 rows
    /// (required by Blackwell 128x4 scale-factor tiles in `ThorHc.sfStripOffsetBytes`).
    pub fn allBandRowsAligned128(n: usize, bands: usize) bool {
        if (bands == 0 or bands > 16 or bands > n) return false;
        for (0..bands) |b| {
            const rr = bandRowRange(n, bands, b);
            if ((rr.lo & 127) != 0) return false;
        }
        return true;
    }

    /// True iff every band start is 128-row aligned AND every non-final band has equal rows `band0`
    /// with the final band `<= band0` (so `wb_moe_fold_cols_v19` `do_zero` clears 100% of the scratch tile).
    pub fn equalBandRows128(n: usize, bands: usize) bool {
        if (!allBandRowsAligned128(n, bands)) return false;
        const r0 = bandRowRange(n, bands, 0);
        const w0 = r0.hi - r0.lo;
        if (w0 == 0) return false;
        for (1..bands) |b| {
            const rr = bandRowRange(n, bands, b);
            const wb = rr.hi - rr.lo;
            if (b + 1 < bands) {
                if (wb != w0) return false;
            } else {
                if (wb > w0) return false;
            }
        }
        return true;
    }

    /// Selects a 128-row-aligned band count for AxB `TF_THOR_V18_MOE_FOLD_HC=1` whose full-row
    /// `[max_band_rows, tile_cols]` tile fits inside `s.moe_f32` (`n * dims * 4` B) and targets L2 (`<= 24 MiB` auto).
    pub fn moeFoldHcBands(n: usize, dims: usize, tile_cols: usize, elem_bytes: usize, req_bands: usize, min_bands: usize) ?usize {
        if (n == 0 or dims == 0 or tile_cols == 0 or elem_bytes == 0) return null;
        const max_buf_bytes = n * dims * 4;
        const row_bytes = tile_cols * elem_bytes;
        if (req_bands > 0) {
            if (req_bands < min_bands or !allBandRowsAligned128(n, req_bands)) return null;
            const max_rows = (n + req_bands - 1) / req_bands;
            if (max_rows * row_bytes > max_buf_bytes) return null;
            return req_bands;
        }
        const target_l2: usize = 24 << 20;
        const cands = [_]usize{ 1, 2, 4, 8, 16 };
        for (cands) |b| {
            if (b < min_bands or b > n) continue;
            if (!allBandRowsAligned128(n, b)) continue;
            const max_rows = (n + b - 1) / b;
            const tile_bytes = max_rows * row_bytes;
            if (tile_bytes <= target_l2 and tile_bytes <= max_buf_bytes) return b;
        }
        var i: usize = cands.len;
        while (i > 0) {
            i -= 1;
            const b = cands[i];
            if (b < min_bands or b > n) continue;
            if (!allBandRowsAligned128(n, b)) continue;
            const max_rows = (n + b - 1) / b;
            if (max_rows * row_bytes <= max_buf_bytes) return b;
        }
        return null;
    }

    pub fn s2DetV18Plan(n: usize, dims: usize, mode: V18DetMode, tile_mb: usize, req_bands: usize, req_cg: usize) L2SumPlan {
        const tiles = @max(@as(usize, 1), dims / 128);
        const min_cg_wres = (tiles + v18_dn_max_tpu - 1) / v18_dn_max_tpu;
        const eff_cg = if (req_cg == 0) @max(min_cg_wres, mode.defaultCg()) else req_cg;
        const cg_clamped = @max(min_cg_wres, @min(tiles, eff_cg));
        const tpu: usize = @max(@as(usize, 1), @min(v18_dn_max_tpu, (tiles + cg_clamped - 1) / cg_clamped));
        const num_cgs = (tiles + tpu - 1) / tpu;
        const cg_cols = tpu * 128;
        const row_bytes = cg_cols * mode.elemBytes();
        const l2_cap: usize = @as(usize, @max(@as(usize, 8), @min(@as(usize, 32), tile_mb))) << 20;
        const avail_2nd_half: usize = if (n == 0) l2_cap else (n * dims * 4) -| align256(n * dims * 2);
        const scratch_cap = @min(l2_cap, avail_2nd_half);
        const cap_bytes: usize = @max(row_bytes, scratch_cap);
        const max_rows_l2 = @max(@as(usize, 1), cap_bytes / row_bytes);
        const min_bands_l2 = if (n == 0) @as(usize, 1) else (n + max_rows_l2 - 1) / max_rows_l2;
        const base_bands = @max(@as(usize, 1), @max(req_bands, min_bands_l2));
        const bands = if (n == 0) @as(usize, 1) else @min(@as(usize, 16), @min(n, base_bands));
        const max_band_rows = if (n == 0) @as(usize, 0) else (n + bands - 1) / bands;
        const tile_bytes = max_band_rows * row_bytes;
        return .{
            .bands = bands,
            .num_cgs = num_cgs,
            .tpu = tpu,
            .cg_cols = cg_cols,
            .max_band_rows = max_band_rows,
            .tile_bytes = tile_bytes,
            .fits_l2 = tile_bytes <= scratch_cap,
        };
    }

    pub fn moeV13Wanted() bool {
        const spec = if (std.c.getenv(v13_moe2cta_env)) |v| std.mem.span(v) else null;
        if (spec != null) return moeV13WantedFor(spec, null);
        const mast = if (std.c.getenv("TF_THOR_V13")) |v| std.mem.span(v) else null;
        return moeV13WantedFor(null, mast) or moeV15DnSumWanted() or moeV151DnSumB1Wanted() or
            moeV151DnSumBf16Wanted() or moeV16UpBankfixWanted() or moeV161DnL2SumWanted() or
            moeV162DnL2SumDetWanted() or moeV17UpV2Wanted() or moeV17L2PairWanted() or
            moeV18S2DetWanted();
    }

    /// Native pre-packed decode toggle (`TF_THOR_V13_NATIVE_DECODE=0` disables unified native decode).
    pub fn nativeDecodeWanted() bool {
        return enabled(if (std.c.getenv(v13_native_decode_env)) |v| std.mem.span(v) else null);
    }

    /// Even cluster grid dimension for 2-CTA TPC pairs (`__cluster_dims__(2,1,1)`).
    pub fn clusterGridX(units: usize, sms: usize) u32 {
        const max_clusters = @max(@as(usize, 1), sms / 2);
        const n_clusters = @max(@as(usize, 1), @min(units, max_clusters));
        return @intCast(n_clusters * 2);
    }

    pub fn setL2Window(t: *const Thor, s: Stream, base_ptr: u64, bytes: usize) void {
        if (!t.v13_l2_pin) return;
        const set_attr = t.stream_set_attr orelse return;
        if (t.max_l2_window_bytes == 0) return;
        var val: StreamAttrValue = .{ .pad = @splat(0) };
        if (bytes > 0) {
            val.window = .{
                .base_ptr = @ptrFromInt(base_ptr),
                .num_bytes = @min(bytes, t.max_l2_window_bytes),
                .hit_ratio = 1.0,
                .hit_prop = cu_access_property_persisting,
                .miss_prop = cu_access_property_normal,
            };
        } else {
            val.window = .{
                .base_ptr = null,
                .num_bytes = 0,
                .hit_ratio = 0.0,
                .hit_prop = cu_access_property_normal,
                .miss_prop = cu_access_property_normal,
            };
        }
        _ = set_attr(s.handle, cu_stream_attr_access_policy_window, &val);
    }

    fn align256(x: usize) usize {
        return (x + 255) & ~@as(usize, 255);
    }

    pub fn w4ScratchBytes(n: usize, pairs: usize, dims: usize, width: usize) usize {
        return align256(pairs * (width / 2)) + align256(pairs * (width / 16)) +
            align256(n * (dims / 2)) + align256(n * (dims / 16)) + align256(n * 4);
    }

    /// Shared byte layout of `s.moe_act` scratch for W4A4 (lets fused Route+Quant pre-populate x_q/x_sf/x_invgs).
    pub fn w4ScratchLayout(moe_act_scratch: u64, n: usize, pairs: usize, dims: usize, width: usize) W4Scratch {
        const act_q = moe_act_scratch;
        const act_sf = act_q + align256(pairs * (width / 2));
        const x_q = act_sf + align256(pairs * (width / 16));
        const x_sf = x_q + align256(n * (dims / 2));
        const x_invgs = x_sf + align256(n * (dims / 16));
        return .{ .act_q = act_q, .act_sf = act_sf, .x_q = x_q, .x_sf = x_sf, .x_invgs = x_invgs };
    }

    /// Exact native pre-packed tcgen05 weight byte counts for one MoE layer (4.50 bpw exact, 0 extra bytes vs BLK=576).
    pub fn nativeLayerBytes(l: experts.Layer) struct { up_fp4: usize, up_sfa: usize, dn_fp4: usize, dn_sfa: usize, total: usize } {
        const kg_up = l.dims / 32;
        const nb_up = l.width / 32;
        const t_up = nb_up / 2;
        const nst_up = (kg_up + 7) / 8;
        const up_fp4 = l.experts * t_up * 128 * (nst_up * 128);
        const up_sfa = l.experts * t_up * nst_up * 2048;

        const kg_dn = l.width / 32;
        const nb_dn = l.dims / 32;
        const t_dn = nb_dn / 4;
        const nst_dn = (kg_dn + 7) / 8;
        const dn_fp4 = l.experts * t_dn * 128 * (nst_dn * 128);
        const dn_sfa = l.experts * t_dn * nst_dn * 2048;
        return .{ .up_fp4 = up_fp4, .up_sfa = up_sfa, .dn_fp4 = dn_fp4, .dn_sfa = dn_sfa, .total = up_fp4 + up_sfa + dn_fp4 + dn_sfa };
    }

    pub fn variantSmem16(v: Variant) u32 {
        return switch (v) {
            .g, .gm, .ge, .gme => 8 * (4 * 8 * 576 + 16 * 8 * 64),
            else => smem(16),
        };
    }

    pub fn partsFrom(value: ?[]const u8) !usize {
        const v = value orelse return default_parts;
        if (std.mem.eql(u8, v, "1")) return 1;
        if (std.mem.eql(u8, v, "2")) return 2;
        return error.BadThorParts;
    }

    pub fn smem(rows: usize) u32 {
        const stages: u32 = if (rows == 16) 10 else 7;
        return stages * @as(u32, @intCast(4 * 4 * 576 + rows * 256));
    }

    pub fn enabled(value: ?[]const u8) bool {
        const v = value orelse return true;
        for ([_][]const u8{ "0", "off", "false", "no" }) |off| if (std.ascii.eqlIgnoreCase(v, off)) return false;
        return true;
    }

    fn loadB36(mod: Module, names: [3][:0]const u8, up_smem: u32, dn_smem: u32) !?B36 {
        const up_f = mod.function(names[0]) catch return null;
        const dn_f = mod.function(names[1]) catch return null;
        const dn16_f = mod.function(names[2]) catch return null;
        var b: B36 = .{ .up = up_f, .down = dn_f, .down16 = dn16_f };
        try b.up.allowDynamicShared(up_smem);
        try b.down.allowDynamicShared(dn_smem);
        try b.down16.allowDynamicShared(dn_smem);
        return b;
    }

    /// The kernels on compute capability 11.0 unless switched off; null on every other GPU or build.
    pub fn load(d: *const driver_.Driver, sms: usize) !?Thor {
        if (!enabled(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        const parts = try partsFrom(if (std.c.getenv(parts_env)) |v| std.mem.span(v) else null);
        if (parts == 2) return loadParts(d, sms, 2);
        const v = try variantFrom(if (std.c.getenv(variant_env)) |x| std.mem.span(x) else null);
        var t = (try loadNamed(d, sms, 1, variantSymbols(v), variantSmem16(v))) orelse return null;
        t.variant = v;
        if (variantTma(v)) try t.useTma(d);
        if (variantTwo(v)) {
            try t.useTwoTiles();
            try t.keepOne();
            _ = try t.useEkStore(try ekStoreFrom(if (std.c.getenv(ek_store_env)) |x| std.mem.span(x) else null));
        }
        if (v == .mek and t.rows_map != null) {
            if (std.c.getenv(exp_tile_env)) |x| {
                const parsed = std.fmt.parseInt(usize, std.mem.span(x), 10) catch default_exp_tile;
                t.exp_tile = @max(@as(usize, 64), parsed);
            }
            if (std.c.getenv(w4_tile_env)) |x| {
                const parsed = std.fmt.parseInt(usize, std.mem.span(x), 10) catch default_w4_tile;
                t.w4_tile = @max(@as(usize, 128), (parsed + 127) & ~@as(usize, 127));
            } else if (std.c.getenv(exp_tile_env) != null) {
                t.w4_tile = t.exp_tile;
            }
            if (std.c.getenv(w4_sum_tpu_env)) |x| {
                const parsed = std.fmt.parseInt(i32, std.mem.span(x), 10) catch 0;
                t.w4_sum_tpu = @max(@as(i32, 0), parsed);
            }
            if (enabled(if (std.c.getenv(exp_env)) |x| std.mem.span(x) else null)) {
                if (try loadB36(t.mod, .{ "tf_thor_up_exp", "tf_thor_down_exp", "tf_thor_down_exp16" }, exp_up_smem, exp_dn_smem)) |e| {
                    t.exp = .{ .up = e.up, .down = e.down, .down16 = e.down16 };
                }
            }
            if (enabled(if (std.c.getenv(b36_env)) |x| std.mem.span(x) else null)) {
                t.b36_32 = try loadB36(t.mod, .{ "tf_thor_up32_b36", "tf_thor_down32_c36", "tf_thor_down32_c36_16" }, b36_up32_smem, b36_dn32_smem);
                t.b36_64 = try loadB36(t.mod, .{ "tf_thor_up64_b36", "tf_thor_down64_c36", "tf_thor_down64_c36_16" }, b36_64_smem, b36_64_smem);
            }
            if (w4a4Wanted()) {
                if (t.mod.function("tf_thor_quant_nvfp4_rows")) |q_f| {
                    if (try loadB36(t.mod, .{ "tf_thor_up_w4a4", "tf_thor_down_w4a4", "tf_thor_down_w4a4_16" }, w4_up_smem, w4_dn_smem)) |b| {
                        var w4: W4A4 = .{ .quant = q_f, .up = b.up, .down = b.down, .down16 = b.down16 };
                        if (enabled(if (std.c.getenv(b36_env)) |x| std.mem.span(x) else null)) {
                            if (try loadB36(t.mod, .{ "tf_thor_up_w4a4_dyn", "tf_thor_down_w4a4_dyn", "tf_thor_down_w4a4_16_dyn" }, w4_up_smem, w4_dn_dyn_smem)) |wd| {
                                w4.up_dyn = wd.up;
                                w4.down_dyn = wd.down;
                                w4.down16_dyn = wd.down16;
                                if (t.mod.function("tf_thor_down_w4a4_sum_dyn")) |ds| {
                                    try ds.allowDynamicShared(w4_dn_dyn_smem);
                                    w4.down_sum_dyn = ds;
                                } else |_| {}
                            }
                        }
                        t.w4a4 = w4;
                    }
                } else |_| {}
                if (moeV12Wanted()) {
                    if (t.mod.function("tf_thor_pack_w4_native_up")) |pu| {
                        if (t.mod.function("tf_thor_pack_w4_native_down")) |pd| {
                            if (t.mod.function("tf_thor_moe_band_bounds")) |bb| {
                                if (t.mod.function("tf_thor_up_w4a4_v12")) |uv| {
                                    if (t.mod.function("tf_thor_down_w4a4_sum_v12")) |dv| {
                                        try uv.allowDynamicShared(w4_up12_smem);
                                        try dv.allowDynamicShared(w4_dn12_smem);
                                        var dy16: ?Function = null;
                                        if (t.mod.function("tf_thor_down_w4a4_y16_v12")) |fy16| {
                                            try fy16.allowDynamicShared(w4_dn12_smem);
                                            dy16 = fy16;
                                        } else |_| {}
                                        t.w4_v12 = .{ .pack_up = pu, .pack_down = pd, .band_bounds = bb, .up_v12 = uv, .down_sum_v12 = dv, .down_y16_v12 = dy16 };
                                        if (std.c.getenv(w4_tile_env) == null and std.c.getenv(exp_tile_env) == null) {
                                            t.w4_tile = default_w4_tile_v12;
                                        }
                                        if (std.c.getenv(dn_bands_env)) |x| {
                                            const parsed = std.fmt.parseInt(i32, std.mem.span(x), 10) catch 0;
                                            t.dn_bands = @max(@as(i32, 0), @min(@as(i32, 16), parsed));
                                        }
                                        if (std.c.getenv(dn_band_tile_env)) |x| {
                                            const parsed = std.fmt.parseInt(i32, std.mem.span(x), 10) catch 1024;
                                            t.dn_band_tile = @max(@as(i32, 0), parsed);
                                            t.dn_band_tile_set = true;
                                        }
                                        if (std.c.getenv(dn_v12_mode_env)) |x| {
                                            const parsed = std.fmt.parseInt(u8, std.mem.span(x), 10) catch 0;
                                            t.dn_v12_mode = @min(@as(u8, 2), parsed);
                                        }
                                        t.v15_dn_sum_on = moeV15DnSumWanted();
                                        t.v151_dn_sum_b1_on = moeV151DnSumB1Wanted();
                                        t.v151_dn_sum_bf16_on = moeV151DnSumBf16Wanted();
                                        t.v16_up_bankfix_on = moeV16UpBankfixWanted();
                                        t.v16_up_l2_pin_bytes = v16UpL2PinBytesFrom(if (std.c.getenv(v16_up_l2_pin_mb_env)) |lx| std.mem.span(lx) else null);
                                        t.v161_dn_l2sum_on = moeV161DnL2SumWanted();
                                        t.v161_l2sum_bands = v161L2SumBandsFrom(if (std.c.getenv(v161_l2sum_bands_env)) |lx| std.mem.span(lx) else null);
                                        t.v161_l2sum_cg = v161L2SumCgFrom(if (std.c.getenv(v161_l2sum_cg_env)) |lx| std.mem.span(lx) else null);
                                        t.v161_l2sum_cg_outer = v161L2SumCgOuterFrom(if (std.c.getenv(v161_l2sum_order_env)) |lx| std.mem.span(lx) else null);
                                        t.v162_dn_l2sum_det_on = moeV162DnL2SumDetWanted();
                                        t.v162_l2sum_bands = v162L2SumBandsFrom(if (std.c.getenv(v162_l2sum_bands_env)) |lx| std.mem.span(lx) else null);
                                        t.v162_l2sum_cg = v162L2SumCgFrom(if (std.c.getenv(v162_l2sum_cg_env)) |lx| std.mem.span(lx) else null);
                                        t.v162_l2sum_cg_outer = v162L2SumCgOuterFrom(if (std.c.getenv(v162_l2sum_order_env)) |lx| std.mem.span(lx) else null);
                                        t.v162_l2sum_graph = v162L2SumGraphWantedFor(if (std.c.getenv(v162_l2sum_graph_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_up_v2_on = moeV17UpV2Wanted();
                                        t.v17_up_xq_keep_mb = v17UpXqKeepMbFrom(if (std.c.getenv(v17_up_xq_keep_mb_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_pair_on = moeV17L2PairWanted();
                                        t.v17_l2_moe_mode = v17L2MoeModeFrom(if (std.c.getenv(v17_l2_moe_mode_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_bands = v17L2MoeBandsFrom(if (std.c.getenv(v17_l2_moe_bands_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_cg = v17L2MoeCgFrom(if (std.c.getenv(v17_l2_moe_cg_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_cg_outer = v161L2SumCgOuterFrom(if (std.c.getenv(v17_l2_moe_order_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_graph = v162L2SumGraphWantedFor(if (std.c.getenv(v17_l2_moe_graph_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_moe_pin = moeV151OptInFor(if (std.c.getenv(v17_l2_moe_pin_env)) |lx| std.mem.span(lx) else null);
                                        t.v17_l2_discard = v162L2SumGraphWantedFor(if (std.c.getenv(v17_l2_discard_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_det_on = moeV18S2DetWanted();
                                        t.v18_s2_mode = v18S2ModeFrom(if (std.c.getenv(v18_moe_s2_mode_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_q_shift = v18S2QShiftFrom(if (std.c.getenv(v18_moe_s2_q_shift_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_tile_mb = v18S2TileMbFrom(if (std.c.getenv(v18_moe_s2_tile_mb_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_bands = v17L2MoeBandsFrom(if (std.c.getenv(v18_moe_s2_bands_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_cg = v17L2MoeCgFrom(if (std.c.getenv(v18_moe_s2_cg_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_cg_outer = v161L2SumCgOuterFrom(if (std.c.getenv(v18_moe_s2_order_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_graph = v162L2SumGraphWantedFor(if (std.c.getenv(v18_moe_s2_graph_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_discard = v162L2SumGraphWantedFor(if (std.c.getenv(v18_moe_s2_discard_env)) |lx| std.mem.span(lx) else null);
                                        t.v18_s2_l2hot_mode = v18S2L2HotModeFrom(if (std.c.getenv(v18_moe_s2_l2hot_env)) |lx| std.mem.span(lx) else null);
                                        if (moeV13Wanted()) {
                                            if (t.mod.function("tf_thor_up_w4a4_v13")) |up13| {
                                                if (t.mod.function("tf_thor_down_w4a4_y16_v13")) |dy16_13| {
                                                    try up13.allowDynamicShared(w4_up13_smem);
                                                    try dy16_13.allowDynamicShared(w4_dn13_smem);
                                                    var dsum15: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_sum_v15")) |ds15| {
                                                        try ds15.allowDynamicShared(w4_dn13_smem);
                                                        dsum15 = ds15;
                                                    } else |_| {}
                                                    var dsum_bf16_151: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_sum_bf16_v151")) |ds151| {
                                                        try ds151.allowDynamicShared(w4_dn13_smem);
                                                        dsum_bf16_151 = ds151;
                                                    } else |_| {}
                                                    var up16: ?Function = null;
                                                    if (t.mod.function("tf_thor_up_w4a4_v16")) |fu16| {
                                                        try fu16.allowDynamicShared(w4_up16_smem);
                                                        up16 = fu16;
                                                    } else |_| {}
                                                    var dsum_l2_161: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_sum_l2tile_v161")) |ds161| {
                                                        try ds161.allowDynamicShared(w4_dn13_smem);
                                                        dsum_l2_161 = ds161;
                                                    } else |_| {}
                                                    const f32_zero_161: ?Function = t.mod.function("tf_thor_f32_tile_zero_v161") catch null;
                                                    const f32_flush_161: ?Function = t.mod.function("tf_thor_f32_tile_to_bf16_zero_v161") catch null;
                                                    var dsum_l2det_162: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_sum_l2det_v162")) |ds162| {
                                                        try ds162.allowDynamicShared(w4_dn13_smem);
                                                        dsum_l2det_162 = ds162;
                                                    } else |_| {}
                                                    const i64_flush_162: ?Function = t.mod.function("tf_thor_i64_tile_to_bf16_zero_v162") catch null;
                                                    var up17: ?Function = null;
                                                    if (t.mod.function("tf_thor_up_w4a4_v17")) |fu17| {
                                                        try fu17.allowDynamicShared(w4_up16_smem);
                                                        up17 = fu17;
                                                    } else |_| {}
                                                    var dl2_f16_17: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_l2f16_v17")) |f| {
                                                        try f.allowDynamicShared(w4_dn13_smem);
                                                        dl2_f16_17 = f;
                                                    } else |_| {}
                                                    var dl2_p4f16_17: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_l2pair4_f16_v17")) |f| {
                                                        try f.allowDynamicShared(w4_dn13_smem);
                                                        dl2_p4f16_17 = f;
                                                    } else |_| {}
                                                    var dl2_p4bf16_17: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_l2pair4_bf16_v17")) |f| {
                                                        try f.allowDynamicShared(w4_dn13_smem);
                                                        dl2_p4bf16_17 = f;
                                                    } else |_| {}
                                                    var dl2_f32_17: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_l2f32_v17")) |f| {
                                                        try f.allowDynamicShared(w4_dn13_smem);
                                                        dl2_f32_17 = f;
                                                    } else |_| {}
                                                    const fl2_f16_17: ?Function = t.mod.function("tf_thor_fold_l2f16_bf16_v17") catch null;
                                                    const fl2_p4f16_17: ?Function = t.mod.function("tf_thor_fold_l2pair4_f16_bf16_v17") catch null;
                                                    const fl2_p4bf16_17: ?Function = t.mod.function("tf_thor_fold_l2pair4_bf16_bf16_v17") catch null;
                                                    const fl2_f32_17: ?Function = t.mod.function("tf_thor_fold_l2f32_bf16_v17") catch null;
                                                    const discard_17: ?Function = t.mod.function("tf_thor_v17_l2_discard") catch null;
                                                    var d18_v4f32: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_v18_det_v4f32")) |f| {
                                                        try f.allowDynamicShared(w4_dn18_smem);
                                                        d18_v4f32 = f;
                                                    } else |_| {}
                                                    var d18_v4f16: ?Function = null;
                                                    if (t.mod.function("tf_thor_down_w4a4_v18_det_v4f16")) |f| {
                                                        try f.allowDynamicShared(w4_dn18_smem);
                                                        d18_v4f16 = f;
                                                    } else |_| {}
                                                    const f18_v4f32: ?Function = t.mod.function("tf_thor_fold_v18_det_v4f32") catch null;
                                                    const f18_v4f16: ?Function = t.mod.function("tf_thor_fold_v18_det_v4f16") catch null;
                                                    t.w4_v13 = .{
                                                        .up_v13 = up13,
                                                        .down_y16_v13 = dy16_13,
                                                        .down_sum_v15 = dsum15,
                                                        .down_sum_bf16_v151 = dsum_bf16_151,
                                                        .up_v16 = up16,
                                                        .down_sum_l2tile_v161 = dsum_l2_161,
                                                        .f32_tile_zero_v161 = f32_zero_161,
                                                        .f32_tile_to_bf16_zero_v161 = f32_flush_161,
                                                        .down_sum_l2det_v162 = dsum_l2det_162,
                                                        .i64_tile_to_bf16_zero_v162 = i64_flush_162,
                                                        .up_v17 = up17,
                                                        .down_l2f16_v17 = dl2_f16_17,
                                                        .down_l2pair4_f16_v17 = dl2_p4f16_17,
                                                        .down_l2pair4_bf16_v17 = dl2_p4bf16_17,
                                                        .down_l2f32_v17 = dl2_f32_17,
                                                        .fold_l2f16_v17 = fl2_f16_17,
                                                        .fold_l2pair4_f16_v17 = fl2_p4f16_17,
                                                        .fold_l2pair4_bf16_v17 = fl2_p4bf16_17,
                                                        .fold_l2f32_v17 = fl2_f32_17,
                                                        .l2_discard_v17 = discard_17,
                                                        .down_v18_det_v4f32 = d18_v4f32,
                                                        .down_v18_det_v4f16 = d18_v4f16,
                                                        .fold_v18_det_v4f32 = f18_v4f32,
                                                        .fold_v18_det_v4f16 = f18_v4f16,
                                                    };
                                                    var lib = d.lib;
                                                    t.stream_set_attr = lib.lookup(StreamSetAttr, "cuStreamSetAttribute");
                                                    const ctx_set_limit = lib.lookup(CtxSetLimit, "cuCtxSetLimit");
                                                    const dev_get_attr = lib.lookup(DeviceGetAttrRaw, "cuDeviceGetAttribute");
                                                    if (t.stream_set_attr != null and ctx_set_limit != null and dev_get_attr != null) {
                                                        var max_p: c_int = 0;
                                                        var max_w: c_int = 0;
                                                        _ = dev_get_attr.?(&max_p, cu_dev_attr_max_persisting_l2_cache_size, 0);
                                                        _ = dev_get_attr.?(&max_w, cu_dev_attr_max_access_policy_window_size, 0);
                                                        if (max_p > 0 and max_w > 0) {
                                                            const want_p = @min(@as(usize, @intCast(max_p)), v13_l2_pin_bytes);
                                                            if (ctx_set_limit.?(cu_limit_persisting_l2_cache_size, want_p) == 0) {
                                                                t.max_l2_window_bytes = @min(@as(usize, @intCast(max_w)), v13_l2_pin_bytes);
                                                                t.v13_l2_pin = enabled(if (std.c.getenv(v13_l2_pin_env)) |lx| std.mem.span(lx) else null);
                                                            }
                                                        }
                                                    }
                                                } else |_| {}
                                            } else |_| {}
                                        }
                                        if (nativeDecodeWanted()) {
                                            if (try loadB36(t.mod, .{ "tf_thor_up16_nat", "tf_thor_down16_nat", "tf_thor_down16_16_nat" }, nat16_smem, nat16_smem)) |n16| {
                                                if (try loadB36(t.mod, .{ "tf_thor_up32_nat", "tf_thor_down32_nat", "tf_thor_down32_16_nat" }, nat32_up_smem, nat32_dn_smem)) |n32| {
                                                    if (try loadB36(t.mod, .{ "tf_thor_up64_nat", "tf_thor_down64_nat", "tf_thor_down64_16_nat" }, nat64_smem, nat64_smem)) |n64| {
                                                        t.nat_decode = .{
                                                            .up16 = n16.up,
                                                            .down16 = n16.down,
                                                            .down16_16 = n16.down16,
                                                            .up32 = n32.up,
                                                            .down32 = n32.down,
                                                            .down32_16 = n32.down16,
                                                            .up64 = n64.up,
                                                            .down64 = n64.down,
                                                            .down64_16 = n64.down16,
                                                        };
                                                    }
                                                }
                                            }
                                        }
                                    } else |_| {}
                                } else |_| {}
                            } else |_| {}
                        } else |_| {}
                    } else |_| {}
                }
            }
            if (t.w4_v12 != null) {
                var bb = try memory.DeviceBuffer.alloc(d, band_buf_bytes);
                errdefer bb.free();
                try bb.fill8(0, null);
                t.band_buf = bb;
                const cache = try std.heap.page_allocator.create(NativeCache);
                cache.* = .{ .d = d };
                t.native_cache = cache;
                if (t.v162_dn_l2sum_det_on or t.v17_l2_moe_pair_on or t.v18_s2_det_on) {
                    const gc = try std.heap.page_allocator.create(L2DetGraphCache);
                    gc.* = .{
                        .gpa = std.heap.c_allocator,
                        .max_graphs = v191MaxL2DetGraphsFrom(if (std.c.getenv(v191_hc_graph_cache_env)) |x| std.mem.span(x) else null),
                    };
                    t.l2det_graphs = gc;
                }
            }
            errdefer if (t.l2det_graphs) |gc| {
                gc.deinit();
                std.heap.page_allocator.destroy(gc);
                t.l2det_graphs = null;
            };
            if (t.b36_32 != null or t.b36_64 != null or (t.w4a4 != null and t.w4a4.?.up_dyn != null) or t.w4_v12 != null) {
                var ctr = try memory.DeviceBuffer.alloc(d, 256);
                errdefer ctr.free();
                try ctr.fill8(0, null);
                t.dyn_ctr = ctr;
            }
        }
        return t;
    }

    pub fn loadParts(d: *const driver_.Driver, sms: usize, parts: usize) !?Thor {
        if (parts != 1 and parts != 2) return error.BadThorParts;
        return loadNamed(d, sms, parts, symbols(parts), smem(16));
    }

    pub fn loadNamed(d: *const driver_.Driver, sms: usize, parts: usize, names: [4][:0]const u8, smem16: u32) !?Thor {
        if (!kernels.available or kernels.thor_experts.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        var mod = try Module.load(d, kernels.thor_experts);
        errdefer mod.unload();
        var t: Thor = .{ .mod = mod, .fns = undefined, .sms = sms, .parts = parts, .smem16 = smem16 };
        for (names, &t.fns, 0..) |name, *f, i| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(if (i < 2) smem16 else smem(64));
        }
        return t;
    }

    pub fn unload(t: *Thor) void {
        if (t.l2det_graphs) |gc| {
            gc.deinit();
            std.heap.page_allocator.destroy(gc);
            t.l2det_graphs = null;
        }
        if (t.native_cache) |cache| {
            cache.deinit();
            std.heap.page_allocator.destroy(cache);
            t.native_cache = null;
        }
        if (t.band_buf) |*b| b.free();
        if (t.dyn_ctr) |*c| c.free();
        t.mod.unload();
    }

    /// The layers it qualifies for: NVFP4 SwiGLU without a clamp, 64-channel gate-up tiles and 128-channel down tiles.
    pub fn takes(l: experts.Layer, epi: experts.Epi) bool {
        if (l.format != .nvfp4 or l.relu2 or l.limit != 0 or epi == .down_bf16) return false;
        return l.width % 64 == 0 and l.dims % 128 == 0 and l.width >= 64;
    }

    pub fn run(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize) !void {
        return t.call(s, epi, in, l, p, out, items, skip, tile, false);
    }

    pub fn runY16(t: *const Thor, s: Stream, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize) !void {
        if ((tile != 64 or t.y16 == null) and (tile != 32 or t.b36_32 == null)) return error.OptionNotBuilt;
        return t.call(s, .down_f32, in, l, p, out, items, skip, tile, true);
    }

    pub fn takesB36_32(t: *const Thor, l: experts.Layer, n: usize) bool {
        return t.b36_32 != null and t.dyn_ctr != null and t.rows_map != null and n >= b36_min_rows and
            n <= b36_max_rows and takes(l, .up) and l.width <= 512;
    }

    pub fn takesB36_64(t: *const Thor, l: experts.Layer) bool {
        return t.b36_64 != null and t.dyn_ctr != null and t.rows_map != null and takes(l, .up) and l.width <= 512;
    }

    pub fn takesExp(t: *const Thor, l: experts.Layer, n: usize) bool {
        return t.exp != null and t.rows_map != null and l.up != 0 and l.down != 0 and n >= exp_min_rows and takes(l, .up) and
            l.dims <= 2048 and l.width <= 512 and l.width % 256 == 0 and l.dims % 128 == 0;
    }

    pub fn takesW4A4(t: *const Thor, l: experts.Layer, n: usize, slots: usize) bool {
        if (t.w4a4 == null or t.rows_map == null or n < w4a4_min_rows or !takes(l, .up)) return false;
        if (l.dims > 2048 or l.width > 512 or l.dims % 256 != 0 or l.width % 256 != 0) return false;
        return w4ScratchBytes(n, n * slots, l.dims, l.width) <= n * slots * l.width * 2;
    }

    pub fn hasW4A4Sum(t: *const Thor) bool {
        return t.w4a4 != null and t.w4a4.?.up_dyn != null and t.w4a4.?.down_sum_dyn != null and t.dyn_ctr != null and t.rows_map != null;
    }

    /// True when v12 native pre-packed MoE (UP-B8 + token-banded L2-co-resident DN_SUM) is loaded and ready.
    pub fn hasW4A4V12(t: *const Thor) bool {
        return t.w4_v12 != null and t.band_buf != null and t.dyn_ctr != null and t.rows_map != null and t.native_cache != null;
    }

    /// True when v12 native pre-packed DN_Y16 fast path (`tf_thor_down_w4a4_y16_v12`) is loaded and ready.
    pub fn hasW4A4Y16V12(t: *const Thor) bool {
        return t.hasW4A4V12() and t.w4_v12.?.down_y16_v12 != null;
    }

    /// True when v13 2-CTA Cluster TMA Multicast MoE (`TF_THOR_V13_F4_MOE2CTA=1`) is loaded and ready.
    pub fn hasW4A4V13(t: *const Thor) bool {
        return t.w4_v13 != null and t.hasW4A4V12();
    }

    /// True when V16-P3c-MoE lossless SMEM bank-fix + L2-balanced UP-v16 (`tf_thor_up_w4a4_v16`) is loaded and opted in.
    pub fn hasW4A4UpV16(t: *const Thor) bool {
        return t.hasW4A4V13() and t.v16_up_bankfix_on and t.w4_v13.?.up_v16 != null;
    }

    /// True when V16.1 L2-resident <= 16 MiB FP32 scratch tile -> BF16 flush+zero DN_SUM kernels are all loaded.
    pub fn hasW4A4SumL2V161(t: *const Thor) bool {
        return t.hasW4A4V13() and
            t.w4_v13.?.down_sum_l2tile_v161 != null and
            t.w4_v13.?.f32_tile_zero_v161 != null and
            t.w4_v13.?.f32_tile_to_bf16_zero_v161 != null;
    }

    /// True when V16.2 strictly deterministic Q23.40 int64 L2-resident DN_SUM + flush+zero kernels are all loaded.
    pub fn hasW4A4SumL2DetV162(t: *const Thor) bool {
        return t.hasW4A4V13() and
            t.w4_v13.?.down_sum_l2det_v162 != null and
            t.w4_v13.?.f32_tile_zero_v161 != null and
            t.w4_v13.?.i64_tile_to_bf16_zero_v162 != null;
    }

    pub fn hasW4A4UpV17(t: *const Thor) bool {
        return t.hasW4A4V13() and t.w4_v13.?.up_v17 != null;
    }

    pub fn hasW4A4L2PairV17(t: *const Thor) bool {
        if (!t.hasW4A4V13()) return false;
        const v13 = t.w4_v13.?;
        if (v13.f32_tile_zero_v161 == null) return false;
        return switch (t.v17_l2_moe_mode) {
            .f16 => v13.down_l2f16_v17 != null and v13.fold_l2f16_v17 != null,
            .pair4_f16 => v13.down_l2pair4_f16_v17 != null and v13.fold_l2pair4_f16_v17 != null,
            .pair4_bf16 => v13.down_l2pair4_bf16_v17 != null and v13.fold_l2pair4_bf16_v17 != null,
            .f32 => v13.down_l2f32_v17 != null and v13.fold_l2f32_v17 != null,
        };
    }

    pub fn hasW4A4S2DetV18(t: *const Thor) bool {
        if (!t.hasW4A4V13()) return false;
        const v13 = t.w4_v13.?;
        if (v13.f32_tile_zero_v161 == null) return false;
        return switch (t.v18_s2_mode) {
            .v4f32 => v13.down_v18_det_v4f32 != null and v13.fold_v18_det_v4f32 != null,
            .v4f16 => v13.down_v18_det_v4f16 != null and v13.fold_v18_det_v4f16 != null,
        };
    }

    /// Standalone V18 deterministic fold launcher (also callable from Combiner/Worker-B consumers).
    pub fn launchV18DetFoldEpoch(
        t: *const Thor,
        desc: V18BandReadyDesc,
        wts: u64,
        slots: usize,
        do_zero: bool,
        do_discard: bool,
        l2hot_out: bool,
    ) !void {
        const v13 = t.w4_v13 orelse return error.OptionNotBuilt;
        const fold_k: Function = switch (desc.mode) {
            .v4f32 => v13.fold_v18_det_v4f32 orelse return error.OptionNotBuilt,
            .v4f16 => v13.fold_v18_det_v4f16 orelse return error.OptionNotBuilt,
        };
        const eff_shift: u5 = if (desc.q_shift > 0) desc.q_shift else desc.mode.defaultShift();
        const inv_q_scale: f32 = 1.0 / @as(f32, @floatFromInt(@as(u32, 1) << eff_shift));
        var fa: launch_.Args = .{};
        fa.add(desc.scratch_ptr);
        fa.add(desc.out_sum_bf16);
        fa.add(desc.shared_bf16);
        fa.add(wts);
        fa.add(@as(i32, @intCast(slots)));
        fa.add(@as(i32, @intCast(desc.row_lo)));
        fa.add(@as(i32, @intCast(desc.band_rows)));
        fa.add(@as(i32, @intCast(desc.col_lo)));
        fa.add(@as(i32, @intCast(desc.tile_cols)));
        fa.add(@as(i32, @intCast(desc.dims)));
        fa.add(@as(i32, if (do_zero) 1 else 0));
        fa.add(@as(i32, if (do_discard) 1 else 0));
        fa.add(@as(i32, if (l2hot_out) 1 else 0));
        fa.add(inv_q_scale);
        const fblocks: u32 = @intCast(@min(@max(@as(usize, 1), (desc.band_rows + 7) / 8), t.sms * 8));
        try launch_.launch(fold_k, .{
            .grid = .{ .x = fblocks, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, desc.stream, &fa);
    }

    /// Lightweight 128B L2 dirty-line discard helper for dead scratch buffers (safe no-op if unaligned or absent).
    pub fn discardL2(t: *const Thor, s: Stream, ptr: u64, bytes: usize) !void {
        const v13 = t.w4_v13 orelse return;
        const df = v13.l2_discard_v17 orelse return;
        if (ptr == 0 or (ptr & 127) != 0 or bytes < 128) return;
        const n_lines: u64 = @intCast(bytes >> 7);
        var a: launch_.Args = .{};
        a.add(ptr);
        a.add(n_lines);
        const blocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_lines + 255) / 256))), t.sms * 8));
        try launch_.launch(df, .{ .grid = .{ .x = blocks, .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    /// True when unified native pre-packed decode kernels are loaded (safe to free legacy 17.3 GiB BLK=576 buffers!).
    pub fn hasNativeDecode(t: *const Thor) bool {
        return t.nat_decode != null and t.dyn_ctr != null and t.native_cache != null;
    }

    /// Eager load-time pre-packing of one NVFP4 MoE layer into native tcgen05 layout (0 ms on first cold prefill).
    pub fn prepackNative(t: *const Thor, s: Stream, l: experts.Layer) !bool {
        if (!t.hasW4A4V12() or !takes(l, .up)) return false;
        if (l.dims > 2048 or l.width > 512 or l.dims % 256 != 0 or l.width % 256 != 0) return false;
        _ = t.getOrPackNative(s, l) catch return false;
        return true;
    }

    /// Load-time pre-packing that IMMEDIATELY frees the duplicate 17.3 GiB legacy BLK=576 `up`/`down` buffers once
    /// native pre-packed weights are materialized (requires `hasNativeDecode()` so B=1..1023 decode stays unified!).
    pub fn prepackNativeConsume(t: *const Thor, s: Stream, up_buf: *memory.DeviceBuffer, down_buf: *memory.DeviceBuffer, l: experts.Layer) !bool {
        if (!(try t.prepackNative(s, l))) return false;
        if (t.hasNativeDecode() and l.up_scale != 0 and l.down_scale != 0) {
            try s.synchronize();
            const d_up = up_buf.d;
            const d_dn = down_buf.d;
            up_buf.free();
            down_buf.free();
            // Reset to empty borrowed zero buffers so owned.view() sees 0 and deinit() free() is a safe no-op.
            up_buf.* = .{ .d = d_up, .ptr = 0, .len = 0, .borrowed = true };
            down_buf.* = .{ .d = d_dn, .ptr = 0, .len = 0, .borrowed = true };
        }
        return true;
    }

    /// One-time GPU conversion of a layer's BLK=576 weights into native pre-packed tcgen05 FP4 + SFA layout (0 extra bytes vs BLK=576).
    pub fn packNativeLayer(t: *const Thor, d: *const driver_.Driver, s: Stream, l: experts.Layer) !NativeLayer {
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const sz = nativeLayerBytes(l);
        const kg_up = l.dims / 32;
        const nb_up = l.width / 32;
        const t_up = nb_up / 2;
        const nst_up = (kg_up + 7) / 8;
        const kg_dn = l.width / 32;
        const nb_dn = l.dims / 32;
        const t_dn = nb_dn / 4;
        const nst_dn = (kg_dn + 7) / 8;

        var w_up_fp4 = try memory.DeviceBuffer.alloc(d, sz.up_fp4);
        errdefer w_up_fp4.free();
        var w_up_sfa = try memory.DeviceBuffer.alloc(d, sz.up_sfa);
        errdefer w_up_sfa.free();
        var w_dn_fp4 = try memory.DeviceBuffer.alloc(d, sz.dn_fp4);
        errdefer w_dn_fp4.free();
        var w_dn_sfa = try memory.DeviceBuffer.alloc(d, sz.dn_sfa);
        errdefer w_dn_sfa.free();

        {
            var a: launch_.Args = .{};
            a.add(l.up);
            a.add(w_up_fp4.ptr);
            a.add(w_up_sfa.ptr);
            a.add(@as(i32, @intCast(l.experts)));
            a.add(@as(i32, @intCast(kg_up)));
            a.add(@as(i32, @intCast(nb_up)));
            try launch_.launch(v12.pack_up, .{
                .grid = .{ .x = @intCast(nst_up), .y = @intCast(t_up), .z = @intCast(l.experts) },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &a);
        }
        {
            var a: launch_.Args = .{};
            a.add(l.down);
            a.add(w_dn_fp4.ptr);
            a.add(w_dn_sfa.ptr);
            a.add(@as(i32, @intCast(l.experts)));
            a.add(@as(i32, @intCast(kg_dn)));
            a.add(@as(i32, @intCast(nb_dn)));
            try launch_.launch(v12.pack_down, .{
                .grid = .{ .x = @intCast(nst_dn), .y = @intCast(t_dn), .z = @intCast(l.experts) },
                .block = .{ .x = 128, .y = 1, .z = 1 },
            }, s, &a);
        }
        return .{
            .src_up = l.up,
            .src_down = l.down,
            .src_up_scale = l.up_scale,
            .src_down_scale = l.down_scale,
            .w_up_fp4 = w_up_fp4,
            .w_up_sfa = w_up_sfa,
            .w_dn_fp4 = w_dn_fp4,
            .w_dn_sfa = w_dn_sfa,
            .tmx_w_up = try weightMapFp4(enc, w_up_fp4.ptr, nst_up * 128, l.experts * t_up * 128),
            .tmx_w_dn = try weightMapFp4(enc, w_dn_fp4.ptr, nst_dn * 128, l.experts * t_dn * 128),
            .experts = l.experts,
            .dims = l.dims,
            .width = l.width,
        };
    }

    /// Lazy per-layer native cache lookup/populate (packs once on first prompt pass for a layer; O(1) hit thereafter).
    pub fn getOrPackNative(t: *const Thor, s: Stream, l: experts.Layer) !*const NativeLayer {
        const cache = t.native_cache orelse return error.OptionNotBuilt;
        if (cache.findLayer(l)) |hit| return hit;
        if (l.up == 0 or l.down == 0) return error.OptionNotBuilt;
        if (cache.len >= cache.entries.len) return error.OutOfMemory;
        cache.entries[cache.len] = try t.packNativeLayer(cache.d, s, l);
        const idx = cache.len;
        cache.len += 1;
        return &cache.entries[idx];
    }

    /// v12 Track M2 winning DN_Y16 path (-111.2 ms @ 32K, -81.6 ms @ 16K, 100% bit-exact):
    /// optional quant (skipped when `prequantized` via fused Route+Quant) -> persistent B-resident TPU=8 UP-B8
    /// -> native pre-packed 0-unpack-warp TPU=8 DN_Y16_v12 writing paired BF16 slots directly into `out_y`.
    pub fn runW4A4Y16V12(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        const nat = try t.getOrPackNative(s, l);
        try t.runW4A4Y16V12Packed(s, x_bf16, l, nat, p, moe_act_scratch, out_y, n, slots, items, skip, prequantized);
    }

    pub fn runW4A4Y16V12Packed(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, nat: *const NativeLayer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const dy16 = v12.down_y16_v12 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const sc = w4ScratchLayout(moe_act_scratch, n, pairs, l.dims, l.width);

        // 1. Per-row NVFP4 quant (skipped when tf_thor_route_quant_v12 already populated x_q/x_sf/x_invgs!)
        if (!prequantized) {
            const w4 = t.w4a4 orelse return error.OptionNotBuilt;
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(sc.x_q);
            qa.add(sc.x_sf);
            qa.add(sc.x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }

        // 2. Native pre-packed persistent B-resident TPU=8 UP-B8 (0 unpack warps, 32B-sector out_sf!)
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const tu = (tiles_up + 7) / 8;
            const units = items * tu;
            if (units > 0) {
                var ua: launch_.Args = .{};
                ua.add(sc.x_sf);
                ua.add(sc.x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(nat.w_up_sfa.ptr);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(sc.act_q);
                ua.add(sc.act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, sc.x_q, l.dims / 2));
                ua.add(nat.tmx_w_up);
                ua.add(ctr.ptr);
                const ugrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(v12.up_v12, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up12_threads, .y = 1, .z = 1 }, .shared = w4_up12_smem }, s, &ua);
            }
        }

        // 3. Native pre-packed 0-unpack-warp TPU=8 DN_Y16_v12 (2D TMA act_q + W_down_fp4, 100% bit-exact paired BF16!)
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const units = items * ((tiles + 7) / 8);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(sc.act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(nat.w_dn_sfa.ptr);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(out_y);
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs));
                da.add(nat.tmx_w_dn);
                da.add(ctr.ptr);
                const dgrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(dy16, .{ .grid = .{ .x = dgrid, .y = 1, .z = 1 }, .block = .{ .x = w4_dn12_threads, .y = 1, .z = 1 }, .shared = w4_dn12_smem }, s, &da);
            }
        }
    }

    /// v12 Track M2 native pre-packed MoE pass: optional quant (skipped when `prequantized` via fused Route+Quant)
    /// -> persistent B-resident TPU=8 UP-B8 -> <3us band_bounds -> token-banded L2-co-resident cg-outer DN_SUM.
    pub fn runW4A4SumV12(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        try t.runW4A4SumV12Mode(s, x_bf16, l, p, moe_act_scratch, wts, out_sum, n, slots, items, skip, prequantized, false);
    }

    /// As `runW4A4SumV12`, selecting V15.1 native Blackwell BF16x2 REDG (`out_bf16=true`) or FP32 (`out_bf16=false`).
    pub fn runW4A4SumV12Mode(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool, out_bf16: bool) !void {
        const nat = try t.getOrPackNative(s, l);
        try t.runW4A4SumV12PackedModeFold(s, x_bf16, l, nat, p, moe_act_scratch, wts, out_sum, n, slots, items, skip, prequantized, out_bf16, 0, null);
    }

    /// V17 extension: runs UP (optionally overlapping async shared expert on side stream), joins `pre_dn_wait_event`
    /// before S2, and folds `shared_bf16 * wts[slots-1]` directly into `out_sum` BF16 inside `tf_thor_i32_fold_bf16_v17`.
    pub fn runW4A4SumV12ModeFold(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool, out_bf16: bool, shared_bf16: u64, pre_dn_wait_event: ?Event) !void {
        const nat = try t.getOrPackNative(s, l);
        try t.runW4A4SumV12PackedModeFold(s, x_bf16, l, nat, p, moe_act_scratch, wts, out_sum, n, slots, items, skip, prequantized, out_bf16, shared_bf16, pre_dn_wait_event);
    }

    /// V18 Combiner AxB entry: runs Stage-1 (`quant + UP`) and then drives Stage-2 with a band-level consumer callback
    /// (`V18_MOE_S2_DET=1` W-resident `C=4` OR `V17_L2_MOE_PAIR=1` `f16|f32` direct `C=1` `[band_rows, dims]` with ZERO `Y_sum`!).
    pub fn runW4A4SumV12ModeWithConsumer(
        t: *const Thor,
        s: Stream,
        x_bf16: u64,
        l: experts.Layer,
        p: grouped.Plan,
        moe_act_scratch: u64,
        wts: u64,
        out_sum: u64,
        n: usize,
        slots: usize,
        items: usize,
        skip: i32,
        prequantized: bool,
        bands_override: usize,
        ctx: anytype,
        comptime on_tile_ready: fn (@TypeOf(ctx), V18BandReadyDesc) anyerror!bool,
    ) !void {
        const nat = try t.getOrPackNative(s, l);
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const bbuf = t.band_buf orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const sc = w4ScratchLayout(moe_act_scratch, n, pairs, l.dims, l.width);

        if (!prequantized) {
            const w4 = t.w4a4 orelse return error.OptionNotBuilt;
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(sc.x_q);
            qa.add(sc.x_sf);
            qa.add(sc.x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }

        const use_v18_s2det = t.v18_s2_det_on and t.hasW4A4S2DetV18();
        const use_v17_l2pair = !use_v18_s2det and t.v17_l2_moe_pair_on and t.hasW4A4L2PairV17();
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const tu = (tiles_up + 7) / 8;
            const units = items * tu;
            if (units > 0) {
                const use_up17 = t.v17_up_v2_on and t.hasW4A4UpV17();
                const use_up16 = !use_up17 and t.v16_up_bankfix_on and t.w4_v13.?.up_v16 != null;
                const up_l2_cap: usize = if (use_up17) (t.v17_up_xq_keep_mb << 20) else if (use_up16) t.v16_up_l2_pin_bytes else v13_l2_pin_bytes;
                const up_l2_bytes = @min(n * (l.dims / 2), up_l2_cap);
                if (up_l2_bytes > 0) t.setL2Window(s, sc.x_q, up_l2_bytes);
                defer if (up_l2_bytes > 0) t.setL2Window(s, 0, 0);
                var ua: launch_.Args = .{};
                ua.add(sc.x_sf);
                ua.add(sc.x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(nat.w_up_sfa.ptr);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(sc.act_q);
                ua.add(sc.act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, sc.x_q, l.dims / 2));
                ua.add(nat.tmx_w_up);
                ua.add(ctr.ptr);
                if (use_up17) {
                    const row_bytes = l.dims / 2;
                    const xq_keep_rows: i32 = if (row_bytes == 0) 0 else @intCast(@min(n, (t.v17_up_xq_keep_mb << 20) / row_bytes));
                    ua.add(xq_keep_rows);
                }
                const ugrid = clusterGridX(units, t.sms);
                const up_fn = if (use_up17) t.w4_v13.?.up_v17.? else if (use_up16) t.w4_v13.?.up_v16.? else t.w4_v13.?.up_v13;
                const up_smem: u32 = if (use_up17 or use_up16) w4_up16_smem else w4_up13_smem;
                try launch_.launch(up_fn, .{
                    .grid = .{ .x = ugrid, .y = 1, .z = 1 },
                    .block = .{ .x = w4_up13_threads, .y = 1, .z = 1 },
                    .shared = up_smem,
                    .cluster = .{ .x = 2, .y = 1, .z = 1 },
                }, s, &ua);
            }
        }

        if (use_v18_s2det) {
            try t.runW4A4V18DetStage2WithConsumerBands(s, l, nat, p, sc, wts, out_sum, 0, n, slots, items, skip, bands_override, ctx, on_tile_ready);
            return;
        }

        if (use_v17_l2pair) {
            const v13 = t.w4_v13 orelse return error.OptionNotBuilt;
            const mode = t.v17_l2_moe_mode;
            const dn_fn: Function = switch (mode) {
                .f16 => v13.down_l2f16_v17 orelse return error.OptionNotBuilt,
                .f32 => v13.down_l2f32_v17 orelse return error.OptionNotBuilt,
                else => return error.OptionNotBuilt,
            };
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const bands = @max(@as(usize, 1), bands_override);
            const max_band_rows = (n + bands - 1) / bands;
            const tile_bytes = max_band_rows * l.dims * mode.elemBytes();
            const band_tile: i32 = t.dn_band_tile;
            const band_offs_ptr = bbuf.ptr;
            const band_items_ptr = bbuf.ptr + 256;
            const tpu_i: i32 = @intCast(tiles);
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dgrid: u32 = clusterGridX(items, t.sms);
            const scratch_ptr = out_sum;

            {
                var ba: launch_.Args = .{};
                ba.add(p.items);
                ba.add(p.counts);
                ba.add(p.members);
                ba.add(@as(i32, @intCast(items)));
                ba.add(@as(i32, @intCast(l.experts)));
                ba.add(@as(i32, @intCast(n)));
                ba.add(@as(i32, @intCast(slots)));
                ba.add(skip);
                ba.add(@as(i32, @intCast(bands)));
                ba.add(band_tile);
                ba.add(@as(i32, @intCast(max_band_items)));
                ba.add(band_items_ptr);
                ba.add(band_offs_ptr);
                try launch_.launch(v12.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, s, &ba);
            }
            if (tile_bytes > 0) {
                const n_u4: u64 = @intCast((tile_bytes + 15) / 16);
                var za: launch_.Args = .{};
                za.add(scratch_ptr);
                za.add(n_u4);
                const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_u4 + 255) / 256))), t.sms * 8));
                try launch_.launch(v13.f32_tile_zero_v161.?, .{
                    .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, s, &za);
            }
            const act_q_stride: i32 = @intCast(l.width / 2);
            const discard_act: i32 = if (t.v17_l2_discard) 1 else 0;
            for (0..bands) |b| {
                const rr = bandRowRange(n, bands, b);
                const band_rows = rr.hi - rr.lo;
                if (band_rows == 0) continue;
                {
                    var da: launch_.Args = .{};
                    da.add(sc.act_sf);
                    da.add(@as(i32, @intCast(l.width / 16)));
                    da.add(nat.w_dn_sfa.ptr);
                    da.add(l.down_scale);
                    da.add(@as(i32, @intCast(kg)));
                    da.add(@as(i32, @intCast(nb)));
                    da.add(band_items_ptr);
                    da.add(band_offs_ptr);
                    da.add(p.members);
                    da.add(wts);
                    da.add(@as(i32, @intCast(slots)));
                    da.add(scratch_ptr);
                    da.add(@as(i32, @intCast(n)));
                    da.add(@as(i32, @intCast(l.dims)));
                    da.add(@as(i32, @intCast(bands)));
                    da.add(tmx_act);
                    da.add(nat.tmx_w_dn);
                    da.add(ctr.ptr);
                    da.add(tpu_i);
                    da.add(@as(i32, 0));
                    da.add(@as(i32, @intCast(b)));
                    da.add(sc.act_q);
                    da.add(act_q_stride);
                    da.add(discard_act);
                    try launch_.launch(dn_fn, .{
                        .grid = .{ .x = dgrid, .y = 1, .z = 1 },
                        .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                        .shared = w4_dn13_smem,
                        .cluster = .{ .x = 2, .y = 1, .z = 1 },
                    }, s, &da);
                }
                const desc: V18BandReadyDesc = .{
                    .stream = s,
                    .scratch_ptr = scratch_ptr,
                    .out_sum_bf16 = out_sum,
                    .shared_bf16 = 0,
                    .row_lo = rr.lo,
                    .band_rows = band_rows,
                    .col_lo = 0,
                    .tile_cols = l.dims,
                    .n = n,
                    .dims = l.dims,
                    .mode = if (mode == .f16) .v4f16 else .v4f32,
                    .q_shift = 0,
                    .band_complete = true,
                    .is_final_epoch = (b + 1 == bands),
                    .band_idx = b,
                    .bands = bands,
                };
                const consumed = try on_tile_ready(ctx, desc);
                if (!consumed) return error.UnexpectedTensor;
            }
            return;
        }
        return error.OptionNotBuilt;
    }

    /// V19 Combiner Hook #3: Stage-1 (`quant + UP`) -> optional `pre_dn_wait_event` -> CUDA-Graphed Stage-2
    /// (`V18_MOE_S2_DET` `C=4` OR `V17_L2_MOE_PAIR` `f16|f32` `C=4` band-outer!) driving `wb_moe_fold_cols_v19` +
    /// `runBandReadoutFromHRinvV19` with ZERO `Y_sum` writes and ZERO inter-stream stalls inside the graph.
    pub fn runW4A4SumV12ModeWithConsumerV19Cols(
        t: *const Thor,
        s: Stream,
        x_bf16: u64,
        l: experts.Layer,
        p: grouped.Plan,
        moe_act_scratch: u64,
        wts: u64,
        out_sum: u64,
        n: usize,
        slots: usize,
        items: usize,
        skip: i32,
        prequantized: bool,
        bands_override: usize,
        pre_dn_wait_event: ?Event,
        ext_hash0: u64,
        ext_hash1: u64,
        ctx: anytype,
        comptime on_tile_ready: fn (@TypeOf(ctx), V18BandReadyDesc) anyerror!bool,
    ) !void {
        const nat = try t.getOrPackNative(s, l);
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const v13 = t.w4_v13 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const bbuf = t.band_buf orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const sc = w4ScratchLayout(moe_act_scratch, n, pairs, l.dims, l.width);

        if (!prequantized) {
            const w4 = t.w4a4 orelse return error.OptionNotBuilt;
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(sc.x_q);
            qa.add(sc.x_sf);
            qa.add(sc.x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }

        const use_v18_s2det = t.v18_s2_det_on and t.hasW4A4S2DetV18();
        const use_v17_l2pair = !use_v18_s2det and t.v17_l2_moe_pair_on and t.hasW4A4L2PairV17();
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const tu = (tiles_up + 7) / 8;
            const units = items * tu;
            if (units > 0) {
                const use_up17 = t.v17_up_v2_on and t.hasW4A4UpV17();
                const use_up16 = !use_up17 and t.v16_up_bankfix_on and v13.up_v16 != null;
                const up_l2_cap: usize = if (use_up17) (t.v17_up_xq_keep_mb << 20) else if (use_up16) t.v16_up_l2_pin_bytes else v13_l2_pin_bytes;
                const up_l2_bytes = @min(n * (l.dims / 2), up_l2_cap);
                if (up_l2_bytes > 0) t.setL2Window(s, sc.x_q, up_l2_bytes);
                defer if (up_l2_bytes > 0) t.setL2Window(s, 0, 0);
                var ua: launch_.Args = .{};
                ua.add(sc.x_sf);
                ua.add(sc.x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(nat.w_up_sfa.ptr);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(sc.act_q);
                ua.add(sc.act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, sc.x_q, l.dims / 2));
                ua.add(nat.tmx_w_up);
                ua.add(ctr.ptr);
                if (use_up17) {
                    const row_bytes = l.dims / 2;
                    const xq_keep_rows: i32 = if (row_bytes == 0) 0 else @intCast(@min(n, (t.v17_up_xq_keep_mb << 20) / row_bytes));
                    ua.add(xq_keep_rows);
                }
                const ugrid = clusterGridX(units, t.sms);
                const up_fn = if (use_up17) v13.up_v17.? else if (use_up16) v13.up_v16.? else v13.up_v13;
                const up_smem: u32 = if (use_up17 or use_up16) w4_up16_smem else w4_up13_smem;
                try launch_.launch(up_fn, .{
                    .grid = .{ .x = ugrid, .y = 1, .z = 1 },
                    .block = .{ .x = w4_up13_threads, .y = 1, .z = 1 },
                    .shared = up_smem,
                    .cluster = .{ .x = 2, .y = 1, .z = 1 },
                }, s, &ua);
            }
        }

        // Join async Shared Expert right AFTER Stage-1 UP and BEFORE Stage-2 CUDA Graph capture!
        if (pre_dn_wait_event) |ev| try s.wait(ev);

        if (use_v18_s2det) {
            try t.runW4A4V18DetStage2WithConsumerBandsGraphed(s, l, nat, p, sc, wts, out_sum, 0, n, slots, items, skip, bands_override, ext_hash0, ext_hash1, ctx, on_tile_ready);
            return;
        }

        if (use_v17_l2pair) {
            const mode = t.v17_l2_moe_mode;
            const dn_fn: Function = switch (mode) {
                .f16 => v13.down_l2f16_v17 orelse return error.OptionNotBuilt,
                .f32 => v13.down_l2f32_v17 orelse return error.OptionNotBuilt,
                else => return error.OptionNotBuilt,
            };
            const req_b = if (bands_override > 0) bands_override else t.v17_l2_moe_bands;
            const pair_plan = l2PairV17Plan(n, l.dims, mode, req_b, t.v17_l2_moe_cg);
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const band_tile: i32 = t.dn_band_tile;
            const band_offs_ptr = bbuf.ptr;
            const band_items_ptr = bbuf.ptr + 256;
            const tpu_i: i32 = @intCast(pair_plan.tpu);
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dgrid: u32 = clusterGridX(items, t.sms);
            const scratch_ptr = out_sum + align256(n * l.dims * 2);
            const CtxT = @TypeOf(ctx);

            const emitPairColsBody = struct {
                fn go(
                    th: *const Thor,
                    st: Stream,
                    v12_k: W4V12,
                    v13_k: W4V13,
                    dn_k: Function,
                    plan_p: L2SumPlan,
                    mode_in: V17L2Mode,
                    do_disc: bool,
                    p_in: grouped.Plan,
                    l_in: experts.Layer,
                    nat_in: *const NativeLayer,
                    sc_in: W4Scratch,
                    wts_p: u64,
                    out_p: u64,
                    scratch_p: u64,
                    band_items_p: u64,
                    band_offs_p: u64,
                    ctr_p: u64,
                    tmx_a: TensorMap,
                    n_in: usize,
                    slots_in: usize,
                    items_in: usize,
                    skip_in: i32,
                    band_tile_in: i32,
                    kg_in: usize,
                    nb_in: usize,
                    tiles_in: usize,
                    tpu_arg: i32,
                    dgrid_in: u32,
                    cb_ctx: CtxT,
                ) !void {
                    {
                        var ba: launch_.Args = .{};
                        ba.add(p_in.items);
                        ba.add(p_in.counts);
                        ba.add(p_in.members);
                        ba.add(@as(i32, @intCast(items_in)));
                        ba.add(@as(i32, @intCast(l_in.experts)));
                        ba.add(@as(i32, @intCast(n_in)));
                        ba.add(@as(i32, @intCast(slots_in)));
                        ba.add(skip_in);
                        ba.add(@as(i32, @intCast(plan_p.bands)));
                        ba.add(band_tile_in);
                        ba.add(@as(i32, @intCast(max_band_items)));
                        ba.add(band_items_p);
                        ba.add(band_offs_p);
                        try launch_.launch(v12_k.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, st, &ba);
                    }
                    if (plan_p.tile_bytes > 0) {
                        const n_u4: u64 = @intCast((plan_p.tile_bytes + 15) / 16);
                        var za: launch_.Args = .{};
                        za.add(scratch_p);
                        za.add(n_u4);
                        const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_u4 + 255) / 256))), th.sms * 8));
                        try launch_.launch(v13_k.f32_tile_zero_v161.?, .{
                            .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                            .block = .{ .x = 256, .y = 1, .z = 1 },
                        }, st, &za);
                    }
                    const total_epochs = plan_p.bands * plan_p.num_cgs;
                    const act_q_stride: i32 = @intCast(l_in.width / 2);
                    for (0..total_epochs) |ep| {
                        const b: usize = ep / plan_p.num_cgs;
                        const cg: usize = ep % plan_p.num_cgs;
                        const rr = bandRowRange(n_in, plan_p.bands, b);
                        const band_rows = rr.hi - rr.lo;
                        const col_lo = cg * plan_p.tpu * 128;
                        const cur_nt = @min(plan_p.tpu, tiles_in - cg * plan_p.tpu);
                        const tile_cols = cur_nt * 128;
                        if (band_rows == 0 or tile_cols == 0) continue;
                        const discard_act: i32 = if (do_disc and (cg + 1 == plan_p.num_cgs)) 1 else 0;
                        {
                            var da: launch_.Args = .{};
                            da.add(sc_in.act_sf);
                            da.add(@as(i32, @intCast(l_in.width / 16)));
                            da.add(nat_in.w_dn_sfa.ptr);
                            da.add(l_in.down_scale);
                            da.add(@as(i32, @intCast(kg_in)));
                            da.add(@as(i32, @intCast(nb_in)));
                            da.add(band_items_p);
                            da.add(band_offs_p);
                            da.add(p_in.members);
                            da.add(wts_p);
                            da.add(@as(i32, @intCast(slots_in)));
                            da.add(scratch_p);
                            da.add(@as(i32, @intCast(n_in)));
                            da.add(@as(i32, @intCast(l_in.dims)));
                            da.add(@as(i32, @intCast(plan_p.bands)));
                            da.add(tmx_a);
                            da.add(nat_in.tmx_w_dn);
                            da.add(ctr_p);
                            da.add(tpu_arg);
                            da.add(@as(i32, @intCast(cg)));
                            da.add(@as(i32, @intCast(b)));
                            da.add(sc_in.act_q);
                            da.add(act_q_stride);
                            da.add(discard_act);
                            try launch_.launch(dn_k, .{
                                .grid = .{ .x = dgrid_in, .y = 1, .z = 1 },
                                .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                                .shared = w4_dn13_smem,
                                .cluster = .{ .x = 2, .y = 1, .z = 1 },
                            }, st, &da);
                        }
                        const desc: V18BandReadyDesc = .{
                            .stream = st,
                            .scratch_ptr = scratch_p,
                            .out_sum_bf16 = out_p,
                            .shared_bf16 = 0,
                            .row_lo = rr.lo,
                            .band_rows = band_rows,
                            .col_lo = col_lo,
                            .tile_cols = tile_cols,
                            .n = n_in,
                            .dims = l_in.dims,
                            .mode = if (mode_in == .f16) .v4f16 else .v4f32,
                            .q_shift = 0,
                            .band_complete = (cg + 1 == plan_p.num_cgs),
                            .is_final_epoch = (ep + 1 == total_epochs),
                            .band_idx = b,
                            .bands = plan_p.bands,
                        };
                        const consumed = try on_tile_ready(cb_ctx, desc);
                        if (!consumed) return error.UnexpectedTensor;
                    }
                }
            }.go;

            if (t.v17_l2_moe_graph and (ext_hash0 != 0 or ext_hash1 != 0)) if (t.l2det_graphs) |gcache| {
                if ((graph_.captureStatus(s) catch .active) == .none) {
                    const gkey: L2DetGraphKey = .{
                        .stream = if (s.handle) |h| @intFromPtr(h) else 0,
                        .act_q = sc.act_q,
                        .w_dn_sfa = nat.w_dn_sfa.ptr,
                        .dn_scale = l.down_scale,
                        .items_ptr = p.items,
                        .counts_ptr = p.counts,
                        .members_ptr = p.members,
                        .wts = wts,
                        .out_sum = out_sum,
                        .n = @intCast(n),
                        .dims = @intCast(l.dims),
                        .width = @intCast(l.width),
                        .experts = @intCast(l.experts),
                        .items = @intCast(items),
                        .band_tile = band_tile,
                        .skip = skip,
                        .slots = @intCast(slots),
                        .bands = @intCast(pair_plan.bands),
                        .tpu = @intCast(pair_plan.tpu),
                        .cg_outer = false,
                        .shared_bf16 = 0,
                        .is_v17 = true,
                        .v17_mode = @intFromEnum(mode),
                        .v17_discard = t.v17_l2_discard,
                        .ext_hash0 = ext_hash0,
                        .ext_hash1 = ext_hash1,
                    };
                    if (gcache.map.get(gkey)) |exec| {
                        try exec.launchOn(s);
                        return;
                    }
                    if (gcache.map.count() >= gcache.max_graphs) gcache.clear(s);
                    if (graph_.beginCapture(s, .thread_local)) |_| {
                        const emit_ok = if (emitPairColsBody(t, s, v12, v13, dn_fn, pair_plan, mode, t.v17_l2_discard, p, l, nat, sc, wts, out_sum, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid, ctx)) true else |_| false;
                        if (graph_.endCapture(s)) |captured| {
                            var g = captured;
                            defer g.deinit();
                            if (emit_ok) {
                                if (g.instantiate()) |exec| {
                                    var owned = exec;
                                    errdefer owned.deinit();
                                    try gcache.map.put(gcache.gpa, gkey, owned);
                                    try owned.launchOn(s);
                                    return;
                                } else |_| {}
                            }
                        } else |_| {}
                    } else |_| {}
                }
            };
            try emitPairColsBody(t, s, v12, v13, dn_fn, pair_plan, mode, t.v17_l2_discard, p, l, nat, sc, wts, out_sum, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid, ctx);
            return;
        }
        return error.OptionNotBuilt;
    }

    pub fn runW4A4SumV12Packed(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, nat: *const NativeLayer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        try t.runW4A4SumV12PackedModeFold(s, x_bf16, l, nat, p, moe_act_scratch, wts, out_sum, n, slots, items, skip, prequantized, false, 0, null);
    }

    pub fn runW4A4SumV12PackedMode(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, nat: *const NativeLayer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool, out_bf16: bool) !void {
        try t.runW4A4SumV12PackedModeFold(s, x_bf16, l, nat, p, moe_act_scratch, wts, out_sum, n, slots, items, skip, prequantized, out_bf16, 0, null);
    }

    pub fn runW4A4SumV12PackedModeFold(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, nat: *const NativeLayer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool, out_bf16: bool, shared_bf16: u64, pre_dn_wait_event: ?Event) !void {
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const bbuf = t.band_buf orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const sc = w4ScratchLayout(moe_act_scratch, n, pairs, l.dims, l.width);

        // 1. Per-row NVFP4 quant (skipped when tf_thor_route_quant_v12 already populated x_q/x_sf/x_invgs!)
        if (!prequantized) {
            const w4 = t.w4a4 orelse return error.OptionNotBuilt;
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(sc.x_q);
            qa.add(sc.x_sf);
            qa.add(sc.x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }

        // 2. Native pre-packed UP: 2-CTA cluster UP-v17/UP-v16/UP-v13 when V15/V15.1/V16.1/V16.2/V17 DN_SUM is active, else V12 UP-B8.
        const use_v18_s2det = out_bf16 and t.v18_s2_det_on and t.hasW4A4S2DetV18();
        const use_v17_l2pair = !use_v18_s2det and out_bf16 and t.v17_l2_moe_pair_on and t.hasW4A4L2PairV17();
        const use_v162_l2det = !use_v18_s2det and !use_v17_l2pair and out_bf16 and t.v162_dn_l2sum_det_on and t.hasW4A4SumL2DetV162();
        const use_v161_l2sum = !use_v18_s2det and !use_v17_l2pair and !use_v162_l2det and out_bf16 and t.v161_dn_l2sum_on and t.hasW4A4SumL2V161();
        const use_v151_bf16 = !use_v18_s2det and !use_v17_l2pair and !use_v162_l2det and !use_v161_l2sum and out_bf16 and t.hasW4A4SumBf16V151();
        const v151_b1_mode = use_v151_bf16 or (!use_v18_s2det and !use_v17_l2pair and !use_v162_l2det and !use_v161_l2sum and t.v151_dn_sum_b1_on);
        const use_v15_sum = use_v18_s2det or use_v17_l2pair or use_v162_l2det or use_v161_l2sum or use_v151_bf16 or ((t.v15_dn_sum_on or t.v151_dn_sum_b1_on) and t.hasW4A4V13() and t.w4_v13.?.down_sum_v15 != null);
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const tu = (tiles_up + 7) / 8;
            const units = items * tu;
            if (units > 0) {
                const use_up17 = use_v15_sum and t.v17_up_v2_on and t.hasW4A4UpV17();
                const use_up16 = !use_up17 and (use_v17_l2pair or use_v162_l2det or use_v161_l2sum) and t.v16_up_bankfix_on and t.w4_v13.?.up_v16 != null;
                const up_l2_cap: usize = if (use_up17) (t.v17_up_xq_keep_mb << 20) else if (use_up16) t.v16_up_l2_pin_bytes else v13_l2_pin_bytes;
                // Scoped persisting L2 pin strictly for X_q[0..up_l2_cap] (cleared via defer before any cuBLASLt!),
                // paired with up_v17 evict_first on X_q[up_l2_cap..] so unpinned X_q never thrashes W_up/XSF.
                const up_l2_bytes = if (use_v15_sum) @min(n * (l.dims / 2), up_l2_cap) else 0;
                if (up_l2_bytes > 0) t.setL2Window(s, sc.x_q, up_l2_bytes);
                defer if (up_l2_bytes > 0) t.setL2Window(s, 0, 0);
                var ua: launch_.Args = .{};
                ua.add(sc.x_sf);
                ua.add(sc.x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(nat.w_up_sfa.ptr);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(sc.act_q);
                ua.add(sc.act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, sc.x_q, l.dims / 2));
                ua.add(nat.tmx_w_up);
                ua.add(ctr.ptr);
                if (use_up17) {
                    const row_bytes = l.dims / 2;
                    const xq_keep_rows: i32 = if (row_bytes == 0) 0 else @intCast(@min(n, (t.v17_up_xq_keep_mb << 20) / row_bytes));
                    ua.add(xq_keep_rows);
                }
                if (use_v15_sum) {
                    const ugrid = clusterGridX(units, t.sms);
                    const up_fn = if (use_up17) t.w4_v13.?.up_v17.? else if (use_up16) t.w4_v13.?.up_v16.? else t.w4_v13.?.up_v13;
                    const up_smem: u32 = if (use_up17 or use_up16) w4_up16_smem else w4_up13_smem;
                    try launch_.launch(up_fn, .{
                        .grid = .{ .x = ugrid, .y = 1, .z = 1 },
                        .block = .{ .x = w4_up13_threads, .y = 1, .z = 1 },
                        .shared = up_smem,
                        .cluster = .{ .x = 2, .y = 1, .z = 1 },
                    }, s, &ua);
                } else {
                    const ugrid: u32 = @intCast(@min(units, t.sms));
                    try launch_.launch(v12.up_v12, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up12_threads, .y = 1, .z = 1 }, .shared = w4_up12_smem }, s, &ua);
                }
            }
        }

        // Join overlapped async shared expert right after UP completes and before S2 fold consumes `shared_bf16`.
        if (pre_dn_wait_event) |ev| try s.wait(ev);

        // 3v18. V18 Track 1: 100% Deterministic W-Resident-SMEM 128-bit Vector L2-Folded S2 + Combiner Handoff
        if (use_v18_s2det) {
            try t.runW4A4V18DetStage2WithConsumer(s, l, nat, p, sc, wts, out_sum, shared_bf16, n, slots, items, skip, {}, null);
            return;
        }

        // 3v17. V17-v2 Zero-Y16 Vectorized 128-bit REDG L2-Striped S2 + Scoped L2 Pin + Optional Deferred Shared Fold
        if (use_v17_l2pair) {
            const v13 = t.w4_v13.?;
            const mode = t.v17_l2_moe_mode;
            const dn_fn: Function = switch (mode) {
                .f16 => v13.down_l2f16_v17.?,
                .pair4_f16 => v13.down_l2pair4_f16_v17.?,
                .pair4_bf16 => v13.down_l2pair4_bf16_v17.?,
                .f32 => v13.down_l2f32_v17.?,
            };
            const fold_fn: Function = switch (mode) {
                .f16 => v13.fold_l2f16_v17.?,
                .pair4_f16 => v13.fold_l2pair4_f16_v17.?,
                .pair4_bf16 => v13.fold_l2pair4_bf16_v17.?,
                .f32 => v13.fold_l2f32_v17.?,
            };
            const pair_plan = l2PairV17Plan(n, l.dims, mode, t.v17_l2_moe_bands, t.v17_l2_moe_cg);
            const band_tile: i32 = t.dn_band_tile;
            const band_offs_ptr = bbuf.ptr;
            const band_items_ptr = bbuf.ptr + 256;
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tpu_i: i32 = @intCast(if (t.v17_l2_moe_cg_outer) (100 + pair_plan.tpu) else pair_plan.tpu);
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dgrid: u32 = clusterGridX(items, t.sms);
            // Zero-VRAM alias inside unused 2nd half of s.moe_f32 [align256(n*dims*2) .. (n+1)*dims*4):
            // pair_plan.tile_bytes <= min(16 MiB, n * dims * 2) for all n >= 2048.
            const scratch_ptr = out_sum + align256(n * l.dims * 2);
            const pin_bytes: usize = if (t.v17_l2_moe_pin) @min(pair_plan.tile_bytes, v161_l2sum_max_tile_bytes) else 0;
            if (pin_bytes > 0) t.setL2Window(s, scratch_ptr, pin_bytes);
            defer if (pin_bytes > 0) t.setL2Window(s, 0, 0);

            const emitL2PairBody = struct {
                fn go(
                    th: *const Thor,
                    st: Stream,
                    v12_k: W4V12,
                    v13_k: W4V13,
                    dn_k: Function,
                    fold_k: Function,
                    plan_p: L2SumPlan,
                    cg_outer: bool,
                    do_disc: bool,
                    p_in: grouped.Plan,
                    l_in: experts.Layer,
                    nat_in: *const NativeLayer,
                    sc_in: W4Scratch,
                    wts_p: u64,
                    out_p: u64,
                    shared_p: u64,
                    scratch_p: u64,
                    band_items_p: u64,
                    band_offs_p: u64,
                    ctr_p: u64,
                    tmx_a: TensorMap,
                    n_in: usize,
                    slots_in: usize,
                    items_in: usize,
                    skip_in: i32,
                    band_tile_in: i32,
                    kg_in: usize,
                    nb_in: usize,
                    tiles_in: usize,
                    tpu_arg: i32,
                    dgrid_in: u32,
                ) !void {
                    {
                        var ba: launch_.Args = .{};
                        ba.add(p_in.items);
                        ba.add(p_in.counts);
                        ba.add(p_in.members);
                        ba.add(@as(i32, @intCast(items_in)));
                        ba.add(@as(i32, @intCast(l_in.experts)));
                        ba.add(@as(i32, @intCast(n_in)));
                        ba.add(@as(i32, @intCast(slots_in)));
                        ba.add(skip_in);
                        ba.add(@as(i32, @intCast(plan_p.bands)));
                        ba.add(band_tile_in);
                        ba.add(@as(i32, @intCast(max_band_items)));
                        ba.add(band_items_p);
                        ba.add(band_offs_p);
                        try launch_.launch(v12_k.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, st, &ba);
                    }
                    if (plan_p.tile_bytes > 0) {
                        const n_u4: u64 = @intCast(plan_p.tile_bytes / 16);
                        var za: launch_.Args = .{};
                        za.add(scratch_p);
                        za.add(n_u4);
                        const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_u4 + 255) / 256))), th.sms * 8));
                        try launch_.launch(v13_k.f32_tile_zero_v161.?, .{
                            .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                            .block = .{ .x = 256, .y = 1, .z = 1 },
                        }, st, &za);
                    }
                    const total_epochs = plan_p.bands * plan_p.num_cgs;
                    const act_q_stride: i32 = @intCast(l_in.width / 2);
                    const disc_flag: i32 = if (do_disc) 1 else 0;
                    for (0..total_epochs) |ep| {
                        const b: usize = if (cg_outer) (ep % plan_p.bands) else (ep / plan_p.num_cgs);
                        const cg: usize = if (cg_outer) (ep / plan_p.bands) else (ep % plan_p.num_cgs);
                        const rr = bandRowRange(n_in, plan_p.bands, b);
                        const band_rows = rr.hi - rr.lo;
                        const col_lo = cg * plan_p.tpu * 128;
                        const cur_nt = @min(plan_p.tpu, tiles_in - cg * plan_p.tpu);
                        const tile_cols = cur_nt * 128;
                        if (band_rows == 0 or tile_cols == 0) continue;
                        const discard_act: i32 = if (do_disc and (cg + 1 == plan_p.num_cgs)) 1 else 0;
                        {
                            var da: launch_.Args = .{};
                            da.add(sc_in.act_sf);
                            da.add(@as(i32, @intCast(l_in.width / 16)));
                            da.add(nat_in.w_dn_sfa.ptr);
                            da.add(l_in.down_scale);
                            da.add(@as(i32, @intCast(kg_in)));
                            da.add(@as(i32, @intCast(nb_in)));
                            da.add(band_items_p);
                            da.add(band_offs_p);
                            da.add(p_in.members);
                            da.add(wts_p);
                            da.add(@as(i32, @intCast(slots_in)));
                            da.add(scratch_p);
                            da.add(@as(i32, @intCast(n_in)));
                            da.add(@as(i32, @intCast(l_in.dims)));
                            da.add(@as(i32, @intCast(plan_p.bands)));
                            da.add(tmx_a);
                            da.add(nat_in.tmx_w_dn);
                            da.add(ctr_p);
                            da.add(tpu_arg);
                            da.add(@as(i32, @intCast(cg)));
                            da.add(@as(i32, @intCast(b)));
                            da.add(sc_in.act_q);
                            da.add(act_q_stride);
                            da.add(discard_act);
                            try launch_.launch(dn_k, .{
                                .grid = .{ .x = dgrid_in, .y = 1, .z = 1 },
                                .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                                .shared = w4_dn13_smem,
                                .cluster = .{ .x = 2, .y = 1, .z = 1 },
                            }, st, &da);
                        }
                        {
                            const do_zero: i32 = if (ep + 1 < total_epochs) 1 else 0;
                            var fa: launch_.Args = .{};
                            fa.add(scratch_p);
                            fa.add(out_p);
                            fa.add(shared_p);
                            fa.add(wts_p);
                            fa.add(@as(i32, @intCast(slots_in)));
                            fa.add(@as(i32, @intCast(rr.lo)));
                            fa.add(@as(i32, @intCast(band_rows)));
                            fa.add(@as(i32, @intCast(col_lo)));
                            fa.add(@as(i32, @intCast(tile_cols)));
                            fa.add(@as(i32, @intCast(l_in.dims)));
                            fa.add(do_zero);
                            fa.add(disc_flag);
                            const fblocks: u32 = @intCast(@min(@max(@as(usize, 1), (band_rows + 7) / 8), th.sms * 8));
                            try launch_.launch(fold_k, .{
                                .grid = .{ .x = fblocks, .y = 1, .z = 1 },
                                .block = .{ .x = 256, .y = 1, .z = 1 },
                            }, st, &fa);
                        }
                    }
                }
            }.go;

            if (t.v17_l2_moe_graph) if (t.l2det_graphs) |gcache| {
                if ((graph_.captureStatus(s) catch .active) == .none) {
                    const gkey: L2DetGraphKey = .{
                        .stream = if (s.handle) |h| @intFromPtr(h) else 0,
                        .act_q = sc.act_q,
                        .w_dn_sfa = nat.w_dn_sfa.ptr,
                        .dn_scale = l.down_scale,
                        .items_ptr = p.items,
                        .counts_ptr = p.counts,
                        .members_ptr = p.members,
                        .wts = wts,
                        .out_sum = out_sum,
                        .n = @intCast(n),
                        .dims = @intCast(l.dims),
                        .width = @intCast(l.width),
                        .experts = @intCast(l.experts),
                        .items = @intCast(items),
                        .band_tile = band_tile,
                        .skip = skip,
                        .slots = @intCast(slots),
                        .bands = @intCast(pair_plan.bands),
                        .tpu = @intCast(pair_plan.tpu),
                        .cg_outer = t.v17_l2_moe_cg_outer,
                        .shared_bf16 = shared_bf16,
                        .is_v17 = true,
                        .v17_mode = @intFromEnum(mode),
                        .v17_discard = t.v17_l2_discard,
                    };
                    if (gcache.map.get(gkey)) |exec| {
                        try exec.launchOn(s);
                        return;
                    }
                    if (gcache.map.count() >= gcache.max_graphs) gcache.clear(s);
                    if (graph_.beginCapture(s, .thread_local)) |_| {
                        const emit_ok = if (emitL2PairBody(t, s, v12, v13, dn_fn, fold_fn, pair_plan, t.v17_l2_moe_cg_outer, t.v17_l2_discard, p, l, nat, sc, wts, out_sum, shared_bf16, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid)) true else |_| false;
                        if (graph_.endCapture(s)) |captured| {
                            var g = captured;
                            defer g.deinit();
                            if (emit_ok) {
                                if (g.instantiate()) |exec| {
                                    var owned = exec;
                                    errdefer owned.deinit();
                                    try gcache.map.put(gcache.gpa, gkey, owned);
                                    try owned.launchOn(s);
                                    return;
                                } else |_| {}
                            }
                        } else |_| {}
                    } else |_| {}
                }
            };

            try emitL2PairBody(t, s, v12, v13, dn_fn, fold_fn, pair_plan, t.v17_l2_moe_cg_outer, t.v17_l2_discard, p, l, nat, sc, wts, out_sum, shared_bf16, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid);
            return;
        }

        // 3a. V16.2 Strictly Deterministic Q23.40 int64 L2-Resident Tile + Graphed Epoch Loop (0 host launch gaps, 0 redundant memset!)
        if (use_v162_l2det) {
            const v13 = t.w4_v13.?;
            const det_plan = l2SumDetPlan(n, l.dims, t.v162_l2sum_bands, t.v162_l2sum_cg);
            const band_tile: i32 = t.dn_band_tile;
            const band_offs_ptr = bbuf.ptr;
            const band_items_ptr = bbuf.ptr + 256;
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tpu_i: i32 = @intCast(if (t.v162_l2sum_cg_outer) (100 + det_plan.tpu) else det_plan.tpu);
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dgrid: u32 = clusterGridX(items, t.sms);
            // Zero-VRAM alias inside the unused second half of s.moe_f32 [align256(n*dims*2) .. (n+1)*dims*4):
            // det_plan.cg_cols <= dims / 4 => row_bytes = cg_cols * 8 <= dims * 2 => det_plan.tile_bytes <= n * dims * 2 ALWAYS.
            const scratch_u64 = out_sum + align256(n * l.dims * 2);
            const pin_bytes = @min(det_plan.tile_bytes, v161_l2sum_max_tile_bytes);
            if (pin_bytes > 0) t.setL2Window(s, scratch_u64, pin_bytes);
            defer if (pin_bytes > 0) t.setL2Window(s, 0, 0);

            const emitL2DetBody = struct {
                fn go(
                    th: *const Thor,
                    st: Stream,
                    v12_k: W4V12,
                    v13_k: W4V13,
                    plan_det: L2SumPlan,
                    cg_outer: bool,
                    p_in: grouped.Plan,
                    l_in: experts.Layer,
                    nat_in: *const NativeLayer,
                    sc_in: W4Scratch,
                    wts_p: u64,
                    out_p: u64,
                    scratch_p: u64,
                    band_items_p: u64,
                    band_offs_p: u64,
                    ctr_p: u64,
                    tmx_a: TensorMap,
                    n_in: usize,
                    slots_in: usize,
                    items_in: usize,
                    skip_in: i32,
                    band_tile_in: i32,
                    kg_in: usize,
                    nb_in: usize,
                    tiles_in: usize,
                    tpu_arg: i32,
                    dgrid_in: u32,
                ) !void {
                    {
                        var ba: launch_.Args = .{};
                        ba.add(p_in.items);
                        ba.add(p_in.counts);
                        ba.add(p_in.members);
                        ba.add(@as(i32, @intCast(items_in)));
                        ba.add(@as(i32, @intCast(l_in.experts)));
                        ba.add(@as(i32, @intCast(n_in)));
                        ba.add(@as(i32, @intCast(slots_in)));
                        ba.add(skip_in);
                        ba.add(@as(i32, @intCast(plan_det.bands)));
                        ba.add(band_tile_in);
                        ba.add(@as(i32, @intCast(max_band_items)));
                        ba.add(band_items_p);
                        ba.add(band_offs_p);
                        try launch_.launch(v12_k.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, st, &ba);
                    }
                    if (plan_det.tile_bytes > 0) {
                        const n_u4: u64 = @intCast(plan_det.tile_bytes / 16);
                        var za: launch_.Args = .{};
                        za.add(scratch_p);
                        za.add(n_u4);
                        const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_u4 + 255) / 256))), th.sms * 8));
                        try launch_.launch(v13_k.f32_tile_zero_v161.?, .{
                            .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                            .block = .{ .x = 256, .y = 1, .z = 1 },
                        }, st, &za);
                    }
                    const total_epochs = plan_det.bands * plan_det.num_cgs;
                    for (0..total_epochs) |ep| {
                        const b: usize = if (cg_outer) (ep % plan_det.bands) else (ep / plan_det.num_cgs);
                        const cg: usize = if (cg_outer) (ep / plan_det.bands) else (ep % plan_det.num_cgs);
                        const rr = bandRowRange(n_in, plan_det.bands, b);
                        const band_rows = rr.hi - rr.lo;
                        const col_lo = cg * plan_det.tpu * 128;
                        const cur_nt = @min(plan_det.tpu, tiles_in - cg * plan_det.tpu);
                        const tile_cols = cur_nt * 128;
                        if (band_rows == 0 or tile_cols == 0) continue;

                        {
                            var da: launch_.Args = .{};
                            da.add(sc_in.act_sf);
                            da.add(@as(i32, @intCast(l_in.width / 16)));
                            da.add(nat_in.w_dn_sfa.ptr);
                            da.add(l_in.down_scale);
                            da.add(@as(i32, @intCast(kg_in)));
                            da.add(@as(i32, @intCast(nb_in)));
                            da.add(band_items_p);
                            da.add(band_offs_p);
                            da.add(p_in.members);
                            da.add(wts_p);
                            da.add(@as(i32, @intCast(slots_in)));
                            da.add(scratch_p);
                            da.add(@as(i32, @intCast(n_in)));
                            da.add(@as(i32, @intCast(l_in.dims)));
                            da.add(@as(i32, @intCast(plan_det.bands)));
                            da.add(tmx_a);
                            da.add(nat_in.tmx_w_dn);
                            da.add(ctr_p);
                            da.add(tpu_arg);
                            da.add(@as(i32, @intCast(cg)));
                            da.add(@as(i32, @intCast(b)));
                            try launch_.launch(v13_k.down_sum_l2det_v162.?, .{
                                .grid = .{ .x = dgrid_in, .y = 1, .z = 1 },
                                .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                                .shared = w4_dn13_smem,
                                .cluster = .{ .x = 2, .y = 1, .z = 1 },
                            }, st, &da);
                        }
                        {
                            const do_zero: i32 = if (ep + 1 < total_epochs) 1 else 0;
                            var fa: launch_.Args = .{};
                            fa.add(scratch_p);
                            fa.add(out_p);
                            fa.add(@as(i32, @intCast(rr.lo)));
                            fa.add(@as(i32, @intCast(band_rows)));
                            fa.add(@as(i32, @intCast(col_lo)));
                            fa.add(@as(i32, @intCast(tile_cols)));
                            fa.add(@as(i32, @intCast(l_in.dims)));
                            fa.add(do_zero);
                            const fblocks: u32 = @intCast(@min(@max(@as(usize, 1), (band_rows + 7) / 8), th.sms * 8));
                            try launch_.launch(v13_k.i64_tile_to_bf16_zero_v162.?, .{
                                .grid = .{ .x = fblocks, .y = 1, .z = 1 },
                                .block = .{ .x = 256, .y = 1, .z = 1 },
                            }, st, &fa);
                        }
                    }
                }
            }.go;

            if (t.v162_l2sum_graph) if (t.l2det_graphs) |gcache| {
                if ((graph_.captureStatus(s) catch .active) == .none) {
                    const gkey: L2DetGraphKey = .{
                        .stream = if (s.handle) |h| @intFromPtr(h) else 0,
                        .act_q = sc.act_q,
                        .w_dn_sfa = nat.w_dn_sfa.ptr,
                        .dn_scale = l.down_scale,
                        .items_ptr = p.items,
                        .counts_ptr = p.counts,
                        .members_ptr = p.members,
                        .wts = wts,
                        .out_sum = out_sum,
                        .n = @intCast(n),
                        .dims = @intCast(l.dims),
                        .width = @intCast(l.width),
                        .experts = @intCast(l.experts),
                        .items = @intCast(items),
                        .band_tile = band_tile,
                        .skip = skip,
                        .slots = @intCast(slots),
                        .bands = @intCast(det_plan.bands),
                        .tpu = @intCast(det_plan.tpu),
                        .cg_outer = t.v162_l2sum_cg_outer,
                    };
                    if (gcache.map.get(gkey)) |exec| {
                        try exec.launchOn(s);
                        return;
                    }
                    if (gcache.map.count() >= gcache.max_graphs) gcache.clear(s);
                    if (graph_.beginCapture(s, .thread_local)) |_| {
                        const emit_ok = if (emitL2DetBody(t, s, v12, v13, det_plan, t.v162_l2sum_cg_outer, p, l, nat, sc, wts, out_sum, scratch_u64, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid)) true else |_| false;
                        if (graph_.endCapture(s)) |captured| {
                            var g = captured;
                            defer g.deinit();
                            if (emit_ok) {
                                if (g.instantiate()) |exec| {
                                    var owned = exec;
                                    errdefer owned.deinit();
                                    try gcache.map.put(gcache.gpa, gkey, owned);
                                    try owned.launchOn(s);
                                    return;
                                } else |_| {}
                            }
                        } else |_| {}
                    } else |_| {}
                }
            };

            try emitL2DetBody(t, s, v12, v13, det_plan, t.v162_l2sum_cg_outer, p, l, nat, sc, wts, out_sum, scratch_u64, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid);
            return;
        }

        // 3. Token-band bounds builder (1 CTA, 512 threads, < 3 us): exact (expert, band) work items.
        // V16.1 auto-scales bands so the single FP32 scratch tile stays <= 16.0 MiB (< 32 MiB Thor L2).
        const l2_plan = l2SumPlan(n, l.dims, t.v161_l2sum_bands, t.v161_l2sum_cg);
        const num_bands: usize = if (use_v161_l2sum)
            l2_plan.bands
        else if (t.dn_bands > 0)
            @min(@as(usize, 16), @as(usize, @intCast(t.dn_bands)))
        else if (v151_b1_mode)
            1
        else
            @max(@as(usize, 1), @min(@as(usize, 16), (n + 8191) / 8192));
        const band_tile: i32 = if (v151_b1_mode and !t.dn_band_tile_set) 0 else t.dn_band_tile;
        const band_offs_ptr = bbuf.ptr;
        const band_items_ptr = bbuf.ptr + 256;
        {
            var ba: launch_.Args = .{};
            ba.add(p.items);
            ba.add(p.counts);
            ba.add(p.members);
            ba.add(@as(i32, @intCast(items)));
            ba.add(@as(i32, @intCast(l.experts)));
            ba.add(@as(i32, @intCast(n)));
            ba.add(@as(i32, @intCast(slots)));
            ba.add(skip);
            ba.add(@as(i32, @intCast(num_bands)));
            ba.add(band_tile);
            ba.add(@as(i32, @intCast(max_band_items)));
            ba.add(band_items_ptr);
            ba.add(band_offs_ptr);
            try launch_.launch(v12.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, s, &ba);
        }

        // 4a. V16.1 L2-Resident <= 16 MiB FP32 Scratch Tile + L2-Hot Flush-to-BF16 & Zero (strictly lossless FP32 accum!)
        if (use_v161_l2sum) {
            const v13 = t.w4_v13.?;
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tpu_i: i32 = @intCast(if (t.v161_l2sum_cg_outer) (100 + l2_plan.tpu) else l2_plan.tpu);
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dgrid: u32 = clusterGridX(items, t.sms);
            // Zero-VRAM alias inside the unused second half of s.moe_f32 [n*dims*2 .. n*dims*4):
            // l2_plan.cg_cols <= dims / 2 and l2_plan.max_band_rows <= n => l2_plan.tile_bytes <= n * dims * 2 ALWAYS.
            const scratch_f32 = out_sum + align256(n * l.dims * 2);
            const pin_bytes = @min(l2_plan.tile_bytes, v161_l2sum_max_tile_bytes);
            if (pin_bytes > 0) t.setL2Window(s, scratch_f32, pin_bytes);
            defer if (pin_bytes > 0) t.setL2Window(s, 0, 0);

            if (l2_plan.tile_bytes > 0) {
                const n_f4: u64 = @intCast(l2_plan.tile_bytes / 16);
                var za: launch_.Args = .{};
                za.add(scratch_f32);
                za.add(n_f4);
                const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_f4 + 255) / 256))), t.sms * 8));
                try launch_.launch(v13.f32_tile_zero_v161.?, .{
                    .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, s, &za);
            }

            const total_epochs = l2_plan.bands * l2_plan.num_cgs;
            for (0..total_epochs) |ep| {
                const b: usize = if (t.v161_l2sum_cg_outer) (ep % l2_plan.bands) else (ep / l2_plan.num_cgs);
                const cg: usize = if (t.v161_l2sum_cg_outer) (ep / l2_plan.bands) else (ep % l2_plan.num_cgs);
                const rr = bandRowRange(n, l2_plan.bands, b);
                const band_rows = rr.hi - rr.lo;
                const col_lo = cg * l2_plan.tpu * 128;
                const cur_nt = @min(l2_plan.tpu, tiles - cg * l2_plan.tpu);
                const tile_cols = cur_nt * 128;
                if (band_rows == 0 or tile_cols == 0) continue;

                {
                    var da: launch_.Args = .{};
                    da.add(sc.act_sf);
                    da.add(@as(i32, @intCast(l.width / 16)));
                    da.add(nat.w_dn_sfa.ptr);
                    da.add(l.down_scale);
                    da.add(@as(i32, @intCast(kg)));
                    da.add(@as(i32, @intCast(nb)));
                    da.add(band_items_ptr);
                    da.add(band_offs_ptr);
                    da.add(p.members);
                    da.add(wts);
                    da.add(@as(i32, @intCast(slots)));
                    da.add(scratch_f32);
                    da.add(@as(i32, @intCast(n)));
                    da.add(@as(i32, @intCast(l.dims)));
                    da.add(@as(i32, @intCast(l2_plan.bands)));
                    da.add(tmx_act);
                    da.add(nat.tmx_w_dn);
                    da.add(ctr.ptr);
                    da.add(tpu_i);
                    da.add(@as(i32, @intCast(cg)));
                    da.add(@as(i32, @intCast(b)));
                    try launch_.launch(v13.down_sum_l2tile_v161.?, .{
                        .grid = .{ .x = dgrid, .y = 1, .z = 1 },
                        .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                        .shared = w4_dn13_smem,
                        .cluster = .{ .x = 2, .y = 1, .z = 1 },
                    }, s, &da);
                }
                {
                    const do_zero: i32 = if (ep + 1 < total_epochs) 1 else 0;
                    var fa: launch_.Args = .{};
                    fa.add(scratch_f32);
                    fa.add(out_sum);
                    fa.add(@as(i32, @intCast(rr.lo)));
                    fa.add(@as(i32, @intCast(band_rows)));
                    fa.add(@as(i32, @intCast(col_lo)));
                    fa.add(@as(i32, @intCast(tile_cols)));
                    fa.add(@as(i32, @intCast(l.dims)));
                    fa.add(do_zero);
                    const fblocks: u32 = @intCast(@min(@max(@as(usize, 1), (band_rows + 7) / 8), t.sms * 8));
                    try launch_.launch(v13.f32_tile_to_bf16_zero_v161.?, .{
                        .grid = .{ .x = fblocks, .y = 1, .z = 1 },
                        .block = .{ .x = 256, .y = 1, .z = 1 },
                    }, s, &fa);
                }
            }
            return;
        }

        // 4. Token-banded L2-co-resident DN_SUM (V15.1 B=1 BF16x2/FP32 2-CTA cluster multicast when active, else V12 fallback)
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tpu_arg: i32 = if (t.w4_sum_tpu > 0) t.w4_sum_tpu else if (use_v151_bf16) 4 else 2;
            const raw_tpu: usize = @intCast(if (tpu_arg >= 100) tpu_arg - 100 else tpu_arg);
            const tpu_eff: usize = @max(@as(usize, 1), @min(tiles, raw_tpu));
            const num_cgs: usize = (tiles + tpu_eff - 1) / tpu_eff;
            const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
            const dn_fn = if (use_v151_bf16) t.w4_v13.?.down_sum_bf16_v151.? else if (use_v15_sum) t.w4_v13.?.down_sum_v15.? else v12.down_sum_v12;
            const dgrid: u32 = if (use_v15_sum) clusterGridX(items, t.sms) else @intCast(t.sms);

            const launchWave = struct {
                fn go(
                    f: Function,
                    st: Stream,
                    grid_x: u32,
                    cluster2: bool,
                    act_sf_p: u64,
                    sf_st: i32,
                    w_sfa_p: u64,
                    dn_scale_p: u64,
                    kg_i: i32,
                    nb_i: i32,
                    b_items_p: u64,
                    b_offs_p: u64,
                    members_p: u64,
                    wts_p: u64,
                    slots_i: i32,
                    out_p: u64,
                    m_i: i32,
                    n_i: i32,
                    nbands_i: i32,
                    tmx_a: TensorMap,
                    tmx_w: TensorMap,
                    ctr_p: u64,
                    tpu_i: i32,
                    cg_only: i32,
                    band_only: i32,
                ) !void {
                    var da: launch_.Args = .{};
                    da.add(act_sf_p);
                    da.add(sf_st);
                    da.add(w_sfa_p);
                    da.add(dn_scale_p);
                    da.add(kg_i);
                    da.add(nb_i);
                    da.add(b_items_p);
                    da.add(b_offs_p);
                    da.add(members_p);
                    da.add(wts_p);
                    da.add(slots_i);
                    da.add(out_p);
                    da.add(m_i);
                    da.add(n_i);
                    da.add(nbands_i);
                    da.add(tmx_a);
                    da.add(tmx_w);
                    da.add(ctr_p);
                    da.add(tpu_i);
                    da.add(cg_only);
                    da.add(band_only);
                    try launch_.launch(f, .{
                        .grid = .{ .x = grid_x, .y = 1, .z = 1 },
                        .block = .{ .x = if (cluster2) w4_dn13_threads else w4_dn12_threads, .y = 1, .z = 1 },
                        .shared = if (cluster2) w4_dn13_smem else w4_dn12_smem,
                        .cluster = if (cluster2) .{ .x = 2, .y = 1, .z = 1 } else null,
                    }, st, &da);
                }
            }.go;

            if (t.dn_v12_mode == 0) {
                try launchWave(dn_fn, s, dgrid, use_v15_sum, sc.act_sf, @intCast(l.width / 16), nat.w_dn_sfa.ptr, l.down_scale, @intCast(kg), @intCast(nb), band_items_ptr, band_offs_ptr, p.members, wts, @intCast(slots), out_sum, @intCast(n), @intCast(l.dims), @intCast(num_bands), tmx_act, nat.tmx_w_dn, ctr.ptr, tpu_arg, -1, -1);
            } else if (t.dn_v12_mode == 1) {
                for (0..num_cgs) |cg| {
                    try launchWave(dn_fn, s, dgrid, use_v15_sum, sc.act_sf, @intCast(l.width / 16), nat.w_dn_sfa.ptr, l.down_scale, @intCast(kg), @intCast(nb), band_items_ptr, band_offs_ptr, p.members, wts, @intCast(slots), out_sum, @intCast(n), @intCast(l.dims), @intCast(num_bands), tmx_act, nat.tmx_w_dn, ctr.ptr, tpu_arg, @intCast(cg), -1);
                }
            } else {
                for (0..num_cgs) |cg| {
                    for (0..num_bands) |b| {
                        try launchWave(dn_fn, s, dgrid, use_v15_sum, sc.act_sf, @intCast(l.width / 16), nat.w_dn_sfa.ptr, l.down_scale, @intCast(kg), @intCast(nb), band_items_ptr, band_offs_ptr, p.members, wts, @intCast(slots), out_sum, @intCast(n), @intCast(l.dims), @intCast(num_bands), tmx_act, nat.tmx_w_dn, ctr.ptr, tpu_arg, @intCast(cg), @intCast(b));
                    }
                }
            }
        }
    }

    /// V18 Track 1 clean Combiner/Worker-B handoff entry: runs deterministic W-resident-SMEM 128-bit vector S2 and
    /// optionally invokes `on_tile_ready(ctx, desc)` after every `(band, cg)` tile. Returning `true` signals the
    /// consumer directly consumed the L2-hot scratch tile (e.g. Worker B fused `scratch -> hc_wb_moe_sum` with zero
    /// `Y_sum` DRAM bounce); returning `false` (or passing `null`) runs `launchV18DetFoldEpoch` cleanly.
    pub fn runW4A4V18DetStage2WithConsumer(
        t: *const Thor,
        s: Stream,
        l: experts.Layer,
        nat: *const NativeLayer,
        p: grouped.Plan,
        sc: W4Scratch,
        wts: u64,
        out_sum: u64,
        shared_bf16: u64,
        n: usize,
        slots: usize,
        items: usize,
        skip: i32,
        ctx: anytype,
        comptime on_tile_ready: ?fn (@TypeOf(ctx), V18BandReadyDesc) anyerror!bool,
    ) !void {
        return t.runW4A4V18DetStage2WithConsumerBands(s, l, nat, p, sc, wts, out_sum, shared_bf16, n, slots, items, skip, 0, ctx, on_tile_ready);
    }

    pub fn runW4A4V18DetStage2WithConsumerBands(
        t: *const Thor,
        s: Stream,
        l: experts.Layer,
        nat: *const NativeLayer,
        p: grouped.Plan,
        sc: W4Scratch,
        wts: u64,
        out_sum: u64,
        shared_bf16: u64,
        n: usize,
        slots: usize,
        items: usize,
        skip: i32,
        bands_override: usize,
        ctx: anytype,
        comptime on_tile_ready: ?fn (@TypeOf(ctx), V18BandReadyDesc) anyerror!bool,
    ) !void {
        return t.runW4A4V18DetStage2WithConsumerBandsGraphed(s, l, nat, p, sc, wts, out_sum, shared_bf16, n, slots, items, skip, bands_override, 0, 0, ctx, on_tile_ready);
    }

    pub fn runW4A4V18DetStage2WithConsumerBandsGraphed(
        t: *const Thor,
        s: Stream,
        l: experts.Layer,
        nat: *const NativeLayer,
        p: grouped.Plan,
        sc: W4Scratch,
        wts: u64,
        out_sum: u64,
        shared_bf16: u64,
        n: usize,
        slots: usize,
        items: usize,
        skip: i32,
        bands_override: usize,
        ext_hash0: u64,
        ext_hash1: u64,
        ctx: anytype,
        comptime on_tile_ready: ?fn (@TypeOf(ctx), V18BandReadyDesc) anyerror!bool,
    ) !void {
        const v12 = t.w4_v12 orelse return error.OptionNotBuilt;
        const v13 = t.w4_v13 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const bbuf = t.band_buf orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const mode = t.v18_s2_mode;
        const dn_fn: Function = switch (mode) {
            .v4f32 => v13.down_v18_det_v4f32 orelse return error.OptionNotBuilt,
            .v4f16 => v13.down_v18_det_v4f16 orelse return error.OptionNotBuilt,
        };
        const req_b = if (bands_override > 0) bands_override else t.v18_s2_bands;
        const plan18 = s2DetV18Plan(n, l.dims, mode, t.v18_s2_tile_mb, req_b, t.v18_s2_cg);
        const band_tile: i32 = t.dn_band_tile;
        const band_offs_ptr = bbuf.ptr;
        const band_items_ptr = bbuf.ptr + 256;
        const nb = l.dims / 32;
        const kg = l.width / 32;
        const tiles = nb / 4;
        const tpu_i: i32 = @intCast(if (t.v18_s2_cg_outer) (100 + plan18.tpu) else plan18.tpu);
        const tmx_act = try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs);
        const dgrid: u32 = clusterGridX(items, t.sms);
        const scratch_ptr = out_sum + align256(n * l.dims * 2);
        const eff_shift: u5 = if (t.v18_s2_q_shift > 0) t.v18_s2_q_shift else mode.defaultShift();
        const q_scale: f32 = @floatFromInt(@as(u32, 1) << eff_shift);
        const CtxT = @TypeOf(ctx);
        const emitBody = struct {
            fn go(
                th: *const Thor,
                st: Stream,
                v12_k: W4V12,
                v13_k: W4V13,
                dn_k: Function,
                plan_p: L2SumPlan,
                mode_in: V18DetMode,
                q_shift_in: u5,
                q_scale_in: f32,
                cg_outer: bool,
                do_disc: bool,
                l2hot_mode: u8,
                p_in: grouped.Plan,
                l_in: experts.Layer,
                nat_in: *const NativeLayer,
                sc_in: W4Scratch,
                wts_p: u64,
                out_p: u64,
                shared_p: u64,
                scratch_p: u64,
                band_items_p: u64,
                band_offs_p: u64,
                ctr_p: u64,
                tmx_a: TensorMap,
                n_in: usize,
                slots_in: usize,
                items_in: usize,
                skip_in: i32,
                band_tile_in: i32,
                kg_in: usize,
                nb_in: usize,
                tiles_in: usize,
                tpu_arg: i32,
                dgrid_in: u32,
                cb_ctx: CtxT,
            ) !void {
                {
                    var ba: launch_.Args = .{};
                    ba.add(p_in.items);
                    ba.add(p_in.counts);
                    ba.add(p_in.members);
                    ba.add(@as(i32, @intCast(items_in)));
                    ba.add(@as(i32, @intCast(l_in.experts)));
                    ba.add(@as(i32, @intCast(n_in)));
                    ba.add(@as(i32, @intCast(slots_in)));
                    ba.add(skip_in);
                    ba.add(@as(i32, @intCast(plan_p.bands)));
                    ba.add(band_tile_in);
                    ba.add(@as(i32, @intCast(max_band_items)));
                    ba.add(band_items_p);
                    ba.add(band_offs_p);
                    try launch_.launch(v12_k.band_bounds, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 } }, st, &ba);
                }
                if (plan_p.tile_bytes > 0) {
                    const n_u4: u64 = @intCast((plan_p.tile_bytes + 15) / 16);
                    var za: launch_.Args = .{};
                    za.add(scratch_p);
                    za.add(n_u4);
                    const zblocks: u32 = @intCast(@min(@max(@as(usize, 1), @as(usize, @intCast((n_u4 + 255) / 256))), th.sms * 8));
                    try launch_.launch(v13_k.f32_tile_zero_v161.?, .{
                        .grid = .{ .x = zblocks, .y = 1, .z = 1 },
                        .block = .{ .x = 256, .y = 1, .z = 1 },
                    }, st, &za);
                }
                const total_epochs = plan_p.bands * plan_p.num_cgs;
                const act_q_stride: i32 = @intCast(l_in.width / 2);
                for (0..total_epochs) |ep| {
                    const b: usize = if (cg_outer) (ep % plan_p.bands) else (ep / plan_p.num_cgs);
                    const cg: usize = if (cg_outer) (ep / plan_p.bands) else (ep % plan_p.num_cgs);
                    const rr = bandRowRange(n_in, plan_p.bands, b);
                    const band_rows = rr.hi - rr.lo;
                    const col_lo = cg * plan_p.tpu * 128;
                    const cur_nt = @min(plan_p.tpu, tiles_in - cg * plan_p.tpu);
                    const tile_cols = cur_nt * 128;
                    if (band_rows == 0 or tile_cols == 0) continue;
                    const discard_act: i32 = if (do_disc and (cg + 1 == plan_p.num_cgs)) 1 else 0;
                    {
                        var da: launch_.Args = .{};
                        da.add(sc_in.act_sf);
                        da.add(@as(i32, @intCast(l_in.width / 16)));
                        da.add(nat_in.w_dn_sfa.ptr);
                        da.add(l_in.down_scale);
                        da.add(@as(i32, @intCast(kg_in)));
                        da.add(@as(i32, @intCast(nb_in)));
                        da.add(band_items_p);
                        da.add(band_offs_p);
                        da.add(p_in.members);
                        da.add(wts_p);
                        da.add(@as(i32, @intCast(slots_in)));
                        da.add(scratch_p);
                        da.add(@as(i32, @intCast(n_in)));
                        da.add(@as(i32, @intCast(l_in.dims)));
                        da.add(@as(i32, @intCast(plan_p.bands)));
                        da.add(tmx_a);
                        da.add(nat_in.tmx_w_dn);
                        da.add(ctr_p);
                        da.add(tpu_arg);
                        da.add(@as(i32, @intCast(cg)));
                        da.add(@as(i32, @intCast(b)));
                        da.add(sc_in.act_q);
                        da.add(act_q_stride);
                        da.add(discard_act);
                        da.add(q_scale_in);
                        try launch_.launch(dn_k, .{
                            .grid = .{ .x = dgrid_in, .y = 1, .z = 1 },
                            .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                            .shared = w4_dn18_smem,
                            .cluster = .{ .x = 2, .y = 1, .z = 1 },
                        }, st, &da);
                    }
                    const desc: V18BandReadyDesc = .{
                        .stream = st,
                        .scratch_ptr = scratch_p,
                        .out_sum_bf16 = out_p,
                        .shared_bf16 = shared_p,
                        .row_lo = rr.lo,
                        .band_rows = band_rows,
                        .col_lo = col_lo,
                        .tile_cols = tile_cols,
                        .n = n_in,
                        .dims = l_in.dims,
                        .mode = mode_in,
                        .q_shift = q_shift_in,
                        .band_complete = (cg + 1 == plan_p.num_cgs),
                        .is_final_epoch = (ep + 1 == total_epochs),
                        .band_idx = b,
                        .bands = plan_p.bands,
                    };
                    var consumed = false;
                    if (comptime on_tile_ready) |cb| {
                        consumed = try cb(cb_ctx, desc);
                    }
                    if (!consumed) {
                        const do_zero = ep + 1 < total_epochs;
                        const l2hot_out = (l2hot_mode >= 2) or (l2hot_mode == 1 and b + 1 == plan_p.bands);
                        try th.launchV18DetFoldEpoch(desc, wts_p, slots_in, do_zero, do_disc, l2hot_out);
                    }
                }
            }
        }.go;

        const allow_det_graph = (comptime on_tile_ready == null) or (ext_hash0 != 0 or ext_hash1 != 0);
        if (allow_det_graph) {
            if (t.v18_s2_graph) if (t.l2det_graphs) |gcache| {
                if ((graph_.captureStatus(s) catch .active) == .none) {
                    const gkey: L2DetGraphKey = .{
                        .stream = if (s.handle) |h| @intFromPtr(h) else 0,
                        .act_q = sc.act_q,
                        .w_dn_sfa = nat.w_dn_sfa.ptr,
                        .dn_scale = l.down_scale,
                        .items_ptr = p.items,
                        .counts_ptr = p.counts,
                        .members_ptr = p.members,
                        .wts = wts,
                        .out_sum = out_sum,
                        .n = @intCast(n),
                        .dims = @intCast(l.dims),
                        .width = @intCast(l.width),
                        .experts = @intCast(l.experts),
                        .items = @intCast(items),
                        .band_tile = band_tile,
                        .skip = skip,
                        .slots = @intCast(slots),
                        .bands = @intCast(plan18.bands),
                        .tpu = @intCast(plan18.tpu),
                        .cg_outer = t.v18_s2_cg_outer,
                        .shared_bf16 = shared_bf16,
                        .is_v17 = false,
                        .v17_mode = 0,
                        .v17_discard = t.v18_s2_discard,
                        .is_v18 = true,
                        .v18_mode = @intFromEnum(mode),
                        .v18_q_shift = eff_shift,
                        .v18_l2hot_mode = t.v18_s2_l2hot_mode,
                        .ext_hash0 = ext_hash0,
                        .ext_hash1 = ext_hash1,
                    };
                    if (gcache.map.get(gkey)) |exec| {
                        try exec.launchOn(s);
                        return;
                    }
                    if (gcache.map.count() >= gcache.max_graphs) gcache.clear(s);
                    if (graph_.beginCapture(s, .thread_local)) |_| {
                        const emit_ok = if (emitBody(t, s, v12, v13, dn_fn, plan18, mode, eff_shift, q_scale, t.v18_s2_cg_outer, t.v18_s2_discard, t.v18_s2_l2hot_mode, p, l, nat, sc, wts, out_sum, shared_bf16, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid, ctx)) true else |_| false;
                        if (graph_.endCapture(s)) |captured| {
                            var g = captured;
                            defer g.deinit();
                            if (emit_ok) {
                                if (g.instantiate()) |exec| {
                                    var owned = exec;
                                    errdefer owned.deinit();
                                    try gcache.map.put(gcache.gpa, gkey, owned);
                                    try owned.launchOn(s);
                                    return;
                                } else |_| {}
                            }
                        } else |_| {}
                    } else |_| {}
                }
            };
        }
        try emitBody(t, s, v12, v13, dn_fn, plan18, mode, eff_shift, q_scale, t.v18_s2_cg_outer, t.v18_s2_discard, t.v18_s2_l2hot_mode, p, l, nat, sc, wts, out_sum, shared_bf16, scratch_ptr, band_items_ptr, band_offs_ptr, ctr.ptr, tmx_act, n, slots, items, skip, band_tile, kg, nb, tiles, tpu_i, dgrid, ctx);
    }

    pub fn runW4A4Y16V13(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        const nat = try t.getOrPackNative(s, l);
        try t.runW4A4Y16V13Packed(s, x_bf16, l, nat, p, moe_act_scratch, out_y, n, slots, items, skip, prequantized);
    }

    pub fn runW4A4Y16V13Packed(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, nat: *const NativeLayer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, prequantized: bool) !void {
        const v13 = t.w4_v13 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const sc = w4ScratchLayout(moe_act_scratch, n, pairs, l.dims, l.width);

        if (!prequantized) {
            const w4 = t.w4a4 orelse return error.OptionNotBuilt;
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(sc.x_q);
            qa.add(sc.x_sf);
            qa.add(sc.x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }

        // 2. 2-CTA Cluster TMA Multicast UP: opt-in V16-P3c-MoE UP-v16 (0-conflict + balanced 16 MiB X_q pin) or V15.1 UP-v13.
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const tu = (tiles_up + 7) / 8;
            const units = items * tu;
            if (units > 0) {
                const use_up17 = t.v17_up_v2_on and v13.up_v17 != null;
                const use_up16 = !use_up17 and t.v16_up_bankfix_on and v13.up_v16 != null;
                const up_fn = if (use_up17) v13.up_v17.? else if (use_up16) v13.up_v16.? else v13.up_v13;
                const up_smem: u32 = if (use_up17 or use_up16) w4_up16_smem else w4_up13_smem;
                const l2_cap: usize = if (use_up17) (t.v17_up_xq_keep_mb << 20) else if (use_up16) t.v16_up_l2_pin_bytes else v13_l2_pin_bytes;
                // Scoped persisting L2 pin strictly for X_q[0..l2_cap] (cleared via defer before any cuBLASLt!),
                // paired with up_v17 evict_first on X_q[l2_cap..] so unpinned X_q never thrashes W_up/XSF.
                const l2_bytes = @min(n * (l.dims / 2), l2_cap);
                if (l2_bytes > 0) t.setL2Window(s, sc.x_q, l2_bytes);
                defer if (l2_bytes > 0) t.setL2Window(s, 0, 0);
                var ua: launch_.Args = .{};
                ua.add(sc.x_sf);
                ua.add(sc.x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(nat.w_up_sfa.ptr);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(sc.act_q);
                ua.add(sc.act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, sc.x_q, l.dims / 2));
                ua.add(nat.tmx_w_up);
                ua.add(ctr.ptr);
                if (use_up17) {
                    const row_bytes = l.dims / 2;
                    const xq_keep_rows: i32 = if (row_bytes == 0) 0 else @intCast(@min(n, (t.v17_up_xq_keep_mb << 20) / row_bytes));
                    ua.add(xq_keep_rows);
                }
                const ugrid = clusterGridX(units, t.sms);
                try launch_.launch(up_fn, .{
                    .grid = .{ .x = ugrid, .y = 1, .z = 1 },
                    .block = .{ .x = w4_up13_threads, .y = 1, .z = 1 },
                    .shared = up_smem,
                    .cluster = .{ .x = 2, .y = 1, .z = 1 },
                }, s, &ua);
            }
        }

        // 3. 2-CTA Cluster TMA Multicast DN_Y16_v13 (bit-exact BF16)
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const units = items * ((tiles + 7) / 8);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(sc.act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(nat.w_dn_sfa.ptr);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(out_y);
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4Box128(enc, sc.act_q, l.width / 2, pairs));
                da.add(nat.tmx_w_dn);
                da.add(ctr.ptr);
                const dgrid = clusterGridX(units, t.sms);
                try launch_.launch(v13.down_y16_v13, .{
                    .grid = .{ .x = dgrid, .y = 1, .z = 1 },
                    .block = .{ .x = w4_dn13_threads, .y = 1, .z = 1 },
                    .shared = w4_dn13_smem,
                    .cluster = .{ .x = 2, .y = 1, .z = 1 },
                }, s, &da);
            }
        }
    }

    pub fn runExp(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, y16: bool) !void {
        const exp = t.exp orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const gate = epi == .up;
        const nb = (if (gate) l.width else l.dims) / 32;
        const kg = (if (gate) l.dims else l.width) / 32;
        const tiles = if (gate) nb / 2 else nb / 4;
        const per: usize = if (gate) 4 else 8;
        const units = items * ((tiles + per - 1) / per);
        if (units == 0) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        a.add(p.items);
        a.add(p.counts);
        a.add(p.members);
        a.add(out);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(@as(f32, 0.0));
        a.add(skip);
        a.add(@as(i32, @intCast(items)));
        a.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
        const grid: u32 = @intCast(@min(units, t.sms));
        const cfg: launch_.Config = .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = exp_threads, .y = 1, .z = 1 }, .shared = if (gate) exp_up_smem else exp_dn_smem };
        const f = if (gate) exp.up else if (y16) exp.down16 else exp.down;
        try launch_.launch(f, cfg, s, &a);
    }

    pub fn runW4A4(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, out_y: u64, n: usize, slots: usize, items: usize, skip: i32, y16: bool) !void {
        const w4 = t.w4a4 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const use_dyn = w4.up_dyn != null and w4.down_dyn != null and w4.down16_dyn != null and t.dyn_ctr != null;
        const pairs = n * slots;
        const act_q = moe_act_scratch;
        const act_sf = act_q + align256(pairs * (l.width / 2));
        const x_q = act_sf + align256(pairs * (l.width / 16));
        const x_sf = x_q + align256(n * (l.dims / 2));
        const x_invgs = x_sf + align256(n * (l.dims / 16));

        // 1. Per-row dynamic NVFP4 quantization of X [n, dims] -> (x_q, x_sf, x_invgs)
        {
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(x_q);
            qa.add(x_sf);
            qa.add(x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }
        // 2. Native tcgen05 W4A4 UP (W-resident TPU=1, 0-conflict unpack, fused SwiGLU + coalesced NVFP4 out)
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const units = items * tiles_up;
            if (units > 0) {
                var ua: launch_.Args = .{};
                ua.add(x_sf);
                ua.add(x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(l.up);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(act_q);
                ua.add(act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, x_q, l.dims / 2));
                if (use_dyn) ua.add(t.dyn_ctr.?.ptr);
                const ugrid: u32 = @intCast(@min(units, t.sms));
                const uf = if (use_dyn) w4.up_dyn.? else w4.up;
                try launch_.launch(uf, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up_threads, .y = 1, .z = 1 }, .shared = w4_up_smem }, s, &ua);
            }
        }
        // 3. Native tcgen05 W4A4 DOWN (TPU=8, double-buffered contiguous B_fp4, Y16 streaming stores)
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const units = items * ((tiles + 7) / 8);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(l.down);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(out_y);
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4(enc, act_q, l.width / 2));
                if (use_dyn) da.add(t.dyn_ctr.?.ptr);
                const dgrid: u32 = @intCast(@min(units, t.sms));
                const df = if (use_dyn) (if (y16) w4.down16_dyn.? else w4.down_dyn.?) else (if (y16) w4.down16 else w4.down);
                const dsmem = if (use_dyn) w4_dn_dyn_smem else w4_dn_smem;
                try launch_.launch(df, .{ .grid = .{ .x = dgrid, .y = 1, .z = 1 }, .block = .{ .x = w4_dn_threads, .y = 1, .z = 1 }, .shared = dsmem }, s, &da);
            }
        }
    }

    /// Native sm_110a W4A4 routed MoE with 100%-coalesced fused weighted red.global.add.f32 into zeroed `out_sum` [n, dims] FP32.
    pub fn runW4A4Sum(t: *const Thor, s: Stream, x_bf16: u64, l: experts.Layer, p: grouped.Plan, moe_act_scratch: u64, wts: u64, out_sum: u64, n: usize, slots: usize, items: usize, skip: i32) !void {
        const w4 = t.w4a4 orelse return error.OptionNotBuilt;
        const enc = t.rows_map orelse return error.OptionNotBuilt;
        const uf = w4.up_dyn orelse return error.OptionNotBuilt;
        const df = w4.down_sum_dyn orelse return error.OptionNotBuilt;
        const ctr = t.dyn_ctr orelse return error.OptionNotBuilt;
        const pairs = n * slots;
        const act_q = moe_act_scratch;
        const act_sf = act_q + align256(pairs * (l.width / 2));
        const x_q = act_sf + align256(pairs * (l.width / 16));
        const x_sf = x_q + align256(n * (l.dims / 2));
        const x_invgs = x_sf + align256(n * (l.dims / 16));

        // 1. Per-row dynamic NVFP4 quantization of X [n, dims] -> (x_q, x_sf, x_invgs)
        {
            var qa: launch_.Args = .{};
            qa.add(x_bf16);
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(@as(i32, @intCast(n)));
            qa.add(@as(i32, @intCast(l.dims)));
            qa.add(x_q);
            qa.add(x_sf);
            qa.add(x_invgs);
            const qgrid: u32 = @intCast((n + 3) / 4);
            try launch_.launch(w4.quant, .{ .grid = .{ .x = qgrid, .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &qa);
        }
        // 2. Native tcgen05 W4A4 UP (W-resident TPU=1, 0-conflict unpack, coalesced NVFP4 out)
        {
            const nb = l.width / 32;
            const kg = l.dims / 32;
            const tiles_up = nb / 2;
            const units = items * tiles_up;
            if (units > 0) {
                var ua: launch_.Args = .{};
                ua.add(x_sf);
                ua.add(x_invgs);
                ua.add(@as(i32, @intCast(l.dims / 16)));
                ua.add(@as(i32, @intCast(slots)));
                ua.add(l.up);
                ua.add(l.up_scale);
                ua.add(@as(i32, @intCast(kg)));
                ua.add(@as(i32, @intCast(nb)));
                ua.add(p.items);
                ua.add(p.counts);
                ua.add(p.members);
                ua.add(act_q);
                ua.add(act_sf);
                ua.add(@as(i32, @intCast(l.width)));
                ua.add(@as(f32, 0.0));
                ua.add(skip);
                ua.add(@as(i32, @intCast(items)));
                ua.add(try rowsMapFp4(enc, x_q, l.dims / 2));
                ua.add(ctr.ptr);
                const ugrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(uf, .{ .grid = .{ .x = ugrid, .y = 1, .z = 1 }, .block = .{ .x = w4_up_threads, .y = 1, .z = 1 }, .shared = w4_up_smem }, s, &ua);
            }
        }
        // 3. Native tcgen05 W4A4 DOWN with 100%-coalesced fused weighted red.global.add.f32 into out_sum [n, dims]
        {
            const nb = l.dims / 32;
            const kg = l.width / 32;
            const tiles = nb / 4;
            const tile_bytes = @max(n, 1) * 512;
            const auto_tpu: usize = if (n > 4096) 1 else if (tile_bytes * 8 <= (28 << 20)) 8 else if (tile_bytes * 4 <= (32 << 20)) 4 else if (tile_bytes * 2 <= (32 << 20)) 2 else 1;
            const tpu_eff: usize = @min(tiles, if (t.w4_sum_tpu > 0) @as(usize, @intCast(t.w4_sum_tpu)) else auto_tpu);
            const tpu_arg: i32 = if (t.w4_sum_tpu > 0) t.w4_sum_tpu else if (n > 4096) 1 else 0;
            const units = items * ((tiles + tpu_eff - 1) / tpu_eff);
            if (units > 0) {
                var da: launch_.Args = .{};
                da.add(act_sf);
                da.add(@as(i32, @intCast(l.width / 16)));
                da.add(l.down);
                da.add(l.down_scale);
                da.add(@as(i32, @intCast(kg)));
                da.add(@as(i32, @intCast(nb)));
                da.add(p.items);
                da.add(p.counts);
                da.add(p.members);
                da.add(wts);
                da.add(@as(i32, @intCast(slots)));
                da.add(out_sum);
                da.add(@as(i32, @intCast(n)));
                da.add(@as(i32, @intCast(l.dims)));
                da.add(skip);
                da.add(@as(i32, @intCast(items)));
                da.add(try rowsMapFp4Box128(enc, act_q, l.width / 2, pairs));
                da.add(ctr.ptr);
                da.add(tpu_arg);
                const dgrid: u32 = @intCast(@min(units, t.sms));
                try launch_.launch(df, .{ .grid = .{ .x = dgrid, .y = 1, .z = 1 }, .block = .{ .x = w4_dn_threads, .y = 1, .z = 1 }, .shared = w4_dn_dyn_smem }, s, &da);
            }
        }
    }

    fn call(t: *const Thor, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, tile: usize, y16: bool) !void {
        if (!takes(l, epi)) return error.OptionNotBuilt;
        const gate = epi == .up;
        const nb = (if (gate) l.width else l.dims) / 32;
        const kg = (if (gate) l.dims else l.width) / 32;
        const tiles = if (gate) nb / 2 else nb / 4;
        // Unified native pre-packed decode path: when the layer is already pre-packed in NativeCache (including after
        // freeing the duplicate 17.3 GiB legacy BLK=576 up/down buffers!), run 100% bit-exact native W4A16 directly!
        if (t.nat_decode) |nd| if (t.native_cache) |cache| if (cache.findLayer(l)) |nat| {
            const units_nat = items * tiles;
            if (units_nat == 0) return;
            var na: launch_.Args = .{};
            na.add(in.x);
            na.add(@as(i32, @intCast(in.stride)));
            na.add(@as(i32, @intCast(if (gate) in.slots else 0)));
            na.add(if (gate) nat.w_up_sfa.ptr else nat.w_dn_sfa.ptr);
            na.add(if (gate) l.up_scale else l.down_scale);
            na.add(@as(i32, @intCast(kg)));
            na.add(@as(i32, @intCast(nb)));
            na.add(p.items);
            na.add(p.counts);
            na.add(p.members);
            na.add(out);
            na.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
            na.add(@as(f32, 0.0));
            na.add(skip);
            na.add(@as(i32, @intCast(items)));
            na.add(if (gate) nat.tmx_w_up else nat.tmx_w_dn);
            const grid_nat: u32 = @intCast(@min(units_nat, t.sms));
            const ctr_ptr = if (t.dyn_ctr) |c| c.ptr else @as(u64, 0);
            switch (tile) {
                16 => {
                    na.add(ctr_ptr);
                    const f = if (gate) nd.up16 else if (y16) nd.down16_16 else nd.down16;
                    return launch_.launch(f, .{ .grid = .{ .x = grid_nat, .y = 1, .z = 1 }, .block = .{ .x = nat16_threads, .y = 1, .z = 1 }, .shared = nat16_smem }, s, &na);
                },
                32 => {
                    const enc = t.rows_map orelse return error.OptionNotBuilt;
                    na.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
                    na.add(ctr_ptr);
                    const f = if (gate) nd.up32 else if (y16) nd.down32_16 else nd.down32;
                    return launch_.launch(f, .{ .grid = .{ .x = grid_nat, .y = 1, .z = 1 }, .block = .{ .x = nat32_threads, .y = 1, .z = 1 }, .shared = if (gate) nat32_up_smem else nat32_dn_smem }, s, &na);
                },
                64 => {
                    const enc = t.rows_map orelse return error.OptionNotBuilt;
                    na.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
                    na.add(ctr_ptr);
                    const f = if (gate) nd.up64 else if (y16) nd.down64_16 else nd.down64;
                    return launch_.launch(f, .{ .grid = .{ .x = grid_nat, .y = 1, .z = 1 }, .block = .{ .x = nat64_threads, .y = 1, .z = 1 }, .shared = nat64_smem }, s, &na);
                },
                else => return error.UnsupportedTile,
            }
        };
        if ((if (gate) l.up else l.down) == 0) return error.OptionNotBuilt;
        const one = t.oneTile(tile, items);
        const use_b36_32 = tile == 32;
        const use_b36_64 = tile == 64 and one and t.takesB36_64(l);
        if (use_b36_32 and (t.b36_32 == null or t.dyn_ctr == null or t.rows_map == null or l.width > 512)) return error.OptionNotBuilt;
        const wide: usize = switch (tile) {
            16 => 0,
            32, 64 => 2,
            else => return error.UnsupportedTile,
        };
        const per = if (tile == 64 and !one) t.tiles64 else 1;
        const units = items * ((tiles + per - 1) / per);
        if (units == 0) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        a.add(p.items);
        a.add(p.counts);
        a.add(p.members);
        a.add(out);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(@as(f32, 0.0));
        a.add(skip);
        a.add(@as(i32, @intCast(items)));
        if (use_b36_32 or use_b36_64) {
            const b36 = (if (use_b36_32) t.b36_32 else t.b36_64).?;
            a.add(try rowsMap(t.rows_map.?, in.x, in.stride, @as(usize, kg) * 32));
            a.add(t.dyn_ctr.?.ptr);
            const grid: u32 = @intCast(@min(units, t.sms));
            const shared = if (use_b36_32) (if (gate) b36_up32_smem else b36_dn32_smem) else b36_64_smem;
            const block_t: u32 = if (use_b36_32) b36_32_threads else b36_64_threads;
            const f = if (gate) b36.up else if (y16) b36.down16 else b36.down;
            return launch_.launch(f, .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = block_t, .y = 1, .z = 1 }, .shared = shared }, s, &a);
        }
        if (tile == 64) if (t.rows_map) |enc| a.add(try rowsMap(enc, in.x, in.stride, @as(usize, kg) * 32));
        const grid: u32 = @intCast(@min(units, t.sms));
        const shared = if (tile == 16) t.smem16 else if (one) smem(64) else t.smem64;
        const cfg: launch_.Config = .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = threads, .y = 1, .z = 1 }, .shared = shared };
        const f = if (y16) t.y16.?[@intFromBool(!one)] else if (one) t.one.?[@intFromBool(!gate)] else t.fns[wide + @intFromBool(!gate)];
        try launch_.launch(f, cfg, s, &a);
    }
};

test "D parts: 1 or 2, the default when unset" {
    try std.testing.expectEqual(@as(usize, 1), try Thor.partsFrom(null));
    try std.testing.expectEqual(@as(usize, 1), try Thor.partsFrom("1"));
    try std.testing.expectEqual(@as(usize, 2), try Thor.partsFrom("2"));
    try std.testing.expectError(error.BadThorParts, Thor.partsFrom("4"));
}

test "variants: mek unless set, every name known" {
    try std.testing.expectEqual(Thor.Variant.mek, try Thor.variantFrom(null));
    try std.testing.expectEqual(Thor.Variant.mea, try Thor.variantFrom("mea"));
    try std.testing.expectEqual(Thor.Variant.me, try Thor.variantFrom("me"));
    try std.testing.expectEqual(Thor.Variant.base, try Thor.variantFrom("base"));
    try std.testing.expectEqual(Thor.Variant.gm, try Thor.variantFrom("gm"));
    try std.testing.expectError(error.BadThorVariant, Thor.variantFrom("fast"));
    try std.testing.expectEqual(@as(u32, 212992), Thor.variantSmem16(.gm));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_x", Thor.variantSymbols(.m)[2]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea", Thor.variantSymbols(.mea)[3]);
    try std.testing.expectEqualStrings("tf_thor_up16_p1_me", Thor.variantSymbols(.mea)[0]);
    try std.testing.expect(Thor.variantTma(.mea) and !Thor.variantTma(.me));
    try std.testing.expectEqual(Thor.Variant.meb, try Thor.variantFrom("meb"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_eb", Thor.variantSymbols(.meb)[2]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb", Thor.variantSymbols(.meb)[3]);
    try std.testing.expectEqualStrings("tf_thor_down16_p1_me", Thor.variantSymbols(.meb)[1]);
    try std.testing.expect(Thor.variantTma(.meb) and Thor.variantTwo(.meb) and !Thor.variantTwo(.mea));
    try std.testing.expectEqual(Thor.Variant.mek, try Thor.variantFrom("mek"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ek", Thor.variantSymbols(.mek)[2]);
    try std.testing.expectEqualStrings("tf_thor_down16_p1_me", Thor.variantSymbols(.mek)[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb", Thor.variantSymbols(.mek)[3]);
    try std.testing.expect(Thor.variantTma(.mek) and Thor.variantTwo(.mek));
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb16", Thor.y16Symbols(.mek, .lanes).?[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea16", Thor.y16Symbols(.meb, .lanes).?[0]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_eb16p", Thor.y16Symbols(.mek, .pairs).?[1]);
    try std.testing.expectEqualStrings("tf_thor_down64_p1_ea16p", Thor.y16Symbols(.meb, .pairs).?[0]);
    try std.testing.expect(Thor.y16Symbols(.me, .pairs) == null and Thor.y16Symbols(.base, .lanes) == null);
    try std.testing.expectEqual(Thor.Y16Store.pairs, try Thor.y16StoreFrom(null));
    try std.testing.expectEqual(Thor.Y16Store.lanes, try Thor.y16StoreFrom("lanes"));
    try std.testing.expectError(error.BadThorY16Store, Thor.y16StoreFrom("wide"));
    try std.testing.expectEqual(@as(u32, 6 * (2 * 9216 + 16384)), Thor.smemTwo());
    try std.testing.expect(Thor.smemTwo() <= 232448 - 1024);
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Thor.TensorMap));
    try std.testing.expectEqual(@as(usize, 128), @alignOf(Thor.TensorMap));
    try std.testing.expectEqual(Thor.EkStore.pairs, try Thor.ekStoreFrom(null));
    try std.testing.expectEqual(Thor.EkStore.cols, try Thor.ekStoreFrom("cols"));
    try std.testing.expectError(error.BadThorEkStore, Thor.ekStoreFrom("lanes"));
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ekp", Thor.ekSymbol(.mek, .pairs).?);
    try std.testing.expectEqualStrings("tf_thor_up64_p1_ek", Thor.ekSymbol(.mek, .cols).?);
    try std.testing.expect(Thor.ekSymbol(.meb, .pairs) == null);
}

test "meb's prompt calls: two tiles a unit from 2,048 rows, mea's one-tile entries below" {
    try std.testing.expectEqual(@as(usize, 2048), try Thor.twoRowsFrom(null));
    try std.testing.expectEqual(@as(usize, 0), try Thor.twoRowsFrom("0"));
    try std.testing.expectEqual(@as(usize, 4096), try Thor.twoRowsFrom("4096"));
    try std.testing.expectError(error.BadThorTwoRows, Thor.twoRowsFrom("many"));
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1, .tiles64 = 2, .two_items = Thor.twoItems(2048, 11, 513) };
    t.one = @as([2]Function, undefined);
    for ([_]usize{ 2048, 2049, 4096, 7680, 8192 }) |n| try std.testing.expect(!t.oneTile(64, grouped.maxItems(n * 11, 513, 64)));
    for ([_]usize{ 64, 128, 512, 1536, 2047 }) |n| try std.testing.expect(t.oneTile(64, grouped.maxItems(n * 11, 513, 64)));
    try std.testing.expect(!t.oneTile(16, grouped.maxItems(6 * 11, 513, 16)));
    t.two_items = Thor.twoItems(0, 11, 513);
    try std.testing.expect(!t.oneTile(64, grouped.maxItems(64 * 11, 513, 64)));
    t.two_items = Thor.twoItems(2048, 11, 513);
    t.one = null;
    try std.testing.expect(!t.oneTile(64, grouped.maxItems(512 * 11, 513, 64)));
}

test "the switch reads off only from its off words" {
    try std.testing.expect(Thor.enabled(null));
    try std.testing.expect(Thor.enabled("1"));
    try std.testing.expect(!Thor.enabled("0"));
    try std.testing.expect(!Thor.enabled("OFF"));
    try std.testing.expect(!Thor.enabled("no"));
}

test "qualified layers: NVFP4 SwiGLU without a clamp on whole tiles" {
    const base: experts.Layer = .{ .format = .nvfp4, .up = 1, .down = 2, .width = 640, .dims = 2560, .experts = 512 };
    try std.testing.expect(Thor.takes(base, .up));
    try std.testing.expect(Thor.takes(base, .down_f32));
    try std.testing.expect(!Thor.takes(base, .down_bf16));
    var clamp = base;
    clamp.limit = 7;
    try std.testing.expect(!Thor.takes(clamp, .up));
    var relu = base;
    relu.relu2 = true;
    try std.testing.expect(!Thor.takes(relu, .up));
    var odd = base;
    odd.width = 160;
    try std.testing.expect(!Thor.takes(odd, .up));
    try std.testing.expectEqual(@as(u32, 10 * (9216 + 4096)), Thor.smem(16));
    try std.testing.expectEqual(@as(u32, 7 * (9216 + 16384)), Thor.smem(64));
}

test "b36 high-batch kernels: shared limits and row/width gating" {
    try std.testing.expect(Thor.b36_up32_smem <= 232448 - 1024);
    try std.testing.expect(Thor.b36_dn32_smem <= 232448 - 1024);
    try std.testing.expect(Thor.b36_64_smem <= 232448 - 1024);
    try std.testing.expect(Thor.w4_up_smem == 227328 and Thor.w4_up_smem <= 232448 - 4096);
    try std.testing.expect(Thor.w4_dn_dyn_smem <= 232448 - 4096);
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1 };
    const layer: experts.Layer = .{ .format = .nvfp4, .up = 1, .down = 2, .width = 512, .dims = 2048, .experts = 256 };
    try std.testing.expect(!t.takesB36_32(layer, 64));
    try std.testing.expect(!t.hasW4A4Sum());
    try std.testing.expectEqual(@as(usize, 768), t.w4_tile);
    t.b36_32 = @as(Thor.B36, undefined);
    t.b36_64 = @as(Thor.B36, undefined);
    t.dyn_ctr = @as(memory.DeviceBuffer, undefined);
    t.rows_map = undefined;
    t.w4a4 = .{
        .quant = undefined,
        .up = undefined,
        .down = undefined,
        .down16 = undefined,
        .up_dyn = @as(Function, undefined),
        .down_sum_dyn = @as(Function, undefined),
    };
    try std.testing.expect(t.hasW4A4Sum());
    try std.testing.expect(!t.takesB36_32(layer, 16));
    try std.testing.expect(!t.takesB36_32(layer, 31));
    for ([_]usize{ 32, 64, 128, 256 }) |n| try std.testing.expect(t.takesB36_32(layer, n));
    try std.testing.expect(!t.takesB36_32(layer, 257));
    try std.testing.expect(t.takesB36_64(layer));
    var wide = layer;
    wide.width = 640;
    try std.testing.expect(!t.takesB36_32(wide, 64));
    try std.testing.expect(!t.takesB36_64(wide));
}

test "v12 native pre-packed MoE: exact 4.50 bpw parity with BLK=576 and SMEM bounds" {
    try std.testing.expectEqual(@as(u32, 640), Thor.w4_up12_threads);
    try std.testing.expectEqual(@as(u32, 608), Thor.w4_dn12_threads);
    try std.testing.expectEqual(@as(u32, 217088), Thor.w4_up12_smem);
    try std.testing.expectEqual(@as(u32, 184320), Thor.w4_dn12_smem);
    try std.testing.expect(Thor.w4_up12_smem + 6144 <= 232448);
    try std.testing.expect(Thor.w4_dn12_smem + 6144 <= 232448);
    const layer: experts.Layer = .{ .format = .nvfp4, .up = 1, .down = 2, .width = 512, .dims = 2048, .experts = 256 };
    const sz = Thor.nativeLayerBytes(layer);
    try std.testing.expectEqual(experts.Nvfp4Experts.bytes(256, 512, 2048, 2), sz.up_fp4 + sz.up_sfa);
    try std.testing.expectEqual(experts.Nvfp4Experts.bytes(256, 2048, 512, 1), sz.dn_fp4 + sz.dn_sfa);
    try std.testing.expectEqual(@as(usize, 432 * 1024 * 1024), sz.total);
    const sc = Thor.w4ScratchLayout(0x10000, 16384, 16384 * 9, 2048, 512);
    try std.testing.expectEqual(@as(u64, 0x10000), sc.act_q);
    try std.testing.expect(sc.x_invgs + 16384 * 4 <= 0x10000 + Thor.w4ScratchBytes(16384, 16384 * 9, 2048, 512));
    try std.testing.expect(Thor.moeV12WantedFor(null, null, true));
    try std.testing.expect(!Thor.moeV12WantedFor(null, null, false));
    try std.testing.expect(!Thor.moeV12WantedFor("0", "1", true));
    try std.testing.expect(Thor.moeV12WantedFor("1", "0", false));
    try std.testing.expect(!Thor.moeV12WantedFor(null, "0", true));
    comptime {
        _ = &Thor.hasW4A4Y16V12;
        _ = &Thor.prepackNative;
        _ = &Thor.prepackNativeConsume;
        _ = &Thor.runW4A4Y16V12;
        _ = &Thor.hasW4A4V13;
        _ = &Thor.hasNativeDecode;
        _ = &Thor.runW4A4Y16V13;
    }
}

test "v13-f4 2-CTA cluster MoE, native decode SMEM & scale-keyed zero-dup cache" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(Thor.StreamAttrValue));
    try std.testing.expectEqual(@as(u32, 640), Thor.w4_up13_threads);
    try std.testing.expectEqual(@as(u32, 608), Thor.w4_dn13_threads);
    try std.testing.expect(Thor.w4_up13_smem + 6144 <= 232448);
    try std.testing.expect(Thor.w4_dn13_smem + 6144 <= 232448);
    try std.testing.expect(Thor.nat16_smem + 4096 <= 232448);
    try std.testing.expect(Thor.nat32_up_smem + 4096 <= 232448);
    try std.testing.expect(Thor.nat32_dn_smem + 4096 <= 232448);
    try std.testing.expect(Thor.nat64_smem + 4096 <= 232448);
    // Cluster grid sizing must always be an even multiple of 2 (10 TPC pairs on 20-SM Thor).
    try std.testing.expectEqual(@as(u32, 2), Thor.clusterGridX(1, 20));
    try std.testing.expectEqual(@as(u32, 10), Thor.clusterGridX(5, 20));
    try std.testing.expectEqual(@as(u32, 20), Thor.clusterGridX(256, 20));
    try std.testing.expect(!Thor.moeV13WantedFor(null, null));
    try std.testing.expect(!Thor.moeV13WantedFor("0", "1"));
    try std.testing.expect(Thor.moeV13WantedFor("1", null));
    try std.testing.expect(Thor.moeV13WantedFor(null, "1"));
    try std.testing.expect(!Thor.moeV15DnSumWantedFor(null, null));
    try std.testing.expect(Thor.moeV15DnSumWantedFor("1", null));
    try std.testing.expect(Thor.moeV15DnSumWantedFor(null, "1"));
    try std.testing.expect(!Thor.moeV15DnSumWantedFor("0", "1"));
    // NativeCache.findLayer must still resolve a layer AFTER legacy BLK=576 up/down buffers are freed to 0!
    var cache: Thor.NativeCache = .{ .d = undefined, .len = 1 };
    cache.entries[0] = .{
        .src_up = 0x1000,
        .src_down = 0x2000,
        .src_up_scale = 0x3000,
        .src_down_scale = 0x4000,
        .w_up_fp4 = undefined,
        .w_up_sfa = undefined,
        .w_dn_fp4 = undefined,
        .w_dn_sfa = undefined,
        .tmx_w_up = undefined,
        .tmx_w_dn = undefined,
        .experts = 256,
        .dims = 2048,
        .width = 512,
    };
    const legacy_layer: experts.Layer = .{ .format = .nvfp4, .up = 0x1000, .down = 0x2000, .up_scale = 0x3000, .down_scale = 0x4000, .width = 512, .dims = 2048, .experts = 256 };
    const freed_layer: experts.Layer = .{ .format = .nvfp4, .up = 0, .down = 0, .up_scale = 0x3000, .down_scale = 0x4000, .width = 512, .dims = 2048, .experts = 256 };
    try std.testing.expect(cache.findLayer(legacy_layer) != null);
    try std.testing.expect(cache.findLayer(freed_layer) != null);
    // V15.1 opt-in single-band FP32 & native BF16x2 REDG DN_SUM flags default OFF and accept 1/true.
    try std.testing.expect(!Thor.moeV151OptInFor(null));
    try std.testing.expect(!Thor.moeV151OptInFor(""));
    try std.testing.expect(!Thor.moeV151OptInFor("0"));
    try std.testing.expect(!Thor.moeV151OptInFor("false"));
    try std.testing.expect(Thor.moeV151OptInFor("1"));
    try std.testing.expect(Thor.moeV151OptInFor("true"));
    try std.testing.expect(Thor.moeV151OptInFor("TRUE"));
}

test "v16-p3c UP bankfix SMEM & opt-in gates" {
    try std.testing.expectEqual(@as(u32, 217216), Thor.w4_up16_smem);
    try std.testing.expect(Thor.w4_up16_smem % 16 == 0 and Thor.w4_up16_smem + 6144 <= 232448);
    // Opt-in flags strictly default OFF when unset; primary overrides alias.
    try std.testing.expect(!Thor.moeV16OptInFor(null, null));
    try std.testing.expect(!Thor.moeV16OptInFor("0", "1"));
    try std.testing.expect(Thor.moeV16OptInFor("1", null));
    try std.testing.expect(Thor.moeV16OptInFor(null, "1"));
    try std.testing.expect(Thor.moeV16OptInFor("true", "0"));
    try std.testing.expect(!Thor.moeV16OptInFor("false", "1"));
    // Balanced X_q persisting window defaults to 16 MiB, clamped to [0, 24] MiB.
    try std.testing.expectEqual(@as(usize, 16 << 20), Thor.v16UpL2PinBytesFrom(null));
    try std.testing.expectEqual(@as(usize, 0), Thor.v16UpL2PinBytesFrom("0"));
    try std.testing.expectEqual(@as(usize, 12 << 20), Thor.v16UpL2PinBytesFrom("12"));
    try std.testing.expectEqual(@as(usize, 24 << 20), Thor.v16UpL2PinBytesFrom("32"));
    comptime {
        _ = &Thor.hasW4A4UpV16;
    }
}

test "v16.1 L2-resident 16 MiB FP32 MoE down scratch: opt-in gating, B auto-scaling & exact row ranges" {
    // 1. Opt-in flag strictly defaults OFF when unset / 0 / false; accepts 1 / true.
    try std.testing.expect(!Thor.moeV161DnL2SumWantedFor(null));
    try std.testing.expect(!Thor.moeV161DnL2SumWantedFor(""));
    try std.testing.expect(!Thor.moeV161DnL2SumWantedFor("0"));
    try std.testing.expect(!Thor.moeV161DnL2SumWantedFor("false"));
    try std.testing.expect(!Thor.moeV161DnL2SumWantedFor("off"));
    try std.testing.expect(Thor.moeV161DnL2SumWantedFor("1"));
    try std.testing.expect(Thor.moeV161DnL2SumWantedFor("true"));
    try std.testing.expect(Thor.moeV161DnL2SumWantedFor("TRUE"));

    // 2. Tunable defaults and clamping.
    try std.testing.expectEqual(@as(usize, 2), Thor.v161L2SumBandsFrom(null));
    try std.testing.expectEqual(@as(usize, 1), Thor.v161L2SumBandsFrom("0"));
    try std.testing.expectEqual(@as(usize, 4), Thor.v161L2SumBandsFrom("4"));
    try std.testing.expectEqual(@as(usize, 16), Thor.v161L2SumBandsFrom("32"));
    try std.testing.expectEqual(@as(usize, 2), Thor.v161L2SumBandsFrom("bad"));

    try std.testing.expectEqual(@as(usize, 8), Thor.v161L2SumCgFrom(null));
    try std.testing.expectEqual(@as(usize, 2), Thor.v161L2SumCgFrom("1"));
    try std.testing.expectEqual(@as(usize, 4), Thor.v161L2SumCgFrom("4"));
    try std.testing.expectEqual(@as(usize, 16), Thor.v161L2SumCgFrom("32"));

    try std.testing.expect(!Thor.v161L2SumCgOuterFrom(null));
    try std.testing.expect(!Thor.v161L2SumCgOuterFrom("band"));
    try std.testing.expect(Thor.v161L2SumCgOuterFrom("cg"));
    try std.testing.expect(Thor.v161L2SumCgOuterFrom("CG"));
    try std.testing.expect(Thor.v161L2SumCgOuterFrom("1"));

    // 3. Auto-scaling B so band_rows * 256 * 4 <= 16 MiB and aliasing inside 2nd half of s.moe_f32 holds.
    const max_tile: usize = @as(usize, 16) << 20;
    const p32k = Thor.l2SumPlan(32768, 2048, 2, 8);
    try std.testing.expectEqual(@as(usize, 2), p32k.bands);
    try std.testing.expectEqual(@as(usize, 8), p32k.num_cgs);
    try std.testing.expectEqual(@as(usize, 2), p32k.tpu);
    try std.testing.expectEqual(@as(usize, 256), p32k.cg_cols);
    try std.testing.expectEqual(@as(usize, 16384), p32k.max_band_rows);
    try std.testing.expectEqual(max_tile, p32k.tile_bytes);
    try std.testing.expect(p32k.fits_l2);
    try std.testing.expect(p32k.tile_bytes <= 32768 * 2048 * 2);

    const p30985 = Thor.l2SumPlan(30985, 2048, 2, 8);
    try std.testing.expectEqual(@as(usize, 2), p30985.bands);
    try std.testing.expectEqual(@as(usize, 15493), p30985.max_band_rows);
    try std.testing.expect(p30985.tile_bytes <= max_tile and p30985.fits_l2);
    try std.testing.expect(p30985.tile_bytes <= 30985 * 2048 * 2);

    const p16k = Thor.l2SumPlan(16384, 2048, 2, 8);
    try std.testing.expectEqual(@as(usize, 2), p16k.bands);
    try std.testing.expectEqual(@as(usize, 8192), p16k.max_band_rows);
    try std.testing.expectEqual(@as(usize, 8) << 20, p16k.tile_bytes);
    try std.testing.expect(p16k.fits_l2);

    const p64k = Thor.l2SumPlan(65536, 2048, 2, 8);
    try std.testing.expectEqual(@as(usize, 4), p64k.bands);
    try std.testing.expectEqual(@as(usize, 16384), p64k.max_band_rows);
    try std.testing.expectEqual(max_tile, p64k.tile_bytes);
    try std.testing.expect(p64k.fits_l2);
    try std.testing.expect(p64k.tile_bytes <= 65536 * 2048 * 2);

    // Even if user requests B=1 at 32K or CG=4 (512 cols) at 32K, auto-scaling enforces <= 16 MiB!
    const p32k_req1 = Thor.l2SumPlan(32768, 2048, 1, 8);
    try std.testing.expectEqual(@as(usize, 2), p32k_req1.bands);
    try std.testing.expect(p32k_req1.tile_bytes <= max_tile);

    const p32k_cg4 = Thor.l2SumPlan(32768, 2048, 2, 4);
    try std.testing.expectEqual(@as(usize, 4), p32k_cg4.bands);
    try std.testing.expectEqual(@as(usize, 4), p32k_cg4.num_cgs);
    try std.testing.expectEqual(@as(usize, 512), p32k_cg4.cg_cols);
    try std.testing.expectEqual(max_tile, p32k_cg4.tile_bytes);
    try std.testing.expect(p32k_cg4.fits_l2);

    // 4. Exact disjoint covering row_lo/row_hi partitions matching moe_band_bounds_impl across all key N.
    for ([_]usize{ 32768, 30985, 16384, 65536, 32769 }) |n_val| {
        const pl = Thor.l2SumPlan(n_val, 2048, 2, 8);
        try std.testing.expect(pl.tile_bytes <= max_tile);
        var prev_hi: usize = 0;
        var sum_rows: usize = 0;
        for (0..pl.bands) |b| {
            const rr = Thor.bandRowRange(n_val, pl.bands, b);
            try std.testing.expectEqual(prev_hi, rr.lo);
            try std.testing.expect(rr.hi >= rr.lo);
            const br = rr.hi - rr.lo;
            try std.testing.expect(br <= pl.max_band_rows);
            try std.testing.expect(br * pl.cg_cols * 4 <= max_tile);
            sum_rows += br;
            prev_hi = rr.hi;
        }
        try std.testing.expectEqual(n_val, prev_hi);
        try std.testing.expectEqual(n_val, sum_rows);
    }

    // Specific spot-check on odd N=30985 (B=2 -> [0, 15492) and [15492, 30985)).
    const r0_odd = Thor.bandRowRange(30985, 2, 0);
    const r1_odd = Thor.bandRowRange(30985, 2, 1);
    try std.testing.expectEqual(@as(usize, 0), r0_odd.lo);
    try std.testing.expectEqual(@as(usize, 15492), r0_odd.hi);
    try std.testing.expectEqual(@as(usize, 15492), r1_odd.lo);
    try std.testing.expectEqual(@as(usize, 30985), r1_odd.hi);

    // 5. OFF fallback: Thor instance without loaded v16.1 kernels or flag OFF reports false cleanly.
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1 };
    try std.testing.expect(!t.v161_dn_l2sum_on);
    try std.testing.expect(!t.hasW4A4SumL2V161());
    comptime {
        _ = &Thor.hasW4A4SumL2V161;
    }
}

test "v16.2 deterministic Q23.40 int64 L2-sum: opt-in gating, auto-scaling, aliasing bounds, graph key & OFF invariance" {
    // 1. Opt-in flag defaults strictly OFF; only explicit 1/true enables it.
    try std.testing.expect(!Thor.moeV162DnL2SumDetWantedFor(null));
    try std.testing.expect(!Thor.moeV162DnL2SumDetWantedFor(""));
    try std.testing.expect(!Thor.moeV162DnL2SumDetWantedFor("0"));
    try std.testing.expect(!Thor.moeV162DnL2SumDetWantedFor("false"));
    try std.testing.expect(Thor.moeV162DnL2SumDetWantedFor("1"));
    try std.testing.expect(Thor.moeV162DnL2SumDetWantedFor("true"));
    try std.testing.expect(Thor.moeV162DnL2SumDetWantedFor("TRUE"));

    // 2. Tunable parsers & clamping.
    try std.testing.expectEqual(@as(usize, 1), Thor.v162L2SumBandsFrom(null));
    try std.testing.expectEqual(@as(usize, 1), Thor.v162L2SumBandsFrom("0"));
    try std.testing.expectEqual(@as(usize, 4), Thor.v162L2SumBandsFrom("4"));
    try std.testing.expectEqual(@as(usize, 16), Thor.v162L2SumBandsFrom("32"));
    try std.testing.expectEqual(@as(usize, 8), Thor.v162L2SumCgFrom(null));
    try std.testing.expectEqual(@as(usize, 4), Thor.v162L2SumCgFrom("2"));
    try std.testing.expectEqual(@as(usize, 16), Thor.v162L2SumCgFrom("32"));
    try std.testing.expect(!Thor.v162L2SumCgOuterFrom(null));
    try std.testing.expect(Thor.v162L2SumCgOuterFrom("cg"));
    try std.testing.expect(Thor.v162L2SumGraphWantedFor(null));
    try std.testing.expect(Thor.v162L2SumGraphWantedFor("1"));
    try std.testing.expect(!Thor.v162L2SumGraphWantedFor("0"));

    // 3. Auto-scaling B for 8 B/elem int64 tile <= 16 MiB & zero-overflow alias inside 2nd half of s.moe_f32!
    const max_tile: usize = @as(usize, 16) << 20;
    const p8k = Thor.l2SumDetPlan(8192, 2048, 1, 8);
    try std.testing.expectEqual(@as(usize, 1), p8k.bands);
    try std.testing.expectEqual(@as(usize, 8), p8k.num_cgs);
    try std.testing.expectEqual(@as(usize, 2), p8k.tpu);
    try std.testing.expectEqual(@as(usize, 256), p8k.cg_cols);
    try std.testing.expectEqual(max_tile, p8k.tile_bytes);
    try std.testing.expect(p8k.fits_l2);

    const p16k = Thor.l2SumDetPlan(16384, 2048, 1, 8);
    try std.testing.expectEqual(@as(usize, 2), p16k.bands);
    try std.testing.expectEqual(max_tile, p16k.tile_bytes);
    try std.testing.expect(p16k.fits_l2);

    const p32k = Thor.l2SumDetPlan(32768, 2048, 1, 8);
    try std.testing.expectEqual(@as(usize, 4), p32k.bands);
    try std.testing.expectEqual(@as(usize, 8), p32k.num_cgs);
    try std.testing.expectEqual(@as(usize, 8192), p32k.max_band_rows);
    try std.testing.expectEqual(max_tile, p32k.tile_bytes);
    try std.testing.expect(p32k.fits_l2);

    // Exhaustive covering + zero-overflow check across even & odd N (including w7 / 32K / 64K / 2048).
    for ([_]usize{ 2048, 2049, 4097, 8192, 16384, 30985, 31498, 32591, 32768, 65536 }) |n_val| {
        const pl = Thor.l2SumDetPlan(n_val, 2048, 1, 8);
        try std.testing.expect(pl.tile_bytes <= max_tile and pl.fits_l2);
        // Zero-VRAM alias safety inside s.moe_f32 [(cap+1)*dims*4]:
        const scratch_off = (n_val * 2048 * 2 + 255) & ~@as(usize, 255);
        try std.testing.expect(scratch_off + pl.tile_bytes <= (n_val + 1) * 2048 * 4);
        var prev_hi: usize = 0;
        for (0..pl.bands) |b| {
            const rr = Thor.bandRowRange(n_val, pl.bands, b);
            try std.testing.expectEqual(prev_hi, rr.lo);
            try std.testing.expect(rr.hi >= rr.lo);
            try std.testing.expect((rr.hi - rr.lo) <= pl.max_band_rows);
            prev_hi = rr.hi;
        }
        try std.testing.expectEqual(n_val, prev_hi);
    }

    // 4. GraphKey distinguishes layers, N, and loop order cleanly.
    const k0: Thor.L2DetGraphKey = .{
        .stream = 1, .act_q = 2, .w_dn_sfa = 100, .dn_scale = 200, .items_ptr = 3, .counts_ptr = 4,
        .members_ptr = 5, .wts = 6, .out_sum = 7, .n = 32768, .dims = 2048, .width = 512, .experts = 256,
        .items = 512, .band_tile = 1024, .skip = 256, .slots = 9, .bands = 4, .tpu = 2, .cg_outer = false,
    };
    var k1 = k0;
    k1.w_dn_sfa = 101;
    var k2 = k0;
    k2.cg_outer = true;
    try std.testing.expect(!std.meta.eql(k0, k1));
    try std.testing.expect(!std.meta.eql(k0, k2));

    // 5. Strict OFF invariance.
    var t: Thor = .{ .mod = undefined, .fns = undefined, .sms = 20, .parts = 1 };
    try std.testing.expect(!t.v162_dn_l2sum_det_on);
    try std.testing.expect(!t.hasW4A4SumL2DetV162());
    try std.testing.expect(t.l2det_graphs == null);
    comptime {
        _ = &Thor.hasW4A4SumL2DetV162;
    }
}

test "V17 MoE UP V2 and L2-Pair 128-bit REDG opt-in gating, OFF invariance, and L2 tile budgets" {
    const t = std.testing;
    try t.expect(!Thor.moeV17UpV2WantedFor(null));
    try t.expect(!Thor.moeV17UpV2WantedFor("0"));
    try t.expect(Thor.moeV17UpV2WantedFor("1"));
    try t.expect(!Thor.moeV17L2PairWantedFor(null));
    try t.expect(!Thor.moeV17L2PairWantedFor("0"));
    try t.expect(Thor.moeV17L2PairWantedFor("1"));
    try t.expectEqual(@as(usize, 16), Thor.v17UpXqKeepMbFrom(null));
    try t.expectEqual(@as(usize, 0), Thor.v17UpXqKeepMbFrom("0"));
    try t.expectEqual(@as(usize, 24), Thor.v17UpXqKeepMbFrom("32"));
    try t.expectEqual(Thor.V17L2Mode.f16, Thor.v17L2MoeModeFrom(null));
    try t.expectEqual(Thor.V17L2Mode.pair4_f16, Thor.v17L2MoeModeFrom("pair4_f16"));
    try t.expectEqual(Thor.V17L2Mode.pair4_bf16, Thor.v17L2MoeModeFrom("pair4_bf16"));
    try t.expectEqual(Thor.V17L2Mode.f32, Thor.v17L2MoeModeFrom("f32"));

    // 32K f16 auto-plan: B=2, C=4 (8 epochs total!), 16384 x 512 x 2B = 16 MiB L2 tile!
    const p32_f16 = Thor.l2PairV17Plan(32768, 2048, .f16, 0, 0);
    try t.expectEqual(@as(usize, 2), p32_f16.bands);
    try t.expectEqual(@as(usize, 4), p32_f16.num_cgs);
    try t.expectEqual(@as(usize, 16 << 20), p32_f16.tile_bytes);
    try t.expect(p32_f16.fits_l2);
    // 32K pair4_bf16 auto-plan: B=4, C=8 -> 8192 x 256 x 8B = 16 MiB L2 tile!
    const p32_p4 = Thor.l2PairV17Plan(32768, 2048, .pair4_bf16, 0, 0);
    try t.expectEqual(@as(usize, 4), p32_p4.bands);
    try t.expectEqual(@as(usize, 8), p32_p4.num_cgs);
    try t.expectEqual(@as(usize, 16 << 20), p32_p4.tile_bytes);
    try t.expect(p32_p4.fits_l2);
    // 2K memcheck safety bound: tile_bytes <= n*dims*2 (8 MiB) for all modes!
    const p2_p4 = Thor.l2PairV17Plan(2048, 2048, .pair4_bf16, 0, 0);
    try t.expect(p2_p4.tile_bytes <= 2048 * 2048 * 2);
}


test "V18 deterministic W-res 128-bit S2: default-OFF invariance, SMEM & OOB bounds" {
    const t = std.testing;
    try t.expect(!Thor.moeV18S2DetWantedFor(null));
    try t.expect(!Thor.moeV18S2DetWantedFor("0"));
    try t.expect(Thor.moeV18S2DetWantedFor("1"));
    try t.expectEqual(Thor.V18DetMode.v4f32, Thor.v18S2ModeFrom(null));
    try t.expectEqual(Thor.V18DetMode.v4f16, Thor.v18S2ModeFrom("v4f16"));
    try t.expectEqual(@as(u5, 0), Thor.v18S2QShiftFrom(null));
    try t.expectEqual(@as(u5, 13), Thor.v18S2QShiftFrom("13"));
    try t.expectEqual(@as(u32, 221184), Thor.w4_dn18_smem);

    // 32K v4f32 default (24 MiB): B=3, C=4 (tpu=4 <= DN18_SWT=4), tile = 21.3 MiB
    const p32_f32 = Thor.s2DetV18Plan(32768, 2048, .v4f32, 24, 0, 0);
    try t.expectEqual(@as(usize, 3), p32_f32.bands);
    try t.expectEqual(@as(usize, 4), p32_f32.num_cgs);
    try t.expect(p32_f32.tpu <= Thor.v18_dn_max_tpu);
    try t.expect(p32_f32.fits_l2);

    // 32K v4f16 default (24 MiB): B=2, C=4 (tpu=4), tile = 16 MiB
    const p32_f16 = Thor.s2DetV18Plan(32768, 2048, .v4f16, 24, 0, 0);
    try t.expectEqual(@as(usize, 2), p32_f16.bands);
    try t.expectEqual(@as(usize, 4), p32_f16.num_cgs);
    try t.expectEqual(@as(usize, 16 << 20), p32_f16.tile_bytes);
    try t.expect(p32_f16.fits_l2);

    // OOB safety across n = 2048, 3156 (long4k), 4096, 32768 even with req_cg=1!
    for ([_]usize{ 2048, 3156, 4096, 32768 }) |rows| {
        const avail = rows * 2048 * 2;
        for ([_]Thor.V18DetMode{ .v4f32, .v4f16 }) |m| {
            const pl = Thor.s2DetV18Plan(rows, 2048, m, 32, 0, 1);
            try t.expect(pl.tpu <= Thor.v18_dn_max_tpu);
            try t.expect(pl.tile_bytes <= avail);
            try t.expect(pl.fits_l2);
        }
    }

    // V18 AxB MOE_FOLD_HC 128-row band alignment & capacity guards
    try t.expect(Thor.allBandRowsAligned128(32768, 8));
    try t.expect(Thor.allBandRowsAligned128(32769, 8));
    try t.expect(!Thor.allBandRowsAligned128(32768, 3));
    try t.expect(!Thor.allBandRowsAligned128(32768, 6));
    try t.expectEqual(@as(?usize, 8), Thor.moeFoldHcBands(32768, 2048, 2048, 2, 0, 1));
    try t.expectEqual(@as(?usize, 16), Thor.moeFoldHcBands(65536, 2048, 2048, 2, 0, 1));
    try t.expectEqual(@as(?usize, 1), Thor.moeFoldHcBands(4096, 2048, 2048, 2, 0, 1));
    try t.expectEqual(@as(?usize, 1), Thor.moeFoldHcBands(3156, 2048, 2048, 2, 0, 1));
    try t.expectEqual(@as(?usize, 4), Thor.moeFoldHcBands(32768, 2048, 512, 4, 0, 3));
    try t.expectEqual(@as(?usize, null), Thor.moeFoldHcBands(32768, 2048, 2048, 2, 6, 1));
}
