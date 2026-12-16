//! route_rows.cu for every CUDA family: router logits on mma tiles and softmax top-k rows, a row's bits its own.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Logits a top-k row reads at most (the kernel's NT * MOST) and picks it keeps (its scratch).
pub const most_experts = 1024;
pub const most_picks = 128;

/// tf_route_logits' staged rows (16 inputs and 32 experts, padded by 8): two stages of 128, or three of 256.
pub const many_shared: u32 = 2 * 48 * (128 + 8) * 2;
pub const few_shared: u32 = 3 * 48 * (256 + 8) * 2;
/// tf_route_logits_wide's: 128 inputs and 64 experts, two stages of 64.
pub const wide_shared: u32 = 2 * 192 * (64 + 8) * 2;
/// tf_route_logits_wide288's: 64 inputs and 288 experts (single pass over X for 256+1 routers), two stages of 64.
pub const wide288_shared: u32 = 2 * (64 + 288) * (64 + 8) * 2;
/// tf_thor_route_topk_tc's: two stages of (128x64 + 256x64) bf16 SW128 + 5 mbarriers + TMEM slot (2 CTAs/SM on Thor).
pub const tc_route_shared: u32 = 2 * (128 * 64 * 2 + 256 * 64 * 2) + 5 * 8 + 24;
pub const tc_route_threads: u32 = 160;
pub const tc_env = "TF_THOR_ROUTE_TC";
/// v12 Track M2 persistent 3-stage TMA Route+TopK+NVFP4-Quant (20 CTAs = 1 CTA/SM, 512 TMEM cols = 2x256 D).
pub const v12_route_shared: u32 = 3 * (128 * 64 * 2 + 256 * 64 * 2) + 10 * 8 + 48;
pub const v12_route_threads: u32 = 576;
pub const v12_env = "TF_THOR_ROUTE_V12";
pub const v12_moe_env = "TF_THOR_V12_MOE";
pub const v13_env = "TF_THOR_V13";
pub const v13_route_plan_env = "TF_THOR_V13_ROUTE_PLAN";
pub const v13_plan_max_experts: usize = 520;
pub const v13_plan_max_slots: usize = 12;
/// V16.3-L2a: minimum row count for 1-2 CTA `route_topk_tc` and `wide`/`wide288` router tiles (default 64 = exact V16.2).
/// Setting e.g. `TF_THOR_V163_ROUTE_MIN_M=512` routes `[64, 512)` to 20-SM `tf_route_logits` (`many_fn`, `grid=((M+15)/16, 9)`) + `tf_route_topk_w32`.
pub const v163_route_min_m_env = "TF_THOR_V163_ROUTE_MIN_M";
pub const default_route_min_m: u32 = 64;
/// V16.4-L2b: opt-in wide 20-SM SW128 3-stage BF16->FP32 MMA router logits (`TF_THOR_V164_ROUTE_WIDE=1`, default OFF = 100% V16.3 invariant).
/// Replaces small `16x32` `tf_route_logits` with `32x64` (`[64, 192)`, 36 KiB SMEM) / `64x64` (`[192, route_min_m)`, 48 KiB SMEM);
/// defaults `route_min_m` to `512` when `TF_THOR_V163_ROUTE_MIN_M` is unset so 1-flag A/B engages cleanly across C32..C64.
pub const v164_route_wide_env = "TF_THOR_V164_ROUTE_WIDE";
pub const v164_default_route_min_m: u32 = 512;
pub const v164_m32n64_shared: u32 = 3 * (32 + 64) * 64 * 2; // 36,864 B (36 KiB -> 6 CTAs/SM on Thor 227 KiB)
pub const v164_m64n64_shared: u32 = 3 * (64 + 64) * 64 * 2; // 49,152 B (48 KiB -> 4 CTAs/SM on Thor 227 KiB)
pub const v164_m64_min_rows: usize = 192;

pub const LogitsKernel = enum { few, many, v164_m32n64, v164_m64n64, wide, wide288 };
pub const RouteDispatch = enum { route_topk_tc, logits_and_topk };

/// Parse `TF_THOR_V164_ROUTE_WIDE` (strict opt-in; default OFF = 100% V16.3 invariant).
pub fn v164RouteWideWanted(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

/// Parse `TF_THOR_V163_ROUTE_MIN_M` (u32, default 64 = exact V16.2; clamped `>= 64` so small-M `< 64` never enters tc/wide).
pub fn routeMinMFrom(v: ?[]const u8) u32 {
    const s = v orelse return default_route_min_m;
    const n = std.fmt.parseInt(u32, s, 10) catch return default_route_min_m;
    return @max(default_route_min_m, n);
}

/// V16.4-aware `route_min_m` resolver: honors explicit `TF_THOR_V163_ROUTE_MIN_M`; defaults to `512` when
/// `TF_THOR_V164_ROUTE_WIDE=1` alone and `64` when OFF (100% V16.3 invariant).
pub fn routeMinMFromV164(explicit: ?[]const u8, v164_wide: bool) u32 {
    if (explicit != null) return routeMinMFrom(explicit);
    return if (v164_wide) v164_default_route_min_m else default_route_min_m;
}

/// Pure dispatch decision for `logitsTopk`: skips 1-2 CTA `route_topk_tc` when `rows < route_min_m`.
pub fn chooseRouteDispatch(has_tc: bool, route_min_m: u32, rows: usize, d: usize, experts: usize, top_k: usize) RouteDispatch {
    if (has_tc and rows >= route_min_m and d % 64 == 0 and experts <= 256 and top_k <= 8) {
        return .route_topk_tc;
    }
    return .logits_and_topk;
}

/// Pure kernel selection for `logits`: routes `[17, route_min_m)` to 20-SM `many` (`tf_route_logits`) instead of 1-4 CTA `wide288`/`wide`.
pub fn chooseLogitsKernel(has_wide288: bool, route_min_m: u32, rows: usize, e: usize) LogitsKernel {
    return chooseLogitsKernelV164(has_wide288, false, route_min_m, rows, e);
}

/// Pure V16.4 kernel selection for `logits`: when `use_v164_wide` is true, upgrades `[64, route_min_m)` (with `e >= 64`)
/// from small `16x32` `many` to wide 20-SM SW128 `v164_m32n64` (`rows < 192`) / `v164_m64n64` (`rows >= 192`).
pub fn chooseLogitsKernelV164(has_wide288: bool, use_v164_wide: bool, route_min_m: u32, rows: usize, e: usize) LogitsKernel {
    if (rows <= 16) return .few;
    if (rows >= route_min_m) {
        if (e > 64 and e <= 288 and has_wide288) return .wide288;
        return .wide;
    }
    if (use_v164_wide and rows >= 64 and e >= 64) {
        return if (rows >= v164_m64_min_rows) .v164_m64n64 else .v164_m32n64;
    }
    return .many;
}

/// V13 Track F4 fused Route+Quant+Plan toggle: on under `TF_THOR_V13_ROUTE_PLAN=1` or `TF_THOR_V13=1` unless `=0`.
pub fn routePlanV13WantedFor(plan_v: ?[]const u8, master_v: ?[]const u8) bool {
    if (plan_v) |s| return !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false");
    const m = master_v orelse return false;
    return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true");
}

pub const RouteQuantPlanResult = struct {
    prequantized: bool = false,
    planned: bool = false,
};

/// A CUtensorMap (cuda.h: 16 opaque words, 128-byte aligned), passed by value to TMA entries.
pub const TensorMap = extern struct { words: [16]u64 align(128) };
pub const Encode = *const fn (*TensorMap, c_uint, u32, ?*anyopaque, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_uint, c_uint, c_uint, c_uint) callconv(.c) c_int;

/// On by default on sm_110a unless TF_THOR_ROUTE_TC=0 (fallback: wide288 + topk_w32).
pub fn tcWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub const RouteRows = struct {
    mod: Module,
    logits_fn: Function,
    few_fn: Function,
    wide_fn: Function,
    wide288_fn: ?Function,
    v164_m32n64_fn: ?Function = null,
    v164_m64n64_fn: ?Function = null,
    topk_fn: Function,
    topk_w32_fn: ?Function,
    route_topk_tc_fn: ?Function = null,
    route_quant_v12_fn: ?Function = null,
    route_quant_plan_v13_fn: ?Function = null,
    plan_offsets_v13_fn: ?Function = null,
    plan_scatter_v13_fn: ?Function = null,
    tma_encode: ?Encode = null,
    sms: usize = 20,
    route_min_m: u32 = default_route_min_m,
    v164_route_wide: bool = false,

    pub fn load(d: *const Driver) !RouteRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.route_rows);
        errdefer mod.unload();
        var route_topk_tc_fn: ?Function = null;
        var route_quant_v12_fn: ?Function = null;
        var route_quant_plan_v13_fn: ?Function = null;
        var plan_offsets_v13_fn: ?Function = null;
        var plan_scatter_v13_fn: ?Function = null;
        var tma_encode: ?Encode = null;
        var sms: usize = 20;
        if (tcWanted(if (std.c.getenv(tc_env)) |v| std.mem.span(v) else null)) {
            if ((d.currentCapability() catch 0) == 110) {
                if (mod.function("tf_thor_route_topk_tc")) |ftc| {
                    if (ftc.allowDynamicShared(tc_route_shared)) |_| {
                        route_topk_tc_fn = ftc;
                    } else |_| {}
                } else |_| {}
                var lib = d.lib;
                tma_encode = lib.lookup(Encode, "cuTensorMapEncodeTiled");
                var dev: @import("abi.zig").Device = 0;
                if (d.api.cuCtxGetDevice(&dev) == @import("abi.zig").success) {
                    var sm_c: c_int = 20;
                    if (d.api.cuDeviceGetAttribute(&sm_c, .multiprocessor_count, dev) == @import("abi.zig").success and sm_c > 0) {
                        sms = @intCast(sm_c);
                    }
                }
                if (tma_encode != null and tcWanted(if (std.c.getenv(v12_moe_env)) |v| std.mem.span(v) else null) and tcWanted(if (std.c.getenv(v12_env)) |v| std.mem.span(v) else null)) {
                    if (mod.function("tf_thor_route_quant_v12")) |fv12| {
                        if (fv12.allowDynamicShared(v12_route_shared)) |_| {
                            route_quant_v12_fn = fv12;
                        } else |_| {}
                    } else |_| {}
                    const rp_v = if (std.c.getenv(v13_route_plan_env)) |v| std.mem.span(v) else null;
                    const v13_v = if (std.c.getenv(v13_env)) |v| std.mem.span(v) else null;
                    if (routePlanV13WantedFor(rp_v, v13_v)) {
                        if (mod.function("tf_thor_route_quant_plan_v13")) |fp13| {
                            if (mod.function("tf_thor_plan_offsets_v13")) |fo13| {
                                if (mod.function("tf_thor_plan_scatter_v13")) |fs13| {
                                    if (fp13.allowDynamicShared(v12_route_shared)) |_| {
                                        route_quant_plan_v13_fn = fp13;
                                        plan_offsets_v13_fn = fo13;
                                        plan_scatter_v13_fn = fs13;
                                    } else |_| {}
                                } else |_| {}
                            } else |_| {}
                        } else |_| {}
                    }
                }
            }
        }
        const v164_wide_req = v164RouteWideWanted(if (std.c.getenv(v164_route_wide_env)) |v| std.mem.span(v) else null);
        var v164_m32n64_fn: ?Function = null;
        var v164_m64n64_fn: ?Function = null;
        if (v164_wide_req) {
            if (mod.function("tf_route_logits_v164_m32n64")) |fm32| {
                if (mod.function("tf_route_logits_v164_m64n64")) |fm64| {
                    if (fm32.allowDynamicShared(v164_m32n64_shared)) |_| {
                        if (fm64.allowDynamicShared(v164_m64n64_shared)) |_| {
                            v164_m32n64_fn = fm32;
                            v164_m64n64_fn = fm64;
                        } else |_| {}
                    } else |_| {}
                } else |_| {}
            } else |_| {}
        }
        const v164_wide = v164_m32n64_fn != null and v164_m64n64_fn != null;
        const r: RouteRows = .{
            .mod = mod,
            .logits_fn = try mod.function("tf_route_logits"),
            .few_fn = try mod.function("tf_route_logits_few"),
            .wide_fn = try mod.function("tf_route_logits_wide"),
            .wide288_fn = mod.function("tf_route_logits_wide288") catch null,
            .v164_m32n64_fn = v164_m32n64_fn,
            .v164_m64n64_fn = v164_m64n64_fn,
            .topk_fn = try mod.function("tf_route_topk"),
            .topk_w32_fn = mod.function("tf_route_topk_w32") catch null,
            .route_topk_tc_fn = route_topk_tc_fn,
            .route_quant_v12_fn = route_quant_v12_fn,
            .route_quant_plan_v13_fn = route_quant_plan_v13_fn,
            .plan_offsets_v13_fn = plan_offsets_v13_fn,
            .plan_scatter_v13_fn = plan_scatter_v13_fn,
            .tma_encode = tma_encode,
            .sms = sms,
            .route_min_m = routeMinMFromV164(if (std.c.getenv(v163_route_min_m_env)) |v| std.mem.span(v) else null, v164_wide),
            .v164_route_wide = v164_wide,
        };
        try r.few_fn.allowDynamicShared(few_shared);
        try r.wide_fn.allowDynamicShared(wide_shared);
        if (r.wide288_fn) |w288| try w288.allowDynamicShared(wide288_shared);
        return r;
    }

    pub fn unload(g: *RouteRows) void {
        g.mod.unload();
    }

    /// 2D TMA box={64 bf16, 128 rows} SWIZZLE_128B tensor map for fused Route+Quant X [rows, d] and W [experts, d].
    pub fn bf16Box64x128Map(enc: Encode, ptr: u64, stride: usize, d: usize, rows: usize) !TensorMap {
        var m: TensorMap = undefined;
        const dims = [2]u64{ d, @max(rows, 1) };
        const strides = [1]u64{stride * 2};
        const box = [2]u32{ 64, 128 };
        const step = [2]u32{ 1, 1 };
        // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 9, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
        if (enc(&m, 9, 2, @ptrFromInt(ptr), &dims, &strides, &box, &step, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
        return m;
    }

    pub fn hasRouteQuantV12(g: *const RouteRows) bool {
        return g.route_quant_v12_fn != null and g.tma_encode != null;
    }

    pub fn hasRouteQuantPlanV13(g: *const RouteRows) bool {
        return g.route_quant_plan_v13_fn != null and g.plan_offsets_v13_fn != null and g.plan_scatter_v13_fn != null and g.tma_encode != null;
    }

    /// v13 Track F4 fused Route + Top-K + NVFP4 Quant + Tile Plan-Rank (`tf_thor_route_quant_plan_v13` +
    /// `tf_thor_plan_offsets_v13` + `tf_thor_plan_scatter_v13`), eliminating `plan_rank` launch & global PICK re-read!
    /// Falls back cleanly to `logitsTopkQuant` when conditions are not met.
    pub fn logitsTopkQuantPlan(
        g: *const RouteRows,
        s: Stream,
        x: u64,
        x_ld: usize,
        w: u64,
        l_scratch: u64,
        picks: u64,
        wts: u64,
        x_q: u64,
        x_sf: u64,
        x_invgs: u64,
        plan: @import("grouped.zig").Plan,
        plan_e: usize,
        plan_tile: usize,
        rows: usize,
        d: usize,
        experts: usize,
        top_k: usize,
        slots: usize,
        shared: bool,
    ) !RouteQuantPlanResult {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared)) return error.RowShape;
        if (rows == 0) return .{};
        if (g.route_quant_plan_v13_fn) |fp13| if (g.plan_offsets_v13_fn) |fo13| if (g.plan_scatter_v13_fn) |fs13| if (g.tma_encode) |enc| {
            const pairs = rows * slots;
            const ntiles = (rows + 127) / 128;
            const nblk_hist = (pairs + 1023) / 1024;
            if (rows >= 64 and d % 64 == 0 and experts <= 256 and top_k <= 8 and
                slots <= v13_plan_max_slots and plan_e > 0 and plan_e <= v13_plan_max_experts and
                plan_tile > 0 and ntiles <= nblk_hist and
                x_q != 0 and x_sf != 0 and x_invgs != 0 and
                plan.rank != 0 and plan.hist != 0 and plan.items != 0 and plan.counts != 0 and plan.members != 0)
            {
                const grid_x = @min(ntiles, g.sms);
                var a: launch_.Args = .{};
                a.add(x);
                a.add(@as(i32, @intCast(x_ld)));
                a.add(w);
                a.add(picks);
                a.add(wts);
                a.add(x_q);
                a.add(x_sf);
                a.add(x_invgs);
                a.add(plan.rank);
                a.add(plan.hist);
                for ([_]usize{ plan_e, rows, d, experts, top_k, slots, @intFromBool(shared) }) |v| a.add(@as(i32, @intCast(v)));
                a.add(try bf16Box64x128Map(enc, x, x_ld, d, rows));
                a.add(try bf16Box64x128Map(enc, w, d, d, experts));
                try launch_.launch(fp13, .{
                    .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
                    .block = .{ .x = v12_route_threads },
                    .shared = v12_route_shared,
                }, s, &a);

                var b: launch_.Args = .{};
                for ([_]usize{ ntiles, plan_e, plan_tile }) |v| b.add(@as(i32, @intCast(v)));
                for ([_]u64{ plan.hist, plan.items, plan.counts }) |v| b.add(v);
                try launch_.launch(fo13, .{
                    .grid = .{ .x = 1, .y = 1, .z = 1 },
                    .block = .{ .x = 1024 },
                }, s, &b);

                var c: launch_.Args = .{};
                c.add(picks);
                for ([_]usize{ pairs, plan_e, 128 * slots }) |v| c.add(@as(i32, @intCast(v)));
                for ([_]u64{ plan.rank, plan.hist, plan.members }) |v| c.add(v);
                try launch_.launch(fs13, .{
                    .grid = .{ .x = @intCast((pairs + 255) / 256), .y = 1, .z = 1 },
                    .block = .{ .x = 256 },
                }, s, &c);
                return .{ .prequantized = true, .planned = true };
            }
        };
        const pq = try g.logitsTopkQuant(s, x, x_ld, w, l_scratch, picks, wts, x_q, x_sf, x_invgs, rows, d, experts, top_k, slots, shared);
        return .{ .prequantized = pq, .planned = false };
    }

    /// v12 Track M2 fused persistent TMA Route + Top-K Softmax + NVFP4 Quantization (100% bit-exact to route_topk_tc + quant_nvfp4_rows).
    /// Returns true if BOTH routing and NVFP4 quant into `(x_q, x_sf, x_invgs)` ran; returns false if it fell back to `logitsTopk` (routing only).
    pub fn logitsTopkQuant(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, l_scratch: u64, picks: u64, wts: u64, x_q: u64, x_sf: u64, x_invgs: u64, rows: usize, d: usize, experts: usize, top_k: usize, slots: usize, shared: bool) !bool {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared)) return error.RowShape;
        if (rows == 0) return false;
        if (g.route_quant_v12_fn) |fv12| {
            if (g.tma_encode) |enc| {
                if (rows >= 64 and d % 64 == 0 and experts <= 256 and top_k <= 8 and x_q != 0 and x_sf != 0 and x_invgs != 0) {
                    const ntiles = (rows + 127) / 128;
                    const grid_x = @min(ntiles, g.sms);
                    var a: launch_.Args = .{};
                    a.add(x);
                    a.add(@as(i32, @intCast(x_ld)));
                    a.add(w);
                    a.add(picks);
                    a.add(wts);
                    a.add(x_q);
                    a.add(x_sf);
                    a.add(x_invgs);
                    for ([_]usize{ rows, d, experts, top_k, slots, @intFromBool(shared) }) |v| a.add(@as(i32, @intCast(v)));
                    a.add(try bf16Box64x128Map(enc, x, x_ld, d, rows));
                    a.add(try bf16Box64x128Map(enc, w, d, d, experts));
                    try launch_.launch(fv12, .{
                        .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
                        .block = .{ .x = v12_route_threads },
                        .shared = v12_route_shared,
                    }, s, &a);
                    return true;
                }
            }
        }
        try g.logitsTopk(s, x, x_ld, w, l_scratch, picks, wts, rows, d, experts, top_k, slots, shared);
        return false;
    }

    /// Fused router GEMM + Top-K softmax on Thor sm_110a (kills router_l DRAM + topk_w32); falls back to logits + topk.
    pub fn logitsTopk(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, l_scratch: u64, picks: u64, wts: u64, rows: usize, d: usize, experts: usize, top_k: usize, slots: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared)) return error.RowShape;
        if (rows == 0) return;
        if (chooseRouteDispatch(g.route_topk_tc_fn != null, g.route_min_m, rows, d, experts, top_k) == .route_topk_tc) {
            const ftc = g.route_topk_tc_fn.?;
            var a: launch_.Args = .{};
            a.add(x);
            a.add(@as(i32, @intCast(x_ld)));
            a.add(w);
            a.add(picks);
            a.add(wts);
            for ([_]usize{ rows, d, experts, top_k, slots, @intFromBool(shared) }) |v| a.add(@as(i32, @intCast(v)));
            try launch_.launch(ftc, .{
                .grid = .{ .x = @intCast((rows + 127) / 128), .y = 1, .z = 1 },
                .block = .{ .x = tc_route_threads },
                .shared = tc_route_shared,
            }, s, &a);
            return;
        }
        try g.logits(s, x, x_ld, w, l_scratch, rows, d, need);
        try g.topk(s, l_scratch, need, experts, top_k, picks, wts, slots, rows, shared);
    }

    /// out [rows, e] fp32 = x [rows, d] (bf16, x_ld apart) times w [e, d] bf16 transposed; d % 16 == 0, 16-byte rows.
    pub fn logits(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize) !void {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (rows == 0 or e == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(out);
        for ([_]usize{ rows, d, e }) |v| a.add(@as(i32, @intCast(v)));
        switch (chooseLogitsKernelV164(g.wide288_fn != null, g.v164_route_wide and g.v164_m32n64_fn != null and g.v164_m64n64_fn != null, g.route_min_m, rows, e)) {
            .wide288 => try launch_.launch(g.wide288_fn.?, .{ .grid = .{ .x = @intCast((e + 287) / 288), .y = @intCast((rows + 63) / 64), .z = 1 }, .block = .{ .x = 288 }, .shared = wide288_shared }, s, &a),
            // 128 rows and 64 experts a block (the same sums); x walks the expert blocks: a row tile's run together
            .wide => try launch_.launch(g.wide_fn, .{ .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 127) / 128), .z = 1 }, .block = .{ .x = 256 }, .shared = wide_shared }, s, &a),
            // up to 16 rows, deeper staging (the same sums: the router rows' reads set the time)
            .few => try launch_.launch(g.few_fn, .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = few_shared }, s, &a),
            // V16.4-L2b: wide 20-SM SW128 3-stage BF16->FP32 MMA tiles (EFAST grid, 1.92-2.78x less L2 traffic, 0 B spills)
            .v164_m32n64 => try launch_.launch(g.v164_m32n64_fn.?, .{ .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = v164_m32n64_shared }, s, &a),
            .v164_m64n64 => try launch_.launch(g.v164_m64n64_fn.?, .{ .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 63) / 64), .z = 1 }, .block = .{ .x = 256 }, .shared = v164_m64n64_shared }, s, &a),
            // 16 rows x 32 experts per CTA: grid=((rows+15)/16, (e+31)/32) = 36..288 CTAs saturating all 20 SMs for M in [64, 512)
            .many => try launch_.launch(g.logits_fn, .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = many_shared }, s, &a),
        }
    }

    /// Each row's top_k of its first `experts` logits into picks and weights [rows, slots]; `shared`: slot top_k too.
    pub fn topk(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared) or ld < need) return error.RowShape;
        if (rows == 0) return;
        if (rows >= 4 and experts <= 256 and top_k <= 32) {
            if (g.topk_w32_fn) |fw| {
                var aw: launch_.Args = .{};
                aw.add(l);
                for ([_]usize{ rows, ld, experts, top_k }) |v| aw.add(@as(i32, @intCast(v)));
                aw.add(picks);
                aw.add(wts);
                aw.add(@as(i32, @intCast(slots)));
                aw.add(@as(i32, @intFromBool(shared)));
                try launch_.launch(fw, .{ .grid = .{ .x = @intCast((rows + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &aw);
                return;
            }
        }
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        try launch_.launch(g.topk_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }
};

test "the top-k scratch holds a 512-expert router's ten picks" {
    try std.testing.expect(most_experts >= 513 and most_picks >= 11);
    try std.testing.expect(tcWanted(null));
    try std.testing.expect(tcWanted("1"));
    try std.testing.expect(!tcWanted("0"));
    try std.testing.expectEqual(@as(u32, 98368), tc_route_shared);
    try std.testing.expect(2 * (tc_route_shared + 1024) <= 227 * 1024);
    try std.testing.expectEqual(@as(u32, 147584), v12_route_shared);
    try std.testing.expect(v12_route_shared + 1024 <= 227 * 1024);
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(TensorMap));
    try std.testing.expectEqual(@as(usize, 128), @alignOf(TensorMap));
    // V13-F4 RouteQuant+Plan toggles, SMEM budget (+8,224 B static tile_cnt/tile_pk), and hist capacity invariant:
    try std.testing.expect(!routePlanV13WantedFor(null, null));
    try std.testing.expect(routePlanV13WantedFor(null, "1"));
    try std.testing.expect(routePlanV13WantedFor("1", null));
    try std.testing.expect(!routePlanV13WantedFor("0", "1"));
    try std.testing.expect(v12_route_shared + 8224 + 1024 <= 227 * 1024);
    for ([_]usize{ 64, 513, 1024, 7680, 16384, 32768 }) |rows| {
        const ntiles = (rows + 127) / 128;
        const nblk = (rows * 9 + 1023) / 1024;
        try std.testing.expect(ntiles <= nblk);
    }
}

test "V16.3-L2a TF_THOR_V163_ROUTE_MIN_M 20-SM router dispatch and default-OFF V16.2 invariance" {
    const t = std.testing;
    // Env parser: unset/invalid/sub-64 all default/clamp to 64 (100% V16.2 invariant).
    try t.expectEqual(@as(u32, 64), routeMinMFrom(null));
    try t.expectEqual(@as(u32, 64), routeMinMFrom("64"));
    try t.expectEqual(@as(u32, 64), routeMinMFrom("0"));
    try t.expectEqual(@as(u32, 64), routeMinMFrom("32"));
    try t.expectEqual(@as(u32, 64), routeMinMFrom("bogus"));
    try t.expectEqual(@as(u32, 512), routeMinMFrom("512"));

    // Default V16.2 behavior (route_min_m = 64): rows < 64 use few/many; rows >= 64 use route_topk_tc (or wide288/wide).
    const dflt = routeMinMFrom(null);
    try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, dflt, 1, 2048, 256, 8));
    try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, dflt, 63, 2048, 256, 8));
    try t.expectEqual(RouteDispatch.route_topk_tc, chooseRouteDispatch(true, dflt, 64, 2048, 256, 8));
    try t.expectEqual(RouteDispatch.route_topk_tc, chooseRouteDispatch(true, dflt, 256, 2048, 256, 8));
    try t.expectEqual(LogitsKernel.few, chooseLogitsKernel(true, dflt, 16, 257));
    try t.expectEqual(LogitsKernel.many, chooseLogitsKernel(true, dflt, 17, 257));
    try t.expectEqual(LogitsKernel.many, chooseLogitsKernel(true, dflt, 63, 257));
    try t.expectEqual(LogitsKernel.wide288, chooseLogitsKernel(true, dflt, 64, 257));
    try t.expectEqual(LogitsKernel.wide, chooseLogitsKernel(false, dflt, 64, 257));
    try t.expectEqual(LogitsKernel.wide, chooseLogitsKernel(true, dflt, 64, 513));

    // V16.3-L2a active (TF_THOR_V163_ROUTE_MIN_M=512): rows in [64, 512) bypass 1-2 CTA route_topk_tc AND 1-4 CTA wide288,
    // taking 20-SM `many` (`tf_route_logits`, grid=((M+15)/16, 9) = 36..288 CTAs) + `tf_route_topk_w32`!
    const v163 = routeMinMFrom("512");
    for ([_]usize{ 1, 8, 16 }) |m| {
        try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, v163, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.few, chooseLogitsKernel(true, v163, m, 257));
    }
    for ([_]usize{ 17, 63, 64, 96, 128, 192, 256, 384, 511 }) |m| {
        try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, v163, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.many, chooseLogitsKernel(true, v163, m, 257));
        if (m >= 64) {
            const grid_x = (m + 15) / 16;
            const grid_y = (257 + 31) / 32;
            try t.expectEqual(@as(usize, 9), grid_y);
            try t.expect(grid_x * grid_y >= 36); // saturates all 20 Thor SMs
        }
    }
    // At M >= 512, fused tcgen05 route_topk_tc resumes cleanly (and wide288/wide if tc disabled).
    for ([_]usize{ 512, 1024, 4096 }) |m| {
        try t.expectEqual(RouteDispatch.route_topk_tc, chooseRouteDispatch(true, v163, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.wide288, chooseLogitsKernel(true, v163, m, 257));
    }
    // `many_shared` = 26,112 B fits 8 CTAs/SM on Thor (227 KiB SMEM) with zero dynamic opt-in required (<= 48 KiB).
    try t.expectEqual(@as(u32, 26112), many_shared);
    try t.expect(many_shared <= 48 * 1024);
    try t.expect(8 * (many_shared + 1024) <= 227 * 1024);
}

test "V16.4-L2b TF_THOR_V164_ROUTE_WIDE 20-SM SW128 dispatch, default-OFF V16.3 invariance, and SMEM/bank bounds" {
    const t = std.testing;
    // Strict default-OFF invariance: unset/0/false keeps exact V16.3 behavior (both default 64 and MIN_M=512).
    try t.expect(!v164RouteWideWanted(null));
    try t.expect(!v164RouteWideWanted("0"));
    try t.expect(!v164RouteWideWanted("false"));
    try t.expect(v164RouteWideWanted("1"));
    try t.expect(v164RouteWideWanted("true"));
    try t.expect(v164RouteWideWanted("on"));
    try t.expectEqual(@as(u32, 64), routeMinMFromV164(null, false));
    try t.expectEqual(@as(u32, 512), routeMinMFromV164("512", false));
    try t.expectEqual(@as(u32, 512), routeMinMFromV164(null, true));
    try t.expectEqual(@as(u32, 512), routeMinMFromV164("512", true));
    try t.expectEqual(@as(u32, 256), routeMinMFromV164("256", true));

    // When OFF with MIN_M=512, [64, 512) stays on legacy `many` (100% V16.3 invariant).
    for ([_]usize{ 64, 128, 192, 256, 384, 511 }) |m| {
        try t.expectEqual(LogitsKernel.many, chooseLogitsKernelV164(true, false, 512, m, 257));
    }

    // When ON (standalone or with TF_THOR_V163_ROUTE_MIN_M=512):
    const min_m = routeMinMFromV164(null, true);
    try t.expectEqual(@as(u32, 512), min_m);
    for ([_]usize{ 1, 8, 16 }) |m| {
        try t.expectEqual(LogitsKernel.few, chooseLogitsKernelV164(true, true, min_m, m, 257));
    }
    for ([_]usize{ 17, 32, 63 }) |m| {
        try t.expectEqual(LogitsKernel.many, chooseLogitsKernelV164(true, true, min_m, m, 257));
    }
    // C32 [64, 192) -> v164_m32n64 (20 CTAs exact @ M=128, E=257); C64 [192, 512) -> v164_m64n64 (20 CTAs exact @ M=256, E=257).
    for ([_]usize{ 64, 96, 128, 160, 191 }) |m| {
        try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, min_m, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.v164_m32n64, chooseLogitsKernelV164(true, true, min_m, m, 257));
    }
    try t.expectEqual(@as(usize, 20), ((257 + 63) / 64) * ((128 + 31) / 32));
    for ([_]usize{ 192, 224, 256, 320, 384, 448, 511 }) |m| {
        try t.expectEqual(RouteDispatch.logits_and_topk, chooseRouteDispatch(true, min_m, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.v164_m64n64, chooseLogitsKernelV164(true, true, min_m, m, 257));
    }
    try t.expectEqual(@as(usize, 20), ((257 + 63) / 64) * ((256 + 63) / 64));
    // Small expert tables (< 64) stay on `many`; M >= 512 resumes tc/wide288 cleanly.
    try t.expectEqual(LogitsKernel.many, chooseLogitsKernelV164(true, true, min_m, 256, 32));
    for ([_]usize{ 512, 1024 }) |m| {
        try t.expectEqual(RouteDispatch.route_topk_tc, chooseRouteDispatch(true, min_m, m, 2048, 256, 8));
        try t.expectEqual(LogitsKernel.wide288, chooseLogitsKernelV164(true, true, min_m, m, 257));
    }

    // SMEM occupancy budgets on Thor (227 KiB/SM): 32x64 = 36 KiB (6 CTAs/SM), 64x64 = 48 KiB (4 CTAs/SM).
    try t.expectEqual(@as(u32, 36864), v164_m32n64_shared);
    try t.expectEqual(@as(u32, 49152), v164_m64n64_shared);
    try t.expect(6 * (v164_m32n64_shared + 1024) <= 227 * 1024);
    try t.expect(4 * (v164_m64n64_shared + 1024) <= 227 * 1024);

    // Proof of 0-way SW128 SMEM bank-conflict bijection `c8 ^ (row & 7)` across every 8-row ldmatrix group.
    for (0..8) |c8| {
        var seen: [8]bool = @splat(false);
        for (0..8) |r| {
            const bank_grp = c8 ^ r;
            try t.expect(!seen[bank_grp]);
            seen[bank_grp] = true;
        }
    }
}
