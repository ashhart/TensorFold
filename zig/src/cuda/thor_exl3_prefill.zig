//! Jetson AGX Thor (`sm_110a`) EXL3 FP8 Tensor Core Prefill (`thor_exl3_prefill.cu`, Iter-4 OCP MXFP8 EP Roofline):
//! - Dense prefill (`BM=256`, `group=16` L2 swizzle, 2-CTA/SM): `K2 in {5, 6, 7, 8, 9, 10, 12}`.
//! - Routed MoE MX8 (`TF_THOR_EXL3_MOE_EP=2` default, `m >= 256`, uniform `K2 in {5, 7, 8}`, `D <= 4096`, `I <= 2048`):
//!   OCP MXFP8 `gs=32` UE8M0 Expert-Persistent `tcgen05.kind::mxf8f6f4.block_scale` (1 CTA/SM, `H_128` resident in SMEM,
//!   real `L2::evict_last`, `TPU=2` GU `N=112`, `I==512` `TPU=2` SMEM-pinned `W_d` 0 DRAM bounce + full `N=128` Down).
//! - Routed MoE EP (`TF_THOR_EXL3_MOE_EP=1`): Iter-3 E4M3 Expert-Persistent fallback.
//! - Routed MoE L2 (`TF_THOR_EXL3_MOE_EP=0`, `m < 256`, or mixed `K2`): Iter-2 per-item Hadamard-domain fallback.
//! - Load-time lossless EXL3 `mul1` -> `[N, K]` BF16 dequant (`dequantToBf16`) for `Head1b`.
//! Honors `TF_THOR_EXL3_PREFILL=0` kill-switch, `TF_THOR_EXL3_MOE_EP={2,1,0}` mode selector,
//! `TF_THOR_EXL3_PF_MIN_M` (>= 16, default 64) threshold override, and returns `null` gracefully on non-`sm_110` GPUs.

const std = @import("std");
const abi = @import("abi.zig");
const driver_ = @import("driver.zig");
const module_ = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const exl3 = @import("exl3.zig");
const exl3_experts = @import("exl3_experts.zig");
const grouped = @import("grouped.zig");

const Driver = driver_.Driver;
const Module = module_.Module;
const Function = module_.Function;
const Stream = stream_.Stream;

pub const capability: u32 = 110;
pub const env = "TF_THOR_EXL3_PREFILL";
pub const moe_ep_env = "TF_THOR_EXL3_MOE_EP";
pub const min_m_env = "TF_THOR_EXL3_PF_MIN_M";
pub const fatbin_name = "thor_exl3_prefill";
pub const dense_tile_m: usize = 256;
pub const moe_tile: usize = 128;
pub const ep_min_rows: usize = 256;
pub const ep_max_dims: usize = 4096;
pub const ep_max_width: usize = 2048;
pub const ep_default_ctas: usize = 40;
pub const mx8_default_ctas: usize = 20;
pub const max_cta_smem: u32 = 113 * 1024;
pub const max_1sm_smem: u32 = 227 * 1024;
pub const dequant_smem_bytes: u32 = 128 * 129 * 4; // 66,048 B (128x129 FP32 tile)
pub const default_min_rows: usize = 64;
pub const min_rows_floor: usize = 16;
pub const had_scale: f32 = 0.08838834764831845; // 1 / sqrt(128), exact match to exl3_decode.cuh

pub const dense_widths = [_]u32{ 5, 6, 7, 8, 9, 10, 12 };
pub const moe_widths = [_]u32{ 5, 7, 8 };
pub const moe_mixed_mask: u32 = (1 << 5) | (1 << 7) | (1 << 8);

const dense_symbols = [dense_widths.len][:0]const u8{
    "tf_thor_exl3_dense_fp8_k5",
    "tf_thor_exl3_dense_fp8_k6",
    "tf_thor_exl3_dense_fp8_k7",
    "tf_thor_exl3_dense_fp8_k8",
    "tf_thor_exl3_dense_fp8_k9",
    "tf_thor_exl3_dense_fp8_k10",
    "tf_thor_exl3_dense_fp8_k12",
};

const moe_gu_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_gu_fp8_k5",
    "tf_thor_exl3_moe_gu_fp8_k7",
    "tf_thor_exl3_moe_gu_fp8_k8",
};

const moe_down_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_down_fp8_k5",
    "tf_thor_exl3_moe_down_fp8_k7",
    "tf_thor_exl3_moe_down_fp8_k8",
};

const moe_gu_ep_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_gu_ep_k5",
    "tf_thor_exl3_moe_gu_ep_k7",
    "tf_thor_exl3_moe_gu_ep_k8",
};

const moe_down_ep_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_down_ep_k5",
    "tf_thor_exl3_moe_down_ep_k7",
    "tf_thor_exl3_moe_down_ep_k8",
};

const moe_gu_mx8_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_gu_mx8_k5",
    "tf_thor_exl3_moe_gu_mx8_k7",
    "tf_thor_exl3_moe_gu_mx8_k8",
};

const moe_down_mx8_symbols = [moe_widths.len][:0]const u8{
    "tf_thor_exl3_moe_down_mx8_k5",
    "tf_thor_exl3_moe_down_mx8_k7",
    "tf_thor_exl3_moe_down_mx8_k8",
};

pub const MoeEpMode = enum(u8) {
    off = 0,
    ep_e4m3 = 1,
    ep_mxfp8 = 2,
};

pub fn parseMoeEpMode(value: ?[]const u8) MoeEpMode {
    const raw = value orelse return .ep_e4m3;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return .ep_e4m3;
    for ([_][]const u8{ "0", "off", "false", "no" }) |off| {
        if (std.ascii.eqlIgnoreCase(trimmed, off)) return .off;
    }
    for ([_][]const u8{ "2", "mx8", "mxfp8" }) |v2| {
        if (std.ascii.eqlIgnoreCase(trimmed, v2)) return .ep_mxfp8;
    }
    return .ep_e4m3;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn enabled(value: ?[]const u8) bool {
    const v = value orelse return true;
    if (v.len == 0) return true;
    for ([_][]const u8{ "0", "off", "false", "no" }) |off| {
        if (std.ascii.eqlIgnoreCase(v, off)) return false;
    }
    return true;
}

fn envValue(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

/// Parse `TF_THOR_EXL3_PF_MIN_M`: valid integer `>= 16` overrides default `64`.
pub fn parseMinRows(value: ?[]const u8) usize {
    const raw = value orelse return default_min_rows;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return default_min_rows;
    const parsed = std.fmt.parseInt(usize, trimmed, 10) catch return default_min_rows;
    return if (parsed >= min_rows_floor) parsed else default_min_rows;
}

/// Minimum batch rows for Thor EXL3 dense prefill (`TF_THOR_EXL3_PF_MIN_M` if `>= 16`, default `64`).
pub fn minDenseRows() usize {
    return parseMinRows(envValue(min_m_env));
}

/// Minimum batch rows for Thor EXL3 routed MoE prefill (`TF_THOR_EXL3_PF_MIN_M` if `>= 16`, default `64`).
pub fn minMoeRows() usize {
    return parseMinRows(envValue(min_m_env));
}

pub fn denseWidthIndex(k2: u32) ?usize {
    for (dense_widths, 0..) |w, idx| {
        if (w == k2) return idx;
    }
    return null;
}

pub fn moeWidthIndex(k2: u32) ?usize {
    for (moe_widths, 0..) |w, idx| {
        if (w == k2) return idx;
    }
    return null;
}

pub fn denseSmemBytes(k2: u32) u32 {
    // 2*(128*64) A + 3*(256*64) B + 3*(32*4*k2*4) W = 16,384 + 49,152 + 1,536*k2
    return 16384 + 49152 + 1536 * k2;
}

pub fn moeRotSmemBytes(dims: usize, shared_input: bool) u32 {
    // Cooperative SMEM cache of suh_g[e] + suh_u[e] (2 * D * 2 B) for D <= 4096 when !shared_input.
    if (!shared_input and dims <= 4096) return @intCast(dims * 4);
    return 0;
}

pub fn moeGuSmemBytes(k2: u32) u32 {
    // 2*(128*64) A_g/u + 4*(128*64) B + 4*(32*4*k2*4) W = 16,384 + 32,768 + 2,048*k2
    return 16384 + 32768 + 2048 * k2;
}

pub fn moeDownSmemBytes(k2: u32) u32 {
    // 2*(128*64) A + 3*(128*64) B + 3*(32*4*k2*4) W + (64*128*4) ACC_HI = 73,728 + 1,536*k2
    return 16384 + 24576 + 32768 + 1536 * k2;
}

pub fn moeGuEpSmemBytes() u32 {
    // 0 static SMEM: permanent H_128 (32K) + 3-stage warp-specialized ring (72K) + 2K metadata = 108,544 B (106.0 KiB, 2 CTAs/SM!).
    return 32768 + 3 * 3 * 8192 + 2048;
}

pub fn moeDownEpSmemBytes(width: usize) u32 {
    // 0 static SMEM: I==512 TMEM-staged Phase A + SWIZZLE_128B Phase B (104K) + 3K metadata = 109,568 B (107.0 KiB, 2 CTAs/SM!).
    _ = width;
    return 106496 + 3072;
}

pub fn moeGuMx8SmemBytes() u32 {
    // Permanent s_h (32,768 B) + 4-stage ring [B(7,168) + SFB(512) + 4*A(32,768) + 4*SFA(2,048)] = 202,752 B (198.0 KiB, 1 CTA/SM).
    return 32768 + 4 * (7168 + 512 + 32768 + 2048);
}

pub fn moeDownMx8SmemBytes() u32 {
    // Permanent s_h (32,768 B) + 2*W_d pinned (131,072 B for I==512) + scratch/B_ring/e_buf (49,152 B) = 212,992 B (208.0 KiB, 1 CTA/SM).
    return 32768 + 2 * 65536 + 49152;
}

pub fn moeEpMode() MoeEpMode {
    return parseMoeEpMode(envValue(moe_ep_env));
}

pub fn moeEpEnabled() bool {
    return moeEpMode() != .off;
}

fn verifiedWidth(group: u32, uniform: u32) u32 {
    if (group == 0) return uniform;
    return if (uniform == 0 or uniform == group) group else 0;
}

fn moeWidths(l: exl3_experts.Layer) struct { gu: u32, d: u32 } {
    return .{
        .gu = verifiedWidth(l.uniform_k2_gu, l.uniform_k2),
        .d = verifiedWidth(l.uniform_k2_d, l.uniform_k2),
    };
}

fn builtMixedMoe(mask: u32) bool {
    return mask != 0 and (mask & ~moe_mixed_mask) == 0;
}

pub const DenseArgsC = extern struct {
    xh8: u64,
    xs: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    bias: u64,
    y: u64,
    m: i32,
    k: i32,
    n: i32,
    y_ld: i32,
    y_f32: i32,
    group: i32,

    comptime {
        std.debug.assert(@sizeOf(DenseArgsC) == 88);
    }
};

pub const MoeGuArgsC = extern struct {
    xg8: u64,
    xu8: u64,
    xgs: u64,
    xus: u64,
    tg: u64,
    tu: u64,
    items: u64,
    counts: u64,
    members: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd8: u64,
    xds: u64,
    expert_k2: u64,
    d: i32,
    i: i32,
    slots: i32,
    experts: i32,
    skip_id: i32,
    shared_input: i32,
    act_mode: i32,
    limit: f32,

    comptime {
        std.debug.assert(@sizeOf(MoeGuArgsC) == 152);
    }
};

pub const MoeDownArgsC = extern struct {
    xd8: u64,
    xds: u64,
    td: u64,
    items: u64,
    counts: u64,
    members: u64,
    svh_d: u64,
    y_f32: u64,
    expert_k2: u64,
    i: i32,
    d: i32,
    experts: i32,
    skip_id: i32,
    y16: i32,
    _pad: i32 = 0,

    comptime {
        std.debug.assert(@sizeOf(MoeDownArgsC) == 96);
    }
};

pub const DequantBf16ArgsC = extern struct {
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    suh: u64,
    svh: u64,
    out: u64,
    k: i32,
    n: i32,
    k2: i32,
    _pad: i32 = 0,

    comptime {
        std.debug.assert(@sizeOf(DequantBf16ArgsC) == 64);
    }
};

pub const MoeGuEpArgsC = extern struct {
    x8: u64,
    xs: u64,
    tg: u64,
    tu: u64,
    suh_g: u64,
    suh_u: u64,
    svh_g: u64,
    svh_u: u64,
    items: u64,
    members: u64,
    exp_first: u64,
    exp_count: u64,
    xd8: u64,
    xds: u64,
    cta_w_buf: u64,
    work_ctr: u64,
    d: i32,
    i: i32,
    slots: i32,
    experts: i32,
    skip_id: i32,
    shared_input: i32,
    act_mode: i32,
    limit: f32,

    comptime {
        std.debug.assert(@sizeOf(MoeGuEpArgsC) == 160);
    }
};

pub const MoeDownEpArgsC = extern struct {
    xd8: u64,
    xds: u64,
    td: u64,
    suh_d: u64,
    svh_d: u64,
    items: u64,
    members: u64,
    exp_first: u64,
    exp_count: u64,
    y_f32: u64,
    cta_w_buf: u64,
    work_ctr: u64,
    i: i32,
    d: i32,
    experts: i32,
    skip_id: i32,
    y16: i32,
    _pad: i32 = 0,

    comptime {
        std.debug.assert(@sizeOf(MoeDownEpArgsC) == 120);
    }
};

pub const MoeGuMx8ArgsC = extern struct {
    x8: u64,
    x_sf: u64,
    tg: u64,
    tu: u64,
    suh_g: u64,
    suh_u: u64,
    svh_g: u64,
    svh_u: u64,
    items: u64,
    members: u64,
    exp_first: u64,
    exp_count: u64,
    xd8: u64,
    xds_sf: u64,
    cta_w_buf: u64,
    work_ctr: u64,
    d: i32,
    i: i32,
    slots: i32,
    experts: i32,
    skip_id: i32,
    shared_input: i32,
    act_mode: i32,
    limit: f32,

    comptime {
        std.debug.assert(@sizeOf(MoeGuMx8ArgsC) == 160);
    }
};

pub const MoeDownMx8ArgsC = extern struct {
    xd8: u64,
    xds_sf: u64,
    td: u64,
    suh_d: u64,
    svh_d: u64,
    items: u64,
    members: u64,
    exp_first: u64,
    exp_count: u64,
    y_f32: u64,
    cta_w_buf: u64,
    work_ctr: u64,
    i: i32,
    d: i32,
    experts: i32,
    skip_id: i32,
    y16: i32,
    _pad: i32 = 0,

    comptime {
        std.debug.assert(@sizeOf(MoeDownMx8ArgsC) == 120);
    }
};

pub const MoeMx8ScratchLayout = struct {
    x8_off: usize,
    x_sf_off: usize,
    xd8_off: usize,
    xds_sf_off: usize,
    exp_first_off: usize,
    exp_count_off: usize,
    work_ctr_off: usize,
    cta_w_off: usize,
    cta_w_bytes: usize,
    total_bytes: usize,

    pub fn guTpu(dims: usize, width: usize) usize {
        return if (dims <= 2048 and (width / 128) >= 2) 2 else 1;
    }

    pub fn guSlotBytes(dims: usize, width: usize) usize {
        const tpu = guTpu(dims, width);
        return align256(2 * tpu * 128 * dims + 2 * tpu * 128 * (dims / 32));
    }

    pub fn dnSlotBytes(width: usize) usize {
        if (width == 512) return 0; // I==512 keeps W_d 100% SMEM-pinned (0 cta_wd global buffer)
        return align256(128 * width + 128 * (width / 32));
    }

    pub fn ctaSlotBytes(dims: usize, width: usize) usize {
        return @max(guSlotBytes(dims, width), dnSlotBytes(width));
    }

    pub fn compute(max_m: usize, slots: usize, dims: usize, width: usize, ctas: usize) MoeMx8ScratchLayout {
        const pairs = max_m * slots;
        var off: usize = 0;
        const x8_off = off;
        off += align256(max_m * dims);
        const x_sf_off = off;
        off += align256(max_m * (dims / 32));
        const xd8_off = off;
        off += align256(pairs * width);
        const xds_sf_off = off;
        off += align256(pairs * (width / 32));
        const exp_first_off = off;
        off += align256(grouped.max_experts * 4);
        const exp_count_off = off;
        off += align256(grouped.max_experts * 4);
        const work_ctr_off = off;
        off += align256(2 * 4);
        const cta_w_off = off;
        const cta_w_bytes = align256(ctas * ctaSlotBytes(dims, width));
        off += cta_w_bytes;
        return .{
            .x8_off = x8_off,
            .x_sf_off = x_sf_off,
            .xd8_off = xd8_off,
            .xds_sf_off = xds_sf_off,
            .exp_first_off = exp_first_off,
            .exp_count_off = exp_count_off,
            .work_ctr_off = work_ctr_off,
            .cta_w_off = cta_w_off,
            .cta_w_bytes = cta_w_bytes,
            .total_bytes = off,
        };
    }
};

pub const MoeEpScratchLayout = struct {
    x8_off: usize,
    xs_off: usize,
    xd8_off: usize,
    xds_off: usize,
    exp_first_off: usize,
    exp_count_off: usize,
    work_ctr_off: usize,
    cta_w_off: usize,
    cta_w_bytes: usize,
    total_bytes: usize,

    pub fn ctaSlotBytes(dims: usize, width: usize) usize {
        return @max(2 * 128 * dims, 128 * width);
    }

    pub fn compute(max_m: usize, slots: usize, dims: usize, width: usize, ctas: usize) MoeEpScratchLayout {
        const pairs = max_m * slots;
        const nblks = (width + 127) / 128;
        var off: usize = 0;
        const x8_off = off;
        off += align256(max_m * dims);
        const xs_off = off;
        off += align256(max_m * 4);
        const xd8_off = off;
        off += align256(pairs * width);
        const xds_off = off;
        off += align256(pairs * nblks * 4);
        const exp_first_off = off;
        off += align256(grouped.max_experts * 4);
        const exp_count_off = off;
        off += align256(grouped.max_experts * 4);
        const work_ctr_off = off;
        off += align256(2 * 4);
        const cta_w_off = off;
        const cta_w_bytes = align256(ctas * ctaSlotBytes(dims, width));
        off += cta_w_bytes;
        return .{
            .x8_off = x8_off,
            .xs_off = xs_off,
            .xd8_off = xd8_off,
            .xds_off = xds_off,
            .exp_first_off = exp_first_off,
            .exp_count_off = exp_count_off,
            .work_ctr_off = work_ctr_off,
            .cta_w_off = cta_w_off,
            .cta_w_bytes = cta_w_bytes,
            .total_bytes = off,
        };
    }
};

pub const MoeScratchLayout = struct {
    xg8_off: usize,
    xu8_off: usize,
    xgs_off: usize,
    xus_off: usize,
    xd8_off: usize,
    xds_off: usize,
    total_bytes: usize,

    pub fn compute(max_m: usize, slots: usize, dims: usize, width: usize) MoeScratchLayout {
        const pairs = max_m * slots;
        const nblks = (width + 127) / 128;
        var off: usize = 0;
        const xg8_off = off;
        off += align256(pairs * dims);
        const xu8_off = off;
        off += align256(pairs * dims);
        const xgs_off = off;
        off += align256(pairs * 4);
        const xus_off = off;
        off += align256(pairs * 4);
        const xd8_off = off;
        off += align256(pairs * width);
        const xds_off = off;
        off += align256(pairs * nblks * 4);
        var total = off;
        if (max_m >= ep_min_rows and dims <= ep_max_dims and width <= ep_max_width) {
            const ep_lay = MoeEpScratchLayout.compute(max_m, slots, dims, width, ep_default_ctas);
            const mx8_lay = MoeMx8ScratchLayout.compute(max_m, slots, dims, width, mx8_default_ctas);
            total = @max(total, @max(ep_lay.total_bytes, mx8_lay.total_bytes));
        }
        return .{
            .xg8_off = xg8_off,
            .xu8_off = xu8_off,
            .xgs_off = xgs_off,
            .xus_off = xus_off,
            .xd8_off = xd8_off,
            .xds_off = xds_off,
            .total_bytes = total,
        };
    }
};

const c_stdio = struct {
    const FILE = opaque {};
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fclose(stream: *FILE) c_int;
};

fn externalFatbinExists(dir: []const u8, name: []const u8) bool {
    var path_buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}.fatbin", .{ dir, name }) catch return false;
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(path_buf[0..path.len :0].ptr);
    const fp = c_stdio.fopen(path_z, "rb") orelse return false;
    _ = c_stdio.fclose(fp);
    return true;
}

pub const EpKernels = struct {
    quant_x: Function,
    expert_spans: Function,
    moe_gu_ep: [moe_widths.len]Function,
    moe_down_ep: [moe_widths.len]Function,
};

pub const Mx8EpKernels = struct {
    quant_x_mx8: Function,
    expert_spans: Function,
    moe_gu_mx8: [moe_widths.len]Function,
    moe_down_mx8: [moe_widths.len]Function,
};

pub const Prefill = struct {
    mod: Module,
    rot_in: Function,
    dense: [dense_widths.len]Function,
    moe_rot: Function,
    moe_gu: [moe_widths.len]Function,
    moe_down: [moe_widths.len]Function,
    dequant_bf16: Function,
    ep: ?EpKernels,
    mx8_ep: ?Mx8EpKernels,
    sms: usize,

    pub const min_dense_rows: usize = default_min_rows;
    pub const min_moe_rows: usize = default_min_rows;

    pub fn minDenseRows() usize {
        return parseMinRows(envValue(min_m_env));
    }

    pub fn minMoeRows() usize {
        return parseMinRows(envValue(min_m_env));
    }

    /// Loads `thor_exl3_prefill.fatbin` on Jetson AGX Thor (`sm_110`).
    /// Honors `TF_THOR_EXL3_PREFILL=0` -> `null`, loads via `TF_THOR_FATBIN_DIR` (or embedded if present),
    /// and returns `null` gracefully if the device is not cc 11.0 or the fatbin is absent.
    pub fn load(d: *const Driver) !?Prefill {
        if (!enabled(envValue(env))) return null;
        const cc = d.currentCapability() catch (d.capability(0) catch return null);
        if (cc != capability) return null;

        var mod = blk: {
            if (envValue("TF_THOR_FATBIN_DIR")) |dir| {
                if (dir.len > 0 and externalFatbinExists(dir, fatbin_name)) {
                    break :blk Module.loadExternal(d, fatbin_name, null) catch return null;
                }
            }
            if (comptime @hasDecl(kernels, "thor_exl3_prefill")) {
                if (kernels.available and kernels.thor_exl3_prefill.len > 0) {
                    break :blk Module.load(d, kernels.thor_exl3_prefill) catch return null;
                }
            }
            return null;
        };
        errdefer mod.unload();

        const rot_in = try mod.function("tf_thor_exl3_rot_in_fp8");
        var dense: [dense_widths.len]Function = undefined;
        for (dense_symbols, dense_widths, 0..) |sym, k2, idx| {
            dense[idx] = try mod.function(sym);
            try dense[idx].allowDynamicShared(denseSmemBytes(k2));
        }

        const moe_rot = try mod.function("tf_thor_exl3_moe_rot_fp8");
        var moe_gu: [moe_widths.len]Function = undefined;
        var moe_down: [moe_widths.len]Function = undefined;
        for (moe_gu_symbols, moe_down_symbols, moe_widths, 0..) |gu_sym, dn_sym, k2, idx| {
            moe_gu[idx] = try mod.function(gu_sym);
            try moe_gu[idx].allowDynamicShared(moeGuSmemBytes(k2));
            moe_down[idx] = try mod.function(dn_sym);
            try moe_down[idx].allowDynamicShared(moeDownSmemBytes(k2));
        }

        const dequant_bf16 = try mod.function("tf_thor_exl3_dequant_bf16");
        try dequant_bf16.allowDynamicShared(dequant_smem_bytes);

        const ep: ?EpKernels = ep_blk: {
            const quant_x = mod.function("tf_thor_exl3_quant_x_e4m3") catch break :ep_blk null;
            const expert_spans = mod.function("tf_thor_exl3_expert_spans") catch break :ep_blk null;
            var moe_gu_ep: [moe_widths.len]Function = undefined;
            var moe_down_ep: [moe_widths.len]Function = undefined;
            const gu_ep_smem = moeGuEpSmemBytes();
            const dn_ep_smem_max = moeDownEpSmemBytes(ep_max_width);
            for (moe_gu_ep_symbols, moe_down_ep_symbols, 0..) |gu_sym, dn_sym, idx| {
                moe_gu_ep[idx] = mod.function(gu_sym) catch break :ep_blk null;
                moe_gu_ep[idx].allowDynamicShared(gu_ep_smem) catch break :ep_blk null;
                moe_gu_ep[idx].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                moe_down_ep[idx] = mod.function(dn_sym) catch break :ep_blk null;
                moe_down_ep[idx].allowDynamicShared(dn_ep_smem_max) catch break :ep_blk null;
                moe_down_ep[idx].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
            }
            break :ep_blk .{
                .quant_x = quant_x,
                .expert_spans = expert_spans,
                .moe_gu_ep = moe_gu_ep,
                .moe_down_ep = moe_down_ep,
            };
        };

        const mx8_ep: ?Mx8EpKernels = mx8_blk: {
            const quant_x_mx8 = mod.function("tf_thor_exl3_quant_x_mxfp8") catch break :mx8_blk null;
            const expert_spans = mod.function("tf_thor_exl3_expert_spans") catch break :mx8_blk null;
            var moe_gu_mx8: [moe_widths.len]Function = undefined;
            var moe_down_mx8: [moe_widths.len]Function = undefined;
            const gu_mx8_smem = moeGuMx8SmemBytes();
            const dn_mx8_smem = moeDownMx8SmemBytes();
            for (moe_gu_mx8_symbols, moe_down_mx8_symbols, 0..) |gu_sym, dn_sym, idx| {
                moe_gu_mx8[idx] = mod.function(gu_sym) catch break :mx8_blk null;
                moe_gu_mx8[idx].allowDynamicShared(gu_mx8_smem) catch break :mx8_blk null;
                moe_gu_mx8[idx].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                moe_down_mx8[idx] = mod.function(dn_sym) catch break :mx8_blk null;
                moe_down_mx8[idx].allowDynamicShared(dn_mx8_smem) catch break :mx8_blk null;
                moe_down_mx8[idx].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
            }
            break :mx8_blk .{
                .quant_x_mx8 = quant_x_mx8,
                .expert_spans = expert_spans,
                .moe_gu_mx8 = moe_gu_mx8,
                .moe_down_mx8 = moe_down_mx8,
            };
        };

        var sms_i: c_int = 20;
        var dev: abi.Device = 0;
        if (d.api.cuCtxGetDevice(&dev) == abi.success or d.api.cuDeviceGet(&dev, 0) == abi.success) {
            _ = d.api.cuDeviceGetAttribute(&sms_i, .multiprocessor_count, dev);
        }
        const sms: usize = if (sms_i > 0) @intCast(sms_i) else 20;

        return .{
            .mod = mod,
            .rot_in = rot_in,
            .dense = dense,
            .moe_rot = moe_rot,
            .moe_gu = moe_gu,
            .moe_down = moe_down,
            .dequant_bf16 = dequant_bf16,
            .ep = ep,
            .mx8_ep = mx8_ep,
            .sms = sms,
        };
    }

    pub fn unload(self: *Prefill) void {
        self.mod.unload();
        self.* = undefined;
    }

    /// Device scratch bytes required by `matmulDense` (`xh8 [max_m, max_k]` E4M3 + `xs [max_m]` FP32, 256B aligned).
    pub fn scratchBytesDense(max_m: usize, max_k: usize) usize {
        return align256(max_m * max_k) + align256(max_m * 4);
    }

    /// Device scratch bytes required by `runMoe` (worst-case non-shared-input `xg8/xu8/xgs/xus/xd8/xds`, 256B aligned).
    pub fn scratchBytesMoe(max_m: usize, slots: usize, dims: usize, width: usize) usize {
        return MoeScratchLayout.compute(max_m, slots, dims, width).total_bytes;
    }

    pub fn supportsDense(w: exl3.Weight, m: usize) bool {
        if (m < Prefill.minDenseRows()) return false;
        return supportsDequant(w);
    }

    pub fn supportsDequant(w: exl3.Weight) bool {
        if (w.codebook != .mul1) return false;
        if (denseWidthIndex(w.halves) == null) return false;
        if (w.k == 0 or (w.k % 128) != 0) return false;
        if (w.n == 0 or (w.n % 128) != 0) return false;
        return true;
    }

    /// GPU load-time lossless EXL3 `mul1` -> `[w.n, w.k]` row-major BF16 dequant (for `Head1b`).
    pub fn dequantToBf16(
        self: *const Prefill,
        s: Stream,
        w: exl3.Weight,
        out_bf16: u64,
    ) !void {
        if (!supportsDequant(w) or out_bf16 == 0) return error.Exl3Shape;
        var a: launch_.Args = .{};
        a.add(DequantBf16ArgsC{
            .t = w.trellis,
            .stride_k = @intCast(w.stride_k),
            .stride_nb = @intCast(w.stride_nb),
            .suh = w.suh,
            .svh = w.svh,
            .out = out_bf16,
            .k = @intCast(w.k),
            .n = @intCast(w.n),
            .k2 = @intCast(w.halves),
        });
        try launch_.launch(self.dequant_bf16, .{
            .grid = .{ .x = @intCast(w.k / 128), .y = @intCast(w.n / 128), .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .shared = dequant_smem_bytes,
        }, s, &a);
    }

    pub fn matmulDense(
        self: *const Prefill,
        s: Stream,
        w: exl3.Weight,
        x: u64,
        x_ld: usize,
        m: usize,
        y: u64,
        y_ld: usize,
        y_f32: bool,
        scratch: u64,
    ) !void {
        if (!supportsDense(w, m) or scratch == 0 or x_ld < w.k or y_ld < w.n) return error.Exl3Shape;
        const w_idx = denseWidthIndex(w.halves) orelse return error.UnsupportedExl3Width;
        const k: usize = w.k;
        const n: usize = w.n;
        const xh8 = scratch;
        const xs = scratch + align256(m * k);

        // 1. Fused x * suh -> fwht128 * HAD_SCALE -> k16-permuted E4M3 xh8 + FP32 row scales xs.
        {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(w.suh);
            r.add(xh8);
            r.add(xs);
            r.add(@as(i32, @intCast(m)));
            r.add(@as(i32, @intCast(k)));
            r.add(@as(i32, @intCast(x_ld)));
            try launch_.launch(self.rot_in, .{
                .grid = .{ .x = @intCast(m), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &r);
        }

        // 2. Persistent 2-CTA/SM tcgen05 FP8 GEMM (BM=256, 3-stage overlapped cp_wait<1>, group=16 L2 swizzle).
        const total_tiles: usize = ((m + dense_tile_m - 1) / dense_tile_m) * (n / 128);
        const max_ctas: usize = @max(self.sms * 2, 1);
        const grid_x: u32 = @intCast(@min(total_tiles, max_ctas));
        const group: i32 = if (k >= 8192) 8 else 16;
        var a: launch_.Args = .{};
        a.add(DenseArgsC{
            .xh8 = xh8,
            .xs = xs,
            .t = w.trellis,
            .stride_k = @intCast(w.stride_k),
            .stride_nb = @intCast(w.stride_nb),
            .svh = w.svh,
            .bias = w.bias,
            .y = y,
            .m = @intCast(m),
            .k = @intCast(k),
            .n = @intCast(n),
            .y_ld = @intCast(y_ld),
            .y_f32 = if (y_f32) 1 else 0,
            .group = group,
        });
        try launch_.launch(self.dense[w_idx], .{
            .grid = .{ .x = grid_x, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .shared = denseSmemBytes(w.halves),
        }, s, &a);
    }

    pub fn supportsMoeEpWithFlag(l: exl3_experts.Layer, m: usize, ep_on: bool) bool {
        if (!ep_on or m < ep_min_rows) return false;
        if (l.codebook != .mul1 or l.gu_stride != 0) return false;
        if (l.experts == 0 or l.experts > grouped.max_experts) return false;
        if (l.dims == 0 or (l.dims % 128) != 0 or l.dims > ep_max_dims) return false;
        if (l.width == 0 or (l.width % 128) != 0 or l.width > ep_max_width) return false;
        if (l.act_mode != 0 and l.act_mode != 1) return false;
        const w = moeWidths(l);
        return moeWidthIndex(w.gu) != null and moeWidthIndex(w.d) != null;
    }

    pub fn supportsMoeEp(l: exl3_experts.Layer, m: usize) bool {
        return supportsMoeEpWithFlag(l, m, moeEpEnabled());
    }

    pub fn supportsMoe(l: exl3_experts.Layer, m: usize) bool {
        if (m < Prefill.minMoeRows()) return false;
        if (l.codebook != .mul1) return false;
        if (l.gu_stride != 0) return false;
        if (l.experts == 0 or l.experts > grouped.max_experts) return false;
        if (l.dims == 0 or (l.dims % 128) != 0) return false;
        if (l.width == 0 or (l.width % 128) != 0) return false;
        if (l.act_mode != 0 and l.act_mode != 1) return false;
        const w = moeWidths(l);
        const gu_ok = (moeWidthIndex(w.gu) != null) or (builtMixedMoe(l.mixed_gu) and l.gate_k2 != 0);
        const d_ok = (moeWidthIndex(w.d) != null) or (builtMixedMoe(l.mixed_d) and l.down_k2 != 0);
        return gu_ok and d_ok;
    }

    pub fn runMoe(
        self: *const Prefill,
        s: Stream,
        router: grouped.Router,
        plan: grouped.Plan,
        l: exl3_experts.Layer,
        x: u64,
        x_stride: usize,
        picks: u64,
        m: usize,
        slots: usize,
        skip_id: usize,
        y: u64,
        scratch: u64,
        y16: bool,
    ) !void {
        if (!supportsMoe(l, m) or slots == 0 or slots > 32 or x_stride < l.dims or scratch == 0) {
            return error.Exl3Shape;
        }
        const pairs = m * slots;
        const lay = MoeScratchLayout.compute(m, slots, l.dims, l.width);
        const xg8 = scratch + lay.xg8_off;
        const xu8 = if (l.shared_input) xg8 else scratch + lay.xu8_off;
        const xgs = scratch + lay.xgs_off;
        const xus = if (l.shared_input) xgs else scratch + lay.xus_off;
        const xd8 = scratch + lay.xd8_off;
        const xds = scratch + lay.xds_off;

        // Route experts [0..l.experts) into 128-pair items (skip_id >= l.experts is excluded automatically).
        const skip_i32: i32 = if (skip_id <= std.math.maxInt(i32)) @intCast(skip_id) else -1;
        try router.route(s, picks, pairs, l.experts, moe_tile, plan);
        const max_items = grouped.maxItems(pairs, l.experts, moe_tile);
        const max_ctas: usize = @max(self.sms * 2, 1);
        const w = moeWidths(l);

        const ep_mode = moeEpMode();

        // Iter-4 OCP MXFP8 gs=32 UE8M0 Expert-Persistent path (TF_THOR_EXL3_MOE_EP=2 default, m >= 256).
        if (ep_mode == .ep_mxfp8) {
            if (self.mx8_ep) |mx8_k| {
                if (supportsMoeEpWithFlag(l, m, true)) {
                    const mx8_hdr = MoeMx8ScratchLayout.compute(m, slots, l.dims, l.width, 0);
                    if (lay.total_bytes > mx8_hdr.cta_w_off) {
                        const max_ctas_1sm: usize = @max(self.sms, 1);
                        const avail_w = lay.total_bytes - mx8_hdr.cta_w_off;
                        const gu_slot_bytes = MoeMx8ScratchLayout.guSlotBytes(l.dims, l.width);
                        const dn_slot_bytes = MoeMx8ScratchLayout.dnSlotBytes(l.width);
                        const gu_cap_ctas = @min(max_ctas_1sm, avail_w / gu_slot_bytes);
                        const dn_cap_ctas = if (dn_slot_bytes == 0) max_ctas_1sm else @min(max_ctas_1sm, avail_w / dn_slot_bytes);
                        const gu_w_idx = moeWidthIndex(w.gu);
                        const dn_w_idx = moeWidthIndex(w.d);
                        if (gu_cap_ctas >= 1 and dn_cap_ctas >= 1 and gu_w_idx != null and dn_w_idx != null) {
                            const x8 = scratch + mx8_hdr.x8_off;
                            const x_sf = scratch + mx8_hdr.x_sf_off;
                            const mx_xd8 = scratch + mx8_hdr.xd8_off;
                            const mx_xds_sf = scratch + mx8_hdr.xds_sf_off;
                            const exp_first = scratch + mx8_hdr.exp_first_off;
                            const exp_count = scratch + mx8_hdr.exp_count_off;
                            const work_ctr = scratch + mx8_hdr.work_ctr_off;
                            const cta_w_buf = scratch + mx8_hdr.cta_w_off;

                            // 1. Spatial BF16 x [M, D] -> OCP MXFP8 gs=32 x8 [M, D] + UE8M0 x_sf [M, D/32].
                            {
                                var q: launch_.Args = .{};
                                q.add(x);
                                q.add(x8);
                                q.add(x_sf);
                                q.add(@as(i32, @intCast(m)));
                                q.add(@as(i32, @intCast(l.dims)));
                                q.add(@as(i32, @intCast(x_stride)));
                                try launch_.launch(mx8_k.quant_x_mx8, .{
                                    .grid = .{ .x = @intCast(m), .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                }, s, &q);
                            }

                            // 2. Contiguous expert item spans [exp_first, exp_count] & reset work_ctr[0..1].
                            {
                                var sp: launch_.Args = .{};
                                sp.add(plan.items);
                                sp.add(plan.counts);
                                sp.add(exp_first);
                                sp.add(exp_count);
                                sp.add(work_ctr);
                                sp.add(@as(i32, @intCast(l.experts)));
                                sp.add(skip_i32);
                                try launch_.launch(mx8_k.expert_spans, .{
                                    .grid = .{ .x = 1, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                }, s, &sp);
                            }

                            // 3. Expert-Persistent MXFP8 Gate+Up (1 CTA/SM, TPU=2 for D<=2048, N=112, H_128 resident).
                            {
                                const nblks_i = l.width / 128;
                                const gu_tpu = MoeMx8ScratchLayout.guTpu(l.dims, l.width);
                                const gu_units = l.experts * ((nblks_i + gu_tpu - 1) / gu_tpu);
                                const gu_grid_x: u32 = @intCast(@max(@min(gu_units, gu_cap_ctas), 1));
                                var a: launch_.Args = .{};
                                a.add(MoeGuMx8ArgsC{
                                    .x8 = x8,
                                    .x_sf = x_sf,
                                    .tg = l.gate,
                                    .tu = l.up,
                                    .suh_g = l.suh_g,
                                    .suh_u = l.suh_u,
                                    .svh_g = l.svh_g,
                                    .svh_u = l.svh_u,
                                    .items = plan.items,
                                    .members = plan.members,
                                    .exp_first = exp_first,
                                    .exp_count = exp_count,
                                    .xd8 = mx_xd8,
                                    .xds_sf = mx_xds_sf,
                                    .cta_w_buf = cta_w_buf,
                                    .work_ctr = work_ctr,
                                    .d = @intCast(l.dims),
                                    .i = @intCast(l.width),
                                    .slots = @intCast(slots),
                                    .experts = @intCast(l.experts),
                                    .skip_id = skip_i32,
                                    .shared_input = if (l.shared_input) 1 else 0,
                                    .act_mode = l.act_mode,
                                    .limit = l.limit,
                                });
                                try launch_.launch(mx8_k.moe_gu_mx8[gu_w_idx.?], .{
                                    .grid = .{ .x = gu_grid_x, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                    .shared = moeGuMx8SmemBytes(),
                                }, s, &a);
                            }

                            // 4. Expert-Persistent MXFP8 Down (1 CTA/SM, I==512 TPU=2 SMEM-pinned W_d, full N=128).
                            {
                                const nblks_d = l.dims / 128;
                                const dn_tpu: usize = if (l.width == 512 and nblks_d >= 2) 2 else 1;
                                const dn_units = l.experts * ((nblks_d + dn_tpu - 1) / dn_tpu);
                                const dn_grid_x: u32 = @intCast(@max(@min(dn_units, dn_cap_ctas), 1));
                                var a: launch_.Args = .{};
                                a.add(MoeDownMx8ArgsC{
                                    .xd8 = mx_xd8,
                                    .xds_sf = mx_xds_sf,
                                    .td = l.down,
                                    .suh_d = l.suh_d,
                                    .svh_d = l.svh_d,
                                    .items = plan.items,
                                    .members = plan.members,
                                    .exp_first = exp_first,
                                    .exp_count = exp_count,
                                    .y_f32 = y,
                                    .cta_w_buf = cta_w_buf,
                                    .work_ctr = work_ctr + 4,
                                    .i = @intCast(l.width),
                                    .d = @intCast(l.dims),
                                    .experts = @intCast(l.experts),
                                    .skip_id = skip_i32,
                                    .y16 = if (y16) 1 else 0,
                                });
                                try launch_.launch(mx8_k.moe_down_mx8[dn_w_idx.?], .{
                                    .grid = .{ .x = dn_grid_x, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                    .shared = moeDownMx8SmemBytes(),
                                }, s, &a);
                            }
                            return;
                        }
                    }
                }
            }
        }

        // Iter-3 Expert-Persistent Spatial Dequant-Once Pure-tcgen05 fallback (TF_THOR_EXL3_MOE_EP=1, or missing mx8_ep).
        if (ep_mode != .off) {
            if (self.ep) |ep_k| {
                if (supportsMoeEpWithFlag(l, m, true)) {
                    const ep_hdr = MoeEpScratchLayout.compute(m, slots, l.dims, l.width, 0);
                    if (lay.total_bytes > ep_hdr.cta_w_off) {
                        const avail_w = lay.total_bytes - ep_hdr.cta_w_off;
                        const gu_slot_bytes = 2 * 128 * l.dims;
                        const dn_slot_bytes = 128 * l.width;
                        const gu_cap_ctas = @min(max_ctas, avail_w / gu_slot_bytes);
                        const dn_cap_ctas = @min(max_ctas, avail_w / dn_slot_bytes);
                        const gu_w_idx = moeWidthIndex(w.gu);
                        const dn_w_idx = moeWidthIndex(w.d);
                        if (gu_cap_ctas >= 1 and dn_cap_ctas >= 1 and gu_w_idx != null and dn_w_idx != null) {
                            const x8 = scratch + ep_hdr.x8_off;
                            const xs = scratch + ep_hdr.xs_off;
                            const ep_xd8 = scratch + ep_hdr.xd8_off;
                            const ep_xds = scratch + ep_hdr.xds_off;
                            const exp_first = scratch + ep_hdr.exp_first_off;
                            const exp_count = scratch + ep_hdr.exp_count_off;
                            const work_ctr = scratch + ep_hdr.work_ctr_off;
                            const cta_w_buf = scratch + ep_hdr.cta_w_off;

                            // 1. Spatial BF16 x [M, D] -> contiguous row-major E4M3 x8 [M, D] + FP32 xs [M] (0 fwht, 0 suh).
                            {
                                var q: launch_.Args = .{};
                                q.add(x);
                                q.add(x8);
                                q.add(xs);
                                q.add(@as(i32, @intCast(m)));
                                q.add(@as(i32, @intCast(l.dims)));
                                q.add(@as(i32, @intCast(x_stride)));
                                try launch_.launch(ep_k.quant_x, .{
                                    .grid = .{ .x = @intCast(m), .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                }, s, &q);
                            }

                            // 2. Compute contiguous expert item spans [exp_first, exp_count] & reset work_ctr[0..1].
                            {
                                var sp: launch_.Args = .{};
                                sp.add(plan.items);
                                sp.add(plan.counts);
                                sp.add(exp_first);
                                sp.add(exp_count);
                                sp.add(work_ctr);
                                sp.add(@as(i32, @intCast(l.experts)));
                                sp.add(skip_i32);
                                try launch_.launch(ep_k.expert_spans, .{
                                    .grid = .{ .x = 1, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                }, s, &sp);
                            }

                            // 3. Expert-Persistent Gate+Up: dequant ONCE per (e, cb) -> L2-hot E4M3 -> pure tcgen05.
                            {
                                const gu_units = l.experts * (l.width / 128);
                                const gu_grid_x: u32 = @intCast(@max(@min(gu_units, gu_cap_ctas), 1));
                                var a: launch_.Args = .{};
                                a.add(MoeGuEpArgsC{
                                    .x8 = x8,
                                    .xs = xs,
                                    .tg = l.gate,
                                    .tu = l.up,
                                    .suh_g = l.suh_g,
                                    .suh_u = l.suh_u,
                                    .svh_g = l.svh_g,
                                    .svh_u = l.svh_u,
                                    .items = plan.items,
                                    .members = plan.members,
                                    .exp_first = exp_first,
                                    .exp_count = exp_count,
                                    .xd8 = ep_xd8,
                                    .xds = ep_xds,
                                    .cta_w_buf = cta_w_buf,
                                    .work_ctr = work_ctr,
                                    .d = @intCast(l.dims),
                                    .i = @intCast(l.width),
                                    .slots = @intCast(slots),
                                    .experts = @intCast(l.experts),
                                    .skip_id = skip_i32,
                                    .shared_input = if (l.shared_input) 1 else 0,
                                    .act_mode = l.act_mode,
                                    .limit = l.limit,
                                });
                                try launch_.launch(ep_k.moe_gu_ep[gu_w_idx.?], .{
                                    .grid = .{ .x = gu_grid_x, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                    .shared = moeGuEpSmemBytes(),
                                }, s, &a);
                            }

                            // 4. Expert-Persistent Down: dequant ONCE w/ exact per-(bk, n) ws_d -> L2-hot -> pure tcgen05.
                            {
                                const dn_units = l.experts * (l.dims / 128);
                                const dn_grid_x: u32 = @intCast(@max(@min(dn_units, dn_cap_ctas), 1));
                                var a: launch_.Args = .{};
                                a.add(MoeDownEpArgsC{
                                    .xd8 = ep_xd8,
                                    .xds = ep_xds,
                                    .td = l.down,
                                    .suh_d = l.suh_d,
                                    .svh_d = l.svh_d,
                                    .items = plan.items,
                                    .members = plan.members,
                                    .exp_first = exp_first,
                                    .exp_count = exp_count,
                                    .y_f32 = y,
                                    .cta_w_buf = cta_w_buf,
                                    .work_ctr = work_ctr + 4,
                                    .i = @intCast(l.width),
                                    .d = @intCast(l.dims),
                                    .experts = @intCast(l.experts),
                                    .skip_id = skip_i32,
                                    .y16 = if (y16) 1 else 0,
                                });
                                try launch_.launch(ep_k.moe_down_ep[dn_w_idx.?], .{
                                    .grid = .{ .x = dn_grid_x, .y = 1, .z = 1 },
                                    .block = .{ .x = 256, .y = 1, .z = 1 },
                                    .shared = moeDownEpSmemBytes(l.width),
                                }, s, &a);
                            }
                            return;
                        }
                    }
                }
            }
        }

        // 1. Plan-grouped rotate BF16 inputs -> contiguous k16-permuted E4M3 xg8/xu8 + FP32 xgs/xus.
        {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(@as(i32, @intCast(x_stride)));
            r.add(plan.items);
            r.add(plan.counts);
            r.add(plan.members);
            r.add(l.suh_g);
            r.add(l.suh_u);
            r.add(xg8);
            r.add(xu8);
            r.add(xgs);
            r.add(xus);
            r.add(@as(i32, @intCast(m)));
            r.add(@as(i32, @intCast(l.dims)));
            r.add(@as(i32, @intCast(slots)));
            r.add(@as(i32, @intCast(l.experts)));
            r.add(skip_i32);
            r.add(@as(i32, if (l.shared_input) 1 else 0));
            const rot_grid: launch_.Dim3 = if (l.shared_input)
                .{ .x = @intCast(m), .y = 1, .z = 1 }
            else
                .{ .x = 4, .y = @intCast(@max(max_items, 1)), .z = 1 };
            try launch_.launch(self.moe_rot, .{
                .grid = rot_grid,
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .shared = moeRotSmemBytes(l.dims, l.shared_input),
            }, s, &r);
        }

        // 2. Gate+Up persistent 2-CTA/SM tcgen05 FP8 (TPM=128) + SwiGLU + fused down input rotation -> xd8 + xds.
        const gu_units = max_items * (l.width / 128);
        const gu_grid_x: u32 = @intCast(@max(@min(gu_units, max_ctas), 1));
        if (moeWidthIndex(w.gu)) |idx| {
            var a: launch_.Args = .{};
            a.add(MoeGuArgsC{
                .xg8 = xg8,
                .xu8 = xu8,
                .xgs = xgs,
                .xus = xus,
                .tg = l.gate,
                .tu = l.up,
                .items = plan.items,
                .counts = plan.counts,
                .members = plan.members,
                .svh_g = l.svh_g,
                .svh_u = l.svh_u,
                .suh_d = l.suh_d,
                .xd8 = xd8,
                .xds = xds,
                .expert_k2 = 0,
                .d = @intCast(l.dims),
                .i = @intCast(l.width),
                .slots = @intCast(slots),
                .experts = @intCast(l.experts),
                .skip_id = skip_i32,
                .shared_input = if (l.shared_input) 1 else 0,
                .act_mode = l.act_mode,
                .limit = l.limit,
            });
            try launch_.launch(self.moe_gu[idx], .{
                .grid = .{ .x = gu_grid_x, .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .shared = moeGuSmemBytes(w.gu),
            }, s, &a);
        } else {
            for (moe_widths, 0..) |k2, idx| {
                if ((l.mixed_gu & (@as(u32, 1) << @as(u5, @intCast(k2)))) == 0) continue;
                var a: launch_.Args = .{};
                a.add(MoeGuArgsC{
                    .xg8 = xg8,
                    .xu8 = xu8,
                    .xgs = xgs,
                    .xus = xus,
                    .tg = l.gate,
                    .tu = l.up,
                    .items = plan.items,
                    .counts = plan.counts,
                    .members = plan.members,
                    .svh_g = l.svh_g,
                    .svh_u = l.svh_u,
                    .suh_d = l.suh_d,
                    .xd8 = xd8,
                    .xds = xds,
                    .expert_k2 = l.gate_k2,
                    .d = @intCast(l.dims),
                    .i = @intCast(l.width),
                    .slots = @intCast(slots),
                    .experts = @intCast(l.experts),
                    .skip_id = skip_i32,
                    .shared_input = if (l.shared_input) 1 else 0,
                    .act_mode = l.act_mode,
                    .limit = l.limit,
                });
                try launch_.launch(self.moe_gu[idx], .{
                    .grid = .{ .x = gu_grid_x, .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = moeGuSmemBytes(k2),
                }, s, &a);
            }
        }

        // 3. Down persistent 2-CTA/SM tcgen05 FP8 (TPM=128, double-buffered TMEM) -> FP32 or V_Y16 BF16 y [pairs, D].
        const dn_units = max_items * (l.dims / 128);
        const dn_grid_x: u32 = @intCast(@max(@min(dn_units, max_ctas), 1));
        const y16_i32: i32 = if (y16) 1 else 0;
        if (moeWidthIndex(w.d)) |idx| {
            var a: launch_.Args = .{};
            a.add(MoeDownArgsC{
                .xd8 = xd8,
                .xds = xds,
                .td = l.down,
                .items = plan.items,
                .counts = plan.counts,
                .members = plan.members,
                .svh_d = l.svh_d,
                .y_f32 = y,
                .expert_k2 = 0,
                .i = @intCast(l.width),
                .d = @intCast(l.dims),
                .experts = @intCast(l.experts),
                .skip_id = skip_i32,
                .y16 = y16_i32,
            });
            try launch_.launch(self.moe_down[idx], .{
                .grid = .{ .x = dn_grid_x, .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .shared = moeDownSmemBytes(w.d),
            }, s, &a);
        } else {
            for (moe_widths, 0..) |k2, idx| {
                if ((l.mixed_d & (@as(u32, 1) << @as(u5, @intCast(k2)))) == 0) continue;
                var a: launch_.Args = .{};
                a.add(MoeDownArgsC{
                    .xd8 = xd8,
                    .xds = xds,
                    .td = l.down,
                    .items = plan.items,
                    .counts = plan.counts,
                    .members = plan.members,
                    .svh_d = l.svh_d,
                    .y_f32 = y,
                    .expert_k2 = l.down_k2,
                    .i = @intCast(l.width),
                    .d = @intCast(l.dims),
                    .experts = @intCast(l.experts),
                    .skip_id = skip_i32,
                    .y16 = y16_i32,
                });
                try launch_.launch(self.moe_down[idx], .{
                    .grid = .{ .x = dn_grid_x, .y = 1, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = moeDownSmemBytes(k2),
                }, s, &a);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Host reference: bit-exact CB_MUL1 -> FP16 -> FP8 E4M3 (__NV_SATFINITE, round-to-nearest-even) & FWHT-128
// ---------------------------------------------------------------------------------------------------------------

/// Exact host implementation of `decode_mul1(s)` in FP16, matching `exl3_decode.cuh`'s `decode2<CB_MUL1>`.
pub fn mul1ToF16Bits(s: u16) u16 {
    const prod: u32 = @as(u32, s) *% 0x83DCD12D;
    const bsum: u32 = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF);
    const h_bits: u16 = @intCast(0x6400 + bsum);
    const h: f64 = @floatCast(@as(f16, @bitCast(h_bits)));
    const mul: f64 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1eee))));
    const add: f64 = @floatCast(@as(f16, @bitCast(@as(u16, 0xc931))));
    // Exact product + add takes <= 26 significand bits (well within f64's 53 bits), so single cast to f16 is exact FMA.
    const res: f16 = @floatCast(h * mul + add);
    return @bitCast(res);
}

/// Bit-exact IEEE-754 binary16 -> FP8 E4M3 (`__NV_SATFINITE`, round-to-nearest-even) conversion.
pub fn f16BitsToE4M3(h_bits: u16) u8 {
    const sign: u8 = @intCast((h_bits >> 8) & 0x80);
    const exp16: i32 = @intCast((h_bits >> 10) & 0x1F);
    const mant16: u32 = h_bits & 0x3FF;
    if (exp16 == 31) {
        // Inf -> saturate to max finite 448 (0x7E); NaN -> canonical E4M3 NaN (0x7F)
        return sign | (if (mant16 == 0) @as(u8, 0x7E) else @as(u8, 0x7F));
    }
    if (exp16 == 0 and mant16 == 0) return sign; // preserve signed zero

    // Reconstruct exact significand and binary exponent for normal or subnormal f16.
    var sig: u32 = if (exp16 == 0) mant16 else (0x400 | mant16);
    var exp2: i32 = if (exp16 == 0) -24 else (exp16 - 25); // value = sig * 2^exp2
    // Normalize if subnormal f16
    while (sig < 0x400) {
        sig <<= 1;
        exp2 -= 1;
    }
    // Now sig in [1024..2047] (11-bit significand), unbiased exponent e = exp2 + 10.
    const e: i32 = exp2 + 10;
    if (e >= -6) {
        // Normal E4M3: exp8 = e + 7 in [1..15], 3-bit mantissa from top 3 fractional bits of sig (bits 9..7).
        var exp8: i32 = e + 7;
        var mant8: u32 = (sig >> 7) & 0x7;
        const rem: u32 = sig & 0x7F;
        if (rem > 0x40 or (rem == 0x40 and (mant8 & 1) != 0)) {
            mant8 += 1;
            if (mant8 == 8) {
                mant8 = 0;
                exp8 += 1;
            }
        }
        if (exp8 > 15 or (exp8 == 15 and mant8 > 6)) return sign | 0x7E;
        return sign | @as(u8, @intCast((exp8 << 3) | @as(i32, @intCast(mant8))));
    }

    // Subnormal E4M3: quantum is 2^-9; value / 2^-9 = sig * 2^(exp2 + 9) = sig >> (-9 - exp2).
    const shift: i32 = -9 - exp2;
    if (shift >= 32) return sign;
    const sh: u5 = @intCast(shift);
    var q: u32 = sig >> sh;
    const half: u32 = @as(u32, 1) << (sh - 1);
    const rem: u32 = sig & ((@as(u32, 1) << sh) - 1);
    if (rem > half or (rem == half and (q & 1) != 0)) q += 1;
    if (q >= 8) return sign | 0x08; // rounds up to smallest normal 2^-6
    return sign | @as(u8, @intCast(q));
}

/// Exact host reference for `decode4_e4m3_mul1_alu` (`mul1 -> E4M3`).
pub fn mul1ToE4M3(s: u16) u8 {
    return f16BitsToE4M3(mul1ToF16Bits(s));
}

/// Decode an FP8 E4M3 byte to f32 for host verification.
pub fn e4m3ToF32(code: u8) f32 {
    const sign: f32 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u32 = (code >> 3) & 0x0F;
    const mant: u32 = code & 0x07;
    if (exp == 15 and mant == 7) return std.math.nan(f32);
    if (exp == 0) return sign * (@as(f32, @floatFromInt(mant)) / 512.0);
    const scale = std.math.ldexp(@as(f32, 1.0), @as(i32, @intCast(exp)) - 7);
    return sign * (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * scale;
}

fn hostFwht128Scaled(v: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= had_scale;
}

fn roundBf16(x: f32) f32 {
    var bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    bits +%= 0x7FFF + lsb;
    return @bitCast(bits & 0xFFFF0000);
}

// ---------------------------------------------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------------------------------------------

test "mul1->E4M3 decode covers all 65536 states with zero NaNs, exact anchors, and N(0,1) statistics" {
    try std.testing.expectEqual(@as(u16, 0xC2E8), mul1ToF16Bits(0));
    try std.testing.expectEqual(@as(u8, 0xC6), mul1ToE4M3(0));
    try std.testing.expectEqual(@as(f32, -3.5), e4m3ToF32(mul1ToE4M3(0)));

    var sum: f64 = 0.0;
    var sum_sq: f64 = 0.0;
    var max_abs: f32 = 0.0;
    var max_err: f32 = 0.0;
    for (0..65536) |si| {
        const s: u16 = @intCast(si);
        const h_bits = mul1ToF16Bits(s);
        const f_ref: f32 = @floatCast(@as(f16, @bitCast(h_bits)));
        const code = f16BitsToE4M3(h_bits);
        try std.testing.expect((code & 0x7F) != 0x7F);
        const f_q = e4m3ToF32(code);
        try std.testing.expect(!std.math.isNan(f_q));
        const a = @abs(f_q);
        if (a > max_abs) max_abs = a;
        const err = @abs(f_q - f_ref);
        if (err > max_err) max_err = err;
        sum += @as(f64, f_q);
        sum_sq += @as(f64, f_q) * @as(f64, f_q);
    }
    const mean = sum / 65536.0;
    const variance = sum_sq / 65536.0 - mean * mean;
    const stddev = @sqrt(variance);
    try std.testing.expect(max_abs <= 3.5);
    try std.testing.expect(max_err <= 0.125);
    try std.testing.expect(@abs(mean) < 0.01);
    try std.testing.expect(@abs(stddev - 1.0) < 0.02);
}

test "Iter-2 tile constants, ABI sizes, minDenseRows/minMoeRows parsing, and dequant validation" {
    try std.testing.expectEqual(@as(usize, 256), dense_tile_m);
    try std.testing.expectEqual(@as(usize, 128), moe_tile);
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(DenseArgsC));
    try std.testing.expectEqual(@as(usize, 152), @sizeOf(MoeGuArgsC));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(MoeDownArgsC));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(DequantBf16ArgsC));

    // parseMinRows validates TF_THOR_EXL3_PF_MIN_M (>= 16, else default 64)
    try std.testing.expectEqual(@as(usize, 64), parseMinRows(null));
    try std.testing.expectEqual(@as(usize, 64), parseMinRows(""));
    try std.testing.expectEqual(@as(usize, 64), parseMinRows("0"));
    try std.testing.expectEqual(@as(usize, 64), parseMinRows("15"));
    try std.testing.expectEqual(@as(usize, 64), parseMinRows("abc"));
    try std.testing.expectEqual(@as(usize, 16), parseMinRows("16"));
    try std.testing.expectEqual(@as(usize, 32), parseMinRows(" 32\n"));
    try std.testing.expectEqual(@as(usize, 128), parseMinRows("128"));

    // Verify supportsDequant covers K2 in {5,6,7,8,9,10,12} mul1 aligned to 128
    const st = exl3.strides(2048, 4096, 10, true);
    var w: exl3.Weight = .{
        .trellis = 0x1000,
        .suh = 0x2000,
        .svh = 0x3000,
        .k = 2048,
        .n = 4096,
        .halves = 10,
        .codebook = .mul1,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
    for (dense_widths) |k2| {
        w.halves = k2;
        try std.testing.expect(Prefill.supportsDequant(w));
    }
    w.halves = 4;
    try std.testing.expect(!Prefill.supportsDequant(w));
    w.halves = 8;
    w.codebook = .mcg;
    try std.testing.expect(!Prefill.supportsDequant(w));
    w.codebook = .mul1;
    w.k = 192;
    try std.testing.expect(!Prefill.supportsDequant(w));

    // Verify dequantToBf16 algebraic identity: W_eff[n, k] = svh[n] * (H_K @ T @ H_N)[k, n] * suh[k]
    var prng = std.Random.DefaultPrng.init(0x5EED1234);
    const rng = prng.random();
    var t_mat: [128][128]f32 = undefined;
    var suh: [128]f32 = undefined;
    var svh: [128]f32 = undefined;
    var x_vec: [128]f32 = undefined;
    for (0..128) |i| {
        suh[i] = (rng.float(f32) - 0.5) * 0.25;
        svh[i] = (rng.float(f32) - 0.5) * 0.25;
        x_vec[i] = (rng.float(f32) - 0.5) * 2.0;
        for (0..128) |j| {
            const st_u16 = rng.int(u16);
            t_mat[i][j] = @floatCast(@as(f16, @bitCast(mul1ToF16Bits(st_u16))));
        }
    }
    // Reference EXL3 forward: y = (((x * suh) @ H) @ T) @ H * svh
    var xh: [128]f32 = undefined;
    for (0..128) |k| xh[k] = x_vec[k] * suh[k];
    hostFwht128Scaled(&xh);
    var z: [128]f32 = @splat(0.0);
    for (0..128) |n| {
        var acc: f32 = 0.0;
        for (0..128) |k| acc += xh[k] * t_mat[k][n];
        z[n] = acc;
    }
    hostFwht128Scaled(&z);
    var y_ref: [128]f32 = undefined;
    for (0..128) |n| y_ref[n] = z[n] * svh[n];

    // Dequant kernel transform: S = T @ H_N, then W_eff[n, k] = bf16((H_K @ S)[k, n] * svh[n] * suh[k])
    var s_mat = t_mat;
    for (0..128) |k| hostFwht128Scaled(&s_mat[k]);
    var w_eff_bf16: [128][128]f32 = undefined;
    for (0..128) |n| {
        var col: [128]f32 = undefined;
        for (0..128) |k| col[k] = s_mat[k][n];
        hostFwht128Scaled(&col);
        for (0..128) |k| w_eff_bf16[n][k] = roundBf16(col[k] * svh[n] * suh[k]);
    }
    var max_diff: f32 = 0.0;
    for (0..128) |n| {
        var y_dq: f32 = 0.0;
        for (0..128) |k| y_dq += x_vec[k] * w_eff_bf16[n][k];
        const d = @abs(y_dq - y_ref[n]);
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff < 1e-2);
}

test "supportsDense validates codebook, widths K2 in {5,6,7,8,9,10,12}, shape alignment, and minDenseRows" {
    const st = exl3.strides(2048, 4096, 8, true);
    var w: exl3.Weight = .{
        .trellis = 0x1000,
        .suh = 0x2000,
        .svh = 0x3000,
        .k = 2048,
        .n = 4096,
        .halves = 8,
        .codebook = .mul1,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };

    const min_m = minDenseRows();
    for (dense_widths) |k2| {
        w.halves = k2;
        try std.testing.expect(Prefill.supportsDense(w, min_m));
        try std.testing.expect(Prefill.supportsDense(w, 2048));
        try std.testing.expect(!Prefill.supportsDense(w, min_m - 1));
        try std.testing.expect(!Prefill.supportsDense(w, 0));
    }

    w.halves = 4;
    try std.testing.expect(!Prefill.supportsDense(w, 128));
    w.halves = 11;
    try std.testing.expect(!Prefill.supportsDense(w, 128));
    w.halves = 8;
    w.codebook = .mcg;
    try std.testing.expect(!Prefill.supportsDense(w, 128));
    w.codebook = .inst3;
    try std.testing.expect(!Prefill.supportsDense(w, 128));

    w.codebook = .mul1;
    w.k = 192;
    try std.testing.expect(!Prefill.supportsDense(w, 128));
    w.k = 2048;
    w.n = 192;
    try std.testing.expect(!Prefill.supportsDense(w, 128));
}

test "supportsMoe validates uniform and mixed K2 in {5,7,8}, act_mode, alignment, and minMoeRows" {
    var l: exl3_experts.Layer = .{
        .gate = 0x1000,
        .up = 0x2000,
        .down = 0x3000,
        .gate_k2 = 0x4000,
        .up_k2 = 0x5000,
        .down_k2 = 0x6000,
        .suh_g = 0x7000,
        .suh_u = 0x8000,
        .svh_g = 0x9000,
        .svh_u = 0xA000,
        .suh_d = 0xB000,
        .svh_d = 0xC000,
        .experts = 256,
        .dims = 2048,
        .width = 512,
        .codebook = .mul1,
        .uniform_k2 = 8,
        .act_mode = 1,
    };

    const min_m = minMoeRows();
    for (moe_widths) |k2| {
        l.uniform_k2 = k2;
        try std.testing.expect(Prefill.supportsMoe(l, min_m));
        try std.testing.expect(Prefill.supportsMoe(l, 4096));
        try std.testing.expect(!Prefill.supportsMoe(l, min_m - 1));
    }

    l.uniform_k2 = 0;
    l.uniform_k2_gu = 5;
    l.uniform_k2_d = 7;
    try std.testing.expect(Prefill.supportsMoe(l, 128));

    l.uniform_k2_gu = 0;
    l.uniform_k2_d = 0;
    l.mixed_gu = (1 << 5) | (1 << 8);
    l.mixed_d = (1 << 7) | (1 << 8);
    try std.testing.expect(Prefill.supportsMoe(l, 128));

    l.mixed_gu |= (1 << 6);
    try std.testing.expect(!Prefill.supportsMoe(l, 128));
    l.mixed_gu = (1 << 5) | (1 << 8);

    l.codebook = .mcg;
    try std.testing.expect(!Prefill.supportsMoe(l, 128));
    l.codebook = .mul1;
    l.gu_stride = 32;
    try std.testing.expect(!Prefill.supportsMoe(l, 128));
    l.gu_stride = 0;
    l.act_mode = 2;
    try std.testing.expect(!Prefill.supportsMoe(l, 128));
    l.act_mode = 0;
    try std.testing.expect(Prefill.supportsMoe(l, 128));
    l.dims = 192;
    try std.testing.expect(!Prefill.supportsMoe(l, 128));
}

test "scratchBytesDense, scratchBytesMoe, and SMEM budgets satisfy alignment and 2-CTA/SM limits (<= 113 KiB)" {
    const dense_b = Prefill.scratchBytesDense(256, 2048);
    try std.testing.expectEqual(@as(usize, 0), dense_b % 256);
    try std.testing.expectEqual(@as(usize, 256 * 2048 + 1024), dense_b);

    const moe_lay = MoeScratchLayout.compute(128, 9, 2048, 512);
    try std.testing.expectEqual(moe_lay.total_bytes, Prefill.scratchBytesMoe(128, 9, 2048, 512));
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xg8_off % 256);
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xu8_off % 256);
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xgs_off % 256);
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xus_off % 256);
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xd8_off % 256);
    try std.testing.expectEqual(@as(usize, 0), moe_lay.xds_off % 256);
    try std.testing.expect(moe_lay.xu8_off >= moe_lay.xg8_off + 128 * 9 * 2048);
    try std.testing.expect(moe_lay.xd8_off >= moe_lay.xus_off + 128 * 9 * 4);
    try std.testing.expect(moe_lay.xds_off >= moe_lay.xd8_off + 128 * 9 * 512);
    try std.testing.expect(moe_lay.total_bytes >= moe_lay.xds_off + 128 * 9 * 4 * 4);

    // Every kernel's dynamic SMEM + static headroom fits 2 CTAs/SM on Thor's 227 KiB SMEM (<= 113 KiB).
    for (dense_widths) |k2| try std.testing.expect(denseSmemBytes(k2) + 2048 <= max_cta_smem);
    for (moe_widths) |k2| {
        try std.testing.expect(moeGuSmemBytes(k2) + 2048 <= max_cta_smem);
        try std.testing.expect(moeDownSmemBytes(k2) + 2560 <= max_cta_smem);
    }
    try std.testing.expectEqual(@as(u32, 8192), moeRotSmemBytes(2048, false));
    try std.testing.expectEqual(@as(u32, 16384), moeRotSmemBytes(4096, false));
    try std.testing.expectEqual(@as(u32, 0), moeRotSmemBytes(8192, false));
    try std.testing.expectEqual(@as(u32, 0), moeRotSmemBytes(2048, true));
    try std.testing.expect(dequant_smem_bytes + 2048 <= max_cta_smem);
    try std.testing.expect(moeGuEpSmemBytes() + 2048 <= max_cta_smem);
    try std.testing.expect(moeDownEpSmemBytes(512) + 2560 <= max_cta_smem);
    try std.testing.expect(moeDownEpSmemBytes(2048) + 2560 <= max_cta_smem);
    try std.testing.expect(moeGuMx8SmemBytes() + 4096 <= max_1sm_smem);
    try std.testing.expect(moeDownMx8SmemBytes() + 4096 <= max_1sm_smem);
}

test "Iter-4 MXFP8 EP ABI sizes, mode selector (1 default / 2 opt-in / 0 off), and 32K scratch guarantees" {
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(MoeGuMx8ArgsC));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(MoeDownMx8ArgsC));
    try std.testing.expectEqual(MoeEpMode.ep_e4m3, parseMoeEpMode(null));
    try std.testing.expectEqual(MoeEpMode.ep_e4m3, parseMoeEpMode(""));
    try std.testing.expectEqual(MoeEpMode.ep_e4m3, parseMoeEpMode("1"));
    try std.testing.expectEqual(MoeEpMode.ep_e4m3, parseMoeEpMode("e4m3"));
    try std.testing.expectEqual(MoeEpMode.ep_mxfp8, parseMoeEpMode("2"));
    try std.testing.expectEqual(MoeEpMode.ep_mxfp8, parseMoeEpMode("mxfp8"));
    try std.testing.expectEqual(MoeEpMode.ep_mxfp8, parseMoeEpMode("mx8"));
    try std.testing.expectEqual(MoeEpMode.off, parseMoeEpMode("0"));
    try std.testing.expectEqual(MoeEpMode.off, parseMoeEpMode("off"));

    try std.testing.expectEqual(@as(usize, 2), MoeMx8ScratchLayout.guTpu(2048, 512));
    try std.testing.expectEqual(@as(usize, 1), MoeMx8ScratchLayout.guTpu(4096, 512));
    try std.testing.expectEqual(@as(usize, 0), MoeMx8ScratchLayout.dnSlotBytes(512));
    try std.testing.expect(MoeMx8ScratchLayout.dnSlotBytes(1024) > 0);

    for ([_]usize{ 256, 512, 16384, 32768 }) |m_val| {
        const lay = MoeScratchLayout.compute(m_val, 9, 2048, 512);
        const mx8 = MoeMx8ScratchLayout.compute(m_val, 9, 2048, 512, mx8_default_ctas);
        try std.testing.expect(lay.total_bytes >= mx8.total_bytes);
        try std.testing.expectEqual(@as(usize, 0), mx8.x8_off % 256);
        try std.testing.expectEqual(@as(usize, 0), mx8.x_sf_off % 256);
        try std.testing.expectEqual(@as(usize, 0), mx8.xd8_off % 256);
        try std.testing.expectEqual(@as(usize, 0), mx8.xds_sf_off % 256);
        try std.testing.expectEqual(@as(usize, 0), mx8.cta_w_off % 256);
        try std.testing.expectEqual(@as(usize, 20 * 1_081_344), mx8.cta_w_bytes);
    }
}

test "Iter-3 EP ABI sizes, scratch monotonicity, alignment, and activation guardrails" {
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(MoeGuEpArgsC));
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(MoeDownEpArgsC));

    // Monotonicity & EP scratch guarantee for m = 128, 256, 512, 16384.
    const s128 = Prefill.scratchBytesMoe(128, 9, 2048, 512);
    const s256 = Prefill.scratchBytesMoe(256, 9, 2048, 512);
    const s512 = Prefill.scratchBytesMoe(512, 9, 2048, 512);
    const s16k = Prefill.scratchBytesMoe(16384, 9, 2048, 512);
    try std.testing.expect(s128 < s256);
    try std.testing.expect(s256 <= s512);
    try std.testing.expect(s512 <= s16k);

    for ([_]usize{ 256, 512, 16384 }) |m_val| {
        const lay = MoeScratchLayout.compute(m_val, 9, 2048, 512);
        const ep = MoeEpScratchLayout.compute(m_val, 9, 2048, 512, ep_default_ctas);
        try std.testing.expect(lay.total_bytes >= ep.total_bytes);
        try std.testing.expectEqual(@as(usize, 0), ep.x8_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.xs_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.xd8_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.xds_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.exp_first_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.exp_count_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.work_ctr_off % 256);
        try std.testing.expectEqual(@as(usize, 0), ep.cta_w_off % 256);
        try std.testing.expect(ep.cta_w_bytes >= ep_default_ctas * 2 * 128 * 2048);
    }

    var l: exl3_experts.Layer = .{
        .gate = 0x1000,
        .up = 0x2000,
        .down = 0x3000,
        .gate_k2 = 0x4000,
        .up_k2 = 0x5000,
        .down_k2 = 0x6000,
        .suh_g = 0x7000,
        .suh_u = 0x8000,
        .svh_g = 0x9000,
        .svh_u = 0xA000,
        .suh_d = 0xB000,
        .svh_d = 0xC000,
        .experts = 256,
        .dims = 2048,
        .width = 512,
        .codebook = .mul1,
        .uniform_k2 = 8,
        .act_mode = 1,
    };
    try std.testing.expect(Prefill.supportsMoeEpWithFlag(l, 256, true));
    try std.testing.expect(Prefill.supportsMoeEpWithFlag(l, 16384, true));
    try std.testing.expect(!Prefill.supportsMoeEpWithFlag(l, 255, true));
    try std.testing.expect(!Prefill.supportsMoeEpWithFlag(l, 16384, false));

    // Mixed K2 must fall back to Iter-2
    l.uniform_k2 = 0;
    l.mixed_gu = (1 << 5) | (1 << 8);
    l.mixed_d = (1 << 7) | (1 << 8);
    try std.testing.expect(!Prefill.supportsMoeEpWithFlag(l, 1024, true));
    l.uniform_k2_gu = 7;
    l.uniform_k2_d = 5;
    try std.testing.expect(Prefill.supportsMoeEpWithFlag(l, 1024, true));

    // D > 4096 or I > 2048 must fall back to Iter-2
    l.dims = 8192;
    try std.testing.expect(!Prefill.supportsMoeEpWithFlag(l, 1024, true));
    l.dims = 4096;
    l.width = 4096;
    try std.testing.expect(!Prefill.supportsMoeEpWithFlag(l, 1024, true));
    l.width = 2048;
    try std.testing.expect(Prefill.supportsMoeEpWithFlag(l, 1024, true));
}

test "env kill-switch TF_THOR_EXL3_PREFILL=0 and TF_THOR_EXL3_PF_MIN_M override work cleanly" {
    try std.testing.expect(enabled(null));
    try std.testing.expect(enabled(""));
    try std.testing.expect(enabled("1"));
    try std.testing.expect(enabled("true"));
    try std.testing.expect(!enabled("0"));
    try std.testing.expect(!enabled("off"));
    try std.testing.expect(!enabled("FALSE"));
    try std.testing.expect(!enabled("No"));

    if (comptime @import("builtin").os.tag == .linux) {
        const c_env = struct {
            extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
            extern "c" fn unsetenv(name: [*:0]const u8) c_int;
        };
        // Test TF_THOR_EXL3_PREFILL=0 disables load cleanly before touching Driver
        {
            const prev = envValue(env);
            _ = c_env.setenv(env, "0", 1);
            defer {
                if (prev) |p| {
                    var buf: [64]u8 = undefined;
                    if (p.len < buf.len) {
                        @memcpy(buf[0..p.len], p);
                        buf[p.len] = 0;
                        _ = c_env.setenv(env, @ptrCast(&buf), 1);
                    }
                } else {
                    _ = c_env.unsetenv(env);
                }
            }
            const dummy_driver: Driver = undefined;
            try std.testing.expectEqual(@as(?Prefill, null), try Prefill.load(&dummy_driver));
        }
        // Test TF_THOR_EXL3_PF_MIN_M overrides minDenseRows() and minMoeRows()
        {
            const prev_m = envValue(min_m_env);
            defer {
                if (prev_m) |p| {
                    var buf: [64]u8 = undefined;
                    if (p.len < buf.len) {
                        @memcpy(buf[0..p.len], p);
                        buf[p.len] = 0;
                        _ = c_env.setenv(min_m_env, @ptrCast(&buf), 1);
                    }
                } else {
                    _ = c_env.unsetenv(min_m_env);
                }
            }
            _ = c_env.setenv(min_m_env, "32", 1);
            try std.testing.expectEqual(@as(usize, 32), minDenseRows());
            try std.testing.expectEqual(@as(usize, 32), minMoeRows());
            try std.testing.expectEqual(@as(usize, 32), Prefill.minDenseRows());
            try std.testing.expectEqual(@as(usize, 32), Prefill.minMoeRows());
            _ = c_env.setenv(min_m_env, "8", 1); // below floor 16 -> fallback 64
            try std.testing.expectEqual(@as(usize, 64), minDenseRows());
            try std.testing.expectEqual(@as(usize, 64), minMoeRows());
        }
        // Test TF_THOR_EXL3_MOE_EP kill-switch defaults on and disables EP cleanly
        {
            const prev_ep = envValue(moe_ep_env);
            defer {
                if (prev_ep) |p| {
                    var buf: [64]u8 = undefined;
                    if (p.len < buf.len) {
                        @memcpy(buf[0..p.len], p);
                        buf[p.len] = 0;
                        _ = c_env.setenv(moe_ep_env, @ptrCast(&buf), 1);
                    }
                } else {
                    _ = c_env.unsetenv(moe_ep_env);
                }
            }
            _ = c_env.unsetenv(moe_ep_env);
            try std.testing.expect(moeEpEnabled());
            _ = c_env.setenv(moe_ep_env, "0", 1);
            try std.testing.expect(!moeEpEnabled());
            _ = c_env.setenv(moe_ep_env, "1", 1);
            try std.testing.expect(moeEpEnabled());
        }
    }
}
