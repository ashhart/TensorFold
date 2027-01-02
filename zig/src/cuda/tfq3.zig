//! Shared CUDA TFQ3 (3/4/5-bit 2D-AffineCoset/half4 + 2D FWHT-128) dense & MoE runtime.
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const fmt = @import("tfq3_format.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const prefill = @import("tfq3_prefill.zig");
const grouped = @import("grouped.zig");
pub const Prompt = @import("tfq3_prompt.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

/// Grouped FP16 Tensor-Core MMA routed MoE launcher (`BM=16`, `BM=32`, `BM=64`).
pub const moe_mma = @import("tfq3_moe_mma.zig");

/// One dense / non-MoE TFQ3 matrix [n, k] on the device (from a `TFPN` shard).
pub const DenseWeight = struct {
    words: u64,
    scales: u64,
    tables: u64,
    n: u32,
    k: u32,
    bits: u8,
    sr_split: u32 = 0,
    row_off: u32 = 0,
    k_sign_off: u32 = 0,
    bc_lead: u32 = 0,

    /// Output rows [from, from + count) as a 128-row-aligned view keeping exact row sign seeds.
    pub fn sliceRows(w: DenseWeight, from: u32, count: u32) !DenseWeight {
        if (from % 128 != 0 or count % 128 != 0 or count == 0 or @as(u64, from) + count > w.n) return error.Tfq3Shape;
        const n_bc: u64 = (w.k >> 7) + w.bc_lead;
        const w_off: u64 = @as(u64, from / 16) * n_bc * @as(u64, w.bits) * 2 * 32 * 4;
        const s_off: u64 = @as(u64, from / 128) * (w.k >> 7) * 2;
        return .{ .words = w.words + w_off, .scales = w.scales + s_off, .tables = w.tables, .n = count, .k = w.k, .bits = w.bits, .sr_split = w.sr_split, .row_off = w.row_off + from, .k_sign_off = w.k_sign_off, .bc_lead = w.bc_lead };
    }
};

/// One routed MoE layer on the device (from a `TFPW` shard, supporting hybrid `2/225/3/4/5b` experts).
pub const MoeLayer = struct {
    weights: u64,
    scales: u64,
    metas: u64,
    tables: u64,
    tables4_lut: u64 = 0,
    table4_kind: u32 = 0,
    has_tfq4: bool = false,
    experts: u32,
    dims: u32,
    inter: u32,
    expert_first: u32 = 0,
    bits_mask: u8 = 0b111,
};

pub const OwnedMoeLayer = @import("tfq3_store.zig").OwnedMoeLayer;

/// Compiled TFQ3 dense + MoE CUDA modules and preallocated scratch (CUDA-graph safe).
pub const Kernels = struct {
    d: *const Driver,
    mod_dense: Module,
    mod_moe: Module,
    mod_tfq4: Module,
    fwht_x: Function,
    fwht_x_off: Function,
    fwht_y: Function,
    wmma_sk8: [3]Function,
    wmma_fused: [3]Function,
    wmma_prefill64: [3]Function,
    wmma_rowtp: [3]Function,
    moe_gu: Function,
    moe_gu_softcap: Function,
    moe_down: Function,
    moe_own_picks: Function,
    moe4_gu: Function,
    moe4_gu_softcap: Function,
    moe4_down: Function,
    xrot: ?DeviceBuffer = null,
    xrot_elems: usize = 0,
    yr: ?DeviceBuffer = null,
    yr_elems: usize = 0,
    act_rot: ?DeviceBuffer = null,
    act_rot_elems: usize = 0,
    /// Opt-in grouped MoE, fused SwiGLU and PDL prefill image: null until `loadOpt` (TF_GLM_TFQ3_GROUPED_MOE=1).
    opt: ?Opt = null,
    pdl: bool = false,

    pub const Opt = prefill.Opt;
    pub const loadOpt = prefill.loadOpt;
    pub const denseMany = prefill.denseMany;
    pub const densePromptMany = prefill.densePromptMany;
    pub const denseSwiglu = prefill.denseSwiglu;
    pub const moeGrouped = prefill.moeGrouped;
    pub const reservePlan = prefill.reservePlan;

    fn pdlSupported(d: *const Driver) bool {
        if (builtin.is_test) return false;
        var dev: abi.Device = 0;
        if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
        var major: c_int = 0;
        return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
    }

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod_dense = try Module.load(d, kernels.tfq3);
        errdefer mod_dense.unload();
        var mod_moe = try Module.load(d, kernels.tfq3_moe);
        errdefer mod_moe.unload();
        var mod_tfq4 = try Module.load(d, kernels.tfq4);
        errdefer mod_tfq4.unload();
        var k: Kernels = .{
            .d = d,
            .mod_dense = mod_dense,
            .mod_moe = mod_moe,
            .mod_tfq4 = mod_tfq4,
            .fwht_x = try mod_dense.function("tf_tfq3_fwht_x"),
            .fwht_x_off = try mod_dense.function("tf_tfq3_fwht_x_off"),
            .fwht_y = try mod_dense.function("tf_tfq3_fwht_y"),
            .wmma_sk8 = undefined,
            .wmma_fused = undefined,
            .wmma_prefill64 = undefined,
            .wmma_rowtp = undefined,
            .moe_gu = try mod_moe.function("tf_tfq3_moe_gu_swiglu"),
            .moe_gu_softcap = try mod_moe.function("tf_tfq3_moe_gu_softcap"),
            .moe_down = try mod_moe.function("tf_tfq3_moe_down"),
            .moe_own_picks = try mod_moe.function("tf_tfq3_moe_own_picks"),
            .moe4_gu = try mod_tfq4.function("tf_tfq4_moe_gu_swiglu"),
            .moe4_gu_softcap = try mod_tfq4.function("tf_tfq4_moe_gu_softcap"),
            .moe4_down = try mod_tfq4.function("tf_tfq4_moe_down"),
            .pdl = pdlSupported(d),
        };
        inline for ([_]u8{ 3, 4, 5 }, 0..) |b, i| {
            const sb = std.fmt.comptimePrint("{d}b", .{b});
            k.wmma_sk8[i] = try mod_dense.function("tf_tfq3_wmma_sk8_" ++ sb);
            k.wmma_fused[i] = try mod_dense.function("tf_tfq3_wmma_fused_" ++ sb);
            k.wmma_prefill64[i] = try mod_dense.function("tf_tfq3_wmma_prefill64_" ++ sb);
            k.wmma_rowtp[i] = try mod_dense.function("tf_tfq3_wmma_rowtp_" ++ sb);
        }
        return k;
    }

    /// Preallocates rotation and split-K scratch before any CUDA graph capture.
    pub fn reserve(k: *Kernels, max_xrot_elems: usize, max_yr_elems: usize, max_act_rot_elems: usize) !void {
        var x = if (max_xrot_elems > k.xrot_elems) try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_xrot_elems, 2)) else null;
        errdefer if (x) |*v| v.free();
        var y = if (max_yr_elems > k.yr_elems) try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_yr_elems, 4)) else null;
        errdefer if (y) |*v| v.free();
        var a = if (max_act_rot_elems > k.act_rot_elems) try DeviceBuffer.alloc(k.d, try std.math.mul(usize, max_act_rot_elems, 2)) else null;
        errdefer if (a) |*v| v.free();
        if (x) |v| {
            if (k.xrot) |*old| old.free();
            k.xrot = v;
            k.xrot_elems = max_xrot_elems;
        }
        if (y) |v| {
            if (k.yr) |*old| old.free();
            k.yr = v;
            k.yr_elems = max_yr_elems;
        }
        if (a) |v| {
            if (k.act_rot) |*old| old.free();
            k.act_rot = v;
            k.act_rot_elems = max_act_rot_elems;
        }
    }

    pub fn unload(k: *Kernels) void {
        if (k.act_rot) |*b| b.free();
        if (k.yr) |*b| b.free();
        if (k.xrot) |*b| b.free();
        if (k.opt) |*o| o.unload();
        k.mod_tfq4.unload();
        k.mod_moe.unload();
        k.mod_dense.unload();
        k.* = undefined;
    }

    pub fn bitIndex(bits: u8) !usize {
        return switch (bits) {
            3 => 0,
            4 => 1,
            5 => 2,
            else => error.Tfq3Bits,
        };
    }

    /// A weight's reduction order is independent of decode window and prompt chunk width.
    pub fn densePlan(k: *const Kernels, w: DenseWeight) !struct { split: bool, cap: usize } {
        const n_bc = w.k >> 7;
        const split = k.yr != null and w.n <= 34816 and n_bc >= 8 and n_bc % 8 == 0;
        const yr_rows = if (k.yr != null) k.yr_elems / (@as(usize, w.n) * 8) else 0;
        const cap = @min(if (split) @min(yr_rows, @as(usize, 64)) else @as(usize, 512), k.xrot_elems / w.k);
        if (cap == 0) return error.Tfq3ScratchNotReserved;
        return .{ .split = split, .cap = cap };
    }

    /// Dense projection: `out[rows, ldo] = x[rows, ldx] @ W^T` (bf16 or fp32 output).
    pub fn dense(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, out_f32: bool) !void {
        if (w.k_sign_off != 0 or w.bc_lead != 0) return @import("tfq3_tp.zig").denseRowTp(k, stream, w, x, ldx, out, ldo, rows, out_f32);
        if (rows == 0 or w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0 or ldx < w.k or ldo < w.n) return error.Tfq3Shape;
        const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
        const bi = try bitIndex(w.bits);
        const out_elem: usize = if (out_f32) 4 else 2;
        const f32_flag: u32 = @intFromBool(out_f32);
        const n_bc: u32 = w.k >> 7;
        const plan = try k.densePlan(w);
        const use_sk8 = plan.split;
        const cap_rows = plan.cap;

        const use_pdl = if (builtin.is_test) false else k.pdl;
        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * ldx * 2;
            const y_off = out + done * ldo * out_elem;
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(xrot.ptr);
                a.add(w.k);
                a.add(@as(u32, @intCast(ldx)));
                try launch_.launch(k.fwht_x, .{ .grid = .{ .x = n_bc, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = use_pdl }, stream, &a);
            }
            if (use_sk8) {
                const yr = k.yr.?.ptr;
                var a: launch_.Args = .{};
                a.add(w.words);
                a.add(w.scales);
                a.add(w.tables);
                a.add(xrot.ptr);
                a.add(yr);
                a.add(@as(u32, @intCast(take)));
                a.add(w.n);
                a.add(w.k);
                try launch_.launch(k.wmma_sk8[bi], .{ .grid = .{ .x = w.n / 64, .y = 8, .z = @intCast((take + 15) / 16) }, .block = .{ .x = 128 }, .pdl = use_pdl }, stream, &a);

                var b: launch_.Args = .{};
                b.add(yr);
                b.add(y_off);
                b.add(@as(u32, @intCast(take)));
                b.add(w.n);
                b.add(@as(u32, @intCast(ldo)));
                b.add(w.sr_split);
                b.add(w.row_off);
                b.add(@as(u32, 8));
                b.add(f32_flag);
                try launch_.launch(k.fwht_y, .{ .grid = .{ .x = w.n / 128, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = use_pdl }, stream, &b);
            } else {
                var a: launch_.Args = .{};
                a.add(w.words);
                a.add(w.scales);
                a.add(w.tables);
                a.add(xrot.ptr);
                a.add(y_off);
                a.add(@as(u32, @intCast(take)));
                a.add(w.k);
                a.add(@as(u32, @intCast(ldo)));
                a.add(w.sr_split);
                a.add(w.row_off);
                a.add(f32_flag);
                if (take >= 48) {
                    try launch_.launch(k.wmma_prefill64[bi], .{ .grid = .{ .x = w.n / 128, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 }, .pdl = use_pdl }, stream, &a);
                } else {
                    try launch_.launch(k.wmma_fused[bi], .{ .grid = .{ .x = w.n / 128, .y = @intCast((take + 15) / 16) }, .block = .{ .x = 256 }, .pdl = use_pdl }, stream, &a);
                }
            }
            done += take;
        }
    }

    /// Tiled Tensor Core prompt prefill (`BM=64, BN=128`, 4x weight reuse, zero split-K `yr` global traffic).
    pub fn densePrompt(k: *const Kernels, stream: Stream, w: DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, out_f32: bool) !void {
        if (w.k_sign_off != 0 or w.bc_lead != 0) return @import("tfq3_tp.zig").denseRowTp(k, stream, w, x, ldx, out, ldo, rows, out_f32);
        if (rows == 0 or w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0 or ldx < w.k or ldo < w.n) return error.Tfq3Shape;
        const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
        const bi = try bitIndex(w.bits);
        const out_elem: usize = if (out_f32) 4 else 2;
        const f32_flag: u32 = @intFromBool(out_f32);
        const n_bc: u32 = w.k >> 7;
        const cap_rows: usize = @min(@as(usize, 512), k.xrot_elems / w.k);
        if (cap_rows == 0) return error.Tfq3ScratchNotReserved;

        const use_pdl = if (builtin.is_test) false else k.pdl;
        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * ldx * 2;
            const y_off = out + done * ldo * out_elem;
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(xrot.ptr);
                a.add(w.k);
                a.add(@as(u32, @intCast(ldx)));
                try launch_.launch(k.fwht_x, .{ .grid = .{ .x = n_bc, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = use_pdl }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(w.words);
                a.add(w.scales);
                a.add(w.tables);
                a.add(xrot.ptr);
                a.add(y_off);
                a.add(@as(u32, @intCast(take)));
                a.add(w.k);
                a.add(@as(u32, @intCast(ldo)));
                a.add(w.sr_split);
                a.add(w.row_off);
                a.add(f32_flag);
                if (take > 16) {
                    try launch_.launch(k.wmma_prefill64[bi], .{ .grid = .{ .x = w.n / 128, .y = @intCast((take + 63) / 64) }, .block = .{ .x = 256 }, .pdl = use_pdl }, stream, &a);
                } else {
                    try launch_.launch(k.wmma_fused[bi], .{ .grid = .{ .x = w.n / 128, .y = @intCast((take + 15) / 16) }, .block = .{ .x = 256 }, .pdl = use_pdl }, stream, &a);
                }
            }
            done += take;
        }
    }

    const MoeAct = union(enum) {
        swiglu: struct { lim: f32, act_mode: u32 },
        softcap: struct { gate_cap: f32, up_cap: f32 },
    };

    /// Routed MoE projection for `rows` tokens × `top_k` picks (supports mixed 3b/4b/5b per expert).
    pub fn moe(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, lim: f32, act_mode: u32, out_f32: bool) !void {
        return k.moeDispatch(stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, .{ .swiglu = .{ .lim = lim, .act_mode = act_mode } }, out_f32);
    }

    /// Routed MoE projection using Inkling-2 softcapped SwiGLU (`gate_cap`, `up_cap`).
    pub fn moeSoftcap(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, gate_cap: f32, up_cap: f32, out_f32: bool) !void {
        return k.moeDispatch(stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, .{ .softcap = .{ .gate_cap = gate_cap, .up_cap = up_cap } }, out_f32);
    }

    fn moeDispatch(k: *const Kernels, stream: Stream, l: MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, act: MoeAct, out_f32: bool) !void {
        if (rows == 0 or top_k == 0 or l.dims % 128 != 0 or l.inter % 128 != 0) return error.Tfq3Shape;
        if (l.has_tfq4 and (l.tables4_lut == 0 or l.table4_kind > fmt.tfq4.table_kind_max)) return error.MissingTfq4Tables;
        const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
        const act_rot = k.act_rot orelse return error.Tfq3ScratchNotReserved;
        const cap_rows: usize = @min(k.xrot_elems / l.dims, k.act_rot_elems / (@as(usize, top_k) * l.inter));
        if (cap_rows == 0) return error.Tfq3ScratchNotReserved;
        const use_pdl = if (builtin.is_test) false else k.pdl;
        const ey_elem: usize = if (out_f32) 4 else 2;
        var done: usize = 0;
        while (done < rows) {
            const take: usize = @min(rows - done, cap_rows);
            const x_off = x + done * x_stride * 2;
            const p_off = picks + done * @as(usize, pick_stride) * 4;
            const ey_off = ey + done * @as(usize, out_slot_stride) * l.dims * ey_elem;
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(xrot.ptr);
                a.add(l.dims);
                a.add(@as(u32, @intCast(x_stride)));
                try launch_.launch(k.fwht_x, .{ .grid = .{ .x = l.dims >> 7, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = use_pdl }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.weights);
                a.add(l.scales);
                a.add(l.metas);
                a.add(l.tables);
                if (l.has_tfq4) a.add(l.tables4_lut);
                a.add(xrot.ptr);
                a.add(p_off);
                a.add(act_rot.ptr);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                const gu_fn = switch (act) {
                    .swiglu => |sw| blk: {
                        a.add(sw.lim);
                        a.add(sw.act_mode);
                        break :blk if (l.has_tfq4) k.moe4_gu else k.moe_gu;
                    },
                    .softcap => |sc| blk: {
                        a.add(sc.gate_cap);
                        a.add(sc.up_cap);
                        break :blk if (l.has_tfq4) k.moe4_gu_softcap else k.moe_gu_softcap;
                    },
                };
                if (l.has_tfq4) a.add(l.table4_kind);
                try launch_.launch(gu_fn, .{ .grid = .{ .x = l.inter / 128, .y = @intCast(take * top_k) }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                a.add(l.weights);
                a.add(l.scales);
                a.add(l.metas);
                a.add(l.tables);
                if (l.has_tfq4) a.add(l.tables4_lut);
                a.add(act_rot.ptr);
                a.add(p_off);
                a.add(ey_off);
                a.add(l.dims);
                a.add(l.inter);
                a.add(l.experts);
                a.add(top_k);
                a.add(pick_stride);
                a.add(out_slot_stride);
                a.add(@as(u32, @intFromBool(out_f32)));
                if (l.has_tfq4) a.add(l.table4_kind);
                const dn_fn = if (l.has_tfq4) k.moe4_down else k.moe_down;
                try launch_.launch(dn_fn, .{ .grid = .{ .x = l.dims / 128, .y = @intCast(take * top_k) }, .block = .{ .x = 256 } }, stream, &a);
            }
            done += take;
        }
    }
};

/// Uploads validated `dir/pw_v3_tables.bin` to device memory.
pub const uploadTables = @import("tfq3_store.zig").uploadTables;

/// Uploads one validated `TFPW` MoE layer file to device memory (TFQ3-only wrapper).
pub const uploadTfpwLayer = @import("tfq3_store.zig").uploadTfpwLayer;

/// Uploads one validated `TFPW` MoE layer supporting hybrid `3/4/5b` TFQ3 and `2/225` TFQ4 experts.
pub const uploadTfpwLayerHybrid = @import("tfq3_tp.zig").uploadTfpwLayerHybrid;

/// Collection of `TFPN` dense shards uploaded to device memory with O(1) tensor lookup by name.
pub const TfpnStore = @import("tfq3_store.zig").TfpnStore;

test {
    _ = @import("tfq3_test.zig");
    _ = moe_mma;
}

pub const DenseOut = struct {
    w: DenseWeight,
    out: u64,
    ldo: usize,
    out_f32: bool = false,
};

pub const GroupedScratch = struct {
    router: *const grouped.Router,
    plan: grouped.Plan,
    act_rot: u64,
    act_rot_elems: usize,
    route_experts: u32,
    wts: u64 = 0,
};

pub fn canFuseSwiglu(gate: DenseWeight, up: DenseWeight, rows: usize) bool {
    return gate.k_sign_off == 0 and up.k_sign_off == 0 and gate.bc_lead == 0 and up.bc_lead == 0 and rows >= 48 and gate.bits == up.bits and gate.n == up.n and gate.k == up.k and gate.tables == up.tables;
}

pub fn planBytes(pairs: usize, experts: usize) usize {
    const members_b = std.mem.alignForward(usize, @max(1, pairs) * 4, 256);
    const items_b = std.mem.alignForward(usize, @max(1, grouped.maxItems(pairs, experts, grouped_tile)) * 3 * 4, 256);
    const counts_b = 256;
    const rank_b = std.mem.alignForward(usize, @max(1, pairs) * 4, 256);
    const hist_n = if (pairs > grouped.small) (pairs + grouped.small - 1) / grouped.small * experts else 1;
    const hist_b = std.mem.alignForward(usize, @max(1, hist_n) * 4, 256);
    return members_b + items_b + counts_b + rank_b + hist_b;
}

pub fn carvePlan(base: u64, pairs: usize, experts: usize) grouped.Plan {
    var off: usize = 0;
    const members = base + off;
    off += std.mem.alignForward(usize, @max(1, pairs) * 4, 256);
    const items = base + off;
    off += std.mem.alignForward(usize, @max(1, grouped.maxItems(pairs, experts, grouped_tile)) * 3 * 4, 256);
    const counts = base + off;
    off += 256;
    const rank = base + off;
    off += std.mem.alignForward(usize, @max(1, pairs) * 4, 256);
    const hist = base + off;
    return .{ .members = members, .items = items, .counts = counts, .rank = rank, .hist = hist };
}

pub const grouped_tile: usize = 64;
pub const grouped_min_rows: usize = 4;
