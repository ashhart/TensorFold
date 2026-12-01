// Clean-room DFlash2 block-diffusion speculative drafter on Vulkan SPIR-V.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const st = @import("safetensors.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const LinearWeight = w_mod.LinearWeight;
const Model = model_mod.Model;
const ceilDiv = kops.ceilDiv;

pub const max_target_layers: usize = 16;
pub const max_block_size: usize = 32;
pub const topk_k: u32 = 16;
pub const max_ctx_batch: u32 = 64;

const qwen38_vocab: usize = 248320;
const qwen38_span0_end: u32 = 98304;
const qwen38_span1_start: u32 = 248032;
const qwen38_span1_len: u32 = 288;

pub const DFlashConfig = struct {
    hidden_size: u32 = 5120,
    intermediate_size: u32 = 17408,
    num_layers: u32 = 5,
    num_heads: u32 = 32,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    mask_token_id: u32 = 248070,
    window_size: u32 = 2048,
    conv_group: u32 = 16,
    selector_rank: u32 = 256,
    trained_block: u32 = 8,
    block_size: u32 = 16,
    rms_eps: f32 = 1e-6,
    rope_theta: f64 = 10_000_000.0,
    target_layer_ids: [max_target_layers]u32 = .{ 5, 19, 33, 47, 61, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    num_target_layers: usize = 5,

    pub fn tapWidth(self: DFlashConfig) u32 {
        return self.hidden_size * @as(u32, @intCast(self.num_target_layers));
    }

    pub fn dynWidth(self: DFlashConfig) u32 {
        return 4 * (self.hidden_size / @max(self.conv_group, 1));
    }

    pub fn qWidth(self: DFlashConfig) u32 {
        return self.num_heads * self.head_dim;
    }

    pub fn kvWidth(self: DFlashConfig) u32 {
        return self.num_kv_heads * self.head_dim;
    }

    pub fn targetLayers(self: *const DFlashConfig) []const u32 {
        return self.target_layer_ids[0..self.num_target_layers];
    }

    pub fn load(a: std.mem.Allocator, drafter_dir: []const u8) !DFlashConfig {
        var cfg = DFlashConfig{};
        const path = try std.fs.path.join(a, &.{ drafter_dir, "config.json" });
        defer a.free(path);
        const bytes = os.mapFile(a, path) catch return cfg;
        defer os.unmapFile(bytes);

        const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return cfg;
        defer parsed.deinit();
        if (parsed.value != .object) return cfg;
        const root = parsed.value.object;

        cfg.hidden_size = getU32(root, "hidden_size", cfg.hidden_size);
        cfg.intermediate_size = getU32(root, "intermediate_size", cfg.intermediate_size);
        cfg.num_layers = getU32(root, "num_hidden_layers", cfg.num_layers);
        cfg.num_heads = getU32(root, "num_attention_heads", cfg.num_heads);
        cfg.num_kv_heads = getU32(root, "num_key_value_heads", cfg.num_kv_heads);
        cfg.head_dim = getU32(root, "head_dim", cfg.hidden_size / @max(cfg.num_heads, 1));
        cfg.mask_token_id = getU32(root, "mask_token_id", cfg.mask_token_id);
        cfg.window_size = getU32(root, "sliding_window", getU32(root, "window_size", cfg.window_size));
        cfg.block_size = @min(getU32(root, "block_size", cfg.block_size), @as(u32, max_block_size));
        cfg.rms_eps = getF32(root, "rms_norm_eps", cfg.rms_eps);
        cfg.rope_theta = getF64(root, "rope_theta", cfg.rope_theta);
        if (root.get("rope_parameters")) |rp_val| {
            if (rp_val == .object) {
                cfg.rope_theta = getF64(rp_val.object, "rope_theta", cfg.rope_theta);
            }
        }

        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                cfg.mask_token_id = getU32(dc, "mask_token_id", cfg.mask_token_id);
                cfg.block_size = @min(getU32(dc, "block_size", cfg.block_size), @as(u32, max_block_size));
                cfg.conv_group = getU32(dc, "conv_group_size", getU32(dc, "conv_group", cfg.conv_group));
                cfg.selector_rank = getU32(dc, "selector_rank", cfg.selector_rank);
                parseTargetLayers(dc, &cfg);
            }
        }
        parseTargetLayers(root, &cfg);
        cfg.trained_block = @min(getU32(root, "trained_block_size", cfg.block_size), cfg.block_size);
        return cfg;
    }
};

fn parseTargetLayers(obj: std.json.ObjectMap, cfg: *DFlashConfig) void {
    const val = obj.get("target_layer_ids") orelse return;
    if (val != .array or val.array.items.len == 0) return;
    const cnt = @min(val.array.items.len, max_target_layers);
    for (0..cnt) |i| {
        if (val.array.items[i] == .integer and val.array.items[i].integer >= 0) {
            cfg.target_layer_ids[i] = @intCast(val.array.items[i].integer);
        }
    }
    cfg.num_target_layers = cnt;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        .float => |f| if (f >= 0) @intFromFloat(f) else fallback,
        else => fallback,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn getF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

pub const TopkEntry = extern struct {
    token: u32 = 0,
    score: f32 = -std.math.inf(f32),
};

pub const DraftBlock = struct {
    tokens: [max_block_size]u32 = @splat(0),
    len: usize = 0,
    topk_tokens: [max_block_size * topk_k]u32 = @splat(0),
    topk_scores: [max_block_size * topk_k]f32 = @splat(-std.math.inf(f32)),

    pub fn slice(self: *const DraftBlock) []const u32 {
        return self.tokens[0..self.len];
    }
};

pub const DraftTree = struct {
    pub const max_nodes = 64;
    count: usize = 0,
    tokens: [max_nodes]u32 = @splat(0),
    parents: [max_nodes]i32 = @splat(-1),
    scores: [max_nodes]f64 = @splat(0.0),
};

const DynConvParams = extern struct {
    rows: u32,
    width: u32,
    conv_group: u32,
    block: u32,
    branch: u32,
    eps: f32,
};

const DflashPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    is_ctx: u32,
    base_pos: u32,
    window: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    eps: f32,
};

const DflashAttnParams = extern struct {
    block_rows: u32,
    trained_block: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    ctx_begin: u32,
    ctx_end: u32,
    window: u32,
    scale: f32,
    _pad: u32 = 0,
};

const TopkParams = extern struct {
    rows: u32,
    span0_len: u32,
    span1_len: u32,
    span1_base: u32,
    spans: u32,
    _pad: u32 = 0,
};

const GatherTapParams = extern struct {
    count: u32,
    hidden: u32,
    num_taps: u32,
    tap_idx: u32,
    ring_start: u32,
    window: u32,
};

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_buf, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_buf, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_buf, b.constU32(0));
}

fn emitWgMax(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_buf: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_max = b.subgroupFMax(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_buf, sg_id, sg_max);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fMax(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_buf, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_buf, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_buf, b.constU32(0));
}

// Convert flat BF16 tap slice to F32 for low-row GEMV path. Grid: (ceil(n_elems/256), 1, 1).
pub fn buildDflashBf16ToF32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_bf16 = b.loadSlot(0);
    const dst_f32 = b.loadSlot(1);
    const n_elems = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, n_elems));
    b.ret();
    b.ifEnd(oob);

    b.storeF32(b.addrF32(dst_f32, gid), b.loadBf16AsF32(b.addrU16(src_bf16, gid)));
    return try b.finish();
}

// Row-wise overflow-safe BF16 -> FP16 cast for raw target tap rows feeding fc + hidden_norm. Grid: (rows, 1, 1).
pub fn buildDflashBf16RowToF16Safe(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_max = b.declareWorkgroupArray(tf32, 64);

    const src_bf16 = b.loadSlot(0);
    const dst_f16 = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const width = b.loadSlotU32Hi(2);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const max_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(i, width));
    const xv = b.loadBf16AsF32(b.addr2D(src_bf16, row, width, i, 1));
    b.storeVar(max_v, b.fMax(b.loadVar(max_v, tf32), b.fAbs(xv)));
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const row_max = emitWgMax(&b, b.loadVar(max_v, tf32), 256, lid, shared_max);
    const cap = b.constF32(16384.0);
    const scale = b.select(tf32, b.fGt(row_max, cap), b.fdiv(cap, row_max), b.constF32(1.0));

    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const j = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(j, width));
    const x2 = b.loadBf16AsF32(b.addr2D(src_bf16, row, width, j, 1));
    const safe_v = b.fClamp(b.fmul(x2, scale), b.constF32(-65504.0), b.constF32(65504.0));
    b.storeF32AsF16(b.addr2D(dst_f16, row, width, j, 1), safe_v);
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

// Gather selected rows from one target F32 hidden tap into the BF16 circular tap ring.
pub fn buildDflashGatherTaps(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_tap = b.loadSlot(0);
    const rows_u32 = b.loadSlot(1);
    const ring_bf16 = b.loadSlot(2);
    const params = b.loadSlot(3);

    const count = loadParamU32(&b, params, 0);
    const hidden = loadParamU32(&b, params, 4);
    const num_taps = loadParamU32(&b, params, 8);
    const tap_idx = loadParamU32(&b, params, 12);
    const ring_start = loadParamU32(&b, params, 16);
    const window = loadParamU32(&b, params, 20);

    const d = b.globalIdX();
    const k = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, hidden), b.uGe(k, count)));
    b.ret();
    b.ifEnd(oob);

    const src_row = b.loadU32(b.addrU32(rows_u32, k));
    const val = b.loadF32(b.addr2D(src_tap, src_row, hidden, d, 2));
    const slot = b.umod32(b.uadd(ring_start, k), window);
    const tap_stride = b.umul(num_taps, hidden);
    const dst_col = b.uadd(b.umul(tap_idx, hidden), d);
    b.storeF32AsBf16(b.addr2D(ring_bf16, slot, tap_stride, dst_col, 1), val);

    return try b.finish();
}

// Branch 0: 2-tap grouped dynamic causal conv (x_f32, dyn_f32, base_k_bf16 -> out_f32).
pub fn buildDflashDynConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const dyn_addr = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const rows = loadParamU32(&b, params, 0);
    const width = loadParamU32(&b, params, 4);
    const conv_group = loadParamU32(&b, params, 8);
    const block = loadParamU32(&b, params, 12);
    const branch = loadParamU32(&b, params, 16);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, width), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const n_cg = b.udiv32(width, conv_group);
    const dyn_stride = b.shl32(n_cg, b.constU32(2));
    const cg = b.udiv32(col, conv_group);
    const b2 = b.shl32(branch, b.constU32(1));
    const b2p1 = b.uadd(b2, b.constU32(1));

    const bk0 = b.loadBf16AsF32(b.addr2D(base_k, b2, width, col, 1));
    const bk1 = b.loadBf16AsF32(b.addr2D(base_k, b2p1, width, col, 1));
    const d0 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2, n_cg), cg), 2));
    const d1 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2p1, n_cg), cg), 2));

    const x_cur = b.loadF32(b.addr2D(x_addr, row, width, col, 2));
    const has_prev = b.iNotEqual(b.umod32(row, block), b.constU32(0));
    const prev_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_p = b.ifBegin(has_prev);
    b.storeVar(prev_v, b.loadF32(b.addr2D(x_addr, b.usub(row, b.constU32(1)), width, col, 2)));
    b.ifEnd(if_p);

    const w0 = b.fadd(bk0, d0);
    const w1 = b.fadd(bk1, d1);
    const y = b.fma(w0, x_cur, b.fmul(w1, b.loadVar(prev_v, tf32)));
    b.storeF32(b.addr2D(out_addr, row, width, col, 2), y);

    return try b.finish();
}

// Branch 1: fused 2-tap dynamic causal conv + residual add (h += conv(x)) + RMSNorm -> normed.
pub fn buildDflashDynConvAddRms(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const dyn_addr = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const h_addr = b.loadSlot(3);
    const norm_w = b.loadSlot(4);
    const normed_addr = b.loadSlot(5);
    const params = b.loadSlot(6);

    const rows = loadParamU32(&b, params, 0);
    const width = loadParamU32(&b, params, 4);
    const conv_group = loadParamU32(&b, params, 8);
    const block = loadParamU32(&b, params, 12);
    const branch = loadParamU32(&b, params, 16);
    const eps = loadParamF32(&b, params, 20);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const n_cg = b.udiv32(width, conv_group);
    const dyn_stride = b.shl32(n_cg, b.constU32(2));
    const b2 = b.shl32(branch, b.constU32(1));
    const b2p1 = b.uadd(b2, b.constU32(1));
    const has_prev = b.iNotEqual(b.umod32(row, block), b.constU32(0));
    const prev_row = b.select(tu32, has_prev, b.usub(row, b.constU32(1)), b.constU32(0));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(i, width));

    const cg = b.udiv32(i, conv_group);
    const bk0 = b.loadBf16AsF32(b.addr2D(base_k, b2, width, i, 1));
    const bk1 = b.loadBf16AsF32(b.addr2D(base_k, b2p1, width, i, 1));
    const d0 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2, n_cg), cg), 2));
    const d1 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2p1, n_cg), cg), 2));
    const x_cur = b.loadF32(b.addr2D(x_addr, row, width, i, 2));
    const x_prv = b.select(tf32, has_prev, b.loadF32(b.addr2D(x_addr, prev_row, width, i, 2)), b.constF32(0.0));
    const c_val = b.fma(b.fadd(bk0, d0), x_cur, b.fmul(b.fadd(bk1, d1), x_prv));

    const h_ptr = b.addr2D(h_addr, row, width, i, 2);
    const hv = b.fadd(b.loadF32(h_ptr), c_val);
    b.storeF32(h_ptr, hv);
    b.storeVar(sq_v, b.fma(hv, hv, b.loadVar(sq_v, tf32)));

    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, width)), eps));

    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const j = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(j, width));
    const hv2 = b.loadF32(b.addr2D(h_addr, row, width, j, 2));
    const nw = b.loadBf16AsF32(b.addrU16(norm_w, j));
    b.storeF32(b.addr2D(normed_addr, row, width, j, 2), b.fmul(b.fmul(hv2, inv), nw));
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

// DFlash2 Q/K RMSNorm + full head_dim split-half RoPE + BF16 KV ring/block store.
pub fn buildDflashQkRopeStore(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_vec = b.declareWorkgroupArray(tf32, 256);
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const q_in = b.loadSlot(0);
    const k_in = b.loadSlot(1);
    const v_in = b.loadSlot(2);
    const q_norm = b.loadSlot(3);
    const k_norm = b.loadSlot(4);
    const inv_freq = b.loadSlot(5);
    const q_out = b.loadSlot(6);
    const k_out = b.loadSlot(7);
    const v_out = b.loadSlot(8);
    const params = b.loadSlot(9);

    const rows = loadParamU32(&b, params, 0);
    const num_heads = loadParamU32(&b, params, 4);
    const num_kv_heads = loadParamU32(&b, params, 8);
    const head_dim = loadParamU32(&b, params, 12);
    const is_ctx = loadParamU32(&b, params, 16);
    const base_pos = loadParamU32(&b, params, 20);
    const window = loadParamU32(&b, params, 24);
    const has_q_norm = loadParamU32(&b, params, 28);
    const has_k_norm = loadParamU32(&b, params, 32);
    const eps = loadParamF32(&b, params, 36);

    const idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const ctx_mode = b.iNotEqual(is_ctx, b.constU32(0));
    const max_x = b.select(tu32, ctx_mode, num_kv_heads, b.uadd(num_heads, num_kv_heads));
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.uGe(idx, max_x)));
    b.ret();
    b.ifEnd(oob);

    const half_d = b.shr32(head_dim, b.constU32(1));
    const pos_f = b.uToF(tf32, b.uadd(base_pos, row));
    const is_q = b.logicalAnd(b.logicalNot(ctx_mode), b.uLt(idx, num_heads));

    const d_v = b.declVar(tu32);
    const sq_v = b.declVar(tf32);

    var if_q = b.ifBegin(is_q);
    const q_src = b.addU64(q_in, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), idx)), b.u32ToU64(head_dim)), 2));
    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp_ql = b.loopBegin();
    const dq = b.loadVar(d_v, tu32);
    b.loopCond(lp_ql, b.uLt(dq, head_dim));
    const qv = b.loadF32(b.addrF32(q_src, dq));
    b.storeWorkgroup(shared_vec, dq, qv);
    b.storeVar(sq_v, b.fma(qv, qv, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ql);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_ql);

    const if_qn = b.ifBegin(b.iNotEqual(has_q_norm, b.constU32(0)));
    const q_tot = emitWgSum(&b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const q_inv = b.inverseSqrt(b.fadd(b.fdiv(q_tot, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_qnm = b.loopBegin();
    const dqn = b.loadVar(d_v, tu32);
    b.loopCond(lp_qnm, b.uLt(dqn, head_dim));
    const qnw = b.loadBf16AsF32(b.addrU16(q_norm, dqn));
    b.storeWorkgroup(shared_vec, dqn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dqn), q_inv), qnw));
    b.loopContinue(lp_qnm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_qnm);
    b.ifEnd(if_qn);
    b.workgroupBarrier();

    const q_dst = b.addU64(q_out, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), idx)), b.u32ToU64(head_dim)), 2));
    b.storeVar(d_v, lid);
    const lp_qr = b.loopBegin();
    const dqr = b.loadVar(d_v, tu32);
    b.loopCond(lp_qr, b.uLt(dqr, half_d));
    const ang = b.fmul(pos_f, b.loadF32(b.addrF32(inv_freq, dqr)));
    const cs = b.cos(ang);
    const sn = b.sin(ang);
    const v0 = b.loadWorkgroup(shared_vec, dqr);
    const v1 = b.loadWorkgroup(shared_vec, b.uadd(dqr, half_d));
    b.storeF32(b.addrF32(q_dst, dqr), b.fsub(b.fmul(v0, cs), b.fmul(v1, sn)));
    b.storeF32(b.addrF32(q_dst, b.uadd(dqr, half_d)), b.fadd(b.fmul(v1, cs), b.fmul(v0, sn)));
    b.loopContinue(lp_qr);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_qr);

    b.elseBegin(&if_q);

    const kh = b.select(tu32, ctx_mode, idx, b.usub(idx, num_heads));
    const kv_in_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_src = b.addU64(k_in, b.shlU64(kv_in_idx, 2));
    const v_src = b.addU64(v_in, b.shlU64(kv_in_idx, 2));

    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp_kl = b.loopBegin();
    const dk = b.loadVar(d_v, tu32);
    b.loopCond(lp_kl, b.uLt(dk, head_dim));
    const kv = b.loadF32(b.addrF32(k_src, dk));
    b.storeWorkgroup(shared_vec, dk, kv);
    b.storeVar(sq_v, b.fma(kv, kv, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_kl);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_kl);

    const if_kn = b.ifBegin(b.iNotEqual(has_k_norm, b.constU32(0)));
    const k_tot = emitWgSum(&b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const k_inv = b.inverseSqrt(b.fadd(b.fdiv(k_tot, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_knm = b.loopBegin();
    const dkn = b.loadVar(d_v, tu32);
    b.loopCond(lp_knm, b.uLt(dkn, head_dim));
    const knw = b.loadBf16AsF32(b.addrU16(k_norm, dkn));
    b.storeWorkgroup(shared_vec, dkn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dkn), k_inv), knw));
    b.loopContinue(lp_knm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_knm);
    b.ifEnd(if_kn);
    b.workgroupBarrier();

    const dst_slot = b.select(tu32, ctx_mode, b.umod32(b.uadd(base_pos, row), window), row);
    const dst_elem = b.mulU64(b.u32ToU64(b.uadd(b.umul(dst_slot, num_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_dst = b.addU64(k_out, b.shlU64(dst_elem, 1));
    const v_dst = b.addU64(v_out, b.shlU64(dst_elem, 1));

    b.storeVar(d_v, lid);
    const lp_kr = b.loopBegin();
    const dkr = b.loadVar(d_v, tu32);
    b.loopCond(lp_kr, b.uLt(dkr, half_d));
    const kang = b.fmul(pos_f, b.loadF32(b.addrF32(inv_freq, dkr)));
    const kcs = b.cos(kang);
    const ksn = b.sin(kang);
    const k0 = b.loadWorkgroup(shared_vec, dkr);
    const k1 = b.loadWorkgroup(shared_vec, b.uadd(dkr, half_d));
    b.storeF32AsBf16(b.addrU16(k_dst, dkr), b.fsub(b.fmul(k0, kcs), b.fmul(k1, ksn)));
    b.storeF32AsBf16(b.addrU16(k_dst, b.uadd(dkr, half_d)), b.fadd(b.fmul(k1, kcs), b.fmul(k0, ksn)));
    b.loopContinue(lp_kr);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_kr);

    b.storeVar(d_v, lid);
    const lp_vc = b.loopBegin();
    const dvc = b.loadVar(d_v, tu32);
    b.loopCond(lp_vc, b.uLt(dvc, head_dim));
    b.storeF32AsBf16(b.addrU16(v_dst, dvc), b.loadF32(b.addrF32(v_src, dvc)));
    b.loopContinue(lp_vc);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vc);

    b.ifEnd(if_q);
    return try b.finish();
}

// DFlash2 sliding-window + block GQA FlashAttention (F32 Q, BF16 KV ring & block -> F32 out).
pub fn buildDflashAttn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 1024);

    const q_block = b.loadSlot(0);
    const k_ctx = b.loadSlot(1);
    const v_ctx = b.loadSlot(2);
    const k_block = b.loadSlot(3);
    const v_block = b.loadSlot(4);
    const out_addr = b.loadSlot(5);
    const params = b.loadSlot(6);

    const block_rows = loadParamU32(&b, params, 0);
    const trained_block = loadParamU32(&b, params, 4);
    const num_heads = loadParamU32(&b, params, 8);
    const num_kv_heads = loadParamU32(&b, params, 12);
    const head_dim = loadParamU32(&b, params, 16);
    const ctx_begin = loadParamU32(&b, params, 20);
    const ctx_end = loadParamU32(&b, params, 24);
    const window = loadParamU32(&b, params, 28);
    const scale = loadParamF32(&b, params, 32);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, block_rows)));
    b.ret();
    b.ifEnd(oob);

    const ratio = b.uMax(tu32, b.udiv32(num_heads, num_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, ratio);
    const q_ptr = b.addU64(q_block, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), head)), b.u32ToU64(head_dim)), 2));

    const q_pos = b.uadd(ctx_end, row);
    const win_min = b.select(tu32, b.uGt(b.uadd(q_pos, b.constU32(1)), window), b.usub(b.uadd(q_pos, b.constU32(1)), window), b.constU32(0));
    const c_start = b.uMax(tu32, ctx_begin, win_min);
    const c_count = b.select(tu32, b.uGt(ctx_end, c_start), b.usub(ctx_end, c_start), b.constU32(0));
    const b_limit = b.select(tu32, b.uLt(row, trained_block), b.uMin(tu32, trained_block, block_rows), block_rows);
    const total_k = b.uadd(c_count, b_limit);

    const wy_base = b.shl32(wy, b.constU32(8));
    const d_v = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(wy_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    const kv_stride64 = b.u32ToU64(b.umul(num_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const kp_v = b.declVar(b.typeU64());
    const vp_v = b.declVar(b.typeU64());

    const idx_v = b.declVarInit(tu32, wy);
    const lp_k = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp_k, b.uLt(idx, total_k));

    var if_ctx = b.ifBegin(b.uLt(idx, c_count));
    const slot = b.umod32(b.uadd(c_start, idx), window);
    const c_elem = b.addU64(b.mulU64(b.u32ToU64(slot), kv_stride64), kh_off64);
    b.storeVar(kp_v, b.addU64(k_ctx, b.shlU64(c_elem, 1)));
    b.storeVar(vp_v, b.addU64(v_ctx, b.shlU64(c_elem, 1)));
    b.elseBegin(&if_ctx);
    const b_slot = b.usub(idx, c_count);
    const b_elem = b.addU64(b.mulU64(b.u32ToU64(b_slot), kv_stride64), kh_off64);
    b.storeVar(kp_v, b.addU64(k_block, b.shlU64(b_elem, 1)));
    b.storeVar(vp_v, b.addU64(v_block, b.shlU64(b_elem, 1)));
    b.ifEnd(if_ctx);

    const kp = b.loadVar(kp_v, b.typeU64());
    const vp = b.loadVar(vp_v, b.typeU64());

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qv = b.fmul(b.loadF32(b.addrF32(q_ptr, dd)), scale);
    const kv = b.loadBf16AsF32(b.addrU16(kp, dd));
    b.storeVar(dot_v, b.fma(qv, kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    const score = emitWave32Sum(&b, b.loadVar(dot_v, tf32));
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_f = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, score);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_f);
    const new_m = b.fMax(cur_m, score);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(score, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_f);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_v = b.loopBegin();
    const dv = b.loadVar(d_v, tu32);
    b.loopCond(lp_v, b.uLt(dv, head_dim));
    const a_slot = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, a_slot);
    const vv = b.loadBf16AsF32(b.addrU16(vp, dv));
    b.storeWorkgroup(shared_acc, a_slot, b.fma(prev_a, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_v);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_k);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(4)));
    b.loopEnd(lp_k);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| ws[s] = b.fmul(ws[s], inv_l);

    const out_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), head)), b.u32ToU64(head_dim)), 2));
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        o = b.fma(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(s * 256)), dout)), ws[s], o);
    }
    b.storeF32(b.addrF32(out_ptr, dout), o);
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

// Selector BF16 projection: [rows, k] f32 x [n, k] bf16^T -> [rows, n] f32. Grid: (ceil(n/8), rows, 1).
pub fn buildDflashSelectorProj(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const y_addr = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const col = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(3)), wy);
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, n_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addU64(x_addr, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(k_dim)), 2));
    const w_row = b.addU64(w_addr, b.shlU64(b.mulU64(b.u32ToU64(col), b.u32ToU64(k_dim)), 1));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, k_dim));
    b.storeVar(acc_v, b.fma(b.loadF32(b.addrF32(x_row, i)), b.loadBf16AsF32(b.addrU16(w_row, i)), b.loadVar(acc_v, tf32)));
    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    const sum = emitWave32Sum(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(y_addr, row, n_dim, col, 2), sum);
    b.ifEnd(if_l0);

    return try b.finish();
}

// Stage 1 GPU Top-16 extraction over 1 or 2 FP32 logit spans. Grid: (spans, rows, 1).
pub fn buildDflashTopk16Span(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_v = b.declareWorkgroupArray(tf32, 256);
    const shared_i = b.declareWorkgroupArray(tu32, 256);
    const picked = b.declareWorkgroupArray(tu32, 16);

    const logits0 = b.loadSlot(0);
    const logits1 = b.loadSlot(1);
    const partials = b.loadSlot(2);
    const params = b.loadSlot(3);

    const rows = loadParamU32(&b, params, 0);
    const span0_len = loadParamU32(&b, params, 4);
    const span1_len = loadParamU32(&b, params, 8);
    const span1_base = loadParamU32(&b, params, 12);
    const spans = loadParamU32(&b, params, 16);

    const span = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(span, spans), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const total_v = b.uadd(span0_len, span1_len);
    const span_len = b.udiv32(b.usub(b.uadd(total_v, spans), b.constU32(1)), spans);
    const start = b.umul(span, span_len);
    const end = b.uMin(tu32, total_v, b.uadd(start, span_len));

    const l0_row = b.addU64(logits0, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(span0_len)), 2));
    const l1_row = b.addU64(logits1, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(span1_len)), 2));

    const neg_inf = b.constF32(-3.4028234e38);
    const sentinel = b.constU32(0xFFFFFFFF);
    const exp_mask = b.constU32(0x7F800000);

    const k_v = b.declVarInit(tu32, b.constU32(0));
    const bv_v = b.declVar(tf32);
    const bi_v = b.declVar(tu32);
    const idx_v = b.declVar(tu32);
    const j_v = b.declVar(tu32);
    const skip_v = b.declVar(b.typeBool());
    const val_v = b.declVar(tf32);
    const tok_v = b.declVar(tu32);

    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, b.constU32(16)));

    b.storeVar(bv_v, neg_inf);
    b.storeVar(bi_v, sentinel);
    b.storeVar(idx_v, b.uadd(start, lid));

    const lp_i = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp_i, b.uLt(idx, end));

    b.storeVar(skip_v, b.constBool(false));
    b.storeVar(j_v, b.constU32(0));
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, k));
    const if_eq = b.ifBegin(b.iEqual(b.loadWorkgroup(picked, j), idx));
    b.storeVar(skip_v, b.constBool(true));
    b.loopBreak(lp_j);
    b.ifEnd(if_eq);
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);

    const if_ok = b.ifBegin(b.logicalNot(b.loadVar(skip_v, b.typeBool())));
    var if_s0 = b.ifBegin(b.uLt(idx, span0_len));
    b.storeVar(val_v, b.loadF32(b.addrF32(l0_row, idx)));
    b.elseBegin(&if_s0);
    b.storeVar(val_v, b.loadF32(b.addrF32(l1_row, b.usub(idx, span0_len))));
    b.ifEnd(if_s0);

    const v = b.loadVar(val_v, tf32);
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(bv_v, tf32);
    const cur_i = b.loadVar(bi_v, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(bv_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(bi_v, b.select(tu32, wins, idx, cur_i));
    b.ifEnd(if_ok);

    b.loopContinue(lp_i);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), b.constU32(256)));
    b.loopEnd(lp_i);

    b.storeWorkgroup(shared_v, lid, b.loadVar(bv_v, tf32));
    b.storeWorkgroup(shared_i, lid, b.loadVar(bi_v, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const oth = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_v, lid);
        const ai = b.loadWorkgroup(shared_i, lid);
        const bv = b.loadWorkgroup(shared_v, oth);
        const bi = b.loadWorkgroup(shared_i, oth);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_v, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_i, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const win_i = b.loadWorkgroup(shared_i, b.constU32(0));
    const win_v = b.loadWorkgroup(shared_v, b.constU32(0));
    b.storeWorkgroup(picked, k, win_i);
    const real_tok = b.select(
        tu32,
        b.iEqual(win_i, sentinel),
        sentinel,
        b.select(tu32, b.uLt(win_i, span0_len), win_i, b.uadd(span1_base, b.usub(win_i, span0_len))),
    );
    b.storeVar(tok_v, real_tok);
    const out_idx = b.uadd(b.shl32(b.uadd(b.umul(row, spans), span), b.constU32(4)), k);
    const entry_addr = b.addU64(partials, b.shlU64(b.u32ToU64(out_idx), 3));
    b.storeU32(entry_addr, b.loadVar(tok_v, tu32));
    b.storeF32(b.addrOff(entry_addr, b.constU64(4)), win_v);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

// Stage 2 GPU Top-16 merge over 16 * 16 = 256 partial entries per row. Grid: (rows, 1, 1).
pub fn buildDflashTopk16Merge(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const vals = b.declareWorkgroupArray(tf32, 256);
    const toks = b.declareWorkgroupArray(tu32, 256);
    const red_v = b.declareWorkgroupArray(tf32, 256);
    const red_s = b.declareWorkgroupArray(tu32, 256);

    const partials = b.loadSlot(0);
    const out_addr = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const row_src = b.addU64(partials, b.shlU64(b.mulU64(b.u32ToU64(row), b.constU64(256)), 3));
    const e_ptr = b.addU64(row_src, b.shlU64(b.u32ToU64(lid), 3));
    b.storeWorkgroup(toks, lid, b.loadU32(e_ptr));
    b.storeWorkgroup(vals, lid, b.loadF32(b.addrOff(e_ptr, b.constU64(4))));
    b.workgroupBarrier();

    const neg_inf = b.constF32(-3.4028234e38);
    const sentinel = b.constU32(0xFFFFFFFF);
    const k_v = b.declVarInit(tu32, b.constU32(0));

    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, b.constU32(16)));

    b.storeWorkgroup(red_v, lid, b.loadWorkgroup(vals, lid));
    b.storeWorkgroup(red_s, lid, lid);
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_r = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const oth = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(red_v, lid);
        const as = b.loadWorkgroup(red_s, lid);
        const at = b.loadWorkgroup(toks, as);
        const bv = b.loadWorkgroup(red_v, oth);
        const bs = b.loadWorkgroup(red_s, oth);
        const bt = b.loadWorkgroup(toks, bs);
        const b_valid = b.iNotEqual(bt, sentinel);
        const a_empty = b.iEqual(at, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bt, at))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(red_v, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(red_s, lid, b.select(tu32, b_wins, bs, as));
        b.ifEnd(if_r);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const best_slot = b.loadWorkgroup(red_s, b.constU32(0));
    const best_v = b.loadWorkgroup(red_v, b.constU32(0));
    const best_t = b.loadWorkgroup(toks, best_slot);
    const out_idx = b.uadd(b.shl32(row, b.constU32(4)), k);
    const dst = b.addU64(out_addr, b.shlU64(b.u32ToU64(out_idx), 3));
    b.storeU32(dst, b.select(tu32, b.iEqual(best_t, sentinel), b.constU32(0), best_t));
    b.storeF32(b.addrOff(dst, b.constU64(4)), best_v);
    b.storeWorkgroup(vals, best_slot, neg_inf);
    b.storeWorkgroup(toks, best_slot, sentinel);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

const DflashLayer = struct {
    input_norm: BufferRef = .{},
    post_norm: BufferRef = .{},
    q_norm: ?BufferRef = null,
    k_norm: ?BufferRef = null,
    attn_conv_base: ?BufferRef = null,
    mlp_conv_base: ?BufferRef = null,
    attn_conv_proj: ?LinearWeight = null,
    mlp_conv_proj: ?LinearWeight = null,
    q_proj: LinearWeight = undefined,
    k_proj: LinearWeight = undefined,
    v_proj: LinearWeight = undefined,
    o_proj: LinearWeight = undefined,
    gate_proj: LinearWeight = undefined,
    up_proj: LinearWeight = undefined,
    down_proj: LinearWeight = undefined,
    k_ctx: Buffer = .{},
    v_ctx: Buffer = .{},
};

const CacheWriteState = struct {
    writer: *pcache.Writer,
    enabled: bool = false,
    bytes: usize = 0,
    const max_bytes: usize = 16 * 1024 * 1024 * 1024;

    fn recordBytes(self: *CacheWriteState, stem: []const u8, n: u32, k: u32, data: []const u8) void {
        if (!self.enabled) return;
        if (stem.len == 0 or stem.len >= pcache.max_name_len or self.bytes + data.len > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addBytes(stem, n, k, pcache.FORMAT_QK4_256, data) catch {
            self.enabled = false;
            return;
        };
        self.bytes += data.len;
    }

    fn recordGpu(self: *CacheWriteState, ctx: *gpu.Context, stem: []const u8, n: u32, k: u32, buf: Buffer, byte_len: usize) void {
        if (!self.enabled) return;
        if (stem.len == 0 or stem.len >= pcache.max_name_len or self.bytes + byte_len > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addGpuBuffer(ctx, stem, n, k, buf, 0, byte_len) catch {
            self.enabled = false;
            return;
        };
        self.bytes += byte_len;
    }
};

fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeDflashFingerprint(a: std.mem.Allocator, drafter_dir: []const u8, c: DFlashConfig, maps: []const []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, "dflash_qk4_v1");
    fnvUpdate(&h, &pcache.cache_magic);
    const ver = pcache.cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, drafter_dir);
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.num_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.num_kv_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.head_dim));
    fnvUpdate(&h, std.mem.asBytes(&c.conv_group));
    const n_taps: u32 = @intCast(c.num_target_layers);
    fnvUpdate(&h, std.mem.asBytes(&n_taps));

    if (std.fs.path.join(a, &.{ drafter_dir, "config.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    if (std.fs.path.join(a, &.{ drafter_dir, "model.safetensors.index.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    const shard_cnt: u64 = maps.len;
    fnvUpdate(&h, std.mem.asBytes(&shard_cnt));
    for (maps) |m| {
        const sz: u64 = m.len;
        fnvUpdate(&h, std.mem.asBytes(&sz));
    }
    return h;
}

pub fn dflashCachePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    var base_owned: ?[]u8 = null;
    defer if (base_owned) |b| a.free(b);

    const pack_dir: []u8 = if (os.getEnv("VULKAN_TF_CACHE_DIR")) |ev|
        try std.fs.path.join(a, &.{ ev, "pack_cache" })
    else blk: {
        const cdir = try os.getCacheDir(a);
        base_owned = cdir;
        break :blk try std.fs.path.join(a, &.{ cdir, "pack_cache" });
    };
    defer a.free(pack_dir);
    os.ensureDir(a, pack_dir);

    var fname_buf: [40]u8 = undefined;
    const fname = std.fmt.bufPrint(&fname_buf, "dflash_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}

const DispatchResult = struct {
    f16_ready: bool = false,
    used_splitk: bool = false,
};

pub fn useM16V4(env_raw: ?[]const u8, has_pipe: bool) bool {
    return model_mod.useM16V4(env_raw, has_pipe);
}

pub const DrafterQk4Tier = enum {
    gemv,
    wmma_m16_v4,
    wmma_m16,
    wmma_m64,
    gemm_m8,
};

pub const DrafterQk4Caps = struct {
    has_m16: bool = false,
    has_m16_v4: bool = false,
    has_m64: bool = false,
    use_m16_v4: bool = false,
};

pub fn selectDrafterQk4Tier(rows: u32, caps: DrafterQk4Caps) DrafterQk4Tier {
    if (rows <= 1) return .gemv;
    if (rows <= 16) {
        if (caps.use_m16_v4 and caps.has_m16_v4) return .wmma_m16_v4;
        if (caps.has_m16) return .wmma_m16;
    } else if (caps.has_m64) {
        return .wmma_m64;
    }
    return .gemm_m8;
}

pub const DFlashDrafter = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    target: *Model,
    c: DFlashConfig,
    has_dyn_conv: bool = false,
    has_selector: bool = false,
    use_trimmed_head: bool = false,
    use_wmma: bool = false,
    use_m16_v4: bool = false,

    p_embed: Pipeline,
    p_rms_norm: Pipeline,
    p_add_rms_norm: Pipeline,
    p_swiglu: Pipeline,
    p_f32_to_f16: Pipeline,
    p_bf16_to_f32: Pipeline,
    p_bf16_to_f16_safe: Pipeline,
    p_gemv_qk4: Pipeline,
    p_gemm_qk4_m8: Pipeline,
    p_gemm_wmma_qk4: ?Pipeline = null,
    p_gemm_wmma_qk4_m16: ?Pipeline = null,
    p_gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    p_splitk_reduce: ?Pipeline = null,
    p_gemm_q4: Pipeline,
    p_gemm_wmma_q4: ?Pipeline = null,
    p_gemv_q4: Pipeline,
    p_head_gemv_q4: ?Pipeline = null,
    p_head_gemm_q4: ?Pipeline = null,
    p_head_wmma_q4: ?Pipeline = null,
    p_gemv_bf16: ?Pipeline = null,
    p_gemm_wmma_bf16: ?Pipeline = null,
    p_gemv_f16: ?Pipeline = null,
    p_gemm_simd_f16: ?Pipeline = null,
    p_gemm_wmma_f16_nt: ?Pipeline = null,
    p_gemv_q8: ?Pipeline = null,
    p_gemm_wmma_q8: ?Pipeline = null,
    p_gather_taps: Pipeline,
    p_dyn_conv: Pipeline,
    p_dyn_conv_add_rms: Pipeline,
    p_qk_rope_store: Pipeline,
    p_attn: Pipeline,
    p_sel_proj: Pipeline,
    p_topk_span: Pipeline,
    p_topk_merge: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    pack_cache: ?pcache.PackCache = null,
    qk4_packed_tensors: usize = 0,
    qk4_cache_hits: usize = 0,
    fc: LinearWeight = undefined,
    hidden_norm: BufferRef = .{},
    final_norm: BufferRef = .{},
    sel_hidden_proj: ?BufferRef = null,
    layers: []DflashLayer,

    pred_codebook: []u16 = &.{},
    succ_codebook: []u16 = &.{},

    ring_buf: Buffer = .{},
    tap_rows_buf: Buffer = .{},
    tokens_buf: Buffer = .{},
    h_buf: Buffer = .{},
    normed_buf: Buffer = .{},
    conv_out_buf: Buffer = .{},
    dyn_buf: Buffer = .{},
    ctx_tap_f32_buf: Buffer = .{},
    ctx_h_buf: Buffer = .{},
    ctx_normed_buf: Buffer = .{},
    ctx_k_buf: Buffer = .{},
    ctx_v_buf: Buffer = .{},
    x_f16_buf: Buffer = .{},
    splitk_buf: Buffer = .{},
    q_proj_buf: Buffer = .{},
    k_proj_buf: Buffer = .{},
    v_proj_buf: Buffer = .{},
    q_block_buf: Buffer = .{},
    k_block_buf: Buffer = .{},
    v_block_buf: Buffer = .{},
    attn_out_buf: Buffer = .{},
    delta_buf: Buffer = .{},
    mlp_gate_buf: Buffer = .{},
    mlp_up_buf: Buffer = .{},
    act_buf: Buffer = .{},
    inv_freq_buf: Buffer = .{},
    logits0_buf: Buffer = .{},
    logits1_buf: Buffer = .{},
    sel_proj_out_buf: Buffer = .{},
    topk_partials_buf: Buffer = .{},
    topk_out_buf: Buffer = .{},

    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    committed_end: u64 = 0,

    cand_tokens: [max_block_size * topk_k]u32 = @splat(0),
    cand_unary: [max_block_size * topk_k]f32 = @splat(-std.math.inf(f32)),
    cand_proj: [max_block_size * 256]f32 = @splat(0.0),
    last_draft_ms: f64 = 0.0,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, target: *Model, drafter_dir: []const u8) !DFlashDrafter {
        const c = try DFlashConfig.load(a, drafter_dir);
        var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
        defer ckpt.close();

        const has_dyn_conv = ckpt.getOptional("layers.0.attention_conv.base_kernel") != null;
        const has_selector = ckpt.getOptional("candidate_selector.predecessor_codebook") != null and
            ckpt.getOptional("candidate_selector.successor_codebook") != null and
            ckpt.getOptional("candidate_selector.hidden_projection.weight") != null;
        const use_trimmed = (target.c.vocab_size == qwen38_vocab);
        const use_wmma = target.use_wmma and ctx.caps.has_wmma_fp16_f32;

        const embed_spv = try kops.buildEmbedLookup(a, target.w.embed.mode);
        defer a.free(embed_spv);
        const rms_spv = try kops.buildRmsNorm(a, .bf16);
        defer a.free(rms_spv);
        const arms_spv = try kops.buildAddRmsNorm(a, .bf16);
        defer a.free(arms_spv);
        const swiglu_spv = try kops.buildSwiGlu(a);
        defer a.free(swiglu_spv);
        const f2h_spv = try kops.buildF32ToF16(a);
        defer a.free(f2h_spv);
        const bf2f_spv = try buildDflashBf16ToF32(a);
        defer a.free(bf2f_spv);
        const bf2h_spv = try buildDflashBf16RowToF16Safe(a);
        defer a.free(bf2h_spv);
        const gv_qk4_spv = try kpack.buildGemvQk4(a);
        defer a.free(gv_qk4_spv);
        const gm_qk4_m8_spv = try kpack.buildGemmQk4M8(a);
        defer a.free(gm_qk4_m8_spv);
        const gm_q4_spv = try kmath.buildGemmQ4(a, 64, true);
        defer a.free(gm_q4_spv);
        const gv_q4_spv = try kmath.buildGemvQ4(a, 64, true);
        defer a.free(gv_q4_spv);
        const gather_spv = try buildDflashGatherTaps(a);
        defer a.free(gather_spv);
        const dc_spv = try buildDflashDynConv(a);
        defer a.free(dc_spv);
        const dca_spv = try buildDflashDynConvAddRms(a);
        defer a.free(dca_spv);
        const qkr_spv = try buildDflashQkRopeStore(a);
        defer a.free(qkr_spv);
        const attn_spv = try buildDflashAttn(a);
        defer a.free(attn_spv);
        const sel_spv = try buildDflashSelectorProj(a);
        defer a.free(sel_spv);
        const tk1_spv = try buildDflashTopk16Span(a);
        defer a.free(tk1_spv);
        const tk2_spv = try buildDflashTopk16Merge(a);
        defer a.free(tk2_spv);

        var d = DFlashDrafter{
            .a = a,
            .ctx = ctx,
            .target = target,
            .c = c,
            .has_dyn_conv = has_dyn_conv,
            .has_selector = has_selector,
            .use_trimmed_head = use_trimmed,
            .use_wmma = use_wmma,
            .p_embed = try ctx.createPipeline(embed_spv, "df_embed", false),
            .p_rms_norm = try ctx.createPipeline(rms_spv, "df_rms", false),
            .p_add_rms_norm = try ctx.createPipeline(arms_spv, "df_add_rms", false),
            .p_swiglu = try ctx.createPipeline(swiglu_spv, "df_swiglu", false),
            .p_f32_to_f16 = try ctx.createPipeline(f2h_spv, "df_f2h", false),
            .p_bf16_to_f32 = try ctx.createPipeline(bf2f_spv, "df_bf2f", false),
            .p_bf16_to_f16_safe = try ctx.createPipeline(bf2h_spv, "df_bf2h", false),
            .p_gemv_qk4 = try ctx.createPipeline(gv_qk4_spv, "df_gemv_qk4", true),
            .p_gemm_qk4_m8 = try ctx.createPipeline(gm_qk4_m8_spv, "df_gemm_qk4_m8", true),
            .p_gemm_q4 = try ctx.createPipeline(gm_q4_spv, "df_gemm_q4", true),
            .p_gemv_q4 = try ctx.createPipeline(gv_q4_spv, "df_gemv_q4", true),
            .p_gather_taps = try ctx.createPipeline(gather_spv, "df_gather_taps", false),
            .p_dyn_conv = try ctx.createPipeline(dc_spv, "df_dyn_conv", false),
            .p_dyn_conv_add_rms = try ctx.createPipeline(dca_spv, "df_dyn_conv_rms", false),
            .p_qk_rope_store = try ctx.createPipeline(qkr_spv, "df_qk_rope", false),
            .p_attn = try ctx.createPipeline(attn_spv, "df_attn", true),
            .p_sel_proj = try ctx.createPipeline(sel_spv, "df_sel_proj", true),
            .p_topk_span = try ctx.createPipeline(tk1_spv, "df_topk_span", false),
            .p_topk_merge = try ctx.createPipeline(tk2_spv, "df_topk_merge", false),
            .layers = try a.alloc(DflashLayer, c.num_layers),
        };
        for (d.layers) |*l| l.* = .{};
        errdefer d.deinit();

        if (use_wmma) {
            const wqk4_spv = try kpack.buildGemmWmmaQk4(a);
            defer a.free(wqk4_spv);
            d.p_gemm_wmma_qk4 = ctx.createPipeline(wqk4_spv, "df_wmma_qk4", true) catch null;

            const wqk4_m16_spv = try kpack.buildGemmWmmaQk4M16(a);
            defer a.free(wqk4_m16_spv);
            d.p_gemm_wmma_qk4_m16 = ctx.createPipeline(wqk4_m16_spv, "df_wmma_qk4_m16", true) catch null;

            const wqk4_m16_v4_spv = try kpack.buildGemmWmmaQk4M16V4(a);
            defer a.free(wqk4_m16_v4_spv);
            d.p_gemm_wmma_qk4_m16_v4 = ctx.createPipeline(wqk4_m16_v4_spv, "df_wmma_qk4_m16_v4", true) catch null;

            if (d.p_gemm_wmma_qk4_m16 != null or d.p_gemm_wmma_qk4_m16_v4 != null) {
                const sk_spv = try kpack.buildSplitKReduce(a);
                defer a.free(sk_spv);
                d.p_splitk_reduce = ctx.createPipeline(sk_spv, "df_splitk_reduce", false) catch null;
            }

            const wq_spv = try kmath.buildGemmWmmaQ4(a, 64, true);
            defer a.free(wq_spv);
            d.p_gemm_wmma_q4 = ctx.createPipeline(wq_spv, "df_wmma_q4", true) catch null;
        }
        d.use_m16_v4 = useM16V4(os.getEnv("VULKAN_TF_M16_V4"), d.p_gemm_wmma_qk4_m16_v4 != null);

        // Compile head pipeline matching target.w.lm_head dtype for fast WMMA >= 4 rows.
        switch (target.w.lm_head.kind) {
            .bf16 => {
                const spv_bf = try kmath.buildGemvBf16(a);
                defer a.free(spv_bf);
                d.p_gemv_bf16 = try ctx.createPipeline(spv_bf, "df_gemv_bf16", true);
                if (use_wmma) {
                    const wbf = try kmath.buildGemmWmmaBf16(a);
                    defer a.free(wbf);
                    d.p_gemm_wmma_bf16 = ctx.createPipeline(wbf, "df_wmma_bf16", true) catch null;
                }
            },
            .f16 => {
                const spv_f16 = try kmath.buildGemvF16(a);
                defer a.free(spv_f16);
                d.p_gemv_f16 = try ctx.createPipeline(spv_f16, "df_gemv_f16", true);
                const simd_f16 = try kmath.buildGemmSimdF16(a);
                defer a.free(simd_f16);
                d.p_gemm_simd_f16 = try ctx.createPipeline(simd_f16, "df_simd_f16", false);
                if (use_wmma) {
                    const db_f16 = try kpack.buildGemmWmmaF16DoubleBuf(a);
                    defer a.free(db_f16);
                    d.p_gemm_wmma_f16_nt = ctx.createPipeline(db_f16, "df_wmma_f16_db", true) catch blk: {
                        const wf16 = try kmath.buildGemmWmmaF16NT(a);
                        defer a.free(wf16);
                        break :blk ctx.createPipeline(wf16, "df_wmma_f16", true) catch null;
                    };
                }
            },
            .q8 => {
                const lm_gs = target.w.lm_head.group_size;
                const lm_bf = target.w.lm_head.scale_is_bf16;
                const spv_q8 = try kmath.buildGemvQ8(a, lm_gs, lm_bf);
                defer a.free(spv_q8);
                d.p_gemv_q8 = try ctx.createPipeline(spv_q8, "df_gemv_q8", true);
                if (use_wmma) {
                    const wq8 = try kmath.buildGemmWmmaQ8(a, lm_gs, lm_bf);
                    defer a.free(wq8);
                    d.p_gemm_wmma_q8 = ctx.createPipeline(wq8, "df_wmma_q8", true) catch null;
                }
            },
            .q4 => {
                const lm_gs = target.w.lm_head.group_size;
                const lm_bf = target.w.lm_head.scale_is_bf16;
                if (lm_gs != 64 or !lm_bf) {
                    const hgv = try kmath.buildGemvQ4(a, lm_gs, lm_bf);
                    defer a.free(hgv);
                    d.p_head_gemv_q4 = try ctx.createPipeline(hgv, "df_hgemv_q4", true);
                    const hgm = try kmath.buildGemmQ4(a, lm_gs, lm_bf);
                    defer a.free(hgm);
                    d.p_head_gemm_q4 = try ctx.createPipeline(hgm, "df_hgemm_q4", true);
                    if (use_wmma) {
                        const hwq = try kmath.buildGemmWmmaQ4(a, lm_gs, lm_bf);
                        defer a.free(hwq);
                        d.p_head_wmma_q4 = ctx.createPipeline(hwq, "df_hwmma_q4", true) catch null;
                    }
                }
            },
            .qk4, .tfq3, .tfq5 => {},
        }

        const cache_enabled = !pcache.isDisabled();
        const fp = computeDflashFingerprint(a, drafter_dir, c, ckpt.maps.items);
        const cache_path_opt: ?[]u8 = if (cache_enabled) dflashCachePath(a, fp) catch null else null;
        defer if (cache_path_opt) |p| a.free(p);

        if (cache_path_opt) |cpath| {
            d.pack_cache = pcache.PackCache.tryLoadPath(a, ctx, cpath, fp, false);
        }

        {
            var cache_writer = pcache.Writer.init(a);
            defer cache_writer.deinit();
            var writer_state = CacheWriteState{
                .writer = &cache_writer,
                .enabled = (cache_path_opt != null and d.pack_cache == null),
            };

            if (has_selector) {
                const pred_t = try ckpt.get("candidate_selector.predecessor_codebook");
                const succ_t = try ckpt.get("candidate_selector.successor_codebook");
                d.pred_codebook = try a.alloc(u16, pred_t.elemCount());
                @memcpy(std.mem.sliceAsBytes(d.pred_codebook), pred_t.bytes);
                d.succ_codebook = try a.alloc(u16, succ_t.elemCount());
                @memcpy(std.mem.sliceAsBytes(d.succ_codebook), succ_t.bytes);
                const hp = try ckpt.get("candidate_selector.hidden_projection.weight");
                d.sel_hidden_proj = try d.uploadTensorBf16(hp);
            }

            d.hidden_norm = try d.uploadTensorBf16(try ckpt.get("hidden_norm.weight"));
            const fn_t = ckpt.getOptional("norm.weight") orelse try ckpt.get("hidden_norm.weight");
            d.final_norm = try d.uploadTensorBf16(fn_t);
            d.fc = try d.loadQuantLinear(&ckpt, &writer_state, "fc", c.hidden_size, c.tapWidth());

            var nb: [160]u8 = undefined;
            for (0..c.num_layers) |li| {
                d.layers[li].input_norm = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "input_layernorm.weight"));
                d.layers[li].post_norm = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "post_attention_layernorm.weight"));
                if (getLOpt(&ckpt, &nb, li, "self_attn.q_norm.weight")) |qn| {
                    d.layers[li].q_norm = try d.uploadTensorBf16(qn);
                }
                if (getLOpt(&ckpt, &nb, li, "self_attn.k_norm.weight")) |kn| {
                    d.layers[li].k_norm = try d.uploadTensorBf16(kn);
                }
                if (has_dyn_conv) {
                    d.layers[li].attn_conv_base = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "attention_conv.base_kernel"));
                    d.layers[li].mlp_conv_base = try d.uploadTensorBf16(try getL(&ckpt, &nb, li, "mlp_conv.base_kernel"));
                    d.layers[li].attn_conv_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "attention_conv.kernel_projection"), c.dynWidth(), c.hidden_size);
                    d.layers[li].mlp_conv_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp_conv.kernel_projection"), c.dynWidth(), c.hidden_size);
                }
                d.layers[li].q_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.q_proj"), c.qWidth(), c.hidden_size);
                d.layers[li].k_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.k_proj"), c.kvWidth(), c.hidden_size);
                d.layers[li].v_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.v_proj"), c.kvWidth(), c.hidden_size);
                d.layers[li].o_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "self_attn.o_proj"), c.hidden_size, c.qWidth());
                d.layers[li].gate_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.gate_proj"), c.intermediate_size, c.hidden_size);
                d.layers[li].up_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.up_proj"), c.intermediate_size, c.hidden_size);
                d.layers[li].down_proj = try d.loadQuantLinear(&ckpt, &writer_state, try fmtL(&nb, li, "mlp.down_proj"), c.hidden_size, c.intermediate_size);
                d.layers[li].k_ctx = try d.allocDevBuf(@as(usize, c.window_size) * c.kvWidth() * 2);
                d.layers[li].v_ctx = try d.allocDevBuf(@as(usize, c.window_size) * c.kvWidth() * 2);
            }

            if (writer_state.enabled and cache_writer.items.items.len > 0) {
                if (cache_path_opt) |cpath| {
                    cache_writer.saveToPath(cpath, fp) catch {};
                }
            }
        }

        // Allocate circular tap ring and scratch buffers.
        const bs: usize = c.block_size;
        const h: usize = c.hidden_size;
        const inter: usize = c.intermediate_size;
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const tw: usize = c.tapWidth();
        const dw: usize = c.dynWidth();
        const max_k_f16 = @max(@max(h, inter), @max(qw, tw));

        d.ring_buf = try d.allocDevBuf(@as(usize, c.window_size) * tw * 2);
        d.tap_rows_buf = try d.allocHostBuf(128 * 4);
        d.tokens_buf = try d.allocHostBuf(bs * 4);
        d.h_buf = try d.allocDevBuf(bs * h * 4);
        d.normed_buf = try d.allocDevBuf(bs * h * 4);
        d.conv_out_buf = try d.allocDevBuf(bs * h * 4);
        d.dyn_buf = try d.allocDevBuf(bs * @max(dw, 64) * 4);
        d.ctx_tap_f32_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * tw * 4);
        d.ctx_h_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * h * 4);
        d.ctx_normed_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * h * 4);
        d.ctx_k_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * kvw * 4);
        d.ctx_v_buf = try d.allocDevBuf(@as(usize, max_ctx_batch) * kvw * 4);
        d.x_f16_buf = try d.allocDevBuf(@as(usize, @max(bs, max_ctx_batch)) * max_k_f16 * 2);
        if (d.p_splitk_reduce != null) {
            d.splitk_buf = try d.allocDevBuf(8 * 1024 * 1024);
        }
        d.q_proj_buf = try d.allocDevBuf(bs * qw * 4);
        d.k_proj_buf = try d.allocDevBuf(bs * kvw * 4);
        d.v_proj_buf = try d.allocDevBuf(bs * kvw * 4);
        d.q_block_buf = try d.allocDevBuf(bs * qw * 4);
        d.k_block_buf = try d.allocDevBuf(bs * kvw * 2);
        d.v_block_buf = try d.allocDevBuf(bs * kvw * 2);
        d.attn_out_buf = try d.allocDevBuf(bs * qw * 4);
        d.delta_buf = try d.allocDevBuf(bs * h * 4);
        d.mlp_gate_buf = try d.allocDevBuf(bs * inter * 4);
        d.mlp_up_buf = try d.allocDevBuf(bs * inter * 4);
        d.act_buf = try d.allocDevBuf(bs * inter * 4);

        const half_hd = c.head_dim / 2;
        d.inv_freq_buf = try d.allocDevBuf(@as(usize, half_hd) * 4);
        const inv_host = try a.alloc(f32, half_hd);
        defer a.free(inv_host);
        for (0..half_hd) |i| {
            inv_host[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(c.head_dim))));
        }
        try ctx.upload(d.inv_freq_buf, 0, std.mem.sliceAsBytes(inv_host));

        const span0_n: usize = if (use_trimmed) qwen38_span0_end else target.c.vocab_size;
        const span1_n: usize = if (use_trimmed) qwen38_span1_len else 16;
        d.logits0_buf = try d.allocDevBuf(bs * span0_n * 4);
        d.logits1_buf = try d.allocDevBuf(bs * span1_n * 4);
        const mask_rows = bs - 1;
        d.sel_proj_out_buf = try d.allocHostBuf(mask_rows * @max(c.selector_rank, 16) * 4);
        d.topk_partials_buf = try d.allocDevBuf(mask_rows * 16 * 16 * @sizeOf(TopkEntry));
        d.topk_out_buf = try d.allocHostBuf(mask_rows * topk_k * @sizeOf(TopkEntry));

        return d;
    }

    pub fn deinit(self: *DFlashDrafter) void {
        self.ctx.waitIdle() catch {};
        if (self.pred_codebook.len > 0) self.a.free(self.pred_codebook);
        if (self.succ_codebook.len > 0) self.a.free(self.succ_codebook);
        self.a.free(self.layers);
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        if (self.pack_cache) |*pc| pc.deinit();
        self.ctx.destroyPipeline(self.p_embed);
        self.ctx.destroyPipeline(self.p_rms_norm);
        self.ctx.destroyPipeline(self.p_add_rms_norm);
        self.ctx.destroyPipeline(self.p_swiglu);
        self.ctx.destroyPipeline(self.p_f32_to_f16);
        self.ctx.destroyPipeline(self.p_bf16_to_f32);
        self.ctx.destroyPipeline(self.p_bf16_to_f16_safe);
        self.ctx.destroyPipeline(self.p_gemv_qk4);
        self.ctx.destroyPipeline(self.p_gemm_qk4_m8);
        if (self.p_gemm_wmma_qk4) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_qk4_m16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_qk4_m16_v4) |p| self.ctx.destroyPipeline(p);
        if (self.p_splitk_reduce) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gemm_q4);
        if (self.p_gemm_wmma_q4) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gemv_q4);
        if (self.p_head_gemv_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_head_gemm_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_head_wmma_q4) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_bf16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_f16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_simd_f16) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_f16_nt) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemv_q8) |p| self.ctx.destroyPipeline(p);
        if (self.p_gemm_wmma_q8) |p| self.ctx.destroyPipeline(p);
        self.ctx.destroyPipeline(self.p_gather_taps);
        self.ctx.destroyPipeline(self.p_dyn_conv);
        self.ctx.destroyPipeline(self.p_dyn_conv_add_rms);
        self.ctx.destroyPipeline(self.p_qk_rope_store);
        self.ctx.destroyPipeline(self.p_attn);
        self.ctx.destroyPipeline(self.p_sel_proj);
        self.ctx.destroyPipeline(self.p_topk_span);
        self.ctx.destroyPipeline(self.p_topk_merge);
    }

    pub fn reset(self: *DFlashDrafter) void {
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.committed_end = 0;
    }

    pub fn targetLayerIds(self: *const DFlashDrafter) []const u32 {
        return self.c.targetLayers();
    }

    pub fn blockSize(self: *const DFlashDrafter) u32 {
        return self.c.block_size;
    }

    fn allocDevBuf(self: *DFlashDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    fn allocHostBuf(self: *DFlashDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    fn uploadTensorBf16(self: *DFlashDrafter, t: st.Tensor) !BufferRef {
        if (t.dtype == .bf16) {
            const b = try self.allocDevBuf(t.bytes.len);
            try self.ctx.upload(b, 0, t.bytes);
            return b.view(0);
        }
        const n = t.elemCount();
        const tmp = try self.a.alloc(u16, n);
        defer self.a.free(tmp);
        if (t.dtype == .f32) {
            const s = t.asSlice(f32);
            for (0..n) |i| tmp[i] = f32ToBf16(s[i]);
        } else if (t.dtype == .f16) {
            const s = t.asSlice(u16);
            for (0..n) |i| tmp[i] = f32ToBf16(@as(f32, @floatCast(@as(f16, @bitCast(s[i])))));
        } else {
            return error.UnsupportedDType;
        }
        const b = try self.allocDevBuf(tmp.len * 2);
        try self.ctx.upload(b, 0, std.mem.sliceAsBytes(tmp));
        return b.view(0);
    }

    fn packQ4ToQk4Gpu(self: *DFlashDrafter, w_t: st.Tensor, s_t: st.Tensor, bi_t: st.Tensor, n: u32, k: u32, gs: u32, is_bf16: bool) !Buffer {
        const w_tmp = try self.ctx.allocDeviceBuffer(@max(w_t.bytes.len, 64));
        defer self.ctx.freeBuffer(w_tmp);
        try self.ctx.upload(w_tmp, 0, w_t.bytes);

        const s_tmp = try self.ctx.allocDeviceBuffer(@max(s_t.bytes.len, 64));
        defer self.ctx.freeBuffer(s_tmp);
        try self.ctx.upload(s_tmp, 0, s_t.bytes);

        const b_tmp = try self.ctx.allocDeviceBuffer(@max(bi_t.bytes.len, 64));
        defer self.ctx.freeBuffer(b_tmp);
        try self.ctx.upload(b_tmp, 0, bi_t.bytes);

        const pack_spv = try kpack.buildPackQk4(self.a, gs, is_bf16);
        defer self.a.free(pack_spv);
        const pack_pipe = try self.ctx.createPipeline(pack_spv, "df_pack_qk4", false);
        defer self.ctx.destroyPipeline(pack_pipe);

        const out_buf = try self.allocDevBuf(kpack.qk4ByteSize(n, k));
        const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pack_pipe);
        enc.setBuffer(w_tmp, 0, 0);
        enc.setBuffer(s_tmp, 0, 1);
        enc.setBuffer(b_tmp, 0, 2);
        enc.setBuffer(out_buf, 0, 3);
        enc.setU32Pair(k, n, 4);
        enc.dispatchGroups(ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();
        return out_buf;
    }

    fn loadQuantLinear(self: *DFlashDrafter, ckpt: *const st.Checkpoint, cache_ws: *CacheWriteState, stem: []const u8, n: u32, k: u32) !LinearWeight {
        if (kpack.canPackQk4(k, 64)) {
            if (self.pack_cache) |*pc| {
                if (pc.get(stem)) |ct| {
                    if (ct.format == pcache.FORMAT_QK4_256 and ct.n == n and ct.k == k and ct.byte_len >= kpack.qk4ByteSize(n, k)) {
                        self.qk4_packed_tensors += 1;
                        self.qk4_cache_hits += 1;
                        return .{
                            .kind = .qk4,
                            .w = ct.ref,
                            .n = n,
                            .k = k,
                            .group_size = 64,
                            .scale_is_bf16 = false,
                        };
                    }
                }
            }
        }

        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        const w_t = try ckpt.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{stem}));
        const s_opt = ckpt.getOptional(try std.fmt.bufPrint(&b1, "{s}.scales", .{stem}));
        const bi_opt = ckpt.getOptional(try std.fmt.bufPrint(&b2, "{s}.biases", .{stem}));

        if (s_opt != null and bi_opt != null and w_t.dtype == .u32) {
            const s_t = s_opt.?;
            const bi_t = bi_opt.?;
            const groups_per_row: usize = s_t.elemCount() / @max(@as(usize, n), 1);
            const gs: u32 = if (groups_per_row > 0) @intCast(@as(usize, k) / groups_per_row) else 64;
            const is_bf16 = (s_t.dtype == .bf16);
            if (kpack.canPackQk4(k, gs) and (s_t.dtype == .bf16 or s_t.dtype == .f16)) {
                const qb = try self.packQ4ToQk4Gpu(w_t, s_t, bi_t, n, k, gs, is_bf16);
                self.qk4_packed_tensors += 1;
                cache_ws.recordGpu(self.ctx, stem, n, k, qb, kpack.qk4ByteSize(n, k));
                return .{
                    .kind = .qk4,
                    .w = qb.view(0),
                    .n = n,
                    .k = k,
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }
            const wb = try self.allocDevBuf(w_t.bytes.len);
            try self.ctx.upload(wb, 0, w_t.bytes);
            const sb = try self.uploadTensorBf16(s_t);
            const bb = try self.uploadTensorBf16(bi_t);
            return .{
                .kind = .q4,
                .w = wb.view(0),
                .scales = sb,
                .biases = bb,
                .n = n,
                .k = k,
                .group_size = 64,
                .scale_is_bf16 = true,
            };
        }

        if (kpack.canPackQk4(k, 64)) {
            const qk4_bytes = try quantizeTensorToQk4(self.a, w_t, n, k);
            defer self.a.free(qk4_bytes);
            const qb = try self.allocDevBuf(qk4_bytes.len);
            try self.ctx.upload(qb, 0, qk4_bytes);
            self.qk4_packed_tensors += 1;
            cache_ws.recordBytes(stem, n, k, qk4_bytes);
            return .{
                .kind = .qk4,
                .w = qb.view(0),
                .n = n,
                .k = k,
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }

        const q = try quantizeTensorToQ4G64(self.a, w_t, n, k);
        defer {
            self.a.free(q.words);
            self.a.free(q.scales);
            self.a.free(q.biases);
        }
        const wb = try self.allocDevBuf(q.words.len * 4);
        try self.ctx.upload(wb, 0, std.mem.sliceAsBytes(q.words));
        const sb = try self.allocDevBuf(q.scales.len * 2);
        try self.ctx.upload(sb, 0, std.mem.sliceAsBytes(q.scales));
        const bb = try self.allocDevBuf(q.biases.len * 2);
        try self.ctx.upload(bb, 0, std.mem.sliceAsBytes(q.biases));
        return .{
            .kind = .q4,
            .w = wb.view(0),
            .scales = sb.view(0),
            .biases = bb.view(0),
            .n = n,
            .k = k,
            .group_size = 64,
            .scale_is_bf16 = true,
        };
    }

    // GPU-side gather of accepted target hidden tap rows into DFlash2 sliding tap ring.
    pub fn absorbTapBuffers(self: *DFlashDrafter, tap_refs: []const BufferRef, kept_rows: []const u32) !void {
        if (kept_rows.len == 0 or tap_refs.len == 0) return;
        const n_taps: u32 = @intCast(@min(tap_refs.len, self.c.num_target_layers));
        var off: usize = 0;
        while (off < kept_rows.len) {
            const cnt: u32 = @intCast(@min(kept_rows.len - off, 128));
            try self.ctx.upload(self.tap_rows_buf, 0, std.mem.sliceAsBytes(kept_rows[off..][0..cnt]));

            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(self.p_gather_taps);
            for (0..n_taps) |ti| {
                enc.setRef(tap_refs[ti], 0);
                enc.setBuffer(self.tap_rows_buf, 0, 1);
                enc.setBuffer(self.ring_buf, 0, 2);
                enc.setValue(GatherTapParams{
                    .count = cnt,
                    .hidden = self.c.hidden_size,
                    .num_taps = @intCast(self.c.num_target_layers),
                    .tap_idx = @intCast(ti),
                    .ring_start = @intCast(self.committed_end % self.c.window_size),
                    .window = self.c.window_size,
                }, 3);
                enc.dispatchGroups(ceilDiv(self.c.hidden_size, 256), cnt, 1);
            }
            enc.end();
            try cb.commit();
            try self.ctx.waitIdle();

            self.committed_end += cnt;
            off += cnt;
        }
    }

    pub fn absorbContiguousTaps(self: *DFlashDrafter, tap_refs: []const BufferRef, row_count: u32) !void {
        var rows: [128]u32 = undefined;
        var base: u32 = 0;
        while (base < row_count) {
            const cnt: u32 = @min(row_count - base, 128);
            for (0..cnt) |i| rows[i] = base + @as(u32, @intCast(i));
            try self.absorbTapBuffers(tap_refs, rows[0..cnt]);
            base += cnt;
        }
    }

    pub fn chooseSplitK(self: *const DFlashDrafter, rows: u32, n: u32, k: u32) u32 {
        if (self.p_splitk_reduce == null or self.splitk_buf.len == 0) return 1;
        const row_n_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
        if (k >= 2048 and n <= 16384 and row_n_bytes * 4 <= self.splitk_buf.len) return 4;
        if (k >= 4096 and n <= 32768 and row_n_bytes * 2 <= self.splitk_buf.len) return 2;
        return 1;
    }

    pub fn qk4DispatchCaps(self: *const DFlashDrafter) DrafterQk4Caps {
        return .{
            .has_m16 = self.p_gemm_wmma_qk4_m16 != null,
            .has_m16_v4 = self.p_gemm_wmma_qk4_m16_v4 != null,
            .has_m64 = self.p_gemm_wmma_qk4 != null,
            .use_m16_v4 = self.use_m16_v4,
        };
    }

    pub fn selectQk4Tier(self: *const DFlashDrafter, rows: u32) DrafterQk4Tier {
        return selectDrafterQk4Tier(rows, self.qk4DispatchCaps());
    }

    pub fn selectQk4M16Pipe(self: *const DFlashDrafter) ?Pipeline {
        if (self.use_m16_v4) {
            if (self.p_gemm_wmma_qk4_m16_v4) |pipe| return pipe;
        }
        return self.p_gemm_wmma_qk4_m16;
    }

    fn dispatchWmmaQk4M16(self: *const DFlashDrafter, enc: *gpu.Encoder, w_ref: BufferRef, y_ref: BufferRef, rows: u32, n: u32, k: u32) bool {
        const split_k = self.chooseSplitK(rows, n, k);
        enc.setPipeline(self.selectQk4M16Pipe().?);
        enc.setBuffer(self.x_f16_buf, 0, 0);
        enc.setRef(w_ref, 1);
        if (split_k > 1) {
            enc.setBuffer(self.splitk_buf, 0, 2);
        } else {
            enc.setRef(y_ref, 2);
        }
        enc.setU32Pair(rows, n, 3);
        enc.setU32Pair(k, split_k, 4);
        enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), split_k);
        if (split_k > 1) {
            enc.barrier();
            const total_elems = rows * n;
            enc.setPipeline(self.p_splitk_reduce.?);
            enc.setBuffer(self.splitk_buf, 0, 0);
            enc.setRef(y_ref, 1);
            enc.setU32Pair(total_elems, split_k, 2);
            enc.dispatchGroups(ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
            return true;
        }
        return false;
    }

    fn dispatchQ4(self: *const DFlashDrafter, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_f16_ready: bool) DispatchResult {
        if (lw.kind == .qk4) {
            const tier = self.selectQk4Tier(rows);
            switch (tier) {
                .gemv => {
                    enc.setPipeline(self.p_gemv_qk4);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), 1, 1);
                    return .{};
                },
                .wmma_m16_v4, .wmma_m16 => {
                    if (!x_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    const used_sk = self.dispatchWmmaQk4M16(enc, lw.w, y_ref, rows, lw.n, lw.k);
                    return .{ .f16_ready = true, .used_splitk = used_sk };
                },
                .wmma_m64 => {
                    if (!x_f16_ready) {
                        const x_elems = rows * lw.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(x_elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p_gemm_wmma_qk4.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, lw.n, 3);
                    enc.setU32Pair(lw.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                    return .{ .f16_ready = true };
                },
                .gemm_m8 => {
                    enc.setPipeline(self.p_gemm_qk4_m8);
                    enc.setRef(x_ref, 0);
                    enc.setRef(lw.w, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(lw.k, lw.n, 3);
                    enc.setU32Pair(rows, 0, 4);
                    enc.dispatchGroups(ceilDiv(lw.n, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                    return .{};
                },
            }
        }
        if (rows == 1) {
            enc.setPipeline(self.p_gemv_q4);
            enc.setRef(x_ref, 0);
            enc.setRef(lw.w, 1);
            enc.setRef(lw.scales, 2);
            enc.setRef(lw.biases, 3);
            enc.setRef(y_ref, 4);
            enc.setU32Pair(lw.k, lw.n, 5);
            enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMV_ROWS_PER_WG), 1, 1);
            return .{};
        }
        if (rows >= 4 and self.p_gemm_wmma_q4 != null and (lw.k % 8) == 0) {
            if (!x_f16_ready) {
                const x_elems = rows * lw.k;
                enc.setPipeline(self.p_f32_to_f16);
                enc.setRef(x_ref, 0);
                enc.setBuffer(self.x_f16_buf, 0, 1);
                enc.setU32Pair(x_elems, 0, 2);
                enc.dispatchGroups(ceilDiv(x_elems, kops.conv_elems_per_wg), 1, 1);
                enc.barrier();
            }
            enc.setPipeline(self.p_gemm_wmma_q4.?);
            enc.setBuffer(self.x_f16_buf, 0, 0);
            enc.setRef(lw.w, 1);
            enc.setRef(lw.scales, 2);
            enc.setRef(lw.biases, 3);
            enc.setRef(y_ref, 4);
            enc.setU32Pair(rows, lw.n, 5);
            enc.setU32Pair(lw.k, 0, 6);
            enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            return .{ .f16_ready = true };
        }
        enc.setPipeline(self.p_gemm_q4);
        enc.setRef(x_ref, 0);
        enc.setRef(lw.w, 1);
        enc.setRef(lw.scales, 2);
        enc.setRef(lw.biases, 3);
        enc.setRef(y_ref, 4);
        enc.setU32Pair(lw.k, lw.n, 5);
        enc.setU32Pair(rows, 0, 6);
        enc.dispatchGroups(ceilDiv(lw.n, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
        return .{};
    }

    fn dispatchTargetHeadSlice(
        self: *const DFlashDrafter,
        enc: *gpu.Encoder,
        x_ref: BufferRef,
        y_ref: BufferRef,
        rows: u32,
        row_start: u32,
        row_count: u32,
        x_f16_ready: bool,
    ) DispatchResult {
        const lm = self.target.w.lm_head;
        const k: usize = lm.k;
        const rs: usize = row_start;
        switch (lm.kind) {
            .q4 => {
                const w_row_bytes = (k / 8) * 4;
                const s_row_bytes = (k / lm.group_size) * 2;
                const w_ref = lm.w.at(rs * w_row_bytes);
                const s_ref = lm.scales.at(rs * s_row_bytes);
                const b_ref = lm.biases.at(rs * s_row_bytes);
                const wmma_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemm_wmma_q4 else self.p_head_wmma_q4;
                if (rows >= 4 and wmma_p != null and (lm.k % 8) == 0) {
                    if (!x_f16_ready) {
                        const elems = rows * lm.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(wmma_p.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(s_ref, 2);
                    enc.setRef(b_ref, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(rows, row_count, 5);
                    enc.setU32Pair(lm.k, 0, 6);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return .{ .f16_ready = true };
                }
                const gemm_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemm_q4 else self.p_head_gemm_q4.?;
                const gemv_p = if (lm.group_size == 64 and lm.scale_is_bf16) self.p_gemv_q4 else self.p_head_gemv_q4.?;
                if (rows == 1) {
                    enc.setPipeline(gemv_p);
                    enc.setRef(x_ref, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(s_ref, 2);
                    enc.setRef(b_ref, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(lm.k, row_count, 5);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG), 1, 1);
                    return .{};
                }
                enc.setPipeline(gemm_p);
                enc.setRef(x_ref, 0);
                enc.setRef(w_ref, 1);
                enc.setRef(s_ref, 2);
                enc.setRef(b_ref, 3);
                enc.setRef(y_ref, 4);
                enc.setU32Pair(lm.k, row_count, 5);
                enc.setU32Pair(rows, 0, 6);
                enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_Q4_TILE_N), ceilDiv(rows, kmath.GEMM_Q4_TILE_M), 1);
                return .{};
            },
            .bf16 => {
                const w_ref = lm.w.at(rs * k * 2);
                if (rows >= 4 and self.p_gemm_wmma_bf16 != null) {
                    if (!x_f16_ready) {
                        const elems = rows * lm.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p_gemm_wmma_bf16.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, row_count, 3);
                    enc.setU32Pair(lm.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return .{ .f16_ready = true };
                }
                enc.setPipeline(self.p_gemv_bf16.?);
                const gx = ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG);
                for (0..rows) |r| {
                    enc.setRef(x_ref.at(r * k * 4), 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref.at(r * @as(usize, row_count) * 4), 2);
                    enc.setU32Pair(lm.k, row_count, 3);
                    enc.dispatchGroups(gx, 1, 1);
                }
                return .{};
            },
            .f16 => {
                const w_ref = lm.w.at(rs * k * 2);
                if (!x_f16_ready) {
                    const elems = rows * lm.k;
                    enc.setPipeline(self.p_f32_to_f16);
                    enc.setRef(x_ref, 0);
                    enc.setBuffer(self.x_f16_buf, 0, 1);
                    enc.setU32Pair(elems, 0, 2);
                    enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                    enc.barrier();
                }
                if (rows >= 4 and self.p_gemm_wmma_f16_nt != null) {
                    enc.setPipeline(self.p_gemm_wmma_f16_nt.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, row_count, 3);
                    enc.setU32Pair(lm.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                } else {
                    enc.setPipeline(self.p_gemm_simd_f16.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(y_ref, 2);
                    enc.setU32Pair(rows, row_count, 3);
                    enc.setU32Pair(lm.k, 1, 4);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                }
                return .{ .f16_ready = true };
            },
            .q8 => {
                const w_row_bytes = (k / 4) * 4;
                const s_row_bytes = (k / lm.group_size) * 2;
                const w_ref = lm.w.at(rs * w_row_bytes);
                const s_ref = lm.scales.at(rs * s_row_bytes);
                const b_ref = lm.biases.at(rs * s_row_bytes);
                if (rows >= 4 and self.p_gemm_wmma_q8 != null and (lm.k % 8) == 0) {
                    if (!x_f16_ready) {
                        const elems = rows * lm.k;
                        enc.setPipeline(self.p_f32_to_f16);
                        enc.setRef(x_ref, 0);
                        enc.setBuffer(self.x_f16_buf, 0, 1);
                        enc.setU32Pair(elems, 0, 2);
                        enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                        enc.barrier();
                    }
                    enc.setPipeline(self.p_gemm_wmma_q8.?);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(s_ref, 2);
                    enc.setRef(b_ref, 3);
                    enc.setRef(y_ref, 4);
                    enc.setU32Pair(rows, row_count, 5);
                    enc.setU32Pair(lm.k, 0, 6);
                    enc.dispatchGroups(ceilDiv(row_count, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
                    return .{ .f16_ready = true };
                }
                enc.setPipeline(self.p_gemv_q8.?);
                const gx = ceilDiv(row_count, kmath.GEMV_ROWS_PER_WG);
                for (0..rows) |r| {
                    enc.setRef(x_ref.at(r * k * 4), 0);
                    enc.setRef(w_ref, 1);
                    enc.setRef(s_ref, 2);
                    enc.setRef(b_ref, 3);
                    enc.setRef(y_ref.at(r * @as(usize, row_count) * 4), 4);
                    enc.setU32Pair(lm.k, row_count, 5);
                    enc.dispatchGroups(gx, 1, 1);
                }
                return .{};
            },
            .qk4 => {
                const w_row_bytes = (k / kpack.QK4_TILE_ELEMS) * kpack.QK4_TILE_BYTES;
                const w_ref = lm.w.at(rs * w_row_bytes);
                const tier = self.selectQk4Tier(rows);
                switch (tier) {
                    .gemv => {
                        enc.setPipeline(self.p_gemv_qk4);
                        enc.setRef(x_ref, 0);
                        enc.setRef(w_ref, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(lm.k, row_count, 3);
                        enc.dispatchGroups(ceilDiv(row_count, kpack.QK4_ROWS_PER_WG), 1, 1);
                        return .{};
                    },
                    .wmma_m16_v4, .wmma_m16 => {
                        if (!x_f16_ready) {
                            const elems = rows * lm.k;
                            enc.setPipeline(self.p_f32_to_f16);
                            enc.setRef(x_ref, 0);
                            enc.setBuffer(self.x_f16_buf, 0, 1);
                            enc.setU32Pair(elems, 0, 2);
                            enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                            enc.barrier();
                        }
                        const used_sk = self.dispatchWmmaQk4M16(enc, w_ref, y_ref, rows, row_count, lm.k);
                        return .{ .f16_ready = true, .used_splitk = used_sk };
                    },
                    .wmma_m64 => {
                        if (!x_f16_ready) {
                            const elems = rows * lm.k;
                            enc.setPipeline(self.p_f32_to_f16);
                            enc.setRef(x_ref, 0);
                            enc.setBuffer(self.x_f16_buf, 0, 1);
                            enc.setU32Pair(elems, 0, 2);
                            enc.dispatchGroups(ceilDiv(elems, kops.conv_elems_per_wg), 1, 1);
                            enc.barrier();
                        }
                        enc.setPipeline(self.p_gemm_wmma_qk4.?);
                        enc.setBuffer(self.x_f16_buf, 0, 0);
                        enc.setRef(w_ref, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(rows, row_count, 3);
                        enc.setU32Pair(lm.k, 0, 4);
                        enc.dispatchGroups(ceilDiv(row_count, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                        return .{ .f16_ready = true };
                    },
                    .gemm_m8 => {
                        enc.setPipeline(self.p_gemm_qk4_m8);
                        enc.setRef(x_ref, 0);
                        enc.setRef(w_ref, 1);
                        enc.setRef(y_ref, 2);
                        enc.setU32Pair(lm.k, row_count, 3);
                        enc.setU32Pair(rows, 0, 4);
                        enc.dispatchGroups(ceilDiv(row_count, kpack.QK4_ROWS_PER_WG), ceilDiv(rows, kpack.QK4_GEMM_M_TILE), 1);
                        return .{};
                    },
                }
            },
            .tfq3 => {
                const g = k / 32;
                const w_row_bytes = g * @as(usize, lm.bits) * 4;
                const s_row_bytes = g * 2;
                const sub = LinearWeight{
                    .kind = .tfq3,
                    .w = lm.w.at(rs * w_row_bytes),
                    .scales = lm.scales.at(rs * s_row_bytes),
                    .biases = lm.biases.at(rs * s_row_bytes),
                    .n = row_count,
                    .k = lm.k,
                    .bits = lm.bits,
                    .group_size = 32,
                    .scale_is_bf16 = lm.scale_is_bf16,
                    .fwht_rotated = lm.fwht_rotated,
                };
                return .{ .f16_ready = self.target.dispatchLinear(enc, x_ref, sub, y_ref, rows, false) };
            },
            .tfq5 => {
                var sub = lm;
                if (sub.tfq5_mat) |*mat| {
                    if (rs > 0 or row_count != lm.n) {
                        const rb0 = rs / 128;
                        const nbc = @as(usize, mat.C) / 128;
                        const sub_r: u32 = ((row_count + 127) / 128) * 128;
                        if (!mat.isPerRowblkRate()) {
                            const w_off_words: usize = rb0 * nbc * 256 * @as(usize, mat.rate_x2);
                            mat.w_u32 = mat.w_u32.at(w_off_words * 4);
                        } else {
                            mat.rowblk_rates_u8 = mat.rowblk_rates_u8.at(rb0);
                            mat.rowblk_word_offs_u64 = mat.rowblk_word_offs_u64.at(rb0 * 8);
                        }
                        mat.scales_f16 = mat.scales_f16.at(rb0 * nbc * 2);
                        if (mat.hasSv()) mat.sv_f16 = mat.sv_f16.at(rs * 2);
                        mat.R = sub_r;
                        mat.orig_R = row_count;
                    }
                    sub.n = row_count;
                }
                return .{ .f16_ready = self.target.dispatchLinear(enc, x_ref, sub, y_ref, rows, false) };
            },
        }
    }

    fn flushBacklog(self: *DFlashDrafter) !void {
        const win: u64 = self.c.window_size;
        const oldest = self.committed_end -| (win - 1);
        if (self.ctx_end < oldest) {
            self.ctx_begin = oldest;
            self.ctx_end = oldest;
        }
        while (self.committed_end > self.ctx_end) {
            const behind = self.committed_end - self.ctx_end;
            const slot: u32 = @intCast(self.ctx_end % win);
            if (behind <= self.c.block_size and slot + behind <= win) break;

            const n: u32 = @intCast(@min(@min(behind, max_ctx_batch), win - slot));
            const cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeContextProject(&enc, slot, @intCast(self.ctx_end), n);
            enc.end();
            try cb.commit();
            try self.ctx.waitIdle();

            self.ctx_end += n;
            self.ctx_begin = @max(self.ctx_begin, self.ctx_end -| (win - 1));
        }
    }

    fn encodeContextProject(self: *DFlashDrafter, enc: *gpu.Encoder, ring_slot: u32, first_pos: u32, rows: u32) void {
        const c = self.c;
        const tw = c.tapWidth();
        const tap_bf16 = self.ring_buf.view(@as(usize, ring_slot) * @as(usize, tw) * 2);

        const fc_wmma_qk4: ?Pipeline = if (self.fc.kind == .qk4 and rows >= 2)
            (if (rows <= 16) self.selectQk4M16Pipe() else self.p_gemm_wmma_qk4)
        else
            null;
        const use_fc_wmma_q4 = (self.fc.kind == .q4 and rows >= 4 and self.p_gemm_wmma_q4 != null and (tw % 8) == 0);
        if (fc_wmma_qk4 != null or use_fc_wmma_q4) {
            enc.setPipeline(self.p_bf16_to_f16_safe);
            enc.setRef(tap_bf16, 0);
            enc.setBuffer(self.x_f16_buf, 0, 1);
            enc.setU32Pair(rows, tw, 2);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();

            if (fc_wmma_qk4) |wp| {
                if (rows <= 16) {
                    _ = self.dispatchWmmaQk4M16(enc, self.fc.w, self.ctx_h_buf.view(0), rows, self.fc.n, self.fc.k);
                } else {
                    enc.setPipeline(wp);
                    enc.setBuffer(self.x_f16_buf, 0, 0);
                    enc.setRef(self.fc.w, 1);
                    enc.setBuffer(self.ctx_h_buf, 0, 2);
                    enc.setU32Pair(rows, self.fc.n, 3);
                    enc.setU32Pair(self.fc.k, 0, 4);
                    enc.dispatchGroups(ceilDiv(self.fc.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
                }
            } else {
                enc.setPipeline(self.p_gemm_wmma_q4.?);
                enc.setBuffer(self.x_f16_buf, 0, 0);
                enc.setRef(self.fc.w, 1);
                enc.setRef(self.fc.scales, 2);
                enc.setRef(self.fc.biases, 3);
                enc.setBuffer(self.ctx_h_buf, 0, 4);
                enc.setU32Pair(rows, self.fc.n, 5);
                enc.setU32Pair(self.fc.k, 0, 6);
                enc.dispatchGroups(ceilDiv(self.fc.n, kmath.GEMM_F16_TILE_N), ceilDiv(rows, kmath.GEMM_F16_TILE_M), 1);
            }
            enc.barrier();
        } else {
            const elems = rows * tw;
            enc.setPipeline(self.p_bf16_to_f32);
            enc.setRef(tap_bf16, 0);
            enc.setBuffer(self.ctx_tap_f32_buf, 0, 1);
            enc.setU32Pair(elems, 0, 2);
            enc.dispatchGroups(ceilDiv(elems, 256), 1, 1);
            enc.barrier();
            _ = self.dispatchQ4(enc, self.ctx_tap_f32_buf.view(0), self.fc, self.ctx_h_buf.view(0), rows, false);
            enc.barrier();
        }

        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(self.ctx_h_buf, 0, 0);
        enc.setRef(self.hidden_norm, 1);
        enc.setBuffer(self.ctx_normed_buf, 0, 2);
        enc.setU32Pair(c.hidden_size, rows, 3);
        enc.setF32U32(c.rms_eps, 0, 4);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        var ctx_f16_ready = false;
        for (self.layers) |l| {
            const kr = self.dispatchQ4(enc, self.ctx_normed_buf.view(0), l.k_proj, self.ctx_k_buf.view(0), rows, ctx_f16_ready);
            ctx_f16_ready = ctx_f16_ready or kr.f16_ready;
            if (kr.used_splitk) enc.barrier();
            const vr = self.dispatchQ4(enc, self.ctx_normed_buf.view(0), l.v_proj, self.ctx_v_buf.view(0), rows, ctx_f16_ready);
            ctx_f16_ready = ctx_f16_ready or vr.f16_ready;
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.ctx_k_buf, 0, 0);
            enc.setBuffer(self.ctx_k_buf, 0, 1);
            enc.setBuffer(self.ctx_v_buf, 0, 2);
            enc.setAddr(if (l.q_norm) |qn| qn.gpu_addr else 0, 3);
            enc.setAddr(if (l.k_norm) |kn| kn.gpu_addr else 0, 4);
            enc.setBuffer(self.inv_freq_buf, 0, 5);
            enc.setBuffer(self.q_block_buf, 0, 6);
            enc.setBuffer(l.k_ctx, 0, 7);
            enc.setBuffer(l.v_ctx, 0, 8);
            enc.setValue(DflashPrepParams{
                .rows = rows,
                .num_heads = c.num_heads,
                .num_kv_heads = c.num_kv_heads,
                .head_dim = c.head_dim,
                .is_ctx = 1,
                .base_pos = first_pos,
                .window = c.window_size,
                .has_q_norm = if (l.q_norm != null) 1 else 0,
                .has_k_norm = if (l.k_norm != null) 1 else 0,
                .eps = c.rms_eps,
            }, 9);
            enc.dispatchGroups(c.num_kv_heads, rows, 1);
            enc.barrier();
        }
    }

    // Run single-CB DFlash2 block-diffusion draft pass and populate top-16 candidate lattice.
    pub fn proposeBlock(self: *DFlashDrafter, pending: u32, max_drafts: u32) !DraftBlock {
        const t0 = os.nowMs();
        try self.flushBacklog();

        const c = self.c;
        const bs = c.block_size;
        const mask_rows = bs - 1;
        const win: u64 = c.window_size;

        const fresh_n: u32 = @intCast(self.committed_end - self.ctx_end);
        const fresh_slot: u32 = @intCast(self.ctx_end % win);
        const fresh_first_pos: u32 = @intCast(self.ctx_end);
        const new_ctx_end: u64 = self.ctx_end + fresh_n;
        const new_ctx_begin: u64 = @max(self.ctx_begin, new_ctx_end -| (win - 1));

        var blk_toks: [max_block_size]u32 = @splat(c.mask_token_id);
        blk_toks[0] = pending;
        try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(blk_toks[0..bs]));

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        if (fresh_n > 0) {
            self.encodeContextProject(&enc, fresh_slot, fresh_first_pos, fresh_n);
        }

        // 1. Target embed_tokens lookup -> h_buf, followed by layer 0 input RMSNorm.
        enc.setPipeline(self.p_embed);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.target.w.embed.codes, 1);
        enc.setRef(self.target.w.embed.scales, 2);
        enc.setRef(self.target.w.embed.biases, 3);
        enc.setBuffer(self.h_buf, 0, 4);
        enc.setU32Pair(c.hidden_size, bs, 5);
        enc.setF32U32(self.target.c.embed_scale, 0, 6);
        enc.dispatchGroups(ceilDiv(c.hidden_size, kops.vec_wg_size), bs, 1);
        enc.barrier();

        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setU32Pair(c.hidden_size, bs, 3);
        enc.setF32U32(c.rms_eps, 0, 4);
        enc.dispatchGroups(bs, 1, 1);
        enc.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        // 2. Execute all lightweight DFlash2 decoder layers inside one command buffer.
        for (self.layers, 0..) |l, li| {
            var qkv_in = self.normed_buf.view(0);
            if (self.has_dyn_conv) {
                _ = self.dispatchQ4(&enc, self.normed_buf.view(0), l.attn_conv_proj.?, self.dyn_buf.view(0), bs, false);
                enc.barrier();

                enc.setPipeline(self.p_dyn_conv);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setBuffer(self.dyn_buf, 0, 1);
                enc.setRef(l.attn_conv_base.?, 2);
                enc.setBuffer(self.conv_out_buf, 0, 3);
                enc.setValue(DynConvParams{
                    .rows = bs,
                    .width = c.hidden_size,
                    .conv_group = c.conv_group,
                    .block = bs,
                    .branch = 0,
                    .eps = c.rms_eps,
                }, 4);
                enc.dispatchGroups(ceilDiv(c.hidden_size, 256), bs, 1);
                enc.barrier();
                qkv_in = self.conv_out_buf.view(0);
            }

            const qr = self.dispatchQ4(&enc, qkv_in, l.q_proj, self.q_proj_buf.view(0), bs, false);
            if (qr.used_splitk) enc.barrier();
            const kr = self.dispatchQ4(&enc, qkv_in, l.k_proj, self.k_proj_buf.view(0), bs, qr.f16_ready);
            if (kr.used_splitk) enc.barrier();
            _ = self.dispatchQ4(&enc, qkv_in, l.v_proj, self.v_proj_buf.view(0), bs, qr.f16_ready or kr.f16_ready);
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.q_proj_buf, 0, 0);
            enc.setBuffer(self.k_proj_buf, 0, 1);
            enc.setBuffer(self.v_proj_buf, 0, 2);
            enc.setAddr(if (l.q_norm) |qn| qn.gpu_addr else 0, 3);
            enc.setAddr(if (l.k_norm) |kn| kn.gpu_addr else 0, 4);
            enc.setBuffer(self.inv_freq_buf, 0, 5);
            enc.setBuffer(self.q_block_buf, 0, 6);
            enc.setBuffer(self.k_block_buf, 0, 7);
            enc.setBuffer(self.v_block_buf, 0, 8);
            enc.setValue(DflashPrepParams{
                .rows = bs,
                .num_heads = c.num_heads,
                .num_kv_heads = c.num_kv_heads,
                .head_dim = c.head_dim,
                .is_ctx = 0,
                .base_pos = @intCast(new_ctx_end),
                .window = c.window_size,
                .has_q_norm = if (l.q_norm != null) 1 else 0,
                .has_k_norm = if (l.k_norm != null) 1 else 0,
                .eps = c.rms_eps,
            }, 9);
            enc.dispatchGroups(c.num_heads + c.num_kv_heads, bs, 1);
            enc.barrier();

            enc.setPipeline(self.p_attn);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setBuffer(l.k_ctx, 0, 1);
            enc.setBuffer(l.v_ctx, 0, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.attn_out_buf, 0, 5);
            enc.setValue(DflashAttnParams{
                .block_rows = bs,
                .trained_block = c.trained_block,
                .num_heads = c.num_heads,
                .num_kv_heads = c.num_kv_heads,
                .head_dim = c.head_dim,
                .ctx_begin = @intCast(new_ctx_begin),
                .ctx_end = @intCast(new_ctx_end),
                .window = c.window_size,
                .scale = attn_scale,
            }, 6);
            enc.dispatchGroups(c.num_heads, bs, 1);
            enc.barrier();

            _ = self.dispatchQ4(&enc, self.attn_out_buf.view(0), l.o_proj, self.delta_buf.view(0), bs, false);
            enc.barrier();

            if (self.has_dyn_conv) {
                enc.setPipeline(self.p_dyn_conv_add_rms);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.dyn_buf, 0, 1);
                enc.setRef(l.attn_conv_base.?, 2);
                enc.setBuffer(self.h_buf, 0, 3);
                enc.setRef(l.post_norm, 4);
                enc.setBuffer(self.normed_buf, 0, 5);
                enc.setValue(DynConvParams{
                    .rows = bs,
                    .width = c.hidden_size,
                    .conv_group = c.conv_group,
                    .block = bs,
                    .branch = 1,
                    .eps = c.rms_eps,
                }, 6);
                enc.dispatchGroups(bs, 1, 1);
            } else {
                enc.setPipeline(self.p_add_rms_norm);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(l.post_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setAddr(self.h_buf.gpu_addr, 4);
                enc.setU32Pair(c.hidden_size, bs, 5);
                enc.setF32U32(c.rms_eps, 0, 6);
                enc.dispatchGroups(bs, 1, 1);
            }
            enc.barrier();

            var mlp_in = self.normed_buf.view(0);
            if (self.has_dyn_conv) {
                _ = self.dispatchQ4(&enc, self.normed_buf.view(0), l.mlp_conv_proj.?, self.dyn_buf.view(0), bs, false);
                enc.barrier();

                enc.setPipeline(self.p_dyn_conv);
                enc.setBuffer(self.normed_buf, 0, 0);
                enc.setBuffer(self.dyn_buf, 0, 1);
                enc.setRef(l.mlp_conv_base.?, 2);
                enc.setBuffer(self.conv_out_buf, 0, 3);
                enc.setValue(DynConvParams{
                    .rows = bs,
                    .width = c.hidden_size,
                    .conv_group = c.conv_group,
                    .block = bs,
                    .branch = 0,
                    .eps = c.rms_eps,
                }, 4);
                enc.dispatchGroups(ceilDiv(c.hidden_size, 256), bs, 1);
                enc.barrier();
                mlp_in = self.conv_out_buf.view(0);
            }

            const gr = self.dispatchQ4(&enc, mlp_in, l.gate_proj, self.mlp_gate_buf.view(0), bs, false);
            if (gr.used_splitk) enc.barrier();
            _ = self.dispatchQ4(&enc, mlp_in, l.up_proj, self.mlp_up_buf.view(0), bs, gr.f16_ready);
            enc.barrier();

            const inter_elems = bs * c.intermediate_size;
            enc.setPipeline(self.p_swiglu);
            enc.setBuffer(self.mlp_gate_buf, 0, 0);
            enc.setBuffer(self.mlp_up_buf, 0, 1);
            enc.setBuffer(self.act_buf, 0, 2);
            enc.setU32Pair(inter_elems, 0, 3);
            enc.dispatchGroups(ceilDiv(inter_elems, kops.vec_wg_size), 1, 1);
            enc.barrier();

            _ = self.dispatchQ4(&enc, self.act_buf.view(0), l.down_proj, self.delta_buf.view(0), bs, false);
            enc.barrier();

            const next_norm = if (li + 1 < c.num_layers) self.layers[li + 1].input_norm else self.final_norm;
            if (self.has_dyn_conv) {
                enc.setPipeline(self.p_dyn_conv_add_rms);
                enc.setBuffer(self.delta_buf, 0, 0);
                enc.setBuffer(self.dyn_buf, 0, 1);
                enc.setRef(l.mlp_conv_base.?, 2);
                enc.setBuffer(self.h_buf, 0, 3);
                enc.setRef(next_norm, 4);
                enc.setBuffer(self.normed_buf, 0, 5);
                enc.setValue(DynConvParams{
                    .rows = bs,
                    .width = c.hidden_size,
                    .conv_group = c.conv_group,
                    .block = bs,
                    .branch = 1,
                    .eps = c.rms_eps,
                }, 6);
                enc.dispatchGroups(bs, 1, 1);
            } else {
                enc.setPipeline(self.p_add_rms_norm);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(next_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setAddr(self.h_buf.gpu_addr, 4);
                enc.setU32Pair(c.hidden_size, bs, 5);
                enc.setF32U32(c.rms_eps, 0, 6);
                enc.dispatchGroups(bs, 1, 1);
            }
            enc.barrier();
        }

        // 3. Target LM head on mask rows 1..bs-1 (zero-copy trimmed spans on 248k Qwen vocab) + selector + Top-16.
        const span0_len: u32 = if (self.use_trimmed_head) qwen38_span0_end else @intCast(self.target.c.vocab_size);
        const span1_len: u32 = if (self.use_trimmed_head) qwen38_span1_len else 0;
        const mask_normed = self.normed_buf.view(@as(usize, c.hidden_size) * 4);
        const h0 = self.dispatchTargetHeadSlice(&enc, mask_normed, self.logits0_buf.view(0), mask_rows, 0, span0_len, false);
        if (span1_len > 0) {
            if (h0.used_splitk) enc.barrier();
            _ = self.dispatchTargetHeadSlice(&enc, mask_normed, self.logits1_buf.view(0), mask_rows, qwen38_span1_start, span1_len, h0.f16_ready);
        }
        enc.barrier();

        if (self.has_selector) {
            enc.setPipeline(self.p_sel_proj);
            enc.setRef(mask_normed, 0);
            enc.setRef(self.sel_hidden_proj.?, 1);
            enc.setBuffer(self.sel_proj_out_buf, 0, 2);
            enc.setU32Pair(mask_rows, c.selector_rank, 3);
            enc.setU32Pair(c.hidden_size, 0, 4);
            enc.dispatchGroups(ceilDiv(c.selector_rank, 8), mask_rows, 1);
            enc.barrier();
        }

        const tp = TopkParams{
            .rows = mask_rows,
            .span0_len = span0_len,
            .span1_len = span1_len,
            .span1_base = qwen38_span1_start,
            .spans = 16,
        };
        enc.setPipeline(self.p_topk_span);
        enc.setBuffer(self.logits0_buf, 0, 0);
        enc.setBuffer(self.logits1_buf, 0, 1);
        enc.setBuffer(self.topk_partials_buf, 0, 2);
        enc.setValue(tp, 3);
        enc.dispatchGroups(16, mask_rows, 1);
        enc.barrier();

        enc.setPipeline(self.p_topk_merge);
        enc.setBuffer(self.topk_partials_buf, 0, 0);
        enc.setBuffer(self.topk_out_buf, 0, 1);
        enc.setU32Pair(mask_rows, 0, 2);
        enc.dispatchGroups(mask_rows, 1, 1);

        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        self.ctx_end = new_ctx_end;
        self.ctx_begin = new_ctx_begin;

        var out_entries: [max_block_size * topk_k]TopkEntry = undefined;
        const n_entries: usize = @as(usize, mask_rows) * topk_k;
        try self.ctx.download(self.topk_out_buf, 0, std.mem.sliceAsBytes(out_entries[0..n_entries]));

        var block = DraftBlock{
            .len = @min(@as(usize, max_drafts), @as(usize, mask_rows)),
        };
        for (0..n_entries) |i| {
            self.cand_tokens[i] = out_entries[i].token;
            self.cand_unary[i] = out_entries[i].score;
            block.topk_tokens[i] = out_entries[i].token;
            block.topk_scores[i] = out_entries[i].score;
        }

        if (self.has_selector and c.selector_rank <= 256) {
            const proj_n: usize = @as(usize, mask_rows) * c.selector_rank;
            try self.ctx.download(self.sel_proj_out_buf, 0, std.mem.sliceAsBytes(self.cand_proj[0..proj_n]));
            self.selectBestChain(pending, block.len, 1.2, 0.7, block.tokens[0..block.len]);
        } else {
            for (0..block.len) |r| {
                block.tokens[r] = out_entries[r * topk_k].token;
            }
        }

        self.last_draft_ms = os.nowMs() - t0;
        return block;
    }

    // Run block-diffusion draft pass and grow a best-first speculative draft tree.
    pub fn proposeTree(self: *DFlashDrafter, pending: u32, max_nodes: u32, tree: *DraftTree) !void {
        const blk = try self.proposeBlock(pending, self.c.block_size - 1);
        if (self.has_selector) {
            self.buildBilinearTree(pending, max_nodes, 1.2, 0.7, tree);
            return;
        }
        const take = @min(@min(@as(usize, max_nodes), blk.len), DraftTree.max_nodes);
        tree.count = take;
        for (0..take) |i| {
            tree.tokens[i] = blk.tokens[i];
            tree.parents[i] = if (i == 0) -1 else @as(i32, @intCast(i - 1));
            tree.scores[i] = blk.topk_scores[i * topk_k];
        }
    }

    // Convert last top-16 candidate lattice into normalized SparseDist slices for lossless T>0 verification.
    pub fn buildDraftSparseDists(
        self: *const DFlashDrafter,
        a: std.mem.Allocator,
        count: usize,
        params: samp_mod.SamplingParams,
    ) ![]samp_mod.SparseDist {
        const n = @min(count, @as(usize, self.c.block_size - 1));
        const dists = try a.alloc(samp_mod.SparseDist, n);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| dists[i].deinit(a);
            a.free(dists);
        }
        const temp: f32 = if (params.temperature > 1e-6) params.temperature else 1.0;
        const inv_t = 1.0 / temp;
        for (0..n) |r| {
            var d = samp_mod.SparseDist{};
            errdefer d.deinit(a);
            const base = r * topk_k;
            const max_s = self.cand_unary[base];
            var sum: f32 = 0.0;
            for (0..topk_k) |i| {
                const s = self.cand_unary[base + i];
                if (!std.math.isFinite(s)) continue;
                const p = @exp((s - max_s) * inv_t);
                try d.cands.append(a, .{ .id = self.cand_tokens[base + i], .prob = p });
                sum += p;
            }
            if (sum > 0.0) {
                const inv_s = 1.0 / sum;
                for (d.cands.items) |*item| item.prob *= inv_s;
            } else if (d.cands.items.len > 0) {
                d.cands.items[0].prob = 1.0;
            }
            dists[r] = d;
            built += 1;
        }
        return dists;
    }

    pub fn verifyDraftBlock(
        self: *const DFlashDrafter,
        verifier: *spec_mod.SpecVerifier,
        block: *const DraftBlock,
        target_argmax: []const u32,
    ) spec_mod.VerifyResult {
        _ = self;
        return verifier.verifyGreedyChain(block.slice(), target_argmax);
    }

    fn edgeScore(self: *const DFlashDrafter, parent_tok: u32, child_tok: u32, depth: usize) f64 {
        const rank: usize = self.c.selector_rank;
        if (@as(usize, parent_tok) * rank + rank > self.pred_codebook.len or
            @as(usize, child_tok) * rank + rank > self.succ_codebook.len)
        {
            return 0.0;
        }
        const p_row = self.pred_codebook[@as(usize, parent_tok) * rank ..][0..rank];
        const s_row = self.succ_codebook[@as(usize, child_tok) * rank ..][0..rank];
        const h_row = self.cand_proj[depth * rank ..][0..rank];
        var acc: f64 = 0.0;
        for (0..rank) |r| {
            const pv: f32 = @bitCast(@as(u32, p_row[r]) << 16);
            const sv: f32 = @bitCast(@as(u32, s_row[r]) << 16);
            acc += @as(f64, pv) * @as(f64, h_row[r]) * @as(f64, sv);
        }
        return acc;
    }

    // Bellman DP over top-16 bilinear lattice maximizing expected accepted prefix length.
    fn selectBestChain(self: *const DFlashDrafter, root_tok: u32, len: usize, tau: f64, edge_w: f64, out_tokens: []u32) void {
        if (len == 0) return;
        const k: usize = topk_k;
        var dp: [max_block_size + 1][topk_k]f64 = @splat(@splat(0.0));
        var choice: [max_block_size][topk_k]u8 = @splat(@splat(0));

        var r: usize = len;
        while (r > 0) {
            r -= 1;
            const row_off = r * k;
            const n_prev: usize = if (r == 0) 1 else k;
            for (0..n_prev) |pi| {
                const p_tok: u32 = if (r == 0) root_tok else self.cand_tokens[(r - 1) * k + pi];
                var sc: [topk_k]f64 = @splat(0.0);
                var valid: [topk_k]bool = @splat(false);
                var max_s: f64 = -std.math.inf(f64);
                for (0..k) |ci| {
                    const u = self.cand_unary[row_off + ci];
                    if (!std.math.isFinite(u)) continue;
                    const c_tok = self.cand_tokens[row_off + ci];
                    const s = (@as(f64, u) + edge_w * self.edgeScore(p_tok, c_tok, r)) / tau;
                    sc[ci] = s;
                    valid[ci] = true;
                    if (s > max_s) max_s = s;
                }
                var denom: f64 = 0.0;
                var probs: [topk_k]f64 = @splat(0.0);
                if (std.math.isFinite(max_s)) {
                    for (0..k) |ci| {
                        if (!valid[ci]) continue;
                        const e = @exp(sc[ci] - max_s);
                        probs[ci] = e;
                        denom += e;
                    }
                }
                var best_ci: usize = 0;
                var best_val: f64 = -1.0;
                const inv_d: f64 = if (denom > 0.0) 1.0 / denom else 0.0;
                for (0..k) |ci| {
                    if (!valid[ci]) continue;
                    const p = probs[ci] * inv_d;
                    const expected = p * (1.0 + dp[r + 1][ci]);
                    if (expected > best_val) {
                        best_val = expected;
                        best_ci = ci;
                    }
                }
                dp[r][pi] = if (best_val > 0.0) best_val else 0.0;
                choice[r][pi] = @intCast(best_ci);
            }
        }

        var cur: usize = 0;
        for (0..len) |step| {
            const pick: usize = choice[step][cur];
            out_tokens[step] = self.cand_tokens[step * k + pick];
            cur = pick;
        }
    }

    fn buildBilinearTree(self: *const DFlashDrafter, root_tok: u32, max_nodes: u32, tau: f64, edge_w: f64, tree: *DraftTree) void {
        const limit = @min(@as(usize, max_nodes), DraftTree.max_nodes);
        const max_depth: usize = self.c.block_size - 1;
        tree.count = 0;

        const Cand = struct { score: f64, parent: i32, token: u32, depth: usize };
        var frontier: [512]Cand = undefined;
        var f_len: usize = 0;

        const expand = struct {
            fn run(d: *const DFlashDrafter, p_tok: u32, p_idx: i32, depth: usize, md: usize, cum: f64, t: f64, ew: f64, buf: *[512]Cand, len: *usize) void {
                if (depth >= md) return;
                var sc: [topk_k]f64 = undefined;
                var max_s: f64 = -std.math.inf(f64);
                const row_off = depth * topk_k;
                for (0..topk_k) |i| {
                    const tok = d.cand_tokens[row_off + i];
                    const s = (@as(f64, d.cand_unary[row_off + i]) + ew * d.edgeScore(p_tok, tok, depth)) / t;
                    sc[i] = s;
                    if (s > max_s) max_s = s;
                }
                var denom: f64 = 0.0;
                for (0..topk_k) |i| {
                    sc[i] -= max_s;
                    denom += @exp(sc[i]);
                }
                const log_z = @log(denom);
                for (0..topk_k) |i| {
                    if (len.* >= buf.len) break;
                    buf[len.*] = .{
                        .score = cum + sc[i] - log_z,
                        .parent = p_idx,
                        .token = d.cand_tokens[row_off + i],
                        .depth = depth,
                    };
                    len.* += 1;
                }
            }
        }.run;

        expand(self, root_tok, -1, 0, max_depth, 0.0, tau, edge_w, &frontier, &f_len);

        while (tree.count < limit and f_len > 0) {
            var best_i: usize = 0;
            for (1..f_len) |i| {
                if (frontier[i].score > frontier[best_i].score) best_i = i;
            }
            const pick = frontier[best_i];
            frontier[best_i] = frontier[f_len - 1];
            f_len -= 1;

            const idx: i32 = @intCast(tree.count);
            tree.tokens[tree.count] = pick.token;
            tree.parents[tree.count] = pick.parent;
            tree.scores[tree.count] = pick.score;
            tree.count += 1;

            if (tree.count < limit and pick.depth + 1 < max_depth) {
                expand(self, pick.token, idx, pick.depth + 1, max_depth, pick.score, tau, edge_w, &frontier, &f_len);
            }
        }
    }
};

pub const Drafter = DFlashDrafter;

pub const TargetVerifyHooks = struct {
    user_data: ?*anyopaque = null,
    verify_chain: *const fn (ud: ?*anyopaque, row_tokens: []const u32, out_argmax: []u32) anyerror!void,
    commit_kept: *const fn (ud: ?*anyopaque, kept_rows: []const u32, out_taps: []BufferRef) anyerror!usize,
};

// High-level speculative decode loop combining DFlash2 drafting, SuffixIndex copy fast-path, and SpecVerifier.
pub const DFlashRunner = struct {
    drafter: *DFlashDrafter,
    verifier: spec_mod.SpecVerifier,
    suffix: spec_mod.SuffixIndex,

    pub fn init(a: std.mem.Allocator, drafter: *DFlashDrafter) !DFlashRunner {
        return .{
            .drafter = drafter,
            .verifier = spec_mod.SpecVerifier.init(drafter.c.block_size - 1, drafter.c.block_size - 1),
            .suffix = try spec_mod.SuffixIndex.init(a),
        };
    }

    pub fn deinit(self: *DFlashRunner) void {
        self.suffix.deinit();
    }

    pub fn generateFromPrefilled(
        self: *DFlashRunner,
        prompt: []const u32,
        first_tok: u32,
        max_tokens: usize,
        stop_on_eos: bool,
        hooks: TargetVerifyHooks,
        on_token: model_mod.TokenCallback,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        self.verifier.reset();
        self.suffix.reset();
        try self.suffix.appendSlice(prompt);

        if (max_tokens == 0) return self.verifier.stats;
        const td0 = os.nowMs();
        var pending = first_tok;

        if (stop_on_eos and m.c.isEos(pending)) return self.verifier.stats;
        if (on_token) |f| {
            if (!f(cb_ctx, pending)) return self.verifier.stats;
        }
        var emitted_total: usize = 1;
        self.verifier.stats.tokens_generated = emitted_total;

        var row_tokens: [max_block_size + 1]u32 = undefined;
        var target_picks: [max_block_size + 1]u32 = undefined;
        var tap_refs: [max_target_layers]BufferRef = undefined;

        while (emitted_total < max_tokens) {
            const rem = max_tokens - emitted_total;
            const room: usize = if (m.pos < m.max_context) m.max_context - m.pos else 0;
            if (room == 0) break;

            const k_want = self.verifier.recommendedLookahead(rem, room);
            var n_draft: usize = 0;
            row_tokens[0] = pending;

            if (k_want > 0) {
                const copy_prop = self.suffix.propose(pending, k_want);
                if (copy_prop.match_len >= 6 and copy_prop.len >= 4) {
                    n_draft = @min(copy_prop.len, max_block_size);
                    @memcpy(row_tokens[1 .. 1 + n_draft], copy_prop.tokens[0..n_draft]);
                } else {
                    const td_s = os.nowMs();
                    const blk = try self.drafter.proposeBlock(pending, @intCast(k_want));
                    self.verifier.stats.draft_ms += os.nowMs() - td_s;
                    n_draft = blk.len;
                    @memcpy(row_tokens[1 .. 1 + n_draft], blk.slice());
                }
            }

            const tv_s = os.nowMs();
            try hooks.verify_chain(hooks.user_data, row_tokens[0 .. 1 + n_draft], target_picks[0 .. 1 + n_draft]);
            self.verifier.stats.verify_ms += os.nowMs() - tv_s;

            const vres = self.verifier.verifyGreedyChain(row_tokens[1 .. 1 + n_draft], target_picks[0 .. 1 + n_draft]);
            try self.suffix.append(pending);

            var hit_stop = false;
            var kept_cnt: usize = 1;
            const emitted = vres.emittedSlice();
            for (emitted, 0..) |tok, idx| {
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_stop = true;
                    break;
                }
                if (on_token) |f| {
                    if (!f(cb_ctx, tok)) {
                        hit_stop = true;
                        break;
                    }
                }
                emitted_total += 1;
                if (idx < vres.accepted_drafts) {
                    try self.suffix.append(tok);
                    kept_cnt = idx + 2;
                }
                if (emitted_total >= max_tokens) {
                    hit_stop = true;
                    break;
                }
            }

            const keep_slice = vres.kept_rows[0..@min(kept_cnt, vres.kept_count)];
            const n_taps = try hooks.commit_kept(hooks.user_data, keep_slice, &tap_refs);
            if (n_taps > 0) {
                try self.drafter.absorbTapBuffers(tap_refs[0..n_taps], keep_slice);
            }

            pending = vres.next_pending;
            if (hit_stop) break;
        }

        self.verifier.stats.tokens_generated = emitted_total;
        self.verifier.stats.decode_ms = os.nowMs() - td0;
        if (os.getEnv("VULKAN_TF_DFLASH_PROFILE") != null) {
            const vs = self.verifier.stats;
            const other = vs.decode_ms - vs.draft_ms - vs.verify_ms;
            std.debug.print("DFlashProfile: rounds={d} draft={d:.1}ms ({d:.1}/r) verify={d:.1}ms ({d:.1}/r) commit+absorb={d:.1}ms ({d:.1}/r)\n", .{
                vs.rounds,
                vs.draft_ms,
                if (vs.rounds > 0) vs.draft_ms / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
                vs.verify_ms,
                if (vs.rounds > 0) vs.verify_ms / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
                other,
                if (vs.rounds > 0) other / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
            });
        }
        return self.verifier.stats;
    }

    // End-to-end speculative generation: prefill with tap capture + DFlash2 draft/verify loop.
    pub fn generateModel(
        self: *DFlashRunner,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        on_token: model_mod.TokenCallback,
        cb_ctx: ?*anyopaque,
    ) !model_mod.GenStats {
        const m = self.drafter.target;
        self.drafter.reset();
        try m.reset();
        try m.enableTaps(self.drafter.c.target_layer_ids[0..self.drafter.c.num_target_layers]);

        const TapCtx = struct {
            drafter: *DFlashDrafter,
            rows_buf: [256]u32 = blk: {
                var arr: [256]u32 = undefined;
                for (0..256) |i| arr[i] = @intCast(i);
                break :blk arr;
            },

            fn onChunk(ud: ?*anyopaque, taps: []const BufferRef, n_rows: u32) anyerror!void {
                const tc: *@This() = @ptrCast(@alignCast(ud.?));
                var off: usize = 0;
                while (off < n_rows) {
                    const take = @min(@as(usize, n_rows) - off, tc.rows_buf.len);
                    var slice_rows: [256]u32 = undefined;
                    for (0..take) |i| slice_rows[i] = @intCast(off + i);
                    try tc.drafter.absorbTapBuffers(taps, slice_rows[0..take]);
                    off += take;
                }
            }
        };
        var tap_ctx = TapCtx{ .drafter = self.drafter };

        const t_total0 = os.nowMs();
        const first_tok = try m.prefillWithTaps(prompt, TapCtx.onChunk, &tap_ctx);
        const prefill_ms = os.nowMs() - t_total0;

        const VerifyCtx = struct {
            m: *Model,
            last_tokens: [max_block_size + 1]u32 = @splat(0),
            last_len: usize = 0,

            fn verifyChain(ud: ?*anyopaque, row_toks: []const u32, out_argmax: []u32) anyerror!void {
                const vc: *@This() = @ptrCast(@alignCast(ud.?));
                vc.last_len = @min(row_toks.len, vc.last_tokens.len);
                @memcpy(vc.last_tokens[0..vc.last_len], row_toks[0..vc.last_len]);
                try vc.m.forwardVerify(row_toks, out_argmax);
            }

            fn commitKept(ud: ?*anyopaque, kept_rows: []const u32, out_taps: []BufferRef) anyerror!usize {
                const vc: *@This() = @ptrCast(@alignCast(ud.?));
                return vc.m.commitVerified(kept_rows, vc.last_tokens[0..vc.last_len], out_taps);
            }
        };
        var vctx = VerifyCtx{ .m = m };
        const hooks = TargetVerifyHooks{
            .user_data = &vctx,
            .verify_chain = VerifyCtx.verifyChain,
            .commit_kept = VerifyCtx.commitKept,
        };

        const sstats = try self.generateFromPrefilled(prompt, first_tok, max_tokens, stop_on_eos, hooks, on_token, cb_ctx);
        const total_ms = os.nowMs() - t_total0;
        return .{
            .prompt_tokens = @intCast(prompt.len),
            .completion_tokens = @intCast(sstats.tokens_generated),
            .rounds = @intCast(sstats.rounds),
            .drafts_accepted = @intCast(sstats.drafts_accepted),
            .drafts_proposed = @intCast(sstats.drafts_proposed),
            .prefill_ms = prefill_ms,
            .decode_ms = sstats.decode_ms,
            .total_ms = total_ms,
            .tok_per_sec = sstats.tokPerSec(),
        };
    }
};

const QuantQ4 = struct {
    words: []u32,
    scales: []u16,
    biases: []u16,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(val: f32) u16 {
    const u: u32 = @bitCast(val);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn readTensorValF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => @floatCast(@as(f16, @bitCast(t.asSlice(u16)[idx]))),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

const QuantWorkerCtx = struct {
    src: st.Tensor,
    words: []u32,
    scales: []u16,
    biases: []u16,
    k: usize,
    row_start: usize,
    row_end: usize,
};

fn quantRowsRange(ctx: QuantWorkerCtx) void {
    const k = ctx.k;
    const groups = k / 64;
    const words_per_row = k / 8;
    for (ctx.row_start..ctx.row_end) |r| {
        const w_row = ctx.words[r * words_per_row ..][0..words_per_row];
        const s_row = ctx.scales[r * groups ..][0..groups];
        const b_row = ctx.biases[r * groups ..][0..groups];
        for (0..groups) |g| {
            var vals: [64]f32 = undefined;
            var w_min: f32 = std.math.inf(f32);
            var w_max: f32 = -std.math.inf(f32);
            const base = r * k + g * 64;
            for (0..64) |j| {
                const v = readTensorValF32(ctx.src, base + j);
                vals[j] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            const scale_bf = f32ToBf16((w_max - w_min) / 15.0);
            const bias_bf = f32ToBf16(w_min);
            const scale = bf16ToF32(scale_bf);
            const bias = bf16ToF32(bias_bf);
            const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
            s_row[g] = scale_bf;
            b_row[g] = bias_bf;

            for (0..8) |wi| {
                var packed_w: u32 = 0;
                for (0..8) |ni| {
                    const v = vals[wi * 8 + ni];
                    const q: u32 = if (inv_scale > 0.0)
                        @intFromFloat(@round(std.math.clamp((v - bias) * inv_scale, 0.0, 15.0)))
                    else
                        0;
                    packed_w |= (q & 0xF) << @intCast(ni * 4);
                }
                w_row[g * 8 + wi] = packed_w;
            }
        }
    }
}

// Pure-Zig multi-threaded on-the-fly BF16/F16/F32 -> Q4_g64 affine quantizer (zero external libs).
pub fn quantizeTensorToQ4G64(a: std.mem.Allocator, t: st.Tensor, n: u32, k: u32) !QuantQ4 {
    const nu: usize = n;
    const ku: usize = k;
    const groups = ku / 64;
    const words_per_row = ku / 8;

    const words = try a.alloc(u32, nu * words_per_row);
    errdefer a.free(words);
    const scales = try a.alloc(u16, nu * groups);
    errdefer a.free(scales);
    const biases = try a.alloc(u16, nu * groups);
    errdefer a.free(biases);

    const n_threads: usize = if (nu >= 512) 4 else 1;
    if (n_threads == 1) {
        quantRowsRange(.{ .src = t, .words = words, .scales = scales, .biases = biases, .k = ku, .row_start = 0, .row_end = nu });
        return .{ .words = words, .scales = scales, .biases = biases };
    }

    var threads: [4]?std.Thread = @splat(null);
    const chunk = (nu + n_threads - 1) / n_threads;
    for (0..n_threads) |ti| {
        const rs = ti * chunk;
        if (rs >= nu) break;
        const re = @min(nu, rs + chunk);
        const wctx = QuantWorkerCtx{ .src = t, .words = words, .scales = scales, .biases = biases, .k = ku, .row_start = rs, .row_end = re };
        threads[ti] = std.Thread.spawn(.{}, quantRowsRange, .{wctx}) catch blk: {
            quantRowsRange(wctx);
            break :blk null;
        };
    }
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
    return .{ .words = words, .scales = scales, .biases = biases };
}

const Qk4WorkerCtx = struct {
    src: st.Tensor,
    dst: []u8,
    k: usize,
    row_start: usize,
    row_end: usize,
};

fn quantQk4RowsRange(ctx: Qk4WorkerCtx) void {
    const k = ctx.k;
    const n_tiles = k / kpack.QK4_TILE_ELEMS;
    const tile_bytes: usize = kpack.QK4_TILE_BYTES;
    for (ctx.row_start..ctx.row_end) |r| {
        for (0..n_tiles) |t| {
            const tile_dst = ctx.dst[(r * n_tiles + t) * tile_bytes ..][0..tile_bytes];
            for (0..4) |sub| {
                var vals: [64]f32 = undefined;
                var w_min: f32 = std.math.inf(f32);
                var w_max: f32 = -std.math.inf(f32);
                const base = r * k + t * 256 + sub * 64;
                for (0..64) |j| {
                    const v = readTensorValF32(ctx.src, base + j);
                    vals[j] = v;
                    if (v < w_min) w_min = v;
                    if (v > w_max) w_max = v;
                }
                const sc_clamped = std.math.clamp((w_max - w_min) / 15.0, 0.0, 65504.0);
                const bi_clamped = std.math.clamp(w_min, -65504.0, 65504.0);
                const sc_h: f16 = @floatCast(sc_clamped);
                const bi_h: f16 = @floatCast(bi_clamped);
                const sc: f32 = @floatCast(sc_h);
                const bi: f32 = @floatCast(bi_h);
                const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                std.mem.writeInt(u32, tile_dst[sub * 4 ..][0..4], hdr, .little);

                for (0..8) |wi| {
                    var packed_w: u32 = 0;
                    for (0..8) |ni| {
                        const v = vals[wi * 8 + ni];
                        const q: u32 = if (inv_sc > 0.0)
                            @intFromFloat(@round(std.math.clamp((v - bi) * inv_sc, 0.0, 15.0)))
                        else
                            0;
                        packed_w |= (q & 0xF) << @intCast(ni * 4);
                    }
                    const pay_off = kpack.QK4_HEADER_BYTES + (sub * 8 + wi) * 4;
                    std.mem.writeInt(u32, tile_dst[pay_off..][0..4], packed_w, .little);
                }
            }
        }
    }
}

// Pure-Zig multi-threaded BF16/F16/F32 -> 144-byte QK4_256 tile quantizer (zero external libs).
pub fn quantizeTensorToQk4(a: std.mem.Allocator, t: st.Tensor, n: u32, k: u32) ![]u8 {
    const nu: usize = n;
    const ku: usize = k;
    const dst = try a.alloc(u8, kpack.qk4ByteSize(nu, ku));
    errdefer a.free(dst);

    const cpus = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (nu >= 256) @min(@max(cpus, 1), 16) else 1;
    if (n_threads == 1) {
        quantQk4RowsRange(.{ .src = t, .dst = dst, .k = ku, .row_start = 0, .row_end = nu });
        return dst;
    }

    var threads: [16]?std.Thread = @splat(null);
    const chunk = (nu + n_threads - 1) / n_threads;
    for (0..n_threads) |ti| {
        const rs = ti * chunk;
        if (rs >= nu) break;
        const re = @min(nu, rs + chunk);
        const wctx = Qk4WorkerCtx{ .src = t, .dst = dst, .k = ku, .row_start = rs, .row_end = re };
        threads[ti] = std.Thread.spawn(.{}, quantQk4RowsRange, .{wctx}) catch blk: {
            quantQk4RowsRange(wctx);
            break :blk null;
        };
    }
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
    return dst;
}

fn fmtL(buf: *[160]u8, li: usize, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
}

fn getL(ckpt: *const st.Checkpoint, buf: *[160]u8, li: usize, suffix: []const u8) !st.Tensor {
    return ckpt.get(try fmtL(buf, li, suffix));
}

fn getLOpt(ckpt: *const st.Checkpoint, buf: *[160]u8, li: usize, suffix: []const u8) ?st.Tensor {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return null;
    return ckpt.getOptional(key);
}

test "dflash2 spirv kernels validate and q4/qk4 quantizers roundtrip" {
    const a = std.testing.allocator;

    const k0a = try buildDflashBf16ToF32(a);
    defer a.free(k0a);
    try spv.validateModule(k0a);

    const k0b = try buildDflashBf16RowToF16Safe(a);
    defer a.free(k0b);
    try spv.validateModule(k0b);

    const k1 = try buildDflashGatherTaps(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildDflashDynConv(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildDflashDynConvAddRms(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildDflashQkRopeStore(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const k5 = try buildDflashAttn(a);
    defer a.free(k5);
    try spv.validateModule(k5);

    const k6 = try buildDflashSelectorProj(a);
    defer a.free(k6);
    try spv.validateModule(k6);

    const k7 = try buildDflashTopk16Span(a);
    defer a.free(k7);
    try spv.validateModule(k7);

    const k8 = try buildDflashTopk16Merge(a);
    defer a.free(k8);
    try spv.validateModule(k8);

    // Quantize synthetic F32 weights to Q4_g64 and verify bounded reconstruction error.
    var raw: [4 * 256]f32 = undefined;
    for (&raw, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 64)) - 32)) * 0.05;
    }
    const tensor = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&raw),
        .dtype = .f32,
        .shape = .{ 4, 256, 0, 0, 0, 0 },
        .rank = 2,
    };
    const q = try quantizeTensorToQ4G64(a, tensor, 4, 256);
    defer {
        a.free(q.words);
        a.free(q.scales);
        a.free(q.biases);
    }
    const sc = bf16ToF32(q.scales[0]);
    const bi = bf16ToF32(q.biases[0]);
    for (0..64) |col| {
        const nib: u32 = (q.words[col / 8] >> @intCast((col % 8) * 4)) & 0xF;
        const recon = @as(f32, @floatFromInt(nib)) * sc + bi;
        try std.testing.expect(@abs(recon - raw[col]) <= 0.12);
    }

    // Quantize synthetic F32 weights to 144-byte QK4_256 tiles and verify header + payload roundtrip.
    const qk4 = try quantizeTensorToQk4(a, tensor, 4, 256);
    defer a.free(qk4);
    try std.testing.expectEqual(@as(usize, 4 * 144), qk4.len);
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, qk4[sub * 4 ..][0..4], .little);
        const h_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const h_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..64) |j| {
            const pay_off = 16 + (sub * 8 + j / 8) * 4;
            const word = std.mem.readInt(u32, qk4[pay_off..][0..4], .little);
            const nib: u32 = (word >> @intCast((j % 8) * 4)) & 0xF;
            const recon = @as(f32, @floatFromInt(nib)) * h_sc + h_bi;
            try std.testing.expect(@abs(recon - raw[sub * 64 + j]) <= 0.12);
        }
    }
}

test "dflash2 bilinear chain selector maximizes expected accepted prefix" {
    var d: DFlashDrafter = undefined;
    d.c = .{ .selector_rank = 2, .block_size = 3 };
    var pred = [_]u16{
        f32ToBf16(1.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(1.0),
        f32ToBf16(1.0), f32ToBf16(0.0),
    };
    var succ = [_]u16{
        f32ToBf16(0.0), f32ToBf16(0.0),
        f32ToBf16(1.0), f32ToBf16(0.0),
        f32ToBf16(0.0), f32ToBf16(1.0),
    };
    d.pred_codebook = &pred;
    d.succ_codebook = &succ;
    d.cand_tokens = @splat(0);
    d.cand_unary = @splat(-std.math.inf(f32));
    d.cand_proj = @splat(0.0);

    // Depth 0: token 0 has slightly higher unary (1.0 vs 0.9), but edge(root=0 -> 1) = +6.0.
    d.cand_tokens[0] = 0;
    d.cand_unary[0] = 1.0;
    d.cand_tokens[1] = 1;
    d.cand_unary[1] = 0.9;
    d.cand_proj[0] = 6.0;
    d.cand_proj[1] = 6.0;

    // Depth 1: edge(1 -> 2) = +6.0 lifts token 2 over token 0.
    d.cand_tokens[topk_k + 0] = 0;
    d.cand_unary[topk_k + 0] = 1.0;
    d.cand_tokens[topk_k + 1] = 2;
    d.cand_unary[topk_k + 1] = 0.9;
    d.cand_proj[2] = 6.0;
    d.cand_proj[3] = 6.0;

    var chosen: [2]u32 = .{ 0, 0 };
    d.selectBestChain(0, 2, 1.2, 0.7, &chosen);
    try std.testing.expectEqual(@as(u32, 1), chosen[0]);
    try std.testing.expectEqual(@as(u32, 2), chosen[1]);
}

test "dflash2 vktf pack cache fingerprint, path, and qk4 roundtrip" {
    const c_rm = struct {
        extern "c" fn remove(path: [*:0]const u8) c_int;
    };
    const a = std.testing.allocator;
    const cfg0 = DFlashConfig{};
    var cfg1 = DFlashConfig{};
    cfg1.hidden_size = 4096;

    const shard_a: [64]u8 = @splat(0);
    const shard_b: [128]u8 = @splat(0);
    const maps0 = [_][]const u8{&shard_a};
    const maps1 = [_][]const u8{&shard_b};

    const fp0 = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps0);
    const fp0_repeat = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps0);
    const fp_dir = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_b", cfg0, &maps0);
    const fp_cfg = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg1, &maps0);
    const fp_sz = computeDflashFingerprint(a, "/tmp/no_such_dflash_dir_a", cfg0, &maps1);

    try std.testing.expectEqual(fp0, fp0_repeat);
    try std.testing.expect(fp0 != fp_dir);
    try std.testing.expect(fp0 != fp_cfg);
    try std.testing.expect(fp0 != fp_sz);

    const cache_path = try dflashCachePath(a, fp0);
    defer a.free(cache_path);
    var exp_buf: [40]u8 = undefined;
    const exp_name = try std.fmt.bufPrint(&exp_buf, "dflash_{x:0>16}.vktf", .{fp0});
    try std.testing.expect(std.mem.endsWith(u8, cache_path, exp_name));

    var raw: [4 * 256]f32 = undefined;
    for (&raw, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 64)) - 32)) * 0.05;
    const tensor = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&raw),
        .dtype = .f32,
        .shape = .{ 4, 256, 0, 0, 0, 0 },
        .rank = 2,
    };
    const qk4 = try quantizeTensorToQk4(a, tensor, 4, 256);
    defer a.free(qk4);

    const tmp_vktf = "/tmp/vktf_dflash_cache_test.vktf";
    defer _ = c_rm.remove(tmp_vktf);

    var writer = pcache.Writer.init(a);
    defer writer.deinit();
    var ws = CacheWriteState{ .writer = &writer, .enabled = true };
    ws.recordBytes("fc", 4, 256, qk4);
    ws.recordBytes("layers.0.self_attn.q_proj", 4, 256, qk4);
    try writer.saveToPath(tmp_vktf, fp0);

    const mapped = try os.mapFile(a, tmp_vktf);
    defer os.unmapFile(mapped);
    const parsed = try pcache.validateMapped(mapped, fp0);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_entries);
    try std.testing.expectEqualStrings("fc", parsed.entries[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj", parsed.entries[1].nameSlice());

    const base: usize = @intCast(parsed.hdr.data_offset);
    const s0 = mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..qk4.len];
    const s1 = mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..qk4.len];
    try std.testing.expectEqualSlices(u8, qk4, s0);
    try std.testing.expectEqualSlices(u8, qk4, s1);
    try std.testing.expectError(error.InvalidHeader, pcache.validateMapped(mapped, fp0 ^ 1));
}

test "dflash2 split-k policy matches buffer and projection bounds" {
    var d: DFlashDrafter = undefined;
    d.p_splitk_reduce = null;
    d.splitk_buf = .{};
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));

    d.p_splitk_reduce = Pipeline{};
    d.splitk_buf.len = 0;
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));

    d.splitk_buf.len = 8 * 1024 * 1024;
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 5120, 25600));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 4096, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 1024, 5120));
    try std.testing.expectEqual(@as(u32, 2), d.chooseSplitK(16, 17408, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(16, 5120, 17408));
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(15, 98304, 5120));
    try std.testing.expectEqual(@as(u32, 4), d.chooseSplitK(15, 288, 5120));
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 1024));

    d.splitk_buf.len = 16 * 5120 * 2 * 4;
    try std.testing.expectEqual(@as(u32, 2), d.chooseSplitK(16, 5120, 5120));
    d.splitk_buf.len = 16 * 5120 * 4;
    try std.testing.expectEqual(@as(u32, 1), d.chooseSplitK(16, 5120, 5120));
}

test "dflash2 qk4 m16 v4 toggle and dispatch selection tiers" {
    try std.testing.expect(useM16V4(null, true));
    try std.testing.expect(useM16V4("1", true));
    try std.testing.expect(!useM16V4("0", true));
    try std.testing.expect(!useM16V4(" 0 ", true));
    try std.testing.expect(!useM16V4(null, false));
    try std.testing.expect(!useM16V4("1", false));

    const full = DrafterQk4Caps{
        .has_m16 = true,
        .has_m16_v4 = true,
        .has_m64 = true,
        .use_m16_v4 = true,
    };
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(2, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(8, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, selectDrafterQk4Tier(16, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(48, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(128, full));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(512, full));

    var disabled = full;
    disabled.use_m16_v4 = false;
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(2, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(8, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, selectDrafterQk4Tier(16, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(48, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(128, disabled));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, selectDrafterQk4Tier(512, disabled));

    const no_wmma = DrafterQk4Caps{};
    try std.testing.expectEqual(DrafterQk4Tier.gemv, selectDrafterQk4Tier(1, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(2, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(16, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(48, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(128, no_wmma));
    try std.testing.expectEqual(DrafterQk4Tier.gemm_m8, selectDrafterQk4Tier(512, no_wmma));

    var d: DFlashDrafter = undefined;
    var p_m16 = Pipeline{ .wave32 = true };
    p_m16.name[0] = 'b';
    var p_m16_v4 = Pipeline{ .wave32 = true };
    p_m16_v4.name[0] = 'v';
    d.p_gemm_wmma_qk4 = Pipeline{ .wave32 = true };
    d.p_gemm_wmma_qk4_m16 = p_m16;
    d.p_gemm_wmma_qk4_m16_v4 = p_m16_v4;
    d.use_m16_v4 = true;

    try std.testing.expectEqual(@as(u8, 'v'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16_v4, d.selectQk4Tier(16));
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m64, d.selectQk4Tier(48));

    d.use_m16_v4 = false;
    try std.testing.expectEqual(@as(u8, 'b'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, d.selectQk4Tier(16));

    d.use_m16_v4 = true;
    d.p_gemm_wmma_qk4_m16_v4 = null;
    try std.testing.expectEqual(@as(u8, 'b'), d.selectQk4M16Pipe().?.name[0]);
    try std.testing.expectEqual(DrafterQk4Tier.wmma_m16, d.selectQk4Tier(16));

    const a = std.testing.allocator;
    const spv_m16_v4 = try kpack.buildGemmWmmaQk4M16V4(a);
    defer a.free(spv_m16_v4);
    try spv.validateModule(spv_m16_v4);
}
