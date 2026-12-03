// Cross-platform Vulkan SPIR-V Vision Encoders for Qwen3.5-VL and Gemma 3 SigLIP.
const std = @import("std");
const gpu = @import("gpu.zig");
const spv = @import("spv.zig");
const st = @import("safetensors.zig");
const img = @import("image.zig");
const tok_mod = @import("tokenizer.zig");
const kops = @import("kernels_ops.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const Pipeline = gpu.Pipeline;
const ceilDiv = kops.ceilDiv;

pub const VisionKind = enum {
    none,
    qwen35_vl,
    gemma3_siglip,
};

pub const VisionConfig = struct {
    kind: VisionKind = .none,
    hidden_size: usize = 768,
    intermediate_size: usize = 3072,
    depth: usize = 12,
    num_heads: usize = 12,
    patch_size: usize = 16,
    temporal_patch_size: usize = 2,
    spatial_merge_size: usize = 2,
    num_position_embeddings: usize = 2304,
    image_size: usize = 896,
    mm_tokens_per_image: usize = 256,
    out_hidden_size: usize = 1024,
    layer_norm_eps: f32 = 1e-6,
    image_token_id: u32 = 248056,
    vision_start_token_id: u32 = 248053,
    vision_end_token_id: u32 = 248054,
    min_pixels: u64 = 65536,
    max_pixels: u64 = 1_048_576,

    pub fn headDim(self: VisionConfig) usize {
        return self.hidden_size / self.num_heads;
    }

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !?VisionConfig {
        const cfg_path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
        defer a.free(cfg_path);
        const raw = st.mapFile(a, cfg_path) catch return null;
        defer st.unmapFile(raw);

        const parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        const root = parsed.value.object;

        const vc_val = root.get("vision_config") orelse return null;
        if (vc_val != .object) return null;
        const vc = vc_val.object;

        const root_mt = if (root.get("model_type")) |v| (if (v == .string) v.string else "") else "";
        const vis_mt = if (vc.get("model_type")) |v| (if (v == .string) v.string else "") else "";

        const kind: VisionKind = if (std.mem.indexOf(u8, vis_mt, "siglip") != null or std.mem.indexOf(u8, root_mt, "gemma3") != null)
            .gemma3_siglip
        else if (std.mem.indexOf(u8, vis_mt, "qwen") != null or std.mem.indexOf(u8, root_mt, "qwen3_5") != null or std.mem.indexOf(u8, root_mt, "qwen3_vl") != null)
            .qwen35_vl
        else
            return null;

        const tc_obj: ?std.json.ObjectMap = if (root.get("text_config")) |tv| (if (tv == .object) tv.object else null) else null;
        const text_hidden = if (tc_obj) |tc| getUsize(tc, "hidden_size", 1024) else getUsize(root, "hidden_size", 1024);

        var out = VisionConfig{ .kind = kind };
        if (kind == .qwen35_vl) {
            out.hidden_size = getUsize(vc, "hidden_size", 768);
            out.intermediate_size = getUsize(vc, "intermediate_size", 3072);
            out.depth = getUsize(vc, "depth", getUsize(vc, "num_hidden_layers", 12));
            out.num_heads = getUsize(vc, "num_heads", getUsize(vc, "num_attention_heads", 12));
            out.patch_size = getUsize(vc, "patch_size", 16);
            out.temporal_patch_size = getUsize(vc, "temporal_patch_size", 2);
            out.spatial_merge_size = getUsize(vc, "spatial_merge_size", 2);
            out.num_position_embeddings = getUsize(vc, "num_position_embeddings", 2304);
            out.out_hidden_size = getUsize(vc, "out_hidden_size", text_hidden);
            out.layer_norm_eps = getF32(vc, "layer_norm_eps", 1e-6);
            if (std.math.cast(u32, getUsize(root, "image_token_id", 248056))) |id| out.image_token_id = id;
            if (std.math.cast(u32, getUsize(root, "vision_start_token_id", 248053))) |id| out.vision_start_token_id = id;
            if (std.math.cast(u32, getUsize(root, "vision_end_token_id", 248054))) |id| out.vision_end_token_id = id;

            const pp_path = try std.fs.path.join(a, &.{ model_dir, "preprocessor_config.json" });
            defer a.free(pp_path);
            if (st.mapFile(a, pp_path)) |pp_raw| {
                defer st.unmapFile(pp_raw);
                if (std.json.parseFromSlice(std.json.Value, a, pp_raw, .{})) |pp_p| {
                    defer pp_p.deinit();
                    if (pp_p.value == .object) {
                        if (pp_p.value.object.get("size")) |sz| {
                            if (sz == .object) {
                                const se = getUsize(sz.object, "shortest_edge", 65536);
                                if (se > 0) out.min_pixels = se;
                            }
                        }
                    }
                } else |_| {}
            } else |_| {}
        } else {
            out.hidden_size = getUsize(vc, "hidden_size", 1152);
            out.intermediate_size = getUsize(vc, "intermediate_size", 4304);
            out.depth = getUsize(vc, "num_hidden_layers", getUsize(vc, "depth", 27));
            out.num_heads = getUsize(vc, "num_attention_heads", getUsize(vc, "num_heads", 16));
            out.patch_size = getUsize(vc, "patch_size", 14);
            out.image_size = getUsize(vc, "image_size", 896);
            out.mm_tokens_per_image = getUsize(root, "mm_tokens_per_image", 256);
            out.out_hidden_size = text_hidden;
            out.layer_norm_eps = getF32(vc, "layer_norm_eps", 1e-6);
            if (std.math.cast(u32, getUsize(root, "image_token_index", getUsize(root, "image_token_id", 262144)))) |id| out.image_token_id = id;
            if (std.math.cast(u32, getUsize(root, "boi_token_index", 255999))) |id| out.vision_start_token_id = id;
            if (std.math.cast(u32, getUsize(root, "eoi_token_index", 256000))) |id| out.vision_end_token_id = id;
        }

        return out;
    }
};

fn getUsize(obj: std.json.ObjectMap, key: []const u8, default: usize) usize {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        .float => |f| if (f >= 0 and f < 1.8446744073709552e19) @intFromFloat(f) else default,
        else => default,
    };
}

fn getF32(obj: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn f16BitsToF32(b: u16) f32 {
    const h: f16 = @bitCast(b);
    return @floatCast(h);
}

const VitLinearParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    act: u32,
    add_res: u32,
};

const VitAttnParams = extern struct {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    scale: f32,
};

const VitPoolNormParams = extern struct {
    in_grid: u32,
    out_grid: u32,
    k_pool: u32,
    dim: u32,
    eps: f32,
    _pad: u32 = 0,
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

fn emitGeluTanh(b: *Builder, x: u32) u32 {
    const tf32 = b.typeF32();
    const x2 = b.fmul(x, x);
    const x3 = b.fmul(x2, x);
    const inner_raw = b.fmul(b.constF32(0.7978845608028654), b.fma(b.constF32(0.044715), x3, x));
    const inner = b.fClamp(inner_raw, b.constF32(-15.0), b.constF32(15.0));
    const g = b.fmul(b.fmul(b.constF32(0.5), x), b.fadd(b.constF32(1.0), b.tanh(inner)));
    const hi = b.select(tf32, b.fGe(x, b.constF32(10.0)), x, g);
    return b.select(tf32, b.fLe(x, b.constF32(-10.0)), b.constF32(0.0), hi);
}

fn emitGeluExact(b: *Builder, x: u32) u32 {
    const tf32 = b.typeF32();
    const z = b.fmul(x, b.constF32(0.7071067811865475));
    const sign = b.select(tf32, b.fLt(z, b.constF32(0.0)), b.constF32(-1.0), b.constF32(1.0));
    const a_val = b.fAbs(z);
    const t = b.fdiv(b.constF32(1.0), b.fma(b.constF32(0.3275911), a_val, b.constF32(1.0)));
    var poly = b.fma(b.constF32(1.061405429), t, b.constF32(-1.453152027));
    poly = b.fma(poly, t, b.constF32(1.421413741));
    poly = b.fma(poly, t, b.constF32(-0.284496736));
    poly = b.fma(poly, t, b.constF32(0.254829592));
    poly = b.fmul(poly, t);
    const neg_a2 = b.fneg(b.fmul(a_val, a_val));
    const y = b.fsub(b.constF32(1.0), b.fmul(poly, b.exp(neg_a2)));
    const erf_val = b.select(tf32, b.fGe(a_val, b.constF32(6.0)), sign, b.fmul(sign, y));
    return b.fmul(b.fmul(b.constF32(0.5), x), b.fadd(b.constF32(1.0), erf_val));
}

// Slots: 0=x_f32, 1=w_bf16, 2=b_bf16, 3=out_f32, 4=pack(rows, dim), 5=pack_f32_u32(eps, 0). Grid: (rows, 1, 1).
pub fn buildVitLayerNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_buf = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const b_addr = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const dim = b.loadSlotU32Hi(4);
    const eps = b.loadSlotF32Lo(5);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const row_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2);
    const x_row = b.addU64(x_addr, row_off);
    const y_row = b.addU64(out_addr, row_off);

    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, dim));
    b.storeVar(sum_v, b.fadd(b.loadVar(sum_v, tf32), b.loadF32(b.addrF32(x_row, d1))));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const dim_f = b.uToF(tf32, dim);
    const mean = b.fdiv(emitWgSum(&b, b.loadVar(sum_v, tf32), 256, lid, shared_buf), dim_f);

    const var_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(d2, dim));
    const diff = b.fsub(b.loadF32(b.addrF32(x_row, d2)), mean);
    b.storeVar(var_v, b.fma(diff, diff, b.loadVar(var_v, tf32)));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    const total_var = emitWgSum(&b, b.loadVar(var_v, tf32), 256, lid, shared_buf);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_var, dim_f), eps));

    b.storeVar(d_v, lid);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, dim));
    const norm_x = b.fmul(b.fsub(b.loadF32(b.addrF32(x_row, d3)), mean), inv);
    const wv = b.loadBf16AsF32(b.addrU16(w_addr, d3));
    const bv = b.loadBf16AsF32(b.addrU16(b_addr, d3));
    b.storeF32(b.addrF32(y_row, d3), b.fma(norm_x, wv, bv));
    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);

    return try b.finish();
}

// Slots: 0=x_f32, 1=w_bf16, 2=bias_bf16, 3=y_f32, 4=VitLinearParams*. Grid: (ceil(N/4), ceil(rows/4), 1).
pub fn buildVitLinearAct(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const bias_addr = b.loadSlot(2);
    const y_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const rows = loadParamU32(&b, params, 0);
    const n_dim = loadParamU32(&b, params, 4);
    const k_dim = loadParamU32(&b, params, 8);
    const has_bias = loadParamU32(&b, params, 12);
    const act = loadParamU32(&b, params, 16);
    const add_res = loadParamU32(&b, params, 20);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const col = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wy);
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(2));

    const oob = b.ifBegin(b.logicalOr(b.uGe(col, n_dim), b.uGe(m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const nc = b.uMin(tu32, b.constU32(4), b.usub(rows, m0));
    const k64 = b.u32ToU64(k_dim);
    const w_row = b.addU64(w_addr, b.shlU64(b.mulU64(b.u32ToU64(col), k64), 1));

    var x_rows: [4]u32 = undefined;
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |ri| {
        const r_clamped = b.uadd(m0, b.uMin(tu32, b.constU32(@intCast(ri)), b.usub(nc, b.constU32(1))));
        x_rows[ri] = b.addU64(x_addr, b.shlU64(b.mulU64(b.u32ToU64(r_clamped), k64), 2));
        acc_vars[ri] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const k_v = b.declVarInit(tu32, lane);
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, k_dim));
    const wv = b.loadBf16AsF32(b.addrU16(w_row, k));
    inline for (0..4) |ri| {
        const xv = b.loadF32(b.addrF32(x_rows[ri], k));
        b.storeVar(acc_vars[ri], b.fma(wv, xv, b.loadVar(acc_vars[ri], tf32)));
    }
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
    b.loopEnd(lp_k);

    var sums: [4]u32 = undefined;
    inline for (0..4) |ri| {
        sums[ri] = emitWave32Sum(&b, b.loadVar(acc_vars[ri], tf32));
    }

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const bval = b.select(tf32, b.iNotEqual(has_bias, b.constU32(0)), b.loadBf16AsF32(b.addrU16(bias_addr, col)), b.constF32(0.0));
    const is_act1 = b.iEqual(act, b.constU32(1));
    const is_act2 = b.iEqual(act, b.constU32(2));
    const do_res = b.iNotEqual(add_res, b.constU32(0));
    const n64 = b.u32ToU64(n_dim);
    const col64 = b.u32ToU64(col);

    inline for (0..4) |ri| {
        const if_r = b.ifBegin(b.uLt(b.constU32(@intCast(ri)), nc));
        const base_v = b.fadd(sums[ri], bval);
        const val_v = b.declVarInit(tf32, base_v);
        var if_a1 = b.ifBegin(is_act1);
        b.storeVar(val_v, emitGeluTanh(&b, base_v));
        b.elseBegin(&if_a1);
        const if_a2 = b.ifBegin(is_act2);
        b.storeVar(val_v, emitGeluExact(&b, base_v));
        b.ifEnd(if_a2);
        b.ifEnd(if_a1);

        const row_idx = b.uadd(m0, b.constU32(@intCast(ri)));
        const y_off = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(row_idx), n64), col64), 2);
        const y_ptr = b.addU64(y_addr, y_off);
        const out_v = b.declVarInit(tf32, b.loadVar(val_v, tf32));
        const if_res = b.ifBegin(do_res);
        b.storeVar(out_v, b.fadd(b.loadF32(y_ptr), b.loadVar(out_v, tf32)));
        b.ifEnd(if_res);
        b.storeF32(y_ptr, b.loadVar(out_v, tf32));
        b.ifEnd(if_r);
    }
    b.ifEnd(if_l0);

    return try b.finish();
}

// Slots: 0=dst_f32, 1=src_bf16, 2=pack(count, 0). Grid: (ceil(count/256), 1, 1).
pub fn buildVitAddBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const dst = b.loadSlot(0);
    const src = b.loadSlot(1);
    const count = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const dptr = b.addrF32(dst, gid);
    const v = b.fadd(b.loadF32(dptr), b.loadBf16AsF32(b.addrU16(src, gid)));
    b.storeF32(dptr, v);

    return try b.finish();
}

// Slots: 0=qkv_f32, 1=cos_f32, 2=sin_f32, 3=pack(seq_len, num_heads), 4=pack(head_dim, 0). Grid: (num_heads, seq_len, 1).
pub fn buildVitApplyRopeQk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const qkv = b.loadSlot(0);
    const cos_tbl = b.loadSlot(1);
    const sin_tbl = b.loadSlot(2);
    const seq_len = b.loadSlotU32Lo(3);
    const num_heads = b.loadSlotU32Hi(3);
    const head_dim = b.loadSlotU32Lo(4);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const dim = b.umul(num_heads, head_dim);
    const half_d = b.shr32(head_dim, b.constU32(1));
    const stride3 = b.umul(b.constU32(3), dim);
    const row_base = b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(stride3)), 2));
    const q_ptr = b.addrF32(row_base, b.umul(head, head_dim));
    const k_ptr = b.addrF32(q_ptr, dim);
    const cs_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(half_d)), 2);
    const c_ptr = b.addU64(cos_tbl, cs_off);
    const s_ptr = b.addU64(sin_tbl, cs_off);

    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, half_d));

    const c = b.loadF32(b.addrF32(c_ptr, i));
    const s = b.loadF32(b.addrF32(s_ptr, i));
    const ih = b.uadd(i, half_d);

    const q0 = b.loadF32(b.addrF32(q_ptr, i));
    const q1 = b.loadF32(b.addrF32(q_ptr, ih));
    b.storeF32(b.addrF32(q_ptr, i), b.fsub(b.fmul(q0, c), b.fmul(q1, s)));
    b.storeF32(b.addrF32(q_ptr, ih), b.fadd(b.fmul(q1, c), b.fmul(q0, s)));

    const k0 = b.loadF32(b.addrF32(k_ptr, i));
    const k1 = b.loadF32(b.addrF32(k_ptr, ih));
    b.storeF32(b.addrF32(k_ptr, i), b.fsub(b.fmul(k0, c), b.fmul(k1, s)));
    b.storeF32(b.addrF32(k_ptr, ih), b.fadd(b.fmul(k1, c), b.fmul(k0, s)));

    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    return try b.finish();
}

// Slots: 0=qkv_f32, 1=out_f32, 2=VitAttnParams*. Grid: (num_heads, seq_len, 1).
pub fn buildVitBidirAttn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 1024);

    const qkv = b.loadSlot(0);
    const out_addr = b.loadSlot(1);
    const params = b.loadSlot(2);

    const seq_len = loadParamU32(&b, params, 0);
    const num_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const scale = loadParamF32(&b, params, 12);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const dim = b.umul(num_heads, head_dim);
    const stride3 = b.umul(b.constU32(3), dim);
    const head_off = b.umul(head, head_dim);
    const q_ptr = b.addrF32(b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(stride3)), 2)), head_off);

    const wy_base = b.shl32(wy, b.constU32(8));
    const d_v = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(wy_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const t_v = b.declVarInit(tu32, wy);

    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, seq_len));

    const t_row = b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(t), b.u32ToU64(stride3)), 2));
    const k_ptr = b.addrF32(t_row, b.uadd(dim, head_off));
    const v_ptr = b.addrF32(k_ptr, dim);

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qv = b.fmul(b.loadF32(b.addrF32(q_ptr, dd)), scale);
    const kv = b.loadF32(b.addrF32(k_ptr, dd));
    b.storeVar(dot_v, b.fma(qv, kv, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    const score = emitWave32Sum(&b, b.loadVar(dot_v, tf32));
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, score);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, score);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(score, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_v = b.loopBegin();
    const dv = b.loadVar(d_v, tu32);
    b.loopCond(lp_v, b.uLt(dv, head_dim));
    const slot = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, slot);
    const vv = b.loadF32(b.addrF32(v_ptr, dv));
    b.storeWorkgroup(shared_acc, slot, b.fma(prev_a, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_v);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_t);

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

    const dst = b.addrF32(b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(dim)), 2)), head_off);
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        o = b.fma(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(s * 256)), dout)), ws[s], o);
    }
    b.storeF32(b.addrF32(dst, dout), o);
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

// Slots: 0=x_f32, 1=norm_w_plus1_bf16, 2=out_f32, 3=VitPoolNormParams*. Grid: (out_grid * out_grid, 1, 1).
pub fn buildVitGemma3PoolRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const params = b.loadSlot(3);

    const in_grid = loadParamU32(&b, params, 0);
    const out_grid = loadParamU32(&b, params, 4);
    const k_pool = loadParamU32(&b, params, 8);
    const dim = loadParamU32(&b, params, 12);
    const eps = loadParamF32(&b, params, 16);

    const out_idx = b.workgroupIdX();
    const lid = b.localIdX();
    const n_out = b.umul(out_grid, out_grid);
    const oob = b.ifBegin(b.uGe(out_idx, n_out));
    b.ret();
    b.ifEnd(oob);

    const oy = b.udiv32(out_idx, out_grid);
    const ox = b.umod32(out_idx, out_grid);
    const inv_area = b.fdiv(b.constF32(1.0), b.uToF(tf32, b.umul(k_pool, k_pool)));
    const dst_row = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(out_idx), b.u32ToU64(dim)), 2));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const dy_v = b.declVar(tu32);
    const dx_v = b.declVar(tu32);
    const acc_v = b.declVar(tf32);

    const lp_d = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(d, dim));

    b.storeVar(acc_v, b.constF32(0.0));
    b.storeVar(dy_v, b.constU32(0));
    const lp_y = b.loopBegin();
    const dy = b.loadVar(dy_v, tu32);
    b.loopCond(lp_y, b.uLt(dy, k_pool));

    const iy = b.uadd(b.umul(oy, k_pool), dy);
    b.storeVar(dx_v, b.constU32(0));
    const lp_x = b.loopBegin();
    const dx = b.loadVar(dx_v, tu32);
    b.loopCond(lp_x, b.uLt(dx, k_pool));

    const ix = b.uadd(b.umul(ox, k_pool), dx);
    const tok_idx = b.uadd(b.umul(iy, in_grid), ix);
    const xv = b.loadF32(b.addr2D(x_addr, tok_idx, dim, d, 2));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), xv));

    b.loopContinue(lp_x);
    b.storeVar(dx_v, b.uadd(b.loadVar(dx_v, tu32), b.constU32(1)));
    b.loopEnd(lp_x);

    b.loopContinue(lp_y);
    b.storeVar(dy_v, b.uadd(b.loadVar(dy_v, tu32), b.constU32(1)));
    b.loopEnd(lp_y);

    const avg = b.fmul(b.loadVar(acc_v, tf32), inv_area);
    b.storeF32(b.addrF32(dst_row, d), avg);
    b.storeVar(sq_v, b.fma(avg, avg, b.loadVar(sq_v, tf32)));

    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_d);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, dim)), eps));

    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, dim));
    const ptr = b.addrF32(dst_row, dn);
    const wv = b.loadBf16AsF32(b.addrU16(w_addr, dn));
    b.storeF32(ptr, b.fmul(b.fmul(b.loadF32(ptr), inv), wv));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_n);

    return try b.finish();
}

const VitBlockWeights = struct {
    norm1_w: Buffer,
    norm1_b: Buffer,
    qkv_w: Buffer,
    qkv_b: Buffer,
    proj_w: Buffer,
    proj_b: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    fc1_w: Buffer,
    fc1_b: Buffer,
    fc2_w: Buffer,
    fc2_b: Buffer,
};

pub const EncodedImage = struct {
    embs: []f32,
    num_tokens: u32,
    hidden_size: u32,
    grid_h: u32,
    grid_w: u32,

    pub fn deinit(self: EncodedImage, a: std.mem.Allocator) void {
        a.free(self.embs);
    }

    pub fn toBf16(self: EncodedImage, a: std.mem.Allocator) ![]u16 {
        const out = try a.alloc(u16, self.embs.len);
        for (self.embs, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
};

pub const VisionEncoder = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: VisionConfig,
    p_ln: Pipeline,
    p_lin: Pipeline,
    p_add: Pipeline,
    p_rope: Pipeline,
    p_attn: Pipeline,
    p_pool_norm: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    blocks: []VitBlockWeights,
    patch_w: Buffer = .{},
    patch_b: Buffer = .{},
    patch_has_bias: bool = false,
    patch_k: usize = 0,

    qwen_pos_f32: []f32 = &.{},
    merger_norm_w: ?Buffer = null,
    merger_norm_b: ?Buffer = null,
    merger_postshuffle: bool = false,
    merger_fc1_w: ?Buffer = null,
    merger_fc1_b: ?Buffer = null,
    merger_fc2_w: ?Buffer = null,
    merger_fc2_b: ?Buffer = null,

    siglip_pos_w: ?Buffer = null,
    post_ln_w: ?Buffer = null,
    post_ln_b: ?Buffer = null,
    gemma_norm_w_p1: ?Buffer = null,
    gemma_proj_w: ?Buffer = null,

    // Attempt to load a vision tower from model_dir; returns null for text-only models.
    pub fn tryInit(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8) !?VisionEncoder {
        const vc = (try VisionConfig.load(a, model_dir)) orelse return null;

        var ckpt = st.Checkpoint.openDir(a, model_dir) catch return null;
        defer ckpt.close();

        const v_prefix: []const u8 = switch (vc.kind) {
            .qwen35_vl => blk: {
                if (ckpt.getOptional("vision_tower.patch_embed.proj.weight") != null) break :blk "vision_tower";
                if (ckpt.getOptional("model.visual.patch_embed.proj.weight") != null) break :blk "model.visual";
                if (ckpt.getOptional("visual.patch_embed.proj.weight") != null) break :blk "visual";
                return null;
            },
            .gemma3_siglip => blk: {
                if (ckpt.getOptional("vision_tower.vision_model.embeddings.patch_embedding.weight") != null) break :blk "vision_tower.vision_model";
                if (ckpt.getOptional("model.vision_tower.vision_model.embeddings.patch_embedding.weight") != null) break :blk "model.vision_tower.vision_model";
                return null;
            },
            .none => return null,
        };

        const m_prefix: []const u8 = if (ckpt.getOptional("multi_modal_projector.mm_soft_emb_norm.weight") != null)
            "multi_modal_projector"
        else
            "model.multi_modal_projector";

        const ln_spv = try buildVitLayerNorm(a);
        defer a.free(ln_spv);
        const lin_spv = try buildVitLinearAct(a);
        defer a.free(lin_spv);
        const add_spv = try buildVitAddBf16(a);
        defer a.free(add_spv);
        const rope_spv = try buildVitApplyRopeQk(a);
        defer a.free(rope_spv);
        const attn_spv = try buildVitBidirAttn(a);
        defer a.free(attn_spv);
        const pool_spv = try buildVitGemma3PoolRmsNorm(a);
        defer a.free(pool_spv);

        const p_ln = try ctx.createPipeline(ln_spv, "vit_layer_norm", false);
        errdefer ctx.destroyPipeline(p_ln);
        const p_lin = try ctx.createPipeline(lin_spv, "vit_linear_act", true);
        errdefer ctx.destroyPipeline(p_lin);
        const p_add = try ctx.createPipeline(add_spv, "vit_add_bf16", false);
        errdefer ctx.destroyPipeline(p_add);
        const p_rope = try ctx.createPipeline(rope_spv, "vit_apply_rope_qk", false);
        errdefer ctx.destroyPipeline(p_rope);
        const p_attn = try ctx.createPipeline(attn_spv, "vit_bidir_attn", true);
        errdefer ctx.destroyPipeline(p_attn);
        const p_pool = try ctx.createPipeline(pool_spv, "vit_gemma3_pool_rmsnorm", false);
        errdefer ctx.destroyPipeline(p_pool);

        var enc = VisionEncoder{
            .a = a,
            .ctx = ctx,
            .c = vc,
            .p_ln = p_ln,
            .p_lin = p_lin,
            .p_add = p_add,
            .p_rope = p_rope,
            .p_attn = p_attn,
            .p_pool_norm = p_pool,
            .blocks = try a.alloc(VitBlockWeights, vc.depth),
            .patch_k = 3 * vc.patch_size * vc.patch_size,
        };
        errdefer enc.deinit();

        if (vc.kind == .qwen35_vl) {
            try enc.loadQwenWeights(&ckpt, v_prefix);
        } else {
            try enc.loadGemma3Weights(&ckpt, v_prefix, m_prefix);
        }

        return enc;
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.ctx.waitIdle() catch {};
        if (self.qwen_pos_f32.len > 0) self.a.free(self.qwen_pos_f32);
        self.a.free(self.blocks);
        for (self.bufs.items) |b| self.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        self.ctx.destroyPipeline(self.p_ln);
        self.ctx.destroyPipeline(self.p_lin);
        self.ctx.destroyPipeline(self.p_add);
        self.ctx.destroyPipeline(self.p_rope);
        self.ctx.destroyPipeline(self.p_attn);
        self.ctx.destroyPipeline(self.p_pool_norm);
    }

    fn allocUploadBf16(self: *VisionEncoder, data: []const u16) !Buffer {
        const byte_len = @max(data.len * 2, 16);
        const b = try self.ctx.allocDeviceBuffer(byte_len);
        errdefer self.ctx.freeBuffer(b);
        if (data.len > 0) try self.ctx.upload(b, 0, std.mem.sliceAsBytes(data));
        try self.bufs.append(self.a, b);
        return b;
    }

    fn allocZerosBf16(self: *VisionEncoder, count: usize) !Buffer {
        const n = @max(count, 8);
        const zeros = try self.a.alloc(u16, n);
        defer self.a.free(zeros);
        @memset(zeros, 0);
        return self.allocUploadBf16(zeros);
    }

    fn loadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) ![]u16 {
        const t = try ckpt.get(name);
        return dequantOrConvertToBf16(self.a, ckpt, name, t);
    }

    fn uploadTensorBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8) !Buffer {
        const vals = try self.loadTensorBf16(ckpt, name);
        defer self.a.free(vals);
        return self.allocUploadBf16(vals);
    }

    fn uploadOptionalBiasBf16(self: *VisionEncoder, ckpt: *const st.Checkpoint, name: []const u8, len: usize) !Buffer {
        if (ckpt.getOptional(name)) |t| {
            const vals = try dequantOrConvertToBf16(self.a, ckpt, name, t);
            defer self.a.free(vals);
            return self.allocUploadBf16(vals);
        }
        return self.allocZerosBf16(len);
    }

    fn loadQwenWeights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        const pw_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);

        const collapsed = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(collapsed);

        if (pw_t.rank == 5) {
            const is_hf = (pw_t.shape[1] == 3 and pw_t.shape[2] == c.temporal_patch_size);
            const t_dim = c.temporal_patch_size;
            const ps = c.patch_size;
            for (0..c.hidden_size) |o| {
                for (0..3) |ch| {
                    for (0..ps) |ph| {
                        for (0..ps) |pw| {
                            var sum: f32 = 0.0;
                            for (0..t_dim) |ti| {
                                const src_idx = if (is_hf)
                                    ((((o * 3 + ch) * t_dim + ti) * ps + ph) * ps + pw)
                                else
                                    ((((o * t_dim + ti) * ps + ph) * ps + pw) * 3 + ch);
                                sum += bf16ToF32(pw_raw[src_idx]);
                            }
                            collapsed[o * k_dim + ch * p2 + ph * ps + pw] = f32ToBf16(sum);
                        }
                    }
                }
            }
        } else if (pw_t.rank == 2) {
            @memcpy(collapsed, pw_raw[0 .. c.hidden_size * k_dim]);
        } else {
            return error.InvalidCheckpoint;
        }
        self.patch_w = try self.allocUploadBf16(collapsed);

        const pb_name = try std.fmt.bufPrint(&nb, "{s}.patch_embed.proj.bias", .{vp});
        self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
        self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

        const pos_name = try std.fmt.bufPrint(&nb, "{s}.pos_embed.weight", .{vp});
        const pos_bf16 = try self.loadTensorBf16(ckpt, pos_name);
        defer self.a.free(pos_bf16);
        self.qwen_pos_f32 = try self.a.alloc(f32, pos_bf16.len);
        for (pos_bf16, 0..) |v, idx| self.qwen_pos_f32[idx] = bf16ToF32(v);

        for (0..c.depth) |li| {
            self.blocks[li] = .{
                .norm1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm1.weight", .{ vp, li })),
                .norm1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm1.bias", .{ vp, li }), c.hidden_size),
                .qkv_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.qkv.weight", .{ vp, li })),
                .qkv_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.qkv.bias", .{ vp, li }), 3 * c.hidden_size),
                .proj_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.proj.weight", .{ vp, li })),
                .proj_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.attn.proj.bias", .{ vp, li }), c.hidden_size),
                .norm2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm2.weight", .{ vp, li })),
                .norm2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.norm2.bias", .{ vp, li }), c.hidden_size),
                .fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc1.weight", .{ vp, li })),
                .fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc1.bias", .{ vp, li }), c.intermediate_size),
                .fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc2.weight", .{ vp, li })),
                .fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.blocks.{d}.mlp.linear_fc2.bias", .{ vp, li }), c.hidden_size),
            };
        }

        const merged_dim = c.hidden_size * c.spatial_merge_size * c.spatial_merge_size;
        const mn_w_name = try std.fmt.bufPrint(&nb, "{s}.merger.norm.weight", .{vp});
        const mn_w_vals = try self.loadTensorBf16(ckpt, mn_w_name);
        defer self.a.free(mn_w_vals);
        self.merger_postshuffle = (mn_w_vals.len == merged_dim);
        self.merger_norm_w = try self.allocUploadBf16(mn_w_vals);
        self.merger_norm_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.norm.bias", .{vp}), mn_w_vals.len);
        self.merger_fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc1.weight", .{vp}));
        self.merger_fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc1.bias", .{vp}), merged_dim);
        self.merger_fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc2.weight", .{vp}));
        self.merger_fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.merger.linear_fc2.bias", .{vp}), c.out_hidden_size);
    }

    fn loadGemma3Weights(self: *VisionEncoder, ckpt: *const st.Checkpoint, vp: []const u8, mp: []const u8) !void {
        const c = self.c;
        const p2 = c.patch_size * c.patch_size;
        const k_dim = 3 * p2;
        var nb: [256]u8 = undefined;

        const pw_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.weight", .{vp});
        const pw_t = try ckpt.get(pw_name);
        const pw_raw = try dequantOrConvertToBf16(self.a, ckpt, pw_name, pw_t);
        defer self.a.free(pw_raw);

        const patch_out = try self.a.alloc(u16, c.hidden_size * k_dim);
        defer self.a.free(patch_out);
        if (pw_t.rank == 4) {
            const is_hf = (pw_t.shape[1] == 3 and pw_t.shape[2] == c.patch_size);
            const ps = c.patch_size;
            for (0..c.hidden_size) |o| {
                for (0..3) |ch| {
                    for (0..ps) |ph| {
                        for (0..ps) |pw| {
                            const src_idx = if (is_hf)
                                (((o * 3 + ch) * ps + ph) * ps + pw)
                            else
                                (((o * ps + ph) * ps + pw) * 3 + ch);
                            patch_out[o * k_dim + ch * p2 + ph * ps + pw] = pw_raw[src_idx];
                        }
                    }
                }
            }
        } else {
            @memcpy(patch_out, pw_raw[0 .. c.hidden_size * k_dim]);
        }
        self.patch_w = try self.allocUploadBf16(patch_out);
        const pb_name = try std.fmt.bufPrint(&nb, "{s}.embeddings.patch_embedding.bias", .{vp});
        self.patch_has_bias = (ckpt.getOptional(pb_name) != null);
        self.patch_b = try self.uploadOptionalBiasBf16(ckpt, pb_name, c.hidden_size);

        self.siglip_pos_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.embeddings.position_embedding.weight", .{vp}));

        const qkv_w_tmp = try self.a.alloc(u16, 3 * c.hidden_size * c.hidden_size);
        defer self.a.free(qkv_w_tmp);
        const qkv_b_tmp = try self.a.alloc(u16, 3 * c.hidden_size);
        defer self.a.free(qkv_b_tmp);
        const mat_elems = c.hidden_size * c.hidden_size;

        for (0..c.depth) |li| {
            const qw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.q_proj.weight", .{ vp, li }));
            defer self.a.free(qw);
            const kw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.k_proj.weight", .{ vp, li }));
            defer self.a.free(kw);
            const vw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.v_proj.weight", .{ vp, li }));
            defer self.a.free(vw);
            @memcpy(qkv_w_tmp[0..mat_elems], qw);
            @memcpy(qkv_w_tmp[mat_elems .. 2 * mat_elems], kw);
            @memcpy(qkv_w_tmp[2 * mat_elems .. 3 * mat_elems], vw);

            @memset(qkv_b_tmp, 0);
            inline for (.{ "q_proj", "k_proj", "v_proj" }, 0..) |proj_n, pi| {
                const bn = try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.{s}.bias", .{ vp, li, proj_n });
                if (ckpt.getOptional(bn)) |bt| {
                    const bv = try dequantOrConvertToBf16(self.a, ckpt, bn, bt);
                    defer self.a.free(bv);
                    @memcpy(qkv_b_tmp[pi * c.hidden_size ..][0..c.hidden_size], bv);
                }
            }

            self.blocks[li] = .{
                .norm1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm1.weight", .{ vp, li })),
                .norm1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm1.bias", .{ vp, li }), c.hidden_size),
                .qkv_w = try self.allocUploadBf16(qkv_w_tmp),
                .qkv_b = try self.allocUploadBf16(qkv_b_tmp),
                .proj_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.out_proj.weight", .{ vp, li })),
                .proj_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.self_attn.out_proj.bias", .{ vp, li }), c.hidden_size),
                .norm2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm2.weight", .{ vp, li })),
                .norm2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.layer_norm2.bias", .{ vp, li }), c.hidden_size),
                .fc1_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc1.weight", .{ vp, li })),
                .fc1_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc1.bias", .{ vp, li }), c.intermediate_size),
                .fc2_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc2.weight", .{ vp, li })),
                .fc2_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.encoder.layers.{d}.mlp.fc2.bias", .{ vp, li }), c.hidden_size),
            };
        }

        self.post_ln_w = try self.uploadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.weight", .{vp}));
        self.post_ln_b = try self.uploadOptionalBiasBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.post_layernorm.bias", .{vp}), c.hidden_size);

        const gn_raw = try self.loadTensorBf16(ckpt, try std.fmt.bufPrint(&nb, "{s}.mm_soft_emb_norm.weight", .{mp}));
        defer self.a.free(gn_raw);
        for (gn_raw) |*v| v.* = f32ToBf16(1.0 + bf16ToF32(v.*));
        self.gemma_norm_w_p1 = try self.allocUploadBf16(gn_raw);

        const mp_hf_name = try std.fmt.bufPrint(&nb, "{s}.mm_input_projection_weight", .{mp});
        var mp_alt_buf: [256]u8 = undefined;
        const mp_mlx_name = try std.fmt.bufPrint(&mp_alt_buf, "{s}.mm_input_projection.weight", .{mp});
        const mp_name = if (ckpt.getOptional(mp_hf_name) != null) mp_hf_name else mp_mlx_name;
        const mp_t = try ckpt.get(mp_name);
        const mp_vals = try dequantOrConvertToBf16(self.a, ckpt, mp_name, mp_t);
        defer self.a.free(mp_vals);

        if (mp_t.rank == 2 and mp_t.shape[0] == c.hidden_size and mp_t.shape[1] == c.out_hidden_size) {
            const transp = try self.a.alloc(u16, c.out_hidden_size * c.hidden_size);
            defer self.a.free(transp);
            for (0..c.hidden_size) |k| {
                for (0..c.out_hidden_size) |n| {
                    transp[n * c.hidden_size + k] = mp_vals[k * c.out_hidden_size + n];
                }
            }
            self.gemma_proj_w = try self.allocUploadBf16(transp);
        } else {
            self.gemma_proj_w = try self.allocUploadBf16(mp_vals);
        }
    }

    // Decode, resize, patch-pack, and encode an image from a local file path, file://, or data URI.
    pub fn encodeImage(self: *VisionEncoder, a: std.mem.Allocator, source: []const u8) !EncodedImage {
        const raw_bytes = try img.loadImageSource(a, source);
        defer a.free(raw_bytes);

        const c = self.c;
        if (c.kind == .qwen35_vl) {
            const orig = try img.probeImageSize(raw_bytes);
            const factor: u32 = @intCast(c.patch_size * c.spatial_merge_size);
            const hw = img.smartResizeQwen(orig[1], orig[0], factor, c.min_pixels, c.max_pixels);
            const rgb = try img.decodeAndResize(a, raw_bytes, hw[1], hw[0]);
            defer rgb.deinit(a);
            const patches = try img.packQwenPatchesF32(a, rgb, @intCast(c.patch_size), @intCast(c.spatial_merge_size));
            defer a.free(patches);
            return self.encodePatches(a, patches, @intCast(hw[0] / c.patch_size), @intCast(hw[1] / c.patch_size));
        } else {
            const sz: u32 = @intCast(c.image_size);
            const rgb = try img.decodeAndResize(a, raw_bytes, sz, sz);
            defer rgb.deinit(a);
            const patches = try img.packSiglipPatchesF32(a, rgb, @intCast(c.patch_size));
            defer a.free(patches);
            const g: u32 = @intCast(c.image_size / c.patch_size);
            return self.encodePatches(a, patches, g, g);
        }
    }

    pub fn encodePatchesBf16(self: *VisionEncoder, a: std.mem.Allocator, patches_bf16: []const u16, grid_h: u32, grid_w: u32) !EncodedImage {
        const patches_f32 = try a.alloc(f32, patches_bf16.len);
        defer a.free(patches_f32);
        for (patches_bf16, 0..) |v, i| patches_f32[i] = bf16ToF32(v);
        return self.encodePatches(a, patches_f32, grid_h, grid_w);
    }

    // Run the Vulkan ViT pipeline on pre-packed F32 patches [grid_h * grid_w, 3 * P * P].
    pub fn encodePatches(self: *VisionEncoder, a: std.mem.Allocator, patches_f32: []const f32, grid_h: u32, grid_w: u32) !EncodedImage {
        const c = self.c;
        const n_patches: usize = @as(usize, grid_h) * grid_w;
        const vh = c.hidden_size;
        const vi = c.intermediate_size;
        const hd = c.headDim();
        const out_h = c.out_hidden_size;

        const out_tokens: usize = if (c.kind == .qwen35_vl)
            n_patches / (c.spatial_merge_size * c.spatial_merge_size)
        else
            c.mm_tokens_per_image;

        const patch_buf = try self.ctx.allocDeviceBuffer(patches_f32.len * 4);
        defer self.ctx.freeBuffer(patch_buf);
        try self.ctx.upload(patch_buf, 0, std.mem.sliceAsBytes(patches_f32));

        const x_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(x_buf);
        const norm_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(norm_buf);
        const qkv_buf = try self.ctx.allocDeviceBuffer(n_patches * 3 * vh * 4);
        defer self.ctx.freeBuffer(qkv_buf);
        const attn_buf = try self.ctx.allocDeviceBuffer(n_patches * vh * 4);
        defer self.ctx.freeBuffer(attn_buf);
        const mlp_buf = try self.ctx.allocDeviceBuffer(n_patches * vi * 4);
        defer self.ctx.freeBuffer(mlp_buf);
        const out_buf = try self.ctx.allocDeviceBuffer(out_tokens * out_h * 4);
        defer self.ctx.freeBuffer(out_buf);

        var pos_buf: ?Buffer = null;
        var cos_buf: ?Buffer = null;
        var sin_buf: ?Buffer = null;
        var merge_buf: ?Buffer = null;
        defer {
            if (pos_buf) |b| self.ctx.freeBuffer(b);
            if (cos_buf) |b| self.ctx.freeBuffer(b);
            if (sin_buf) |b| self.ctx.freeBuffer(b);
            if (merge_buf) |b| self.ctx.freeBuffer(b);
        }

        if (c.kind == .qwen35_vl) {
            const pos_host = try a.alloc(u16, n_patches * vh);
            defer a.free(pos_host);
            computeQwenPosEmbed(c, self.qwen_pos_f32, pos_host, grid_h, grid_w);
            const pb = try self.ctx.allocDeviceBuffer(pos_host.len * 2);
            pos_buf = pb;
            try self.ctx.upload(pb, 0, std.mem.sliceAsBytes(pos_host));

            const half_d = hd / 2;
            const cos_host = try a.alloc(f32, n_patches * half_d);
            defer a.free(cos_host);
            const sin_host = try a.alloc(f32, n_patches * half_d);
            defer a.free(sin_host);
            computeQwenRopeTables(c, cos_host, sin_host, grid_h, grid_w);

            const cb_dev = try self.ctx.allocDeviceBuffer(cos_host.len * 4);
            cos_buf = cb_dev;
            try self.ctx.upload(cb_dev, 0, std.mem.sliceAsBytes(cos_host));
            const sb_dev = try self.ctx.allocDeviceBuffer(sin_host.len * 4);
            sin_buf = sb_dev;
            try self.ctx.upload(sb_dev, 0, std.mem.sliceAsBytes(sin_host));

            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            merge_buf = try self.ctx.allocDeviceBuffer(out_tokens * merged_dim * 4);
        }

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        self.dispatchLinear(&enc, patch_buf, self.patch_w, self.patch_b, x_buf, n_patches, vh, self.patch_k, self.patch_has_bias, 0, false);
        enc.barrier();

        const pos_src = if (c.kind == .qwen35_vl) pos_buf.? else self.siglip_pos_w.?;
        const total_x: u32 = @intCast(n_patches * vh);
        enc.setPipeline(self.p_add);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(pos_src, 0, 1);
        enc.setU32Pair(total_x, 0, 2);
        enc.dispatchGroups(ceilDiv(total_x, 256), 1, 1);
        enc.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (self.blocks) |blk| {
            self.dispatchLayerNorm(&enc, x_buf, blk.norm1_w, blk.norm1_b, norm_buf, n_patches, vh);
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, blk.qkv_w, blk.qkv_b, qkv_buf, n_patches, 3 * vh, vh, true, 0, false);
            enc.barrier();

            if (c.kind == .qwen35_vl) {
                enc.setPipeline(self.p_rope);
                enc.setBuffer(qkv_buf, 0, 0);
                enc.setBuffer(cos_buf.?, 0, 1);
                enc.setBuffer(sin_buf.?, 0, 2);
                enc.setU32Pair(@intCast(n_patches), @intCast(c.num_heads), 3);
                enc.setU32Pair(@intCast(hd), 0, 4);
                enc.dispatchGroups(@intCast(c.num_heads), @intCast(n_patches), 1);
                enc.barrier();
            }

            enc.setPipeline(self.p_attn);
            enc.setBuffer(qkv_buf, 0, 0);
            enc.setBuffer(attn_buf, 0, 1);
            enc.setValue(VitAttnParams{
                .seq_len = @intCast(n_patches),
                .num_heads = @intCast(c.num_heads),
                .head_dim = @intCast(hd),
                .scale = attn_scale,
            }, 2);
            enc.dispatchGroups(@intCast(c.num_heads), @intCast(n_patches), 1);
            enc.barrier();

            self.dispatchLinear(&enc, attn_buf, blk.proj_w, blk.proj_b, x_buf, n_patches, vh, vh, true, 0, true);
            enc.barrier();

            self.dispatchLayerNorm(&enc, x_buf, blk.norm2_w, blk.norm2_b, norm_buf, n_patches, vh);
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, blk.fc1_w, blk.fc1_b, mlp_buf, n_patches, vi, vh, true, 1, false);
            enc.barrier();

            self.dispatchLinear(&enc, mlp_buf, blk.fc2_w, blk.fc2_b, x_buf, n_patches, vh, vi, true, 0, true);
            enc.barrier();
        }

        if (c.kind == .qwen35_vl) {
            const merged_dim = vh * c.spatial_merge_size * c.spatial_merge_size;
            if (self.merger_postshuffle) {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, out_tokens, merged_dim);
            } else {
                self.dispatchLayerNorm(&enc, x_buf, self.merger_norm_w.?, self.merger_norm_b.?, norm_buf, n_patches, vh);
            }
            enc.barrier();

            self.dispatchLinear(&enc, norm_buf, self.merger_fc1_w.?, self.merger_fc1_b.?, merge_buf.?, out_tokens, merged_dim, merged_dim, true, 2, false);
            enc.barrier();

            self.dispatchLinear(&enc, merge_buf.?, self.merger_fc2_w.?, self.merger_fc2_b.?, out_buf, out_tokens, out_h, merged_dim, true, 0, false);
            enc.barrier();
        } else {
            self.dispatchLayerNorm(&enc, x_buf, self.post_ln_w.?, self.post_ln_b.?, norm_buf, n_patches, vh);
            enc.barrier();

            const out_grid: u32 = @intFromFloat(@sqrt(@as(f64, @floatFromInt(out_tokens))));
            const k_pool: u32 = grid_h / out_grid;
            enc.setPipeline(self.p_pool_norm);
            enc.setBuffer(norm_buf, 0, 0);
            enc.setBuffer(self.gemma_norm_w_p1.?, 0, 1);
            enc.setBuffer(attn_buf, 0, 2);
            enc.setValue(VitPoolNormParams{
                .in_grid = grid_h,
                .out_grid = out_grid,
                .k_pool = k_pool,
                .dim = @intCast(vh),
                .eps = c.layer_norm_eps,
            }, 3);
            enc.dispatchGroups(@intCast(out_tokens), 1, 1);
            enc.barrier();

            self.dispatchLinear(&enc, attn_buf, self.gemma_proj_w.?, self.patch_b, out_buf, out_tokens, out_h, vh, false, 0, false);
            enc.barrier();
        }

        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        const embs = try a.alloc(f32, out_tokens * out_h);
        errdefer a.free(embs);
        try self.ctx.download(out_buf, 0, std.mem.sliceAsBytes(embs));
        return .{
            .embs = embs,
            .num_tokens = @intCast(out_tokens),
            .hidden_size = @intCast(out_h),
            .grid_h = grid_h,
            .grid_w = grid_w,
        };
    }

    fn dispatchLayerNorm(self: *const VisionEncoder, enc: *gpu.Encoder, x: Buffer, w: Buffer, b: Buffer, out: Buffer, rows: usize, dim: usize) void {
        enc.setPipeline(self.p_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setU32Pair(@intCast(rows), @intCast(dim), 4);
        enc.setF32U32(self.c.layer_norm_eps, 0, 5);
        enc.dispatchGroups(@intCast(rows), 1, 1);
    }

    fn dispatchLinear(
        self: *const VisionEncoder,
        enc: *gpu.Encoder,
        x: Buffer,
        w: Buffer,
        b: Buffer,
        y: Buffer,
        rows: usize,
        n: usize,
        k: usize,
        has_bias: bool,
        act: u32,
        add_res: bool,
    ) void {
        enc.setPipeline(self.p_lin);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(VitLinearParams{
            .rows = @intCast(rows),
            .n = @intCast(n),
            .k = @intCast(k),
            .has_bias = if (has_bias) 1 else 0,
            .act = act,
            .add_res = if (add_res) 1 else 0,
        }, 4);
        enc.dispatchGroups(ceilDiv(@intCast(n), 4), ceilDiv(@intCast(rows), 4), 1);
    }
};

// Bilinear 2D position embedding interpolation in Qwen3.5-VL 2x2 merge-block order.
pub fn computeQwenPosEmbed(c: VisionConfig, qwen_pos_f32: []const f32, dst: []u16, grid_h: u32, grid_w: u32) void {
    const vh = c.hidden_size;
    const side: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(c.num_position_embeddings)))));
    const side_f: f64 = @floatFromInt(side - 1);
    const ms = c.spatial_merge_size;
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;

    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py = bh * ms + ih;
                    const px = bw * ms + iw;
                    const hy: f64 = if (grid_h > 1) (@as(f64, @floatFromInt(py)) * side_f) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
                    const wx: f64 = if (grid_w > 1) (@as(f64, @floatFromInt(px)) * side_f) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
                    const h0: usize = @intFromFloat(@floor(hy));
                    const w0: usize = @intFromFloat(@floor(wx));
                    const h1: usize = @min(h0 + 1, side - 1);
                    const w1: usize = @min(w0 + 1, side - 1);
                    const dh: f32 = @floatCast(hy - @as(f64, @floatFromInt(h0)));
                    const dw: f32 = @floatCast(wx - @as(f64, @floatFromInt(w0)));

                    const w00 = (1.0 - dh) * (1.0 - dw);
                    const w01 = (1.0 - dh) * dw;
                    const w10 = dh * (1.0 - dw);
                    const w11 = dh * dw;

                    const p00 = qwen_pos_f32[(h0 * side + w0) * vh ..][0..vh];
                    const p01 = qwen_pos_f32[(h0 * side + w1) * vh ..][0..vh];
                    const p10 = qwen_pos_f32[(h1 * side + w0) * vh ..][0..vh];
                    const p11 = qwen_pos_f32[(h1 * side + w1) * vh ..][0..vh];
                    const out_row = dst[p_idx * vh ..][0..vh];

                    for (0..vh) |d| {
                        out_row[d] = f32ToBf16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

// Qwen3.5-VL 2D Vision RoPE cos/sin tables [N, head_dim / 2] in 2x2 merge-block order.
pub fn computeQwenRopeTables(c: VisionConfig, cos_dst: []f32, sin_dst: []f32, grid_h: u32, grid_w: u32) void {
    const hd = c.headDim();
    const half_d = hd / 2;
    const q_d = hd / 4;
    var inv_freq: [64]f64 = @splat(0.0);
    for (0..q_d) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half_d)));
    }

    const ms = c.spatial_merge_size;
    const mh = @as(usize, grid_h) / ms;
    const mw = @as(usize, grid_w) / ms;
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..ms) |ih| {
                for (0..ms) |iw| {
                    const py: f64 = @floatFromInt(bh * ms + ih);
                    const px: f64 = @floatFromInt(bw * ms + iw);
                    const c_row = cos_dst[p_idx * half_d ..][0..half_d];
                    const s_row = sin_dst[p_idx * half_d ..][0..half_d];
                    for (0..q_d) |i| {
                        const ay = py * inv_freq[i];
                        const ax = px * inv_freq[i];
                        c_row[i] = @floatCast(@cos(ay));
                        s_row[i] = @floatCast(@sin(ay));
                        c_row[q_d + i] = @floatCast(@cos(ax));
                        s_row[q_d + i] = @floatCast(@sin(ax));
                    }
                    p_idx += 1;
                }
            }
        }
    }
}

fn dequantOrConvertToBf16(a: std.mem.Allocator, ckpt: *const st.Checkpoint, name: []const u8, t: st.Tensor) ![]u16 {
    if (t.dtype == .bf16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        @memcpy(out, src);
        return out;
    }
    if (t.dtype == .f16) {
        const src = t.asSlice(u16);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(f16BitsToF32(v));
        return out;
    }
    if (t.dtype == .f32) {
        const src = t.asSlice(f32);
        const out = try a.alloc(u16, src.len);
        for (src, 0..) |v, i| out[i] = f32ToBf16(v);
        return out;
    }
    if (t.dtype == .u32 and std.mem.endsWith(u8, name, ".weight")) {
        const stem = name[0 .. name.len - ".weight".len];
        var sb_buf: [256]u8 = undefined;
        const sc_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.scales", .{stem}));
        const bi_t = try ckpt.get(try std.fmt.bufPrint(&sb_buf, "{s}.biases", .{stem}));

        const rows = t.shape[0];
        const packed_cols = t.shape[1];
        const g_cols = sc_t.shape[1];
        var bits: usize = 4;
        var gs: usize = 64;
        const cand_bits = [_]usize{ 4, 8, 6, 3, 2, 5 };
        const cand_gs = [_]usize{ 64, 32, 128 };
        outer: for (cand_gs) |cg| {
            const k_cand = g_cols * cg;
            for (cand_bits) |cb| {
                if ((k_cand * cb + 31) / 32 == packed_cols) {
                    bits = cb;
                    gs = cg;
                    break :outer;
                }
            }
        }
        const k_dim = g_cols * gs;
        const out = try a.alloc(u16, rows * k_dim);
        const words = t.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        for (0..rows) |r| {
            for (0..g_cols) |g| {
                const sc_idx = r * g_cols + g;
                const sc: f32 = switch (sc_t.dtype) {
                    .bf16 => bf16ToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(sc_t.asSlice(u16)[sc_idx]),
                    .f32 => sc_t.asSlice(f32)[sc_idx],
                    else => 1.0,
                };
                const bi: f32 = switch (bi_t.dtype) {
                    .bf16 => bf16ToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f16 => f16BitsToF32(bi_t.asSlice(u16)[sc_idx]),
                    .f32 => bi_t.asSlice(f32)[sc_idx],
                    else => 0.0,
                };
                for (0..gs) |j| {
                    const col = g * gs + j;
                    const bit_off = col * bits;
                    const wi = bit_off >> 5;
                    const sh: u5 = @intCast(bit_off & 31);
                    var raw_q: u32 = words[r * packed_cols + wi] >> sh;
                    if (@as(usize, sh) + bits > 32 and wi + 1 < packed_cols) {
                        const lo_bits: u5 = @intCast(32 - @as(usize, sh));
                        raw_q |= words[r * packed_cols + wi + 1] << lo_bits;
                    }
                    const q = raw_q & mask;
                    out[r * k_dim + col] = f32ToBf16(@as(f32, @floatFromInt(q)) * sc + bi);
                }
            }
        }
        return out;
    }
    return error.InvalidCheckpoint;
}

// Build multimodal prompt token IDs with vision start/pad/end markers for Qwen3.5-VL and Gemma 3-VL.
pub fn buildMultimodalPrompt(
    a: std.mem.Allocator,
    tok: *const tok_mod.Tokenizer,
    vc: VisionConfig,
    user_text: []const u8,
    img_token_counts: []const u32,
    use_chat: bool,
    enable_thinking: bool,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);

    if (use_chat) {
        const prefix = switch (vc.kind) {
            .gemma3_siglip => "<bos><start_of_turn>user\n",
            else => "<|im_start|>user\n",
        };
        const p_ids = try tok.encode(a, prefix);
        defer a.free(p_ids);
        try ids.appendSlice(a, p_ids);
    }

    for (img_token_counts) |cnt| {
        try ids.append(a, vc.vision_start_token_id);
        for (0..cnt) |_| try ids.append(a, vc.image_token_id);
        try ids.append(a, vc.vision_end_token_id);
    }

    if (user_text.len > 0) {
        const t_ids = try tok.encode(a, user_text);
        defer a.free(t_ids);
        try ids.appendSlice(a, t_ids);
    }

    if (use_chat) {
        const suffix = switch (vc.kind) {
            .gemma3_siglip => "<end_of_turn>\n<start_of_turn>model\n",
            else => if (!tok.has_think_token)
                "<|im_end|>\n<|im_start|>assistant\n"
            else if (enable_thinking)
                "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            else
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        };
        const s_ids = try tok.encode(a, suffix);
        defer a.free(s_ids);
        try ids.appendSlice(a, s_ids);
    }

    return ids.toOwnedSlice(a);
}

test "vision spirv kernels validate and qwen 2d pos/rope tables" {
    const a = std.testing.allocator;

    const k1 = try buildVitLayerNorm(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildVitLinearAct(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildVitAddBf16(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildVitApplyRopeQk(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const k5 = try buildVitBidirAttn(a);
    defer a.free(k5);
    try spv.validateModule(k5);

    const k6 = try buildVitGemma3PoolRmsNorm(a);
    defer a.free(k6);
    try spv.validateModule(k6);

    const vc = VisionConfig{
        .kind = .qwen35_vl,
        .hidden_size = 64,
        .num_heads = 4,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
    };
    const pos_f32 = try a.alloc(f32, 16 * 64);
    defer a.free(pos_f32);
    for (pos_f32, 0..) |*v, i| v.* = @floatFromInt(i % 17);
    const pos_out = try a.alloc(u16, 4 * 64);
    defer a.free(pos_out);
    computeQwenPosEmbed(vc, pos_f32, pos_out, 2, 2);

    const cos_t = try a.alloc(f32, 4 * 8);
    defer a.free(cos_t);
    const sin_t = try a.alloc(f32, 4 * 8);
    defer a.free(sin_t);
    computeQwenRopeTables(vc, cos_t, sin_t, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos_t[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sin_t[0], 1e-6);
}

test "vision config out-of-range numeric fields fall back instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // Token ids within u32 parse normally.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":12345}" });
    const ok = (try VisionConfig.load(a, dir)).?;
    try std.testing.expectEqual(@as(u32, 12345), ok.image_token_id);

    const bad = [_][]const u8{
        // Token ids wider than u32 keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":5000000000}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_start_token_id\":5000000000}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_end_token_id\":5000000000}",
        // Gemma3 spellings.
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"image_token_index\":5000000000}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"boi_token_index\":1e300}",
        // Numeric fields carrying out-of-range floats keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":1e300}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"hidden_size\":1e300}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        const cfg = (try VisionConfig.load(a, dir)).?;
        try std.testing.expect(cfg.kind != .none);
    }
}
