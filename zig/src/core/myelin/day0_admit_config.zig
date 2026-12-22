//! Day-0 admission core config types, JSON helpers, activation, RoPE, and MLX quant parsers.
const std = @import("std");
const frontier = @import("day0_frontier.zig");
const Allocator = std.mem.Allocator;

pub const DsaConfig = frontier.DsaConfig;
pub const MlaConfig = frontier.MlaConfig;
pub const SsmConfig = frontier.SsmConfig;

/// day0_kernels' attention keeps a head in q_sh[256] and sg_out[4 * 256] at its 128-thread launch.
pub const max_head_dim = 256;
pub const attention_threads = 128;

/// day0_moe_route keeps every router logit in 32-lane registers (up to 256 experts) and picks up to 16.
pub const max_experts = 256;
pub const max_top_k = 16;

pub const Act = enum(u8) {
    silu = 0,
    gelu_tanh = 1,
    gelu_exact = 2,
    relu = 3,
    relu2 = 4,
};

pub const RopeKind = enum(u8) {
    default = 0,
    linear = 1,
    llama3 = 2,
    yarn = 3,
    longrope = 4,
};

pub const Rope = struct {
    kind: RopeKind = .default,
    factor: f32 = 1.0,
    low_freq: f32 = 1.0,
    high_freq: f32 = 4.0,
    orig_max_pos: f32 = 8192.0,
    beta_fast: f32 = 32.0,
    beta_slow: f32 = 1.0,
    mscale: f32 = 1.0,
    mscale_all_dim: f32 = 0.0,
    attention_factor: f32 = 0.0,
    partial_rotary_factor: f32 = 1.0,
    local_rope_theta: f32 = 0.0,
    short_factor: ?[]const f32 = null,
    long_factor: ?[]const f32 = null,
};

pub const LayerKind = enum(u8) {
    full_attention = 0,
    sliding_attention = 1,
    linear_attention = 2,
    mla_attention = 3,
    mamba_ssm = 4,
};

pub const LinearAttn = struct {
    conv_kernel: u32 = 4,
    key_heads: u32,
    val_heads: u32,
    key_dim: u32,
    val_dim: u32,
};

/// MLX affine or block-FP8 quantization descriptor with optional per-module overrides.
pub const Quant = struct {
    bits: u8,
    group: u16,
    has_overrides: bool = false,
    is_fp8_block: bool = false,
    block_rows: u16 = 0,
};

/// Top-K MoE: softmax/sigmoid router, optional renorm, sparse step/dense prefix, optional shared expert.
pub const Moe = struct {
    experts: u32,
    top_k: u32,
    width: u32,
    norm_topk: bool,
    sigmoid_router: bool = false,
    routed_scaling_factor: f32 = 1.0,
    decoder_sparse_step: u32 = 1,
    first_k_dense_replace: u32 = 0,
    mlp_only_layers: []const u32 = &.{},
    shared_width: u32 = 0,
};

pub const Config = struct {
    hidden: u32,
    intermediate: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    rope_theta: f32,
    rope: Rope = .{},
    act: Act = .silu,
    tie_embeddings: bool = false,
    quant: ?Quant = null,
    moe: ?Moe = null,
    linear_attn: ?LinearAttn = null,
    mla: ?MlaConfig = null,
    ssm: ?SsmConfig = null,
    layer_types: []const LayerKind = &.{},
    no_rope_layers: []const bool = &.{},
    norm_add_one: bool = false,
    scale_embeddings: f32 = 1.0,
    residual_scale: f32 = 1.0,
    attn_scale: f32 = 0.0,
    attn_logit_softcapping: f32 = 0.0,
    final_logit_softcapping: f32 = 0.0,
    logits_scaling: f32 = 1.0,
    sliding_window: u32 = 0,
    sliding_window_pattern: u32 = 0,
    attn_output_gate: bool = false,
    is_layernorm: bool = false,
    model_type: []const u8 = "",

    pub fn layerKind(c: Config, i: usize) LayerKind {
        if (i < c.layer_types.len) return c.layer_types[i];
        if (c.mla != null) return .mla_attention;
        if (c.ssm != null) return .mamba_ssm;
        return .full_attention;
    }

    pub fn isNoRope(c: Config, i: usize) bool {
        if (i < c.no_rope_layers.len) return c.no_rope_layers[i];
        return false;
    }

    pub fn isMoeLayer(c: Config, i: usize) bool {
        const m = c.moe orelse return false;
        if (i < m.first_k_dense_replace) return false;
        for (m.mlp_only_layers) |idx| if (idx == i) return false;
        if (m.decoder_sparse_step > 1 and ((i + 1) % m.decoder_sparse_step != 0)) return false;
        return true;
    }

    pub fn rotDim(c: Config) u32 {
        if (c.rope.partial_rotary_factor >= 0.9999) return c.head_dim;
        const raw: u32 = @intFromFloat(@floor(@as(f32, @floatFromInt(c.head_dim)) * c.rope.partial_rotary_factor));
        const even = raw & ~@as(u32, 1);
        return @max(2, @min(c.head_dim, even));
    }

    pub fn hasLinearAttn(c: Config) bool {
        if (c.linear_attn == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .linear_attention) return true;
        return false;
    }

    pub fn hasMla(c: Config) bool {
        if (c.mla == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .mla_attention) return true;
        return false;
    }

    pub fn hasSsm(c: Config) bool {
        if (c.ssm == null) return false;
        for (0..c.layers) |i| if (c.layerKind(i) == .mamba_ssm) return true;
        return false;
    }
};

/// A tensor's dtype as Day-0 reads it: BF16/F16/F32 floats, FP8 E4M3 weights, or MLX packed u32 codes.
pub const Dtype = enum { bf16, f16, f32, u32, f8_e4m3, other };

pub fn dtypeOf(d: anytype) Dtype {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .u32 => .u32,
        .f8_e4m3 => .f8_e4m3,
        else => .other,
    };
}

pub fn isFloat(d: Dtype) bool {
    return d == .bf16 or d == .f16 or d == .f32;
}

pub fn parseAct(a: Allocator, tc: std.json.ObjectMap, mtype: []const u8, why: *[]const u8) !?Act {
    const key: []const u8 = if (tc.get("hidden_activation") != null) "hidden_activation" else "hidden_act";
    const av = tc.get("hidden_activation") orelse tc.get("hidden_act") orelse {
        return if (std.mem.startsWith(u8, mtype, "gemma")) Act.gelu_tanh else Act.silu;
    };
    if (av == .null) return if (std.mem.startsWith(u8, mtype, "gemma")) Act.gelu_tanh else Act.silu;
    if (av != .string) return refuse(Act, a, key, "a supported activation name", why);
    const s = av.string;
    if (std.mem.eql(u8, s, "silu") or std.mem.eql(u8, s, "swiglu")) return .silu;
    if (std.mem.eql(u8, s, "gelu_pytorch_tanh") or std.mem.eql(u8, s, "gelu_new") or std.mem.eql(u8, s, "gelu_fast") or std.mem.eql(u8, s, "gelu_approx")) return .gelu_tanh;
    if (std.mem.eql(u8, s, "gelu") or std.mem.eql(u8, s, "geglu")) return .gelu_exact;
    if (std.mem.eql(u8, s, "relu")) return .relu;
    if (std.mem.eql(u8, s, "relu2") or std.mem.eql(u8, s, "squared_relu")) return .relu2;
    return refuse(Act, a, key, "\"silu\", \"gelu\", \"gelu_pytorch_tanh\", \"relu\", or \"relu2\"", why);
}

pub const RopeParsed = struct { theta: f32, rope: Rope };

pub fn parseRope(a: Allocator, tc: std.json.ObjectMap, head_dim: u32, why: *[]const u8) !?RopeParsed {
    var rope: Rope = .{};

    // Locate rope_parameters (HF v5+) and/or rope_scaling (HF v4).
    const rp_obj: ?std.json.ObjectMap = if (tc.get("rope_parameters")) |v| (if (v == .object) v.object else null) else null;
    const rp_full: ?std.json.ObjectMap = if (rp_obj) |rp|
        (if (rp.get("full_attention")) |fa| (if (fa == .object) fa.object else null) else rp)
    else
        null;
    const rp_sliding: ?std.json.ObjectMap = if (rp_obj) |rp|
        (if (rp.get("sliding_attention")) |sa| (if (sa == .object) sa.object else null) else null)
    else
        null;

    // Resolve rope_theta: top-level -> rope_parameters(.full_attention) -> 10000.0 if rope_parameters set.
    var theta: f32 = 0.0;
    if (tc.get("rope_theta")) |v| {
        if (v != .null) {
            theta = try needF(a, tc, "rope_theta", why) orelse return null;
        }
    }
    if (theta == 0.0) {
        if (rp_full) |rpf| {
            if (rpf.get("rope_theta")) |v| {
                if (v != .null) theta = try needF(a, rpf, "rope_theta", why) orelse return null;
            }
        }
    }
    if (theta == 0.0) {
        if (rp_obj) |rp| {
            if (rp.get("rope_theta")) |v| {
                if (v != .null) theta = try needF(a, rp, "rope_theta", why) orelse return null;
            }
        }
    }
    if (theta == 0.0) {
        if (rp_obj != null) {
            theta = 10000.0;
        } else {
            return missing(RopeParsed, a, "rope_theta", why);
        }
    }

    // Local sliding RoPE theta (Gemma 3).
    if (tc.get("rope_local_base_freq")) |v| {
        if (v != .null) {
            const f = number(v) orelse return refuse(RopeParsed, a, "rope_local_base_freq", "a positive number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return refuse(RopeParsed, a, "rope_local_base_freq", "a positive number", why);
            rope.local_rope_theta = @floatCast(f);
        }
    } else if (rp_sliding) |rps| {
        if (rps.get("rope_theta")) |v| {
            if (number(v)) |f| if (f > 0 and std.math.isFinite(f)) {
                rope.local_rope_theta = @floatCast(f);
            };
        }
    }

    // partial_rotary_factor: top-level or inside rope_parameters.
    const prf_val = tc.get("partial_rotary_factor") orelse
        (if (rp_full) |rpf| rpf.get("partial_rotary_factor") else null) orelse
        (if (rp_obj) |rp| rp.get("partial_rotary_factor") else null);
    if (prf_val) |v| {
        if (v != .null) {
            const f = number(v) orelse return refuse(RopeParsed, a, "partial_rotary_factor", "a number in (0, 1]", why);
            if (!(f > 0) or f > 1.0 or !std.math.isFinite(f)) return refuse(RopeParsed, a, "partial_rotary_factor", "a number in (0, 1]", why);
            rope.partial_rotary_factor = @floatCast(f);
        }
    }

    const rs_val = tc.get("rope_scaling") orelse (if (rp_full) |rpf| std.json.Value{ .object = rpf } else null);
    if (rs_val) |rs| {
        if (rs != .null) {
            if (rs != .object) return refuse(RopeParsed, a, "rope_scaling", "null or an object", why);
            const rso = rs.object;
            const kind_v = rso.get("rope_type") orelse rso.get("type");
            const kind_s: []const u8 = if (kind_v) |kv| blk: {
                if (kv == .null) break :blk "default";
                if (kv != .string) return refuse(RopeParsed, a, "rope_scaling.rope_type", "a string", why);
                break :blk kv.string;
            } else "default";

            if (std.mem.eql(u8, kind_s, "default") or std.mem.eql(u8, kind_s, "mrope")) {
                rope.kind = .default;
            } else if (std.mem.eql(u8, kind_s, "linear")) {
                rope.kind = .linear;
                rope.factor = try needF(a, rso, "factor", why) orelse return null;
            } else if (std.mem.eql(u8, kind_s, "llama3")) {
                rope.kind = .llama3;
                rope.factor = try needF(a, rso, "factor", why) orelse return null;
                rope.low_freq = try needF(a, rso, "low_freq_factor", why) orelse return null;
                rope.high_freq = try needF(a, rso, "high_freq_factor", why) orelse return null;
                rope.orig_max_pos = try needF(a, rso, "original_max_position_embeddings", why) orelse return null;
            } else if (std.mem.eql(u8, kind_s, "yarn")) {
                rope.kind = .yarn;
                rope.factor = try needF(a, rso, "factor", why) orelse return null;
                rope.orig_max_pos = try optPositiveF(a, rso, "original_max_position_embeddings", 8192.0, why) orelse return null;
                rope.beta_fast = try optPositiveF(a, rso, "beta_fast", 32.0, why) orelse return null;
                rope.beta_slow = try optPositiveF(a, rso, "beta_slow", 1.0, why) orelse return null;
                rope.mscale = try optPositiveF(a, rso, "mscale", 1.0, why) orelse return null;
                rope.mscale_all_dim = try optNonNegF(a, rso, "mscale_all_dim", 0.0, why) orelse return null;
                rope.attention_factor = try optPositiveF(a, rso, "attention_factor", 0.0, why) orelse return null;
            } else if (std.mem.eql(u8, kind_s, "longrope") or std.mem.eql(u8, kind_s, "su")) {
                rope.kind = .longrope;
                rope.orig_max_pos = try optPositiveF(a, rso, "original_max_position_embeddings", 4096.0, why) orelse return null;
                const rot_raw: u32 = @intFromFloat(@floor(@as(f32, @floatFromInt(head_dim)) * rope.partial_rotary_factor));
                const half_rot: usize = @max(1, @min(head_dim, rot_raw & ~@as(u32, 1)) / 2);
                if (rso.get("short_factor")) |sf| {
                    rope.short_factor = try parseFloatArray(a, sf, half_rot, "short_factor", why) orelse return null;
                }
                if (rso.get("long_factor")) |lf| {
                    rope.long_factor = try parseFloatArray(a, lf, half_rot, "long_factor", why) orelse return null;
                }
                if (rope.short_factor == null and rope.long_factor == null) {
                    return missing(RopeParsed, a, "rope_scaling.long_factor", why);
                }
            } else {
                why.* = try std.fmt.allocPrint(a, "Day-0 implements default, linear, llama3, yarn and longrope only, not rope_scaling type {s}", .{kind_s});
                return null;
            }
        }
    }

    return .{ .theta = theta, .rope = rope };
}

fn parseFloatArray(a: Allocator, v: std.json.Value, want_len: usize, key: []const u8, why: *[]const u8) !?[]const f32 {
    if (v != .array or v.array.items.len != want_len) {
        why.* = try std.fmt.allocPrint(a, "Day-0 expects rope_scaling.{s} to have length {d}", .{ key, want_len });
        return null;
    }
    const out = try a.alloc(f32, want_len);
    for (v.array.items, 0..) |item, i| {
        const f = number(item) orelse return refuse([]const f32, a, key, "an array of positive numbers", why);
        if (!(f > 0) or !std.math.isFinite(f)) return refuse([]const f32, a, key, "an array of positive numbers", why);
        out[i] = @floatCast(f);
    }
    return out;
}

/// MLX affine or block-FP8 quant parser; fails closed on unsupported methods or block layouts.
pub fn parseQuant(a: Allocator, key: []const u8, q: std.json.Value, why: *[]const u8) !?Quant {
    if (q != .object) return refuse(Quant, a, key, "an MLX affine object", why);
    if (q.object.get("quant_method")) |qm| {
        if (qm != .null and qm == .string and std.mem.eql(u8, qm.string, "fp8")) {
            return parseFp8Quant(a, q.object, why);
        }
        if (qm != .null and (qm != .string or !std.mem.eql(u8, qm.string, "affine"))) {
            return refuse(Quant, a, "quantization quant_method", "\"affine\" or \"fp8\"", why);
        }
    }
    if (q.object.get("mode")) |m| {
        if (m != .null and (m != .string or !std.mem.eql(u8, m.string, "affine"))) {
            return refuse(Quant, a, "quantization mode", "\"affine\"", why);
        }
    }
    const bits = try need(a, q.object, "bits", why) orelse return named(Quant, a, key, why);
    const group = try need(a, q.object, "group_size", why) orelse return named(Quant, a, key, why);
    if (!validBits(bits)) return refuse(Quant, a, "quantization bits", "2, 3, 4, 6 or 8", why);
    if (!validGroup(group)) return refuse(Quant, a, "quantization group_size", "32, 64 or 128", why);

    var has_overrides = false;
    var it = q.object.iterator();
    while (it.next()) |e| {
        if (oneOf(e.key_ptr.*, &.{ "bits", "group_size", "mode", "quant_method" })) continue;
        const v = e.value_ptr.*;
        if (v == .bool and !v.bool) {
            has_overrides = true;
            continue;
        }
        if (v == .object) {
            if (v.object.get("mode")) |m| {
                if (m != .null and (m != .string or !std.mem.eql(u8, m.string, "affine"))) {
                    return refuse(Quant, a, "quantization mode", "\"affine\"", why);
                }
            }
            if (v.object.get("bits")) |_| {
                const ob = try need(a, v.object, "bits", why) orelse return named(Quant, a, e.key_ptr.*, why);
                if (!validBits(ob)) return refuse(Quant, a, "quantization bits", "2, 3, 4, 6 or 8", why);
            }
            if (v.object.get("group_size")) |_| {
                const og = try need(a, v.object, "group_size", why) orelse return named(Quant, a, e.key_ptr.*, why);
                if (!validGroup(og)) return refuse(Quant, a, "quantization group_size", "32, 64 or 128", why);
            }
            has_overrides = true;
            continue;
        }
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement {s} key \"{s}\"", .{ key, e.key_ptr.* });
        return null;
    }
    return .{ .bits = @intCast(bits), .group = @intCast(group), .has_overrides = has_overrides };
}

fn parseFp8Quant(a: Allocator, o: std.json.ObjectMap, why: *[]const u8) !?Quant {
    if (o.get("fmt")) |fv| {
        if (fv != .null and (fv != .string or !oneOf(fv.string, &.{ "e4m3", "float8_e4m3fn" }))) {
            return refuse(Quant, a, "quantization_config.fmt", "\"e4m3\"", why);
        }
    }
    var br: u16 = 128;
    var bc: u16 = 128;
    if (o.get("weight_block_size")) |bv| {
        if (bv != .null) {
            if (bv != .array or bv.array.items.len != 2) {
                return refuse(Quant, a, "weight_block_size", "a [rows, cols] pair", why);
            }
            const r = bv.array.items[0];
            const c = bv.array.items[1];
            if (r != .integer or c != .integer or !validFp8Block(r.integer) or !validFp8Block(c.integer)) {
                return refuse(Quant, a, "weight_block_size", "block sizes in {32, 64, 128, 256}", why);
            }
            br = @intCast(r.integer);
            bc = @intCast(c.integer);
        }
    }
    return .{ .bits = 8, .group = bc, .is_fp8_block = true, .block_rows = br };
}

fn validFp8Block(v: i64) bool {
    return v == 32 or v == 64 or v == 128 or v == 256;
}

fn validBits(b: u32) bool {
    return b == 2 or b == 3 or b == 4 or b == 6 or b == 8;
}

fn validGroup(g: u32) bool {
    return g == 32 or g == 64 or g == 128;
}

pub fn oneOf(key: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, key, n)) return true;
    return false;
}

pub fn getStr(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => null,
    };
}

pub fn need(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?u32 {
    const v = o.get(key) orelse return missing(u32, a, key, why);
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return refuse(u32, a, key, "a positive integer", why);
    return @intCast(v.integer);
}

pub fn needEither(a: Allocator, primary: std.json.ObjectMap, fallback: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?u32 {
    if (primary.get(key)) |v| if (v != .null) return need(a, primary, key, why);
    return need(a, fallback, key, why);
}

pub fn needF(a: Allocator, o: std.json.ObjectMap, key: []const u8, why: *[]const u8) !?f32 {
    const v = o.get(key) orelse return missing(f32, a, key, why);
    const f = number(v) orelse return refuse(f32, a, key, "a number", why);
    if (!(f > 0) or !std.math.isFinite(f)) return refuse(f32, a, key, "a positive number", why);
    return @floatCast(f);
}

pub fn optPositiveF(a: Allocator, o: std.json.ObjectMap, key: []const u8, default_val: f32, why: *[]const u8) !?f32 {
    const v = o.get(key) orelse return default_val;
    if (v == .null) return default_val;
    const f = number(v) orelse return refuse(f32, a, key, "a number", why);
    if (!(f > 0) or !std.math.isFinite(f)) return refuse(f32, a, key, "a positive number", why);
    return @floatCast(f);
}

pub fn optNonNegF(a: Allocator, o: std.json.ObjectMap, key: []const u8, default_val: f32, why: *[]const u8) !?f32 {
    const v = o.get(key) orelse return default_val;
    if (v == .null) return default_val;
    const f = number(v) orelse return refuse(f32, a, key, "a number", why);
    if (f < 0 or !std.math.isFinite(f)) return refuse(f32, a, key, "a non-negative number", why);
    return @floatCast(f);
}

/// A refusal from inside block `key`, naming the block.
pub fn named(comptime T: type, a: Allocator, key: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "{s}: {s}", .{ key, why.* });
    return null;
}

pub fn missing(comptime T: type, a: Allocator, key: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "config.json has no {s}, and Day-0 assumes no default", .{key});
    return null;
}

pub fn refuse(comptime T: type, a: Allocator, key: []const u8, want: []const u8, why: *[]const u8) !?T {
    why.* = try std.fmt.allocPrint(a, "Day-0 implements {s} {s} only", .{ key, want });
    return null;
}
