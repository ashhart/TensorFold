//! Internal JSON config and tensor-header matchers for Day-0 Vulkan admission.
const std = @import("std");
const admit = @import("day0_admit.zig");
const Allocator = std.mem.Allocator;

pub const RopeParsed = struct { theta: f32, rope: admit.Rope, no_rope: []const bool = &.{} };

pub fn parseAct(a: Allocator, tc: std.json.ObjectMap, mtype: []const u8, why: *[]const u8) !?admit.Act {
    const key: []const u8 = if (tc.get("hidden_activation") != null) "hidden_activation" else "hidden_act";
    const av = tc.get("hidden_activation") orelse tc.get("hidden_act") orelse {
        return if (std.mem.startsWith(u8, mtype, "gemma")) admit.Act.gelu_tanh else admit.Act.silu;
    };
    if (av == .null) return if (std.mem.startsWith(u8, mtype, "gemma")) admit.Act.gelu_tanh else admit.Act.silu;
    if (av != .string) return refuse(admit.Act, a, key, "a supported activation name", why);
    const s = av.string;
    if (std.mem.eql(u8, s, "silu") or std.mem.eql(u8, s, "swiglu")) return .silu;
    if (oneOf(s, &.{ "gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu_approx" })) return .gelu_tanh;
    if (std.mem.eql(u8, s, "gelu") or std.mem.eql(u8, s, "geglu")) return .gelu_exact;
    if (std.mem.eql(u8, s, "relu")) return .relu;
    if (std.mem.eql(u8, s, "relu2") or std.mem.eql(u8, s, "squared_relu")) return .relu2;
    return refuse(admit.Act, a, key, "\"silu\", \"gelu\", \"gelu_pytorch_tanh\", \"relu\", or \"relu2\"", why);
}

const LayerThetaRes = struct {
    full_theta: f32 = 0.0,
    slide_theta: f32 = 0.0,
    no_rope: []const bool = &.{},
};

fn parseLayerRopeTheta(
    a: Allocator,
    tc: std.json.ObjectMap,
    layers: u32,
    layer_types: []const admit.LayerKind,
    why: *[]const u8,
) !?LayerThetaRes {
    const v = tc.get("layer_rope_theta") orelse return .{};
    if (v == .null) return .{};
    if (v != .array or v.array.items.len != layers) {
        return refuse(LayerThetaRes, a, "layer_rope_theta", "an array of length num_hidden_layers", why);
    }
    const no_rope = try a.alloc(bool, layers);
    var full_theta: f32 = 0.0;
    var slide_theta: f32 = 0.0;
    for (v.array.items, 0..) |item, i| {
        const f = number(item) orelse return refuse(LayerThetaRes, a, "layer_rope_theta", "non-negative numbers", why);
        if (f < 0.0 or !std.math.isFinite(f)) {
            return refuse(LayerThetaRes, a, "layer_rope_theta", "non-negative numbers", why);
        }
        const f32v: f32 = @floatCast(f);
        if (f32v == 0.0) {
            no_rope[i] = true;
            continue;
        }
        no_rope[i] = false;
        const is_slide = i < layer_types.len and layer_types[i] == .sliding_attention;
        const slot = if (is_slide) &slide_theta else &full_theta;
        if (slot.* == 0.0) {
            slot.* = f32v;
        } else if (@abs(slot.* - f32v) > 1e-3 * @max(slot.*, 1.0)) {
            why.* = "Day-0 requires uniform positive layer_rope_theta per attention kind";
            return null;
        }
    }
    return .{ .full_theta = full_theta, .slide_theta = slide_theta, .no_rope = no_rope };
}

pub fn parseRope(
    a: Allocator,
    tc: std.json.ObjectMap,
    layers: u32,
    layer_types: []const admit.LayerKind,
    head_dim: u32,
    why: *[]const u8,
) !?RopeParsed {
    var rope: admit.Rope = .{};
    const lrt = try parseLayerRopeTheta(a, tc, layers, layer_types, why) orelse return null;
    const rp_obj: ?std.json.ObjectMap = if (tc.get("rope_parameters")) |v| (if (v == .object) v.object else null) else null;
    const rp_full: ?std.json.ObjectMap = if (rp_obj) |rp|
        (if (rp.get("full_attention")) |fa| (if (fa == .object) fa.object else null) else rp)
    else
        null;
    const rp_sliding: ?std.json.ObjectMap = if (rp_obj) |rp|
        (if (rp.get("sliding_attention")) |sa| (if (sa == .object) sa.object else null) else null)
    else
        null;

    var theta: f32 = 0.0;
    if (lrt.no_rope.len > 0) {
        theta = if (lrt.full_theta > 0.0) lrt.full_theta else if (lrt.slide_theta > 0.0) lrt.slide_theta else 10000.0;
        if (lrt.full_theta > 0.0 and lrt.slide_theta > 0.0 and @abs(lrt.full_theta - lrt.slide_theta) > 1e-3 * @max(lrt.full_theta, 1.0)) {
            rope.local_rope_theta = lrt.slide_theta;
        }
    }
    if (theta == 0.0) if (tc.get("rope_theta")) |v| if (v != .null) {
        theta = try needF(a, tc, "rope_theta", why) orelse return null;
    };
    if (theta == 0.0) if (rp_full) |rpf| if (rpf.get("rope_theta")) |v| if (v != .null) {
        theta = try needF(a, rpf, "rope_theta", why) orelse return null;
    };
    if (theta == 0.0) if (rp_obj) |rp| if (rp.get("rope_theta")) |v| if (v != .null) {
        theta = try needF(a, rp, "rope_theta", why) orelse return null;
    };
    if (theta == 0.0) {
        if (rp_obj != null) theta = 10000.0 else return missing(RopeParsed, a, "rope_theta", why);
    }

    if (tc.get("rope_local_base_freq")) |v| {
        if (v != .null) {
            const f = number(v) orelse return refuse(RopeParsed, a, "rope_local_base_freq", "a positive number", why);
            if (!(f > 0) or !std.math.isFinite(f)) return refuse(RopeParsed, a, "rope_local_base_freq", "a positive number", why);
            rope.local_rope_theta = @floatCast(f);
        }
    } else if (rp_sliding) |rps| {
        if (rps.get("rope_theta")) |v| if (number(v)) |f| if (f > 0 and std.math.isFinite(f)) {
            rope.local_rope_theta = @floatCast(f);
        };
    }

    const prf_val = tc.get("partial_rotary_factor") orelse
        (if (rp_full) |rpf| rpf.get("partial_rotary_factor") else null) orelse
        (if (rp_obj) |rp| rp.get("partial_rotary_factor") else null);
    if (prf_val) |v| if (v != .null) {
        const f = number(v) orelse return refuse(RopeParsed, a, "partial_rotary_factor", "a number in (0, 1]", why);
        if (!(f > 0) or f > 1.0 or !std.math.isFinite(f)) return refuse(RopeParsed, a, "partial_rotary_factor", "a number in (0, 1]", why);
        rope.partial_rotary_factor = @floatCast(f);
    };

    const rs_val = tc.get("rope_scaling") orelse (if (rp_full) |rpf| std.json.Value{ .object = rpf } else null);
    if (rs_val) |rs| if (rs != .null) {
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
            const top_orig = try optPositiveF(a, tc, "original_max_position_embeddings", 4096.0, why) orelse return null;
            rope.orig_max_pos = try optPositiveF(a, rso, "original_max_position_embeddings", top_orig, why) orelse return null;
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
            why.* = try std.fmt.allocPrint(a, "Day-0 implements default, linear, llama3, yarn and longrope only, not {s}", .{kind_s});
            return null;
        }
    };
    return .{ .theta = theta, .rope = rope, .no_rope = lrt.no_rope };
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

pub fn parseQuant(a: Allocator, key: []const u8, q: std.json.Value, why: *[]const u8) !?admit.Quant {
    if (q != .object) return refuse(admit.Quant, a, key, "an affine or GGUF quant object", why);
    var fmt: admit.QuantFormat = .mlx_affine;
    if (q.object.get("quant_method")) |qm| {
        if (qm != .null) {
            if (qm != .string) return refuse(admit.Quant, a, "quantization quant_method", "\"affine\"", why);
            if (std.mem.eql(u8, qm.string, "gguf_q4_k")) {
                fmt = .gguf_q4_k;
            } else if (std.mem.eql(u8, qm.string, "gguf_q8_0")) {
                fmt = .gguf_q8_0;
            } else if (!std.mem.eql(u8, qm.string, "affine")) {
                return refuse(admit.Quant, a, "quantization quant_method", "\"affine\"", why);
            }
        }
    }
    if (q.object.get("mode")) |m| {
        if (m != .null and (m != .string or !std.mem.eql(u8, m.string, "affine"))) {
            return refuse(admit.Quant, a, "quantization mode", "\"affine\"", why);
        }
    }
    if (fmt == .gguf_q4_k) return .{ .format = .gguf_q4_k, .bits = 4, .group = 256 };
    if (fmt == .gguf_q8_0) return .{ .format = .gguf_q8_0, .bits = 8, .group = 32 };

    const bits = try need(a, q.object, "bits", why) orelse return named(admit.Quant, a, key, why);
    const group = try need(a, q.object, "group_size", why) orelse return named(admit.Quant, a, key, why);
    if (!validBits(bits)) return refuse(admit.Quant, a, "quantization bits", "2, 3, 4, 6 or 8", why);
    if (!validGroup(group)) return refuse(admit.Quant, a, "quantization group_size", "32, 64 or 128", why);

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
                    return refuse(admit.Quant, a, "quantization mode", "\"affine\"", why);
                }
            }
            if (v.object.get("bits") != null) {
                const ob = try need(a, v.object, "bits", why) orelse return named(admit.Quant, a, e.key_ptr.*, why);
                if (!validBits(ob)) return refuse(admit.Quant, a, "quantization bits", "2, 3, 4, 6 or 8", why);
            }
            if (v.object.get("group_size") != null) {
                const og = try need(a, v.object, "group_size", why) orelse return named(admit.Quant, a, e.key_ptr.*, why);
                if (!validGroup(og)) return refuse(admit.Quant, a, "quantization group_size", "32, 64 or 128", why);
            }
            has_overrides = true;
            continue;
        }
        why.* = try std.fmt.allocPrint(a, "Day-0 does not implement {s} key \"{s}\"", .{ key, e.key_ptr.* });
        return null;
    }
    return .{ .format = .mlx_affine, .bits = @intCast(bits), .group = @intCast(group), .has_overrides = has_overrides };
}

fn validBits(b: u32) bool {
    return b == 2 or b == 3 or b == 4 or b == 6 or b == 8;
}

fn validGroup(g: u32) bool {
    return g == 32 or g == 64 or g == 128;
}

pub fn parseMoe(a: Allocator, o: std.json.ObjectMap, intermediate: u32, why: *[]const u8) !?admit.Moe {
    why.* = "";
    const exp_key: ?[]const u8 = if (o.get("num_experts")) |v| (if (v != .null) "num_experts" else null) else if (o.get("num_local_experts")) |v| (if (v != .null) "num_local_experts" else null) else if (o.get("n_routed_experts")) |v| (if (v != .null) "n_routed_experts" else null) else null;
    const ek = exp_key orelse return null;
    const experts = try need(a, o, ek, why) orelse return null;
    if (experts == 1) return null;
    const topk_key: []const u8 = if (o.get("num_experts_per_tok") != null) "num_experts_per_tok" else "num_selected_experts";
    const top_k = try need(a, o, topk_key, why) orelse return null;
    if (experts < 2 or experts > admit.max_experts or top_k > admit.max_top_k or top_k > experts) {
        why.* = try std.fmt.allocPrint(
            a,
            "Day-0 routes 2 to {d} experts, top 1 to {d} (got {d}, top {d})",
            .{ admit.max_experts, admit.max_top_k, experts, top_k },
        );
        return null;
    }

    var norm_topk = true;
    if (o.get("norm_topk_prob")) |v| if (v != .null) {
        if (v != .bool) return refuse(admit.Moe, a, "norm_topk_prob", "true or false", why);
        norm_topk = v.bool;
    };

    var sigmoid_router = false;
    if (o.get("scoring_func")) |v| if (v != .null) {
        if (v != .string) return refuse(admit.Moe, a, "scoring_func", "\"softmax\" or \"sigmoid\"", why);
        if (std.mem.eql(u8, v.string, "sigmoid")) {
            sigmoid_router = true;
        } else if (!std.mem.eql(u8, v.string, "softmax")) {
            return refuse(admit.Moe, a, "scoring_func", "\"softmax\" or \"sigmoid\"", why);
        }
    };

    const routed_scale = try optPositiveF(a, o, "routed_scaling_factor", 1.0, why) orelse return null;
    const sparse_step: u32 = if (o.get("decoder_sparse_step")) |v|
        (if (v != .null) try need(a, o, "decoder_sparse_step", why) orelse return null else 1)
    else
        1;
    const first_k_dense: u32 = if (o.get("first_k_dense_replace")) |v| blk: {
        if (v == .null) break :blk 0;
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) {
            return refuse(admit.Moe, a, "first_k_dense_replace", "a non-negative integer", why);
        }
        break :blk @intCast(v.integer);
    } else 0;

    var mlp_only: []const u32 = &.{};
    if (o.get("mlp_only_layers")) |v| if (v != .null) {
        if (v != .array) return refuse(admit.Moe, a, "mlp_only_layers", "an array of layer indices", why);
        if (v.array.items.len > 0) {
            const arr = try a.alloc(u32, v.array.items.len);
            for (v.array.items, 0..) |item, i| {
                if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                    return refuse(admit.Moe, a, "mlp_only_layers", "non-negative integer indices", why);
                }
                arr[i] = @intCast(item.integer);
            }
            mlp_only = arr;
        }
    };

    const width = if (o.get("moe_intermediate_size")) |v|
        (if (v != .null) try need(a, o, "moe_intermediate_size", why) orelse return null else intermediate)
    else
        intermediate;

    var shared_width: u32 = 0;
    if (o.get("shared_expert_intermediate_size")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @intCast(v.integer);
    } else if (o.get("shared_experts_intermediate_size")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @intCast(v.integer);
    } else if (o.get("n_shared_experts")) |v| {
        if (v != .null and v == .integer and v.integer > 0) shared_width = @as(u32, @intCast(v.integer)) * width;
    }

    return .{
        .experts = experts,
        .top_k = top_k,
        .width = width,
        .norm_topk = norm_topk,
        .sigmoid_router = sigmoid_router,
        .routed_scaling_factor = routed_scale,
        .decoder_sparse_step = sparse_step,
        .first_k_dense_replace = first_k_dense,
        .mlp_only_layers = mlp_only,
        .shared_width = shared_width,
    };
}

pub fn parseLayerTypes(
    a: Allocator,
    tc: std.json.ObjectMap,
    layers: u32,
    mtype: []const u8,
    sliding_window: u32,
    sw_pattern: u32,
    max_window_layers: u32,
    why: *[]const u8,
) !?[]const admit.LayerKind {
    if (tc.get("layer_types")) |ltv| if (ltv != .null) {
        if (ltv != .array or ltv.array.items.len != layers) {
            return refuse([]const admit.LayerKind, a, "layer_types", "an array of length num_hidden_layers", why);
        }
        const out = try a.alloc(admit.LayerKind, layers);
        for (ltv.array.items, 0..) |item, i| {
            if (item != .string) return refuse([]const admit.LayerKind, a, "layer_types", "strings", why);
            if (std.mem.eql(u8, item.string, "full_attention") or std.mem.eql(u8, item.string, "attention")) {
                out[i] = .full_attention;
            } else if (std.mem.eql(u8, item.string, "sliding_attention") or std.mem.eql(u8, item.string, "sliding_window")) {
                out[i] = .sliding_attention;
            } else if (std.mem.eql(u8, item.string, "linear_attention")) {
                out[i] = .linear_attention;
            } else {
                why.* = try std.fmt.allocPrint(a, "Day-0 does not implement layer_types entry \"{s}\"", .{item.string});
                return null;
            }
        }
        return out;
    };
    if (sliding_window == 0) return &.{};
    const out = try a.alloc(admit.LayerKind, layers);
    if (sw_pattern > 0) {
        for (0..layers) |i| out[i] = if ((i + 1) % sw_pattern == 0) .full_attention else .sliding_attention;
    } else if (admit.isMuseGlimmer(mtype)) {
        for (0..layers) |i| out[i] = if ((i + 1) % 4 == 0) .full_attention else .sliding_attention;
    } else if (std.mem.eql(u8, mtype, "gemma2")) {
        for (0..layers) |i| out[i] = if (i % 2 == 0) .sliding_attention else .full_attention;
    } else if (max_window_layers > 0 and max_window_layers < layers) {
        for (0..layers) |i| out[i] = if (i < max_window_layers) .full_attention else .sliding_attention;
    } else {
        for (0..layers) |i| out[i] = .sliding_attention;
    }
    return out;
}

pub fn parseNoRopeLayers(
    a: Allocator,
    tc: std.json.ObjectMap,
    layers: u32,
    mtype: []const u8,
    layer_types: []const admit.LayerKind,
    why: *[]const u8,
) !?[]const bool {
    if (tc.get("no_rope_layers")) |nr| if (nr != .null) {
        if (nr != .array) return refuse([]const bool, a, "no_rope_layers", "an array", why);
        const items = nr.array.items;
        if (items.len == 0) return &.{};
        const out = try a.alloc(bool, layers);
        @memset(out, false);
        var is_mask = items.len == layers;
        if (is_mask) {
            for (items) |it| {
                if (it == .bool) continue;
                if (it == .integer and (it.integer == 0 or it.integer == 1)) continue;
                is_mask = false;
                break;
            }
        }
        if (is_mask) {
            for (items, 0..) |it, i| {
                out[i] = switch (it) {
                    .bool => |b| !b,
                    .integer => |n| n == 0,
                    else => false,
                };
            }
        } else {
            for (items) |it| {
                if (it != .integer or it.integer < 0 or it.integer >= layers) {
                    return refuse([]const bool, a, "no_rope_layers", "valid layer indices", why);
                }
                out[@intCast(it.integer)] = true;
            }
        }
        return out;
    };
    if (tc.get("no_rope_layer_indices")) |nr| if (nr != .null) {
        if (nr != .array) return refuse([]const bool, a, "no_rope_layer_indices", "an array", why);
        const out = try a.alloc(bool, layers);
        @memset(out, false);
        for (nr.array.items) |it| {
            if (it != .integer or it.integer < 0 or it.integer >= layers) {
                return refuse([]const bool, a, "no_rope_layer_indices", "valid layer indices", why);
            }
            out[@intCast(it.integer)] = true;
        }
        return out;
    };
    if (tc.get("no_rope_layer_interval")) |iv| {
        if (iv != .null and iv == .integer and iv.integer > 0) {
            const interval: usize = @intCast(iv.integer);
            const out = try a.alloc(bool, layers);
            for (0..layers) |i| out[i] = ((i + 1) % interval == 0);
            return out;
        }
    }
    if (admit.isMuseGlimmer(mtype) and layer_types.len == layers) {
        var has_full = false;
        var has_slide = false;
        for (layer_types) |lt| {
            if (lt == .full_attention) has_full = true;
            if (lt == .sliding_attention) has_slide = true;
        }
        if (has_full and has_slide) {
            const out = try a.alloc(bool, layers);
            for (0..layers) |i| out[i] = (layer_types[i] == .full_attention);
            return out;
        }
    }
    return &.{};
}

pub fn parseLinearAttn(a: Allocator, tc: std.json.ObjectMap, why: *[]const u8) !?admit.LinearAttn {
    const conv_k: u32 = if (tc.get("linear_conv_kernel_dim")) |v|
        (if (v != .null) try need(a, tc, "linear_conv_kernel_dim", why) orelse return null else 4)
    else
        4;
    if (conv_k < 2 or conv_k > 8) return refuse(admit.LinearAttn, a, "linear_conv_kernel_dim", "2 to 8", why);
    const kh = try need(a, tc, "linear_num_key_heads", why) orelse return null;
    const vh = try need(a, tc, "linear_num_value_heads", why) orelse return null;
    const kd = try need(a, tc, "linear_key_head_dim", why) orelse return null;
    const vd = try need(a, tc, "linear_value_head_dim", why) orelse return null;
    if (vh % kh != 0 or kd % 32 != 0 or kd > admit.max_head_dim or vd % 32 != 0 or vd > admit.max_head_dim) {
        why.* = try std.fmt.allocPrint(
            a,
            "Day-0 GatedDeltaNet requires val_heads % key_heads == 0 and head dims multiples of 32 up to {d}",
            .{admit.max_head_dim},
        );
        return null;
    }
    return .{ .conv_kernel = conv_k, .key_heads = kh, .val_heads = vh, .key_dim = kd, .val_dim = vd };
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
