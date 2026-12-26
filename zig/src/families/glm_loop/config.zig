//! GLM-5.4 (glm_loop / glm_loop_text) configuration parsing, loop layout, and MRoPE axis mapping.
const std = @import("std");

pub const max_physical_layers: usize = 96;
pub const max_effective_layers: usize = 192;
pub const max_cycles: usize = 8;
pub const max_rope_pairs: usize = 64;
pub const max_experts: usize = 512;

pub const QuantKind = enum {
    bf16,
    mxfp8,
};

pub const VisionConfig = struct {
    depth: u32 = 24,
    hidden_size: u32 = 1024,
    num_heads: u32 = 16,
    intermediate_size: u32 = 4096,
    out_hidden_size: u32 = 6144,
    projection_intermediate_size: u32 = 10240,
    patch_size: u32 = 14,
    temporal_patch_size: u32 = 2,
    spatial_merge_size: u32 = 2,
    in_channels: u32 = 3,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f64 = 10000.0,
    image_token_id: u32 = 154854,
    image_start_token_id: u32 = 154830,
    image_end_token_id: u32 = 154831,
    min_image_tokens: u32 = 16,
    max_image_tokens: u32 = 8000,
    mean: [3]f32 = .{ 0.48145466, 0.4578275, 0.40821073 },
    std_dev: [3]f32 = .{ 0.26862954, 0.26130258, 0.27577711 },

    pub fn headDim(v: VisionConfig) u32 {
        return v.hidden_size / v.num_heads;
    }
    pub fn patchWidth(v: VisionConfig) u32 {
        return v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
    }
};

pub const Config = struct {
    hidden: u32 = 6144,
    layers: u32 = 78,
    vocab: u32 = 154880,
    eps: f32 = 1e-5,
    dense_layers: u32 = 3,
    dense_inter: u32 = 12288,
    experts: u32 = 256,
    shared_experts: u32 = 1,
    topk: u32 = 8,
    moe_inter: u32 = 2048,
    routed_scale: f32 = 2.5,
    heads: u32 = 64,
    nope: u32 = 192,
    rope: u32 = 64,
    v_dim: u32 = 256,
    q_lora: u32 = 2048,
    kv_lora: u32 = 512,
    rope_theta: f64 = 8_000_000.0,
    mrope_section: [3]u32 = .{ 8, 12, 12 },
    i_heads: u32 = 32,
    i_dim: u32 = 128,
    i_topk: u32 = 2048,
    loop_prelude_layers: u32 = 26,
    loop_layers: u32 = 28,
    loop_cycles: u32 = 2,
    loop_coda_layers: u32 = 24,
    loop_swa_window: u32 = 128,
    max_position_embeddings: u32 = 1048576,
    mtp: u32 = 1,
    eos: [4]u32 = .{ 154820, 154827, 154829, 0 },
    eos_n: u32 = 3,
    quant: QuantKind = .mxfp8,
    /// Bit i set => physical layer i runs a full indexer (otherwise shares previous full anchor).
    full_indexer: std.StaticBitSet(max_physical_layers) = .empty,
    /// True if weights live under `model.language_model.` (multimodal `glm_loop`).
    multimodal: bool = true,
    vision: ?VisionConfig = null,

    pub fn isMoe(c: *const Config, physical: u32) bool {
        return physical >= c.dense_layers;
    }

    pub fn firstLoopEnd(c: *const Config) u32 {
        return c.loop_prelude_layers + c.loop_layers;
    }

    pub fn firstCodaSlot(c: *const Config) u32 {
        return c.loop_prelude_layers + c.loop_layers * c.loop_cycles;
    }

    pub fn effectiveLayers(c: *const Config) u32 {
        return c.firstCodaSlot() + c.loop_coda_layers;
    }

    pub fn slotToPhysical(c: *const Config, slot: u32) u32 {
        if (slot < c.loop_prelude_layers) return slot;
        if (slot < c.firstCodaSlot()) {
            return c.loop_prelude_layers + (slot - c.loop_prelude_layers) % c.loop_layers;
        }
        return slot - (c.firstCodaSlot() - c.firstLoopEnd());
    }

    pub fn isLaterCycle(c: *const Config, slot: u32) bool {
        return slot >= c.firstLoopEnd() and slot < c.firstCodaSlot();
    }

    pub fn laterCycleIdx(c: *const Config, slot: u32) ?u32 {
        if (!c.isLaterCycle(slot)) return null;
        return slot - c.firstLoopEnd();
    }

    pub fn laterCycleCount(c: *const Config) u32 {
        return c.loop_layers * (c.loop_cycles - 1);
    }

    /// Region boundary index (0..cycles) when `slot` starts a loop cycle or enters coda, else null.
    pub fn regionBoundaryIndex(c: *const Config, slot: u32) ?u32 {
        if (slot < c.loop_prelude_layers or slot > c.firstCodaSlot()) return null;
        const off = slot - c.loop_prelude_layers;
        if (off % c.loop_layers != 0) return null;
        const region = off / c.loop_layers;
        return if (region <= c.loop_cycles) region else null;
    }

    /// Map every effective slot to the full-kv bank index (0..layers-1) for non-later-cycle slots.
    pub fn fullKvBank(c: *const Config, slot: u32) ?u32 {
        if (c.isLaterCycle(slot)) return null;
        return c.slotToPhysical(slot);
    }

    /// Map every effective slot to the effective slot whose indexer produces its Top-K indices.
    pub fn indexAnchors(c: *const Config) ![max_effective_layers]u32 {
        var anchors: [max_effective_layers]u32 = @splat(0);
        const eff = c.effectiveLayers();
        if (eff > max_effective_layers) return error.TooManyLayers;
        var cur: ?u32 = null;
        for (0..eff) |s_usize| {
            const slot: u32 = @intCast(s_usize);
            const phys = c.slotToPhysical(slot);
            if (c.isLaterCycle(slot)) {
                anchors[slot] = anchors[phys];
                continue;
            }
            if (c.full_indexer.isSet(phys)) cur = slot;
            anchors[slot] = cur orelse return error.MissingFullIndexer;
        }
        return anchors;
    }

    /// Count physical layers that own a full indexer (for sizing index KV caches).
    pub fn fullIndexerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (0..c.layers) |l| if (c.full_indexer.isSet(l)) {
            n += 1;
        };
        return n;
    }

    /// Map physical layer -> dense full-indexer slot index (0..fullIndexerCount-1), or null.
    pub fn fullIndexerBank(c: *const Config, physical: u32) ?u32 {
        if (!c.full_indexer.isSet(physical)) return null;
        var idx: u32 = 0;
        for (0..physical) |l| if (c.full_indexer.isSet(l)) {
            idx += 1;
        };
        return idx;
    }

    /// Build exact MRoPE axis map matching `build_glm_mrope_axis_map`.
    pub fn buildMropeAxisMap(c: *const Config) ![max_rope_pairs]u32 {
        const pairs = c.rope / 2;
        if (pairs == 0 or pairs > max_rope_pairs) return error.UnsupportedRope;
        var rem = c.mrope_section;
        if (rem[0] + rem[1] + rem[2] != pairs) {
            var flat: [max_rope_pairs]u32 = @splat(0);
            _ = &flat;
            return error.UnsupportedRope;
        }
        var axes: [max_rope_pairs]u32 = @splat(0);
        for (0..pairs) |pair| {
            var axis: usize = pair % 3;
            while (rem[axis] == 0) axis = (axis + 1) % 3;
            axes[pair] = @intCast(axis);
            rem[axis] -= 1;
        }
        return axes;
    }

    pub fn attnScale(c: *const Config) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(c.nope + c.rope)));
    }
};

pub const Error = error{
    NotGlmLoop,
    BadConfig,
    TooManyLayers,
    MissingFullIndexer,
    UnsupportedRope,
    UnsupportedGlmLoopShape,
    UnsupportedGlmLoopQuantization,
};

fn getU32(obj: std.json.ObjectMap, key: []const u8, default: u32) Error!u32 {
    const v = obj.get(key) orelse return default;
    if (v != .integer) return error.BadConfig;
    return std.math.cast(u32, v.integer) orelse error.BadConfig;
}

fn getF64(obj: std.json.ObjectMap, key: []const u8, default: f64) Error!f64 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.BadConfig,
    };
}

fn parseQuant(root: std.json.ObjectMap, text: std.json.ObjectMap) Error!QuantKind {
    const qv = root.get("quantization_config") orelse text.get("quantization_config") orelse return .bf16;
    if (qv == .null) return .bf16;
    if (qv != .object) return error.UnsupportedGlmLoopQuantization;
    const qo = qv.object;
    const method = qo.get("quant_method") orelse return error.UnsupportedGlmLoopQuantization;
    if (method != .string or !std.mem.eql(u8, method.string, "mxfp8")) return error.UnsupportedGlmLoopQuantization;
    const sfmt = qo.get("scale_fmt") orelse return error.UnsupportedGlmLoopQuantization;
    if (sfmt != .string or !std.mem.eql(u8, sfmt.string, "ue8m0")) return error.UnsupportedGlmLoopQuantization;
    const bs = qo.get("weight_block_size") orelse return error.UnsupportedGlmLoopQuantization;
    if (bs != .array or bs.array.items.len != 2) return error.UnsupportedGlmLoopQuantization;
    if (bs.array.items[0] != .integer or bs.array.items[0].integer != 1) return error.UnsupportedGlmLoopQuantization;
    if (bs.array.items[1] != .integer or bs.array.items[1].integer != 32) return error.UnsupportedGlmLoopQuantization;
    return .mxfp8;
}

fn addU32(a: u32, b: u32) Error!u32 {
    return std.math.add(u32, a, b) catch error.UnsupportedGlmLoopShape;
}

fn mulU32(a: u32, b: u32) Error!u32 {
    return std.math.mul(u32, a, b) catch error.UnsupportedGlmLoopShape;
}

fn parseVision(root: std.json.ObjectMap, proc_json: ?[]const u8, arena: std.mem.Allocator) Error!?VisionConfig {
    const vv = root.get("vision_config") orelse return null;
    if (vv == .null) return null;
    if (vv != .object) return error.BadConfig;
    const vo = vv.object;
    var vc: VisionConfig = .{};
    vc.depth = try getU32(vo, "depth", vc.depth);
    vc.hidden_size = try getU32(vo, "hidden_size", vc.hidden_size);
    vc.num_heads = try getU32(vo, "num_heads", vc.num_heads);
    vc.intermediate_size = try getU32(vo, "intermediate_size", vc.intermediate_size);
    vc.out_hidden_size = try getU32(vo, "out_hidden_size", vc.out_hidden_size);
    vc.projection_intermediate_size = try getU32(vo, "projection_intermediate_size", vc.projection_intermediate_size);
    vc.patch_size = try getU32(vo, "patch_size", vc.patch_size);
    vc.temporal_patch_size = try getU32(vo, "temporal_patch_size", vc.temporal_patch_size);
    vc.spatial_merge_size = try getU32(vo, "spatial_merge_size", vc.spatial_merge_size);
    vc.in_channels = try getU32(vo, "in_channels", vc.in_channels);
    vc.rms_norm_eps = @floatCast(try getF64(vo, "rms_norm_eps", vc.rms_norm_eps));
    vc.image_token_id = try getU32(root, "image_token_id", vc.image_token_id);
    vc.image_start_token_id = try getU32(root, "image_start_token_id", vc.image_start_token_id);
    vc.image_end_token_id = try getU32(root, "image_end_token_id", vc.image_end_token_id);
    if (vc.depth == 0 or vc.hidden_size == 0 or vc.num_heads == 0 or vc.intermediate_size == 0 or
        vc.out_hidden_size == 0 or vc.projection_intermediate_size == 0 or
        vc.patch_size == 0 or vc.temporal_patch_size == 0 or vc.spatial_merge_size == 0 or vc.in_channels == 0)
    {
        return error.UnsupportedGlmLoopShape;
    }
    if (vc.hidden_size % vc.num_heads != 0 or vc.headDim() == 0 or vc.headDim() > 64 or (vc.headDim() % 4) != 0) {
        return error.UnsupportedGlmLoopShape;
    }
    _ = try mulU32(vc.patch_size, vc.spatial_merge_size);
    const p2 = try mulU32(vc.patch_size, vc.patch_size);
    const ct = try mulU32(vc.in_channels, vc.temporal_patch_size);
    _ = try mulU32(ct, p2);
    const m2 = try mulU32(vc.spatial_merge_size, vc.spatial_merge_size);
    _ = try mulU32(vc.hidden_size, m2);
    if (proc_json) |pj| {
        const pdoc = std.json.parseFromSliceLeaky(std.json.Value, arena, pj, .{}) catch return error.BadConfig;
        if (pdoc == .object) if (pdoc.object.get("image_processor")) |ipv| if (ipv == .object) {
            const ip = ipv.object;
            vc.min_image_tokens = try getU32(ip, "min_image_tokens", vc.min_image_tokens);
            vc.max_image_tokens = try getU32(ip, "max_image_tokens", vc.max_image_tokens);
            if (ip.get("image_mean")) |mv| if (mv == .array and mv.array.items.len == 3) {
                for (0..3) |i| vc.mean[i] = @floatCast(switch (mv.array.items[i]) {
                    .float => |f| f,
                    .integer => |n| @as(f64, @floatFromInt(n)),
                    else => return error.BadConfig,
                });
            };
            if (ip.get("image_std")) |sv| if (sv == .array and sv.array.items.len == 3) {
                for (0..3) |i| vc.std_dev[i] = @floatCast(switch (sv.array.items[i]) {
                    .float => |f| f,
                    .integer => |n| @as(f64, @floatFromInt(n)),
                    else => return error.BadConfig,
                });
            };
        };
    }
    if (vc.min_image_tokens == 0 or vc.max_image_tokens == 0 or vc.min_image_tokens > vc.max_image_tokens) {
        return error.UnsupportedGlmLoopShape;
    }
    return vc;
}

pub fn parse(gpa: std.mem.Allocator, json_bytes: []const u8, proc_json: ?[]const u8) !Config {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena, json_bytes, .{}) catch return error.BadConfig;
    if (doc != .object) return error.BadConfig;
    const root = doc.object;
    const mt = root.get("model_type") orelse return error.NotGlmLoop;
    if (mt != .string) return error.NotGlmLoop;
    const is_mm = std.mem.eql(u8, mt.string, "glm_loop");
    const is_txt = std.mem.eql(u8, mt.string, "glm_loop_text");
    if (!is_mm and !is_txt) return error.NotGlmLoop;

    const text = if (is_mm) blk: {
        const tv = root.get("text_config") orelse return error.BadConfig;
        if (tv != .object) return error.BadConfig;
        break :blk tv.object;
    } else root;

    var c: Config = .{ .multimodal = is_mm };
    c.hidden = try getU32(text, "hidden_size", c.hidden);
    c.layers = try getU32(text, "num_hidden_layers", c.layers);
    c.vocab = try getU32(text, "vocab_size", c.vocab);
    c.eps = @floatCast(try getF64(text, "rms_norm_eps", c.eps));
    c.dense_layers = try getU32(text, "first_k_dense_replace", c.dense_layers);
    c.dense_inter = try getU32(text, "intermediate_size", c.dense_inter);
    c.experts = try getU32(text, "n_routed_experts", c.experts);
    c.shared_experts = try getU32(text, "n_shared_experts", c.shared_experts);
    c.topk = try getU32(text, "num_experts_per_tok", c.topk);
    c.moe_inter = try getU32(text, "moe_intermediate_size", c.moe_inter);
    c.routed_scale = @floatCast(try getF64(text, "routed_scaling_factor", c.routed_scale));
    c.heads = try getU32(text, "num_attention_heads", c.heads);
    c.nope = try getU32(text, "qk_nope_head_dim", c.nope);
    c.rope = try getU32(text, "qk_rope_head_dim", c.rope);
    c.v_dim = try getU32(text, "v_head_dim", c.v_dim);
    c.q_lora = try getU32(text, "q_lora_rank", c.q_lora);
    c.kv_lora = try getU32(text, "kv_lora_rank", c.kv_lora);
    c.i_heads = try getU32(text, "index_n_heads", c.i_heads);
    c.i_dim = try getU32(text, "index_head_dim", c.i_dim);
    c.i_topk = try getU32(text, "index_topk", c.i_topk);
    c.loop_prelude_layers = try getU32(text, "loop_prelude_layers", c.loop_prelude_layers);
    c.loop_layers = try getU32(text, "loop_layers", c.loop_layers);
    c.loop_cycles = try getU32(text, "loop_cycles", c.loop_cycles);
    c.loop_coda_layers = try getU32(text, "loop_coda_layers", c.loop_coda_layers);
    c.loop_swa_window = try getU32(text, "loop_swa_window", c.loop_swa_window);
    c.max_position_embeddings = try getU32(text, "max_position_embeddings", c.max_position_embeddings);
    c.mtp = try getU32(text, "num_nextn_predict_layers", c.mtp);
    c.quant = try parseQuant(root, text);

    if (text.get("rope_parameters")) |rpv| if (rpv == .object) {
        const rp = rpv.object;
        c.rope_theta = try getF64(rp, "rope_theta", c.rope_theta);
        if (rp.get("mrope_section")) |msv| {
            if (msv != .array or msv.array.items.len != 3) return error.UnsupportedRope;
            for (0..3) |i| {
                if (msv.array.items[i] != .integer) return error.UnsupportedRope;
                c.mrope_section[i] = std.math.cast(u32, msv.array.items[i].integer) orelse return error.UnsupportedRope;
            }
        }
    };

    if (root.get("eos_token_id") orelse text.get("eos_token_id")) |ev| {
        switch (ev) {
            .integer => |id| {
                c.eos[0] = std.math.cast(u32, id) orelse return error.BadConfig;
                c.eos_n = 1;
            },
            .array => |arr| {
                if (arr.items.len > c.eos.len) return error.UnsupportedGlmLoopShape;
                c.eos_n = 0;
                for (arr.items) |item| {
                    if (item != .integer) return error.BadConfig;
                    c.eos[c.eos_n] = std.math.cast(u32, item.integer) orelse return error.BadConfig;
                    c.eos_n += 1;
                }
            },
            else => return error.BadConfig,
        }
    }

    const total_phys = try addU32(c.layers, c.mtp);
    if (c.layers == 0 or total_phys > max_physical_layers) return error.TooManyLayers;
    if (c.dense_layers > c.layers) return error.UnsupportedGlmLoopShape;
    if (c.loop_layers == 0 or c.loop_cycles == 0 or c.loop_cycles > max_cycles) return error.UnsupportedGlmLoopShape;
    const pre_loop = try addU32(c.loop_prelude_layers, c.loop_layers);
    const phys_sum = try addU32(pre_loop, c.loop_coda_layers);
    if (phys_sum != c.layers) return error.UnsupportedGlmLoopShape;
    const loop_span = try mulU32(c.loop_layers, c.loop_cycles);
    const coda_slot = try addU32(c.loop_prelude_layers, loop_span);
    const eff_layers = try addU32(coda_slot, c.loop_coda_layers);
    if (eff_layers > max_effective_layers) return error.TooManyLayers;
    if (c.hidden == 0 or c.vocab == 0 or c.dense_inter == 0 or c.moe_inter == 0 or c.q_lora == 0 or
        c.heads == 0 or c.v_dim == 0 or c.loop_swa_window == 0 or c.max_position_embeddings == 0 or c.i_topk == 0)
    {
        return error.UnsupportedGlmLoopShape;
    }
    if (c.nope == 0 or c.nope > 256 or c.kv_lora == 0 or c.kv_lora > 512 or
        c.rope == 0 or c.rope > 64 or (c.rope % 2) != 0)
    {
        return error.UnsupportedGlmLoopShape;
    }
    if (c.experts == 0 or c.experts > max_experts or c.topk == 0 or c.topk > 16 or c.topk > c.experts) {
        return error.UnsupportedGlmLoopShape;
    }
    if (c.i_dim == 0 or c.i_dim > 128 or (c.i_dim & (c.i_dim - 1)) != 0 or c.i_heads == 0 or c.i_heads > 64) {
        return error.UnsupportedGlmLoopShape;
    }
    const qk_dim = try addU32(c.nope, c.rope);
    const nv_dim = try addU32(c.nope, c.v_dim);
    _ = try mulU32(c.heads, qk_dim);
    _ = try mulU32(c.heads, nv_dim);
    const hv = try mulU32(c.heads, c.v_dim);
    _ = try mulU32(c.heads, c.kv_lora);
    _ = try addU32(c.kv_lora, c.rope);
    _ = try mulU32(c.i_heads, c.i_dim);
    _ = try mulU32(c.moe_inter, @max(c.shared_experts, 1));
    if (c.quant == .mxfp8) {
        if ((c.hidden % 32) != 0 or (c.dense_inter % 32) != 0 or (c.moe_inter % 32) != 0 or
            (c.q_lora % 32) != 0 or (c.kv_lora % 32) != 0 or (hv % 32) != 0)
        {
            return error.UnsupportedGlmLoopShape;
        }
    }

    c.full_indexer = .empty;
    if (text.get("indexer_types")) |itv| {
        if (itv != .array or itv.array.items.len != c.layers) return error.BadConfig;
        for (itv.array.items, 0..) |item, idx| {
            if (item != .string) return error.BadConfig;
            if (std.mem.eql(u8, item.string, "full")) {
                c.full_indexer.set(idx);
            } else if (!std.mem.eql(u8, item.string, "shared")) {
                return error.BadConfig;
            }
        }
    } else {
        for (0..c.layers) |idx| c.full_indexer.set(idx);
    }
    _ = try c.indexAnchors();
    _ = try c.buildMropeAxisMap();
    c.vision = try parseVision(root, proc_json, arena);
    return c;
}

test "glm_loop config: parses layout, region boundaries, index anchors, and MRoPE axes" {
    const t = std.testing;
    const json =
        \\{
        \\  "model_type": "glm_loop",
        \\  "eos_token_id": [154820, 154827, 154829],
        \\  "text_config": {
        \\    "hidden_size": 32,
        \\    "intermediate_size": 64,
        \\    "moe_intermediate_size": 16,
        \\    "vocab_size": 64,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 4,
        \\    "q_lora_rank": 16,
        \\    "kv_lora_rank": 12,
        \\    "qk_rope_head_dim": 8,
        \\    "qk_nope_head_dim": 4,
        \\    "v_head_dim": 4,
        \\    "n_routed_experts": 4,
        \\    "n_shared_experts": 1,
        \\    "num_experts_per_tok": 2,
        \\    "first_k_dense_replace": 1,
        \\    "index_n_heads": 2,
        \\    "index_head_dim": 16,
        \\    "index_topk": 3,
        \\    "indexer_types": ["full", "full", "shared", "full"],
        \\    "loop_prelude_layers": 1,
        \\    "loop_layers": 2,
        \\    "loop_cycles": 2,
        \\    "loop_coda_layers": 1,
        \\    "loop_swa_window": 2,
        \\    "rope_parameters": {"rope_theta": 10000.0, "mrope_section": [1, 2, 1]}
        \\  }
        \\}
    ;
    const c = try parse(t.allocator, json, null);
    try t.expectEqual(QuantKind.bf16, c.quant);
    try t.expectEqual(@as(u32, 6), c.effectiveLayers());
    try t.expectEqual(@as(u32, 0), c.slotToPhysical(0));
    try t.expectEqual(@as(u32, 1), c.slotToPhysical(1));
    try t.expectEqual(@as(u32, 2), c.slotToPhysical(2));
    try t.expectEqual(@as(u32, 1), c.slotToPhysical(3));
    try t.expectEqual(@as(u32, 2), c.slotToPhysical(4));
    try t.expectEqual(@as(u32, 3), c.slotToPhysical(5));
    try t.expectEqual(@as(?u32, 0), c.regionBoundaryIndex(1));
    try t.expectEqual(@as(?u32, 1), c.regionBoundaryIndex(3));
    try t.expectEqual(@as(?u32, 2), c.regionBoundaryIndex(5));
    try t.expectEqual(@as(?u32, null), c.regionBoundaryIndex(0));
    try t.expectEqual(@as(?u32, null), c.regionBoundaryIndex(2));
    const anchors = try c.indexAnchors();
    try t.expectEqualSlices(u32, &.{ 0, 1, 1, 1, 1, 5 }, anchors[0..6]);
    const axes = try c.buildMropeAxisMap();
    try t.expectEqualSlices(u32, &.{ 0, 1, 2, 1 }, axes[0..4]);
}
