//! Muse Glimmer 1.5 (30B NVFP4) configuration parser and geometry constants.
const std = @import("std");
const core = @import("core");

pub const max_layers = 64;

pub const Config = struct {
    hidden: usize = 6656,
    intermediate: usize = 19968,
    layers: usize = 52,
    heads: usize = 32,
    kv_heads: usize = 2,
    head_dim: usize = 128,
    vocab: usize = 202048,
    max_context: usize = 1048576,
    sliding_window: usize = 2048,
    rms_norm_eps: f32 = 1e-5,
    post_norm_eps: f32 = 1e-8,
    qk_scale_factor: f32 = 3.87,
    output_multiplier: f32 = 0.19611613513818404,
    final_logit_softcapping: f32 = 20.0,
    rope_theta: f64 = 500000.0,
    /// Per-layer flags: true = sliding window attention, false = full (global) attention.
    is_sliding: [max_layers]bool = @splat(false),
    /// Per-layer flags: true = apply NEOX RoPE, false = NoPE.
    use_rope: [max_layers]bool = @splat(false),
    /// Count of sliding-window layers and each layer's compact index in its KV group (sliding ring or full pool).
    swa_layers: usize = 0,
    kv_layer_idx: [max_layers]u16 = @splat(0),

    pub fn qWidth(c: Config) usize {
        return c.heads * c.head_dim;
    }

    pub fn kvWidth(c: Config) usize {
        return c.kv_heads * c.head_dim;
    }
};

fn obj(v: ?std.json.Value) !std.json.ObjectMap {
    const x = v orelse return error.BadMuseGlimmerConfig;
    return if (x == .object) x.object else error.BadMuseGlimmerConfig;
}

fn intVal(o: std.json.ObjectMap, key: []const u8) !usize {
    const v = o.get(key) orelse return error.BadMuseGlimmerConfig;
    if (v != .integer or v.integer < 0) return error.BadMuseGlimmerConfig;
    return @intCast(v.integer);
}

fn floatVal(o: std.json.ObjectMap, key: []const u8) !f64 {
    const v = o.get(key) orelse return error.BadMuseGlimmerConfig;
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => error.BadMuseGlimmerConfig,
    };
}

pub fn parse(gpa: std.mem.Allocator, raw: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    const root = try obj(parsed.value);

    // Accept either multimodal wrapper (with text_config) or standalone muse_glimmer_text.
    const text = if (root.get("text_config")) |tc| try obj(tc) else root;
    const mt = if (root.get("model_type")) |v| (if (v == .string) v.string else "") else "";
    if (!std.mem.eql(u8, mt, "muse_glimmer") and !std.mem.eql(u8, mt, "muse_glimmer_text"))
        return error.BadMuseGlimmerConfig;

    // Verify ModelOpt MIXED_PRECISION or NVFP4 quantization config.
    var why: core.modelopt.Why = .{};
    var recipes = core.modelopt.admitRecipes(gpa, raw, &why) catch {
        std.log.err("muse_glimmer: {s}", .{why.text()});
        return error.UnsupportedMuseGlimmerQuant;
    };
    defer recipes.deinit();

    var c: Config = .{
        .hidden = try intVal(text, "hidden_size"),
        .intermediate = try intVal(text, "intermediate_size"),
        .layers = try intVal(text, "num_hidden_layers"),
        .heads = try intVal(text, "num_attention_heads"),
        .kv_heads = try intVal(text, "num_key_value_heads"),
        .head_dim = try intVal(text, "head_dim"),
        .vocab = try intVal(text, "vocab_size"),
        .max_context = try intVal(text, "max_position_embeddings"),
        .sliding_window = try intVal(text, "sliding_window"),
        .rms_norm_eps = @floatCast(try floatVal(text, "rms_norm_eps")),
        .post_norm_eps = @floatCast(try floatVal(text, "post_norm_eps")),
        .qk_scale_factor = @floatCast(try floatVal(text, "qk_scale_factor")),
        .output_multiplier = @floatCast(try floatVal(text, "output_multiplier")),
        .final_logit_softcapping = @floatCast(try floatVal(text, "final_logit_softcapping")),
    };
    if (c.layers == 0 or c.layers > max_layers) return error.BadMuseGlimmerConfig;
    if (c.head_dim != 128 or c.hidden % 128 != 0 or c.intermediate % 128 != 0)
        return error.UnsupportedMuseGlimmerConfig;

    if (text.get("rope_parameters")) |rp| {
        const ro = try obj(rp);
        c.rope_theta = try floatVal(ro, "rope_theta");
    } else if (text.get("rope_theta")) |_| {
        c.rope_theta = try floatVal(text, "rope_theta");
    }

    const ltypes = text.get("layer_types") orelse return error.BadMuseGlimmerConfig;
    if (ltypes != .array or ltypes.array.items.len != c.layers) return error.BadMuseGlimmerConfig;
    var swa_n: usize = 0;
    var full_n: usize = 0;
    for (ltypes.array.items, 0..) |item, i| {
        if (item != .string) return error.BadMuseGlimmerConfig;
        if (std.mem.eql(u8, item.string, "sliding_attention")) {
            c.is_sliding[i] = true;
            c.kv_layer_idx[i] = @intCast(swa_n);
            swa_n += 1;
        } else if (std.mem.eql(u8, item.string, "full_attention")) {
            c.is_sliding[i] = false;
            c.kv_layer_idx[i] = @intCast(full_n);
            full_n += 1;
        } else return error.BadMuseGlimmerConfig;
    }
    c.swa_layers = swa_n;

    if (text.get("layer_rope_theta")) |lrt| {
        if (lrt != .array or lrt.array.items.len != c.layers) return error.BadMuseGlimmerConfig;
        for (lrt.array.items, 0..) |item, i| {
            const theta: f64 = switch (item) {
                .integer => |n| @floatFromInt(n),
                .float => |n| n,
                else => return error.BadMuseGlimmerConfig,
            };
            c.use_rope[i] = theta > 0.0;
        }
    } else {
        for (0..c.layers) |i| c.use_rope[i] = c.is_sliding[i];
    }

    return c;
}

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
    defer gpa.free(raw);
    return parse(gpa, raw);
}
