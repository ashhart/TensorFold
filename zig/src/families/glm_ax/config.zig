//! GLM-5.3's shape (model_type glm_moe_dsa) from an MLX pack's config.json: one Mac, one stored width.
const std = @import("std");

pub const max_layers = 96;
/// The longest context the family admits: the checkpoint's max_position_embeddings.
pub const max_context = 1048576;
/// The one stored width the family reads: MLX affine codes of `bits` over groups of `group` columns.
pub const bits = 4;
pub const group = 64;
/// The format name a glm_moe_dsa folder of this family is dispatched and advertised by.
pub const format = "mlx-q4g64";
/// The file that marks an EXLR8 pack: glm_dsa keeps opening those.
pub const exlr8_manifest = "manifests/exlr8-manifest-home.json";

pub const Config = struct {
    hidden: u32 = 6144,
    layers: u32 = 78,
    vocab: u32 = 154880,
    eps: f32 = 1e-5,
    dense_layers: u32 = 3,
    dense_inter: u32 = 12288,
    experts: u32 = 256,
    topk: u32 = 8,
    moe_inter: u32 = 2048,
    routed_scale: f32 = 2.5,
    heads: u32 = 64,
    nope: u32 = 192,
    rope: u32 = 64,
    v_dim: u32 = 256,
    q_lora: u32 = 2048,
    kv_lora: u32 = 512,
    rope_theta: f64 = 8e6,
    i_heads: u32 = 32,
    i_dim: u32 = 128,
    i_topk: u32 = 2048,
    /// 1 when the MTP head sits beside the pack and drafts are on (`headed`); the pack's own config says 0.
    mtp: u32 = 0,
    eos: [3]u32 = .{ 154820, 154827, 154829 },
    eos_n: u32 = 3,
    /// Layer i runs its own indexer when set; otherwise it reuses the last full layer's top-k.
    full: std.StaticBitSet(max_layers) = .empty,

    pub fn isMoe(c: *const Config, i: u32) bool {
        return i >= c.dense_layers;
    }
    pub fn qHead(c: *const Config) u32 {
        return c.nope + c.rope;
    }
    /// The full layer whose top-k layer i uses: itself when it has an indexer.
    pub fn indexFrom(c: *const Config, i: u32) u32 {
        var l = i;
        while (l > 0 and !c.full.isSet(l)) l -= 1;
        return l;
    }
};

pub const Error = error{ NotGlmMoeDsa, BadConfig, UnsupportedRope, UnsupportedGlmShape, NotMlxAffine, UnsupportedGlmQuantization };

fn int(o: std.json.ObjectMap, key: []const u8) Error!u32 {
    const v = o.get(key) orelse return error.BadConfig;
    if (v != .integer) return error.BadConfig;
    return std.math.cast(u32, v.integer) orelse error.BadConfig;
}

fn float(o: std.json.ObjectMap, key: []const u8) Error!f64 {
    return switch (o.get(key) orelse return error.BadConfig) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.BadConfig,
    };
}

fn text(o: std.json.ObjectMap, key: []const u8, default: []const u8) []const u8 {
    const v = o.get(key) orelse return default;
    return if (v == .string) v.string else "";
}

/// 1 when `key` is absent; the expert groups the kernels do not take are any other count.
fn one(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return true;
    return v == .integer and v.integer == 1;
}

fn sameWidth(o: std.json.ObjectMap) Error!void {
    if (o.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return error.NotMlxAffine;
    const b = o.get("bits") orelse return error.UnsupportedGlmQuantization;
    const g = o.get("group_size") orelse return error.UnsupportedGlmQuantization;
    if (b != .integer or g != .integer or b.integer != bits or g.integer != group) return error.UnsupportedGlmQuantization;
}

/// The config's `quantization` block and every module's own entry in it say affine 4-bit in groups of 64.
fn width(t: std.json.ObjectMap) Error!void {
    const q = t.get("quantization") orelse return error.NotMlxAffine;
    if (q != .object) return error.NotMlxAffine;
    try sameWidth(q.object);
    var it = q.object.iterator();
    while (it.next()) |e| if (e.value_ptr.* == .object) try sameWidth(e.value_ptr.object);
}

fn shape(t: std.json.ObjectMap) Error!Config {
    if (!std.mem.eql(u8, text(t, "model_type", ""), "glm_moe_dsa")) return error.NotGlmMoeDsa;
    var c: Config = .{
        .hidden = try int(t, "hidden_size"),
        .layers = try int(t, "num_hidden_layers"),
        .vocab = try int(t, "vocab_size"),
        .eps = @floatCast(try float(t, "rms_norm_eps")),
        .dense_layers = try int(t, "first_k_dense_replace"),
        .dense_inter = try int(t, "intermediate_size"),
        .experts = try int(t, "n_routed_experts"),
        .topk = try int(t, "num_experts_per_tok"),
        .moe_inter = try int(t, "moe_intermediate_size"),
        .routed_scale = @floatCast(try float(t, "routed_scaling_factor")),
        .heads = try int(t, "num_attention_heads"),
        .nope = try int(t, "qk_nope_head_dim"),
        .rope = try int(t, "qk_rope_head_dim"),
        .v_dim = try int(t, "v_head_dim"),
        .q_lora = try int(t, "q_lora_rank"),
        .kv_lora = try int(t, "kv_lora_rank"),
        .i_heads = try int(t, "index_n_heads"),
        .i_dim = try int(t, "index_head_dim"),
        .i_topk = try int(t, "index_topk"),
    };
    const rp = t.get("rope_parameters") orelse return error.BadConfig;
    if (rp != .object or !std.mem.eql(u8, text(rp.object, "rope_type", ""), "default")) return error.UnsupportedRope;
    c.rope_theta = try float(rp.object, "rope_theta");
    const kinds = t.get("indexer_types") orelse return error.BadConfig;
    if (kinds != .array or kinds.array.items.len != c.layers or c.layers == 0 or c.layers >= max_layers) return error.BadConfig;
    for (kinds.array.items, 0..) |v, i| {
        if (v != .string) return error.BadConfig;
        if (std.mem.eql(u8, v.string, "full")) c.full.set(i) else if (!std.mem.eql(u8, v.string, "shared")) return error.BadConfig;
    }
    if (!c.full.isSet(0) or c.dense_layers > c.layers or c.topk == 0 or c.topk > c.experts) return error.BadConfig;
    if (t.get("eos_token_id")) |v| {
        if (v != .array or v.array.items.len > c.eos.len) return error.BadConfig;
        c.eos_n = @intCast(v.array.items.len);
        for (v.array.items, c.eos[0..c.eos_n]) |e, *id| {
            if (e != .integer) return error.BadConfig;
            id.* = std.math.cast(u32, e.integer) orelse return error.BadConfig;
        }
    }
    const plain = one(t, "n_group") and one(t, "topk_group") and one(t, "n_shared_experts");
    const sigmoid = std.mem.eql(u8, text(t, "scoring_func", "sigmoid"), "sigmoid");
    const shaped = c.hidden == 6144 and c.kv_lora == 512 and c.rope == 64 and c.nope == 192 and c.v_dim == 256 and
        c.q_lora == 2048 and c.i_heads == 32 and c.i_dim == 128 and c.i_topk == 2048 and c.moe_inter == 2048;
    const packs = c.heads > 0 and c.vocab > 0 and c.experts > 0 and c.dense_inter > 0 and c.dense_inter % group == 0;
    if (!plain or !sigmoid or !shaped or !packs) return error.UnsupportedGlmShape;
    return c;
}

/// config.json of an MLX glm_moe_dsa pack: the shape the kernels take at the family's width; anything else is refused.
pub fn parse(gpa: std.mem.Allocator, json: []const u8) !Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfig;
    const c = try shape(parsed.value.object);
    try width(parsed.value.object);
    return c;
}

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    return parse(gpa, bytes);
}

/// `c` with the MTP head beside the pack (mtp.* tensors: one more layer, with its own indexer), or without one.
pub fn headed(c: Config, on: bool) error{BadConfig}!Config {
    if (c.layers + 1 > max_layers) return error.BadConfig;
    var out = c;
    out.mtp = @intFromBool(on);
    out.full.setValue(c.layers, on);
    return out;
}

/// Whether config.json carries MLX's `quantization` block: the mark of an MLX pack, whatever its width.
pub fn isMlx(gpa: std.mem.Allocator, json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const q = parsed.value.object.get("quantization") orelse return false;
    return q == .object;
}

/// Whether a glm_moe_dsa folder is this family's: an MLX pack with no EXLR8 manifest (glm_dsa keeps every other).
pub fn opens(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const manifest = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, exlr8_manifest }) catch return false;
    if (std.Io.Dir.cwd().access(io, manifest, .{})) |_| return false else |_| {}
    const path = std.fmt.bufPrint(&buf, "{s}/config.json", .{dir}) catch return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return false;
    defer gpa.free(bytes);
    return isMlx(gpa, bytes);
}
