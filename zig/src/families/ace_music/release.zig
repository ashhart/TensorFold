//! ACE-Music-V1-Flash release folder layout, detection, and validated component configs.
const std = @import("std");

pub const model_id = "ace-music-v1-flash";
pub const model_type = "ace_music_v1_flash";
pub const max_context: u32 = 24576;
pub const sample_rate: u32 = 48000;
pub const frame_rate: u32 = 25;
pub const samples_per_frame: u32 = 1920;
pub const latent_channels: u32 = 128;

pub const LoopConfig = struct {
    prelude: u32 = 8,
    core: u32 = 8,
    coda: u32 = 8,
    default_depth: u32 = 2,
    orthoinj: bool = true,
    ortho_eps: f32 = 1e-6,

    pub fn logicalLayers(self: LoopConfig, depth: u32) u32 {
        return self.prelude + self.core * depth + self.coda;
    }

    pub fn physicalLayer(self: LoopConfig, visit: u32, depth: u32) u32 {
        if (visit < self.prelude) return visit;
        const core_end = self.prelude + self.core * depth;
        if (visit < core_end) return self.prelude + ((visit - self.prelude) % self.core);
        return self.prelude + self.core + (visit - core_end);
    }

    pub fn boundaryPass(self: LoopConfig, visit: u32, depth: u32) ?u32 {
        if (visit < self.prelude) return null;
        const rel = visit - self.prelude;
        if (rel >= self.core * depth) return null;
        if (rel % self.core != 0) return null;
        return rel / self.core;
    }
};

pub const TowerConfig = struct {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
    rms_norm_eps: f32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_conv_kernel_dim: u32,
    vocab_size: u32,
    is_full_attn: [24]bool,
};

pub const DrafterConfig = struct {
    num_hidden_layers: u32 = 5,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_attention_heads: u32 = 8,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 256,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000000.0,
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    markov_rank: u32 = 256,
    vocab_size: u32 = 280845,
    taps_by_depth: [3][5]u32 = .{
        .{ 1, 6, 15, 18, 21 },
        .{ 1, 6, 23, 26, 29 },
        .{ 1, 6, 31, 34, 37 },
    },

    pub fn taps(self: DrafterConfig, depth: u32) [5]u32 {
        const idx = std.math.clamp(depth, 1, 3) - 1;
        return self.taps_by_depth[idx];
    }
};

pub const DecoderConfig = struct {
    width: u32 = 128,
    latent_channels: u32 = 128,
    fft_size: u32 = 4096,
    hop_size: u32 = 480,
    samples_per_latent: u32 = 1920,
    chunk_frames: u32 = 128,
    chunk_overlap: u32 = 32,
};

pub const Release = struct {
    arena: std.heap.ArenaAllocator,
    root: []const u8,
    lm_dir: []const u8,
    lm_weights: []const u8,
    lm_tokenizer: []const u8,
    loop_weights: []const u8,
    loop_initial: ?[]const u8,
    drafter_dir: ?[]const u8,
    drafter_weights: ?[]const u8,
    dit_dir: []const u8,
    dit_weights: []const u8,
    dit_tokenizer: []const u8,
    decoder_dir: []const u8,
    decoder_weights: []const u8,
    lm: TowerConfig,
    loop: LoopConfig,
    drafter: ?DrafterConfig,
    dit_backbone: TowerConfig,
    dit_text: TowerConfig,
    dit_shift: f32,
    decoder: DecoderConfig,

    pub fn deinit(r: *Release) void {
        r.arena.deinit();
    }
};

fn readJson(a: std.mem.Allocator, io: std.Io, path: []const u8) !std.json.ObjectMap {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 22));
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    return if (doc == .object) doc.object else error.BadConfig;
}

fn reqU32(o: std.json.ObjectMap, key: []const u8) !u32 {
    const v = o.get(key) orelse return error.BadConfig;
    if (v != .integer or v.integer < 0) return error.BadConfig;
    return std.math.cast(u32, v.integer) orelse error.BadConfig;
}

fn optU32(o: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
    const v = o.get(key) orelse return fallback;
    if (v == .null) return fallback;
    if (v != .integer or v.integer < 0) return error.BadConfig;
    return std.math.cast(u32, v.integer) orelse error.BadConfig;
}

fn optF32(o: std.json.ObjectMap, key: []const u8, fallback: f32) !f32 {
    const v = o.get(key) orelse return fallback;
    return switch (v) {
        .null => fallback,
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => error.BadConfig,
    };
}

fn parseTower(o: std.json.ObjectMap, default_vocab: u32) !TowerConfig {
    const hidden = try reqU32(o, "hidden_size");
    const inter = try reqU32(o, "intermediate_size");
    const layers = try reqU32(o, "num_hidden_layers");
    if (layers != 24) return error.UnsupportedLayerCount;
    const heads = try reqU32(o, "num_attention_heads");
    const kv_heads = try reqU32(o, "num_key_value_heads");
    const head_dim = try reqU32(o, "head_dim");
    const lkh = try reqU32(o, "linear_num_key_heads");
    const lvh = try reqU32(o, "linear_num_value_heads");
    const lkd = try reqU32(o, "linear_key_head_dim");
    const lvd = try reqU32(o, "linear_value_head_dim");
    const conv_k = try reqU32(o, "linear_conv_kernel_dim");
    if (heads != 8 or kv_heads != 2 or head_dim != 256) return error.UnsupportedGeometry;
    if (lkh != 16 or lvh != 16 or lkd != 128 or lvd != 128 or conv_k != 4) return error.UnsupportedGeometry;
    var theta: f32 = 10000000.0;
    var partial: f32 = try optF32(o, "partial_rotary_factor", 0.25);
    if (o.get("rope_parameters")) |rp| if (rp == .object) {
        theta = try optF32(rp.object, "rope_theta", theta);
        partial = try optF32(rp.object, "partial_rotary_factor", partial);
    };
    const rot_raw: u32 = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * @as(f64, partial));
    const rot_dim = @max((rot_raw / 2) * 2, 2);
    var full: [24]bool = undefined;
    if (o.get("layer_types")) |lt| {
        if (lt != .array or lt.array.items.len != 24) return error.BadConfig;
        for (lt.array.items, 0..) |item, i| {
            if (item != .string) return error.BadConfig;
            full[i] = std.mem.eql(u8, item.string, "full_attention");
        }
    } else {
        for (&full, 0..) |*f, i| f.* = (i % 4 == 3);
    }
    return .{
        .hidden_size = hidden,
        .intermediate_size = inter,
        .num_hidden_layers = layers,
        .num_attention_heads = heads,
        .num_key_value_heads = kv_heads,
        .head_dim = head_dim,
        .rotary_dim = rot_dim,
        .rope_theta = theta,
        .rms_norm_eps = try optF32(o, "rms_norm_eps", 1e-6),
        .linear_num_key_heads = lkh,
        .linear_num_value_heads = lvh,
        .linear_key_head_dim = lkd,
        .linear_value_head_dim = lvd,
        .linear_conv_kernel_dim = conv_k,
        .vocab_size = try optU32(o, "vocab_size", default_vocab),
        .is_full_attn = full,
    };
}

fn parseLoop(o: std.json.ObjectMap) !LoopConfig {
    var lc: LoopConfig = .{};
    if (o.get("layout")) |lay| {
        if (lay != .array or lay.array.items.len != 3) return error.BadConfig;
        lc.prelude = try u32Val(lay.array.items[0]);
        lc.core = try u32Val(lay.array.items[1]);
        lc.coda = try u32Val(lay.array.items[2]);
        if (lc.prelude != 8 or lc.core != 8 or lc.coda != 8) return error.UnsupportedLoopLayout;
    }
    lc.default_depth = try optU32(o, "depth", 2);
    if (lc.default_depth < 1 or lc.default_depth > 3) return error.BadConfig;
    if (o.get("injection")) |inj| {
        if (inj != .string) return error.BadConfig;
        lc.orthoinj = std.mem.eql(u8, inj.string, "orthoinj");
    }
    lc.ortho_eps = try optF32(o, "ortho_eps", 1e-6);
    if (lc.orthoinj and (!std.math.isFinite(lc.ortho_eps) or lc.ortho_eps <= 0)) return error.BadConfig;
    return lc;
}

fn u32Val(v: std.json.Value) !u32 {
    if (v != .integer or v.integer < 0) return error.BadConfig;
    return std.math.cast(u32, v.integer) orelse error.BadConfig;
}

fn parseDrafter(o: std.json.ObjectMap) !DrafterConfig {
    var d: DrafterConfig = .{};
    d.num_hidden_layers = try optU32(o, "num_hidden_layers", 5);
    d.hidden_size = try optU32(o, "hidden_size", 2048);
    d.intermediate_size = try optU32(o, "intermediate_size", 6144);
    d.num_attention_heads = try optU32(o, "num_attention_heads", 8);
    d.num_key_value_heads = try optU32(o, "num_key_value_heads", 2);
    d.head_dim = try optU32(o, "head_dim", 256);
    d.rms_norm_eps = try optF32(o, "rms_norm_eps", 1e-6);
    d.block_size = try optU32(o, "block_size", 8);
    d.mask_token_id = try optU32(o, "mask_token_id", 248077);
    d.markov_rank = try optU32(o, "markov_rank", 256);
    d.vocab_size = try optU32(o, "vocab_size", 280845);
    if (o.get("rope_parameters")) |rp| if (rp == .object) {
        d.rope_theta = try optF32(rp.object, "rope_theta", 10000000.0);
    };
    if (d.num_hidden_layers != 5 or d.hidden_size != 2048 or d.head_dim != 256 or d.markov_rank != 256)
        return error.UnsupportedDrafter;
    if (o.get("target_layer_ids_by_depth")) |m| if (m == .object) {
        inline for (.{ "1", "2", "3" }, 0..) |k, di| {
            if (m.object.get(k)) |arr| {
                if (arr != .array or arr.array.items.len != 5) return error.BadConfig;
                for (arr.array.items, 0..) |item, ti| d.taps_by_depth[di][ti] = try u32Val(item);
            }
        }
    };
    return d;
}

/// Checks whether a root config.json JSON object identifies ACE-Music-V1-Flash.
pub fn matchesConfig(doc: std.json.Value) bool {
    if (doc != .object) return false;
    const m = doc.object.get("model") orelse return false;
    return m == .string and std.mem.eql(u8, m.string, model_id);
}

/// Returns true when `root` is an ACE-Music-V1-Flash release folder.
pub fn present(io: std.Io, root: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const p1 = std.fmt.bufPrint(&buf, "{s}/lm/loop/config.json", .{root}) catch return false;
    std.Io.Dir.cwd().access(io, p1, .{}) catch return false;
    const p2 = std.fmt.bufPrint(&buf, "{s}/dit/config.json", .{root}) catch return false;
    std.Io.Dir.cwd().access(io, p2, .{}) catch return false;
    const p3 = std.fmt.bufPrint(&buf, "{s}/decoder/config.json", .{root}) catch return false;
    std.Io.Dir.cwd().access(io, p3, .{}) catch return false;
    return true;
}

/// Where `root`'s primary tokenizer sits for server loading: `lm/tokenizer.json` for a release.
pub fn tokenizerAt(a: std.mem.Allocator, io: std.Io, root: []const u8) ![]const u8 {
    return if (present(io, root)) std.fs.path.join(a, &.{ root, "lm" }) else root;
}

fn accessOptional(io: std.Io, path: []const u8) ?[]const u8 {
    std.Io.Dir.cwd().access(io, path, .{}) catch return null;
    return path;
}

/// Opens and validates all component configs and file paths in an ACE-Music-V1-Flash directory.
pub fn open(gpa: std.mem.Allocator, io: std.Io, root: []const u8) !Release {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const lm_dir = try std.fs.path.join(a, &.{ root, "lm" });
    const dit_dir = try std.fs.path.join(a, &.{ root, "dit" });
    const dec_dir = try std.fs.path.join(a, &.{ root, "decoder" });
    const lm_weights = try std.fs.path.join(a, &.{ lm_dir, "model.safetensors" });
    const lm_tok = try std.fs.path.join(a, &.{ lm_dir, "tokenizer.json" });
    const loop_weights = try std.fs.path.join(a, &.{ lm_dir, "loop", "weights.safetensors" });
    const loop_init = try std.fs.path.join(a, &.{ lm_dir, "loop", "initial_state.safetensors" });
    const dit_weights = try std.fs.path.join(a, &.{ dit_dir, "weights.safetensors" });
    const dit_tok = try std.fs.path.join(a, &.{ dit_dir, "tokenizer", "tokenizer.json" });
    const dec_weights = try std.fs.path.join(a, &.{ dec_dir, "weights.safetensors" });
    for ([_][]const u8{ lm_weights, lm_tok, loop_weights, dit_weights, dit_tok, dec_weights }) |p|
        try std.Io.Dir.cwd().access(io, p, .{});
    const lm_doc = try readJson(a, io, try std.fs.path.join(a, &.{ lm_dir, "config.json" }));
    const lm_text = if (lm_doc.get("text_config")) |tc| (if (tc == .object) tc.object else return error.BadConfig) else lm_doc;
    const lm_cfg = try parseTower(lm_text, 280845);
    if (lm_cfg.hidden_size != 2048 or lm_cfg.intermediate_size != 6144) return error.UnsupportedGeometry;
    const loop_cfg = try parseLoop(try readJson(a, io, try std.fs.path.join(a, &.{ lm_dir, "loop", "config.json" })));
    const dit_doc = try readJson(a, io, try std.fs.path.join(a, &.{ dit_dir, "config.json" }));
    if ((try optU32(dit_doc, "patch_size", 1)) != 1) return error.UnsupportedPatchSize;
    const tower_obj = (dit_doc.get("tower") orelse return error.BadConfig);
    const text_obj = (dit_doc.get("text_tower") orelse return error.BadConfig);
    if (tower_obj != .object or text_obj != .object) return error.BadConfig;
    const dit_backbone = try parseTower(tower_obj.object, 0);
    const dit_text = try parseTower(text_obj.object, 248320);
    if (dit_backbone.hidden_size != 2048 or dit_backbone.intermediate_size != 6144) return error.UnsupportedGeometry;
    if (dit_text.hidden_size != 1024 or dit_text.intermediate_size != 3584) return error.UnsupportedGeometry;
    var shift: f32 = 1.0;
    if (dit_doc.get("sampler")) |s| if (s == .object) {
        shift = try optF32(s.object, "shift", 1.0);
    };
    const dec_doc = try readJson(a, io, try std.fs.path.join(a, &.{ dec_dir, "config.json" }));
    const dec_cfg: DecoderConfig = .{
        .width = try optU32(dec_doc, "width", 128),
        .latent_channels = try optU32(dec_doc, "latent_channels", 128),
        .fft_size = try optU32(dec_doc, "fft_size", 4096),
        .hop_size = try optU32(dec_doc, "hop_size", 480),
        .samples_per_latent = try optU32(dec_doc, "samples_per_latent", 1920),
        .chunk_frames = try optU32(dec_doc, "chunk_frames", 128),
        .chunk_overlap = try optU32(dec_doc, "chunk_overlap", 32),
    };
    if (dec_cfg.width != 128 or dec_cfg.latent_channels != 128 or dec_cfg.fft_size != 4096 or dec_cfg.hop_size != 480)
        return error.UnsupportedDecoder;
    const dr_dir = try std.fs.path.join(a, &.{ root, "drafter" });
    const dr_w = try std.fs.path.join(a, &.{ dr_dir, "model.safetensors" });
    const dr_c = try std.fs.path.join(a, &.{ dr_dir, "config.json" });
    const has_dr = accessOptional(io, dr_w) != null and accessOptional(io, dr_c) != null;
    const dr_cfg: ?DrafterConfig = if (has_dr) try parseDrafter(try readJson(a, io, dr_c)) else null;
    return .{
        .arena = arena,
        .root = try a.dupe(u8, root),
        .lm_dir = lm_dir,
        .lm_weights = lm_weights,
        .lm_tokenizer = lm_tok,
        .loop_weights = loop_weights,
        .loop_initial = accessOptional(io, loop_init),
        .drafter_dir = if (has_dr) dr_dir else null,
        .drafter_weights = if (has_dr) dr_w else null,
        .dit_dir = dit_dir,
        .dit_weights = dit_weights,
        .dit_tokenizer = dit_tok,
        .decoder_dir = dec_dir,
        .decoder_weights = dec_weights,
        .lm = lm_cfg,
        .loop = loop_cfg,
        .drafter = dr_cfg,
        .dit_backbone = dit_backbone,
        .dit_text = dit_text,
        .dit_shift = shift,
        .decoder = dec_cfg,
    };
}

test "loop schedule maps 24 physical layers across depths 1, 2 and 3" {
    const lc: LoopConfig = .{};
    try std.testing.expectEqual(@as(u32, 24), lc.logicalLayers(1));
    try std.testing.expectEqual(@as(u32, 32), lc.logicalLayers(2));
    try std.testing.expectEqual(@as(u32, 40), lc.logicalLayers(3));
    try std.testing.expectEqual(@as(u32, 7), lc.physicalLayer(7, 2));
    try std.testing.expectEqual(@as(u32, 8), lc.physicalLayer(8, 2));
    try std.testing.expectEqual(@as(u32, 8), lc.physicalLayer(16, 2));
    try std.testing.expectEqual(@as(u32, 16), lc.physicalLayer(24, 2));
    try std.testing.expectEqual(@as(u32, 23), lc.physicalLayer(31, 2));
    try std.testing.expectEqual(@as(?u32, null), lc.boundaryPass(7, 2));
    try std.testing.expectEqual(@as(?u32, 0), lc.boundaryPass(8, 2));
    try std.testing.expectEqual(@as(?u32, 1), lc.boundaryPass(16, 2));
    try std.testing.expectEqual(@as(?u32, null), lc.boundaryPass(24, 2));
}
