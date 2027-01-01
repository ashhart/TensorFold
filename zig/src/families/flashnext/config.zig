//! FlashNext text dimensions and quantization declarations are checked before weight or cache allocation.
const std = @import("std");
const affine = @import("spec.zig");
const rope_config = @import("rope_config");
const agnes_config = @import("agnes.zig");
const checkpoint_config = @import("checkpoint_config");

pub const Kind = enum { linear_attention, sparse_attention };
pub const Gate = enum { sigmoid, silu };
/// Checkpoint quantization family: MLX group affine (all backends), HF ModelOpt NVFP4 (HIP), or EXL3 (HIP).
pub const QuantFormat = enum { mlx, modelopt_nvfp4, exl3 };
pub const max_layers = 512;
pub const Mtp = struct { layers: usize = 0, kinds: [16]Kind = @splat(.sparse_attention), hybrid: bool = false, dedicated_embeddings: bool = false, source_layer: ?usize = null, rope_theta: f64 = 10_000_000 };

pub const Config = struct {
    parsed: std.json.Parsed(std.json.Value),
    text: std.json.ObjectMap,
    quant: std.json.ObjectMap,
    hidden: usize,
    vocab: usize,
    max_pos: usize,
    layers: usize,
    kinds: [max_layers]Kind = undefined,
    eps: f32,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    yarn: usize = 0, // the YaRN factor the config asks for at every length; 0 is plain RoPE
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    conv: usize,
    gate: Gate,
    experts: usize,
    topk: usize,
    expert_width: usize,
    shared_width: usize,
    hc_count: usize,
    hc_lowrank: usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    index_budget: usize,
    index_ratio: usize,
    ple: [max_layers]bool = @splat(false),
    ple_count: usize = 0,
    ple_dim: usize,
    ple_conv: usize,
    ngram: usize,
    ngram_heads: usize,
    ngram_vocab: usize,
    ngram_divisor: usize,
    ngram_shards: usize,
    seed: u64,
    mtp: Mtp,
    mrope_interleaved: bool,
    mrope_section: [3]usize,
    eos: [16]u32 = @splat(0),
    eos_count: usize = 0,
    global_affine: affine.Spec,
    quant_format: QuantFormat = .mlx,
    /// A widths.Widths set by a tensor reader; widths.quantization reads it, so this file imports no core.
    widths: ?*const anyopaque = null,

    pub fn deinit(c: *Config) void {
        c.parsed.deinit();
        c.* = undefined;
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) !Config {
        return readWith(gpa, io, directory, false);
    }

    /// Reads `config.json` allowing HIP-supported ModelOpt NVFP4 quantization configs in addition to MLX affine.
    pub fn readHip(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) !Config {
        return readWith(gpa, io, directory, true);
    }

    fn readWith(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, allow_modelopt: bool) !Config {
        const path = try std.fs.path.join(gpa, &.{ directory, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(bytes);
        return parseWith(gpa, bytes, allow_modelopt);
    }

    pub fn wide(c: *const Config) !usize {
        return std.math.mul(usize, c.hidden, c.hc_count);
    }

    pub fn keyWidth(c: *const Config) !usize {
        return std.math.mul(usize, c.key_heads, c.key_dim);
    }

    pub fn valueWidth(c: *const Config) !usize {
        return std.math.mul(usize, c.value_heads, c.value_dim);
    }

    pub fn convWidth(c: *const Config) !usize {
        return std.math.add(usize, try std.math.mul(usize, 2, try c.keyWidth()), try c.valueWidth());
    }

    pub fn ngramHeadCount(c: *const Config) !usize {
        return std.math.mul(usize, c.ngram - 1, c.ngram_heads);
    }

    pub fn kind(c: *const Config, i: usize) !Kind {
        if (i >= c.layers) return error.LayerOutOfBounds;
        return c.kinds[i];
    }

    /// The config's own width for `path`, keys spelled by `canonical` (core/quant/keys.zig): this file imports no core.
    pub fn declared(c: *const Config, path: []const u8, canonical: *const fn ([]const u8) []const u8) !?affine.Spec {
        const wanted = canonical(path);
        var found = false;
        var answer: ?affine.Spec = c.global_affine;
        var it = c.quant.iterator();
        while (it.next()) |item| {
            if (!std.mem.eql(u8, canonical(item.key_ptr.*), wanted)) continue;
            const candidate: ?affine.Spec = switch (item.value_ptr.*) {
                .bool => |enabled| if (enabled) c.global_affine else null,
                .object => |value| if (value.count() == 0) null else try spec(value, 4),
                else => return error.InvalidAffineOverride,
            };
            if (found and !same(answer, candidate)) return error.ConflictingAffineAlias;
            answer = candidate;
            found = true;
        }
        return answer;
    }
};

fn same(a: ?affine.Spec, b: ?affine.Spec) bool {
    if (a == null or b == null) return a == null and b == null;
    return a.?.bits == b.?.bits and a.?.group == b.?.group;
}

fn object(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.InvalidFlashConfig;
}

pub fn integer(v: std.json.Value) !usize {
    if (v != .integer or v.integer < 0) return error.InvalidFlashInteger;
    return std.math.cast(usize, v.integer) orelse error.InvalidFlashInteger;
}

fn required(o: std.json.ObjectMap, name: []const u8) !usize {
    const value = try integer(o.get(name) orelse return error.MissingFlashField);
    if (value == 0) return error.InvalidFlashInteger;
    return value;
}

fn optional(o: std.json.ObjectMap, name: []const u8, default: usize) !usize {
    return if (o.get(name)) |v| try integer(v) else default;
}

pub fn number(v: std.json.Value) !f64 {
    const value: f64 = switch (v) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        else => return error.InvalidFlashNumber,
    };
    if (!std.math.isFinite(value)) return error.InvalidFlashNumber;
    return value;
}

fn boolean(o: std.json.ObjectMap, name: []const u8, fallback: bool) !bool {
    const v = o.get(name) orelse return fallback;
    return if (v == .bool) v.bool else error.InvalidFlashFlag;
}

fn mtpConfig(text: std.json.ObjectMap) !Mtp {
    const o = if (text.get("mtp")) |v| if (v == .null) std.json.ObjectMap.empty else try object(v) else std.json.ObjectMap.empty;
    var m = Mtp{
        .layers = try optional(o, "num_hidden_layers", try optional(text, "mtp_num_hidden_layers", 0)),
        .hybrid = try boolean(o, "hybrid", false),
        .dedicated_embeddings = try boolean(text, "mtp_use_dedicated_embeddings", false),
        .rope_theta = try number(o.get("rope_theta") orelse .{ .float = 10_000_000 }),
    };
    if (m.layers > m.kinds.len or m.rope_theta <= 0) return error.InvalidFlashMtp;
    if (o.get("mtp_use_hidden_state_from_layer")) |v| {
        if (v != .null) m.source_layer = try integer(v);
    }
    if (m.layers > 0) {
        const types = o.get("layer_types") orelse return error.InvalidFlashMtp;
        if (types != .array or types.array.items.len != m.layers) return error.InvalidFlashMtp;
        for (types.array.items, 0..) |v, i| {
            if (v != .string) return error.InvalidFlashMtp;
            m.kinds[i] = if (std.mem.eql(u8, v.string, "linear_attention")) .linear_attention else if (std.mem.eql(u8, v.string, "full_attention") or std.mem.eql(u8, v.string, "sparse_attention")) .sparse_attention else return error.InvalidFlashMtp;
        }
    }
    return m;
}

fn spec(o: std.json.ObjectMap, default_bits: ?usize) !affine.Spec {
    const bits = if (o.get("bits")) |v| try integer(v) else default_bits orelse return error.MissingAffineBits;
    if (o.get("mode")) |v| if (v != .null and (v != .string or (v.string.len > 0 and !std.mem.eql(u8, v.string, "affine")))) return error.UnsupportedAffineMode;
    return affine.Spec.init(bits, try optional(o, "group_size", 64));
}

fn quantBlock(root: std.json.ObjectMap, text: std.json.ObjectMap) !std.json.ObjectMap {
    for ([_]std.json.ObjectMap{ root, text }) |source| for ([_][]const u8{ "quantization", "quantization_config" }) |key| {
        if (source.get(key)) |v| if (v == .object and v.object.count() > 0) return v.object;
    };
    return error.MissingAffineConfig;
}

fn isVisualTarget(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.");
}

fn isTextExpertTarget(name: []const u8) bool {
    return !isVisualTarget(name) and (std.mem.endsWith(u8, name, ".mlp.experts") or std.mem.indexOf(u8, name, ".mlp.experts.") != null);
}

fn isTextPleTarget(name: []const u8) bool {
    return !isVisualTarget(name) and std.mem.indexOf(u8, name, "ngram_embedding") != null;
}

fn isWeightKind(w: std.json.ObjectMap, want_bits: i64, want_group: ?i64) bool {
    const bits = w.get("num_bits") orelse return false;
    const ty = w.get("type") orelse return false;
    if (bits != .integer or bits.integer != want_bits or ty != .string or !std.mem.eql(u8, ty.string, "float")) return false;
    if (want_group) |g| {
        const gs = w.get("group_size") orelse return false;
        if (gs != .integer or gs.integer != g) return false;
    }
    return true;
}

fn isModeloptNvfp4(quant: std.json.ObjectMap) bool {
    const method = quant.get("quant_method") orelse return false;
    if (method != .string or !std.mem.eql(u8, method.string, "modelopt")) return false;
    if (quant.get("quant_algo")) |algo| {
        if (algo != .string or (!std.mem.eql(u8, algo.string, "MIXED_PRECISION") and !std.mem.eql(u8, algo.string, "NVFP4")))
            return false;
    }
    const groups = quant.get("config_groups") orelse return false;
    if (groups != .object) return false;
    var has_text_nvfp4 = false;
    var it = groups.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .object) return false;
        const w = entry.value_ptr.object.get("weights") orelse return false;
        const targets = entry.value_ptr.object.get("targets") orelse return false;
        if (w != .object or targets != .array) return false;
        const nv4 = isWeightKind(w.object, 4, 16);
        const fp8 = isWeightKind(w.object, 8, null);
        for (targets.array.items) |tv| {
            if (tv != .string) return false;
            if (isVisualTarget(tv.string)) continue;
            if (nv4 and isTextExpertTarget(tv.string)) {
                has_text_nvfp4 = true;
            } else if (fp8 and isTextPleTarget(tv.string)) {
                continue;
            } else return false;
        }
    }
    if (!has_text_nvfp4) return false;
    if (quant.get("quantized_layers")) |ql| {
        if (ql != .object) return false;
        var seen_nvfp4 = false;
        var qit = ql.object.iterator();
        while (qit.next()) |entry| {
            if (isVisualTarget(entry.key_ptr.*)) continue;
            if (entry.value_ptr.* != .object) return false;
            const algo = entry.value_ptr.object.get("quant_algo") orelse return false;
            if (algo != .string) return false;
            if (isTextExpertTarget(entry.key_ptr.*) and std.mem.eql(u8, algo.string, "NVFP4")) {
                if (entry.value_ptr.object.get("group_size")) |gs| if (gs != .integer or gs.integer != 16) return false;
                seen_nvfp4 = true;
            } else if (isTextPleTarget(entry.key_ptr.*) and std.mem.eql(u8, algo.string, "FP8")) {
                continue;
            } else return false;
        }
        if (!seen_nvfp4) return false;
    }
    return true;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    return parseWith(gpa, bytes, false);
}

/// Parses `config.json` allowing HIP-supported ModelOpt NVFP4 and EXL3 configs in addition to MLX affine.
pub fn parseHip(gpa: std.mem.Allocator, bytes: []const u8) !Config {
    return parseWith(gpa, bytes, true);
}

fn isExl3(quant: std.json.ObjectMap) bool {
    const method = quant.get("quant_method") orelse return false;
    return method == .string and std.mem.eql(u8, method.string, "exl3");
}

fn parseWith(gpa: std.mem.Allocator, bytes: []const u8, allow_hip: bool) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    errdefer parsed.deinit();
    const root = try object(parsed.value);
    const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
    const tag = root.get("model_type") orelse text.get("model_type") orelse return error.MissingFlashField;
    if (tag != .string) return error.NotFlashNext;
    // transformers' qwen4_moe is qwen4_exp renamed: the same classes and weight names
    if (!std.mem.eql(u8, checkpoint_config.canonicalModelType(tag.string), "qwen4_exp")) return error.NotFlashNext;
    const quant = try quantBlock(root, text);
    const modelopt = allow_hip and isModeloptNvfp4(quant);
    const exl3 = allow_hip and isExl3(quant);
    if (!modelopt and !exl3) {
        if (quant.get("quant_method")) |v| if (v != .null and (v != .string or (!std.mem.eql(u8, v.string, "mlx") and !std.mem.eql(u8, v.string, "affine")))) return error.UnsupportedAffineMode;
    }
    const rope = (rope_config.params(text) catch return error.InvalidFlashConfig) orelse std.json.ObjectMap.empty;
    // `--context` sets Metal's YaRN factor, never the config
    const agnes = agnes_config.is(tag.string);
    if (agnes and allow_hip) {
        std.log.warn("Flash Next HIP does not serve Agnes 3.1 Pro; it runs on Metal", .{});
        return error.NotFlashNext;
    }
    const yarn: usize = if (agnes and agnes_config.yarn(text, rope)) 4 else 0;
    if (yarn == 0) if (rope_config.scaled(text, rope)) |key| {
        std.log.warn("Flash Next config.json: {s} asks for scaled RoPE (YaRN); this reader runs {s}", .{ key, if (agnes) "Agnes 3.1 Pro's own YaRN x4 only" else "plain RoPE" });
        return error.UnsupportedFlashRope;
    };
    const hidden = try required(text, "hidden_size");
    const heads = try required(text, "num_attention_heads");
    const head_dim = if (text.get("head_dim")) |v| if (v == .null or (v == .integer and v.integer == 0)) hidden / heads else try integer(v) else hidden / heads;
    const partial = try number(rope_config.pick(rope, text, "partial_rotary_factor", .both) orelse .{ .float = 0.25 });
    if (partial < 0 or partial > 1 or head_dim == 0) return error.UnsupportedFlashRope;
    const gate: std.json.Value = text.get("output_gate_type") orelse .{ .string = "sigmoid" };
    if (gate != .string) return error.UnsupportedFlashGate;
    var c = Config{
        .parsed = parsed,
        .text = text,
        .quant = quant,
        .hidden = hidden,
        .heads = heads,
        .vocab = try required(text, "vocab_size"),
        .max_pos = try optional(text, "max_position_embeddings", 262_144),
        .layers = try required(text, "num_hidden_layers"),
        .eps = @floatCast(try number(text.get("rms_norm_eps") orelse return error.MissingFlashField)),
        .kv_heads = try required(text, "num_key_value_heads"),
        .head_dim = head_dim,
        .rotary_dim = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * partial),
        .rope_theta = try number(rope_config.pick(rope, text, "rope_theta", .params) orelse .{ .float = 10_000_000 }),
        .yarn = yarn,
        .key_heads = try required(text, "linear_num_key_heads"),
        .value_heads = try required(text, "linear_num_value_heads"),
        .key_dim = try required(text, "linear_key_head_dim"),
        .value_dim = try required(text, "linear_value_head_dim"),
        .conv = try required(text, "linear_conv_kernel_dim"),
        .gate = std.meta.stringToEnum(Gate, gate.string) orelse return error.UnsupportedFlashGate,
        .experts = try required(text, "num_experts"),
        .topk = try required(text, "num_experts_per_tok"),
        .expert_width = try required(text, "moe_intermediate_size"),
        .shared_width = try required(text, "shared_expert_intermediate_size"),
        .hc_count = try optional(text, "hc_count", 4),
        .hc_lowrank = try optional(text, "hc_lowrank", 320),
        .index_heads = try optional(text, "indexer_n_heads", 4),
        .index_kv_heads = try optional(text, "indexer_kv_heads", 1),
        .index_dim = try optional(text, "indexer_head_dim", 128),
        .index_budget = try optional(text, "indexer_budget", 2048),
        .index_ratio = try optional(text, "indexer_compress_ratio", 4),
        .ple_dim = try optional(text, "ple_embed_dim", hidden),
        .ple_conv = try optional(text, "ple_conv_kernel_size", 4),
        .ngram = try optional(text, "ngram_size", 3),
        .ngram_heads = try optional(text, "heads_per_ngram", 8),
        .ngram_vocab = try optional(text, "ngram_vocab_size_base", 20_000_000),
        .ngram_divisor = try optional(text, "make_ngram_vocab_size_divisible_by", 128),
        .ngram_shards = try optional(text, "split_ngram_parts", 128),
        .seed = try optional(text, "seed", 1234),
        .mtp = if (agnes) .{} else try mtpConfig(text), // Agnes declares a head its checkpoint does not ship
        .mrope_interleaved = try boolean(rope, "mrope_interleaved", true),
        .mrope_section = .{ 11, 11, 10 },
        .global_affine = if (modelopt) .{ .bits = 4, .group = 16 } else if (exl3) try affine.Spec.init(4, 32) else try spec(quant, null),
        .quant_format = if (modelopt) .modelopt_nvfp4 else if (exl3) .exl3 else .mlx,
    };
    if (c.max_pos == 0) return error.InvalidFlashShape;
    if (c.layers > max_layers or c.heads % c.kv_heads != 0 or c.value_heads % c.key_heads != 0 or c.topk > c.experts) return error.InvalidFlashShape;
    if (c.conv < 2 or c.hc_count == 0 or c.hc_lowrank == 0 or c.index_ratio == 0 or c.index_heads == 0 or c.index_kv_heads == 0 or c.index_heads % c.index_kv_heads != 0 or c.index_dim == 0 or c.index_budget == 0 or c.index_budget % c.index_ratio != 0) return error.InvalidFlashShape;
    if (c.mtp.source_layer) |i| if (i >= c.layers) return error.InvalidFlashMtp;
    if (rope.get("mrope_section")) |v| {
        if (v != .array or v.array.items.len != 3) return error.UnsupportedFlashRope;
        for (v.array.items, 0..) |section, i| c.mrope_section[i] = try integer(section);
    }
    const sections = try std.math.add(usize, try std.math.add(usize, c.mrope_section[0], c.mrope_section[1]), c.mrope_section[2]);
    if (c.rotary_dim > 0 and try std.math.mul(usize, sections, 2) != c.rotary_dim and rope.get("mrope_section") != null) return error.UnsupportedFlashRope;
    if (c.eps <= 0 or !std.math.isFinite(c.eps) or c.rope_theta <= 0 or c.rotary_dim % 2 != 0 or c.rotary_dim > c.head_dim or c.rotary_dim > c.index_dim) return error.UnsupportedFlashRope;
    if (c.ngram < 2 or c.ngram_heads == 0 or c.ngram_vocab == 0 or c.ngram_divisor == 0 or c.ngram_shards == 0 or c.ple_conv < 2) return error.InvalidFlashNgram;
    const table_heads = try c.ngramHeadCount();
    if (c.ple_dim == 0 or c.ple_dim % table_heads != 0) return error.InvalidFlashNgram;
    _ = try c.wide();
    _ = try c.convWidth();
    const kinds = text.get("layer_types") orelse return error.MissingFlashField;
    if (kinds != .array or kinds.array.items.len != c.layers) return error.InvalidFlashLayers;
    for (kinds.array.items, 0..) |v, i| {
        if (v != .string) return error.InvalidFlashLayers;
        c.kinds[i] = agnes_config.layerKind(v.string, agnes) orelse return error.InvalidFlashLayers;
    }
    if (text.get("ple_layer_ids")) |v| if (v != .null) {
        if (v != .array) return error.InvalidFlashNgram;
        for (v.array.items) |item| {
            const index = try integer(item);
            if (index == 0 or index > c.layers) return error.InvalidFlashNgram;
            if (!c.ple[index - 1]) c.ple_count += 1;
            c.ple[index - 1] = true;
        }
    };
    if (root.get("eos_token_id") orelse text.get("eos_token_id")) |v| if (v != .null) {
        const ids = if (v == .array) v.array.items else &.{v};
        if (ids.len > c.eos.len) return error.InvalidFlashEos;
        for (ids) |id| {
            const value = try integer(id);
            if (value >= c.vocab or value > std.math.maxInt(u32)) return error.InvalidFlashEos;
            c.eos[c.eos_count] = @intCast(value);
            c.eos_count += 1;
        }
    };
    return c;
}

/// The served PLE reference is eos, 16 prime table sizes with offsets, and 3 hash multipliers.
pub const PleRef = struct { eos: i64, multipliers: [3]i64, sizes: [16]i64, offsets: [16]i64 };

const mask64: u64 = (1 << 64) - 1;
const golden: u64 = 0x9E3779B97F4A7C15;
const mix1: u64 = 0xBF58476D1CE4E5B9;
const mix2: u64 = 0x94D049BB133111EB;
const prime_gap: u64 = 10007;

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% mix1;
    v = (v ^ (v >> 27)) *% mix2;
    return v ^ (v >> 31);
}

fn isPrime(value: u64) bool {
    if (value < 2) return false;
    if (value % 2 == 0) return value == 2;
    var divisor: u64 = 3;
    while (divisor * divisor <= value) : (divisor += 2) {
        if (value % divisor == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u64) u64 {
    var prime = start;
    var left = count;
    while (left > 0) {
        prime += 1;
        while (!isPrime(prime)) prime += 1;
        left -= 1;
    }
    return prime;
}

/// PLE reference derived from the config: 16 prime table sizes with offsets, and the seed-splitmix multipliers.
pub fn pleRef(c: *const Config) !PleRef {
    const heads = try c.ngramHeadCount();
    if (heads != 16 or c.ngram != 3) return error.UnsupportedFlashPleRef; // the engine's arrays are 16 and 3
    var sizes: [16]i64 = undefined;
    var offsets: [16]i64 = undefined;
    var total: u64 = 0;
    for (0..16) |head| {
        const size = nthPrimeAfter(c.ngram_vocab - 1, head + 1);
        sizes[head] = @intCast(size);
        offsets[head] = @intCast(total);
        total += size;
    }
    const half = @max(1, ((@as(u64, 1) << 63) - 1) / @max(c.vocab, 1) / 2);
    var multipliers: [3]i64 = undefined;
    for (0..3) |i| {
        multipliers[i] = @intCast(2 * (splitmix64(c.seed +% golden *% (i + 1)) % half) + 1);
    }
    // the PLE layer's eos is the text config's eos_token_id (model_layers.py), not the root generation one
    const eos: i64 = blk: {
        const v = c.text.get("eos_token_id") orelse break :blk 0;
        if (v == .array) {
            if (v.array.items.len == 0) break :blk 0;
            break :blk @intCast(try integer(v.array.items[0]));
        }
        if (v == .integer) break :blk @intCast(try integer(v));
        break :blk 0;
    };
    return .{ .eos = eos, .multipliers = multipliers, .sizes = sizes, .offsets = offsets };
}

test "qwen4_moe: transformers' official name for qwen4_exp parses to the same Config; other names stay refused" {
    const a = std.testing.allocator;
    const fixture = @embedFile("fixtures/config.json");
    // qwen4_exp -> qwen4_moe also turns text_config's qwen4_exp_text into qwen4_moe_text
    const renamed = try std.mem.replaceOwned(u8, a, fixture, "qwen4_exp", "qwen4_moe");
    defer a.free(renamed);
    try std.testing.expect(std.mem.indexOf(u8, renamed, "\"model_type\": \"qwen4_moe_text\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, renamed, "qwen4_exp") == null);
    var want = try parse(a, fixture);
    defer want.deinit();
    var got = try parse(a, renamed);
    defer got.deinit();
    inline for (@typeInfo(Config).@"struct".field_names) |name| {
        // the JSON handles and the reader-set widths pointer are not values; kinds is compared up to layers below
        comptime var skip = false;
        inline for (.{ "parsed", "text", "quant", "kinds", "widths" }) |n| {
            skip = skip or comptime std.mem.eql(u8, name, n);
        }
        if (!skip) try std.testing.expectEqualDeep(@field(want, name), @field(got, name));
    }
    try std.testing.expectEqualSlices(Kind, want.kinds[0..want.layers], got.kinds[0..got.layers]);
    const other = try std.mem.replaceOwned(u8, a, fixture, "\"qwen4_exp\"", "\"qwen4_moe_draft\"");
    defer a.free(other);
    try std.testing.expectError(error.NotFlashNext, parse(a, other));
}

test "qwen4_moe 35B-A3B root-level config with group-64 MLX quantization parses every dimension" {
    const a = std.testing.allocator;
    const cfg_35b =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "hidden_size": 2048,
        \\  "num_hidden_layers": 40,
        \\  "layer_types": [
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention",
        \\    "linear_attention","linear_attention","linear_attention","full_attention"
        \\  ],
        \\  "rms_norm_eps": 1e-06,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 256,
        \\  "linear_num_key_heads": 16,
        \\  "linear_num_value_heads": 32,
        \\  "linear_key_head_dim": 128,
        \\  "linear_value_head_dim": 128,
        \\  "linear_conv_kernel_dim": 4,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 512,
        \\  "shared_expert_intermediate_size": 512,
        \\  "hc_count": 4,
        \\  "hc_lowrank": 256,
        \\  "ple_embed_dim": 2048,
        \\  "ple_layer_ids": [2],
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "vocab_size": 248320,
        \\  "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}
        \\}
    ;
    var c = try parse(a, cfg_35b);
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 40), c.layers);
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 8), c.topk);
    try std.testing.expectEqual(@as(usize, 512), c.expert_width);
    try std.testing.expectEqual(@as(usize, 512), c.shared_width);
    try std.testing.expectEqual(@as(usize, 16), c.heads);
    try std.testing.expectEqual(@as(usize, 2), c.kv_heads);
    try std.testing.expectEqual(@as(usize, 256), c.head_dim);
    try std.testing.expectEqual(@as(usize, 64), c.rotary_dim);
    try std.testing.expectEqual(@as(usize, 16), c.key_heads);
    try std.testing.expectEqual(@as(usize, 32), c.value_heads);
    try std.testing.expectEqual(@as(usize, 256), c.hc_lowrank);
    try std.testing.expectEqual(@as(usize, 2048), c.ple_dim);
    try std.testing.expectEqual(@as(usize, 3), c.ngram);
    try std.testing.expectEqual(@as(usize, 8), c.ngram_heads);
    try std.testing.expectEqual(@as(usize, 16), try c.ngramHeadCount());
    try std.testing.expectEqual(@as(usize, 248320), c.vocab);
    try std.testing.expectEqual(@as(u8, 4), c.global_affine.bits);
    try std.testing.expectEqual(@as(usize, 64), c.global_affine.group);
    try std.testing.expectEqual(@as(usize, 0), c.mtp.layers);
    try std.testing.expectEqual(@as(usize, 1), c.ple_count);
    try std.testing.expect(c.ple[1] and !c.ple[0]);
    try std.testing.expectEqual(@as(usize, 30), std.mem.count(Kind, c.kinds[0..c.layers], &.{.linear_attention}));
    try std.testing.expectEqual(@as(usize, 10), std.mem.count(Kind, c.kinds[0..c.layers], &.{.sparse_attention}));

    // Strict parse refuses modelopt; parseHip accepts NVFP4 text experts and refuses vision or dense targets
    const mo_json = try std.mem.replaceOwned(u8, a, cfg_35b, "\"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}", "\"quantization_config\": {\"quant_method\": \"modelopt\", \"quant_algo\": \"MIXED_PRECISION\", \"config_groups\": {\"group_0\": {\"weights\": {\"num_bits\": 4, \"type\": \"float\", \"group_size\": 16}, \"targets\": [\"model.language_model.layers.0.mlp.experts\"]}, \"group_1\": {\"weights\": {\"num_bits\": 8, \"type\": \"float\"}, \"targets\": [\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding\"]}}, \"quantized_layers\": {\"model.language_model.layers.0.mlp.experts\": {\"quant_algo\": \"NVFP4\", \"group_size\": 16}, \"model.language_model.layers.1.ple.ple_embedding.ngram_embedding\": {\"quant_algo\": \"FP8\"}}}");
    defer a.free(mo_json);
    try std.testing.expectError(error.UnsupportedAffineMode, parse(a, mo_json));
    var mo = try parseHip(a, mo_json);
    defer mo.deinit();
    try std.testing.expectEqual(QuantFormat.modelopt_nvfp4, mo.quant_format);
    for ([_][]const u8{ "model.visual.blocks.0.mlp", "model.language_model.layers.0.self_attn" }) |bad_tgt| {
        const bad_mo = try std.mem.replaceOwned(u8, a, mo_json, "model.language_model.layers.0.mlp.experts", bad_tgt);
        defer a.free(bad_mo);
        try std.testing.expectError(error.UnsupportedAffineMode, parseHip(a, bad_mo));
    }
}
