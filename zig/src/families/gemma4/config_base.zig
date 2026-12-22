//! Parameterized Gemma 4 admission: pinned geometries, RoPE tables and validation over a selected widths policy.
const std = @import("std");

pub const vocab = 262144;
pub const sliding_dim = 256;
pub const global_dim = 512;
pub const window = 1024;
pub const eps: f32 = 1e-6;
pub const softcap: f32 = 30.0;
pub const sliding_theta: f64 = 10000.0;
pub const global_theta: f64 = 1000000.0;
/// Pairs the global layers' proportional RoPE rotates: partial_rotary_factor 0.25 of 512 dims, in pairs.
pub const global_rotated = 64;

/// A model's sizes; everything else (head dims, vocab, RoPE) is the same in each admitted one.
pub const Geometry = struct {
    name: []const u8,
    hidden: usize,
    layers: usize,
    intermediate: usize,
    query_heads: usize,
    sliding_kv_heads: usize,
    global_kv_heads: usize,
    sliding_window: usize = window,
    /// The E-series' per-layer input width (0: none), and the trailing layers that read an earlier layer's cache.
    layer_input: usize = 0,
    shared_layers: usize = 0,
    /// Whether global layers have no v_proj (their values are their keys).
    keys_are_values: bool = true,
    /// The MoE block's expert width, count and top-k (0: dense-only geometry).
    moe_intermediate: usize = 0,
    num_experts: usize = 0,
    top_k_experts: usize = 0,

    /// Whether every layer has a parallel routed MoE block alongside its dense MLP.
    pub fn isMoe(g: Geometry) bool {
        return g.num_experts != 0;
    }

    /// The 12B's unified checkpoint: its image input is the patch embedder, not the 31B's tower.
    pub fn unified(g: Geometry) bool {
        return std.mem.eql(u8, g.name, unified12b.name);
    }

    /// The layers that own a cache (the first ones; the trailing `shared_layers` read `cacheOwner`'s).
    pub fn cacheLayers(g: Geometry) usize {
        return g.layers - g.shared_layers;
    }

    /// Layer `index`'s key heads.
    pub fn kvHeads(g: Geometry, index: usize) usize {
        return if (global(index)) g.global_kv_heads else g.sliding_kv_heads;
    }

    /// The widest q a layer writes: every query head at the global head dim.
    pub fn queryWidth(g: Geometry) usize {
        return g.query_heads * global_dim;
    }

    /// The widest k (or v) a layer writes, of a sliding and a global layer.
    pub fn kvWidth(g: Geometry) usize {
        return @max(g.sliding_kv_heads * sliding_dim, g.global_kv_heads * global_dim);
    }
};

/// Gemma 4 31B (model_type gemma4).
pub fn fusedRows(available: bool, opt_in: bool, rows: usize) bool {
    return available and (rows == 1 or (opt_in and rows >= 2 and rows <= 16));
}

test "Metal MLP fusion requires opt-in for 2 through 16 rows" {
    for (0..18) |rows| {
        try std.testing.expectEqual(rows == 1, fusedRows(true, false, rows));
        try std.testing.expectEqual(rows >= 1 and rows <= 16, fusedRows(true, true, rows));
        try std.testing.expect(!fusedRows(false, true, rows));
    }
}

pub const dense31b: Geometry = .{ .name = "31B", .hidden = 5376, .layers = 60, .intermediate = 21504, .query_heads = 32, .sliding_kv_heads = 16, .global_kv_heads = 4 };
/// Gemma 4 12B's text model (model_type gemma4_unified, text_config gemma4_unified_text).
pub const unified12b: Geometry = .{ .name = "12B", .hidden = 3840, .layers = 48, .intermediate = 15360, .query_heads = 16, .sliding_kv_heads = 8, .global_kv_heads = 1 };
/// Gemma 4 E4B (model_type gemma4, per-layer inputs and 18 layers reading the cache of an earlier one).
pub const e4b: Geometry = .{ .name = "E4B", .hidden = 2560, .layers = 42, .intermediate = 10240, .query_heads = 8, .sliding_kv_heads = 2, .global_kv_heads = 2, .sliding_window = 512, .layer_input = 256, .shared_layers = 18, .keys_are_values = false };
/// Gemma 4 26B-A4B MoE (model_type gemma4, enable_moe_block true: 128 experts, top-8, parallel dense MLP).
pub const moe26b: Geometry = .{ .name = "26B-A4B", .hidden = 2816, .layers = 30, .intermediate = 2112, .query_heads = 16, .sliding_kv_heads = 8, .global_kv_heads = 2, .moe_intermediate = 704, .num_experts = 128, .top_k_experts = 8 };
/// Layers an admitted geometry has at most: the size of per-layer arrays.
pub const max_layers = 60;

comptime {
    for ([_]Geometry{ dense31b, unified12b, e4b, moe26b }) |g| std.debug.assert(g.layers <= max_layers);
}

const BaseError = error{
    BadGemmaConfig,
    BadGemmaContext,
    BadGemmaEos,
    GemmaMoeNotServed,
    GemmaUnifiedNotServed,
    GemmaPerLayerInputsNotServed,
    GemmaSharedKvNotServed,
    GemmaKeysNotValues,
    UnsupportedGemmaGeometry,
    UnsupportedGemmaRotary,
    UnsupportedGemmaQuantization,
};

/// Whether layer `index` is a global (full attention) layer: every sixth, and the last.
pub fn global(index: usize) bool {
    return index % 6 == 5;
}

/// The layer whose cache `index` reads when the layers from `first_shared` on share: the last of its kind before them.
pub fn cacheOwner(index: usize, first_shared: usize) ?usize {
    if (index < first_shared) return index;
    var j = first_shared;
    while (j > 0) : (j -= 1) {
        if (global(j - 1) == global(index)) return j - 1;
    }
    return null;
}

/// A layer's head dim and key heads.
pub fn headDim(index: usize) usize {
    return if (global(index)) global_dim else sliding_dim;
}

/// RoPE inverse frequencies for a layer kind, as float32 [dim / 2]: zero for pairs proportional RoPE leaves alone.
pub fn inverseFrequencies(is_global: bool, out: []f32) void {
    const dim: usize = if (is_global) global_dim else sliding_dim;
    const theta = if (is_global) global_theta else sliding_theta;
    @import("rope_freq").selected(theta, dim, if (is_global) global_rotated else out.len, .reciprocal_f64, @import("sys").environment.canonicalRope(), out);
}

fn object(v: std.json.Value) BaseError!std.json.ObjectMap {
    return if (v == .object) v.object else error.BadGemmaConfig;
}

fn field(o: std.json.ObjectMap, key: []const u8) BaseError!std.json.Value {
    return o.get(key) orelse error.BadGemmaConfig;
}

fn number(v: std.json.Value) BaseError!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadGemmaConfig,
    };
}

fn integer(o: std.json.ObjectMap, key: []const u8) BaseError!i64 {
    const v = try field(o, key);
    return if (v == .integer) v.integer else error.BadGemmaConfig;
}

fn optionalInt(o: std.json.ObjectMap, key: []const u8) i64 {
    const v = o.get(key) orelse return 0;
    return if (v == .integer) v.integer else 0;
}

/// The E-series keys against each other: both per-layer input sizes set, and every shared layer has an owner to read.
fn eSeries(text: std.json.ObjectMap, layers: i64) BaseError!void {
    const shared = optionalInt(text, "num_kv_shared_layers");
    if (optionalInt(text, "hidden_size_per_layer_input") <= 0 or optionalInt(text, "vocab_size_per_layer_input") <= 0) return error.BadGemmaConfig;
    if (layers < 1 or layers > max_layers or shared < 0 or shared >= layers) return error.BadGemmaConfig;
    const first: usize = @intCast(layers - shared);
    for (first..@intCast(layers)) |i| if (cacheOwner(i, first) == null) return error.BadGemmaConfig;
}

fn isString(v: ?std.json.Value, expected: []const u8) bool {
    const s = v orelse return false;
    return s == .string and std.mem.eql(u8, s.string, expected);
}

fn isTrue(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .bool and v.bool;
}

fn rope(o: std.json.ObjectMap, kind: []const u8, kind_type: []const u8, theta: f64, partial: ?f64) BaseError!void {
    const r = try object(try field(o, kind));
    if (!isString(r.get("rope_type"), kind_type)) return error.UnsupportedGemmaRotary;
    if (try number(try field(r, "rope_theta")) != theta) return error.UnsupportedGemmaRotary;
    if (partial) |p| if (try number(try field(r, "partial_rotary_factor")) != p) return error.UnsupportedGemmaRotary;
}

const common = @This();

pub fn WithWidths(comptime widths_mod: type) type {
    return struct {
        pub const widths = widths_mod;
        pub const group = widths.group;
        pub const vocab = common.vocab;
        pub const sliding_dim = common.sliding_dim;
        pub const global_dim = common.global_dim;
        pub const window = common.window;
        pub const eps = common.eps;
        pub const softcap = common.softcap;
        pub const sliding_theta = common.sliding_theta;
        pub const global_theta = common.global_theta;
        pub const global_rotated = common.global_rotated;
        pub const Geometry = common.Geometry;
        pub const fusedRows = common.fusedRows;
        pub const dense31b = common.dense31b;
        pub const unified12b = common.unified12b;
        pub const e4b = common.e4b;
        pub const moe26b = common.moe26b;
        pub const max_layers = common.max_layers;
        pub const global = common.global;
        pub const cacheOwner = common.cacheOwner;
        pub const headDim = common.headDim;
        pub const inverseFrequencies = common.inverseFrequencies;

        pub const Error = BaseError || widths.Error || std.json.ParseError(std.json.Scanner);

        pub const Config = struct {
            geo: common.Geometry,
            /// Each linear's MLX affine width (the config's quantization table).
            widths: widths.Widths = .{},
            context: usize,
            eos: [4]u32 = .{ 0, 0, 0, 0 },
            eos_count: usize = 0,

            pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !@This() {
                const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
                defer gpa.free(path);
                const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
                defer gpa.free(bytes);
                return parse(gpa, bytes);
            }

            /// Refusal for a backend without MoE, per-layer inputs or shared caches, before loading weights.
            pub fn requireDense(c: @This()) Error!void {
                if (c.geo.isMoe()) return error.GemmaMoeNotServed;
                if (c.geo.layer_input != 0) return error.GemmaPerLayerInputsNotServed;
                if (c.geo.shared_layers != 0) return error.GemmaSharedKvNotServed;
                if (!c.geo.keys_are_values) return error.GemmaKeysNotValues;
            }
        };

        /// The widths of `quantization`, and of `quantization_config` when present, which must name the same ones.
        fn quantization(gpa: std.mem.Allocator, root: std.json.ObjectMap, geo: common.Geometry) Error!widths.Widths {
            const layer_input = geo.layer_input != 0;
            const values = !geo.keys_are_values;
            const moe = geo.isMoe();
            const q0 = try object(root.get("quantization") orelse return error.UnsupportedGemmaQuantization);
            const w = if (@hasDecl(widths, "readMoe")) try widths.readMoe(gpa, q0, geo.layers, layer_input, values, moe) else try widths.read(gpa, q0, geo.layers, layer_input, values);
            if (root.get("quantization_config")) |q| {
                const q1 = try object(q);
                const w1 = if (@hasDecl(widths, "readMoe")) try widths.readMoe(gpa, q1, geo.layers, layer_input, values, moe) else try widths.read(gpa, q1, geo.layers, layer_input, values);
                if (!std.meta.eql(w, w1)) return error.UnsupportedGemmaQuantization;
            }
            return w;
        }

        fn eosIds(v: std.json.Value, c: *Config) Error!void {
            switch (v) {
                .integer => |i| {
                    if (i < 0 or i >= common.vocab) return error.BadGemmaEos;
                    if (c.eos_count < c.eos.len) {
                        c.eos[c.eos_count] = @intCast(i);
                        c.eos_count += 1;
                    }
                },
                .array => |a| for (a.items) |x| try eosIds(x, c),
                else => return error.BadGemmaEos,
            }
        }

        pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
            defer parsed.deinit();
            const root = try object(parsed.value);
            const unified = isString(root.get("model_type"), "gemma4_unified");
            if (!unified and !isString(root.get("model_type"), "gemma4")) return error.BadGemmaConfig;
            const text = try object(try field(root, "text_config"));
            if (unified and !isString(text.get("model_type"), "gemma4_unified_text")) return error.GemmaUnifiedNotServed;
            if (unified and isTrue(text, "enable_moe_block")) return error.GemmaMoeNotServed;
            const moe = !unified and isTrue(text, "enable_moe_block");
            const e_series = !unified and (optionalInt(text, "hidden_size_per_layer_input") != 0 or optionalInt(text, "num_kv_shared_layers") != 0 or !isTrue(text, "attention_k_eq_v"));
            if (moe and e_series) return error.BadGemmaConfig;
            const geo = if (unified) common.unified12b else if (moe) common.moe26b else if (e_series) common.e4b else common.dense31b;
            if (moe) {
                if (try integer(text, "num_experts") != @as(i64, @intCast(geo.num_experts))) return error.UnsupportedGemmaGeometry;
                if (try integer(text, "top_k_experts") != @as(i64, @intCast(geo.top_k_experts))) return error.UnsupportedGemmaGeometry;
                if (try integer(text, "moe_intermediate_size") != @as(i64, @intCast(geo.moe_intermediate))) return error.UnsupportedGemmaGeometry;
            }
            if (e_series) try eSeries(text, try integer(text, "num_hidden_layers"));
            if (isTrue(text, "attention_k_eq_v") != geo.keys_are_values) return error.UnsupportedGemmaGeometry;
            if (isTrue(text, "use_double_wide_mlp") or isTrue(text, "attention_bias")) return error.UnsupportedGemmaGeometry;
            if (!isString(text.get("hidden_activation"), "gelu_pytorch_tanh")) return error.UnsupportedGemmaGeometry;
            if (!isTrue(text, "tie_word_embeddings")) return error.UnsupportedGemmaGeometry;
            const dims = .{
                .{ "hidden_size", geo.hidden },             .{ "vocab_size", common.vocab },             .{ "num_hidden_layers", geo.layers },
                .{ "intermediate_size", geo.intermediate }, .{ "num_attention_heads", geo.query_heads }, .{ "num_key_value_heads", geo.sliding_kv_heads },
                .{ "head_dim", common.sliding_dim },        .{ "global_head_dim", common.global_dim },   .{ "sliding_window", geo.sliding_window },
            };
            inline for (dims) |d| if (try integer(text, d[0]) != @as(i64, @intCast(d[1]))) return error.UnsupportedGemmaGeometry;
            if (optionalInt(text, "hidden_size_per_layer_input") != geo.layer_input) return error.UnsupportedGemmaGeometry;
            if (optionalInt(text, "num_kv_shared_layers") != geo.shared_layers) return error.UnsupportedGemmaGeometry;
            if (e_series) {
                if (try integer(text, "vocab_size_per_layer_input") != common.vocab) return error.UnsupportedGemmaGeometry;
                const heads = text.get("num_global_key_value_heads") orelse .null; // E-series global layers take num_key_value_heads
                if (heads != .null and !(heads == .integer and heads.integer == geo.global_kv_heads)) return error.UnsupportedGemmaGeometry;
            } else if (try integer(text, "num_global_key_value_heads") != geo.global_kv_heads) return error.UnsupportedGemmaGeometry;
            if (try number(try field(text, "rms_norm_eps")) != 1e-6) return error.UnsupportedGemmaGeometry;
            if (try number(try field(text, "final_logit_softcapping")) != common.softcap) return error.UnsupportedGemmaGeometry;
            const types = try field(text, "layer_types");
            if (types != .array or types.array.items.len != geo.layers) return error.UnsupportedGemmaGeometry;
            for (types.array.items, 0..) |kind, i| {
                if (!isString(kind, if (common.global(i)) "full_attention" else "sliding_attention")) return error.UnsupportedGemmaGeometry;
            }
            const ropes = try object(try field(text, "rope_parameters"));
            try rope(ropes, "sliding_attention", "default", common.sliding_theta, null);
            try rope(ropes, "full_attention", "proportional", common.global_theta, 0.25);
            const ws = try quantization(gpa, root, geo);
            const context = try integer(text, "max_position_embeddings");
            if (context < 1 or context > 262144) return error.BadGemmaContext;
            var c: Config = .{ .geo = geo, .widths = ws, .context = @intCast(context) };
            try eosIds(root.get("eos_token_id") orelse try field(text, "eos_token_id"), &c);
            if (c.eos_count == 0) return error.BadGemmaEos;
            return c;
        }

        pub fn parseExlr8(a: std.mem.Allocator, bytes: []const u8) !Config {
            return @import("exlr8_config.zig").parse(@This(), a, bytes);
        }
    };
}
