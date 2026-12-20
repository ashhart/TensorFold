//! Kolibri-1's dimensions from config.json, and the layouts this engine refuses (FP8 128 x 128, sigmoid routing).
const std = @import("std");
const eos_ids = @import("core").tokenizer.eos;
const rope_config = @import("rope_config");
const v11_config = @import("config_v11.zig");
pub const kolibri11 = v11_config;

pub const max_layers = 64;

/// Kolibri 1.1's `index_*` fields as config.json states them (their meaning: sparse.zig, each rule's source there).
pub const Index = struct {
    owners: [max_layers]bool = @splat(false), // `index_layers`
    topk: usize = 0,
    local: usize = 0,
    sink: usize = 0,
    pool: usize = 0, // `index_pool_size`
    compression: usize = 0,
    heads: usize = 0, // `index_num_heads`
};
pub const max_eos = 4;

/// Why a check refused the checkpoint, kept for the caller's log line (tests read it instead).
pub const Why = struct {
    buf: [320]u8 = undefined,
    len: usize = 0,

    /// Keep the reason, cut short if it is long.
    pub fn set(self: *Why, comptime fmt: []const u8, args: anytype) void {
        var w: std.Io.Writer = .fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = w.end;
    }

    pub fn text(self: *const Why) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Config = struct {
    layers: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    experts: usize, // routed; the shared expert comes after them
    top_k: usize,
    moe_width: usize,
    shared_width: usize,
    window: usize, // sliding layers attend to this many keys back, the row's own included
    full: [max_layers]bool = @splat(false), // full attention takes no positions; sliding layers take RoPE
    rope_theta: f32,
    eps: f32,
    eos: [max_eos]u32 = @splat(0),
    eos_count: usize = 0,
    /// Kolibri 1.1 (`kolibri1_1`, config_v11.zig): dense MLP layers, layers reading another's K and V, a context cap.
    v11: bool = false,
    dense: [max_layers]bool = @splat(false), // `mlp_only_layers`: a SwiGLU MLP `dense_width` wide, no router
    dense_width: usize = 0,
    kv_from: [max_layers]?u8 = @splat(null), // `kv_source_layers`: reads that layer's cache, no k/v of its own
    max_context: usize = 0, // 0: none; 1.1: the two-stage indexer's gated range (config_v11.gated_context)
    index: Index = .{}, // 1.1's indexer fields (`index_*`); sparse.zig turns them into core's policy and roles

    pub fn qkvDim(self: Config) usize {
        return (self.heads + 2 * self.kv_heads) * self.head_dim;
    }

    /// Activation columns a row takes: its routed and shared experts side by side, or a dense layer's MLP if wider.
    pub fn actWidth(self: Config) usize {
        var dense: usize = 0;
        for (self.dense[0..self.layers]) |d| if (d) {
            dense = self.dense_width;
        };
        return @max((self.top_k + 1) * self.moe_width, dense);
    }

    pub fn fullCount(self: Config) usize {
        var n: usize = 0;
        for (self.full[0..self.layers]) |f| n += @intFromBool(f);
        return n;
    }

    pub fn isEos(self: Config, token: u32) bool {
        for (self.eos[0..self.eos_count]) |e| if (e == token) return true;
        return false;
    }

    /// End tokens from generation_config.json's text, after config.json's own: replies end on either.
    pub fn addEos(self: *Config, allocator: std.mem.Allocator, generation: []const u8) !void {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, generation, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadEos;
        const ids = try eos_ids.merge(allocator, self.eos[0..self.eos_count], parsed.value, self.vocab);
        defer allocator.free(ids);
        try setEos(self, ids);
    }

    /// `dir`/config.json, checked for the kernels' shapes, and generation_config.json's end tokens when it is there.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        var why: Why = .{};
        var c = parse(gpa, text, &why) catch |e| {
            if (why.len > 0) std.log.err("{s}: {s}", .{ path, why.text() });
            return e;
        };
        checkShapes(c, &why) catch |e| {
            std.log.err("{s}: {s}", .{ path, why.text() });
            return e;
        };
        const gen_path = try std.fs.path.join(gpa, &.{ dir, "generation_config.json" });
        defer gpa.free(gen_path);
        const gen = std.Io.Dir.cwd().readFileAlloc(io, gen_path, gpa, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound => return c,
            else => return e,
        };
        defer gpa.free(gen);
        try c.addEos(gpa, gen);
        return c;
    }
};

fn int(obj: std.json.ObjectMap, key: []const u8, why: *Why) !usize {
    const v = obj.get(key) orelse {
        why.set("config.json has no {s}", .{key});
        return error.BadConfig;
    };
    if (v != .integer or v.integer <= 0) {
        why.set("config.json's {s} is not a positive integer", .{key});
        return error.BadConfig;
    }
    return @intCast(v.integer);
}

fn number(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.BadConfig,
    };
}

/// Publish validated ids only when the family's fixed storage can hold the complete set.
fn setEos(c: *Config, ids: []const u32) !void {
    if (ids.len > max_eos) return error.TooManyEos;
    @memcpy(c.eos[0..ids.len], ids);
    c.eos_count = ids.len;
}

/// config.json's text; a refusal's reason goes to `why`.
pub fn parse(allocator: std.mem.Allocator, text: []const u8, why: *Why) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, text, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    const mt = o.get("model_type") orelse return error.BadConfig;
    const v11 = mt == .string and std.mem.eql(u8, mt.string, "kolibri1_1");
    if (mt != .string or !(v11 or std.mem.eql(u8, mt.string, "kolibri1"))) {
        why.set("model_type {f} is not kolibri1 or kolibri1_1", .{std.json.fmt(mt, .{})});
        return error.NotKolibri1;
    }
    const q = if (o.get("quantization_config")) |v| (if (v == .object) v.object else null) else null;
    const fp8 = if (q) |m| (if (m.get("quant_method")) |x| x == .string and std.mem.eql(u8, x.string, "fp8") else false) else false;
    const blocks = if (q) |m| (if (m.get("weight_block_size")) |x| x == .array and x.array.items.len == 2 and
        x.array.items[0] == .integer and x.array.items[0].integer == 128 and
        x.array.items[1] == .integer and x.array.items[1].integer == 128 else false) else false;
    if (!fp8 or !blocks) {
        why.set("Bienenelfe-1 on CUDA reads its block-FP8 checkpoint (128 x 128 blocks, fp32 scales)", .{});
        return error.UnsupportedQuantization;
    }
    if (o.get("vision_config") != null) {
        why.set("config.json declares a vision tower, and Bienenelfe-1 on CUDA has no image input yet", .{});
        return error.VisionTower;
    }
    if (o.get("norm_topk_prob")) |v| if (v == .bool and v.bool) {
        why.set("Bienenelfe-1 routes by unnormalised sigmoid weights; norm_topk_prob is not supported", .{});
        return error.UnsupportedRouting;
    };
    if (o.get("hidden_act")) |v| if (v != .string or !std.mem.eql(u8, v.string, "silu")) {
        why.set("hidden_act {f}: Bienenelfe-1 on CUDA runs silu-gated MLPs", .{std.json.fmt(v, .{})});
        return error.UnsupportedActivation;
    };
    // "dynamic": activations stay bf16 here (W8A16), where the reference rounds them to FP8 per block as it runs
    if (q.?.get("activation_scheme")) |v| if (v != .string or !std.mem.eql(u8, v.string, "dynamic")) {
        why.set("activation_scheme {f}: Bienenelfe-1 on CUDA reads no activation scales (dynamic only)", .{std.json.fmt(v, .{})});
        return error.UnsupportedQuantization;
    };
    if (o.get("use_sliding_window")) |v| if (v != .bool or !v.bool) {
        why.set("use_sliding_window {f}: Bienenelfe-1 on CUDA keeps its sliding layers' window", .{std.json.fmt(v, .{})});
        return error.UnsupportedLayer;
    };
    var c = Config{
        .layers = try int(o, "num_hidden_layers", why),
        .hidden = try int(o, "hidden_size", why),
        .heads = try int(o, "num_attention_heads", why),
        .kv_heads = try int(o, "num_key_value_heads", why),
        .head_dim = try int(o, "head_dim", why),
        .vocab = try int(o, "vocab_size", why),
        .experts = try int(o, "num_experts", why),
        .top_k = try int(o, "num_experts_per_tok", why),
        .moe_width = try int(o, "moe_intermediate_size", why),
        .shared_width = try int(o, "shared_expert_intermediate_size", why),
        .window = try int(o, "sliding_window", why),
        .rope_theta = 10000.0,
        .eps = @floatCast(try number(o.get("rms_norm_eps") orelse return error.BadConfig)),
    };
    if (c.layers > max_layers) {
        why.set("{d} layers; this build holds at most {d}", .{ c.layers, max_layers });
        return error.BadConfig;
    }
    // rope_parameters.rope_theta wins over the top-level one, as transformers reads them; a non-object is not read
    const rope = rope_config.params(o) catch null;
    if (o.get("rope_theta")) |v| c.rope_theta = @floatCast(try number(v));
    if (rope_config.pick(rope, o, "rope_theta", .params)) |t| c.rope_theta = @floatCast(try number(t));
    if (rope_config.scaled(o, rope)) |key| {
        why.set("config.json's {s} asks for scaled RoPE (YaRN); Bienenelfe-1 runs plain RoPE", .{key});
        return error.UnsupportedRope;
    }
    const types = o.get("layer_types") orelse {
        why.set("config.json has no layer_types", .{});
        return error.BadConfig;
    };
    if (types != .array or types.array.items.len != c.layers) {
        why.set("layer_types does not name each of the {d} layers", .{c.layers});
        return error.BadConfig;
    }
    for (types.array.items, 0..) |t, i| {
        if (t != .string) return error.BadConfig;
        if (std.mem.eql(u8, t.string, if (v11) "indexed_attention" else "full_attention")) {
            c.full[i] = true;
        } else if (!std.mem.eql(u8, t.string, "sliding_attention")) {
            why.set("layer {d} is {s}; {s} has {s} and sliding_attention layers", .{ i, t.string, mt.string, if (v11) "indexed_attention" else "full_attention" });
            return error.UnsupportedLayer;
        }
    }
    if (v11) try v11_config.extend(&c, o, why) else if (o.get("kv_source_layers") != null or o.get("mlp_only_layers") != null) {
        why.set("kv_source_layers and mlp_only_layers belong to kolibri1_1; this config says kolibri1", .{});
        return error.BadConfig;
    } else for (o.keys()) |key| if (std.mem.startsWith(u8, key, "index_")) {
        why.set("{s} belongs to kolibri1_1's indexed layers; this config says kolibri1", .{key});
        return error.BadConfig;
    };
    const ids = try eos_ids.resolve(allocator, parsed.value, .null, c.vocab);
    defer allocator.free(ids);
    try setEos(&c, ids);
    return c;
}

/// What the shared kernels take: head dim 128, query heads a key head in fours up to 16, whole 128 blocks, one width.
pub fn checkShapes(c: Config, why: *Why) !void {
    const group = if (c.kv_heads > 0 and c.heads % c.kv_heads == 0) c.heads / c.kv_heads else 0;
    if (c.head_dim != 128 or group == 0 or group % 4 != 0 or group > 16) {
        why.set("head dim {d}, {d} query heads over {d} key heads: this engine takes head dim 128 and 4, 8, 12 or 16 query heads a key head", .{ c.head_dim, c.heads, c.kv_heads });
        return error.UnsupportedShapes;
    }
    if (c.hidden % 128 != 0 or c.moe_width % 128 != 0 or c.shared_width != c.moe_width) {
        why.set("hidden {d}, experts {d} wide, shared expert {d}: this engine takes whole 128 blocks and one expert width", .{ c.hidden, c.moe_width, c.shared_width });
        return error.UnsupportedShapes;
    }
    if (c.experts > 4096 or c.top_k == 0 or c.top_k + 1 > 64 or c.top_k > c.experts or c.window < 2) {
        why.set("{d} experts, top {d}, window {d}: outside what the routing and window kernels take", .{ c.experts, c.top_k, c.window });
        return error.UnsupportedShapes;
    }
}

/// Kolibri-1's config.json at the pinned revision (every fifth layer full), its long module list cut to two entries.
pub const pinned =
    \\{"model_type": "kolibri1", "hidden_size": 2560, "num_hidden_layers": 50, "num_attention_heads": 48,
    \\ "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-06, "vocab_size": 128000, "rope_theta": 10000.0,
    \\ "num_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    \\ "norm_topk_prob": false, "sliding_window": 513, "eos_token_id": 127906,
    \\ "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
    \\  "full_attention"],
    \\ "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
    \\  "modules_to_not_convert": ["model.layers.0.mlp.gate", "model.layers.1.mlp.gate"]}}
;

fn refused(text: []const u8, err: anyerror, word: []const u8) !void {
    var why: Why = .{};
    try std.testing.expectError(err, parse(std.testing.allocator, text, &why));
    if (std.mem.indexOf(u8, why.text(), word) == null) {
        std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why.text(), word });
        return error.TestUnexpectedResult;
    }
}

fn replaced(from: []const u8, to: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, std.testing.allocator, pinned, from, to);
}

test "parse the pinned config, its shapes and end tokens" {
    var why: Why = .{};
    var c = try parse(std.testing.allocator, pinned, &why);
    try checkShapes(c, &why);
    try std.testing.expectEqual(@as(usize, 50), c.layers);
    try std.testing.expect(c.full[4] and c.full[49] and !c.full[0] and !c.full[48]);
    try std.testing.expectEqual(@as(usize, 7168), c.qkvDim());
    try std.testing.expectEqual(@as(f32, 1e-6), c.eps);
    try std.testing.expect(c.isEos(127906) and !c.isEos(127901));
    try c.addEos(std.testing.allocator, "{\"eos_token_id\": [127906, 127901], \"top_k\": 128}");
    try std.testing.expectEqual(@as(usize, 2), c.eos_count);
    try std.testing.expect(c.isEos(127901));
}

test "refusals: not kolibri1, other quantization or activations, normalised routing, other layer kinds, too many layers" {
    const not = try replaced("\"model_type\": \"kolibri1\"", "\"model_type\": \"qwen3_moe\"");
    defer std.testing.allocator.free(not);
    try refused(not, error.NotKolibri1, "kolibri1");
    const blocks = try replaced("[128, 128]", "[64, 64]");
    defer std.testing.allocator.free(blocks);
    try refused(blocks, error.UnsupportedQuantization, "128 x 128");
    const method = try replaced("\"quant_method\": \"fp8\"", "\"quant_method\": \"awq\"");
    defer std.testing.allocator.free(method);
    try refused(method, error.UnsupportedQuantization, "FP8");
    const norm = try replaced("\"norm_topk_prob\": false", "\"norm_topk_prob\": true");
    defer std.testing.allocator.free(norm);
    try refused(norm, error.UnsupportedRouting, "norm_topk_prob");
    const act = try replaced("\"norm_topk_prob\": false", "\"norm_topk_prob\": false, \"hidden_act\": \"gelu\"");
    defer std.testing.allocator.free(act);
    try refused(act, error.UnsupportedActivation, "hidden_act \"gelu\"");
    const static = try replaced("\"activation_scheme\": \"dynamic\"", "\"activation_scheme\": \"static\"");
    defer std.testing.allocator.free(static);
    try refused(static, error.UnsupportedQuantization, "activation_scheme \"static\"");
    const nowin = try replaced("\"sliding_window\": 513", "\"sliding_window\": 513, \"use_sliding_window\": false");
    defer std.testing.allocator.free(nowin);
    try refused(nowin, error.UnsupportedLayer, "use_sliding_window false");
    const silu = try replaced("\"sliding_window\": 513", "\"sliding_window\": 513, \"use_sliding_window\": true, \"hidden_act\": \"silu\"");
    defer std.testing.allocator.free(silu);
    var why: Why = .{};
    _ = try parse(std.testing.allocator, silu, &why); // the checkpoints' own values load
    const layer = try replaced("\"full_attention\"]", "\"linear_attention\"]");
    defer std.testing.allocator.free(layer);
    try refused(layer, error.UnsupportedLayer, "linear_attention");
    const tower = try replaced("\"model_type\": \"kolibri1\",", "\"model_type\": \"kolibri1\", \"vision_config\": {},");
    defer std.testing.allocator.free(tower);
    try refused(tower, error.VisionTower, "vision tower");
    const short = try replaced("\"num_hidden_layers\": 50", "\"num_hidden_layers\": 49");
    defer std.testing.allocator.free(short);
    try refused(short, error.BadConfig, "49 layers");
}

test "scaled RoPE is refused in either form; plain, default and null keep theta and head dim" {
    const theta = "\"rope_theta\": 10000.0,";
    const yarn = "{\"rope_type\": \"yarn\", \"rope_theta\": 10000.0, \"factor\": 4.0}";
    const params = try replaced(theta, "\"rope_parameters\": " ++ yarn ++ ",");
    defer std.testing.allocator.free(params);
    try refused(params, error.UnsupportedRope, "rope_parameters.rope_type");
    const legacy = try replaced(theta, theta ++ " \"rope_scaling\": " ++ yarn ++ ",");
    defer std.testing.allocator.free(legacy);
    try refused(legacy, error.UnsupportedRope, "rope_scaling");
    const plain = try replaced(theta, "\"rope_parameters\": {\"rope_type\": \"default\", \"rope_theta\": 10000.0}, \"rope_scaling\": null,");
    defer std.testing.allocator.free(plain);
    for ([_][]const u8{ pinned, plain }) |text| {
        var why: Why = .{};
        const c = try parse(std.testing.allocator, text, &why);
        try std.testing.expectEqual(@as(f32, 10000), c.rope_theta);
        try std.testing.expectEqual(@as(usize, 128), c.head_dim);
    }
}

test "rope_parameters' theta wins, and other shapes are refused before any kernel runs" {
    const rope = try replaced("\"rope_theta\": 10000.0", "\"rope_theta\": 10000.0, \"rope_parameters\": {\"rope_theta\": 5e5}");
    defer std.testing.allocator.free(rope);
    var why: Why = .{};
    const c = try parse(std.testing.allocator, rope, &why);
    try std.testing.expectEqual(@as(f32, 5e5), c.rope_theta);
    try checkShapes(c, &why);
    var narrow = c;
    narrow.head_dim = 64;
    try std.testing.expectError(error.UnsupportedShapes, checkShapes(narrow, &why));
    var odd = c;
    odd.kv_heads = 8; // six query heads a key head
    try std.testing.expectError(error.UnsupportedShapes, checkShapes(odd, &why));
    var wide = c;
    wide.shared_width = 1024;
    try std.testing.expectError(error.UnsupportedShapes, checkShapes(wide, &why));
}

test "EOS policy: family EOS uses shared validation and failed merges leave the prior set intact" {
    var why: Why = .{};
    var c = try parse(std.testing.allocator, pinned, &why);
    for ([_][]const u8{ "{\"eos_token_id\":-1}", "{\"eos_token_id\":128000}", "{\"eos_token_id\":[127906,true]}", "null" }) |bad| {
        try std.testing.expectError(error.BadEos, c.addEos(std.testing.allocator, bad));
        try std.testing.expectEqual(@as(usize, 1), c.eos_count);
        try std.testing.expect(c.isEos(127906) and !c.isEos(127901));
    }
    try c.addEos(std.testing.allocator, "{\"eos_token_id\":[127906,null,127901]}");
    try std.testing.expectEqualSlices(u32, &.{ 127906, 127901 }, c.eos[0..c.eos_count]);
    try std.testing.expectError(error.TooManyEos, c.addEos(std.testing.allocator, "{\"eos_token_id\":[1,2,3,4,5]}"));
    try std.testing.expectEqualSlices(u32, &.{ 127906, 127901 }, c.eos[0..c.eos_count]);
}
