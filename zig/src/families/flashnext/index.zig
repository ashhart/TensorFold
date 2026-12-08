//! Public index admission proves required tensor names and safe shard names before any payload header is read.
const std = @import("std");
const Config = @import("config.zig").Config;
const shape_mod = @import("flashnext_memory").shape;
const tfq3_files = @import("flashnext_memory").tfq3_files;

/// A weight map's shard, as core's `shardName` takes it: plain names joined by `/`, none hidden, `.safetensors`.
pub fn shardName(name: []const u8) bool {
    if (!std.mem.endsWith(u8, name, ".safetensors")) return false;
    var parts = std.mem.splitScalar(u8, name, '/');
    while (parts.next()) |part| if (!plainPart(part)) return false;
    return true;
}

fn plainPart(part: []const u8) bool {
    if (part.len == 0 or part[0] == '.' or part[part.len - 1] == '.' or part[part.len - 1] == ' ') return false;
    for (part) |c| if (c < 0x20 or c == 0x7f) return false;
    if (std.mem.indexOfAny(u8, part, "\\:<>\"|?*") != null) return false;
    const stem = part[0 .. std.mem.indexOfScalar(u8, part, '.') orelse part.len];
    for ([_][]const u8{ "CON", "PRN", "AUX", "NUL" }) |reserved|
        if (std.ascii.eqlIgnoreCase(stem, reserved)) return false;
    if (stem.len == 4 and stem[3] >= '1' and stem[3] <= '9' and
        (std.ascii.eqlIgnoreCase(stem[0..3], "COM") or std.ascii.eqlIgnoreCase(stem[0..3], "LPT"))) return false;
    return true;
}

/// A declared width, the fields of core/quant's mlx.Width, so this file imports no core.
pub const Width = struct { bits: u8, group: u16 };

/// The first required matrix the device kernels cannot read yet, by tensor stem, with its declared width.
pub const Refusal = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,
    width: ?Width = null,

    pub fn name(r: *const Refusal) []const u8 {
        return r.buf[0..r.len];
    }

    fn set(r: *Refusal, stem: []const u8, width: anytype) void {
        r.len = @min(stem.len, r.buf.len);
        @memcpy(r.buf[0..r.len], stem[0..r.len]);
        r.width = if (width) |w| .{ .bits = w.bits, .group = w.group } else null;
    }
};

/// The index walk; `Runtime` is widths.Widths when each matrix's width is checked, void when only names are.
fn Check(comptime Runtime: type) type {
    return struct {
        const C = @This();
        map: std.json.ObjectMap,
        names: usize = 0,
        runtime: ?*const Runtime = null,
        refusal: ?*Refusal = null,
        top_level: bool = false,
        require_quantized_ple: bool = false,

        fn take(c: *C, name: []const u8) !void {
            if (c.map.get(name) == null) return error.MissingFlashTensor;
            c.names += 1;
        }

        fn part(c: *C, stem: []const u8, suffix: []const u8) !void {
            var buf: [256]u8 = undefined;
            try c.take(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }));
        }

        fn matrix(c: *C, stem: []const u8) !void {
            try c.part(stem, "weight");
            var buf: [256]u8 = undefined;
            const scales = c.map.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{stem})) != null;
            const biases = c.map.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{stem})) != null;
            if (scales != biases) return error.IncompleteFlashAffine;
            if (scales) {
                if (Runtime != void) if (c.runtime) |w| {
                    const width = try w.of(stem);
                    if (width == null or !w.reads(width.?)) {
                        if (c.refusal) |r| r.set(stem, width);
                        return error.UnsupportedFlashAffineKernel;
                    }
                };
                try c.part(stem, "scales");
                try c.part(stem, "biases");
            }
        }

        fn proj(c: *C, stem: []const u8, suffix: []const u8) !void {
            var buf: [256]u8 = undefined;
            try c.matrix(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }));
        }

        fn hc(c: *C, stem: []const u8, inject: bool) !void {
            try c.part(stem, "hc_norm.weight");
            for ([_][]const u8{ "input_mix_weight_down", "input_mix_weight_up" }) |suffix| try c.proj(stem, suffix);
            if (inject) {
                if (c.top_level) {
                    var buf: [256]u8 = undefined;
                    const has_inject = c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.weight", .{stem})) != null or
                        c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.scales", .{stem})) != null or
                        c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.biases", .{stem})) != null;
                    if (has_inject) try c.proj(stem, "block_inject_weight");
                } else try c.proj(stem, "block_inject_weight");
            }
        }

        fn layer(c: *C, stem: []const u8, kind: @import("config.zig").Kind, tfq3_routed: bool) !void {
            var buf: [256]u8 = undefined;
            for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |suffix| try c.hc(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }), true);
            for ([_][]const u8{ "mlp.gate", "mlp.shared_expert_gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" }) |suffix| try c.proj(stem, suffix);
            if (!tfq3_routed) {
                for ([_][]const u8{ "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj" }) |suffix| try c.proj(stem, suffix);
            }
            if (kind == .linear_attention) {
                for ([_][]const u8{ "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj" }) |suffix| try c.proj(stem, suffix);
                for ([_][]const u8{ "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.conv1d.weight", "linear_attn.norm.weight" }) |suffix| try c.part(stem, suffix);
            } else {
                for ([_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj" }) |suffix| try c.proj(stem, suffix);
                for ([_][]const u8{ "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }) |suffix| try c.part(stem, suffix);
            }
        }

        /// An n-gram table shard: a lookup reads a row of `row` values a group at a time, so its group divides the row.
        fn table(c: *C, stem: []const u8, row: usize) !void {
            try c.matrix(stem);
            if (Runtime == void and !c.require_quantized_ple) return;
            var buf: [256]u8 = undefined;
            if (c.map.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{stem})) == null) return error.IncompleteFlashAffine;
            if (Runtime == void) return;
            const w = c.runtime orelse return;
            const declared = try w.of(stem);
            const width = declared orelse return;
            if (row % width.group == 0) return;
            if (c.refusal) |r| r.set(stem, declared);
            return error.UnsupportedFlashAffineKernel;
        }

        fn ple(c: *C, stem: []const u8, shards: usize, spelling: []const u8, row: usize) !void {
            for ([_][]const u8{ "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight" }) |suffix| try c.part(stem, suffix);
            const consts = [_][]const u8{ "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets", "ple_embedding.ngram_heads_vocab_sizes" };
            var present: usize = 0;
            for (consts) |suffix| {
                var cbuf: [256]u8 = undefined;
                if (c.map.get(try std.fmt.bufPrint(&cbuf, "{s}.{s}", .{ stem, suffix })) != null) present += 1;
            }
            if (present != consts.len and (!c.top_level or present != 0)) return error.MissingFlashTensor;
            c.names += present;
            try c.proj(stem, "key_proj");
            try c.proj(stem, "value_proj");
            var buf: [256]u8 = undefined;
            var name: [256]u8 = undefined;
            for (0..shards) |i| try c.table(try std.fmt.bufPrint(&name, "{s}.{s}", .{ stem, try std.fmt.bufPrint(&buf, "ple_embedding.ngram_embedding.{s}{d}", .{ spelling, i }) }), row);
        }
    };
}

/// How a checkpoint partitions a PLE layer's n-gram embedding tables.
pub const NgramLayout = enum { sharded, per_head };

/// Where the index keeps the text model: `language_model.` (multimodal), or top-level `""`.
pub fn textRoot(map: std.json.ObjectMap) error{MissingFlashTensor}![]const u8 {
    const prefixed = map.get("language_model.model.embed_tokens.weight") != null;
    const bare = map.get("model.embed_tokens.weight") != null;
    if (prefixed and !bare) return "language_model.";
    if (bare and !prefixed) return "";
    return error.MissingFlashTensor;
}

/// Where the index keeps the MTP head: `language_model.mtp` (mlx-lm), else oMLX's top-level `mtp`.
pub fn mtpRoot(map: std.json.ObjectMap) []const u8 {
    for (map.keys()) |name| if (std.mem.startsWith(u8, name, "language_model.mtp.")) return "language_model.mtp";
    for (map.keys()) |name| if (std.mem.startsWith(u8, name, "mtp.")) return "mtp";
    return "language_model.mtp";
}

/// Whether the index lists any MTP head tensor under either spelling.
pub fn hasMtp(map: std.json.ObjectMap) bool {
    for (map.keys()) |name| {
        if (std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "mtp.")) return true;
    }
    return false;
}

/// The index's spelling of its n-gram table shards: `shard_` (`shard_0`), `""` (plain `0`), else oMLX's `shards.`.
pub fn ngramSpelling(map: std.json.ObjectMap) []const u8 {
    for (map.keys()) |name| if (std.mem.endsWith(u8, name, ".ngram_embedding.shard_0.weight")) return "shard_";
    for (map.keys()) |name| if (std.mem.endsWith(u8, name, ".ngram_embedding.0.weight")) return "";
    return "shards.";
}

fn detectNgramLayout(map: std.json.ObjectMap, ple_stem: []const u8, spelling: []const u8, config: *const Config) !NgramLayout {
    const heads = try config.ngramHeadCount();
    var pbuf: [256]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&pbuf, "{s}.ple_embedding.ngram_embedding.", .{ple_stem});
    var saw_any = false;
    var saw_beyond_heads = false;
    for (map.keys()) |key| {
        if (!std.mem.startsWith(u8, key, prefix)) continue;
        const rest = key[prefix.len..];
        if (std.mem.eql(u8, rest, "weight_scale")) continue;
        saw_any = true;
        if (!std.mem.startsWith(u8, rest, spelling)) return error.MissingFlashTensor;
        const after = rest[spelling.len..];
        const dot = std.mem.indexOfScalar(u8, after, '.') orelse return error.MissingFlashTensor;
        if (dot == 0 or (dot > 1 and after[0] == '0')) return error.MissingFlashTensor;
        const idx = std.fmt.parseUnsigned(usize, after[0..dot], 10) catch return error.MissingFlashTensor;
        const part = after[dot + 1 ..];
        if (!std.mem.eql(u8, part, "weight") and !std.mem.eql(u8, part, "scales") and !std.mem.eql(u8, part, "biases")) continue;
        if (spelling.len == 0) {
            if (idx >= heads) {
                if (idx >= config.ngram_shards) return error.MissingFlashTensor;
                saw_beyond_heads = true;
            }
        } else if (idx >= config.ngram_shards) return error.MissingFlashTensor;
    }
    if (!saw_any) return .sharded;
    if (spelling.len == 0 and !saw_beyond_heads) return .per_head;
    return .sharded;
}

/// Detects the checkpoint's n-gram table layout across its PLE layers (`sharded` or `per_head`).
pub fn ngramLayout(map: std.json.ObjectMap, config: *const Config) !NgramLayout {
    return ngramLayoutWith(map, config, try textRoot(map), ngramSpelling(map));
}

fn ngramLayoutWith(map: std.json.ObjectMap, config: *const Config, text_root: []const u8, spelling: []const u8) !NgramLayout {
    var layout: ?NgramLayout = null;
    for (0..config.layers) |i| {
        if (!config.ple[i]) continue;
        var buf: [160]u8 = undefined;
        const ple_stem = try std.fmt.bufPrint(&buf, "{s}model.layers.{d}.ple", .{ text_root, i });
        const cur = try detectNgramLayout(map, ple_stem, spelling, config);
        if (layout) |want| {
            if (cur != want) return error.MissingFlashTensor;
        } else layout = cur;
    }
    return layout orelse .sharded;
}

/// Number of n-gram table tensors stored for `layout` (`ngramHeadCount()` for `per_head`, else `config.ngram_shards`).
pub fn ngramTableCount(config: *const Config, layout: NgramLayout) !usize {
    return if (layout == .per_head) try config.ngramHeadCount() else config.ngram_shards;
}

/// Number of n-gram table tensors stored for `s` and `layout`.
pub fn ngramTableCountForShape(s: shape_mod.Shape, layout: NgramLayout) usize {
    return switch (layout) {
        .sharded => s.ngram_shards,
        .per_head => s.ngramTotalHeads(),
    };
}

pub const Inventory = struct { tensor_names: usize, required_names: usize, shards: usize, headers_verified: bool = false, has_mtp: bool = false, ngram_layout: NgramLayout = .sharded, bare_text: bool = false };

pub fn admit(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config) !Inventory {
    return admitWith(void, gpa, bytes, config, null, null, null, false);
}

/// Admits a checkpoint index under HIP rules (requires quantized PLE tables and allows optional MTP).
pub fn admitHip(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config) !Inventory {
    return admitWith(void, gpa, bytes, config, null, null, null, true);
}

/// Each required matrix at its own module width, refused by name when no device kernel reads that width yet.
pub fn admitRuntime(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, w: anytype, refusal: *Refusal) !Inventory {
    return admitWith(@TypeOf(w.*), gpa, bytes, config, w, refusal, null, false);
}

/// Runtime admission with optional TFQ3 routed-expert sidecar presence.
pub fn admitRuntimeTfq3(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, w: anytype, refusal: *Refusal, tfq3: ?*const tfq3_files.Presence) !Inventory {
    return admitWith(@TypeOf(w.*), gpa, bytes, config, w, refusal, tfq3, false);
}

fn admitWith(comptime Runtime: type, gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, runtime: ?*const Runtime, refusal: ?*Refusal, tfq3: ?*const tfq3_files.Presence, hip_mode: bool) !Inventory {
    const p = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer p.deinit();
    if (p.value != .object) return error.InvalidFlashIndex;
    const map = p.value.object.get("weight_map") orelse return error.InvalidFlashIndex;
    if (map != .object or map.object.count() == 0) return error.InvalidFlashIndex;
    var files: std.StringHashMapUnmanaged(void) = .empty;
    defer files.deinit(gpa);
    var it = map.object.iterator();
    while (it.next()) |item| {
        const file = item.value_ptr.*;
        if (file != .string or !shardName(file.string)) return error.UnsafeFlashShard;
        try files.put(gpa, file.string, {});
    }
    const text_root = try textRoot(map.object);
    const spelling = ngramSpelling(map.object); // every shard is checked under this one, so an index mixing spellings is refused
    const layout = try ngramLayoutWith(map.object, config, text_root, spelling);
    var c = Check(Runtime){ .map = map.object, .runtime = runtime, .refusal = refusal, .top_level = text_root.len == 0, .require_quantized_ple = hip_mode };
    var top: [128]u8 = undefined;
    try c.matrix(try std.fmt.bufPrint(&top, "{s}model.embed_tokens", .{text_root}));
    try c.matrix(try std.fmt.bufPrint(&top, "{s}lm_head", .{text_root}));
    try c.hc(try std.fmt.bufPrint(&top, "{s}model.hyper_connection_mixer", .{text_root}), false);
    var stem: [128]u8 = undefined;
    for (0..config.layers) |i| {
        const layer = try std.fmt.bufPrint(&stem, "{s}model.layers.{d}", .{ text_root, i });
        const has_tfq3 = if (tfq3) |t| (i < tfq3_files.max_layers and t.layers[i]) else false;
        try c.layer(layer, try config.kind(i), has_tfq3);
        if (config.ple[i]) {
            var buf: [160]u8 = undefined;
            const heads = try config.ngramHeadCount();
            try c.ple(try std.fmt.bufPrint(&buf, "{s}.ple", .{layer}), try ngramTableCount(config, layout), spelling, config.ple_dim / heads);
        }
    }
    const is_35b = if (shape_mod.matchConfig(config)) |s| s.id == .qwen4_35b else |_| false;
    // A 35B or HIP checkpoint may ship text-only; once any MTP tensor is listed the whole head is required.
    const check_mtp = config.mtp.layers > 0 and (if (hip_mode) hasMtp(map.object) else (!is_35b or hasMtp(map.object)));
    if (check_mtp) {
        const root = mtpRoot(map.object);
        for ([_][]const u8{ "fc_embedding", "fc_hidden" }) |suffix| try c.proj(root, suffix);
        for ([_][]const u8{ "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight" }) |suffix| try c.part(root, suffix);
        var mixer: [64]u8 = undefined;
        try c.hc(try std.fmt.bufPrint(&mixer, "{s}.hyper_connection_mixer", .{root}), false);
        const mtp_tfq3 = if (tfq3) |t| t.mtp else false;
        for (0..config.mtp.layers) |i| try c.layer(try std.fmt.bufPrint(&stem, "{s}.layers.{d}", .{ root, i }), config.mtp.kinds[i], i == 0 and mtp_tfq3);
    }
    return .{ .tensor_names = map.object.count(), .required_names = c.names, .shards = files.count(), .has_mtp = check_mtp, .ngram_layout = layout, .bare_text = c.top_level };
}

test "admission takes NVIDIA's tensors/ shard folder and keeps the escape refusal" {
    const a = std.testing.allocator;
    var c = try @import("config.zig").parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const flat = try admit(a, bytes, &c);
    try std.testing.expect(flat.shards > 1);
    // The publisher's own export maps every tensor to `tensors/model-000NN-of-00021.safetensors`.
    const nested = try std.mem.replaceOwned(u8, a, bytes, "\":\"model-", "\":\"tensors/model-");
    defer a.free(nested);
    try std.testing.expectEqual(flat, try admit(a, nested, &c));
    const escaped = try std.mem.replaceOwned(u8, a, bytes, "\":\"model-", "\":\"../model-");
    defer a.free(escaped);
    try std.testing.expectError(error.UnsafeFlashShard, admit(a, escaped, &c));
}

test "a shard may sit in a folder inside the model folder; escapes keep their refusal" {
    // NVIDIA's own export writes `tensors/model-000NN-of-00021.safetensors`.
    for ([_][]const u8{
        "model-00001-of-00021.safetensors",
        "tensors/model-00001-of-00021.safetensors",
        "a/b/c.safetensors",
    }) |name| try std.testing.expect(shardName(name));
    for ([_][]const u8{
        "", // nothing to open
        "model.bin", // not a safetensors file
        "/model.safetensors", // absolute
        "../model.safetensors", // leaves the folder
        "tensors/../model.safetensors", // leaves it through a subfolder
        "tensors//model.safetensors", // an empty part
        ".cache/model.safetensors", // hidden folder
        "tensors/.hidden.safetensors", // hidden file
        "C:/model.safetensors", // a drive name
        "tensors\\model.safetensors", // a Windows separator
        "tensors/nul.safetensors", // a reserved device stem
        "tensors/model.safetensors ", // trailing space
    }) |name| try std.testing.expect(!shardName(name));
}

test "top-level model.*/lm_head.* checkpoints with plain shards admit while strict language_model.* rules hold" {
    const a = std.testing.allocator;
    var c = try @import("config.zig").parse(a, @embedFile("fixtures/config.json"));
    defer c.deinit();
    const bytes = @embedFile("fixtures/index.json");
    const prefixed = try admit(a, bytes, &c);
    const bare_prefix = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.", "\"");
    defer a.free(bare_prefix);
    const plain_ngram = try std.mem.replaceOwned(u8, a, bare_prefix, "ngram_embedding.shard_", "ngram_embedding.");
    defer a.free(plain_ngram);
    var bare = try admit(a, plain_ngram, &c);
    try std.testing.expect(!prefixed.bare_text);
    try std.testing.expect(bare.bare_text);
    bare.bare_text = false;
    try std.testing.expectEqual(prefixed, bare);
    // language_model.* checkpoints still require block_inject_weight and all three PLE constants
    const no_inject = try std.mem.replaceOwned(u8, a, bytes, "layers.0.attn_hyper_connection.block_inject_weight.", "layers.0.attn_hyper_connection.other.");
    defer a.free(no_inject);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, no_inject, &c));
    const partial_consts = try std.mem.replaceOwned(u8, a, bytes, "ple_embedding.layer_multipliers", "ple_embedding.other");
    defer a.free(partial_consts);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, partial_consts, &c));
    // weight_scale beside sharded tables stays sharded and admitted
    const scaled = try std.mem.replaceOwned(u8, a, bytes, "\"weight_map\":{", "\"weight_map\":{\"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":\"model-00001-of-00030.safetensors\",");
    defer a.free(scaled);
    const scaled_inv = try admit(a, scaled, &c);
    try std.testing.expectEqual(NgramLayout.sharded, scaled_inv.ngram_layout);
    // mixing prefixes or shard spellings is refused
    const mixed_head = try std.mem.replaceOwned(u8, a, plain_ngram, "\"lm_head.", "\"language_model.lm_head.");
    defer a.free(mixed_head);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, mixed_head, &c));
    const mixed_shard = try std.mem.replaceOwned(u8, a, plain_ngram, "ngram_embedding.0.", "ngram_embedding.shard_0.");
    defer a.free(mixed_shard);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, mixed_shard, &c));
    // dual prefixes in one index are refused as ambiguous
    const dual = try std.mem.replaceOwned(u8, a, bytes, "\"weight_map\":{", "\"weight_map\":{\"model.embed_tokens.weight\":\"model-00001-of-00030.safetensors\",");
    defer a.free(dual);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, dual, &c));
    // admitHip refuses unquantized PLE n-gram tables that HIP's MLX loader cannot read
    const unquant1 = try std.mem.replaceOwned(u8, a, plain_ngram, "ngram_embedding.0.scales", "ngram_embedding.0.other_s");
    defer a.free(unquant1);
    const unquant2 = try std.mem.replaceOwned(u8, a, unquant1, "ngram_embedding.0.biases", "ngram_embedding.0.other_b");
    defer a.free(unquant2);
    try std.testing.expectError(error.IncompleteFlashAffine, admitHip(a, unquant2, &c));
}

/// Returns the MTP tensor root when config declares MTP layers and the index holds them.
pub fn optionalMtpRoot(map: std.json.ObjectMap, layers: usize) ?[]const u8 {
    if (layers == 0) return null;
    if (hasMtp(map)) return mtpRoot(map);
    std.log.warn("Flash Next HIP: config declares MTP layers, but index has no mtp.* tensors; serving without MTP drafting", .{});
    return null;
}
