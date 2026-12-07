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

/// Backend admission rules; defaults keep Metal rules while HIP adds HF nested and FP8 PLE support.
pub const Policy = struct {
    allow_hf_nested: bool = false,
    allow_optional_mtp: bool = false,
    require_quantized_ple: bool = false,
    allow_fp8_ple: bool = false,
};

const hip_policy: Policy = .{
    .allow_hf_nested = true,
    .allow_optional_mtp = true,
    .require_quantized_ple = true,
    .allow_fp8_ple = true,
};
/// The index walk; `Runtime` is widths.Widths when each matrix's width is checked, void when only names are.
fn Check(comptime Runtime: type) type {
    return struct {
        const C = @This();
        map: std.json.ObjectMap,
        names: usize = 0,
        runtime: ?*const Runtime = null,
        refusal: ?*Refusal = null,
        policy: Policy = .{},
        legacy: bool = true,
        fp8_ple: ?bool = null,
        bf16_replicated_elems: u64 = 0,
        bf16_split_elems: u64 = 0,
        bf16_kv_elems: u64 = 0,
        bf16_shared_elems: u64 = 0,

        fn take(c: *C, name: []const u8) !void {
            if (c.map.get(name) == null) return error.MissingFlashTensor;
            c.names += 1;
        }

        fn part(c: *C, stem: []const u8, suffix: []const u8) !void {
            var buf: [256]u8 = undefined;
            try c.take(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }));
        }

        /// Validates a matrix stem and returns true when stored unquantized (no MLX scales/biases).
        fn matrix(c: *C, stem: []const u8) !bool {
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
                return false;
            }
            return true;
        }

        fn proj(c: *C, stem: []const u8, suffix: []const u8, bucket: ?*u64, elems: u64) !void {
            var buf: [256]u8 = undefined;
            if (try c.matrix(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }))) {
                if (bucket) |b| b.* += elems;
            }
        }

        fn hc(c: *C, cfg: *const Config, stem: []const u8, inject: bool) !void {
            const wide: u64 = try cfg.wide();
            try c.part(stem, "hc_norm.weight");
            for ([_][]const u8{ "input_mix_weight_down", "input_mix_weight_up" }) |suffix| {
                try c.proj(stem, suffix, &c.bf16_replicated_elems, @as(u64, cfg.hc_lowrank) * wide);
            }
            if (inject) {
                const inj_elems = @as(u64, cfg.hc_count) * wide;
                if (!c.legacy) {
                    var buf: [256]u8 = undefined;
                    const has_inject =
                        c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.weight", .{stem})) != null or
                        c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.scales", .{stem})) != null or
                        c.map.get(try std.fmt.bufPrint(&buf, "{s}.block_inject_weight.biases", .{stem})) != null;
                    if (has_inject) try c.proj(stem, "block_inject_weight", &c.bf16_replicated_elems, inj_elems);
                } else try c.proj(stem, "block_inject_weight", &c.bf16_replicated_elems, inj_elems);
            }
        }

        fn layer(c: *C, cfg: *const Config, stem: []const u8, kind: @import("config.zig").Kind, tfq3_routed: bool) !void {
            const d: u64 = cfg.hidden;
            var buf: [256]u8 = undefined;
            for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |suffix| {
                try c.hc(cfg, try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix }), true);
            }
            try c.proj(stem, "mlp.gate", null, 0);
            try c.proj(stem, "mlp.shared_expert_gate", &c.bf16_shared_elems, d);
            for ([_][]const u8{ "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" }) |s|
                try c.proj(stem, s, &c.bf16_shared_elems, @as(u64, cfg.shared_width) * d);
            if (!tfq3_routed) {
                const exp_elems = @as(u64, cfg.experts) * @as(u64, cfg.expert_width) * d;
                for ([_][]const u8{ "mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj", "mlp.switch_mlp.down_proj" }) |s|
                    try c.proj(stem, s, &c.bf16_split_elems, exp_elems);
            }
            if (kind == .linear_attention) {
                const keys: u64 = try cfg.keyWidth();
                const values: u64 = try cfg.valueWidth();
                try c.proj(stem, "linear_attn.in_proj_qkv", &c.bf16_split_elems, (2 * keys + values) * d);
                try c.proj(stem, "linear_attn.in_proj_z", &c.bf16_split_elems, values * d);
                try c.proj(stem, "linear_attn.in_proj_b", &c.bf16_split_elems, @as(u64, cfg.value_heads) * d);
                try c.proj(stem, "linear_attn.in_proj_a", &c.bf16_split_elems, @as(u64, cfg.value_heads) * d);
                try c.proj(stem, "linear_attn.out_proj", &c.bf16_split_elems, d * values);
                for ([_][]const u8{ "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.conv1d.weight", "linear_attn.norm.weight" }) |s|
                    try c.part(stem, s);
            } else {
                const hd: u64 = cfg.head_dim;
                const q_elems = 2 * @as(u64, cfg.heads) * hd * d;
                const kv_elems = @as(u64, cfg.kv_heads) * hd * d;
                const idx_elems = @as(u64, cfg.index_heads + cfg.index_kv_heads) * @as(u64, cfg.index_dim) * d;
                try c.proj(stem, "self_attn.q_proj", &c.bf16_split_elems, q_elems);
                try c.proj(stem, "self_attn.k_proj", &c.bf16_kv_elems, kv_elems);
                try c.proj(stem, "self_attn.v_proj", &c.bf16_kv_elems, kv_elems);
                try c.proj(stem, "self_attn.o_proj", &c.bf16_split_elems, d * @as(u64, cfg.heads) * hd);
                try c.proj(stem, "self_attn.indexer.index_qk_proj", &c.bf16_replicated_elems, idx_elems);
                for ([_][]const u8{ "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }) |s|
                    try c.part(stem, s);
            }
        }

        /// An n-gram table shard: returns true for FP8 (per-tensor/128-row scale), false for MLX affine.
        fn table(c: *C, stem: []const u8, row: usize, shared_fp8_scale: bool) !bool {
            if (c.policy.allow_fp8_ple) {
                var buf: [256]u8 = undefined;
                const has_sc = c.map.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{stem})) != null;
                const has_si = c.map.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{stem})) != null;
                const has_mlx = c.map.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{stem})) != null or
                    c.map.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{stem})) != null;
                if (has_sc and has_si) return error.IncompleteFlashAffine;
                if (has_sc or has_si or shared_fp8_scale) {
                    if (has_mlx) return error.IncompleteFlashAffine;
                    try c.part(stem, "weight");
                    if (has_sc) try c.part(stem, "weight_scale");
                    if (has_si) try c.part(stem, "weight_scale_inv");
                    return true;
                }
            }
            _ = try c.matrix(stem);
            if (Runtime == void and !c.policy.require_quantized_ple) return false;
            var buf: [256]u8 = undefined;
            if (c.map.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{stem})) == null) return error.IncompleteFlashAffine;
            if (Runtime == void) return false;
            const w = c.runtime orelse return false;
            const declared = try w.of(stem);
            const width = declared orelse return false;
            if (row % width.group == 0) return false;
            if (c.refusal) |r| r.set(stem, declared);
            return error.UnsupportedFlashAffineKernel;
        }

        fn ple(c: *C, cfg: *const Config, stem: []const u8, shards: usize, spelling: []const u8, row: usize) !void {
            const wide: u64 = try cfg.wide();
            for ([_][]const u8{ "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight" }) |s| {
                try c.part(stem, s);
            }
            const consts = [_][]const u8{
                "ple_embedding.layer_multipliers",
                "ple_embedding.ngram_heads_offsets",
                "ple_embedding.ngram_heads_vocab_sizes",
            };
            var present: usize = 0;
            for (consts) |suffix| {
                var cbuf: [256]u8 = undefined;
                if (c.map.get(try std.fmt.bufPrint(&cbuf, "{s}.{s}", .{ stem, suffix })) != null) present += 1;
            }
            if (present != consts.len and (c.legacy or present != 0)) return error.MissingFlashTensor;
            c.names += present;
            try c.proj(stem, "key_proj", &c.bf16_replicated_elems, wide * @as(u64, cfg.ple_dim));
            try c.proj(stem, "value_proj", &c.bf16_replicated_elems, @as(u64, cfg.hidden) * @as(u64, cfg.ple_dim));
            var sbuf: [256]u8 = undefined;
            const shared_name = try std.fmt.bufPrint(&sbuf, "{s}.ple_embedding.ngram_embedding.weight_scale", .{stem});
            const shared_fp8 = c.policy.allow_fp8_ple and c.map.get(shared_name) != null;
            if (shared_fp8) try c.take(shared_name);
            var buf: [256]u8 = undefined;
            var name: [256]u8 = undefined;
            for (0..shards) |i| {
                const sub = try std.fmt.bufPrint(&buf, "ple_embedding.ngram_embedding.{s}{d}", .{ spelling, i });
                const is_fp8 = try c.table(try std.fmt.bufPrint(&name, "{s}.{s}", .{ stem, sub }), row, shared_fp8);
                if (c.fp8_ple) |want| {
                    if (is_fp8 != want) return error.IncompleteFlashAffine;
                } else c.fp8_ple = is_fp8;
            }
        }
    };
}

/// How a checkpoint partitions a PLE layer's n-gram embedding tables.
pub const NgramLayout = enum { sharded, per_head };

/// Where the index keeps the text model and output head: multimodal, HF nested, or top-level.
pub const Roots = struct {
    model: []const u8,
    head: []const u8,
    legacy: bool,
    top_level: bool,
};

/// Resolves the checkpoint's text model prefix and `lm_head` stem from `embed_tokens.weight`.
pub fn textRoots(map: std.json.ObjectMap) error{MissingFlashTensor}!Roots {
    const prefixed = map.get("language_model.model.embed_tokens.weight") != null;
    const hf_nested = map.get("model.language_model.embed_tokens.weight") != null;
    const bare = map.get("model.embed_tokens.weight") != null;
    if (@as(u8, @intFromBool(prefixed)) + @intFromBool(hf_nested) + @intFromBool(bare) != 1)
        return error.MissingFlashTensor;
    if (prefixed) return .{ .model = "language_model.model.", .head = "language_model.lm_head", .legacy = true, .top_level = false };
    if (hf_nested) return .{ .model = "model.language_model.", .head = "lm_head", .legacy = false, .top_level = false };
    return .{ .model = "model.", .head = "lm_head", .legacy = false, .top_level = true };
}

/// Where the index keeps the text model: `language_model.` (multimodal), `model.language_model.` (HF), or `""`.
pub fn textRoot(map: std.json.ObjectMap) error{MissingFlashTensor}![]const u8 {
    const r = try textRoots(map);
    if (r.legacy) return "language_model.";
    return if (r.top_level) "" else "model.language_model.";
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

/// Detects whether `ple_stem` holds `config.ngram_shards` equal shards or `ngramHeadCount()` per-head tables.
fn detectNgramLayout(map: std.json.ObjectMap, ple_stem: []const u8, spelling: []const u8, config: *const Config, allow_fp8: bool) !NgramLayout {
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
        const fp8_part = allow_fp8 and (std.mem.eql(u8, part, "weight_scale") or std.mem.eql(u8, part, "weight_scale_inv"));
        if (!std.mem.eql(u8, part, "weight") and !std.mem.eql(u8, part, "scales") and !std.mem.eql(u8, part, "biases") and !fp8_part) continue;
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
    return ngramLayoutWith(map, config, (try textRoots(map)).model, ngramSpelling(map), true);
}

fn ngramLayoutWith(map: std.json.ObjectMap, config: *const Config, model_prefix: []const u8, spelling: []const u8, allow_fp8: bool) !NgramLayout {
    var layout: ?NgramLayout = null;
    for (0..config.layers) |i| {
        if (!config.ple[i]) continue;
        var buf: [160]u8 = undefined;
        const ple_stem = try std.fmt.bufPrint(&buf, "{s}layers.{d}.ple", .{ model_prefix, i });
        const cur = try detectNgramLayout(map, ple_stem, spelling, config, allow_fp8);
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

pub const Inventory = struct {
    tensor_names: usize,
    required_names: usize,
    shards: usize,
    headers_verified: bool = false,
    has_mtp: bool = false,
    ngram_layout: NgramLayout = .sharded,
    bare_text: bool = false,
    fp8_ple: bool = false,
    bf16_replicated_elems: u64 = 0,
    bf16_split_elems: u64 = 0,
    bf16_kv_elems: u64 = 0,
    bf16_shared_elems: u64 = 0,
};

pub fn admit(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config) !Inventory {
    return admitWith(void, gpa, bytes, config, null, null, null, .{});
}

/// Admits a checkpoint index under HIP rules (HF nested prefix, FP8 PLE, quantized PLE, optional MTP).
pub fn admitHip(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config) !Inventory {
    return admitWith(void, gpa, bytes, config, null, null, null, hip_policy);
}

/// Each required matrix at its own module width, refused by name when no device kernel reads that width yet.
pub fn admitRuntime(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, w: anytype, refusal: *Refusal) !Inventory {
    return admitWith(@TypeOf(w.*), gpa, bytes, config, w, refusal, null, .{});
}

/// Runtime admission with optional TFQ3 routed-expert sidecar presence.
pub fn admitRuntimeTfq3(gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, w: anytype, refusal: *Refusal, tfq3: ?*const tfq3_files.Presence) !Inventory {
    return admitWith(@TypeOf(w.*), gpa, bytes, config, w, refusal, tfq3, .{});
}

fn admitWith(comptime Runtime: type, gpa: std.mem.Allocator, bytes: []const u8, config: *const Config, runtime: ?*const Runtime, refusal: ?*Refusal, tfq3: ?*const tfq3_files.Presence, policy: Policy) !Inventory {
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
    const roots = try textRoots(map.object);
    if (!policy.allow_hf_nested and !roots.legacy and !roots.top_level) return error.MissingFlashTensor;
    const spelling = ngramSpelling(map.object); // every shard is checked under this one, so an index mixing spellings is refused
    const layout = try ngramLayoutWith(map.object, config, roots.model, spelling, policy.allow_fp8_ple);
    var c = Check(Runtime){ .map = map.object, .runtime = runtime, .refusal = refusal, .policy = policy, .legacy = roots.legacy };
    const d: u64 = config.hidden;
    const vocab_elems = @as(u64, config.vocab) * d;
    var top: [128]u8 = undefined;
    if (try c.matrix(try std.fmt.bufPrint(&top, "{s}embed_tokens", .{roots.model})))
        c.bf16_replicated_elems += vocab_elems;
    if (try c.matrix(roots.head)) c.bf16_split_elems += vocab_elems;
    try c.hc(config, try std.fmt.bufPrint(&top, "{s}hyper_connection_mixer", .{roots.model}), false);
    var stem: [128]u8 = undefined;
    for (0..config.layers) |i| {
        const layer = try std.fmt.bufPrint(&stem, "{s}layers.{d}", .{ roots.model, i });
        const has_tfq3 = if (tfq3) |t| (i < tfq3_files.max_layers and t.layers[i]) else false;
        try c.layer(config, layer, try config.kind(i), has_tfq3);
        if (config.ple[i]) {
            var buf: [160]u8 = undefined;
            const heads = try config.ngramHeadCount();
            const ple_stem = try std.fmt.bufPrint(&buf, "{s}.ple", .{layer});
            try c.ple(config, ple_stem, try ngramTableCount(config, layout), spelling, config.ple_dim / heads);
        }
    }
    const is_35b = if (shape_mod.matchConfig(config)) |s| s.id == .qwen4_35b else |_| false;
    // A 35B or HIP checkpoint may ship text-only; once any MTP tensor is listed the whole head is required.
    const check_mtp = config.mtp.layers > 0 and (if (policy.allow_optional_mtp) hasMtp(map.object) else (!is_35b or hasMtp(map.object)));
    if (check_mtp) {
        const root = mtpRoot(map.object);
        for ([_][]const u8{ "fc_embedding", "fc_hidden" }) |suffix| {
            try c.proj(root, suffix, &c.bf16_replicated_elems, d * d);
        }
        for ([_][]const u8{ "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight" }) |suffix| {
            try c.part(root, suffix);
        }
        var mixer: [64]u8 = undefined;
        try c.hc(config, try std.fmt.bufPrint(&mixer, "{s}.hyper_connection_mixer", .{root}), false);
        const mtp_tfq3 = if (tfq3) |t| t.mtp else false;
        for (0..config.mtp.layers) |i| {
            const mtp_l = try std.fmt.bufPrint(&stem, "{s}.layers.{d}", .{ root, i });
            try c.layer(config, mtp_l, config.mtp.kinds[i], i == 0 and mtp_tfq3);
        }
    }
    return .{
        .tensor_names = map.object.count(),
        .required_names = c.names,
        .shards = files.count(),
        .has_mtp = check_mtp,
        .ngram_layout = layout,
        .bare_text = roots.top_level,
        .fp8_ple = c.fp8_ple orelse false,
        .bf16_replicated_elems = c.bf16_replicated_elems,
        .bf16_split_elems = c.bf16_split_elems,
        .bf16_kv_elems = c.bf16_kv_elems,
        .bf16_shared_elems = c.bf16_shared_elems,
    };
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
    try std.testing.expect(!prefixed.bare_text and bare.bare_text);
    bare.bare_text = false;
    try std.testing.expectEqual(prefixed, bare);
    const hf_model = try std.mem.replaceOwned(u8, a, bytes, "\"language_model.model.", "\"model.language_model.");
    defer a.free(hf_model);
    const hf_nested = try std.mem.replaceOwned(u8, a, hf_model, "\"language_model.lm_head.", "\"lm_head.");
    defer a.free(hf_nested);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, hf_nested, &c));
    try std.testing.expectEqual(prefixed, try admitHip(a, hf_nested, &c));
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
    // admitHip refuses unquantized PLE tables and mixed FP8 + MLX PLE shards
    const unquant1 = try std.mem.replaceOwned(u8, a, plain_ngram, "ngram_embedding.0.scales", "ngram_embedding.0.other_s");
    defer a.free(unquant1);
    const unquant2 = try std.mem.replaceOwned(u8, a, unquant1, "ngram_embedding.0.biases", "ngram_embedding.0.other_b");
    defer a.free(unquant2);
    try std.testing.expectError(error.IncompleteFlashAffine, admitHip(a, unquant2, &c));
    const hf_fused_hc = try std.mem.replaceOwned(u8, a, hf_nested, "layers.0.attn_hyper_connection.block_inject_weight.", "layers.0.attn_hyper_connection.other.");
    defer a.free(hf_fused_hc);
    try std.testing.expect((try admitHip(a, hf_fused_hc, &c)).required_names < prefixed.required_names);
    const fp8_mix_1 = try std.mem.replaceOwned(u8, a, hf_nested, "ngram_embedding.shard_0.scales", "ngram_embedding.shard_0.weight_scale_inv");
    defer a.free(fp8_mix_1);
    const fp8_mix = try std.mem.replaceOwned(u8, a, fp8_mix_1, "ngram_embedding.shard_0.biases", "ngram_embedding.shard_0.unused");
    defer a.free(fp8_mix);
    try std.testing.expectError(error.IncompleteFlashAffine, admitHip(a, fp8_mix, &c));
    // uniform FP8 PLE (per-shard weight_scale_inv or shared weight_scale) is admitted and flagged
    var fp8_all = try a.dupe(u8, hf_nested);
    defer a.free(fp8_all);
    for (0..c.ngram_shards) |si| {
        var b1: [64]u8 = undefined;
        var b2: [64]u8 = undefined;
        const tmp1 = try std.mem.replaceOwned(u8, a, fp8_all, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.scales", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.weight_scale_inv", .{si}));
        defer a.free(tmp1);
        const tmp2 = try std.mem.replaceOwned(u8, a, tmp1, try std.fmt.bufPrint(&b1, "ngram_embedding.shard_{d}.biases", .{si}), try std.fmt.bufPrint(&b2, "ngram_embedding.shard_{d}.unused", .{si}));
        a.free(fp8_all);
        fp8_all = tmp2;
    }
    try std.testing.expect((try admitHip(a, fp8_all, &c)).fp8_ple);
    const fp8_shared_s = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.weight_scale_inv", "ngram_embedding.weight_scale");
    defer a.free(fp8_shared_s);
    try std.testing.expect((try admitHip(a, fp8_shared_s, &c)).fp8_ple);
    const fp8_ambig = try std.mem.replaceOwned(u8, a, fp8_all, "ngram_embedding.shard_0.unused", "ngram_embedding.shard_0.weight_scale");
    defer a.free(fp8_ambig);
    try std.testing.expectError(error.IncompleteFlashAffine, admitHip(a, fp8_ambig, &c));
    // dense BF16 projection in a category still validates later projections and counts exact elements
    const dense_k1 = try std.mem.replaceOwned(u8, a, bytes, "model.hyper_connection_mixer.input_mix_weight_down.scales", "model.hyper_connection_mixer.input_mix_weight_down.unused_s");
    defer a.free(dense_k1);
    const dense_k2 = try std.mem.replaceOwned(u8, a, dense_k1, "model.hyper_connection_mixer.input_mix_weight_down.biases", "model.hyper_connection_mixer.input_mix_weight_down.unused_b");
    defer a.free(dense_k2);
    const inv_dense = try admit(a, dense_k2, &c);
    try std.testing.expectEqual(@as(u64, c.hc_lowrank) * (try c.wide()), inv_dense.bf16_replicated_elems);
    const dense_miss = try std.mem.replaceOwned(u8, a, dense_k2, "model.hyper_connection_mixer.input_mix_weight_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.missing");
    defer a.free(dense_miss);
    try std.testing.expectError(error.MissingFlashTensor, admit(a, dense_miss, &c));
}

/// Returns the MTP tensor root when config declares MTP layers and the index holds them.
pub fn optionalMtpRoot(map: std.json.ObjectMap, layers: usize) ?[]const u8 {
    if (layers == 0) return null;
    if (hasMtp(map)) return mtpRoot(map);
    std.log.warn("Flash Next HIP: config declares MTP layers, but index has no mtp.* tensors; serving without MTP drafting", .{});
    return null;
}
