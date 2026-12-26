//! Fail-closed GGUF v3 serving admission: architecture, metadata, tokenizer and tensor plan checks.
const std = @import("std");
const g = @import("gguf.zig");
const Allocator = std.mem.Allocator;

/// Supported GGUF architectures and their canonical TensorFold model_type names.
pub const Architecture = enum {
    llama,
    mistral,
    qwen2,
    qwen3,
    qwen3moe,
    qwen35,

    pub const supported_list = "llama, mistral, qwen2, qwen3, qwen3moe, qwen35";

    /// Maps GGUF general.architecture to a supported family, or null when unsupported.
    pub fn fromGguf(name: []const u8) ?Architecture {
        if (std.mem.eql(u8, name, "llama")) return .llama;
        if (std.mem.eql(u8, name, "mistral") or std.mem.eql(u8, name, "mistral3")) return .mistral;
        if (std.mem.eql(u8, name, "qwen2")) return .qwen2;
        if (std.mem.eql(u8, name, "qwen3")) return .qwen3;
        if (std.mem.eql(u8, name, "qwen3moe")) return .qwen3moe;
        if (std.mem.eql(u8, name, "qwen35")) return .qwen35;
        return null;
    }

    /// Canonical TensorFold model_type string used by serving, routing and family dispatch.
    pub fn modelType(arch: Architecture) []const u8 {
        return switch (arch) {
            .llama => "llama",
            .mistral => "mistral",
            .qwen2 => "qwen2",
            .qwen3 => "qwen3",
            .qwen3moe => "qwen3_moe",
            .qwen35 => "qwen3_5",
        };
    }

    /// True for standard dense GQA decoder architectures runnable by the host GGUF forward path.
    pub fn isStandardDense(arch: Architecture) bool {
        return switch (arch) {
            .llama, .mistral, .qwen2, .qwen3 => true,
            .qwen3moe, .qwen35 => false,
        };
    }
};

/// Layers a window pattern names, one bit a layer; block_count is bounded by the same 512.
pub const LayerMask = std.bit_set.StaticBitSet(512);

/// Verified summary of an admitted GGUF v3 checkpoint.
pub const Admitted = struct {
    architecture: Architecture,
    gguf_architecture: []const u8,
    model_type: []const u8,
    layers: u32,
    hidden: u32,
    intermediate: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    vocab_size: u32,
    embedding_rows: u32,
    context_length: u32,
    rope_freq_base: f64,
    rms_norm_eps: f32,
    /// Newest keys a row attends to, itself included; null attends to every key.
    sliding_window: ?u32 = null,
    /// Layers that read every key although `sliding_window` is set (attention.sliding_window_pattern).
    full_layers: LayerMask = .empty,
    expert_count: u32 = 0,
    expert_used_count: u32 = 0,
    ssm_conv_kernel: u32 = 0,
    ssm_state_size: u32 = 0,
    ssm_group_count: u32 = 0,
    ssm_time_step_rank: u32 = 0,
    ssm_inner_size: u32 = 0,
    tied_embeddings: bool = false,
    has_chat_template: bool = false,
    tokenizer_model: []const u8 = "gpt2",
    tensor_count: usize = 0,
    quantized_tensors: usize = 0,
    dense_tensors: usize = 0,
    total_tensor_bytes: u64 = 0,
    quant_mask: u32 = 0,

    /// The first cached key a row at `pos` reads on `layer`.
    pub fn firstKey(info: Admitted, layer: usize, pos: usize) usize {
        const window = info.sliding_window orelse return 0;
        return if (info.full_layers.isSet(layer)) 0 else (pos + 1) -| window;
    }
};

pub const Error = error{ OutOfMemory, Refused };

/// Case-insensitive .gguf path suffix check.
pub fn isGgufPath(path: []const u8) bool {
    return path.len >= 5 and std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
}

/// True for unquantized floating-point tensor types admitted directly without repacking.
pub fn isDenseKind(kind: g.TensorKind) bool {
    return switch (kind) {
        .f32, .f16, .bf16 => true,
        else => false,
    };
}

/// True for the ten plain GGML block quantizations with bit-exact affine repack and dequant.
pub fn isQuantKind(kind: g.TensorKind) bool {
    return switch (kind) {
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

/// True when `kind` is admitted for native GGUF serving.
pub fn isSupportedKind(kind: g.TensorKind) bool {
    return isDenseKind(kind) or isQuantKind(kind);
}

/// Human-readable lowercase name for known GGML type ids outside the admitted enum set.
pub fn ggmlTypeName(id: u32) ?[]const u8 {
    return switch (id) {
        16 => "iq2_xxs",
        17 => "iq2_xs",
        18 => "iq3_xxs",
        19 => "iq1_s",
        20 => "iq4_nl",
        21 => "iq3_s",
        22 => "iq2_s",
        23 => "iq4_xs",
        29 => "iq1_m",
        34 => "tq1_0",
        35 => "tq2_0",
        39 => "mxfp4",
        else => null,
    };
}

fn refuse(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) Error {
    problem.* = try std.fmt.allocPrint(a, fmt, args);
    return error.Refused;
}

/// Formats parse errors from g.Document.parseDiagnosed or g.File.openDiagnosed into a clear message.
pub fn describeParseError(a: Allocator, err: anyerror, unsupported: g.UnsupportedTensor, path: ?[]const u8) Allocator.Error![]const u8 {
    if (err == error.UnsupportedTensorType and unsupported.name.len > 0) {
        if (ggmlTypeName(unsupported.kind)) |label| {
            return std.fmt.allocPrint(a, "GGUF: tensor '{s}' uses unsupported GGML type {d} ({s}); supported types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K", .{ unsupported.name, unsupported.kind, label });
        }
        return std.fmt.allocPrint(a, "GGUF: tensor '{s}' uses unsupported GGML type {d}", .{ unsupported.name, unsupported.kind });
    }
    if (err == error.FileNotFound) {
        if (path) |p| return std.fmt.allocPrint(a, "GGUF file not found: {s}", .{p});
        return a.dupe(u8, "GGUF file not found");
    }
    const reason = switch (err) {
        error.BadGgufMagic => "not a valid GGUF container (bad magic bytes)",
        error.UnsupportedGgufVersion => "only GGUF v3 containers are supported",
        error.TruncatedInput, error.TruncatedAlignmentPadding => "truncated GGUF container",
        error.TensorCountExceedsFile, error.MetadataCountExceedsFile, error.ArrayCountExceedsFile => "malformed GGUF header count exceeds file size",
        error.TooManyTensors, error.TooManyMetadataEntries, error.TooManyArrayElements, error.MetadataTooLarge, error.ArrayNestingTooDeep => "GGUF metadata exceeds safety limits",
        error.TensorShapeOverflow, error.TensorOffsetOverflow, error.TensorOutsideFile, error.UnalignedTensorOffset, error.OverlappingTensors => "malformed GGUF tensor layout or out-of-bounds offset",
        error.InvalidTensorName, error.InvalidTensorRank, error.ZeroTensorDimension, error.InvalidBlockShape, error.DuplicateTensorName => "malformed GGUF tensor descriptor",
        error.InvalidMetadataKey, error.DuplicateMetadataKey, error.UnknownMetadataType, error.InvalidBoolean, error.InvalidAlignment, error.InvalidAlignmentType => "malformed GGUF metadata entry",
        error.GgufFileTooLarge => "GGUF file exceeds addressable size",
        error.GgufFileChanged => "GGUF file changed while being inspected",
        else => @errorName(err),
    };
    if (path) |p| return std.fmt.allocPrint(a, "GGUF ({s}): {s}", .{ p, reason });
    return std.fmt.allocPrint(a, "GGUF: {s}", .{reason});
}

/// Validates and admits a GGUF file on disk; allocates strings and refusal messages in `a`.
pub fn inspectFile(a: Allocator, gpa: Allocator, io: std.Io, path: []const u8, problem: *[]const u8) Error!Admitted {
    var unsupported: g.FileUnsupported = .{};
    var file = g.File.openDiagnosed(gpa, io, path, .{}, &unsupported) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try describeParseError(a, err, unsupported.toBorrowed(), path);
        return error.Refused;
    };
    defer file.close(io);
    return inspectDocument(a, &file.document, problem);
}

/// Validates and admits an in-memory GGUF v3 buffer; allocates strings and refusal messages in `a`.
pub fn inspectBytes(a: Allocator, gpa: Allocator, bytes: []const u8, problem: *[]const u8) Error!Admitted {
    var unsupported: g.UnsupportedTensor = .{};
    var doc = g.Document.parseDiagnosed(gpa, bytes, .{}, &unsupported) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        problem.* = try describeParseError(a, err, unsupported, null);
        return error.Refused;
    };
    defer doc.deinit();
    return inspectDocument(a, &doc, problem);
}

fn requireU32(a: Allocator, doc: *const g.Document, arch: []const u8, suffix: []const u8, max_val: u32, problem: *[]const u8) Error!u32 {
    const val = g.views.scoped(doc, arch, suffix) orelse
        return refuse(a, problem, "GGUF: missing required metadata '{s}.{s}'", .{ arch, suffix });
    const n = val.unsigned() catch
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' must be an unsigned integer", .{ arch, suffix });
    if (n == 0 or n > max_val)
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' value {d} is out of bounds (1..{d})", .{ arch, suffix, n, max_val });
    return @intCast(n);
}

fn optionalU32(a: Allocator, doc: *const g.Document, arch: []const u8, suffix: []const u8, max_val: u32, problem: *[]const u8) Error!?u32 {
    const val = g.views.scoped(doc, arch, suffix) orelse return null;
    const n = val.unsigned() catch
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' must be an unsigned integer", .{ arch, suffix });
    if (n == 0 or n > max_val)
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' value {d} is out of bounds (1..{d})", .{ arch, suffix, n, max_val });
    return @intCast(n);
}

/// A window's keys and the layers that read every key despite it.
const Window = struct { keys: u32, full: LayerMask };

/// The window and its layers; null hides no key: no window, 0, one as long as the context, or no sliding layer.
fn slidingWindow(a: Allocator, doc: *const g.Document, arch: []const u8, layers: u32, context: u32, problem: *[]const u8) Error!?Window {
    const val = g.views.scoped(doc, arch, "attention.sliding_window") orelse return null;
    const n = val.unsigned() catch
        return refuse(a, problem, "GGUF: metadata '{s}.attention.sliding_window' must be an unsigned integer", .{arch});
    if (n == 0 or n >= context) return null;
    var full: LayerMask = .empty;
    // llama.cpp writes one boolean a layer, true where the layer slides; with no pattern every layer slides
    if (g.views.scoped(doc, arch, "attention.sliding_window_pattern")) |p| {
        if (p != .array or p.array.kind != .boolean or p.array.len != layers)
            return refuse(a, problem, "GGUF: {s}.attention.sliding_window_pattern must hold {d} booleans, one a layer", .{ arch, layers });
        var it = p.array.iterator();
        for (0..layers) |l| {
            const b = (it.next() catch return refuse(a, problem, "GGUF: corrupt {s}.attention.sliding_window_pattern", .{arch})).?;
            full.setValue(l, !b.boolean);
        }
        if (full.count() == layers) return null;
    }
    return .{ .keys = @intCast(n), .full = full };
}

fn requirePositiveFloat(a: Allocator, doc: *const g.Document, arch: []const u8, suffix: []const u8, problem: *[]const u8) Error!f64 {
    const val = g.views.scoped(doc, arch, suffix) orelse
        return refuse(a, problem, "GGUF: missing required metadata '{s}.{s}'", .{ arch, suffix });
    const f = val.float() catch
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' must be a floating-point number", .{ arch, suffix });
    if (!std.math.isFinite(f) or f <= 0)
        return refuse(a, problem, "GGUF: metadata '{s}.{s}' must be finite and positive", .{ arch, suffix });
    return f;
}

fn checkSplit(a: Allocator, doc: *const g.Document, problem: *[]const u8) Error!void {
    const split = doc.get("split.count") orelse return;
    const count = split.unsigned() catch
        return refuse(a, problem, "GGUF: split.count must be an unsigned integer", .{});
    if (count > 1)
        return refuse(a, problem, "GGUF: split GGUF checkpoints (split.count={d}) are not supported yet; merge shards into a single .gguf file", .{count});
}

fn isNonMatrixName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "norm.weight") or
        std.mem.endsWith(u8, name, ".bias") or
        std.mem.endsWith(u8, name, ".ssm_a") or
        std.mem.eql(u8, name, "ssm_a");
}

fn checkTokenizer(a: Allocator, doc: *const g.Document, problem: *[]const u8) Error!struct { vocab: u32, model: []const u8, has_template: bool } {
    const tok = doc.tokenizer() catch |err|
        return refuse(a, problem, "GGUF: invalid tokenizer metadata ({s})", .{@errorName(err)});
    const tokens = tok.tokens orelse
        return refuse(a, problem, "GGUF: missing required tokenizer metadata 'tokenizer.ggml.tokens'", .{});
    if (tokens.len == 0 or tokens.len > 16_777_216)
        return refuse(a, problem, "GGUF: tokenizer.ggml.tokens count {d} is out of bounds", .{tokens.len});
    const model = tok.model orelse "gpt2";
    const ok_model = std.mem.eql(u8, model, "gpt2") or
        std.mem.eql(u8, model, "llama") or
        std.mem.eql(u8, model, "spm") or
        std.mem.eql(u8, model, "t5");
    if (!ok_model)
        return refuse(a, problem, "GGUF: unsupported tokenizer.ggml.model '{s}' (supported: gpt2, llama, spm, t5)", .{model});
    for ([_][]const u8{ "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id", "tokenizer.ggml.unk_token_id", "tokenizer.ggml.padding_token_id" }) |key| {
        if (doc.get(key)) |v| {
            const id = v.unsigned() catch return refuse(a, problem, "GGUF: '{s}' must be an unsigned integer", .{key});
            if (id >= tokens.len) return refuse(a, problem, "GGUF: '{s}' ({d}) exceeds vocabulary size {d}", .{ key, id, tokens.len });
        }
    }
    var has_template = false;
    if (doc.get("tokenizer.chat_template")) |ct| {
        if (ct != .string) return refuse(a, problem, "GGUF: 'tokenizer.chat_template' must be a string", .{});
        has_template = ct.string.len > 0;
    }
    return .{ .vocab = @intCast(tokens.len), .model = try a.dupe(u8, model), .has_template = has_template };
}

fn requireTensor1D(a: Allocator, doc: *const g.Document, name: []const u8, dim0: u64, problem: *[]const u8) Error!g.Tensor {
    const t = doc.getTensor(name) orelse
        return refuse(a, problem, "GGUF: missing required tensor '{s}'", .{name});
    if (t.rank != 1 or t.shape[0] != dim0)
        return refuse(a, problem, "GGUF: tensor '{s}' has shape [{d}] (rank {d}), expected [{d}]", .{ name, t.shape[0], t.rank, dim0 });
    if (!isDenseKind(t.kind))
        return refuse(a, problem, "GGUF: 1D norm/vector tensor '{s}' must be dense (F32/F16/BF16), got {s}", .{ name, @tagName(t.kind) });
    return t;
}

fn requireTensor2D(a: Allocator, doc: *const g.Document, name: []const u8, dim0: u64, dim1: u64, problem: *[]const u8) Error!g.Tensor {
    const t = doc.getTensor(name) orelse
        return refuse(a, problem, "GGUF: missing required tensor '{s}'", .{name});
    if (t.rank != 2 or t.shape[0] != dim0 or t.shape[1] != dim1)
        return refuse(a, problem, "GGUF: tensor '{s}' has shape [{d}, {d}] (rank {d}), expected [{d}, {d}]", .{ name, t.shape[0], t.shape[1], t.rank, dim0, dim1 });
    return t;
}

fn checkOptionalBias(a: Allocator, doc: *const g.Document, name: []const u8, dim0: u64, problem: *[]const u8) Error!void {
    if (doc.getTensor(name) == null) return;
    _ = try requireTensor1D(a, doc, name, dim0, problem);
}

fn checkDenseLayer(a: Allocator, doc: *const g.Document, info: Admitted, layer: u32, problem: *[]const u8) Error!void {
    var buf: [96]u8 = undefined;
    const attn_norm = std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{layer}) catch unreachable;
    _ = try requireTensor1D(a, doc, attn_norm, info.hidden, problem);

    const ffn_norm = std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{layer}) catch unreachable;
    if (doc.getTensor(ffn_norm) != null) {
        _ = try requireTensor1D(a, doc, ffn_norm, info.hidden, problem);
    } else {
        const post_norm = std.fmt.bufPrint(&buf, "blk.{d}.post_attention_norm.weight", .{layer}) catch unreachable;
        _ = try requireTensor1D(a, doc, post_norm, info.hidden, problem);
    }

    const q_dim: u64 = @as(u64, info.heads) * info.head_dim;
    const kv_dim: u64 = @as(u64, info.kv_heads) * info.head_dim;
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{layer}) catch unreachable, info.hidden, q_dim, problem);
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{layer}) catch unreachable, info.hidden, kv_dim, problem);
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{layer}) catch unreachable, info.hidden, kv_dim, problem);
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{layer}) catch unreachable, q_dim, info.hidden, problem);
    try checkOptionalBias(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_q.bias", .{layer}) catch unreachable, q_dim, problem);
    try checkOptionalBias(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_k.bias", .{layer}) catch unreachable, kv_dim, problem);
    try checkOptionalBias(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_v.bias", .{layer}) catch unreachable, kv_dim, problem);
    try checkOptionalBias(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_output.bias", .{layer}) catch unreachable, info.hidden, problem);
    // The forward pass skips an absent q/k norm, so Qwen3 must carry both; other dense families may omit them.
    for ([_][]const u8{ "attn_q_norm.weight", "attn_k_norm.weight" }) |suffix| {
        const name = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
        if (info.architecture == .qwen3 or doc.getTensor(name) != null)
            _ = try requireTensor1D(a, doc, name, info.head_dim, problem);
    }

    if (info.architecture == .qwen3moe) {
        _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_inp.weight", .{layer}) catch unreachable, info.hidden, info.expert_count, problem);
        const stacked = std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate_exps.weight", .{layer}) catch unreachable;
        if (doc.getTensor(stacked)) |t| {
            if (t.rank != 3 or t.shape[0] != info.hidden or t.shape[1] != info.intermediate or t.shape[2] != info.expert_count)
                return refuse(a, problem, "GGUF: tensor '{s}' has unexpected MoE expert shape", .{stacked});
            for ([_][]const u8{ "ffn_up_exps.weight", "ffn_down_exps.weight" }) |suffix| {
                const ename = std.fmt.bufPrint(&buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
                const et = doc.getTensor(ename) orelse return refuse(a, problem, "GGUF: missing required tensor '{s}'", .{ename});
                const e0: u64 = if (suffix[4] == 'd') info.intermediate else info.hidden;
                const e1: u64 = if (suffix[4] == 'd') info.hidden else info.intermediate;
                if (et.rank != 3 or et.shape[0] != e0 or et.shape[1] != e1 or et.shape[2] != info.expert_count)
                    return refuse(a, problem, "GGUF: tensor '{s}' has unexpected MoE expert shape", .{ename});
            }
        } else {
            for (0..info.expert_count) |e| {
                _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.{d}.weight", .{ layer, e }) catch unreachable, info.hidden, info.intermediate, problem);
                _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.{d}.weight", .{ layer, e }) catch unreachable, info.hidden, info.intermediate, problem);
                _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.{d}.weight", .{ layer, e }) catch unreachable, info.intermediate, info.hidden, problem);
            }
        }
        return;
    }

    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{layer}) catch unreachable, info.hidden, info.intermediate, problem);
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{layer}) catch unreachable, info.hidden, info.intermediate, problem);
    _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{layer}) catch unreachable, info.intermediate, info.hidden, problem);
}

fn checkQwen35Layers(a: Allocator, doc: *const g.Document, info: Admitted, problem: *[]const u8) Error!void {
    const interval = try optionalU32(a, doc, info.gguf_architecture, "full_attention_interval", 512, problem);
    const recurrent = g.views.scoped(doc, info.gguf_architecture, "attention.recurrent_layers");
    if (interval == null and recurrent == null)
        return refuse(a, problem, "GGUF: missing required metadata '{s}.full_attention_interval' or 'attention.recurrent_layers'", .{info.gguf_architecture});
    if (recurrent) |r| {
        if (r != .array or r.array.kind != .boolean or r.array.len != info.layers)
            return refuse(a, problem, "GGUF: '{s}.attention.recurrent_layers' must have {d} booleans", .{ info.gguf_architecture, info.layers });
    }
    var it = if (recurrent) |r| r.array.iterator() else null;
    const dv: u64 = info.ssm_inner_size / info.ssm_time_step_rank;
    const gdn_qkv: u64 = 2 * @as(u64, info.ssm_group_count) * info.ssm_state_size + info.ssm_inner_size;
    var buf: [96]u8 = undefined;
    for (0..info.layers) |l| {
        const is_linear = if (it) |*iter| (iter.next() catch return refuse(a, problem, "GGUF: corrupt recurrent_layers array", .{})).?.boolean else ((l + 1) % interval.? != 0);
        if (interval) |n| if (recurrent != null and is_linear == ((l + 1) % n == 0))
            return refuse(a, problem, "GGUF: attention.recurrent_layers conflicts with full_attention_interval at layer {d}", .{l});
        _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_norm.weight", .{l}) catch unreachable, info.hidden, problem);
        const post = std.fmt.bufPrint(&buf, "blk.{d}.post_attention_norm.weight", .{l}) catch unreachable;
        if (doc.getTensor(post) != null) {
            _ = try requireTensor1D(a, doc, post, info.hidden, problem);
        } else {
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_norm.weight", .{l}) catch unreachable, info.hidden, problem);
        }
        _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_gate.weight", .{l}) catch unreachable, info.hidden, info.intermediate, problem);
        _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_up.weight", .{l}) catch unreachable, info.hidden, info.intermediate, problem);
        _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ffn_down.weight", .{l}) catch unreachable, info.intermediate, info.hidden, problem);
        if (is_linear) {
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_qkv.weight", .{l}) catch unreachable, info.hidden, gdn_qkv, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_gate.weight", .{l}) catch unreachable, info.hidden, info.ssm_inner_size, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_alpha.weight", .{l}) catch unreachable, info.hidden, info.ssm_time_step_rank, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_beta.weight", .{l}) catch unreachable, info.hidden, info.ssm_time_step_rank, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_out.weight", .{l}) catch unreachable, info.ssm_inner_size, info.hidden, problem);
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_a", .{l}) catch unreachable, info.ssm_time_step_rank, problem);
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_dt.bias", .{l}) catch unreachable, info.ssm_time_step_rank, problem);
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.ssm_norm.weight", .{l}) catch unreachable, dv, problem);
            const conv_name = std.fmt.bufPrint(&buf, "blk.{d}.ssm_conv1d.weight", .{l}) catch unreachable;
            const conv = doc.getTensor(conv_name) orelse return refuse(a, problem, "GGUF: missing required tensor '{s}'", .{conv_name});
            if (!isDenseKind(conv.kind) or conv.rank != 2 or conv.shape[0] != info.ssm_conv_kernel or conv.shape[1] != gdn_qkv)
                return refuse(a, problem, "GGUF: tensor '{s}' has unexpected shape or dtype", .{conv_name});
        } else {
            const q_dim: u64 = 2 * @as(u64, info.heads) * info.head_dim;
            const kv_dim: u64 = @as(u64, info.kv_heads) * info.head_dim;
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_q.weight", .{l}) catch unreachable, info.hidden, q_dim, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_k.weight", .{l}) catch unreachable, info.hidden, kv_dim, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_v.weight", .{l}) catch unreachable, info.hidden, kv_dim, problem);
            _ = try requireTensor2D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_output.weight", .{l}) catch unreachable, @as(u64, info.heads) * info.head_dim, info.hidden, problem);
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_q_norm.weight", .{l}) catch unreachable, info.head_dim, problem);
            _ = try requireTensor1D(a, doc, std.fmt.bufPrint(&buf, "blk.{d}.attn_k_norm.weight", .{l}) catch unreachable, info.head_dim, problem);
        }
    }
}

/// Validates a parsed GGUF v3 document against all architecture, quant, tokenizer and tensor rules.
pub fn inspectDocument(a: Allocator, doc: *const g.Document, problem: *[]const u8) Error!Admitted {
    try checkSplit(a, doc, problem);
    const arch_val = doc.get("general.architecture") orelse
        return refuse(a, problem, "GGUF: missing required metadata 'general.architecture'", .{});
    if (arch_val != .string or arch_val.string.len == 0)
        return refuse(a, problem, "GGUF: 'general.architecture' must be a non-empty string", .{});
    const arch_str = arch_val.string;
    const arch = Architecture.fromGguf(arch_str) orelse
        return refuse(a, problem, "GGUF: unsupported architecture '{s}' (supported: {s})", .{ arch_str, Architecture.supported_list });

    if (g.views.scoped(doc, arch_str, "rope.scaling.type")) |mode| {
        if (mode != .string)
            return refuse(a, problem, "GGUF: {s}.rope.scaling.type must be a string", .{arch_str});
        if (!std.mem.eql(u8, mode.string, "none"))
            return refuse(a, problem, "GGUF: unsupported {s}.rope.scaling.type '{s}' (only 'none' is implemented)", .{ arch_str, mode.string });
    }
    if (g.views.scoped(doc, arch_str, "rope.scaling.factor") != null)
        _ = try requirePositiveFloat(a, doc, arch_str, "rope.scaling.factor", problem);

    const layers = try requireU32(a, doc, arch_str, "block_count", 512, problem);
    const hidden = try requireU32(a, doc, arch_str, "embedding_length", 65536, problem);
    const heads = try requireU32(a, doc, arch_str, "attention.head_count", 1024, problem);
    const kv_heads = (try optionalU32(a, doc, arch_str, "attention.head_count_kv", heads, problem)) orelse heads;
    if (heads % kv_heads != 0)
        return refuse(a, problem, "GGUF: {s}.attention.head_count ({d}) must be divisible by head_count_kv ({d})", .{ arch_str, heads, kv_heads });
    const head_dim = if (try optionalU32(a, doc, arch_str, "attention.key_length", 4096, problem)) |kl| kl else blk: {
        if (hidden % heads != 0)
            return refuse(a, problem, "GGUF: {s}.embedding_length ({d}) is not divisible by attention.head_count ({d}) and key_length is absent", .{ arch_str, hidden, heads });
        break :blk hidden / heads;
    };
    if (try optionalU32(a, doc, arch_str, "attention.value_length", 4096, problem)) |vl| {
        if (vl != head_dim)
            return refuse(a, problem, "GGUF: {s}.attention.value_length ({d}) differs from key_length ({d})", .{ arch_str, vl, head_dim });
    }
    const context_length = try requireU32(a, doc, arch_str, "context_length", 16_777_216, problem);
    const window = try slidingWindow(a, doc, arch_str, layers, context_length, problem);
    const rope_dims = (try optionalU32(a, doc, arch_str, "rope.dimension_count", head_dim, problem)) orelse head_dim;
    if (rope_dims % 2 != 0 or rope_dims > head_dim)
        return refuse(a, problem, "GGUF: {s}.rope.dimension_count ({d}) must be even and <= head_dim ({d})", .{ arch_str, rope_dims, head_dim });
    const rope_base = if (g.views.scoped(doc, arch_str, "rope.freq_base") != null)
        try requirePositiveFloat(a, doc, arch_str, "rope.freq_base", problem)
    else if (arch == .qwen35)
        return refuse(a, problem, "GGUF: missing required metadata '{s}.rope.freq_base'", .{arch_str})
    else
        10000.0;
    const rms_eps_f64 = try requirePositiveFloat(a, doc, arch_str, "attention.layer_norm_rms_epsilon", problem);
    const rms_eps: f32 = @floatCast(rms_eps_f64);
    if (!std.math.isFinite(rms_eps) or rms_eps <= 0)
        return refuse(a, problem, "GGUF: {s}.attention.layer_norm_rms_epsilon is not representable as positive f32", .{arch_str});

    var intermediate: u32 = 0;
    var expert_count: u32 = 0;
    var expert_used: u32 = 0;
    if (arch == .qwen3moe) {
        expert_count = try requireU32(a, doc, arch_str, "expert_count", 4096, problem);
        expert_used = try requireU32(a, doc, arch_str, "expert_used_count", expert_count, problem);
        intermediate = (try optionalU32(a, doc, arch_str, "expert_feed_forward_length", 262144, problem)) orelse
            try requireU32(a, doc, arch_str, "feed_forward_length", 262144, problem);
    } else {
        intermediate = try requireU32(a, doc, arch_str, "feed_forward_length", 262144, problem);
    }

    var ssm_conv: u32 = 0;
    var ssm_state: u32 = 0;
    var ssm_groups: u32 = 0;
    var ssm_rank: u32 = 0;
    var ssm_inner: u32 = 0;
    if (arch == .qwen35) {
        ssm_conv = try requireU32(a, doc, arch_str, "ssm.conv_kernel", 64, problem);
        ssm_state = try requireU32(a, doc, arch_str, "ssm.state_size", 4096, problem);
        ssm_groups = try requireU32(a, doc, arch_str, "ssm.group_count", 1024, problem);
        ssm_rank = try requireU32(a, doc, arch_str, "ssm.time_step_rank", 1024, problem);
        ssm_inner = try requireU32(a, doc, arch_str, "ssm.inner_size", 262144, problem);
        if (ssm_inner % ssm_rank != 0)
            return refuse(a, problem, "GGUF: {s}.ssm.inner_size ({d}) is not divisible by ssm.time_step_rank ({d})", .{ arch_str, ssm_inner, ssm_rank });
    }

    const tok = try checkTokenizer(a, doc, problem);

    var quant_count: usize = 0;
    var dense_count: usize = 0;
    var total_bytes: u64 = 0;
    var quant_mask: u32 = 0;
    for (doc.tensors) |t| {
        if (!isSupportedKind(t.kind)) {
            return refuse(a, problem, "GGUF: tensor '{s}' uses unsupported quant type '{s}'; supported types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K", .{ t.name, @tagName(t.kind) });
        }
        if (isNonMatrixName(t.name) and !isDenseKind(t.kind)) {
            return refuse(a, problem, "GGUF: norm/bias tensor '{s}' must be dense (F32/F16/BF16), got '{s}'", .{ t.name, @tagName(t.kind) });
        }
        if (isQuantKind(t.kind)) quant_count += 1 else dense_count += 1;
        total_bytes += t.len;
        const bit: u5 = @intCast(@backingInt(t.kind));
        quant_mask |= @as(u32, 1) << bit;
    }

    const embd = doc.getTensor("token_embd.weight") orelse
        return refuse(a, problem, "GGUF: missing required tensor 'token_embd.weight'", .{});
    if (embd.rank != 2 or embd.shape[0] != hidden or embd.shape[1] < tok.vocab or embd.shape[1] > 16_777_216)
        return refuse(a, problem, "GGUF: tensor 'token_embd.weight' has shape [{d}, {d}] (rank {d}), expected [{d}, >={d}]", .{ embd.shape[0], embd.shape[1], embd.rank, hidden, tok.vocab });
    const embedding_rows: u32 = @intCast(embd.shape[1]);

    _ = try requireTensor1D(a, doc, "output_norm.weight", hidden, problem);
    var tied = false;
    if (doc.getTensor("output.weight")) |out_w| {
        if (out_w.rank != 2 or out_w.shape[0] != hidden or out_w.shape[1] != embedding_rows)
            return refuse(a, problem, "GGUF: tensor 'output.weight' has shape [{d}, {d}], expected [{d}, {d}]", .{ out_w.shape[0], out_w.shape[1], hidden, embedding_rows });
    } else {
        tied = true;
    }

    const info: Admitted = .{
        .architecture = arch,
        .gguf_architecture = try a.dupe(u8, arch_str),
        .model_type = arch.modelType(),
        .layers = layers,
        .hidden = hidden,
        .intermediate = intermediate,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .rope_dims = rope_dims,
        .vocab_size = tok.vocab,
        .embedding_rows = embedding_rows,
        .context_length = context_length,
        .rope_freq_base = rope_base,
        .rms_norm_eps = rms_eps,
        .sliding_window = if (window) |w| w.keys else null,
        .full_layers = if (window) |w| w.full else .empty,
        .expert_count = expert_count,
        .expert_used_count = expert_used,
        .ssm_conv_kernel = ssm_conv,
        .ssm_state_size = ssm_state,
        .ssm_group_count = ssm_groups,
        .ssm_time_step_rank = ssm_rank,
        .ssm_inner_size = ssm_inner,
        .tied_embeddings = tied,
        .has_chat_template = tok.has_template,
        .tokenizer_model = tok.model,
        .tensor_count = doc.tensors.len,
        .quantized_tensors = quant_count,
        .dense_tensors = dense_count,
        .total_tensor_bytes = total_bytes,
        .quant_mask = quant_mask,
    };

    if (arch == .qwen35) {
        try checkQwen35Layers(a, doc, info, problem);
    } else {
        for (0..layers) |l| try checkDenseLayer(a, doc, info, @intCast(l), problem);
    }
    return info;
}
