//! GGUF Q4_K admission for Muse Glimmer 1.5: one GGUF whose metadata, names, kinds and shapes match config.json.
const std = @import("std");
const gguf = @import("core_bridge").gguf;
const config = @import("config.zig");
const q4k = @import("q4k.zig");

pub const arch = "muse_glimmer";

pub const Error = error{
    AmbiguousGguf,
    NotMuseGlimmerGguf,
    SplitGguf,
    GgufConfigMismatch,
    MissingTensor,
    UnexpectedTensor,
    UnsupportedTensorKind,
    TensorShape,
    TensorAlignment,
    InexactNorm,
    OutOfMemory,
};

/// Where the text weights come from: the BF16 safetensors as before, or the one GGUF in the directory.
pub const Weights = union(enum) { safetensors, gguf: []const u8 };

/// Exactly one `*.gguf` (any case, as the server's refusal reads it) selects GGUF text weights.
pub fn detect(names: []const []const u8) Error!Weights {
    var found: ?[]const u8 = null;
    for (names) |n| {
        if (n.len <= 5 or !std.ascii.eqlIgnoreCase(n[n.len - 5 ..], ".gguf")) continue;
        if (found != null) return error.AmbiguousGguf;
        found = n;
    }
    return if (found) |n| .{ .gguf = n } else .safetensors;
}

/// One tensor's absolute byte range in the GGUF file and its stored kind.
pub const Slot = struct { offset: u64, bytes: u64, kind: gguf.TensorKind };

pub const Layer = struct {
    input_norm: Slot,
    q_proj: Slot,
    k_proj: Slot,
    v_proj: Slot,
    gate_proj: Slot,
    o_proj: Slot,
    post_attn_norm: Slot,
    pre_ffn_norm: Slot,
    mlp_gate: Slot,
    mlp_up: Slot,
    mlp_down: Slot,
    post_ffn_norm: Slot,
};

pub const Plan = struct {
    embed: Slot,
    final_norm: Slot,
    lm_head: Slot,
    layers: []Layer,

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        a.free(p.layers);
    }
};

/// A refusal owns its bounded tensor name inline; only the reason borrows static text.
pub const Problem = struct {
    name_buf: [128]u8 = @splat(0),
    name_len: u8 = 0,
    why: []const u8 = "",
    pub fn name(p: *const Problem) []const u8 {
        return p.name_buf[0..p.name_len];
    }
};

pub const Class = enum { q4k, bf16, norm };

pub const Spec = struct { gguf: []const u8, field: []const u8, class: Class };

/// GGUF Q4_K layer tensor names, destination fields and admitted kinds.
pub const layer_specs = [_]Spec{
    .{ .gguf = "attn_norm", .field = "input_norm", .class = .norm },
    .{ .gguf = "attn_q", .field = "q_proj", .class = .q4k },
    .{ .gguf = "attn_k", .field = "k_proj", .class = .q4k },
    .{ .gguf = "attn_v", .field = "v_proj", .class = .q4k },
    .{ .gguf = "attn_gate", .field = "gate_proj", .class = .q4k },
    .{ .gguf = "attn_output", .field = "o_proj", .class = .q4k },
    .{ .gguf = "post_attention_norm", .field = "post_attn_norm", .class = .norm },
    .{ .gguf = "ffn_norm", .field = "pre_ffn_norm", .class = .norm },
    .{ .gguf = "ffn_gate", .field = "mlp_gate", .class = .q4k },
    .{ .gguf = "ffn_up", .field = "mlp_up", .class = .q4k },
    .{ .gguf = "ffn_down", .field = "mlp_down", .class = .q4k },
    .{ .gguf = "post_ffw_norm", .field = "post_ffn_norm", .class = .norm },
};

/// Contiguous dimension first, as GGUF stores it: `{K, N}` for a projection, `{H, 1}` for a norm.
pub fn layerShape(c: config.Config, field: []const u8) [2]u64 {
    const H: u64 = c.hidden;
    const I: u64 = c.intermediate;
    const Q: u64 = c.qDim();
    const KV: u64 = c.kvDim();
    const eq = std.mem.eql;
    if (eq(u8, field, "q_proj") or eq(u8, field, "gate_proj")) return .{ H, Q };
    if (eq(u8, field, "k_proj") or eq(u8, field, "v_proj")) return .{ H, KV };
    if (eq(u8, field, "o_proj")) return .{ Q, H };
    if (eq(u8, field, "mlp_gate") or eq(u8, field, "mlp_up")) return .{ H, I };
    if (eq(u8, field, "mlp_down")) return .{ I, H };
    return .{ H, 1 };
}

fn fail(problem: *Problem, name: []const u8, why: []const u8, err: Error) Error {
    problem.* = .{ .why = why };
    const n = @min(name.len, problem.name_buf.len);
    @memcpy(problem.name_buf[0..n], name[0..n]);
    problem.name_len = @intCast(n);
    return err;
}

fn need(doc: *const gguf.Document, problem: *Problem, key: []const u8, want: u64) Error!void {
    const v = doc.get(key) orelse return fail(problem, key, "required metadata is missing", error.GgufConfigMismatch);
    const got = v.unsigned() catch return fail(problem, key, "metadata is not an unsigned integer", error.GgufConfigMismatch);
    if (got != want) return fail(problem, key, "metadata disagrees with config.json", error.GgufConfigMismatch);
}

fn optional(doc: *const gguf.Document, problem: *Problem, key: []const u8, want: u64) Error!void {
    if (doc.get(key) != null) try need(doc, problem, key, want);
}

fn metadata(c: config.Config, doc: *const gguf.Document, problem: *Problem) Error!void {
    const a = doc.get("general.architecture") orelse return fail(problem, "general.architecture", "missing", error.NotMuseGlimmerGguf);
    if (a != .string or !std.mem.eql(u8, a.string, arch)) return fail(problem, "general.architecture", "is not muse_glimmer", error.NotMuseGlimmerGguf);
    if (doc.get("split.count")) |v| {
        const n = v.unsigned() catch return fail(problem, "split.count", "is not an unsigned integer", error.SplitGguf);
        if (n != 1) return fail(problem, "split.count", "split GGUF files are not admitted", error.SplitGguf);
    }
    try need(doc, problem, arch ++ ".block_count", c.layers);
    try need(doc, problem, arch ++ ".embedding_length", c.hidden);
    try need(doc, problem, arch ++ ".feed_forward_length", c.intermediate);
    try need(doc, problem, arch ++ ".attention.head_count", c.n_heads);
    try need(doc, problem, arch ++ ".attention.head_count_kv", c.n_kv);
    try optional(doc, problem, arch ++ ".attention.key_length", c.head_dim);
    try optional(doc, problem, arch ++ ".attention.value_length", c.head_dim);
    try optional(doc, problem, arch ++ ".context_length", c.max_pos);
    try optional(doc, problem, arch ++ ".vocab_size", c.vocab);
}

/// Every F32 norm value must already be a BF16 value, so the BF16 copy the kernels read is exact.
fn exactNorm(t: gguf.Tensor) bool {
    if (t.kind == .bf16) return true;
    var i: usize = 0;
    while (i < t.bytes.len) : (i += 4) {
        if (std.mem.readInt(u32, t.bytes[i..][0..4], .little) & 0xFFFF != 0) return false;
    }
    return true;
}

fn slot(doc: *const gguf.Document, problem: *Problem, name: []const u8, class: Class, shape: [2]u64) Error!Slot {
    const t = doc.getTensor(name) orelse return fail(problem, name, "tensor is missing", error.MissingTensor);
    const ok = switch (class) {
        .q4k => t.kind == .q4_k,
        .bf16 => t.kind == .bf16,
        .norm => t.kind == .f32 or t.kind == .bf16,
    };
    if (!ok) return fail(problem, t.name, switch (class) {
        .q4k => "projection must be Q4_K",
        .bf16 => "embedding and output must be BF16 (DFlash-2 and the BF16 LM head read them)",
        .norm => "norm must be F32 or BF16",
    }, error.UnsupportedTensorKind);
    const rank: u8 = if (shape[1] == 1) 1 else 2;
    if (t.rank != rank or t.shape[0] != shape[0] or (rank == 2 and t.shape[1] != shape[1]))
        return fail(problem, t.name, "shape disagrees with config.json", error.TensorShape);
    if (class == .norm and !exactNorm(t)) return fail(problem, t.name, "F32 norm values are not exact BF16", error.InexactNorm);
    const absolute = doc.data_offset + t.offset;
    if (class == .bf16 and absolute % 2 != 0)
        return fail(problem, t.name, "BF16 tensor offset must be aligned to two bytes", error.TensorAlignment);
    return .{ .offset = absolute, .bytes = t.len, .kind = t.kind };
}

/// Checks the GGUF against `c` and returns every tensor's place; nothing is read but norm values.
pub fn admit(a: std.mem.Allocator, c: config.Config, doc: *const gguf.Document, problem: *Problem) Error!Plan {
    try metadata(c, doc, problem);
    if (c.hidden % q4k.block_values != 0 or c.intermediate % q4k.block_values != 0 or c.qDim() % q4k.block_values != 0)
        return fail(problem, "config.json", "hidden, intermediate and query widths must be multiples of 256", error.TensorShape);
    const expected = 3 + @as(usize, c.layers) * layer_specs.len;
    var name_buf: [96]u8 = undefined;
    const layers = try a.alloc(Layer, c.layers);
    errdefer a.free(layers);
    for (layers, 0..) |*lay, li| {
        inline for (layer_specs) |s| {
            const name = std.fmt.bufPrint(&name_buf, "blk.{d}.{s}.weight", .{ li, s.gguf }) catch unreachable;
            @field(lay, s.field) = try slot(doc, problem, name, s.class, layerShape(c, s.field));
        }
    }
    const V: u64 = c.vocab;
    const plan: Plan = .{
        .embed = try slot(doc, problem, "token_embd.weight", .bf16, .{ c.hidden, V }),
        .final_norm = try slot(doc, problem, "output_norm.weight", .norm, .{ c.hidden, 1 }),
        .lm_head = try slot(doc, problem, "output.weight", .bf16, .{ c.hidden, V }),
        .layers = layers,
    };
    if (doc.tensors.len != expected) {
        for (doc.tensors) |t| if (!known(c, t.name)) return fail(problem, t.name, "tensor is not part of the text model", error.UnexpectedTensor);
        return fail(problem, "", "tensor count disagrees with config.json", error.UnexpectedTensor);
    }
    return plan;
}

fn known(c: config.Config, name: []const u8) bool {
    if (std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "output_norm.weight") or std.mem.eql(u8, name, "output.weight")) return true;
    if (!std.mem.startsWith(u8, name, "blk.")) return false;
    const dot = std.mem.indexOfScalarPos(u8, name, 4, '.') orelse return false;
    const li = std.fmt.parseInt(u32, name[4..dot], 10) catch return false;
    if (li >= c.layers or name[4] == '+' or (name[4] == '0' and dot > 5)) return false;
    inline for (layer_specs) |s| {
        if (std.mem.eql(u8, name[dot + 1 ..], s.gguf ++ ".weight")) return true;
    }
    return false;
}
