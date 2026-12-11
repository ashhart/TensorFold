//! GLM-5.3's MLX pack as a weight map: every tensor the config implies, checked against safetensors headers.
const std = @import("std");
const st = @import("../../core/safetensors.zig");
const mlx = @import("../../core/quant/mlx_affine.zig");
const cfg = @import("config.zig");

const Config = cfg.Config;
pub const Want = mlx.Want;

/// The MTP head's names start here; `head_mark` is the tensor whose presence says the folder holds the head.
pub const head = "mtp.";
pub const head_mark = "mtp.eh_proj.weight";
pub const suffixes = [_][]const u8{ ".weight", ".scales", ".biases" };

fn proj(sink: anytype, p: []const u8, comptime module: []const u8, stack: usize, n: usize, k: usize) !void {
    var buf: [160]u8 = undefined;
    try sink.affine(try std.fmt.bufPrint(&buf, "{s}" ++ module, .{p}), .{ .stack = stack, .n = n, .k = k });
}

fn plain(sink: anytype, p: []const u8, comptime name: []const u8, dtypes: []const st.DType, dims: []const usize) !void {
    var buf: [160]u8 = undefined;
    try sink.plain(try std.fmt.bufPrint(&buf, "{s}" ++ name, .{p}), dtypes, dims);
}

fn norm(sink: anytype, p: []const u8, comptime name: []const u8, n: usize) !void {
    try plain(sink, p, name, &.{.bf16}, &.{n});
}

/// An MLP's gate, up and down under `p ++ at`, `stack` of them: [inter, hidden] twice and [hidden, inter].
fn mlp(sink: anytype, p: []const u8, comptime at: []const u8, stack: usize, hidden: usize, inter: usize) !void {
    try proj(sink, p, at ++ "gate_proj", stack, inter, hidden);
    try proj(sink, p, at ++ "up_proj", stack, inter, hidden);
    try proj(sink, p, at ++ "down_proj", stack, hidden, inter);
}

/// One layer under `p`: MLA, the DSA indexer when the layer is `full`, then the dense MLP or the routed experts.
pub fn layer(c: *const Config, sink: anytype, p: []const u8, full: bool, moe: bool) !void {
    const h: usize = c.hidden;
    const heads: usize = c.heads;
    try norm(sink, p, "input_layernorm.weight", h);
    try norm(sink, p, "post_attention_layernorm.weight", h);
    const a = "self_attn.";
    try proj(sink, p, a ++ "q_a_proj", 1, c.q_lora, h);
    try norm(sink, p, a ++ "q_a_layernorm.weight", c.q_lora);
    try proj(sink, p, a ++ "q_b_proj", 1, heads * c.qHead(), c.q_lora);
    try proj(sink, p, a ++ "kv_a_proj_with_mqa", 1, c.kv_lora + c.rope, h);
    try norm(sink, p, a ++ "kv_a_layernorm.weight", c.kv_lora);
    try proj(sink, p, a ++ "embed_q", heads, c.kv_lora, c.nope);
    try proj(sink, p, a ++ "unembed_out", heads, c.v_dim, c.kv_lora);
    try proj(sink, p, a ++ "o_proj", 1, h, heads * c.v_dim);
    if (full) {
        const x = a ++ "indexer.";
        try proj(sink, p, x ++ "wq_b", 1, @as(usize, c.i_heads) * c.i_dim, c.q_lora);
        try proj(sink, p, x ++ "wk", 1, c.i_dim, h);
        try proj(sink, p, x ++ "weights_proj", 1, c.i_heads, h);
        try norm(sink, p, x ++ "k_norm.weight", c.i_dim);
        try norm(sink, p, x ++ "k_norm.bias", c.i_dim);
    }
    if (!moe) return mlp(sink, p, "mlp.", 1, h, c.dense_inter);
    try plain(sink, p, "mlp.gate.weight", &.{.bf16}, &.{ c.experts, h });
    // the pack stores the selection bias as fp32; an MTP head converted apart may hold bf16
    try plain(sink, p, "mlp.gate.e_score_correction_bias", &.{ .f32, .bf16 }, &.{c.experts});
    try mlp(sink, p, "mlp.switch_mlp.", c.experts, h, c.moe_inter);
    try mlp(sink, p, "mlp.shared_experts.", 1, h, c.moe_inter);
}

/// The embeddings, every layer, the final norm and the LM head; with `with_head`, the MTP layer and its three norms.
pub fn all(c: *const Config, sink: anytype, with_head: bool) !void {
    const h: usize = c.hidden;
    try proj(sink, "model.", "embed_tokens", 1, c.vocab, h);
    for (0..c.layers) |i| {
        var buf: [32]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{i});
        try layer(c, sink, p, c.full.isSet(i), c.isMoe(@intCast(i)));
    }
    try norm(sink, "model.", "norm.weight", h);
    try proj(sink, "", "lm_head", 1, c.vocab, h);
    if (!with_head) return;
    try layer(c, sink, head, true, true);
    try proj(sink, head, "eh_proj", 1, h, 2 * h);
    inline for (.{ "enorm.weight", "hnorm.weight", "shared_head_norm.weight" }) |n| try norm(sink, head, n, h);
}

/// `drafts`: MTP drafting is on, so the head is required; off, the head's tensors are left out on purpose.
pub const Options = struct { drafts: bool = true };

pub const Refusal = error{ UnsupportedGlmQuantization, MissingGlmTensor, UnexpectedGlmTensor, UnknownGlmTensor, GlmMtpHeadMissing };

/// What a folder's headers hold against the map: the names lists are empty when the pack is this family's.
pub const Report = struct {
    /// Tensors the map names, and the stored bytes of the ones that matched.
    expected: usize = 0,
    bytes: u64 = 0,
    /// The folder holds the MTP head, and the map checked it.
    head: bool = false,
    /// Projections stored at another width: "module (N-bit, groups of G)".
    width: std.ArrayList([]const u8) = .empty,
    missing: std.ArrayList([]const u8) = .empty,
    /// A tensor of another dtype or shape, or a module whose three tensors are not one affine projection.
    wrong: std.ArrayList([]const u8) = .empty,
    unknown: std.ArrayList([]const u8) = .empty,

    /// The first reason the family refuses the folder, by name; null when it loads.
    pub fn refusal(r: *const Report, o: Options) ?Refusal {
        if (r.width.items.len > 0) return error.UnsupportedGlmQuantization;
        if (r.missing.items.len > 0) return error.MissingGlmTensor;
        if (r.wrong.items.len > 0) return error.UnexpectedGlmTensor;
        if (r.unknown.items.len > 0) return error.UnknownGlmTensor;
        if (o.drafts and !r.head) return error.GlmMtpHeadMissing;
        return null;
    }

    /// The names behind `e`: the tensors or modules the refusal's message lists.
    pub fn names(r: *const Report, e: Refusal) []const []const u8 {
        return switch (e) {
            error.UnsupportedGlmQuantization => r.width.items,
            error.MissingGlmTensor => r.missing.items,
            error.UnexpectedGlmTensor => r.wrong.items,
            error.UnknownGlmTensor => r.unknown.items,
            error.GlmMtpHeadMissing => &.{},
        };
    }
};

/// A header entry as the shared affine reader checks one: its dtype, shape and byte extent.
const View = struct { dtype: st.DType, rank: usize, shape: [st.max_rank]usize, bytes: usize };

const Checker = struct {
    arena: std.mem.Allocator,
    entries: st.Header,
    seen: []bool,
    report: *Report,

    fn take(k: *Checker, name: []const u8) !?View {
        k.report.expected += 1;
        const at = k.entries.getIndex(name) orelse {
            try k.report.missing.append(k.arena, try k.arena.dupe(u8, name));
            return null;
        };
        if (k.seen[at]) return error.DuplicateName;
        k.seen[at] = true;
        const e = k.entries.values()[at];
        return .{ .dtype = e.dtype, .rank = e.rank, .shape = e.shape, .bytes = e.end - e.begin };
    }

    pub fn affine(k: *Checker, module: []const u8, want: Want) !void {
        var parts: [3]?View = undefined;
        for (suffixes, &parts) |suffix, *part| {
            var buf: [176]u8 = undefined;
            part.* = try k.take(try std.fmt.bufPrint(&buf, "{s}{s}", .{ module, suffix }));
        }
        const w = parts[0] orelse return;
        const s = parts[1] orelse return;
        const z = parts[2] orelse return;
        const t = mlx.check(w, s, z, want) catch return k.report.wrong.append(k.arena, try k.arena.dupe(u8, module));
        if (t.bits != cfg.bits or t.group != cfg.group)
            return k.report.width.append(k.arena, try std.fmt.allocPrint(k.arena, "{s} ({d}-bit, groups of {d})", .{ module, t.bits, t.group }));
        k.report.bytes += w.bytes + s.bytes + z.bytes;
    }

    pub fn plain(k: *Checker, name: []const u8, dtypes: []const st.DType, dims: []const usize) !void {
        const t = try k.take(name) orelse return;
        for (dtypes) |dtype| {
            mlx.require(t, dtype, dims) catch continue;
            k.report.bytes += t.bytes;
            return;
        }
        try k.report.wrong.append(k.arena, try k.arena.dupe(u8, name));
    }
};

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// `entries` (every shard's header merged) against the map; the lists live in `arena`, the unknown names sorted.
pub fn check(arena: std.mem.Allocator, c: *const Config, entries: st.Header, o: Options) !Report {
    const seen = try arena.alloc(bool, entries.count());
    @memset(seen, false);
    var r: Report = .{ .head = o.drafts and entries.contains(head_mark) };
    var k: Checker = .{ .arena = arena, .entries = entries, .seen = seen, .report = &r };
    try all(c, &k, r.head);
    for (entries.keys(), seen) |n, was| {
        if (was or (!o.drafts and std.mem.startsWith(u8, n, head))) continue;
        try r.unknown.append(arena, n);
    }
    std.mem.sort([]const u8, r.unknown.items, {}, lessThan);
    return r;
}
