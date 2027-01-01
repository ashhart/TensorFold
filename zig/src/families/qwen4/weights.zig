//! Shape and format ownership for dense Qwen4. Readers retain the checkpoint's codes and scales.
const std = @import("std");
const cfg = @import("config.zig");
const quant = @import("quant.zig");
const st = @import("core").safetensors;
const ngram = @import("hybrid_ngram");
const exl3 = @import("exl3_checkpoint.zig");
const utq_serve = @import("utq_serve.zig");
pub const Namespace = enum {
    causal,
    conditional,
    mlx,
    pub fn prefix(n: Namespace) []const u8 {
        return switch (n) {
            .causal => "model.",
            .conditional => "model.language_model.",
            .mlx => "language_model.model.",
        };
    }
};
pub const Shape = struct { rank: u8, dims: [3]usize = @splat(1) };
pub const Role = enum { matrix, norm, conv, scalar_vector, embedding, integer_vector, fp8_table, bf16_table, utq_nf4_table, utq_nf4_scale, table_scale, expert_stack };
pub const PackedPle = enum { scaled_fp8, bf16, exl3, utq_nf4_gs64 };
pub const SharedExpert = enum { safetensors, tfp6 };
pub const RoutedFormat = @import("safetensors_moe.zig").Format;
pub const Want = struct {
    role: Role,
    shape: Shape,
    recipe: quant.Recipe = .{},
    exl3_checkpoint: bool = false,
    utq_checkpoint: bool = false,
    exl3_codebook: exl3.Codebook = .mul1,
    exl3_part: Exl3Part = .none,
};
const Exl3Part = enum { none, routed, ngram_codes, ngram_bias };
pub const Stats = struct { tensors: usize = 0, matrices: usize = 0, packed_ple: PackedPle = .scaled_fp8, shared_expert: SharedExpert = .safetensors, routed: RoutedFormat = .none };

/// `sink.take(name, want)` receives every required tensor stem. The sink must finish before names are reused.
pub fn walk(c: *const cfg.Config, ns: Namespace, sink: anytype, p: *cfg.Problem) !void {
    return walkPacked(c, ns, .scaled_fp8, sink, p);
}
pub fn walkPacked(c: *const cfg.Config, ns: Namespace, packed_ple: PackedPle, sink: anytype, p: *cfg.Problem) !void {
    return walkLayout(c, ns, packed_ple, .safetensors, sink, p);
}

pub fn walkLayout(c: *const cfg.Config, ns: Namespace, packed_ple: PackedPle, shared_expert: SharedExpert, sink: anytype, p: *cfg.Problem) !void {
    return walkLayoutK(c, ns, packed_ple, shared_expert, sink, p, 8);
}

/// `ngram_k` is the trellis width of an EXL3 n-gram sidecar (its "K" metadata); 8 for everything else.
pub fn walkLayoutK(c: *const cfg.Config, ns: Namespace, packed_ple: PackedPle, shared_expert: SharedExpert, sink: anytype, p: *cfg.Problem, ngram_k: u8) !void {
    if (shared_expert == .tfp6 and c.experts == 0) return p.reject("TFP6 shared expert requires routed layers");
    var w = Walker(@TypeOf(sink)){ .c = c, .sink = sink, .p = p, .packed_ple = packed_ple, .tfp6 = shared_expert == .tfp6, .ngram_k = ngram_k };
    const pre = ns.prefix();
    var b: [256]u8 = undefined;
    try w.matrix(try std.fmt.bufPrint(&b, "{s}embed_tokens", .{pre}), c.vocab, c.hidden, .embedding);
    if (!c.tie_embeddings) try w.matrix(if (ns == .mlx) "language_model.lm_head" else "lm_head", c.vocab, c.hidden, .matrix);
    try w.hc(try std.fmt.bufPrint(&b, "{s}hyper_connection_mixer", .{pre}), false);
    // The supplied model has a final grouped HC norm in the mixer, no separate transformer RMSNorm.
    for (0..c.layers) |i| {
        var lb: [128]u8 = undefined;
        const layer = try std.fmt.bufPrint(&lb, "{s}layers.{d}", .{ pre, i });
        if (c.quant.mode == .exl3) try w.exl3Experts(layer);
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }) |part|
            try w.hc(try std.fmt.bufPrint(&b, "{s}.{s}", .{ layer, part }), true);
        if (c.experts > 0) {
            try w.proj(layer, "mlp.gate", c.experts, c.hidden);
            try w.proj(layer, "mlp.shared_expert_gate", 1, c.hidden);
            if (shared_expert == .safetensors) try w.shared(layer);
        } else {
            try w.proj(layer, "mlp.gate_proj", c.intermediate, c.hidden);
            try w.proj(layer, "mlp.up_proj", c.intermediate, c.hidden);
            try w.proj(layer, "mlp.down_proj", c.hidden, c.intermediate);
        }
        switch (c.kinds[i]) {
            .linear_attention => {
                try w.proj(layer, "linear_attn.in_proj_qkv", c.convWidth(), c.hidden);
                try w.proj(layer, "linear_attn.in_proj_z", c.valueWidth(), c.hidden);
                try w.proj(layer, "linear_attn.in_proj_b", c.value_heads, c.hidden);
                try w.proj(layer, "linear_attn.in_proj_a", c.value_heads, c.hidden);
                try w.proj(layer, "linear_attn.out_proj", c.hidden, c.valueWidth());
                try w.raw(layer, "linear_attn.conv1d.weight", .conv, &.{ c.convWidth(), 1, c.conv });
                try w.raw(layer, "linear_attn.A_log", .scalar_vector, &.{c.value_heads});
                try w.raw(layer, "linear_attn.dt_bias", .scalar_vector, &.{c.value_heads});
                try w.raw(layer, "linear_attn.norm.weight", .norm, &.{c.value_dim});
            },
            .indexed_attention => try w.indexed(layer),
        }
        if (c.ple[i]) {
            try w.ple(layer);
            w.ple_ordinal += 1;
        }
    }
}
/// The MTP head's bare `mtp.` tensors, walked only by the drafter's loader; plain decoding never reads them.
pub fn walkMtp(c: *const cfg.Config, sink: anytype, p: *cfg.Problem) !void {
    return walkMtpLayout(c, false, sink, p);
}
/// A checkpoint may keep the head's experts apart, one matrix per projection, where others fuse them in stacks.
pub fn mtpSplit(c: *const cfg.Config, map: st.Header) bool {
    const pre = "mtp.layers.0.mlp.experts.";
    if (map.contains(pre ++ "gate_up_proj") or map.contains(pre ++ "down_proj")) return false;
    const first = map.get(pre ++ "0.gate_proj.weight") orelse return false;
    return switch (c.quant.mode) {
        .exl3 => true,
        .fp8_block, .utq => false,
        else => first.dtype == .bf16,
    };
}
pub fn walkMtpLayout(c: *const cfg.Config, split: bool, sink: anytype, p: *cfg.Problem) !void {
    return walkMtpMode(c, if (split) .split else .fused, sink, p);
}
/// The packed FP8 layer owns the routed experts separately from the common MTP weights.
pub fn walkMtpFp8(c: *const cfg.Config, sink: anytype, p: *cfg.Problem) !void {
    if (c.quant.mode != .fp8_block or c.experts != @import("moe_geometry.zig").experts) return p.reject(mtp_experts);
    return walkMtpMode(c, .skip_experts, sink, p);
}
const mtp_experts = "mtp.layers.0.mlp.experts";
fn walkMtpMode(c: *const cfg.Config, layout: enum { fused, split, skip_experts }, sink: anytype, p: *cfg.Problem) !void {
    if (c.experts == 0) return p.reject("mtp");
    // The UTQ store excludes mtp.*. Admit and place the separate head with the BF16 schema.
    var head = c.*;
    if (head.quant.mode == .utq) head.quant = .{};
    // Pinned V2b packs keep the MTP head's routers and hyper-connection mixers in BF16 beside Q8 projections.
    var w = Walker(@TypeOf(sink)){ .c = &head, .sink = sink, .p = p, .packed_ple = .scaled_fp8, .tfp6 = c.tfq_v2b };
    try w.proj("mtp", "fc_embedding", c.hidden, c.hidden);
    try w.proj("mtp", "fc_hidden", c.hidden, c.hidden);
    try w.raw("mtp", "pre_fc_norm_embedding.weight", .norm, &.{c.hidden});
    try w.raw("mtp", "pre_fc_norm_hidden.weight", .norm, &.{c.wide()});
    try w.hc("mtp.hyper_connection_mixer", false);
    const layer = "mtp.layers.0";
    try w.hc(layer ++ ".attn_hyper_connection", true);
    try w.hc(layer ++ ".mlp_hyper_connection", true);
    try w.indexed(layer);
    try w.proj(layer, "mlp.gate", c.experts, c.hidden);
    try w.proj(layer, "mlp.shared_expert_gate", 1, c.hidden);
    try w.shared(layer);
    if (layout == .skip_experts) return;
    if (layout == .split) {
        for (0..c.experts) |id| {
            var b: [96]u8 = undefined;
            try w.proj(layer, try std.fmt.bufPrint(&b, "mlp.experts.{d}.gate_proj", .{id}), c.intermediate, c.hidden);
            try w.proj(layer, try std.fmt.bufPrint(&b, "mlp.experts.{d}.up_proj", .{id}), c.intermediate, c.hidden);
            try w.proj(layer, try std.fmt.bufPrint(&b, "mlp.experts.{d}.down_proj", .{id}), c.hidden, c.intermediate);
        }
        return;
    }
    // Fused per-expert stacks: rows [0, I) of gate_up are an expert's gate, [I, 2I) its up projection.
    try w.raw(layer, "mlp.experts.gate_up_proj", .expert_stack, &.{ c.experts, 2 * c.intermediate, c.hidden });
    try w.raw(layer, "mlp.experts.down_proj", .expert_stack, &.{ c.experts, c.hidden, c.intermediate });
}
/// The MTP head's headers in their stored formats; the first missing or different tensor names itself.
pub fn admitMtp(a: std.mem.Allocator, c: *const cfg.Config, map: st.Header, p: *cfg.Problem) !void {
    var sink = HeaderSink{ .a = a, .map = map, .p = p };
    defer sink.used.deinit(a);
    defer sink.projections.deinit(a);
    const split = mtpSplit(c, map);
    try walkMtpLayout(c, split, &sink, p);
    if (split or c.quant.mode == .utq) {
        // Any extra expert tensor under mtp.layers.0.mlp.experts. makes the split layout ambiguous.
        for (map.keys()) |name| {
            if (std.mem.startsWith(u8, name, mtp_experts ++ ".") and !sink.used.contains(name)) return p.reject(name);
        }
    }
}
pub fn admitMtpFp8(a: std.mem.Allocator, c: *const cfg.Config, map: st.Header, p: *cfg.Problem) !void {
    var sink = HeaderSink{ .a = a, .map = map, .p = p };
    defer sink.used.deinit(a);
    defer sink.projections.deinit(a);
    try walkMtpFp8(c, &sink, p);
    try @import("safetensors_moe.zig").admitFp8Block128(c, mtp_experts, map, &sink, p);
    // A fused stack or any extra expert tensor makes the split layout ambiguous.
    for (map.keys()) |name| {
        if (std.mem.startsWith(u8, name, mtp_experts ++ ".") and !sink.used.contains(name)) return p.reject(name);
    }
}
fn Walker(comptime Sink: type) type {
    return struct {
        const W = @This();
        c: *const cfg.Config,
        sink: Sink,
        p: *cfg.Problem,
        packed_ple: PackedPle,
        tfp6: bool,
        ngram_k: u8 = 8,
        ple_ordinal: usize = 0,
        fn exl3Experts(w: *W, layer: []const u8) !void {
            const c = w.c;
            for (0..c.experts) |id| {
                inline for (exl3.expert_projections, 0..) |part, j| {
                    var buf: [256]u8 = undefined;
                    const name = try std.fmt.bufPrint(&buf, "{s}.mlp.experts.{d}.{s}", .{ layer, id, part });
                    const n = if (j == 2) c.hidden else c.intermediate;
                    const k = if (j == 2) c.intermediate else c.hidden;
                    try w.sink.take(name, Want{
                        .role = .matrix,
                        .shape = .{ .rank = 2, .dims = .{ n, k, 1 } },
                        .exl3_checkpoint = true,
                        .exl3_codebook = c.quant.exl3_codebook,
                        .exl3_part = .routed,
                    });
                }
            }
        }
        fn matrix(w: *W, name: []const u8, n: usize, k: usize, role: Role) !void {
            // The pinned V2b release keeps routers and GDN a/b in BF16 beside its affine Q8 projections.
            const recipe = if (w.tfp6 and w.c.tfq_v2b and @import("tfq_release.zig").bf16(name)) quant.Recipe{} else try w.c.quant.of(name, w.p);
            try w.sink.take(name, Want{ .role = role, .shape = .{ .rank = 2, .dims = .{ n, k, 1 } }, .recipe = recipe, .exl3_checkpoint = w.c.quant.mode == .exl3, .utq_checkpoint = w.c.quant.mode == .utq, .exl3_codebook = w.c.quant.exl3_codebook });
        }
        fn proj(w: *W, stem: []const u8, tail: []const u8, n: usize, k: usize) !void {
            var b: [256]u8 = undefined;
            try w.matrix(try std.fmt.bufPrint(&b, "{s}.{s}", .{ stem, tail }), n, k, .matrix);
        }
        fn raw(w: *W, stem: []const u8, tail: []const u8, role: Role, dims: []const usize) !void {
            var b: [256]u8 = undefined;
            var shape: Shape = .{ .rank = @intCast(dims.len) };
            @memcpy(shape.dims[0..dims.len], dims);
            try w.sink.take(try std.fmt.bufPrint(&b, "{s}.{s}", .{ stem, tail }), Want{ .role = role, .shape = shape, .exl3_checkpoint = w.c.quant.mode == .exl3, .exl3_codebook = w.c.quant.exl3_codebook });
        }
        fn exl3Ngram(w: *W, stem: []const u8, tail: []const u8, part: Exl3Part, rows: usize, width: usize) !void {
            var buf: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, tail });
            try w.sink.take(name, Want{
                .role = .embedding,
                .shape = .{ .rank = 2, .dims = .{ rows, width, 1 } },
                .exl3_part = part,
            });
        }
        fn indexed(w: *W, layer: []const u8) !void {
            const c = w.c;
            try w.proj(layer, "self_attn.q_proj", 2 * c.heads * c.head_dim, c.hidden);
            try w.proj(layer, "self_attn.k_proj", c.kv_heads * c.head_dim, c.hidden);
            try w.proj(layer, "self_attn.v_proj", c.kv_heads * c.head_dim, c.hidden);
            try w.proj(layer, "self_attn.o_proj", c.hidden, c.heads * c.head_dim);
            try w.proj(layer, "self_attn.indexer.index_qk_proj", (c.index_heads + 1) * c.index_dim, c.hidden);
            for ([_][]const u8{ "self_attn.q_norm.weight", "self_attn.k_norm.weight" }) |name|
                try w.raw(layer, name, .norm, &.{c.head_dim});
            for ([_][]const u8{ "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight" }) |name|
                try w.raw(layer, name, .norm, &.{c.index_dim});
        }
        fn shared(w: *W, layer: []const u8) !void {
            const c = w.c;
            try w.proj(layer, "mlp.shared_expert.gate_proj", c.intermediate, c.hidden);
            try w.proj(layer, "mlp.shared_expert.up_proj", c.intermediate, c.hidden);
            try w.proj(layer, "mlp.shared_expert.down_proj", c.hidden, c.intermediate);
        }
        fn hc(w: *W, stem: []const u8, inject: bool) !void {
            const c = w.c;
            try w.raw(stem, "hc_norm.weight", .norm, &.{c.wide()});
            try w.proj(stem, "input_mix_weight_down", c.lowrank, c.wide());
            try w.proj(stem, "input_mix_weight_up", c.wide(), c.lowrank);
            if (inject) try w.proj(stem, "block_inject_weight", c.streams, c.wide());
        }
        fn ple(w: *W, stem: []const u8) !void {
            const c = w.c;
            var b: [256]u8 = undefined;
            const pre = try std.fmt.bufPrint(&b, "{s}.ple", .{stem});
            try w.proj(pre, "key_proj", c.wide(), c.ple_dim);
            try w.proj(pre, "value_proj", c.hidden, c.ple_dim);
            for ([_][]const u8{ "norm_key.weight", "norm_query.weight", "norm_conv.weight" }) |name|
                try w.raw(pre, name, .norm, &.{c.wide()});
            try w.raw(pre, "conv1d.weight", .conv, &.{ c.wide(), 1, c.ple_conv });
            const heads = (c.ngram - 1) * c.ngram_heads;
            const rows = try ngram.tableRows(c.ngram_vocab, heads, w.ple_ordinal, c.ngram_divisor);
            if (w.packed_ple == .exl3) {
                const width = c.ple_dim / heads;
                if (width != exl3.row_dim) return w.p.reject("EXL3 n-gram row width");
                const shard_rows = try packedShardRows(rows, c.ngram_parts, w.p);
                const table = "ple_embedding.ngram_embedding";
                try w.raw(pre, table ++ ".layer_multipliers", .integer_vector, &.{c.ngram});
                try w.raw(pre, table ++ ".head_vocab_sizes", .integer_vector, &.{heads});
                try w.raw(pre, table ++ ".head_offsets", .integer_vector, &.{heads});
                try w.exl3Ngram(pre, table ++ ".head_bias", .ngram_bias, heads, width);
                for (0..c.ngram_parts) |i| {
                    var tail: [96]u8 = undefined;
                    try w.exl3Ngram(pre, try std.fmt.bufPrint(&tail, table ++ ".shard_{d}.trellis", .{i}), .ngram_codes, shard_rows, 1 + width * w.ngram_k / 16);
                }
                return;
            }
            try w.raw(pre, "ple_embedding.layer_multipliers", .integer_vector, &.{c.ngram});
            try w.raw(pre, "ple_embedding.ngram_heads_vocab_sizes", .integer_vector, &.{heads});
            try w.raw(pre, "ple_embedding.ngram_heads_offsets", .integer_vector, &.{heads});
            if (c.experts > 0) {
                const shard_rows = try packedShardRows(rows, c.ngram_parts, w.p);
                const width = c.ple_dim / heads;
                if (w.packed_ple == .utq_nf4_gs64) {
                    if ((width & 63) != 0) return w.p.reject("UTQ NF4 n-gram row width");
                    for (0..c.ngram_parts) |i| {
                        var tail: [96]u8 = undefined;
                        try w.raw(pre, try std.fmt.bufPrint(&tail, "ple_embedding.ngram_embedding.shard_{d}.weight", .{i}), .utq_nf4_table, &.{ shard_rows, width / 2 });
                        try w.raw(pre, try std.fmt.bufPrint(&tail, "ple_embedding.ngram_embedding.shard_{d}.weight_scale", .{i}), .utq_nf4_scale, &.{ shard_rows, width / 64 });
                    }
                    return;
                }
                const storage: Role = if (w.packed_ple == .bf16) .bf16_table else .fp8_table;
                for (0..c.ngram_parts) |i| {
                    var tail: [96]u8 = undefined;
                    try w.raw(pre, try std.fmt.bufPrint(&tail, "ple_embedding.ngram_embedding.shard_{d}.weight", .{i}), storage, &.{ shard_rows, width });
                }
                if (w.packed_ple == .scaled_fp8) try w.raw(pre, "ple_embedding.ngram_embedding.weight_scale", .table_scale, &.{1});
                return;
            }
            try w.matrix(try std.fmt.bufPrint(&b, "{s}.ple.ple_embedding.ngram_embedding", .{stem}), rows, c.ple_dim / heads, .embedding);
        }
    };
}

fn packedShardRows(rows: usize, parts: usize, p: *cfg.Problem) !usize {
    if (parts == 0 or rows < parts or rows % parts != 0) return p.reject("split_ngram_parts");
    return rows / parts;
}

test "packed PLE shard division rejects zero, oversized and uneven partitions" {
    var p: cfg.Problem = .{};
    for ([_]usize{ 0, 3, 9 }) |parts| {
        try std.testing.expectError(error.UnsupportedQwen4, packedShardRows(8, parts, &p));
        try std.testing.expectEqualStrings("split_ngram_parts", p.name());
    }
    try std.testing.expectEqual(@as(usize, 4), try packedShardRows(8, 2, &p));
}

fn same(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var bytes: usize = dtype.size();
    for (dims) |d| {
        bytes = std.math.mul(usize, bytes, d) catch return false;
    }
    return e.end >= e.begin and e.end - e.begin == bytes;
}
/// Validates stored headers only; does not dequantize, reinterpret, transpose or change the checkpoint.
pub fn headers(name: []const u8, w: Want, map: st.Header, p: *cfg.Problem) !void {
    var b: [320]u8 = undefined;
    if (ngramPart(w.exl3_part)) {
        const e = map.get(name) orelse return p.reject(name);
        if (!same(e, if (w.exl3_part == .ngram_codes) .i16 else .f16, w.shape.dims[0..w.shape.rank])) return p.reject(name);
        return;
    }
    if (w.role != .matrix and w.role != .embedding) {
        const e = map.get(name) orelse return p.reject(name);
        // Fused MTP stacks are sliced directly in their stored BF16.
        if (w.role == .expert_stack) return if (same(e, .bf16, w.shape.dims[0..w.shape.rank])) {} else p.reject(name);
        if (w.role == .table_scale) {
            if (!same(e, .bf16, &.{1}) and !same(e, .f32, &.{}) and !same(e, .f32, &.{1})) return p.reject(name);
        } else if (w.role == .fp8_table or w.role == .bf16_table or w.role == .utq_nf4_table or w.role == .utq_nf4_scale) {
            const dt: st.DType = switch (w.role) {
                .fp8_table => .f8_e4m3,
                .bf16_table => .bf16,
                .utq_nf4_table => .u8,
                .utq_nf4_scale => .f16,
                else => unreachable,
            };
            if (!same(e, dt, w.shape.dims[0..w.shape.rank])) {
                return @import("moe_quant.zig").fileError(p, name, error.Qwen4MoeTableShardShape);
            }
        } else if (w.role == .integer_vector) {
            if (!same(e, .i64, w.shape.dims[0..w.shape.rank])) return p.reject(name);
        } else if (!same(e, .bf16, w.shape.dims[0..w.shape.rank]) and
            !same(e, .f32, w.shape.dims[0..w.shape.rank]) and
            !(w.exl3_checkpoint and same(e, .f16, w.shape.dims[0..w.shape.rank]))) return p.reject(name);
        return;
    }
    const n = w.shape.dims[0];
    const k = w.shape.dims[1];
    if (w.utq_checkpoint) {
        if (utq_serve.isPacked(map, name)) {
            if (map.contains(try std.fmt.bufPrint(&b, "{s}.weight", .{name}))) return p.reject(name);
            return utq_serve.validatePackedHeader(map, name, 0, n, k, w.role == .embedding, p);
        }
        if (w.role == .matrix and utq_serve.isInt8Gs64(map, name)) return utq_serve.validateInt8Header(map, name, n, k, p);
    }
    if (w.exl3_checkpoint and (w.exl3_part == .routed or exl3.hasMatrix(map, name))) {
        if (w.role == .embedding) return p.reject(name);
        _ = try exl3.matrixSpec(map, name, n, k, w.exl3_codebook, p);
        return;
    }
    const weight = try std.fmt.bufPrint(&b, "{s}.weight", .{name});
    const e = map.get(weight) orelse return p.reject(weight);
    switch (w.recipe.format) {
        .bf16 => if (!same(e, .bf16, &.{ n, k }) and !(w.exl3_checkpoint and w.role == .matrix and same(e, .f16, &.{ n, k }))) return p.reject(weight),
        .mlx4, .mlx8 => {
            const bits: usize = if (w.recipe.format == .mlx4) 4 else 8;
            const g = w.recipe.group;
            if (g == 0 or k % g != 0 or k % (32 / bits) != 0 or !same(e, .u32, &.{ n, k / (32 / bits) })) return p.reject(weight);
            const scale_name = try std.fmt.bufPrint(&b, "{s}.scales", .{name});
            const s = map.get(scale_name) orelse return p.reject(scale_name);
            const bias = map.get(try std.fmt.bufPrint(&b, "{s}.biases", .{name})) orelse return p.reject(name);
            if ((s.dtype != .bf16 and s.dtype != .f16 and s.dtype != .f32) or !same(s, s.dtype, &.{ n, k / g }) or !same(bias, s.dtype, &.{ n, k / g })) return p.reject(name);
        },
        .fp8 => {
            if (w.recipe.group != 0 or !same(e, .f8_e4m3, &.{ n, k })) return p.reject(weight);
            try scalar(map, try std.fmt.bufPrint(&b, "{s}.weight_scale", .{name}), p);
        },
        .nvfp4 => {
            if (k % 16 != 0 or !same(e, .u8, &.{ n, k / 2 })) return p.reject(weight);
            const scale_name = try std.fmt.bufPrint(&b, "{s}.weight_scale", .{name});
            const scale = map.get(scale_name) orelse return p.reject(scale_name);
            if (!same(scale, .f8_e4m3, &.{ n, k / 16 })) return p.reject(scale_name);
            try scalar(map, try std.fmt.bufPrint(&b, "{s}.weight_scale_2", .{name}), p);
        },
    }
}
fn ngramPart(part: Exl3Part) bool {
    return part == .ngram_codes or part == .ngram_bias;
}
fn scalar(map: st.Header, name: []const u8, p: *cfg.Problem) !void {
    const e = map.get(name) orelse return p.reject(name);
    if (!same(e, .f32, &.{}) and !same(e, .f32, &.{1})) return p.reject(name);
}

/// Every header must have a role. A partial load cannot silently omit another projection or head.
pub fn admit(a: std.mem.Allocator, c: *const cfg.Config, ns: Namespace, map: st.Header, p: *cfg.Problem) !Stats {
    return admitLayout(a, c, ns, map, .safetensors, p);
}

pub fn admitLayout(a: std.mem.Allocator, c: *const cfg.Config, ns: Namespace, map: st.Header, shared_expert: SharedExpert, p: *cfg.Problem) !Stats {
    return admitLayoutK(a, c, ns, map, shared_expert, p, 8);
}

/// admitLayout with the sidecar's trellis width; K8 where there is no sidecar.
pub fn admitLayoutK(a: std.mem.Allocator, c: *const cfg.Config, ns: Namespace, map: st.Header, shared_expert: SharedExpert, p: *cfg.Problem, ngram_k: u8) !Stats {
    const safetensors_moe = @import("safetensors_moe.zig");
    const packed_ple = try packedPleOf(c, ns, map, p);
    const routed = try safetensors_moe.detect(c, ns.prefix(), map, p);
    var sink = HeaderSink{ .a = a, .map = map, .p = p, .stats = .{ .packed_ple = packed_ple, .shared_expert = shared_expert, .routed = routed } };
    defer sink.used.deinit(a);
    defer sink.projections.deinit(a);
    try walkLayoutK(c, ns, packed_ple, shared_expert, &sink, p, ngram_k);
    if (c.quant.mode == .utq and c.experts > 0) try utq_serve.markExperts(&sink, c, ns.prefix());
    try safetensors_moe.admit(c, ns.prefix(), routed, map, &sink, p);
    try c.quant.validateUsed(sink.projections, p);
    for (map.keys()) |name| if (!sink.used.contains(name) and !unread(c, ns, name)) return p.reject(name);
    return sink.stats;
}
pub fn packedPleOf(c: *const cfg.Config, ns: Namespace, map: st.Header, p: *cfg.Problem) !PackedPle {
    if (c.experts == 0) return .scaled_fp8;
    var found: ?PackedPle = null;
    for (c.ple[0..c.layers], 0..) |enabled, layer| {
        if (!enabled) continue;
        var buf: [256]u8 = undefined;
        const trellis_name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_0.trellis", .{ ns.prefix(), layer });
        const packed_ple: PackedPle = if (c.quant.mode == .utq and utq_serve.isUtqNf4Ple(map, ns.prefix(), layer)) .utq_nf4_gs64 else if (c.quant.mode == .exl3 and map.contains(trellis_name)) .exl3 else blk: {
            const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{ ns.prefix(), layer });
            const e = map.get(name) orelse return p.reject(name);
            break :blk switch (e.dtype) {
                .bf16 => .bf16,
                .f8_e4m3 => .scaled_fp8,
                else => return p.reject(name),
            };
        };
        if (found) |previous| if (packed_ple != previous) return p.reject(trellis_name);
        found = packed_ple;
    }
    const want: ?PackedPle = if (c.text.get("ple_embedding_dtype")) |v| blk: {
        if (v == .null) break :blk null;
        if (v == .string and std.mem.eql(u8, v.string, "nf4_gs64")) break :blk .utq_nf4_gs64;
        if (v == .string and std.mem.eql(u8, v.string, "float8_e4m3fn")) break :blk .scaled_fp8;
        if (v == .string and std.mem.eql(u8, v.string, "bfloat16")) break :blk .bf16;
        return p.reject("ple_embedding_dtype");
    } else null;
    if (want) |w| if (found) |got| if (got != w) return p.reject("ple_embedding_dtype");
    return found orelse .scaled_fp8;
}
/// What the reference text model never reads: the vision tower beside it and the MTP draft layers.
fn unread(c: *const cfg.Config, ns: Namespace, name: []const u8) bool {
    if (c.vision and ns == .conditional and std.mem.startsWith(u8, name, "model.visual.")) return true;
    return c.mtp_layers > 0 and std.mem.startsWith(u8, name, "mtp.");
}
const HeaderSink = struct {
    a: std.mem.Allocator,
    map: st.Header,
    p: *cfg.Problem,
    used: std.StringHashMapUnmanaged(void) = .empty,
    projections: std.StringHashMapUnmanaged(void) = .empty,
    stats: Stats = .{},
    pub fn mark(s: *@This(), name: []const u8) !void {
        // Keys live in the validated header, never in the walker's reused name buffer.
        const i = s.map.getIndex(name) orelse return s.p.reject(name);
        const key = s.map.keys()[i];
        if ((try s.used.getOrPut(s.a, key)).found_existing) return s.p.reject(name);
        s.stats.tensors += 1;
    }
    pub fn recordProjection(s: *@This(), stored_stem: []const u8) !void {
        try s.projections.put(s.a, stored_stem, {});
    }
    pub fn take(s: *@This(), name: []const u8, w: Want) !void {
        try headers(name, w, s.map, s.p);
        if (w.utq_checkpoint and (w.role == .matrix or w.role == .embedding)) {
            if (utq_serve.isPacked(s.map, name)) {
                s.stats.matrices += 1;
                return utq_serve.markPacked(s, name, 0, w.shape.dims[0], w.shape.dims[1], w.role == .embedding);
            }
            if (w.role == .matrix and utq_serve.isInt8Gs64(s.map, name)) {
                s.stats.matrices += 1;
                return utq_serve.markInt8(s, name, w.shape.dims[0], w.shape.dims[1]);
            }
        }
        if (w.exl3_checkpoint and (w.exl3_part == .routed or exl3.hasMatrix(s.map, name))) {
            var buf: [320]u8 = undefined;
            s.stats.matrices += 1;
            for ([_][]const u8{ "trellis", "suh", "svh" }) |tail| try s.mark(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
            if (exl3.markerTail(w.exl3_codebook)) |tail| try s.mark(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
            return;
        }
        if (ngramPart(w.exl3_part)) return s.mark(name);
        if (w.role == .table_scale) {
            const index = s.map.getIndex(name) orelse return s.p.reject(name);
            const stored = s.map.keys()[index];
            if (std.mem.endsWith(u8, stored, ".weight_scale"))
                try s.recordProjection(stored[0 .. stored.len - ".weight_scale".len]);
            return s.mark(name);
        }
        if (w.role != .matrix and w.role != .embedding) return s.mark(name);
        s.stats.matrices += 1;
        var keybuf: [320]u8 = undefined;
        const index = s.map.getIndex(try std.fmt.bufPrint(&keybuf, "{s}.weight", .{name})) orelse return s.p.reject(name);
        const stored = s.map.keys()[index];
        try s.projections.put(s.a, stored[0 .. stored.len - 7], {});
        var b: [320]u8 = undefined;
        const tails: []const []const u8 = switch (w.recipe.format) {
            .bf16 => &.{"weight"},
            .mlx4, .mlx8 => &.{ "weight", "scales", "biases" },
            .fp8 => &.{ "weight", "weight_scale" },
            .nvfp4 => &.{ "weight", "weight_scale", "weight_scale_2" },
        };
        for (tails) |tail| try s.mark(try std.fmt.bufPrint(&b, "{s}.{s}", .{ name, tail }));
        // ModelOpt calibration can accompany A16 weights; it never enables activation quantization.
        if (w.recipe.format == .fp8 or w.recipe.format == .nvfp4) for ([_][]const u8{ "input_scale", "input_scale_2" }) |tail| {
            const calibration = try std.fmt.bufPrint(&b, "{s}.{s}", .{ name, tail });
            if (s.map.contains(calibration)) {
                try scalar(s.map, calibration, s.p);
                try s.mark(calibration);
            }
        };
    }
};
