//! The tensors a NemoChonk EXL3 quant must hold (Transformers names, blocks 0..39 and `mtp.`) and their geometry.
const std = @import("std");
const config = @import("../config.zig");

const Config = config.Config;

/// A trellis group's input (k) and output (n) widths, or a plain tensor's dtype and shape.
pub const Want = union(enum) {
    trellis: struct { k: usize, n: usize },
    plain: struct { dtype: DType, shape: [3]usize, rank: u8 },
};
pub const DType = enum { f16, bf16, f32 };

pub const Need = struct { name: []const u8, want: Want };

/// What a need's bytes are for: the placement plan keeps routed experts apart from everything else.
pub const Role = enum { routed_expert, mtp_routed_expert, embedding, head, vision, mtp, trunk };

pub fn role(name: []const u8) Role {
    const routed = std.mem.indexOf(u8, name, ".ffn.experts.") != null;
    if (std.mem.startsWith(u8, name, "mtp.")) return if (routed) .mtp_routed_expert else .mtp;
    if (routed) return .routed_expert;
    if (std.mem.startsWith(u8, name, "model.language_model.embed_tokens.")) return .embedding;
    if (std.mem.startsWith(u8, name, "lm_head")) return .head;
    if (std.mem.startsWith(u8, name, "model.vision_tower.") or
        std.mem.startsWith(u8, name, "model.multi_modal_projector.")) return .vision;
    return .trunk;
}

const List = struct {
    a: std.mem.Allocator,
    out: *std.ArrayList(Need),
    stem: []const u8,

    fn trellis(l: List, part: []const u8, k: usize, n: usize) !void {
        try l.out.append(l.a, .{ .name = try std.fmt.allocPrint(l.a, "{s}.{s}", .{ l.stem, part }), .want = .{ .trellis = .{ .k = k, .n = n } } });
    }
    fn plain(l: List, part: []const u8, dtype: DType, shape: []const usize) !void {
        var s: [3]usize = @splat(1);
        @memcpy(s[0..shape.len], shape);
        const name = try std.fmt.allocPrint(l.a, "{s}.{s}", .{ l.stem, part });
        try l.out.append(l.a, .{ .name = name, .want = .{ .plain = .{ .dtype = dtype, .shape = s, .rank = @intCast(shape.len) } } });
    }
    fn connection(l: List, which: []const u8, streams: usize) !void {
        for ([_][]const u8{ "reader.read_logit", "writer.retention_logit", "writer.write_logit" }) |p| {
            try l.plain(try std.fmt.allocPrint(l.a, "{s}.{s}", .{ which, p }), .bf16, &.{streams});
        }
    }
};

fn gdp(l: List, c: *const Config) !void {
    const d: usize = c.hidden;
    const h: usize = c.gdp_heads;
    try l.trellis("mixer.q_proj", d, c.gdpQDim());
    try l.trellis("mixer.k_proj", d, c.gdpKDim());
    try l.trellis("mixer.v_proj", d, c.gdpVDim());
    try l.trellis("mixer.o_gate_proj", d, c.gdpOutDim());
    try l.trellis("mixer.o_proj", c.gdpOutDim(), d);
    try l.plain("mixer.beta_proj.weight", .f16, &.{ h * c.gdp_householder, d });
    try l.plain("mixer.decay_proj.weight", .f16, &.{ h, d });
    try l.plain("mixer.conv1d.weight", .bf16, &.{ c.gdpQDim() + c.gdpKDim() + c.gdpVDim(), 1, c.gdp_conv });
    try l.plain("mixer.A_log", .bf16, &.{h});
    try l.plain("mixer.dt_bias", .bf16, &.{h});
    try l.plain("mixer.o_norm.weight", .bf16, &.{c.gdpOutDim()});
}

fn dsa(l: List, c: *const Config, ix_heads: usize, ix_dim: usize) !void {
    const d: usize = c.hidden;
    try l.trellis("mixer.q_proj", d, c.dsaOutDim());
    try l.trellis("mixer.k_proj", d, @as(usize, c.kv_heads) * c.head_dim);
    try l.trellis("mixer.v_proj", d, @as(usize, c.kv_heads) * c.head_dim);
    try l.trellis("mixer.o_proj", c.dsaOutDim(), d);
    try l.plain("mixer.indexer_wq_b.weight", .f16, &.{ ix_heads * ix_dim, d });
    try l.plain("mixer.indexer_wk.weight", .f16, &.{ ix_dim, d });
    try l.plain("mixer.indexer_weights_proj.weight", .f16, &.{ ix_heads, d });
    for ([_][]const u8{ "weight", "bias" }) |p| {
        try l.plain(try std.fmt.allocPrint(l.a, "mixer.indexer_q_input_norm.{s}", .{p}), .f16, &.{d});
        try l.plain(try std.fmt.allocPrint(l.a, "mixer.indexer_k_norm.{s}", .{p}), .f16, &.{ix_dim});
    }
}

fn moe(l: List, c: *const Config, reader: bool) !void {
    const d: usize = c.hidden;
    try l.plain("ffn.gate.weight", .f16, &.{ c.experts, d });
    try l.plain("ffn.router_biases", .f32, &.{c.experts});
    try l.trellis("ffn.routed_expert_down_proj", d, c.latent);
    try l.trellis("ffn.routed_expert_up_proj", c.latent, d);
    try l.plain("ffn.routed_expert_norm.weight", .bf16, &.{c.latent});
    try l.trellis("ffn.shared_w1", d, c.moe_inter);
    try l.trellis("ffn.shared_w2", c.moe_inter, d);
    try l.plain("ffn.shortcut_moe_pre_norm.weight", .bf16, &.{d});
    if (reader) try l.plain("ffn.shortcut_moe_reader.read_logit", .bf16, &.{c.num_residuals});
    for (0..c.experts) |e| {
        try l.trellis(try std.fmt.allocPrint(l.a, "ffn.experts.{d}.w1", .{e}), c.latent, c.moe_inter);
        try l.trellis(try std.fmt.allocPrint(l.a, "ffn.experts.{d}.w2", .{e}), c.moe_inter, c.latent);
    }
}

/// Every tensor the text model and its drafter read; names live in `a`. The embedding is checked apart (row codec).
pub fn collect(a: std.mem.Allocator, c: *const Config, out: *std.ArrayList(Need)) !void {
    const d: usize = c.hidden;
    const top: List = .{ .a = a, .out = out, .stem = "model.language_model" };
    try top.plain("norm.weight", .bf16, &.{d});
    try top.plain("wide_residual_readout.read_logit", .bf16, &.{c.num_residuals});
    try out.append(a, .{ .name = "lm_head", .want = .{ .trellis = .{ .k = d, .n = c.vocab } } });
    for (c.blocks()) |b| {
        const l: List = .{ .a = a, .out = out, .stem = try std.fmt.allocPrint(a, "model.language_model.layers.{d}", .{b.block_idx}) };
        try l.plain("attention_norm.weight", .bf16, &.{d});
        try l.connection("attention_connection", c.num_residuals);
        switch (b.mixer) {
            .gdp => try gdp(l, c),
            .dsa => try dsa(l, c, c.ix_heads, c.ix_dim),
        }
        if (b.ffn == .none) continue;
        try l.plain("ffn_norm.weight", .bf16, &.{d});
        try l.connection("ffn_connection", c.num_residuals);
        switch (b.ffn) {
            .dense => {
                try l.trellis("ffn.w1", d, c.dense_inter);
                try l.trellis("ffn.w2", c.dense_inter, d);
            },
            .moe => try moe(l, c, true),
            .none => unreachable,
        }
    }
    const m = c.mtp orelse return;
    if (m.n_layers != 1 or !m.is_moe) return error.UnsupportedNemochonkMtp;
    const mtp: List = .{ .a = a, .out = out, .stem = "mtp" };
    try mtp.trellis("fc", 2 * d, d);
    for ([_][]const u8{ "pre_fc_norm_hidden.weight", "pre_fc_norm_embedding.weight", "norm.weight" }) |p| try mtp.plain(p, .bf16, &.{d});
    const l0: List = .{ .a = a, .out = out, .stem = "mtp.layers.0" };
    try l0.plain("attention_norm.weight", .bf16, &.{d});
    try l0.plain("ffn_norm.weight", .bf16, &.{d});
    try dsa(l0, c, m.dsa_n_heads, m.dsa_head_dim);
    try moe(l0, c, false);
}

test "NemoChonk HIP names: block 3 is sparse attention with its MoE, block 2 a lone GDP mixer, roles by prefix" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const c = try @import("../config_hf.zig").parse(a, @import("../config_hf.zig").sample_for_tests);
    var list: std.ArrayList(Need) = .empty;
    try collect(arena.allocator(), &c, &list);
    var experts: usize = 0;
    var has_dsa_q = false;
    var block2_ffn = false;
    for (list.items) |n| {
        if (role(n.name) == .routed_expert) experts += 1;
        if (std.mem.eql(u8, n.name, "model.language_model.layers.3.mixer.q_proj")) has_dsa_q = n.want.trellis.n == 4096;
        if (std.mem.startsWith(u8, n.name, "model.language_model.layers.2.ffn")) block2_ffn = true;
    }
    try std.testing.expectEqual(@as(usize, 28 * 512 * 2), experts);
    try std.testing.expect(has_dsa_q and !block2_ffn);
    try std.testing.expectEqual(Role.mtp_routed_expert, role("mtp.layers.0.ffn.experts.7.w1"));
    try std.testing.expectEqual(Role.vision, role("model.vision_tower.layers.0.attention.k_proj"));
    try std.testing.expectEqual(Role.head, role("lm_head"));
}
