//! The MTP head's load: its layer as plain DSA + MoE, norms and eh_proj, and the draft head from the head's rows.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const formats = @import("cuda_formats.zig");
const weights = @import("cuda_weights.zig");
const quant = @import("cuda_quant.zig");
const q4 = @import("cuda_q4.zig");
const projection = @import("cuda_proj.zig");

const prefix = "model.language_model.";

/// Whether its own MTP layer loads. Outside TFQ3, a mul1 (FITQ 2.0) checkpoint's does only on GLM-5.4.
pub fn local(c: *const @import("config.zig").Config, tfq3: bool) bool {
    return c.mtp > 0 and (tfq3 or !c.exl3_mul1 or c.loop.body > 0);
}

/// The engine's MTP part: none without drafts or a layer to draft with, a drafter's head, else the local MTP layer.
pub fn mode(c: *const @import("config.zig").Config, tfq3: bool, drafts: bool, drafter: bool) weights.MtpLoad {
    if (!drafts or !(drafter or local(c, tfq3))) return .none;
    return if (drafter) .draft_only else .full;
}

/// weights.load's MTPW: layer `layers` as plain DSA + MoE, norms, eh_proj, draft head from the rank's head rows.
pub fn load(L: anytype, head_ck: *core.Checkpoint) !weights.Mtp {
    const c = &L.w.config;
    const i = c.layers;
    const in_norm = try L.norm("layers.{d}.input_layernorm.weight", .{i}, "layers.{d}.in_norm");
    const post_norm = try L.norm("layers.{d}.post_attention_layernorm.weight", .{i}, "layers.{d}.post_norm");
    const layer_w: weights.Layer = .{ .index = i, .attn_hc = weights.none, .ffn_hc = weights.none, .in_norm = in_norm, .post_norm = post_norm, .mixer = .{ .mla = try L.dsa(i) }, .ffn = .{ .moe = try L.moeLayer(i) } };
    L.ck.release();
    var out: [3]u64 = undefined;
    for (&out, [_][]const u8{ "enorm.weight", "hnorm.weight", "shared_head.norm.weight" }, [_][]const u8{ "enorm", "hnorm", "norm" }) |*p, name, what| {
        try L.whole(try L.get("layers.{d}.{s}", .{ i, name }), .bf16);
        p.* = try L.put("mtp.{s}", .{what});
    }
    const eh: projection.Proj = if (c.exl3_mul1 and !try L.has("layers.{d}.eh_proj.weight", .{i})) .{ .exl3 = try @import("cuda_mul1_load.zig").cut(L, "layers.{d}.eh_proj", .{i}, 2 * @as(usize, c.hidden), c.hidden, .{ .lo = 0, .hi = 2 * @as(usize, c.hidden) }, .{ .lo = 0, .hi = c.hidden }) } else bf16: {
        try L.whole(try L.get("layers.{d}.eh_proj.weight", .{i}), .bf16);
        break :bf16 .{ .bf16 = try L.put("mtp.eh", .{}) };
    };
    return .{ .enorm = out[0], .hnorm = out[1], .eh = eh, .norm = out[2], .layer = layer_w, .draft = try draft(L, head_ck) };
}

/// The draft head's temporary quantizer inputs stay owned until packing completes or its stream drains on error.
pub fn draft(L: anytype, head_ck: *core.Checkpoint) !@import("cuda_tfq3.zig").DraftHead {
    if (L.w.head == .tfq3) return .{ .tfq3 = L.w.head.tfq3 };
    if (L.w.head == .tfq5) return .{ .tfq5 = L.w.head.tfq5 };
    if (L.w.head == .exl3) return .{ .exl3 = L.w.head.exl3 }; // stored packed: drafts read it as it is
    const c = &L.w.config;
    // the draft head: quantize4 of the head's bf16 rows (an MXFP8 head's widened exactly), then make_q4's tiling
    const qk = L.tools.quant orelse return error.NoQuantizer;
    const tk = L.tools.q4 orelse return error.NoQuantizer;
    const n = L.w.share.vocab.len();
    const k: usize = c.hidden;
    var raw: [3]cuda.DeviceBuffer = undefined;
    var made: usize = 0;
    defer for (raw[0..made]) |*b| b.free();
    for (&raw, [_]usize{ n * k / 2, n * k / 32, n * k / 32 }) |*b, size| {
        b.* = try L.scratch(size);
        made += 1;
    }
    var wide: ?cuda.DeviceBuffer = null;
    defer if (wide) |*b| b.free();
    errdefer cuda.completion.drain(L.d, L.stream, "a GLM draft head load did not drain");
    const rows: u64 = switch (L.w.head) {
        .bf16 => |p| p,
        .mxfp8 => r: {
            wide = try formats.mxfp8.wideRows(L.d, L.gpa, head_ck, "lm_head", L.w.share.vocab.lo, L.w.share.vocab.hi);
            break :r wide.?.ptr;
        },
        .exl3, .exl3_pair, .exl3_beside, .fp8g, .tfq3, .tfq3_pair, .tfq5, .tfq5_pair, .tfq6, .tfq6_pair => return error.UnreadableFormat, // weights.load reads a head as bf16, MXFP8, TFQ3, or TFQ5
    };
    try quant.q4(qk, L.stream, rows, n, k, raw[0].ptr, raw[1].ptr, raw[2].ptr);
    var tiled: [3]u64 = undefined;
    for (&tiled, q4.bytes(n, k), [_][]const u8{ "words", "scales", "biases" }) |*p, size, what| {
        p.* = try @import("cuda_upload_owner.zig").keep(L, try cuda.DeviceBuffer.alloc(L.d, size), "draft_head.{s}", .{what});
    }
    const quantized: q4.Q4 = .{ .w = tiled[0], .s = tiled[1], .b = tiled[2], .n = n, .k = k, .npad = q4.npadOf(n) };
    try q4.pack(tk, L.stream, raw[0].ptr, raw[1].ptr, raw[2].ptr, quantized);
    try L.stream.synchronize();
    return .{ .q4 = quantized };
}

test "Weights.draftHead serves standalone draft_head without loading MTP layer weights" {
    const c: @import("config.zig").Config = .{};
    var w: weights.Weights = .{ .gpa = std.testing.allocator, .config = c, .share = try @import("cuda_shard.zig").Share.of(&c, 0, 1) };
    try std.testing.expect(w.draftHead() == null);
    w.draft_head = .{ .bf16 = .{ .w = 0x1000, .n = 77440, .k = 4096 } };
    try std.testing.expectEqual(@as(usize, 77440), w.draftHead().?.outputs());
    w.draft_head = null;
    w.mtp = .{ .enorm = 0, .hnorm = 0, .eh = .{ .bf16 = 0 }, .norm = 0, .layer = undefined, .draft = .{ .bf16 = .{ .w = 0x2000, .n = 154880, .k = 4096 } } };
    try std.testing.expectEqual(@as(usize, 154880), w.draftHead().?.outputs());
}

test {
    _ = @import("cuda_mtp_load_test.zig");
}
