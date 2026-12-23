//! Host tests for Muse-Glimmer at --tp: each rank's share, refusals, the cuts it packs and its device bytes.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const nv = @import("cuda_nvfp4.zig");
const tp = @import("cuda_tp.zig");
const t = std.testing;

fn glimmer(quant: cfg_mod.Quant) cfg_mod.Config {
    var c: cfg_mod.Config = .{
        .layers = 52,
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .intermediate = 19968,
        .vocab = 202048,
        .max_position = 1048576,
        .sliding_window = 2048,
        .quant = quant,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 1,
        .output_multiplier = 1,
        .final_logit_softcapping = 20,
    };
    for (0..52) |i| c.layer_kind[i] = if (i % 4 == 3) .full else .sliding;
    return c;
}

test "muse_glimmer tp: ranks hold 1/W of the heads and MLP rows; two KV heads repeat across four ranks" {
    const full = glimmer(.modelopt_nvfp4);
    const two = try full.local(.{ .rank = 1, .world = 2 });
    try t.expectEqual(@as(usize, 16), two.heads);
    try t.expectEqual(@as(usize, 1), two.kv_heads);
    try t.expectEqual(@as(usize, 9984), two.intermediate);
    try t.expectEqual(@as(usize, 6656), two.hidden);
    try t.expectEqual(@as(usize, 1), two.tp.kvHead0(full.kv_heads));
    for ([_]u32{ 0, 1, 2, 3 }, [_]usize{ 0, 0, 1, 1 }) |r, kv0| {
        const four = try full.local(.{ .rank = r, .world = 4 });
        try t.expectEqual(@as(usize, 8), four.heads);
        try t.expectEqual(@as(usize, 1), four.kv_heads);
        try t.expectEqual(@as(usize, 4992), four.intermediate);
        try t.expectEqual(kv0, four.tp.kvHead0(full.kv_heads));
    }
    const one = try full.local(.{});
    try t.expectEqual(full.heads, one.heads);
}

test "muse_glimmer tp: worlds other than 1, 2 and 4, ranks past the world, and BF16 or fractional_q4 are refused" {
    const full = glimmer(.modelopt_nvfp4);
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 3 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 2, .world = 2 }));
    try t.expectError(error.UnsupportedTp, full.local(.{ .rank = 0, .world = 8 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.none).local(.{ .rank = 0, .world = 2 }));
    try t.expectError(error.TpNeedsNvfp4, glimmer(.fractional_q4).local(.{ .rank = 1, .world = 4 }));
    var wide = full;
    wide.hidden = 8448 + 64; // past the fused post-norm's register row
    try t.expectError(error.UnsupportedTp, wide.local(.{ .rank = 0, .world = 2 }));
    var odd = full;
    odd.intermediate = 19968 + 64; // a rank's MLP rows would not be whole lane groups
    try t.expectError(error.UnsupportedTp, odd.local(.{ .rank = 0, .world = 4 }));
}

test "muse_glimmer tp: each rank packs its heads, its KV head, its MLP rows and its o and down inputs" {
    const full = glimmer(.modelopt_nvfp4);
    const r1 = nv.cutOf(&full, .{ .rank = 1, .world = 2 }, 0);
    try t.expectEqual(@as(usize, 2048), r1.row0);
    try t.expectEqual(@as(?usize, 2048), r1.rows);
    const k3 = nv.cutOf(&full, .{ .rank = 3, .world = 4 }, 1);
    try t.expectEqual(@as(usize, 128), k3.row0);
    try t.expectEqual(@as(?usize, 128), k3.rows);
    const k1 = nv.cutOf(&full, .{ .rank = 1, .world = 4 }, 2);
    try t.expectEqual(@as(usize, 0), k1.row0);
    const o2 = nv.cutOf(&full, .{ .rank = 2, .world = 4 }, 4);
    try t.expectEqual(@as(usize, 2048), o2.col0);
    try t.expectEqual(@as(?usize, 1024), o2.cols);
    try t.expectEqual(@as(?usize, null), o2.rows);
    const up = nv.cutOf(&full, .{ .rank = 1, .world = 4 }, 6);
    try t.expectEqual(@as(usize, 4992), up.row0);
    const down = nv.cutOf(&full, .{ .rank = 3, .world = 4 }, 7);
    try t.expectEqual(@as(usize, 3 * 4992), down.col0);
    try t.expectEqual(@as(?usize, 4992), down.cols);
    const whole = nv.cutOf(&full, .{}, 7);
    try t.expectEqual(@as(?usize, null), whole.cols);
}

test "muse_glimmer tp: rank 0 alone holds the lm_head; the ranks' layer bytes add up to one GPU's" {
    const full = glimmer(.modelopt_nvfp4);
    const one = try layout.textWeightBytes(&full);
    const head = try layout.nvfp4MatrixBytes(full.vocab, full.hidden);
    const embed = full.vocab * (full.hidden / 2 + full.hidden / 16);
    const r0 = try layout.textWeightBytes(&(try full.local(.{ .rank = 0, .world = 2 })));
    const r1 = try layout.textWeightBytes(&(try full.local(.{ .rank = 1, .world = 2 })));
    try t.expectEqual(head, r0 - r1);
    const norms = full.hidden * 2 * (1 + 4 * full.layers);
    try t.expectEqual(one - embed - head - norms, (r0 - embed - head - norms) + (r1 - embed - norms));
}

test "muse_glimmer tp: the ranks serve the fewest streams; a --parallel some rank cannot fit is refused" {
    try t.expectEqual(@as(usize, 4), try tp.served(4, 4, true));
    try t.expectError(error.ParallelPastMemory, tp.served(4, 3, true));
    try t.expectEqual(@as(usize, 3), try tp.served(4, 3, false));
    try t.expectError(error.NoStreamFits, tp.served(4, 0, false));
    try t.expectError(error.ParallelPastMemory, tp.served(4, 0, true));
}

test "muse_glimmer tp: rank 1's scratch holds no logits rows" {
    const full = glimmer(.modelopt_nvfp4);
    const r0 = try layout.scratchBytes(&(try full.local(.{ .rank = 0, .world = 2 })), 1024);
    const r1 = try layout.scratchBytes(&(try full.local(.{ .rank = 1, .world = 2 })), 1024);
    try t.expect(r0 - r1 >= layout.max_logit_rows * full.vocab * @sizeOf(f32));
}

test "muse_glimmer tp: a forward step's header carries the pass options so every rank runs the same pass" {
    // Both ForwardOptions flags must cross the TP wire so rank 1 never runs last-layer collectives rank 0 skipped.
    try t.expect(@hasField(tp.Header, "write_taps"));
    try t.expect(@hasField(tp.Header, "kv_only"));
    if (@hasField(tp.Header, "write_taps") and @hasField(tp.Header, "kv_only")) {
        const d: tp.Header = .{ .op = @backingInt(tp.Op.forward) };
        try t.expectEqual(@as(u32, 0), d.write_taps);
        try t.expectEqual(@as(u32, 0), d.kv_only);
        const h: tp.Header = .{ .op = @backingInt(tp.Op.forward), .prompt = 1, .write_taps = 0, .kv_only = 1 };
        var buf: [@sizeOf(tp.Header)]u8 = undefined;
        @memcpy(&buf, std.mem.asBytes(&h));
        var back: tp.Header = undefined;
        @memcpy(std.mem.asBytes(&back), &buf);
        try t.expectEqual(@as(u32, 1), back.prompt);
        try t.expectEqual(@as(u32, 0), back.write_taps);
        try t.expectEqual(@as(u32, 1), back.kv_only);
        try t.expectEqual(@as(usize, 56), @sizeOf(tp.Header));
        try t.expect(@sizeOf(tp.Header) + 1024 * 4 + tp.max_chains * @sizeOf(tp.ChainWire) <= tp.frame_bytes);
    }
}
