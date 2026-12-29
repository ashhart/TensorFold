//! Host regression tests for Ling CUDA Engine.bind OOM cleanup and CSA M-RoPE chunk boundary gating.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const weights = @import("weights.zig");
const dspark = @import("cuda_dspark.zig");
const fake = @import("fake_driver.zig");

const Engine = engine.Engine;

fn makeBindTestEngine(d: *const cuda.Driver, w: *weights.Weights, ds: ?*dspark.Drafter) Engine {
    w.* = .{
        .config = blk: {
            var c = std.mem.zeroes(@import("config.zig").Config);
            c.kda_heads = 2;
            c.vocab = 256;
            c.index_compress_ratio = 4;
            c.index_topk = 16;
            break :blk c;
        },
        .store = .{ .gpa = std.testing.allocator, .d = d },
        .embed = 0,
        .norm = 0,
        .head = null,
        .layers = &.{},
    };
    return .{
        .gpa = std.testing.allocator,
        .d = d,
        .c = w.config,
        .m = undefined,
        .stream = undefined,
        .w = undefined,
        .main = undefined,
        .g = .{ .w = w, .store = .{ .gpa = std.testing.allocator, .d = d }, .slot = &.{}, .absorb = &.{}, .kda_layers = 1, .mla_layers = 1, .freq = 0, .zero_bias = 0 },
        .att = undefined,
        .bp = undefined,
        .bd = undefined,
        .bs = undefined,
        .smp = undefined,
        .pairs = undefined,
        .capacity = 64,
        .chunk = 64,
        .dspark = ds,
    };
}

test "Engine.bind cleans up sequence state on prompt_logits and DSpark OOM without leaks" {
    const d = fake.driver();
    var w: weights.Weights = undefined;
    var ds_holder: dspark.Drafter = undefined;
    ds_holder.c = .{ .layers = 2, .hidden = 64, .window = 16, .block = 4, .tap_count = 2 };

    for ([_]?*dspark.Drafter{ null, &ds_holder }) |opt_ds| {
        // Control: full bind succeeds and dropSeq frees every device allocation cleanly.
        fake.reset(null, cuda.abi.success);
        defer _ = fake.sweep();
        {
            var e = makeBindTestEngine(&d, &w, opt_ds);
            defer e.seqs.deinit(e.gpa);
            try e.bind(0);
            const baseline_calls = fake.count();
            const want_live: usize = if (opt_ds != null) 3 else 2;
            try std.testing.expectEqual(want_live, fake.live());
            try std.testing.expect(e.seqs.items[0] != null);
            e.dropSeq(0);
            try std.testing.expectEqual(@as(usize, 0), fake.live());
            try std.testing.expectEqual(@as(usize, 0), fake.badReleases());
            try std.testing.expect(e.seqs.items[0] == null);

            // Fault sweep: fail every fallible driver call (including prompt_logits and DSpark allocs).
            for (1..baseline_calls + 1) |fail_at| {
                fake.reset(fail_at, cuda.abi.error_not_ready);
                try std.testing.expectError(error.NotReady, e.bind(0));
                try std.testing.expect(fake.fired());
                try std.testing.expect(e.seqs.items[0] == null);
                try std.testing.expectEqual(@as(usize, 0), fake.live());
                try std.testing.expectEqual(@as(usize, 0), fake.badReleases());
            }
        }
    }
    fake.reset(null, cuda.abi.success);
}

test "CSA M-RoPE block anchor straddling frame_end keeps live pos3 and defers graph capture" {
    const lanes = @import("lanes");
    const vision = @import("cuda_vision.zig");
    const state = @import("state.zig");

    // Centered 2x3 image at pos 1 -> frame_end=7, delta=-5, block 1 anchor 4 has H pos 2.
    const img = lanes.stream.Image{ .pixels = &.{}, .gh = 4, .gw = 6, .tokens = 6, .at = 1 };
    var pos3: [7 * 3]i32 = undefined;
    var delta: i32 = 0;
    vision.Images.buildPos3(&.{img}, 2, true, &pos3, &delta);
    try std.testing.expectEqual(@as(i32, -5), delta);
    try std.testing.expectEqual(@as(i32, 2), pos3[4 * 3 + 1]);

    var st: state.State = undefined;
    st.has_csa = true;
    st.csa_ratio = 4;
    st.mrope_frame_end = 7;
    try std.testing.expectEqual(@as(usize, 8), st.csaMropeEnd());
    st.mrope_frame_end = 8;
    try std.testing.expectEqual(@as(usize, 8), st.csaMropeEnd());
    st.mrope_frame_end = 9;
    try std.testing.expectEqual(@as(usize, 12), st.csaMropeEnd());
    st.has_csa = false;
    st.mrope_frame_end = 7;
    try std.testing.expectEqual(@as(usize, 7), st.csaMropeEnd());
}

test "Engine.seqBytes charges vision rows and per-stream M-RoPE pos3 buffer" {
    const vision = @import("cuda_vision.zig");
    const d = fake.driver();
    var w: weights.Weights = undefined;
    fake.reset(null, cuda.abi.success);
    defer _ = fake.sweep();

    var e = makeBindTestEngine(&d, &w, null);
    defer e.seqs.deinit(e.gpa);
    try e.bind(0);
    defer e.dropSeq(0);
    const plain_bytes = e.seqBytes();

    var img_holder: vision.Images = undefined;
    img_holder.limits = .{ .image_tokens = 16, .max_images = 4 };
    img_holder.out_hidden = 64;
    img_holder.max_pos = 1024;
    e.images = &img_holder;
    try std.testing.expectEqual(plain_bytes + vision.Images.rowBytes(16, 64) + vision.Images.pos3Bytes(1024), e.seqBytes());
}
