//! Stream context, sizing constants and shared helpers for the CUDA drafter.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const DeviceBuffer = cuda.DeviceBuffer;
const trace = @import("cuda_draft_trace.zig");
const Config = @import("cuda_draft_config.zig").Config;
const Draft = @import("cuda_draft.zig").Draft;
const tree = @import("cuda_draft_tree.zig");

/// Rows an absorb runs at once (the target's prompt chunks are at most this).
pub const max_rows = engine.most_verify; // taps absorbed at most this many rows a call (a prompt chunk's in pieces)
/// The logprob row's words (sample.cu's LP_WORDS) and its best-token capacity.
pub const lp_words = 3 + 2 * 20;
/// A hold's rows: the reference's 16-row blocks (dflash2.block), past the 8 the checkpoint was trained with.
pub const lp_top = 20;

/// A stream's context: its layers' key and value rings over [begin, end), and the drafts it holds (a chain or tree).
pub const Ctx = struct {
    ring: DeviceBuffer,
    begin: u64 = 0,
    end: u64 = 0,
    held: [engine.most_window]u32 = undefined,
    held_n: usize = 0,
    // a grown tree's parents (-1: the pending token) and nodes' log-chances under them; 0 nodes: a chain
    parents: [engine.most_window]i32 = undefined,
    own: [engine.most_window]f64 = undefined,
    grown: usize = 0,
    trace_active: bool = false,
    trace_base: usize = 0,
    trace_snapshot: trace.Snapshot((engine.most_window + 1) * lanes.draft_tree.branch) = .{},
    // the stream's tokens draft_frame has read, and whether one lay outside its spans (then drafts take the whole head)
    scanned: usize = 0,
    wide: bool = false,
    seen_gen: u32 = 0, // TF_X_DRAFT_HEAD_SEEN: the seen-tile cache generation this stream's scan was made against
};
pub fn fullHeadEnabled() bool {
    return platform.environment.read(bool, "TF_QWEN_DRAFT_FULL_HEAD", true) catch true;
}

/// The dense 27B's copy match beside DSpine; DFlash2 keeps long_match (see the commit for the measurements).
pub const copy_match_beside_dspine = 12;

/// The copy match beside a drafter: the dense 27B leaves short copies to its drafts, others keep the target's (0).
pub fn copyMatch(g: anytype, kind: Config.Kind) i64 {
    if (!@import("cuda_geometry.zig").dense27(g)) return 0;
    return switch (kind) {
        .dflash2 => lanes.windows.long_match,
        .dspine => copy_match_beside_dspine,
    };
}

/// The copy match a loaded drafter reports in its facts: its target's geometry and its own kind.
pub fn factsCopyMatch(d: anytype) i64 {
    return copyMatch(d.e.g, d.c.kind);
}

/// TF_TIMING=1: each call's wall time on stderr.
pub fn timing(what: []const u8, io: std.Io, t0: std.Io.Timestamp) void {
    if (!(platform.environment.read(bool, "TF_TIMING", false) catch false)) return;
    const now = std.Io.Clock.awake.now(io);
    const ns: f64 = @floatFromInt(t0.durationTo(now).toNanoseconds());
    const at: f64 = @floatFromInt(@mod(now.toNanoseconds(), 1_000_000_000_000));
    std.debug.print("[timing] {s} {d:.2} ms at {d:.1}\n", .{ what, ns / 1e6, at / 1e6 });
}

test {
    _ = tree;
    _ = @import("cuda_draft_copy_test.zig");
}

test "a drafter config with a zero divisor is refused, and any admitted rank's selector rows fit the staging area" {
    const gpa = std.testing.allocator;
    const target: engine.Geometry = .{ .hidden = 5120, .intermediate = 17408, .layers = 64, .vocab = 248320, .k_heads = 16, .v_heads = 48, .q_heads = 24, .kv_heads = 4, .eps = 1e-6, .tied = false, .context = 262144, .linear = @splat(false) };
    const text =
        \\{"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":248070,"selector_rank":256,
        \\ "selector_top_k":16,"target_layer_ids":[5,19,33,47,61]},"head_dim":128,"hidden_size":5120,"intermediate_size":17408,
        \\ "num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-06,
        \\ "rope_parameters":{"rope_theta":10000000},"sliding_window":2048,"vocab_size":248320,"use_sliding_window":true,
        \\ "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"]}
    ;
    try std.testing.expectEqual(@as(usize, 256), (try Config.parse(gpa, text, target)).rank);
    for ([_][2][]const u8{ .{ "\"conv_group_size\":16", "\"conv_group_size\":0" }, .{ "\"num_key_value_heads\":8", "\"num_key_value_heads\":0" } }) |r| {
        const bad = try std.mem.replaceOwned(u8, gpa, text, r[0], r[1]);
        defer gpa.free(bad);
        try std.testing.expectError(error.BadDraftConfig, Config.parse(gpa, bad, target));
    }
    // the kernels rope with theta alone: a scaled rope is refused, an explicit default one is read
    for ([_][2][]const u8{ .{ "{\"rope_theta\"", "{\"rope_type\":\"yarn\",\"factor\":4.0,\"rope_theta\"" }, .{ "{\"rope_theta\"", "{\"type\":\"yarn\",\"rope_theta\"" }, .{ "\"sliding_window\"", "\"rope_scaling\":{\"type\":\"yarn\"},\"sliding_window\"" } }) |r| {
        const scaled = try std.mem.replaceOwned(u8, gpa, text, r[0], r[1]);
        defer gpa.free(scaled);
        try std.testing.expectError(error.UnsupportedDraftConfig, Config.parse(gpa, scaled, target));
    }
    const plain = try std.mem.replaceOwned(u8, gpa, text, "{\"rope_theta\"", "{\"rope_type\":\"default\",\"rope_theta\"");
    defer gpa.free(plain);
    try std.testing.expectEqual(@as(usize, 256), (try Config.parse(gpa, plain, target)).rank);
    const wide = try std.mem.replaceOwned(u8, gpa, text, "\"selector_rank\":256", "\"selector_rank\":1024");
    defer gpa.free(wide);
    const c = try Config.parse(gpa, wide, target);
    try std.testing.expect(Draft.stagedLen(c.rank) >= Draft.hp_at + (c.block - 1) * c.rank * 2);
}

test "TF_TIMING: the platform parses unset, valid and malformed text" {
    try std.testing.expectEqual(@as(?u64, null), try platform.environment.parse("TF_TIMING", null));
    try std.testing.expectEqual(@as(?u64, 1), try platform.environment.parse("TF_TIMING", "1"));
    try std.testing.expectError(error.InvalidEnvironment, platform.environment.parse("TF_TIMING", "on"));
}
