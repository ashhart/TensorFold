//! The glm_loop model type (GLM-5.4, text) on the GLM CUDA engine: full GLM-5.3's adapter with the loop's settings.
const std = @import("std");
const cuda = @import("cuda");
const native = @import("cuda_native.zig");
const ranks = @import("cuda_ranks.zig");
const env = @import("sys").env;

pub const model_type = @import("config_loop.zig").model_type;
/// Text in FITQ 2.0, or in one of its own releases with TFQ v6 experts beside it.
pub const formats: []const []const u8 = &.{ "fitq", "tfq6" };
pub const default_context = native.default_context;
pub const ceiling_switch = native.ceiling_switch;
pub const raisedCeiling = native.raisedCeiling;
pub const max_segments = native.max_segments;
pub const requestedLanes = native.requestedLanes;
pub const prompt_rows = native.prompt_rows;
pub const snap_grid = native.snap_grid;
pub const explains_open = native.explains_open;
pub const Room = native.Room;
pub const Options = native.Options;
pub const takes_drafter = true;
pub const Peer = native.Peer;
pub const LoneRun = native.LoneRun;
pub const Loaded = native.Loaded;
pub const benchmark = native.benchmark;
pub const attach = native.attach;
pub const share_states = native.share_states;
pub const priceWindows = native.priceWindows;
pub const fits = native.fits;
pub const refuse = native.refuse;
pub const kvPool = native.kvPool;
pub const Place = native.Place;
pub const place = native.place;
pub const weightShare = native.weightShare;
pub const capacity = native.capacity;
pub const window_rows = native.window_rows;
pub const snap_bytes = native.snap_bytes;
pub const snap_min_bytes = native.snap_min_bytes;
pub const snap_ready = native.snap_ready;
pub const snap_link = native.snap_link;
pub const snap_charged = native.snap_charged;
pub const snap_spare = native.snap_spare;
pub const snap_reuses = native.snap_reuses;
pub const snap_save = native.snap_save;
pub const snap_restore = native.snap_restore;
pub const snap_pool_pages = native.snap_pool_pages;
pub const share_pool = native.share_pool;
pub const share_attach = native.share_attach;
pub const share_kept_ppm = native.share_kept_ppm;
pub const share_salted = native.share_salted;
pub const snap_drop = native.snap_drop;
pub const startup_phase = native.startup_phase;

/// Settings a second key set does not fit: off here unless the operator names them, and then refused.
const defaults = [_][2][:0]const u8{ .{ "TF_KV_PAGES", "off" }, .{ "TF_GLM_PROMPT_PAIR", "0" }, .{ "TF_GLM_SHARED", "0" }, .{ "TF_GLM_MULTI_FILL", "0" } };

/// The loop's own refusals in words, and the family's.
pub fn explain(ptr: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LoopSetting => "GLM-5.4 runs each stream alone on whole BF16 KV rows: unset --kv-cache, TF_KV_PAGES and every TF_GLM_* setting for pages, pairs, solo chunks, graphs, shared rounds, batched prompts or packed weights",
        error.LoopFormat => "GLM-5.4 is served on CUDA from a FITQ 2.0 folder, or from one of its releases with TFQ v6 experts beside it (moe_L03.tffp6 and on): a release's own routed experts are not read",
        error.LoopReadsText => "GLM-5.4 reads text only on CUDA: serve without --vision",
        error.LoopCutShort => "TF_GLM_LAYERS cuts GLM-5.4 after its loop: give all its layers, or a number up to the loop's end",
        error.DrafterCutShort => "DFlash2 reads GLM-5.4 at its last layers, which TF_GLM_LAYERS cuts off: unset it, or serve without --drafter",
        error.DrafterTapOutside => "DFlash2 reads GLM-5.4 between its loop's end and its last layer, and this checkpoint's loop is split elsewhere: serve without --drafter",
        error.SharesNotOnRanks => "GLM-5.4 sums in three shares: serve it on three ranks, or on one that holds all three",
        error.SharesOneRankEach => "GLM-5.4 on one rank runs its three shares in one process: serve without --drafter, --vision, --mtp-confidence, prompt logprobs or structured output, or on three ranks",
        error.SharesKeepNoStates => "GLM-5.4 on one rank keeps no prompt states yet: serve with --prompt-cache-gib 0, or on three ranks",
        else => native.explain(ptr, err),
    };
}

/// Every rank's open: a window a stream, and prompts one at a time.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (o.vision != null) return error.LoopReadsText;
    for (defaults) |d| _ = env.setenv(d[0], d[1], 0);
    // a pass over several streams or prompts has one stream's second keys: refused here, not in a request
    for (defaults[2..]) |d| if (!std.mem.eql(u8, ranks.environment(d[0]) orelse "0", "0")) return error.LoopSetting;
    return native.open(gpa, io, ctx, dir, kernels, o);
}

test "GLM-5.4 config: images, shared rounds and batched prompts are refused before a device is touched, each in words" {
    const names = [_][:0]const u8{ "TF_KV_PAGES", "TF_GLM_PROMPT_PAIR", "TF_GLM_SHARED", "TF_GLM_MULTI_FILL" };
    const gpa = std.testing.allocator;
    var had: [names.len]?[:0]u8 = @splat(null);
    defer for (names, had) |name, v| if (v) |x| {
        _ = env.setenv(name, x, 1);
        gpa.free(x);
    } else {
        _ = env.unsetenv(name);
    };
    for (names, &had) |name, *v| if (std.c.getenv(name)) |x| {
        v.* = try gpa.dupeSentinel(u8, std.mem.span(x), 0);
        _ = env.unsetenv(name);
    };
    const o: Options = .{ .context = 4096, .drafts = true };
    var images = o;
    images.vision = .{ .image_tokens = 1, .max_images = 1 };
    try std.testing.expectError(error.LoopReadsText, open(gpa, std.testing.io, undefined, "/missing", null, images));
    for (names[2..]) |name| {
        _ = env.setenv(name, "1", 1);
        try std.testing.expectError(error.LoopSetting, open(gpa, std.testing.io, undefined, "/missing", null, o));
        _ = env.unsetenv(name);
    }
    for ([_]anyerror{ error.LoopReadsText, error.LoopSetting, error.LoopFormat, error.LoopCutShort, error.DrafterCutShort, error.DrafterTapOutside, error.SharesNotOnRanks, error.SharesOneRankEach, error.SharesKeepNoStates }) |e|
        try std.testing.expect(std.mem.indexOf(u8, explain(null, e).?, "GLM-5.4") != null); // not another model's words
}

test "GLM-5.4 config: a cache over the ranks opens one stream, and --parallel past it is refused" {
    const name = "TF_GLM_KV_RANKS";
    const gpa = std.testing.allocator;
    const had: ?[:0]u8 = if (std.c.getenv(name)) |x| try gpa.dupeSentinel(u8, std.mem.span(x), 0) else null;
    defer if (had) |x| {
        _ = env.setenv(name, x, 1);
        gpa.free(x);
    } else {
        _ = env.unsetenv(name);
    };
    _ = env.setenv(name, "1", 1);
    try std.testing.expectEqual(@as(u32, 1), try requestedLanes(4, false));
    try std.testing.expectError(error.KvRanksOneStream, requestedLanes(4, true));
    _ = env.unsetenv(name);
    try std.testing.expectEqual(@as(u32, 4), try requestedLanes(4, true));
}
