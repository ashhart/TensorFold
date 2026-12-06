//! ERNIE 5.5's actual Loaded through the generic page planner: every stream's DSA rows on pages, the first's too.
const std = @import("std");
const api = @import("engine_api");
const kv = @import("core").kv_pool;
const ernie = @import("ernie5_5_cuda").native;
const streams = @import("cuda_streams.zig");
const t = std.testing;

const window = 16384;
const positions = window + ernie.window_rows;
/// The release's stream at that window as pages.layout counts it: HCA rings, index keys and table fixed (98.0 MiB).
const release: kv.Layout = .{ .fixed_bytes = 37 * (511 * 1024 + 384 * 4096) + 6 * positions * 256 + 33 * 4, .token_bytes = 6912, .page_tokens = 512, .snap_bytes = 0, .full_layers = 6 };

test "kv safety: ERNIE 5.5's Loaded plans a window of pages for each stream, one with the cache off and four" {
    const loaded: ernie.Loaded = .{ .backend = undefined, .facts = undefined, .rows = ernie.window_rows, .stream_bytes = release.fixed_bytes, .ctx = undefined, .deinit = undefined, .target = undefined, .layout = release };
    const each = release.pages(positions);
    try t.expectEqual(@as(usize, 33), each);
    for ([_]usize{ 1, 4 }) |lanes| {
        var problem: []const u8 = "";
        const o: api.Open = .{ .dir = "", .model_type = ernie.model_type, .lanes = @intCast(lanes), .lanes_fixed = true, .prompt_cache_gib = 0 };
        const b: streams.Budget = .{ .room = 20 << 30, .model = 0, .reserve = 0, .low = "", .window = window, .stream_bytes = release.fixed_bytes, .host_cache = false, .host_budget = 0, .share = false };
        const got = (try streams.count(ernie, t.allocator, loaded, o, b, &problem)) orelse return error.NoPlan;
        try t.expectEqual(lanes, got.streams);
        try t.expectEqual(lanes * each, got.paged.?.pages); // every stream's whole window, the engine's own among them
    }
}
