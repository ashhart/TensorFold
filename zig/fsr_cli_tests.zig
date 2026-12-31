const std = @import("std");
const cli = @import("src/server/cli.zig");
const api = @import("engine_api");

test "FSR CLI forwards explicit budgets and refuses unsupported backends and families before loading" {
    if (@import("builtin").os.tag != .macos and @import("builtin").os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var usage: cli.Usage = .{};
    const plain = try cli.request(a, "unused", "qwen4_exp", try cli.parse(a, &.{"model"}, &usage));
    try std.testing.expect(plain.ssd_experts_gib == null and !plain.ple_on_ssd and plain.fsr_trace == null);
    if (@import("builtin").os.tag == .macos) {
        const args = try cli.parse(a, &.{ "model", "--ssd-experts=16.5", "--ple-on-ssd", "--fsr-route-trace", "route.jsonl" }, &usage);
        const on = try cli.request(a, "unused", "qwen4_exp", args);
        try std.testing.expectEqual(@as(?f64, 16.5), on.ssd_experts_gib);
        try std.testing.expect(on.ple_on_ssd);
        try std.testing.expectEqualStrings("route.jsonl", on.fsr_trace.?);
        try std.testing.expect(on.fsrRefusal("metal") == null);
        for ([_][]const u8{ "cuda", "hip", "xpu" }) |backend| try std.testing.expect(on.fsrRefusal(backend) != null);
        var other = on;
        other.model_type = "glm5_next";
        try std.testing.expect(other.fsrRefusal("metal") != null);
        other = on;
        other.speed_up = "pair";
        try std.testing.expect(other.fsrRefusal("metal") != null);
        const paged = try cli.request(a, "unused", "qwen4_exp", try cli.parse(a, &.{ "model", "--horizon-kv", "/kv", "--horizon-window=16384", "--parallel", "2", "--ple-on-ssd" }, &usage));
        try std.testing.expectEqualStrings("/kv", paged.horizon_kv.?);
        try std.testing.expectEqual(@as(?u32, 16384), paged.horizon_window);
        try std.testing.expect(paged.fsrRefusal("metal") == null and plain.horizon_kv == null);
        const splices = try cli.request(a, "unused", "qwen4_exp", try cli.parse(a, &.{ "model", "--precog-dir", "/rows" }, &usage));
        try std.testing.expect(splices.precog and !paged.precog);
        for ([_][]const u8{ "cuda", "hip", "xpu", "cpu" }) |backend| try std.testing.expectStringStartsWith(paged.fsrRefusal(backend).?, "--horizon-kv requires");
        for (0..9) |i| {
            other = paged;
            switch (i) {
                0 => other.horizon_kv = null,
                1 => other.horizon_window = 12286,
                2 => other.speed_up = "pair",
                3 => other.drafter = "drafter",
                4 => other.vision = .{},
                5 => other.learn = "/learn",
                6 => other.spill = .evicted,
                7 => other.lanes = 1,
                else => other.lanes_fixed = false,
            }
            try std.testing.expectStringStartsWith(other.fsrRefusal("metal").?, "--horizon-");
        }
        for ([_][]const u8{ "", "0", "12284", "16386", "x" }) |bad| try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--horizon-kv=/kv", "--horizon-window", bad }, &usage));
        for ([_][]const u8{ "0", "-1", "nan", "inf", "1e20", "bad" }) |bad| {
            try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--ssd-experts", bad }, &usage));
            other = on;
            other.ssd_experts_gib = std.fmt.parseFloat(f64, bad) catch std.math.nan(f64);
            try std.testing.expect(other.fsrRefusal("metal") != null);
        }
        for ([_][]const u8{ "--horizon-kv=", "--horizon-kv=/k\x00v" }) |bad| {
            try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", bad }, &usage));
            try std.testing.expect(std.mem.indexOf(u8, usage.message, "ExpectedLocalFolder") != null);
        }
    } else {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--horizon-window=16384" }, &usage));
        try std.testing.expect(std.mem.indexOf(u8, usage.message, "is not served by the native engine") != null);
        const cuda_glm = try cli.request(a, "unused", "glm5_next", try cli.parse(a, &.{ "model", "--horizon-kv=/kv" }, &usage));
        try std.testing.expectEqualStrings("/kv", cuda_glm.horizon_kv.?);
        try std.testing.expect(cuda_glm.fsrRefusal("cuda") == null);
    }
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "model", "--fsr-route-trace=" }, &usage));
    const hip_only = try cli.request(a, "unused", "qwen3_5_moe", try cli.parse(a, &.{ "model", "--fsr-route-trace", "hip.jsonl" }, &usage));
    try std.testing.expectEqualStrings("hip.jsonl", hip_only.fsr_trace.?);
    try std.testing.expect(hip_only.fsrRefusal("hip") == null);
    var hip_bad = hip_only;
    hip_bad.tp = 2;
    try std.testing.expect(hip_bad.fsrRefusal("hip") != null);
    hip_bad = hip_only;
    hip_bad.model_type = "qwen3_5";
    try std.testing.expect(hip_bad.fsrRefusal("hip") != null);
    hip_bad = hip_only;
    hip_bad.ple_on_ssd = true;
    try std.testing.expect(hip_bad.fsrRefusal("hip") != null);
}

test "FSR CLI: each --horizon-kv refusal and the unchanged result without it, on every platform" {
    const plain: api.Open = .{ .dir = "unused", .model_type = "qwen4_exp" };
    for ([_][]const u8{ "metal", "cuda", "hip", "xpu", "cpu" }) |backend| try std.testing.expect(plain.fsrRefusal(backend) == null);
    var off = plain;
    off.ple_on_ssd = true; // the horizon gates must not fire for --ple-on-ssd alone, beside what they refuse
    off.drafter = "drafter";
    off.vision = .{};
    off.learn = "/learn";
    off.spill = .evicted;
    off.precog = true;
    off.lanes_fixed = true;
    off.lanes = 1;
    try std.testing.expect(off.fsrRefusal("metal") == null);
    off.horizon_window = 16384;
    try refused(off, "metal", "--horizon-window sizes --horizon-kv's window: give --horizon-kv a folder too");

    var on = plain;
    on.horizon_kv = "/kv";
    const rounds = "--horizon-kv serves through shared rounds: give --parallel 2 or more";
    try refused(on, "metal", rounds); // --parallel auto, the default, opens the single-reply host
    on.lanes_fixed = true;
    on.lanes = 2;
    try std.testing.expect(on.fsrRefusal("metal") == null);
    on.horizon_window = 12288;
    on.drafter = "drafter";
    on.drafts = false; // --no-drafts loads no drafter, so there is no draft cache to keep
    try std.testing.expect(on.fsrRefusal("metal") == null);
    const needs = "--horizon-kv requires Qwen4-35B-A3B (qwen4_exp) on Metal";
    for ([_][]const u8{ "cuda", "hip", "xpu", "cpu" }) |backend| try refused(on, backend, needs);
    var other = on;
    other.model_type = "glm5_next";
    try refused(other, "metal", needs);
    for ([_]u32{ 0, 12284, 12290 }) |bad| {
        other = on;
        other.horizon_window = bad;
        try refused(other, "metal", "--horizon-window takes a multiple of 4 tokens, 12288 or more");
    }
    other = on;
    other.speed_up = "pair";
    try refused(other, "metal", "--horizon-kv runs on one Mac: serve it without --speed-up");
    other = on;
    other.drafts = true;
    try refused(other, "metal", "--horizon-kv keeps no draft model's cache on SSD: serve it without --drafter");
    other = on;
    other.vision = .{};
    try refused(other, "metal", "--horizon-kv reads text conversations only: serve it without --vision");
    const kept = "--horizon-kv keeps its files while the server runs: serve it without the --learn flags, --prompt-cache-disk or --spill-gib";
    other = on;
    other.learn = "/learn";
    try refused(other, "metal", kept);
    other = on;
    other.spill = .evicted;
    try refused(other, "metal", kept);
    other = on;
    other.precog = true;
    try refused(other, "metal", "--horizon-kv moves older rows out of the buffers a splice fills and a capture reads: serve it without --precog-dir");
    other = on;
    other.lanes = 1;
    try refused(other, "metal", rounds);
}

test "FSR CLI: whatever --horizon-kv is accepted beside opens the shared host, the only one that pages" {
    const meta = @import("src/families/flashnext/batch_meta.zig");
    var accepted: usize = 0;
    for ([_]bool{ false, true }) |fixed| for ([_]u32{ 1, 2, 16 }) |lanes| for ([_]?[]const u8{ null, "pair" }) |link| for ([_]?[]const u8{ null, "/learn" }) |learn| for ([_]@FieldType(api.Open, "spill"){ .off, .evicted, .finish }) |spill| {
        const o: api.Open = .{ .dir = "unused", .model_type = "qwen4_exp", .horizon_kv = "/kv", .lanes_fixed = fixed, .lanes = lanes, .speed_up = link, .learn = learn, .spill = spill };
        if (o.fsrRefusal("metal") != null) continue;
        try std.testing.expect(meta.shared(o.lanes_fixed, o.lanes, o.speed_up != null, o.learn != null));
        accepted += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), accepted); // --parallel 2 and 16 alone
}

fn refused(o: api.Open, backend: []const u8, why: []const u8) !void {
    try std.testing.expectEqualStrings(why, o.fsrRefusal(backend) orelse return error.TestExpectedRefusal);
}
