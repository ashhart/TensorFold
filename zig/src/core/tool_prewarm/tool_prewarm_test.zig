//! Adversarial host tests for tool-call boilerplate compiler, multi-session LRU drafter, and exact verifier.
const std = @import("std");
const tp = @import("root.zig");

fn buildCodingAgentRegistry(allocator: std.mem.Allocator) !tp.ToolRegistry {
    var reg = try tp.ToolRegistry.init(.{});
    errdefer reg.deinit(allocator);

    const read_props = [_]tp.PropertySpec{
        .{ .name = "path", .kind = .string },
        .{ .name = "start_line", .kind = .integer },
    };
    _ = try reg.addTool(allocator, .{ .name = "read_file", .properties = &read_props }, tp.TokenEncoder.byte_level);

    const edit_props = [_]tp.PropertySpec{
        .{ .name = "path", .kind = .string },
        .{ .name = "target", .kind = .string },
        .{ .name = "replacement", .kind = .string },
    };
    _ = try reg.addTool(allocator, .{ .name = "edit_file", .properties = &edit_props }, tp.TokenEncoder.byte_level);

    const mode_enum = [_][]const u8{"\"sync\""};
    const run_props = [_]tp.PropertySpec{
        .{ .name = "command", .kind = .string },
        .{ .name = "mode", .kind = .string, .enum_json = &mode_enum },
        .{ .name = "dry_run", .kind = .boolean },
    };
    _ = try reg.addTool(allocator, .{ .name = "run_command", .properties = &run_props }, tp.TokenEncoder.byte_level);
    return reg;
}

/// Simulates full byte-level speculative decoding over `target_stream`, proving 0-bit output drift.
fn runSpeculativeLoop(
    allocator: std.mem.Allocator,
    drafter: *tp.ToolPrewarmDrafter,
    session_id: u64,
    target_stream: []const u8,
    k: usize,
    stats: *tp.VerifyStats,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var draft_toks: [64]u32 = undefined;
    var target_toks: [65]u32 = undefined;
    var emitted_toks: [65]u32 = undefined;
    var pos: usize = 0;

    while (pos < target_stream.len) {
        const max_d = @min(k, target_stream.len - pos - 1);
        const d = if (max_d > 0) drafter.proposeDraftTokens(session_id, max_d, &draft_toks) else 0;
        for (0..d + 1) |i| target_toks[i] = target_stream[pos + i];
        const outcome = try tp.verifyExact(draft_toks[0..d], target_toks[0 .. d + 1], &emitted_toks, stats);
        try std.testing.expectEqual(outcome.accepted + 1, outcome.emitted_count);
        for (0..outcome.emitted_count) |i| {
            const b: u8 = @intCast(emitted_toks[i]);
            try out.append(allocator, b);
        }
        try drafter.commitBytes(allocator, session_id, out.items[pos .. pos + outcome.emitted_count]);
        pos += outcome.emitted_count;
    }
    return out.toOwnedSlice(allocator);
}

test "coding-agent multi-tool schemas emit exact LCP, disambiguated boilerplate, and 0-drift decode" {
    const gpa = std.testing.allocator;
    var reg = try buildCodingAgentRegistry(gpa);
    defer reg.deinit(gpa);

    var d = try tp.ToolPrewarmDrafter.init(&reg, .{ .max_sessions = 8, .max_draft_k = 32 });
    defer d.deinit(gpa);

    // Step-by-step prefix disambiguation across read_file, edit_file, run_command.
    try d.commitBytes(gpa, 1, "{");
    var buf: [64]u8 = undefined;
    const lcp1 = d.proposeDraftBytes(1, 32, &buf);
    try std.testing.expectEqualStrings("\"name\":\"", buf[0..lcp1]);

    try d.commitBytes(gpa, 1, "\"name\":\"r");
    // Ambiguous between read_file and run_command: must propose 0 bytes.
    try std.testing.expectEqual(@as(usize, 0), d.proposeDraftBytes(1, 32, &buf));

    try d.commitBytes(gpa, 1, "e");
    // Uniquely read_file: proposes remainder of header + first required key + opening quote.
    const n_read = d.proposeDraftBytes(1, 32, &buf);
    try std.testing.expectEqualStrings("ad_file\",\"arguments\":{\"path\":\"", buf[0..n_read]);

    // Full end-to-end speculative loops across all 3 tools prove 0-bit drift and high boilerplate acceptance.
    const cases = [_][]const u8{
        "{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/core/main.zig\",\"start_line\":42}}",
        "{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"target\":\"x = 1;\",\"replacement\":\"x = 2;\"}}",
        "{\"name\":\"run_command\",\"arguments\":{\"command\":\"echo \\\"hi\\\"\",\"mode\":\"sync\",\"dry_run\":false}}",
    };
    for (cases, 0..) |stream, idx| {
        const sid: u64 = 100 + idx;
        var st: tp.VerifyStats = .{};
        const got = try runSpeculativeLoop(gpa, &d, sid, stream, 16, &st);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, stream, got);
        try std.testing.expect(d.isCompleted(sid));
        try std.testing.expect(!d.isDiverged(sid));
        try std.testing.expect(st.accepted_tokens > 25);
        try std.testing.expectEqual(@as(u64, 0), st.rejected_tokens);
        try std.testing.expectEqual(@as(u32, 10_000), st.acceptanceBps());
    }
}

test "off-schema, partial-mismatch, and sampled streams reject at exact index j with 0 output drift" {
    const gpa = std.testing.allocator;
    var reg = try buildCodingAgentRegistry(gpa);
    defer reg.deinit(gpa);

    var d = try tp.ToolPrewarmDrafter.init(&reg, .{ .max_sessions = 8, .max_draft_k = 32 });
    defer d.deinit(gpa);

    // Direct verifyExact mismatch-index contract checks.
    var emitted: [8]u32 = undefined;
    var vstats: tp.VerifyStats = .{};
    const o_mid = try tp.verifyExact(&.{ 10, 20, 30, 40 }, &.{ 10, 20, 99, 40, 50 }, &emitted, &vstats);
    try std.testing.expectEqual(@as(usize, 2), o_mid.accepted);
    try std.testing.expectEqual(@as(?usize, 2), o_mid.mismatch_index);
    try std.testing.expectEqual(@as(usize, 3), o_mid.emitted_count);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 99 }, emitted[0..3]);

    const o_zero = try tp.verifyExact(&.{ 10, 20 }, &.{ 77, 20, 30 }, &emitted, &vstats);
    try std.testing.expectEqual(@as(usize, 0), o_zero.accepted);
    try std.testing.expectEqual(@as(?usize, 0), o_zero.mismatch_index);
    try std.testing.expectEqualSlices(u32, &.{77}, emitted[0..1]);

    const o_all = try tp.verifyExact(&.{ 1, 2, 3 }, &.{ 1, 2, 3, 4 }, &emitted, &vstats);
    try std.testing.expectEqual(@as(usize, 3), o_all.accepted);
    try std.testing.expectEqual(@as(?usize, null), o_all.mismatch_index);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, emitted[0..4]);

    try std.testing.expectError(error.BufferSizeMismatch, tp.verifyExact(&.{ 1, 2 }, &.{ 1, 2 }, &emitted, null));

    // Adversarial off-schema / sampled streams must decode byte-identically with zero drift.
    const adversarial = [_][]const u8{
        "Plain prose response without any JSON tool call at all.",
        "{\"name\":\"unknown_tool\",\"arguments\":{\"x\":1}}",
        "{\"name\":\"read_file\",\"arguments\":{\"start_line\":1,\"path\":\"swapped_order.zig\"}}",
        "{\"name\":\"run_command\",\"arguments\":{\"command\":\"ls\",\"mode\":\"async\",\"dry_run\":true}}",
        "{\"name\":\"read_file\",\"arguments\":{\"path\":\"bad_int.zig\",\"start_line\":-}}",
        "{\"name\": \"read_file\", \"arguments\": {\"path\": \"spaced.zig\"}}",
    };
    for (adversarial, 0..) |stream, idx| {
        const sid: u64 = 200 + idx;
        var st: tp.VerifyStats = .{};
        const got = try runSpeculativeLoop(gpa, &d, sid, stream, 12, &st);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, stream, got);
        try std.testing.expect(d.isDiverged(sid));
        // Once diverged, drafter stays silent.
        var tmp: [16]u8 = undefined;
        try std.testing.expectEqual(@as(usize, 0), d.proposeDraftBytes(sid, 16, &tmp));
    }
}

test "UTF-8 and escaped property names, nested objects, arrays, const literals, and optional fields" {
    const gpa = std.testing.allocator;
    var reg = try tp.ToolRegistry.init(.{});
    defer reg.deinit(gpa);

    const nested_children = [_]tp.PropertySpec{
        .{ .name = "ver", .kind = .literal, .const_json = "2" },
        .{ .name = "tag\"\\name", .kind = .string },
    };
    const props = [_]tp.PropertySpec{
        .{ .name = "pfad_ü_ファイル", .kind = .string },
        .{ .name = "meta", .kind = .object, .children = &nested_children },
        .{ .name = "items", .kind = .array },
        .{ .name = "ratio", .kind = .number },
        .{ .name = "empty", .kind = .null_val },
    };
    _ = try reg.addTool(gpa, .{ .name = "complex\"tool", .properties = &props }, tp.TokenEncoder.byte_level);

    var d = try tp.ToolPrewarmDrafter.init(&reg, .{ .max_sessions = 4, .max_draft_k = 64 });
    defer d.deinit(gpa);

    const stream = "{\"name\":\"complex\\\"tool\",\"arguments\":{\"pfad_ü_ファイル\":\"/tmp/a\",\"meta\":{\"ver\":2,\"tag\\\"\\\\name\":\"v\"},\"items\":[\"a]b\",[1,2]],\"ratio\":-1.5e+2,\"empty\":null}}";
    var st: tp.VerifyStats = .{};
    const got = try runSpeculativeLoop(gpa, &d, 1, stream, 24, &st);
    defer gpa.free(got);
    try std.testing.expectEqualSlices(u8, stream, got);
    try std.testing.expect(d.isCompleted(1));
    try std.testing.expect(!d.isDiverged(1));
    try std.testing.expect(st.accepted_tokens > 40);

    // Optional property stops closing-brace speculation cleanly so extra optional keys never cause false draft.
    var opt_reg = try tp.ToolRegistry.init(.{});
    defer opt_reg.deinit(gpa);
    const opt_props = [_]tp.PropertySpec{
        .{ .name = "path", .kind = .string, .required = true },
        .{ .name = "limit", .kind = .integer, .required = false },
    };
    const idx = try opt_reg.addTool(gpa, .{ .name = "list_dir", .properties = &opt_props }, tp.TokenEncoder.byte_level);
    try std.testing.expect(!opt_reg.tools.items[idx].closed);
    var od = try tp.ToolPrewarmDrafter.init(&opt_reg, .{});
    defer od.deinit(gpa);
    try od.commitBytes(gpa, 1, "{\"name\":\"list_dir\",\"arguments\":{\"path\":\"/src\"");
    var probe: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), od.proposeDraftBytes(1, 16, &probe));
}

test "custom multi-byte token encoder emits exact pre-compiled token IDs at segment boundaries" {
    const gpa = std.testing.allocator;
    const CustomEnc = struct {
        fn encode(_: ?*anyopaque, bytes: []const u8, out: []u32) tp.Error!usize {
            const chunks = (bytes.len + 1) / 2;
            if (chunks > out.len) return error.TokenCapacityExceeded;
            for (0..chunks) |i| {
                const lo: u32 = bytes[2 * i];
                const hi: u32 = if (2 * i + 1 < bytes.len) bytes[2 * i + 1] else 0;
                out[i] = 10_000 + (lo << 8) + hi;
            }
            return chunks;
        }
    };
    const enc: tp.TokenEncoder = .{ .ctx = null, .encodeFn = CustomEnc.encode };
    var reg = try tp.ToolRegistry.init(.{});
    defer reg.deinit(gpa);
    const props = [_]tp.PropertySpec{.{ .name = "path", .kind = .string }};
    _ = try reg.addTool(gpa, .{ .name = "read", .properties = &props }, enc);

    var d = try tp.ToolPrewarmDrafter.init(&reg, .{ .max_sessions = 4, .max_draft_k = 32 });
    defer d.deinit(gpa);
    try d.resetSession(gpa, 7);

    var toks: [32]u32 = undefined;
    const n0 = d.proposeDraftTokens(7, 32, &toks);
    try std.testing.expect(n0 > 0);
    try std.testing.expect(toks[0] >= 10_000);

    // Mid-segment on non-byte encoder must return 0 rather than leaking raw byte IDs.
    try d.commitBytes(gpa, 7, "{");
    try std.testing.expectEqual(@as(usize, 0), d.proposeDraftTokens(7, 32, &toks));

    // At next clean segment boundary (after string closes), emits pre-compiled closing token IDs.
    try d.commitBytes(gpa, 7, "\"name\":\"read\",\"arguments\":{\"path\":\"a.zig\"");
    const n_close = d.proposeDraftTokens(7, 32, &toks);
    try std.testing.expectEqual(@as(usize, 1), n_close);
    try std.testing.expectEqual(@as(u32, 10_000 + (@as(u32, '}') << 8) + '}'), toks[0]);
}

test "fail-closed schema limits: depth, duplicate keys, empty names, oversized skeletons, invalid UTF-8" {
    const gpa = std.testing.allocator;
    const tiny: tp.Limits = .{
        .max_tools = 2,
        .max_depth = 2,
        .max_properties = 2,
        .max_name_bytes = 8,
        .max_literal_bytes = 8,
        .max_skeleton_bytes = 64,
        .max_segments = 8,
        .max_tokens_per_segment = 64,
    };

    // Empty / oversized / invalid UTF-8 tool names.
    try std.testing.expectError(error.InvalidSchema, tp.compileTool(gpa, .{ .name = "" }, tiny, tp.TokenEncoder.byte_level));
    try std.testing.expectError(error.InvalidSchema, tp.compileTool(gpa, .{ .name = "tool_name_too_long" }, tiny, tp.TokenEncoder.byte_level));
    try std.testing.expectError(error.InvalidUtf8, tp.compileTool(gpa, .{ .name = &.{ 0xFF, 0xFE } }, tiny, tp.TokenEncoder.byte_level));

    // Duplicate property names & too many properties.
    const dup_props = [_]tp.PropertySpec{
        .{ .name = "a", .kind = .string },
        .{ .name = "a", .kind = .integer },
    };
    try std.testing.expectError(error.DuplicatePropertyName, tp.compileTool(gpa, .{ .name = "t", .properties = &dup_props }, tiny, tp.TokenEncoder.byte_level));

    const three_props = [_]tp.PropertySpec{
        .{ .name = "a", .kind = .string },
        .{ .name = "b", .kind = .string },
        .{ .name = "c", .kind = .string },
    };
    try std.testing.expectError(error.TooManyProperties, tp.compileTool(gpa, .{ .name = "t", .properties = &three_props }, tiny, tp.TokenEncoder.byte_level));

    // Deep nesting beyond max_depth = 2 (depth 1 -> depth 2 -> depth 3 rejected).
    const leaf = [_]tp.PropertySpec{.{ .name = "z", .kind = .integer }};
    const mid = [_]tp.PropertySpec{.{ .name = "y", .kind = .object, .children = &leaf }};
    const root_p = [_]tp.PropertySpec{.{ .name = "x", .kind = .object, .children = &mid }};
    try std.testing.expectError(error.DepthLimitExceeded, tp.compileTool(gpa, .{ .name = "deep", .properties = &root_p }, tiny, tp.TokenEncoder.byte_level));

    // Children on non-object, literal without const/enum, duplicate enum entries, oversized skeleton.
    const bad_child = [_]tp.PropertySpec{.{ .name = "x", .kind = .string, .children = &leaf }};
    try std.testing.expectError(error.InvalidSchema, tp.compileTool(gpa, .{ .name = "t", .properties = &bad_child }, tiny, tp.TokenEncoder.byte_level));
    const bad_lit = [_]tp.PropertySpec{.{ .name = "x", .kind = .literal }};
    try std.testing.expectError(error.InvalidSchema, tp.compileTool(gpa, .{ .name = "t", .properties = &bad_lit }, tiny, tp.TokenEncoder.byte_level));
    const dup_enum = [_][]const u8{ "\"a\"", "\"a\"" };
    const bad_enum = [_]tp.PropertySpec{.{ .name = "x", .kind = .string, .enum_json = &dup_enum }};
    try std.testing.expectError(error.InvalidSchema, tp.compileTool(gpa, .{ .name = "t", .properties = &bad_enum }, tiny, tp.TokenEncoder.byte_level));

    var small_lim = tiny;
    small_lim.max_skeleton_bytes = 20;
    try std.testing.expectError(error.SkeletonTooLarge, tp.compileTool(gpa, .{ .name = "abcdef" }, small_lim, tp.TokenEncoder.byte_level));

    // Duplicate tool name and max_tools cap in ToolRegistry.
    var reg = try tp.ToolRegistry.init(tiny);
    defer reg.deinit(gpa);
    _ = try reg.addTool(gpa, .{ .name = "t1" }, tp.TokenEncoder.byte_level);
    try std.testing.expectError(error.DuplicateToolName, reg.addTool(gpa, .{ .name = "t1" }, tp.TokenEncoder.byte_level));
    _ = try reg.addTool(gpa, .{ .name = "t2" }, tp.TokenEncoder.byte_level);
    try std.testing.expectError(error.TooManyTools, reg.addTool(gpa, .{ .name = "t3" }, tp.TokenEncoder.byte_level));
}

test "multi-session isolation, deterministic LRU eviction, stream cap, and OOM unwind" {
    const gpa = std.testing.allocator;
    var reg = try buildCodingAgentRegistry(gpa);
    defer reg.deinit(gpa);

    var d = try tp.ToolPrewarmDrafter.init(&reg, .{
        .max_sessions = 2,
        .max_draft_k = 32,
        .max_stream_bytes = 128,
    });
    defer d.deinit(gpa);

    // Interleave sessions 10 (read_file) and 20 (edit_file); verify complete isolation.
    try d.commitBytes(gpa, 10, "{\"name\":\"re");
    try d.commitBytes(gpa, 20, "{\"name\":\"e");
    var b10: [64]u8 = undefined;
    var b20: [64]u8 = undefined;
    const n10 = d.proposeDraftBytes(10, 64, &b10);
    const n20 = d.proposeDraftBytes(20, 64, &b20);
    try std.testing.expectEqualStrings("ad_file\",\"arguments\":{\"path\":\"", b10[0..n10]);
    try std.testing.expectEqualStrings("dit_file\",\"arguments\":{\"path\":\"", b20[0..n20]);

    // Touch session 10 so session 20 becomes LRU; oversized commit on session 99 must NOT evict session 20.
    try d.commitBytes(gpa, 10, "ad_file");
    const big: [200]u8 = @splat('a');
    try std.testing.expectError(error.StreamLimitExceeded, d.commitBytes(gpa, 99, &big));
    try std.testing.expect(d.hasSession(20));
    try std.testing.expectEqual(@as(u64, 0), d.evictions);

    // Inserting valid session 30 evicts LRU session 20 while keeping MRU session 10 intact.
    try d.commitBytes(gpa, 30, "{\"name\":\"ru");
    try std.testing.expectEqual(@as(usize, 2), d.sessionCount());
    try std.testing.expectEqual(@as(u64, 1), d.evictions);
    try std.testing.expect(!d.hasSession(20));
    try std.testing.expect(d.hasSession(10));
    try std.testing.expect(d.hasSession(30));

    var b10_after: [64]u8 = undefined;
    const n10_after = d.proposeDraftBytes(10, 64, &b10_after);
    try std.testing.expectEqualStrings("\",\"arguments\":{\"path\":\"", b10_after[0..n10_after]);

    // Exhaustive OOM unwind across registry compilation and multi-session drafting.
    const OomProbe = struct {
        fn run(a: std.mem.Allocator) !void {
            var r = try buildCodingAgentRegistry(a);
            defer r.deinit(a);
            var dr = try tp.ToolPrewarmDrafter.init(&r, .{ .max_sessions = 2, .max_draft_k = 16 });
            defer dr.deinit(a);
            try dr.commitBytes(a, 1, "{\"name\":\"re");
            try dr.commitBytes(a, 2, "{\"name\":\"e");
            try dr.commitBytes(a, 3, "{\"name\":\"ru");
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.run, .{});
}
