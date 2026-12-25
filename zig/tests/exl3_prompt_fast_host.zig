//! Default selectors and arithmetic are checked against the supplied main, not approximate serial error.
const std = @import("std");
const t = std.testing;
const lane = @import("family").exl3_lane;
const fast = @import("exl3_proj").exl3_fast;
const baseline = @import("baseline");
fn read(name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, name, t.allocator, .limited(1 << 20));
}
test "EXL3 fast default: caller chunks preserve frozen-main topk 6 and 8 boundaries" {
    try t.expectEqual(@as(u32, 18), fast.dispatch.ungroupedMaxRows(true, null));
    for ([_]u32{ 6, 8 }) |topk| {
        const cap: u32 = if (topk == 6) 18 else 14;
        try t.expectEqual(cap, lane.fastMaxRows(topk));
        for ([_]u32{ 13, 14, 15, 17, 18, 19, 47, 48, 49, 63, 64, 65, 257 }) |total| {
            var at: u32 = 19;
            while (at < 19 + total) {
                const rows = @min(lane.fastMaxRows(topk), 19 + total - at);
                try t.expectEqual(@min(cap, 19 + total - at), rows);
                try t.expect(rows * topk * 2 <= 224);
                at += rows;
            }
            try t.expectEqual(19 + total, at);
        }
    }
}
test "EXL3 fast default: full-width planner IDs and exact H4 bucket bodies" {
    const s = try read("zig/kernels/metal/core/exl3_fast_moe.metal");
    defer t.allocator.free(s);
    try t.expect(std.mem.indexOf(u8, s, "threadgroup uint ex_arr[768];") != null);
    try t.expect(std.mem.indexOf(u8, s, "ex_arr[nj] = ex;") != null);
    try t.expect(std.mem.indexOf(u8, s, "else if (fast_ok && d.halves == 4u) b = 4u;") != null);
    try exactBody(s, "tf_exl3_fast_moe");
    const wide = try read("zig/kernels/metal/core/exl3_fast_moe128.metal");
    defer t.allocator.free(wide);
    try exactBody(wide, "tf_exl3_fast_moe128");
    const record = try read("zig/src/core/contract/dsv41_exl3_fast_records.zig");
    defer t.allocator.free(record);
    try t.expect(std.mem.indexOf(u8, record, "moe_plan\", .threads = 32, .tg_memory = 13056") != null);
}
fn frozen(name: []const u8, expected: []const u8, planner: bool) !void {
    const path = try std.mem.concat(t.allocator, u8, &.{ "zig/kernels/metal/core/", name });
    defer t.allocator.free(path);
    const text = try read(path);
    defer t.allocator.free(text);
    try inlineMcg(text);
    var kept: std.Io.Writer.Allocating = .init(t.allocator);
    defer kept.deinit();
    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_plan = false;
    var in_h4 = false;
    var in_routed = false;
    var in_wide = false;
    var in_direct32 = false;
    var in_mcg = false;
    while (lines.next()) |line| {
        // Refactored narrow loops and the new direct launch are covered by numerical replacement gates.
        if (planner) {
            if (std.mem.startsWith(u8, line, "template <uint H, uint W, uint Book")) in_routed = true;
            if (in_routed and std.mem.eql(u8, line, "template <uint H, uint W>")) in_routed = false;
            if (std.mem.startsWith(u8, line, "template <uint H, uint Book")) in_wide = true;
            if (in_wide and std.mem.eql(u8, line, "template <uint W>")) in_wide = false;
            if (std.mem.startsWith(u8, line, "#define TF_R32_STEP")) in_direct32 = true;
            if (std.mem.eql(u8, line, "#undef TF_R32_STEP")) {
                in_direct32 = false;
                _ = lines.next();
                continue;
            }
            if (in_routed or in_wide or in_direct32) continue;
            if (std.mem.indexOf(u8, line, "if (desc.halves == 5u)  { tf_exl3_fast_routed_step") != null) continue;
        }
        if (std.mem.startsWith(u8, line, "// H4 exact begin:")) in_h4 = true;
        if (std.mem.eql(u8, line, "// H4 exact end.")) {
            in_h4 = false;
            _ = lines.next();
            continue;
        }
        if (in_h4) continue;
        // Inline mcg branches are checked as copies of their table branches, then left out of the hash.
        const code = std.mem.trimStart(u8, line, " ");
        if (std.mem.eql(u8, code, baseline.inline_mcg)) in_mcg = true;
        if (std.mem.eql(u8, code, "} else {")) in_mcg = false;
        if (in_mcg) continue;
        if (planner and std.mem.startsWith(u8, line, "struct TfMoePlan {")) in_plan = true;
        if (planner and std.mem.startsWith(u8, line, "template <uint H, uint W>")) in_plan = false;
        if (std.mem.startsWith(u8, std.mem.trimStart(u8, line, " \t"), "//") or in_plan or std.mem.startsWith(u8, line, "TF_FAST_MOE_BUCKET_KERNEL(tf_exl3_fast_moe_h4_r4") or std.mem.startsWith(u8, line, "TF_FAST_MOE128_BUCKET_KERNEL(tf_exl3_fast_moe128_h4_r4")) continue;
        const mul1 = try std.mem.replaceOwned(u8, t.allocator, line, "tf_exl3_fast_routed_loop<H, W, 2u, ", "tf_exl3_fast_routed_loop<H, W, true, ");
        defer t.allocator.free(mul1);
        const table = try std.mem.replaceOwned(u8, t.allocator, mul1, "tf_exl3_fast_routed_loop<H, W, 0u, ", "tf_exl3_fast_routed_loop<H, W, false, ");
        defer t.allocator.free(table);
        const normalized = try std.mem.replaceOwned(u8, t.allocator, table, "plan->off[5]", "plan->off[4]");
        defer t.allocator.free(normalized);
        try kept.writer.writeAll(normalized);
        if (lines.index != null) try kept.writer.writeByte('\n');
    }
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(kept.written(), &hash, .{});
    try t.expectEqualStrings(expected, &std.fmt.bytesToHex(hash, .lower));
}
test "EXL3 fast default: every retained compute body equals literal main" {
    // main less the moved tf_exl3_fast_gateup_routes; the multi-row walks keep the one-row walk's chains and fold
    try frozen("exl3_fast_moe.metal", "18d7ad7b51a0b9fa2ff8aa858a3ff06f5d8bbd45bf92b6430e8b6777a61752c6", true);
    try frozen("exl3_fast_moe128.metal", "288b28ad94fdb5e06c7d67ea1aefc9564ddf770cbac1d6edc1970d7d5acd7af6", false);
}
test "EXL3 fast default: every single result bit and unequal lengths are rejected" {
    const original = [_]u8{ 0, 0, 0x80, 0x3f, 0x80, 0x3f };
    try baseline.requireExact(&original, &original);
    for (0..original.len * 8) |bit| {
        var changed = original;
        changed[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        try t.expectError(error.DefaultOutputChanged, baseline.requireExact(&original, &changed));
    }
    try t.expectError(error.DefaultOutputChanged, baseline.requireExact(&original, original[0..5]));
}

fn inlineMcg(text: []const u8) !void {
    try t.expectEqual(@as(usize, 8), std.mem.count(u8, text, "tf_fast_mcg("));
    const head = std.mem.indexOf(u8, text, "float(tf_fast_mcg(").?;
    const at = std.mem.lastIndexOf(u8, text[0..head], baseline.inline_mcg).? + baseline.inline_mcg.len;
    const mid = std.mem.indexOfPos(u8, text, at, "} else {").?;
    const body = text[at..mid];
    try t.expectEqual(@as(usize, 9), std.mem.count(u8, body, "\n"));
    try t.expectEqual(@as(usize, 8), std.mem.count(u8, body, "float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + "));
    const opened = try std.mem.replaceOwned(u8, t.allocator, body, "float(tf_fast_mcg(", "float(tab[");
    defer t.allocator.free(opened);
    const table = try std.mem.replaceOwned(u8, t.allocator, opened, "u))), a", "u)]), a");
    defer t.allocator.free(table);
    try t.expectEqual(@as(usize, 8), std.mem.count(u8, table, "u)]), a"));
    const rest = text[mid + "} else {".len ..];
    try t.expect(std.mem.startsWith(u8, rest, table));
    try t.expectEqual(@as(u8, '}'), rest[table.len]);
}

test "EXL3 fast default: the 16-column routed walk's mcg branch repeats its table branch at codebook 1" {
    const s = try read("zig/kernels/metal/core/exl3_fast_moe.metal");
    defer t.allocator.free(s);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, s, baseline.inline_mcg));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, s, baseline.inline_mcg32));
    const at = std.mem.indexOf(u8, s, baseline.inline_mcg).? + baseline.inline_mcg.len;
    const mid = std.mem.indexOfPos(u8, s, at, "} else {").?;
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, s[at..mid], "tf_exl3_fast_routed_loop<H, W, 1u, "));
    const table = try std.mem.replaceOwned(u8, t.allocator, s[at..mid], "<H, W, 1u, ", "<H, W, 0u, ");
    defer t.allocator.free(table);
    try t.expect(std.mem.startsWith(u8, s[mid + "} else {".len ..], table));
}

fn exactBody(text: []const u8, name: []const u8) !void {
    const a = std.mem.indexOf(u8, text, "// H4 exact begin:").?;
    const begin = std.mem.indexOfPos(u8, text, a, "[[kernel").?;
    const end = std.mem.indexOfPos(u8, text, begin, "// H4 exact end.").?;
    const h4 = try std.mem.concat(t.allocator, u8, &.{ name, "_h4_r4" });
    defer t.allocator.free(h4);
    const other = try std.mem.concat(t.allocator, u8, &.{ name, "_other" });
    defer t.allocator.free(other);
    const renamed = try std.mem.replaceOwned(u8, t.allocator, text[begin..end], h4, other);
    defer t.allocator.free(renamed);
    const normalized = try std.mem.replaceOwned(u8, t.allocator, renamed, "plan->off[4]", "plan->off[5]");
    defer t.allocator.free(normalized);
    try t.expect(std.mem.indexOfPos(u8, text, end, normalized) != null);
}

test "EXL3 fast default: baseline assembles frozen main planner with only the new header ABI" {
    const fixture = try read("zig/src/core/exl3_fast_main_plan.metal");
    defer t.allocator.free(fixture);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fixture, &hash, .{});
    try t.expectEqualStrings("66475f584f9d51775cf28a32288f6f1ed6275f8e6a69fc522a9177fadef682bc", &std.fmt.bytesToHex(hash, .lower));
    const assembled = try baseline.source(t.allocator);
    defer t.allocator.free(assembled);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, assembled, "struct TfMoePlan {"));
    try t.expect(std.mem.indexOf(u8, assembled, "ind[6][4]") != null);
    try t.expect(std.mem.indexOf(u8, assembled, "threadgroup uint ex_arr[224];") != null);
    try t.expect(std.mem.indexOf(u8, assembled, "uint b = 5u;") != null);
    try t.expect(std.mem.indexOf(u8, assembled, "else if (fast_ok && d.halves == 4u) b = 4u;") == null);
    try t.expect(std.mem.indexOf(u8, assembled, "codebook == 1u) {") == null);
    try t.expectEqual(@as(usize, 4), std.mem.count(u8, assembled, "} else if (false) {"));
}
