//! The weight map against the releases' safetensors headers: the folded tables, edited copies and the real shards.
const std = @import("std");
const st = @import("safetensors");
const config = @import("config.zig");
const config_test = @import("config_test.zig");
const names = @import("names.zig");

const t = std.testing;
pub const header_708b = @embedFile("fixtures/header_708b_fp8.txt");

/// Folded headers kept in the user's local folder; unset or blank skips the 37B checks.
pub fn header37b(a: std.mem.Allocator, bf16: bool) ![]const u8 {
    const dir = std.mem.span(std.c.getenv("TF_GIGACHAT4_HEADERS") orelse return error.SkipZigTest);
    if (std.mem.trim(u8, dir, " \t\r\n").len == 0) return error.SkipZigTest;
    const name = if (bf16) "header_37b_bf16.txt" else "header_37b_fp8.txt";
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 20));
}

fn attentionLayer(c: *const config.Config, last: bool) !u32 {
    var found: ?u32 = null;
    for (0..c.layers) |i| if (c.isDsa(@intCast(i))) {
        found = @intCast(i);
        if (!last) break;
    };
    return found orelse error.BadFixture;
}

fn deltaLayer(c: *const config.Config) !u32 {
    for (0..c.layers) |i| if (!c.isMla(@intCast(i))) return @intCast(i);
    return error.BadFixture;
}

/// The tag safetensors writes for the dtypes the releases hold.
fn dtypeTag(d: st.DType) ![]const u8 {
    return switch (d) {
        .bf16 => "BF16",
        .f32 => "F32",
        .f8_e4m3 => "F8_E4M3",
        else => error.BadFixture,
    };
}

fn byName(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Inclusive layer spans "0-2,4" of a folded line, each layer's names put with `{E}` over `experts` numbers.
fn expand(arena: std.mem.Allocator, out: *st.Header, pattern: []const u8, layers: []const u8, experts: usize, e: st.Entry) !void {
    var spans = std.mem.tokenizeScalar(u8, layers, ',');
    while (spans.next()) |span| {
        const dash = std.mem.indexOfScalar(u8, span, '-');
        const lo = try std.fmt.parseInt(u32, if (dash) |d| span[0..d] else span, 10);
        const hi = if (dash) |d| try std.fmt.parseInt(u32, span[d + 1 ..], 10) else lo;
        for (lo..hi + 1) |l| for (0..experts) |x| {
            var lb: [12]u8 = undefined;
            var eb: [12]u8 = undefined;
            const by_layer = try std.mem.replaceOwned(u8, arena, pattern, "{L}", try std.fmt.bufPrint(&lb, "{d}", .{l}));
            const full = try std.mem.replaceOwned(u8, arena, by_layer, "{E}", try std.fmt.bufPrint(&eb, "{d}", .{x}));
            const slot = try out.getOrPut(arena, full);
            if (slot.found_existing) return error.BadFixture;
            slot.value_ptr.* = e;
        };
    }
}

/// A folded table back to its header entries; the head line's count and sha256 must match what it unfolds to.
pub fn unfold(arena: std.mem.Allocator, text: []const u8) !st.Header {
    var out: st.Header = .empty;
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var head = std.mem.tokenizeScalar(u8, lines.next() orelse return error.BadFixture, ' ');
    if (!std.mem.startsWith(u8, head.next() orelse "", "gigachat4-")) return error.BadFixture;
    const count = try std.fmt.parseInt(usize, head.next() orelse "", 10);
    const digest = head.next() orelse return error.BadFixture;
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const pattern = f.next().?;
        var e: st.Entry = .{ .dtype = st.DType.parse(f.next() orelse "") orelse return error.BadFixture, .rank = 0, .shape = @splat(1), .begin = 0, .end = 0 };
        var dims = std.mem.tokenizeScalar(u8, f.next() orelse return error.BadFixture, 'x');
        while (dims.next()) |d| : (e.rank += 1) e.shape[e.rank] = try std.fmt.parseInt(usize, d, 10);
        const layers = f.next() orelse {
            try out.put(arena, pattern, e);
            continue;
        };
        const experts = if (f.next()) |x| try std.fmt.parseInt(usize, x, 10) else 1;
        try expand(arena, &out, pattern, layers, experts, e);
    }
    if (out.count() != count) return error.BadFixture;
    const sorted = try arena.dupe([]const u8, out.keys());
    std.mem.sort([]const u8, sorted, {}, byName);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (sorted, 0..) |n, i| {
        const v = out.get(n).?;
        if (i > 0) h.update("\n");
        h.update(n);
        h.update(" ");
        h.update(try dtypeTag(v.dtype));
        h.update(" ");
        for (v.shape[0..v.rank], 0..) |d, k| {
            var b: [24]u8 = undefined;
            if (k > 0) h.update("x");
            h.update(try std.fmt.bufPrint(&b, "{d}", .{d}));
        }
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(d, .lower), digest)) return error.BadFixture;
    return out;
}

pub fn parsed(json: []const u8) !config.Config {
    var p: config.Problem = .{};
    return config.parse(t.allocator, json, &p);
}

test "the map matches each release's tensors by name, dtype and shape" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { []const u8, []const u8, usize }{
        .{ config_test.json_708b, header_708b, 95616 },
    };
    for (cases) |c| {
        const cfg = try parsed(c[0]);
        const r = try names.check(a, &cfg, try unfold(a, c[1]));
        try t.expect(r.clean());
        try t.expectEqual(c[2], r.expected);
    }
}

test "a missing, retyped, reshaped or unknown tensor is reported by name" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parsed(try config_test.json37b(a));
    var h = try unfold(a, try header37b(a, false));
    const first = try attentionLayer(&c, false);
    const last = try attentionLayer(&c, true);
    const plain = try deltaLayer(&c);
    const missing = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.indexer.wk.weight", .{first});
    const expert = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.experts.{d}.down_proj.weight_scale_inv", .{ c.moe.dense_layers + 1, c.moe.experts - 1 });
    const kv = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.kv_a_proj_with_mqa.weight_scale_inv", .{last});
    const gate = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.gate.weight", .{c.moe.dense_layers});
    const unknown = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.indexer.wk.weight", .{plain});
    _ = h.orderedRemove(missing);
    h.getPtr(expert).?.dtype = .bf16;
    h.getPtr(kv).?.shape[0] = 4;
    h.getPtr(gate).?.dtype = .f8_e4m3;
    const original = try unfold(a, try header37b(a, false));
    try h.put(a, unknown, original.get(missing).?);
    const result = try names.check(a, &c, h);
    try t.expectEqual(@as(usize, 1), result.missing.items.len);
    try t.expectEqualStrings(missing, result.missing.items[0]);
    try t.expectEqual(@as(usize, 3), result.wrong.items.len);
    try t.expectEqualStrings(gate, result.wrong.items[0]);
    try t.expectEqualStrings(expert, result.wrong.items[1]);
    try t.expectEqualStrings(kv, result.wrong.items[2]);
    try t.expectEqual(@as(usize, 1), result.unknown.items.len);
    try t.expectEqualStrings(unknown, result.unknown.items[0]);
}

test "a stray scale beside a BF16 weight, or BF16 headers under the FP8 config, are refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bf16 = try parsed(try config_test.json37bBf16(a));
    var h = try unfold(a, try header37b(a, true));
    const layer = try attentionLayer(&bf16, false);
    const norm_name = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.indexer.k_norm.weight", .{layer});
    const scale_name = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.o_proj.weight_scale_inv", .{layer});
    const scale = h.get(norm_name).?;
    try h.put(a, scale_name, scale);
    const r = try names.check(a, &bf16, h);
    try t.expectEqual(@as(usize, 0), r.missing.items.len + r.wrong.items.len);
    try t.expectEqualStrings(scale_name, r.unknown.items[0]);
    const fp8 = try parsed(try config_test.json37b(a));
    const crossed = try names.check(a, &fp8, try unfold(a, try header37b(a, true)));
    try t.expect(!crossed.clean());
    const original = try unfold(a, try header37b(a, false));
    var quantized: usize = 0;
    for (original.values()) |entry| quantized += @intFromBool(entry.dtype == .f8_e4m3);
    try t.expectEqual(quantized, crossed.missing.items.len);
    try t.expectEqual(quantized, crossed.wrong.items.len);
}

test "a config that moves an attention layer is caught by the release's headers" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = try config_test.json37b(a);
    const c = try parsed(raw);
    const from = try attentionLayer(&c, false);
    const to = try deltaLayer(&c);
    var layers: std.ArrayList(u32) = .empty;
    for (0..c.layers) |i| if ((c.isMla(@intCast(i)) and i != from) or i == to) try layers.append(a, @intCast(i));
    const moved = try config_test.edited(a, raw, &.{.{ "full_attention_layers", try std.json.Stringify.valueAlloc(a, layers.items, .{}) }});
    const moved_cfg = try parsed(moved);
    const header = try unfold(a, try header37b(a, false));
    const r = try names.check(a, &moved_cfg, header);
    try t.expect(r.missing.items.len > 0 and r.unknown.items.len > 0);
    const dense = try config_test.edited(a, raw, &.{.{ "dense_attention_layers", try std.json.Stringify.valueAlloc(a, &[_]u32{from}, .{}) }});
    const dense_cfg = try parsed(dense);
    const d = try names.check(a, &dense_cfg, header);
    const prefix = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.indexer.", .{from});
    var index_tensors: usize = 0;
    for (header.keys()) |name| index_tensors += @intFromBool(std.mem.startsWith(u8, name, prefix));
    try t.expectEqual(index_tensors, d.unknown.items.len);
    for (d.unknown.items) |name| try t.expect(std.mem.startsWith(u8, name, prefix));
}

test "a folded table whose count or digest is off is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cut = header_708b[0 .. std.mem.lastIndexOfScalar(u8, header_708b[0 .. header_708b.len - 1], '\n').? + 1];
    try t.expectError(error.BadFixture, unfold(a, cut));
    const retagged = try std.mem.replaceOwned(u8, a, header_708b, "lm_head.weight BF16", "lm_head.weight F32");
    try t.expectError(error.BadFixture, unfold(a, retagged));
}

test "the local 37B headers match their supplied config (TF_GIGACHAT4_HEADERS)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |bf16| {
        const raw = if (bf16) try config_test.json37bBf16(a) else try config_test.json37b(a);
        const c = try parsed(raw);
        const table = try unfold(a, try header37b(a, bf16));
        const result = try names.check(a, &c, table);
        try t.expect(result.clean());
        try t.expectEqual(table.count(), result.expected);
    }
}
