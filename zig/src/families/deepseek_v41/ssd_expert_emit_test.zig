//! Gate B host emitter contract tests for DeepSeek-V4.1 opt-in SSD routed-expert residency.
const std = @import("std");
const t = std.testing;
const sys = @import("sys");
const batch = @import("batch.zig");
const block = @import("block.zig");
const block_prefill = @import("block_prefill.zig");
const fwd = @import("forward.zig");
const ssd_cuda = @import("ssd_expert_cuda.zig");
const listing = @import("widths_listing.zig");
const Config = @import("config.zig").Config;

fn loadWidths(a: std.mem.Allocator) !block.Widths {
    var w: block.Widths = .{};
    try listing.parseDense(a, &w, @embedFile("fixtures/dense-k2.txt"));
    try listing.parseExperts(a, &w, @embedFile("fixtures/expert-k2.txt"));
    try w.gm.put(a, 0, .{ 1 << 8, 1 << 8 });
    try w.gm.put(a, 1, .{ 1 << 8, 1 << 8 });
    return w;
}

test "dsv41 ssd emit: default ssd_experts=false emits zero ssd_ensure calls on decode and prefill" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try loadWidths(a);
    const c: Config = .{};
    const layers = [_]u32{ 0, 1 };

    const dec_off = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false }, &layers, 1, 20, false);
    for (dec_off) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure"));
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill"));
    }

    const pf_off = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false }, &layers, 32, 0, false);
    for (pf_off) |call| {
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure"));
        try t.expect(!std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill"));
    }
}

test "dsv41 ssd emit: ssd_experts=true inserts exact per-layer ensure glue before MoE GEMMs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try loadWidths(a);
    const c: Config = .{};
    const layers = [_]u32{ 0, 1 };

    const dec_off = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = false }, &layers, 1, 20, false);
    const dec_on = try block.emit(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = true }, &layers, 1, 20, false);
    try t.expectEqual(dec_off.len + layers.len, dec_on.len);

    var dec_found: usize = 0;
    var off_idx: usize = 0;
    for (dec_on) |call| {
        if (std.mem.eql(u8, call.name, "glue.ssd_ensure")) {
            try t.expect(call.glue);
            try t.expectEqual(@as(i64, @intCast(layers[dec_found])), call.args[0].arg.i);
            dec_found += 1;
            continue;
        }
        try t.expectEqualStrings(dec_off[off_idx].name, call.name);
        off_idx += 1;
    }
    try t.expectEqual(layers.len, dec_found);
    try t.expectEqual(dec_off.len, off_idx);

    const pf_off = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = false }, &layers, 32, 0, false);
    const pf_on = try block_prefill.emitPrefill(a, &c, &w, .{ .world = 2, .rank = 0, .taps = false, .ssd_experts = true }, &layers, 32, 0, false);
    try t.expectEqual(pf_off.len + layers.len, pf_on.len);

    var pf_found: usize = 0;
    var pf_off_idx: usize = 0;
    for (pf_on) |call| {
        if (std.mem.eql(u8, call.name, "glue.ssd_ensure_prefill")) {
            try t.expect(call.glue);
            try t.expectEqual(@as(i64, @intCast(layers[pf_found])), call.args[0].arg.i);
            pf_found += 1;
            continue;
        }
        try t.expectEqualStrings(pf_off[pf_off_idx].name, call.name);
        pf_off_idx += 1;
    }
    try t.expectEqual(layers.len, pf_found);
    try t.expectEqual(pf_off.len, pf_off_idx);
}

test "dsv41 ssd emit: multi-slot batch row graphs stay off under SSD residency even with TF_DSV41_GRAPHS=1" {
    const prev = sys.environment.rawText("TF_DSV41_GRAPHS");
    const saved: ?[:0]u8 = if (prev) |raw| try std.fmt.allocPrintSentinel(t.allocator, "{s}", .{raw}, 0) else null;
    defer {
        if (saved) |raw| {
            _ = sys.env.setenv("TF_DSV41_GRAPHS", raw, 1);
            t.allocator.free(raw);
        } else {
            _ = sys.env.unsetenv("TF_DSV41_GRAPHS");
        }
    }
    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_DSV41_GRAPHS", "1", 1));

    var f: fwd.Forward = undefined;
    f.opts = .{};
    f.graphs_default = true;
    f.layer_hash = null;
    f.ssd_experts = null;

    const resident_s = try batch.resolveGraphSettings(&f);
    try t.expect(resident_s.on);

    var dummy_state: ssd_cuda.State = undefined;
    var state_ptr: ?*ssd_cuda.State = &dummy_state;
    f.opts.pf_tbo = true;
    try t.expectError(error.UnsupportedMode, ssd_cuda.attach(&f, &state_ptr));
    try t.expect(state_ptr != null);

    f.opts.pf_tbo = false;
    try ssd_cuda.attach(&f, &state_ptr);
    try t.expect(state_ptr == null);
    try t.expect(!f.graphs_default);
    try t.expect(f.ssd_experts != null);

    const ssd_s = try batch.resolveGraphSettings(&f);
    try t.expect(!ssd_s.on);
}
