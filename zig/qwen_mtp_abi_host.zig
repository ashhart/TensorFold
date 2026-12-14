//! Qwen MTP norm-rope parameters against each raw contract caller's arguments, and the exact-phase controls, no GPU.
const std = @import("std");
const core = @import("core");
const served = @import("tests/cuda/contract_qwen_served_ref.zig");
const yarn = @import("tests/cuda/contract_qwen_rope_yarn.zig");
const source = @embedFile("kernels/cuda/qwen36_mtp.cu");
const t = std.testing;

/// Byte widths of `symbol`'s parameters, read from its extern "C" __global__ declaration in qwen36_mtp.cu.
fn widths(a: std.mem.Allocator, comptime symbol: []const u8) ![]usize {
    const head = std.mem.indexOf(u8, source, ") " ++ symbol ++ "(") orelse return error.KernelMissing;
    const open = head + symbol.len + 3;
    const close = std.mem.indexOfScalarPos(u8, source, open, ')') orelse return error.KernelMissing;
    var out: std.ArrayList(usize) = .empty;
    var it = std.mem.splitScalar(u8, source[open..close], ',');
    while (it.next()) |raw| {
        const p = std.mem.trim(u8, raw, " \n");
        const w: usize = if (std.mem.indexOfScalar(u8, p, '*') != null or std.mem.startsWith(u8, p, "long long ")) 8 else if (std.mem.startsWith(u8, p, "int ") or std.mem.startsWith(u8, p, "float ")) 4 else return error.UnknownParameter;
        try out.append(a, w);
    }
    return out.toOwnedSlice(a);
}

fn argWidth(arg: served.Arg) usize {
    return switch (arg) {
        .buffer, .long => 8,
        .int, .float => 4,
    };
}

test "Qwen MTP ABI: the served norm and exact-phase fixtures pass every tf_q36m_norm_rope parameter at its width" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want = try widths(a, "tf_q36m_norm_rope");
    try t.expectEqual(@as(usize, 12), want.len);
    for ([_]served.Mode{ .norm, .phase }) |mode| for ([_]bool{ false, true }) |query| {
        const f = try served.make(a, mode, 2, query);
        try t.expectEqual(want.len, f.args.items.len);
        for (f.args.items, want) |arg, w| try t.expectEqual(w, argWidth(arg));
        switch (f.args.items[11]) {
            .long => |v| try t.expect(mode == .norm and v == 0),
            .buffer => |at| {
                try t.expect(mode == .phase);
                const pos0: usize = @intCast(f.args.items[6].long);
                const step: usize = @intCast(f.args.items[7].int);
                try t.expectEqual((pos0 + 2 * step + 1) * 64 * 4, f.buffers.items[at].bytes.len);
            },
            else => return error.PhaseArgument,
        }
    };
}

test "Qwen MTP ABI: the YaRN contract's twelve arguments match tf_q36m_norm_rope and tf_q36m_norm_rope_raw" {
    const fields = @typeInfo(@typeInfo(@TypeOf(yarn.mtpArgs)).@"fn".return_type.?).@"struct".field_types;
    inline for (.{ "tf_q36m_norm_rope", "tf_q36m_norm_rope_raw" }) |symbol| {
        const want = try widths(t.allocator, symbol);
        defer t.allocator.free(want);
        try t.expectEqual(want.len, fields.len);
        inline for (fields, 0..) |field, i| try t.expectEqual(want[i], @sizeOf(field));
    }
    const args = yarn.mtpArgs(1, 2, 3, 16, 8192, 512, 262143, 1, 4, 0);
    try t.expectEqual(@as(u64, 4), args[10]);
    try t.expectEqual(@as(u64, 0), args[11]);
}

fn emulate(a: std.mem.Allocator, f: served.Fixture, words: []const f32) ![]u8 {
    const x = std.mem.bytesAsSlice(u16, f.buffers.items[0].bytes);
    const w = std.mem.bytesAsSlice(u16, f.buffers.items[1].bytes);
    const heads: usize = @intCast(f.args.items[3].int);
    const stride: usize = @intCast(f.args.items[4].int);
    const in_head: usize = @intCast(f.args.items[5].int);
    const pos0: usize = @intCast(f.args.items[6].long);
    const step: usize = @intCast(f.args.items[7].int);
    const rows = f.grid[0] / heads;
    const out = try a.alloc(u16, rows * heads * 256);
    const sp = core.contract.spec;
    for (0..rows) |r| for (0..heads) |h| {
        const row = x[r * stride + h * in_head ..][0..256];
        var acc: f32 = 0;
        for (row) |v| acc = @mulAdd(f32, @floatCast(sp.fromBf16(v)), @floatCast(sp.fromBf16(v)), acc);
        const inv = 1 / @sqrt(acc / 256 + 1e-6);
        var n: [256]f32 = undefined;
        for (&n, row, w) |*v, bits, weight| v.* = @floatCast(sp.fromBf16(sp.toBf16(@as(f32, @floatCast(sp.fromBf16(weight))) * (@as(f32, @floatCast(sp.fromBf16(bits))) * inv))));
        for (n, 0..) |v, d| {
            var value = v;
            if (d < 64) {
                const j = d % 32;
                const at = (pos0 + r * step) * 64 + 2 * j;
                const partner = n[(d + 32) % 64];
                value = if (d < 32) v * words[at] - partner * words[at + 1] else v * words[at] + partner * words[at + 1];
            }
            out[(r * heads + h) * 256 + d] = sp.toBf16(value);
        }
    };
    return std.mem.sliceAsBytes(out);
}

test "Qwen MTP exact phase: kernel reads of the served table meet FP64; a shifted, wide or swapped table is rejected" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |query| {
        const f = try served.make(a, .phase, 3, query);
        const table = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(f.buffers.items[f.args.items[11].buffer].bytes)));
        const result = f.results.items[0];
        try t.expect(result.accepts(try emulate(a, f, table)));
        const positions = table.len / 64;
        const ahead = try core.rope_freq.phase.table(a, positions + 1, 64, 10000000);
        try t.expect(!result.accepts(try emulate(a, f, ahead[64..])));
        const wide = try core.rope_freq.phase.table(a, positions, 128, 10000000);
        try t.expect(!result.accepts(try emulate(a, f, wide)));
        const swapped = try a.dupe(f32, table);
        for (0..swapped.len / 2) |i| std.mem.swap(f32, &swapped[2 * i], &swapped[2 * i + 1]);
        try t.expect(!result.accepts(try emulate(a, f, swapped)));
    }
}

test "Qwen MTP exact phase: the YaRN case's words are the engine's, and its wrong tables move every pair's phase" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const y = core.rope_yarn.yarn(10000000, 4, 262144);
    var tab: [33]f32 = undefined;
    tab[0] = y.scale;
    @memcpy(tab[1..], &y.freq);
    const positions = 262143 + 3 * 1 + 1;
    const exact = try yarn.phaseWords(a, .exact, positions, tab);
    try t.expectEqualSlices(f32, try core.rope_freq.phase.tableFrequencies(a, positions, tab[1..], tab[0]), exact);
    const shifted = try yarn.phaseWords(a, .shifted, positions, tab);
    try t.expectEqual(exact.len, shifted.len);
    try t.expectEqualSlices(f32, exact[64..], shifted[0 .. shifted.len - 64]);
    try t.expectEqual(2 * exact.len, (try yarn.phaseWords(a, .wide, positions, tab)).len);
    try t.expectError(error.NoPhaseWords, yarn.phaseWords(a, .yarn, positions, tab));
    const wide = try yarn.phaseWords(a, .wide, positions, tab);
    const at = 262143 * 64;
    var moved: f64 = 0;
    for (exact[at..][0..64], shifted[at..][0..64], wide[at..][0..64]) |e, s, w| moved = @max(moved, @min(@abs(e - s), @abs(e - w)));
    try t.expect(moved > 0.25);
}
