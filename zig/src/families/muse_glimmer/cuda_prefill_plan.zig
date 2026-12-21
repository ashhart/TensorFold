//! Host-only decisions for exact prefill work elimination; no device storage or arithmetic changes.
const std = @import("std");

pub const ForwardOptions = struct {
    write_taps: bool = true,
    kv_only_final_layer: bool = false,
};

pub fn shouldSkipFinalLayerPostKv(
    done: bool,
    emit_count: usize,
    single_slot: bool,
    layer_count: usize,
    write_taps: bool,
    tap_layers: []const u32,
    final_output_needed: bool,
) bool {
    if (done or emit_count != 0 or !single_slot or layer_count == 0 or final_output_needed) return false;
    if (write_taps) for (tap_layers) |layer| {
        if (layer == layer_count - 1) return false;
    };
    return true;
}

pub const TapWindow = struct {
    write_taps: bool,
    row_off: u32,
    tail_rows: u32,
};

pub fn dflash2PrefillTapWindow(total_len: ?u64, at: u64, rows: u32, ring_size: u32, snapshots: bool) TapWindow {
    const full: TapWindow = .{ .write_taps = rows != 0, .row_off = 0, .tail_rows = rows };
    const total = total_len orelse return full;
    if (snapshots or ring_size == 0) return full;
    const end = std.math.add(u64, at, rows) catch return full;
    if (end > total) return full;
    const tail_floor = total -| ring_size;
    if (end <= tail_floor) return .{ .write_taps = false, .row_off = 0, .tail_rows = 0 };
    const row_off: u32 = @intCast(@min(rows, tail_floor -| at));
    return .{ .write_taps = rows != 0, .row_off = row_off, .tail_rows = rows - row_off };
}

const t = std.testing;

test "prefill skip: only a non-final single slot with no final output consumer" {
    try t.expect(shouldSkipFinalLayerPostKv(false, 0, true, 52, false, &.{}, false));
    try t.expect(!shouldSkipFinalLayerPostKv(true, 0, true, 52, false, &.{}, false));
    try t.expect(!shouldSkipFinalLayerPostKv(false, 1, true, 52, false, &.{}, false));
    try t.expect(!shouldSkipFinalLayerPostKv(false, 0, false, 52, false, &.{}, false));
    try t.expect(!shouldSkipFinalLayerPostKv(false, 0, true, 0, false, &.{}, false));
    try t.expect(!shouldSkipFinalLayerPostKv(false, 0, true, 52, false, &.{}, true));
}

test "prefill skip: last tap uses actual layer count and only live tap writes block it" {
    for ([_]usize{ 1, 4, 52 }) |layers| {
        const last: u32 = @intCast(layers - 1);
        try t.expect(!shouldSkipFinalLayerPostKv(false, 0, true, layers, true, &.{ 0, last }, false));
        try t.expect(shouldSkipFinalLayerPostKv(false, 0, true, layers, false, &.{ 0, last }, false));
    }
    try t.expect(shouldSkipFinalLayerPostKv(false, 0, true, 52, true, &.{ 0, 25, 50 }, false));
}

fn expectWindow(expected: TapWindow, total: ?u64, at: u64, rows: u32, ring: u32, snapshots: bool) !void {
    try t.expectEqualDeep(expected, dflash2PrefillTapWindow(total, at, rows, ring, snapshots));
}

test "prefill taps: short prompts and exactly one ring retain every row" {
    for ([_]u64{ 1, 2048, 4095, 4096 }) |total| {
        try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = @intCast(total) }, total, 0, @intCast(total), 4096, false);
    }
}

test "prefill taps: exact floor boundaries and straddling chunk" {
    try expectWindow(.{ .write_taps = false, .row_off = 0, .tail_rows = 0 }, 10000, 0, 4096, 4096, false);
    try expectWindow(.{ .write_taps = false, .row_off = 0, .tail_rows = 0 }, 10000, 4096, 1808, 4096, false);
    try expectWindow(.{ .write_taps = true, .row_off = 1808, .tail_rows = 2288 }, 10000, 4096, 4096, 4096, false);
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 2048 }, 10000, 5904, 2048, 4096, false);
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 1808 }, 10000, 8192, 1808, 4096, false);
}

test "prefill taps: 16k and 128k prompts with 2048 and 4096 row chunks" {
    for ([_]u64{ 16384, 131072 }) |total| {
        for ([_]u32{ 2048, 4096 }) |chunk| {
            var at: u64 = 0;
            var kept: u64 = 0;
            var skipped: u64 = 0;
            while (at < total) : (at += chunk) {
                const w = dflash2PrefillTapWindow(total, at, chunk, 4096, false);
                if (at < total - 4096) {
                    try t.expect(!w.write_taps);
                    skipped += chunk;
                } else {
                    try t.expect(w.write_taps);
                    try t.expectEqual(@as(u32, 0), w.row_off);
                    try t.expectEqual(chunk, w.tail_rows);
                }
                kept += w.tail_rows;
            }
            try t.expectEqual(@as(u64, 4096), kept);
            try t.expectEqual(total - 4096, skipped);
        }
    }
}

test "prefill taps: snapshots protect early and boundary chunks" {
    for ([_]u64{ 0, 4096, 8192 }) |at| {
        try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 4096 }, 12288, at, 4096, 4096, true);
    }
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 4096 }, 10000, 4096, 4096, 4096, true);
}

test "prefill taps: unknown incremental length and zero ring fail closed" {
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 2048 }, null, 0, 2048, 4096, false);
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 2048 }, 131072, 0, 2048, 0, false);
}

test "prefill taps: empty and invalid ranges never underflow or overflow" {
    try expectWindow(.{ .write_taps = false, .row_off = 0, .tail_rows = 0 }, 0, 0, 0, 4096, false);
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 16 }, 8, 0, 16, 4, false);
    try expectWindow(.{ .write_taps = true, .row_off = 0, .tail_rows = 16 }, std.math.maxInt(u64), std.math.maxInt(u64) - 7, 16, 4, false);
}

test "prefill taps: resumed prefixes retain exactly the same final ring slots" {
    for (1..10) |ring| for (1..50) |total| for (1..18) |chunk| {
        for (0..total) |start| {
            var baseline: [9]u64 = @splat(999);
            var candidate = baseline;
            for (0..start) |pos| {
                baseline[pos % ring] = pos;
                candidate[pos % ring] = pos;
            }
            var at = start;
            while (at < total) {
                const rows: u32 = @intCast(@min(chunk, total - at));
                const w = dflash2PrefillTapWindow(total, at, rows, @intCast(ring), false);
                for (at..at + rows) |pos| baseline[pos % ring] = pos;
                if (w.write_taps) for (at + w.row_off..at + w.row_off + w.tail_rows) |pos| {
                    candidate[pos % ring] = pos;
                };
                at += rows;
            }
            try t.expectEqualSlices(u64, baseline[0..ring], candidate[0..ring]);
        }
    };
}
