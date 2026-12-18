//! TF_INK2_PREFILL_1024 readiness on Inkling 2 Mini Metal: cut plans, launch-shape classes, bounds and auto-selection.
const std = @import("std");
const rows_ = @import("prefill_rows.zig");
const st = @import("state.zig");

/// No device run yet shows 1024-row cuts keep every token, so an unset flag keeps main's 256 rows on every Mac.
pub const device_verified = false;

/// The narrowest cut past every row-count switch of a prompt forward: the 32-row batch scratch and fused projections.
pub const shape_floor: u32 = st.batch_rows + 1;

/// What auto-promotion reads from the GPU: an Apple Silicon (unified-memory) device and its recommended working set.
pub const Device = struct { apple_silicon: bool, working_set: u64 };

/// The prompt scratch Metal.init allocates whatever the width: a 1024-row chunk needs no byte more.
pub fn promptScratchBytes() !u64 {
    return st.scratchBytesChecked(st.prompt_rows);
}

pub fn promotable(d: Device) bool {
    const need = promptScratchBytes() catch return false;
    return d.apple_silicon and d.working_set >= need;
}

/// Rows a chunk: the flag as read wins (null: unset); unset promotes only on a promotable Mac in a verified build.
pub fn select(flag: ?bool, d: Device) u32 {
    if (flag) |wide| return rows_.step(wide);
    return rows_.step(device_verified and promotable(d));
}

/// Each cut's end over a `len`-token prompt as prefill.step takes it: `width` rows, the caller's cap and the stops.
pub fn ends(gpa: std.mem.Allocator, len: usize, width: u32, max_rows: u32, streams: usize, stops: []const []const u32) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(gpa);
    const cap = rows_.stepCap(max_rows, streams);
    var at: usize = 0;
    while (at < len) {
        const end = rows_.cut(at, len - at, width, cap, stops);
        if (end == 0) return error.EmptyCut;
        at += end;
        try out.append(gpa, at);
    }
    return out.toOwnedSlice(gpa);
}

/// Every wide end is a narrow end: a wide cut is consecutive narrow cuts, so every row keeps its position and keys.
pub fn nested(wide: []const usize, narrow: []const usize) bool {
    var j: usize = 0;
    for (wide) |end| {
        while (j < narrow.len and narrow[j] < end) j += 1;
        if (j == narrow.len or narrow[j] != end) return false;
    }
    return wide.len == 0 or wide[wide.len - 1] == narrow[narrow.len - 1];
}

/// Same cuts need no device claim; wide-only moves need row-independent wide launches; small moves cross a switch.
pub const Class = enum { identical, wide_only, small_moved };

pub const Shapes = struct { moved_rows: usize = 0, small_rows: usize = 0, class: Class = .identical };

/// Rows whose narrow cut is not a wide cut too, and of those the rows a narrow cut under `shape_floor` carries.
pub fn compare(wide: []const usize, narrow: []const usize) Shapes {
    var out: Shapes = .{};
    var start: usize = 0;
    var w: usize = 0;
    var w_start: usize = 0;
    for (narrow) |end| {
        while (w < wide.len and wide[w] < end) : (w += 1) w_start = wide[w];
        const same = w < wide.len and wide[w] == end and w_start == start;
        if (!same) {
            out.moved_rows += end - start;
            if (end - start < shape_floor) out.small_rows += end - start;
        }
        start = end;
    }
    out.class = if (out.moved_rows == 0) .identical else if (out.small_rows == 0) .wide_only else .small_moved;
    return out;
}

/// A sliding visit's ring keeps every key a chunk's rows still read while the chunk writes its own rows.
pub fn ringHolds(rows: u32) bool {
    return rows > 0 and st.sliding_window + rows - 1 <= st.sliding_ring;
}

test {
    _ = @import("prefill_ready_test.zig");
}
