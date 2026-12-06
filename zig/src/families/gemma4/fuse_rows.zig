//! Which Gemma 4 Metal forwards take the fused pipelines: one row always, 2 to 16 rows only by explicit opt-in.
const std = @import("std");
const cfg = @import("config.zig");

pub const name = "TF_GEMMA4_FUSE_ROWS";

/// The flag as the model reads it at load: unset, blank and 0 are off, 1 is on, any other text is refused.
pub fn setting(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

/// The fused pipelines need tensor units and every linear at 4 bits in groups of 64.
pub fn available(tensor_units: bool, w: *const cfg.widths.Widths, layers: usize) bool {
    return tensor_units and w.allFast(layers);
}

/// What a loaded model holds; `takes` is the one selection the forward and the verify counter both read.
pub const Choice = struct {
    fuse: bool = true,
    rows: bool = false,

    pub fn takes(c: Choice, rows: usize) bool {
        return cfg.fusedRows(c.fuse, c.rows, rows);
    }
};

const windows = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 32, 512 };

test "Gemma fused rows: unset, blank and 0 keep every window of 2 to 16 rows on the unfused route" {
    const t = std.testing;
    const fast: cfg.widths.Widths = .{};
    for ([_]?[]const u8{ null, "", "0" }) |raw| {
        const c: Choice = .{ .fuse = available(true, &fast, 12), .rows = try setting(raw) };
        try t.expect(c.fuse and !c.rows);
        for (windows) |rows| try t.expectEqual(rows == 1, c.takes(rows));
    }
    const on: Choice = .{ .fuse = available(true, &fast, 12), .rows = try setting("1") };
    for (windows) |rows| try t.expectEqual(rows >= 1 and rows <= 16, on.takes(rows));
    for ([_][]const u8{ "2", "-1", "true", "on", "1x" }) |raw| try t.expectError(error.InvalidEnvironment, setting(raw));
    try t.expectEqual(Choice{ .fuse = true, .rows = false }, Choice{});
}

test "Gemma fused rows: no tensor units, or a linear off 4 bits in groups of 64, fuses no window with the flag on or off" {
    const t = std.testing;
    const fast: cfg.widths.Widths = .{};
    var wide: cfg.widths.Widths = .{};
    wide.embed = .{ .bits = 8, .group = 64 };
    var mixed: cfg.widths.Widths = .{};
    mixed.layers[2][@backingInt(cfg.widths.Module.down)] = .{ .bits = 6, .group = 64 };
    for ([_]bool{ available(false, &fast, 12), available(true, &wide, 12), available(true, &mixed, 12) }) |fuse| {
        try t.expect(!fuse);
        for ([_]?[]const u8{ null, "0", "1" }) |raw| {
            const c: Choice = .{ .fuse = fuse, .rows = try setting(raw) };
            for (windows) |rows| try t.expect(!c.takes(rows));
        }
    }
}
