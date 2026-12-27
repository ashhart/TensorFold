//! MTP draft host widths at both Flash Next shapes: real host paths on the recording device, and a stale-width guard.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const batch_draft = @import("batch_draft.zig");
const shape = @import("flashnext_memory").shape;

const Case = struct { s: shape.Shape, wide: usize };
const cases = [_]Case{ .{ .s = shape.flashnext_125b, .wide = 10240 }, .{ .s = shape.qwen4_35b, .wide = 8192 } };

test "Flash Next MTP widths: a draft slot's broadcast-add count is its rows times the shape's stream row" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    mtl.allocator = arena.allocator();
    const device: mtl.Device = .{};
    for (cases) |c| {
        var r: fz.Run = undefined;
        r.shape = c.s;
        var m: fz.Model = undefined;
        m.r = &r;
        m.cap = 8192;
        m.horizon = null;
        m.mtp.pos = 5;
        var sl: fz.Slot = undefined;
        inline for (comptime std.meta.fieldNames(fz.Slot)) |name| {
            @field(sl, name) = .{ .b = try device.buffer(fz.MAXR * 4, fz.opts) };
        }
        for (1..fz.MAXR + 1) |rows| {
            try m.mtpMeta(&sl, rows);
            try std.testing.expectEqual(@as(u32, @intCast(rows * c.wide)), sl.n_add.b.slice(u32, 1)[0]);
            try std.testing.expectEqual(@as(u32, @intCast(rows)), sl.kvmeta.b.slice(u32, 3)[2]);
        }
    }
}

test "Flash Next MTP widths: packed drafts' chain holds MAXR stream rows at the shape's width" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    mtl.allocator = arena.allocator();
    for (cases) |c| {
        var r: fz.Run = undefined;
        r.shape = c.s;
        r.arena = arena.allocator();
        r.device = .{};
        r.load_limit = 0;
        r.held = .empty;
        r.follow = null;
        var st: batch_draft.State = .{};
        const x = try batch_draft.scratch(&st, &r, 64);
        try std.testing.expectEqual(fz.MAXR * c.wide * 2, x.chain.b.length());
        try std.testing.expectEqual(fz.MAXR * 64 * 2, x.logits.b.length());
    }
}

/// Identifier and number tokens the MTP draft host code may no longer spell: the 125B widths, strides and counts.
const stale = [_][]const u8{ "D", "WIDE", "CS_ROW", "SO_ROW", "2560", "6144", "10240", "13952", "24" };

/// The first code line of `text` (strings and line comments skipped) that names a stale 125B width, if any.
fn staleLine(text: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var i: usize = 0;
        while (i < line.len) {
            const c = line[i];
            if (c == '"' or c == '\'') {
                i += 1;
                while (i < line.len and line[i] != c) : (i += 1) {
                    if (line[i] == '\\') i += 1;
                }
                i += 1;
            } else if (c == '/' and i + 1 < line.len and line[i + 1] == '/') {
                break;
            } else if (std.ascii.isAlphanumeric(c) or c == '_') {
                const start = i;
                while (i < line.len and (std.ascii.isAlphanumeric(line[i]) or line[i] == '_')) i += 1;
                for (stale) |word| if (std.mem.eql(u8, line[start..i], word)) return line;
            } else i += 1;
        }
    }
    return null;
}

test "Flash Next MTP widths: the draft host code reads every width from Run.shape, none from the 125B constants" {
    const files = [_]struct { name: []const u8, text: []const u8 }{
        .{ .name = "replay_mtp.zig", .text = @embedFile("replay_mtp.zig") },
        .{ .name = "batch_draft.zig", .text = @embedFile("batch_draft.zig") },
        .{ .name = "replay_prompt_chunks.zig", .text = @embedFile("replay_prompt_chunks.zig") },
    };
    var found: usize = 0;
    for (files) |f| if (staleLine(f.text)) |line| {
        std.debug.print("{s}: stale 125B width: {s}\n", .{ f.name, std.mem.trim(u8, line, " ") });
        found += 1;
    };
    try std.testing.expectEqual(@as(usize, 0), found);
}

test "Flash Next MTP widths: the guard sees code tokens and skips strings and comments" {
    try std.testing.expect(staleLine("    const n = rows * WIDE;") != null);
    try std.testing.expect(staleLine("    try m.mtpLane(l, \"x\", x, md, 1, 6144, y);") != null);
    try std.testing.expect(staleLine("    const q = t.q.at(row * 24 * 256 * 2);") != null);
    try std.testing.expect(staleLine("    try r.call(\"mtp:q4_hc_norm_none#[10240]\", &.{x}, &.{y}); // 2560 wide") == null);
    try std.testing.expect(staleLine("    const d = s.hidden; // D") == null);
}

test "Flash Next MTP widths: the paired prompt's state rows from the shape equal the 125B constants" {
    try std.testing.expectEqual(fz.CS_ROW, shape.flashnext_125b.csRowBytes());
    try std.testing.expectEqual(fz.SO_ROW, shape.flashnext_125b.soRowBytes());
    try std.testing.expectEqual(fz.WIDE, shape.flashnext_125b.wide());
    try std.testing.expectEqual(fz.D, shape.flashnext_125b.hidden);
}
