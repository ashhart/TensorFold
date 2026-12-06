//! Why a save found no room under --learn-gib: the sums weighed, and what the sweep of other identities could not do.
const std = @import("std");

pub const Over = struct {
    others: u64 = 0,
    held: u64 = 0,
    bytes: u64 = 0,
    cap: u64 = 0,
    bad: ?u64 = null, // the other identity being sized when sizing failed (null: the root could not be listed)
    unsized: ?Refused = null, // the other identities could not be listed or sized, so none was swept
    refused: ?Refused = null, // the first other identity the sweep could not size or remove
    empty: bool = false, // past the sweep, this identity had no state of its own left to evict

    pub const Refused = struct { id: ?u64, err: anyerror };

    /// The sums room() weighs; what the sweep meets is added as it goes.
    pub fn weigh(others: u64, held: u64, bytes: u64, cap: u64) Over {
        return .{ .others = others, .held = held, .bytes = bytes, .cap = cap };
    }

    /// The other identities' bytes, or null with the failure (and the identity in `bad` it names) kept.
    pub fn total(o: *Over, sized: anyerror!u64) ?u64 {
        return sized catch |err| {
            o.* = .{ .unsized = .{ .id = o.bad, .err = err } };
            return null;
        };
    }

    /// A step of the sweep on identity `id`: its value, or null with the first failure kept.
    pub fn step(o: *Over, comptime T: type, result: anyerror!T, id: u64) ?T {
        return result catch |err| {
            if (o.refused == null) o.refused = .{ .id = id, .err = err };
            return null;
        };
    }

    /// No state of this identity's own was left to evict: no room.
    pub fn none(o: *Over) bool {
        o.empty = true;
        return false;
    }

    /// A skipped save's cause for the log: the error's name, and for OverCap this record.
    pub fn why(o: *const Over, err: anyerror) Why {
        return .{ .over = o, .err = err };
    }

    pub fn format(o: Over, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (o.unsized) |u| {
            try w.writeAll("the other identities under the root could not be sized");
            if (u.id) |id| try w.print(": {x:0>16}", .{id});
            return w.print(" ({s})", .{@errorName(u.err)});
        }
        try w.print("{d} MiB in other identities, {d} MiB of this one's and {d} MiB new are over the {d} MiB cap", .{ o.others >> 20, o.held >> 20, o.bytes >> 20, o.cap >> 20 });
        if (o.refused) |r| try w.print("; other identity {x:0>16} was not removed ({s})", .{ r.id.?, @errorName(r.err) });
        if (o.empty) try w.writeAll("; this identity has no state of its own left to evict");
    }
};

pub const Why = struct {
    over: *const Over,
    err: anyerror,

    pub fn format(y: Why, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(@errorName(y.err));
        if (y.err == error.OverCap) try w.print(": {f}", .{y.over.*});
    }
};
