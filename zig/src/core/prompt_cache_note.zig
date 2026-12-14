//! A test's ear on the prompt cache's log: under test `pc.note` hands each line to this thread's sink, if one is set.
const std = @import("std");

/// The lines a test heard, back to back, each ending in a newline (what passes `bytes` is cut).
pub const Heard = struct {
    bytes: [4096]u8 = undefined,
    len: usize = 0,
    signal: ?*std.atomic.Value(bool) = null,
    signal_text: []const u8 = "",

    pub fn text(h: *const Heard) []const u8 {
        return h.bytes[0..h.len];
    }
};

/// The current thread's sink (null: lines go nowhere, as before).
pub threadlocal var sink: ?*Heard = null;

/// A line on the engine's log; tests stay quiet (the build runner fails a test that writes to stderr), a sink may hear.
pub fn note(comptime fmt: []const u8, args: anytype) void {
    if (@import("builtin").is_test) return hear(fmt, args);
    std.log.warn("prompt cache: " ++ fmt, args);
}

pub fn hear(comptime fmt: []const u8, args: anytype) void {
    const h = sink orelse return;
    var w: std.Io.Writer = .fixed(h.bytes[h.len..]);
    w.print(fmt ++ "\n", args) catch {};
    h.len += w.end;
    if (h.signal) |flag| if (std.mem.indexOf(u8, h.text(), h.signal_text) != null) flag.store(true, .release);
}

pub fn fail(s: anytype, at: u32, err: anyerror) bool {
    defer s.counts.failed += 1;
    note("keeping {d} tokens failed ({s}); a later turn prefills them", .{ at, @errorName(err) });
    return false;
}
