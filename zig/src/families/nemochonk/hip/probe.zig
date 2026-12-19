//! Decode timing for tests: a HIP event at each named point of a forward, off unless a test sets `on`.
const hip = @import("hip");

pub const Probe = struct { stream: hip.Stream, events: []hip.Event, labels: [][]const u8, n: usize = 0 };

/// The probe the forward records into; null (the default) records nothing.
pub var on: ?*Probe = null;

/// The work queued since the previous point was `label`'s.
pub fn mark(label: []const u8) void {
    const p = on orelse return;
    if (p.n == p.events.len) return;
    p.events[p.n].record(p.stream) catch return;
    p.labels[p.n] = label;
    p.n += 1;
}
