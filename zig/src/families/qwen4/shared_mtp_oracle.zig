//! Independent serial-versus-packed head byte oracle: exact canonical digests, no tolerance; qualification only.
const std = @import("std");
const m = @import("shared_mtp_owned.zig");
const s = @import("shared_mtp_segments.zig");
/// Main's longest prompt pass (mtp_drafter.zig `prompt_rows`); the reference keeps that chunking.
pub const prompt_rows = 128;
pub const Checkpoint = struct { lane: usize, pos: u64, digest: [32]u8 };
/// A head instance's canonical bytes for lane i (state rows, position, last row, finish), hashed by the caller.
pub const Probe = struct { ptr: *anyopaque, digest: *const fn (ptr: *anyopaque, lane: usize) [32]u8 };
pub const Serial = struct {
    ptr: *anyopaque,
    pass: *const fn (ptr: *anyopaque, lane: usize, head_at: u64, features: []const u16, follow: []const u32, finish: bool) anyerror!void,
    probe: Probe,
};
/// Main's order: lane by lane, contiguous ring rows in passes of at most 128, a checkpoint after each pass.
pub fn reference(a: std.mem.Allocator, serial: Serial, inputs: []const m.Input, width: usize, out: []Checkpoint) ![]Checkpoint {
    if (width == 0) return error.Features;
    const buf = try a.alloc(u16, prompt_rows * width);
    defer a.free(buf);
    var n: usize = 0;
    for (inputs, 0..) |src, lane| {
        const ring = src.features.len / width;
        if (src.follow.len > ring or src.shift > src.at) return error.Features;
        const first = src.at - src.shift;
        var at: usize = 0;
        while (at < src.follow.len) {
            const take = @min(prompt_rows, src.follow.len - at);
            for (0..take) |j| {
                const row = (src.ring_start + at + j) % ring;
                @memcpy(buf[j * width ..][0..width], src.features[row * width ..][0..width]);
            }
            const end = at + take == src.follow.len;
            try serial.pass(serial.ptr, lane, first + at, buf[0 .. take * width], src.follow[at..][0..take], end);
            at += take;
            if (n == out.len) return error.Overflow;
            out[n] = .{ .lane = lane, .pos = first + at, .digest = serial.probe.digest(serial.probe.ptr, lane) };
            n += 1;
        }
    }
    return out[0..n];
}
/// Drain packed waves; every serial checkpoint must be met in order with equal bytes, and none skipped.
pub fn drain(run: *s.Run, exec: s.Exec, probe: Probe, expected: []const Checkpoint) !void {
    var met: [128]usize = @splat(0);
    if (run.heads.len > met.len) return error.Overflow;
    try cover(run, expected);
    while (try run.step(exec)) {
        for (run.heads, 0..) |h, lane| {
            const c = nth(expected, lane, met[lane]) orelse continue;
            if (h.pos > c.pos) return error.MissedCheckpoint;
            if (h.pos < c.pos) continue;
            if (!std.mem.eql(u8, &probe.digest(probe.ptr, lane), &c.digest)) return error.ByteMismatch;
            met[lane] += 1;
        }
    }
    for (run.heads, 0..) |_, lane| if (nth(expected, lane, met[lane]) != null) return error.MissedCheckpoint;
}
/// Before any pass: known lanes only, and each lane's checkpoints are exactly main's remaining serial pass ends.
pub fn cover(run: *const s.Run, expected: []const Checkpoint) !void {
    for (expected) |c| if (c.lane >= run.heads.len) return error.Coverage;
    for (run.owner.spans, 0..) |v, lane| {
        const first = v.at - v.shift;
        var done = v.done;
        for (expected) |c| if (c.lane == lane) {
            if (done == v.rows or c.pos != first + @min(v.rows, (done / prompt_rows + 1) * prompt_rows)) return error.Coverage;
            done = @intCast(c.pos - first);
        };
        if (done != v.rows) return error.Coverage; // pending rows need a checkpoint at the span's last row
    }
}
fn nth(cs: []const Checkpoint, lane: usize, k: usize) ?Checkpoint {
    var left = k;
    for (cs) |c| if (c.lane == lane) {
        if (left == 0) return c;
        left -= 1;
    };
    return null;
}
