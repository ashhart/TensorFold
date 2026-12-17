//! Shared stop state, installed before an opt-in startup listener and retained through serving.
const std = @import("std");
const posix = @import("sys").posix;
const auth = @import("auth.zig");

pub var requested: std.atomic.Value(bool) = .init(false);
/// The signal that asked for the stop (0: none yet), for the shutdown line
pub var signal: std.atomic.Value(i32) = .init(0);
/// Stop signals so far: a second one cuts the drain short
pub var count: std.atomic.Value(u32) = .init(0);
fn onStop(sig: posix.SIG) callconv(.c) void {
    signal.store(@intCast(@backingInt(sig)), .release);
    _ = count.fetchAdd(1, .acq_rel);
    requested.store(true, .release);
}
pub fn name(sig: i32) []const u8 {
    if (sig == @backingInt(posix.SIG.TERM)) return "SIGTERM";
    if (sig == @backingInt(posix.SIG.INT)) return "SIGINT";
    return "a stop signal";
}
/// SIGTERM and SIGINT stop cleanly; SIGHUP rereads the key file; ignore SIGPIPE, as Python does.
pub fn installSignals(keys: bool) void {
    const stop: posix.Sigaction = .{ .handler = .{ .handler = onStop }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.TERM, &stop, null);
    posix.sigaction(.INT, &stop, null);
    const ignore: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.IGN }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.PIPE, &ignore, null);
    if (keys) auth.installHangup();
}

/// SIGHUP stops the process as SIGTERM does: a router without keys, whose children must not outlive its terminal.
pub fn stopOnHangup() void {
    const stop: posix.Sigaction = .{ .handler = .{ .handler = onStop }, .mask = posix.sigemptyset(), .flags = 0 };
    posix.sigaction(.HUP, &stop, null);
}

pub fn stopping() bool {
    return requested.load(.acquire);
}

/// The signal that asked for the stop, by name, for a shutdown line.
pub fn stopName() []const u8 {
    return name(signal.load(.acquire));
}

pub fn reset() void {
    requested.store(false, .release);
    count.store(0, .release);
    signal.store(0, .release);
}

pub fn prepare(preserve: bool) void {
    if (!preserve) reset();
}
