//! Ctrl-C, SIGTERM and SIGHUP during a benchmark: one flag the waits read; a second Ctrl-C exits at once.
const std = @import("std");
const platform = @import("sys");
const builtin = @import("builtin");
const posix = platform.posix;
pub const Sig = posix.SIG;

var stored: std.atomic.Value(u32) = .init(0);
var saved: [3]posix.Sigaction = undefined;
var installed = false;
const watched = [3]posix.SIG{ .INT, .TERM, .HUP };

const no_child: posix.pid_t = if (builtin.os.tag == .windows) null else 0;
var child: std.atomic.Value(posix.pid_t) = .init(no_child);
var tty_fd: std.atomic.Value(posix.fd_t) = .init(-1);
var tty_saved: if (builtin.os.tag == .windows) void else posix.termios = undefined;

fn onSignal(sig: posix.SIG) callconv(.c) void {
    const n: u32 = @intCast(@backingInt(sig));
    if (stored.cmpxchgStrong(0, n, .acq_rel, .acquire)) |_| if (sig == .INT) {
        abandon();
        const default: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.DFL }, .mask = posix.sigemptyset(), .flags = 0 };
        posix.sigaction(.INT, &default, null);
        // Only this callback returns to the OS default; POSIX re-raises into the installed default.
        if (comptime builtin.os.tag == .windows) posix.returnIntToDefault() else posix.raise(.INT) catch {};
    };
}

/// Routes INT, TERM and HUP to the flag; the old actions come back with ``restore``.
pub fn install() void {
    const act: posix.Sigaction = .{ .handler = .{ .handler = onSignal }, .mask = posix.sigemptyset(), .flags = 0 };
    for (watched, &saved) |sig, *old| posix.sigaction(sig, &act, old);
    installed = true;
}

pub fn restore() void {
    if (!installed) return;
    for (watched, &saved) |sig, *old| posix.sigaction(sig, old, null);
    installed = false;
}

/// The first stop signal received, or null.
pub fn requested() ?Sig {
    const n = stored.load(.acquire);
    return if (n == 0) null else @fromBackingInt(@intCast(n));
}

/// Records ``sig`` as if it arrived, for tests.
pub fn request(sig: posix.SIG) void {
    _ = stored.cmpxchgStrong(0, @intCast(@backingInt(sig)), .acq_rel, .acquire);
}

pub fn reset() void {
    stored.store(0, .release);
}

/// The shell's code for a run ended by ``sig``: 130 for Ctrl-C, 143 for SIGTERM, 129 for SIGHUP.
pub fn exitCode(sig: posix.SIG) u8 {
    return 128 + @as(u8, @intCast(@backingInt(sig)));
}

/// The serve child a second Ctrl-C must kill; ``releaseChild`` once it is reaped.
pub fn guardChild(pid: posix.pid_t) void {
    child.store(pid, .release);
}

pub fn releaseChild(pid: posix.pid_t) void {
    _ = child.cmpxchgStrong(pid, no_child, .acq_rel, .acquire);
}

/// The guarded serve child, or 0.
pub fn guardedChild() posix.pid_t {
    return child.load(.acquire);
}

/// The terminal settings a second Ctrl-C must put back; they are whole before the release store publishes ``fd``.
pub fn guardTerminal(fd: posix.fd_t, settings: if (builtin.os.tag == .windows) void else posix.termios) void {
    tty_fd.store(-1, .release);
    tty_saved = settings;
    tty_fd.store(fd, .release);
}

pub fn releaseTerminal() void {
    tty_fd.store(-1, .release);
}

/// The guarded terminal, or -1.
pub fn guardedTerminal() posix.fd_t {
    return tty_fd.load(.acquire);
}

pub fn abandon() void {
    const pid = child.swap(no_child, .acq_rel);
    if (pid != no_child) posix.kill(pid, if (builtin.os.tag == .windows) .TERM else .KILL) catch {};
    if (comptime builtin.os.tag != .windows) {
        const fd = tty_fd.swap(-1, .acq_rel);
        if (fd >= 0) _ = platform.c.tcsetattr(fd, .NOW, &tty_saved);
    }
}

test "a second benchmark Ctrl-C returns to the Windows default console handler" {
    if (comptime builtin.os.tag != .windows) return error.SkipZigTest;
    reset();
    install();
    defer {
        restore();
        reset();
    }
    try std.testing.expectEqual(@as(c_int, 1), posix.consoleEvent(0));
    try std.testing.expect(requested() == .INT);
    try std.testing.expectEqual(@as(c_int, 0), posix.consoleEvent(0));
}
