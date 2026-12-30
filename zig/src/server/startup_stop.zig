//! Startup I/O is cancellable; stop handlers and their pending signal survive until the normal drain.
const std = @import("std");
const posix = @import("sys").posix;
const signals = @import("stop_signals.zig");

pub var serving: std.atomic.Value(bool) = .init(false);

pub fn check() error{Canceled}!void {
    if (signals.stopping()) return error.Canceled;
}

pub fn run(io: std.Io, function: anytype, args: std.meta.ArgsTuple(@TypeOf(function))) !u8 {
    var old: [3]posix.Sigaction = undefined;
    const kinds = [_]posix.SIG{ .TERM, .INT, .PIPE };
    for (kinds, &old) |kind, *action| posix.sigaction(kind, null, action);
    defer for (kinds, &old) |kind, *action| posix.sigaction(kind, action, null);
    signals.reset();
    signals.installSignals(false);
    serving.store(false, .release);
    var done: std.atomic.Value(bool) = .init(false);
    const Task = struct {
        fn call(done_flag: *std.atomic.Value(bool), values: @TypeOf(args)) anyerror!u8 {
            defer done_flag.store(true, .release);
            try check();
            return @call(.auto, function, values);
        }
    };
    var future = try io.concurrent(Task.call, .{ &done, args });
    while (!done.load(.acquire) and !signals.stopping()) {
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {
            _ = future.cancel(io) catch {};
            return error.Canceled;
        };
    }
    const result = if (signals.stopping() and !serving.load(.acquire)) future.cancel(io) else future.await(io);
    if (signals.stopping()) {
        _ = result catch |err| if (err != error.Canceled) return err;
        return 0;
    }
    return result;
}
