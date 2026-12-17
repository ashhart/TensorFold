const std = @import("std");
const boot = @import("core").boot_progress;
const early = @import("early_health.zig");
const signals = @import("stop_signals.zig");
const t = std.testing;

const Fixture = struct {
    endpoint: [:0]const u8,
    joined: bool = false,
    cancelled: bool = false,

    fn run(f: *Fixture, phase: boot.Phase, sig: std.c.SIG) !u8 {
        var env: std.process.Environ.Map = .init(t.allocator);
        defer env.deinit();
        const e = (try early.begin(t.allocator, t.io, .{ .model = "m", .early_health = true, .unix_socket = f.endpoint }, &env, null)).?;
        defer early.finish(t.allocator, e);
        defer {
            e.join();
            f.joined = e.thread == null;
        }
        _ = e.state.transition(phase);
        _ = std.c.raise(sig);
        std.Io.sleep(t.io, .fromSeconds(2), .awake) catch |err| {
            f.cancelled = err == error.Canceled;
            return err;
        };
        return 19;
    }
};

test "boot progress socket: startup signals join the listener and remove the Unix path before restart" {
    defer signals.reset();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const endpoint = try a.dupeSentinel(u8, try std.fs.path.join(a, &.{ dir, "boot.sock" }), 0);
    for ([_]boot.Phase{ .downloading, .loading_shards }) |phase| {
        for ([_]std.c.SIG{ .TERM, .INT }) |sig| {
            var fixture: Fixture = .{ .endpoint = endpoint };
            _ = try @import("startup_stop.zig").run(t.io, Fixture.run, .{ &fixture, phase, sig });
            try t.expect(fixture.cancelled);
            try t.expect(fixture.joined);
            try t.expect(boot.active.load(.acquire) == null);
            try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "boot.sock", .{}));
            const restarted = try @import("listener.zig").Listener.openUnix(endpoint);
            restarted.close();
        }
    }
}
