//! Authenticated idle connections are bounded before request allocation and cancelled during shutdown.
const std = @import("std");
const auth = @import("sys").rank_auth;
const dw = @import("disagg_wire.zig");
const handover = @import("disagg_handover.zig");
const tcp_frame = @import("tcp_frame.zig");
const io = std.testing.io;
const test_secret_a = "tensorfold-disagg-tcp-capacity-fixture-0123456789";

test "tcp live revision: authenticated idle clients cannot exceed the worker cap and stop cancels their reads" {
    const Exec = struct {
        fn fingerprint(_: *anyopaque) dw.Fingerprint {
            return @import("disagg_toy_decode.zig").toyFingerprint(.{});
        }
        fn prefill(_: *anyopaque, _: std.mem.Allocator, _: [16]u8, _: []const u32, _: ?dw.SamplingSpec, _: bool) anyerror!handover.PrefillOutput {
            return error.UnexpectedPrefill;
        }
    };
    const secret = try auth.Secret.fromBytes(test_secret_a);
    const server = try handover.PrefillServer.start(std.testing.allocator, io, "127.0.0.1", 0, secret, .{ .ptr = undefined, .fingerprint_fn = Exec.fingerprint, .prefill_fn = Exec.prefill }, .{ .max_concurrent = 2, .io_timeout_ms = 10000 });
    var stopped = false;
    defer if (!stopped) server.stop();
    var clients: [6]tcp_frame.Stream = undefined;
    var connected: usize = 0;
    defer for (clients[0..connected]) |*client| client.close();
    for (&clients) |*client| {
        client.* = try tcp_frame.Stream.connect(io, "127.0.0.1", server.port(), &secret, .disagg_kv, 1, 2, 2000);
        connected += 1;
        if (connected == 1) {
            const header = tcp_frame.packHeader(@backingInt(dw.Kind.prefill_req), 0, "unfinished request");
            var wire: [auth.seal.max_record]u8 = undefined;
            const len = client.seal.seal(header[0..7], &wire);
            var at: usize = 0;
            while (at < len) {
                const sent = std.c.send(client.fd, wire[at..len].ptr, len - at, 0);
                if (sent <= 0) return error.Closed;
                at += @intCast(sent);
            }
        }
    }
    const until = auth.nowMs() + 2000;
    while (server.refusedCount() < 4 and auth.nowMs() < until) try std.Io.sleep(io, .fromMilliseconds(1), .awake);
    try std.testing.expect(server.workers.active.load(.acquire) <= 2);
    try std.testing.expect(server.refusedCount() >= 4);
    const before = auth.nowMs();
    server.stop();
    stopped = true;
    try std.testing.expect(auth.nowMs() - before < 1500);
}
