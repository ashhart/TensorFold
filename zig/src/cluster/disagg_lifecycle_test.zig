//! A bound prefill listener shares control membership's lifetime and serves the real pull/commit path.
const std = @import("std");
const auth = @import("sys").rank_auth;
const fabric = @import("fabric");
const frame = @import("tcp_frame.zig");
const link = @import("tcp_link.zig");
const bringup = @import("bringup.zig");
const handover = @import("disagg_handover.zig");
const dw = @import("disagg_wire.zig");
const t = std.testing;
const shape = [_]u64{ 2, 1, 2, 1, 1 };
const dims = [_]fabric.manifest.Dim{ .kv, .head, .block, .token, .head_dim };
const data: [16]u8 = @splat(0x27);
fn fingerprint(_: *anyopaque) dw.Fingerprint {
    return @import("disagg_toy_decode.zig").toyFingerprint(.{ .heads = 1, .layers = 1, .hd = 1, .vocab = 3 });
}

const Producer = struct {
    fn prefill(_: *anyopaque, a: std.mem.Allocator, id: [16]u8, prompt: []const u32, _: ?dw.SamplingSpec, _: bool) anyerror!handover.PrefillOutput {
        const layers = try a.alloc(fabric.manifest.Layer, 1);
        layers[0] = .{ .index = 0, .kind = .attention, .shape = &shape, .dims = &dims, .dtype = .float32, .heads = 1, .total_heads = 1, .head_size = 1 };
        const sources = try a.alloc(fabric.frames.Source, 1);
        sources[0] = .{ .bytes = &data, .shape = &shape, .block_dim = 2, .elem = 4, .rows = &.{ 0, 1 } };
        return .{
            .first_token = null,
            .state_tokens = 2,
            .manifest = .{ .handoff = id, .model = fingerprint(undefined).model_id, .prompt_tokens = 2, .first_token = 0, .token_sha256 = fabric.wire.tokenSha256(prompt), .block_size = 1, .tp_rank = 0, .tp_size = 1, .layers = layers, .frames = 0 },
            .sources = sources,
        };
    }
};

const Destination = struct {
    bytes: usize = 0,
    commits: u32 = 0,
    fn begin(ptr: *anyopaque, _: [16]u8, _: dw.HandoverMeta, _: fabric.manifest.Manifest) anyerror!*anyopaque {
        return ptr;
    }
    fn put(ptr: *anyopaque, _: *anyopaque, _: *const fabric.manifest.Layer, _: u64, _: u64, bytes: []const u8) anyerror!void {
        const d: *Destination = @ptrCast(@alignCast(ptr));
        for (bytes) |byte| if (byte != 0x27) return error.WrongState;
        d.bytes += bytes.len;
    }
    fn commit(ptr: *anyopaque, _: *anyopaque, _: []const u32, _: ?u32) anyerror!void {
        const d: *Destination = @ptrCast(@alignCast(ptr));
        if (d.bytes != 16) return error.TruncatedState;
        d.commits += 1;
    }
    fn abort(_: *anyopaque, _: *anyopaque) void {}
};

test "tcp live revision: bound control lifecycle serves a staged handover and closes its KV listener" {
    const secret = try auth.Secret.fromBytes("tensorfold-lifecycle-fixture-secret-2026");
    var probe = try frame.Listener.open(t.io, "127.0.0.1", 0, &secret);
    const port = probe.port;
    probe.close();
    const Runner = struct {
        secret: *const auth.Secret,
        port: u16,
        err: ?anyerror = null,
        fn run(r: *@This()) void {
            var output: std.Io.Writer.Allocating = .init(std.heap.c_allocator);
            defer output.deinit();
            var diagnostic: bringup.Diag = .{};
            const spec: link.Spec = .{ .names = &.{"prefill"}, .rank = 0, .model_id = "fixture", .role = .prefill, .listen_host = "127.0.0.1", .listen_port = 0, .kv_port = r.port, .peers = &.{} };
            _ = bringup.onHostTcp(std.heap.c_allocator, t.io, spec, r.secret, .{ .name = .of("prefill"), .backend = .cuda }, 17, .{ .hold_ns = 500 * std.time.ns_per_ms, .live = .{ .settle_ns = std.time.ns_per_s, .linger_ns = 1 }, .prefill = .{ .ptr = undefined, .fingerprint_fn = fingerprint, .prefill_fn = Producer.prefill } }, &output.writer, &diagnostic) catch |err| {
                r.err = err;
            };
        }
    };
    var runner: Runner = .{ .secret = &secret, .port = port };
    const thread = try std.Thread.spawn(.{}, Runner.run, .{&runner});
    var joined = false;
    defer if (!joined) thread.join();
    var destination: Destination = .{};
    const sink: handover.DecodeSink = .{ .ptr = &destination, .fingerprint_fn = fingerprint, .begin_fn = Destination.begin, .put_chunk_fn = Destination.put, .commit_fn = Destination.commit, .abort_fn = Destination.abort };
    const until = auth.nowMs() + 2000;
    while (true) {
        _ = handover.pullPrefill(t.allocator, t.io, "127.0.0.1", port, &secret, @splat(5), &.{ 1, 2 }, .{ .connect_timeout_ms = 100, .io_timeout_ms = 1000, .max_chunk_bytes = 8 }, sink) catch |err| {
            if ((err != error.ConnectFailed and err != error.Timeout) or auth.nowMs() >= until) return err;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
            continue;
        };
        break;
    }
    thread.join();
    joined = true;
    if (runner.err) |err| return err;
    try t.expectEqual(@as(u32, 1), destination.commits);
    try t.expectError(error.Timeout, frame.Stream.connect(t.io, "127.0.0.1", port, &secret, .disagg_kv, 1, 2, 100));
}
