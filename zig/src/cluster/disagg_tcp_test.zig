//! Host tests for authenticated TCP framing, rank-secret auth, tamper refusal, timeouts, and TCP bring-up.
const std = @import("std");
const platform = @import("sys");
const fabric = @import("fabric");
const auth = platform.rank_auth;
const posix = platform.posix;
const tcp_frame = @import("tcp_frame.zig");
const tcp_link = @import("tcp_link.zig");
const dw = @import("disagg_wire.zig");
const handover = @import("disagg_handover.zig");
const bringup = @import("bringup.zig");
const config = @import("config.zig");
const node = @import("node.zig");

const io = std.testing.io;
const test_secret_a = "tensorfold-disagg-tcp-secret-key-alpha-0123456789";
const test_secret_b = "tensorfold-disagg-tcp-secret-key-bravo-9876543210";

fn baseFingerprint() dw.Fingerprint {
    return .{
        .model_id = "toy-moe-v1",
        .revision_sha256 = @splat(0x42),
        .quant_tag = "fp32",
        .backend = .cuda,
        .kv_layout_tag = 0x4d4b_5648_0001,
        .num_layers = 2,
        .num_kv_heads = 8,
        .head_dim = 4,
        .kv_dtype = .float32,
        .recurrent_layers = 0,
        .recurrent_state_bytes = 0,
        .block_size = 1,
        .vocab_size = 97,
    };
}

test "tcp_frame: valid shared secret authenticates, seals, and transfers ordered frames" {
    const a = std.testing.allocator;
    const secret = try auth.Secret.fromBytes(test_secret_a);
    var lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    defer lis.close();

    const ServerCtx = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        err: ?anyerror = null,
        fn run(ctx: *@This()) void {
            var acc = ctx.lis.accept(ctx.secret, &.{.disagg_kv}, 5_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer acc.stream.close();
            if (acc.proven.rank != 1 or acc.proven.world != 2 or acc.proven.purpose != .disagg_kv) {
                ctx.err = error.RankAuthBadClaim;
                return;
            }
            const f1 = acc.stream.recvFrameAlloc(std.heap.c_allocator, 4096, 5_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer std.heap.c_allocator.free(f1.payload);
            acc.stream.sendFrame(f1.kind + 1, f1.payload, 4096, 5_000) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };
    var ctx: ServerCtx = .{ .lis = &lis, .secret = &secret };
    const t = try std.Thread.spawn(.{}, ServerCtx.run, .{&ctx});
    var client = try tcp_frame.Stream.connect(io, "127.0.0.1", lis.port, &secret, .disagg_kv, 1, 2, 5_000);
    defer client.close();
    try client.sendFrame(7, "hello-disaggregated-kv", 4096, 5_000);
    const reply = try client.recvFrameAlloc(a, 4096, 5_000);
    defer a.free(reply.payload);
    t.join();
    if (ctx.err) |e| return e;
    try std.testing.expectEqual(@as(u16, 8), reply.kind);
    try std.testing.expectEqual(@as(u64, 0), reply.seq);
    try std.testing.expectEqualStrings("hello-disaggregated-kv", reply.payload);
}

test "tcp_frame: wrong key, cross-purpose replay, and non-loopback without secret all fail closed" {
    const secret_a = try auth.Secret.fromBytes(test_secret_a);
    const secret_b = try auth.Secret.fromBytes(test_secret_b);

    try std.testing.expect(tcp_frame.isLoopbackHost("127.0.0.1"));
    try std.testing.expect(tcp_frame.isLoopbackHost("localhost"));
    const wildcard: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = @splat(0), .port = 0 } };
    try std.testing.expect(!tcp_frame.isLoopbackAddress(wildcard));
    try std.testing.expect(!tcp_frame.isLoopbackHost("prefill.example"));
    try std.testing.expectError(error.RankAuthKeyRequired, tcp_frame.requireSecretForAddress(wildcard, &auth.Secret.none));
    try std.testing.expectError(error.RankAuthKeyRequired, tcp_frame.Listener.open(io, "prefill.example", 0, &auth.Secret.none));
    try std.testing.expectError(error.RankAuthKeyRequired, tcp_frame.Stream.connect(io, "decode.example", 7495, &auth.Secret.none, .disagg_kv, 1, 2, 500));

    var lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret_a);
    defer lis.close();

    const AcceptOne = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        allowed: []const auth.Purpose,
        got_err: ?anyerror = null,
        fn run(s: *@This()) void {
            var acc = s.lis.accept(s.secret, s.allowed, 5_000) catch |e| {
                s.got_err = e;
                return;
            };
            acc.stream.close();
        }
    };

    var wrong: AcceptOne = .{ .lis = &lis, .secret = &secret_a, .allowed = &.{.disagg_kv} };
    const t1 = try std.Thread.spawn(.{}, AcceptOne.run, .{&wrong});
    const c1 = tcp_frame.Stream.connect(io, "127.0.0.1", lis.port, &secret_b, .disagg_kv, 1, 2, 5_000);
    t1.join();
    try std.testing.expectError(error.RankAuthWrongKey, c1);
    try std.testing.expect(wrong.got_err != null);

    var replay: AcceptOne = .{ .lis = &lis, .secret = &secret_a, .allowed = &.{.disagg_kv} };
    const t2 = try std.Thread.spawn(.{}, AcceptOne.run, .{&replay});
    const c2 = tcp_frame.Stream.connect(io, "127.0.0.1", lis.port, &secret_a, .disagg_control, 1, 2, 5_000);
    t2.join();
    try std.testing.expectError(error.RankAuthClosed, c2);
    try std.testing.expectEqual(@as(?anyerror, error.RankAuthBadClaim), replay.got_err);
}

test "tcp_frame: header magic, version, oversized cap, sequence order, and CRC-32 tampering fail closed" {
    const payload = "kv-page-payload-bytes";
    const hdr_raw = tcp_frame.packHeader(3, 0, payload);
    const hdr = try tcp_frame.unpackHeader(&hdr_raw, 0, 1024);
    try tcp_frame.verifyPayload(&hdr_raw, hdr, payload);

    var bad_magic = hdr_raw;
    bad_magic[0] ^= 0xff;
    try std.testing.expectError(error.BadMagic, tcp_frame.unpackHeader(&bad_magic, 0, 1024));

    var bad_ver = hdr_raw;
    bad_ver[4] ^= 0x01;
    try std.testing.expectError(error.BadVersion, tcp_frame.unpackHeader(&bad_ver, 0, 1024));

    try std.testing.expectError(error.FrameTooLarge, tcp_frame.unpackHeader(&hdr_raw, 0, payload.len - 1));
    try std.testing.expectError(error.SeqMismatch, tcp_frame.unpackHeader(&hdr_raw, 1, 1024));

    var flipped: [payload.len]u8 = payload.*;
    flipped[5] ^= 0x01;
    try std.testing.expectError(error.ChecksumMismatch, tcp_frame.verifyPayload(&hdr_raw, hdr, &flipped));
}

test "tcp_frame: wire-level AEAD ciphertext bit-flip over loopback TCP triggers RankSealBroken" {
    const secret = try auth.Secret.fromBytes(test_secret_a);
    var srv_lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    defer srv_lis.close();
    var proxy_lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &auth.Secret.none);
    defer proxy_lis.close();

    const Proxy = struct {
        listen_fd: posix.socket_t,
        target_port: u16,
        fn run(p: *@This()) void {
            const cfd_rc = posix.system.accept(p.listen_fd, null, null);
            if (posix.errno(cfd_rc) != .SUCCESS) return;
            const cfd: posix.socket_t = @intCast(cfd_rc);
            defer _ = posix.system.close(cfd);

            const addr = std.Io.net.IpAddress.parse("127.0.0.1", p.target_port) catch return;
            var storage: std.Io.Threaded.PosixAddress = undefined;
            const len = std.Io.Threaded.addressToPosix(&addr, &storage);
            const sfd_rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
            if (posix.errno(sfd_rc) != .SUCCESS) return;
            const sfd: posix.socket_t = @intCast(sfd_rc);
            defer _ = posix.system.close(sfd);
            if (posix.errno(posix.system.connect(sfd, &storage.any, len)) != .SUCCESS) return;

            var c_to_s: usize = 0;
            const auth_client_bytes: usize = auth.hello_len + 32;
            var buf: [2048]u8 = undefined;
            var fds = [_]posix.pollfd{
                .{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 },
                .{ .fd = sfd, .events = posix.POLL.IN, .revents = 0 },
            };
            while (true) {
                const n = posix.poll(&fds, 2000) catch return;
                if (n == 0) return;
                if (fds[0].revents & posix.POLL.IN != 0) {
                    const got = posix.system.read(cfd, &buf, buf.len);
                    if (got <= 0) return;
                    const count: usize = @intCast(got);
                    if (c_to_s + count > auth_client_bytes) {
                        const off = if (c_to_s >= auth_client_bytes) 0 else auth_client_bytes - c_to_s;
                        if (off + 4 < count) buf[off + 4] ^= 0x80 else buf[off] ^= 0x80;
                    }
                    c_to_s += count;
                    if (!writeExact(sfd, buf[0..count])) return;
                }
                if (fds[1].revents & posix.POLL.IN != 0) {
                    const got = posix.system.read(sfd, &buf, buf.len);
                    if (got <= 0) return;
                    if (!writeExact(cfd, buf[0..@intCast(got)])) return;
                }
            }
        }
        fn writeExact(fd: posix.socket_t, bytes: []const u8) bool {
            var at: usize = 0;
            while (at < bytes.len) {
                const rc = posix.system.write(fd, bytes[at..].ptr, bytes.len - at);
                if (rc <= 0) return false;
                at += @intCast(rc);
            }
            return true;
        }
    };

    const Srv = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        err: ?anyerror = null,
        fn run(s: *@This()) void {
            var acc = s.lis.accept(s.secret, &.{.disagg_kv}, 5_000) catch |e| {
                s.err = e;
                return;
            };
            defer acc.stream.close();
            const got = acc.stream.recvFrameAlloc(std.heap.c_allocator, 4096, 5_000) catch |e| {
                s.err = e;
                return;
            };
            std.heap.c_allocator.free(got.payload);
        }
    };

    var proxy: Proxy = .{ .listen_fd = proxy_lis.fd, .target_port = srv_lis.port };
    var srv: Srv = .{ .lis = &srv_lis, .secret = &secret };
    const tp = try std.Thread.spawn(.{}, Proxy.run, .{&proxy});
    const ts = try std.Thread.spawn(.{}, Srv.run, .{&srv});

    var client = try tcp_frame.Stream.connect(io, "127.0.0.1", proxy_lis.port, &secret, .disagg_kv, 1, 2, 5_000);
    try client.sendFrame(2, "tampered-over-wire-payload", 4096, 5_000);
    ts.join();
    client.close();
    tp.join();
    try std.testing.expectEqual(@as(?anyerror, error.RankSealBroken), srv.err);
}

test "disagg_wire: StateChunk payload bit-flip fails closed with ChecksumMismatch" {
    const a = std.testing.allocator;
    const id: [16]u8 = @splat(0x5a);
    const data = "verified-kv-chunk-payload-0123456789";
    const chunk: dw.StateChunk = .{
        .handoff_id = id,
        .chunk_index = 0,
        .layer_index = 1,
        .kind = .attention,
        .row_start = 0,
        .rows = 4,
        .payload_sha256 = dw.chunkDigest(id, 0, 1, .attention, 0, 4, data),
        .payload = data,
    };
    const wire = try dw.encodeStateChunk(a, chunk);
    defer a.free(wire);
    const ok = try dw.decodeStateChunk(wire);
    try std.testing.expectEqualStrings(data, ok.payload);

    wire[wire.len - 3] ^= 0x04;
    try std.testing.expectError(error.ChecksumMismatch, dw.decodeStateChunk(wire));
}

test "disagg_handover: mismatched model, revision, quant, backend, KV layout, dims, or dtype refused before prefill" {
    const a = std.testing.allocator;
    const secret = try auth.Secret.fromBytes(test_secret_a);

    const StubExec = struct {
        fp: dw.Fingerprint,
        prefill_calls: std.atomic.Value(u32) = .init(0),
        fn fpFn(ptr: *anyopaque) dw.Fingerprint {
            return @as(*@This(), @ptrCast(@alignCast(ptr))).fp;
        }
        fn prefillFn(ptr: *anyopaque, _: std.mem.Allocator, _: [16]u8, _: []const u32, _: ?dw.SamplingSpec, _: bool) anyerror!handover.PrefillOutput {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            _ = self.prefill_calls.fetchAdd(1, .acq_rel);
            return error.ShouldNotRunPrefill;
        }
    };

    const StubSink = struct {
        fp: dw.Fingerprint,
        begins: u32 = 0,
        aborts: u32 = 0,
        fn fpFn(ptr: *anyopaque) dw.Fingerprint {
            return @as(*@This(), @ptrCast(@alignCast(ptr))).fp;
        }
        fn beginFn(ptr: *anyopaque, _: [16]u8, _: dw.HandoverMeta, _: fabric.manifest.Manifest) anyerror!*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.begins += 1;
            return ptr;
        }
        fn putFn(_: *anyopaque, _: *anyopaque, _: *const fabric.manifest.Layer, _: u64, _: u64, _: []const u8) anyerror!void {}
        fn commitFn(_: *anyopaque, _: *anyopaque, _: []const u32, _: ?u32) anyerror!void {}
        fn abortFn(ptr: *anyopaque, _: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.aborts += 1;
        }
    };

    var exec: StubExec = .{ .fp = baseFingerprint() };
    const srv = try handover.PrefillServer.start(a, io, "127.0.0.1", 0, secret, .{
        .ptr = &exec,
        .fingerprint_fn = StubExec.fpFn,
        .prefill_fn = StubExec.prefillFn,
    }, .{ .io_timeout_ms = 3_000 });
    defer srv.stop();

    const Field = enum { model, rev, quant, backend, layout, layers, heads, head_dim, block, dtype, recurrent, vocab };
    const Case = struct { field: Field, want: anyerror };
    const cases = [_]Case{
        .{ .field = .model, .want = error.ModelMismatch },
        .{ .field = .rev, .want = error.RevisionMismatch },
        .{ .field = .quant, .want = error.QuantMismatch },
        .{ .field = .backend, .want = error.BackendMismatch },
        .{ .field = .layout, .want = error.KvLayoutMismatch },
        .{ .field = .layers, .want = error.GeometryMismatch },
        .{ .field = .heads, .want = error.GeometryMismatch },
        .{ .field = .head_dim, .want = error.GeometryMismatch },
        .{ .field = .block, .want = error.GeometryMismatch },
        .{ .field = .dtype, .want = error.DtypeMismatch },
        .{ .field = .recurrent, .want = error.GeometryMismatch },
        .{ .field = .vocab, .want = error.GeometryMismatch },
    };

    const prompt = [_]u32{ 1, 2, 3, 4 };
    for (cases, 0..) |tc, i| {
        var fp = baseFingerprint();
        switch (tc.field) {
            .model => fp.model_id = "other-model",
            .rev => fp.revision_sha256[0] ^= 1,
            .quant => fp.quant_tag = "q4_0",
            .backend => fp.backend = .metal,
            .layout => fp.kv_layout_tag ^= 1,
            .layers => fp.num_layers = 4,
            .heads => fp.num_kv_heads = 4,
            .head_dim => fp.head_dim = 8,
            .block => fp.block_size = 16,
            .dtype => fp.kv_dtype = .bfloat16,
            .recurrent => fp.recurrent_layers = 2,
            .vocab => fp.vocab_size = 128,
        }
        var sink: StubSink = .{ .fp = fp };
        var id: [16]u8 = @splat(0);
        id[0] = @intCast(i + 1);
        const res = handover.pullPrefill(a, io, "127.0.0.1", srv.port(), &secret, id, &prompt, .{
            .connect_timeout_ms = 2_000,
            .io_timeout_ms = 2_000,
        }, .{
            .ptr = &sink,
            .fingerprint_fn = StubSink.fpFn,
            .begin_fn = StubSink.beginFn,
            .put_chunk_fn = StubSink.putFn,
            .commit_fn = StubSink.commitFn,
            .abort_fn = StubSink.abortFn,
        });
        try std.testing.expectError(tc.want, res);
        try std.testing.expectEqual(@as(u32, 0), sink.begins);
    }
    try std.testing.expectEqual(@as(u32, 0), exec.prefill_calls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), srv.activeSlots());
    try std.testing.expectEqual(@as(u64, cases.len), srv.refusedCount());
}

test "disagg_handover: silent peer timeout and mid-stream disconnect abort cleanly with zero leaked slots" {
    const a = std.testing.allocator;
    const secret = try auth.Secret.fromBytes(test_secret_a);

    var silent_lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    defer silent_lis.close();
    const SilentPeer = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        fn run(p: *@This()) void {
            var acc = p.lis.accept(p.secret, &.{.disagg_kv}, 3_000) catch return;
            defer acc.stream.close();
            const f = acc.stream.recvFrameAlloc(std.heap.c_allocator, 64 << 10, 3_000) catch return;
            std.heap.c_allocator.free(f.payload);
            fabric.words.pause(350 * std.time.ns_per_ms);
        }
    };
    var silent: SilentPeer = .{ .lis = &silent_lis, .secret = &secret };
    const ts = try std.Thread.spawn(.{}, SilentPeer.run, .{&silent});

    const TrackingSink = struct {
        fp: dw.Fingerprint,
        active: u32 = 0,
        commits: u32 = 0,
        aborts: u32 = 0,
        fn fpFn(ptr: *anyopaque) dw.Fingerprint {
            return @as(*@This(), @ptrCast(@alignCast(ptr))).fp;
        }
        fn beginFn(ptr: *anyopaque, _: [16]u8, _: dw.HandoverMeta, _: fabric.manifest.Manifest) anyerror!*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.active += 1;
            return ptr;
        }
        fn putFn(_: *anyopaque, _: *anyopaque, _: *const fabric.manifest.Layer, _: u64, _: u64, _: []const u8) anyerror!void {}
        fn commitFn(ptr: *anyopaque, _: *anyopaque, _: []const u32, _: ?u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.active -= 1;
            self.commits += 1;
        }
        fn abortFn(ptr: *anyopaque, _: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.active -= 1;
            self.aborts += 1;
        }
    };

    const prompt = [_]u32{ 4, 5, 6, 7 };
    var sink_timeout: TrackingSink = .{ .fp = baseFingerprint() };
    const res_timeout = handover.pullPrefill(a, io, "127.0.0.1", silent_lis.port, &secret, @splat(0x11), &prompt, .{
        .connect_timeout_ms = 2_000,
        .io_timeout_ms = 120,
    }, .{
        .ptr = &sink_timeout,
        .fingerprint_fn = TrackingSink.fpFn,
        .begin_fn = TrackingSink.beginFn,
        .put_chunk_fn = TrackingSink.putFn,
        .commit_fn = TrackingSink.commitFn,
        .abort_fn = TrackingSink.abortFn,
    });
    ts.join();
    try std.testing.expectError(error.Timeout, res_timeout);
    try std.testing.expectEqual(@as(u32, 0), sink_timeout.active);

    var drop_lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    defer drop_lis.close();
    const MidDropPeer = struct {
        lis: *const tcp_frame.Listener,
        secret: *const auth.Secret,
        fp: dw.Fingerprint,
        fn run(p: *@This()) void {
            var arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
            defer arena.deinit();
            const al = arena.allocator();
            var acc = p.lis.accept(p.secret, &.{.disagg_kv}, 3_000) catch return;
            defer acc.stream.close();
            const f = acc.stream.recvFrameAlloc(al, 64 << 10, 3_000) catch return;
            const req = dw.decodePrefillRequest(al, f.payload) catch return;
            const shape = [_]u64{ 2, 1, 2, 2, 4 };
            const dims = [_]fabric.manifest.Dim{ .kv, .head, .block, .token, .head_dim };
            const layers = [_]fabric.manifest.Layer{.{ .index = 0, .kind = .attention, .shape = &shape, .dims = &dims, .dtype = .float32, .heads = 1, .total_heads = 1, .head_size = 4 }};
            var mw: std.Io.Writer.Allocating = .init(al);
            fabric.manifest.write(.{
                .handoff = req.handoff_id,
                .model = p.fp.model_id,
                .prompt_tokens = @intCast(req.prompt.len),
                .first_token = 0,
                .token_sha256 = fabric.wire.tokenSha256(req.prompt),
                .block_size = 2,
                .tp_rank = 0,
                .tp_size = 1,
                .layers = &layers,
                .frames = 2,
            }, &mw.writer) catch return;
            const meta = dw.encodeHandoverMeta(al, .{
                .handoff_id = req.handoff_id,
                .fingerprint = p.fp,
                .prompt_len = @intCast(req.prompt.len),
                .prompt_sha256 = req.prompt_sha256,
                .state_tokens = @intCast(req.prompt.len),
                .first_token = 9,
                .total_chunks = 2,
                .total_state_bytes = 128,
                .state_sha256 = @splat(0xaa),
                .manifest_json = mw.written(),
            }) catch return;
            acc.stream.sendFrame(@backingInt(dw.Kind.handover_meta), meta, 64 << 10, 3_000) catch return;
            const chunk0_data: [64]u8 = @splat(0x33);
            const c0 = dw.encodeStateChunk(al, .{
                .handoff_id = req.handoff_id,
                .chunk_index = 0,
                .layer_index = 0,
                .kind = .attention,
                .row_start = 0,
                .rows = 1,
                .payload_sha256 = dw.chunkDigest(req.handoff_id, 0, 0, .attention, 0, 1, &chunk0_data),
                .payload = &chunk0_data,
            }) catch return;
            acc.stream.sendFrame(@backingInt(dw.Kind.state_chunk), c0, 64 << 10, 3_000) catch return;
        }
    };

    var dropper: MidDropPeer = .{ .lis = &drop_lis, .secret = &secret, .fp = baseFingerprint() };
    const td = try std.Thread.spawn(.{}, MidDropPeer.run, .{&dropper});
    var sink_drop: TrackingSink = .{ .fp = baseFingerprint() };
    const res_drop = handover.pullPrefill(a, io, "127.0.0.1", drop_lis.port, &secret, @splat(0x22), &prompt, .{
        .connect_timeout_ms = 2_000,
        .io_timeout_ms = 2_000,
    }, .{
        .ptr = &sink_drop,
        .fingerprint_fn = TrackingSink.fpFn,
        .begin_fn = TrackingSink.beginFn,
        .put_chunk_fn = TrackingSink.putFn,
        .commit_fn = TrackingSink.commitFn,
        .abort_fn = TrackingSink.abortFn,
    });
    td.join();
    try std.testing.expectError(error.Closed, res_drop);
    try std.testing.expectEqual(@as(u32, 0), sink_drop.active);
    try std.testing.expectEqual(@as(u32, 0), sink_drop.commits);
    try std.testing.expectEqual(@as(u32, 1), sink_drop.aborts);
}

test "bringup.onHostTcp: two real loopback nodes agree on plan and view digest, and reject mismatched plans" {
    const a = std.testing.allocator;
    const secret = try auth.Secret.fromBytes(test_secret_a);

    var probe_lis = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    const p0_data = probe_lis.port;
    probe_lis.close();
    var probe_lis2 = try tcp_frame.Listener.open(io, "127.0.0.1", 0, &secret);
    const p1_data = probe_lis2.port;
    probe_lis2.close();

    const p0_kv: u16 = if (p0_data == 65535) 65534 else p0_data + 1;
    const p1_kv: u16 = if (p1_data == 65535) 65534 else p1_data + 1;
    const json = try std.fmt.allocPrint(a,
        \\{{ "schema": "tensorfold-cluster/1", "cluster": "tcp-pair", "transport": "tcp",
        \\  "nodes": [
        \\    {{ "name": "prefill0", "address": "127.0.0.1", "backend": "cuda", "data_port": {d}, "kv_port": {d} }},
        \\    {{ "name": "decode0", "address": "127.0.0.1", "backend": "metal", "data_port": {d}, "kv_port": {d} }}
        \\  ],
        \\  "models": {{ "m": {{ "path": "/models/m", "mode": "disaggregated", "prefill": ["prefill0"], "decode": ["decode0"] }} }} }}
    , .{ p0_data, p0_kv, p1_data, p1_kv });
    defer a.free(json);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var probs: config.Problems = .{ .a = arena.allocator() };
    const cfg = try config.parse(arena.allocator(), json, &probs);
    const model = cfg.model("m").?;
    var why: []const u8 = "";
    const s0 = try tcp_link.spec(arena.allocator(), cfg, model, "prefill0", .{ .connect_timeout_ms = 5_000, .io_timeout_ms = 2_000 }, &why);
    const s1 = try tcp_link.spec(arena.allocator(), cfg, model, "decode0", .{ .connect_timeout_ms = 5_000, .io_timeout_ms = 2_000 }, &why);
    const plan = tcp_link.planDigest(cfg, model, s0.names);

    const Runner = struct {
        spec: tcp_link.Spec,
        secret: *const auth.Secret,
        plan: u64,
        hold_ns: ?u64,
        outcome: ?bringup.Outcome = null,
        err: ?anyerror = null,
        fn run(r: *@This()) void {
            var out: std.Io.Writer.Allocating = .init(std.heap.c_allocator);
            defer out.deinit();
            var diag: bringup.Diag = .{};
            const inv: node.Inventory = .{ .name = .of(r.spec.names[r.spec.rank]), .backend = if (r.spec.rank == 0) .cuda else .metal };
            r.outcome = bringup.onHostTcp(std.heap.c_allocator, io, r.spec, r.secret, inv, r.plan, .{
                .hold_ns = r.hold_ns,
                .live = .{ .settle_ns = 8 * std.time.ns_per_s, .linger_ns = 120 * std.time.ns_per_ms },
            }, &out.writer, &diag) catch |e| {
                r.err = e;
                return;
            };
        }
    };

    var r0: Runner = .{ .spec = s0, .secret = &secret, .plan = plan, .hold_ns = 80 * std.time.ns_per_ms };
    var r1: Runner = .{ .spec = s1, .secret = &secret, .plan = plan, .hold_ns = null };
    const t0 = try std.Thread.spawn(.{}, Runner.run, .{&r0});
    const t1 = try std.Thread.spawn(.{}, Runner.run, .{&r1});
    t0.join();
    t1.join();
    if (r0.err) |e| return e;
    if (r1.err) |e| return e;
    try std.testing.expectEqual(@as(u32, 2), r0.outcome.?.report.nodes);
    try std.testing.expectEqual(r0.outcome.?.report.view, r1.outcome.?.report.view);
    try std.testing.expectEqual(plan, r1.outcome.?.report.plan);
    try std.testing.expect(r1.outcome.?.ended_by != null);

    var m0: Runner = .{ .spec = s0, .secret = &secret, .plan = plan, .hold_ns = 80 * std.time.ns_per_ms };
    var m1: Runner = .{ .spec = s1, .secret = &secret, .plan = plan ^ 1, .hold_ns = null };
    const tm0 = try std.Thread.spawn(.{}, Runner.run, .{&m0});
    const tm1 = try std.Thread.spawn(.{}, Runner.run, .{&m1});
    tm0.join();
    tm1.join();
    const mismatched = (m0.err != null and m0.err.? == error.PlanMismatch) or (m1.err != null and m1.err.? == error.PlanMismatch);
    try std.testing.expect(mismatched);
}

test {
    _ = @import("disagg_roundtrip_test.zig");
    _ = @import("disagg_revision_test.zig");
    _ = @import("disagg_capacity_test.zig");
    _ = @import("disagg_lifecycle_test.zig");
}
