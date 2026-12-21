//! Capability-negotiated ack-free pipelined TCP mode and 1..4 parallel multi-wire KV striping.
const std = @import("std");
const platform = @import("sys");
const fabric = @import("fabric");
const dw = @import("disagg_wire.zig");
const tcp_frame = @import("tcp_frame.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const wire_magic = "TFPW";
pub const wire_version: u16 = 1;
pub const offer_bytes: usize = 18;
pub const ack_bytes: usize = 8;
/// Exact fixed header bytes of `disagg_wire.encodeStateChunk` before payload bytes.
pub const state_chunk_header_bytes: usize = 2 + 16 + 4 + 4 + 1 + 8 + 8 + 32 + 4;
pub const min_wires: u8 = 1;
pub const max_wires: u8 = 4;
pub const default_in_flight: u16 = 16;
pub const max_in_flight_limit: u16 = 256;

pub const Error = error{
    BadMagic,
    BadVersion,
    MalformedOffer,
    InvalidWireCount,
    InvalidWindow,
    WindowExceeded,
    ChunkTooLarge,
    AckMismatch,
    HandoffMismatch,
    ChunkOutOfRange,
    DuplicateChunk,
    MissingChunks,
    ChecksumMismatch,
    OutOfMemory,
};

/// Feature flags advertised during capability handshake before KV or activation transfer.
pub const CapabilityBits = packed struct(u32) {
    pipelined_ack_free: bool = true,
    multi_wire_kv: bool = true,
    sha256_commit: bool = true,
    _reserved: u29 = 0,
};

pub const Offer = struct {
    version: u16 = wire_version,
    caps: CapabilityBits = .{},
    max_wires: u8 = max_wires,
    max_in_flight: u16 = default_in_flight,
    max_chunk_bytes: u32 = 2 << 20,

    pub fn validate(o: Offer) Error!void {
        if (o.version != wire_version) return error.BadVersion;
        if (o.max_wires < min_wires or o.max_wires > max_wires) return error.InvalidWireCount;
        if (o.max_in_flight == 0 or o.max_in_flight > max_in_flight_limit) return error.InvalidWindow;
        if (o.max_chunk_bytes == 0 or o.max_chunk_bytes > dw.max_chunk_payload_bytes) return error.MalformedOffer;
    }
};

pub const Negotiated = struct {
    ack_free_pipelined: bool,
    wires: u8,
    max_in_flight: u16,
    max_chunk_bytes: u32,
    sha256_commit: bool,

    /// Number of per-frame 8-byte application ACK round trips eliminated over `chunks` frames.
    pub fn ackRoundTripsSaved(n: Negotiated, chunks: u32) u32 {
        return if (n.ack_free_pipelined) chunks else 0;
    }
};

/// Intersect two peer capability offers; falls back to lockstep single-wire mode if either side lacks support.
pub fn negotiate(local: Offer, remote: Offer) Error!Negotiated {
    try local.validate();
    try remote.validate();
    const ack_free = local.caps.pipelined_ack_free and remote.caps.pipelined_ack_free;
    const multi = local.caps.multi_wire_kv and remote.caps.multi_wire_kv;
    const wires: u8 = if (multi) @min(local.max_wires, remote.max_wires) else min_wires;
    const window: u16 = if (ack_free) @min(local.max_in_flight, remote.max_in_flight) else 1;
    return .{
        .ack_free_pipelined = ack_free,
        .wires = wires,
        .max_in_flight = window,
        .max_chunk_bytes = @min(local.max_chunk_bytes, remote.max_chunk_bytes),
        .sha256_commit = local.caps.sha256_commit and remote.caps.sha256_commit,
    };
}

/// Encode a fixed 18-byte capability offer carrying exact byte-level `max_chunk_bytes`.
pub fn encodeOffer(o: Offer) Error![offer_bytes]u8 {
    try o.validate();
    var out: [offer_bytes]u8 = undefined;
    @memcpy(out[0..4], wire_magic);
    std.mem.writeInt(u16, out[4..6], o.version, .little);
    std.mem.writeInt(u32, out[6..10], @bitCast(o.caps), .little);
    out[10] = o.max_wires;
    out[11] = 0;
    std.mem.writeInt(u16, out[12..14], o.max_in_flight, .little);
    std.mem.writeInt(u32, out[14..18], o.max_chunk_bytes, .little);
    return out;
}

/// Decode and validate a fixed 18-byte capability offer.
pub fn decodeOffer(raw: []const u8) Error!Offer {
    if (raw.len != offer_bytes) return error.MalformedOffer;
    if (!std.mem.eql(u8, raw[0..4], wire_magic)) return error.BadMagic;
    const version = std.mem.readInt(u16, raw[4..6], .little);
    if (version != wire_version) return error.BadVersion;
    if (raw[11] != 0) return error.MalformedOffer;
    const cap_bits = std.mem.readInt(u32, raw[6..10], .little);
    const o: Offer = .{
        .version = version,
        .caps = @bitCast(cap_bits),
        .max_wires = raw[10],
        .max_in_flight = std.mem.readInt(u16, raw[12..14], .little),
        .max_chunk_bytes = std.mem.readInt(u32, raw[14..18], .little),
    };
    try o.validate();
    return o;
}

/// Bounded encoded frame ceiling for a negotiated `max_chunk_bytes` plus `StateChunk` header overhead.
pub fn maxEncodedChunkBytes(mode: Negotiated) Error!usize {
    if (mode.max_chunk_bytes == 0 or mode.max_chunk_bytes > dw.max_chunk_payload_bytes) {
        return error.MalformedOffer;
    }
    const ceiling = std.math.add(usize, mode.max_chunk_bytes, state_chunk_header_bytes) catch {
        return error.MalformedOffer;
    };
    return @min(tcp_frame.default_max_frame_bytes, ceiling);
}

pub fn encodeAck(seq: u64) [ack_bytes]u8 {
    var out: [ack_bytes]u8 = undefined;
    std.mem.writeInt(u64, &out, seq, .little);
    return out;
}

pub fn decodeAck(raw: []const u8) Error!u64 {
    if (raw.len != ack_bytes) return error.AckMismatch;
    return std.mem.readInt(u64, raw[0..ack_bytes], .little);
}

/// Tracks frame windowing: skips per-frame 8-byte ACKs in pipelined mode and enforces lockstep otherwise.
pub const PipelineWindow = struct {
    mode: Negotiated,
    sent: u64 = 0,
    acked: u64 = 0,
    acks_exchanged: u64 = 0,

    pub fn init(mode: Negotiated) PipelineWindow {
        return .{ .mode = mode };
    }

    pub fn inFlight(w: *const PipelineWindow) u64 {
        return w.sent - w.acked;
    }

    /// Record one frame posted; fails with `WindowExceeded` when lockstep or pipelined window is full.
    pub fn onSend(w: *PipelineWindow) Error!u64 {
        if (!w.mode.ack_free_pipelined and w.inFlight() >= 1) return error.WindowExceeded;
        if (w.inFlight() >= w.mode.max_in_flight) return error.WindowExceeded;
        const seq = w.sent;
        w.sent += 1;
        return seq;
    }

    /// Apply one per-frame ACK word in lockstep mode, or advance window on batch/commit completion.
    pub fn onAck(w: *PipelineWindow, seq: u64) Error!void {
        if (seq >= w.sent or seq < w.acked) return error.AckMismatch;
        w.acked = seq + 1;
        w.acks_exchanged += 1;
    }

    /// Retire all pipelined frames upon verified end-of-handover commit without per-frame ACKs.
    pub fn onCommit(w: *PipelineWindow) void {
        w.acked = w.sent;
    }
};

/// Deterministic chunk-to-wire stripe assignment over `1..4` parallel wires.
pub fn wireForChunk(chunk_index: u32, wire_count: u8) Error!u8 {
    if (wire_count < min_wires or wire_count > max_wires) return error.InvalidWireCount;
    return @intCast(chunk_index % wire_count);
}

/// Number of chunks assigned to wire `wire_idx` out of `total_chunks` across `wire_count` wires.
pub fn chunksOnWire(total_chunks: u32, wire_count: u8, wire_idx: u8) Error!u32 {
    if (wire_count < min_wires or wire_count > max_wires or wire_idx >= wire_count) {
        return error.InvalidWireCount;
    }
    const base = total_chunks / wire_count;
    const rem = total_chunks % wire_count;
    return base + @intFromBool(wire_idx < rem);
}

/// Canonical order-independent reassembler for multi-wire striped KV chunks; yields bit-exact SHA-256.
pub const Reassembler = struct {
    gpa: Allocator,
    handoff_id: [16]u8,
    total_chunks: u32,
    slots: []?[]u8,
    received: u32 = 0,
    total_bytes: u64 = 0,

    pub fn init(gpa: Allocator, handoff_id: [16]u8, total_chunks: u32) Error!Reassembler {
        const slots = try gpa.alloc(?[]u8, total_chunks);
        @memset(slots, null);
        return .{ .gpa = gpa, .handoff_id = handoff_id, .total_chunks = total_chunks, .slots = slots };
    }

    pub fn deinit(r: *Reassembler) void {
        for (r.slots) |maybe| if (maybe) |buf| r.gpa.free(buf);
        r.gpa.free(r.slots);
    }

    /// Insert one decoded state chunk from any wire; rejects duplicates, foreign handoffs, and OOB indices.
    pub fn put(r: *Reassembler, chunk: dw.StateChunk) Error!void {
        if (!std.mem.eql(u8, &chunk.handoff_id, &r.handoff_id)) return error.HandoffMismatch;
        if (chunk.chunk_index >= r.total_chunks) return error.ChunkOutOfRange;
        if (r.slots[chunk.chunk_index] != null) return error.DuplicateChunk;
        const copy = try r.gpa.dupe(u8, chunk.payload);
        r.slots[chunk.chunk_index] = copy;
        r.received += 1;
        r.total_bytes += copy.len;
    }

    /// Verify all chunks arrived and compute canonical SHA-256 strictly in chunk index order 0..N-1.
    pub fn finalize(r: *const Reassembler, expected_sha256: [32]u8) Error![32]u8 {
        if (r.received != r.total_chunks) return error.MissingChunks;
        var h = Sha256.init(.{});
        for (r.slots) |maybe| {
            const buf = maybe orelse return error.MissingChunks;
            h.update(buf);
        }
        const got = h.finalResult();
        if (!std.crypto.timing_safe.eql([32]u8, got, expected_sha256)) return error.ChecksumMismatch;
        return got;
    }

    /// Concatenate all chunks in canonical 0..N-1 order for caller inspection or sink ingestion.
    pub fn concatAlloc(r: *const Reassembler, a: Allocator) Error![]u8 {
        if (r.received != r.total_chunks) return error.MissingChunks;
        const out = try a.alloc(u8, @intCast(r.total_bytes));
        var at: usize = 0;
        for (r.slots) |maybe| {
            const buf = maybe orelse return error.MissingChunks;
            @memcpy(out[at..][0..buf.len], buf);
            at += buf.len;
        }
        return out;
    }
};

/// Send `chunks` striped across `streams[0..mode.wires]` using negotiated ack-free or lockstep framing.
pub fn sendStripedOverTcp(
    a: Allocator,
    streams: []tcp_frame.Stream,
    mode: Negotiated,
    chunks: []const dw.StateChunk,
    timeout_ms: u64,
) !u64 {
    if (streams.len < mode.wires or mode.wires < min_wires or mode.wires > max_wires) {
        return error.InvalidWireCount;
    }
    const max_frame = try maxEncodedChunkBytes(mode);
    var win = PipelineWindow.init(mode);
    for (chunks) |chunk| {
        if (chunk.payload.len > mode.max_chunk_bytes) return error.ChunkTooLarge;
        const wire = try wireForChunk(chunk.chunk_index, mode.wires);
        const seq = try win.onSend();
        const encoded = try dw.encodeStateChunk(a, chunk);
        defer a.free(encoded);
        if (encoded.len > max_frame) return error.ChunkTooLarge;
        try streams[wire].sendFrame(@backingInt(dw.Kind.state_chunk), encoded, max_frame, timeout_ms);
        if (!mode.ack_free_pipelined) {
            var ack_buf: [ack_bytes]u8 = undefined;
            const ack_frame = try streams[wire].recvFrameInto(&ack_buf, timeout_ms);
            const ack_seq = try decodeAck(ack_frame.payload);
            if (ack_seq != seq) return error.AckMismatch;
            try win.onAck(ack_seq);
        } else if (win.inFlight() >= mode.max_in_flight) {
            win.onCommit();
        }
    }
    win.onCommit();
    return win.acks_exchanged;
}

/// Receive `total_chunks` striped across `streams[0..mode.wires]` into a canonical `Reassembler`.
pub fn recvStripedOverTcp(
    a: Allocator,
    streams: []tcp_frame.Stream,
    mode: Negotiated,
    handoff_id: [16]u8,
    total_chunks: u32,
    timeout_ms: u64,
) !Reassembler {
    if (streams.len < mode.wires or mode.wires < min_wires or mode.wires > max_wires) {
        return error.InvalidWireCount;
    }
    const max_frame = try maxEncodedChunkBytes(mode);
    var reasm = try Reassembler.init(a, handoff_id, total_chunks);
    errdefer reasm.deinit();
    var remaining: [max_wires]u32 = @splat(0);
    for (0..mode.wires) |w| remaining[w] = try chunksOnWire(total_chunks, mode.wires, @intCast(w));
    var recv_seq: u64 = 0;
    var left = total_chunks;
    while (left > 0) {
        for (0..mode.wires) |w| {
            if (remaining[w] == 0) continue;
            const frame = try streams[w].recvFrameAlloc(a, max_frame, timeout_ms);
            defer a.free(frame.payload);
            const chunk = try dw.decodeStateChunk(frame.payload);
            if (chunk.payload.len > mode.max_chunk_bytes) return error.ChunkTooLarge;
            try reasm.put(chunk);
            if (!mode.ack_free_pipelined) {
                const ack = encodeAck(recv_seq);
                try streams[w].sendFrame(@backingInt(dw.Kind.handover_commit), &ack, ack_bytes, timeout_ms);
            }
            recv_seq += 1;
            remaining[w] -= 1;
            left -= 1;
        }
    }
    return reasm;
}

test "capability handshake negotiates ack-free pipelined TCP and falls back cleanly to lockstep" {
    const fast: Offer = .{
        .caps = .{ .pipelined_ack_free = true, .multi_wire_kv = true },
        .max_wires = 4,
        .max_in_flight = 32,
    };
    const legacy: Offer = .{
        .caps = .{ .pipelined_ack_free = false, .multi_wire_kv = false },
        .max_wires = 1,
        .max_in_flight = 1,
    };

    const raw = try encodeOffer(fast);
    const decoded = try decodeOffer(&raw);
    try std.testing.expectEqual(fast.max_wires, decoded.max_wires);
    try std.testing.expectEqual(fast.max_in_flight, decoded.max_in_flight);
    try std.testing.expect(decoded.caps.pipelined_ack_free);

    const both_fast = try negotiate(fast, .{ .max_wires = 3, .max_in_flight = 16 });
    try std.testing.expect(both_fast.ack_free_pipelined);
    try std.testing.expectEqual(@as(u8, 3), both_fast.wires);
    try std.testing.expectEqual(@as(u16, 16), both_fast.max_in_flight);
    try std.testing.expectEqual(@as(u32, 64), both_fast.ackRoundTripsSaved(64));

    const mixed = try negotiate(fast, legacy);
    try std.testing.expect(!mixed.ack_free_pipelined);
    try std.testing.expectEqual(@as(u8, 1), mixed.wires);
    try std.testing.expectEqual(@as(u16, 1), mixed.max_in_flight);
    try std.testing.expectEqual(@as(u32, 0), mixed.ackRoundTripsSaved(64));

    var lockstep = PipelineWindow.init(mixed);
    _ = try lockstep.onSend();
    try std.testing.expectError(error.WindowExceeded, lockstep.onSend());
    try lockstep.onAck(0);
    _ = try lockstep.onSend();

    var invalid = fast;
    invalid.max_wires = 5;
    try std.testing.expectError(error.InvalidWireCount, encodeOffer(invalid));
}

test "1..4 wire KV striping reassembles bit-identically over loopback TCP in ack-free and lockstep modes" {
    const a = std.testing.allocator;
    const auth = platform.rank_auth;
    const secret = try auth.Secret.fromBytes("tensorfold-multi-wire-stripe-fixture-key-2026");
    const handoff_id = [_]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 1, 2, 3, 4, 5, 6, 7, 8 };

    var payloads: [8][64]u8 = undefined;
    var chunks: [8]dw.StateChunk = undefined;
    var whole = Sha256.init(.{});
    for (&payloads, &chunks, 0..) |*p, *c, i| {
        for (p, 0..) |*b, j| b.* = @truncate(i * 31 + j * 7 + 3);
        whole.update(p);
        const idx: u32 = @intCast(i);
        c.* = .{
            .handoff_id = handoff_id,
            .chunk_index = idx,
            .layer_index = idx / 2,
            .kind = .attention,
            .row_start = idx * 4,
            .rows = 4,
            .payload_sha256 = dw.chunkDigest(handoff_id, idx, idx / 2, .attention, idx * 4, 4, p),
            .payload = p,
        };
    }
    const expected_sha = whole.finalResult();

    for ([_]Negotiated{
        .{
            .ack_free_pipelined = false,
            .wires = 1,
            .max_in_flight = 1,
            .max_chunk_bytes = 4096,
            .sha256_commit = true,
        },
        .{
            .ack_free_pipelined = true,
            .wires = 4,
            .max_in_flight = 16,
            .max_chunk_bytes = 4096,
            .sha256_commit = true,
        },
    }) |mode| {
        var listener = try tcp_frame.Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
        defer listener.close();
        const Ctx = struct {
            listener: *tcp_frame.Listener,
            secret: *const auth.Secret,
            mode: Negotiated,
            chunks: []const dw.StateChunk,
            acks: u64 = 0,
            err: ?anyerror = null,

            fn run(ctx: *@This()) void {
                var srv_streams: [max_wires]tcp_frame.Stream = undefined;
                var opened: usize = 0;
                defer for (srv_streams[0..opened]) |*s| s.close();
                for (0..ctx.mode.wires) |w| {
                    const acc = ctx.listener.accept(ctx.secret, &.{.disagg_kv}, 3000) catch |e| {
                        ctx.err = e;
                        return;
                    };
                    srv_streams[w] = acc.stream;
                    opened += 1;
                }
                ctx.acks = sendStripedOverTcp(
                    std.testing.allocator,
                    srv_streams[0..ctx.mode.wires],
                    ctx.mode,
                    ctx.chunks,
                    3000,
                ) catch |e| {
                    ctx.err = e;
                    return;
                };
            }
        };
        var ctx: Ctx = .{ .listener = &listener, .secret = &secret, .mode = mode, .chunks = &chunks };
        const th = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        var cli_streams: [max_wires]tcp_frame.Stream = undefined;
        var cli_opened: usize = 0;
        defer for (cli_streams[0..cli_opened]) |*s| s.close();
        for (0..mode.wires) |w| {
            cli_streams[w] = try tcp_frame.Stream.connect(
                std.testing.io,
                "127.0.0.1",
                listener.port,
                &secret,
                .disagg_kv,
                1,
                2,
                3000,
            );
            cli_opened += 1;
        }
        var reasm = try recvStripedOverTcp(
            a,
            cli_streams[0..mode.wires],
            mode,
            handoff_id,
            @intCast(chunks.len),
            3000,
        );
        defer reasm.deinit();
        th.join();
        if (ctx.err) |e| return e;
        const got_sha = try reasm.finalize(expected_sha);
        try std.testing.expectEqualSlices(u8, &expected_sha, &got_sha);
        try std.testing.expectEqual(if (mode.ack_free_pipelined) @as(u64, 0) else @as(u64, 8), ctx.acks);
    }
}

test "offer codec round-trips small and non-page-aligned max_chunk_bytes exactly" {
    for ([_]u32{ 1024, 1500, 4096, 4097, dw.max_chunk_payload_bytes }) |limit| {
        const offer: Offer = .{ .max_wires = 2, .max_in_flight = 8, .max_chunk_bytes = limit };
        const raw = try encodeOffer(offer);
        const decoded = try decodeOffer(&raw);
        try std.testing.expectEqual(limit, decoded.max_chunk_bytes);
        try std.testing.expectEqual(offer.max_wires, decoded.max_wires);
        try std.testing.expectEqual(offer.max_in_flight, decoded.max_in_flight);
    }
}

test "pipelined wire rejects oversized send before alloc/IO and bounds incoming recv allocation" {
    const a = std.testing.allocator;
    const auth = platform.rank_auth;
    const secret = try auth.Secret.fromBytes("tensorfold-oversized-wire-fixture-key-2026");
    const handoff_id = [_]u8{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 5, 6, 7, 8 };

    var oversized_buf: [128]u8 = @splat(0x5A);
    const big_chunk: dw.StateChunk = .{
        .handoff_id = handoff_id,
        .chunk_index = 0,
        .layer_index = 0,
        .kind = .attention,
        .row_start = 0,
        .rows = 1,
        .payload_sha256 = dw.chunkDigest(handoff_id, 0, 0, .attention, 0, 1, &oversized_buf),
        .payload = &oversized_buf,
    };
    const tight: Negotiated = .{
        .ack_free_pipelined = true,
        .wires = 1,
        .max_in_flight = 4,
        .max_chunk_bytes = 64,
        .sha256_commit = true,
    };

    // Outgoing send fails before any allocation or socket I/O when payload exceeds max_chunk_bytes.
    var no_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var dummy_streams: [1]tcp_frame.Stream = undefined;
    try std.testing.expectError(
        error.ChunkTooLarge,
        sendStripedOverTcp(no_alloc.allocator(), &dummy_streams, tight, &.{big_chunk}, 1000),
    );
    try std.testing.expectEqual(@as(usize, 0), no_alloc.alloc_index);

    // Incoming recv rejects rogue oversized frames at header validation before payload allocation.
    var listener = try tcp_frame.Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
    defer listener.close();
    const Rogue = struct {
        listener: *tcp_frame.Listener,
        secret: *const auth.Secret,
        chunk: dw.StateChunk,
        fn run(ctx: *@This()) void {
            var acc = ctx.listener.accept(ctx.secret, &.{.disagg_kv}, 3000) catch return;
            defer acc.stream.close();
            const enc = dw.encodeStateChunk(std.testing.allocator, ctx.chunk) catch return;
            defer std.testing.allocator.free(enc);
            acc.stream.sendFrame(@backingInt(dw.Kind.state_chunk), enc, 4096, 3000) catch {};
        }
    };
    var rogue: Rogue = .{ .listener = &listener, .secret = &secret, .chunk = big_chunk };
    const th = try std.Thread.spawn(.{}, Rogue.run, .{&rogue});
    defer th.join();
    var cli = [_]tcp_frame.Stream{try tcp_frame.Stream.connect(
        std.testing.io,
        "127.0.0.1",
        listener.port,
        &secret,
        .disagg_kv,
        1,
        2,
        3000,
    )};
    defer cli[0].close();
    try std.testing.expectError(
        error.FrameTooLarge,
        recvStripedOverTcp(a, &cli, tight, handoff_id, 1, 3000),
    );
}
