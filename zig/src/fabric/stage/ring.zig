//! A ring of pipeline stages over TCP: each rank sends to the next and receives from the one before, in round order.
const std = @import("std");
const net = @import("net.zig");
const frame = @import("frame.zig");
const secret = @import("secret.zig");
const ring_accept = @import("ring_accept.zig");

pub const Peer = struct { host: []const u8, port: u16 };

pub const Options = struct {
    rank: u32,
    world: u32,
    /// Every rank's address, in rank order; a rank listens on its own entry only.
    peers: []const Peer,
    /// The checkpoint's and layout's fingerprint: a neighbour with another one is refused.
    fingerprint: [32]u8,
    /// The ring's shared key (secret.zig): proven both ways after the hello, before any plan or rows frame.
    key: secret.Key,
    /// How long the ring may take to form, and each later send or receive by default.
    timeout_ns: u64 = 60 * std.time.ns_per_s,
    /// The largest payload a frame may carry (a prompt chunk's rows, a plan).
    max_bytes: u64 = 256 << 20,
};

pub const Error = net.Error || frame.Error || secret.Error || error{ BadRing, NotNeighbour, OtherWorld, OtherFingerprint, BadSecret, OutOfOrder, WrongKind, Stopped, Broken };

const hello_bytes = ring_accept.hello_bytes;

pub const Ring = struct {
    rank: u32,
    world: u32,
    max_bytes: u64,
    timeout_ns: u64,
    next: net.Fd,
    prev: net.Fd,
    /// The last round sent to the next rank and received from the one before.
    sent: u64 = 0,
    received: u64 = 0,
    /// Set by any failed send or receive: the stream may be mid-frame, so every later call is `error.Broken`.
    broken: bool = false,

    /// This rank's listener, on its own address only; `join` takes it.
    pub fn bind(o: Options) Error!net.Fd {
        try check(o);
        return net.listen(o.peers[o.rank].host, o.peers[o.rank].port);
    }

    /// Connects to the next rank, accepts the one before; both ends check the ring and the key (closes `listener`).
    pub fn join(o: Options, listener: net.Fd) Error!Ring {
        defer net.close(listener);
        try check(o);
        const deadline = net.nowNs() + o.timeout_ns;
        const nxt = (o.rank + 1) % o.world;
        const before = (o.rank + o.world - 1) % o.world;
        const next = try net.connect(o.peers[nxt].host, o.peers[nxt].port, deadline);
        errdefer net.close(next);
        var r: Ring = .{ .rank = o.rank, .world = o.world, .max_bytes = o.max_bytes, .timeout_ns = o.timeout_ns, .next = next, .prev = -1 };
        var mine: [hello_bytes]u8 = undefined;
        std.mem.writeInt(u32, mine[0..4], o.rank, .little);
        std.mem.writeInt(u32, mine[4..8], o.world, .little);
        mine[8..40].* = o.fingerprint;
        try r.put(.hello, 0, 0, &.{&mine}, deadline);
        const mine_n = try secret.nonce();
        try net.sendAll(next, &mine_n, deadline);

        var next_sent = false;
        var next_done = false;
        var next_len: usize = 0;
        var their_n: secret.Nonce = undefined;
        var next_proof: secret.Proof = undefined;
        // the rank before may be any connection: each proves side by side, so a silent one holds none of the others
        var prevs: ring_accept.Prevs = .{ .want = .{ .rank = o.rank, .world = o.world, .before = before, .key = &o.key, .fingerprint = &o.fingerprint } };
        defer prevs.deinit();
        errdefer if (r.prev >= 0) net.close(r.prev);
        while (r.prev < 0 or !next_done) {
            const ready = try prevs.poll(if (r.prev < 0) listener else -1, next, next_sent, deadline);
            if (ready.prev) |fd| {
                r.prev = fd;
                prevs.deinit();
            }
            if (!ready.watch) continue;
            if (!next_sent) {
                const n = net.tryRecv(next, their_n[next_len..]) catch return prevs.last_err orelse error.Closed;
                next_len += n;
                if (next_len == their_n.len) {
                    const out_n = secret.proof(&o.key, .connector, o.rank, o.world, &o.fingerprint, &their_n, &mine_n);
                    net.sendAll(next, &out_n, deadline) catch |err| return prevs.last_err orelse err;
                    next_sent = true;
                    next_len = 0;
                }
            } else if (!next_done) {
                const n = net.tryRecv(next, next_proof[next_len..]) catch return prevs.last_err orelse error.Closed;
                next_len += n;
                if (next_len == next_proof.len) {
                    if (!secret.same(&next_proof, &secret.proof(&o.key, .acceptor, nxt, o.world, &o.fingerprint, &mine_n, &their_n))) return error.BadSecret;
                    next_done = true;
                }
            } else {
                var junk: [1]u8 = undefined;
                _ = net.tryRecv(next, &junk) catch return prevs.last_err orelse error.Closed;
            }
        }
        return r;
    }

    pub fn open(o: Options) Error!Ring {
        return join(o, try bind(o));
    }

    /// Round `round`'s frame of `kind` to the next rank: a header, then `parts` back to back.
    pub fn send(r: *Ring, kind: frame.Kind, round: u64, rows: u32, parts: []const []const u8) Error!void {
        if (r.broken) return error.Broken;
        errdefer r.broken = true;
        if (kind == .hello or (kind != .stop and round != r.sent + 1 and round != r.sent)) return error.OutOfOrder;
        try r.put(kind, round, rows, parts, net.nowNs() + r.timeout_ns);
        r.sent = round;
    }

    /// Round `round`'s frame of `kind` from the rank before into `out`; its header, the payload at `out[0..bytes]`.
    pub fn recv(r: *Ring, kind: frame.Kind, round: u64, out: []u8) Error!frame.Header {
        if (r.broken) return error.Broken;
        const h = r.take(kind, round, out, net.nowNs() + r.timeout_ns) catch |err| {
            r.broken = err != error.Stopped; // a stop is a whole frame: this rank may pass it on
            return err;
        };
        r.received = round;
        return h;
    }

    /// A clean stop to the next rank: it sees `error.Stopped` where it waited for a frame; on a broken link, a hang-up.
    pub fn stop(r: *Ring) void {
        if (!r.broken) r.put(.stop, r.sent, 0, &.{}, net.nowNs() + r.timeout_ns) catch {
            r.broken = true;
        };
        if (r.broken) r.hangUp(); // a stop header could complete a half-sent frame
    }

    /// Both links ended, the descriptors kept for `close`.
    fn hangUp(r: *Ring) void {
        net.hangUp(r.next);
        net.hangUp(r.prev);
    }

    /// Both links closed: a neighbour waiting on either sees `error.Closed`, so a failed rank ends the ring.
    pub fn close(r: *Ring) void {
        net.close(r.next);
        net.close(r.prev);
    }

    fn put(r: *Ring, kind: frame.Kind, round: u64, rows: u32, parts: []const []const u8, deadline: u64) Error!void {
        var bytes: u64 = 0;
        for (parts) |p| bytes += p.len;
        if (bytes > r.max_bytes) return error.TooLarge;
        const head = frame.encode(.{ .kind = kind, .round = round, .rows = rows, .bytes = bytes });
        try net.sendAll(r.next, &head, deadline);
        for (parts) |p| try net.sendAll(r.next, p, deadline);
    }

    fn take(r: *Ring, kind: frame.Kind, round: u64, out: []u8, deadline: u64) Error!frame.Header {
        var raw: [frame.size]u8 = undefined;
        try net.recvExact(r.prev, &raw, deadline);
        const h = try frame.decode(&raw, @min(r.max_bytes, out.len));
        if (h.kind == .stop and kind != .stop) return error.Stopped;
        if (h.kind != kind) return error.WrongKind;
        if (h.round != round) return error.OutOfOrder;
        try net.recvExact(r.prev, out[0..@intCast(h.bytes)], deadline);
        return h;
    }
};

fn check(o: Options) Error!void {
    if (o.world < 2 or o.rank >= o.world or o.peers.len != o.world) return error.BadRing;
}

test {
    _ = @import("ring_test.zig");
}
