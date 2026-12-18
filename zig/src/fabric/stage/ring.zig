//! A ring of pipeline stages over TCP: each rank sends to the next and receives from the one before, in round order.
const std = @import("std");
const net = @import("net.zig");
const frame = @import("frame.zig");
const secret = @import("secret.zig");
const rank_auth = @import("sys").rank_auth;

const first_ns: u64 = @as(u64, rank_auth.first_ms) * std.time.ns_per_ms;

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

const hello_bytes = 40; // rank, world, fingerprint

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
        var last_err: ?Error = null;
        while (true) {
            const ready = try net.waitAcceptOrWatch(listener, next, deadline);
            if (ready == .watch) {
                if (!next_sent) {
                    const n = net.tryRecv(next, their_n[next_len..]) catch return last_err orelse error.Closed;
                    next_len += n;
                    if (next_len == their_n.len) {
                        const out_n = secret.proof(&o.key, .connector, o.rank, o.world, &o.fingerprint, &their_n, &mine_n);
                        net.sendAll(next, &out_n, deadline) catch |err| return last_err orelse err;
                        next_sent = true;
                        next_len = 0;
                    }
                } else if (!next_done) {
                    const n = net.tryRecv(next, next_proof[next_len..]) catch return last_err orelse error.Closed;
                    next_len += n;
                    if (next_len == next_proof.len) {
                        if (!secret.same(&next_proof, &secret.proof(&o.key, .acceptor, nxt, o.world, &o.fingerprint, &mine_n, &their_n))) return error.BadSecret;
                        next_done = true;
                    }
                } else {
                    var junk: [1]u8 = undefined;
                    _ = net.tryRecv(next, &junk) catch return last_err orelse error.Closed;
                }
                continue;
            }
            const prev = (try net.tryAccept(listener)) orelse continue;
            errdefer net.close(prev);
            r.prev = prev;
            const nonces = acceptHello(o, &r, prev, before, @min(deadline, net.nowNs() + first_ns)) catch |err| {
                dropPeer(prev, err);
                last_err = err;
                continue;
            };
            if (!next_sent) {
                try net.recvExact(next, their_n[next_len..], deadline);
                const out_n = secret.proof(&o.key, .connector, o.rank, o.world, &o.fingerprint, &their_n, &mine_n);
                try net.sendAll(next, &out_n, deadline);
                next_sent = true;
                next_len = 0;
            }
            acceptProof(o, prev, before, &nonces.mine, &nonces.theirs, @min(deadline, net.nowNs() + first_ns)) catch |err| {
                dropPeer(prev, err);
                last_err = err;
                continue;
            };
            if (!next_done) {
                try net.recvExact(next, next_proof[next_len..], deadline);
                if (!secret.same(&next_proof, &secret.proof(&o.key, .acceptor, nxt, o.world, &o.fingerprint, &mine_n, &their_n))) return error.BadSecret;
            }
            return r;
        }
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

const PairNonces = struct { mine: secret.Nonce, theirs: secret.Nonce };

/// Reads and checks `prev`'s hello, sends a fresh nonce and reads `prev`'s nonce before any proof byte crosses.
fn acceptHello(o: Options, r: *Ring, prev: net.Fd, before: u32, deadline: u64) Error!PairNonces {
    var theirs: [hello_bytes]u8 = undefined;
    _ = try r.take(.hello, 0, &theirs, deadline);
    if (std.mem.readInt(u32, theirs[4..8], .little) != o.world) return error.OtherWorld;
    if (std.mem.readInt(u32, theirs[0..4], .little) != before) return error.NotNeighbour;
    if (!std.mem.eql(u8, theirs[8..40], &o.fingerprint)) return error.OtherFingerprint;
    const mine_p = try secret.nonce();
    try net.sendAll(prev, &mine_p, deadline);
    var their_p: secret.Nonce = undefined;
    try net.recvExact(prev, &their_p, deadline);
    return .{ .mine = mine_p, .theirs = their_p };
}

/// Verifies `prev`'s connector proof before sending the acceptor's proof back on `prev`.
fn acceptProof(o: Options, prev: net.Fd, before: u32, mine_p: *const secret.Nonce, their_p: *const secret.Nonce, deadline: u64) Error!void {
    var got: secret.Proof = undefined;
    try net.recvExact(prev, &got, deadline);
    if (!secret.same(&got, &secret.proof(&o.key, .connector, before, o.world, &o.fingerprint, mine_p, their_p))) return error.BadSecret;
    const out_p = secret.proof(&o.key, .acceptor, o.rank, o.world, &o.fingerprint, their_p, mine_p);
    try net.sendAll(prev, &out_p, deadline);
}

fn dropPeer(prev: net.Fd, err: Error) void {
    var peer_buf: [64]u8 = undefined;
    const peer = rank_auth.peerText(prev, &peer_buf);
    if (!@import("builtin").is_test) std.log.warn("stage ring: refusing connection from {s} ({t})", .{ peer, err });
    net.close(prev);
}

fn check(o: Options) Error!void {
    if (o.world < 2 or o.rank >= o.world or o.peers.len != o.world) return error.BadRing;
}

test {
    _ = @import("ring_test.zig");
}
