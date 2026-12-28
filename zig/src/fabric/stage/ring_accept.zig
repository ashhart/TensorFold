//! The ring's accepts: every connection that may be the rank before proves the key side by side, on its own clock.
const std = @import("std");
const net = @import("net.zig");
const frame = @import("frame.zig");
const secret = @import("secret.zig");
const rank_auth = @import("sys").rank_auth;
const c = std.c;
const posix = std.posix;

/// Connections proving at once. A new one past this closes the oldest, so a flood of strangers holds no rank out.
pub const slots = 8;

const first_ns: u64 = @as(u64, rank_auth.first_ms) * std.time.ns_per_ms;

/// A hello's payload: rank, world, fingerprint.
pub const hello_bytes = 40;

pub const Error = net.Error || frame.Error || secret.Error || error{ NotNeighbour, OtherWorld, OtherFingerprint, BadSecret, WrongKind, OutOfOrder, Stopped };

/// What the rank before must show: this rank's ring, its place before this one, and the ring's key.
pub const Want = struct { rank: u32, world: u32, before: u32, key: *const secret.Key, fingerprint: *const [32]u8 };

/// One connection's acceptor proof, moved only as far as its socket allows without waiting.
const Candidate = struct {
    fd: net.Fd,
    order: u64,
    /// The current window's end: the hello and nonces get `first_ns`, then the proofs another.
    until: u64,
    phase: Phase = .head,
    at: usize = 0,
    head: [frame.size]u8 = undefined,
    hello: [hello_bytes]u8 = undefined,
    mine: secret.Nonce = undefined,
    theirs: secret.Nonce = undefined,
    got: secret.Proof = undefined,
    out: secret.Proof = undefined,

    const Phase = enum { head, hello, nonce_out, nonce_in, proof_in, proof_out };

    fn events(k: *const Candidate) i16 {
        return if (k.phase == .nonce_out or k.phase == .proof_out) posix.POLL.OUT else posix.POLL.IN;
    }

    fn move(k: *Candidate, phase: Phase) void {
        k.phase = phase;
        k.at = 0;
    }

    /// True once both proofs have crossed. No secret byte leaves before the hello checks out, none before theirs.
    fn step(k: *Candidate, w: Want, deadline: u64) Error!bool {
        switch (k.phase) {
            .head => {
                k.at += try net.tryRecv(k.fd, k.head[k.at..]);
                if (k.at < k.head.len) return false;
                const h = try frame.decode(&k.head, hello_bytes);
                if (h.kind == .stop) return error.Stopped;
                if (h.kind != .hello or h.bytes != hello_bytes) return error.WrongKind;
                if (h.round != 0) return error.OutOfOrder;
                k.move(.hello);
            },
            .hello => {
                k.at += try net.tryRecv(k.fd, k.hello[k.at..]);
                if (k.at < k.hello.len) return false;
                if (std.mem.readInt(u32, k.hello[4..8], .little) != w.world) return error.OtherWorld;
                if (std.mem.readInt(u32, k.hello[0..4], .little) != w.before) return error.NotNeighbour;
                if (!std.mem.eql(u8, k.hello[8..40], w.fingerprint)) return error.OtherFingerprint;
                k.mine = try secret.nonce();
                k.move(.nonce_out);
            },
            .nonce_out => {
                k.at += try net.trySend(k.fd, k.mine[k.at..]);
                if (k.at == k.mine.len) k.move(.nonce_in);
            },
            .nonce_in => {
                k.at += try net.tryRecv(k.fd, k.theirs[k.at..]);
                if (k.at < k.theirs.len) return false;
                k.move(.proof_in);
                k.until = @min(deadline, net.nowNs() + first_ns);
            },
            .proof_in => {
                k.at += try net.tryRecv(k.fd, k.got[k.at..]);
                if (k.at < k.got.len) return false;
                if (!secret.same(&k.got, &secret.proof(w.key, .connector, w.before, w.world, w.fingerprint, &k.mine, &k.theirs))) return error.BadSecret;
                k.out = secret.proof(w.key, .acceptor, w.rank, w.world, w.fingerprint, &k.theirs, &k.mine);
                k.move(.proof_out);
            },
            .proof_out => {
                k.at += try net.trySend(k.fd, k.out[k.at..]);
                return k.at == k.out.len;
            },
        }
        return false;
    }
};

/// The connections proving to be the rank before, and the last refusal among them.
pub const Prevs = struct {
    want: Want,
    held: [slots]?Candidate = @splat(null),
    taken: u64 = 0,
    /// The last refusal: what the ring reports when it cannot form.
    last_err: ?Error = null,

    pub const Ready = struct { watch: bool = false, prev: ?net.Fd = null };

    /// One wait on `listener` (-1: none), `watch` and each candidate; proofs are read once `proving` (next nonce in).
    pub fn poll(p: *Prevs, listener: net.Fd, watch: net.Fd, proving: bool, deadline: u64) Error!Ready {
        const now = net.nowNs();
        for (&p.held) |*slot| if (slot.*) |*k| {
            if (!proving and k.phase == .proof_in) k.until = @min(deadline, now + first_ns); // its window waits too
            if (now >= k.until) p.drop(slot, error.Timeout);
        };
        if (now >= deadline) return error.Timeout;
        var fds: [slots + 2]c.pollfd = undefined;
        var at: [slots + 2]usize = undefined;
        fds[0] = .{ .fd = listener, .events = posix.POLL.IN, .revents = 0 };
        fds[1] = .{ .fd = watch, .events = posix.POLL.IN, .revents = 0 };
        var n: usize = 2;
        var wake = deadline;
        for (&p.held, 0..) |*slot, i| if (slot.*) |*k| {
            if (!proving and k.phase == .proof_in) continue;
            fds[n] = .{ .fd = k.fd, .events = k.events(), .revents = 0 };
            at[n] = i;
            n += 1;
            wake = @min(wake, k.until);
        };
        const ms: c_int = @intCast(@min((wake -| now) / std.time.ns_per_ms + 1, 1000));
        if (c.poll(&fds, @intCast(n), ms) <= 0) return .{};
        const ready: Ready = .{ .watch = fds[1].revents != 0 };
        for (fds[2..n], at[2..n]) |f, i| {
            if (f.revents == 0) continue;
            const slot = &p.held[i];
            const done = slot.*.?.step(p.want, deadline) catch |err| {
                p.drop(slot, err);
                continue;
            };
            if (!done) continue;
            const fd = slot.*.?.fd;
            slot.* = null;
            return .{ .watch = ready.watch, .prev = fd };
        }
        if (fds[0].revents != 0) if (try net.tryAccept(listener)) |fd| {
            const i = p.free();
            p.taken += 1;
            p.held[i] = .{ .fd = fd, .order = p.taken, .until = @min(deadline, net.nowNs() + first_ns) };
        };
        return ready;
    }

    /// Closes every connection still proving.
    pub fn deinit(p: *Prevs) void {
        for (&p.held) |*slot| if (slot.*) |k| {
            net.close(k.fd);
            slot.* = null;
        };
    }

    /// An empty slot, made by closing the oldest connection when every slot is proving.
    fn free(p: *Prevs) usize {
        var oldest: usize = 0;
        for (p.held, 0..) |slot, i| {
            const k = slot orelse return i;
            if (k.order < p.held[oldest].?.order) oldest = i;
        }
        p.drop(&p.held[oldest], error.Timeout);
        return oldest;
    }

    fn drop(p: *Prevs, slot: *?Candidate, err: Error) void {
        const fd = slot.*.?.fd;
        var peer_buf: [64]u8 = undefined;
        const peer = rank_auth.peerText(fd, &peer_buf);
        if (!@import("builtin").is_test) std.log.warn("stage ring: refusing connection from {s} ({t})", .{ peer, err });
        net.close(fd);
        slot.* = null;
        p.last_err = err;
    }
};
