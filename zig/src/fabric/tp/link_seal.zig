//! --encrypt-link's AES-256-GCM slots: [magic, length, counter][one tag a segment][ciphertext], segments in parallel.
const std = @import("std");
const builtin = @import("builtin");
const Aead = std.crypto.aead.aes_gcm.Aes256Gcm;
const Hkdf = std.crypto.kdf.hkdf.HkdfSha256;

/// AES and carry-less multiply instructions; without them the link would crawl, so the mode refuses to start.
pub const hardware = std.crypto.core.aes.has_hardware_support;
/// The bytes one core seals in one piece.
pub const segment = 32 * 1024;
pub const tag_len = Aead.tag_length;
/// Each rank's share of the start's key material.
pub const half_len = 32;
pub const max_helpers = 7;
/// Threads beside the proxy that seal and open a slot's segments.
pub const default_helpers = 3;
const fields_len = 16;
const magic: u32 = 0x314b_4c54; // "TLK1"
/// A helper spins this many idle polls, then naps 20 us at a time.
const idle_spins: u64 = 2_000_000;

pub const Error = error{ LinkSealBroken, LinkSealLength, LinkSealSpent };

/// What a start in this mode is checked against (`Session.open`).
pub const Facts = struct {
    world: u32,
    /// The ranks prove a key, so their TCP links are sealed.
    keyed: bool,
    /// That key came from --rank-secret, not the account's own key.
    secret_file: bool,
    kernel_image: bool,
    /// TF_PEER_FABRIC forces the host path.
    force_host: bool,
    relay: bool,
    slot_bytes: usize,
    max_write: usize,
    hardware: bool = hardware,
};

/// Why this mode may not start; null: it may.
pub fn refusal(f: Facts) ?[]const u8 {
    if (f.world != 2) return "it seals the link between two ranks: serve with --tp 2";
    if (!f.keyed or !f.secret_file) return "it needs --rank-secret FILE on both ranks: the link's key is agreed over the sealed control link";
    if (!f.hardware) return "this build has no AES instructions: build for this machine's CPU";
    if (!f.kernel_image) return "it needs the RoCE kernel image: build with -Dtp-nvcc or -Dtp-fatbin";
    if (f.force_host) return "the peer fabric is forced to the host path, which sends tensors in cleartext over NCCL";
    if (f.relay) return "the four-rank relay is not sealed";
    if (f.slot_bytes == 0 or f.slot_bytes % 16 != 0 or headLen(f.slot_bytes) + f.slot_bytes > f.max_write) return "a sealed slot does not fit one RDMA write: lower TF_TP_MAILBOX_MAX_KB";
    return null;
}

/// The bytes before the ciphertext in a sealed slot of `slot` plain bytes (a multiple of 16).
pub fn headLen(slot: usize) usize {
    return std.mem.alignForward(usize, fields_len + tag_len * segments(slot), 16);
}

fn segments(len: usize) usize {
    return (len + segment - 1) / segment;
}

/// A segment's nonce: the slot's place in its direction, then the segment's place in the slot.
fn nonce(counter: u64, part: u32) [Aead.nonce_length]u8 {
    var n: [Aead.nonce_length]u8 = undefined;
    std.mem.writeInt(u64, n[0..8], counter, .little);
    std.mem.writeInt(u32, n[8..12], part, .little);
    return n;
}

/// One rank's two keys: what it seals with and what it opens with.
pub const Keys = struct { out: [Aead.key_length]u8, in: [Aead.key_length]u8 };

/// Both ranks' fresh halves, in rank order, to `rank`'s keys; each direction has its own.
pub fn derive(rank: u1, halves: *const [2][half_len]u8) Keys {
    var ikm: [2 * half_len]u8 = undefined;
    defer std.crypto.secureZero(u8, &ikm);
    ikm[0..half_len].* = halves[0];
    ikm[half_len..].* = halves[1];
    var prk = Hkdf.extract("tensorfold link seal v1", &ikm);
    defer std.crypto.secureZero(u8, &prk);
    var keys: Keys = undefined;
    Hkdf.expand(if (rank == 0) &keys.out else &keys.in, "rank 0 to rank 1", prk);
    Hkdf.expand(if (rank == 0) &keys.in else &keys.out, "rank 1 to rank 0", prk);
    return keys;
}

const Job = struct {
    opening: bool,
    src: [*]const u8,
    dst: [*]u8,
    /// The sealed slot's tags: written when sealing, read when opening.
    tags: [*]u8,
    len: usize,
    counter: u64,
    fields: [fields_len]u8,
    parts: usize,
};

const Helper = struct {
    thread: std.Thread = undefined,
    go: std.atomic.Value(u64) = .init(0),
    done: std.atomic.Value(u64) = .init(0),
};

/// One rank's sealing state. One thread calls `seal` and `open` (the proxy); the helpers only run its jobs.
pub const Sealer = struct {
    keys: Keys,
    slot: usize,
    sent: u64 = 0,
    got: u64 = 0,
    /// A slot failed to open: nothing more is sealed or opened.
    broken: bool = false,
    helpers: [max_helpers]Helper = @splat(.{}),
    n_helpers: usize = 0,
    stop: std.atomic.Value(bool) = .init(false),
    job: Job = undefined,
    gen: u64 = 0,
    bad: std.atomic.Value(bool) = .init(false),

    /// `s` must not move until `deinit`: the helpers hold it.
    pub fn init(s: *Sealer, keys: Keys, slot: usize, helpers: usize) std.Thread.SpawnError!void {
        s.* = .{ .keys = keys, .slot = slot };
        errdefer s.deinit();
        while (s.n_helpers < @min(helpers, max_helpers)) {
            s.helpers[s.n_helpers].thread = try std.Thread.spawn(.{}, help, .{ s, s.n_helpers });
            s.n_helpers += 1;
        }
    }

    pub fn deinit(s: *Sealer) void {
        s.stop.store(true, .release);
        for (s.helpers[0..s.n_helpers]) |h| h.thread.join();
        s.n_helpers = 0;
        std.crypto.secureZero(u8, &s.keys.out);
        std.crypto.secureZero(u8, &s.keys.in);
        s.broken = true;
    }

    /// The most bytes a sealed slot takes.
    pub fn sealedMax(s: *const Sealer) usize {
        return headLen(s.slot) + s.slot;
    }

    fn check(s: *const Sealer, len: usize) Error!void {
        if (len == 0 or len % 16 != 0 or len > s.slot) return error.LinkSealLength;
    }

    /// `plain` sealed into `wire`; returns the bytes of `wire` to send (a multiple of 16).
    pub fn seal(s: *Sealer, plain: []const u8, wire: []u8) Error!usize {
        if (s.broken) return error.LinkSealBroken;
        try s.check(plain.len);
        const head = headLen(s.slot);
        if (wire.len < head + plain.len) return error.LinkSealLength;
        if (s.sent == std.math.maxInt(u64)) return error.LinkSealSpent;
        var fields: [fields_len]u8 = undefined;
        std.mem.writeInt(u32, fields[0..4], magic, .little);
        std.mem.writeInt(u32, fields[4..8], @intCast(plain.len), .little);
        std.mem.writeInt(u64, fields[8..16], s.sent, .little);
        wire[0..fields_len].* = fields;
        // the counter is spent before a byte is sealed with it: no path seals twice under one nonce
        const counter = s.sent;
        s.sent += 1;
        s.run(.{ .opening = false, .src = plain.ptr, .dst = wire.ptr + head, .tags = wire.ptr + fields_len, .len = plain.len, .counter = counter, .fields = fields, .parts = 1 });
        return head + plain.len;
    }

    /// The next slot of `wire` (its sender can still write it) into `out`, which no NIC may; a failure zeroes `out`.
    pub fn open(s: *Sealer, wire: []const u8, out: []u8) Error!usize {
        if (s.broken) return error.LinkSealBroken;
        errdefer s.broken = true;
        const head = headLen(s.slot);
        if (wire.len < head) return error.LinkSealLength;
        const fields: [fields_len]u8 = wire[0..fields_len].*; // one read: what is checked is what is authenticated
        const len: usize = std.mem.readInt(u32, fields[4..8], .little);
        if (std.mem.readInt(u32, fields[0..4], .little) != magic) return error.LinkSealBroken;
        if (std.mem.readInt(u64, fields[8..16], .little) != s.got) return error.LinkSealBroken;
        try s.check(len);
        if (wire.len < head + len or out.len < len) return error.LinkSealLength;
        s.bad.store(false, .monotonic);
        // `tags` is only read when opening
        s.run(.{ .opening = true, .src = wire.ptr + head, .dst = out.ptr, .tags = @constCast(wire.ptr + fields_len), .len = len, .counter = s.got, .fields = fields, .parts = 1 });
        if (s.bad.load(.monotonic)) {
            std.crypto.secureZero(u8, out[0..len]);
            return error.LinkSealBroken;
        }
        s.got += 1;
        return len;
    }

    fn run(s: *Sealer, job: Job) void {
        s.job = job;
        s.job.parts = @max(1, @min(s.n_helpers + 1, segments(job.len)));
        const woken = s.job.parts - 1;
        s.gen += 1;
        for (s.helpers[0..woken]) |*h| h.go.store(s.gen, .release);
        s.share(0);
        for (s.helpers[0..woken]) |*h| while (h.done.load(.acquire) != s.gen) std.atomic.spinLoopHint();
    }

    fn help(s: *Sealer, i: usize) void {
        const h = &s.helpers[i];
        var seen: u64 = 0;
        var idle: u64 = 0;
        while (!s.stop.load(.acquire)) {
            const go = h.go.load(.acquire);
            if (go == seen) {
                idle +|= 1;
                if (idle >= idle_spins) nap() else std.atomic.spinLoopHint();
                continue;
            }
            idle = 0;
            seen = go;
            s.share(i + 1);
            h.done.store(go, .release);
        }
    }

    /// Participant `p`'s segments: p, p + parts, ...
    fn share(s: *Sealer, p: usize) void {
        const j = &s.job;
        var k = p;
        while (k < segments(j.len)) : (k += j.parts) {
            const at = k * segment;
            const n = @min(j.len - at, segment);
            const dst = j.dst[at..][0..n];
            const tag = j.tags[k * tag_len ..][0..tag_len];
            const npub = nonce(j.counter, @intCast(k));
            if (j.opening) {
                // out of the sender's reach first: GCM reads the ciphertext twice (the tag, then the bytes)
                @memcpy(dst, j.src[at..][0..n]);
                const want: [tag_len]u8 = tag.*;
                Aead.decrypt(dst, dst, want, &j.fields, npub, s.keys.in) catch s.bad.store(true, .monotonic);
            } else {
                Aead.encrypt(dst, tag, j.src[at..][0..n], &j.fields, npub, s.keys.out);
            }
        }
    }
};

fn nap() void {
    if (builtin.os.tag == .windows) return std.atomic.spinLoopHint();
    const t: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_us };
    _ = std.c.nanosleep(&t, null);
}

const test_slot = 4 * segment;
const test_wire = headLen(test_slot) + test_slot;

/// Two ranks' sealers over one boot's halves.
const Pair = struct {
    a: Sealer,
    b: Sealer,

    fn start(p: *Pair, boot: u8, helpers: usize) !void {
        const halves: [2][half_len]u8 = .{ @splat(boot), @splat(boot +% 1) };
        try p.a.init(derive(0, &halves), test_slot, helpers);
        errdefer p.a.deinit();
        try p.b.init(derive(1, &halves), test_slot, helpers);
    }

    fn deinit(p: *Pair) void {
        p.a.deinit();
        p.b.deinit();
    }
};

fn fill(bytes: []u8, seed: usize) void {
    for (bytes, 0..) |*x, i| x.* = @truncate(i *% 31 +% seed *% 7 +% (i >> 9));
}

const Bufs = struct {
    plain: [test_slot]u8 = undefined,
    wire: [test_wire]u8 = undefined,
    out: [test_slot]u8 = undefined,
};

fn testBufs() !*Bufs {
    const b = try std.testing.allocator.create(Bufs);
    b.* = .{};
    return b;
}

const lengths = [_]usize{ 16, 48, segment - 16, segment, segment + 16, 3 * segment, test_slot };

test "link seal: every length round trips in both directions, with and without helpers" {
    const t = std.testing;
    const b = try testBufs();
    defer t.allocator.destroy(b);
    for ([_]usize{ 0, default_helpers, max_helpers }) |helpers| {
        var p: Pair = undefined;
        try p.start(1, helpers);
        defer p.deinit();
        for (0..40) |i| {
            const n = lengths[i % lengths.len];
            const from = if (i % 3 == 0) &p.b else &p.a;
            const to = if (i % 3 == 0) &p.a else &p.b;
            fill(b.plain[0..n], i);
            const sent = try from.seal(b.plain[0..n], &b.wire);
            try t.expectEqual(headLen(test_slot) + n, sent);
            try t.expectEqual(@as(usize, 0), sent % 16);
            try t.expectEqual(n, try to.open(b.wire[0..], &b.out));
            try t.expectEqualSlices(u8, b.plain[0..n], b.out[0..n]);
        }
    }
}

test "link seal security: the wire shows no plain bytes, and no slot is sealed like another" {
    const t = std.testing;
    const b = try testBufs();
    defer t.allocator.destroy(b);
    var p: Pair = undefined;
    try p.start(1, default_helpers);
    defer p.deinit();
    const head = headLen(test_slot);
    @memset(&b.plain, 'x'); // every segment alike
    var seen: std.AutoHashMapUnmanaged([16]u8, void) = .empty;
    defer seen.deinit(t.allocator);
    // the same bytes over several slots and both directions: no 16-byte block of ciphertext repeats
    for (0..3) |_| for ([_]*Sealer{ &p.a, &p.b }) |s| {
        const sent = try s.seal(&b.plain, &b.wire);
        try t.expect(std.mem.indexOf(u8, b.wire[0..sent], "xxxxxxxx") == null);
        for (0..4) |k| try t.expect(!(try seen.getOrPut(t.allocator, b.wire[head + k * segment ..][0..16].*)).found_existing);
    };
    try t.expectEqual(@as(u64, 3), p.a.sent);
    try t.expectEqual(@as(u64, 3), p.b.sent);
}

test "link seal security: nonces never repeat over counters and segments, and each direction and start has its key" {
    const t = std.testing;
    var seen: std.AutoHashMapUnmanaged([Aead.nonce_length]u8, void) = .empty;
    defer seen.deinit(t.allocator);
    for ([_]u64{ 0, 1, 2, 255, 256, 1 << 32, (1 << 32) + 1, std.math.maxInt(u64) - 1 }) |counter| {
        for (0..segments(1 << 20)) |k| try t.expect(!(try seen.getOrPut(t.allocator, nonce(counter, @intCast(k)))).found_existing);
    }
    const halves: [2][half_len]u8 = .{ @splat(1), @splat(2) };
    const a = derive(0, &halves);
    const b = derive(1, &halves);
    try t.expectEqualSlices(u8, &a.out, &b.in);
    try t.expectEqualSlices(u8, &b.out, &a.in);
    try t.expect(!std.mem.eql(u8, &a.out, &a.in));
    // either rank's half alone changes both keys
    for (0..2) |r| {
        var other = halves;
        other[r][31] ^= 1;
        const c = derive(0, &other);
        try t.expect(!std.mem.eql(u8, &a.out, &c.out) and !std.mem.eql(u8, &a.in, &c.in));
    }
    // a spent counter seals nothing
    var s: Sealer = undefined;
    try s.init(a, 64, 0);
    defer s.deinit();
    s.sent = std.math.maxInt(u64);
    var wire: [256]u8 = undefined;
    try t.expectError(error.LinkSealSpent, s.seal(&(@as([16]u8, @splat(0))), &wire));
}

test "link seal security: any altered byte is refused, leaves no plain bytes and ends the sealer" {
    const t = std.testing;
    const b = try testBufs();
    defer t.allocator.destroy(b);
    const n = 3 * segment + 16;
    const head = headLen(test_slot);
    // the fields (magic, length, counter), each used tag, each segment's first and last byte
    var places: [32]usize = undefined;
    var np: usize = 0;
    for ([_]usize{ 0, 4, 5, 8, 15 }) |i| {
        places[np] = i;
        np += 1;
    }
    for (0..4) |k| {
        places[np] = fields_len + k * tag_len;
        places[np + 1] = head + k * segment;
        places[np + 2] = head + @min((k + 1) * segment, n) - 1;
        np += 3;
    }
    for (places[0..np]) |at| {
        var p: Pair = undefined;
        try p.start(1, default_helpers);
        defer p.deinit();
        fill(b.plain[0..n], at);
        _ = try p.a.seal(b.plain[0..n], &b.wire);
        b.wire[at] ^= 1;
        @memset(&b.out, 0);
        if (p.b.open(&b.wire, &b.out)) |_| return error.TestUnexpectedResult else |_| {}
        try t.expect(std.mem.allEqual(u8, &b.out, 0));
        b.wire[at] ^= 1; // the true slot, too late
        try t.expectError(error.LinkSealBroken, p.b.open(&b.wire, &b.out));
        try t.expectError(error.LinkSealBroken, p.b.seal(b.plain[0..16], &b.wire));
    }
}

test "link seal security: a slot replayed, skipped, sent back or from another start does not open" {
    const t = std.testing;
    const b = try testBufs();
    defer t.allocator.destroy(b);
    const first = try testBufs();
    defer t.allocator.destroy(first);
    fill(&b.plain, 3);
    for (0..4) |case| {
        var p: Pair = undefined;
        try p.start(1, 0);
        defer p.deinit();
        var later: Pair = undefined;
        try later.start(9, 0);
        defer later.deinit();
        _ = try p.a.seal(&b.plain, &first.wire);
        _ = try p.a.seal(&b.plain, &b.wire);
        switch (case) {
            0 => { // replayed
                _ = try p.b.open(&first.wire, &b.out);
                try t.expectError(error.LinkSealBroken, p.b.open(&first.wire, &b.out));
            },
            1 => try t.expectError(error.LinkSealBroken, p.b.open(&b.wire, &b.out)), // skipped
            2 => try t.expectError(error.LinkSealBroken, p.a.open(&first.wire, &b.out)), // sent back
            else => try t.expectError(error.LinkSealBroken, later.b.open(&first.wire, &b.out)), // another start
        }
    }
}

test "link seal: lengths outside the slot or unpadded are refused, sealing and opening" {
    const t = std.testing;
    const b = try testBufs();
    defer t.allocator.destroy(b);
    var p: Pair = undefined;
    try p.start(1, 0);
    defer p.deinit();
    for ([_]usize{ 0, 8, 17 }) |n| try t.expectError(error.LinkSealLength, p.a.seal(b.plain[0..n], &b.wire));
    var small: Sealer = undefined;
    try small.init(p.a.keys, 64, 0);
    defer small.deinit();
    try t.expectError(error.LinkSealLength, small.seal(b.plain[0..80], &b.wire));
    try t.expectError(error.LinkSealLength, p.a.seal(b.plain[0..64], b.wire[0..64]));
    try t.expectEqual(@as(u64, 0), p.a.sent);
    // a claimed length past the slot, unpadded, empty or past the buffer: refused before a byte is opened
    const sent = try p.a.seal(b.plain[0..64], &b.wire);
    for ([_]u32{ 0, 24, test_slot + 16, std.math.maxInt(u32) }) |claim| {
        var bad: Sealer = undefined;
        try bad.init(p.b.keys, test_slot, 0);
        defer bad.deinit();
        var wire: [256]u8 = undefined;
        @memcpy(wire[0..sent], b.wire[0..sent]);
        std.mem.writeInt(u32, wire[4..8], claim, .little);
        try t.expectError(error.LinkSealLength, bad.open(&wire, &b.out));
    }
    // a shorter or longer claim that is still a valid length fails the tag
    for ([_]u32{ 48, 80 }) |claim| {
        var bad: Sealer = undefined;
        try bad.init(p.b.keys, test_slot, 0);
        defer bad.deinit();
        std.mem.writeInt(u32, b.wire[4..8], claim, .little);
        try t.expectError(error.LinkSealBroken, bad.open(&b.wire, &b.out));
    }
    std.mem.writeInt(u32, b.wire[4..8], 64, .little);
    try t.expectEqual(@as(usize, 64), try p.b.open(&b.wire, &b.out));
}

test "link seal: a start is refused for each missing condition" {
    const t = std.testing;
    const ok: Facts = .{ .world = 2, .keyed = true, .secret_file = true, .kernel_image = true, .force_host = false, .relay = false, .slot_bytes = 256 * 1024, .max_write = 1 << 20, .hardware = true };
    try t.expectEqual(@as(?[]const u8, null), refusal(ok));
    var cases: [10]Facts = @splat(ok);
    cases[0].world = 1;
    cases[1].world = 4;
    cases[2].keyed = false;
    cases[3].secret_file = false;
    cases[4].hardware = false;
    cases[5].kernel_image = false;
    cases[6].force_host = true;
    cases[7].relay = true;
    cases[8].slot_bytes = 1 << 20; // no room for the head
    cases[9].slot_bytes = 100;
    for (cases) |c| try t.expect(refusal(c) != null);
}
