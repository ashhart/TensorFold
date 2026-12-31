//! ERNIE 5.5 at two ranks (Hy4-flash's tp.zig, narrowed): identity, fabric's session, and the ops rank 0 sends.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const tp_kernel = @import("tp_kernel");
const profile = @import("profile");
const model = @import("model.zig");
const Batch = @import("batch.zig");

/// Fabric's tensor parallel module (the tests' NCCL collective behind the rank key proof).
pub const fabric = tp;

/// A rank above 0 polls for rank 0's next call this long before it sleeps: decode never waits for a wake-up.
const call_spin_ns = 100 * std.time.ns_per_ms;

/// This family's poll unless TF_TP_PLAN_LINK names a link, which keeps its own; empty is unset, as in fabric.
fn planSpin(link: ?[]const u8, own: u64) u64 {
    const named = if (link) |l| l.len > 0 else false;
    return if (named) own else call_spin_ns;
}

/// What rank 0 asks of the other rank's model before it runs the same on its own (follower.zig replays them).
pub const Op = enum(i64) { stop = 0, open = 1, close = 2, feed = 3, window = 4, rewind = 5, save = 6, restore = 7, drop = 8, greedy = 9, draft = 10, batch = 11, batch_format = 12, taps = 13 };

pub const Purpose = @import("hca_local.zig").Purpose;

/// An open names the head policy on both ranks, independent of earlier streams or interrupted pricing.
pub const Open = struct {
    id: u64,
    cap: u64,
    purpose: Purpose,

    pub fn start(o: Open, m: anytype) !model.Stream {
        var st = try m.openFor(o.cap);
        st.purpose = o.purpose;
        return st;
    }
};

/// An op and its arguments: `id` a stream's (rank 0's lane), `sid` a kept state's.
pub const Call = union(Op) {
    stop: void,
    open: Open,
    close: struct { id: u64 },
    feed: Rows,
    window: Rows,
    rewind: struct { id: u64, len: u64 },
    save: struct { id: u64, at: u64, sid: u64 },
    restore: struct { id: u64, sid: u64 },
    drop: struct { sid: u64 },
    greedy: Rows, // a verify window through each rank's half of the head (halves.feed)
    draft: struct { pending: u64 }, // a DSpark block's head and picks on each rank's half of the vocabulary

    batch: Batch,
    batch_format: Batch.Format,
    taps: []const u32, // the layers a drafter reads, before any stream opens

    pub const Rows = struct { id: u64, ids: []const u32 };
};

/// `c` as the words PlanLink carries: the op, its fields, then a feed's ids.
pub fn encode(gpa: std.mem.Allocator, c: Call, out: *std.ArrayList(i64)) !void {
    out.clearRetainingCapacity();
    try out.append(gpa, @backingInt(@as(Op, c)));
    switch (c) {
        .stop => {},
        .open => |o| try out.appendSlice(gpa, &.{ @intCast(o.id), @intCast(o.cap), @backingInt(o.purpose) }),
        .batch => |*b| try b.write(gpa, out),
        .batch_format => |v| try out.append(gpa, @backingInt(v)),
        .taps => |layers| for (layers) |l| try out.append(gpa, l),
        .feed, .window, .greedy => |r| {
            try out.appendSlice(gpa, &.{ @intCast(r.id), @intCast(r.ids.len) });
            for (r.ids) |t| try out.append(gpa, t);
        },
        inline else => |f| inline for (@typeInfo(@TypeOf(f)).@"struct".field_names) |x| try out.append(gpa, @intCast(@field(f, x))),
    }
}

/// The call `words` carry, a feed's ids into `ids`; error.BadPlan for words no encode writes.
pub fn decode(gpa: std.mem.Allocator, words: []const i64, ids: *std.ArrayList(u32)) !Call {
    if (words.len == 0) return error.BadPlan;
    for (words) |x| if (x < 0) return error.BadPlan;
    const op = std.enums.fromInt(Op, words[0]) orelse return error.BadPlan;
    const f = words[1..];
    switch (op) {
        .stop => return if (f.len == 0) .stop else error.BadPlan,
        .open => {
            if (f.len != 3) return error.BadPlan;
            const purpose = std.enums.fromInt(Purpose, f[2]) orelse return error.BadPlan;
            return .{ .open = .{ .id = @intCast(f[0]), .cap = @intCast(f[1]), .purpose = purpose } };
        },
        .batch => return .{ .batch = try Batch.read(f) },
        .batch_format => {
            if (f.len != 1) return error.BadPlan;
            return .{ .batch_format = std.enums.fromInt(Batch.Format, f[0]) orelse return error.BadPlan };
        },
        .taps => {
            if (f.len == 0 or f.len > @import("taps.zig").most) return error.BadPlan;
            ids.clearRetainingCapacity();
            for (f) |x| try ids.append(gpa, std.math.cast(u32, x) orelse return error.BadPlan);
            return .{ .taps = ids.items };
        },
        inline .feed, .window, .greedy => |o| {
            if (f.len < 2 or f[1] != f.len - 2) return error.BadPlan;
            ids.clearRetainingCapacity();
            for (f[2..]) |x| try ids.append(gpa, std.math.cast(u32, x) orelse return error.BadPlan);
            return @unionInit(Call, @tagName(o), .{ .id = @intCast(f[0]), .ids = ids.items });
        },
        inline else => |o| {
            const T = @FieldType(Call, @tagName(o));
            const fields = @typeInfo(T).@"struct".field_names;
            if (f.len != fields.len) return error.BadPlan;
            var v: T = undefined;
            inline for (fields, 0..) |x, i| @field(v, x) = @intCast(f[i]);
            return @unionInit(Call, @tagName(o), v);
        },
    }
}

/// What both ranks must share before they meet: the files (config.json holds the layers), the binary, the run's shape.
pub const Identity = extern struct {
    config: [32]u8,
    index: [32]u8,
    program: [32]u8,
    checkpoint: [32]u8,
    context: u64,
    chunk: u64,
    world: u64,
    batch_ffn: u64 = 1,

    fn check(mine: *const Identity, peer: *const Identity) !void {
        if (!std.mem.eql(u8, std.mem.asBytes(mine), std.mem.asBytes(peer))) return error.RankIdentityMismatch;
    }
};

fn fileHash(io: std.Io, path: []const u8) ![32]u8 {
    return @import("sys").file_identity.hash(io, path, std.math.maxInt(u64));
}

/// This rank's identity; TENSORFOLD_CHECKPOINT_SHA256 skips hashing the release's 154.5 GiB.
pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize, world: usize) !Identity {
    var checkpoint: [32]u8 = undefined;
    if (profile.lookup("TENSORFOLD_CHECKPOINT_SHA256")) |given| {
        const digest = std.mem.trim(u8, given, " \t\r\n");
        if (digest.len != 64) return error.BadCheckpointDigest;
        _ = std.fmt.hexToBytes(&checkpoint, digest) catch return error.BadCheckpointDigest;
    } else checkpoint = try core.checkpoint_identity.fullIdentity(a, io, dir);
    const cfg = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg);
    const idx = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(idx);
    const prog = try std.process.executablePathAlloc(io, a);
    defer a.free(prog);
    return .{
        .config = try fileHash(io, cfg),
        .index = try fileHash(io, idx),
        .program = try fileHash(io, prog),
        .checkpoint = checkpoint,
        .context = context,
        .chunk = chunk,
        .world = world,
    };
}

pub const OpenOptions = struct { rank: usize, master: ?[]const u8 = null, master_port: u16 = 29550, device: u32 = 0 };

pub const PeerRoom = struct { bytes: u64, rank: usize };

pub const Session = if (builtin.os.tag == .linux) LinuxSession else StubSession;

const StubSession = struct {
    rank: usize = 0,

    pub fn open(_: std.mem.Allocator, _: std.Io, _: *const cuda.Driver, _: OpenOptions, _: Identity) !*StubSession {
        return error.Ernie55World;
    }
    pub fn close(_: *StubSession) void {}
    pub fn peer(_: *StubSession) model.Peer {
        unreachable;
    }
    pub fn agreeRoom(_: *StubSession, _: *const cuda.Driver, local: u64) !struct { min: u64, peer: ?PeerRoom } {
        return .{ .min = local, .peer = null };
    }
    pub fn agree(_: *StubSession, _: cuda.Stream, ok: bool) !bool {
        return ok;
    }
    pub fn send(_: *StubSession, _: []const i64) !void {
        return error.Ernie55World;
    }
    pub fn recvGrow(_: *StubSession, _: *std.ArrayList(i64)) error{ Ernie55World, PeerClosed }![]i64 {
        return error.Ernie55World;
    }
};

/// Two ranks over fabric's session (the rank key proof in its bootstrap); the model's sums over its collective.
const LinuxSession = struct {
    gpa: std.mem.Allocator,
    rank: usize,
    inner: tp.Session,
    vote: cuda.DeviceBuffer, // agree's words: this rank's, then both

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, o: OpenOptions, mine: Identity) !*LinuxSession {
        _ = io;
        if (o.rank > 1) return error.BadRank;
        var cfg = try tp.Config.fromEnvFor(2, @intCast(o.rank));
        cfg.device = o.device;
        if (o.master) |m| cfg.master = m;
        if (profile.lookup("TF_TP_PORT") == null) {
            cfg.port = o.master_port;
            if (profile.lookup("TF_TP_PLAN_PORT") == null) cfg.link_port = o.master_port +| 7;
        }
        const s = try gpa.create(LinuxSession);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .rank = o.rank, .inner = undefined, .vote = try cuda.DeviceBuffer.alloc(d, 32) };
        errdefer s.vote.free();
        // RoCE's mailbox kernel for small sums, NCCL above its size (as Hy4-flash's); TF_COMM_BACKEND overrides
        if (profile.lookup("TF_COMM_BACKEND") == null and tp_kernel.mailbox.len > 0) cfg.backend = .roce;
        cfg.plan_spin_ns = planSpin(profile.lookup("TF_TP_PLAN_LINK"), cfg.plan_spin_ns);
        try s.inner.open(d, cfg, tp_kernel.mailbox);
        errdefer s.inner.close();
        try s.verify(d, mine);
        return s;
    }

    pub fn close(s: *LinuxSession) void {
        if (s.rank == 0) {
            s.send(&.{@backingInt(Op.stop)}) catch {};
            // the fate channel's STOP ahead of this rank's hang-up: rank 1 ends quietly, not by fail-fast's exit 70
            s.inner.announceStop();
        }
        s.inner.close();
        s.vote.free();
        s.gpa.destroy(s);
    }

    /// The model's other rank: fabric's collective.
    pub fn peer(s: *LinuxSession) model.Peer {
        return .{ .comm = s.inner.comm(), .rank = s.rank };
    }

    fn verify(s: *LinuxSession, d: *const cuda.Driver, mine: Identity) !void {
        const sz = @sizeOf(Identity);
        var stream = try cuda.Stream.init(d, true);
        defer stream.deinit();
        var dev = try cuda.DeviceBuffer.alloc(d, 3 * sz);
        defer dev.free();
        try dev.uploadAsync(0, std.mem.asBytes(&mine), stream.handle);
        const c = s.inner.comm();
        try c.allGather(dev.ptr, dev.ptr + sz, sz, .u8, stream.handle);
        try stream.synchronize();
        try c.check();
        var both: [2]Identity = undefined;
        try dev.download(sz, std.mem.sliceAsBytes(&both));
        for (&both) |*x| try mine.check(x);
    }

    /// Both ranks' room after the load: the smaller, and the other rank's.
    pub fn agreeRoom(s: *LinuxSession, d: *const cuda.Driver, local: u64) !struct { min: u64, peer: ?PeerRoom } {
        var stream = try cuda.Stream.init(d, true);
        defer stream.deinit();
        var dev = try cuda.DeviceBuffer.alloc(d, 3 * 8);
        defer dev.free();
        try dev.uploadAsync(0, std.mem.asBytes(&local), stream.handle);
        const c = s.inner.comm();
        try c.allGather(dev.ptr, dev.ptr + 8, 1, .i64, stream.handle);
        try stream.synchronize();
        try c.check();
        var rooms: [2]u64 = undefined;
        try dev.download(8, std.mem.sliceAsBytes(&rooms));
        return .{ .min = @min(rooms[0], rooms[1]), .peer = .{ .bytes = rooms[1 - s.rank], .rank = 1 - s.rank } };
    }

    /// Whether both ranks' `ok`, after `stream`'s work: so neither keeps a state the other refused.
    pub fn agree(s: *LinuxSession, stream: cuda.Stream, ok: bool) !bool {
        const word: u32 = @intFromBool(ok);
        try s.vote.uploadAsync(0, std.mem.asBytes(&word), stream.handle);
        const c = s.inner.comm();
        try c.allGather(s.vote.ptr, s.vote.ptr + 16, 1, .i32, stream.handle);
        try stream.synchronize();
        try c.check();
        var votes: [2]u32 = undefined;
        try s.vote.download(16, std.mem.sliceAsBytes(&votes));
        return votes[0] == 1 and votes[1] == 1;
    }

    pub fn send(s: *LinuxSession, words: []const i64) !void {
        try s.inner.plan.send(words);
    }

    pub fn recvGrow(s: *LinuxSession, buf: *std.ArrayList(i64)) ![]i64 {
        return s.inner.plan.recvGrow(s.gpa, buf);
    }
};

test "rank identity: fileHash streams multi-chunk and empty files matching Sha256" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = try t.allocator.alloc(u8, 100_000);
    defer t.allocator.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 7));
    for ([_][]const u8{ payload, "" }) |bytes| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "rank.bin", .data = bytes });
        const path = try tmp.dir.realPathFileAlloc(t.io, "rank.bin", t.allocator);
        defer t.allocator.free(path);
        var want: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &want, .{});
        try t.expectEqual(want, try fileHash(t.io, path));
    }
}

test "rank 1 polls 100 ms by default; TF_TP_PLAN_LINK=tcp sleeps at once and rdma keeps TF_TP_PLAN_SPIN_US" {
    const Env = struct {
        var link: ?[]const u8 = null;
        fn get(name: []const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "TF_TP_PLAN_SPIN_US")) return "200";
            const v = if (std.mem.eql(u8, name, "TF_TP_PLAN_LINK")) link orelse return null else return null;
            return if (v.len == 0) null else v; // as fabric reads the environment
        }
    };
    const cases = [_]struct { ?[]const u8, u64 }{ .{ null, 100_000_000 }, .{ "", 100_000_000 }, .{ "tcp", 0 }, .{ "nccl", 0 }, .{ "rdma", 200_000 } };
    for (cases) |c| {
        Env.link = c[0];
        const cfg = try tp.Config.parseFor(&Env.get, 2, 1);
        try std.testing.expectEqual(c[1], planSpin(c[0], cfg.plan_spin_ns));
    }
}

test "every call encodes to words that decode to it" {
    const gpa = std.testing.allocator;
    var words: std.ArrayList(i64) = .empty;
    defer words.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const rows = [_]u32{ 201215, 0, 7 };
    const calls = [_]Call{ .stop, .{ .open = .{ .id = 3, .cap = 4103, .purpose = .price } }, .{ .close = .{ .id = 3 } }, .{ .feed = .{ .id = 4, .ids = &rows } }, .{ .window = .{ .id = 5, .ids = rows[0..1] } }, .{ .rewind = .{ .id = 4, .len = 99 } }, .{ .save = .{ .id = 4, .at = 1000, .sid = 2 } }, .{ .restore = .{ .id = 6, .sid = 2 } }, .{ .drop = .{ .sid = 2 } }, .{ .greedy = .{ .id = 7, .ids = rows[1..] } }, .{ .draft = .{ .pending = 201215 } }, .{ .taps = &rows } };
    for (calls) |c| {
        try encode(gpa, c, &words);
        const back = try decode(gpa, words.items, &ids);
        try std.testing.expectEqual(@as(Op, c), @as(Op, back));
        switch (c) {
            .feed, .window, .greedy => |r| {
                const b = switch (back) {
                    .feed, .window, .greedy => |x| x,
                    else => unreachable,
                };
                try std.testing.expectEqual(r.id, b.id);
                try std.testing.expectEqualSlices(u32, r.ids, b.ids);
            },
            else => try std.testing.expectEqualDeep(c, back),
        }
    }
}

test "words no encode writes are refused" {
    const gpa = std.testing.allocator;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    const bad = [_][]const i64{ &.{}, &.{9}, &.{11}, &.{-1}, &.{ 0, 1 }, &.{ 1, 3 }, &.{ 1, 3, 5 }, &.{ 1, 3, 5, 2 }, &.{ 1, 3, 5, 1, 0 }, &.{ 3, 4, 2, 5 }, &.{ 3, 4, 1, 1 << 40 }, &.{ 3, 4, std.math.maxInt(i64) }, &.{ 8, 2, 2 }, &.{13}, &.{ 13, 1 << 40 }, &.{ 13, 1, 2, 3, 4, 5 } };
    for (bad) |w| try std.testing.expectError(error.BadPlan, decode(gpa, w, &ids));
    std.testing.refAllDecls(@This());
}

test "the shared verify op has a bounded wire image" {
    const gpa = std.testing.allocator;
    var words: std.ArrayList(i64) = .empty;
    defer words.deinit(gpa);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    for ([_]Batch.Format{ .mxfp4, .a8 }) |format| {
        try encode(gpa, .{ .batch_format = format }, &words);
        try std.testing.expectEqual(format, (try decode(gpa, words.items, &ids)).batch_format);
    }
    for ([_][]const i64{ &.{12}, &.{ 12, 2 }, &.{ 12, 1, 0 } }) |bad|
        try std.testing.expectError(error.BadPlan, decode(gpa, bad, &ids));
    var b: Batch = .{};
    for (0..4) |i| try b.add(i + 1, 9, &@as([8]u32, @splat(42)), true);
    try encode(gpa, .{ .batch = b }, &words);
    try std.testing.expectEqual(50, words.items.len);
    const call = try decode(gpa, words.items, &ids);
    try std.testing.expectEqualDeep(b, call.batch);
    words.items[words.items.len - 1] = -1;
    try std.testing.expectError(error.BadPlan, decode(gpa, words.items, &ids));
}

test "the shared FFN switch is part of rank identity even before admission" {
    var first = std.mem.zeroes(Identity);
    first.batch_ffn = 1;
    var second = first;
    try first.check(&second);
    second.batch_ffn = 0;
    try std.testing.expectError(error.RankIdentityMismatch, first.check(&second));
    try std.testing.expectError(error.RankIdentityMismatch, second.check(&first));
    first.batch_ffn = 0;
    try first.check(&second);
}
