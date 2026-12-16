//! Clef-2 decisions on two or four ranks (`--tp 2|4`): fabric's session, rank 0's record ids, the library's gathers.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const tp = @import("tp");
const sys = @import("sys");

pub const Options = struct { rank: u32, world: u32 = 2, master: []const u8 = "", master_port: u16 = 29551, device: u32 = 0 };

/// What every rank must share before they meet: the checkpoint's shape files, the server and the CUDA library.
pub const Identity = extern struct {
    config: [32]u8,
    index: [32]u8,
    head: [32]u8,
    program: [32]u8,
    library: [32]u8,
};

fn fileHash(a: std.mem.Allocator, io: std.Io, path: []const u8) ![32]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
    defer a.free(bytes);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

fn inDir(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![32]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return fileHash(a, io, path);
}

/// This rank's identity: the shard index names every weight file, so equal indexes and configs mean one checkpoint.
pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, library: []const u8) !Identity {
    const prog = try std.process.executablePathAlloc(io, a);
    defer a.free(prog);
    return .{
        .config = try inDir(a, io, dir, "config.json"),
        .index = try inDir(a, io, dir, "model.safetensors.index.json"),
        .head = try inDir(a, io, dir, "joint_head_config.json"),
        .program = try fileHash(a, io, prog),
        .library = try fileHash(a, io, library),
    };
}

/// The library's gather: every rank's part r (`parts[r]`, `bytes[r]`; its own already in place) whole on every rank.
pub const Gather = *const fn (?*anyopaque, [*]const ?*anyopaque, [*]const u64, ?*anyopaque) callconv(.c) c_int;

pub const Ranks = if (builtin.os.tag == .linux) LinuxRanks else StubRanks;

const StubRanks = struct {
    rank: u32 = 0,
    pub fn open(_: std.mem.Allocator, _: *const cuda.Driver, _: Options, _: Identity) !*StubRanks {
        return error.Clef2RanksNeedLinux;
    }
    pub fn close(_: *StubRanks) void {}
    pub fn send(_: *StubRanks, _: []const u32) !void {
        return error.Clef2RanksNeedLinux;
    }
    pub fn next(_: *StubRanks) !?[]const u32 {
        return error.Clef2RanksNeedLinux;
    }
    pub fn gather(_: ?*anyopaque, _: [*]const ?*anyopaque, _: [*]const u64, _: ?*anyopaque) callconv(.c) c_int {
        return -1;
    }
};

const LinuxRanks = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    world: u32,
    inner: tp.Session,
    words: std.ArrayList(i64) = .empty,
    ids: std.ArrayList(u32) = .empty,

    /// Rank 0 listens on `master` (`--master`, else TF_TP_MASTER); the session's bootstrap proves the rank key.
    pub fn open(gpa: std.mem.Allocator, d: *const cuda.Driver, o: Options, mine: Identity) !*LinuxRanks {
        if (o.world != 2 and o.world != 4) return error.BadWorld;
        if (o.rank >= o.world) return error.BadRank;
        var cfg = try tp.Config.fromEnvFor(o.world, o.rank);
        cfg.device = o.device;
        if (o.master.len > 0) cfg.master = o.master;
        if (sys.environment.rawText("TF_TP_PORT") == null) {
            cfg.port = o.master_port;
            if (sys.environment.rawText("TF_TP_PLAN_PORT") == null) cfg.link_port = o.master_port +| 7;
        }
        const s = try gpa.create(LinuxRanks);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .rank = o.rank, .world = o.world, .inner = undefined };
        // NCCL carries the gathers: they are hundreds of KiB to hundreds of MiB, past the mailbox and RoCE sizes
        try s.inner.open(d, cfg, "");
        errdefer s.inner.close();
        try s.verify(d, mine);
        std.log.info("Clef-2: rank {d} of {d} up, experts, attention and gated-delta heads split", .{ o.rank, o.world });
        return s;
    }

    /// Rank 0 first tells the other ranks to stop, ahead of its hang-up, so they end without fail-fast's exit.
    pub fn close(s: *LinuxRanks) void {
        if (s.rank == 0) {
            s.inner.plan.send(&.{0}) catch {};
            s.inner.announceStop();
        }
        s.inner.close();
        s.words.deinit(s.gpa);
        s.ids.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    fn verify(s: *LinuxRanks, d: *const cuda.Driver, mine: Identity) !void {
        const sz = @sizeOf(Identity);
        var stream = try cuda.Stream.init(d, true);
        defer stream.deinit();
        var dev = try cuda.DeviceBuffer.alloc(d, (1 + s.world) * sz);
        defer dev.free();
        try dev.uploadAsync(0, std.mem.asBytes(&mine), stream.handle);
        const c = s.inner.comm();
        try c.allGather(dev.ptr, dev.ptr + sz, sz, .u8, stream.handle);
        try stream.synchronize();
        try c.check();
        var all: [4]Identity = undefined;
        try dev.download(sz, std.mem.sliceAsBytes(all[0..s.world]));
        for (all[0..s.world]) |x| if (!std.mem.eql(u8, std.mem.asBytes(&mine), std.mem.asBytes(&x))) return error.Clef2RankIdentityMismatch;
    }

    /// Rank 0: a record's ids, sent before its own forward starts (words: 1, then the ids).
    pub fn send(s: *LinuxRanks, ids: []const u32) !void {
        s.words.clearRetainingCapacity();
        try s.words.ensureTotalCapacity(s.gpa, ids.len + 1);
        s.words.appendAssumeCapacity(1);
        for (ids) |t| s.words.appendAssumeCapacity(t);
        try s.inner.plan.send(s.words.items);
    }

    /// Ranks past 0: the next record's ids, or null once rank 0 stops (or hangs up).
    pub fn next(s: *LinuxRanks) !?[]const u32 {
        const msg = s.inner.plan.recvGrow(s.gpa, &s.words) catch |e| switch (e) {
            error.PeerClosed => return null,
            else => return e,
        };
        if (msg.len == 0) return error.Clef2BadPlan;
        if (msg[0] == 0 and msg.len == 1) return null;
        if (msg[0] != 1 or msg.len < 2 or msg.len > 8193) return error.Clef2BadPlan;
        s.ids.clearRetainingCapacity();
        try s.ids.ensureTotalCapacity(s.gpa, msg.len - 1);
        for (msg[1..]) |x| s.ids.appendAssumeCapacity(std.math.cast(u32, x) orelse return error.Clef2BadPlan);
        return s.ids.items;
    }

    /// One NCCL group: two ranks send and receive; more broadcast each part from its rank (a ring all-gather of parts).
    pub fn gather(ctx: ?*anyopaque, parts: [*]const ?*anyopaque, bytes: [*]const u64, stream: ?*anyopaque) callconv(.c) c_int {
        const s: *LinuxRanks = @ptrCast(@alignCast(ctx orelse return -1));
        const n = &s.inner.nccl;
        const api = n.lib.api;
        const st: cuda.abi.Stream = @ptrCast(stream);
        const at = struct {
            fn ptr(p: ?*anyopaque) cuda.abi.DevicePtr {
                return @intFromPtr(p);
            }
        }.ptr;
        n.lib.check(api.ncclGroupStart(), "ncclGroupStart") catch return -1;
        var status: c_int = 0;
        if (s.world == 2) {
            const peer: u32 = 1 - s.rank;
            if (bytes[s.rank] > 0 and status == 0) status = api.ncclSend(at(parts[s.rank]), @intCast(bytes[s.rank]), .u8, @intCast(peer), n.comm, st);
            if (bytes[peer] > 0 and status == 0) status = api.ncclRecv(at(parts[peer]), @intCast(bytes[peer]), .u8, @intCast(peer), n.comm, st);
        } else {
            for (0..s.world) |r| {
                if (bytes[r] == 0 or status != 0) continue;
                status = api.ncclBroadcast(at(parts[r]), at(parts[r]), @intCast(bytes[r]), .u8, @intCast(r), n.comm, st);
            }
        }
        const e = api.ncclGroupEnd();
        n.lib.check(status, "ncclSend/ncclRecv/ncclBroadcast") catch return -1;
        n.lib.check(e, "ncclGroupEnd") catch return -1;
        return 0;
    }
};

test "Clef-2 rank identity is plain bytes both ranks compare" {
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(Identity));
}
