//! Clef-2 decisions on two or four ranks (`--tp 2|4`): fabric's session, rank 0's record ids, the library's gathers.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const tp = @import("tp");
const sys = @import("sys");
const shardName = @import("checkpoint_config").index.shardName;

pub const Options = struct { rank: u32, world: u32 = 2, master: []const u8 = "", master_port: u16 = 29551, device: u32 = 0 };

/// What every rank must share before they meet: the checkpoint, the server, the CUDA library and the split's mode.
pub const Identity = extern struct {
    config: [32]u8,
    index: [32]u8,
    head: [32]u8,
    program: [32]u8,
    library: [32]u8,
    /// Each weight file's size, header and sampled tensor bytes (`weightsDigest`), so equal names hold equal weights.
    weights: [32]u8,
    /// Versions and GPU that pick each rank's GEMM kernels, so its rounding, routing and gather sizes.
    env: Environment,
    /// The settings that choose the exchanges and their byte counts: the fast tier's bits (`fastBits`) and --tp.
    fast: u32,
    world: u32,

    const Field = enum { config, index, head, program, library, weights, runtime, driver, cublas, cublaslt, compute, sms, l2, device, fast, world };

    /// The first field in which `other` differs from this rank's, or null when they agree.
    fn differs(mine: *const Identity, other: *const Identity) ?Field {
        const hashes = [_]struct { Field, *const [32]u8, *const [32]u8 }{
            .{ .config, &mine.config, &other.config },    .{ .index, &mine.index, &other.index },
            .{ .head, &mine.head, &other.head },          .{ .program, &mine.program, &other.program },
            .{ .library, &mine.library, &other.library }, .{ .weights, &mine.weights, &other.weights },
        };
        for (hashes) |h| if (!std.mem.eql(u8, h[1], h[2])) return h[0];
        const a = &mine.env;
        const b = &other.env;
        const ints = [_]struct { Field, c_int, c_int }{
            .{ .runtime, a.runtime, b.runtime },                             .{ .driver, a.driver, b.driver },
            .{ .cublas, a.cublas, b.cublas },                                .{ .cublaslt, a.cublaslt, b.cublaslt },
            .{ .compute, a.major * 100 + a.minor, b.major * 100 + b.minor }, .{ .sms, a.sms, b.sms },
            .{ .l2, a.l2, b.l2 },
        };
        for (ints) |x| if (x[1] != x[2]) return x[0];
        if (!std.mem.eql(u8, &a.device, &b.device)) return .device;
        if (mine.fast != other.fast) return .fast;
        if (mine.world != other.world) return .world;
        return null;
    }

    /// This rank's value of `f` for the refusal's log line: a hash's first bytes, a number, or the GPU's name.
    fn show(id: *const Identity, f: Field, buf: []u8) []const u8 {
        const e = &id.env;
        const hash: ?*const [32]u8 = switch (f) {
            .config => &id.config,
            .index => &id.index,
            .head => &id.head,
            .program => &id.program,
            .library => &id.library,
            .weights => &id.weights,
            else => null,
        };
        if (hash) |h| return std.fmt.bufPrint(buf, "{s}...", .{&std.fmt.bytesToHex(h[0..6].*, .lower)}) catch "?";
        const n: i64 = switch (f) {
            .runtime => e.runtime,
            .driver => e.driver,
            .cublas => e.cublas,
            .cublaslt => e.cublaslt,
            .compute => e.major * 10 + e.minor,
            .sms => e.sms,
            .l2 => e.l2,
            .fast => return std.fmt.bufPrint(buf, "{x}", .{id.fast}) catch "?",
            .world => id.world,
            else => return std.mem.sliceTo(&e.device, 0),
        };
        return std.fmt.bufPrint(buf, "{d}", .{n}) catch "?";
    }
};

const Environment = @import("clef_precision.zig").Environment;

/// The first rank whose identity differs from `mine` and the first field it differs in; null when all agree.
pub fn disagreement(all: []const Identity, mine: *const Identity) ?struct { rank: usize, field: Identity.Field } {
    for (all, 0..) |*x, r| if (mine.differs(x)) |f| return .{ .rank = r, .field = f };
    return null;
}

/// Blocks of each weight file's tensor bytes the digest reads, spread from its first byte to its last (as HIP's group).
const samples = 64;
const block = 4096;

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

/// This rank's identity: the checkpoint's files and sampled weights, this program and library, and the split's mode.
pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, head_weights: []const u8, library: []const u8, env: Environment, fast: u32, world: u32) !Identity {
    const prog = try std.process.executablePathAlloc(io, a);
    defer a.free(prog);
    return .{
        .config = try inDir(a, io, dir, "config.json"),
        .index = try inDir(a, io, dir, "model.safetensors.index.json"),
        .head = try inDir(a, io, dir, "joint_head_config.json"),
        .program = try fileHash(a, io, prog),
        .library = try fileHash(a, io, library),
        .weights = try weightsDigest(a, io, dir, head_weights),
        .env = env,
        .fast = fast,
        .world = world,
    };
}

/// Every weight file the index names, in name order, then the joint head's: about 256 KiB read a file, not ~60 GB.
pub fn weightsDigest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, head_weights: []const u8) ![32]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, try std.Io.Dir.cwd().readFileAlloc(io, index, a, .limited(1 << 26)), .{});
    const map = if (root == .object) root.object.get("weight_map") orelse return error.Clef2BadIndex else return error.Clef2BadIndex;
    if (map != .object) return error.Clef2BadIndex;
    var names: std.ArrayList([]const u8) = .empty;
    for (map.object.values()) |v| if (v == .string and shardName(v.string)) try names.append(a, v.string) else return error.Clef2BadIndex;
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (names.items, 0..) |name, i| {
        if (i > 0 and std.mem.eql(u8, name, names.items[i - 1])) continue;
        try fileDigest(a, io, try std.fs.path.join(a, &.{ dir, name }), &h);
    }
    try fileDigest(a, io, try std.fs.path.join(a, &.{ dir, head_weights }), &h);
    return h.finalResult();
}

/// A safetensors file's size, its header, and `samples` blocks of its tensor bytes (all of them when they are fewer).
fn fileDigest(a: std.mem.Allocator, io: std.Io, path: []const u8, h: *std.crypto.hash.sha2.Sha256) !void {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = try file.length(io);
    var head: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &head, 0) != 8) return error.Clef2BadWeights;
    const n = std.mem.readInt(u64, &head, .little);
    if (n > 1 << 30 or 8 + n > size) return error.Clef2BadWeights;
    h.update(std.mem.asBytes(&size));
    const header = try a.alloc(u8, @intCast(n));
    if (try file.readPositionalAll(io, header, 8) != header.len) return error.Clef2BadWeights;
    h.update(header);
    const start = 8 + n;
    const span = size - start;
    var buf: [block]u8 = undefined;
    if (span <= samples * block) {
        var at = start;
        while (at < size) {
            const got = try file.readPositionalAll(io, buf[0..@intCast(@min(block, size - at))], at);
            if (got == 0) return error.Clef2BadWeights;
            h.update(buf[0..got]);
            at += got;
        }
        return;
    }
    for (0..samples) |i| {
        if (try file.readPositionalAll(io, &buf, start + @as(u64, i) * (span - block) / (samples - 1)) != block) return error.Clef2BadWeights;
        h.update(&buf);
    }
}

/// Exchanges by op: 0 gathers, 1 all-gathers, 2/3 reduce-scatter FP32/BF16, 4 groups all-gathers, 5 all-reduces BF16.
pub const Gather = *const fn (?*anyopaque, c_int, [*]const ?*anyopaque, [*]const u64, ?*anyopaque) callconv(.c) c_int;

pub const Ranks = if (builtin.os.tag == .linux) LinuxRanks else StubRanks;

/// Every `every_ns`, `t.check()` until `quiet`; its error goes to `t.die`, but an abort means a rank is already ending.
fn watch(t: anytype, quiet: *const std.atomic.Value(bool), every_ns: u64) void {
    const nap: u64 = @min(every_ns, 20 * std.time.ns_per_ms);
    while (true) {
        var waited: u64 = 0;
        while (waited < every_ns) : (waited += nap) {
            if (quiet.load(.acquire)) return;
            tp.sock.sleepNs(nap);
        }
        if (quiet.load(.acquire)) return;
        t.check() catch |e| {
            const err: anyerror = e;
            if (err != error.Aborted) t.die(err);
            return;
        };
    }
}

const StubRanks = struct {
    rank: u32 = 0,
    world: u32 = 1,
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
    pub fn fail(_: *StubRanks, _: []const u8, err: anyerror) anyerror {
        return err;
    }
    pub fn ending(_: *StubRanks) bool {
        return false;
    }
    pub fn gather(_: ?*anyopaque, _: c_int, _: [*]const ?*anyopaque, _: [*]const u64, _: ?*anyopaque) callconv(.c) c_int {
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
    watcher: ?std.Thread = null, // `watch`, from the handshake on; `quiet` stops it before a clean stop lets go
    quiet: std.atomic.Value(bool) = .init(false),
    /// ncclReduceScatter, from the session's NCCL library (the fast tier's token split sums partial rows with it).
    reduce_scatter: ?ReduceScatter = null,

    const ReduceScatter = *const fn (cuda.abi.DevicePtr, cuda.abi.DevicePtr, usize, cuda.nccl.DataType, cuda.nccl.RedOp, cuda.nccl.Comm, cuda.abi.Stream) callconv(.c) cuda.nccl.Result;

    /// Rank 0 listens on `master` (`--master`, else TF_TP_MASTER); the session's bootstrap proves the rank key.
    pub fn open(gpa: std.mem.Allocator, d: *const cuda.Driver, o: Options, mine: Identity) !*LinuxRanks {
        if (o.world != 2 and o.world != 4) return error.BadWorld;
        if (o.rank >= o.world) return error.BadRank;
        var cfg = try tp.Config.fromEnvFor(o.world, o.rank);
        // Fail-fast carries a rank's failure to every rank (`fail`); without it a peer could wait in a gather forever.
        if (!cfg.failfast) return error.Clef2RanksNeedFailFast;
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
        var nccl_lib = s.inner.nccl.lib.lib; // a copy of the handle: lookup only reads the symbol table
        s.reduce_scatter = nccl_lib.lookup(ReduceScatter, "ncclReduceScatter");
        s.watcher = try std.Thread.spawn(.{}, watchRanks, .{s});
        std.log.info("Clef-2: rank {d} of {d} up, experts, attention and gated-delta heads split", .{ o.rank, o.world });
        return s;
    }

    /// Rank 0 first tells the other ranks to stop, ahead of its hang-up, so they end without fail-fast's exit.
    pub fn close(s: *LinuxRanks) void {
        s.quiet.store(true, .release);
        if (s.watcher) |t| t.join();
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
        if (disagreement(all[0..s.world], &mine)) |odd| {
            var theirs: [80]u8 = undefined;
            var ours: [80]u8 = undefined;
            const f = odd.field;
            std.log.err("Clef-2: rank {d}'s {t} differs from rank {d}'s ({s} vs {s}); every rank refuses", .{ odd.rank, f, s.rank, all[odd.rank].show(f, &theirs), mine.show(f, &ours) });
            return error.Clef2RankIdentityMismatch;
        }
    }

    /// A rank-local failure inside the split: every rank goes down (fail-fast's exit), so none waits in an exchange.
    pub fn fail(s: *LinuxRanks, where: []const u8, err: anyerror) anyerror {
        std.log.err("Clef-2 rank {d}: {s} failed ({t}); ending every rank", .{ s.rank, where, err });
        s.inner.fatal(where, err);
        return err;
    }

    /// Fail-fast is ending this rank: its abort may have released a stuck exchange early, so no result may leave.
    pub fn ending(s: *LinuxRanks) bool {
        if (s.inner.fate) |*f| if (f.dead.load(.acquire)) return true;
        return s.inner.nccl.aborted.load(.acquire);
    }

    /// A link that fails only asynchronously leaves every rank in a sync with no NCCL call to fail: this ends them.
    fn watchRanks(s: *LinuxRanks) void {
        watch(Probe{ .s = s }, &s.quiet, std.time.ns_per_s);
    }

    const Probe = struct {
        s: *LinuxRanks,
        fn check(p: Probe) !void {
            if (p.s.ending()) return error.Aborted; // the communicator may be gone: another path owns the failure
            return p.s.inner.comm().check(); // ncclCommGetAsyncError, safe beside the serving thread's calls
        }
        fn die(p: Probe, err: anyerror) void {
            if (p.s.quiet.load(.acquire) or p.s.ending()) return;
            if (p.s.inner.fate) |*f| if (f.closing.load(.acquire)) return; // rank 0 announced a clean stop
            std.log.err("Clef-2 rank {d}: NCCL reports an asynchronous error ({t}); ending every rank", .{ p.s.rank, err });
            p.s.inner.fatal("NCCL (an asynchronous error)", err);
        }
    };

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
            error.PeerClosed => {
                s.quiet.store(true, .release);
                return null;
            },
            else => return e,
        };
        if (msg.len == 0) return error.Clef2BadPlan;
        if (msg[0] == 0 and msg.len == 1) {
            s.quiet.store(true, .release); // rank 0 stops: its hang-up is no failure
            return null;
        }
        if (msg[0] != 1 or msg.len < 2 or msg.len > 8193) return error.Clef2BadPlan;
        s.ids.clearRetainingCapacity();
        try s.ids.ensureTotalCapacity(s.gpa, msg.len - 1);
        for (msg[1..]) |x| s.ids.appendAssumeCapacity(std.math.cast(u32, x) orelse return error.Clef2BadPlan);
        return s.ids.items;
    }

    /// One NCCL call or group: parts go by send/recv (two ranks) or a broadcast from each rank (a ring all-gather).
    pub fn gather(ctx: ?*anyopaque, op: c_int, parts: [*]const ?*anyopaque, bytes: [*]const u64, stream: ?*anyopaque) callconv(.c) c_int {
        const s: *LinuxRanks = @ptrCast(@alignCast(ctx orelse return -1));
        if (s.ending()) return -1; // an aborted communicator is gone
        const n = &s.inner.nccl;
        const api = n.lib.api;
        const st: cuda.abi.Stream = @ptrCast(stream);
        const at = struct {
            fn ptr(p: ?*anyopaque) cuda.abi.DevicePtr {
                return @intFromPtr(p);
            }
        }.ptr;
        switch (op) {
            1 => {
                const base = at(parts[0]);
                const own = base + @as(cuda.abi.DevicePtr, s.rank) * bytes[0];
                n.lib.check(api.ncclAllGather(own, base, @intCast(bytes[0]), .u8, n.comm, st), "ncclAllGather") catch return -1;
                return 0;
            },
            2, 3 => {
                const f = s.reduce_scatter orelse return -1;
                const t: cuda.nccl.DataType = if (op == 2) .f32 else .bf16;
                n.lib.check(f(at(parts[0]), at(parts[1]), @intCast(bytes[0]), t, .sum, n.comm, st), "ncclReduceScatter") catch return -1;
                return 0;
            },
            5 => {
                n.lib.check(api.ncclAllReduce(at(parts[0]), at(parts[0]), @intCast(bytes[0]), .bf16, .sum, n.comm, st), "ncclAllReduce") catch return -1;
                return 0;
            },
            4 => {
                n.lib.check(api.ncclGroupStart(), "ncclGroupStart") catch return -1;
                var status: c_int = 0;
                for (0..4) |i| {
                    if (bytes[i] == 0 or status != 0) continue;
                    const base = at(parts[i]);
                    status = api.ncclAllGather(base + @as(cuda.abi.DevicePtr, s.rank) * bytes[i], base, @intCast(bytes[i]), .u8, n.comm, st);
                }
                const e = api.ncclGroupEnd();
                n.lib.check(status, "ncclAllGather") catch return -1;
                n.lib.check(e, "ncclGroupEnd") catch return -1;
                return 0;
            },
            0 => {},
            else => return -1,
        }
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

test "Clef-2 rank identity is plain bytes the ranks compare, naming the first field that differs" {
    try std.testing.expectEqual(@as(usize, 296), @sizeOf(Identity));
    const zero: [32]u8 = @splat(0);
    var gpu: Environment = .{ .runtime = 13000, .driver = 13000, .cublas = 130000, .major = 12, .minor = 1, .sms = 48 };
    @memcpy(gpu.device[0..8], "NVIDIA G");
    const mine: Identity = .{ .config = zero, .index = zero, .head = zero, .program = zero, .library = zero, .weights = zero, .env = gpu, .fast = 79, .world = 4 };
    try std.testing.expectEqual(@as(?Identity.Field, null), mine.differs(&mine));
    var other = mine;
    other.fast = 15 | 32;
    try std.testing.expectEqual(@as(?Identity.Field, .fast), mine.differs(&other));
    other = mine;
    other.world = 2;
    try std.testing.expectEqual(@as(?Identity.Field, .world), mine.differs(&other));
    other = mine;
    other.weights[31] = 1;
    other.world = 2;
    try std.testing.expectEqual(@as(?Identity.Field, .weights), mine.differs(&other));
    other = mine;
    other.env.driver += 10;
    other.fast = 15;
    try std.testing.expectEqual(@as(?Identity.Field, .driver), mine.differs(&other));
    other = mine;
    other.env.minor = 0;
    try std.testing.expectEqual(@as(?Identity.Field, .compute), mine.differs(&other));
    other = mine;
    other.env.device[7] = 'X';
    try std.testing.expectEqual(@as(?Identity.Field, .device), mine.differs(&other));
    var buf: [80]u8 = undefined;
    try std.testing.expectEqualStrings("4f", mine.show(.fast, &buf));
    try std.testing.expectEqualStrings("121", mine.show(.compute, &buf));
    try std.testing.expectEqualStrings("NVIDIA G", mine.show(.device, &buf));
    try std.testing.expectEqualStrings("000000000000...", mine.show(.weights, &buf));
}

test "Clef-2 weight digest follows the sampled bytes of each weight file and of the joint head" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const index = "{\"weight_map\":{\"a\":\"m1.safetensors\",\"b\":\"m1.safetensors\",\"c\":\"m0.safetensors\"}}";
    const big = try gpa.alloc(u8, 2 * samples * block);
    defer gpa.free(big);
    for (big, 0..) |*b, i| b.* = @truncate(i *% 7);
    var digests: [4][32]u8 = undefined;
    for (&digests, 0..) |*d, round| {
        if (round == 2) big[big.len - 1] +%= 1;
        if (round == 3) big[1000] +%= 1;
        for ([_][]const u8{ "m0.safetensors", "m1.safetensors", "head.safetensors" }) |name| {
            var file: std.ArrayList(u8) = .empty;
            defer file.deinit(gpa);
            const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
            var len: [8]u8 = undefined;
            std.mem.writeInt(u64, &len, header.len, .little);
            try file.appendSlice(gpa, &len);
            try file.appendSlice(gpa, header);
            try file.appendSlice(gpa, if (std.mem.eql(u8, name, "head.safetensors")) big else "x");
            try tmp.dir.writeFile(io, .{ .sub_path = name, .data = file.items });
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
        const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer gpa.free(dir);
        d.* = try weightsDigest(gpa, io, dir, "head.safetensors");
    }
    try std.testing.expectEqualSlices(u8, &digests[0], &digests[1]);
    try std.testing.expect(!std.mem.eql(u8, &digests[0], &digests[2]));
    try std.testing.expect(!std.mem.eql(u8, &digests[2], &digests[3]));
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir);
    for ([_][]const u8{ "../m0.safetensors", "/etc/passwd" }) |name| { // shard names outside the folder are never read
        const bad = try std.fmt.allocPrint(gpa, "{{\"weight_map\":{{\"a\":\"{s}\"}}}}", .{name});
        defer gpa.free(bad);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = bad });
        try std.testing.expectError(error.Clef2BadIndex, weightsDigest(gpa, io, dir, "head.safetensors"));
    }
}

test "Clef-2 ranks refuse to meet on every rank when one rank's fast tier, --tp, weights, versions or GPU differ" {
    const zero: [32]u8 = @splat(0);
    var gpu: Environment = .{ .runtime = 13000, .driver = 13000, .cublas = 130000, .cublaslt = 130000, .major = 12, .minor = 1, .sms = 48, .l2 = 24 << 20 };
    @memcpy(gpu.device[0..10], "NVIDIA GB1");
    const one: Identity = .{ .config = zero, .index = zero, .head = zero, .program = zero, .library = zero, .weights = zero, .env = gpu, .fast = 0x0f, .world = 4 };
    var ranks: [4]Identity = @splat(one);
    for (&ranks) |*mine| try std.testing.expect(disagreement(&ranks, mine) == null);
    const refused = struct {
        // Rank 2 differs: it names rank 0, every other rank names rank 2, and all name the same field.
        fn on(all: *const [4]Identity, field: Identity.Field) !void {
            for (all, 0..) |*mine, r| {
                const d = disagreement(all, mine) orelse return error.TestExpectedRefusal;
                try std.testing.expectEqual(field, d.field);
                try std.testing.expectEqual(@as(usize, if (r == 2) 0 else 2), d.rank);
            }
        }
    }.on;
    ranks[2].fast |= 64;
    try refused(&ranks, .fast);
    ranks[2] = one;
    ranks[2].fast = 0;
    try refused(&ranks, .fast);
    ranks[2] = one;
    ranks[2].world = 2;
    try refused(&ranks, .world);
    ranks[2] = one;
    ranks[2].weights[5] = 1;
    try refused(&ranks, .weights);
    ranks[2] = one;
    ranks[2].env.runtime += 10;
    try refused(&ranks, .runtime);
    ranks[2] = one;
    ranks[2].env.driver += 10;
    try refused(&ranks, .driver);
    ranks[2] = one;
    ranks[2].env.cublas += 1;
    try refused(&ranks, .cublas);
    ranks[2] = one;
    ranks[2].env.cublaslt += 1;
    try refused(&ranks, .cublaslt);
    ranks[2] = one;
    ranks[2].env.minor = 0;
    try refused(&ranks, .compute);
    ranks[2] = one;
    ranks[2].env.sms = 20;
    try refused(&ranks, .sms);
    ranks[2] = one;
    ranks[2].env.l2 = 16 << 20;
    try refused(&ranks, .l2);
    ranks[2] = one;
    ranks[2].env.device[9] = '0';
    try refused(&ranks, .device);
}

test "Clef-2's NCCL watchdog ends the ranks on an asynchronous error, never on an abort, and stops when quieted" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const Fake = struct {
        polls: *u32,
        fails_at: u32,
        fails_with: anyerror,
        died: *?anyerror,
        fn check(f: @This()) !void {
            f.polls.* += 1;
            if (f.polls.* == f.fails_at) return f.fails_with;
        }
        fn die(f: @This(), err: anyerror) void {
            f.died.* = err;
        }
    };
    var quiet: std.atomic.Value(bool) = .init(false);
    var polls: u32 = 0;
    var died: ?anyerror = null;
    watch(Fake{ .polls = &polls, .fails_at = 3, .fails_with = error.PeerFailed, .died = &died }, &quiet, std.time.ns_per_ms);
    try std.testing.expectEqual(@as(u32, 3), polls);
    try std.testing.expectEqual(@as(?anyerror, error.PeerFailed), died);
    polls = 0;
    died = null;
    watch(Fake{ .polls = &polls, .fails_at = 2, .fails_with = error.Aborted, .died = &died }, &quiet, std.time.ns_per_ms);
    try std.testing.expectEqual(@as(u32, 2), polls);
    try std.testing.expectEqual(@as(?anyerror, null), died);
    polls = 0;
    const Quiet = struct {
        fn later(q: *std.atomic.Value(bool)) void {
            tp.sock.sleepNs(30 * std.time.ns_per_ms);
            q.store(true, .release);
        }
    };
    const t = try std.Thread.spawn(.{}, Quiet.later, .{&quiet});
    watch(Fake{ .polls = &polls, .fails_at = 0, .fails_with = error.PeerFailed, .died = &died }, &quiet, std.time.ns_per_ms);
    t.join();
    try std.testing.expectEqual(@as(?anyerror, null), died);
    polls = 0;
    watch(Fake{ .polls = &polls, .fails_at = 1, .fails_with = error.PeerFailed, .died = &died }, &quiet, std.time.ns_per_ms);
    try std.testing.expectEqual(@as(u32, 0), polls);
}
