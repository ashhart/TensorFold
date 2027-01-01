//! Muse-Glimmer ranks at --tp: their NCCL group, the identity every rank must share, and the other ranks' loop.
const std = @import("std");
const cuda = @import("cuda");
const sys = @import("sys");
const cfg_mod = @import("cuda_config.zig");
const fwd = @import("cuda_forward.zig");
const snap = @import("cuda_snapshot.zig");
const tp = @import("cuda_tp.zig");

const Sha = std.crypto.hash.sha2.Sha256;

/// The ranks' NCCL group as GLM opens it: rank 0's unique id over the liveness lines tp_watch.start opened.
pub fn group(io: std.Io, d: *const cuda.Driver, place: cfg_mod.Tp) !cuda.tp_group.Group {
    var lib = try cuda.nccl.Library.open();
    errdefer lib.close();
    try lib.requireSupportedVersion();
    var id: cuda.nccl.UniqueId = undefined;
    if (place.rank == 0) {
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        cuda.tp_watch.sendId(&id.internal);
    } else id.internal = try cuda.tp_watch.takeId(io);
    var comm: cuda.nccl.Comm = null;
    try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(place.world), id, @intCast(place.rank)), "ncclCommInitRank");
    errdefer _ = lib.api.ncclCommDestroy(comm);
    _ = try cuda.peer_fabric_nccl.verify(d, &lib, comm, place.rank, place.world);
    return .{ .lib = lib, .comm = comm, .rank = place.rank, .world = place.world };
}

/// What every rank must share: the checkpoint, the program, the settings that pick its sums and the serving shape.
pub const Identity = extern struct {
    config: [32]u8,
    weights: [32]u8,
    program: [32]u8,
    env: [32]u8,
    cvec: [32]u8,
    world: u32,
    quant: u32,
    capability: u32,
    sms: u32,
    context: u64,
    chunk_rows: u64,

    pub const Field = enum { config, weights, program, env, cvec, world, quant, capability, sms, context, chunk_rows };

    /// The first field in which `other` differs from `mine`, or null when they agree.
    pub fn differs(mine: *const Identity, other: *const Identity) ?Field {
        inline for (comptime std.enums.values(Field)) |f| {
            const a = @field(mine, @tagName(f));
            const b = @field(other, @tagName(f));
            const same = if (@TypeOf(a) == [32]u8) std.mem.eql(u8, &a, &b) else a == b;
            if (!same) return f;
        }
        return null;
    }

    pub fn digest(id: *const Identity) [32]u8 {
        var out: [32]u8 = undefined;
        Sha.hash(std.mem.asBytes(id), &out, .{});
        return out;
    }
};

/// This rank's identity: config files, sampled weight bytes, this program, TF_* settings and the control vector.
pub fn identity(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, cfg: *const cfg_mod.Config, world: u32, context: usize, chunk_rows: usize) !Identity {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var config = Sha.init(.{});
    for ([_][]const u8{ "config.json", "generation_config.json" }) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch |err| switch (err) {
            error.FileNotFound => "",
            else => return err,
        };
        config.update(bytes);
        config.update(&.{0});
    }
    const prog = try std.process.executablePathAlloc(io, a);
    return .{
        .config = config.finalResult(),
        .weights = try weightsDigest(a, io, dir),
        .program = try fileHash(a, io, prog),
        .env = try envDigest(a),
        .cvec = try cvecDigest(a, io),
        .world = world,
        .quant = @backingInt(cfg.quant),
        .capability = try ctx.capability(),
        .sms = @intCast(try ctx.attribute(.multiprocessor_count)),
        .context = context,
        .chunk_rows = chunk_rows,
    };
}

/// Every rank's identity gathered; any difference stops every rank, the log naming the rank and the field.
pub fn agree(io: std.Io, d: *const cuda.Driver, g: *cuda.tp_group.Group, s: cuda.Stream, mine: Identity) !void {
    var all: [tp.worlds[tp.worlds.len - 1]]Identity = undefined;
    try g.gather(Identity, d, s, mine, all[0..g.world]);
    for (all[0..g.world], 0..) |*other, r| if (mine.differs(other)) |f| {
        std.log.err("--tp: rank {d}'s {s} differs from rank {d}'s: every rank stops", .{ r, @tagName(f), g.rank });
        return error.RanksDisagree;
    };
    try cuda.tp_watch.ready(io, mine.digest());
}

fn fileHash(a: std.mem.Allocator, io: std.Io, path: []const u8) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var h = Sha.init(.{});
    const buf = try a.alloc(u8, 1 << 20);
    var at: u64 = 0;
    while (true) {
        const got = try file.readPositionalAll(io, buf, at);
        h.update(buf[0..got]);
        at += got;
        if (got < buf.len) break;
    }
    return h.finalResult();
}

/// Each safetensors file in name order: its size, header and 64 sampled 4 KiB blocks of tensor bytes.
fn weightsDigest(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![32]u8 {
    var names: std.ArrayList([]const u8) = .empty;
    var opened = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer opened.close(io);
    var it = opened.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".safetensors")) try names.append(a, try a.dupe(u8, e.name));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);
    var h = Sha.init(.{});
    var blk: [4096]u8 = undefined;
    for (names.items) |name| {
        h.update(name);
        const file = try std.Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ dir, name }), .{});
        defer file.close(io);
        const size = try file.length(io);
        h.update(std.mem.asBytes(&size));
        var head: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &head, 0) != 8) return error.InvalidShape;
        const n = std.mem.readInt(u64, &head, .little);
        if (n > 1 << 30 or 8 + n > size) return error.InvalidShape;
        const header = try a.alloc(u8, @intCast(n));
        if (try file.readPositionalAll(io, header, 8) != header.len) return error.InvalidShape;
        h.update(header);
        const start = 8 + n;
        if (size - start < blk.len) continue;
        for (0..64) |i| {
            const got = try file.readPositionalAll(io, &blk, start + @as(u64, i) * (size - start - blk.len) / 63);
            h.update(blk[0..got]);
        }
    }
    return h.finalResult();
}

/// Settings each host has its own value of: the rank key's path, NCCL's library and the GPU.
const host_own = [_][]const u8{ "TF_RANK_SECRET_FILE=", "TF_NCCL_LIB=", "TF_CUDA_DEVICE=" };

fn hostOwn(setting: []const u8) bool {
    for (host_own) |name| if (std.mem.startsWith(u8, setting, name)) return true;
    return false;
}

/// Each "NAME=value" here: libc's `environ`, or Windows's own block, its names in capitals as any case finds them.
fn environment(a: std.mem.Allocator) ![:null]const ?[*:0]const u8 {
    if (!sys.windows) return std.mem.span(std.c.environ);
    const map = try std.process.Environ.createMap(.{ .block = .global }, a);
    const block = try a.allocSentinel(?[*:0]const u8, map.count(), null);
    for (map.keys(), map.values(), block) |name, value, *entry| {
        const line = try std.fmt.allocPrintSentinel(a, "{s}={s}", .{ name, value }, 0);
        _ = std.ascii.upperString(line[0..name.len], name);
        entry.* = line;
    }
    return block;
}

/// Every other TF_* setting, sorted: one may change a kernel's sums.
fn envDigest(a: std.mem.Allocator) ![32]u8 {
    var h = Sha.init(.{});
    var names: [256][*:0]const u8 = undefined;
    var n: usize = 0;
    for (try environment(a)) |entry| {
        const e = entry.?;
        const s = std.mem.span(e);
        if (!std.mem.startsWith(u8, s, "TF_") or hostOwn(s)) continue;
        if (n == names.len) return error.TooManyTfSettings; // past the table a difference would go unseen
        names[n] = e;
        n += 1;
    }
    const kept = names[0..n];
    std.mem.sort([*:0]const u8, kept, {}, struct {
        fn less(_: void, x: [*:0]const u8, y: [*:0]const u8) bool {
            return std.mem.order(u8, std.mem.span(x), std.mem.span(y)) == .lt;
        }
    }.less);
    for (kept) |e| {
        h.update(std.mem.span(e));
        h.update(&.{0});
    }
    h.update(std.mem.asBytes(&n));
    return h.finalResult();
}

/// TF_MUSE_GLIMMER_CVEC's file bytes (the setting's text is in the TF_* digest), or nothing when unset.
fn cvecDigest(a: std.mem.Allocator, io: std.Io) ![32]u8 {
    const env = sys.environment;
    const path = (try env.path("TF_MUSE_GLIMMER_CVEC", env.rawText("TF_MUSE_GLIMMER_CVEC"))) orelse return @splat(0);
    if (path.len == 0) return @splat(0);
    return fileHash(a, io, path);
}

/// Another rank's loop: rank 0's steps on this rank's shard until it stops; between streams it sleeps on its line.
pub fn follow(l: *tp.Link, e: *fwd.Engine) !void {
    const gpa = e.gpa;
    var shards: std.AutoHashMapUnmanaged(u64, *snap.Snap) = .empty;
    defer {
        var it = shards.valueIterator();
        while (it.next()) |k| k.*.deinit(gpa);
        shards.deinit(gpa);
    }
    var chains: [tp.max_chains]fwd.Chain = undefined;
    cuda.tp_watch.sleep(l.io); // rank 0 starts with no stream: its first step wakes this rank
    while (true) {
        const step = try l.receive();
        const h = step.h;
        const drops = std.mem.bytesAsSlice(u64, step.payload[step.payload.len - @as(usize, h.drops) * 8 ..]);
        for (drops) |id| if (shards.fetchRemove(id)) |kv| kv.value.deinit(gpa);
        switch (std.enums.fromInt(tp.Op, h.op) orelse return error.TpBadStep) {
            .stop => {
                try l.ack(); // rank 0 waits for this before it frees the communicator
                return l.waiter.synchronize(l.s);
            },
            .idle => cuda.tp_watch.sleep(l.io),
            .forward => {
                if (h.chains == 0 or h.chains > chains.len) return error.TpBadStep;
                const wire_bytes = @as(usize, h.chains) * @sizeOf(tp.ChainWire);
                const ids_bytes = @as(usize, h.rows) * 4;
                if (wire_bytes + ids_bytes + @as(usize, h.drops) * 8 != step.payload.len) return error.TpBadStep;
                const wire = std.mem.bytesAsSlice(tp.ChainWire, step.payload[0..wire_bytes]);
                const ids = std.mem.bytesAsSlice(u32, @as([]align(4) const u8, @alignCast(step.payload[wire_bytes..][0..ids_bytes])));
                var at: usize = 0;
                for (wire, chains[0..wire.len]) |w, *c| {
                    if (at + w.len > ids.len) return error.TpBadStep;
                    c.* = .{ .slot = w.slot, .p0 = w.p0, .tokens = ids[at..][0..w.len] };
                    at += w.len;
                }
                const cs = chains[0..wire.len];
                e.prompt_pass = h.prompt != 0;
                defer e.prompt_pass = false;
                e.nv.tap_mask = h.tap_mask;
                defer e.nv.tap_mask = 0;
                try e.forwardChainsWithOptions(cs, h.emit_from, h.emit_count, .{
                    .write_taps = h.write_taps != 0,
                    .kv_only_final_layer = h.kv_only != 0,
                });
            },
            .snap_save => {
                const k = try snap.save(gpa, e.kv, null, e.s, h.slot, h.at, 0, .{ .token = 0, .nonfinite = false }, false, null);
                errdefer k.deinit(gpa);
                try shards.put(gpa, h.id, k);
            },
            .snap_restore => {
                const k = shards.get(h.id) orelse return error.TpUnknownSnapshot;
                try snap.restore(e.kv, null, e.s, h.slot, k, 0, null);
            },
        }
    }
}

test "tp identity: the key's path, NCCL's library and the GPU may differ between hosts; other settings may not" {
    for ([_][]const u8{ "TF_RANK_SECRET_FILE=/a", "TF_NCCL_LIB=/b/libnccl.so.2", "TF_CUDA_DEVICE=1" }) |s| try std.testing.expect(hostOwn(s));
    for ([_][]const u8{ "TF_QMMF_HALF_BELOW=32", "TF_NCCL_LIBRARY=/b", "TF_CUDA_PEER_RING=1" }) |s| try std.testing.expect(!hostOwn(s));
}

/// A setting as a test found it, unset until `restore`.
const Held = struct {
    name: [:0]const u8,
    value: ?[:0]const u8,

    fn take(a: std.mem.Allocator, name: [:0]const u8, now: ?[]const u8) !Held {
        const value = if (now) |raw| try a.dupeSentinel(u8, raw, 0) else null;
        try std.testing.expectEqual(@as(c_int, 0), sys.env.unsetenv(name));
        return .{ .name = name, .value = value };
    }

    fn restore(h: Held) void {
        _ = if (h.value) |value| sys.env.setenv(h.name, value, 1) else sys.env.unsetenv(h.name);
    }
};

test "tp identity: the settings digest reads every TF_* setting but the host's own, by any case of its name on Windows" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const With = struct {
        fn digest(al: std.mem.Allocator, name: [:0]const u8, value: [:0]const u8) ![32]u8 {
            try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv(name, value, 1));
            return envDigest(al);
        }
    };
    const half: Held = try .take(a, "TF_QMMF_HALF_BELOW", sys.environment.rawText("TF_QMMF_HALF_BELOW"));
    defer half.restore();
    const gpu: Held = try .take(a, "TF_CUDA_DEVICE", sys.environment.rawText("TF_CUDA_DEVICE"));
    defer gpu.restore();
    const none = try envDigest(a);
    const upper = try With.digest(a, "TF_QMMF_HALF_BELOW", "X");
    const lower = try With.digest(a, "TF_QMMF_HALF_BELOW", "x");
    try std.testing.expect(!std.mem.eql(u8, &none, &upper) and !std.mem.eql(u8, &none, &lower));
    try std.testing.expect(!std.mem.eql(u8, &upper, &lower));
    try std.testing.expectEqualSlices(u8, &lower, &try With.digest(a, "TF_CUDA_DEVICE", "1"));
    _ = sys.env.unsetenv("TF_QMMF_HALF_BELOW");
    _ = sys.env.unsetenv("TF_CUDA_DEVICE");
    // another case of a name is the same setting on Windows, and elsewhere one that nothing reads
    const same: *const [32]u8 = if (sys.windows) &lower else &none;
    defer _ = sys.env.unsetenv("tf_qmmf_half_below");
    try std.testing.expectEqualSlices(u8, same, &try With.digest(a, "tf_qmmf_half_below", "x"));
    defer _ = sys.env.unsetenv("tf_cuda_device");
    try std.testing.expectEqualSlices(u8, same, &try With.digest(a, "tf_cuda_device", "1"));
}

test "tp identity: equal identities agree, and the first differing field is named" {
    var a = std.mem.zeroes(Identity);
    a.world = 2;
    var b = a;
    try std.testing.expectEqual(@as(?Identity.Field, null), a.differs(&b));
    b.weights[7] = 1;
    try std.testing.expectEqual(@as(?Identity.Field, .weights), a.differs(&b));
    b = a;
    b.env[0] = 3;
    b.chunk_rows = 512;
    try std.testing.expectEqual(@as(?Identity.Field, .env), a.differs(&b));
    b = a;
    b.context = 8192;
    try std.testing.expectEqual(@as(?Identity.Field, .context), a.differs(&b));
    try std.testing.expect(!std.mem.eql(u8, &a.digest(), &b.digest()));
}
