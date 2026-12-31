// NemoChonk CUDA --learn: kept prompt states written as `.tfsnap` files, read back only when every check passes.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const lane = @import("tfsnap_lane.zig");
const snapshot = @import("snapshot.zig");
const state_mod = @import("state.zig");
const tp_identity = @import("tp_identity.zig");

const hib = core.agent_hibernate;
const ls = hib.lane_snapshot;
const A = std.mem.Allocator;
const Snap = snapshot.Snap;
const VTable = api.prompt_cache.Snapshots.VTable;

/// Why `--learn` cannot serve with these options (null: it can, or it was not asked for).
pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.learn == null) return null;
    if (o.confidential) return "NemoChonk CUDA: --learn writes prompt-cache states to disk and is refused under --confidential";
    if (o.tp != 1 or o.rank != 0) return "NemoChonk CUDA: --learn serves one rank (--tp 1 --rank 0)";
    if (o.drafts and o.drafter != null) return "NemoChonk CUDA: --learn keeps no DFlash2 drafter state; serve without --drafter";
    if (o.prompt_cache_gib) |g| if (g == 0) return "NemoChonk CUDA: --learn writes prompt-cache states; serve with a prompt cache";
    return null;
}

/// Where learned files live and what each must match: this checkpoint and build, and this lane layout.
pub const Disk = struct {
    io: std.Io,
    gpa: A,
    geometry: lane.Geometry,
    model_digest: [32]u8,

    /// A learned state's file: `<dir>/<key>.bin`, the name the learned-directory sweeps and reclaim expect.
    pub fn path(buf: []u8, dir: []const u8, key: u64) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{x:0>16}.bin", .{ dir, key });
    }

    /// `snap` frozen and verified, then written through `<file>.part` renamed into place.
    pub fn write(d: *const Disk, snap: *const Snap, dir: []const u8, key: u64) !void {
        var arena = std.heap.ArenaAllocator.init(d.gpa);
        defer arena.deinit();
        const state = try lane.stateOfSnap(arena.allocator(), d.geometry, snap, d.model_digest, .{ .key = key });
        var frozen = try ls.exportState(d.gpa, state, .cuda_bf16, .bf16, d.geometry.contract());
        defer frozen.deinit();
        var buf: [1100]u8 = undefined;
        const file = try path(&buf, dir, key);
        var tmp_buf: [1100]u8 = undefined;
        const tmp = try std.fmt.bufPrint(&tmp_buf, "{s}.part", .{file});
        const cwd = std.Io.Dir.cwd();
        errdefer cwd.deleteFile(d.io, tmp) catch {};
        {
            const perms: std.Io.File.Permissions = if (@hasDecl(std.Io.File.Permissions, "fromMode")) .fromMode(0o600) else .default_file;
            const f = try cwd.createFile(d.io, tmp, .{ .truncate = true, .permissions = perms });
            defer f.close(d.io);
            try f.writeStreamingAll(d.io, frozen.bytes);
            try f.sync(d.io);
        }
        try std.Io.Dir.rename(cwd, tmp, cwd, file, d.io);
    }

    /// Learned state `key` of `at` tokens as a new `Snap` (allocated in `gpa`), refused on any mismatch.
    pub fn read(d: *const Disk, dir: []const u8, key: u64, at: u32) !*Snap {
        var buf: [1100]u8 = undefined;
        const file = try path(&buf, dir, key);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(d.io, file, d.gpa, .limited(hib.format.max_snapshot_bytes));
        defer d.gpa.free(bytes);
        const g = d.geometry;
        var thawed = try ls.thawChecked(d.gpa, bytes, .cuda_bf16, .bf16, g.shape(), d.model_digest, g.contract());
        defer thawed.deinit();
        if (thawed.header.seq_len != at) return error.LearnedPositionMismatch;
        const view = thawed.view();
        return lane.snapOfState(d.gpa, g, &view, key);
    }
};

/// The identity a learned directory is named by: the model digest and the lane contract together.
pub fn identity(model: [32]u8, contract: [32]u8) u64 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold-nemochonk-cuda-learned-v1\n");
    h.update(&model);
    h.update(&contract);
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.mem.readInt(u64, out[0..8], .little);
}

fn gibBytes(g: f64) u64 {
    return @intFromFloat(@max(0.0, g) * @as(f64, 1 << 30));
}

/// `--learn`'s files for this engine: the checkpoint and build digest, the lane layout and the opened directory.
pub const Learned = struct {
    disk: Disk,
    imprint: api.prompt_imprint.Imprint,

    /// Hashes the checkpoint and build (`tp_identity`, world 1), then opens `o.learn`'s directory for them.
    pub fn open(gpa: A, io: std.Io, o: api.Open, st: *const state_mod.State, exec: tp_identity.ExecIdentity) !Learned {
        const root = o.learn orelse return error.NemochonkNotLearning;
        const model = try tp_identity.compute(gpa, io, o.dir, exec);
        const g = lane.Geometry.of(st);
        var im = try api.prompt_imprint.Imprint.openReclaiming(gpa, root, identity(model, g.contract()), gibBytes(o.learn_gib), o.learn_reclaim_others);
        im.admission.floor = gibBytes(o.learn_min_free_gib);
        std.log.info("nemochonk_cuda: learned prompt states in {s} ({d} known, {d} of {d} MiB)", .{ im.dir, im.metas.items.len, im.total() >> 20, gibBytes(o.learn_gib) >> 20 });
        return .{ .disk = .{ .io = io, .gpa = gpa, .geometry = g, .model_digest = model }, .imprint = im };
    }

    pub fn deinit(l: *Learned) void {
        l.imprint.deinit();
    }
};

/// `base` with the learned-state hooks of `H`, whose `learned: ?Learned` field holds this engine's files.
pub fn withDisk(comptime H: type, comptime base: VTable) VTable {
    const Hooks = struct {
        fn disk(ptr: *anyopaque) !*const Disk {
            const h: *H = @ptrCast(@alignCast(ptr));
            return if (h.learned) |*l| &l.disk else error.NemochonkNotLearning;
        }
        fn write(ptr: *anyopaque, saved: api.prompt_cache.Saved, dir: [:0]const u8, key: u64) anyerror!void {
            return (try disk(ptr)).write(@ptrCast(@alignCast(saved)), dir, key);
        }
        fn read(ptr: *anyopaque, dir: [:0]const u8, key: u64, at: u32) anyerror!api.prompt_cache.Saved {
            return @ptrCast(try (try disk(ptr)).read(dir, key, at));
        }
        fn forget(ptr: *anyopaque, dir: [:0]const u8, key: u64) void {
            api.prompt_cache.singleForgetChecked(ptr, dir, key) catch |err| std.log.err("nemochonk_cuda: learned deletion failed: {s}", .{@errorName(err)});
        }
    };
    var v = base;
    v.write = Hooks.write;
    v.read = Hooks.read;
    v.forget = Hooks.forget;
    v.forget_checked = api.prompt_cache.singleForgetChecked;
    v.reclaim = api.prompt_cache.singleReclaim;
    return v;
}
