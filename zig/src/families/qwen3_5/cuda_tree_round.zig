//! The drafted verify's acceptance on the shared GPU tree round: one launch, one small Result a window.

const std = @import("std");

const cuda = @import("cuda");

const lanes = @import("lanes");

const E = @import("cuda_engine.zig");

const most_verify = E.most_verify;

const max_segs = E.max_segs;

const Pick = cuda.tree_round.Pick;

const Tree = cuda.tree_round.Tree;

const Result = cuda.tree_round.Result;

const stage_bytes = most_verify * (2 * @sizeOf(Pick) + @sizeOf(i32)) + max_segs * @sizeOf(Tree);

/// The verify segment's trees of one round, launched on the engine's stream, and the small Result crossing.
pub const Round = struct {
    mod: cuda.Module, // the tree round's kernel image, loaded only when the opt-in makes a round
    k: cuda.tree_round.Kernels,
    stage_dev: cuda.DeviceBuffer,
    results_dev: cuda.DeviceBuffer,
    stage: cuda.HostBuffer,
    out: cuda.HostBuffer,
    waiter: cuda.host_wait.Waiter = .{},

    pub fn init(d: *const cuda.Driver) !Round {
        var mod = try cuda.Module.load(d, cuda.kernels.tree_round);
        errdefer mod.unload();

        const k = try cuda.tree_round.Kernels.resolve(mod);

        var stage_dev = try cuda.DeviceBuffer.alloc(d, stage_bytes);
        errdefer stage_dev.free();

        var results_dev = try cuda.DeviceBuffer.alloc(d, max_segs * @sizeOf(Result));
        errdefer results_dev.free();

        var stage = try cuda.HostBuffer.alloc(d, stage_bytes);
        errdefer stage.free();

        var out = try cuda.HostBuffer.alloc(d, max_segs * @sizeOf(Result));
        errdefer out.free();

        return .{ .mod = mod, .k = k, .stage_dev = stage_dev, .results_dev = results_dev, .stage = stage, .out = out };
    }

    pub fn deinit(self: *Round) void {
        self.waiter.deinit();
        self.stage_dev.free();

        self.results_dev.free();

        self.stage.free();

        self.out.free();

        self.mod.unload();

        self.* = undefined;
    }

    /// Accepts each window on the GPU: the segment's ids and picks as one round, each valid Result in the crossing.
    pub fn accept(self: *Round, e: *E.Engine, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) !void {
        if (windows.len == 0 or windows.len > max_segs) return error.BadRoundShape;

        const finds = std.mem.bytesAsSlice(Pick, self.stage.bytes[0 .. most_verify * @sizeOf(Pick)]);
        const parents = std.mem.bytesAsSlice(i32, self.stage.bytes[most_verify * @sizeOf(Pick) ..][0 .. most_verify * @sizeOf(i32)]);
        const trees = std.mem.bytesAsSlice(Tree, self.stage.bytes[stage_bytes - windows.len * @sizeOf(Tree) ..]);

        var off: usize = 0;
        for (windows, out, 0..) |w, o, i| {
            for (0..w.rows()) |s| {
                finds[off + s] = .{ .token = o.sampled[s], .nonfinite = 0 };
                parents[off + s] = if (w.parents) |ps| ps[s] else if (s == 0) -1 else @as(i32, @intCast(s - 1));
            }
            trees[i] = .{ .first = @intCast(off), .rows = @intCast(w.rows()), .budget = @intCast(w.rows()) };
            off += w.rows();
        }

        const results = std.mem.bytesAsSlice(Result, self.out.bytes[0 .. windows.len * @sizeOf(Result)]);
        const stream = e.stream.handle;
        try self.stage_dev.uploadAsync(0, self.stage.bytes[0..stage_bytes], stream);
        try self.k.match(e.stream, e.tables.ptr + E.Engine.ids_at, self.stage_dev.ptr + most_verify * @sizeOf(Pick), self.stage_dev.ptr, 0, self.stage_dev.ptr + stage_bytes - windows.len * @sizeOf(Tree), self.results_dev.ptr, e.g.vocab, windows.len);
        try self.results_dev.downloadAsync(0, self.out.bytes[0 .. results.len * @sizeOf(Result)], stream);
        try self.waiter.synchronize(e.stream);

        for (windows, out, results) |w, o, res| {
            if (!verified(&res, @intCast(w.rows()), e.g.vocab)) continue; // the window keeps its drawn picks
            for (0..res.consumed_count) |j| o.sampled[res.path[j]] = res.tokens[j];
        }
    }
};

/// A Result the crossing follows: the round walked a path of distinct rows and committed it within the window.
fn verified(r: *const Result, rows: u32, vocab: usize) bool {
    if (r.status != 0 or r.nonfinite != 0 or r.reserved != 0 or r.consumed_count == 0) return false;
    if (r.consumed_count != r.emitted_count or r.consumed_count > rows or r.path[0] != 0) return false;
    for (0..r.emitted_count) |i| {
        if (r.path[i] >= rows or r.tokens[i] >= vocab) return false;
        if (i != 0 and r.path[i] <= r.path[i - 1]) return false;
    }
    return true;
}

test "the round's staging and results match the kernels' layouts at the widest segment" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Pick));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(Tree));
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(Result));
    try std.testing.expectEqual(@as(usize, 168), @offsetOf(Result, "tokens") + 64);
}

test "Qwen tree round: waiter drains pending marker strictly before stream teardown" {
    const Fake = struct {
        var stream_destroyed: bool = false;
        var host_freed: usize = 0;
        var sync_calls: usize = 0;
        var sync_after_destroy: usize = 0;
        var slots: [3][64]u8 align(16) = @splat(@splat(0));
        var next_slot: usize = 0;

        fn streamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            stream_destroyed = true;
            return 0;
        }
        fn memFree(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            out.* = &slots[next_slot];
            next_slot += 1;
            return 0;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
            if (stream_destroyed) sync_after_destroy += 1;
            host_freed += 1;
            return 0;
        }
        fn modUnload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (stream_destroyed) sync_after_destroy += 1;
            sync_calls += 1;
            return 0;
        }
    };
    Fake.stream_destroyed = false;
    Fake.host_freed = 0;
    Fake.sync_calls = 0;
    Fake.sync_after_destroy = 0;
    Fake.next_slot = 0;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuStreamDestroy_v2 = Fake.streamDestroy;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuMemFree_v2 = Fake.memFree;
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuModuleUnload = Fake.modUnload;

    var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x100) };
    var r: Round = .{
        .mod = .{ .d = &d, .handle = @ptrFromInt(0x300) },
        .k = undefined,
        .stage_dev = .{ .d = &d, .ptr = 0, .len = 0, .borrowed = true },
        .results_dev = .{ .d = &d, .ptr = 0, .len = 0, .borrowed = true },
        .stage = try cuda.HostBuffer.alloc(&d, 16),
        .out = try cuda.HostBuffer.alloc(&d, 16),
    };
    try r.waiter.synchronize(stream);
    r.waiter.buf = try cuda.HostBuffer.alloc(&d, 64);
    r.waiter.pending = stream;
    r.deinit();
    try std.testing.expectEqual(@as(usize, 2), Fake.sync_calls);
    try std.testing.expectEqual(@as(usize, 3), Fake.host_freed);
    try std.testing.expect(!Fake.stream_destroyed);
    stream.deinit();
    try std.testing.expect(Fake.stream_destroyed);
    try std.testing.expectEqual(@as(usize, 0), Fake.sync_after_destroy);
}
