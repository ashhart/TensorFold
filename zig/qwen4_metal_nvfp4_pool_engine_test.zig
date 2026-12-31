//! Live Metal: the whole engine on an NVFP4 checkpoint through the bounded pool, on both command queues.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const E = F.engine.Engine(G);
const fixture = F.expert_pool_fixture;
const drive = @import("qwen4_nvfp4_pool_drive.zig");
const D = drive.Drive(M, E, 24);
const t = std.testing;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *G.Storage, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};
const prompts = [_][]const u32{
    &.{ 3, 9, 27, 17, 19, 25, 11, 1, 7, 21, 31, 29, 23, 5, 15, 13, 6, 18, 22, 4 },
    &.{ 8, 30, 12, 26, 10 },
    &.{ 28, 14, 20, 24, 16, 0, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 1, 4, 9, 16, 25, 6, 8, 12 },
};
const Results = [prompts.len]D.Result;

const Rig = struct {
    arena: std.heap.ArenaAllocator,
    tmp: t.TmpDir,
    path: []const u8,
    device: M.Device,
    queue: M.Queue = undefined,
    commands: M.CommandSession = undefined,
    b: G.Storage = undefined,
    p: F.Problem = .{},

    fn init(r: *Rig, data: anytype) !void {
        const device = M.Device.init() catch return error.SkipZigTest;
        r.* = .{ .arena = .init(t.allocator), .tmp = t.tmpDir(.{}), .path = undefined, .device = device };
        const mem = r.arena.allocator();
        r.path = try r.tmp.dir.realPathFileAlloc(t.io, ".", mem);
        try fixture.write(r.tmp.dir, t.io, mem, "", data);
    }
    fn deinit(r: *Rig) void {
        r.device.deinit();
        r.tmp.cleanup();
        r.arena.deinit();
    }
    fn begin(r: *Rig, metal4: bool) !void {
        r.queue = if (metal4) try r.device.queue4() else try r.device.queue();
        r.commands = .init(t.allocator, r.queue);
        r.b = .{ .device = r.device, .queue = r.queue, .commands = &r.commands };
    }
    fn end(r: *Rig) void {
        r.commands.deinit() catch {};
        r.b.deinit();
        r.queue.deinit();
    }
    fn open(r: *Rig, experts: usize, streams: usize) !*E {
        return E.open(t.allocator, t.io, r.path, &r.b, .{ .capacity = 64, .streams = streams, .budget = r.device.maxWorkingSet(), .expert_cache_bytes = experts * fixture.expert_bytes }, &r.p, Loader{});
    }
    fn run(r: *Rig, experts: usize, streams: usize, mode: drive.Mode, right: []const D.Result) !Results {
        const e = try r.open(experts, streams);
        defer e.close() catch {};
        const to = try r.b.allocate(streams * drive.window * e.c.vocab * 2);
        defer r.b.release(to);
        var out: Results = undefined;
        var counts: D.Counts = .{};
        var from: usize = 0;
        while (from < prompts.len) : (from += streams) try D.group(t.allocator, e, to, prompts[from..][0..streams], out[from..][0..streams], mode, if (right.len > 0) right[from..] else right, &counts, &r.p);
        const pool = &e.gpu.nvfp4_pool.?;
        try t.expect(pool.plan.pool.slabs <= experts * fixture.expert_bytes);
        try t.expectEqual(experts < fixture.layers * fixture.experts, pool.pool.arena.clock.evictions > 0);
        if (mode == .drafted) try t.expect(counts.dropped > prompts.len * 8);
        if (mode == .resumed) try t.expect(counts.restored > prompts.len);
        return out;
    }
};

test "Qwen4 NVFP4 pool engine: limits, streams, rolled back drafts and resumed streams all give one result" {
    const autorelease = M.objc.Pool.push();
    defer autorelease.pop();
    var r: Rig = undefined;
    try r.init(.random);
    defer r.deinit();
    const all = fixture.layers * fixture.experts;
    var first: ?Results = null;
    for ([_]bool{ false, true }) |metal4| {
        if (metal4 and !r.device.hasMetal4()) continue;
        try r.begin(metal4);
        defer r.end();
        const want = first orelse try r.run(all, 1, .plain, &.{});
        first = want;
        for (want[1..], want[0..2]) |b, a| try t.expect(!std.mem.eql(u8, &a.logits, &b.logits));
        for ([_]struct { usize, usize, drive.Mode }{ .{ 128, 1, .plain }, .{ 256, 3, .plain }, .{ 128, 1, .drafted }, .{ all, 1, .drafted }, .{ 128, 1, .resumed }, .{ all, 1, .resumed } }) |case| {
            const got = try r.run(case[0], case[1], case[2], &want);
            try t.expectEqualDeep(want, got);
        }
    }
}

test "Qwen4 NVFP4 pool engine: a read that fails inside a forward fails the engine, and a failed load leaves nothing" {
    const autorelease = M.objc.Pool.push();
    defer autorelease.pop();
    var r: Rig = undefined;
    try r.init(.random);
    defer r.deinit();
    for ([_]bool{ false, true }) |metal4| {
        if (metal4 and !r.device.hasMetal4()) continue;
        try r.begin(metal4);
        defer r.end();
        const e = try r.open(128, 1);
        defer e.close() catch {};
        const slot = try e.lease();
        try e.forward(&.{.{ .state = &slot.state, .tokens = prompts[0][0..8] }}, E.NoDraw{}, &r.p);
        try r.b.drain();
        try e.keep(slot, 8);
        // Write-only descriptors: the sizes are right and every read fails.
        const files = @constCast(e.gpu.nvfp4_pool.?.pool.source.files);
        const good = files[0].fd;
        files[0].fd = std.c.open(e.reader.checkpoint.files.items[0].path, .{ .ACCMODE = .WRONLY });
        try t.expect(files[0].fd >= 0);
        defer {
            _ = std.c.close(files[0].fd);
            files[0].fd = good;
        }
        try t.expectError(error.ReadFailed, e.forward(&.{.{ .state = &slot.state, .tokens = prompts[0][8..20] }}, E.NoDraw{}, &r.p));
        try t.expect(!e.healthy());
        try t.expectError(error.Qwen4EngineFailed, e.lease());
        try t.expectError(error.Qwen4EngineFailed, e.forward(&.{.{ .state = &slot.state, .tokens = &.{1} }}, E.NoDraw{}, &r.p));
    }
    // The checkpoint with its experts unwritten: every scale is 0.
    var bad: Rig = undefined;
    try bad.init(.hole);
    defer bad.deinit();
    try bad.begin(false);
    defer bad.end();
    const held = bad.device.allocated();
    try t.expectError(error.Qwen4ExpertScale, bad.open(128, 1));
    try bad.b.drain();
    try t.expectEqual(held, bad.device.allocated());
}
