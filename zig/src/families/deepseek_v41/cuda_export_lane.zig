//! Hand-off `Exporter` of the DeepSeek-V4.1 CUDA engine: `--mcdma-produce LINK` and TF_DSV41_HANDOFF_DUMP.
const std = @import("std");
const api = @import("engine_api");
const model = @import("cuda_model.zig");
const serve = @import("cuda_export_serve.zig");
const gpu = @import("cuda_export_gpu.zig");
const cx = @import("cuda_export.zig");
const split = @import("cuda_export_split.zig");
const streams = @import("cuda_export_stream.zig");
const ff = @import("forward_follow.zig");
const pc = api.prompt_cache;
const Handoff = api.LaneHost.Export.Handoff;
const log = std.log.scoped(.dsv41);

/// Where the exports are written when set: a directory (TF_DSV41_HANDOFF_DUMP).
pub const dump_env: [:0]const u8 = "TF_DSV41_HANDOFF_DUMP";

/// The dump directory, or null when unset or blank; a malformed value sets `problem` and returns `ExportRefused`.
pub fn dumpDir(problem: *[]const u8) error{ExportRefused}!?[]const u8 {
    const env = @import("sys").environment;
    return env.path(dump_env, (env.Process{}).get(dump_env)) catch {
        problem.* = "TF_DSV41_HANDOFF_DUMP is malformed: it must be a directory path without control characters";
        return error.ExportRefused;
    };
}

/// How rank 0 of a split pool reaches its followers; a test's stand-in replaces it.
pub const Followers = struct {
    send: *const fn (f: *Forward, id: [16]u8, at: u64) anyerror!void = ff.sendExport,
    fail: *const fn (f: *Forward, id: [16]u8) anyerror!void = ff.sendExportFail,
};

const Forward = @import("forward.zig").Forward;

pub const Export = struct {
    gpa: std.mem.Allocator,
    source: gpu.Source,
    produce: *serve.Produce,
    f: *Forward,
    /// a KV_SPLIT pool: this export is shard 0 and the followers export theirs (cuda_export_split.zig)
    split: bool,
    /// Streamed handoff ids keyed by originating request owner (requests without ownership omit an entry).
    owned: std.AutoHashMapUnmanaged(u64, [16]u8) = .empty,
    starter: Starter = .{},
    followers: Followers = .{},

    pub const Starter = struct {
        ds_rows: *const fn (ss: *@import("sessions_gpu.zig").Sessions, pos: u64) u32 = gpu.drafterRows,
        open_feeder: *const fn (gpa: std.mem.Allocator, io: std.Io, ss: *@import("sessions_gpu.zig").Sessions, built: *cx.Built) anyerror!serve.Feeder = defaultFeeder,
    };

    fn defaultFeeder(gpa: std.mem.Allocator, io: std.Io, ss: *@import("sessions_gpu.zig").Sessions, built: *cx.Built) anyerror!serve.Feeder {
        const s = try streams.Stream.open(gpa, io, ss.kx, built);
        return .{ .ptr = s, .progress = feedFn, .drain = drainFn, .stop = stopFn };
    }

    /// The exporter for `m`, or `error.ExportRefused` with `problem` preserved; null when neither flag is set.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, m: *model.Model, link: ?[]const u8, checkpoint: []const u8, problem: *[]const u8) !?*Export {
        const dump: []const u8 = (try dumpDir(problem)) orelse "";
        if (link == null and dump.len == 0) return null;
        if (gpu.refusal(m)) |why| {
            problem.* = why;
            return error.ExportRefused;
        }
        const shards: u32 = if (split.splitOf(m)) m.sessions.?.kx.world else 1;
        return try openWithSource(gpa, io, .{ .ss = m.sessions.? }, &m.f, shards, link, dump, checkpoint, problem);
    }

    fn openWithSource(gpa: std.mem.Allocator, io: std.Io, source: gpu.Source, f: *Forward, shards: u32, link: ?[]const u8, dump: []const u8, checkpoint: []const u8, problem: *[]const u8) !*Export {
        const cap = @import("sys").environment.read(u64, "TF_PRODUCE_HELD_GIB", 32) catch {
            problem.* = "--mcdma-produce: TF_PRODUCE_HELD_GIB is malformed; the line above names its forms";
            return error.ExportRefused;
        };
        return (try openOver(gpa, io, source, f, shards, .{ .link = link, .dump = dump, .cap = cap, .checkpoint = checkpoint }, problem)) orelse error.ExportRefused;
    }

    /// What `open` read beside the model: the link, the dump dir ("" for none), the GiB held and the checkpoint.
    pub const Where = struct { link: ?[]const u8, dump: []const u8, cap: u64, checkpoint: []const u8 };

    /// `open` past the model's checks: rank 0 of `shards` over `source`, or null with `problem` set.
    pub fn openOver(gpa: std.mem.Allocator, io: std.Io, source: gpu.Source, f: *Forward, shards: u32, at: Where, problem: *[]const u8) !?*Export {
        const http = if (at.link) |l| std.mem.eql(u8, l, api.LaneHost.Remote.http_link) else false;
        if (shards > 1 and http) {
            problem.* = "--mcdma-produce http exports a replicated KV pool: unset TF_DSV41_KV_SPLIT, or export on mcdma-rpcd links (one per rank)";
            return null;
        }
        const x = try gpa.create(Export);
        errdefer gpa.destroy(x);
        x.* = .{ .gpa = gpa, .source = source, .produce = undefined, .f = f, .split = shards > 1 };
        const dump = if (at.dump.len > 0) at.dump else null;
        x.produce = serve.Produce.open(gpa, io, x.source.source(), .{ .link = if (http) null else at.link, .http = http, .dump = dump, .model = at.checkpoint, .held_bytes = at.cap << 30, .shard = 0, .shards = shards }, problem) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (problem.*.len == 0) problem.* = @errorName(err);
            return error.ExportRefused;
        };
        log.info("dsv41 handoff export: {s}{s}{s}", .{ at.link orelse "no link", if (dump != null) ", files under " else "", at.dump });
        return x;
    }

    /// Stops serving and frees what is held (after the lane host stopped).
    pub fn stop(x: *Export) void {
        x.owned.deinit(x.gpa);
        x.produce.stop();
        x.gpa.destroy(x);
    }

    pub fn exporter(x: *Export) api.LaneHost.Export.Exporter {
        const over_http = x.produce.opts.http;
        return .{ .ptr = x, .snapshots = .{ .ptr = x, .vtable = &snapshots }, .exported = exported, .failed = failed, .begin = begin, .prepare = prepare, .progress = progress, .serve = if (over_http) .{ .ptr = x, .open = readOpen, .release = readRelease } else null };
    }

    /// `GET /v1/handoff/<id>`: the held export's replies, a message at a time.
    fn readOpen(ptr: *anyopaque, id: [16]u8, why: *[]const u8) api.LaneHost.Export.Serve.OpenError!api.LaneHost.Export.Stream {
        const r = try self(ptr).produce.read(id, why);
        return .{ .ptr = r, .size = r.size(), .next = readNext, .close = readClose };
    }

    fn readNext(ptr: *anyopaque) anyerror!?[]const u8 {
        const r: *serve.Produce.Reading = @ptrCast(@alignCast(ptr));
        return r.next();
    }

    fn readClose(ptr: *anyopaque) void {
        const r: *serve.Produce.Reading = @ptrCast(@alignCast(ptr));
        r.close();
    }

    /// `DELETE /v1/handoff/<id>`.
    fn readRelease(ptr: *anyopaque, id: [16]u8) bool {
        return self(ptr).produce.discard(id);
    }

    const snapshots: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };

    fn self(ptr: *anyopaque) *Export {
        return @ptrCast(@alignCast(ptr));
    }

    fn bytes(_: *anyopaque, at: u32) u64 {
        return cx.estimate(at);
    }

    /// The active slot read back; the stream is armed on the engine thread at its cut, so only one slot stands there.
    fn prepare(ptr: *anyopaque, h: Handoff) void {
        const x = self(ptr);
        x.source.streamed = false;
        if (x.owned.get(h.owner)) |id| if (std.mem.eql(u8, &id, &h.id)) {
            x.source.streamed = x.produce.drainStreamOwned(id, h.owner) orelse false;
        };
    }

    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const x = self(ptr);
        defer x.source.streamed = false;
        return @ptrCast(try x.produce.save(at));
    }

    /// The request starts: its export is announced now (MKVH link, one replicated pool) and fed as segments finish.
    fn begin(ptr: *anyopaque, h: Handoff, tokens: []const u32) void {
        const x = self(ptr);
        if (x.split or x.produce.opts.link == null) return;
        x.stream(h, tokens) catch |err| log.warn("handoff {x}: not streamed ({t}); it is exported whole at the cut", .{ &h.id, err });
    }

    fn stream(x: *Export, h: Handoff, tokens: []const u32) !void {
        const ss = x.source.ss;
        const built = try cx.skeleton(x.gpa, h.id, tokens, cx.shapeOf(tokens.len, x.starter.ds_rows(ss, tokens.len)));
        errdefer built.deinit(x.gpa);
        const feeder = try x.starter.open_feeder(x.gpa, x.produce.io, ss, built);
        errdefer feeder.stop(feeder.ptr);
        try x.owned.ensureUnusedCapacity(x.gpa, 1);
        try x.produce.beginStreamOwned(h.id, h.owner, built, feeder);
        x.owned.putAssumeCapacityNoClobber(h.owner, h.id);
    }

    fn feedFn(ptr: *anyopaque, pos: u64) void {
        streams.Stream.progress(@ptrCast(@alignCast(ptr)), pos);
    }

    fn drainFn(ptr: *anyopaque) bool {
        return streams.Stream.drain(@ptrCast(@alignCast(ptr)));
    }

    fn stopFn(ptr: *anyopaque) void {
        streams.Stream.stop(@ptrCast(@alignCast(ptr)));
    }

    fn progress(ptr: *anyopaque, h: Handoff, at: u64) void {
        const x = self(ptr);
        if (x.owned.get(h.owner)) |id| if (std.mem.eql(u8, &id, &h.id)) x.produce.feedStreamOwned(id, h.owner, at);
    }

    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.ExportsAreNotRestored;
    }

    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        self(ptr).produce.drop(@ptrCast(@alignCast(saved)));
    }

    fn exported(ptr: *anyopaque, h: Handoff, tokens: []const u32, saved: pc.Saved) void {
        const x = self(ptr);
        _ = x.owned.remove(h.owner);
        // the followers read their pages now, at the cut, while this rank converts its own; none asked: none exported
        if (x.split) x.followers.send(x.f, h.id, tokens.len) catch |err| {
            log.warn("handoff {x}: the followers were not asked for their shards ({t})", .{ &h.id, err });
            drop(ptr, saved);
            return failed(ptr, h, "rank 0 could not ask the followers for their shards");
        };
        x.produce.exportedBgOwned(h.id, h.owner, tokens, @ptrCast(@alignCast(saved)));
    }

    fn failed(ptr: *anyopaque, h: Handoff, why: []const u8) void {
        const x = self(ptr);
        _ = x.owned.remove(h.owner);
        x.produce.failOwned(h.id, h.owner, why);
        if (x.split) x.followers.fail(x.f, h.id) catch {};
    }
};

test "producer startup errors map to ExportRefused while keeping actionable problem text" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    const missing = Export.openWithSource(gpa, io, .{ .ss = undefined }, undefined, 1, "nonexistent-mcdma-link", "", "m", &problem);
    try std.testing.expectError(error.ExportRefused, missing);
    try std.testing.expect(std.mem.indexOf(u8, problem, "mcdma-rpcd") != null or std.mem.indexOf(u8, problem, "Linux") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);
    try tmp.dir.writeFile(io, .{ .sub_path = "blocker", .data = "x" });
    const bad_dir = try std.fs.path.join(gpa, &.{ base, "blocker", "sub" });
    defer gpa.free(bad_dir);
    problem = "";
    const bad_dump = Export.openWithSource(gpa, io, .{ .ss = undefined }, undefined, 1, null, bad_dir, "m", &problem);
    try std.testing.expectError(error.ExportRefused, bad_dump);
    try std.testing.expectEqualStrings("TF_DSV41_HANDOFF_DUMP: the directory cannot be made", problem);
}
