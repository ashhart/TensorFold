//! Startup-only checkpoint plan and native pull bridge; observations never alter weight bytes or load decisions.
const std = @import("std");
const core = @import("core");
const boot = core.boot_progress;
const hub = @import("hub.zig");
const Allocator = std.mem.Allocator;

pub fn loading(a: Allocator, io: std.Io, dir: []const u8) void {
    const state = boot.active.load(.acquire) orelse return;
    _ = state.transition(.loading_shards);
    const paths = (if (@hasDecl(core, "checkpoint_host")) core.checkpoint_host else core.checkpoint).shardFiles(a, io, dir) catch return;
    const entries = a.alloc(boot.Entry, paths.len) catch return;
    var bytes: u64 = 0;
    for (paths, entries) |path, *entry| {
        const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch return;
        entry.* = .{ .id = boot.fileId(path), .bytes = stat.size };
        bytes +|= stat.size;
    }
    const plan = a.create(boot.Plan) catch return;
    plan.* = .{ .entries = entries };
    state.totals(paths.len, bytes);
    state.plan.store(plan, .release);
}

pub fn resolve(a: Allocator, io: std.Io, env: *const std.process.Environ.Map, model: []const u8, problem: *[]const u8, enabled: bool) !?[]const u8 {
    if (try hub.resolve(a, io, env, model, problem)) |dir| return dir;
    if (!enabled) return null;
    const state = boot.active.load(.acquire) orelse return null;
    const at = std.mem.indexOfScalar(u8, model, '@') orelse model.len;
    if (!hub.isRepoId(model[0..at])) return null;
    if (at < model.len and !@import("checkpoint_config").index.revisionOk(model[at + 1 ..])) return null;
    _ = state.transition(.downloading);
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var progress: @import("checkpoint_cli").pull.Progress = .{ .writer = &discard.writer, .observe = download, .cancelled = @import("stop_signals.zig").stopping };
    const result = try @import("checkpoint_cli").pull.runManaged(a, io, &discard.writer, &discard.writer, env, null, model, &progress);
    try @import("startup_stop.zig").check();
    if (result != 0) {
        _ = state.fail(.download_failed);
        problem.* = "model download failed; run tensorfold pull for details";
        return null;
    }
    problem.* = "";
    return hub.resolve(a, io, env, model, problem);
}

pub fn download(done: u64, total: u64) void {
    if (boot.active.load(.acquire)) |state| state.download(done, total);
}
