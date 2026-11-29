//! A CUDA checkpoint's non-loading admission plan (#4816): the placement, window, weights and pool.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const budget = @import("cuda_memory.zig");
const family_memory = @import("cuda_family_memory.zig");
const refusals = @import("cuda_refusal.zig");
const windows = @import("cuda_window.zig");
const launch = @import("cuda_launch.zig");
const slide_adapter = @import("slide_adapter.zig");
const device_cli = @import("cuda_device.zig");
const registry = @import("cuda_families.zig").registry;
const Allocator = std.mem.Allocator;

/// A family's resolved placement and window, before any driver work.
pub const Resolved = struct { open: api.Open, window: i64 };

/// A family's weight plan and the device pool it would allocate into.
pub const Weighed = struct { weights: u64, pool: budget.Pool, held: u64 };

/// The placement and window the cold path opens with: aliases resolved, family refusals applied, the window clamped.
pub fn resolve(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?Resolved {
    const resolved = (try launch.resolve(F, a, asked, problem)) orelse return null; // resolved and placed, before admission
    const o = family_memory.familyOpen(F, resolved);
    if (refusals.family(F, o)) |why| {
        problem.* = why;
        return null;
    }
    // the window: a stretched rope's own ceiling (Qwen's YaRN), else a family's trained_context, else config.json's
    const own = if (comptime @hasDecl(F, "contextCeiling")) F.contextCeiling(a, io, o.dir, o.rope_yarn) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "{s} ({s}): YaRN takes rope_type yarn, factor, original_max_position_embeddings and their product as max_position_embeddings, and --rope-yarn a factor from 1 matching it", .{ if (o.rope_yarn != null) "--rope-yarn" else "the checkpoint's rope scaling", @errorName(e) });
        return null;
    } else if (comptime @hasDecl(F, "trained_context")) F.trained_context else windows.modelContext(a, io, o.dir);
    // a family with no positions to stretch (GLM-5.3-Flash) raises it with a row of its own, read at its open
    const raised = windows.familyCeiling(F, problem) catch return null;
    const native: i64 = if (raised.window) |n| @intCast(n) else own;
    const window = windows.contextWindow(o.context, native, F.default_context) catch |e| {
        problem.* = switch (e) {
            error.Negative => try std.fmt.allocPrint(a, "--context {d}: a token count, or 0 for the model's window", .{o.context.?}),
            error.NoNative => "--context 0 asks for the model's window, and its config.json names none: give a token count",
            error.PastNative => if (raised.window != null) try windows.pastCeiling(a, o.context.?, native, raised.switch_name) else try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ o.context.?, native }),
        };
        return null;
    };
    if (raised.window != null and window > own) std.log.info("{s}", .{try windows.pastTrained(a, window, own, raised.switch_name)});
    if (o.slide) { // a family learns once its module declares `slide` (its learner), `learnModel` and `linked`
        if (!@hasDecl(F, "slide")) {
            problem.* = try std.fmt.allocPrint(a, "--slide: {s} checkpoints do not learn on CUDA yet", .{o.model_type});
            return null;
        }
        comptime if (!@hasDecl(F, "learnModel") or !@hasDecl(F, "linked")) @compileError(F.model_type ++ " declares slide without learnModel and linked");
        if (try slide_adapter.refusal(F, a, io, o.dir, "`cp -RL` (a copy that follows links)")) |why| {
            problem.* = why;
            return null;
        }
    }
    return .{ .open = o, .window = window };
}

/// The family's weight plan and the pool it would allocate into, read on a thread with `ctx` current.
pub fn weigh(comptime F: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, o: api.Open, problem: *[]const u8) !?Weighed {
    const pool = try family_memory.pool(a, io, ctx, problem) orelse return null;
    const weights = try family_memory.weights(F, a, io, o, problem) orelse return null;
    return .{ .weights = weights, .pool = pool, .held = cuda.usage(false).device };
}

/// The typed plan: placement, window, weights and the per-domain pool; loading still establishes the KV and staging.
pub fn shape(r: Resolved, w: Weighed) api.Plan {
    const usage = cuda.usage(false);
    return .{
        .open = r.open,
        .context = @intCast(@max(r.window, 0)),
        .weights = w.weights,
        .device_need = w.weights, // the one device allocation the pre-load path can prove
        .host_need = 0,
        .device = .{ .capacity = w.pool.total, .available = w.pool.free, .owned = w.held, .limit = w.pool.limit, .reserve = w.pool.reserve },
        // pinned host buffers are the one host-side allocation the ledger counts before loading
        .host = .{ .owned = usage.host },
        .release = .cuda_process_ledger,
        .persistent = 0, // the process ledger counts live buffers; a clean close returns them all
        .unavailable = "the per-stream KV, staging and stream count are established by the family at load, so a switch cannot plan them before teardown",
    };
}

/// The plan for `asked` on this build, read from a short-lived primary-context retain; null with `problem` set.
pub fn plan(a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    const at = @import("cuda_alias.zig").which(asked.model_type) orelse {
        problem.* = try std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet", .{asked.model_type});
        return null;
    };
    inline for (registry, 0..) |F, k| if (at == k) return planWith(F, a, io, asked, problem);
    problem.* = try std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet", .{asked.model_type});
    return null;
}

fn planWith(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    const r = (try resolve(F, a, io, asked, problem)) orelse return null;
    const device = try device_cli.setting(a, r.open.device, "TF_CUDA_DEVICE", 0, problem) orelse return null;
    var driver = cuda.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(e)});
        return null;
    };
    defer driver.close();
    const count = try driver.deviceCount();
    if (device >= count) {
        problem.* = try std.fmt.allocPrint(a, "device {d}: this machine has {d} CUDA devices", .{ device, count });
        return null;
    }
    var view = cuda.Context.view(&driver, @intCast(device)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the CUDA context could not be read for a plan ({s})", .{@errorName(e)});
        return null;
    };
    defer view.deinit();
    const w = (try weigh(F, a, io, &view.ctx, r.open, problem)) orelse return null;
    return shape(r, w);
}

/// The bytes this process's CUDA ledger says are live now, per domain: the release evidence a close is checked against.
pub fn owned() api.Owned {
    const u = cuda.usage(false);
    return .{ .device = u.device, .host = u.host };
}

test "plan shape: the device domain carries the pool's capacity, free bytes, limit and reserve" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const w: Weighed = .{ .weights = 3 << 30, .held = 1 << 30, .pool = .{ .free = 20 << 30, .total = 24 << 30, .reserve = 2 << 30, .limit = 22 << 30, .unified = false } };
    const p = shape(r, w);
    try std.testing.expectEqual(@as(u64, 4096), p.context);
    try std.testing.expectEqual(@as(u64, 3 << 30), p.device_need);
    try std.testing.expectEqual(@as(?u64, 24 << 30), p.device.capacity);
    try std.testing.expectEqual(@as(?u64, 20 << 30), p.device.available);
    try std.testing.expectEqual(@as(?u64, 22 << 30), p.device.limit);
    try std.testing.expectEqual(@as(u64, 2 << 30), p.device.reserve);
    try std.testing.expectEqual(api.Release.cuda_process_ledger, p.release);
    // 20 free less the 2 GiB reserve, under the 22 GiB limit from the 1 GiB already owned
    try std.testing.expectEqual(@as(?u64, 18 << 30), p.device.room());
    // the per-stream KV and staging are not planned before a load: a switch must not treat the plan as fit
    try std.testing.expect(p.unavailable.len > 0);
}

test "plan shape: a device plan past its room is visible before any teardown" {
    const r: Resolved = .{ .open = .{ .dir = "x", .model_type = "stub" }, .window = 4096 };
    const small: Weighed = .{ .weights = 5 << 30, .held = 0, .pool = .{ .free = 6 << 30, .total = 12 << 30, .reserve = 2 << 30, .limit = null, .unified = false } };
    const p = shape(r, small);
    try std.testing.expectEqual(@as(?u64, 4 << 30), p.device.room());
    try std.testing.expect(p.device_need > p.device.room().?); // 5 GiB of weights against 4 GiB of room is refused
}
