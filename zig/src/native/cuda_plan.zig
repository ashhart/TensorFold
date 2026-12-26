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
/// The plan's shape (its domains and the checkpoint's own tower) lives where every host can test it.
const plan_shape = @import("cuda_plan_shape.zig");
const Allocator = std.mem.Allocator;

pub const Resolved = plan_shape.Resolved;
pub const Weighed = plan_shape.Weighed;
pub const shape = plan_shape.shape;

/// The placement and window the cold path opens with: aliases resolved, family refusals applied, the window clamped.
pub fn resolve(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?Resolved {
    const resolved = (try launch.resolve(F, a, asked, problem)) orelse return null; // resolved and placed, before admission
    const o = family_memory.familyOpen(F, resolved);
    if (refusals.family(F, o)) |why| {
        problem.* = why;
        return null;
    }
    if (o.slide and !@hasDecl(F, "slide")) { // before the window, which reads config.json
        problem.* = try std.fmt.allocPrint(a, "--slide: {s} checkpoints do not learn on CUDA yet", .{o.model_type});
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
    const default = if (comptime @hasDecl(F, "defaultContext")) (if (o.context == null) try F.defaultContext(a, io, o.dir) else 0) else F.default_context;
    const window = windows.contextWindow(o.context, native, default) catch |e| {
        problem.* = switch (e) {
            error.Negative => try std.fmt.allocPrint(a, "--context {d}: a token count, or 0 for the model's window", .{o.context.?}),
            error.NoNative => "--context 0 asks for the model's window, and its config.json names none: give a token count",
            error.PastNative => if (raised.window != null) try windows.pastCeiling(a, o.context.?, native, raised.switch_name) else try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ o.context.?, native }),
        };
        return null;
    };
    if (raised.window != null and window > own) std.log.info("{s}", .{try windows.pastTrained(a, window, own, raised.switch_name)});
    if (o.slide) {
        if (comptime @hasDecl(F, "slide")) { // a family learns once its module declares `slide` (its learner), `learnModel` and `linked`
            comptime if (!@hasDecl(F, "learnModel") or !@hasDecl(F, "linked")) @compileError(F.model_type ++ " declares slide without learnModel and linked");
            if (try slide_adapter.refusal(F, a, io, o.dir, "`cp -RL` (a copy that follows links)")) |why| {
                problem.* = why;
                return null;
            }
        }
    }
    return .{ .open = o, .window = window };
}

/// The family's weight plan and the pool it allocates into; a `cold` open's pool settles first (#7189).
pub fn weigh(comptime F: type, a: Allocator, io: std.Io, ctx: *const cuda.Context, o: api.Open, cold: bool, problem: *[]const u8) !?Weighed {
    const pool = try (if (cold) family_memory.poolSettled(a, io, ctx, problem) else family_memory.pool(a, io, ctx, problem)) orelse return null;
    const weights = try family_memory.weights(F, a, io, o, problem) orelse return null;
    return .{ .weights = weights, .pool = pool, .held = cuda.usage(false).device, .host = budget.hostMemory(a, io) };
}

/// The plan for `asked` on this build, read from a short-lived primary-context retain; null with `problem` set.
pub fn plan(a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    // the same startup checks the cold path runs, in its own order: a switch never plans what `open` refuses
    if (try refusals.startup(a, asked, problem)) return null;
    if (@import("save_admission.zig").refused(io, asked.dir, problem)) return null;
    const moss_image = @import("moss_image_spec.zig").recognize(a, io, asked.dir);
    const targets: refusals.Targets = .{ .built_sm = cuda.kernels.built_sm, .sms = cuda.kernels.target_sms, .with_kernels = cuda.kernels.available };
    if (try refusals.productStartup(a, io, asked, moss_image, targets, device_cli.selectedCapability, problem)) return null;
    if (refusals.backend(asked)) |why| {
        problem.* = why;
        return null;
    }
    const on_volta = (try @import("cuda_sm70_refusal.zig").isVolta(a, asked, moss_image, targets, device_cli.selectedCapability, problem)) orelse return null;
    if (@import("cuda_open.zig").isFlashNextQwen4MoeOn(a, io, asked, on_volta)) return planWith(@import("flashnext").qwen4_moe_native, a, io, asked, problem);
    const at = @import("cuda_alias.zig").which(asked.model_type) orelse
        return unsupported(a, asked, moss_image, problem);
    inline for (registry, 0..) |F, k| if (at == k) return planWith(F, a, io, asked, problem);
    return unsupported(a, asked, moss_image, problem);
}

/// The families `cuda.open` serves outside the registration table: their own opens price them, so a switch cannot.
fn unsupported(a: Allocator, asked: api.Open, moss_image: bool, problem: *[]const u8) ?api.Plan {
    const reason: ?[]const u8 = if (moss_image)
        "this checkpoint serves pictures rather than tokens: its plan is established by its own open, so a switch cannot plan it before teardown"
    else if (@import("cuda_open.zig").specialType(asked.model_type) or std.mem.eql(u8, asked.model_type, "qwen3"))
        "this family opens outside the CUDA registration table: its weights are priced by its own open, so a switch cannot plan it before teardown"
    else
        null;
    if (reason) |why| {
        problem.* = why;
        return null;
    }
    problem.* = std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet", .{asked.model_type}) catch "this build has no CUDA backend for that checkpoint";
    return null;
}

fn planWith(comptime F: type, a: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Plan {
    const r = (try resolve(F, a, io, asked, problem)) orelse return null;
    // `--vision` counts only where the checkpoint declares a tower (#4816): a text-only candidate resolves to none
    var open = r.open;
    open.vision = try plan_shape.resolvedVision(a, io, open, problem);
    const device = try device_cli.setting(a, open.device, "TF_CUDA_DEVICE", 0, problem) orelse return null;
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
    // a family that serves one device and window refuses others here, before a switch starts an open
    if (comptime @hasDecl(F, "admitDevice")) F.admitDevice(&view.ctx, @intCast(r.window)) catch |e| {
        problem.* = F.explain(null, e) orelse @errorName(e);
        return null;
    };
    const w = (try weigh(F, a, io, &view.ctx, open, false, problem)) orelse return null;
    return shape(.{ .open = open, .window = r.window }, w);
}

/// The bytes this process's CUDA ledger says are live now, per domain: the release evidence a close is checked against.
pub fn owned() api.Owned {
    const u = cuda.usage(false);
    return .{ .device = u.device, .host = u.host };
}

test "plan: a family outside the registration table is refused by name before any driver" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    for ([_][]const u8{ "qwen3", "qwen4", "fish_omni", "zonos3", "lfm2_vl", "not_a_family" }) |model_type| {
        var problem: []const u8 = "";
        const made = try plan(a, io, .{ .dir = dir, .model_type = model_type }, &problem);
        try std.testing.expect(made == null);
        try std.testing.expect(problem.len > 0);
        // the four the table does not hold say so; an unknown name says the build has no backend
        const outside = !std.mem.eql(u8, model_type, "not_a_family");
        try std.testing.expectEqual(outside, std.mem.indexOf(u8, problem, "outside the CUDA registration table") != null);
    }
}
