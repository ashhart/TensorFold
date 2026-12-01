//! Day-0 Universal Block Graph Metal Host: serves unseen HF architectures on Day 0 with live Myelin fusion.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const my = tf.myelin;
const lanes = tf.lanes;
const Allocator = std.mem.Allocator;

const Host = struct {
    gpa: Allocator,
    io: std.Io,
    model: *my.day0_model.Day0Model,
    myelin: *my.Myelin,
    be: *my.day0_backend.Day0Backend,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8,

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        h.host.myelin = null;
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        h.be.deinit();
        h.myelin.deinit(null);
        h.model.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }

    fn of(ctx: *anyopaque) *Host {
        return @ptrCast(@alignCast(ctx));
    }

    fn hasWorkFn(ctx: *anyopaque) bool {
        return of(ctx).myelin.hasEngineWork();
    }
    fn stepFn(ctx: *anyopaque, yctx: ?*anyopaque, yfn: *const fn (?*anyopaque) bool) bool {
        return of(ctx).myelin.stepEngineThread(.{ .ctx = yctx, .check = yfn }, null);
    }
    fn statusJsonFn(ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return of(ctx).myelin.renderStatusJson(a) catch return error.OutOfMemory;
    }
    fn sourceJsonFn(ctx: *anyopaque, a: Allocator, sid: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.state.copySourceJson(a, sid) catch return error.OutOfMemory;
    }
    fn sourceOpenJsonFn(ctx: *anyopaque, a: Allocator, oid: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.sourceOpenJson(a, oid) catch return error.OutOfMemory;
    }
    fn eventsSseFn(ctx: *anyopaque, a: Allocator, after: u64, last: *u64) Allocator.Error![]u8 {
        return of(ctx).myelin.state.renderEventsSse(a, after, last) catch return error.OutOfMemory;
    }
    fn installJsonFn(ctx: *anyopaque, a: Allocator, spec: api.MyelinInstallSpec) Allocator.Error![]u8 {
        return of(ctx).myelin.installCustom(.{
            .shape_id = spec.shape_id,
            .open_id = spec.open_id,
            .source = spec.source,
            .label = spec.label,
            .row_mult = spec.row_mult,
            .tile_mult = spec.tile_mult,
            .sg_m = spec.sg_m,
            .compact_m1 = spec.compact_m1,
            .inline_sums = spec.inline_sums,
            .sk_override = spec.sk_override,
            .force_if_exact = spec.force_if_exact,
            .allow_sk = spec.allow_sk,
        }, a) catch return error.OutOfMemory;
    }
    fn uninstallJsonFn(ctx: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.uninstallTarget(sid, oid, a) catch return error.OutOfMemory;
    }
    fn checkJsonFn(ctx: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.checkTarget(sid, oid, a) catch return error.OutOfMemory;
    }
    fn receiptsJsonFn(ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return of(ctx).myelin.receiptsJson(a) catch return error.OutOfMemory;
    }
    fn graphJsonFn(ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return of(ctx).myelin.graphJson(a) catch return error.OutOfMemory;
    }
    fn inspectGraphJsonFn(ctx: *anyopaque, a: Allocator, dir: []const u8) Allocator.Error![]u8 {
        return of(ctx).myelin.inspectGraphDirJson(a, dir) catch return error.OutOfMemory;
    }
    fn fuseJsonFn(ctx: *anyopaque, a: Allocator, pass: []const u8, width: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.runFusionJson(a, pass, width) catch return error.OutOfMemory;
    }
    fn exportPckgJsonFn(ctx: *anyopaque, a: Allocator, sid: u32, oid: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.exportPckgJson(a, sid, oid) catch return error.OutOfMemory;
    }
    fn requestProfileFn(ctx: *anyopaque) void {
        of(ctx).myelin.requestProfile();
    }
    fn setModeFn(ctx: *anyopaque, m: api.MyelinMode) void {
        of(ctx).myelin.setMode(if (m == .baseline) .baseline else .myelin);
    }
    fn setContinuousFn(ctx: *anyopaque, on: bool) void {
        of(ctx).myelin.setContinuous(on);
    }
    fn rollbackFn(ctx: *anyopaque, sid: u32) void {
        of(ctx).myelin.requestRollback(sid);
    }
    fn triggerStepFn(ctx: *anyopaque) void {
        of(ctx).myelin.triggerStep();
    }
    fn resetFn(ctx: *anyopaque, clear_cache: bool) void {
        of(ctx).myelin.requestReset(clear_cache);
    }
};

/// Falls back to Day-0 when a dedicated family declines an unsupported rotary/variant (e.g., Llama-3.1 RoPE).
pub fn tryFallback(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (std.mem.indexOf(u8, problem.*, "UnsupportedLlamaRotary") == null) return null;
    const saved = problem.*;
    problem.* = "";
    if (try tryOpen(a, gpa, io, o, problem)) |opened| return opened;
    if (problem.*.len == 0) problem.* = saved;
    return null;
}

/// Attempts to open an unseen Hugging Face checkpoint via the Day-0 Universal Block Graph Executor.
pub fn tryOpen(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!my.day0_model.Day0Model.canServe(a, io, o.dir)) return null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = my.day0_model.Day0Model.load(gpa, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "day0 myelin engine cannot load {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    errdefer model.deinit();

    const ctx_win: u32 = @intCast(@min(o.context orelse @as(i64, @intCast(@min(model.cfg.max_pos, 4096))), @as(i64, @intCast(model.cfg.max_pos))));
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);

    const chip_name = std.mem.span(model.device.name());
    const cache_path: ?[]u8 = if (o.myelin_cache_dir) |d| try std.fmt.allocPrint(gpa, "{s}/day0_cache.json", .{d}) else null;
    errdefer if (cache_path) |p| gpa.free(p);

    const myelin = try my.Myelin.init(gpa, io, model.device, model.queue, .{
        .chip_name = chip_name,
        .model_name = model.graph.arch(),
        .model_dir = o.dir,
        .allow_sk = o.myelin_sk,
        .cache_path = cache_path,
        .wake_engine = .{ .ctx = &h.host, .call = api.LaneHost.wakeForMyelin },
    });
    errdefer myelin.deinit(null);

    const be = try my.day0_backend.Day0Backend.init(gpa, model, myelin, ctx_win);
    errdefer be.deinit();

    var cfg = try lanes.Config.init(gpa, be.facts(), 1, 0);
    errdefer cfg.deinit(gpa);

    const startup = try std.fmt.allocPrint(gpa, "Myelin Day-0 Universal Block Graph ({s}, {d}L GQA BF16, {d:.2} GiB, ctx {d}; 0-ULP fused megakernels {s})", .{
        model.graph.arch(),
        model.cfg.layers,
        @as(f64, @floatFromInt(model.weight_bytes)) / (1 << 30),
        ctx_win,
        if (o.myelin) "ON" else "BASELINE",
    });
    errdefer gpa.free(startup);

    if (!o.myelin) myelin.setMode(.baseline);

    h.* = .{
        .gpa = gpa,
        .io = io,
        .model = model,
        .myelin = myelin,
        .be = be,
        .cfg = cfg,
        .clock = .{ .io = io },
        .core = undefined,
        .host = undefined,
        .startup = startup,
    };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.be.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .lanes = 1,
        .context_window = ctx_win,
        .prefill_step = 64,
        .startup = h.startup,
    });
    h.host.myelin = .{
        .api = .{
            .ctx = h,
            .vtable = &.{
                .status_json = Host.statusJsonFn,
                .source_json = Host.sourceJsonFn,
                .source_open_json = Host.sourceOpenJsonFn,
                .events_sse = Host.eventsSseFn,
                .install_json = Host.installJsonFn,
                .uninstall_json = Host.uninstallJsonFn,
                .check_json = Host.checkJsonFn,
                .receipts_json = Host.receiptsJsonFn,
                .graph_json = Host.graphJsonFn,
                .inspect_graph_json = Host.inspectGraphJsonFn,
                .fuse_json = Host.fuseJsonFn,
                .export_pckg_json = Host.exportPckgJsonFn,
                .request_profile = Host.requestProfileFn,
                .set_mode = Host.setModeFn,
                .set_continuous = Host.setContinuousFn,
                .rollback = Host.rollbackFn,
                .trigger_step = Host.triggerStepFn,
                .reset = Host.resetFn,
            },
        },
        .has_work = Host.hasWorkFn,
        .step = Host.stepFn,
    };
    try myelin.start();
    try h.host.start();
    std.log.info("myelin day0: serving {s} ({s}) on {s} with zero per-family Zig code", .{ o.model_type, model.graph.arch(), chip_name });
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h };
}
