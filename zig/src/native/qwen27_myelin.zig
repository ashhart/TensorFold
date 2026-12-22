//! Qwen3.8-27B TensorFold Myelin bridge: weight-pool registration, open kernels, full-model profiler, and HTTP/SSE API.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const q = tf.qwen27;
const my = tf.myelin;
const lane = tf.lane_projection;
const Host = @import("qwen27_served.zig").Host;
const Allocator = std.mem.Allocator;

pub const Config = struct {
    on: bool = false,
    cache_dir: ?[]const u8 = null,
    no_cache: bool = false,
    model_dir: []const u8 = "",
};

pub const Bridge = struct {
    gpa: Allocator,
    myelin: *my.Myelin,
    host: *Host,
    profile_trace: tf.gpu_profile.Trace,
    owns_trace: bool = false,
    profiling_now: bool = false,
    auto_profiled: bool = false,
    decode_rounds_seen: u64 = 0,

    pub fn attach(gpa: Allocator, io: std.Io, h: *Host, cfg: Config) !*Bridge {
        const chip_name = std.mem.span(h.model.device.name());
        const model_label = prettyModelLabel(cfg.model_dir);
        var owned_cache_path = try resolveCachePath(gpa, chip_name, cfg.model_dir, cfg.cache_dir, cfg.no_cache);
        errdefer if (owned_cache_path) |p| gpa.free(p);

        const myelin = try my.Myelin.init(gpa, io, h.model.device, h.model.queue, .{
            .chip_name = chip_name,
            .model_name = model_label,
            .model_dir = cfg.model_dir,
            .cache_path = owned_cache_path,
            .wake_engine = .{ .ctx = &h.host, .call = api.LaneHost.wakeForMyelin },
        });
        owned_cache_path = null; // ownership transferred to myelin.state
        errdefer myelin.deinit(null);

        registerModelWeights(myelin, &h.model.weights);

        const b = try gpa.create(Bridge);
        errdefer gpa.destroy(b);
        b.* = .{
            .gpa = gpa,
            .myelin = myelin,
            .host = h,
            .profile_trace = .{ .queue = h.model.queue, .enabled = false, .report_every = 0 },
            .owns_trace = h.trace == null,
        };
        if (b.owns_trace) h.runner.profile(&b.profile_trace);

        const open_hook: q.myelin_open.Hook = .{ .ctx = b, .dispatch = openDispatchFn };
        h.model.kernels.myelin = .{ .ctx = b, .dispatch = dispatchFn };
        h.model.kernels.myelin_open = open_hook;
        h.runner.gdn.myelin_open = open_hook;
        h.runner.attention.myelin_open = open_hook;
        if (h.model.moe) |*mo| mo.myelin_open = open_hook;
        h.runner.myelin = .{ .ctx = b, .begin = beginRoundFn, .end = endRoundFn };
        h.host.myelin = .{
            .api = .{
                .ctx = b,
                .vtable = &.{
                    .status_json = statusJsonFn,
                    .source_json = sourceJsonFn,
                    .source_open_json = sourceOpenJsonFn,
                    .events_sse = eventsSseFn,
                    .install_json = installJsonFn,
                    .uninstall_json = uninstallJsonFn,
                    .check_json = checkJsonFn,
                    .receipts_json = receiptsJsonFn,
                    .graph_json = graphJsonFn,
                    .inspect_graph_json = inspectGraphJsonFn,
                    .fuse_json = fuseJsonFn,
                    .export_pckg_json = exportPckgJsonFn,
                    .request_profile = requestProfileFn,
                    .set_mode = setModeFn,
                    .set_continuous = setContinuousFn,
                    .rollback = rollbackFn,
                    .trigger_step = triggerStepFn,
                    .reset = resetFn,
                },
            },
            .has_work = hasWorkFn,
            .step = stepFn,
        };
        try myelin.start();
        std.log.info("myelin: active on {s} ({s}, {s}, open-kernel sandbox ready, cache={s})", .{
            chip_name,
            model_label,
            "exact only: output bytes equal to main's at every checked row",
            myelin.state.cache_path orelse "disabled",
        });
        return b;
    }

    pub fn deinit(b: *Bridge, residency: ?mtl.ResidencySet.Follow) void {
        if (b.owns_trace) b.host.runner.profile(null);
        b.host.model.kernels.myelin = null;
        b.host.model.kernels.myelin_open = null;
        b.host.runner.gdn.myelin_open = null;
        b.host.runner.attention.myelin_open = null;
        if (b.host.model.moe) |*mo| mo.myelin_open = null;
        b.host.runner.myelin = null;
        b.host.host.myelin = null;
        b.myelin.deinit(residency);
        b.gpa.destroy(b);
    }

    fn of(ctx: *anyopaque) *Bridge {
        return @ptrCast(@alignCast(ctx));
    }

    fn dispatchFn(
        ctx: *anyopaque,
        n: u32,
        k: u32,
        bits: u8,
        group: u16,
        sk: u8,
        skip: u32,
        cut: [2]u32,
        output_f32: bool,
        prompt: bool,
        external_sums: bool,
        rows: u32,
        long_prompt: bool,
        w: lane.Ref,
        sb: lane.Ref,
        baseline: *const lane.Projection,
    ) *const lane.Projection {
        const b = of(ctx);
        const key: my.ShapeKey = .{
            .n = n,
            .k = k,
            .bits = bits,
            .group = group,
            .sk = sk,
            .skip = skip,
            .cut = cut,
            .output_f32 = output_f32,
            // More rows than one 16-row block is the wide slot's dispatch in any pass: main runs one key for both.
            .phase = if (my.exact.wideSlot(prompt, rows)) .prefill else .decode,
            .external_sums = external_sums,
        };
        return b.myelin.observeAndDispatch(key, rows, long_prompt, .{ .w = w, .sb = sb }, baseline);
    }

    fn openDispatchFn(ctx: *anyopaque, kind_u8: u8, k: u32, n: u32, xs: bool, src: []const u8, baseline: mtl.Pipeline, rows: u32) q.myelin_open.Dispatch {
        const b = of(ctx);
        const okind: my.open_kernels.OpenKind = @fromBackingInt(@intCast(kind_u8));
        const res = blk: {
            if (src.len > 0 or my.tx.hasOpenTarget(b.myelin, okind, k, n, xs)) {
                break :blk b.myelin.observeAndDispatchOpen(okind, k, n, xs, src, baseline, rows);
            }
            const static_src: ?[]const u8 = switch (okind) {
                .gdn_post => q.deltanet_source,
                .attn_norm, .attn_rope, .attn_gate => q.runtime_sources.glue,
                .moe_glu => q.runtime_sources.moe,
                else => null,
            };
            if (static_src) |s| break :blk b.myelin.observeAndDispatchOpen(okind, k, n, xs, s, baseline, rows);
            const qkind: q.quant_gpu.Kind = switch (okind) {
                .norm_xs => .norm,
                .norm_input => .input_norm,
                .mlp_xs => .mlp,
                .xsum => .xsum,
                else => break :blk my.open_kernels.OpenDispatch{ .pipe = baseline },
            };
            const owned = q.quant_gpu.specializedSource(b.gpa, .{ .kind = qkind, .k = k, .n = n, .xs = xs }) catch null;
            defer if (owned) |s| b.gpa.free(s);
            break :blk b.myelin.observeAndDispatchOpen(okind, k, n, xs, owned orelse "", baseline, rows);
        };
        return .{
            .pipe = res.pipe,
            .tg_x = if (res.launch.has_tg) res.launch.tg_x else 0,
            .tg_y = res.launch.tg_y,
            .tg_z = res.launch.tg_z,
            .tgem_bytes = res.launch.tgem_bytes,
        };
    }

    fn beginRoundFn(ctx: *anyopaque) u32 {
        const b = of(ctx);
        const is_prompt = b.host.model.kernels.prompt;
        if (b.owns_trace and !is_prompt) {
            b.decode_rounds_seen += 1;
            const want = b.myelin.state.profile_requested.swap(false, .acq_rel) or (!b.auto_profiled and b.decode_rounds_seen >= 2);
            if (want) {
                b.auto_profiled = true;
                b.profile_trace = .{ .queue = b.host.model.queue, .enabled = true, .report_every = 0 };
                b.profiling_now = true;
            }
        }
        return b.myelin.beginRound();
    }

    fn endRoundFn(ctx: *anyopaque, rows: u32, prompt: bool, gpu_s: f64) void {
        const b = of(ctx);
        if (b.profiling_now) {
            b.profiling_now = false;
            b.profile_trace.enabled = false;
            b.profile_trace.rounds = 1;
            b.myelin.state.mutex.lockUncancelable(b.myelin.io);
            b.myelin.state.model_profile.captureFromTrace(&b.profile_trace, my.state.nowMs(b.myelin.io));
            b.myelin.state.mutex.unlock(b.myelin.io);
            return;
        }
        b.myelin.endRound(rows, prompt, gpu_s);
    }

    fn hasWorkFn(ctx: *anyopaque) bool {
        return of(ctx).myelin.hasEngineWork();
    }

    fn stepFn(ctx: *anyopaque, yield_ctx: ?*anyopaque, should_yield: *const fn (?*anyopaque) bool) bool {
        const b = of(ctx);
        return b.myelin.stepEngineThread(.{ .ctx = yield_ctx, .check = should_yield }, b.host.model.kernels.residency);
    }

    fn statusJsonFn(ctx: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return of(ctx).myelin.renderStatusJson(a) catch return error.OutOfMemory;
    }

    fn sourceJsonFn(ctx: *anyopaque, a: Allocator, shape_id: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.state.copySourceJson(a, shape_id) catch return error.OutOfMemory;
    }

    fn sourceOpenJsonFn(ctx: *anyopaque, a: Allocator, open_id: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.sourceOpenJson(a, open_id) catch return error.OutOfMemory;
    }

    fn eventsSseFn(ctx: *anyopaque, a: Allocator, after_seq: u64, last_seq: *u64) Allocator.Error![]u8 {
        return of(ctx).myelin.state.renderEventsSse(a, after_seq, last_seq);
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
            .force_if_exact = spec.force_if_exact,
        }, a) catch return error.OutOfMemory;
    }

    fn uninstallJsonFn(ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.uninstallTarget(shape_id, open_id, a) catch return error.OutOfMemory;
    }

    fn checkJsonFn(ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.checkTarget(shape_id, open_id, a) catch return error.OutOfMemory;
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

    fn fuseJsonFn(ctx: *anyopaque, a: Allocator, pass_name: []const u8, width: u32) Allocator.Error![]u8 {
        return of(ctx).myelin.runFusionJson(a, pass_name, width) catch return error.OutOfMemory;
    }

    fn exportPckgJsonFn(ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error!?[]u8 {
        return of(ctx).myelin.exportPckgJson(a, shape_id, open_id) catch return error.OutOfMemory;
    }

    fn requestProfileFn(ctx: *anyopaque) void {
        of(ctx).myelin.requestProfile();
    }

    fn setModeFn(ctx: *anyopaque, mode: api.MyelinMode) void {
        of(ctx).myelin.setMode(if (mode == .baseline) .baseline else .myelin);
    }

    fn setContinuousFn(ctx: *anyopaque, enabled: bool) void {
        of(ctx).myelin.setContinuous(enabled);
    }

    fn rollbackFn(ctx: *anyopaque, shape_id: u32) void {
        of(ctx).myelin.requestRollback(shape_id);
    }

    fn triggerStepFn(ctx: *anyopaque) void {
        of(ctx).myelin.triggerStep();
    }

    fn resetFn(ctx: *anyopaque, clear_cache: bool) void {
        of(ctx).myelin.requestReset(clear_cache);
    }
};

fn registerLinear(myelin: *my.Myelin, lin: q.projection.Linear) void {
    if (lin.exlr8 != null or lin.raw != null or lin.runs.len > 0) return;
    if ((lin.bits != 4 and lin.bits != 8) or lin.group != 64) return;
    myelin.registerWeight(
        lin.n,
        lin.k,
        lin.bits,
        @intCast(lin.group),
        .{ .buf = lin.words.buffer, .off = lin.words.offset },
        .{ .buf = lin.pairs.buffer, .off = lin.pairs.offset },
    );
}

fn registerModelWeights(myelin: *my.Myelin, weights: *const q.gpu_weights.Weights) void {
    for (weights.layers) |layer| {
        registerLinear(myelin, layer.gu);
        registerLinear(myelin, layer.down);
        switch (layer.mixer) {
            .linear => |g| {
                registerLinear(myelin, g.qkv);
                registerLinear(myelin, g.zba);
                registerLinear(myelin, g.out);
            },
            .attention => |a| {
                registerLinear(myelin, a.q);
                registerLinear(myelin, a.kv);
                registerLinear(myelin, a.out);
            },
        }
    }
    registerLinear(myelin, weights.head);
}

fn prettyModelLabel(model_dir: []const u8) []const u8 {
    if (model_dir.len == 0) return "qwen27";
    const parent = std.fs.path.dirname(model_dir) orelse return std.fs.path.basename(model_dir);
    if (std.mem.eql(u8, std.fs.path.basename(parent), "snapshots")) {
        if (std.fs.path.dirname(parent)) |gp| {
            const hub = std.fs.path.basename(gp);
            if (std.mem.startsWith(u8, hub, "models--")) {
                const rest = hub["models--".len..];
                if (std.mem.lastIndexOf(u8, rest, "--")) |sep| return rest[sep + 2 ..];
                return rest;
            }
        }
    }
    return std.fs.path.basename(model_dir);
}

fn resolveCachePath(gpa: Allocator, chip: []const u8, model_dir: []const u8, dir_override: ?[]const u8, no_cache: bool) !?[]u8 {
    if (no_cache) return null;
    const hash = try my.genome.cacheIdentityHash(gpa, chip, model_dir, false);
    defer gpa.free(hash);
    if (dir_override) |dir| {
        return try std.fmt.allocPrint(gpa, "{s}/{s}.myelin", .{ std.mem.trimEnd(u8, dir, "/"), hash });
    }
    const home = platform.environment.rawText("HOME") orelse return null;
    return try std.fmt.allocPrint(gpa, "{s}/.cache/tensorfold/myelin/{s}.myelin", .{ std.mem.trimEnd(u8, home, "/"), hash });
}

test "qwen27 myelin: cache_path ownership transfer frees exactly once on pre- or post-init error" {
    const a = std.testing.allocator;
    const Owner = struct {
        path: ?[]u8,
        fn deinit(o: *@This(), gpa: Allocator) void {
            if (o.path) |p| gpa.free(p);
            o.path = null;
        }
    };
    const Flow = struct {
        fn run(gpa: Allocator, fail_init: bool, fail_after: bool) !void {
            var owned_cache_path = try resolveCachePath(gpa, "Apple M5 Max", "/models/qwen27", "/tmp/myelin-test", false);
            errdefer if (owned_cache_path) |p| gpa.free(p);
            if (fail_init) return error.InitFailed;
            var owner: Owner = .{ .path = owned_cache_path };
            owned_cache_path = null;
            errdefer owner.deinit(gpa);
            if (fail_after) return error.BridgeAllocFailed;
            owner.deinit(gpa);
        }
    };
    try std.testing.expectError(error.InitFailed, Flow.run(a, true, false));
    try std.testing.expectError(error.BridgeAllocFailed, Flow.run(a, false, true));
    try Flow.run(a, false, false);
}
