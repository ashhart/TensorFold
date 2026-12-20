//! Day-0 Universal Block Graph Metal Host: serves unseen HF architectures on Day 0 with live Myelin autotuning.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const my = tf.myelin;
const lanes = tf.lanes;
const cache_fit = @import("cache_fit.zig");
const Resident = @import("resident.zig").Resident;
const Allocator = std.mem.Allocator;

fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
    return cache_fit.hostMemory(0, reset_peak);
}

const Host = struct {
    gpa: Allocator,
    io: std.Io,
    model: *my.day0_model.Day0Model,
    myelin: *my.Myelin,
    be: *my.day0_backend.Day0Backend,
    warm: mtl.keepalive.Target = undefined,
    resident: ?Resident = null,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8,

    fn halt(ctx: *anyopaque, reason: []const u8) void {
        of(ctx).host.halt(reason);
    }

    fn close(ctx: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        h.host.stop();
        h.host.myelin = null;
        const follow: ?mtl.ResidencySet.Follow = if (h.resident) |*r| r.follow() else null;
        h.myelin.deinit(follow);
        h.core.deinit();
        if (h.resident) |*r| r.deinit();
        h.resident = null;
        h.cfg.deinit(h.gpa);
        h.be.deinit();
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
        const h = of(ctx);
        const follow: ?mtl.ResidencySet.Follow = if (h.resident) |*r| r.follow() else null;
        return h.myelin.stepEngineThread(.{ .ctx = yctx, .check = yfn }, follow);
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
            .force_if_exact = spec.force_if_exact,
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

/// Opens `o.dir` through the Day-0 auto-engine, leaving the exact Day-0 refusal reason in `why` on refusal.
pub fn tryOpenWithWhy(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, why: *[]const u8) !?api.Opened {
    const admitted = (try my.day0_model.Day0Model.admitted(a, io, o.dir, why)) orelse return null;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const model = my.day0_model.Day0Model.load(gpa, io, o.dir, admitted, why, a) catch |err| {
        if (why.*.len == 0) why.* = try std.fmt.allocPrint(a, "cannot load {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    errdefer model.deinit();

    const requested_ctx: i64 = o.context orelse @as(i64, @intCast(@min(model.cfg.max_pos, 4096)));
    if (requested_ctx <= 0 or requested_ctx > model.cfg.max_pos) {
        why.* = try std.fmt.allocPrint(a, "--context {d} exceeds Day-0's {d}-token window for this checkpoint", .{ requested_ctx, model.cfg.max_pos });
        model.deinit();
        return null;
    }
    const ctx_win: u32 = @intCast(requested_ctx);
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);

    const chip_name = std.mem.span(model.device.name());
    const tuning_on = tuningEnabled(o);
    var owned_cache_path = try resolveCachePath(gpa, io, chip_name, tuning_on, o.myelin_cache_dir, o.myelin_no_cache);
    errdefer if (owned_cache_path) |p| gpa.free(p);

    const myelin = try my.Myelin.init(gpa, io, model.device, model.queue, .{
        .chip_name = chip_name,
        .model_name = model.graph.arch(),
        .model_dir = o.dir,
        .cache_path = owned_cache_path,
        .wake_engine = .{ .ctx = &h.host, .call = api.LaneHost.wakeForMyelin },
    });
    owned_cache_path = null; // ownership transferred to myelin.state
    errdefer myelin.deinit(null);

    const be = try my.day0_backend.Day0Backend.init(gpa, model, myelin, ctx_win);
    errdefer be.deinit();

    var cfg = try lanes.Config.init(gpa, be.facts(), 1, 0);
    errdefer cfg.deinit(gpa);

    var mixer_buf: [64]u8 = undefined;
    var weight_buf: [32]u8 = undefined;
    const mixer_label = describeMixers(&mixer_buf, &model.graph, model.cfg.experts, model.cfg.active_experts);
    const weight_label = describeWeights(&weight_buf, model.cfg.quant_bits, model.cfg.quant_group);
    const cache_label = myelin.day0_tuner.cache_path orelse myelin.state.cache_path orelse "disabled";
    const weight_gib = @as(f64, @floatFromInt(model.weight_bytes)) / (1 << 30);

    const tuner_label = if (tuning_on) "live 0-ULP autotuner ON" else "baseline kernels (--no-myelin)";
    const startup = try std.fmt.allocPrint(
        gpa,
        "Myelin Day-0 ({s}, {d}L {s}, {s}, {d:.2} GiB, ctx {d}; {s}, cache={s})",
        .{ model.graph.arch(), model.cfg.layers, mixer_label, weight_label, weight_gib, ctx_win, tuner_label, cache_label },
    );
    errdefer gpa.free(startup);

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
        .structures = true,
        .startup = h.startup,
    });
    h.host.memory = .{ .ctx = h, .read = readMemory };
    {
        var list: std.ArrayList(mtl.Buffer) = .empty;
        defer list.deinit(gpa);
        try list.appendSlice(gpa, model.weight_bufs.items);
        try list.append(gpa, model.zero_bias);
        try mtl.resident.fields.append(gpa, &list, h.be);
        h.resident = try Resident.hold(gpa, io, model.device, model.queue, list.items, "day0");
        h.warm = if (h.resident) |*r| r.target() else .{ .queue = model.queue };
    }
    errdefer {
        if (h.resident) |*r| r.deinit();
        h.resident = null;
    }
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    if (tuning_on) {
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
    }
    try h.host.start();
    std.log.info("myelin day0: serving {s} ({s}, {d}L {s}, {s}, {d:.2} GiB, ctx {d}) on {s} (cache={s})", .{
        o.model_type,
        model.graph.arch(),
        model.cfg.layers,
        mixer_label,
        weight_label,
        weight_gib,
        ctx_win,
        chip_name,
        cache_label,
    });
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}

/// Day-0 auto-engine entry point for unclaimed architectures or explicit `--myelin-day0` serves.
pub fn tryOpen(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    var why: []const u8 = "";
    if (try tryOpenWithWhy(a, gpa, io, o, &why)) |opened| return opened;
    if (o.myelin_day0) {
        problem.* = try std.fmt.allocPrint(a, "Myelin Day-0 cannot serve {s} ({s}): {s}", .{ o.dir, o.model_type, why });
    } else {
        problem.* = try std.fmt.allocPrint(a, "{s} (Myelin Day-0: {s})", .{ try @import("no_backend.zig").message(a, o.model_type), why });
    }
    return null;
}

/// Checks flags Day-0 Metal refuses before touching checkpoint files or the GPU.
pub fn flagRefusal(o: api.Open) ?[]const u8 {
    if (o.vision != null) return "--vision: Day-0 serves text checkpoints only; serve without --vision";
    if (o.slide) return "--slide: Day-0 checkpoints do not learn yet; serve without --slide";
    if (o.kv8) return "--kv-cache fp8: Day-0 keeps exact BF16 KV caches only; serve without --kv-cache fp8";
    if (o.prompt_int8) return "--prompt-precision int8: Day-0 keeps exact BF16 activations only";
    if (o.drafter != null and o.drafts) return "--drafter: Day-0 serves target models without a drafter";
    if (o.loops != null) return "--loops: Day-0 does not serve recurrent-loop checkpoints";
    if (o.tp > 1) return "--tp: Day-0 serves single-GPU checkpoints only";
    if (o.rank != 0) return "--rank: Day-0 serves single-GPU checkpoints only";
    if (o.rope_yarn != null) return "--rope-yarn: Day-0 reads RoPE scaling from config.json only";
    if (o.speed_up != null) return "--speed-up: Day-0 serves single-machine checkpoints only";
    if (o.learn != null) return "--learn: Day-0 does not keep learned prompt states on disk yet";
    if (o.recall) return "--recall: Day-0 does not serve Recall draft records yet";
    if (o.spill != .off) return "--spill-gib: Day-0 does not spill KV states to disk yet";
    if (o.variant != null) return "--variant: Day-0 serves checkpoint weights directly without a variant selector";
    return null;
}

/// Day-0 auto-engine entry point for explicit `--myelin-day0` serves, rejecting unsupported flags cleanly.
pub fn tryOpenExplicit(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (flagRefusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return tryOpen(a, gpa, io, o, problem);
}

/// Flags Day-0 does not serve; when set, a handwritten family's refusal stands instead of falling back.
pub fn day0DisallowedFlag(o: api.Open) bool {
    return flagRefusal(o) != null;
}

/// Day-0 live 0-ULP tuning and `/v1/myelin` API are on by default on Day-0 unless `--no-myelin` is passed.
pub fn tuningEnabled(o: api.Open) bool {
    return !o.myelin_off;
}

/// Falls back to Myelin Day-0 when a handwritten Metal family cannot serve a checkpoint's geometry or variant.
pub fn openOrDay0(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8, primary: ?api.Opened) !?api.Opened {
    if (primary) |opened| return opened;
    if (o.myelin_no_day0 or day0DisallowedFlag(o)) return null;
    const orig = problem.*;
    if (std.mem.startsWith(u8, orig, "--")) return null;
    var day0_why: []const u8 = "";
    if (try tryOpenWithWhy(a, gpa, io, o, &day0_why)) |opened| return opened;
    if (orig.len == 0) {
        problem.* = if (day0_why.len > 0)
            try std.fmt.allocPrint(a, "Myelin Day-0 cannot serve {s}: {s}", .{ o.dir, day0_why })
        else
            try @import("no_backend.zig").message(a, o.model_type);
    } else if (day0_why.len > 0 and !std.mem.eql(u8, day0_why, "Day-0 cannot read config.json")) {
        problem.* = try std.fmt.allocPrint(a, "{s} (Myelin Day-0 fallback also refused: {s})", .{ orig, day0_why });
    } else {
        problem.* = orig;
    }
    return null;
}

/// Verifies zero-chore Day-0 auto-fallback, `--no-myelin-day0` opt-out, and explicit `--myelin-day0` flag gates.
pub fn checkAutoFallback(open_fn: *const fn (Allocator, Allocator, std.Io, api.Open, *[]const u8) anyerror!?api.Opened, prompt_int8_refusal: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var why: []const u8 = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "deepseek_v42" }, &why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "deepseek_v42") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "Myelin Day-0:") != null);

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "deepseek_v42", .myelin_no_day0 = true }, &why)) == null);
    try std.testing.expect(std.mem.indexOf(u8, why, "deepseek_v42") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "Myelin Day-0:") == null);

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "llama", .myelin_day0 = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "Myelin Day-0 cannot serve missing-day0-dir (llama):");

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "llama", .myelin_day0 = true, .vision = .{} }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "--vision:");

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "llama", .myelin_day0 = true, .prompt_int8 = true }, &why)) == null);
    try std.testing.expectEqualStrings(prompt_int8_refusal, why);

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "llama", .myelin_day0 = true, .slide = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "--slide:");

    why = "";
    try std.testing.expect((try open_fn(a, std.testing.allocator, io, .{ .dir = "missing-day0-dir", .model_type = "qwen3_5", .myelin_day0 = true, .slide = true }, &why)) == null);
    try std.testing.expectStringStartsWith(why, "--slide:");
}

/// Lowercase alphanumeric + `-` hardware slug from Metal device name (e.g. `Apple M5 Max` -> `apple-m5-max`).
pub fn chipSlug(buf: *[64]u8, chip_name: []const u8) []const u8 {
    var n: usize = 0;
    for (chip_name) |ch| {
        if (n >= buf.len) break;
        if (std.ascii.isAlphanumeric(ch)) {
            buf[n] = std.ascii.toLower(ch);
            n += 1;
        } else if (n > 0 and buf[n - 1] != '-') {
            buf[n] = '-';
            n += 1;
        }
    }
    while (n > 0 and buf[n - 1] == '-') n -= 1;
    if (n == 0) {
        const fallback = "metal";
        @memcpy(buf[0..fallback.len], fallback);
        return buf[0..fallback.len];
    }
    return buf[0..n];
}

/// Resolves `<dir>/myelin-<chip>.myelin` or `$HOME/.cache/tensorfold/myelin/myelin-<chip>.myelin`.
pub fn resolveCachePath(gpa: Allocator, io: std.Io, chip_name: []const u8, tuning_on: bool, dir_override: ?[]const u8, no_cache: bool) !?[]u8 {
    return resolveCachePathWithHome(gpa, io, chip_name, tuning_on, dir_override, no_cache, platform.environment.rawText("HOME"));
}

/// Pure helper resolving Day-0 Metal cache path with explicit `home_opt` for deterministic host tests.
pub fn resolveCachePathWithHome(gpa: Allocator, io: std.Io, chip_name: []const u8, tuning_on: bool, dir_override: ?[]const u8, no_cache: bool, home_opt: ?[]const u8) !?[]u8 {
    if (!tuning_on or no_cache) return null;
    var slug_buf: [64]u8 = undefined;
    const slug = chipSlug(&slug_buf, chip_name);
    if (dir_override) |raw| {
        const dir = std.mem.trimEnd(u8, raw, "/");
        if (dir.len == 0) return null;
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
        return try std.fmt.allocPrint(gpa, "{s}/myelin-{s}.myelin", .{ dir, slug });
    }
    const home = std.mem.trimEnd(u8, home_opt orelse return null, "/");
    if (home.len == 0) return null;
    const cache_dir = try std.fmt.allocPrint(gpa, "{s}/.cache/tensorfold/myelin", .{home});
    defer gpa.free(cache_dir);
    std.Io.Dir.cwd().createDirPath(io, cache_dir) catch {};
    return try std.fmt.allocPrint(gpa, "{s}/myelin-{s}.myelin", .{ cache_dir, slug });
}

fn describeMixers(buf: *[64]u8, graph: *const my.block_graph.BlockGraph, experts: u32, active_experts: u32) []const u8 {
    var has_gqa = false;
    var has_gdn = false;
    var has_conv = false;
    var has_mamba = false;
    var has_mla = false;
    var has_dsa = false;
    if (graph.valid and graph.template_count > 0) {
        for (graph.templates[0..graph.template_count]) |tpl| switch (tpl.mixer) {
            .gqa => has_gqa = true,
            .gdn => has_gdn = true,
            .short_conv => has_conv = true,
            .mamba2 => has_mamba = true,
            .mla => has_mla = true,
            .dsa => has_dsa = true,
        };
    } else {
        has_gqa = true;
    }
    const base: []const u8 = if (has_gdn and has_gqa)
        "Hybrid DeltaNet+GQA"
    else if (has_conv and has_gqa)
        "Hybrid ShortConv+GQA"
    else if (has_mamba and has_gqa)
        "Hybrid Mamba2+GQA"
    else if (has_gdn)
        "DeltaNet"
    else if (has_conv)
        "ShortConv"
    else if (has_mla)
        "MLA"
    else if (has_dsa)
        "DSA"
    else
        "GQA";
    if (experts > 0) {
        return std.fmt.bufPrint(buf, "{s}+MoE({d}x{d})", .{ base, experts, active_experts }) catch base;
    }
    return base;
}

fn describeWeights(buf: *[32]u8, quant_bits: u8, quant_group: u16) []const u8 {
    if (quant_bits == 16) return "BF16";
    return std.fmt.bufPrint(buf, "MLX {d}-bit g{d}", .{ quant_bits, quant_group }) catch "MLX quantized";
}

test "day0 host: chipSlug normalizes Apple Silicon names cleanly" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("apple-m5-max", chipSlug(&buf, "Apple M5 Max"));
    try std.testing.expectEqualStrings("apple-m3-ultra", chipSlug(&buf, "Apple M3 Ultra"));
    try std.testing.expectEqualStrings("apple-m4-pro", chipSlug(&buf, "  Apple  M4_Pro! "));
    try std.testing.expectEqualStrings("metal", chipSlug(&buf, ""));
    try std.testing.expectEqualStrings("metal", chipSlug(&buf, "---"));
}

test "day0 host: live tuning and HOME cache default on and honor --no-myelin, --myelin-no-cache, and override dir" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    try std.testing.expect(tuningEnabled(.{ .dir = root, .model_type = "deepseek_v42" }));
    try std.testing.expect(tuningEnabled(.{ .dir = root, .model_type = "llama", .myelin_day0 = true }));
    try std.testing.expect(!tuningEnabled(.{ .dir = root, .model_type = "llama", .myelin_day0 = true, .myelin_off = true }));

    try std.testing.expectEqual(@as(?[]u8, null), try resolveCachePathWithHome(a, io, "Apple M5 Max", false, root, false, root));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveCachePathWithHome(a, io, "Apple M5 Max", true, root, true, root));
    try std.testing.expectEqual(@as(?[]u8, null), try resolveCachePathWithHome(a, io, "Apple M5 Max", true, null, false, null));

    const custom_dir = try std.fmt.allocPrint(a, "{s}/custom-myelin", .{root});
    defer a.free(custom_dir);
    const custom = (try resolveCachePathWithHome(a, io, "Apple M5 Max", true, custom_dir, false, root)).?;
    defer a.free(custom);
    try std.testing.expectStringEndsWith(custom, "/custom-myelin/myelin-apple-m5-max.myelin");
    var d1 = try std.Io.Dir.cwd().openDir(io, custom_dir, .{});
    d1.close(io);

    const def = (try resolveCachePathWithHome(a, io, "Apple M4 Pro", true, null, false, root)).?;
    defer a.free(def);
    try std.testing.expectStringEndsWith(def, "/.cache/tensorfold/myelin/myelin-apple-m4-pro.myelin");
    const def_dir = try std.fmt.allocPrint(a, "{s}/.cache/tensorfold/myelin", .{root});
    defer a.free(def_dir);
    var d2 = try std.Io.Dir.cwd().openDir(io, def_dir, .{});
    d2.close(io);
}

test "day0 host: startup labels report mixers, MoE and weight quantization accurately" {
    var mbuf: [64]u8 = undefined;
    var wbuf: [32]u8 = undefined;
    var g: my.block_graph.BlockGraph = .{ .valid = true, .template_count = 1 };
    g.templates[0] = .{ .name = "GQA", .mixer = .gqa, .pos = .rope, .ffn = .dense_swiglu, .layer_count = 24 };
    try std.testing.expectEqualStrings("GQA", describeMixers(&mbuf, &g, 0, 0));
    try std.testing.expectEqualStrings("BF16", describeWeights(&wbuf, 16, 64));

    g.template_count = 2;
    g.templates[0] = .{ .name = "GDN", .mixer = .gdn, .pos = .rope, .ffn = .moe_swiglu, .layer_count = 18 };
    g.templates[1] = .{ .name = "GQA", .mixer = .gqa, .pos = .rope, .ffn = .moe_swiglu, .layer_count = 6 };
    try std.testing.expectEqualStrings("Hybrid DeltaNet+GQA+MoE(64x8)", describeMixers(&mbuf, &g, 64, 8));
    try std.testing.expectEqualStrings("MLX 4-bit g64", describeWeights(&wbuf, 4, 64));
}
