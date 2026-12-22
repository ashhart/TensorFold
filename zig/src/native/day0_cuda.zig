//! Day-0 Universal CUDA Host: auto-serves unclaimed HF architectures via NVRTC JIT with live 0-ULP autotuning.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const family_memory = @import("cuda_family_memory.zig");
const my = cuda.myelin;
const be = lanes.backend;
const Allocator = std.mem.Allocator;

threadlocal var day0_bound: ?*const cuda.Context = null;

fn nowNs(io: std.Io) i64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

/// Checks flags Day-0 CUDA refuses before touching checkpoint files or the CUDA driver.
pub fn flagRefusal(o: api.Open) ?[]const u8 {
    if (o.slide) return "--slide: Day-0 CUDA checkpoints do not learn on CUDA yet";
    if (o.kv8) return "--kv-cache fp8: Day-0 CUDA keeps exact BF16/FP16 KV caches only";
    if (o.prompt_int8) return "--prompt-precision int8: Day-0 CUDA keeps exact BF16/FP16 activations only";
    if (o.vision != null) return "--vision: Day-0 CUDA serves text generation only";
    if (o.drafter != null) return "--drafter: Day-0 CUDA serves target models without a drafter";
    if (o.tp != 1) return "--tp: Day-0 CUDA serves single-GPU checkpoints only";
    if (o.rank != 0) return "--rank: Day-0 CUDA serves single-GPU rank 0 checkpoints only";
    if (o.loops != null) return "--loops: Day-0 CUDA does not serve recurrent-loop checkpoints";
    if (o.record != null) return "--record: Day-0 CUDA does not record drafter features";
    if (o.learn != null) return "--learn: Day-0 CUDA does not persist learned prompt states";
    if (o.learn_conversations) return "--learn-conversations: Day-0 CUDA does not persist conversation states";
    if (o.recall) return "--recall: Day-0 CUDA does not attach Recall records";
    if (o.spill != .off) return "--spill-gib: Day-0 CUDA does not spill prompt states to disk";
    if (o.variant != null) return "--variant: Day-0 CUDA does not load EXLR8 variant manifests";
    if (o.rope_yarn != null) return "--rope-yarn: Day-0 CUDA does not override YaRN scaling";
    if (o.speed_up != null) return "--speed-up: Day-0 CUDA does not serve speculative speed-up adapters";
    return null;
}

const Host = struct {
    gpa: Allocator,
    io: std.Io,
    driver: cuda.Driver,
    ctx: cuda.Context,
    nv: my.nvrtc.Nvrtc,
    model: *my.day0_model.Day0CudaModel,
    tuner: my.day0_tuner.Day0CudaTuner,
    engine: *my.day0_backend.Day0CudaEngine,
    capacity: u32,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *my.day0_backend.StreamCache) = .empty,
    values: []f32,
    tokens: [256]u32 = @splat(0),
    next_tok: u64 = 0,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8,
    continuous: bool = true,
    baseline_only: bool = false,

    fn of(p: *anyopaque) *Host {
        return @ptrCast(@alignCast(p));
    }

    fn bind(h: *Host) void {
        if (day0_bound != &h.ctx) {
            h.ctx.makeCurrent() catch |e| std.log.err("day0_cuda cuCtxSetCurrent: {s}", .{@errorName(e)});
            day0_bound = &h.ctx;
        }
    }

    fn initThread(p: *anyopaque) !void {
        const h = of(p);
        try h.ctx.makeCurrent();
        day0_bound = &h.ctx;
    }

    fn halt(p: *anyopaque, reason: []const u8) void {
        of(p).host.halt(reason);
    }

    fn freeCache(h: *Host, c: *my.day0_backend.StreamCache) void {
        if (c.has_paged_slot) {
            h.engine.paged_kv.releaseStream(c.paged_slot);
            c.has_paged_slot = false;
        }
        c.deinitHost(h.gpa);
        c.deinit();
        h.gpa.destroy(c);
    }

    fn close(p: *anyopaque) void {
        const h = of(p);
        h.host.stop();
        h.host.myelin = null;
        h.bind();
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        var it = h.caches.valueIterator();
        while (it.next()) |c| h.freeCache(c.*);
        h.caches.deinit(h.gpa);
        h.gpa.free(h.values);
        h.engine.deinit();
        h.tuner.deinit();
        h.model.deinit();
        h.nv.close();
        h.ctx.deinit();
        day0_bound = null;
        h.driver.close();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }

    fn facts() lanes.Model {
        return .{ .exact_width = 1, .gpu_tokens = false, .hidden_rows = false, .batch_rows = 1, .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = 1, .streams_exact = true };
    }

    fn backend(h: *Host) be.Backend {
        return .{
            .ptr = h,
            .vtable = &.{
                .prefill = prefillFn,
                .first = firstFn,
                .first_masked = firstMaskedFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .first_row = firstRowFn,
                .held = heldFn,
            },
        };
    }

    fn draw(h: *Host, cache: *const my.day0_backend.StreamCache, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const s_opt = if (sampling) |t| (if (t.temperature > 0) t else null) else null;
        if (s_opt == null and mask.len == 0) return h.engine.readArgmax(cache);
        try h.engine.downloadLogitsF32(cache, h.values);
        if (s_opt == null) {
            var best: usize = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (h.values, 0..) |v, id| {
                if (!lanes.grammar.allows(mask, id)) continue;
                if (v > best_v) {
                    best_v = v;
                    best = id;
                }
            }
            return @intCast(best);
        }
        if (mask.len > 0) {
            for (h.values, 0..) |*v, id| if (!lanes.grammar.allows(mask, id)) {
                v.* = -std.math.inf(f32);
            };
        }
        return lanes.gpu_full.sample(h.gpa, h.values, s_opt.?, @intCast(position), null);
    }

    fn prefillFn(p: *anyopaque, stream: *lanes.Stream) !void {
        const h = of(p);
        h.bind();
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > h.capacity) return error.InvalidDay0Prompt;
        const cap: u32 = @intCast(@min(h.capacity, ids.len + stream.max_new + 2));
        const cache = try h.gpa.create(my.day0_backend.StreamCache);
        errdefer h.gpa.destroy(cache);
        cache.* = try my.day0_backend.StreamCache.init(&h.driver, h.model, cap);
        errdefer {
            if (cache.has_paged_slot) h.engine.paged_kv.releaseStream(cache.paged_slot);
            cache.deinitHost(h.gpa);
            cache.deinit();
        }
        try h.engine.forwardPrefill(cache, ids, 0, true, nowNs(h.io));
        try insertCache(&h.caches, h.gpa, &h.engine.paged_kv, stream, cache);
        errdefer _ = h.caches.remove(stream);
        lanes.prefill_widths.completed(h.gpa, stream, ids.len);
    }

    fn insertCache(map: anytype, gpa: Allocator, paged_kv: anytype, stream: *lanes.Stream, cache: anytype) !void {
        if (map.fetchRemove(stream)) |old| {
            if (@hasField(@TypeOf(old.value.*), "has_paged_slot") and old.value.has_paged_slot) {
                paged_kv.releaseStream(old.value.paged_slot);
                old.value.has_paged_slot = false;
            }
            if (@hasDecl(@TypeOf(old.value.*), "deinitHost")) old.value.deinitHost(gpa);
            old.value.deinit();
            gpa.destroy(old.value);
        }
        try map.put(gpa, stream, cache);
    }

    fn firstFn(p: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return firstMaskedFn(p, stream, position, &.{});
    }

    fn firstMaskedFn(p: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const h = of(p);
        h.bind();
        const cache = h.caches.get(stream) orelse return error.UnknownDay0Stream;
        const id = h.next_tok;
        h.next_tok += 1;
        h.tokens[id % h.tokens.len] = try h.draw(cache, stream.sampling, position, mask);
        return id;
    }

    fn queueFn(p: *anyopaque, stream: *lanes.Stream, f: be.Feed, position: u64) !u64 {
        const h = of(p);
        h.bind();
        const cache = h.caches.get(stream) orelse return error.UnknownDay0Stream;
        const tok = switch (f) {
            .handle => |id| h.tokens[id % h.tokens.len],
            .value => |v| v,
        };
        try h.engine.forwardToken(cache, tok, cache.len, true, nowNs(h.io));
        const out = h.next_tok;
        h.next_tok += 1;
        h.tokens[out % h.tokens.len] = try h.draw(cache, stream.sampling, position, &.{});
        return out;
    }

    fn readFn(p: *anyopaque, id: u64) !u32 {
        return of(p).tokens[id % 256];
    }

    fn verifyFn(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const h = of(p);
        h.bind();
        const words = (h.model.cfg.vocab + 31) / 32;
        for (windows, out) |w, o| {
            const cache = h.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            try h.engine.forwardToken(cache, w.pending, cache.len, true, nowNs(h.io));
            const mask = if (w.masks.len >= words) w.masks[0..words] else &.{};
            o.sampled[0] = try h.draw(cache, w.stream.sampling, w.positions[0], mask);
        }
    }

    fn keepFn(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const h = of(p);
        for (windows, paths) |w, path| {
            const cache = h.caches.get(w.stream) orelse return error.UnknownDay0Stream;
            if (path.len < w.rows() and cache.len >= w.rows() - path.len) cache.len -= @intCast(w.rows() - path.len);
        }
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.Day0NoDrafter;
    }

    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.Day0NoHeld;
    }

    fn firstRowFn(p: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const h = of(p);
        h.bind();
        const cache = h.caches.get(stream) orelse return error.UnknownDay0Stream;
        return .{ .token = try h.engine.readArgmax(cache), .logprob = 0 };
    }

    fn releaseFn(p: *anyopaque, stream: *lanes.Stream) void {
        const h = of(p);
        h.bind();
        if (h.caches.fetchRemove(stream)) |e| h.freeCache(e.value);
    }

    fn hasWorkFn(p: *anyopaque) bool {
        const h = of(p);
        if (h.baseline_only or !h.continuous) return false;
        return h.tuner.shouldStep(nowNs(h.io));
    }

    fn stepFn(p: *anyopaque, yctx: ?*anyopaque, yfn: *const fn (?*anyopaque) bool) bool {
        const h = of(p);
        if (h.baseline_only or !h.continuous or yfn(yctx)) return false;
        h.bind();
        const res = h.engine.maybeStepTuner(nowNs(h.io)) catch return false;
        return res != null;
    }

    fn statusJsonFn(p: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return of(p).tuner.renderStatusJson(a) catch return error.OutOfMemory;
    }

    fn exportPckgJsonFn(p: *anyopaque, a: Allocator, _: u32, oid: u32) Allocator.Error!?[]u8 {
        const h = of(p);
        if (oid >= h.tuner.target_count) return null;
        return h.tuner.renderPckgJson(a, oid) catch return null;
    }

    fn emptyJsonFn(_: *anyopaque, a: Allocator) Allocator.Error![]u8 {
        return a.dupe(u8, "{}");
    }

    fn nullSourceFn(_: *anyopaque, _: Allocator, _: u32) Allocator.Error!?[]u8 {
        return null;
    }

    fn emptySseFn(_: *anyopaque, a: Allocator, after: u64, last: *u64) Allocator.Error![]u8 {
        last.* = after;
        return a.dupe(u8, "");
    }

    fn stubInstallFn(_: *anyopaque, a: Allocator, _: api.MyelinInstallSpec) Allocator.Error![]u8 {
        return a.dupe(u8, "{\"ok\":false,\"error\":\"use Day-0 CUDA autotuner\"}");
    }

    fn stubTargetFn(_: *anyopaque, a: Allocator, _: u32, _: u32) Allocator.Error![]u8 {
        return a.dupe(u8, "{\"ok\":true}");
    }

    fn stubDirFn(_: *anyopaque, a: Allocator, _: []const u8) Allocator.Error![]u8 {
        return a.dupe(u8, "{}");
    }

    fn stubFuseFn(_: *anyopaque, a: Allocator, _: []const u8, _: u32) Allocator.Error![]u8 {
        return a.dupe(u8, "{\"ok\":false}");
    }

    fn noopFn(_: *anyopaque) void {}

    fn setModeFn(p: *anyopaque, m: api.MyelinMode) void {
        of(p).baseline_only = (m == .baseline);
    }

    fn setContinuousFn(p: *anyopaque, on: bool) void {
        of(p).continuous = on;
    }

    fn rollbackFn(p: *anyopaque, sid: u32) void {
        _ = of(p).tuner.undo(sid);
    }

    fn resetFn(_: *anyopaque, _: bool) void {}
};

fn openInternal(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, why: *[]const u8, silent_missing: bool) !?api.Opened {
    if (flagRefusal(o)) |ref| {
        why.* = ref;
        return null;
    }
    var admit_why: []const u8 = "";
    const cfg = (try my.day0_model.Day0CudaModel.admitted(a, io, o.dir, &admit_why)) orelse {
        if (silent_missing and std.mem.eql(u8, admit_why, "cannot read config.json")) return null;
        why.* = admit_why;
        return null;
    };
    const req_ctx: i64 = o.context orelse @as(i64, @intCast(@min(cfg.max_pos, 4096)));
    if (req_ctx <= 0 or req_ctx > cfg.max_pos) {
        why.* = try std.fmt.allocPrint(a, "--context {d} exceeds Day-0 CUDA's {d}-token window", .{ req_ctx, cfg.max_pos });
        return null;
    }
    const ctx_win: u32 = @intCast(req_ctx);

    const h = try gpa.create(Host);
    var opened = false;
    defer if (!opened) gpa.destroy(h);

    h.driver = cuda.Driver.open() catch |e| {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA: no CUDA driver ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) h.driver.close();
    h.ctx = cuda.Context.init(&h.driver, @intCast(o.device orelse 0)) catch |e| {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA: cannot initialize CUDA context ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) {
        h.ctx.deinit();
        day0_bound = null;
    };
    day0_bound = &h.ctx;

    h.nv = my.nvrtc.Nvrtc.open() catch |e| {
        why.* = try std.fmt.allocPrint(a, "Day-0 CUDA requires libnvrtc at runtime ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) h.nv.close();

    const sm = try h.ctx.capability();
    var name_buf: [128]u8 = undefined;
    const chip_name = h.ctx.name(&name_buf) catch "NVIDIA GPU";
    var optin: c_int = 49152;
    _ = h.driver.api.cuDeviceGetAttribute(&optin, .max_shared_memory_per_block_optin, h.ctx.device);
    const max_smem: u32 = @intCast(@max(optin, 49152));

    var load_why: []const u8 = "";
    h.model = my.day0_model.Day0CudaModel.load(gpa, io, &h.driver, &h.nv, sm, o.dir, cfg, &load_why, a) catch |e| {
        why.* = if (load_why.len > 0) load_why else try std.fmt.allocPrint(a, "Day-0 CUDA load failed ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) h.model.deinit();

    const arch = if (cfg.model_type.len > 0) cfg.model_type else o.model_type;
    const tuning_on = tuningEnabled(o);
    const cache_on = cacheEnabled(o);
    h.tuner = try my.day0_tuner.Day0CudaTuner.init(gpa, io, sm, chip_name, arch, o.dir, max_smem, if (cache_on) o.myelin_cache_dir else null, cache_on);
    defer if (!opened) h.tuner.deinit();
    h.engine = try my.day0_backend.Day0CudaEngine.init(gpa, &h.driver, &h.nv, h.model, &h.tuner);
    defer if (!opened) h.engine.deinit();
    h.values = try gpa.alloc(f32, cfg.vocab);
    defer if (!opened) gpa.free(h.values);
    h.cfg = try lanes.Config.init(gpa, Host.facts(), 1, 0);
    defer if (!opened) h.cfg.deinit(gpa);

    const w_gib = @as(f64, @floatFromInt(h.model.weight_bytes)) / (1 << 30);
    const cache_label = h.tuner.cache.path orelse "disabled";
    const tuner_label = if (tuning_on) "live 0-ULP NVRTC autotuner ON" else "baseline kernels (pass --myelin to enable tuning and API)";
    h.startup = try std.fmt.allocPrint(gpa, "Myelin Day-0 CUDA ({s}, {d}L, {d:.2} GiB, ctx {d} on {s} sm_{d}; {s}, cache={s})", .{ arch, cfg.layers, w_gib, ctx_win, chip_name, sm, tuner_label, cache_label });
    defer if (!opened) gpa.free(h.startup);

    h.gpa = gpa;
    h.io = io;
    h.capacity = ctx_win;
    h.caches = .empty;
    h.tokens = @splat(0);
    h.next_tok = 0;
    h.clock = .{ .io = io };
    h.continuous = tuning_on;
    h.baseline_only = !tuning_on;
    h.core = lanes.Engine.init(gpa, &h.cfg, h.backend(), h.clock.clock());
    defer if (!opened) h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{ .lanes = 1, .context_window = ctx_win, .prefill_step = 64, .structures = true, .startup = h.startup });
    h.host.on_thread = .{ .ctx = h, .run = Host.initThread };
    h.host.memory = .{ .read = family_memory.read };
    if (tuning_on) {
        h.host.myelin = .{
            .api = .{
                .ctx = h,
                .vtable = &.{
                    .status_json = Host.statusJsonFn,
                    .source_json = Host.nullSourceFn,
                    .source_open_json = Host.nullSourceFn,
                    .events_sse = Host.emptySseFn,
                    .install_json = Host.stubInstallFn,
                    .uninstall_json = Host.stubTargetFn,
                    .check_json = Host.stubTargetFn,
                    .receipts_json = Host.emptyJsonFn,
                    .graph_json = Host.emptyJsonFn,
                    .inspect_graph_json = Host.stubDirFn,
                    .fuse_json = Host.stubFuseFn,
                    .export_pckg_json = Host.exportPckgJsonFn,
                    .request_profile = Host.noopFn,
                    .set_mode = Host.setModeFn,
                    .set_continuous = Host.setContinuousFn,
                    .rollback = Host.rollbackFn,
                    .trigger_step = Host.noopFn,
                    .reset = Host.resetFn,
                },
            },
            .has_work = Host.hasWorkFn,
            .step = Host.stepFn,
        };
    }
    try h.host.start();
    opened = true;
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}

/// Day-0 CUDA live tuning and `/v1/myelin` API activate only when `--myelin` is passed.
pub fn tuningEnabled(o: api.Open) bool {
    return o.myelin;
}

/// Day-0 CUDA disk caching requires `--myelin`, an explicit `--myelin-cache-dir`, and no `--myelin-no-cache`.
pub fn cacheEnabled(o: api.Open) bool {
    const dir = o.myelin_cache_dir orelse return false;
    return o.myelin and !o.myelin_no_cache and dir.len > 0;
}

/// Explicit `--myelin-day0` open entry point on CUDA.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    var why: []const u8 = "";
    if (try openInternal(a, gpa, io, o, &why, false)) |opened| return opened;
    problem.* = try std.fmt.allocPrint(a, "Myelin Day-0 CUDA cannot serve {s} ({s}): {s}", .{ o.dir, o.model_type, why });
    return null;
}

/// Zero-flag automatic fallback for unclaimed CUDA architectures; stays silent if `config.json` is absent.
pub fn tryOpenFallback(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    var why: []const u8 = "";
    if (try openInternal(a, gpa, io, o, &why, true)) |opened| return opened;
    if (why.len > 0) problem.* = try std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet (Myelin Day-0 CUDA: {s})", .{ o.model_type, why });
    return null;
}

test "day0 cuda fallback: refuses unsupported flags before device access and preserves missing-dir fallback" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var problem: []const u8 = "";
    const missing = try tryOpenFallback(a, std.testing.allocator, io, .{ .dir = "/missing-day0-cuda-dir", .model_type = "unseen_arch" }, &problem);
    try std.testing.expect(missing == null);
    try std.testing.expectEqualStrings("", problem);

    const kv8 = try open(a, std.testing.allocator, io, .{ .dir = "/missing-day0-cuda-dir", .model_type = "olmo2", .kv8 = true, .myelin_day0 = true }, &problem);
    try std.testing.expect(kv8 == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "--kv-cache fp8") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"bad_arch\",\"encoder_config\":{}}" });
    problem = "";
    const bad = try tryOpenFallback(a, std.testing.allocator, io, .{ .dir = dir, .model_type = "bad_arch" }, &problem);
    try std.testing.expect(bad == null);
    try std.testing.expect(std.mem.indexOf(u8, problem, "encoder_config") != null);
}

test "day0 cuda fallback: prefill cache error unwind never leaves dangling map entry" {
    const DummyPaged = struct {
        released_slot: ?u32 = null,
        pub fn releaseStream(self: *@This(), slot: u32) void {
            self.released_slot = slot;
        }
    };
    const DummyCache = struct {
        freed: *bool,
        host_freed: *bool,
        has_paged_slot: bool = true,
        paged_slot: u32 = 3,
        pub fn deinitHost(self: *@This(), _: Allocator) void {
            self.host_freed.* = true;
        }
        pub fn deinit(self: *@This()) void {
            self.freed.* = true;
        }
    };
    const Runner = struct {
        fn prefill(gpa: Allocator, map: *std.AutoHashMapUnmanaged(*lanes.Stream, *DummyCache), paged: *DummyPaged, s: *lanes.Stream, freed: *bool, host_freed: *bool, fail: bool) !void {
            const c = try gpa.create(DummyCache);
            errdefer gpa.destroy(c);
            c.* = .{ .freed = freed, .host_freed = host_freed };
            errdefer {
                if (c.has_paged_slot) paged.releaseStream(c.paged_slot);
                c.deinitHost(gpa);
                c.deinit();
            }
            if (fail) return error.PrefillFailed;
            try Host.insertCache(map, gpa, paged, s, c);
        }
    };
    var map: std.AutoHashMapUnmanaged(*lanes.Stream, *DummyCache) = .empty;
    defer {
        var it = map.valueIterator();
        while (it.next()) |cp| {
            cp.*.deinitHost(std.testing.allocator);
            cp.*.deinit();
            std.testing.allocator.destroy(cp.*);
        }
        map.deinit(std.testing.allocator);
    }
    var paged: DummyPaged = .{};
    const fake_stream: *lanes.Stream = @ptrFromInt(0x1000);
    var freed = false;
    var host_freed = false;
    try std.testing.expectError(error.PrefillFailed, Runner.prefill(std.testing.allocator, &map, &paged, fake_stream, &freed, &host_freed, true));
    try std.testing.expect(freed and host_freed and paged.released_slot == 3);
    try std.testing.expectEqual(@as(usize, 0), map.count());

    paged.released_slot = null;
    var freed_ok = false;
    var host_freed_ok = false;
    try Runner.prefill(std.testing.allocator, &map, &paged, fake_stream, &freed_ok, &host_freed_ok, false);
    try std.testing.expectEqual(@as(usize, 1), map.count());
    try std.testing.expect(!freed_ok and !host_freed_ok);
    var freed_rep = false;
    var host_freed_rep = false;
    try Runner.prefill(std.testing.allocator, &map, &paged, fake_stream, &freed_rep, &host_freed_rep, false);
    try std.testing.expect(freed_ok and host_freed_ok and paged.released_slot == 3);
    try std.testing.expect(!freed_rep and !host_freed_rep);
    try std.testing.expectEqual(@as(usize, 1), map.count());
}

test "day0 cuda: live tuning, /v1/myelin API, and disk cache require explicit --myelin and --myelin-cache-dir" {
    try std.testing.expect(!tuningEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true }));
    try std.testing.expect(tuningEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true, .myelin = true }));
    try std.testing.expect(!cacheEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true, .myelin_cache_dir = "/tmp/c" }));
    try std.testing.expect(!cacheEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true, .myelin = true }));
    try std.testing.expect(!cacheEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true, .myelin = true, .myelin_cache_dir = "/tmp/c", .myelin_no_cache = true }));
    try std.testing.expect(cacheEnabled(.{ .dir = "/tmp/m", .model_type = "llama", .myelin_day0 = true, .myelin = true, .myelin_cache_dir = "/tmp/c" }));
}

test "day0 cuda fallback: table-driven flagRefusal rejects every unsupported serve flag" {
    const d = "/missing-day0-cuda-dir";
    const base: api.Open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true };
    try std.testing.expectEqual(@as(?[]const u8, null), flagRefusal(base));

    const Case = struct { open: api.Open, flag: []const u8 };
    const cases = [_]Case{
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .slide = true }, .flag = "--slide" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .kv8 = true }, .flag = "--kv-cache fp8" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .prompt_int8 = true }, .flag = "--prompt-precision int8" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .vision = .{} }, .flag = "--vision" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .drafter = "/d" }, .flag = "--drafter" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .tp = 2 }, .flag = "--tp" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .rank = 1 }, .flag = "--rank" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .loops = 2 }, .flag = "--loops" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .record = "/r" }, .flag = "--record" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .learn = "/l" }, .flag = "--learn" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .learn_conversations = true }, .flag = "--learn-conversations" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .recall = true }, .flag = "--recall" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .spill = .evicted }, .flag = "--spill-gib" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .variant = "fast" }, .flag = "--variant" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .rope_yarn = 2.0 }, .flag = "--rope-yarn" },
        .{ .open = .{ .dir = d, .model_type = "llama", .myelin_day0 = true, .speed_up = "mtp" }, .flag = "--speed-up" },
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for (cases) |c| {
        const why = flagRefusal(c.open) orelse return error.ExpectedFlagRefusal;
        try std.testing.expect(std.mem.startsWith(u8, why, c.flag));
        var problem: []const u8 = "";
        try std.testing.expect((try open(arena.allocator(), std.testing.allocator, std.testing.io, c.open, &problem)) == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, c.flag) != null);
    }
}
