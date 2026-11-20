//! CUDA family registration, device setup, memory admission and the native lane host.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const nemotron = @import("nemotron");
const family_memory = @import("cuda_family_memory.zig");
const pool = family_memory.pool;
const family_options = @import("cuda_options.zig");
pub const follow = @import("cuda_follow.zig").follow;
const lfm2 = @import("lfm2.zig");
const qwen35 = @import("qwen35");
const Allocator = std.mem.Allocator;
pub const budget = @import("cuda_memory.zig");
const lane_backend = @import("cuda_bound.zig");
const snaps = @import("cuda_snaps.zig");
pub const requestStepFor = snaps.requestStepFor;
const prompt_pages = @import("cuda_prompt_pages.zig");
const slide_adapter = @import("slide_adapter.zig");
const cuda_disk = @import("cuda_disk.zig");
const vision_offer = @import("cuda_vision_offer.zig");
const drafted = @import("cuda_drafted.zig");
const kv_pages = @import("cuda_kv_pool.zig");
const cuda_families = @import("cuda_families.zig");
const cuda_witness = @import("cuda_witness.zig");
/// CUDA families provide metadata, open their lane backend and explain their refusals.
pub const registry = cuda_families.registry;
pub const records = true; // --record opens here (engines.zig refuses it for a backend without this)
pub const backends: []const []const u8 = &.{"cuda"};
pub const serves: []const []const u8 = &.{ "--tp", "--mtp-drafts", "--mtp-confidence", "--embedding-residency", "--policy", "--checkpoint-slots", "--spill-gib" };
pub const families = cuda_families.families;
/// `tensorfold device`: the SMs this build's kernels are for, and every GPU the driver lists (cuda_device.zig).
pub const kernel_sms = cuda_device.kernel_sms;
pub const listGpus = cuda_device.list;
const gib: f64 = 1 << 30;
const cuda_device = @import("cuda_device.zig");
pub const chip = cuda_device.chip;
pub const deviceName = cuda_device.deviceName;
/// `capabilities --json`'s "p2p": NVML's GPUs and pairs on a host with two or more; null otherwise.
pub const p2p = cuda.p2p_report.compact;
pub const kernelSupport = cuda_device.kernelSupport;
const setting = cuda_device.setting;
const windows = @import("cuda_window.zig");
const modelContext = windows.modelContext;
const contextWindow = windows.contextWindow;
/// A lone driver returns false at completion or true when yield hands it to the lane core.
const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
/// The context a lane thread needs current: the lane host steps rounds on its own thread, CUDA binds per thread.
threadlocal var bound: ?*const cuda.Context = null;
const failed_load = @import("cuda_load_gpu.zig");
const Gpu = failed_load.Gpu;
pub const Host = struct { // One loaded model behind the lane host: everything the engine thread reads lives here.
    gpa: Allocator,
    gpu: ?*Gpu, // null in host tests: no context to bind
    family: *anyopaque,
    release: *const fn (*anyopaque) void,
    inner: lanes.backend.Backend,
    vtable: lanes.backend.Backend.VTable,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []u8 = &.{},
    lone: ?LoneRun = null, // the family's driver for a lone drafted stream, called with `family`
    store: ?*api.prompt_cache.Store = null, // kept Nemotron states; null when the budget is 0
    kv: kv_pages.Watch = .{}, // what the load ledger hears of the KV pool (cuda_kv_pool.zig)
    kv_count: ?*@import("core").kv_pool.Pool = null, // the paged pool the lane host's ledger admits (#1943)
    kv_plan: ?@import("cuda_ledger.zig").Plan = null, // the KV ledger's budget and cost, read by the lane host
    prompts: ?*prompt_pages.Adapter = null, // TF_KV_SHARE: the family's prompts as its pool's pages (no `store` then)
    learn: ?api.Learner = null, // the family's Sliding Weights learner (--slide), called with the context current
    slide: ?*anyopaque = null, // that learner's adapter, freed by slide_free before the family
    slide_free: ?*const fn (Allocator, *anyopaque) void = null,
    dir: []u8 = &.{}, // the model folder the learner writes its lessons into
    follow_fn: ?*const fn (*anyopaque) anyerror!void = null,
    health: ?api.HealthSource = null,
    startup_phase: @import("cuda_startup_phase.zig").Hook = null,
    recording: ?*record.Recording = null, // --record: the recorder in front of the family's backend
    witness: ?*cuda_witness.Witness = null, // --execution-witness on its first path, closed before the family
    served: drafted.Served = .{ .backend = undefined, .facts = .{}, .stream_bytes = 0 }, // the family's backend, wrapped with --drafter's draft model when given
    fn followFamily(p: *anyopaque) anyerror!void {
        const h: *Host = @ptrCast(@alignCast(p));
        if (h.gpu) |g| try g.ctx.makeCurrent();
        return h.follow_fn.?(h.family);
    }
    const readiness = @import("cuda_startup_phase.zig").readiness;
    const halt = @import("cuda_host_halt.zig").halt;
    pub fn close(p: *anyopaque) void {
        @import("cuda_host_close.zig").close(@as(*Host, @ptrCast(@alignCast(p))));
    }
    pub fn bind(p: *anyopaque) *Host {
        const h: *Host = @ptrCast(@alignCast(p));
        if (h.gpu) |g| if (bound != &g.ctx) {
            g.ctx.makeCurrent() catch |e| std.log.err("cuCtxSetCurrent on the lane thread: {s}", .{@errorName(e)});
            bound = &g.ctx;
        };
        return h;
    }
    pub const preparePageDisk = prompt_pages.prepare;
    pub const flushPageDisk = prompt_pages.flush;
    fn initThread(ctx: *anyopaque) !void {
        const h: *Host = @ptrCast(@alignCast(ctx));
        if (h.gpu) |g| {
            try g.ctx.makeCurrent();
            bound = &g.ctx;
        }
    }
    /// The round loop and the lane host over the family's backend, its thread started.
    pub fn serve(h: *Host, io: std.Io, facts: lanes.Model, rows: u32, info: api.Info, explain: ?api.Explain, warm_quiet: u64) !void {
        return @import("cuda_startup_phase.zig").serve(h, io, facts, rows, info, explain, warm_quiet, .{
            .bound = &bound,
            .backend = backend,
            .initThread = initThread,
            .loneRun = loneRun,
            .learner = learner,
        });
    }
    /// The family's learner, each call made with the context current on the lane thread.
    fn learner(h: *Host) api.Learner {
        return .{
            .ctx = h,
            .read_only_audit = h.learn.?.read_only_audit,
            .begin = struct {
                fn f(p: *anyopaque, request: *const api.LearnRequest, sink: api.LearnSink) anyerror!void {
                    const l = bind(p).learn.?;
                    return l.begin(l.ctx, request, sink);
                }
            }.f,
            .step = struct {
                fn f(p: *anyopaque) api.Learner.Step {
                    const l = bind(p).learn.?;
                    return l.step(l.ctx);
                }
            }.f,
            .abort = struct {
                fn f(p: *anyopaque) void {
                    const l = bind(p).learn.?;
                    l.abort(l.ctx);
                }
            }.f,
        };
    }
    /// The family's lone driver with the context current on the lane thread.
    fn loneRun(p: *anyopaque, s: *lanes.Stream, hooks: api.LoneHooks) anyerror!bool {
        const x = bind(p);
        return x.lone.?(x.family, s, hooks.ctx, hooks.committed, hooks.yield, hooks.resumed);
    }
    /// The family's backend, each call made with the context current on the calling thread.
    fn backend(h: *Host) lanes.backend.Backend {
        h.vtable = lane_backend.vtable(Host, h.inner.vtable.*);
        return .{
            .proposal_head = h.inner.proposal_head,
            .ptr = h,
            .round_observer = h.inner.round_observer,
            .vtable = &h.vtable,
            .first_before_draft = h.inner.first_before_draft,
            .penalties = h.inner.penalties,
            .chunk_invariant = h.inner.chunk_invariant,
            .warm_images = h.inner.warm_images,
        };
    }
};
pub const refusals = @import("cuda_refusal.zig");
pub const metal_spill = @import("metal_spill.zig");
const open_family = @import("cuda_open.zig");
const record = @import("cuda_record.zig");
/// The engine for `o.dir`, or null with `problem` set when `refusal` names a flag or no CUDA family reads it.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const report = platform.optional_libraries.atBoundary();
    defer report.deinit();
    if (try refusals.startup(a, o, problem)) return null;
    if (@import("save_admission.zig").refused(io, o.dir, problem)) return null;
    // a checkpoint that serves pictures rather than tokens: its model_index.json decides, before any family's flags
    const moss_image = @import("moss_image_spec.zig").recognize(a, io, o.dir);
    const targets: refusals.Targets = .{ .built_sm = cuda.kernels.built_sm, .sms = cuda.kernels.target_sms };
    if (try refusals.sm110Startup(a, io, o, moss_image, targets, cuda_device.selectedCapability, problem)) return null;
    if (moss_image) return @import("moss_image_host.zig").open(a, gpa, io, o, problem);
    if (refusals.backend(o)) |why| {
        problem.* = why;
        return null;
    }
    if (std.mem.eql(u8, o.model_type, "qwen3")) return @import("cuda_qwen3.zig").open(a, gpa, io, o, problem, budget, windows);
    switch (try open_family.special(a, gpa, io, o, problem)) {
        .not_mine => {},
        .opened => |engine| return engine,
    }
    inline for (registry) |F| if (std.mem.eql(u8, o.model_type, F.model_type) and open_family.ranked(F, o)) return openWith(F, a, gpa, io, o, problem);
    const at = @import("cuda_alias.zig").which(o.model_type);
    inline for (registry, 0..) |F, i| if (at == i and open_family.ranked(F, o)) return openWith(F, a, gpa, io, o, problem);
    inline for (registry) |F| if (comptime @hasDecl(F, "ranks")) if (std.mem.eql(u8, o.model_type, F.model_type)) {
        problem.* = F.ranks_refusal; // a family that serves only at its own --tp, and no other family took this one
        return null;
    };
    problem.* = try std.fmt.allocPrint(a, "the native CUDA engine has no backend for {s} checkpoints yet", .{o.model_type});
    return null;
}
fn openWith(comptime F: type, a: Allocator, gpa: Allocator, io: std.Io, asked: api.Open, problem: *[]const u8) !?api.Opened {
    const resolved = (try @import("cuda_launch.zig").resolve(F, a, asked, problem)) orelse return null; // resolved and placed, before admission
    const o = family_memory.familyOpen(F, resolved);
    if (refusals.family(F, o)) |why| {
        problem.* = why;
        return null;
    }
    // the window: a stretched rope's own ceiling (Qwen's YaRN), else a family's trained_context, else config.json's
    const own = if (comptime @hasDecl(F, "contextCeiling")) F.contextCeiling(a, io, o.dir, o.rope_yarn) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "{s} ({s}): YaRN takes rope_type yarn, factor, original_max_position_embeddings and their product as max_position_embeddings, and --rope-yarn a factor from 1 matching it", .{ if (o.rope_yarn != null) "--rope-yarn" else "the checkpoint's rope scaling", @errorName(e) });
        return null;
    } else if (comptime @hasDecl(F, "trained_context")) F.trained_context else modelContext(a, io, o.dir);
    // a family with no positions to stretch (GLM-5.3-Flash) raises it with a row of its own, read at its open
    const raised = windows.familyCeiling(F, problem) catch return null;
    const native: i64 = if (raised.window) |n| @intCast(n) else own;
    const window = contextWindow(o.context, native, F.default_context) catch |e| {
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
    const device = try setting(a, o.device, "TF_CUDA_DEVICE", 0, problem) orelse return null;
    const segments = try setting(a, o.segments, "TF_CUDA_SEGMENTS", 1, problem) orelse return null;
    if (segments < 1 or segments > F.max_segments) {
        const named = if (o.segments != null) "--segments " else "TF_CUDA_SEGMENTS=";
        problem.* = try std.fmt.allocPrint(a, "{s}{d}: whole prompt chunks a call, 1 to {d}", .{ named, segments, F.max_segments });
        return null;
    }
    if (o.slide and segments > 1) {
        problem.* = "--slide runs a prompt one chunk at a time, its change's scratch shared by every layer: serve it without --segments or TF_CUDA_SEGMENTS";
        return null;
    }
    if (failed_load.recover() != 0) {
        problem.* = "a CUDA loader is retained until its context recovers; retry after recovery";
        return null;
    }
    const g = try gpa.create(Gpu);
    g.gpa = gpa;
    g.next = null;
    var opened = false;
    defer if (!opened) gpa.destroy(g);
    g.driver = cuda.Driver.open() catch |e| {
        problem.* = try std.fmt.allocPrint(a, "no CUDA driver ({s})", .{@errorName(e)});
        return null;
    };
    defer if (!opened) g.driver.close();
    const count = try g.driver.deviceCount();
    if (device >= count) {
        const named = if (o.device != null) "--device " else "TF_CUDA_DEVICE=";
        problem.* = try std.fmt.allocPrint(a, "{s}{d}: this machine has {d} CUDA device{s} (0 to {d})", .{ named, device, count, if (count == 1) "" else "s", @max(count, 1) - 1 });
        return null;
    }
    try @import("cuda_schedule.zig").apply(&g.driver, @intCast(device)); // TF_CUDA_SCHED, before the context starts
    g.ctx = try cuda.Context.init(&g.driver, @intCast(device));
    defer if (!opened) g.ctx.deinit();
    bound = &g.ctx;
    const capability = try g.ctx.capability();
    var name_buf: [256]u8 = undefined;
    const name = g.ctx.name(&name_buf) catch "GPU";
    if (o.slide and capability != 121) {
        problem.* = try std.fmt.allocPrint(a, "--slide learns on a GB10 (sm_121) so far, and this {s} is sm_{d}: serve it without --slide", .{ name, capability });
        return null;
    }
    const kernels: ?[]const u8 = switch (try cuda.aot.pick(a, io, @import("sys").environment.rawText("TENSORFOLD_CUDA_KERNELS"), capability)) {
        .native => null,
        .captured => |dir| dir,
        .missing => |dir| {
            problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_CUDA_KERNELS={s} holds no aot.json: give a captured set's folder, or native for our own kernels", .{dir});
            return null;
        },
    };
    const witness = if (cuda_witness.wanted(F, o)) try cuda_witness.openOrFailed(gpa, io, o.dir, kernels) else null; // before the load
    defer cuda_witness.release(witness);
    const before = try pool(a, io, &g.ctx, problem) orelse return null;
    // a family split over hosts holds only its rank's share (GLM-5.3-Flash's TP)
    const weights = try family_memory.weights(F, a, io, o, problem) orelse return null;
    const held0 = cuda.usage(false).device;
    // a family over hosts reads every rank's room after its load, by this budget, and admits by the smallest
    const Probe = struct {
        a: Allocator,
        io: std.Io,
        ctx: *const cuda.Context,
        held: u64,
        weights: u64,
        problem: *[]const u8,
        fn read(p: *anyopaque) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(p));
            const now = (family_memory.poolCached(self.a, self.io, self.ctx, self.weights, self.problem) catch return null) orelse return null;
            family_memory.noteParked(now, "the room this rank reports");
            return now.room(cuda.usage(false).device - self.held);
        }
    };
    var probe: Probe = .{ .a = a, .io = io, .ctx = &g.ctx, .held = held0, .weights = weights, .problem = problem };
    var opts: F.Options = .{ .context = @intCast(window), .drafts = o.drafts, .segments = segments, .slide = o.slide };
    if (!family_options.set(F, o, &opts, problem)) return null;
    if (@hasField(F.Options, "room")) opts.room = .{ .ctx = &probe, .read = Probe.read };
    if (weights > before.room(held0)) {
        problem.* = try std.fmt.allocPrint(a, "the checkpoint's {d:.1} GiB of weights do not fit the {d:.1} GiB the CUDA memory budget grants ({d:.1} GiB free less a {d:.1} GiB reserve{s}); free device memory or adjust TENSORFOLD_MEMORY_RESERVE_GIB / TENSORFOLD_CUDA_MEMORY_LIMIT_GB", .{ toGib(weights), toGib(before.room(held0)), toGib(before.free), toGib(before.reserve), if (before.limit != null) ", under TENSORFOLD_CUDA_MEMORY_LIMIT_GB" else "" });
        return null;
    }
    const loaded = F.open(gpa, io, &g.ctx, o.dir, kernels, opts) catch |e| {
        cuda.tp_watch.fail(@errorName(e)); // a family over hosts: its other ranks stop with this error
        if (@import("sys").optional_libraries.explain(e) orelse (if (@hasDecl(F, "explains_open")) F.explain(null, e) else null) orelse cuda.tp_watch.explain(e)) |text| {
            problem.* = text;
            return null;
        }
        switch (@as(anyerror, e)) { // every family's open: GLM's error set has no ModeloptNeedsSm90
            error.LoadRetained => {
                opened = true;
                failed_load.keep(g);
                problem.* = "CUDA loading failed without completion; its destinations and GPU owner are retained";
                return null;
            },
            error.ModeloptNeedsSm90 => {
                problem.* = try std.fmt.allocPrint(
                    a,
                    "{s} is sm_{d}: {s} (the 4-bit checkpoints run on it)",
                    .{ name, capability, nemotron.kernels.modeloptRefusal(capability).? },
                );
                return null;
            },
            error.ModeloptNeedsSm80 => {
                problem.* = try std.fmt.allocPrint(
                    a,
                    "{s} is sm_{d}: {s} (the 4-bit checkpoints run on it)",
                    .{ name, capability, qwen35.modelopt.modeloptRefusal(capability).? },
                );
                return null;
            },
            else => {
                problem.* = try std.fmt.allocPrint(
                    a,
                    "the native CUDA engine cannot load {s} with {s} glue kernels ({s})",
                    .{ o.dir, kernels orelse "its own", @errorName(e) },
                );
                return null;
            },
        }
    };
    defer if (!opened) loaded.deinit(loaded.ctx);
    if (o.learn_conversations and kv_pages.ownCache(loaded)) {
        problem.* = "--learn-conversations writes the host prompt cache's states, and TF_QWEN_KV_SHARE keeps prompts as pool pages instead: serve with one of the two";
        return null;
    }
    const share = try prompt_pages.wanted(F, loaded); // TF_KV_SHARE: the cache is pool pages, kept by the family's store
    if (!@import("cuda_glm_page_disk.zig").accepts(F, share, o, problem) or !prompt_pages.learnAccepts(share, o.learn_conversations, problem)) return null;
    const taps = record.taps(loaded); // --record is refused before the host is made, so a refusal holds nothing
    if (o.record) |dir| if (try record.refusal(a, io, o.model_type, dir, taps)) |why| {
        problem.* = why;
        return null;
    };
    var served = try drafted.wrap(F, a, gpa, io, loaded, o, problem) orelse return null;
    defer if (!opened) served.close(gpa);
    const model = cuda.usage(false).device - held0;
    const after = try family_memory.poolCached(a, io, &g.ctx, weights, problem) orelse return null;
    family_memory.noteParked(after, "the CUDA memory budget");
    const L = @TypeOf(loaded); // a family's Loaded may leave out a learner and a lone driver
    const learn_bytes: usize = if (@hasField(L, "learn_bytes")) loaded.learn_bytes else 0;
    const host_cache = try kv_pages.placeHost(F, a, loaded, o, after.room(model), @intCast(window), served.stream_bytes, problem) orelse return null;
    // The old floor sizes staging only; the final cache follows stream admission.
    const staging_budget = if (host_cache and @hasDecl(F, "snap_save")) budget.hostCacheBytes(a, io, o.prompt_cache_gib orelse 8, std.math.maxInt(u64), 0, false) else 0;
    var room = try @import("cuda_startup_costs.zig").room(a, served.prepare, try kv_pages.startupRoom(F, a, loaded, o, after.room(model), staging_budget, problem) orelse return null, problem) orelse return null;
    var low: []const u8 = ""; // names the rank whose room bounds the streams, when it is not this one
    if (@hasField(@TypeOf(loaded), "peer_room")) if (loaded.peer_room) |pr| if (pr.bytes < room) {
        room = pr.bytes;
        low = try std.fmt.allocPrint(a, " on rank {d}, the smallest room of the ranks", .{pr.rank});
    };
    const free = loaded.free_streams;
    var counted = try @import("cuda_streams.zig").count(F, a, loaded, o, .{ .room = room, .model = model, .reserve = after.reserve, .low = low, .window = window, .stream_bytes = served.stream_bytes, .host_cache = host_cache, .host_budget = staging_budget, .share = share }, problem) orelse return null;
    const streams = counted.streams;
    const held = served.stream_bytes * (streams -| free);
    const cache_room = @import("cuda_streams.zig").cacheRoom(room, served.stream_bytes, free, counted);
    const final_host_budget = if (host_cache and @hasDecl(F, "snap_save")) budget.hostCacheBytes(a, io, o.prompt_cache_gib, cache_room.room, cache_room.streams, after.unified) else 0;
    const layout = counted.layout;
    var paged = counted.paged;
    if (!try kv_pages.attach(F, a, loaded.ctx, paged, counted.planned, problem) or !try drafted.price(F, a, io, &g.ctx, o.dir, loaded.ctx, &served, problem)) return null;
    served.reserve(streams) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the native CUDA engine cannot reserve {d} streams' caches at a {d}-token window ({s}): serve fewer with --parallel, or lower --context", .{ streams, window, @errorName(e) });
        return null;
    };
    var pool_sizing: ?api.CudaPoolSizing = null;
    if (!try @import("cuda_pool_after_warmup.zig").apply(F, a, gpa, io, &g.ctx, loaded, o, &served, weights, held0, after, &counted, &pool_sizing, problem)) return null;
    paged = counted.paged;
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{ .gpa = gpa, .gpu = g, .family = loaded.ctx, .release = loaded.deinit, .inner = served.backend, .served = served, .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined, .lone = if (@hasField(L, "lone")) loaded.lone else null };
    h.readiness(F);
    h.kv_plan = counted.ledger; // a ledger's plan placed the cache already, beside --parallel full-window requests
    const kept = if (host_cache) kv_pages.kept(F, loaded, paged, o, room, held, final_host_budget, true) else if (counted.ledger) |lp| lp.kept else kv_pages.kept(F, loaded, paged, o, room, held, 0, false);
    if (h.kv_plan) |*lp| lp.kept = kept;
    const cache = kept.copied;
    const cache_capacity = kv_pages.capacity(F, loaded, kept, @intCast(window));
    try kv_pages.report(a, layout, paged);
    var shown = try kv_pages.text(F, a, served.stream_bytes, layout, paged, kv_pages.enginePaged(loaded), kv_pages.allOnPages(loaded), @intCast(window), kept, o.kv8);
    if (counted.ledger) |lp| shown[0] = try @import("cuda_ledger.zig").text(a, lp, window);
    const cache_text = try kv_pages.cacheText(a, kv_pages.ownCache(loaded) or share, counted.slots, paged, layout, counted.planned, shown[1]);
    h.startup = try std.fmt.allocPrint(gpa, @import("cuda_startup.zig").format, .{
        capability, device,                                                                                                       name,                                                           if (after.unified) ", memory shared with the host" else "", toGib(model), if (learn_bytes > 0) try std.fmt.allocPrint(a, " and {d:.2} GiB kept for --slide's trainer", .{toGib(learn_bytes)}) else "", streams, if (streams == 1) "" else "s", shown[0], toGib(room), toGib(after.reserve), @import("cuda_startup.zig").rows(F, loaded), if (segments > 1) try std.fmt.allocPrint(a, ", {d} staggered segments a call", .{segments}) else "",
        cache_text, if (kernels) |dir| try std.fmt.allocPrint(a, "glue kernels captured at {s}", .{dir}) else "own glue kernels", try @import("cuda_pool_after_warmup.zig").text(a, pool_sizing),
    });
    errdefer gpa.free(h.startup);
    if (@hasDecl(F, "snap_save") and cache > 0 and !kv_pages.ownCache(loaded) and !share) {
        const pc = api.prompt_cache;
        const store = try gpa.create(pc.Store);
        errdefer gpa.destroy(store);
        // rules and budget from the family's snap_* declarations (cuda_snaps.zig)
        const image: ?*const pc.rows.Image = if (F == nemotron.native) &cuda_disk.image else if (comptime @import("cuda_glm_disk.zig").serves(F)) &@import("cuda_glm_disk.zig").image else if (comptime cuda_disk.keptDisk(F)) |K| &K.image else null;
        const copies: pc.Snapshots = .{ .ptr = loaded.target, .vtable = &snaps.Snaps(F, image).vtable };
        var rules = snaps.passRules(F, @import("cuda_startup.zig").rows(F, loaded));
        if (o.tp != 1) rules.warm = .off; // no warm passes across ranks: the cache keeps as without warm turns
        store.* = pc.Store.init(gpa, copies, rules, if (@hasDecl(F, "snap_slots")) cache else try snaps.cacheBudget(F, loaded.target, cache));
        errdefer {
            const disk = store.disk;
            store.deinit();
            if (disk) |rows| rows.deinit();
            h.store = null;
        }
        try kv_pages.store(F, store, loaded, kept); // its snapshot slots, before a disk probe takes one
        h.store = store;
        if (o.learn_conversations) if (o.learn) |root| {
            if (F == nemotron.native) try cuda_disk.attach(a, io, &g.ctx, o, root, kernels, loaded, store) else if (comptime @import("cuda_glm_disk.zig").serves(F)) try @import("cuda_glm_disk.zig").attach(a, io, &g.ctx, o, root, kernels, loaded, store);
            if (comptime cuda_disk.keptDisk(F)) |K| try cuda_disk.attachKept(K, F.model_type, a, io, &g.ctx, o, root, kernels, loaded, store);
        };
    }
    errdefer if (h.store) |store| kv_pages.closeStore(gpa, store);
    const share_limit = if (!share) 0 else if (counted.slots != null) paged.?.snaps else try @import("core").kv_prompts.sharing(); // what its slots hold
    if (comptime @hasDecl(F, "share_attach")) if (@import("cuda_streams.zig").opensStore(F, share, cache, share_limit)) {
        h.prompts = try prompt_pages.Adapter.open(F, gpa, loaded.target, @intCast(layout.?.page_tokens), share_limit);
    };
    errdefer if (h.prompts) |x| x.close();
    if (comptime @import("cuda_glm_disk.zig").serves(F)) if (@import("cuda_glm_page_disk.zig").wanted(F, share, o))
        try @import("cuda_glm_page_disk.zig").install(h, io, &g.ctx, loaded.target, kernels, o);
    var conversations = false;
    var usage_supported = false;
    if (@hasDecl(F, "slide")) if (loaded.learns != null) {
        const Slide = slide_adapter.Adapter(F.slide);
        h.dir = try gpa.dupe(u8, o.dir);
        const s = try gpa.create(Slide);
        s.* = Slide.init(gpa, io, F.learnModel(loaded.ctx, h.dir));
        h.slide = s;
        h.slide_free = struct {
            fn f(al: Allocator, p: *anyopaque) void {
                const x: *Slide = @ptrCast(@alignCast(p));
                x.deinit();
                al.destroy(x);
            }
        }.f;
        h.learn = s.hook();
        conversations = s.learner.readsConversations();
        usage_supported = slide_adapter.finalPocketUsage(F, loaded, slide_adapter.pocketUsage(s.learner));
    };
    errdefer if (h.slide) |s| {
        h.slide_free.?(gpa, s);
        gpa.free(h.dir);
    };
    if (o.record) |dir| {
        const r = try record.open(gpa, io, dir, taps, served.backend);
        h.recording = r;
        h.inner = r.recorded.backend();
        h.lone = null; // every token through the lane rounds, where the recorder sees it
        std.log.info("recording each stream's rows under {s}/{s}", .{ dir, r.recorder.name });
    }
    errdefer if (h.recording) |r| r.free(gpa);
    const admit: ?api.Admit = if (comptime !@hasDecl(F, "fits")) null else if (paged != null) .{ .ctx = loaded.ctx, .fits = F.fits } else null;
    h.kv = kv_pages.watchOf(F, loaded, paged);
    h.kv_count = if (admit != null) kv_pages.ledgerPool(F, loaded) else null;
    const bench = if (@hasDecl(F, "benchmark")) F.benchmark(loaded.ctx) else api.Benchmark{ .ranks = 1 };
    h.witness = cuda_witness.bound(F, witness, loaded, &g.ctx, .{ @intCast(window), @intCast(streams), @intCast(segments) });
    const readouts: ?lanes.readout.Info = if (@hasField(@TypeOf(loaded), "readouts")) loaded.readouts else null;
    try h.serve(io, served.facts, loaded.rows, familyInfo(F, .{
        .benchmark_ranks = bench.ranks,
        .benchmark_group = bench.group,
        .lanes = streams,
        .draft_sources = .{ .drafter = served.source },
        .context_window = @intCast(window),
        .prefill_step = snaps.requestStep(F),
        .prefill_min_chunk = snaps.requestMinimum(F),
        .startup = h.startup,
        .cuda_pool_after_warmup = pool_sizing,
        .policy = if (@hasField(@TypeOf(loaded), "policy")) loaded.policy else "",
        .prompt_cache = h.store != null,
        .decode_share = o.decode_share,
        .default_decode_share = 0.25, // #3397: shares long fills only (past Share.default_arm_rows); short prompts keep main's cells
        .prompt_cache_capacity = cache_capacity,
        .warm_turns = if (h.store) |s| s.rules.warm != .off else false, // a family's warm_quiet on one rank
        .logprobs = served.backend.vtable.first_row != null,
        .prompt_logprobs = served.backend.vtable.prompt_rows,
        .penalties = served.backend.penalties,
        .structures = served.backend.vtable.first_masked != null,
        .vision = if (@hasField(@TypeOf(loaded), "vision")) vision_offer.offer(loaded.vision, o.vision) else null,
        .audio = if (@hasField(@TypeOf(loaded), "audio")) vision_offer.audio(loaded.audio) else null,
        .admit = admit,
        .ledger = @import("cuda_ledger.zig").info(if (h.kv_plan) |*p| p else null),
        .pocket_usage = usage_supported,
        .slide_conversations = conversations,
        .readouts = readouts,
        .text_generation = readouts == null, // a readout engine answers its readouts only (Clef's /v1/systemone)
        .witness = cuda_witness.source(h.witness),
    }), .{ .ctx = loaded.ctx, .text = F.explain }, snaps.warmQuiet(F));
    opened = true;
    if (h.witness) |w| w.adopted = true;
    kv_pages.warnCapacity(cache_capacity, o.keep == 0 or o.prompt_cache_gib == 0 or share, if (paged) |p| p.taken else 0, std.log); // TF_KV_SHARE: no copied rows
    if (@hasField(@TypeOf(loaded), "follow")) if (loaded.follow) |f| {
        h.follow_fn = f;
        return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt, .follow = Host.followFamily };
    };
    return .{ .engine = h.host.engine(), .close = Host.close, .ctx = h, .halt = Host.halt };
}
const toGib = family_memory.toGib;

const familyInfo = @import("cuda_family_info.zig").familyInfo;

test {
    _ = @import("cuda_qwen_host_test.zig");
    _ = @import("cuda_family_info.zig");
    _ = @import("cuda_alias.zig");
    _ = @import("moss_image_host_test.zig");
    _ = @import("draft_sources_cuda_test.zig");
    _ = @import("copy_drafts_nemotron_test.zig");
    _ = windows;
    _ = @import("cuda_startup_test.zig");
    _ = budget; // cuda_memory.zig's own tests, which no other test binary reaches
    _ = refusals;
    _ = lane_backend;
    _ = snaps;
    _ = prompt_pages;
    _ = cuda_device; // the device and variable tests
    _ = windows;
    _ = open_family;
}

test "CUDA host preserves prefill_step, first-before-draft and chunk-invariance capability" {
    var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator, .prefill_chunks = 3 };
    defer target.deinit();
    var h: Host = undefined;
    h.inner = target.stepped();
    try std.testing.expect(h.backend().vtable.prefill_step != null);
    try std.testing.expect(!h.backend().first_before_draft);
    h.inner.first_before_draft = true;
    try std.testing.expect(h.backend().first_before_draft);
    try std.testing.expect(!h.backend().penalties);
    h.inner.penalties = true;
    try std.testing.expect(h.backend().penalties);
    try std.testing.expect(h.backend().chunk_invariant); // the fake declares it; the wrapper must carry it
    h.inner.chunk_invariant = false;
    try std.testing.expect(!h.backend().chunk_invariant);
}

test "draft sources: CUDA host preserves the calibrated proposal service identity" {
    var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator };
    defer target.deinit();
    var service: lanes.proposal_head.Service = undefined;
    var h: Host = undefined;
    h.inner = target.backend();
    h.inner.proposal_head = &service;
    try std.testing.expectEqual(&service, h.backend().proposal_head.?);
    try std.testing.expect(h.backend().vtable.proposal_draft == null); // legacy stays legacy until planned callbacks exist
}

test "a cancel during a long prompt stops it, and the next request's reply is unchanged (#291)" {
    try @import("cuda_prompt_cancel_test.zig").check(Host, Host.serve);
}
test "family readiness reaches production lane admission without binding CUDA" {
    try @import("cuda_health_test.zig").check(Host, Host.readiness, Host.serve);
}
test "Flash Next takes kept prompt states and drafts together on any rank count" {
    try @import("cuda_flashnext_refusal_test.zig").cache();
}
test "Flash Next takes --vision at family admission" {
    try @import("cuda_flashnext_refusal_test.zig").vision();
}
test {
    _ = @import("cuda_health_test.zig");
    _ = @import("cuda_ceiling_test.zig");
    _ = @import("cuda_open_refusal_test.zig");
    _ = @import("cuda_vision_offer.zig");
    _ = @import("cuda_ledger.zig");
    _ = kv_pages;
    _ = drafted;
    _ = cuda_disk; // its tests run under test-cuda-disk-open-host's filter
    _ = @import("cuda_kept_test.zig"); // here, not in cuda_kept.zig: the CUDA runner roots cuda_disk.zig as a module
    _ = @import("cuda_glm_disk.zig");
    _ = @import("cuda_disk_identity_test.zig");
    _ = cuda_witness;
    _ = @import("cuda_pool_after_warmup.zig");
}
test "Learner ownership: actual native close drains Nemotron before any source, trainer or parent free" {
    try @import("nemotron_trainer_test.zig").run(Host, Host.serve, Host.close, false);
}
test "Learner ownership: direct Nemotron trainer destruction drains before its first owner free" {
    try @import("nemotron_trainer_test.zig").run(Host, Host.serve, Host.close, true);
}
test "Save recovery: real native close drains the accepted trainer before any child or parent is released" {
    try @import("trainer_close_test.zig").run(Host, Host.serve, Host.close);
}
test "Save recovery: real native close drains the dense trainer before any child or parent is released" {
    try @import("dense_trainer_close_test.zig").run(Host, Host.serve, Host.close);
}
test "slide admission: cuda refuses before checkpoint or device access" {
    try @import("slide_open_test.zig").omni(open);
    try @import("slide_open_test.zig").check(open, "CUDA", &.{ "qwen4", "qwen4_text", "lfm2_vl", "glm5_next", "gemma4", "fish_omni", "qwen3" });
}
test "qwen3 on CUDA refuses the flags it does not serve by name, before any checkpoint or device access" {
    try @import("cuda_qwen3_test.zig").flags(open);
    try @import("cuda_qwen3_test.zig").kernels(open);
}

test {
    _ = @import("copy_drafts_cuda_test.zig");
    _ = cuda_families;
}
