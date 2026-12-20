//! DeepSeek-V4.1's engine for the native server: lanes over the GPU target with DSpark on rank 0; other ranks follow.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const api = @import("engine_api");
const lanes = @import("lanes");
const model = @import("cuda_model.zig");
const ln = @import("draft/lanes.zig");
const warm_turns = @import("draft/warm_turns.zig");
const drive = @import("draft/drive.zig");
const costs_mod = @import("draft/costs.zig");
const tree = @import("draft/tree.zig");
const calib_env = @import("draft/calib_env.zig");
const calib_gpu = @import("calib_gpu.zig");
const spec = @import("draft/spec.zig");
const lookup = @import("draft/lookup.zig");
const gate_lanes = @import("gate_lanes.zig");
const ph = @import("phases.zig");
const timed = @import("phases_timed.zig");
const Allocator = std.mem.Allocator;
const sched_host = @import("sched_host.zig");
const serve_line = @import("serve_line.zig");
const round_graph = @import("round_graph.zig");
const Place = @import("rank_place.zig").Place;
const cuda_witness = @import("cuda_witness.zig");

/// The accepted settings of this rank; logging does not change the model or session.
pub fn logStartup(m: *model.Model, pieces_floor: bool) void {
    const comm: serve_line.Comm = if (m.session.roce != null or m.session.roce_multi != null)
        .roce
    else if (m.session.mail != null) .mailbox else .nccl;
    const graphs = if (round_graph.current()) |rg| rg.split or rg.gate else |_| false;
    serve_line.print(serve_line.resolved(pieces_floor, comm, graphs, m.f.opts.branches, startupEnv), startupLine);
}

fn startupEnv(name: [:0]const u8) ?[]const u8 {
    return @import("sys").environment.Process.get(.{}, name);
}

fn startupLine(text: []const u8) void {
    std.log.info("{s}", .{text});
}

pub const backends: []const []const u8 = &.{"cuda"};
/// --tp, --rank, --master, --master-port and --rank-secret: the ranks named on the command line (rankPlace)
pub const serves: []const []const u8 = &.{"--tp"};
pub const families: []const api.Family = &.{.{ .model_type = "deepseek_v41", .formats = &.{ "exl3", "fp8" }, .raw_text = false }};

pub fn chip(_: Allocator) ?[]const u8 {
    return null;
}

/// The engine for `o.dir`, or null with `problem` set (the native_engines contract).
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const assets = try startable(a, o, problem) orelse return null;
    // stamped before the load reads them; bound to the loaded engine after it (cuda_witness.zig)
    const w: ?*cuda_witness.Witness = if (cuda_witness.wanted(o)) try cuda_witness.Witness.openOrFailed(gpa, io, o.dir, .{ .assets = assets, .engram = startupEnv("TF_DSV41_ENGRAM_DIR") }) else null;
    const s = Served.openPlaced(gpa, io, o.dir, assets, o.drafts, o.context, o.prompt_cache_gib, rankPlace(o)) catch |e| {
        cuda_witness.Witness.release(w);
        problem.* = try std.fmt.allocPrint(a, "the DeepSeek-V4.1 CUDA engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    if (w) |x| if (cuda_witness.attach(x, s.m, io, o.dir, &s.witness_stop)) {
        s.witness = x;
        s.host.info_.witness = x.source();
    };
    return .{ .engine = s.engine(), .close = Served.close, .ctx = s, .halt = Served.halt };
}

/// A rank above 0 named by `serve --tp N --rank R`: it loads its share and runs rank 0's steps until rank 0 stops.
pub fn follow(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !bool {
    const assets = try startable(a, o, problem) orelse return false;
    const status = @import("serve_cli.zig").followAt(gpa, io, o.dir, assets, o.drafts, rankPlace(o)) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "rank {d} of the DeepSeek-V4.1 CUDA engine cannot follow {s} ({s})", .{ o.rank, o.dir, @errorName(e) });
        return false;
    };
    if (status != 0) problem.* = try std.fmt.allocPrint(a, "rank {d} of the DeepSeek-V4.1 CUDA engine stopped with status {d}", .{ o.rank, status });
    return status == 0;
}

/// The ranks serve's flags name (--tp or --rank given); null: TF_TP_WORLD, TF_TP_RANK and TF_TP_MASTER as before.
pub fn rankPlace(o: api.Open) ?Place {
    if (!o.given.tp and !o.given.rank) return null;
    return .{ .world = o.tp, .rank = o.rank, .master = if (o.master.len > 0) o.master else null, .port = o.master_port };
}

/// The assets folder when this checkpoint may start here; null with `problem` set when it may not.
fn startable(a: Allocator, o: api.Open, problem: *[]const u8) !?[]const u8 {
    if (try o.slideRefusal(a, "CUDA")) |why| {
        problem.* = why;
        return null;
    }
    if (o.master.len > 0 and !o.given.tp and !o.given.rank) { // the TF_TP_* place would ignore it
        problem.* = "--master names rank 0 with --tp and --rank; without them TF_TP_MASTER does";
        return null;
    }
    const experimental = @import("sys").environment.rawText("TF_EXPERIMENTAL");
    if (std.mem.eql(u8, o.model_type, "deepseek_v4") or std.mem.eql(u8, o.model_type, "deepseek_v41")) {
        _ = @import("sys").environment.parse("TF_EXPERIMENTAL", experimental) catch {
            problem.* = @import("sys").experimental.deepseek_message;
            return null;
        };
    }
    if (@import("sys").experimental.refusal(o.model_type, experimental)) |text| {
        problem.* = text;
        return null;
    }
    if (!std.mem.eql(u8, o.model_type, "deepseek_v41")) {
        problem.* = try std.fmt.allocPrint(a, "this build serves deepseek_v41 checkpoints only, not {s}", .{o.model_type});
        return null;
    }
    return startupEnv("TF_DSV41_ASSETS") orelse {
        problem.* = model.asset_names.unset;
        return null;
    };
}

pub const Served = struct {
    gpa: Allocator,
    io: std.Io,
    m: *model.Model,
    x: *ln.Lanes,
    nd: drive.NoDraft = .{},
    costs: costs_mod.Costs,
    arena: std.heap.ArenaAllocator,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    rec: Recorder,
    /// TF_DSV41_PHASES (phases.zig): the round's phases around the target and the pass
    phases: ?*ph.Phases = null,
    tt: timed.TimedTarget = undefined,
    tpass: timed.TimedPass = undefined,
    /// TF_DSV41_PREFILL_PIECES=1 (sched_host.zig): the batcher plans the host's rounds
    sched: ?*sched_host.SchedHost = null,
    /// TF_DSV41_LOOKUP_PLAN=1 (draft/lookup.zig): priced lookup drafts for each request's copies
    lookup: ?*lookup.Planner = null,
    /// --execution-witness on its path (cuda_witness.zig): the host's Info.witness, closed with the engine
    witness: ?*cuda_witness.Witness = null,
    witness_stop: std.atomic.Value(bool) = .init(false),

    /// Rank 0's engine over a loaded model (`drafts`: DSpark's pass, else serial windows through the same lanes).
    pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64) !*Served {
        return openWith(gpa, io, dir, assets, drafts, context, prompt_cache_gib, null, null);
    }

    /// `open` at the ranks serve's flags name (null: the TF_TP_* settings).
    pub fn openPlaced(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64, place: ?Place) !*Served {
        return openWith(gpa, io, dir, assets, drafts, context, prompt_cache_gib, null, place);
    }

    pub fn openBound(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64, bound: ?*const @import("core").checkpoint_identity.Bound) !*Served {
        return openWith(gpa, io, dir, assets, drafts, context, prompt_cache_gib, bound, null);
    }

    fn openWith(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64, bound: ?*const @import("core").checkpoint_identity.Bound, place: ?Place) !*Served {
        const m = try model.Model.open(gpa, io, dir, assets, .{ .drafts = drafts, .own_prefill = (try model.ownPrefillEnv()), .layers = try model.layersEnv(gpa), .prompt_cache_gib = prompt_cache_gib, .bound = bound, .place = place });
        errdefer m.close();
        if (m.rank() != 0) return error.NotRankZero; // the other ranks run `tf-dsv41 follow`
        const s = try gpa.create(Served);
        errdefer gpa.destroy(s);
        s.gpa = gpa;
        s.io = io;
        s.m = m;
        s.nd = .{};
        s.witness = null;
        s.witness_stop = .init(false);
        // draft pricing: the cached calibration and depth knobs (TF_DSV41_CALIB=measure: timed now, stored)
        const knobs = calib_env.Knobs.fromEnv();
        const want: calib_env.Shape = .{ .slots = m.slots, .world = m.f.comm.world(), .dspark = m.pass != null, .context = @intCast(@min(context orelse m.f.opts.limit, m.f.opts.limit)) };
        var cal = try calib_env.load(gpa, io, knobs, want, 64);
        defer if (cal.path) |p| gpa.free(p);
        if (cal.source == .measure) {
            errdefer cal.costs.deinit(gpa);
            const got = try calib_gpu.boot(gpa, io, m, dir, knobs, want);
            cal.costs.deinit(gpa);
            cal.costs = got.costs;
            cal.source = .measured;
            if (cal.path) |p| gpa.free(p);
            cal.path = got.path;
        }
        s.costs = cal.costs;
        std.log.info("dsv41 draft costs: {t}{s}{s}, verify 1 / 16 rows {d:.3} / {d:.3} ms, pass {d:.3} ms", .{ cal.source, if (cal.path != null) " " else "", cal.path orelse "", s.costs.windowMs(1), s.costs.windowMs(16), s.costs.draft });
        var pass = m.draftPass() orelse s.nd.pass();
        var tgt = m.gt.target();
        s.phases = try ph.Phases.fromEnv(gpa);
        if (s.phases) |x| {
            x.sync = .{ .ctx = m, .run = syncStream };
            m.f.phases = x;
            x.extra = .{ .ctx = m, .write = writeEngram };
            s.tt = .{ .inner = tgt, .p = x, .gpa = gpa, .io = io };
            s.tpass = .{ .inner = pass, .p = x };
            tgt = s.tt.target();
            pass = s.tpass.pass();
        }
        // draft trees (TF_DSV41_TREE / _DUP_MS / _ROWS; off by default): first-position siblings
        const trees = if (m.pass != null) try tree.Settings.fromEnv() else tree.Settings{};
        const gs = if (m.rows) |b| b.settings else try @import("graphs.zig").Settings.fromEnvOr(m.f.graphs_default);
        const forward_rows: usize = if (m.rows) |b| b.cap else m.f.planned_rows;
        const dsettings = try calib_env.bootDepthSettings(&calib_env.env, forward_rows, @min(forward_rows, gs.rows_max), gs.on, trees.siblings);
        // Only rank 0 allocates; its explicit row plans keep every TP follower on the same windows.
        const lane_alloc = try @import("sys").environment.read(bool, "TF_DSV41_LANE_ALLOC", false);
        s.x = try ln.Lanes.init(gpa, tgt, pass, s.costs, .{ .shape = gate_lanes.shapeOf(&m.f), .slots = m.slots, .step_rows = m.gt.prefill_rows, .siblings = trees.siblings, .sib_rows = trees.sib_rows, .dup = trees.dup, .depth = dsettings, .lane_alloc = lane_alloc, .spec = if (m.pass != null) try spec.Settings.fromEnv() else .{} });
        s.arena = std.heap.ArenaAllocator.init(gpa);
        const slot_cap: u32 = if (s.x.policy.depth.set.hybrid.enabled) @intCast(s.x.policy.depth.set.hybrid.max_rows) else 16;
        s.cfg = try lanes.Config.init(gpa, try s.x.model(s.arena.allocator(), 64), slot_cap, slot_cap - 1);
        s.x.policy.depth.forward_rows = if (m.rows) |b| b.cap else 16;
        // Table pricing keeps HTTP == CLI replay; lane allocation and TF_DSV41_DRAFT_TIMED enable live timing.
        s.cfg.timed = lane_alloc or try @import("sys").environment.read(bool, "TF_DSV41_DRAFT_TIMED", false);
        // the depth policy as booted (the reference's "DSpark on (depth ...)"): what a check reads from the log
        const dset = s.x.policy.depth.set;
        std.log.info("dsv41 depth: {t}, cap {d}, skip {s}, joint {d}, drafts priced {s}", .{ dset.mode, dset.cap, if (dset.skip) "on" else "off", dset.joint, if (s.cfg.timed) "by the wall clock" else "from the cost tables" });
        s.clock = .{ .io = io };
        s.core = lanes.Engine.init(gpa, &s.cfg, s.x.backend(), s.clock.clock());
        s.x.attach(&s.core);
        const window: u32 = @intCast(@min(context orelse m.f.opts.limit, m.f.opts.limit));
        const pieces_req = try model.Model.piecesEnv();
        const prompt_tail_verify = m.gt.prompt_tail == .verify;
        const pieces_rounds = pieces_req and m.gt.own_prefill and prompt_tail_verify;
        s.host = api.LaneHost.init(gpa, io, &s.core, hostInfo(.{ .benchmark_ranks = m.session.nccl.size, .benchmark_group = m.benchmark_group, .draft_kv = if (m.pass != null) .{ .bytes = @as(u64, @intCast(@import("dspark_emit.zig").ringRows(m.f.cfg))) * m.f.cfg.mtp_layers * (576 + 8), .dtype = .fp8_bf16 } else null, .lanes = m.slots, .context_window = window, .prefill_step = m.gt.prefill_rows, .structures = m.grammar != null, .sessions = m.sessions != null, .own_prefill = m.gt.own_prefill, .prompt_tail_verify = prompt_tail_verify, .pieces_rounds = pieces_rounds }));
        s.host.warm_quiet = warm_turns.quietFor(s.host.info_.warm_turns);
        s.host.info_.draft_sources = draftSources(m.pass != null, s.cfg.max_copy > 0);
        // the lanes run on LaneHost's thread: the model's CUDA context must be current there
        s.host.on_thread = .{ .ctx = m, .run = bindContext };
        // /metrics' device memory: bytes this rank holds in cuda.DeviceBuffers (weights, KV pool, staging), peak
        s.host.memory = .{ .read = readMemory };
        s.host.health = .{ .ctx = m, .read = @import("model_health.zig").serving };
        @import("model_health.zig").attach(m, &s.host);
        // TF_DSV41_PREFILL_PIECES=1: the batcher plans the rounds; served shape only, same setting on every rank
        s.sched = null;
        if (pieces_req) {
            if (!pieces_rounds) {
                if (!quiet) std.log.warn("TF_DSV41_PREFILL_PIECES=1 needs TF_DSV41_OWN_PREFILL=1 and TF_DSV41_PROMPT_TAIL=verify (the served shape); prompts run whole", .{});
            } else {
                const sh = try gpa.create(sched_host.SchedHost);
                sh.* = sched_host.SchedHost.init(gpa, io, &m.gt, try sched_host.SchedHost.settings(&m.gt));
                s.sched = sh;
                s.host.rounds = sh.rounds();
                m.gt.defer_release = true;
                var buf: [256]u8 = undefined;
                std.log.info("dsv41 rounds: {s}", .{sh.describe(&buf)});
            }
        } else std.log.info("dsv41 rounds: whole prompts at admission (TF_DSV41_PREFILL_PIECES=1: the reference server's pieces between decode rounds)", .{});
        logStartup(m, if (s.sched) |sh| sh.p.s.floor != null else false);
        s.lookup = null;
        const ls = try lookup.Settings.fromEnv();
        if (ls.plan) {
            const pl = try gpa.create(lookup.Planner);
            pl.* = lookup.Planner.init(ls, &s.x.policy.depth.costs, m.pass != null);
            s.lookup = pl;
            s.host.proposers = .{ .ctx = pl, .make = makeLookup, .free = freeLookup };
            std.log.info("dsv41 lookup: Python's priced plan (min match {d}, up to {d} rows{s}{s})", .{ ls.min_match, ls.max_rows, if (ls.copy_drafter) ", copy drafter" else "", if (ls.lookup) "" else ", lookup off" });
        }
        try s.host.start();
        s.rec = Recorder.init(gpa, io, s.host.engine());
        return s;
    }

    fn syncStream(ctx: *anyopaque) anyerror!void {
        const m: *model.Model = @ptrCast(@alignCast(ctx));
        try m.stream.synchronize();
    }

    fn readMemory(_: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const u = @import("cuda").usage(reset_peak);
        return .{ .active = u.device, .cache = 0, .peak = u.peak };
    }

    fn bindContext(ctx: *anyopaque) anyerror!void {
        const m: *model.Model = @ptrCast(@alignCast(ctx));
        try m.ctx.makeCurrent();
    }

    pub fn engine(s: *Served) api.Engine {
        return s.rec.engine();
    }

    /// The phases report's "engram" and "rowgraphs" counters (cumulative): row reader records and the gate's rounds.
    fn writeEngram(ctx: *anyopaque, w: *std.Io.Writer) anyerror!void {
        const m: *model.Model = @ptrCast(@alignCast(ctx));
        try w.writeAll(", \"engram\": {");
        if (m.f.engram_rows) |r| {
            const st = r.stats;
            try w.print("\"hits\": {d}, \"waited\": {d}, \"misses\": {d}, \"issued\": {d}, \"reads\": {d}, \"bytes\": {d}, \"wait_ms\": {d:.2}", .{ st.hits, if (@hasField(@TypeOf(st), "waited")) st.waited else 0, st.misses, st.issued, st.reads, st.bytes, @as(f64, @floatFromInt(if (@hasField(@TypeOf(st), "wait_ns")) st.wait_ns else 0)) / 1e6 });
        } else try w.writeAll("\"rows\": null");
        if (@import("engram_gate_fwd.zig").of(&m.f)) |g| try w.print(", \"gate_rounds\": {d}, \"gate_syncs\": {d}, \"gate_warm\": {d}, \"gate_failed\": {d}", .{ g.stats.rounds, g.stats.syncs, g.stats.warm, g.stats.failed });
        try w.writeAll("}");
        // the row windows' first uses (batch.zig): programs emitted and graphs captured, their host ms
        if (m.gt.rows) |b| {
            const st = b.stats;
            try w.print(", \"rowgraphs\": {{\"windows\": {d}, \"rows\": {d}, \"padded\": {d}, \"builds\": {d}, \"build_ms\": {d:.2}, \"captures\": {d}, \"capture_ms\": {d:.2}, \"eager\": {d}, \"prep_ms\": {d:.2}, \"stage_ms\": {d:.2}, \"launch_ms\": {d:.2}, \"keep_ms\": {d:.2}}}", .{ st.windows, st.rows, st.padded, st.builds, @as(f64, @floatFromInt(st.build_ns)) / 1e6, st.captures, @as(f64, @floatFromInt(st.capture_ns)) / 1e6, st.eager, @as(f64, @floatFromInt(st.prep_ns)) / 1e6, @as(f64, @floatFromInt(st.stage_ns)) / 1e6, @as(f64, @floatFromInt(st.launch_ns)) / 1e6, @as(f64, @floatFromInt(st.keep_ns)) / 1e6 });
        }
    }

    fn makeLookup(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, eos: []const u32) anyerror!lanes.proposer.Proposer {
        const pl: *const lookup.Planner = @ptrCast(@alignCast(ctx));
        const x = try gpa.create(lookup.Proposer);
        errdefer gpa.destroy(x);
        x.* = try lookup.Proposer.init(pl, gpa, prompt, eos);
        return x.proposer();
    }

    fn freeLookup(_: *anyopaque, p: lanes.proposer.Proposer) void {
        const x: *lookup.Proposer = @ptrCast(@alignCast(p.ptr));
        const gpa = x.req.index.gpa;
        x.deinit();
        gpa.destroy(x);
    }

    /// A drain's deadline: rounds end at a boundary first, so `close` can stop the followers cleanly (exit 0, not 70).
    pub fn halt(ctx: *anyopaque, reason: []const u8) void {
        const s: *Served = @ptrCast(@alignCast(ctx));
        s.host.halt(reason);
    }

    pub fn close(ctx: *anyopaque) void {
        const s: *Served = @ptrCast(@alignCast(ctx));
        const gpa = s.gpa;
        if (s.witness) |w| {
            s.witness_stop.store(true, .release);
            w.close();
        }
        s.host.stop();
        if (s.lookup) |pl| gpa.destroy(pl);
        if (s.sched) |sh| {
            s.m.gt.settleReleases();
            sh.deinit();
            gpa.destroy(sh);
        }
        s.m.f.stop() catch {}; // the followers' loops end
        if (s.phases) |x| {
            x.flush(gpa, s.io);
            s.m.f.phases = null;
            gpa.destroy(x);
        }
        s.rec.deinit();
        s.core.deinit();
        s.cfg.deinit(gpa);
        s.arena.deinit();
        s.x.reportSpec();
        s.x.deinit();
        s.costs.deinit(gpa);
        s.m.close();
        gpa.destroy(s);
    }
};

/// The engine as served, with each finished reply's prompt and reply ids appended to TF_DSV41_TRACE_TOKENS (when set).
pub const Recorder = struct {
    gpa: Allocator,
    io: std.Io,
    inner: api.Engine,
    path: ?[]const u8,
    mutex: std.Io.Mutex = .init,
    live: std.AutoHashMapUnmanaged(api.Id, *Rec) = .empty,
    /// every recorded line so far (the file is rewritten whole: one reply at a time)
    log: std.ArrayList(u8) = .empty,

    /// `sampling`: the request's own (seed included), so `tf-dsv41 generate` replays a sampled reply as it was asked
    const Rec = struct { r: *Recorder, sink: api.Sink, prompt: []u32, sampling: ?api.Sampling = null, out: std.ArrayList(u32) = .empty, drafted: u64 = 0, structure: ?Structure = null };
    /// a structured request's grammar (TF_DSV41_GRAMMAR), so `generate` replays it under the same grammar
    const Structure = struct { kind: []const u8, text: []const u8 };

    pub fn init(gpa: Allocator, io: std.Io, inner: api.Engine) Recorder {
        return .{ .gpa = gpa, .io = io, .inner = inner, .path = startupEnv("TF_DSV41_TRACE_TOKENS") };
    }

    pub fn deinit(r: *Recorder) void {
        var it = r.live.valueIterator();
        while (it.next()) |x| r.drop(x.*);
        r.live.deinit(r.gpa);
        r.log.deinit(r.gpa);
    }

    fn drop(r: *Recorder, x: *Rec) void {
        r.gpa.free(x.prompt);
        if (x.structure) |st| r.gpa.free(st.text);
        x.out.deinit(r.gpa);
        r.gpa.destroy(x);
    }

    const plain_vtable: api.Engine.VTable = .{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory };
    const stall_vtable: api.Engine.VTable = .{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory, .configure_stall = configureStall };

    pub fn engine(r: *Recorder) api.Engine {
        if (r.path == null) return r.inner;
        return .{ .ctx = r, .vtable = if (r.inner.vtable.configure_stall == null) &plain_vtable else &stall_vtable };
    }

    fn self(ctx: *anyopaque) *Recorder {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        return self(ctx).inner.info();
    }
    fn cancel(ctx: *anyopaque, id: api.Id) void {
        self(ctx).inner.cancel(id);
    }
    fn status(ctx: *anyopaque, out: *api.Status, stream_tokens: []u32) void {
        self(ctx).inner.status(out, stream_tokens);
    }
    fn memory(ctx: *anyopaque, reset_peak: bool) ?api.Memory {
        return self(ctx).inner.memory(reset_peak);
    }

    fn configureStall(ctx: *anyopaque, config: api.stall.Config) !void {
        const r = self(ctx);
        return r.inner.vtable.configure_stall.?(r.inner.ctx, config);
    }

    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const r = self(ctx);
        const x = r.gpa.create(Rec) catch return error.Busy;
        x.* = .{ .r = r, .sink = sink, .sampling = request.sampling, .prompt = r.gpa.dupe(u32, request.prompt) catch {
            r.gpa.destroy(x);
            return error.Busy;
        } };
        if (request.structure) |st| x.structure = .{ .kind = @tagName(st.kind), .text = r.gpa.dupe(u8, st.text) catch {
            r.drop(x);
            return error.Busy;
        } };
        {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            r.live.put(r.gpa, id, x) catch {
                r.drop(x);
                return error.Busy;
            };
        }
        return r.inner.submit(id, request, .{ .ctx = x, .event = event }) catch |err| {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            if (r.live.remove(id)) r.drop(x);
            return err;
        };
    }

    fn event(ctx: *anyopaque, id: api.Id, ev: *const api.Event) void {
        const x: *Rec = @ptrCast(@alignCast(ctx));
        const r = x.r;
        switch (ev.*) {
            .tokens => |t| x.out.appendSlice(r.gpa, t) catch {},
            .finished => |fin| {
                x.drafted = fin.stats.drafted;
                r.write(x);
            },
            else => {},
        }
        x.sink.event(x.sink.ctx, id, ev);
        if (ev.* == .finished) {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            _ = r.live.remove(id);
            r.drop(x);
        }
    }

    fn write(r: *Recorder, x: *const Rec) void {
        var line: std.Io.Writer.Allocating = .init(r.gpa);
        defer line.deinit();
        std.json.Stringify.value(.{ .prompt = x.prompt, .tokens = x.out.items, .drafted = x.drafted, .sampling = x.sampling, .structure = x.structure }, .{}, &line.writer) catch return;
        line.writer.writeByte('\n') catch return;
        r.log.appendSlice(r.gpa, line.written()) catch return;
        std.Io.Dir.cwd().writeFile(r.io, .{ .sub_path = r.path.?, .data = r.log.items }) catch {};
    }
};

pub const HostInfo = struct {
    benchmark_ranks: u32 = 1,
    benchmark_group: ?[]const u8 = null,
    draft_kv: ?api.DraftKv = null,
    lanes: u32 = 1,
    context_window: u32 = 0,
    prefill_step: u32 = 0,
    structures: bool = false,
    sessions: bool = false,
    own_prefill: bool = false,
    prompt_tail_verify: bool = false,
    pieces_rounds: bool = false,
};

pub fn hostInfo(o: HostInfo) api.Info {
    return .{
        .benchmark_ranks = o.benchmark_ranks,
        .benchmark_group = o.benchmark_group,
        .name = "dsv41-cuda",
        .draft_kv = o.draft_kv,
        .lanes = o.lanes,
        .context_window = o.context_window,
        .prefill_step = o.prefill_step,
        .structures = o.structures,
        .prompt_cache = o.sessions,
        .warm_turns = o.sessions and o.own_prefill and o.prompt_tail_verify and !o.pieces_rounds,
    };
}

fn draftSources(dspark: bool, copies: bool) api.DraftSources {
    return .{ .copies = copies, .drafter = if (dspark) .{ .kind = "DSpark" } else null };
}

test "host info: DeepSeek CUDA advertises warm_turns iff sessions and interruptible pieces are active" {
    const t = std.testing;
    const open_info = hostInfo(.{ .lanes = 4, .context_window = 65536, .prefill_step = 4096, .structures = true, .sessions = true, .own_prefill = true, .prompt_tail_verify = true }).ofLanes();
    try t.expect(open_info.prompt_cache and open_info.capability(.prompt_cache));
    try t.expect(open_info.warm_turns and open_info.capability(.warm_turns));
    try t.expect(!open_info.cache_salt and !open_info.capability(.cache_salt));
    try t.expect(open_info.structures and open_info.lanes == 4 and open_info.context_window == 65536);

    const no_own = hostInfo(.{ .lanes = 4, .context_window = 65536, .sessions = true, .own_prefill = false, .prompt_tail_verify = true }).ofLanes();
    try t.expect(no_own.prompt_cache and !no_own.warm_turns);

    const pieces_info = hostInfo(.{ .lanes = 4, .context_window = 65536, .sessions = true, .own_prefill = true, .prompt_tail_verify = true, .pieces_rounds = true }).ofLanes();
    try t.expect(pieces_info.prompt_cache and !pieces_info.warm_turns);

    const closed_info = hostInfo(.{ .lanes = 4, .context_window = 65536, .sessions = false, .own_prefill = true, .prompt_tail_verify = true }).ofLanes();
    try t.expect(!closed_info.prompt_cache and !closed_info.capability(.prompt_cache));
    try t.expect(!closed_info.warm_turns and !closed_info.capability(.warm_turns));
}

test "draft sources: DeepSeek names the loaded DSpark pass and never calls NoDraft an MTP head" {
    const t = std.testing;
    const active = draftSources(true, true);
    try t.expect(active.copies and !active.mtp);
    try t.expectEqualStrings("DSpark", active.drafter.?.kind);
    const plain = draftSources(false, true);
    try t.expect(plain.copies and !plain.mtp and plain.drafter == null);
}

test "token recorder: stall configuration reaches the inner engine" {
    const Fixture = struct {
        timeout_ns: u64 = 0,
        fn configure(ctx: *anyopaque, config: api.stall.Config) !void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.timeout_ns = config.timeout_ns;
        }
    };
    var f: Fixture = .{};
    const inner: api.Engine = .{ .ctx = &f, .vtable = &.{
        .info = undefined,
        .submit = undefined,
        .cancel = undefined,
        .status = undefined,
        .memory = undefined,
        .configure_stall = Fixture.configure,
    } };
    var r: Recorder = .{ .gpa = std.testing.allocator, .io = std.testing.io, .inner = inner, .path = "unused" };
    defer r.deinit();
    const engine_ = r.engine();
    try std.testing.expect(engine_.vtable.configure_stall != null);
    try engine_.vtable.configure_stall.?(engine_.ctx, .{ .timeout_ns = 17 });
    try std.testing.expectEqual(@as(u64, 17), f.timeout_ns);
}

test "token recorder: a refused submission releases its prompt and live entry" {
    const Fixture = struct {
        calls: usize = 0,
        fn info(_: *anyopaque) api.Info {
            return .{};
        }
        fn submit(ctx: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            f.calls += 1;
            return error.Closed;
        }
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
    };
    var f: Fixture = .{};
    const inner: api.Engine = .{ .ctx = &f, .vtable = &.{
        .info = Fixture.info,
        .submit = Fixture.submit,
        .cancel = undefined,
        .status = undefined,
        .memory = undefined,
    } };
    var r: Recorder = .{ .gpa = std.testing.allocator, .io = std.testing.io, .inner = inner, .path = "unused" };
    defer r.deinit();
    const engine_ = r.engine();
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 1 };
    const sink: api.Sink = .{ .ctx = &f, .event = Fixture.event };
    for ([_]api.Id{ 41, 42 }) |id| try std.testing.expectError(error.Closed, engine_.submit(id, &request, sink));
    try std.testing.expectEqual(@as(usize, 2), f.calls);
    try std.testing.expectEqual(@as(usize, 0), r.live.count());
}

test "host info: serve's rank flags name this rank's place, and without them the TF_TP_* settings do" {
    const env = @import("sys").environment.Process{};
    if (env.get("TF_TP_PORT") != null or env.get("TF_TP_PLAN_PORT") != null) return error.SkipZigTest; // they name the ports
    try std.testing.expectEqual(@as(?Place, null), rankPlace(.{ .dir = "d", .model_type = "deepseek_v41" }));
    const p = rankPlace(.{ .dir = "d", .model_type = "deepseek_v41", .tp = 2, .rank = 1, .given = .{ .tp = true, .rank = true }, .master = "10.0.0.1", .master_port = 29600 }).?;
    try std.testing.expectEqual(@as(u32, 2), p.world);
    try std.testing.expectEqual(@as(u32, 1), p.rank);
    try std.testing.expectEqualStrings("10.0.0.1", p.master.?);
    const c = try p.config();
    try std.testing.expectEqual(@as(u32, 2), c.world);
    try std.testing.expectEqual(@as(u32, 1), c.rank);
    try std.testing.expectEqualStrings("10.0.0.1", c.master);
    try std.testing.expectEqual(@as(u16, 29600), c.port);
    try std.testing.expectEqual(@as(u16, 29607), c.link_port);
    // --tp alone serves one rank at rank 0, and no master keeps the transport's own
    const one = rankPlace(.{ .dir = "d", .model_type = "deepseek_v41", .given = .{ .tp = true } }).?;
    try std.testing.expectEqual(@as(u32, 1), (try one.config()).world);
    try std.testing.expectEqual(@as(?[]const u8, null), one.master);
    // a rank outside the world is refused by the transport's own check
    try std.testing.expectError(error.BadSetting, (Place{ .world = 1, .rank = 1, .port = 29551 }).config());
    // --master alone would be dropped for the TF_TP_* place: refused by name
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?[]const u8, null), try startable(arena.allocator(), .{ .dir = "d", .model_type = "deepseek_v41", .master = "10.0.0.1" }, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--master") != null);
}
