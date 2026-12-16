//! DeepSeek-V4.1's engine for the native server: lanes over the GPU target with DSpark on rank 0; other ranks follow.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const api = @import("engine_api");
const lanes = @import("lanes");
const model = @import("cuda_model.zig");
const ln = @import("draft/lanes.zig");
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
pub const families: []const api.Family = &.{.{ .model_type = "deepseek_v41", .formats = &.{ "exl3", "fp8" }, .raw_text = false }};

pub fn chip(_: Allocator) ?[]const u8 {
    return null;
}

/// The engine for `o.dir`, or null with `problem` set (the native_engines contract).
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "CUDA")) |why| {
        problem.* = why;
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
    const assets = startupEnv("TF_DSV41_ASSETS") orelse {
        problem.* = model.asset_names.unset;
        return null;
    };
    const s = Served.open(gpa, io, o.dir, assets, o.drafts, o.context, o.prompt_cache_gib) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "the DeepSeek-V4.1 CUDA engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    return .{ .engine = s.engine(), .close = Served.close, .ctx = s, .halt = Served.halt };
}

pub const Served = struct {
    gpa: Allocator,
    io: std.Io,
    m: *model.Model,
    x: *ln.Lanes,
    vision_sc: ?*@import("vision_sidecar.zig").Sidecar = null,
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

    /// Rank 0's engine over a loaded model (`drafts`: DSpark's pass, else serial windows through the same lanes).
    pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64) !*Served {
        return openBound(gpa, io, dir, assets, drafts, context, prompt_cache_gib, null);
    }

    pub fn openBound(gpa: Allocator, io: std.Io, dir: []const u8, assets: []const u8, drafts: bool, context: ?i64, prompt_cache_gib: ?f64, bound: ?*const @import("core").checkpoint_identity.Bound) !*Served {
        const m = try model.Model.open(gpa, io, dir, assets, .{ .drafts = drafts, .own_prefill = (try model.ownPrefillEnv()), .layers = try model.layersEnv(gpa), .prompt_cache_gib = prompt_cache_gib, .bound = bound });
        errdefer m.close();
        if (m.rank() != 0) return error.NotRankZero; // the other ranks run `tf-dsv41 follow`
        const s = try gpa.create(Served);
        errdefer gpa.destroy(s);
        s.gpa = gpa;
        s.io = io;
        s.m = m;
        s.nd = .{};
        // draft pricing: the cached calibration and depth knobs (TF_DSV41_CALIB=measure: timed now, stored)
        const knobs = calib_env.Knobs.fromEnv();
        const want: calib_env.Shape = .{ .slots = m.slots, .world = m.f.comm.world(), .dspark = m.pass != null, .context = @intCast(@min(context orelse m.f.opts.limit, m.f.opts.limit)), .id = calibConfigId(dir) };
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
        // Only rank 0 allocates; its explicit row plans keep every TP follower on the same windows.
        const lane_alloc = try @import("sys").environment.read(bool, "TF_DSV41_LANE_ALLOC", false);
        const ls = try lookup.Settings.fromEnv();
        const copy_first_env = try @import("sys").environment.read(bool, "TF_DSV41_COPY_FIRST", false);
        const copy_first = copy_first_env and ls.plan and ls.lookup;
        s.x = try ln.Lanes.init(gpa, tgt, pass, s.costs, .{ .shape = gate_lanes.shapeOf(&m.f), .slots = m.slots, .siblings = trees.siblings, .sib_rows = trees.sib_rows, .dup = trees.dup, .depth = try calib_env.depthSettings(&calib_env.env), .lane_alloc = lane_alloc, .copy_first = copy_first, .spec = if (m.pass != null) try spec.Settings.fromEnv() else .{} });
        s.arena = std.heap.ArenaAllocator.init(gpa);
        s.cfg = try lanes.Config.init(gpa, try s.x.model(s.arena.allocator(), 64), 16, 15);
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
        s.host = api.LaneHost.init(gpa, io, &s.core, hostInfo(.{ .benchmark_ranks = m.session.nccl.size, .benchmark_group = m.benchmark_group, .draft_kv = if (m.pass != null) .{ .bytes = @as(u64, @intCast(@import("dspark_emit.zig").ringRows(m.f.cfg))) * m.f.cfg.mtp_layers * (576 + 8), .dtype = .fp8_bf16 } else null, .lanes = m.slots, .context_window = window, .prefill_step = m.gt.prefill_rows, .structures = m.grammar != null, .sessions = m.sessions != null }));
        s.host.info_.draft_sources = draftSources(m.pass != null, s.cfg.max_copy > 0);
        s.vision_sc = null;
        if (@import("sys").environment.rawText("TF_DSV41_VISION_ADDR")) |raw_va| {
            const vs_mod = @import("vision_sidecar.zig");
            if (vs_mod.Sidecar.parseAddr(raw_va)) |hp| {
                const max_imgs = try @import("sys").environment.read(u32, "TF_DSV41_VISION_MAX_IMAGES", 50);
                const max_rows = try @import("sys").environment.read(u32, "TF_DSV41_VISION_MAX_ROWS", 40000);
                const sc = try gpa.create(vs_mod.Sidecar);
                sc.* = .{ .host = hp.host, .port = hp.port, .max_images = max_imgs, .max_rows = max_rows, .dim = m.f.cfg.hidden };
                s.vision_sc = sc;
                s.host.info_.vision = .{
                    .ctx = sc,
                    .prepare = vs_mod.Sidecar.prepare,
                    .image_token = 129264,
                    .image_tokens = max_imgs * 1024,
                    .max_images = max_imgs,
                    .explain = vs_mod.Sidecar.explain,
                };
                std.log.info("dsv41 vision: sidecar {s} (up to {d} images/frames, {d} max visual tokens)", .{ raw_va, max_imgs, max_rows });
            } else {
                std.log.warn("dsv41 vision: ignoring invalid TF_DSV41_VISION_ADDR={s}", .{raw_va});
            }
        }
        // the lanes run on LaneHost's thread: the model's CUDA context must be current there
        s.host.on_thread = .{ .ctx = m, .run = bindContext };
        // /metrics' device memory: bytes this rank holds in cuda.DeviceBuffers (weights, KV pool, staging), peak
        s.host.memory = .{ .read = readMemory };
        s.host.health = .{ .ctx = m, .read = @import("model_health.zig").serving };
        @import("model_health.zig").attach(m, &s.host);
        // TF_DSV41_PREFILL_PIECES=1: the batcher plans the rounds; served shape only, same setting on every rank
        s.sched = null;
        if ((try model.Model.piecesEnv())) {
            if (!(m.gt.own_prefill and m.gt.prompt_tail == .verify)) {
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
        const pred_on = try @import("sys").environment.read(bool, "TF_DSV41_PREDICTION", false);
        const pred_max = try @import("sys").environment.read(u32, "TF_DSV41_PREDICTION_MAX", 65536);
        if (ls.plan) {
            const pl = try gpa.create(lookup.Planner);
            pl.* = lookup.Planner.init(ls, &s.x.policy.depth.costs, m.pass != null);
            s.lookup = pl;
            s.host.proposers = .{
                .ctx = pl,
                .make = makeLookup,
                .make_with_prediction = if (pred_on and ls.lookup) makeLookupWithPrediction else null,
                .free = freeLookup,
            };
            s.host.info_.prediction = pred_on and ls.lookup;
            s.host.info_.prediction_max = pred_max;
            std.log.info("dsv41 lookup: Python's priced plan (min match {d}, up to {d} rows{s}{s}{s}{s})", .{ ls.min_match, ls.max_rows, if (ls.copy_drafter) ", copy drafter" else "", if (copy_first) ", copy-first" else "", if (pred_on and ls.lookup) ", prediction" else "", if (ls.lookup) "" else ", lookup off" });
        } else if (pred_on) {
            std.log.warn("dsv41 prediction: TF_DSV41_PREDICTION=1 requires TF_DSV41_COPY_DRAFTER=1 or TF_DSV41_LOOKUP_PLAN=1; disabled", .{});
        }
        try s.host.start();
        s.rec = Recorder.init(gpa, io, s.host.engine());
        return s;
    }

    fn calibConfigId(dir: []const u8) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("dsv41-calib-v13-p0070\x00");
        h.update(dir);
        h.update("\x00buckets=");
        for (@import("rowtab.zig").buckets) |b| {
            var tmp: [16]u8 = undefined;
            h.update(std.fmt.bufPrint(&tmp, "{d},", .{b}) catch "");
        }
        h.update("\x00");
        const keys = [_][:0]const u8{
            "TF_DSV41_EXPERT_TOPP",
            "TF_DSV41_DS_EXPERT_TOPP",
            "TF_DSV41_DS_EXPERT_TOPP_MODE",
            "TF_DSV41_X3LD_EPI",
            "TF_DSV41_X3LD_EPI_PD",
            "TF_DSV41_X3LD_EPI_SPLIT",
            "TF_DSV41_LIN2",
            "TF_DSV41_LIN2_CLUSTER",
            "TF_DSV41_ROUND_GRAPH",
            "TF_DSV41_ROUND_GRAPH_HEAD",
            "TF_DSV41_MHC_PFDEC",
            "TF_DSV41_COEF_LATE",
            "TF_DSV41_MHC_PROJ_DEFER",
            "TF_DSV41_MHC_PROJ_MIN_ROWS",
            "TF_DSV41_MHC_PROJ_SPIN",
            "TF_DSV41_KV_SKIP_CLEAN_SYNC",
            "TF_DSV41_ATTN_SPLIT_ROWS",
            "TF_DSV41_ATTN_SPLIT_SWA_ROWS",
            "TF_DSV41_ATTN_SPLIT_P2",
            "TF_DSV41_DRAFT_ATTN_SPLIT_ROWS",
            "TF_DSV41_DRAFT_CHAIN_CUDA",
            "TF_DSV41_NUCLEUS",
            "TF_DSV41_NUC_COMPACT",
            "TF_DSV41_DS_NUC_GAMMA",
            "TF_DSV41_DRAFT_ALPHA_TAIL",
            "TF_DSV41_DRAFT_BETA_TAIL",
            "TF_DSV41_MARKOV_FP8",
            "TF_DSV41_KV_SPLIT",
            "TF_DSV41_KV_SPLIT_COMPACT",
            "TF_DSV41_KV_SPLIT_DEDUP",
            "TF_DSV41_KV_SPLIT_EARLY",
            "TF_DSV41_KV_SPLIT_HISTORY",
            "TF_DSV41_ENGRAM_WKV_SHARD",
            "TF_TP_ROCE_CHUNKED_KB",
            "TF_TP_MAILBOX_MAX_KB",
            "TF_DSV41_INDEX_BUDGET_MIB",
            "TF_DSV41_R1",
            "TF_DSV41_DENSE_GB10",
            "TF_DSV41_DENSE_GB10_MTP",
            "TF_DSV41_DENSE_PDL",
            "TF_DSV41_L2PF",
            "TF_DSV41_L2PF_MB",
            "TF_DSV41_L2PF_O_MB",
            "TF_DSV41_L2PF_F_MB",
            "TF_DSV41_L2PF_X_MB",
            "TF_DSV41_L2PF_HEAD_MB",
            "TF_DSV41_L2PF_DELAY_US",
            "TF_DSV41_L2PF_ENGRAM_LATE",
            "TF_DSV41_L2PF_PACE_GBPS",
            "TF_DSV41_L2PF_SITE_MASK",
            "TF_DSV41_DS_L2PF_MASK",
            "TF_DSV41_L2PF_O_NO_IX",
            "TF_DSV41_L2PF_F2",
            "TF_DSV41_DSPARK_WIDTH",
            "TF_DSV41_DSPARK_NARROW",
            "TF_DSV41_DSPARK_W2",
            "TF_DSV41_DSPARK_W1",
            "TF_DSV41_DSPARK_FORCE_W",
            "TF_DSV41_DSPARK_EMIT_J",
            "TF_DSV41_ATTN_PO_DISCARD",
            "TF_DSV41_ATTN_SWA_DIRECT",
            "TF_DSV41_ATTN_FUSE_WOA",
            "TF_DSV41_L2PF_X_REORDER",
            "TF_DSV41_EMC",
            "TF_DSV41_MARKOV_RESCUE",
            "TF_DSV41_MARKOV_ANCHOR",
            "TF_DSV41_MARKOV_PARTS",
            "TF_DSV41_MARKOV_TAIL",
            "TF_DSV41_MARKOV_FULL",
            "TF_DSV41_DS_DRAFT_NUC",
            "TF_DSV41_DS_COMPACT",
            "TF_DSV41_ENGRAM_KEEPALIVE_MS",
            "TF_DSV41_BUCKET_VERIFY",
            "TF_DSV41_SHORT_IDX_SKIP",
        };
        const env = @import("sys").environment;
        for (keys) |k| {
            h.update(k);
            h.update("=");
            if (env.Process.get(.{}, k)) |v| h.update(std.mem.trim(u8, v, " \t\r\n"));
            h.update("\x00");
        }
        var digest: [32]u8 = undefined;
        h.final(&digest);
        const id = std.mem.readInt(u64, digest[0..8], .little);
        return if (id == 0) 1 else id;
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

    fn makeLookupWithPrediction(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, prediction: []const u32, eos: []const u32) anyerror!lanes.proposer.Proposer {
        const pl: *const lookup.Planner = @ptrCast(@alignCast(ctx));
        const x = try gpa.create(lookup.Proposer);
        errdefer gpa.destroy(x);
        x.* = try lookup.Proposer.initWithPrediction(pl, gpa, prompt, prediction, eos);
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
        s.host.stop();
        if (s.lookup) |pl| gpa.destroy(pl);
        if (s.vision_sc) |sc| gpa.destroy(sc);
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

const HostInfo = struct {
    benchmark_ranks: u32 = 1,
    benchmark_group: ?[]const u8 = null,
    draft_kv: ?api.DraftKv = null,
    lanes: u32 = 1,
    context_window: u32 = 0,
    prefill_step: u32 = 0,
    structures: bool = false,
    sessions: bool = false,
};

fn hostInfo(o: HostInfo) api.Info {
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
    };
}

fn draftSources(dspark: bool, copies: bool) api.DraftSources {
    return .{ .copies = copies, .drafter = if (dspark) .{ .kind = "DSpark" } else null };
}

test "host info: DeepSeek CUDA advertises prompt_cache iff sessions are open without enabling warm_turns" {
    const t = std.testing;
    const open_info = hostInfo(.{ .lanes = 4, .context_window = 65536, .prefill_step = 4096, .structures = true, .sessions = true }).ofLanes();
    try t.expect(open_info.prompt_cache and open_info.capability(.prompt_cache));
    try t.expect(!open_info.warm_turns and !open_info.capability(.warm_turns));
    try t.expect(!open_info.cache_salt and !open_info.capability(.cache_salt));
    try t.expect(open_info.structures and open_info.lanes == 4 and open_info.context_window == 65536);

    const closed_info = hostInfo(.{ .lanes = 4, .context_window = 65536, .sessions = false }).ofLanes();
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
