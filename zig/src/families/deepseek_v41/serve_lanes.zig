//! DeepSeek-V4.1's served lanes over a backend `Model`: costs, draft trees, the lane engine, LaneHost and the recorder.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const ln = @import("draft/lanes.zig");
const drive = @import("draft/drive.zig");
const costs_mod = @import("draft/costs.zig");
const tree = @import("draft/tree.zig");
const calib_env = @import("draft/calib_env.zig");
const calib_lanes = @import("calib_lanes.zig");
const dspark = @import("draft/dspark.zig");
const spec = @import("draft/spec.zig");
const lookup = @import("draft/lookup.zig");
const ph = @import("phases.zig");
const timed = @import("phases_timed.zig");
const Allocator = std.mem.Allocator;

/// A served backend as the lanes see it: target, pass, calibration and the host's hooks, each null when absent.
pub const Model = struct {
    ptr: *anyopaque,
    /// LaneHost's name ("dsv41-cuda", "dsv41-metal")
    name: []const u8,
    slots: u32,
    /// the context limit the model was opened with (a request's `context` is clamped to it)
    limit: u64,
    /// tensor-parallel ranks (1: none)
    world: u32,
    prefill_step: u32,
    solo_prefill_step: u32 = 0,
    /// the widest forward the depth policy plans (row windows' cap)
    forward_rows: u32,
    /// DSpark's shape at this world, as the backend's model() declares it
    shape: dspark.Shape,
    /// the verify windows (iface.Target); backend-owned
    target: *const fn (ptr: *anyopaque) @import("draft/iface.zig").Target,
    /// DSpark's pass (null: serial windows through the same lanes)
    pass: *const fn (ptr: *anyopaque) ?@import("draft/iface.zig").Pass,
    /// TF_DSV41_CALIB=measure / zig: the draft-cost table, measured at boot, and its stored file's path (or null)
    calibrate: *const fn (ptr: *anyopaque, gpa: Allocator, io: std.Io, dir: []const u8, knobs: calib_env.Knobs, want: calib_env.Shape) anyerror!calib_lanes.Boot,
    /// TF_DSV41_PHASES (phases.zig): the round's phases around the target and the pass; null: none
    sync: ?ph.Sync = null,
    /// the phases report's family counters (phases.zig Extra); null: none
    extra: ?ph.Extra = null,
    /// the lanes run on LaneHost's thread: a backend whose state is per thread binds it there
    on_thread: ?api.LaneHost.ThreadInit = null,
    /// /metrics' device memory; null: Engine.memory reports none
    memory: ?api.MemorySource = null,
    /// the idle ticker that keeps the weights wired between requests (null: the backend holds no residency)
    keepalive: ?api.keepalive.Target = null,
    health: ?api.HealthSource = null,
    /// TF_DSV41_PREFILL_PIECES=1: the batcher plans the host's rounds
    rounds: ?*const fn (ptr: *anyopaque, gpa: Allocator, io: std.Io, host: *api.LaneHost) anyerror!void = null,
    /// `close`, before the backend's own teardown (the sched_host's settle); null: nothing
    settle: ?*const fn (ptr: *anyopaque) void = null,
    /// the followers' loops end (TP); null: nothing
    stop: ?*const fn (ptr: *anyopaque) void = null,
    /// TF_DSV41_PHASES: the forward's timers point at the served Phases (null clears them)
    set_phases: ?*const fn (ptr: *anyopaque, p: ?*ph.Phases) void = null,
    close: *const fn (ptr: *anyopaque) void,
    /// image input (the lanes' Info.vision); null: text only
    vision: ?api.Vision = null,
    draft_kv: ?api.DraftKv = null,
    /// the device and weights a stored cost table is specific to (0: none named)
    calib_id: u64 = 0,
    /// the calibration knobs (null: TF_DSV41_CALIB / _DIR / _FILE and HOME, as read at open)
    calib: ?calib_env.Knobs = null,
    /// backend-specific default cost table when calibration mode is `default` (null: FP8 defaults)
    default_costs: ?*const fn (Allocator, usize) anyerror!costs_mod.Costs = null,
    /// the draft trees' knobs (null: TF_DSV41_TREE / _DUP_MS / _ROWS, as read at open)
    trees: ?tree.Settings = null,
    /// prompts a `prefill_step` of rows at a time between the other streams' rounds (the target's pieces; stepsFromEnv)
    steps: bool = false,
    /// --decode-share: the replies' share of wall time beside a prompt's steps (null: `steps_decode_share` in steps)
    decode_share: ?f64 = null,
    /// the lanes' speculative pass while TF_DSV41_SPEC_DRAFT is unset (a backend that drafts behind its windows)
    spec_default: bool = false,
    /// speculative nucleus passes while TF_DSV41_SPEC_NUCLEUS is unset (backends with GPU filtered early picks)
    spec_nucleus_default: bool = false,
    /// lossless post-MTP suffix-copy hybrid drafting and exact shadow-row tree pricing while unset (Metal default)
    hybrid_default: bool = false,
    /// the backend keeps prompt states between requests (LaneHost Info.prompt_cache)
    prompt_cache: bool = false,
    /// the backend keeps a state at a rewind cut (LaneHost Info.rewind_cuts): disabled beside no kept state
    rewind_cuts: api.RewindCuts = .enabled,
};

/// The replies' share of wall time beside a prompt in steps when neither --decode-share nor the env names one.
pub const steps_decode_share = 0.25;

/// LaneHost's prompt share in steps: the flag's (through Info, with its row cap), the env's, else the default above.
fn applyShare(h: *api.LaneHost, backend: Model) void {
    // a blank TENSORFOLD_PREFILL_SHARE is unset, as LaneHost reads it
    const env_share = @import("sys").environment.Process.get(.{}, "TENSORFOLD_PREFILL_SHARE") orelse "";
    if (!backend.steps or backend.decode_share != null or env_share.len > 0) return;
    h.share.p = 1 - steps_decode_share;
}

/// Prompt steps for `slots` lanes: --decode-share above 0 or `stepsFromEnv`; unset, any slot beside another steps.
pub fn stepsFor(decode_share: ?f64, slots: u32) !bool {
    if (decode_share) |x| {
        if (!(x >= 0 and x < 1)) return error.BadDecodeShare;
        if (x > 0) return true;
    }
    if (try stepsFromEnv()) return true;
    // an explicit --decode-share 0 or TF_DSV41_PREFILL_PIECES=0 keeps prompts whole, as before #11854
    if (decode_share != null or try @import("sys").environment.read(?bool, "TF_DSV41_PREFILL_PIECES", null) != null) return false;
    return slots > 1; // a second long prompt no longer holds a decoding stream's replies for its whole fill
}

/// Prompt steps for a target with pieces: TF_DSV41_PREFILL_PIECES=1, or LaneHost's srpt order or a prompt share set.
pub fn stepsFromEnv() !bool {
    if (try @import("sys").environment.read(bool, "TF_DSV41_PREFILL_PIECES", false)) return true;
    if (@FieldType(api.LaneHost, "srpt").fromEnv().on) return true;
    const share = @FieldType(api.LaneHost, "share").fromEnv();
    return share.p < 1 or share.rows > 0 or share.policy != .stock;
}

pub const Served = struct {
    gpa: Allocator,
    io: std.Io,
    backend: Model,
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
    /// TF_DSV41_LOOKUP_PLAN=1 (draft/lookup.zig): priced lookup drafts for each request's copies
    lookup: ?*lookup.Planner = null,

    /// The engine over a backend's model (its DSpark pass, else serial windows through the same lanes).
    pub fn open(gpa: Allocator, io: std.Io, backend: Model, dir: []const u8, context: ?i64) !*Served {
        const s = try gpa.create(Served);
        errdefer gpa.destroy(s);
        s.gpa = gpa;
        s.io = io;
        s.backend = backend;
        s.nd = .{};
        const dspark_on = backend.pass(backend.ptr) != null;
        const limit: i64 = std.math.cast(i64, backend.limit) orelse return error.ContextTooLarge;
        const window: u64 = @intCast(@max(@min(context orelse limit, limit), 0));
        // draft pricing: the cached calibration and depth knobs (TF_DSV41_CALIB=measure: timed now, stored)
        const knobs = backend.calib orelse calib_env.Knobs.fromEnv();
        const want: calib_env.Shape = .{ .slots = backend.slots, .world = backend.world, .dspark = dspark_on, .context = window, .id = backend.calib_id };
        var cal = try calib_env.load(gpa, io, knobs, want, 64);
        defer if (cal.path) |p| gpa.free(p);
        if (cal.source == .default) if (backend.default_costs) |def_fn| {
            errdefer cal.costs.deinit(gpa);
            const alt = try def_fn(gpa, 64);
            cal.costs.deinit(gpa);
            cal.costs = alt;
        };
        if (cal.source == .measure) {
            errdefer cal.costs.deinit(gpa);
            const got = try backend.calibrate(backend.ptr, gpa, io, dir, knobs, want);
            cal.costs.deinit(gpa);
            cal.costs = got.costs;
            cal.source = .measured;
            if (cal.path) |p| gpa.free(p);
            cal.path = got.path;
        }
        s.costs = cal.costs;
        std.log.info("dsv41 draft costs: {t}{s}{s}, verify 1 / 16 rows {d:.3} / {d:.3} ms, pass {d:.3} ms", .{ cal.source, if (cal.path != null) " " else "", cal.path orelse "", s.costs.windowMs(1), s.costs.windowMs(16), s.costs.draft });
        var pass = backend.pass(backend.ptr) orelse s.nd.pass();
        var tgt = backend.target(backend.ptr);
        s.phases = try ph.Phases.fromEnv(gpa);
        if (s.phases) |x| {
            if (backend.sync) |sync| x.sync = sync;
            if (backend.extra) |extra| x.extra = extra;
            if (backend.set_phases) |set| set(backend.ptr, x);
            s.tt = .{ .inner = tgt, .p = x, .gpa = gpa, .io = io };
            s.tpass = .{ .inner = pass, .p = x };
            tgt = s.tt.target();
            pass = s.tpass.pass();
        }
        // draft trees (TF_DSV41_TREE / _DUP_MS / _ROWS; off by default): first-position siblings
        const trees = if (dspark_on) backend.trees orelse try tree.Settings.fromEnv() else tree.Settings{};
        var dset_in = try calib_env.depthSettingsFor(&calib_env.env, backend.shape.block);
        if (dspark_on and backend.hybrid_default and dset_in.mode == .cost) {
            if (backend.trees == null) dset_in.exact_tree_rows = true;
            if (calib_env.env("TF_DSV41_SAMPLED_CAL") == null) dset_in.sampled_cal = true;
            const hr: usize = @min(@as(usize, 16), backend.forward_rows);
            if (calib_env.env("TF_DSV41_HYBRID_SPARK") == null and hr > backend.shape.block + 1) {
                dset_in.hybrid = .{ .enabled = true, .max_rows = hr, .concave_copy = false, .copy_logistic = true, .contains = true };
                if (calib_env.env("TF_DSV41_DRAFT_DEPTH") == null) dset_in.cap = @max(dset_in.cap, hr - 1);
            } else if (dset_in.hybrid.enabled and dset_in.hybrid.max_rows > hr) {
                dset_in.hybrid.max_rows = hr;
                if (dset_in.cap >= hr) dset_in.cap = hr - 1;
            }
        }
        s.x = try ln.Lanes.init(gpa, tgt, pass, s.costs, .{ .shape = backend.shape, .slots = backend.slots, .siblings = trees.siblings, .sib_rows = trees.sib_rows, .dup = trees.dup, .depth = dset_in, .spec = if (dspark_on) try spec.Settings.fromEnvOr2(backend.spec_default, backend.spec_nucleus_default) else .{}, .plain_streams_default = 3, .steps = backend.steps, .step_rows = backend.prefill_step, .solo_step_rows = backend.solo_prefill_step });
        s.arena = std.heap.ArenaAllocator.init(gpa);
        s.cfg = try lanes.Config.init(gpa, try s.x.model(s.arena.allocator(), 64), backend.forward_rows, @min(15, backend.forward_rows - 1));
        s.x.policy.depth.forward_rows = backend.forward_rows;
        // drafts sized from cost tables, not the wall clock, so HTTP == CLI replay (TF_DSV41_DRAFT_TIMED=1: measured)
        s.cfg.timed = try @import("sys").environment.read(bool, "TF_DSV41_DRAFT_TIMED", false);
        // the depth policy as booted (the reference's "DSpark on (depth ...)"): what a check reads from the log
        const dset = s.x.policy.depth.set;
        std.log.info("dsv41 depth: {t}, cap {d}, skip {s}, joint {d}, drafts priced {s}", .{ dset.mode, dset.cap, if (dset.skip) "on" else "off", dset.joint, if (s.cfg.timed) "by the wall clock" else "from the cost tables" });
        s.clock = .{ .io = io };
        s.core = lanes.Engine.init(gpa, &s.cfg, s.x.backend(), s.clock.clock());
        s.x.attach(&s.core);
        const context_window: u32 = std.math.cast(u32, window) orelse return error.ContextTooLarge;
        s.host = api.LaneHost.init(gpa, io, &s.core, .{ .name = backend.name, .draft_kv = backend.draft_kv, .lanes = backend.slots, .context_window = context_window, .prefill_step = backend.prefill_step, .vision = backend.vision, .decode_share = backend.decode_share, .prompt_cache = backend.prompt_cache, .rewind_cuts = backend.rewind_cuts });
        applyShare(&s.host, backend);
        if (backend.steps) std.log.info("dsv41 prompts: {d} rows a step between the other streams' rounds, prompts {d:.2} of wall time beside replies", .{ backend.prefill_step, s.host.share.p });
        s.host.info_.logprobs = tgt.vtable.scored_prompt != null;
        // prompt rows from whole prompts: steps run one that asks for them whole; planned rounds never score them
        s.host.info_.prompt_logprobs = s.core.backend.vtable.prompt_rows and backend.rounds == null;
        s.host.info_.draft_sources = draftSources(dspark_on, s.cfg.max_copy > 0);
        // the lanes run on LaneHost's thread: a backend whose state is per thread binds it there
        s.host.on_thread = backend.on_thread;
        // /metrics' device memory: bytes this rank holds (weights, KV pool, staging), peak
        s.host.memory = backend.memory;
        s.host.keepalive_target = backend.keepalive;
        s.host.health = backend.health;
        // TF_DSV41_PREFILL_PIECES=1: the batcher plans the rounds; served shape only, same setting on every rank
        if (backend.rounds) |rounds| try rounds(backend.ptr, gpa, io, &s.host);
        s.lookup = null;
        const ls = try lookup.Settings.fromEnv();
        if (ls.plan) {
            const pl = try gpa.create(lookup.Planner);
            pl.* = lookup.Planner.init(ls, &s.x.policy.depth.costs, dspark_on);
            s.lookup = pl;
            s.host.proposers = .{ .ctx = pl, .make = makeLookup, .make_with_prediction = makeLookupWithPrediction, .free = freeLookup };
            s.host.info_.prediction = ls.lookup;
            std.log.info("dsv41 lookup: Python's priced plan (min match {d}, up to {d} rows{s}{s})", .{ ls.min_match, ls.max_rows, if (ls.copy_drafter) ", copy drafter" else "", if (ls.lookup) "" else ", lookup off" });
        }
        try s.host.start();
        s.rec = Recorder.init(gpa, io, s.host.engine());
        return s;
    }

    pub fn engine(s: *Served) api.Engine {
        return s.rec.engine();
    }

    fn makeLookup(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, eos: []const u32) anyerror!lanes.proposer.Proposer {
        const pl: *const lookup.Planner = @ptrCast(@alignCast(ctx));
        const x = try gpa.create(lookup.Proposer);
        errdefer gpa.destroy(x);
        x.* = try lookup.Proposer.init(pl, gpa, prompt, eos);
        return x.proposer();
    }

    fn makeLookupWithPrediction(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, prediction: []const []const u32, eos: []const u32) anyerror!lanes.proposer.Proposer {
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
        if (s.backend.settle) |settle| settle(s.backend.ptr);
        if (s.backend.stop) |stop| stop(s.backend.ptr);
        if (s.phases) |x| {
            x.flush(gpa, s.io);
            if (s.backend.set_phases) |set| set(s.backend.ptr, null);
            gpa.destroy(x);
        }
        s.rec.deinit();
        s.core.deinit();
        s.cfg.deinit(gpa);
        s.arena.deinit();
        s.x.reportSpec();
        s.x.deinit();
        s.costs.deinit(gpa);
        s.backend.close(s.backend.ptr);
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
        return .{ .gpa = gpa, .io = io, .inner = inner, .path = if (@import("sys").environment.Process.get(.{}, "TF_DSV41_TRACE_TOKENS")) |p| p else null };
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

fn draftSources(drafter: bool, copies: bool) api.DraftSources {
    return .{ .copies = copies, .drafter = if (drafter) .{ .kind = "DSpark" } else null };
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
