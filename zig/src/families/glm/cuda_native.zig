//! GLM-5.3-Flash NVFP4 native CUDA at TP over processes (--tp, --rank, NCCL's root): rank 0 serves, others follow.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const follow = @import("cuda_follow.zig");
const images_mod = @import("cuda_images.zig");
const glm_lanes = @import("cuda_lanes.zig");
const ranks = @import("cuda_ranks.zig");
const fw = @import("cuda_forward.zig");
const config = @import("config.zig");
const dflash = @import("dflash.zig");
const dflash_load = @import("dflash_load.zig");
const pages_mod = @import("cuda_pages.zig");
const share_mod = @import("cuda_share.zig");
const kp = @import("core").kv_prompts;
const kv = @import("core").kv_pool;

pub const model_type = "glm5_next";
pub const formats: []const []const u8 = &.{ "modelopt-nvfp4", "modelopt-mixed", "exl3", "tfq3", "tfq5" };
// cc-defer: a fixed window; the Python family sizes it from free memory (capacity.admit), port that when serving needs
pub const default_context: i64 = 8192;
pub const ceiling_switch = @import("cuda_env.zig").ceiling_switch;
pub const raisedCeiling = @import("cuda_env.zig").raisedCeiling;
pub const max_segments: u32 = 1;
pub const requestedLanes = @import("cuda_kv_ranks.zig").requestedLanes; // one with TF_GLM_KV_RANKS=1
pub const prompt_rows: u32 = fw.prefill_rows;
/// Chunk rows change prompt arithmetic: states keep and resume only where a cold pass cuts (cuda_prompt_cuts).
pub const snap_grid: u32 = prompt_rows;
pub const share_snapshot_tails = true;
/// cuda_prompt_cuts cuts a cold pass at the request's chunk starts too, so the server may send its message starts.
pub const request_starts = true;
pub const request_starts_switch = "TF_GLM_REQUEST_STARTS";
/// Starts closer than 256 tokens merge, as in the measured pair receipts (#2404); a 1-row minimum needs its own run.
pub const request_min_chunk: u32 = 256;
pub const request_starts_warm_quiet: u64 = 150 * std.time.ns_per_ms; // opted in: warm pass keeps next-turn cuts
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms; // one rank warms on its grid; ranks only opted in (cuda_snaps)
pub const warm_usable = true; // a warm pass keeps only an end a resume can use
/// TF_GLM_PROMPT_TAIL=1: a prompt that names no history keeps its last chunk start, as the KV pages' store does.
pub const snap_tail = "TF_GLM_PROMPT_TAIL";
/// `explain` words this family's open refusals too (where to set the rank and the id).
pub const explains_open = true;

/// The server's reading of this rank's room after its load (the budget streams are admitted by); null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
/// `slide` stays false: the server refuses --slide for a family without a learner (no `slide` here).
pub const Options = struct {
    context: usize,
    kv8: bool = false,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    room: ?Room = null,
    vision: ?images_mod.Limits = null, // --vision: rank 0's tower, every rank's image rows
    drafter: ?[]const u8 = null, // --drafter: DFlash2's folder (the same on every rank; needs drafts on)
    drafter_bits: u8 = 4, // --drafter-bits: 4 (default) or 0 (bf16)
    mtp_confidence: ?f64 = null, // --mtp-confidence: rank 0's lanes stop an MTP chain where its chance falls under it
    learn_conversations: bool = false, // --learn-conversations: with TF_GLM_REQUEST_STARTS=1, whole-state tier only
    rank: u32 = 0, // the launch's, resolved from --tp/--rank and TF_GLM_* (native/cuda_launch.zig)
    tp: u32 = 1,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
    launch_from: []const u8 = "",
};
/// --drafter: DFlash2 (incoai/GLM-5.3-Flash-DFlash2, Apache-2.0 weights) drafts instead of the MTP head.
pub const takes_drafter = true;
/// The smallest room among the other ranks and whose it is.
pub const Peer = struct { bytes: u64, rank: usize };

pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

pub const Loaded = struct {
    draft_kind: ?[]const u8 = null,
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 1,
    learn_bytes: usize = 0, // no learner: the streams keep all the room
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null,
    target: *engine.Engine, // the prompt cache keeps this engine's states (snap_*)
    peer_room: ?Peer = null, // rank 0: the server admits streams and kept states by this when it is smaller
    vision: ?*images_mod.Images = null, // rank 0's tower for the server's image offer
    layout: ?kv.Layout = null, // every stream's memory as one pool of KV pages (null: a window each, by TF_KV_PAGES)
    engine_paged: bool = false, // with a layout, the engine's own sequence takes pages too: the plan sets a window aside
    host_snaps: bool = false, // TF_GLM_HOST_CACHE: kept states in pinned host memory, --prompt-cache-gib of it
    witness_ranks: ?WitnessRanks = null, // rank 0: every rank on its host and folder (cuda_witness.agree); null: not
};

/// The ranks' gathered facts the execution witness binds, and how many there are.
pub const WitnessRanks = struct { peers: [32]u8, world: usize };
/// The execution witness's GLM-5.3-Flash path (native/cuda_witness reads it by this name).
pub const witness = @import("cuda_witness.zig");

pub fn benchmark(p: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .ranks = @intCast(own.group.world), .group = own.benchmark_group };
}

/// The pool behind every stream: the engine's own sequence and `streams` more on `pages` KV pages, on every rank.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    const l = own.layout orelse return error.NoPages;
    const kept = @import("cuda_kv_host.zig").pagesFor(pages_mod.pageBytes(own.e), own.e.capacity, pages);
    try own.lanes.x.pool(streams + 1, kept, l.pageBytes());
    own.e.pages = try pages_mod.Pages.init(own.gpa, own.e, l, streams + 1, kept, true);
}

/// TF_KV_SHARE: the plan's `snaps` slots on each rank, a state each at the window's last mark (the layout's slot).
pub fn share_states(p: *anyopaque, snaps: usize, parallel: u32, planned: ?kv.Budget) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    if (own.share == 0) return;
    const l = own.layout orelse return error.NoPages;
    const slot = l.snap_bytes;
    const host = try snapshots.pages.onHost();
    const n = if (host) own.share else snaps; // TF_GLM_HOST_CACHE: in host memory, outside the device plan
    own.e.share_pages = n > 0; // no slot, no store: rank 0 counts its idle pages as the followers do
    if (n > 0) try readySnapshots(own, n * slot);
    const want = share_mod.advice(n, parallel, l, if (host) null else planned) orelse return;
    const why = "TF_KV_SHARE={d} keeps {d} states in the prompt cache's slots, under 4 a GLM stream at --parallel {d}: live streams evict each other's before a resume; ";
    if (want.gib) |gib| std.log.warn(why ++ "{d} take TF_KV_SHARE={d} and --prompt-cache-gib {d}", .{ own.share, n, parallel, want.states, want.states, gib }) else if (want.most >= want.states) std.log.warn(why ++ "{d} take TF_KV_SHARE={d}", .{ own.share, n, parallel, want.states, want.states }) else std.log.warn(why ++ "the room holds {d} at any --prompt-cache-gib", .{ own.share, n, parallel, want.most });
}

/// Rank 0, its pool attached: choose the expert form and publish MTP's window prices, timed or kept.
pub fn priceWindows(p: *anyopaque, io: std.Io, ctx: *const cuda.Context, dir: []const u8, facts: lanes.Model) !lanes.Model {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.lanes.costs = try @import("cuda_lane_costs.zig").price(own.gpa, io, ctx, dir, own.lanes.x) orelse return facts;
    var repriced = own.lanes.factsWithCopies(own.copies);
    repriced.draft_kv = facts.draft_kv;
    return repriced;
}
/// Whether a request's caches fit now (the lane host's admission, on its engine thread).
pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.lanes.fits(prompt, max_tokens);
}

/// The pages a request needs a class (#2444 C1): all from one owner class, which its reservation chooses.
pub fn kvNeed(p: *anyopaque, prompt: u32, max_tokens: u32) @import("engine_api").kv_ledger.classes.Need {
    const own: *Owned = @ptrCast(@alignCast(p));
    const pages = own.e.pages orelse return .{ .one = .{ .n = 0 } };
    return .{ .one = .{ .n = pages_mod.need(pages.layout, prompt, max_tokens) } };
}

/// Why a request can never fit (past the window or the KV table): refused at admission, before any rank step.
pub fn refuse(p: *anyopaque, prompt: u32, max_tokens: u32) ?[]const u8 {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.lanes.refuse(prompt, max_tokens);
}

/// The page pool the load ledger watches: rank 0's, the one that takes and gives pages for every rank.
pub fn kvPool(p: *anyopaque) ?kv.Source {
    const own: *Owned = @ptrCast(@alignCast(p));
    const pages = own.e.pages orelse return null; // a window a stream
    if (!pages.leader) return null;
    return .{ .pool = &pages.pool, .page_tokens = @import("cuda_state.zig").page_rows };
}

const place_mod = @import("cuda_native_place.zig");
pub const Place = place_mod.Place;
pub const weightShare = place_mod.weightShare;

pub const capacity = @import("cuda_native_limits.zig").capacity;

/// A request's last verify window: the plan's window holds that many rows past the context, as `capacity` does.
pub const window_rows: u32 = fw.window_rows;

const snapshots = @import("cuda_snapshots.zig");

const Owned = struct {
    gpa: std.mem.Allocator,
    benchmark_group: ?[]const u8,
    progress: cuda.startup_watch.Watcher,
    group: cuda.tp_group.Group, // the ranks' communicator; two ranks add RoCE writes for the main stream's small gathers
    e: *engine.Engine,
    link: follow.Link,
    lanes: glm_lanes.Lanes,
    layout: ?kv.Layout,
    share: usize, // TF_KV_SHARE: states the shared store over the pool's pages keeps (0: the host store)
    copies: @import("cuda_copy_policy.zig").Policy, // TF_GLM_COPIES=1: verified root and context copies (and TF_GLM_COPY_SHARE)
};

const env = @import("sys").env;

/// TF_ROCE_MAX_KB in KiB, bounded by the RDMA scatter/gather length before any allocation.
pub fn roceBytes(text: ?[]const u8) !usize {
    const v = text orelse return 4096 << 10;
    const n = std.fmt.parseInt(usize, v, 10) catch return error.BadRoceCap;
    if (n == 0 or n > std.math.maxInt(u32) / 1024) return error.BadRoceCap;
    return std.math.mul(usize, n, 1024) catch return error.BadRoceCap;
}

const startup = @import("cuda_start.zig");
const paging = startup.paging;

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    try @import("cuda_env.zig").startup();
    try @import("cuda_env.zig").requestStartsAlone(o.learn_conversations); // before any rank opens
    try cuda.rendezvous.fromMaster(o, cuda.rendezvous.Process{}, cuda.rendezvous.Process{}); // NCCL's root, before anything reads it
    const p = try place_mod.place(o);
    const roce_bytes = try roceBytes((@import("sys").environment.Process{}).get("TF_ROCE_MAX_KB"));
    if (p.world > 1 and std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
    var problem: []const u8 = "";
    var set = ranks.Settings.read(&ranks.environment, &problem) catch |err| {
        std.log.err("{s}", .{problem});
        return err;
    };
    ranks.wirePieces(&set, p.world, &ranks.environment);
    try @import("cuda_roce_multi.zig").validate(p.world, p.rank, set.roce_multi);
    set.kv8 = o.kv8;
    if (share_mod.moved((@import("sys").environment.Process{}).get("TF_GLM_KV_SHARE") orelse "")) return error.GlmKvShareMoved; // before any rank opens
    const share_snaps = try kp.sharing();
    if (share_mod.tooMany(share_snaps)) {
        std.log.err("TF_KV_SHARE={d} asks more kept states than the {d} it keeps: set {d} or fewer", .{ share_snaps, kv.most_snaps, kv.most_snaps });
        return error.GlmShareTooMany;
    }
    return startup.open(io, p, startup.pagesText(), set, cuda.tp_watch, StartArgs{ .gpa = gpa, .io = io, .ctx = ctx, .dir = dir, .o = o, .p = p, .roce_bytes = roce_bytes, .share = share_snaps, .kernels = kernels }, openRank, startup.log);
}

const StartArgs = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    dir: []const u8,
    o: Options,
    p: Place,
    roce_bytes: usize,
    share: usize,
    kernels: ?[]const u8,
};

/// After liveness and page settings: NCCL, the engine and the link, then a follower's loop or rank zero's lanes.
fn openRank(a: StartArgs, set: ranks.Settings) !Loaded {
    const gpa = a.gpa;
    const io = a.io;
    const ctx = a.ctx;
    const dir = a.dir;
    const o = a.o;
    const p = a.p;
    const roce_bytes = a.roce_bytes;
    const copies = try @import("cuda_copy_policy.zig").read(o.drafts);
    var load_cache = @import("core").checkpoint.cache.Load.begin(io, p.world > 1);
    defer load_cache.deinit();
    // TF_KV_SHARE keeps prompts as the pool's pages: refused before the weights load, every rank told (startup)
    if (a.share > 0 and !set.pages) return error.GlmShareNeedsPages;
    if (@import("cuda_kv_host.zig").onHost() and !set.pages) return error.GlmKvHostNeedsPages;
    try startup.sharing(set.kv_split, a.share);
    cuda.memory_receipt.emit(@intCast(p.rank), .load_begin, true); // the four phases tools/memory_receipts.py reads
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.benchmark_group = null;
    own.share = a.share;
    own.copies = copies;
    // every connection registered at init, while memory is free (lazily, a full GB10's ibv_reg_mr can refuse it)
    if (std.c.getenv("NCCL_RUNTIME_CONNECT") == null) _ = env.setenv("NCCL_RUNTIME_CONNECT", "0", 0);
    // NCCL's cuMem host buffers wore out GB10's driver pool under load (NV_ERR_NO_MEMORY; next ranks failed to start)
    if (std.c.getenv("NCCL_CUMEM_HOST_ENABLE") == null) _ = env.setenv("NCCL_CUMEM_HOST_ENABLE", "0", 0);
    if (std.c.getenv("NCCL_CUMEM_ENABLE") == null) _ = env.setenv("NCCL_CUMEM_ENABLE", "0", 0);
    // NCCL_COMM_ID holds NCCL's bootstrap to its subnet past NCCL_SOCKET_IFNAME: a follower naming one lets it pick
    if (p.rank > 0 and std.c.getenv("NCCL_SOCKET_IFNAME") != null) _ = env.unsetenv("NCCL_COMM_ID");
    var diag = cuda.p2p_report.begin(p.rank, p.world);
    defer diag.end();
    own.progress = .init(io, p.rank, p.world, diag.capture);
    own.progress.start();
    errdefer own.progress.end();
    own.progress.enter(.nccl_init);
    var lib = try cuda.nccl.Library.open();
    errdefer lib.close();
    var id: cuda.nccl.UniqueId = undefined;
    if (p.rank == 0) {
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId"); // the root at NCCL_COMM_ID
        cuda.tp_watch.sendId(&id.internal);
    } else id.internal = try cuda.tp_watch.takeId(io); // rank 0's, over this rank's line
    const comm = try cuda.startup_log.init(io, ctx.d, &lib, id, p.rank, p.world);
    own.group = .{ .lib = lib, .comm = comm, .rank = p.rank, .world = p.world };
    errdefer own.group.destroyComm(); // guarded: after an abort it destroys nothing
    cuda.p2p_report.beforePeers(&diag, .{ .lib = &own.group.lib, .comm = comm, .later = true });
    own.progress.enter(.peer_warmup);
    if (p.world > 1) try @import("cuda_warm_peers.zig").warm(io, ctx.d, &own.group, .of(set.split, set.ring), &diag);
    cuda.p2p_report.afterInit(&diag, .{ .lib = &own.group.lib, .comm = comm, .d = ctx.d, .later = true });
    const cap = capacity(o.context);
    own.progress.enter(.weights);
    own.e = try engine.Engine.init(gpa, io, ctx.d, ctx, dir, &own.group.lib, own.group.comm, p.rank, p.world, .{ .capacity = cap, .mtp = o.drafts, .settings = set, .vision = o.vision, .drafter = o.drafter != null, .owner = &own.group });
    errdefer own.e.deinit();
    if (a.share != 0 and own.e.settings.pages and @import("core").profile.pageTier())
        try @import("cuda_page_disk.zig").capture(own.e, a.kernels);
    if (o.vision) |lim| { // before the rooms: the tower's bytes count against rank 0's
        var problem: []const u8 = "";
        const ql: cuda.qlinear.Linear = .{ .lane = &own.e.m.lane, .nvfp4_prompt = &own.e.m.prompt }; // the tower's MXFP8, NVFP4
        own.e.images = (try images_mod.Images.init(gpa, io, ctx.d, own.e.stream, dir, lim, fw.prefill_rows + 1, p.rank == 0, ql, &problem)) orelse {
            std.log.err("{s}", .{problem});
            return error.NoVisionTower;
        };
    }
    return @import("cuda_open_owner.zig").finish(own.e, OpenArgs{
        .own = own,
        .io = io,
        .ctx = ctx,
        .o = o,
        .p = p,
        .cap = cap,
        .roce_bytes = roce_bytes,
        .load_cache = &load_cache,
        .dir = dir,
        .kernels = a.kernels,
    }, finishRank);
}

const OpenArgs = struct {
    load_cache: *@import("core").checkpoint.cache.Load,
    own: *Owned,
    io: std.Io,
    ctx: *const cuda.Context,
    o: Options,
    p: Place,
    cap: usize,
    roce_bytes: usize,
    dir: []const u8,
    kernels: ?[]const u8,
};

fn finishRank(a: OpenArgs) !Loaded {
    const own = a.own;
    const set = own.e.settings;
    const gpa = own.gpa;
    const io = a.io;
    const ctx = a.ctx;
    const o = a.o;
    const p = a.p;
    const cap = a.cap;
    const roce_bytes = a.roce_bytes;
    if (o.drafter) |dd| { // before the rooms: its weights and scratch count against every rank's
        if (!o.drafts) return error.DrafterNeedsDrafts;
        own.e.drafter = try dflash_load.load(gpa, io, own.e, dd, p.rank, p.world, o.drafter_bits);
    }
    // the group's own RoCE path (every rank or none), unless TF_GLM_ROCE_MULTI=1 lends fabric/tp's wire
    if (ranks.ownRoce(set, p.world)) try own.group.openRoce(gpa, io, ctx.d, own.e.stream, roce_bytes);
    errdefer if (own.group.fast) |f| f.deinit();
    try @import("cuda_p2p.zig").open(gpa, ctx.d, &own.group, own.e.stream, own.e.m.glue.p2p_gather); // both ranks, or neither
    errdefer if (own.group.p2p) |x| {
        x.deinit();
        own.group.p2p = null;
    };
    try @import("cuda_roce_multi.zig").open(gpa, io, ctx.d, &own.group, set.roce_multi); // three ranks or more, likewise
    errdefer if (own.group.multi) |m| m.deinit(m.ctx);
    own.e.installGroup(&own.group, o.launch_from);
    own.link = try follow.Link.init(gpa, ctx.d, &own.group.lib, own.group.comm, own.e.stream, try follow.linkCapacity(cap, o.vision));
    errdefer own.link.deinit();
    try @import("cuda_prompt_logprobs.zig").prepare(own.e);
    own.e.snap_setup = .{ .ptr = own, .run = readySnapshots };
    try @import("cuda_kv_host.zig").prepare(ctx.d, pages_mod.pageBytes(own.e), own.e.capacity, own.e.w.config.latentRow() * 2);
    if (p.world > 1) try a.load_cache.finishAfter(.{ io, own.e.checkpoint_digest }, cuda.tp_watch.ready) else a.load_cache.finish();
    // Rank 0 admits by the smallest room of the ranks; its sizes are the largest (the first ranks take the remainder).
    const rooms = try gpa.alloc(u64, p.world);
    defer gpa.free(rooms);
    const mine: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    try ranks.gather(u64, ctx.d, &own.group.lib, own.group.comm, own.e.stream, p.rank, mine, rooms);
    var peer: ?Peer = null;
    for (rooms[1..], 1..) |r, q| if (peer == null or r < peer.?.bytes) {
        peer = .{ .bytes = r, .rank = q };
    };
    const peers = if (p.world > 1) try witness.gather(gpa, witness.mine(gpa, io, ctx, a.dir, a.kernels), ctx.d, &own.group.lib, own.group.comm, own.e.stream, p.rank, p.world) else null;
    own.benchmark_group = try @import("core").benchmark_group.cuda(gpa, io, ctx, &own.group, own.e.stream);
    errdefer if (own.benchmark_group) |b| gpa.free(b);
    // every rank loaded and agreed (cuda_ranks) before the first step; the digest names what they agreed on
    cuda.memory_receipt.emit(@intCast(p.rank), .load_end, false);
    if (p.rank != 0) { // a follower never serves: it runs rank 0's steps, frees what it owns, then leaves the process
        startup_phase(own, .following);
        follow.follow(own.e, &own.link) catch |err| {
            std.log.err("rank {d}: following rank 0 stopped ({s})", .{ p.rank, @errorName(err) });
            cuda.tp_watch.fail(@errorName(err)); // rank 0 and the others stop with it
            std.c._exit(1); // the stream may hold kernels waiting on a gone rank: a normal exit would join them
        };
        cuda.tp_watch.ended();
        std.log.info("rank {d}: rank 0 ended; leaving", .{p.rank});
        cuda.memory_receipt.emit(@intCast(p.rank), .cleanup_begin, false);
        release(own);
        cuda.memory_receipt.emit(@intCast(p.rank), .cleanup_end, false);
        std.process.exit(0);
    }
    // Rank 0: PROMPT_STEPS=0 whole, PROMPT_MANY=1 one pass, MULTI_FILL (default on, =0 off) resumed too, SHARED=0 alone
    const steps = try @import("sys").environment.value(bool, "TF_GLM_PROMPT_STEPS", ranks.environment("TF_GLM_PROMPT_STEPS"), true);
    const shared = try @import("sys").environment.value(bool, "TF_GLM_SHARED", ranks.environment("TF_GLM_SHARED"), true);
    own.link.lead(cuda.tp_watch.open(), p.world); // the other ranks begin asleep (follow): the first step wakes them
    if (own.e.local.len > 0 and o.mtp_confidence != null) return error.SharesOneRankEach; // chances need every share's
    own.lanes = .{ .x = .{ .e = own.e, .link = &own.link }, .whole = !steps, .steps = try @import("cuda_lanes_fill.zig").fromEnv(own.share > 0, own.e.m.tiled, own.e.local.len), .alone = !shared or own.e.local.len > 0, .mtp_confidence = o.mtp_confidence };
    const extra: u64 = (if (o.drafter != null) dflash.ring_bytes else 0) + if (own.e.images) |v| v.streamBytes() else @as(usize, 0);
    own.layout = if (set.pages) try pages_mod.layout(gpa, own.e, extra) else null;
    if (own.share > 0) if (own.layout) |*l| { // TF_KV_SHARE: the plan counts each kept state's slot
        own.e.share_pages = true;
        l.snap_bytes = pages_mod.shareSlot(own.e);
    };
    var facts = own.lanes.factsWithCopies(own.copies);
    facts.draft_kv = if (own.e.drafter != null) .{ .bytes = dflash.ring_bytes, .dtype = .bf16 } else if (own.e.mtp) @import("cuda_state.zig").mtpKv(own.e.capacity, own.e.w.config.latentRow(), own.e.settings.kv8) else null;
    return .{
        .draft_kind = if (own.e.drafter != null) "DFlash2" else null,
        .backend = @import("cuda_prompt_cuts.zig").declared(own.lanes.backend(), own.e.c.dsa),
        .facts = facts,
        .rows = glm_lanes.max_rows,
        .stream_bytes = own.e.seqBytes() + extra, // each stream past the first makes its own sequence on every rank
        .free_streams = 1, // the first is the sequence the engine made
        .ctx = own,
        .deinit = close,
        .target = own.e,
        .peer_room = peer,
        .vision = own.e.images,
        .layout = own.layout,
        .engine_paged = set.pages,
        .host_snaps = try snapshots.pages.onHost(),
        .witness_ranks = if (peers) |d| .{ .peers = d, .world = p.world } else null,
    };
}

// Each rank keeps a copy under rank 0's id, in the room rank 0 admitted by (the smallest over the ranks).

/// The rounded pages for a committed prefix, including the head's possible verify window.
pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    return snapshots.residentBytes(e, at);
}

/// The first legal chunk mark, with the same page rounding and possible head window used by cache admission.
pub fn snap_min_bytes(ptr: *anyopaque) u64 {
    return snap_bytes(ptr, snap_grid);
}
pub const snap_link = snapshots.link;
/// Reserve every spare page inside the admitted cache budget before requests can enter either rank.
pub fn snap_ready(ptr: *engine.Engine, budget: u64) !u64 {
    if (ptr.snap_setup) |s| try s.run(s.ptr, budget) else try ptr.prepareSnapshots(budget);
    return 0; // the store accounts both held and spare pages through its vtable
}
fn readySnapshots(ptr: *anyopaque, budget: u64) !void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const x: follow.Leader = .{ .e = own.e, .link = &own.link }; // its steps wake the ranks asleep on their lines
    try x.snapshots(budget);
    try x.idle(); // no stream yet: they sleep again until the first
}

pub fn snap_charged(ptr: *anyopaque, saved: *anyopaque) u64 {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    const k: *engine.Kept = @ptrCast(@alignCast(saved));
    return e.snaps.get(k.id).?.lease.ids.items.len * snapshots.pages.page;
}

pub fn snap_spare(ptr: *anyopaque) u64 {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    return if (e.snap_pages) |*p| p.spare() else 0;
}

pub fn snap_reuses(ptr: *anyopaque, at: u32) bool {
    return snap_spare(ptr) >= snap_bytes(ptr, at);
}

/// TF_KV_SHARE: the pool pages a kept state holds itself, and whether it may give them back (cuda_share.zig).
pub const snap_pool_pages = share_mod.statePages;
pub const snap_reclaimable = share_mod.stateReclaimable;

/// The prompt pass stands at `at` (a mark at a chunk start): copy the state there under a new id, with its cuts below.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    _ = owner;
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    if (e.pos() != at) return error.NotAtMark;
    const k = try e.gpa.create(engine.Kept);
    errdefer e.gpa.destroy(k);
    k.* = .{ .id = try e.keepState(), .at = at, .below = @import("cuda_prompt_cuts.zig").below(e.cur.cuts.items, at) };
    e.snaps.getPtr(k.id).?.owner = k;
    return k;
}

/// TF_KV_SHARE's resume waits in `owner` for the pass's start on every rank; any other would leave the ranks behind.
pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    if (share_mod.of(e) == null) return error.RestoredInPromptPass;
    const o: *share_mod.Owner = @ptrCast(@alignCast(owner orelse return error.NoGlmOwner));
    const k: *engine.Kept = @ptrCast(@alignCast(saved));
    if (@import("cuda_snapshot_refs.zig").active(e)) {
        if (!@import("cuda_prompt_cuts.zig").resumes(o.len, o.cuts, k.at, k.below)) return error.NonCanonicalResume;
        try @import("cuda_snapshot_refs.zig").pin(e, k.id);
        o.pin = k.id;
    }
    o.pending = k.*;
}

/// TF_KV_SHARE: the pool the shared store keeps prompts in, rank 0's pages (null: a window a stream).
pub fn share_pool(ptr: *anyopaque) ?*kv.Pool {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    const p = e.pages orelse return null;
    return &p.pool;
}

/// TF_KV_SHARE: the store the prompt passes keep and resume through, on rank 0's pages (null: none).
pub fn share_attach(ptr: *anyopaque, prompts: ?kp.Prompts) void {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    if (e.pages) |p| p.prompts = prompts;
}

/// TF_KV_SHARE: rows past the store's pages are each rank's snapshots, paid by the cache's room: it makes no pages.
pub const share_kept_ppm: u32 = 0;
pub const share_salted = true; // its share query keys by the request's content key and salt (cuda_share.zig)
pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    const k: *engine.Kept = @ptrCast(@alignCast(saved));
    e.dropState(k.id);
    e.gpa.destroy(k);
}

fn close(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const rank: u32 = @intCast(own.group.rank);
    cuda.memory_receipt.emit(rank, .cleanup_begin, false);
    cuda.tp_watch.ended(); // the other ranks leave on the end step, so their lines close on purpose from here
    own.lanes.x.end() catch {};
    own.lanes.deinit();
    release(own);
    cuda.memory_receipt.emit(rank, .cleanup_end, false);
}

/// The generic host reports calibration and readiness without changing either operation.
pub fn startup_phase(ptr: *anyopaque, phase: cuda.startup_watch.Phase) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.progress.enter(phase);
    if (phase == .ready or phase == .following or phase == .failed) own.progress.end();
}

/// What a rank owns, freed by rank 0's close and by a follower before it leaves.
fn release(own: *Owned) void {
    own.progress.end();
    own.link.deinit();
    if (own.e.images) |v| v.deinit();
    own.e.deinit();
    own.group.close();
    if (own.benchmark_group) |b| own.gpa.free(b);
    own.gpa.destroy(own);
}

/// The server's words for this family's refusals.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.BadRoceCap => "TF_ROCE_MAX_KB: give an integer from 1 through 4194303 KiB, or unset it for 4096 KiB",
        error.NoRank => "GLM-5.3-Flash runs at TP over hosts: launch every host with --tp and a --rank below it (--tp 1: one GPU, with TF_GLM_LAYERS for a thin model)",
        error.NoCommId => "GLM-5.3-Flash's ranks meet over NCCL: above one rank, give --master (rank 0's address) or set NCCL_COMM_ID to rank 0's address:port on every host",
        error.RendezvousDisagree => "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values",
        error.MasterTooLong => "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address",
        error.RankMismatch => "the ranks' settings differ (each rank's log names the one): start them alike",
        error.UnsupportedDsaColumns => "TF_GLM_DSA_COLUMNS=1 needs GLM-5.3-Flash on exactly two tiled ranks or full GLM on exactly three; unset it for replicated weights, other models or rank counts, TFQ3 or TF_GLM_MM=0",
        error.Fp8OnPages => "--kv-cache fp8 keeps a window per stream: unset TF_KV_PAGES, or set it to auto or off",
        error.BadKvPages => "TF_KV_PAGES: give auto, on (or 1, all) or off (or 0)",
        error.PoolTooSmall => "this request's prompt needs more KV pages than the whole pool holds, even with every other stream done: shorten the prompt or lower --context to give the pool more room",
        error.BadKvShare => "TF_KV_SHARE: give how many states the prompt store over the KV pages keeps, or 0 or unset for off",
        error.GlmKvShareMoved => "TF_GLM_KV_SHARE is now TF_KV_SHARE, the prompt store every family on the KV pool shares: set that instead",
        error.GlmRequestStartsWithPageDisk => "TF_GLM_REQUEST_STARTS=1 with --learn-conversations needs the whole-state disk tier: the paged tier (TF_KV_SHARE) does not keep the cuts digest yet; unset TF_KV_SHARE or request starts",
        error.GlmShareNeedsPages => "TF_KV_SHARE keeps prompts as KV pool pages: set TF_KV_PAGES=on as well",
        error.GlmShareTooMany => std.fmt.comptimePrint("TF_KV_SHARE keeps at most {d} states: set {d} or fewer", .{ kv.most_snaps, kv.most_snaps }),
        error.BadCopyPolicy => "TF_GLM_COPIES: expected 0 or 1 for verified root/context copies",
        error.InvalidEnvironment => "a TF_GLM_* setting is malformed: the error line before this one names it, its value and the accepted form",
        error.GlmKvHostNeedsPages => "TF_GLM_KV_HOST keeps the KV pool's pages in host memory: set TF_KV_PAGES=on (and --kv-cache bf16) as well",
        error.TooManyRanks => std.fmt.comptimePrint("GLM-5.3-Flash on CUDA runs on at most {d} ranks: launch with --tp {d} or fewer", .{ ranks.max_world, ranks.max_world }),
        error.NotModelOpt, error.UnsupportedQuant => "GLM-5.3-Flash on CUDA reads ModelOpt NVFP4, MIXED_PRECISION and EXL3 mcg checkpoints (the log names what config.json has)",
        error.UnreadableExl3 => "an EXL3 routed expert is not an mcg trellis of 1 to 8 bits with its marker and fp16 scales (the log names the tensor)",
        error.UnreadableFormat => "a projection is stored in a format GLM-5.3-Flash on CUDA does not read (the log names its module, recipe and tensors)",
        error.SharesNotOnRanks => "full GLM-5.3 sums in three shares: serve it at TF_GLM_WORLD 1 (all three on one GPU) or 3",
        error.SharesOneRankEach => "full GLM-5.3 at TF_GLM_WORLD 1 runs its three shares in one process: serve without --drafter, --vision, --mtp-confidence, KV pages, packed linears, prompt logprobs or structured output",
        error.SharesKeepNoStates => "full GLM-5.3 at TF_GLM_WORLD 1 keeps no prompt states yet: serve with --prompt-cache-gib 0",
        else => @import("cuda_copy_policy.zig").explain(err) orelse startup.explain(err), // copy-share and KV-split refusals
    };
}

test {
    _ = place_mod;
    _ = @import("cuda_native_limits.zig");
}
test "a checkpoint refused for its format, at the entry or by the loader, is explained" {
    for ([_]anyerror{ error.NotModelOpt, error.UnsupportedQuant, error.UnreadableFormat, error.UnreadableExl3 }) |e| try std.testing.expect(explain(null, e) != null);
    try std.testing.expect(share_mod.tooMany(kv.most_snaps + 1) and explain(null, error.GlmShareTooMany) != null);
}
test "TF_KV_PAGES: auto pages from two ranks, off and 0 give windows, all and 1 page like on, others are refused" {
    try std.testing.expect(!try paging(null, 1, false) and !try paging("auto", 1, false));
    for ([_]usize{ 2, 3, 16 }) |w| try std.testing.expect(try paging(null, w, false) and try paging("auto", w, false));
    for ([_]usize{ 1, 2, 3 }) |w| {
        try std.testing.expect(try paging("on", w, false) and try paging("1", w, false) and try paging("all", w, false));
        try std.testing.expect(!try paging("off", w, false) and !try paging("0", w, false));
        try std.testing.expectError(error.BadKvPages, paging("yes", w, false));
    }
    try std.testing.expect(explain(null, error.BadKvPages) != null);
}
test "TF_KV_PAGES with --kv-cache fp8: auto and off keep windows at every rank count, on and all page" {
    for ([_]usize{ 1, 2, 3, 16 }) |w| {
        try std.testing.expect(!try paging(null, w, true) and !try paging("auto", w, true) and !try paging("off", w, true) and !try paging("0", w, true));
        for ([_][]const u8{ "on", "1", "all" }) |v| try std.testing.expect(try paging(v, w, true));
    }
    for ([_]anyerror{ error.Fp8OnPages, error.PoolTooSmall, error.GlmKvHostNeedsPages, error.KvSplitShare }) |e| try std.testing.expect(explain(null, e) != null);
}

test "the plan's window, the context and a verify window, takes the pages of a stream's table at that capacity" {
    const l: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = @import("cuda_state.zig").page_rows, .snap_bytes = 0 };
    for ([_]usize{ 8192, 8191, 245_760, 524_288 - 33, 524_288 - 32, 524_288 - 31, 1_048_576, 2_097_152, 2_097_152 + 1 }) |context| {
        try std.testing.expectEqual(pages_mod.tableLen(capacity(context)), l.pages(context + window_rows));
    }
}
pub const linkCapacity = @import("cuda_link.zig").linkCapacity;
