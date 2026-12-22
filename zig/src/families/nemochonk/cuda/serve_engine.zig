// Native exact-precision CUDA SM12.1 server engine host for Mistral 5 Nano (NemoChonk-95B-A7B-Preview).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const api = @import("engine_api");
const lanes = @import("lanes");
const env = @import("sys").environment;
const family = @import("root.zig");

const A = std.mem.Allocator;
const GiB: f64 = 1024.0 * 1024.0 * 1024.0;

pub const backends: []const []const u8 = &.{"cuda"};
pub const families: []const api.Family = &.{
    .{ .model_type = "mistral_large5", .formats = &.{ "mxfp4", "mxfp8", "bf16", "exl3" } },
    .{ .model_type = "nemochonk", .formats = &.{ "mxfp4", "mxfp8", "bf16", "exl3" } },
};
pub const serves: []const []const u8 = &.{ "--context", "--parallel", "--prompt-cache-gib", "--checkpoint-slots", "--no-drafts", "--drafter", "--tp", "--rank", "--master", "--master-port", "--vision", "--vision-urls", "--vision-image-tokens", "--vision-max-images" };

pub fn chip(_: A) ?[]const u8 {
    return null;
}

pub const RuntimeEnv = struct {
    use_mtp: bool,
    use_shortlist: bool,
    use_graphs: bool,
    use_tp_graphs: bool,
    roce_kb: usize,
    adaptive_topk: bool,

    pub fn read(default_mtp: bool) env.Error!RuntimeEnv {
        return .{
            .use_mtp = try env.read(bool, "TF_NEMOCHONK_MTP", default_mtp),
            .use_shortlist = try env.read(bool, "TF_NEMOCHONK_SHORTLIST", true),
            .use_graphs = try env.read(bool, "TF_NEMOCHONK_GRAPHS", true),
            .use_tp_graphs = try env.read(bool, "TF_NEMOCHONK_TP_GRAPHS", true),
            .roce_kb = try env.read(usize, "TF_ROCE_MAX_KB", 4096),
            .adaptive_topk = try env.read(bool, "TF_NEMOCHONK_ADAPTIVE_TOPK", false),
        };
    }

    pub fn readFrom(getter: anytype, default_mtp: bool) env.Error!RuntimeEnv {
        return .{
            .use_mtp = try env.value(bool, "TF_NEMOCHONK_MTP", getter.get("TF_NEMOCHONK_MTP"), default_mtp),
            .use_shortlist = try env.value(bool, "TF_NEMOCHONK_SHORTLIST", getter.get("TF_NEMOCHONK_SHORTLIST"), true),
            .use_graphs = try env.value(bool, "TF_NEMOCHONK_GRAPHS", getter.get("TF_NEMOCHONK_GRAPHS"), true),
            .use_tp_graphs = try env.value(bool, "TF_NEMOCHONK_TP_GRAPHS", getter.get("TF_NEMOCHONK_TP_GRAPHS"), true),
            .roce_kb = try env.value(usize, "TF_ROCE_MAX_KB", getter.get("TF_ROCE_MAX_KB"), 4096),
            .adaptive_topk = try env.value(bool, "TF_NEMOCHONK_ADAPTIVE_TOPK", getter.get("TF_NEMOCHONK_ADAPTIVE_TOPK"), false),
        };
    }
};

pub fn saveSnapWithRelay(comptime SnapT: type, a: A, ops: anytype) !*SnapT {
    const saved: *SnapT = try ops.saveBase();
    errdefer saved.deinit(a);
    try ops.attachExtra(saved);
    try ops.relay(saved);
    return saved;
}

const NcclOps = struct {
    gpa: A,
    io: std.Io,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    roce_bytes: usize,

    pub fn emptyId(_: NcclOps) cuda.nccl.UniqueId {
        return undefined;
    }

    pub fn openLib(_: NcclOps) !cuda.nccl.Library {
        return cuda.nccl.Library.open();
    }

    pub fn closeLib(_: NcclOps, lib: *cuda.nccl.Library) void {
        lib.close();
    }

    pub fn getUniqueId(_: NcclOps, lib: *cuda.nccl.Library, id: *cuda.nccl.UniqueId) !void {
        try lib.check(lib.api.ncclGetUniqueId(id), "ncclGetUniqueId");
    }

    pub fn sendId(_: NcclOps, raw: *const [128]u8) void {
        cuda.tp_watch.sendId(raw);
    }

    pub fn takeId(_: NcclOps, io: std.Io) ![128]u8 {
        return cuda.tp_watch.takeId(io);
    }

    pub fn commInit(_: NcclOps, lib: *cuda.nccl.Library, world: u32, id: cuda.nccl.UniqueId, rank: u32) !cuda.nccl.Comm {
        var comm: cuda.nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(world), id, @intCast(rank)), "ncclCommInitRank");
        return comm;
    }

    pub fn makeGroup(_: NcclOps, lib: cuda.nccl.Library, comm: cuda.nccl.Comm, rank: u32, world: u32) cuda.tp_group.Group {
        return .{ .lib = lib, .comm = comm, .rank = rank, .world = world };
    }

    pub fn verifyFabric(o: NcclOps, g: *cuda.tp_group.Group) !void {
        _ = try cuda.peer_fabric_nccl.verify(o.d, &g.lib, g.comm, g.rank, g.world);
    }

    pub fn openRoce(o: NcclOps, g: *cuda.tp_group.Group) !void {
        try g.openRoce(o.gpa, o.io, o.d, o.stream, o.roce_bytes);
    }

    pub fn initLink(o: NcclOps, g: *cuda.tp_group.Group) !family.tp.Link {
        return family.tp.Link.init(o.gpa, o.d, g, o.stream, 4096);
    }
};

const Host = struct {
    a: A,
    io: std.Io,
    driver: ?cuda.Driver = null,
    ctx: ?cuda.Context = null,
    stream: ?cuda.Stream = null,
    group: ?cuda.tp_group.Group = null,
    link: ?family.tp.Link = null,
    k: ?family.kernels.Kernels = null,
    model: ?family.weights.Model = null,
    be_impl: ?*family.backend.CudaBackend = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core_eng: ?lanes.Engine = null,
    cache: ?api.prompt_cache.Store = null,
    host: ?api.LaneHost = null,
    started: bool = false,
    follower_done: bool = false,
    vis_markers: [3]u32 = .{ 10, 12, 13 },
    vis_max_size: u32 = 1540,
    vis_max_tokens: u32 = 4096,

    const vis_patch: u32 = 14;
    const vis_merge: u32 = 2;
    const vis_step: u32 = vis_patch * vis_merge;
    const vis_patch_width: usize = 3 * vis_patch * vis_patch;
    const clip_mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
    const clip_std = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

    fn roundUpStep(n: u32) u32 {
        return ((n + vis_step - 1) / vis_step) * vis_step;
    }

    fn pixtralTargetSize(height: u32, width: u32, longest_edge: u32) ![2]u32 {
        if (longest_edge < vis_step or height == 0 or width == 0) return error.ImageTooSmall;
        var h: u32 = height;
        var w: u32 = width;
        const long = @max(h, w);
        if (long > longest_edge) {
            const ratio = @as(f64, @floatFromInt(long)) / @as(f64, @floatFromInt(longest_edge));
            h = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / ratio))));
            w = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / ratio))));
        }
        return .{ roundUpStep(h), roundUpStep(w) };
    }

    fn prepareImage(ctx: *anyopaque, a: A, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const pic = core.picture;
        const cap = @min(max_tokens, h.vis_max_tokens);
        if (cap == 0) return error.ImageTokensExceeded;
        var rgb = try pic.decode(h.io, a, bytes);
        defer rgb.deinit(a);
        const limits = pic.effectiveLimits();
        try limits.fits(rgb.width, rgb.height);
        if (rgb.pixels.len != rgb.width * rgb.height * 3) return error.Invalid;

        var edge = (h.vis_max_size / vis_step) * vis_step;
        if (edge < vis_step) return error.ImageTooSmall;
        var size = try pixtralTargetSize(@intCast(rgb.height), @intCast(rgb.width), edge);
        var gh = size[0] / vis_patch;
        var gw = size[1] / vis_patch;
        var mh = gh / vis_merge;
        var mw = gw / vis_merge;
        if (mh * mw > cap) {
            while (mh * mw > cap and edge > vis_step) {
                edge -= vis_step;
                size = try pixtralTargetSize(@intCast(rgb.height), @intCast(rgb.width), edge);
                gh = size[0] / vis_patch;
                gw = size[1] / vis_patch;
                mh = gh / vis_merge;
                mw = gw / vis_merge;
            }
            if (mh * mw > cap) return error.ImageTokensExceeded;
        }
        const total_tok = mh * mw;
        const resized = try pic.resample.resize(a, .torch, .of(rgb.pixels, rgb.width, rgb.height), size[1], size[0]);
        defer a.free(resized);
        const lut = pic.normalize.table(.fused, 1.0 / 255.0, clip_mean, clip_std);
        const pixels = try a.alloc(f32, @as(usize, gh) * gw * vis_patch_width);
        for (0..gh) |py| for (0..gw) |px| for (0..3) |ch| for (0..vis_patch) |y| for (0..vis_patch) |x| {
            const v = resized[((py * vis_patch + y) * size[1] + px * vis_patch + x) * 3 + ch];
            pixels[(py * gw + px) * vis_patch_width + (ch * vis_patch + y) * vis_patch + x] = lut[ch][v];
        };
        const pieces = try a.alloc(api.Piece, mh);
        const brk = try a.dupe(u32, &.{h.vis_markers[1]});
        const end = try a.dupe(u32, &.{h.vis_markers[2]});
        for (0..mh) |r| {
            pieces[r] = .{
                .pixels = if (r == 0) pixels else &.{},
                .gh = if (r == 0) gh else 0,
                .gw = if (r == 0) gw else 0,
                .tokens = mw,
                .after = if (r + 1 < mh) brk else end,
            };
        }
        const bhash = pic.identity.ofBytes(0x4d355631, bytes);
        return .{
            .pixels = &.{},
            .gh = gh,
            .gw = gw,
            .tokens = total_tok,
            .hash = pic.identity.withGrid(bhash, .{ gh, gw }),
            .pieces = pieces,
        };
    }

    fn explainImage(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.ImageTooSmall => "NemoChonk CUDA vision needs each image side to be at least 1 pixel",
            error.ImageTokensExceeded => "NemoChonk CUDA vision: image exceeds the per-image token budget (--vision-image-tokens)",
            else => core.picture.decoderProblem(err),
        };
    }

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) {
            if (h.host) |*lh| lh.stop();
            if (h.be_impl) |m| if (m.model.rank == 0) {
                cuda.tp_watch.ended();
                m.sync.sendEnd(m.k, m.stream);
            };
        } else if (!h.follower_done) {
            if (h.group) |*g| g.abort();
        }
        if (h.cache) |*c| c.deinit();
        if (h.core_eng) |*c| c.deinit();
        if (h.config) |*cfg| cfg.deinit(h.a);
        if (h.drafted) |*dr| dr.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.be_impl) |m| m.deinit();
        if (h.link) |*l| l.deinit();
        if (h.group) |*g| g.close();
        if (h.model) |*m| m.deinit();
        if (h.k) |*k| k.deinit();
        if (h.stream) |*s| s.deinit();
        if (h.ctx) |*ctx| ctx.deinit();
        if (h.driver) |*d| d.close();
        h.a.destroy(h);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *const Host = @ptrCast(@alignCast(ptr));
        return if (h.be_impl) |m| m.healthy.load(.acquire) else false;
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *const Host = @ptrCast(@alignCast(ptr));
        const m = h.be_impl.?;
        const df2: u64 = if (h.dflash2) |d| d.snapBytes(at) else 0;
        return family.snapshot.boundLocal(&m.model.c, m.state.local_gdp_heads, at, m.state.mtp_dsa != null) + df2;
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const m = h.be_impl.?;
        try m.ensureCtx();
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.NemochonkSnapshotPosition;
        const SaveOps = struct {
            h: *Host,
            m: *family.backend.CudaBackend,
            stream: *lanes.Stream,
            slot: u32,
            at: u32,
            fn saveBase(o: @This()) !*family.snapshot.Snap {
                return family.snapshot.save(o.h.a, &o.m.state, o.slot, o.at, o.m.hLastBytes(o.slot), o.m.logits(o.slot), o.m.slots[o.slot].last_argmax);
            }
            fn attachExtra(o: @This(), saved: *family.snapshot.Snap) !void {
                if (o.h.dflash2) |d| saved.df2 = try d.snapSave(o.h.a, o.stream, o.at, if (o.m.taps) |*ts| ts else null, o.slot);
            }
            fn relay(o: @This(), saved: *family.snapshot.Snap) !void {
                try o.m.sync.notifySnapSave(o.h.a, o.m.k, o.slot, o.at, saved);
            }
        };
        const saved = try saveSnapWithRelay(family.snapshot.Snap, h.a, SaveOps{ .h = h, .m = m, .stream = stream, .slot = slot, .at = at });
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.be_impl.?;
        if (h.dflash2 != null and snap.at > 0 and snap.df2 == null and stream.drafts) return error.SnapshotIncompatible;
        try m.ensureCtx();
        const slot = m.find(stream) catch try m.acquire(stream);
        try m.sync.notifySnapRestore(m.k, slot, snap);
        family.snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot)) catch |err| {
            m.sync.sendStep(m.k, .{ .kind = @backingInt(family.tp.StepKind.reset), .slot = slot }, &.{}) catch {};
            m.state.reset(slot, m.stream.handle) catch {};
            m.stream.synchronize() catch {};
            return err;
        };
        if (h.dflash2) |d| {
            if (snap.at > 0) {
                if (snap.df2) |*df2| {
                    d.snapRestore(stream, df2) catch |err| {
                        m.state.reset(slot, m.stream.handle) catch {};
                        m.stream.synchronize() catch {};
                        return err;
                    };
                }
            }
        }
        m.slots[slot].last_argmax = snap.last_argmax;
        m.slots[slot].mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
        m.slots[slot].held_count = 0;
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        if (h.be_impl) |m| if (!m.sync.notifySnapDrop(h.a, snap)) m.healthy.store(false, .release);
        snap.deinit(h.a);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn requestedLanes(o: api.Open) u32 {
    if (!o.lanes_fixed and o.lanes <= 0) return 1;
    const n: i64 = if (o.lanes <= 0) 1 else o.lanes;
    return @intCast(@min(n, 8));
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 and o.tp != 2) return "NemoChonk CUDA: --tp must be 1 or 2";
    if (o.rank >= o.tp) return "NemoChonk CUDA: --rank must be less than --tp";
    if (o.tp > 1 and o.drafts and o.drafter != null) return "NemoChonk CUDA: --drafter is not supported with --tp 2";
    if (o.tp > 1 and o.vision != null) return "NemoChonk CUDA: --vision is not supported with --tp 2";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "NemoChonk CUDA: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "NemoChonk CUDA: --loops is for a looped model, not this fixed-layer graph";
    if (o.segments) |n| if (n != 1) return "NemoChonk CUDA: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "NemoChonk CUDA: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "NemoChonk CUDA: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024)
        return "NemoChonk CUDA: --prompt-cache-gib must be a finite budget from 0 through 1024";
    return null;
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "mistral_large5") and !std.mem.eql(u8, o.model_type, "nemochonk")) {
        problem.* = try std.fmt.allocPrint(a, "NemoChonk CUDA server only opens mistral_large5/nemochonk checkpoints, not {s}", .{o.model_type});
        return null;
    }
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "NemoChonk CUDA: cannot open checkpoint ({s})", .{@errorName(err)});
        return null;
    };
}

pub fn follow(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !bool {
    if (!std.mem.eql(u8, o.model_type, "mistral_large5") and !std.mem.eql(u8, o.model_type, "nemochonk")) {
        problem.* = try std.fmt.allocPrint(a, "NemoChonk CUDA follower only opens mistral_large5/nemochonk checkpoints, not {s}", .{o.model_type});
        return false;
    }
    if (refusal(o)) |why| {
        problem.* = why;
        return false;
    }
    _ = inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.FollowerDone) return true;
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "NemoChonk CUDA follower failed ({s})", .{@errorName(err)});
        return false;
    };
    return true;
}

fn inner(_: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const world: u32 = o.tp;
    const rank: u32 = o.rank;
    try family.tp.validateGeometry(c, rank, world);
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "NemoChonk CUDA: --context must be between 1 and max_position_embeddings";
        return error.NemochonkContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else GiB;
    const rt = try RuntimeEnv.read(c.mtp != null);
    const load_vis = try api.visionGate(o.vision != null, c.vision != null);
    if (load_vis) try family.vision.validateGeometry(&c, &c.vision.?);
    const vis_tokens: u32 = if (load_vis) o.vision.?.image_tokens else 0;

    if (world > 1) {
        const master_opt: ?[]const u8 = if (o.master.len > 0) o.master else null;
        try cuda.rendezvous.fromMaster(.{ .tp = world, .master = master_opt, .master_port = o.master_port }, cuda.rendezvous.Process{}, cuda.rendezvous.Process{});
        if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
        try cuda.tp_watch.start(io, rank, world);
        std.log.info("[tensorfold] nemochonk_cuda: rank {d} of {d} ({s})", .{ rank, world, o.launch_from });
        return innerWatched(gpa, io, o, c, capacity, streams, cache, world, rank, rt, load_vis, vis_tokens) catch |err| {
            if (err != error.FollowerDone) cuda.tp_watch.fail(@errorName(err));
            return err;
        };
    }
    return innerWatched(gpa, io, o, c, capacity, streams, cache, world, rank, rt, load_vis, vis_tokens);
}

fn innerWatched(gpa: A, io: std.Io, o: api.Open, c: family.config.Config, capacity: i64, streams: u32, cache: u64, world: u32, rank: u32, rt: RuntimeEnv, load_vis: bool, vis_tokens: u32) !api.Opened {
    const drafter_dir = if (o.drafts and world == 1) o.drafter else null;
    const use_dflash2 = (drafter_dir != null);
    const use_mtp = o.drafts and !use_dflash2 and rt.use_mtp;
    const dev_ord: c_int = @intCast(o.device orelse 0);

    // Exchange checkpoint, build, precision, and execution-setting identity before any paired collectives run.
    if (world > 1) {
        const identity = try family.tp_identity.compute(gpa, io, o.dir, .{
            .release = o.release,
            .kernel_digest = family.kernels.Kernels.embeddedDigest(),
            .world = world,
            .capacity = @intCast(capacity),
            .streams = streams,
            .use_mtp = use_mtp,
            .use_shortlist = rt.use_shortlist,
            .use_graphs = rt.use_graphs,
            .use_tp_graphs = rt.use_tp_graphs,
            .adaptive_topk = rt.adaptive_topk,
            .use_dflash2 = use_dflash2,
            .roce_wanted = cuda.roce.wanted(world),
            .roce_kb = rt.roce_kb,
        });
        try cuda.tp_watch.ready(io, identity);
    }

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    h.driver = try cuda.Driver.open();
    const d = &h.driver.?;
    h.ctx = try cuda.Context.init(d, dev_ord);
    h.stream = try cuda.Stream.init(d, true);
    h.k = try family.kernels.Kernels.load(gpa, d);

    if (world > 1) {
        const roce_bytes = try std.math.mul(usize, rt.roce_kb, 1024);
        const ops = NcclOps{ .gpa = gpa, .io = io, .d = d, .stream = h.stream.?, .roce_bytes = roce_bytes };
        try family.tp_startup.openTransport(h, ops, io, rank, world);
    }

    var sh = try family.shards.Shards.openWith(gpa, io, o.dir, load_vis);
    defer sh.deinit();

    h.model = try family.weights.Model.load(gpa, io, d, h.stream.?, &h.k.?, c, &sh, .{
        .load_mtp = use_mtp,
        .build_shortlist = rt.use_shortlist and (use_mtp or use_dflash2),
        .rank = rank,
        .world = world,
        .load_vision = load_vis,
    });
    if (h.model.?.has_exl3) try h.k.?.loadExl3(d);

    const tp_grp = family.tp.TpGroup{
        .rank = rank,
        .world = world,
        .group = if (h.group) |*g| g else null,
    };

    h.be_impl = try family.backend.CudaBackend.initFull(
        gpa,
        d,
        h.ctx.?,
        h.stream.?,
        &h.model.?,
        &h.k.?,
        streams,
        @intCast(capacity),
        use_mtp,
        rt.use_graphs,
        rt.adaptive_topk,
        tp_grp,
        if (h.link) |*l| l else null,
        vis_tokens,
    );
    const m = h.be_impl.?;
    m.graphs.allow_tp_graphs = rt.use_tp_graphs;
    if (drafter_dir) |ddir| {
        h.dflash2 = try family.dflash2.Drafter.init(gpa, io, d, h.ctx.?, h.stream.?, &h.k.?, &h.model.?, ddir, .{
            .use_shortlist = rt.use_shortlist,
            .shortlist_vocab = 65536,
            .tree_mode = true,
        });
        m.on_release = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.releaseStream };
        m.on_restore = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.restoreFromSnap };
        h.drafted = try lanes.drafted.Drafted.init(gpa, m.backend(), h.dflash2.?.drafter());
    }
    const boot_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e6;
    const df_vram: u64 = if (h.dflash2) |df| df.fixedBytes() else 0;
    const total_vram = h.model.?.total_vram_bytes + m.state.total_bytes + m.scratch.total_bytes + df_vram;
    const has_exl3 = h.model.?.has_exl3;
    const has_roce = if (h.group) |g| (g.fast != null) else false;
    std.log.info("nemochonk_cuda: rank {d}/{d} ready in {d:.0} ms ({d:.2} GiB VRAM, {s}, roce={}, ctx={d}, mtp={}, dflash2={}, graphs={}, tp_graphs={})", .{
        rank,
        world,
        boot_ms,
        @as(f64, @floatFromInt(total_vram)) / GiB,
        if (has_exl3) "EXL3+LBF11" else "exact bf16+mxfp4",
        has_roce,
        capacity,
        use_mtp,
        use_dflash2,
        rt.use_graphs,
        rt.use_tp_graphs,
    });

    if (rank != 0) {
        m.follow(io, &h.link.?) catch |err| {
            std.log.err("nemochonk_cuda: rank {d} follower stopped ({s})", .{ rank, @errorName(err) });
            return err;
        };
        cuda.tp_watch.ended();
        h.follower_done = true;
        return error.FollowerDone;
    }
    if (h.link) |*l| l.asleep = cuda.tp_watch.open();

    const active_backend = if (h.drafted) |*dr| dr.backend() else m.backend();
    const model_facts = if (h.drafted) |*dr| dr.facts(m.facts()) else m.facts();
    const max_drafts: u32 = if (use_dflash2) family.backend.window - 1 else if (use_mtp) 3 else 0;
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    h.clock = .{ .io = io };
    h.core_eng = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    const policy = if (has_exl3)
        "Mistral 5 native CUDA SM12.1 (EXL3 4.0/3.0 bpw dense + pruned MoE + bit-exact LBF11 head + CUDA Graphs)"
    else if (use_dflash2)
        "Mistral 5 Nano native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + DFlash2 + CUDA Graphs)"
    else if (use_mtp)
        "Mistral 5 Nano native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + 32K UTF-8 MTP + CUDA Graphs)"
    else
        "Mistral 5 Nano native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + CUDA Graphs)";

    h.host = api.LaneHost.init(gpa, io, &h.core_eng.?, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = 2048,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !o.drafts,
        .policy = policy,
        .benchmark_ranks = world,
        .draft_sources = .{ .drafter = if (use_dflash2) .{ .kind = "DFlash2", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };

    if (load_vis) {
        const vc = c.vision.?;
        const vo = o.vision.?;
        h.vis_markers = .{ vc.img_token, vc.img_break_token, vc.img_end_token };
        h.vis_max_size = vc.max_size;
        h.vis_max_tokens = vis_tokens;
        h.host.?.info_.vision = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = vc.img_token,
            .markers = &h.vis_markers,
            .part_type = "image_url",
            .image_tokens = vis_tokens,
            .max_images = vo.max_images,
            .image_share = vo.image_share,
            .explain = Host.explainImage,
        };
    }

    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(
            gpa,
            .{ .ptr = h, .vtable = &.{
                .bytes = Host.snapBytes,
                .save = Host.snapSave,
                .restore = Host.snapRestore,
                .drop = Host.snapDrop,
                .charged = Host.snapCharge,
            } },
            .{ .chunk = 512, .min_prompt = 0, .warm = .on, .repeat_min = 1 },
            cache,
        );
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.info_.prompt_cache_capacity = .{
            .budget_bytes = cache,
            .minimum_state_bytes = Host.snapBytes(h, 1),
        };
    }

    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

pub fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    if (cuda.tp_watch.explain(err)) |why| return why;
    return switch (err) {
        error.NemochonkContextLimit => "NemoChonk CUDA: prompt plus reply exceeds configured --context",
        error.ContextFull => "NemoChonk CUDA: sequence length exceeds configured --context",
        error.SnapshotIncompatible => "NemoChonk CUDA: cached prompt state is incompatible with current engine settings",
        error.NotNemochonkDFlash2 => "NemoChonk CUDA: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.NemochonkTextOnly => "NemoChonk CUDA: checkpoint has no vision encoder or --vision was not enabled",
        error.BadImageSpan => "NemoChonk CUDA: malformed image placeholder span in prompt",
        error.BadImagePatches => "NemoChonk CUDA: image patch dimensions exceed Pixtral limits",
        error.ImageTokensExceeded => "NemoChonk CUDA: image exceeds the per-image token budget (--vision-image-tokens)",
        error.UnsupportedNemochonkVisionGeometry => "NemoChonk CUDA: vision encoder geometry does not match the fixed Pixtral CUDA tower (head_dim=128, patch=14, merge=2, hidden<=8192)",
        error.UnsupportedNemochonkDFlash2 => "NemoChonk CUDA: --drafter geometry does not match NemoChonk-Nano-95B",
        error.MixedExl3FfnPair => "NemoChonk CUDA: mixed EXL3 and non-EXL3 W1/W2 FFN pairs are not supported",
        error.MixedExl3FusedGroup => "NemoChonk CUDA: fused projection group mixes EXL3 and non-EXL3 tensors",
        error.Exl3TransformMismatch => "NemoChonk CUDA: shared EXL3 .suh input transforms do not match across fused tensors or experts",
        error.InvalidExl3ActiveInter => "NemoChonk CUDA: invalid EXL3 active_i width or expert intermediate padding",
        error.Exl3KernelsNotLoaded => "NemoChonk CUDA: EXL3 CUDA modules were not initialized for this checkpoint",
        error.UnsupportedExl3DenseDispatch => "NemoChonk CUDA: unsupported EXL3 weight routed to non-EXL3 dense dispatch",
        error.UnsupportedTpExl3 => "NemoChonk CUDA: --tp 2 is not supported for EXL3 checkpoints (use --tp 1)",
        error.CheckpointBytesDiffer => "NemoChonk CUDA: ranks disagree on checkpoint bytes, build, precision, or execution settings",
        error.RankNeverReady => "NemoChonk CUDA: not every TP rank reported ready before timeout",
        error.RankNeverSentId => "NemoChonk CUDA: rank 0 did not send its NCCL communicator id before timeout",
        error.NoCommId => "NemoChonk CUDA: --tp 2 requires --master (or NCCL_COMM_ID) on every rank",
        error.UnsupportedTpGeometry => "NemoChonk CUDA: --tp 2 requires even vocab_size and divisible sharded dimensions",
        error.SnapshotDropQueueOom => "NemoChonk CUDA: failed to queue TP snapshot drop; peer cache state is unhealthy",
        error.InvalidEnvironment => "NemoChonk CUDA: invalid environment variable value (check stderr for accepted forms)",
        else => null,
    };
}

test {
    _ = @import("serve_engine_test.zig");
}
