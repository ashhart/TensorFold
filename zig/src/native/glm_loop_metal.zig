//! Native Metal adapter for GLM-5.4 (glm_loop / glm_loop_text) through TensorFold's lane host.
const std = @import("std");
const mtl = @import("metal");
const family = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;

const M = family.backend.Metal;
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;

const Gpu = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    k: family.kernels.Kernels,

    fn init() !Gpu {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        const os = mtl.objc.osVersion();
        const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
        errdefer lib.deinit();
        const k = try family.kernels.Kernels.init(device, lib);
        return .{ .device = device, .queue = queue, .lib = lib, .k = k };
    }

    fn deinit(g: *Gpu) void {
        g.k.deinit();
        g.lib.deinit();
        g.queue.deinit();
        g.device.deinit();
    }
};

const Host = struct {
    a: A,
    io: std.Io,
    gpu: ?Gpu = null,
    shards: ?family.shards.Shards = null,
    model: ?family.weights.Model = null,
    metal: ?*M = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    resident: ?mtl.resident.Resident = null,
    warm: mtl.keepalive.Target = undefined,
    started: bool = false,
    vis_markers: [3]u32 = .{ 154830, 154854, 154831 },

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.resident) |*r| r.deinit();
        if (h.core) |*core| core.deinit();
        if (h.config) |*config| config.deinit(h.a);
        if (h.drafted) |*d| d.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.metal) |m| m.deinit();
        if (h.model) |*model| model.deinit();
        if (h.shards) |*shards| shards.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }

    fn prepareImage(ctx: *anyopaque, a: A, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const vw = if (h.model.?.vision) |*v| v else return error.VisionNotLoaded;
        const vc = vw.vc;
        const pic = tf.picture;
        var rgb = try pic.decode(h.io, a, bytes);
        defer rgb.deinit(a);
        const limits = pic.effectiveLimits();
        try limits.fits(rgb.width, rgb.height);

        const p = try pic.glm5_next.prepare(a, rgb, pic.identity.ofBytes(0x474C3534, bytes), .{ .resize = .torch, .values = .fused, .mean = vc.mean, .std = vc.std_dev, .min_tokens = vc.min_image_tokens, .max_tokens = @min(max_tokens, vc.max_image_tokens) });
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.?.healthy.load(.acquire);
    }
};

fn defaultContext(max_pos: u32) u32 {
    return @min(max_pos, @as(u32, 65536));
}

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 4);
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "GLM-5.4: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "GLM-5.4: this native adapter serves the default Metal device only";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "GLM-5.4: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "GLM-5.4: --loops override is unsupported; uses checkpoint loop_cycles";
    if (o.segments) |n| if (n != 1) return "GLM-5.4: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 4) return "GLM-5.4: --parallel must be 1 through 4";
    if (o.keep) |n| if (n < 0) return "GLM-5.4: --checkpoint-slots must be nonnegative";
    if (o.kv8) return "GLM-5.4: --kv8 is unsupported; Metal serving uses exact BF16 KV only";
    if (o.precision != null) return "GLM-5.4: --precision is unsupported; Metal serving uses checkpoint precision";
    // Supports --speed-up (2-Mac TB5 RDMA MoE) and --drafter (native Metal DFlash2, disables built-in MTP).
    return null;
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "GLM-5.4: cannot open checkpoint on Metal ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const cfg_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(16 << 20));
    const proc_path = try std.fs.path.join(a, &.{ o.dir, "processor_config.json" });
    const proc_bytes: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, proc_path, a, .limited(4 << 20)) catch null;

    const c = try family.config.parse(gpa, cfg_bytes, proc_bytes);
    const capacity: i64 = o.context orelse @as(i64, @intCast(defaultContext(c.max_position_embeddings)));
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_position_embeddings))) {
        problem.* = "GLM-5.4: --context must be between 1 and max_position_embeddings";
        return error.GlmLoopContextLimit;
    }
    const streams = requestedLanes(o);
    const load_vision = try api.visionGate(o.vision != null, c.vision != null);
    if (load_vision) {
        const vc = c.vision.?;
        const next = tf.picture.glm5_next; // the one patch layout prepareImage cuts
        if (vc.patch_size != next.patch or vc.spatial_merge_size != next.merge or vc.temporal_patch_size != next.temporal or vc.in_channels != 3) return error.UnsupportedGlmLoopShape;
    }

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    h.gpu = try Gpu.init();
    const gpu = &h.gpu.?;
    h.shards = try family.shards.Shards.open(gpa, io, o.dir);

    // Cap anonymous LRU slabs safely below macOS per-process anonymous/wired ceiling (~20% of RAM).
    var host_ram: u64 = 0;
    var rlen: usize = @sizeOf(u64);
    const ram = if (std.c.sysctlbyname("hw.memsize", &host_ram, &rlen, null, 0) == 0 and host_ram > 0) host_ram else gpu.device.maxWorkingSet();
    const kv_bytes = family.state.State.estimateBytes(c, .{ .slots = streams, .max_ctx = @intCast(capacity), .max_rows = family.backend.gpu_rows });
    const anon_cap: u64 = @min(ram / 5, @as(u64, 88) * GiB);
    const overhead: u64 = kv_bytes + (26 * GiB);
    const expert_budget: u64 = if (anon_cap > overhead) anon_cap - overhead else @min(ram / 8, 32 * GiB);

    var rdma_client: ?*family.rdma_moe.Client = null;
    errdefer if (rdma_client) |rc| rc.deinit();
    var range: family.expert_cache.ExpertCache.LayerRange = .{};
    var ep_rank0 = false;
    if (o.speed_up) |su_path| {
        const su_bytes = try std.Io.Dir.cwd().readFileAlloc(io, su_path, a, .limited(64 << 10));
        const rcfg = try family.rdma_moe.parseSpeedUpJson(a, su_bytes);
        rdma_client = try family.rdma_moe.Client.connect(gpa, rcfg, c.hidden, c.topk);
        ep_rank0 = rcfg.ep_mode;
        if (!ep_rank0) range = .{ .lo = 0, .hi = rcfg.split_layer };
    }
    h.model = if (ep_rank0)
        try family.weights.Model.loadEpRank0(gpa, gpu.device, &h.shards.?, c, load_vision)
    else
        try family.weights.Model.loadWithRange(gpa, gpu.device, &h.shards.?, c, if (rdma_client != null) 0 else expert_budget, load_vision, range);
    h.model.?.remote_moe = rdma_client;
    rdma_client = null;
    h.metal = try M.init(gpa, &h.model.?, gpu.device, gpu.queue, &gpu.k, streams, @intCast(capacity));

    const drafter_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const use_dflash2 = drafter_dir != null;
    if (drafter_dir) |ddir| {
        h.metal.?.external_drafter = true;
        h.dflash2 = try family.dflash2.Drafter.init(
            gpa,
            io,
            gpu.device,
            gpu.queue,
            gpu.lib,
            &gpu.k,
            &h.model.?,
            ddir,
            @intCast(capacity),
        );
        h.drafted = try lanes.drafted.Drafted.init(gpa, h.metal.?.backend(), h.dflash2.?.drafter());
    }

    const active_backend = if (h.drafted) |*d| d.backend() else h.metal.?.backend();
    const model_facts = if (h.drafted) |*d| d.facts(h.metal.?.facts()) else h.metal.?.facts();
    const has_mtp = !use_dflash2 and o.drafts and h.model.?.mtp != null;
    const max_drafts: u32 = if (use_dflash2) h.dflash2.?.loaded.config.depth() else if (has_mtp) family.backend.max_mtp_drafts else 0;
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    var vision_offer: ?api.Vision = null;
    if (load_vision) if (c.vision) |vc| {
        const vo = o.vision.?;
        h.vis_markers = .{ vc.image_start_token_id, vc.image_token_id, vc.image_end_token_id };
        vision_offer = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = vc.image_token_id,
            .markers = &h.vis_markers,
            .part_type = "image_url",
            .wrap = .{ vc.image_start_token_id, vc.image_end_token_id },
            .image_tokens = @min(vo.image_tokens, vc.max_image_tokens),
            .max_images = vo.max_images,
            .image_share = vo.image_share,
        };
    };

    const policy = if (h.model.?.remote_moe != null and use_dflash2)
        "GLM-5.4 native Metal 2x M5 Ultra TB5 RDMA (official MXFP8 1x32 UE8M0, LoopLM 106-slot, DFlash2)"
    else if (h.model.?.remote_moe != null)
        "GLM-5.4 native Metal 2x M5 Ultra TB5 RDMA (official MXFP8 1x32 UE8M0, LoopLM 106-slot, 100% RAM-resident)"
    else if (use_dflash2)
        "GLM-5.4 native Metal (official MXFP8/BF16, LoopLM 106-slot dual-bank SWA MLA, DFlash2)"
    else if (h.model.?.experts.lru != null)
        "GLM-5.4 native Metal (official MXFP8 1x32 UE8M0, LoopLM 106-slot dual-bank SWA MLA, pinned loop + LRU SSD expert cache)"
    else
        "GLM-5.4 native Metal (official MXFP8/BF16, LoopLM 106-slot dual-bank SWA MLA, 100% resident)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "glm_loop",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.gpu_rows,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = false,
        .warm_turns = false,
        .plain_only = !(has_mtp or use_dflash2),
        .vision = vision_offer,
        .policy = policy,
        .draft_sources = .{ .drafter = if (use_dflash2) .{ .kind = "DFlash2", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };

    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(gpa);
    try h.model.?.collectResidentBuffers(gpa, &res_list);
    if (h.dflash2) |df| try df.collectBuffers(gpa, &res_list);
    const res_cap: ?u64 = if (h.model.?.remote_moe != null) 420 * GiB else null;
    h.resident = try mtl.resident.Resident.holdUnder(gpa, io, gpu.device, gpu.queue, res_list.items, "glm_loop", res_cap);
    if (h.resident) |*r| {
        h.warm = r.target();
        try h.warm.drain();
    } else h.warm = .{ .queue = gpu.queue };
    h.host.?.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    if (api.visionWords("this GLM-5.4 checkpoint", err)) |w| return w;
    return switch (err) {
        error.GlmLoopContextLimit => "GLM-5.4: prompt plus reply exceeds configured --context",
        error.ContextFull => "GLM-5.4: sequence length exceeds configured --context",
        error.UnsupportedGlmLoopQuantization => "GLM-5.4: Metal supports official MXFP8 (1x32 UE8M0) and BF16 checkpoints only",
        error.InsufficientExpertCacheBudget => "GLM-5.4: insufficient Metal memory headroom for the minimum 1-layer expert cache",
        error.NotGlmLoopDFlash2 => "GLM-5.4: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.UnsupportedGlmLoopDFlash2 => "GLM-5.4: --drafter geometry or tap boundaries do not match this GLM-5.4 target",
        else => null,
    };
}

test "glm_loop_metal refusal accepts --drafter while rejecting slide, learn, kv8, and tp>1" {
    const t = std.testing;
    const base = api.Open{ .dir = "d", .model_type = "glm_loop" };
    try t.expect(refusal(base) == null);
    var bad = base;
    bad.kv8 = true;
    try t.expect(refusal(bad) != null);
    bad = base;
    bad.slide = true;
    try t.expectEqualStrings("GLM-5.4: learned states and on-disk prompt states are not implemented", refusal(bad).?);
    bad = base;
    bad.tp = 2;
    try t.expect(refusal(bad) != null);
    var good = base;
    good.drafter = "draft";
    try t.expect(refusal(good) == null);
}
