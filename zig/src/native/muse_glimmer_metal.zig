//! Native Metal adapter for Muse Glimmer 1.5 (BF16/EXL3 + optional DFlash-2) through TensorFold's lane host.
const std = @import("std");
const mtl = @import("metal");
const family = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");
const api = @import("engine_api");
const lanes = @import("tensorfold").lanes;
const myelin = @import("muse_glimmer_myelin.zig");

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
    gguf: ?family.q4k_weights.Store = null,
    q4k: ?family.q4k_kernels.Kernels = null,
    model: ?family.weights.Model = null,
    drafter: ?*family.dflash2.Drafter = null,
    vision: ?*family.vision.VisionTower = null,
    metal: ?*M = null,
    cache: ?api.prompt_cache.Store = null,
    snap_pool: mtl.kv_copy.BufferPool = .{},
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    myelin: ?*myelin.BridgeFor(Host) = null, // --myelin: the tf-myelin bridge's LaneHost hook; null: off
    started: bool = false,
    image_markers: [3]u32 = .{ 200080, 200092, 200081 },
    video_markers: [4]u32 = .{ 200082, 200091, 200087, 200083 },

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.myelin) |bridge| bridge.deinit();
        if (h.cache) |*store| store.deinit();
        h.snap_pool.deinit(h.a);
        if (h.core) |*core| core.deinit();
        if (h.config) |*config| config.deinit(h.a);
        if (h.metal) |m| m.deinit();
        if (h.vision) |v| {
            v.deinit();
            h.a.destroy(v);
        }
        if (h.drafter) |dr| dr.deinit();
        if (h.model) |*model| model.deinit();
        if (h.shards) |*shards| shards.deinit();
        if (h.gguf) |*g| g.deinit();
        if (h.q4k) |*k| k.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }

    fn prepareImage(ctx: *anyopaque, a: A, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const vt = h.vision orelse return error.VisionNotLoaded;
        const p = try family.media.prepareImage(h.io, a, &vt.cfg, bytes, max_tokens);
        return .{
            .pixels = p.pixels,
            .gh = p.gh,
            .gw = p.gw,
            .tokens = p.tokens,
            .hash = p.hash,
        };
    }

    const VideoBridge = struct {
        src: api.VideoSource,

        const SinkBridge = struct {
            sink: family.media.FrameSink,
            fn take(ctx: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                const sb: *SinkBridge = @ptrCast(@alignCast(ctx));
                try sb.sink.take(sb.sink.ctx, k, rgb, w, h, stride);
            }
        };

        fn decode(ctx: *anyopaque, indices: []const u32, sink: family.media.FrameSink) anyerror!void {
            const vb: *VideoBridge = @ptrCast(@alignCast(ctx));
            var sb = SinkBridge{ .sink = sink };
            try vb.src.decode(vb.src.ctx, indices, .{ .ctx = &sb, .take = SinkBridge.take });
        }
    };

    fn prepareVideo(ctx: *anyopaque, a: A, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const vt = h.vision orelse return error.VisionNotLoaded;
        var bridge = VideoBridge{ .src = src };
        const pv = try family.media.prepareVideo(a, &vt.cfg, .{
            .frames = src.frames,
            .rate_num = src.rate_num,
            .rate_den = src.rate_den,
            .width = src.width,
            .height = src.height,
            .ctx = &bridge,
            .decode = VideoBridge.decode,
        }, max_tokens, max_frames);
        defer a.free(pv.groups);

        const groups = try a.alloc(api.PreparedImage, pv.groups.len);
        for (pv.groups, groups) |g, *dst| {
            dst.* = .{
                .pixels = g.pixels,
                .gh = g.gh,
                .gw = g.gw,
                .tokens = g.tokens,
                .hash = g.hash,
            };
        }
        return .{ .groups = groups, .times = pv.times, .labels = pv.labels };
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.?.healthy.load(.acquire);
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return family.snapshot.bound(&h.model.?.c, h.drafter, at);
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.MuseGlimmerSnapshotOwner));
        const m = h.metal.?;
        const slot = try m.find(stream);
        try m.flushPendingCommit();
        if (!validSnapshotPosition(m.state.streams[slot].pos, at, stream.context.items.len)) return error.MuseGlimmerSnapshotPosition;
        if (!validSnapshotLogits(at, stream.prompt_len, m.slots[slot].logits_state.pos)) return error.MuseGlimmerSnapshotLogits;
        const saved = try family.snapshot.savePooled(h.a, &h.snap_pool, &m.state, h.drafter, slot, at, m.logits(slot), m.slots[slot].last_argmax);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.MuseGlimmerSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.metal.?;
        const slot = m.find(stream) catch try m.acquire(stream);
        if (m.pending_commit) |pc| if (pc.slot == slot) {
            m.pending_commit = null;
        };
        errdefer {
            m.state.reset(slot);
            m.slots[slot].last_argmax = 0;
            m.slots[slot].held_count = 0;
            m.slots[slot].verified = 0;
            m.slots[slot].tree_verified = false;
            m.slots[slot].has_tree_probs = false;
        }
        try family.snapshot.restore(&m.state, h.drafter, slot, snap, m.logits(slot));
        m.slots[slot].last_argmax = snap.last_argmax;
        m.slots[slot].logits_state = .{ .pos = snap.at };
        m.slots[slot].held_count = 0;
        m.slots[slot].verified = 0;
        m.slots[slot].tree_verified = false;
        m.slots[slot].has_tree_probs = false;
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        snap.deinitPooled(h.a, &h.snap_pool);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }

    fn snapSpare(ptr: *anyopaque) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.snap_pool.spare();
    }

    fn snapTrim(ptr: *anyopaque, room: u64) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        h.snap_pool.trim(h.a, @intCast(@min(room, std.math.maxInt(usize))));
    }
};

pub const cache_rules: api.prompt_cache.Rules = .{
    .chunk = 2048,
    .min_prompt = 0,
    .warm = .off,
    .repeat_min = 1,
    .fork = true,
    .message_starts = 4,
    .edit_cache = true,
};

pub const snapshots_vtable: api.prompt_cache.Snapshots.VTable = .{
    .bytes = Host.snapBytes,
    .save = Host.snapSave,
    .restore = Host.snapRestore,
    .drop = Host.snapDrop,
    .charged = Host.snapCharge,
    .spare = Host.snapSpare,
    .trim = Host.snapTrim,
    .compressed_ram = true,
};

pub fn cacheWarmTurns(cache_bytes: u64) bool {
    return cache_bytes > 0 and cache_rules.warm != .off;
}
pub fn keepsReply(cache_bytes: u64) bool {
    return cache_bytes > 0;
}
pub fn validSnapshotPosition(slot_pos: u32, at: u32, context_len: usize) bool {
    return slot_pos == at and at <= context_len;
}
pub fn validSnapshotLogits(at: u32, prompt_len: usize, logits_pos: ?u32) bool {
    return at < prompt_len or logits_pos == at;
}

fn defaultContext(max_pos: u32) u32 {
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    const have_big_ram = (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) == 0) and (ram >= 128 * GiB);
    return @min(max_pos, if (have_big_ram) @as(u32, 131072) else @as(u32, 32768));
}

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 8);
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (myelin.refusal(o)) |why| return why;
    if (o.tp != 1 or o.rank != 0) return "Muse Glimmer 1.5: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "Muse Glimmer 1.5: this native adapter serves the default Metal device only";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "Muse Glimmer 1.5: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "Muse Glimmer 1.5: --loops is for a looped model, not this fixed-layer graph";
    if (o.segments) |n| if (n != 1) return "Muse Glimmer 1.5: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "Muse Glimmer 1.5: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "Muse Glimmer 1.5: --checkpoint-slots must be nonnegative";
    if (o.kv8) return "Muse Glimmer 1.5: --kv8 is unsupported; Metal serving uses exact BF16 KV only";
    if (o.precision != null) return "Muse Glimmer 1.5: --precision is unsupported; Metal serving uses exact BF16 only";
    if (o.speed_up != null) return "Muse Glimmer 1.5: --speed-up is unsupported on this native Metal adapter";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024)
        return "Muse Glimmer 1.5: --prompt-cache-gib must be a finite budget from 0 through 1024";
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
            try std.fmt.allocPrint(a, "Muse Glimmer 1.5: cannot open checkpoint on Metal ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const want_nax_tree = try @import("sys").environment.read(bool, family.nax_attn.env_name, false);
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const capacity: i64 = o.context orelse @as(i64, @intCast(defaultContext(c.max_pos)));
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "Muse Glimmer 1.5: --context must be between 1 and max_position_embeddings";
        return error.MuseGlimmerContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else 2 * GiB;
    const use_drafter = o.drafts and o.drafter != null;
    const vis_cfg_opt = try family.vision_config.VisionConfig.loadFromDir(gpa, io, o.dir);
    const load_vision = try api.visionGate(o.vision != null, vis_cfg_opt != null);
    const gguf_path = try family.q4k_weights.find(gpa, io, o.dir);
    defer if (gguf_path) |p| gpa.free(p);
    if (gguf_path != null and load_vision) {
        problem.* = "Muse Glimmer 1.5: GGUF Q4_K checkpoints serve text only; drop --vision";
        return error.UnsupportedQuantization;
    }

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    h.gpu = try Gpu.init();
    const gpu = &h.gpu.?;
    try family.nax_attn.checkStartup(want_nax_tree, gguf_path != null, c, gpu.device.tensorUnits(), gpu.k.exl3_fuse != null and gpu.k.exl3_fuse.?.nax_attn.ready(), problem);
    var pre_exl3: ?family.exl3.Gpu = null;
    errdefer if (pre_exl3) |*ex| ex.deinit();
    if (gguf_path) |path| try openGguf(a, gpa, io, h, path, c, o, streams, @intCast(capacity), problem);
    if (gguf_path == null) {
        const load_pool = mtl.objc.Pool.push();
        defer load_pool.pop();
        h.shards = try family.shards.Shards.openOpts(gpa, io, gpu.device, o.dir, load_vision);
        if (h.shards.?.cfg.quant == .exl3) {
            pre_exl3 = try family.exl3.Gpu.init(gpa, gpu.device);
            if (pre_exl3.?.nax != null) h.shards.?.enableStreamingNax(&pre_exl3.?, gpu.queue, use_drafter);
        }
        defer if (h.shards) |*sh| sh.disableStreamingNax();
        try checkMemoryFit(
            h.shards.?.cfg,
            h.shards.?.totalMappedBytes(),
            streams,
            @intCast(capacity),
            gpu.device.maxBufferLength(),
            gpu.device.maxWorkingSet(),
            problem,
        );
        h.model = try family.weights.Model.load(gpa, h.shards.?.cfg, h.shards.?.source());
        try checkMemoryFit(
            h.shards.?.cfg,
            h.shards.?.totalMappedBytes(),
            streams,
            @intCast(capacity),
            gpu.device.maxBufferLength(),
            gpu.device.maxWorkingSet(),
            problem,
        );
        if (load_vision) {
            const vt = try gpa.create(family.vision.VisionTower);
            errdefer gpa.destroy(vt);
            vt.* = try family.vision.VisionTower.init(gpa, gpu.device, gpu.lib, h.shards.?.source(), vis_cfg_opt.?);
            h.vision = vt;
        }
        if (use_drafter) {
            const ring_size = family.state.State.ringSizeFor(h.model.?.c, family.backend.gpu_rows);
            h.drafter = try family.dflash2.Drafter.init(
                gpa,
                io,
                gpu.device,
                gpu.queue,
                gpu.lib,
                h.model.?.c,
                h.model.?.lm_head,
                o.drafter.?,
                streams,
                family.backend.gpu_rows,
                ring_size,
            );
        }
    }

    try family.nax_attn.enableOnFuse(want_nax_tree, &gpu.k.exl3_fuse, gpu.device.tensorUnits(), h.model.?.has_exl3, h.model.?.c, problem);

    if (h.model.?.has_exl3) {
        const repack_pool = mtl.objc.Pool.push();
        defer repack_pool.pop();
        if (pre_exl3 == null) pre_exl3 = try family.exl3.Gpu.init(gpa, gpu.device);
        const mats = try h.model.?.collectExl3(gpa);
        defer gpa.free(mats);
        try pre_exl3.?.repackMatrices(gpu.device, gpu.queue, mats);
        const vis_all_repacked = if (h.vision) |vt| (if (vt.exl3_gpu) |*vex| vex.all_repacked else true) else true;
        if (pre_exl3.?.all_repacked and vis_all_repacked) h.shards.?.releaseTrellisBuffers();
    }

    var source_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer source_bufs.deinit(gpa);
    if (h.shards) |*sh| try sh.buffers(&source_bufs, gpa);
    if (h.gguf) |*g| try g.buffers(&source_bufs, gpa);

    h.metal = try M.initWithExl3(
        gpa,
        &h.model.?,
        h.drafter,
        h.vision,
        pre_exl3,
        gpu.device,
        gpu.queue,
        &gpu.k,
        streams,
        @intCast(capacity),
        source_bufs.items,
    );
    pre_exl3 = null;
    const m = h.metal.?;

    const model_facts = m.facts();
    h.config = try lanes.Config.init(gpa, model_facts, model_facts.exact_width, model_facts.drafts);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, m.backend(), h.clock.clock());

    var vision_offer: ?api.Vision = null;
    if (h.vision) |vt| {
        const vo = o.vision.?;
        h.image_markers = .{ 200080, vt.cfg.image_token_id, 200081 };
        h.video_markers = .{ 200082, vt.cfg.video_token_id, 200087, 200083 };
        vision_offer = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = vt.cfg.image_token_id,
            .markers = &h.image_markers,
            .part_type = "image_url",
            .wrap = .{ 200080, 200081 },
            .image_tokens = vo.image_tokens,
            .max_images = vo.max_images,
            .image_share = vo.image_share,
            .video = .{
                .prepare = Host.prepareVideo,
                .video_token = vt.cfg.video_token_id,
                .group_open = 200082,
                .group_close = 200083,
                .group_separator = 200087,
                .time_first = vt.cfg.video_token_id,
                .markers = &h.video_markers,
                .video_tokens = vo.video_tokens,
                .max_videos = vo.max_videos,
                .max_frames = vo.max_frames,
            },
        };
    }

    const is_exl3 = h.model.?.has_exl3;
    const policy = if (is_exl3) blk: {
        if (want_nax_tree) break :blk family.nax_attn.policyText(h.drafter != null, h.vision != null);
        if (h.drafter != null and h.vision != null)
            break :blk "Muse Glimmer 1.5 native Metal (EXL3 NAX/Metal-3.2 weights, exact BF16 KV, DFlash-2 drafting, vision + video)";
        if (h.drafter != null)
            break :blk "Muse Glimmer 1.5 native Metal (EXL3 NAX/Metal-3.2 weights, exact BF16 KV, DFlash-2 drafting)";
        if (h.vision != null)
            break :blk "Muse Glimmer 1.5 native Metal (EXL3 NAX/Metal-3.2 weights, exact BF16 KV, vision + video)";
        break :blk "Muse Glimmer 1.5 native Metal (EXL3 NAX/Metal-3.2 weights, exact BF16 KV)";
    } else if (h.drafter != null and h.vision != null)
        "Muse Glimmer 1.5 native Metal 4 (exact BF16 zero-copy weights, 3:1 sliding/full hybrid KV, DFlash-2 speculative drafting, vision + video)"
    else if (h.drafter != null)
        "Muse Glimmer 1.5 native Metal 4 (exact BF16 zero-copy weights, 3:1 sliding/full hybrid KV, DFlash-2 speculative drafting)"
    else if (h.vision != null)
        "Muse Glimmer 1.5 native Metal 4 (exact BF16 zero-copy weights, 3:1 sliding/full hybrid KV, NAX prefill, vision + video)"
    else
        "Muse Glimmer 1.5 native Metal 4 (exact BF16 zero-copy weights, 3:1 sliding/full hybrid KV, NAX prefill)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "muse_glimmer",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.gpu_rows,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cacheWarmTurns(cache),
        .plain_only = (h.drafter == null),
        .vision = vision_offer,
        .policy = if (h.gguf == null) policy else if (h.drafter != null) gguf_drafting else gguf_plain,
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };

    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &snapshots_vtable }, cache_rules, cache);
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.keep_reply = keepsReply(cache);
        h.host.?.info_.prompt_cache_capacity = .{
            .budget_bytes = cache,
            .minimum_state_bytes = Host.snapBytes(h, 1),
        };
    }

    if (o.myelin) h.myelin = try myelin.BridgeFor(Host).attach(gpa, io, h, myelin.config(o));
    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

const gguf_plain = "Muse Glimmer 1.5 native Metal (exact GGUF Q4_K projections, BF16 embeddings and LM head, 3:1 sliding/full hybrid KV)";
const gguf_drafting = "Muse Glimmer 1.5 native Metal (exact GGUF Q4_K projections, BF16 embeddings and LM head, 3:1 sliding/full hybrid KV, DFlash-2 speculative drafting)";

/// GGUF Q4_K text weights: admitted, mapped, held to Metal's limits, then the DFlash-2 drafter when asked for.
fn openGguf(a: A, gpa: A, io: std.Io, h: *Host, path: [:0]const u8, c: family.config.Config, o: api.Open, streams: u32, capacity: u32, problem: *[]const u8) !void {
    const gpu = &h.gpu.?;
    const load_pool = mtl.objc.Pool.push();
    defer load_pool.pop();
    h.q4k = try family.q4k_kernels.Kernels.init(gpu.device, gpu.lib);
    var why: family.q4k_admit.Problem = .{};
    const loaded = family.q4k_weights.open(gpa, gpu.device, path, c, &h.q4k.?, &why) catch |err| {
        if (why.why.len > 0) problem.* = try std.fmt.allocPrint(a, "Muse Glimmer 1.5 GGUF: {s}: {s}", .{ why.name(), why.why });
        return err;
    };
    h.gguf = loaded.store;
    h.model = loaded.model;
    try checkMemoryFit(c, h.gguf.?.bytes(), streams, capacity, gpu.device.maxBufferLength(), gpu.device.maxWorkingSet(), problem);
    if (!o.drafts or o.drafter == null) return;
    const ring_size = family.state.State.ringSizeFor(c, family.backend.gpu_rows);
    h.drafter = try family.dflash2.Drafter.init(gpa, io, gpu.device, gpu.queue, gpu.lib, c, h.model.?.lm_head, o.drafter.?, streams, family.backend.gpu_rows, ring_size);
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    if (api.visionWords("this Muse Glimmer checkpoint", err)) |w| return w;
    return switch (err) {
        error.MuseGlimmerContextLimit => "Muse Glimmer 1.5: prompt plus reply exceeds configured --context",
        error.ContextFull => "Muse Glimmer 1.5: sequence length exceeds configured --context",
        error.UnsupportedQuantization => "Muse Glimmer 1.5: this Metal engine serves BF16 and EXL3 checkpoints only",
        error.UnsupportedExl3Width => "Muse Glimmer 1.5: checkpoint uses an unsupported EXL3 bit width or codebook combination",
        error.BadExl3Marker => "Muse Glimmer 1.5: checkpoint has an invalid EXL3 codebook marker",
        error.MissingExl3Weights => "Muse Glimmer 1.5: config declares EXL3 quantization but checkpoint contains no EXL3 trellis weights",
        error.NotDFlash2 => "Muse Glimmer 1.5: --drafter must be a DFlash2DraftModel checkpoint (e.g. Muse-Glimmer-1.5-30B-assistant)",
        error.AmbiguousGguf => "Muse Glimmer 1.5: the checkpoint directory holds more than one .gguf file",
        error.TensorExceedsMaxBuffer => "Muse Glimmer 1.5: a GGUF tensor exceeds Metal maxBufferLength",
        error.MuseGlimmerMemoryLimit => "Muse Glimmer 1.5: checkpoint weights plus requested --context KV exceed Metal memory limits",
        error.UnsupportedNaxTreeAttn => family.nax_attn.refusal_message,
        else => null,
    };
}

pub fn checkMemoryFit(
    c: family.config.Config,
    mapped_weights: u64,
    streams: u32,
    max_ctx: u32,
    max_buf: u64,
    max_ws: u64,
    problem: *[]const u8,
) !void {
    const ring_size = family.state.State.ringSizeFor(c, family.backend.gpu_rows);
    const kv_row: u64 = @as(u64, c.n_kv) * c.head_dim * 2;
    const full_buf: u64 = @as(u64, streams) * max_ctx * kv_row;
    const slide_buf: u64 = @as(u64, streams) * ring_size * kv_row;
    if (max_buf > 0 and (full_buf > max_buf or slide_buf > max_buf)) {
        problem.* = "Muse Glimmer 1.5: requested --context and --parallel exceed Metal maxBufferLength";
        return error.MuseGlimmerMemoryLimit;
    }
    const kv_total: u64 = @as(u64, streams) * family.state.State.kvBytesPerStream(c, max_ctx, ring_size);
    const exl3_extra: u64 = if (c.quant == .exl3) family.exl3.scratch_bytes + (mapped_weights / 8) else 0;
    if (max_ws > 0 and mapped_weights + exl3_extra + kv_total > max_ws) {
        problem.* = if (c.quant == .exl3)
            "Muse Glimmer 1.5: EXL3 weights, NAX slabs/scratch, and requested --context KV exceed Metal recommendedMaxWorkingSetSize"
        else
            "Muse Glimmer 1.5: weights plus requested --context KV exceed Metal recommendedMaxWorkingSetSize";
        return error.MuseGlimmerMemoryLimit;
    }
}

test "muse_glimmer_metal refusal rejects lossy kv8, precision, speed_up, and bad flags" {
    const base = api.Open{ .dir = "d", .model_type = "muse_glimmer" };
    try std.testing.expect(refusal(base) == null);
    var bad = base;
    bad.kv8 = true;
    try std.testing.expect(refusal(bad) != null);
    bad = base;
    bad.precision = .full;
    try std.testing.expect(refusal(bad) != null);
    bad = base;
    bad.speed_up = "fast";
    try std.testing.expect(refusal(bad) != null);
    bad = base;
    bad.tp = 2;
    try std.testing.expect(refusal(bad) != null);
    bad = base;
    bad.lanes = 9;
    bad.lanes_fixed = true;
    try std.testing.expect(refusal(bad) != null);
    try std.testing.expect(std.mem.indexOf(u8, words(null, error.UnsupportedNaxTreeAttn).?, family.nax_attn.env_name) != null);
}

test "muse_glimmer_metal checkMemoryFit rejects buffers over maxBufferLength and working set" {
    var c = family.config.Config{
        .layers = 52,
        .full_count = 13,
        .sliding_count = 39,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 2048,
    };
    c.max_pos = 1_048_576;
    var problem: []const u8 = "";
    try checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 4 * GiB, 192 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, checkMemoryFit(c, 60 * GiB, 1, 1_048_576, 256 << 20, 192 * GiB, &problem));
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, checkMemoryFit(c, 60 * GiB, 4, 1_048_576, 4 * GiB, 96 * GiB, &problem));

    // EXL3 checkpoints reserve NAX slab/scratch headroom in addition to mapped weights and KV.
    var c_exl3 = c;
    c_exl3.quant = .exl3;
    try checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 32 * GiB, &problem);
    try std.testing.expectError(error.MuseGlimmerMemoryLimit, checkMemoryFit(c_exl3, 20 * GiB, 1, 32768, 4 * GiB, 21 * GiB, &problem));
}

test "muse_glimmer_metal cache wiring enables fork, message starts, edit cache and compressed RAM charging" {
    try std.testing.expect(cache_rules.fork);
    try std.testing.expectEqual(@as(u8, 4), cache_rules.message_starts);
    try std.testing.expectEqual(@as(?bool, true), cache_rules.edit_cache);
    try std.testing.expect(snapshots_vtable.compressed_ram);
    try std.testing.expect(snapshots_vtable.charged != null);
}

test "muse_glimmer_metal keep_reply cache rules and snapshot guards" {
    try std.testing.expect(cache_rules.warm == .off and cache_rules.chunk == 2048);
    try std.testing.expect(!cacheWarmTurns(0) and !cacheWarmTurns(2 * GiB));
    try std.testing.expect(!keepsReply(0) and keepsReply(2 * GiB));
    try std.testing.expect(validSnapshotPosition(128, 128, 128));
    try std.testing.expect(validSnapshotPosition(200, 200, 201));
    try std.testing.expect(validSnapshotPosition(201, 201, 201));
    try std.testing.expect(!validSnapshotPosition(199, 200, 201));
    try std.testing.expect(!validSnapshotPosition(202, 202, 201));
    try std.testing.expect(validSnapshotLogits(64, 128, null));
    try std.testing.expect(validSnapshotLogits(128, 128, 128));
    try std.testing.expect(validSnapshotLogits(200, 128, 200));
    try std.testing.expect(!validSnapshotLogits(128, 128, null));
    try std.testing.expect(!validSnapshotLogits(200, 128, 128));
}
