//! Native Metal adapter for Mistral 5 Nano (NemoChonk-95B-A7B-Preview) through TensorFold's lane host: lossless
const std = @import("std");
const mtl = @import("metal");
const family = @import("nemochonk");
const metallib_mod = @import("nemochonk_metallib");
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
        const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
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
    sioq: ?family.sioq_weights.SioqStore = null,
    graph: ?family.graph.Graph = null,
    metal: ?*M = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    cache: ?api.prompt_cache.Store = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    warm_scratch: ?mtl.Buffer = null,
    warm_sets: [2]mtl.ResidencySet = undefined,
    warm: ?mtl.keepalive.Target = null,
    started: bool = false,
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
        const pic = tf.picture;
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
            error.ImageTooSmall => "NemoChonk vision needs each image side to be at least 1 pixel",
            error.ImageTokensExceeded => "NemoChonk vision: image exceeds the per-image token budget (--vision-image-tokens)",
            else => tf.picture.decoderProblem(err),
        };
    }

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.warm) |*warm| warm.drain() catch {};
        if (h.warm_scratch) |b| {
            if (h.metal) |m| if (m.resident) |set| {
                set.remove(b);
                set.commit();
            };
            b.deinit();
        }
        if (h.cache) |*store| store.deinit();
        if (h.core) |*core| core.deinit();
        if (h.config) |*config| config.deinit(h.a);
        if (h.drafted) |*d| d.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.metal) |m| m.deinit();
        if (h.graph) |*graph| graph.deinit();
        if (h.sioq) |*sq| sq.deinit();
        if (h.shards) |*shards| shards.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.?.healthy.load(.acquire);
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const m = h.metal.?;
        const df2: u64 = if (h.dflash2) |d| d.snapBytes(at) else 0;
        return family.snapshot.bound(&h.graph.?.c, at, m.use_mtp) + df2;
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const m = h.metal.?;
        try m.finishPendingDraft();
        try m.flushPendingCommit();
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.NemochonkSnapshotPosition;
        try m.flushLinearCommit(slot);
        const saved = try family.snapshot.save(h.a, &m.state, slot, at, m.hLastBytes(slot), m.logits(slot), m.slots[slot].last_argmax);
        if (h.dflash2) |d| {
            saved.df2 = d.snapSave(h.a, stream, at, if (m.taps) |*ts| ts else null, slot) catch |err| {
                saved.deinit(h.a);
                return err;
            };
        }
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.metal.?;
        if (h.dflash2 != null and snap.at > 0 and snap.df2 == null and stream.drafts) return error.SnapshotIncompatible;
        const slot = m.find(stream) catch try m.acquire(stream);
        try family.snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot));
        if (h.dflash2) |d| {
            if (snap.at > 0) {
                if (snap.df2) |*df2| {
                    d.snapRestore(stream, df2) catch |err| {
                        m.state.reset(slot);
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
        snap.deinit(h.a);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn defaultPrivateExperts() bool {
    var ram: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) return false;
    return ram >= 128 * 1024 * 1024 * 1024;
}

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 8);
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "NemoChonk: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "NemoChonk: this native adapter serves the default Metal device only";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "NemoChonk: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "NemoChonk: --loops is for a looped model, not this fixed-layer graph";
    if (o.segments) |n| if (n != 1) return "NemoChonk: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "NemoChonk: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "NemoChonk: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024)
        return "NemoChonk: --prompt-cache-gib must be a finite budget from 0 through 1024";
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
            try std.fmt.allocPrint(a, "NemoChonk: cannot open checkpoint on Metal ({s})", .{@errorName(err)});
        return null;
    };
}

/// Decides whether MTP is enabled for a NemoChonk Metal checkpoint (including SiOQ packs with `mtp_layers.0.*`).
pub fn resolveMtpEnabled(drafts: bool, use_dflash2: bool, has_config_mtp: bool, is_sioq: bool, has_sioq_mtp_tensors: bool, env_override: ?bool) bool {
    if (!drafts or use_dflash2 or !has_config_mtp) return false;
    if (is_sioq and !has_sioq_mtp_tensors) return false;
    return env_override orelse true;
}

fn inner(_: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "NemoChonk: --context must be between 1 and max_position_embeddings";
        return error.NemochonkContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else GiB;

    const load_vis = try api.visionGate(o.vision != null, c.vision != null);
    const vis_tokens: u32 = if (load_vis) o.vision.?.image_tokens else 0;

    const env = @import("sys").environment;
    const compact_experts = try env.read(bool, "TF_NEMOCHONK_MOE_COMPACT", false);
    const is_sioq = family.sioq_weights.dirHasSioq(io, gpa, o.dir);
    const drafter_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const use_dflash2 = drafter_dir != null;
    const use_shortlist = use_dflash2 and (env.read(bool, "TF_NEMOCHONK_DFLASH2_SHORTLIST", true) catch true);
    const prefer_lbf11_nax = env.read(bool, "TF_NEMOCHONK_DFLASH2_LBF11_NAX", true) catch true;
    const use_tree = env.read(bool, "TF_NEMOCHONK_DFLASH2_TREE", true) catch true;
    const sioq_tree_mtp = env.read(bool, "TF_NEMOCHONK_SIOQ_TREE_MTP", false) catch false;
    const env_mtp: ?bool = env.read(bool, "TF_NEMOCHONK_MTP", c.mtp != null) catch null;
    var use_mtp = false;
    const def_priv = defaultPrivateExperts();
    const private_experts = !is_sioq and (env.read(bool, "TF_NEMOCHONK_PRIVATE_EXPERTS", def_priv) catch def_priv);

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    h.gpu = try Gpu.init();
    const gpu = &h.gpu.?;
    {
        const load_pool = mtl.objc.Pool.push();
        defer load_pool.pop();
        const load_q = try gpu.device.queue();
        defer load_q.deinit();
        if (is_sioq) {
            h.sioq = try family.sioq_weights.SioqStore.open(gpa, gpu.device, o.dir);
            use_mtp = resolveMtpEnabled(o.drafts, use_dflash2, c.mtp != null, true, h.sioq.?.hasMtpTensors(), env_mtp);
            h.graph = try family.graph.Graph.load(gpa, io, o.dir, gpu.device, load_q, h.sioq.?.source(), .{
                .load_mtp = use_mtp,
                .build_shortlist = false,
                .load_vision = load_vis,
                .private_experts = false,
                .sioq = &h.sioq.?,
            });
        } else {
            use_mtp = resolveMtpEnabled(o.drafts, use_dflash2, c.mtp != null, false, false, env_mtp);
            h.shards = try family.shards.Shards.openWith(gpa, io, gpu.device, o.dir, load_vis, private_experts);
            h.graph = try family.graph.Graph.load(gpa, io, o.dir, gpu.device, load_q, h.shards.?.source(), .{
                .load_mtp = use_mtp,
                .build_shortlist = use_shortlist,
                .load_vision = load_vis,
                .private_experts = private_experts,
                .compact_experts = compact_experts,
                .lbf11_k = &gpu.k,
            });
            if (!h.graph.?.model.usesShards()) {
                h.shards.?.deinit();
                h.shards = null;
            }
        }
    }

    var source_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer source_bufs.deinit(gpa);
    if (h.sioq) |*sq| try sq.appendBuffers(&source_bufs, gpa);
    if (h.shards) |*sh| try sh.buffers(&source_bufs, gpa);

    h.metal = try M.initWith(
        gpa,
        &h.graph.?,
        gpu.device,
        gpu.queue,
        &gpu.k,
        streams,
        @intCast(capacity),
        use_mtp,
        source_bufs.items,
        vis_tokens,
    );
    const m = h.metal.?;
    m.sioq_tree_mtp = sioq_tree_mtp;

    if (drafter_dir) |ddir| {
        h.dflash2 = try family.dflash2.Drafter.init(
            gpa,
            io,
            gpu.device,
            gpu.queue,
            gpu.lib,
            &gpu.k,
            &h.graph.?.model,
            ddir,
            .{ .use_shortlist = use_shortlist, .prefer_lbf11_nax = prefer_lbf11_nax, .tree_mode = use_tree },
        );
        const raw_def = h.dflash2.?.loaded.config.raw_wide_readout;
        m.raw_tap_readout = env.read(bool, "TF_NEMOCHONK_DFLASH2_RAW_TAP", raw_def) catch raw_def;
        m.on_release = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.releaseStream };
        m.on_restore = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.restoreFromSnap };
        h.drafted = try lanes.drafted.Drafted.init(gpa, m.backend(), h.dflash2.?.drafter());
    }

    const active_backend = if (h.drafted) |*d| d.backend() else m.backend();
    const model_facts = if (h.drafted) |*d| d.facts(m.facts()) else m.facts();
    const max_drafts: u32 = if (use_dflash2) family.backend.window - 1 else if (m.use_mtp) model_facts.drafts else 0;
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    if (model_facts.head_trees) {
        h.config.?.head_lanes = family.backend.window - 1;
        h.config.?.head_depth = @max(1, model_facts.drafts);
    }
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    const has_exl3 = h.graph.?.model.has_exl3;
    const policy = if (has_exl3)
        "Mistral 5 native Metal (4.0/3.0 bpw EXL3 dense+pruned MoE, exact BF16 KV)"
    else if (compact_experts)
        "Mistral 5 native Metal (experimental compact experts; W2 arithmetic differs)"
    else if (is_sioq and use_dflash2)
        "Mistral 5 native Metal (SiOQ v0.9.8 zero-copy HI6_LUT64/HI6_G128 dense + lossless MXFP4 experts, DFlash2 drafter)"
    else if (is_sioq and m.use_mtp and sioq_tree_mtp)
        "Mistral 5 native Metal (SiOQ v0.9.8 zero-copy HI6_LUT64/HI6_G128 dense + lossless MXFP4 experts, parallel Tree-MTP)"
    else if (is_sioq and m.use_mtp)
        "Mistral 5 native Metal (SiOQ v0.9.8 zero-copy HI6_LUT64/HI6_G128 dense + lossless MXFP4 experts, linear MTP-3)"
    else if (is_sioq)
        "Mistral 5 native Metal (SiOQ v0.9.8 zero-copy HI6_LUT64/HI6_G128 dense + lossless MXFP4 experts)"
    else if (use_dflash2)
        "Mistral 5 native Metal (exact BF16/LBF11 dense+KV, native MXFP4 routed experts, DFlash2 drafter)"
    else if (m.use_mtp)
        "Mistral 5 native Metal (exact BF16 dense+KV, native MXFP4 routed experts, exact MTP)"
    else
        "Mistral 5 native Metal (exact BF16 dense+KV, native MXFP4 routed experts, plain decode)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.prefillRowsEx(&c, has_exl3),
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !o.drafts,
        .policy = policy,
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
            .{ .chunk = family.backend.prefillRowsEx(&c, has_exl3), .min_prompt = 0, .warm = .on, .repeat_min = 1 },
            cache,
        );
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.info_.prompt_cache_capacity = .{
            .budget_bytes = cache,
            .minimum_state_bytes = Host.snapBytes(h, 1),
        };
    }

    h.warm_scratch = gpu.device.buffer(64, mtl.ResourceOptions.shared) catch null;
    var nsets: usize = 0;
    if (m.resident) |r| {
        if (h.warm_scratch) |b| {
            r.add(b);
            r.commit();
        }
        h.warm_sets[nsets] = r;
        nsets += 1;
    }
    if (h.dflash2) |df| if (df.resident) |r| {
        h.warm_sets[nsets] = r;
        nsets += 1;
    };
    h.warm = .{
        .queue = gpu.queue,
        .sets = h.warm_sets[0..nsets],
        .scratch = h.warm_scratch,
    };
    h.host.?.keepalive_target = .{ .ctx = &h.warm.?, .tick = mtl.keepalive.Target.tick };
    try h.warm.?.drain();

    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NemochonkContextLimit => "NemoChonk: prompt plus reply exceeds configured --context",
        error.ContextFull => "NemoChonk: sequence length exceeds configured --context",
        error.SnapshotIncompatible => "NemoChonk: cached prompt state is incompatible with current engine settings",
        error.NotNemochonkDFlash2 => "NemoChonk: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.UnsupportedNemochonkDFlash2 => "NemoChonk: --drafter geometry does not match NemoChonk-Nano-95B",
        error.NoVisionTower => "NemoChonk: this checkpoint has no vision encoder; serve without --vision",
        error.ImageTokensExceeded => "NemoChonk vision: total image tokens exceed --vision-image-tokens",
        error.Exl3RequiresMetal4Nax => "NemoChonk: EXL3 checkpoints on Metal require Apple10/M5+ Metal 4 tensor units",
        error.MixedExl3FfnPair => "NemoChonk: mixed EXL3 and BF16 W1/W2 FFN or shared-expert pairs are unsupported",
        error.MixedExl3FusedGroup => "NemoChonk: mixed EXL3 and BF16 projections in a fused attention group are unsupported",
        error.Exl3TransformMismatch => "NemoChonk: fused EXL3 projections or routed experts disagree on shared .suh transform",
        error.InvalidExl3ActiveInter => "NemoChonk: invalid EXL3 routed expert active_i or padded intermediate width",
        else => null,
    };
}

test "nemochonk metal refusal accepts --drafter while still refusing unsupported flags" {
    const t = std.testing;
    try t.expectEqual(@as(?[]const u8, null), refusal(.{ .dir = "m", .model_type = "nemochonk", .drafter = "df2" }));
    try t.expect(refusal(.{ .dir = "m", .model_type = "nemochonk", .tp = 2 }) != null);
}

test "nemochonk pixtralTargetSize rounds to merge step and clamps longest edge" {
    try std.testing.expectEqual([2]u32{ 28, 28 }, try Host.pixtralTargetSize(1, 1, 1540));
    try std.testing.expectEqual([2]u32{ 1540, 784 }, try Host.pixtralTargetSize(3080, 1540, 1540));
    try std.testing.expectError(error.ImageTooSmall, Host.pixtralTargetSize(0, 100, 1540));
    try std.testing.expectError(error.ImageTooSmall, Host.pixtralTargetSize(100, 100, 14));
}

test "nemochonk metal resolveMtpEnabled enables SiOQ MTP when mtp_layers.0 tensors are present" {
    const t = std.testing;
    try t.expect(resolveMtpEnabled(true, false, true, true, true, null));
    try t.expect(resolveMtpEnabled(true, false, true, true, true, true));
    try t.expect(!resolveMtpEnabled(true, false, true, true, true, false));
    try t.expect(!resolveMtpEnabled(true, false, true, true, false, true));
    try t.expect(!resolveMtpEnabled(true, false, true, true, false, null));
    try t.expect(!resolveMtpEnabled(false, false, true, true, true, true));
    try t.expect(!resolveMtpEnabled(true, true, true, true, true, true));
    try t.expect(!resolveMtpEnabled(true, false, false, true, true, true));
    try t.expect(resolveMtpEnabled(true, false, true, false, false, null));
    try t.expect(!resolveMtpEnabled(true, false, true, false, false, false));
}
