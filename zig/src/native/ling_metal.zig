//! Ling-3.1 / Ling-3.2-flash on one Metal device through the lane host (BF16/FP8 backbone + EXL3 Metal 4 NAX MoE).
const std = @import("std");
const mtl = @import("metal");
const family = @import("ling");
const api = @import("engine_api");
const lanes = @import("tensorfold").lanes;
const LingVision = @import("ling_vision.zig").Vision;
const M = family.backend.Metal;
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;

const Gpu = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    k: family.kernels.Kernels,

    fn init(a: A) !Gpu {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const k = try family.kernels.Kernels.init(a, device);
        return .{ .device = device, .queue = queue, .k = k };
    }

    fn deinit(g: *Gpu) void {
        g.k.deinit();
        g.queue.deinit();
        g.device.deinit();
    }
};

const Host = struct {
    a: A,
    gpu: ?Gpu = null,
    graph: ?family.graph.Graph = null,
    vision: ?*LingVision = null,
    metal: ?*M = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafter_name: ?[]u8 = null,
    wrap: ?lanes.drafted.Drafted = null,
    cache: ?api.prompt_cache.Store = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    warm: mtl.keepalive.Target = undefined,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.cache) |*store| store.deinit();
        if (h.core) |*core| core.deinit();
        if (h.config) |*cfg| cfg.deinit(h.a);
        if (h.wrap) |*w| w.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.drafter_name) |n| h.a.free(n);
        if (h.metal) |m| m.deinit();
        if (h.vision) |v| v.deinitDrained();
        if (h.graph) |*graph| graph.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.?.healthy.load(.acquire);
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const extra: u64 = if (h.metal) |m| (if (m.draft_snap) |ds| ds.bound(ds.ptr, at) else 0) else 0;
        return family.snapshot.bound(&h.graph.?.c, at, family.backend.window) + extra;
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.LingSnapshotOwner));
        const m = h.metal.?;
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.LingSnapshotPosition;
        const saved = try family.snapshot.save(m, slot, stream.prompt()[0..at]);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.LingSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.metal.?;
        const slot = m.find(stream) catch try m.acquire(stream);
        try family.snapshot.restore(m, slot, snap, stream.prompt(), @intCast(stream.reuse.at));
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *family.snapshot.Snap = @ptrCast(@alignCast(saved));
        snap.deinit(h.a);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

pub fn isLing(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "bailing_hybrid") or std.mem.eql(u8, model_type, "bailing_moe_v3_vl");
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "Ling: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "Ling: this native adapter serves the default Metal device only";
    if (o.kv8 or o.prompt_int8) return "Ling: this adapter retains bf16 activations and the exact latent cache";
    if (o.precision) |p| if (p != .full) return "Ling: --precision checkpoint is unsupported; use full";
    if (o.mtp_confidence != null and o.drafter == null) return "Ling: --mtp-confidence requires an external --drafter DFlash2 model";
    if (o.mtp_drafts) |d| if (d > family.backend.window - 1) return "Ling: --mtp-drafts must be between 0 and 15";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off) return "Ling: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "Ling: --loops is for a looped model, not this fixed-layer graph";
    if (o.speed_up != null or o.policy.len != 0) return "Ling: --speed-up and --policy are unsupported";
    if (o.lanes == 0 or o.lanes > 8) return "Ling: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "Ling: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024) return "Ling: --prompt-cache-gib must be a finite budget from 0 through 1024";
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
            try std.fmt.allocPrint(a, "Ling: this native Metal adapter cannot open the checkpoint ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const config_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    defer a.free(config_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(16 << 20));
    defer a.free(bytes);
    var why: family.config.Why = .{};
    const c = family.config.parse(gpa, bytes, &why) catch |err| {
        if (why.text().len > 0) problem.* = try a.dupe(u8, why.text());
        return err;
    };
    const yarn_factor: f64 = o.rope_yarn orelse 1.0;
    if (!std.math.isFinite(yarn_factor) or yarn_factor < 1.0 or yarn_factor > 8.0) {
        problem.* = "Ling: --rope-yarn must be between 1 and 8";
        return error.LingContextLimit;
    }
    const max_cap: i64 = @intFromFloat(@floor(262144.0 * yarn_factor));
    const capacity: i64 = o.context orelse 8192;
    if (capacity < 1 or capacity > max_cap) {
        problem.* = try std.fmt.allocPrint(a, "Ling: --context {d} exceeds window {d} (pass --rope-yarn 4 for up to 1048576)", .{ capacity, max_cap });
        return error.LingContextLimit;
    }
    const streams = o.lanes;
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else 2 * GiB;
    const prefill_rows = family.backend.configuredPrefillRows();

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa };
    errdefer Host.close(h);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    h.gpu = try Gpu.init(gpa);
    const gpu = &h.gpu.?;
    h.graph = try family.graph.Graph.load(gpa, io, gpu.device, gpu.queue, &gpu.k, o.dir);
    if (o.vision) |vo| {
        h.vision = try LingVision.open(gpa, io, gpu.device, gpu.queue, o.dir, h.graph.?.c.hidden, streams, vo, problem);
    }
    const use_dflash2 = o.drafter != null and o.drafts;
    const mtp_drafts: u32 = if (use_dflash2 or h.graph.?.mtp == null or !o.drafts) 0 else if (o.mtp_drafts) |d| @intCast(d) else family.backend.default_mtp_drafts;
    h.metal = try M.initOpts(gpa, &h.graph.?, gpu.device, gpu.queue, &gpu.k, streams, @intCast(capacity), prefill_rows, false, yarn_factor, mtp_drafts);
    const m = h.metal.?;
    if (h.vision) |v| m.vision_hook = v.hook();
    var facts = m.facts();
    facts.copy_drafts = o.drafts;
    var active_backend = m.backend();
    if (use_dflash2) {
        const draft_dir = o.drafter.?;
        h.dflash2 = try family.dflash2.Drafter.load(gpa, io, m, draft_dir, o.mtp_confidence, problem);
        h.drafter_name = try gpa.dupe(u8, o.drafter_name orelse std.fs.path.basename(draft_dir));
        h.wrap = try lanes.drafted.Drafted.init(gpa, active_backend, h.dflash2.?.drafter());
        facts = h.wrap.?.facts(facts);
        active_backend = h.wrap.?.backend();
        std.log.info("ling: external DFlash2 drafter active ({s}, max_drafts={d})", .{ h.drafter_name.?, facts.drafts });
    } else if (m.hasMtp()) {
        std.log.info("ling: native MTP speculative decoding enabled (max_drafts={d})", .{m.mtp_drafts});
    }
    h.config = try lanes.Config.init(gpa, facts, family.backend.window, family.backend.window - 1);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());
    const name: []const u8 = if (std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl")) "bailing_moe_v3_vl" else "bailing_hybrid";
    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = name,
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = prefill_rows,
        .structures = true,
        .thinking_budget = false,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !o.drafts,
        .vision = if (h.vision) |v| v.offer() else null,
        .draft_sources = if (use_dflash2) .{ .drafter = .{ .kind = "DFlash2", .name = h.drafter_name.? } } else .{},
        .policy = if (use_dflash2 and h.vision != null) "Ling resident Metal 4 NAX BF16+EXL3+DFlash2+Vision" else if (use_dflash2) "Ling resident Metal 4 NAX BF16+EXL3+DFlash2" else if (m.hasMtp() and h.vision != null) "Ling resident Metal 4 NAX BF16+EXL3+MTP+Vision" else if (m.hasMtp()) "Ling resident Metal 4 NAX BF16+EXL3+MTP" else if (h.vision != null) "Ling resident Metal 4 NAX BF16+EXL3+Vision" else if (gpu.k.bf16_nax != null and gpu.k.nax != null) "Ling resident Metal 4 NAX BF16+EXL3" else if (gpu.k.nax != null) "Ling resident Metal 4 NAX EXL3" else "Ling resident Metal",
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };
    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Host.snapBytes, .save = Host.snapSave, .restore = Host.snapRestore, .drop = Host.snapDrop, .charged = Host.snapCharge } }, .{ .chunk = prefill_rows, .min_prompt = 256, .warm = .waits, .fork = true, .message_starts = 4, .repeat_min = 1 }, cache);
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.info_.prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = Host.snapBytes(h, 1) };
    }
    h.warm = m.keepaliveTarget();
    h.host.?.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick, .probe = mtl.keepalive.Target.busy };
    _ = c;
    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LingContextLimit => "Ling: prompt plus reply exceeds configured --context",
        error.LingSnapshotCapacity => "Ling: cached prompt state exceeds this engine's configured --context",
        error.LingSnapshotPrefix => "Ling: cached prompt state does not match this prompt or engine",
        else => null,
    };
}
