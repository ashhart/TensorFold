//! Native Metal adapter for Mistral 5 Nano (NemoChonk-95B-A7B-Preview) through TensorFold's lane host: lossless
const std = @import("std");
const mtl = @import("metal");
const family = @import("nemochonk");
const metallib_mod = @import("nemochonk_metallib");
const api = @import("engine_api");
const lanes = @import("tensorfold").lanes;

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
    gpu: ?Gpu = null,
    shards: ?family.shards.Shards = null,
    graph: ?family.graph.Graph = null,
    metal: ?*M = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    cache: ?api.prompt_cache.Store = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        if (h.cache) |*store| store.deinit();
        if (h.core) |*core| core.deinit();
        if (h.config) |*config| config.deinit(h.a);
        if (h.drafted) |*d| d.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.metal) |m| m.deinit();
        if (h.graph) |*graph| graph.deinit();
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
    if (o.vision != null) return "NemoChonk: image input is deferred to phase 2 on this text adapter";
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

fn inner(_: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "NemoChonk: --context must be between 1 and max_position_embeddings";
        return error.NemochonkContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else GiB;

    const env = @import("sys").environment;
    const drafter_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const use_dflash2 = drafter_dir != null;
    const use_shortlist = use_dflash2 and (env.read(bool, "TF_NEMOCHONK_DFLASH2_SHORTLIST", true) catch true);
    const prefer_lbf11_nax = env.read(bool, "TF_NEMOCHONK_DFLASH2_LBF11_NAX", true) catch true;
    const use_mtp = o.drafts and !use_dflash2 and (env.read(bool, "TF_NEMOCHONK_MTP", c.mtp != null) catch (c.mtp != null));
    const def_priv = defaultPrivateExperts();
    const private_experts = env.read(bool, "TF_NEMOCHONK_PRIVATE_EXPERTS", def_priv) catch def_priv;

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa };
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
        h.shards = try family.shards.Shards.open(gpa, io, gpu.device, o.dir, private_experts);
        h.graph = try family.graph.Graph.load(gpa, io, o.dir, gpu.device, load_q, h.shards.?.source(), .{
            .load_mtp = use_mtp,
            .build_shortlist = use_shortlist,
            .private_experts = private_experts,
            .lbf11_k = &gpu.k,
        });
        if (!h.graph.?.model.usesShards()) {
            h.shards.?.deinit();
            h.shards = null;
        }
    }

    var source_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer source_bufs.deinit(gpa);
    if (h.shards) |*sh| try sh.buffers(&source_bufs, gpa);

    h.metal = try M.init(
        gpa,
        &h.graph.?,
        gpu.device,
        gpu.queue,
        &gpu.k,
        streams,
        @intCast(capacity),
        use_mtp,
        source_bufs.items,
    );
    const m = h.metal.?;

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
            .{ .use_shortlist = use_shortlist, .prefer_lbf11_nax = prefer_lbf11_nax },
        );
        m.on_release = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.releaseStream };
        m.on_restore = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.restoreFromSnap };
        h.drafted = try lanes.drafted.Drafted.init(gpa, m.backend(), h.dflash2.?.drafter());
    }

    const active_backend = if (h.drafted) |*d| d.backend() else m.backend();
    const model_facts = if (h.drafted) |*d| d.facts(m.facts()) else m.facts();
    const max_drafts: u32 = if (use_dflash2 or use_mtp) family.backend.window - 1 else 0;
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    if (model_facts.head_trees) {
        h.config.?.head_lanes = family.backend.window - 1;
        h.config.?.head_depth = @max(1, model_facts.drafts);
    }
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    const policy = if (use_dflash2)
        "Mistral 5 native Metal (exact BF16/LBF11 dense+KV, native MXFP4 routed experts, DFlash2 drafter)"
    else if (use_mtp)
        "Mistral 5 native Metal (exact BF16 dense+KV, native MXFP4 routed experts, exact MTP)"
    else
        "Mistral 5 native Metal (exact BF16 dense+KV, native MXFP4 routed experts, plain decode)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.prefillRows(&c),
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
            .{ .chunk = 2048, .min_prompt = 0, .warm = .on, .repeat_min = 1 },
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

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NemochonkContextLimit => "NemoChonk: prompt plus reply exceeds configured --context",
        error.ContextFull => "NemoChonk: sequence length exceeds configured --context",
        error.SnapshotIncompatible => "NemoChonk: cached prompt state is incompatible with current engine settings",
        error.NotNemochonkDFlash2 => "NemoChonk: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.UnsupportedNemochonkDFlash2 => "NemoChonk: --drafter geometry does not match NemoChonk-Nano-95B",
        else => null,
    };
}

test "nemochonk metal refusal accepts --drafter while still refusing unsupported flags" {
    const t = std.testing;
    try t.expectEqual(@as(?[]const u8, null), refusal(.{ .dir = "m", .drafter = "df2" }));
    try t.expect(refusal(.{ .dir = "m", .tp = 2 }) != null);
}
