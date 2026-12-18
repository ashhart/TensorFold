// Native exact-precision CUDA SM12.1 server engine host for Mistral 5 Nano (NemoChonk-95B-A7B-Preview).
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const family = @import("root.zig");

const A = std.mem.Allocator;
const GiB: f64 = 1024.0 * 1024.0 * 1024.0;

pub const backends: []const []const u8 = &.{"cuda"};
pub const families: []const api.Family = &.{
    .{ .model_type = "mistral_large5", .formats = &.{ "mxfp4", "mxfp8", "bf16" } },
    .{ .model_type = "nemochonk", .formats = &.{ "mxfp4", "mxfp8", "bf16" } },
};
pub const serves: []const []const u8 = &.{ "--context", "--parallel", "--prompt-cache-gib", "--checkpoint-slots", "--no-drafts" };

pub fn chip(_: A) ?[]const u8 {
    return null;
}

const Host = struct {
    a: A,
    driver: ?cuda.Driver = null,
    ctx: ?cuda.Context = null,
    stream: ?cuda.Stream = null,
    k: ?family.kernels.Kernels = null,
    model: ?family.weights.Model = null,
    be_impl: ?*family.backend.CudaBackend = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    cache: ?api.prompt_cache.Store = null,
    host: ?api.LaneHost = null,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) {
            if (h.host) |*lh| lh.stop();
        }
        if (h.cache) |*c| c.deinit();
        if (h.core) |*c| c.deinit();
        if (h.config) |*cfg| cfg.deinit(h.a);
        if (h.be_impl) |m| m.deinit();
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
        return family.snapshot.bound(&m.model.c, at, m.state.mtp_dsa != null);
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const m = h.be_impl.?;
        try m.ensureCtx();
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.NemochonkSnapshotPosition;
        const saved = try family.snapshot.save(h.a, &m.state, slot, at, m.hLastBytes(slot), m.logits(slot), m.slots[slot].last_argmax);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.be_impl.?;
        try m.ensureCtx();
        const slot = m.find(stream) catch try m.acquire(stream);
        try family.snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot));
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

fn requestedLanes(o: api.Open) u32 {
    if (!o.lanes_fixed and o.lanes <= 0) return 1;
    const n: i64 = if (o.lanes <= 0) 1 else o.lanes;
    return @intCast(@min(n, 8));
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "NemoChonk CUDA: only single-GPU (--tp 1 --rank 0) is supported";
    if (o.vision != null) return "NemoChonk CUDA: image input is deferred to phase 2 on this text adapter";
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

fn inner(_: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "NemoChonk CUDA: --context must be between 1 and max_position_embeddings";
        return error.NemochonkContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else GiB;

    const env = @import("sys").environment;
    const use_mtp = o.drafts and (env.read(bool, "TF_NEMOCHONK_MTP", c.mtp != null) catch (c.mtp != null));
    const use_graphs = env.read(bool, "TF_NEMOCHONK_GRAPHS", true) catch true;
    const dev_ord: c_int = @intCast(o.device orelse 0);

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa };
    errdefer Host.close(h);

    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    h.driver = try cuda.Driver.open();
    const d = &h.driver.?;
    h.ctx = try cuda.Context.init(d, dev_ord);
    h.stream = try cuda.Stream.init(d, true);
    h.k = try family.kernels.Kernels.load(gpa, d);

    var sh = try family.shards.Shards.open(gpa, io, o.dir);
    defer sh.deinit();

    h.model = try family.weights.Model.load(gpa, io, d, h.stream.?, &h.k.?, c, &sh, .{ .load_mtp = use_mtp });

    h.be_impl = try family.backend.CudaBackend.init(
        gpa,
        d,
        h.ctx.?,
        h.stream.?,
        &h.model.?,
        &h.k.?,
        streams,
        @intCast(capacity),
        use_mtp,
        use_graphs,
    );
    const m = h.be_impl.?;
    const boot_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e6;
    const total_vram = h.model.?.total_vram_bytes + m.state.total_bytes + m.scratch.total_bytes;
    std.log.info("nemochonk_cuda: ready in {d:.0} ms ({d:.2} GiB VRAM, exact bf16+mxfp4, ctx={d}, mtp={}, graphs={})", .{
        boot_ms,
        @as(f64, @floatFromInt(total_vram)) / GiB,
        capacity,
        use_mtp,
        use_graphs,
    });

    const model_facts = m.facts();
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, if (use_mtp) 3 else 0);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, m.backend(), h.clock.clock());

    const policy = if (use_mtp)
        "Mistral 5 Nano native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + ASCII_32K MTP + CUDA Graphs)"
    else
        "Mistral 5 Nano native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + CUDA Graphs)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = 1024,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !o.drafts,
        .policy = policy,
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

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NemochonkContextLimit => "NemoChonk CUDA: prompt plus reply exceeds configured --context",
        error.ContextFull => "NemoChonk CUDA: sequence length exceeds configured --context",
        error.SnapshotIncompatible => "NemoChonk CUDA: cached prompt state is incompatible with current engine settings",
        else => null,
    };
}
