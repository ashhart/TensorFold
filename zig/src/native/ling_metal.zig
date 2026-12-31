//! Lossless Ling-3.1/3.2/3.3 on Metal through the lane host (BF16, FP8 block-128 + EP=2 TB5 RDMA, TFQ6 packs).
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
        const want_m4 = try family.kernels.wantMetal4(device);
        const k = try family.kernels.Kernels.init(a, device, want_m4);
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
    dspark: ?*family.dspark.Drafter = null,
    drafter_name: ?[]u8 = null,
    wrap: ?lanes.drafted.Drafted = null,
    packed_files: ?mtl.resident.Resident = null, // a TFQ6 pack's mapped files, wired between requests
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
        if (h.dspark) |ds| ds.deinit();
        if (h.drafter_name) |n| h.a.free(n);
        if (h.metal) |m| m.deinit();
        if (h.packed_files) |*r| r.deinit();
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

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "Ling: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "Ling: this native adapter serves the default Metal device only";
    if (o.kv8 or o.prompt_int8) return "Ling: this adapter retains bf16 activations and the exact latent cache";
    if (o.precision) |p| if (p != .full) return "Ling: --precision checkpoint is unsupported; use full";
    if (o.mtp_confidence) |cf| {
        if (o.drafter == null) return "Ling: --mtp-confidence requires --drafter";
        if (!std.math.isFinite(cf) or cf < 0.0 or cf > 1.0) return "Ling: --mtp-confidence must be between 0 and 1";
    }
    if (o.mtp_drafts) |d| {
        if (o.drafter != null) return "Ling: --mtp-drafts cannot be combined with --drafter";
        if (d > family.backend.window - 1) return "Ling: --mtp-drafts must be between 0 and 15";
    }
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off) return "Ling: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "Ling: --loops is for a looped model, not this fixed-layer graph";
    if (o.policy.len != 0) return "Ling: --policy is unsupported";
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

fn validateDrafterConfig(a: A, io: std.Io, draft_dir: []const u8, target: *const family.config.Config, problem: *[]const u8) !void {
    const dcfg_path = try std.fs.path.join(a, &.{ draft_dir, "config.json" });
    defer a.free(dcfg_path);
    const dcfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, dcfg_path, a, .limited(8 << 20)) catch |err| {
        if (err == error.OutOfMemory) return err;
        problem.* = try std.fmt.allocPrint(a, "Ling: could not read drafter config.json at {s} ({s})", .{ dcfg_path, @errorName(err) });
        return err;
    };
    defer a.free(dcfg_bytes);
    if (!family.dspark_config.isDSparkConfig(a, dcfg_bytes)) {
        problem.* = "Ling: only official Ling-3.3 DSpark drafters (LingV3ForCausalLMDSparkMLA) are supported";
        return error.UnsupportedDrafter;
    }
    _ = family.dspark_config.parse(a, dcfg_bytes, target) catch |err| {
        problem.* = switch (err) {
            error.DraftForAnotherTarget => "Ling DSpark: drafter targets a different model geometry",
            else => "Ling DSpark: unsupported drafter config.json",
        };
        return err;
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
    if (c.quant != .bf16 and c.quant != .fp8_block128 and c.quant != .exl3 and c.quant != .fitq2) {
        problem.* = "Ling: this Metal adapter supports BF16, FP8 block-128, EXL3, and FITQ 2.0 checkpoints only";
        return error.UnsupportedQuant;
    }
    const yarn_factor: f64 = o.rope_yarn orelse 1.0;
    if (!std.math.isFinite(yarn_factor) or yarn_factor < 1.0 or yarn_factor > 8.0) {
        problem.* = "Ling: --rope-yarn must be between 1 and 8";
        return error.LingContextLimit;
    }
    const max_cap: i64 = @intFromFloat(@floor(@as(f64, @floatFromInt(c.max_position_embeddings)) * yarn_factor));
    const capacity: i64 = o.context orelse 8192;
    if (capacity < 1 or capacity > max_cap) {
        problem.* = try std.fmt.allocPrint(a, "Ling: --context {d} exceeds window {d} (pass --rope-yarn for extended context)", .{ capacity, max_cap });
        return error.LingContextLimit;
    }
    const use_drafter = o.drafter != null and o.drafts;
    if (use_drafter) try validateDrafterConfig(a, io, o.drafter.?, &c, problem);
    const streams = o.lanes;
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else 2 * GiB;
    var prefill_rows = family.backend.configuredPrefillRows();

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa };
    errdefer Host.close(h);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    h.gpu = try Gpu.init(gpa);
    const gpu = &h.gpu.?;

    var rdma_client: ?*family.rdma_moe.Client = null;
    errdefer if (rdma_client) |rc| rc.deinit();
    var expert_hi: u32 = 0;
    if (o.speed_up) |su_path| {
        if (c.quant != .fp8_block128) {
            problem.* = "Ling: --speed-up EP=2 RDMA requires an FP8 block-128 checkpoint";
            return error.UnsupportedQuant;
        }
        const su_bytes = try std.Io.Dir.cwd().readFileAlloc(io, su_path, a, .limited(64 << 10));
        const rcfg = try family.rdma_moe.parseSpeedUpJson(a, su_bytes);
        if (!family.kernels.validRdmaSplit(c.quant == .fp8_block128, rcfg.expert_split, c.experts)) {
            problem.* = "Ling: --speed-up expert_split must equal num_experts / 2 (<= 512 per rank)";
            return error.BadRdmaConfig;
        }
        var cfg_hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &cfg_hash, .{});
        const ep_meta: family.rdma_moe.EpMeta = .{
            .layers = c.layers,
            .dense_layers = c.dense_layers,
            .hidden = c.hidden,
            .moe_inter = c.moe_inter,
            .experts = c.experts,
            .topk = c.topk,
            .expert_lo = 0,
            .expert_hi = rcfg.expert_split,
            .fp8_path = if (gpu.k.usesFp8Nax()) family.rdma_moe.fp8_path_nax else family.rdma_moe.fp8_path_simd,
            .config_hash = cfg_hash,
        };
        rdma_client = try family.rdma_moe.Client.connect(gpa, rcfg, ep_meta);
        expert_hi = rcfg.expert_split;
        std.log.info("ling: connected EP=2 TB5 RDMA peer {s}:{d} on {s} (Rank 0 experts [0..{d}))", .{ rcfg.peer_ip, rcfg.port, rcfg.device, expert_hi });
    }
    why = .{};
    h.graph = family.graph.Graph.loadExplained(gpa, io, gpu.device, gpu.queue, &gpu.k, o.dir, 0, expert_hi, &why) catch |err| {
        if (why.text().len > 0) problem.* = try a.dupe(u8, why.text());
        return err;
    };
    if (h.graph.?.hasTfq6()) prefill_rows = @min(prefill_rows, family.backend.tfq6_rows);
    if (rdma_client != null) {
        for (h.graph.?.layers) |layer| {
            if (layer.mlp == .moe) {
                switch (layer.mlp.moe.routed) {
                    .fp8 => |fp8| if (fp8.expert_lo != 0 or fp8.expert_hi != expert_hi) {
                        problem.* = "Ling: --speed-up EP=2 RDMA expert range mismatch";
                        return error.BadRdmaConfig;
                    },
                    .bf16, .tfq6, .exl3, .fitq2 => {
                        problem.* = "Ling: --speed-up EP=2 RDMA requires FP8 routed experts on every MoE layer";
                        return error.UnsupportedQuant;
                    },
                }
            }
        }
    }
    h.graph.?.remote_moe = rdma_client;
    rdma_client = null;
    if (o.vision) |vo| {
        h.vision = try LingVision.open(gpa, io, gpu.device, gpu.queue, o.dir, h.graph.?.c.hidden, streams, h.graph.?.c.centeredMrope(), vo, problem);
    }
    const mtp_drafts: u32 = if (use_drafter or !o.drafts)
        0
    else if (h.graph.?.mtp != null)
        (if (o.mtp_drafts) |d| @intCast(d) else family.backend.default_mtp_drafts)
    else if (h.graph.?.hasLlada3SelfSpec())
        (if (o.mtp_drafts) |d| @intCast(d) else h.graph.?.c.llada3_block_size - 1)
    else
        0;
    h.metal = try M.initOpts(gpa, &h.graph.?, gpu.device, gpu.queue, &gpu.k, streams, @intCast(capacity), prefill_rows, false, yarn_factor, mtp_drafts);
    const m = h.metal.?;
    if (h.graph.?.hasTfq6()) {
        var list: std.ArrayList(mtl.Buffer) = .empty;
        defer list.deinit(gpa);
        try h.graph.?.tfq6.buffers(&list, gpa);
        h.packed_files = try mtl.resident.Resident.hold(gpa, io, gpu.device, gpu.queue, list.items, "ling");
        if (h.packed_files) |*r| for (r.sets()) |set| m.addKeepaliveSet(set);
    }
    if (h.vision) |v| m.vision_hook = v.hook();
    var facts = m.facts();
    facts.copy_drafts = o.drafts;
    var active_backend = m.backend();
    if (use_drafter) {
        const draft_dir = o.drafter.?;
        h.drafter_name = try gpa.dupe(u8, o.drafter_name orelse std.fs.path.basename(draft_dir));
        h.dspark = try family.dspark.Drafter.load(gpa, io, m, draft_dir, o.mtp_confidence, problem);
        h.wrap = try lanes.drafted.Drafted.init(gpa, active_backend, h.dspark.?.drafter());
        facts = h.wrap.?.facts(facts);
        active_backend = h.wrap.?.backend();
        std.log.info("ling: external DSpark drafter active ({s}, max_drafts={d})", .{ h.drafter_name.?, facts.drafts });
    } else if (m.hasLlada3SelfSpec()) {
        std.log.info("ling: native LLaDA3 self-spec block diffusion enabled (block={d}, max_drafts={d})", .{ h.graph.?.c.llada3_block_size, m.mtp_drafts });
    } else if (m.hasMtp()) {
        std.log.info("ling: native MTP speculative decoding enabled (max_drafts={d})", .{m.mtp_drafts});
    }

    h.config = try lanes.Config.init(gpa, facts, family.backend.window, family.backend.window - 1);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());
    const name: []const u8 = if (std.mem.eql(u8, o.model_type, "bailing_moe_v3_vl"))
        "bailing_moe_v3_vl"
    else if (std.mem.eql(u8, o.model_type, "llada3_moe_vl"))
        "llada3_moe_vl"
    else if (std.mem.eql(u8, o.model_type, "llada3_moe"))
        "llada3_moe"
    else
        "bailing_hybrid";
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
        .draft_sources = if (use_drafter) .{ .drafter = .{ .kind = "DSpark", .name = h.drafter_name.? } } else .{},
        .policy = if (h.graph.?.hasTfq6()) (if (use_drafter) "Ling TFQ6 Metal+DSpark" else "Ling TFQ6 Metal") else lingPolicy(h.graph.?.backbone_format, h.graph.?.routed_format, h.graph.?.remote_moe != null, use_drafter, m.hasMtp(), h.vision != null, gpu.k.bf16_nax != null, gpu.k.exl3.nax != null),
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };
    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = h, .vtable = &.{ .bytes = Host.snapBytes, .save = Host.snapSave, .restore = Host.snapRestore, .drop = Host.snapDrop, .charged = Host.snapCharge } }, .{ .chunk = prefill_rows, .min_prompt = 256, .warm = .waits, .fork = true, .message_starts = 4, .repeat_min = 1 }, cache);
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.warm_quiet = 150 * std.time.ns_per_ms;
        h.host.?.info_.prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = Host.snapBytes(h, 1) };
    }
    h.warm = m.keepaliveTarget();
    h.host.?.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick, .probe = mtl.keepalive.Target.busy };
    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

const PolicyRow = struct {
    plain: []const u8,
    nax: []const u8,
    exl3_only: []const u8,
    addons: [5][]const u8,
};

fn policyRow(comptime prefix: []const u8, comptime nax: []const u8, comptime exl3_only: []const u8) PolicyRow {
    return .{
        .plain = prefix,
        .nax = nax,
        .exl3_only = exl3_only,
        .addons = .{
            prefix ++ "+Vision",
            prefix ++ "+MTP",
            prefix ++ "+MTP+Vision",
            prefix ++ "+DSpark",
            prefix ++ "+DSpark+Vision",
        },
    };
}

const ling_policy_rdma = [4][]const u8{
    "Ling-3.3 Official FP8 Metal 4 NAX EP=2 RDMA",
    "Ling-3.3 Official FP8 Metal 4 NAX EP=2 RDMA+Vision",
    "Ling-3.3 Official FP8 Metal 4 NAX EP=2 RDMA+DSpark",
    "Ling-3.3 Official FP8 Metal 4 NAX EP=2 RDMA+DSpark+Vision",
};

const ling_policy_rows = struct {
    const lossless = policyRow("Ling Lossless Metal", "Ling Lossless Metal 4 NAX", "Ling Lossless Metal");
    const bf16_fitq2 = policyRow("Ling Metal BF16+FITQ2", "Ling Metal 4 NAX BF16+FITQ2", "Ling Metal BF16+FITQ2");
    const fp8_fitq2 = policyRow("Ling Metal FP8+FITQ2", "Ling Metal 4 NAX FP8+FITQ2", "Ling Metal FP8+FITQ2");
    const bf16_exl3 = policyRow("Ling Metal BF16+EXL3", "Ling Metal 4 NAX BF16+EXL3", "Ling Metal 4 NAX EXL3");
    const fp8_exl3 = policyRow("Ling Metal FP8+EXL3", "Ling Metal 4 NAX FP8+EXL3", "Ling Metal 4 NAX EXL3 (FP8)");
};

fn lingPolicy(
    backbone: family.graph.BackboneFormat,
    routed: family.graph.RoutedFormat,
    has_rdma: bool,
    use_drafter: bool,
    has_mtp: bool,
    has_vision: bool,
    has_bf16_nax: bool,
    has_exl3_nax: bool,
) []const u8 {
    if (has_rdma) {
        const idx: usize = (@as(usize, @intFromBool(use_drafter)) << 1) | @intFromBool(has_vision);
        return ling_policy_rdma[idx];
    }
    const row: PolicyRow = switch (routed) {
        .bf16, .fp8, .tfq6 => ling_policy_rows.lossless,
        .fitq2 => if (backbone == .fp8) ling_policy_rows.fp8_fitq2 else ling_policy_rows.bf16_fitq2,
        .exl3 => if (backbone == .fp8) ling_policy_rows.fp8_exl3 else ling_policy_rows.bf16_exl3,
    };
    const addon: ?usize = if (use_drafter and has_vision) 4 else if (use_drafter) 3 else if (has_mtp and has_vision) 2 else if (has_mtp) 1 else if (has_vision) 0 else null;
    if (addon) |i| return row.addons[i];
    if (routed == .exl3) {
        if (has_bf16_nax and has_exl3_nax) return row.nax;
        return if (has_exl3_nax) row.exl3_only else row.plain;
    }
    return if (has_bf16_nax) row.nax else row.plain;
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.LingContextLimit => "Ling: prompt plus reply exceeds configured --context",
        error.LingSnapshotCapacity => "Ling: cached prompt state exceeds this engine's configured --context",
        error.LingSnapshotPrefix => "Ling: cached prompt state does not match this prompt or engine",
        else => null,
    };
}

test "Metal capabilities: Ling refuses invalid MTP/drafter flags and surfaces drafter config errors" {
    const t = std.testing;
    // --mtp-confidence requires --drafter and valid [0, 1] range.
    try t.expectEqualStrings("Ling: --mtp-confidence requires --drafter", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .mtp_confidence = 0.5 }).?);
    try t.expect(refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_confidence = 0.5 }) == null);
    try t.expect(refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_confidence = 0.0 }) == null);
    try t.expect(refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_confidence = 1.0 }) == null);
    try t.expectEqualStrings("Ling: --mtp-confidence must be between 0 and 1", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_confidence = 1.1 }).?);
    try t.expectEqualStrings("Ling: --mtp-confidence must be between 0 and 1", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_confidence = std.math.nan(f64) }).?);

    // --mtp-drafts cannot be combined with --drafter, and stays in [0, 15] without --drafter.
    try t.expectEqualStrings("Ling: --mtp-drafts cannot be combined with --drafter", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_drafts = 3 }).?);
    try t.expectEqualStrings("Ling: --mtp-drafts cannot be combined with --drafter", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .drafter = "d", .mtp_drafts = 0 }).?);
    try t.expect(refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .mtp_drafts = 3 }) == null);
    try t.expectEqualStrings("Ling: --mtp-drafts must be between 0 and 15", refusal(.{ .dir = "m", .model_type = "bailing_hybrid", .mtp_drafts = 16 }).?);

    // open/inner validates drafter config.json before GPU init and surfaces actual read errors.
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const target_json =
        \\{"model_type":"bailing_hybrid","architectures":["BailingMoeV3ForCausalLM"],"tie_word_embeddings":false,
        \\"num_hidden_layers":72,"hidden_size":4096,"intermediate_size":10240,"eos_token_id":156895,"first_k_dense_replace":4,
        \\"moe_intermediate_size":1280,"moe_shared_expert_intermediate_size":1280,"num_experts_per_tok":8,"num_attention_heads":64,
        \\"num_key_value_heads":64,"q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,
        \\"num_experts":512,"rope_theta":20000000,"rms_norm_eps":1e-6,"head_dim":128,"vocab_size":157184,"moe_router_enable_expert_bias":true,
        \\"routed_scaling_factor":2.5,"n_group":8,"topk_group":4,"score_function":"sigmoid","layer_group_size":8,"short_conv_kernel_size":4,
        \\"gated_attention_proj_granularity_type":"head_wise","no_kda_lora":true,"use_kda_lora":false,"kda_safe_gate":true,"kda_lower_bound":-5,"norm_topk_prob":true}
    ;
    try tmp.dir.createDirPath(io, "target");
    try tmp.dir.createDirPath(io, "bad_non_dspark");
    try tmp.dir.createDirPath(io, "bad_geom");
    try tmp.dir.writeFile(io, .{ .sub_path = "target/config.json", .data = target_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_non_dspark/config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_geom/config.json", .data = "{\"dspark_config\":{\"architectures\":[\"LingV3ForCausalLMDSparkMLA\"],\"hidden_size\":2048,\"num_hidden_layers\":3,\"target_layer_ids\":[55,63,71],\"block_size\":5,\"mask_token_id\":156894,\"markov_rank\":256,\"num_experts\":128,\"num_experts_per_tok\":4}}" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const target_dir = try std.fs.path.join(a, &.{ root, "target" });
    const missing_dir = try std.fs.path.join(a, &.{ root, "no_such_drafter" });
    const non_ds_dir = try std.fs.path.join(a, &.{ root, "bad_non_dspark" });
    const bad_geom_dir = try std.fs.path.join(a, &.{ root, "bad_geom" });

    var why: []const u8 = "";
    try t.expect((try open(a, t.allocator, io, .{ .dir = target_dir, .model_type = "bailing_hybrid", .drafter = missing_dir }, &why)) == null);
    try t.expect(std.mem.indexOf(u8, why, "FileNotFound") != null);

    why = "";
    try t.expect((try open(a, t.allocator, io, .{ .dir = target_dir, .model_type = "bailing_hybrid", .drafter = non_ds_dir }, &why)) == null);
    try t.expectEqualStrings("Ling: only official Ling-3.3 DSpark drafters (LingV3ForCausalLMDSparkMLA) are supported", why);

    why = "";
    try t.expect((try open(a, t.allocator, io, .{ .dir = target_dir, .model_type = "bailing_hybrid", .drafter = bad_geom_dir }, &why)) == null);
    try t.expectEqualStrings("Ling DSpark: drafter targets a different model geometry", why);
}

test "lingPolicy builds labels from backbone x routed format without mislabeling FP8+quant as lossless or BF16" {
    const t = std.testing;
    try t.expectEqualStrings("Ling Lossless Metal 4 NAX", lingPolicy(.bf16, .bf16, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Lossless Metal 4 NAX", lingPolicy(.fp8, .fp8, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Metal 4 NAX BF16+FITQ2", lingPolicy(.bf16, .fitq2, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Metal 4 NAX FP8+FITQ2", lingPolicy(.fp8, .fitq2, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Metal FP8+FITQ2+DSpark+Vision", lingPolicy(.fp8, .fitq2, false, true, false, true, true, false));
    try t.expectEqualStrings("Ling Metal 4 NAX BF16+EXL3", lingPolicy(.bf16, .exl3, false, false, false, false, true, true));
    try t.expectEqualStrings("Ling Metal 4 NAX EXL3", lingPolicy(.bf16, .exl3, false, false, false, false, false, true));
    try t.expectEqualStrings("Ling Metal BF16+EXL3", lingPolicy(.bf16, .exl3, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Metal 4 NAX FP8+EXL3", lingPolicy(.fp8, .exl3, false, false, false, false, true, true));
    try t.expectEqualStrings("Ling Metal 4 NAX EXL3 (FP8)", lingPolicy(.fp8, .exl3, false, false, false, false, false, true));
    try t.expectEqualStrings("Ling Metal FP8+EXL3", lingPolicy(.fp8, .exl3, false, false, false, false, true, false));
    try t.expectEqualStrings("Ling Metal FP8+EXL3+DSpark", lingPolicy(.fp8, .exl3, false, true, false, false, true, true));
    try t.expectEqualStrings("Ling Metal FP8+EXL3+MTP+Vision", lingPolicy(.fp8, .exl3, false, false, true, true, false, false));
    try t.expectEqualStrings("Ling-3.3 Official FP8 Metal 4 NAX EP=2 RDMA+DSpark", lingPolicy(.fp8, .fp8, true, true, false, false, true, false));
}
