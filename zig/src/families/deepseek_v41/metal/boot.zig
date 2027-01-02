//! A release checkpoint folder on this Mac: config, kernels, mapped weights, DSpark, Engram rows; the served model.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const Mode = pipelines.Mode;
const exact_dense = pipelines.exl3.exact_dense;
const round_dense = pipelines.exl3.round_dense;
const model_weights = @import("model_weights.zig");
const dspark = @import("dspark.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const forward = @import("forward.zig");
const round_prof = @import("round_clock_prof.zig");
const serve = @import("serve.zig");
const target_ = @import("target.zig");
const vision = @import("vision.zig");
const vw = @import("vision_weights.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const kv = @import("kv.zig");
const admission = @import("load_admission.zig");
const eng_st = @import("engram_safetensors.zig");
const Config = host.config.Config;
const eh = host.engram_host;
const er = host.engram_rows;
const environment = @import("sys").environment;
const Allocator = std.mem.Allocator;

/// The drafts of a pass after a window that verified the checkpoint's whole block (TF_DSV41_DSPARK_BLOCK's default).
pub const default_block = 7;

/// K slices for unrouted EXL3 projections of 1 to 16 rows when TF_EXL3_ROW_SPLIT_K is unset: the split-K walk.
pub const default_split_k: u32 = 16;

/// The files a boot reads beside the shards: the Engram token map (here or under TF_DSV41_ASSETS).
pub const token_map = "engram-token-map.bin";

pub const Options = struct {
    slots: u32 = 4,
    /// positions a slot holds (null: 262,144, at most the checkpoint's)
    context: ?u64 = null,
    drafts: bool = true,
    /// bytes of kept prompt states (null: auto-sized from working set up to 16 GiB; 0: off)
    cache_bytes: ?u64 = null,
    /// a checkpoint of the release's format at other shapes (TF_DSV41_SMALL=1: the smoke test's tiny model)
    small: bool = false,
    /// TF_DSV41_ROUND_PROF: time each decode round and log a summary
    round_prof: bool = false,
    /// Engram row shards (null: TF_DSV41_ENGRAM_DIR, else the config's engram_table_dir beside the checkpoint)
    engram_dir: ?[]const u8 = null,
    /// prompts a chunk at a time between the other streams' rounds (serve.Options.steps)
    steps: bool = false,
    /// --decode-share (serve.Options.decode_share)
    decode_share: ?f64 = null,
    /// --vision: load the checkpoint's image tower (its tensors read beside the backbone)
    vision: bool = false,
    /// a request's image tokens in all, and its images (--vision-image-tokens, --vision-max-images)
    image_tokens: u32 = 4096,
    max_images: u32 = 4,
    video: ?host.api.VisionOpen = null,
    /// TF_DSV41_POOL_TOKENS: positions every slot shares (null: `context` positions a slot)
    pool_tokens: ?u64 = null,
    /// TF_DSV41_STAGE_LINK: MCDMA stage link descriptor JSON for 3-node disaggregated EXL3 tail (layers 32..39)
    stage_link: ?[]const u8 = null,
    bound: ?*const @import("core").checkpoint_identity.Bound = null,
    nax_turbo: ?bool = null,
};

/// The family's queue: Metal 4 under TF_METAL4=1, or by default when `metal4` holds, else Metal 3; the same kernels.
pub fn openQueue(device: mtl.Device, metal4: bool) !mtl.Queue {
    if (!try environment.read(bool, "TF_METAL4", metal4)) return device.queue();
    if (device.queue4()) |q| {
        std.log.info("dsv41 metal: Metal 4 command queue", .{});
        return q;
    } else |_| std.log.warn("dsv41 metal: TF_METAL4=1 but this Mac has no Metal 4 queue; Metal 3 it is", .{});
    return device.queue();
}

/// Everything a served model borrows, owned here and closed after the model's target and pass.
pub const Boot = struct {
    a: Allocator,
    c: Config,
    device: mtl.Device,
    queue: mtl.Queue,
    p: pipelines.Pipelines,
    w: *model_weights.Model,
    ds: ?dspark.Weights = null,
    tables: rope.Tables,
    s: scratch.Scratch,
    map_bytes: []align(4) u8 = &.{},
    lbuf: [eh.max_layers]u32 = undefined,
    eng: eh.Host = undefined,
    rows: ?*er.Rows = null,
    st_rows: ?*eng_st.SafetensorsRows = null,
    kit: ?vision.Kit = null,
    vw: ?vw.Weights = null,

    /// The checkpoint in `dir` loaded and served by a `serve.Metal` (the caller's `serve_lanes.Served` closes it).
    pub fn open(a: Allocator, io: std.Io, dir: []const u8, o: Options) !*serve.Metal {
        const non_bos_guard = try host.non_bos_guard.parse(environment.rawText("TF_DS_NON_BOS_GUARD"));
        try environment.checkScope(.dsv41, environment.Process{});
        const b = try a.create(Boot);
        errdefer a.destroy(b);
        b.a = a;
        b.ds = null;
        b.map_bytes = &.{};
        b.rows = null;
        b.st_rows = null;
        b.kit = null;
        b.vw = null;
        b.c = try Config.readBound(a, io, dir, o.bound, o.small);
        const c = &b.c;
        try host.non_bos_guard.geometry(non_bos_guard, c.layers, c.experts);
        const tail = o.stage_link != null;
        if (tail) try host.stage_range.validate(c);
        const first_layer: u32 = if (tail) host.stage_range.ranges[2].first else 0;
        const slots: u32 = if (tail) 1 else o.slots;
        if (c.format == .oqh and o.drafts) try admission.checkBlock(c.dspark_block, try environment.read(u32, "TF_DSV41_DSPARK_BLOCK", default_block));
        const blocks = try blocksOf(c.dspark_block);
        c.dspark_block = blocks.wide;
        try admission.checkVision(c, o.vision);
        admission.checkDrafts(c, o.drafts) catch |err| {
            std.log.err("dsv41 metal: DSpark drafts need mtp blocks with targets, routed experts and a block of 1-16;", .{});
            std.log.err("dsv41 metal: this {s} pack does not carry them: serve it with --no-drafts", .{@tagName(c.format)});
            return err;
        };
        const default_ctx: u64 = if (tail) 131072 else 262144;
        const max_ctx: u64 = if (tail) @min(host.stage_range.max_context, c.rope.max_positions) else c.rope.max_positions;
        const context: u32 = @intCast(@min(o.context orelse default_ctx, max_ctx));
        var why: []const u8 = pool.name;
        var why_buf: [320]u8 = undefined;
        const ps = if (tail) null else pool.setting(o.pool_tokens, slots, context, &why, &why_buf) catch |e| {
            std.log.err("dsv41 metal: {s}", .{why});
            return e;
        };
        const limit: u32 = if (ps) |x| x.window else context;
        b.device = try mtl.Device.init();
        errdefer b.device.deinit();
        b.queue = try openQueue(b.device, b.device.hasMetal4());
        errdefer b.queue.deinit();
        const exl3_fast_on = try environment.read(bool, "TF_EXL3_FAST", true);
        const exl3_moe128 = try environment.read(?bool, "TF_EXL3_FAST_MOE128", null);
        const row_split_k = try environment.read(u32, "TF_EXL3_ROW_SPLIT_K", default_split_k);
        const prefill_tensorops: Mode = @fromBackingInt(@intCast(try environment.read(u8, "TF_EXL3_PREFILL_TENSOROPS", 0)));
        const prefill_ozaki = try environment.read(bool, "TF_EXL3_PREFILL_OZAKI", true);
        const exl3_reglean = try environment.read(bool, "TF_DSV41_EXL3_REGLEAN", false);
        const fast_decode_on = try environment.read(bool, "TF_EXL3_FAST_DECODE", true);
        const exl3_exact_on = try environment.read(bool, "TF_DSV41_EXL3_EXACT", false);
        const exl3_round_on = try environment.read(bool, "TF_DSV41_EXL3_ROUND", false);
        if (exl3_exact_on and c.format != .exl3) std.log.warn("dsv41 metal: TF_DSV41_EXL3_EXACT=1 does nothing for a {s} pack", .{@tagName(c.format)});
        if (exl3_round_on and c.format != .exl3) std.log.warn("dsv41 metal: TF_DSV41_EXL3_ROUND=1 does nothing for a {s} pack", .{@tagName(c.format)});
        if (exl3_exact_on and exl3_round_on and c.format == .exl3) {
            std.log.err("dsv41 metal: TF_DSV41_EXL3_EXACT=1 and TF_DSV41_EXL3_ROUND=1 name two different sums: set one of them", .{});
            return error.Exl3ExactWithRound;
        }
        b.p = try pipelines.Pipelines.loadWith(a, b.device, c, .{ .exl3_fast = exl3_fast_on, .exl3_moe128 = exl3_moe128, .split_k = row_split_k, .prefill_tensorops = prefill_tensorops, .prefill_ozaki = prefill_ozaki, .exl3_reglean = exl3_reglean, .fast_decode = fast_decode_on, .exl3_exact = exl3_exact_on, .exl3_round = exl3_round_on, .nax_turbo = o.nax_turbo });
        errdefer b.p.deinit();
        var pack = if (o.bound) |bn| try host.pack.Pack.openBound(a, io, bn) else try host.pack.Pack.open(a, io, dir);
        defer pack.deinit();
        if (c.format == .oqh and o.drafts) {
            if (tail or slots != 1 or context > 4096 or o.small) return error.UnsupportedDraftConfiguration;
            try @import("draft_oqh.zig").checkPack(a, io, dir, o.bound, &pack);
        }
        const has_tfq6 = try @import("weights_tfq6.zig").detectActive(io, dir, c, first_layer, o.bound != null);
        if (has_tfq6) try b.p.enableTfq6(b.device);
        b.w = try model_weights.Model.loadRangeWith(a, io, b.device, b.queue, &pack, c, first_layer, null, has_tfq6);
        errdefer b.w.deinit();
        // TF_DSV41_EXL3_EXACT, TF_DSV41_EXL3_ROUND: the copies are made before the pool is sized, so `fits` counts them
        if (b.p.x3) |*xp| try exact_dense.repackModel(a, b.device, xp, b.w.layers, b.w.top.head_x3, if (b.w.resident) |*r| r.follow() else null, "backbone");
        if (b.p.x3) |*xp| try round_dense.repackModel(a, b.device, xp, b.w.layers, b.w.top.head_x3, if (b.w.resident) |*r| r.follow() else null, .backbone);
        if (ps) |x| try fits(b.device, c, x, slots);
        if (o.drafts and c.mtp_layers > 0) b.ds = try dspark.loadWeights(a, io, b.device, &pack, c);
        errdefer if (b.ds) |*w| w.deinit();
        // the drafter's copies follow its weights, which main also loads after `fits`: that check holds neither
        if (b.ds) |*d| if (b.p.x3) |*xp| try exact_dense.repackModel(a, b.device, xp, d.stages, d.main_proj_x3, null, "drafter");
        if (b.ds) |*d| if (b.p.x3) |*xp| try round_dense.repackModel(a, b.device, xp, d.stages, d.main_proj_x3, null, .drafter);
        if (!tail) try b.loadVision(io, dir, &pack, o);
        errdefer b.closeVision();
        b.tables = try rope.Tables.init(b.device, c, rope.tablePositions(limit, c));
        errdefer b.tables.deinit();
        b.s = try scratch.Scratch.init(b.device, c, limit);
        errdefer b.s.deinit();
        if (has_tfq6) try b.s.initTfq6(b.device, c);
        const kv_reserve = estimatedKvBytes(c, slots, limit, ps);
        const lookup = if (tail) null else try b.engram(io, dir, &pack, o, kv_reserve);
        errdefer b.closeEngram();
        const front: ?*host.front_rpc.Client = if (o.stage_link) |link_path| blk: {
            std.log.info("dsv41 metal: connecting disaggregated MCDMA RoCE front stage via {s}", .{link_path});
            const cl = try host.front_rpc.Client.open(a, io, link_path);
            std.log.info("dsv41 metal: disaggregated MCDMA RoCE front stage connected (tail layers {d}..{d})", .{ first_layer, c.layers - 1 });
            break :blk cl;
        } else null;
        var front_owned = front != null;
        errdefer if (front_owned) if (front) |cl| cl.close();
        const r = b.w.report();
        var seat_buf: [256]u8 = undefined;
        const seats = pool.seatWords(&seat_buf, slots, limit, ps, pool_bufs.bytesPerBlock(c));
        std.log.info("dsv41 metal: layers {d}..{d} ({d} shards, {d} MiB mapped, {d} MiB copied), {s}, DSpark {s}", .{ first_layer, c.layers - 1, r.shards, r.shard_bytes >> 20, r.arena_bytes >> 20, seats, if (b.ds != null) "on" else "off" });
        const replay = try @import("prefill_mode.zig").read();
        const env: target_.Env = .{ .device = b.device, .queue = b.queue, .c = c, .p = &b.p, .tables = &b.tables, .s = &b.s, .model = b.w.view(), .lookup = lookup, .vision = if (b.vw) |*w| .{ .kit = &b.kit.?, .w = w } else null };
        const markov_topk = try environment.read(u32, "TF_DSV41_MARKOV_TOPK", 64);
        // as serve_lanes reads them for a pass with DSpark (the only one with a chain to select beside)
        const trees = o.drafts and b.ds != null and (try host.tree.Settings.fromEnv()).siblings > 0;
        const solo_chunk = try environment.read(u32, "TF_DSV41_CHUNK_SOLO", 0);
        const front_timing = try environment.read(bool, "TF_DSV41_3NODE_TIMING", false);
        const cache_bytes = resolveCacheBytes(tail, o.cache_bytes, b.device.allocated() +| kv_reserve, b.device.maxWorkingSet());
        if (o.bound) |bn| try bn.referenced();
        const served = try serve.Metal.open(a, .{ .env = env, .top = &b.w.top, .dspark = if (b.ds) |*w| w else null, .owner = .{ .ctx = b, .close = close }, .resident = if (b.w.resident) |*wr| wr else null, .images = if (b.vw != null) .{ .io = io, .tokens = o.image_tokens, .count = o.max_images, .video = o.video } else null, .front = front }, .{ .slots = slots, .limit = limit, .drafts = o.drafts, .cache_bytes = cache_bytes, .engram_ram_bytes = if (b.st_rows) |sr| sr.totalRamBytes() else null, .prompt = blk: {
            const pc = defaultPromptChunk(b.p.xnax != null, mtl.ResidencySet.totalRam() orelse 0, limit);
            break :blk .{ .chunk = pc.chunk, .seg = pc.seg, .solo_chunk = solo_chunk, .replay = replay };
        }, .steps = if (tail) false else o.steps, .decode_share = o.decode_share, .gpu_chain = try environment.read(bool, "TF_DSV41_MARKOV_GPU", true), .narrow = blocks.narrow, .round_prof = o.round_prof, .front_timing = front_timing, .pool = ps, .markov_topk = markov_topk, .trees = trees, .identity = try identity(a, io, dir, b.device, b.ds != null, o.bound) });
        front_owned = false;
        return served;
    }

    /// The tower's kernels and weights, and each layer's image routing bias attached to the backbone's layers.
    fn loadVision(b: *Boot, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, o: Options) !void {
        if (!o.vision) return;
        if (!vw.Weights.present(pack)) {
            std.log.err("dsv41 metal: --vision, but {s} has no vision tower (no vision.* tensors)", .{dir});
            return error.NoVisionTower;
        }
        const text = if (o.bound) |bn| try bn.readConfig(b.a) else blk: {
            const path = try std.fs.path.join(b.a, &.{ dir, "config.json" });
            defer b.a.free(path);
            break :blk try std.Io.Dir.cwd().readFileAlloc(io, path, b.a, .limited(64 << 20));
        };
        defer b.a.free(text);
        const cfg = (try vision.Config.parse(b.a, text, b.c.hidden)) orelse vision.Config{ .out_dim = b.c.hidden };
        b.kit = try vision.Kit.load(b.device);
        errdefer b.closeVision();
        b.vw = try vw.Weights.load(b.a, io, b.device, pack, cfg, b.c.layers, b.c.experts);
        for (b.w.layers, b.vw.?.bias_vl) |*l, r| l.gate_bvl = r;
        std.log.info("dsv41 metal: vision tower on ({d} blocks of {d}, patches of {d}, up to {d} tokens an image)", .{ cfg.layers, cfg.dim, cfg.patch, cfg.max_tokens });
    }

    fn closeVision(b: *Boot) void {
        if (b.vw) |*w| w.deinit();
        if (b.kit) |*k| k.deinit();
        b.vw = null;
        b.kit = null;
    }

    /// TF_DSV41_DSPARK_BLOCK's passes: `wide` after a window of the checkpoint's block, else `narrow` (0: all wide).
    pub fn blocksOf(checkpoint: u32) !struct { wide: u32, narrow: u32 } {
        const n = try environment.read(u32, "TF_DSV41_DSPARK_BLOCK", default_block);
        if (n >= pipelines.max_rows) return error.DsparkBlock;
        if (n == 0 or n == checkpoint) return .{ .wide = checkpoint, .narrow = 0 };
        return if (n > checkpoint) .{ .wide = n, .narrow = checkpoint } else .{ .wide = n, .narrow = 0 };
    }

    /// What a stored cost table is specific to: the chip, the config, the weight index and whether DSpark is loaded.
    fn identity(a: Allocator, io: std.Io, dir: []const u8, device: mtl.Device, drafts: bool, bound: ?*const @import("core").checkpoint_identity.Bound) !u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.span(device.name()));
        h.update(&.{@intFromBool(drafts)});
        if (bound) |bn| {
            const cfg_bytes = try bn.readConfig(a);
            defer a.free(cfg_bytes);
            h.update(cfg_bytes);
            if (try bn.readIndex(a)) |idx_bytes| {
                defer a.free(idx_bytes);
                h.update(idx_bytes);
            }
            return h.final() | 1;
        }
        for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |name| {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch continue;
            defer a.free(bytes);
            h.update(bytes);
        }
        return h.final() | 1;
    }

    /// The pool and the slots' own rings beside what the weights hold, against the GPU's working set; refused by name.
    fn fits(device: mtl.Device, c: *const Config, s: pool.Setting, slots: u32) !void {
        const seat = 2 * @as(u64, kv.windowSlots(c)) * c.head_dim * 2 * c.layers + kv.tapBytes(c);
        const need = @as(u64, s.blocks) * pool_bufs.bytesPerBlock(c) + slots * seat;
        var buf: [320]u8 = undefined;
        if (pool.tooLarge(&buf, s.tokens, need, device.allocated(), device.maxWorkingSet())) |why| {
            std.log.err("dsv41 metal: {s}", .{why});
            return error.PoolTooLarge;
        }
    }

    fn estimatedKvBytes(c: *const Config, slots: u32, limit: u32, ps: ?pool.Setting) u64 {
        const seat = 2 * @as(u64, kv.windowSlots(c)) * c.head_dim * 2 * c.layers + kv.tapBytes(c);
        const blocks: u64 = if (ps) |s| s.blocks else @as(u64, slots) * pool.blocksFor(limit);
        return blocks * pool_bufs.bytesPerBlock(c) +| @as(u64, slots) * seat;
    }

    /// Engram hashes and packed or direct safetensors row shards; null without Engram layers.
    fn engram(b: *Boot, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, o: Options, kv_reserve: u64) !?forward.Lookup {
        const c = &b.c;
        if (c.engram_layers.len == 0) return null;
        const plan = try selectEngramSource(b.a, io, dir, pack, c.engram_layers.items(), o.engram_dir, c.engram_table_dir.items());
        defer plan.deinit(b.a);
        const rows_dir: ?[]const u8 = switch (plan) {
            .packed_rows => |d| d,
            .safetensors => null,
        };
        const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
        b.map_bytes = try tokenMapBytes(b.a, io, dir, rows_dir, assets);
        errdefer b.a.free(b.map_bytes);
        b.eng = try eh.Host.load(b.map_bytes, c.engram_heads, c.engram_pad, c.engram_vocab, &b.lbuf);
        switch (plan) {
            .safetensors => {
                const total_ram = mtl.ResidencySet.totalRam() orelse 0;
                const ram = engramRamDefaults(total_ram);
                const scale_budget: usize = ram.scale_budget;
                // the row caches hold a 256th of RAM at most, shared by the layers (520 bytes a slot); no RAM: no cap
                const cache_budget: ?u64 = if (total_ram > 0) total_ram / 256 else null;
                // the first Engram layer's whole table mapped and paged in, only on Macs with the RAM to spare
                const pin_budget = eng_st.resolvePinBudget(total_ram, b.device.allocated(), kv_reserve);
                const cap = try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", ram.cache_slots);
                b.st_rows = try eng_st.SafetensorsRows.open(b.a, pack, b.eng.layer_ids, .{ .cache_slots = cap, .max_ram_scale_bytes = scale_budget, .max_ram_cache_bytes = cache_budget, .max_ram_pin_bytes = pin_budget });
                std.log.info("dsv41 metal: Engram rows streamed directly from safetensors shards ({d} records a layer cached, cache RAM budget {d} MiB a layer, scale RAM budget {d} GiB, first layer pinned: {s})", .{ b.st_rows.?.cacheSlots(), (cache_budget orelse 0) / @as(u64, b.eng.layer_ids.len) >> 20, scale_budget >> 30, if (b.st_rows.?.isPinned(0)) "yes" else "no" });
                return .{ .a = b.a, .host = &b.eng, .source = b.st_rows.?.source(), .stats = &b.st_rows.?.stats };
            },
            .packed_rows => |rd| {
                // Verify packed Engram tables against the release manifest, headers, and sampled rows.
                const full = try environment.read(u32, "TF_DSV41_ENGRAM_VERIFY", 0) == 1;
                const em = host.engram_manifest;
                const ck = em.check(b.a, io, dir, rd, full) catch |e| {
                    switch (e) {
                        error.EngramManifestMissing => std.log.err("dsv41 metal: no {s} beside the Engram tables {s}: run tf-dsv41-engram-pack pack", .{ em.filename, rd }),
                        error.EngramManifestBad => std.log.err("dsv41 metal: the Engram manifest {s}/{s} is missing or unreadable", .{ rd, em.filename }),
                        error.EngramSourceMismatch => std.log.err("dsv41 metal: the release no longer matches the Engram tables in {s}: the shards moved or changed", .{rd}),
                        error.EngramShardCorrupt => std.log.err("dsv41 metal: an Engram table in {s} is corrupt or does not match its manifest", .{rd}),
                        error.EngramSampleMismatch => std.log.err("dsv41 metal: an Engram table in {s} differs from the release shards on a sampled row", .{rd}),
                        else => std.log.err("dsv41 metal: the Engram tables in {s} cannot be verified ({s})", .{ rd, @errorName(e) }),
                    }
                    return e;
                };
                std.log.info("dsv41 metal: Engram tables checked against the release ({d} sampled rows{s})", .{ ck.samples, if (full) " and every byte" else "" });
                const cap = try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", 4194304);
                b.rows = try er.Rows.open(b.a, rd, 0, 1, b.eng.layer_ids, cap);
                std.log.info("dsv41 metal: Engram rows from {s} ({d} records a layer cached)", .{ rd, cap });
                return .{ .a = b.a, .host = &b.eng, .source = b.rows.?.source(), .stats = &b.rows.?.stats };
            },
        }
    }

    fn closeEngram(b: *Boot) void {
        if (b.rows) |r| r.close();
        b.rows = null;
        if (b.st_rows) |r| r.close();
        b.st_rows = null;
        if (b.map_bytes.len > 0) b.a.free(b.map_bytes);
        b.map_bytes = &.{};
    }

    fn close(ctx: *anyopaque) void {
        const b: *Boot = @ptrCast(@alignCast(ctx));
        b.closeEngram();
        b.s.deinit();
        b.tables.deinit();
        if (b.ds) |*w| w.deinit();
        b.closeVision();
        b.w.deinit();
        b.p.deinit();
        round_prof.forget();
        b.queue.deinit();
        b.device.deinit();
        b.a.destroy(b);
    }
};

/// Selected Engram backing source: packed row shards with manifest, or direct checkpoint safetensors fallback.
pub const EngramPlan = union(enum) {
    packed_rows: []u8,
    safetensors: void,

    pub fn deinit(self: EngramPlan, a: Allocator) void {
        switch (self) {
            .packed_rows => |d| a.free(d),
            .safetensors => {},
        }
    }
};

fn manifestPresent(a: Allocator, io: std.Io, rows_dir: []const u8) !bool {
    const mpath = try std.fs.path.join(a, &.{ rows_dir, host.engram_manifest.filename });
    defer a.free(mpath);
    // Inspect the entry itself so a missing symlink target cannot enable safetensors fallback.
    _ = std.Io.Dir.cwd().statFile(io, mpath, .{ .follow_symlinks = false }) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return true,
    };
    return true;
}

/// Resolves packed Engram dir vs safetensors fallback; explicit overrides or present manifests never fall back.
pub fn selectEngramSource(a: Allocator, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, layer_ids: []const u32, option: ?[]const u8, table_dir: []const u8) !EngramPlan {
    if (option) |d| return .{ .packed_rows = try a.dupe(u8, d) };
    if (try environment.path("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"))) |v| {
        return .{ .packed_rows = try a.dupe(u8, v) };
    }
    const cfg_dir: ?[]u8 = if (table_dir.len == 0)
        null
    else if (std.fs.path.isAbsolute(table_dir))
        try a.dupe(u8, table_dir)
    else
        try std.fs.path.join(a, &.{ dir, table_dir });
    errdefer if (cfg_dir) |d| a.free(d);
    if (cfg_dir) |d| if (try manifestPresent(a, io, d)) return .{ .packed_rows = d };
    if (eng_st.hasIndexedEngram(pack, layer_ids)) {
        if (cfg_dir) |d| a.free(d);
        return .safetensors;
    }
    if (cfg_dir) |d| return .{ .packed_rows = d };
    return error.EngramRowsUnset;
}

pub const resolveEngramPlan = selectEngramSource;

/// The row shards' folder: the option, TF_DSV41_ENGRAM_DIR, else the config's path relative to the checkpoint.
fn resolveRowsDir(a: Allocator, dir: []const u8, option: ?[]const u8, table_dir: []const u8) ![]u8 {
    if (option) |d| return a.dupe(u8, d);
    if (try environment.path("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"))) |v| return a.dupe(u8, v);
    if (table_dir.len == 0) return error.EngramRowsUnset;
    if (std.fs.path.isAbsolute(table_dir)) return a.dupe(u8, table_dir);
    return std.fs.path.join(a, &.{ dir, table_dir });
}

/// The Engram token map: under TF_DSV41_ASSETS, beside the checkpoint, else in the Engram rows folder.
pub fn tokenMapBytes(a: Allocator, io: std.Io, dir: []const u8, rows_dir: ?[]const u8, assets: ?[]const u8) ![]align(4) u8 {
    const first = if (assets) |d| try std.fs.path.join(a, &.{ d, token_map }) else try std.fs.path.join(a, &.{ dir, token_map });
    defer a.free(first);
    return std.Io.Dir.cwd().readFileAllocOptions(io, first, a, .limited(1 << 26), .@"4", null) catch |e| {
        if (assets != null or e != error.FileNotFound or rows_dir == null) {
            std.log.err("dsv41 metal: the Engram token map {s} ({t}): put it beside the checkpoint or under TF_DSV41_ASSETS or TF_DSV41_ENGRAM_DIR", .{ first, e });
            return error.EngramTokenMap;
        }
        const second = try std.fs.path.join(a, &.{ rows_dir.?, token_map });
        defer a.free(second);
        return std.Io.Dir.cwd().readFileAllocOptions(io, second, a, .limited(1 << 26), .@"4", null) catch |e2| {
            std.log.err("dsv41 metal: the Engram token map is in neither {s} nor {s} ({t}, {t}): put it beside the checkpoint or under TF_DSV41_ASSETS or TF_DSV41_ENGRAM_DIR", .{ first, rows_dir.?, e, e2 });
            return error.EngramTokenMap;
        };
    };
}

const TestEnv = struct {
    name: [*:0]const u8,
    saved: ?[:0]u8,

    fn save(name: [*:0]const u8, current: ?[:0]const u8) !TestEnv {
        return .{ .name = name, .saved = if (current) |v|
            try std.testing.allocator.dupeSentinel(u8, v, 0)
        else
            null };
    }

    fn restore(self: TestEnv) void {
        const env = @import("sys").env;
        const rc = if (self.saved) |v| env.setenv(self.name, v.ptr, 1) else env.unsetenv(self.name);
        std.debug.assert(rc == 0);
        if (self.saved) |v| std.testing.allocator.free(v);
    }
};

fn tokenMapFromRows() !void {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const env = @import("sys").env;
    const assets_before = try TestEnv.save("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    defer assets_before.restore();
    const rows_before = try TestEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer rows_before.restore();
    var checkpoint = t.tmpDir(.{});
    defer checkpoint.cleanup();
    var rows = t.tmpDir(.{});
    defer rows.cleanup();
    const ck_dir = try checkpoint.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    const rows_dir = try rows.dir.realPathFileAlloc(io, ".", a);
    defer a.free(rows_dir);
    const map_abs = try std.fs.path.join(a, &.{ rows_dir, token_map });
    defer a.free(map_abs);
    const written = "DSENGR01-test-token-map";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = map_abs, .data = written });
    try t.expectEqual(@as(c_int, 0), env.unsetenv("TF_DSV41_ASSETS"));
    var rows_buf: [std.fs.max_path_bytes]u8 = undefined;
    try t.expect(rows_dir.len < rows_buf.len);
    @memcpy(rows_buf[0..rows_dir.len], rows_dir);
    rows_buf[rows_dir.len] = 0;
    const rows_z: [:0]const u8 = rows_buf[0..rows_dir.len :0];
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_DSV41_ENGRAM_DIR", rows_z.ptr, 1));
    const resolved = try resolveRowsDir(a, ck_dir, null, "");
    defer a.free(resolved);
    try t.expectEqualStrings(rows_dir, resolved);
    const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    try t.expect(assets == null);
    const bytes = try tokenMapBytes(a, io, ck_dir, resolved, assets);
    defer a.free(bytes);
    try t.expectEqualStrings(written, bytes);
}

test "engram map (TF_DSV41_ENGRAM_DIR) alone resolves the map and restores both variables" {
    const sys = @import("sys");
    const assets_before = try TestEnv.save("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    defer assets_before.restore();
    const rows_before = try TestEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer rows_before.restore();
    const values = [_]?[:0]const u8{ null, "", "original-directory" };
    for (values) |assets| for (values) |rows| {
        inline for (.{ .{ "TF_DSV41_ASSETS", assets }, .{ "TF_DSV41_ENGRAM_DIR", rows } }) |entry| {
            const rc = if (entry[1]) |v| sys.env.setenv(entry[0], v.ptr, 1) else sys.env.unsetenv(entry[0]);
            try std.testing.expectEqual(@as(c_int, 0), rc);
        }
        try tokenMapFromRows();
        try std.testing.expectEqualDeep(assets, environment.Process.get(.{}, "TF_DSV41_ASSETS"));
        try std.testing.expectEqualDeep(rows, environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    };
}

/// Engram safetensors defaults by RAM: 8 GiB of scales preloaded from 192 GiB, and each layer's row cache slots.
pub fn engramRamDefaults(total_ram: u64) struct { scale_budget: usize, cache_slots: u32 } {
    const gib: u64 = 1 << 30;
    if (total_ram >= 384 * gib) return .{ .scale_budget = 8 << 30, .cache_slots = 16_777_216 };
    if (total_ram >= 192 * gib) return .{ .scale_budget = 8 << 30, .cache_slots = 8_388_608 };
    return .{ .scale_budget = 0, .cache_slots = 4_194_304 };
}

test "dsv41 metal Engram RAM defaults: scales preload from 192 GiB, row slots by RAM within the cache's clamp" {
    const gib: u64 = 1 << 30;
    for ([_]u64{ 0, 64 * gib, 191 * gib, 192 * gib, 256 * gib, 383 * gib, 384 * gib, 512 * gib }, [_]u64{ 0, 0, 0, 8, 8, 8, 8, 8 }, [_]u32{
        4_194_304, 4_194_304, 4_194_304, 8_388_608, 8_388_608, 8_388_608, 16_777_216, 16_777_216,
    }) |ram, scales_gib, slots| {
        const d = engramRamDefaults(ram);
        try std.testing.expectEqual(scales_gib * gib, d.scale_budget);
        try std.testing.expectEqual(slots, d.cache_slots);
        try std.testing.expect(d.cache_slots <= eng_st.max_cache_slots and std.math.isPowerOfTwo(d.cache_slots));
    }
}

pub const default_cache_min: u64 = 4 << 30;
pub const default_cache_max: u64 = 16 << 30;
/// From a 440 GiB working set the auto-sized prompt cache may reach 32 GiB.
pub const large_cache_max: u64 = 32 << 30;
pub const cache_margin: u64 = 2 << 30;

/// Prompt-cache budget: tails hold 0, explicit values pass through, null auto-sizes safely.
pub fn resolveCacheBytes(tail: bool, asked: ?u64, used: u64, working_set: u64) u64 {
    if (tail) return 0;
    if (asked) |bytes| return bytes;
    if (working_set == 0) return default_cache_min;
    const room = working_set -| used -| cache_margin;
    if (room == 0) return 0;
    const cap_max: u64 = if (working_set >= 440 << 30) large_cache_max else default_cache_max;
    return @min(room, @min(cap_max, @max(default_cache_min, room / 2)));
}

test "dsv41 metal prompt cache: default auto-sizes safely from working set, 0 and tails opt out" {
    const gib: u64 = 1 << 30;
    // Large Mac (384 GiB working set, 210 GiB used): auto-sized cap reaches 16 GiB.
    try std.testing.expectEqual(16 * gib, resolveCacheBytes(false, null, 210 * gib, 384 * gib));
    // 440 GiB working set and up: 32 GiB at most (half the room below it); 439 GiB keeps 16 GiB.
    try std.testing.expectEqual(32 * gib, resolveCacheBytes(false, null, 210 * gib, 440 * gib));
    try std.testing.expectEqual(16 * gib, resolveCacheBytes(false, null, 210 * gib, 439 * gib));
    try std.testing.expectEqual(20 * gib, resolveCacheBytes(false, null, 398 * gib, 440 * gib));
    try std.testing.expectEqual(32 * gib, resolveCacheBytes(false, null, 210 * gib, 512 * gib));
    // Mid Mac (230 GiB working set, 210 GiB used -> 18 GiB room): half room = 9 GiB.
    try std.testing.expectEqual(9 * gib, resolveCacheBytes(false, null, 210 * gib, 230 * gib));
    // Tight Mac (230 GiB working set, 226 GiB used -> 2 GiB room): clamps to 2 GiB instead of hardcoding 4 GiB.
    try std.testing.expectEqual(2 * gib, resolveCacheBytes(false, null, 226 * gib, 230 * gib));
    // Full Mac (no room past margin): clamps safely to 0 without OOM.
    try std.testing.expectEqual(@as(u64, 0), resolveCacheBytes(false, null, 229 * gib, 230 * gib));
    // Unknown working set (0): conservative 4 GiB default.
    try std.testing.expectEqual(4 * gib, resolveCacheBytes(false, null, 0, 0));
    // Explicit 0 opts out; explicit positive budget passes through; disaggregated tail stays 0.
    try std.testing.expectEqual(@as(u64, 0), resolveCacheBytes(false, 0, 210 * gib, 384 * gib));
    try std.testing.expectEqual(24 * gib, resolveCacheBytes(false, 24 * gib, 210 * gib, 384 * gib));
    try std.testing.expectEqual(@as(u64, 0), resolveCacheBytes(true, null, 50 * gib, 384 * gib));
    try std.testing.expectEqual(@as(u64, 0), resolveCacheBytes(true, 8 * gib, 50 * gib, 384 * gib));
}

/// Prompt chunk and Engram segment policy: 8192 rows on 384+ GiB NAX Macs if the limit allows, else 4096; seg 30.
pub fn defaultPromptChunk(has_xnax: bool, total_ram: u64, limit: u32) struct { chunk: u32, seg: u32 } {
    // #11577: 805796615's chunks and first runs, since the prompt kernels pick their tiles by row count
    if (has_xnax and total_ram >= 384 << 30 and limit >= 8192) return .{ .chunk = 8192, .seg = 30 };
    return .{ .chunk = 4096, .seg = 30 };
}

test "dsv41 metal prompt chunk: 805796615's 8192 on 384+ GiB NAX Macs, 4096 otherwise, seg 30 always" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u32, 8192), defaultPromptChunk(true, 512 * gib, 262144).chunk);
    try std.testing.expectEqual(@as(u32, 30), defaultPromptChunk(true, 512 * gib, 16384).seg);
    try std.testing.expectEqual(@as(u32, 8192), defaultPromptChunk(true, 384 * gib, 8192).chunk);
    try std.testing.expectEqual(@as(u32, 30), defaultPromptChunk(true, 384 * gib, 8192).seg);
    try std.testing.expectEqual(@as(u32, 4096), defaultPromptChunk(true, 384 * gib, 4096).chunk);
    try std.testing.expectEqual(@as(u32, 30), defaultPromptChunk(true, 256 * gib, 262144).seg);
    try std.testing.expectEqual(@as(u32, 4096), defaultPromptChunk(false, 512 * gib, 262144).chunk);
}
