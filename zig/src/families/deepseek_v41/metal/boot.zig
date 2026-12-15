//! A release checkpoint folder on this Mac: config, kernels, mapped weights, DSpark, Engram rows; the served model.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const model_weights = @import("model_weights.zig");
const dspark = @import("dspark.zig");
const dspark_head = @import("dspark_head.zig");
const q4 = @import("q4_rows.zig");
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

/// The files a boot reads beside the shards: the Engram token map (here or under TF_DSV41_ASSETS).
pub const token_map = "engram-token-map.bin";

pub const Options = struct {
    slots: u32 = 4,
    /// positions a slot holds (null: 262,144, at most the checkpoint's)
    context: ?u64 = null,
    drafts: bool = true,
    cache_bytes: u64 = 4 << 30,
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
    /// TF_DSV41_POOL_TOKENS: positions every slot shares (null: `context` positions a slot)
    pool_tokens: ?u64 = null,
    /// TF_DSV41_STAGE_LINK: MCDMA stage link descriptor JSON for 3-node disaggregated EXL3 tail (layers 32..39)
    stage_link: ?[]const u8 = null,
    bound: ?*const @import("core").checkpoint_identity.Bound = null,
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
    head_fp8_owned: ?dspark_head.Head = null,
    head_q5_buf: ?mtl.Buffer = null,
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
        try environment.checkScope(.dsv41, environment.Process{});
        const b = try a.create(Boot);
        errdefer a.destroy(b);
        b.a = a;
        b.ds = null;
        b.head_fp8_owned = null;
        b.head_q5_buf = null;
        b.map_bytes = &.{};
        b.rows = null;
        b.st_rows = null;
        b.kit = null;
        b.vw = null;
        b.c = try Config.readBound(a, io, dir, o.bound, o.small);
        const c = &b.c;
        const tail = o.stage_link != null;
        if (tail) try host.stage_range.validate(c);
        const first_layer: u32 = if (tail) host.stage_range.ranges[2].first else 0;
        const slots: u32 = if (tail) 1 else o.slots;
        const blocks = try blocksOf(c.dspark_block);
        c.dspark_block = blocks.wide;
        admission.checkDrafts(c, o.drafts) catch |err| {
            std.log.err("dsv41 metal: DSpark drafts run on the release's FP8 blocks only; serve an EXL3 pack with --no-drafts", .{});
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
        const row_split_k = try environment.read(u32, "TF_EXL3_ROW_SPLIT_K", 0);
        const prefill_tensorops = try environment.read(bool, "TF_EXL3_PREFILL_TENSOROPS", false);
        const turbo = try environment.read(bool, "TF_DSV41_TURBO", false);
        b.p = try pipelines.Pipelines.loadWith(a, b.device, c, .{ .exl3_fast = exl3_fast_on, .exl3_moe128 = exl3_moe128, .split_k = row_split_k, .prefill_tensorops = prefill_tensorops, .turbo = turbo });
        errdefer b.p.deinit();
        var pack = if (o.bound) |bn| try host.pack.Pack.openBound(a, io, bn) else try host.pack.Pack.open(a, io, dir);
        defer pack.deinit();
        b.w = try model_weights.Model.loadRange(a, io, b.device, b.queue, &pack, c, first_layer, null);
        errdefer b.w.deinit();
        if (ps) |x| try fits(b.device, c, x, slots);
        if (o.drafts and c.mtp_layers > 0) b.ds = try dspark.loadWeights(a, io, b.device, &pack, c);
        errdefer if (b.ds) |*w| w.deinit();
        errdefer if (b.head_q5_buf) |hb| hb.deinit();
        errdefer if (b.head_fp8_owned) |*h| h.deinit();
        if (try environment.read(bool, "TF_DSV41_HEAD_Q5", false) and b.w.top.head_x3 == null) {
            const lay = q4.layout(.q5, c.hidden, c.vocab);
            const hb = try b.device.buffer(lay.total, mtl.ResourceOptions.shared);
            b.head_q5_buf = hb;
            const h_bf16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, b.w.top.head.buf.contents()[b.w.top.head.off..][0 .. @as(usize, c.vocab) * c.hidden * 2]));
            q4.quantizeBf16(.q5, h_bf16, c.hidden, c.vocab, hb.contents()[0..lay.total]);
            b.w.top.head_fp8 = .{ .w = .{ .buf = hb, .off = 0 }, .s = .{ .buf = hb, .off = 0 }, .k = c.hidden, .n = c.vocab, .fmt = .q5 };
            if (b.w.resident) |*wr| {
                wr.addNow(&.{hb});
            }
            std.log.info("dsv41 metal: TF_DSV41_HEAD_Q5=1, target LM head from a packed Q5 copy ({d} MiB, not exact)", .{lay.total >> 20});
        } else if (try environment.read(bool, "TF_DSV41_HEAD_FP8", false) and b.w.top.head_x3 == null) {
            if (b.ds) |*dw| {
                if (dw.head) |h| {
                    b.w.top.head_fp8 = h.fp8;
                    std.log.info("dsv41 metal: TF_DSV41_HEAD_FP8=1, target LM head from the DSpark FP8 32x32 copy (not exact)", .{});
                }
            } else {
                b.head_fp8_owned = try dspark_head.load(a, io, b.device, &pack, c);
                if (b.head_fp8_owned) |h| {
                    b.w.top.head_fp8 = h.fp8;
                    if (b.w.resident) |*wr| {
                        wr.addNow(&.{h.buf});
                    }
                    std.log.info("dsv41 metal: TF_DSV41_HEAD_FP8=1, target LM head from a resident FP8 32x32 copy (not exact)", .{});
                }
            }
        }
        if (!tail) try b.loadVision(io, dir, &pack, o);
        errdefer b.closeVision();
        b.tables = try rope.Tables.init(b.device, c, limit);
        errdefer b.tables.deinit();
        b.s = try scratch.Scratch.init(b.device, c, limit);
        errdefer b.s.deinit();
        const lookup = if (tail) null else try b.engram(io, dir, &pack, o);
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
        const env: target_.Env = .{ .device = b.device, .queue = b.queue, .c = c, .p = &b.p, .tables = &b.tables, .s = &b.s, .model = b.w.view(), .lookup = lookup, .vision = if (b.vw) |*w| .{ .kit = &b.kit.?, .w = w } else null };
        const markov_topk = try environment.read(u32, "TF_DSV41_MARKOV_TOPK", 64);
        const markov_topk_all = try environment.read(bool, "TF_DSV41_MARKOV_TOPK_ALL", false);
        const head_narrow = try environment.read(u32, "TF_DSV41_DSPARK_HEAD_NARROW", 0);
        const tree_cands = (try environment.read(u32, "TF_DSV41_TREE", 0)) > 0;
        const tree_sib_rows = try environment.read(u32, "TF_DSV41_TREE_ROWS", 4);
        const front_timing = try environment.read(bool, "TF_DSV41_3NODE_TIMING", false);
        if (o.bound) |bn| try bn.referenced();
        const served = try serve.Metal.open(a, .{ .env = env, .top = &b.w.top, .dspark = if (b.ds) |*w| w else null, .owner = .{ .ctx = b, .close = close }, .resident = if (b.w.resident) |*wr| wr else null, .images = if (b.vw != null) .{ .io = io, .tokens = o.image_tokens, .count = o.max_images } else null, .front = front }, .{ .slots = slots, .limit = limit, .drafts = o.drafts, .cache_bytes = if (tail) 0 else o.cache_bytes, .steps = if (tail) false else o.steps, .decode_share = o.decode_share, .gpu_chain = try environment.read(bool, "TF_DSV41_MARKOV_GPU", true), .narrow = blocks.narrow, .round_prof = o.round_prof, .front_timing = front_timing, .pool = ps, .markov_topk = markov_topk, .markov_topk_all = markov_topk_all, .head_narrow = head_narrow, .tree_cands = tree_cands, .tree_sib_rows = tree_sib_rows, .identity = try identity(a, io, dir, b.device, b.ds != null, o.bound) });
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
            break :blk try std.Io.Dir.cwd().readFileAlloc(io, path, b.a, .limited(1 << 24));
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
        const wide: u32 = if (n == 0) checkpoint else n;
        const narrow_env = try environment.read(u32, "TF_DSV41_DSPARK_NARROW", 3);
        const narrow: u32 = if (narrow_env > 0 and narrow_env < wide) narrow_env else if (wide > checkpoint) checkpoint else 0;
        return .{ .wide = wide, .narrow = narrow };
    }

    /// What a stored cost table is specific to: the chip, the config, the weight index and whether DSpark is loaded.
    fn identity(a: Allocator, io: std.Io, dir: []const u8, device: mtl.Device, drafts: bool, bound: ?*const @import("core").checkpoint_identity.Bound) !u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.span(device.name()));
        h.update(&.{@intFromBool(drafts)});
        h.update("tfq6-turbo-v16");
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

    /// The Engram hashes (the canonical token map) and packed or direct safetensors row shards; null without Engram.
    fn engram(b: *Boot, io: std.Io, dir: []const u8, pack: *const host.pack.Pack, o: Options) !?forward.Lookup {
        const c = &b.c;
        if (c.engram_layers.len == 0) return null;
        const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS")) orelse dir;
        const path = try std.fs.path.join(b.a, &.{ assets, token_map });
        defer b.a.free(path);
        b.map_bytes = std.Io.Dir.cwd().readFileAllocOptions(io, path, b.a, .limited(1 << 26), .@"4", null) catch |e| {
            std.log.err("dsv41 metal: the Engram token map {s} ({t}): put it beside the checkpoint or under TF_DSV41_ASSETS", .{ path, e });
            return error.EngramTokenMap;
        };
        errdefer b.a.free(b.map_bytes);
        b.eng = try eh.Host.load(b.map_bytes, c.engram_heads, c.engram_pad, c.engram_vocab, &b.lbuf);
        const rows_dir = b.rowsDir(dir, o) catch |e| switch (e) {
            error.EngramRowsUnset => {
                b.st_rows = try eng_st.SafetensorsRows.open(b.a, pack, b.eng.layer_ids);
                std.log.info("dsv41 metal: Engram rows read directly from safetensors shards (0 extra disk copy, 262k-row cache/layer)", .{});
                return .{ .a = b.a, .host = &b.eng, .source = b.st_rows.?.source(), .stats = &b.st_rows.?.stats };
            },
            else => return e,
        };
        defer b.a.free(rows_dir);
        // a boot that serves Engram layers proves the tables match the release: the manifest, headers, sampled rows
        const full = try environment.read(u32, "TF_DSV41_ENGRAM_VERIFY", 0) == 1;
        const em = host.engram_manifest;
        const ck = em.check(b.a, io, dir, rows_dir, full) catch |e| {
            switch (e) {
                error.EngramManifestMissing => std.log.err("dsv41 metal: no {s} beside the Engram tables {s}: run tf-dsv41-engram-pack pack", .{ em.filename, rows_dir }),
                error.EngramManifestBad => std.log.err("dsv41 metal: the Engram manifest {s}/{s} is missing or unreadable", .{ rows_dir, em.filename }),
                error.EngramSourceMismatch => std.log.err("dsv41 metal: the release no longer matches the Engram tables in {s}: the shards moved or changed", .{rows_dir}),
                error.EngramShardCorrupt => std.log.err("dsv41 metal: an Engram table in {s} is corrupt or does not match its manifest", .{rows_dir}),
                error.EngramSampleMismatch => std.log.err("dsv41 metal: an Engram table in {s} differs from the release shards on a sampled row", .{rows_dir}),
                else => std.log.err("dsv41 metal: the Engram tables in {s} cannot be verified ({s})", .{ rows_dir, @errorName(e) }),
            }
            return e;
        };
        std.log.info("dsv41 metal: Engram tables checked against the release ({d} sampled rows{s})", .{ ck.samples, if (full) " and every byte" else "" });
        const cap = try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", 4194304);
        b.rows = try er.Rows.open(b.a, rows_dir, 0, 1, b.eng.layer_ids, cap);
        std.log.info("dsv41 metal: Engram rows from {s} ({d} records a layer cached)", .{ rows_dir, cap });
        return .{ .a = b.a, .host = &b.eng, .source = b.rows.?.source(), .stats = &b.rows.?.stats };
    }

    /// The row shards' folder: the option, TF_DSV41_ENGRAM_DIR, else engram_table_dir (relative to the checkpoint).
    fn rowsDir(b: *Boot, dir: []const u8, o: Options) ![]u8 {
        if (o.engram_dir) |d| return b.a.dupe(u8, d);
        if (try environment.path("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"))) |v| return b.a.dupe(u8, v);
        const t = b.c.engram_table_dir.items();
        if (t.len == 0) return error.EngramRowsUnset;
        if (std.fs.path.isAbsolute(t)) return b.a.dupe(u8, t);
        return std.fs.path.join(b.a, &.{ dir, t });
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
        if (b.head_fp8_owned) |*h| h.deinit();
        if (b.head_q5_buf) |hb| hb.deinit();
        b.closeVision();
        b.w.deinit();
        b.p.deinit();
        round_prof.forget();
        b.queue.deinit();
        b.device.deinit();
        b.a.destroy(b);
    }
};
