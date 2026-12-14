//! incoai's DFlash2 drafter for Inkling 2 Mini (SGLang's DFlash2DraftModel): 8-row blocks over the target's taps.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const ck = @import("../../../core/checkpoint_metal.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");
const df2_fuse = @import("dflash2_fuse.zig");
const df2_tree = @import("../dflash2_tree.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = @import("state.zig").Ref;

const dfl = @import("dflash2_load.zig");
const dfa = @import("dflash2_absorb.zig");
const dfe = @import("dflash2_encode.zig");
const dfd = @import("dflash2_direct.zig");
pub const Config = dfl.Config;
pub const max_block = dfl.max_block;
const absorb_rows = dfl.absorb_rows;
const B = dfl.B;
const b = dfl.b;
const bo = dfl.bo;
const t = dfl.t;
const A = dfl.A;
const batch = dfl.batch;
const Conv = dfl.Conv;
const Layer = dfl.Layer;
const Weights = dfl.Weights;

/// One stream's context: each layer's keys and values for the last positions, a ring of Config.ring() slots.
pub const Lane = struct {
    k: [8]mtl.Buffer,
    v: [8]mtl.Buffer,
    end: u64 = 0, // context rows absorbed: positions [from, end)
    from: u64 = 0, // the first position held (a resumed prompt state's drafter context is not kept)
    held: [max_block]u32 = @splat(0),
    held_len: u32 = 0,
    /// TF_INK_DF2_CHANCES / TF_INK_DF2_FLOOR: each held draft's own chance (its share of its row's top-32 softmax).
    conf: [max_block]f32 = @splat(0),
    conf_len: u32 = 0,
    /// In-flight GPU seq slot under TF_INK_DF2_FUSE_CB (null when materialized into `held`).
    gpu_slot: ?u32 = null,
    gpu_depth: u32 = 0,
    gpu_pending: u32 = 0,
    calib: df2_tree.Calib = .{},
    tree_len: u32 = 0,
    tree_tokens: [df2_tree.max_width - 1]u32 = @splat(0),
    tree_parents: [df2_tree.max_width - 1]i32 = @splat(-1),
    tree_depths: [df2_tree.max_width - 1]u8 = @splat(0),
    tree_q: [df2_tree.max_width - 1]f32 = @splat(0),
    tree_p: [df2_tree.max_width - 1]f64 = @splat(0),
};

/// Reference to a stream's drafted tokens in the drafter seq buffer for GPU-to-GPU verify blits.
pub const GpuHeld = struct { buf: mtl.Buffer, off: usize, depth: u32, pending: u32 };

pub const HeldSlot = struct { lane: *Lane, slot: u32, depth: u32, pass_row: usize, tree_want: u32 = 0, pos0: u32 = 0, sampling: ?lanes.Sampling = null };

pub const names = [_][:0]const u8{ "df_embed", "df_embed_fp8", "df_embed_quant", "df_norm", "df_norm16", "df_prep", "df_conv", "df_silu", "df_topk", "df_walk", "df_walk_sample", "df_walk_quant", "df_draft_vec", "df_merge_vec", "df_prep_batch", "df_draft_vec_batch", "df_merge_vec_batch", "df_topk_shard", "df_topk_merge", "df_edges", "df_edges_quant" };
pub const Kernel = enum { embed, embed_fp8, embed_quant, norm, norm16, prep, conv, silu, topk, walk, walk_sample, walk_quant, draft_vec, merge_vec, prep_batch, draft_vec_batch, merge_vec_batch, topk_shard, topk_merge, edges, edges_quant };

/// The drafter's scratch, fields in init's order.
pub const fields = [_][]const u8{ "ids", "resid", "x", "xc", "dyn", "qkv", "q", "attn", "y", "yc", "gu", "act", "logits", "pm", "pl", "po", "tv", "ti", "tv2", "ti2", "uv", "ui", "hid", "seq", "probs", "fcx", "hctx", "kv" };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    config: Config,
    checkpoint: ck.Checkpoint,
    w: Weights,
    owned: std.ArrayList(mtl.Buffer) = .empty, // fused weight copies
    phase: @import("rope_freq").phase.device.MetalTable(mtl) = .{},
    pipes: [names.len]mtl.Pipeline,
    lanes: std.AutoHashMapUnmanaged(*Stream, *Lane) = .empty,
    step_ms: f64 = 0,
    vocab: u32, // the head's valid rows (the target's unpadded vocab; padded logits above it never top-k)
    /// Absorb's last command buffer, committed without a wait: settled before the next pass reads what it wrote.
    pending: ?mtl.CommandBuffer = null,
    /// TF_INK_DF2_TRIM, read once at load.
    trim: bool = false,
    /// TF_INK_DF2_FROM_CLAMP, read once at load.
    from_clamp: bool = false,
    /// TF_INK_DF2_CHANCES=1.
    chances: bool = false,
    floor: ?f64 = null,
    /// TF_INK_DF2_CONF_LOG: a line a verified draft (its chance, whether the target agreed), for calibration.
    conf_log: bool = false,
    /// TF_INK_DF2_ONE_CB, read once at load: 1 queues a hold's command buffer before waiting on the absorb ahead of it.
    one_cb: bool = false,
    /// Leaves holds async on GPU for verify to consume without a host wait.
    fuse_cb: bool = false,
    /// Absorbs prompt_len - 1 directly at the end of prefill.
    prefill_warm: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,
    hold_cb: ?mtl.CommandBuffer = null,
    hold_ahead: ?mtl.CommandBuffer = null,
    hold_slots: [batch.max_slots]HeldSlot = undefined,
    hold_count: usize = 0,
    hold_has_conf: bool = false,
    batch_attend: bool = false,
    fast_topk: bool = false,
    q8: ?df2_q8.Store = null,
    q8_head: ?df2_q8.Head = null,
    fuse_ops: ?df2_fuse.State = null,
    tree_enabled: bool = false,
    tree_budget: u32 = df2_tree.default_budget,
    tree_slope: f32 = df2_tree.default_slope,
    gumbel_couple: bool = df2_tree.default_gumbel_couple,
    gumbel_alpha: f32 = df2_tree.default_gumbel_alpha,
    /// TF_INK_DF2_VOCAB=<file of sorted little-endian u32 token ids>, read once at load.
    short: ?ck.Tensor = null,
    short_map: ?mtl.Buffer = null,
    s: [fields.len]mtl.Buffer = undefined,

    pub const LaneType = Lane;

    /// The drafter directory `dir` holds a DFlash2 checkpoint: its config.json parses as one.
    pub fn detect(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
        const c = Config.read(gpa, io, dir) catch return false;
        return c != null;
    }

    pub fn phasePrep(d: *const Drafter, e: mtl.ComputeEncoder, args: anytype, bufs: []const B, grid: [3]usize, group: [3]usize) void {
        d.phase.bind(e, d.s[0]);
        glue(e, d.pipe(.prep), args, bufs, grid, group);
    }
    pub const init = dfl.init;
    pub const initWith = dfl.initWith;
    pub const Blk = struct { lane: *const Lane, pending: u32, anchor: u64, depth: u32, tree: bool = false, sampling: ?lanes.Sampling = null };
    pub fn dropOwned(d: *Drafter, target_buf: mtl.Buffer) void {
        for (d.owned.items, 0..) |x, i| {
            if (x.id == target_buf.id) {
                d.owned.swapRemove(i).deinit();
                return;
            }
        }
    }

    pub fn deinit(d: *Drafter) void {
        d.settleAll() catch {}; // an absorb or hold in flight uses the lanes freed below
        var it = d.lanes.valueIterator();
        while (it.next()) |l| d.dropLane(l.*);
        d.dropPhase();
        d.lanes.deinit(d.gpa);
        if (d.fuse_ops) |*fo| fo.deinit();
        if (d.q8_head) |*qh| qh.deinit();
        if (d.q8) |*q| q.deinit();
        for (d.s) |x| x.deinit();
        for (d.pipes) |p| p.deinit();
        if (d.short_map) |x| x.deinit();
        for (d.owned.items) |x| x.deinit();
        d.owned.deinit(d.gpa);
        d.checkpoint.deinit();
        d.gpa.destroy(d);
    }

    pub const loadShortlist = dfd.loadShortlist;
    pub const scratchBuf = dfd.scratchBuf;
    pub const projectDense = dfd.projectDense;
    pub const projectSlotFallback = dfd.projectSlotFallback;
    pub const headTop = dfd.headTop;
    pub const finishHeadTop = dfd.finishHeadTop;
    pub const finishHeadTopConcurrent = dfd.finishHeadTopConcurrent;
    pub fn at(x: mtl.Buffer, off: usize) Ref {
        return .{ .buf = x, .off = off };
    }

    pub fn buf(d: *const Drafter, comptime f: []const u8) mtl.Buffer {
        inline for (fields, 0..) |n, i| if (comptime std.mem.eql(u8, n, f)) return d.s[i];
        @compileError("no drafter buffer " ++ f);
    }

    pub fn pipe(d: *const Drafter, k: Kernel) mtl.Pipeline {
        return d.pipes[@backingInt(k)];
    }

    /// Device bytes one stream's context takes.
    pub fn laneBytes(d: *const Drafter) usize {
        const c = &d.config;
        return @as(usize, c.layers) * 2 * c.ring() * c.kv_heads * 128 * 2;
    }

    /// The checkpoint's and fused weights' resident bytes plus the shared scratch.
    pub fn fixedBytes(d: *const Drafter) u64 {
        var total: u64 = @intCast(d.checkpoint.residentBytes());
        total += d.phase.bytes();
        for (d.owned.items) |x| total += x.length();
        for (d.s) |x| total += x.length();
        if (d.q8) |*q| total += q.ownedBytes();
        if (d.q8_head) |*qh| total += qh.ownedBytes();
        if (d.fuse_ops) |*fo| total += fo.ownedBytes();
        return total;
    }

    /// The rings are fixed by the drafter's own window: stream bytes do not grow with the target's context.
    pub fn streamBytes(d: *const Drafter, capacity: usize) u64 {
        _ = capacity;
        return @intCast(d.laneBytes());
    }
    pub fn tokenBytes() u64 {
        return 0;
    }
    pub const ring_slack = 0;
    pub fn scoreBytes(capacity: usize) u64 {
        _ = capacity;
        return 0;
    }

    /// The rings are the drafter's own window: nothing per the target's context to allocate here.
    pub fn setContext(d: *Drafter, window: u32) !void {
        _ = d;
        _ = window;
    }

    pub fn setResident(d: *Drafter, hook: ?mtl.ResidencySet.Follow) void {
        if (d.follow) |f| {
            if (d.phase.buffer) |x| f.leave(f.ctx, x);
            var it = d.lanes.valueIterator();
            while (it.next()) |l| applyLaneResident(l.*, d.config.layers, f, false);
        }
        d.follow = hook;
        if (hook) |f| {
            if (d.phase.buffer) |x| f.join(f.ctx, x);
            var it = d.lanes.valueIterator();
            while (it.next()) |l| applyLaneResident(l.*, d.config.layers, f, true);
        }
    }

    pub fn applyLaneResident(l: *const Lane, layers: usize, hook: mtl.ResidencySet.Follow, joining: bool) void {
        for (0..layers) |i| {
            if (joining) {
                hook.join(hook.ctx, l.k[i]);
                hook.join(hook.ctx, l.v[i]);
            } else {
                hook.leave(hook.ctx, l.k[i]);
                hook.leave(hook.ctx, l.v[i]);
            }
        }
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        const plain: *const dr.Drafter.VTable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn };
        const chanced: *const dr.Drafter.VTable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .chances = chancesFn };
        const treed: *const dr.Drafter.VTable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .tree = treeFn, .chances = chancesFn };
        const vt = if (d.tree_enabled) treed else if (d.chances) chanced else plain;
        return .{ .ptr = d, .vtable = vt };
    }

    /// A restored stream absorbs its suffix again: the lane's ring refills past the restore point on its own.
    pub fn resetLane(d: *Drafter, stream: *Stream) void {
        if (d.lanes.get(stream)) |l| {
            if (l.gpu_slot != null or d.pending != null) d.settleAll() catch {};
            l.from = 0;
            l.end = 0;
            l.held_len = 0;
            l.gpu_slot = null;
            l.tree_len = 0;
            l.calib = df2_tree.Calib.init(d.tree_slope);
        }
    }

    pub fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn tapsFn(ptr: *anyopaque) []const u32 {
        return &cast(ptr).config.taps;
    }

    pub fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const tree_nodes: u32 = if (d.tree_enabled) d.tree_budget - 1 else 0;
        const shared_cap: u32 = if (d.tree_enabled) d.config.block - 1 else 0;
        return .{ .depth = d.config.block - 1, .step_ms = d.step_ms, .plain_guard = true, .batched = true, .stream_bytes = d.laneBytes(), .tree_nodes = tree_nodes, .shared_cap = shared_cap, .chances = d.chances or d.tree_enabled, .confidence_floor = d.floor, .prefill_warm_last_row = d.prefill_warm };
    }

    pub fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const d = cast(ptr);
        const l = d.lanes.get(s) orelse return null;
        // Tree holds finish synchronously in holdFn; keep async multi-stream holds unstalled.
        if (l.tree_len == 0) return null;
        const n: usize = l.tree_len;
        const toks = try gpa.dupe(u32, l.tree_tokens[0..n]);
        errdefer gpa.free(toks);
        const pars = try gpa.dupe(i32, l.tree_parents[0..n]);
        return .{ .count = @intCast(n), .tokens = toks, .parents = pars };
    }

    /// Each held draft's chance that it and every draft before it land: calibrated tree score or chain product.
    pub fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const l = d.lanes.get(s) orelse return false;
        if (l.tree_len > 0) {
            const floor = d.floor orelse 0.0;
            for (out, 0..) |*o, j| o.* = if (j < l.tree_len) @max(l.tree_p[j], floor) else 0.0;
            return true;
        }
        // Non-tree multi-stream rounds use normal rates without stalling async fuse_cb holds.
        if (!d.chances) return false;
        try d.settleHold();
        var run: f64 = 1;
        for (out, 0..) |*o, j| {
            run *= if (j < l.conf_len) @as(f64, l.conf[j]) else 0.5;
            o.* = run;
        }
        return true;
    }

    pub fn newLane(d: *Drafter) !*Lane {
        const l = try d.gpa.create(Lane);
        errdefer d.gpa.destroy(l);
        l.* = .{ .k = undefined, .v = undefined, .calib = df2_tree.Calib.init(d.tree_slope) };
        const bytes = @as(usize, d.config.ring()) * d.config.kv_heads * 128 * 2;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        for (0..d.config.layers) |i| {
            l.k[i] = try d.target.device.buffer(bytes, mtl.ResourceOptions.private);
            l.v[i] = d.target.device.buffer(bytes, mtl.ResourceOptions.private) catch |e| {
                l.k[i].deinit();
                return e;
            };
            made += 1;
        }
        if (d.follow) |f| applyLaneResident(l, d.config.layers, f, true);
        return l;
    }

    pub fn dropLane(d: *Drafter, l: *Lane) void {
        if (d.follow) |f| applyLaneResident(l, d.config.layers, f, false);
        for (0..d.config.layers) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        }
        d.gpa.destroy(l);
    }

    /// The loaded drafter's one phase table, shared by every stream: leaves the residency set, then frees, at teardown.
    pub fn dropPhase(d: *Drafter) void {
        if (d.follow) |f| if (d.phase.buffer) |x| f.leave(f.ctx, x);
        d.phase.deinit();
    }

    pub fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes.contains(s)) return error.DraftStreamOpen;
        const l = try d.newLane();
        errdefer d.dropLane(l);
        try d.lanes.put(d.gpa, s, l);
    }

    pub fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        if (!d.lanes.contains(s)) return;
        d.settleAll() catch {};
        if (d.lanes.fetchRemove(s)) |e| d.dropLane(e.value);
    }

    pub fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        try d.settleHold();
        for (streams, out) |s, o| {
            const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    /// GPU-buffer view of `s`'s in-flight drafted tokens, or null when already materialized in host RAM.
    pub fn gpuHeld(d: *const Drafter, s: *Stream) ?GpuHeld {
        const l = d.lanes.get(s) orelse return null;
        const slot = l.gpu_slot orelse return null;
        return .{ .buf = d.buf("seq"), .off = plan.heldDraftsByteOffset(slot), .depth = l.gpu_depth, .pending = l.gpu_pending };
    }

    /// Copies already-materialized host drafts for `s` without settling unrelated GPU-held lanes.
    pub fn copyHeld(d: *Drafter, s: *Stream, out: []u32) !void {
        const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
        if (l.gpu_slot != null) try d.settleHold();
        if (out.len > l.held_len) return error.DraftHeldFewer;
        @memcpy(out, l.held[0..out.len]);
    }

    /// Materializes any in-flight GPU hold after a subsequent command buffer on the same queue has waited.
    pub fn finishGpuHold(d: *Drafter) !void {
        try d.settleHold();
    }

    /// Waits for any in-flight absorb and hold command buffers.
    pub fn settleAll(d: *Drafter) !void {
        try d.settleHold();
        try d.settle();
    }

    pub fn glue(e: mtl.ComputeEncoder, p: mtl.Pipeline, args: anytype, bufs: []const B, grid: [3]usize, group: [3]usize) void {
        e.setPipeline(p);
        for (bufs, 0..) |r, slot| if (r.args) e.setValue(args, slot) else e.setBuffer(r.buf, r.off, slot);
        e.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
    }

    pub fn threads(e: mtl.ComputeEncoder, p: mtl.Pipeline, args: anytype, bufs: []const B, grid: [3]usize) void {
        e.setPipeline(p);
        for (bufs, 0..) |r, slot| if (r.args) e.setValue(args, slot) else e.setBuffer(r.buf, r.off, slot);
        e.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(256, 1, 1));
    }

    pub fn project(d: *const Drafter, e: mtl.ComputeEncoder, w: ck.Tensor, in: Ref, out: Ref, rows: usize) void {
        fwd.dense(d.target, e, w, in, out, rows);
    }

    pub fn projectSlot(d: *const Drafter, e: mtl.ComputeEncoder, slot: usize, w: ck.Tensor, in: Ref, out: Ref, rows: usize) void {
        if (d.q8) |*q| if (q.project(e, slot, in, out, rows)) return;
        fwd.dense(d.target, e, w, in, out, rows);
    }

    pub const NArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
    pub const PArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32, theta: f32 };
    pub const VArgs = extern struct { rows: u32, pos0: u32, heads: u32, groups: u32, blocks: u32, first: u32, hi: u32, window: u32, ring: u32, scale: f32, from: u32 };
    pub const MArgs = extern struct { rows: u32, pos: u32, heads: u32, groups: u32, topk: u32, scale: f32, sel: u32, all: u32 };
    pub const CArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };

    pub const absorbRows = dfa.absorbRows;
    pub const absorbFn = dfa.absorbFn;
    pub const validateAbsorb = dfa.validateAbsorb;
    pub const observeAbsorbTree = dfa.observeAbsorbTree;
    pub const encodeAbsorbs = dfa.encodeAbsorbs;
    pub const settle = dfa.settle;
    pub const readBackSlots = dfa.readBackSlots;
    pub const settleHold = dfa.settleHold;
    pub const convPrepare = dfe.convPrepare;
    pub const activeSampling = dfe.activeSampling;
    pub const makeGumbelCtx = dfe.makeGumbelCtx;
    pub const wantsTree = dfe.wantsTree;
    pub const maxHoldDepth = dfe.maxHoldDepth;
    pub const treeDraftBudget = dfe.treeDraftBudget;
    pub const encodeEmbedQuant = dfe.encodeEmbedQuant;
    pub const encodeWalkQuantBatch = dfe.encodeWalkQuantBatch;
    pub const encodeEdges = dfe.encodeEdges;
    pub const buildTreesFromPass = dfe.buildTreesFromPass;
    pub const encodeBlocks = dfe.encodeBlocks;
    pub const headTrimmed = dfe.headTrimmed;
    pub const encodeWalkOne = dfe.encodeWalkOne;
    pub const attend = dfe.attend;
    pub const attendWithMerge = dfe.attendWithMerge;
    pub const attendBatch = dfe.attendBatch;
    pub const attendBatchWithMerge = dfe.attendBatchWithMerge;
    pub const holdFn = dfe.holdFn;
    pub const rig = dfd.rig;
    pub const measure = dfd.measure;
    pub const failed = dfd.failed;
};

pub fn now() f64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}
