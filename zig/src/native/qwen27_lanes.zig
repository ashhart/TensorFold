//! The 27B's lane core: a stream a runner slot, shared rounds, DFlash2 trees for the first TF_Q27_DRAFT_SLOTS streams.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const be = lanes.backend;
pub const Draft = @import("qwen27_draft.zig").Draft;
const slots = @import("qwen27_slots.zig");
const draft_fns = @import("qwen27_drafts.zig");
const features = @import("qwen27_features.zig");
const backend_fns = @import("qwen27_lane_backend.zig");
const gpu_ring_mod = @import("qwen27_gpu_ring.zig");
const Round = q.round_plan.Round;
const Tree = q.dflash.selector.Tree;
const Ring = q.tap_ring.Ring;
const Context = q.dflash.runtime_model.Context;
const Landing = @import("qwen27_landing.zig").Landing;
const contract = tf.tree_round;
const pair_mod = @import("qwen27_pair.zig");

/// The pair transport's types and seam ABI, in their own unit: the lane backend and the link's adapter share them.
pub const Pair = pair_mod.Pair;
pub const Kind = pair_mod.Kind;
pub const Link = pair_mod.Link;
pub const batch_rows = pair_mod.batch_rows;
pub const pairReduce = pair_mod.pairReduce;
pub const pairBytes = pair_mod.pairBytes;
pub const pairChunk = pair_mod.chunk;
pub const seamBytes = pair_mod.seamBytes;
pub const resumesInPlace = pair_mod.resumesInPlace;
pub const slotResume = pair_mod.slotResume;
pub const measuresFirst = pair_mod.measuresFirst;

/// A window's rows at most: the pending row and a DFlash2 tree.
pub const max_rows = @import("qwen27_window.zig").capacity;
pub fn windowRows(units: bool) !u32 {
    return platform.environment.read(u32, "TF_QWEN27_WINDOW", @import("qwen27_window.zig").rows(units)) catch return error.BadQwenWindow;
}
/// Streams a runner holds at most (the attention plan's).
pub const max_streams = q.attention_plan.max_streams;
const ring = 64;
pub const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
comptime {
    std.debug.assert(@import("qwen27_window.zig").nodes(max_rows, false) <= q.dflash.runtime_model.max_nodes);
    std.debug.assert(max_rows <= contract.max_rows and max_rows <= ring);
    std.debug.assert(max_rows <= q.attention_plan.max_rows and max_rows <= q.attention_plan.path_width);
    std.debug.assert(max_rows <= q.gpu_frame.logit_rows and batch_rows <= q.gpu_frame.max_rows);
}
/// A sampled window's logits rows, drawn by the 2B's draw (top-k candidates, then the shared keyed sampler).
const Rows = @import("qwen27_draws.zig").Rows(tf.qwen35.backend.draw, lanes.Sampling);
pub const Release = @import("qwen27_hooks.zig").Release;
pub const Grow = @import("qwen27_hooks.zig").Grow;
pub const Metal = struct {
    residency: ?mtl.ResidencySet.Follow = null,
    gpa: std.mem.Allocator,
    phase_trace: ?*mtl.phase_trace.Trace = null,
    pass_profile: bool = false,
    timing: bool = false, // costs.measure rounds: the command send and tree commit skip their link words on it
    tensor_units: bool = false, // the device capability used by startup and first-token policy
    runner: *q.decode_round.Runner,
    draft: ?*Draft,
    external: bool = false, // a core drafter in front (lanes.drafted) reads each pass's taps (qwen27_features.zig)
    chunk: usize = 128, // prompt rows a pass
    window: u32 = 16, // the device per-stream verification width
    bound_topk: bool = false, // TF_Q27_PATH_BOUND: a lone unmasked row skips spans that cannot enter its top-k
    copies: bool = false, // lone context copies leave room past a 15-node tree
    nodes: u32 = 15, // a tree's drafts at most
    owners: [max_streams]?*lanes.Stream = @splat(null), // the stream each runner slot holds
    contexts: [max_streams]?*Context = @splat(null), // slots past 0: their taps (a kept state carries them) and drafter state
    draft_slots: u32 = 1, // slots below this draft their own trees while no more streams are live (TF_Q27_DRAFT_SLOTS)
    serial_copy_match: i64 = 5, // the lone callback's suffix rule, chosen once with its serving policy
    release_hook: ?Release = null,
    checkpoint_hook: ?lanes.stream.MarkHook = null, // unplanned prompt states only when the cache has room
    grow: ?Grow = null,
    gpu_ring: gpu_ring_mod.State,
    first_logits: [max_streams]?[]u16 = @splat(null), // a logprobs stream's prompt-row logits (the frame moves on)
    first_pick: [max_streams]u32 = @splat(0), // and the token the row drew
    round: ?Round = null, // the last verify, until its rows are kept
    windows: [max_streams]u32 = undefined, // the last verify's slots, in window order
    widths: [max_streams]u32 = undefined, // and their rows
    count: usize = 0, // the last verify's windows
    early: [max_streams]usize = @splat(0), // a slot's kept rows its drafter absorbed before a shared round's keep
    ids: [batch_rows]u32 = undefined,
    parents: [batch_rows]i32 = undefined,
    rows: usize = 0,
    trees: [max_streams]?Tree = @splat(null), // the drafts held for each slot's next round
    ops: tf.tree_round_gpu.Ops,
    picks: mtl.Buffer,
    kept: mtl.Buffer, // a keep's gathered rows, by round row
    gathered_taps: ?mtl.Buffer = null, // and their taps, in path order (with a drafter)
    costs: [max_rows]lanes.config.Cost = undefined, // a window's ms by rows, timed by measure()
    timed: usize = 0,
    from_tree: usize = 0, // the last window's drafts that were the held tree's first nodes
    advanced: bool = false, // the round's rows were kept by its verify (one undrafted row a window): no keep to run
    pair_tree: bool = false, // the last send was a .tree: its keep rides a .commit with the accepted path
    prefetched: [max_rows]u32 = undefined, // a greedy pick submission already gathered this complete path
    prefetched_count: usize = 0,
    prefetch_encoded: bool = false,
    prepared_keep: ?mtl.CommandBuffer = null, // encoded during verify, committed only after the core chooses its path
    outgrown: u64 = 0, // streams ended because their slot found no KV page for a round's rows (Backend.grow)
    sampled: [max_rows]u32 = undefined, // the last lone window's draws
    pens: lanes.penalty_rows.Entries = .{}, // the next draw's presence and frequency entries, by frame row
    landing: Landing = .{}, // drafted nodes offered with their parent kept, and landed, by own log-probability
    vision: ?*@import("qwen27_images.zig").Vision = null, // --vision: the image tower and a prompt pass's image rows
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, slots.Fill) = .empty, // prompt passes the lane host runs by chunks
    image_fill: ?*const lanes.Stream = null, // the pass whose images the vision rows hold, until it closes
    promote_due: bool = false, // slot 0 freed: a stream moves in at the next backend call (slots.promoteDue)
    standing: @import("qwen27_resume.zig").Standing = .{}, // what slot 0 stands at once its stream left (#1197)
    rewind: ?mtl.Buffer = null, // slot 0's DeltaNet states and taps at its last pass's history end
    slot_resume: bool = true, // TF_QWEN27_SLOT_RESUME: a later prompt resumes where slot 0 stands (0: off)
    give_back: [max_streams]bool = @splat(false), // a free slot's grown K/V and ring wait to go back (slots.giveBack)
    draft_block: @import("qwen27_draft_block.zig").Lone = .{}, // TF_Q27_DFLASH_ADAPTIVE_BLOCK: a lone stream's block rows
    copy_rows: u32 = 48, // TF_Q27_COPY_ROWS: copied rows a lone round may add past its drafted tree, at most (0: none)
    held_taps: ?mtl.Buffer = null,
    features_state: @import("sensenova_features.zig").State = .{},
    sn_features: bool = false, // SenseNova-Loop's MTP head in front: its tap slots are sensenova_features.zig's
    link: ?*Link = null, // the pair: rank 0 sends each round here before it runs, rank 1 replays it

    pub fn init(gpa: std.mem.Allocator, runner: *q.decode_round.Runner, draft: ?*Draft) !*Metal {
        if (runner.slots == 0 or runner.slots > max_streams) return error.TargetBinding;
        const floor = @import("qwen27_prompt_floor.zig");
        floor.check(runner.model.frame.capacity) catch |err| {
            var buffer: [320]u8 = undefined;
            std.log.err("{s}", .{try floor.describe(&buffer, runner.model.frame.capacity, .frame)});
            return err;
        };
        const device = runner.model.device;
        const tensor_units = device.tensorUnits();
        const window = try windowRows(tensor_units);
        const copies_env = platform.environment.rawText("TF_QWEN27_COPIES");
        const copies = try @import("qwen27_window.zig").copyPolicy(tensor_units, window, copies_env orelse if (runner.model.config.looped) "1" else null);
        const ops = try tf.tree_round_gpu.Ops.init(device);
        errdefer ops.deinit();
        const picks = try device.buffer(batch_rows * @sizeOf(contract.Pick), opts);
        errdefer picks.deinit();
        const kept = try device.buffer(batch_rows * 4, opts);
        errdefer kept.deinit();
        var gpu_ring = try gpu_ring_mod.State.init(device, runner.bindings.len);
        errdefer gpu_ring.deinit();
        const b = try gpa.create(Metal);
        errdefer gpa.destroy(b);
        b.* = .{ .gpa = gpa, .runner = runner, .draft = draft, .tensor_units = tensor_units, .window = window, .copies = copies, .nodes = @import("qwen27_window.zig").nodes(window, copies), .gpu_ring = gpu_ring, .ops = ops, .picks = picks, .kept = kept, .draft_slots = try draftSlots(), .slot_resume = try slots.slotResumeEnv(), .draft_block = .{ .enabled = try @import("qwen27_draft_block.zig").adaptiveBlockEnv() }, .copy_rows = try platform.environment.read(u32, "TF_Q27_COPY_ROWS", 48) };
        b.pass_profile = platform.c.getenv("TF_Q27_PASS_PROFILE") != null;
        b.phase_trace = try @import("qwen27_phase_trace.zig").create(gpa, draft != null, runner.model.queue, runner.model.metal4);
        errdefer @import("qwen27_phase_trace.zig").destroy(gpa, b.phase_trace);
        errdefer b.freeContexts();
        if (draft) |d| {
            const g = d.model.ring();
            b.gathered_taps = try device.buffer(@max(2, batch_rows * g.stride), opts);
            for (b.contexts[1..runner.ready], 1..) |*x, slot| {
                x.* = try newContext(gpa, d, slot < b.draft_slots, runner.kv_step);
                x.*.?.settle = .{ .ctx = runner, .slot = @intCast(slot), .run = q.decode_round.Runner.settleOpaque };
            }
        }
        if (b.phase_trace != null) if (draft) |d| {
            d.generation.phase_trace = b.phase_trace;
        };
        return b;
    }
    fn freeContexts(b: *Metal) void {
        for (&b.contexts) |*c| if (c.*) |x| {
            x.deinit(b.gpa);
            c.* = null;
        };
        if (b.gathered_taps) |t| t.deinit();
        b.gathered_taps = null;
    }
    pub fn deinit(b: *Metal) void {
        b.settle() catch {};
        q.residency.setBack(b, null);
        b.standing.deinit(b.gpa);
        if (b.rewind) |x| x.deinit();
        if (b.held_taps) |x| x.deinit();
        if (b.phase_trace != null) if (b.draft) |d| {
            d.generation.phase_trace = null;
        };
        @import("qwen27_phase_trace.zig").destroy(b.gpa, b.phase_trace);
        b.dropRound();
        b.dropTree();
        for (0..b.first_logits.len) |i| backend_fns.dropFirstRow(b, @intCast(i));
        b.freeContexts();
        b.fills.deinit(b.gpa);
        b.pens.deinit(b.gpa);
        b.kept.deinit();
        b.gpu_ring.deinit();
        b.picks.deinit();
        b.ops.deinit();
        b.gpa.destroy(b);
    }
    pub const lone = slots.lone;
    pub const prefillSlot = slots.prefill;
    const freeSlot = slots.free;
    pub const ringChunk = slots.ringChunk;
    pub const unbind = slots.unbind;
    const ready = slots.ready;
    pub const refill = slots.refill;
    fn vtableFor(sn_features: bool, first_rows: bool) *const be.Backend.VTable {
        const S = struct {
            fn make(comptime sn: bool, comptime lp: bool) be.Backend.VTable {
                const feat = @import("sensenova_features.zig");
                return .{ .prefill = prefillFn, .prefill_step = slots.prefillStep, .cancel_prefill = slots.cancelPrefill, .prefill_features = if (sn) feat.prefillFeaturesFn else null, .first = firstFn, .first_masked = firstMaskedFn, .first_row = if (lp) firstRowFn else null, .queue = queueFn, .read = readFn, .verify = verifyFn, .grow = @import("qwen27_grow.zig").grow, .keep = keepFn, .draft = draft_fns.draftFn, .prepare_features = if (sn) feat.prepareFeaturesFn else features.prepare, .features = if (sn) feat.featuresFn else features.rows, .draft_capacity = draft_fns.capacityFn, .probabilities = draft_fns.probabilitiesFn, .tree = draft_fns.treeFn, .release = releaseFn, .reports_fill = true };
            }
            const t = [2][2]be.Backend.VTable{ .{ make(false, false), make(false, true) }, .{ make(true, false), make(true, true) } };
        };
        return &S.t[@intFromBool(sn_features)][@intFromBool(first_rows)];
    }
    pub fn backend(b: *Metal) be.Backend {
        return .{ .ptr = b, .draft_after_keep = b.draft != null and b.draft.?.model == .solospec, .keep_full_lone = b.draft != null and b.draft.?.model == .solospec, .defer_lone_draft = b.runner.slots == 1, .first_before_draft = b.tensor_units, .penalties = true, .vtable = vtableFor(b.sn_features, b.runner.reduce == null) };
    }
    /// What the round loop reads at setup: up to TF_Q27_DRAFT_SLOTS streams draft trees; every stream verifies copies.
    pub fn facts(b: *const Metal) lanes.Model {
        const drafting = b.draft != null or b.features_state.enabled or b.external;
        const shared = b.runner.slots > 1;
        // Context copies remain opt-in until their served cost is qualified.
        const lone_copies = b.copies;
        const narrow: usize = @min(b.window, b.timed);
        // routed experts make a drafted window read most expert weights: plain rounds compete with drafted depths
        const routed = b.runner.model.config.moe();
        return .{ .exact_width = if (drafting or shared or lone_copies) b.window else 1, .gpu_tokens = b.runner.reduce == null, .mtp = drafting, .speculate = drafting, .speculate_early = false, .drafts = b.nodes, .draft_probabilities = true, .plain_guard = routed, .window_costs = b.costs[0..narrow], .shared_costs = b.costs[narrow..b.timed], .hidden_rows = shared, .streams_exact = true, .batch_rows = if (shared) batch_rows else b.window, .max_streams = b.runner.slots, .lone_copies = lone_copies, .context_copies = lone_copies, .allocate_shared_drafts = drafting, .draft_streams = drafting and b.draft_slots > 1 };
    }
    /// The slot holding `s`.
    pub fn slotOf(b: *const Metal, s: *const lanes.Stream) ?u32 {
        for (b.owners[0..b.runner.slots], 0..) |o, i| if (o == s) return @intCast(i);
        return null;
    }
    /// The taps ring of `slot`'s stream: the drafter's for slot 0, the slot's own past it; null without a drafter.
    pub fn ringOf(b: *Metal, slot: u32) ?Ring {
        const d = b.draft orelse return null;
        if (slot == 0) return d.model.ring();
        const x = b.contexts[slot] orelse return null;
        return x.ring();
    }

    /// A slot past 0's drafter context: its taps ring, and the drafter's K/V caches when it drafts.
    pub fn newContext(gpa: std.mem.Allocator, d: *Draft, drafting: bool, step: ?u32) !*Context {
        return switch (d.model) {
            .dflash2 => |m| Context.initGrow(gpa, m, drafting, step),
            .dspine => |m| m.newContext(gpa, drafting),
            .solospec => |m| m.newContext(gpa, drafting),
        };
    }
    /// Whether `slot`'s stream drafts its own trees.
    pub fn draftsOwn(b: *const Metal, slot: u32) bool {
        if (b.draft == null) return false;
        if (slot == 0) return true;
        const x = b.contexts[slot] orelse return false;
        var live: u32 = 0;
        for (b.owners[0..b.runner.slots]) |o| live += @intFromBool(o != null);
        return slot < b.draft_slots and live <= b.draft_slots and (b.draft.?.model == .solospec or x.caches.len > 0);
    }
    /// Price only this device's active window widths; cache records carry that width.
    pub fn measure(b: *Metal, io: std.Io) !void {
        return @import("qwen27_costs.zig").measure(b, io);
    }
    pub fn self(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn slotFor(b: *const Metal, s: *const lanes.Stream) !u32 {
        return b.slotOf(s) orelse error.UnknownStream;
    }
    pub fn push(b: *Metal, token: u32) u64 {
        return b.gpu_ring.pushHost(token);
    }
    pub fn value(b: *Metal, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| b.gpu_ring.readHandle(h, @intCast(b.runner.model.config.vocab)),
        };
    }
    pub fn dropRound(b: *Metal) void {
        if (b.prepared_keep) |cb| cb.release();
        b.prepared_keep = null;
        if (b.round) |*r| r.deinit();
        b.round = null;
        b.count = 0;
        b.early = @splat(0);
        b.advanced = false;
        b.prefetched_count = 0;
        b.prefetch_encoded = false;
    }

    pub fn dropTree(b: *Metal) void {
        for (0..max_streams) |slot| b.dropTreeOf(@intCast(slot));
    }

    pub fn dropTreeOf(b: *Metal, slot: u32) void {
        if (b.trees[slot]) |*t| t.deinit();
        b.trees[slot] = null;
    }

    /// Slot 0's stream runs its prompt and single steps through the drafter's own generation.
    pub fn drafter(b: *const Metal, slot: u32) ?*Draft {
        return if (slot == 0) b.draft else null;
    }

    /// Rows [first, first + rows) drawn at their positions: GPU argmax, else on the host (sampled, masked or `pens`).
    pub fn draw(b: *Metal, s: *const lanes.Stream, first: usize, rows: usize, positions: []const u64, out: []u32, masks: []const u32, pens: bool) !void {
        // a pair's token comes from the round's own head seam: a second local argmax would decide differently on rank 1
        if (b.runner.reduce != null) return error.PairGreedyOnly;
        const logits = b.runner.model.frame.get(.logits);
        const vocab: u32 = @intCast(b.runner.model.config.vocab);
        const width = (@as(usize, vocab) + 31) / 32;
        if (masks.len != 0 and masks.len != rows * width) return error.InvalidQwenMasks;
        if (s.sampling != null or masks.len > 0 or pens) {
            const metric = mtl.pass_metrics.phase(.sampling);
            defer metric.end();
            const words: [*]const u16 = @ptrCast(@alignCast(logits.buffer.contents() + logits.offset));
            if (b.bound_topk and rows == 1 and masks.len == 0 and !pens and s.sampling != null) {
                const row = words[first * vocab ..][0..vocab];
                const bounded = lanes.sampling_row.drawBounded(row, s.sampling.?, positions[0]) catch |err| return switch (err) {
                    error.NonfiniteLogits => error.NonfiniteQwenLogits,
                    error.NoAllowedToken => error.NoAllowedQwenToken,
                    else => err,
                };
                if (bounded) |token| {
                    out[0] = token;
                    return;
                }
            }
            // each row's whole-row draw at its own position, the window's rows on threads
            return @import("qwen27_draws.zig").each(Rows{ .gpa = b.gpa, .words = words + first * vocab, .vocab = vocab, .width = width, .sampling = s.sampling, .positions = positions, .out = out, .masks = masks, .pens = if (pens) .{ .ctx = &b.pens, .apply = lowerRow } else null, .row0 = first }, rows);
        }
        try @import("qwen27_keep.zig").argmaxRows(b, first, rows);
        try b.picked(first, rows, out);
    }

    fn lowerRow(ctx: *const anyopaque, row: u32, logits: []u16) void {
        const pens: *const lanes.penalty_rows.Entries = @ptrCast(@alignCast(ctx));
        pens.applyRow(row, logits);
    }

    /// The tokens argmaxRows picked for rows [first, first + rows).
    pub fn picked(b: *const Metal, first: usize, rows: usize, out: []u32) !void {
        if (b.runner.reduce != null) return pair_mod.seamPicked(b.runner, first, rows, out); // the round's own head seam decides; rank 1's local argmax would not
        const picks: [*]const contract.Pick = @ptrCast(@alignCast(b.picks.contents()));
        for (out[0..rows], picks[first..][0..rows]) |*t, p| {
            if (p.token == contract.invalid_token or p.nonfinite != 0) return error.NonfiniteLogits;
            t.* = p.token;
        }
    }

    /// Keep the last verify's rows on `paths`: slot 0 alone keeps on the GPU with its taps, else the runner and rings.
    pub fn keepPaths(b: *Metal, paths: []const []const u32) !void {
        defer mtl.pass_metrics.end();
        const metric = mtl.pass_metrics.phase(.keep);
        defer metric.end();
        defer b.dropRound();
        if (paths.len != b.count) return error.NothingToKeep;
        if (b.pass_profile and b.count == 1) std.log.info("q27_keep width={d} rows={d} kept={d}", .{ b.window, b.rows, paths[0].len });
        if (b.advanced) { // the verify kept each window's one row at its position; its logits already sit in row 0
            for (paths) |path| if (path.len != 1) return error.NothingToKeep;
            return;
        }
        if (b.pair_tree) if (b.link) |l| if (l.pair.rank == 0 and !b.timing) try l.commit(b.round.?.slots[0], paths[0]); // a follower's local keep rides no command
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (b.draft) |d| if (d.model == .solospec) {
            if (d.model.solospec.fused != null) {
                if (paths.len != 1) return error.InvalidSoloSpecRound;
                try q.solospec.onepass.finish(d.model.solospec, &b.round.?, paths[0], b.sampled[paths[0][paths[0].len - 1]]);
            } else try b.runner.keep(&b.round.?, paths);
            try b.gatherTaps(paths);
            return;
        };
        if (b.count == 1 and b.windows[0] == 0) {
            @import("qwen27_drafts.zig").observe(b, paths[0]);
            if (b.draft) |d| return @import("qwen27_keep.zig").commit(b, d, paths[0]);
        }
        try b.runner.keep(&b.round.?, paths);
        if (b.draft != null) try b.gatherTaps(paths);
        if (b.count != 1) return;
        // a lone window's last kept row's logits become row 0, where a one-token step leaves them
        const last = paths[0][paths[0].len - 1];
        if (last == 0) return;
        const logits = b.runner.model.frame.get(.logits);
        const bytes = b.runner.model.config.vocab * 2;
        const base = logits.buffer.contents() + logits.offset;
        @memcpy(base[0..bytes], base[@as(usize, last) * bytes ..][0..bytes]);
    }

    /// Completed tap bytes enter each slot's ring without a second GPU gather submission.
    fn gatherTaps(b: *Metal, paths: []const []const u32) !void {
        const r = b.runner;
        if (b.draft.?.model == .solospec) {
            for (b.windows[0..b.count]) |slot| {
                b.ringOf(slot).?.end.* = r.offsets[slot];
                if (b.ringOf(slot).?.end.* != r.offsets[slot]) return error.BadDraftPosition;
            }
            return;
        }
        const round = &b.round.?;
        var n: usize = 0;
        const rows = b.kept.slice(u32, batch_rows);
        for (paths, round.firsts, b.windows[0..b.count]) |path, first, slot| {
            if (b.early[slot] > 0) continue;
            for (path) |row| {
                rows[n] = first + row;
                n += 1;
            }
        }
        const out = b.gathered_taps.?;
        // Runner.keep waited on this queue and checked its completion before clearing active, covering the tap writes.
        std.debug.assert(r.active == null);
        if (r.active != null) return error.RoundNotReady;
        try r.taps.complete();
        const src = r.taps.source();
        try q.tap_gather.gather(src.buffer.contents()[0..src.buffer.length()], r.taps.capacity, r.taps.rows, src.width, src.planes, rows[0..n], out.contents()[0..out.length()]);
        var at: usize = 0;
        for (paths, b.windows[0..b.count]) |path, slot| {
            const g = b.ringOf(slot).?;
            if (g.stride != @as(usize, src.width) * src.planes * 2) return error.BadTapGather; // a v1 ring: one fused plane
            if (b.early[slot] == 0) {
                try g.absorb(out, at * g.stride, @intCast(path.len));
                at += path.len;
            }
            if (g.end.* != r.offsets[slot]) return error.BadDraftPosition;
        }
    }

    /// A verify whose rows all stayed keeps them before anything else (keep is called only to drop rows).
    pub fn settle(b: *Metal) !void {
        try b.gpu_ring.drain();
        try b.settleRound();
        if (b.draft) |d| try d.generation.settle();
    }

    /// The next drafter may overlap a submitted keep; every target-state user calls settle instead.
    pub fn settleRound(b: *Metal) !void {
        if (b.round == null) return;
        if (b.draft) |d| if (d.model == .solospec and d.model.solospec.fused != null) {
            q.solospec.onepass.abort(d.model.solospec, &b.round.?);
            b.dropRound();
            return;
        };
        var rows: [batch_rows]u32 = undefined;
        for (&rows, 0..) |*p, i| p.* = @intCast(i);
        var paths: [max_streams][]const u32 = undefined;
        for (paths[0..b.count], b.widths[0..b.count]) |*p, w| p.* = rows[0..w];
        try b.keepPaths(paths[0..b.count]);
    }

    // -- the vtable ---------------------------------------------------------------------------------------------

    const prefillFn = backend_fns.prefillFn;
    const firstFn = backend_fns.firstFn;
    const firstMaskedFn = backend_fns.firstMaskedFn;
    const firstRowFn = backend_fns.firstRowFn;
    const queueFn = backend_fns.queueFn;
    const readFn = backend_fns.readFn;
    const verifyFn = backend_fns.verifyFn;
    pub const treeRows = backend_fns.treeRows;
    pub const local = backend_fns.local;
    const observe = backend_fns.observe;
    pub const heldChain = backend_fns.heldChain;
    const keepFn = backend_fns.keepFn;
    const releaseFn = backend_fns.releaseFn;
};

/// Streams that draft their own trees in shared rounds, while no more are live (TF_Q27_DRAFT_SLOTS; 1: slot 0 alone).
pub const draftSlots = draft_fns.draftSlots;
