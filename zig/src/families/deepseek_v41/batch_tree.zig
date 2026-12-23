//! Parallel shadow-slot draft tree verification in CUDA row mode (TF_DSV41_TREE=2..4).
const std = @import("std");
const rowtab = @import("rowtab.zig");
const rowmode = @import("rowmode.zig");
const slots_mod = @import("slots.zig");
const iface = @import("draft/iface.zig");
const branches = @import("draft/branches.zig");
const samp = @import("sampling_gpu.zig");
const gg = @import("grammar_gpu.zig");
const batch = @import("batch.zig");
const Batch = batch.Batch;

pub const max_branches = 4;
pub const max_nodes = 64;

fn pagesFor(tokens: u64, page: u32) u32 {
    return if (tokens == 0) 0 else @intCast((tokens + page - 1) / page);
}

pub const Parsed = struct {
    n_branches: u8 = 0,
    lens: [max_branches]u8 = @splat(0),
    rows: [max_branches][max_nodes]u8 = undefined,
    total_rows: u32 = 0,
};

pub const SlotTree = struct {
    active: bool = false,
    pending: bool = false,
    start: u64 = 0,
    tree_n: u8 = 0,
    taps_rows: u32 = 0,
    stashed_slot: ?u32 = null,
    n_branches: u8 = 0,
    branch_slots: [max_branches]u32 = @splat(0),
    branch_base: [max_branches]u32 = @splat(0),
    branch_lens: [max_branches]u8 = @splat(0),
    branch_rows: [max_branches][max_nodes]u8 = undefined,
    map: [max_nodes]u32 = @splat(branches.unrun),

    pub fn clear(st: *SlotTree) void {
        st.active = false;
        st.pending = false;
        st.tree_n = 0;
        st.taps_rows = 0;
        st.stashed_slot = null;
        st.n_branches = 0;
    }
};

/// Active parallel shadow-slot tree state owned by `Batch` (indexed by primary slot).
pub const State = struct {
    slots: [16]SlotTree = @splat(.{}),
    stats: Stats = .{},

    pub const Stats = struct {
        parallel: u64 = 0,
        main_wins: u64 = 0,
        sib_wins: u64 = 0,
        fallbacks: u64 = 0,
    };

    pub fn clearSlot(s: *State, slot: u32) void {
        if (slot < s.slots.len) s.slots[slot].clear();
    }

    pub fn clearAllTaps(s: *State) void {
        for (&s.slots) |*st| {
            if (!st.pending) st.clear();
        }
    }

    pub fn isShadow(s: *const State, sh: u32) bool {
        for (s.slots) |st| {
            if (!st.pending) continue;
            for (1..st.n_branches) |bi| if (st.branch_slots[bi] == sh) return true;
        }
        return false;
    }
};

/// A branched segment's tree, as the serial resolver admits it: one token and one draw a parent, a choice for each.
pub fn parseSegment(sg: iface.Segment, choice_out: []const u32) !Parsed {
    const parents = sg.parents orelse return error.TreeWindow;
    if (sg.tokens.len != parents.len or sg.draws.len != parents.len or choice_out.len < parents.len) return error.TreeWindow;
    return parseBranches(parents, sg.draws);
}

/// Decompose a tree segment (`parents[0] == -1`, `0 <= parents[r] < r`) into root-to-leaf chains.
pub fn parseBranches(parents: []const i32, draws: []const u64) !Parsed {
    const n = parents.len;
    if (n == 0 or n > max_nodes or draws.len != n or parents[0] != -1) return error.TreeWindow;
    var has_child: [max_nodes]bool = @splat(false);
    for (parents[1..], 1..) |q, r| {
        if (q < 0 or q >= r) return error.TreeWindow;
        const p: usize = @intCast(q);
        if (draws[r] != draws[p] + 1) return error.TreeWindow;
        has_child[p] = true;
    }
    var out: Parsed = .{};
    var tmp: [max_nodes]u8 = undefined;
    for (0..n) |r| {
        if (has_child[r]) continue;
        if (out.n_branches >= max_branches) return error.TreeWindow;
        var len: usize = 0;
        var cur: i32 = @intCast(r);
        while (cur >= 0) {
            tmp[len] = @intCast(cur);
            len += 1;
            cur = parents[@intCast(cur)];
        }
        const bi = out.n_branches;
        for (0..len) |j| out.rows[bi][j] = tmp[len - 1 - j];
        out.lens[bi] = @intCast(len);
        out.total_rows += @intCast(len);
        out.n_branches += 1;
    }
    if (out.n_branches == 0) return error.TreeWindow;
    return out;
}

/// Map tree-node grammar masks onto flattened parallel branch rows `[0..total)`.
pub fn treeMaskedRows(out: *[gg.max_rows]gg.Row, sg: iface.Segment, parsed: Parsed) ![]gg.Row {
    if (sg.masks.len == 0) return out[0..0];
    const rows = sg.tokens.len;
    if (rows == 0 or sg.masks.len % rows != 0) return error.InvalidGrammarMasks;
    const words = sg.masks.len / rows;
    var n: usize = 0;
    var flat: u32 = 0;
    for (0..parsed.n_branches) |bi| {
        for (0..parsed.lens[bi]) |j| {
            defer flat += 1;
            const tr = parsed.rows[bi][j];
            const bits = sg.masks[@as(usize, tr) * words ..][0..words];
            if (gg.allowsAll(bits)) continue;
            if (n == out.len) return error.InvalidGrammarMasks;
            out[n] = .{ .row = flat, .bits = bits };
            n += 1;
        }
    }
    return out[0..n];
}

/// Taps view for a slot whose last window was a tree (handles both live `w.taps` and stashed `taps_stash`).
pub fn tapsOf(b: *const Batch, slot: u32) ?struct { address: u64, rows: u32, map: ?[]const u32 = null } {
    if (slot >= b.tree.slots.len) return null;
    const st = &b.tree.slots[slot];
    if (!st.active or st.tree_n == 0) return null;
    if (st.stashed_slot) |ws| {
        const x = b.taps_stash orelse return null;
        const row = batch.tapsBytes(b.f);
        return .{ .address = x.ptr + row * rowtab.seg_max * ws, .rows = st.taps_rows, .map = st.map[0..st.tree_n] };
    }
    const base = b.f.runner.addressOf("w.taps") orelse return null;
    return .{ .address = base, .rows = st.taps_rows, .map = st.map[0..st.tree_n] };
}

/// Copy one logical KV page (`src_pg` -> `dst_pg`) across all families owned by this rank.
fn copyKvPage(b: *Batch, src_pg: u32, dst_pg: u32) !void {
    const k = b.f.kv orelse return error.RowsNeedPool;
    const r = b.f.runner;
    const page = k.pool.page;
    const fams = k.pool.layout.families;
    for (fams, 0..) |fam, fi| {
        if (fam.split and !k.pool.owns(src_pg)) continue;
        const pb: usize = @intCast(fam.pageBytes(page));
        const sp: usize = @intCast(k.pool.familyPage(fam, src_pg));
        const dp: usize = @intCast(k.pool.familyPage(fam, dst_pg));
        const base = k.dev.tensors[fi].ptr;
        try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(base + dp * pb, base + sp * pb, pb, r.stream.handle), "cuMemcpyDtoDAsync");
    }
}

/// Copy stacked per-slot SWA rings (and optionally ratio-2 carries) from `from_slot` to `to_slot`.
fn copyStacked(b: *Batch, from_slot: u32, to_slot: u32, include_carries: bool) !void {
    const r = b.f.runner;
    for (b.ss.roles.keys(), b.ss.roles.values()) |role, st| {
        const ok = rowmode.isRing(role) or (include_carries and rowmode.isCarry(role));
        if (!ok) continue;
        try r.d.check(
            r.d.api.cuMemcpyDtoDAsync_v2(st.base + to_slot * st.bytes, st.base + from_slot * st.bytes, st.bytes, r.stream.handle),
            "cuMemcpyDtoDAsync",
        );
    }
}

/// Validate fork preconditions before mutating state or notifying followers.
fn checkForkPreconditions(b: *const Batch, src: u32, sh: u32, start: u64) !void {
    if (src >= b.ss.n or sh >= b.ss.n or src == sh) return error.Slots;
    const k = b.f.kv orelse return error.RowsNeedPool;
    if (k.slots[sh].len != 0 or b.pend[sh] != null) return error.BadWindow;
    const page = k.pool.page;
    const full_pages: u32 = @intCast(start / page);
    const rem: u64 = start % page;
    const src_mapped = k.slots[src].mapped();
    if (full_pages > src_mapped.len or (rem > 0 and full_pages >= src_mapped.len)) return error.BadWindow;
}

/// Clone `src` slot's committed prefix state at `start` onto idle shadow slot `sh` (local rank).
pub fn forkShadowLocal(b: *Batch, src: u32, sh: u32, start: u64) !void {
    try checkForkPreconditions(b, src, sh, start);
    const k = b.f.kv.?;
    const page = k.pool.page;
    try b.ss.deactivate();
    errdefer {
        _ = k.slots[sh].releaseAll() catch {};
        b.ss.states[sh] = .{};
    }
    const full_pages: u32 = @intCast(start / page);
    const rem: u64 = start % page;
    const src_mapped = k.slots[src].mapped();
    if (full_pages > 0) try k.slots[sh].adopt(src_mapped[0..full_pages]);
    if (rem > 0) {
        const partial_src_pg = src_mapped[full_pages];
        const partial_dst_pg = try k.pool.takeAt(full_pages);
        {
            errdefer k.pool.drop(&.{partial_dst_pg}) catch {};
            try k.slots[sh].push(partial_dst_pg);
        }
        try copyKvPage(b, partial_src_pg, partial_dst_pg);
    }
    try copyStacked(b, src, sh, true);
    b.ss.states[sh] = b.ss.states[src];
    b.ss.states[sh].pending = null;
}

/// Broadcast `op_rows_fork` to peers, then run `forkShadowLocal`; rolls back peers on failure.
pub fn forkShadow(b: *Batch, src: u32, sh: u32, start: u64) !void {
    try checkForkPreconditions(b, src, sh, start);
    const sent = b.ss.leads();
    if (sent) try b.f.link.?.send(&.{ slots_mod.op_rows_fork, src, sh, @intCast(start) });
    errdefer if (sent) {
        b.f.link.?.send(&.{ slots_mod.op_rows_unfork, sh }) catch {};
    };
    try forkShadowLocal(b, src, sh, start);
}

/// Promote winning shadow slot `sh`'s committed rows `[0 .. accepted]` back onto `src` (local rank).
pub fn takeShadowLocal(b: *Batch, src: u32, sh: u32, start: u64, accepted: u32) !void {
    const p = b.pend[sh] orelse return error.BadWindow;
    if (accepted >= p.n) return error.BadWindow;
    const f = b.f;
    const r = f.runner;
    const win_ids = p.ids[0 .. accepted + 1];
    if (b.sess) |x| try x.reserveAt(src, win_ids);
    try b.dropPending(src);
    var nb: [64]u8 = undefined;
    var la = std.heap.ArenaAllocator.init(b.gpa);
    defer la.deinit();
    for (try f.backbone(la.allocator())) |L| if (f.cfg.isKvSource(L) and f.cfg.compressRatio(L) == 2) {
        const w = 2 * @as(usize, f.cfg.head_dim);
        const dst = b.ss.base(try std.fmt.bufPrint(&nb, "s.L{d}.carry", .{L})) orelse return error.Unbound;
        if (p.stashed) {
            const st_addr = b.stashAddr(L, sh) orelse return error.Unbound;
            try r.kernels.others(r.stream).carry(st_addr, w, 0, accepted, w, dst.base + src * dst.bytes);
        } else {
            const src_comp = r.addressOf(try std.fmt.bufPrint(&nb, "w.L{d}.comp", .{L})) orelse return error.Unbound;
            try r.kernels.others(r.stream).carry(src_comp, w, 0, p.a + accepted, w, dst.base + src * dst.bytes);
        }
    };
    try copyStacked(b, sh, src, false);
    const k = f.kv orelse return error.RowsNeedPool;
    const page = k.pool.page;
    const end = start + accepted + 1;
    try k.slots[src].ensure(end);
    try k.dev.syncTables();
    const full_pages: u32 = @intCast(start / page);
    const end_pages = pagesFor(end, page);
    const sh_mapped = k.slots[sh].mapped();
    const src_mapped = k.slots[src].mapped();
    for (full_pages..end_pages) |lp| try copyKvPage(b, sh_mapped[lp], src_mapped[lp]);
    const st = b.ss.state(src);
    if (b.sess) |x| try x.commitAt(src, win_ids);
    if (f.engram) |h| batch.tailAfter(st, h.max_ngram - 1, win_ids);
    st.pos = end;
    st.pending = null;
    b.pend[src] = null;
    try b.dropPending(sh);
}

/// Broadcast `op_rows_take` to peers, then run `takeShadowLocal`.
pub fn takeShadow(b: *Batch, src: u32, sh: u32, start: u64, accepted: u32) !void {
    if (b.ss.leads()) try b.f.link.?.send(&.{ slots_mod.op_rows_take, src, sh, @intCast(start), accepted });
    try takeShadowLocal(b, src, sh, start, accepted);
}

/// Release shadow slot `sh` back to idle on local rank.
pub fn unforkShadowLocal(b: *Batch, sh: u32) !void {
    if (sh >= b.ss.n) return error.Slots;
    if (b.pend[sh] != null) try b.dropPending(sh);
    if (b.f.kv) |k| _ = try k.slots[sh].releaseAll();
    b.ss.states[sh] = .{};
}

/// Broadcast `op_rows_unfork` to peers, then run `unforkShadowLocal`.
pub fn unforkShadow(b: *Batch, sh: u32) !void {
    if (b.ss.leads()) try b.f.link.?.send(&.{ slots_mod.op_rows_unfork, sh });
    try unforkShadowLocal(b, sh);
}

/// Release shadow slots owned by primary `slot` if its tree is still pending.
pub fn cleanupSlotShadows(b: *Batch, slot: u32) !void {
    if (slot >= b.tree.slots.len) return;
    const st = &b.tree.slots[slot];
    if (!st.pending) return;
    for (1..st.n_branches) |bi| try unforkShadow(b, st.branch_slots[bi]);
    st.clear();
}

/// Release any lingering shadow slots across all primary slots.
pub fn cleanupPendingShadows(b: *Batch) !void {
    for (0..b.tree.slots.len) |s| try cleanupSlotShadows(b, @intCast(s));
}

/// Collect up to `max_branches` idle slots not reserved by `reserved_mask` or active as shadows.
pub fn findFreeShadows(b: *const Batch, primary: u32, reserved_mask: u16, out: *[max_branches]u32) usize {
    const k = b.f.kv orelse return 0;
    var n_free: usize = 0;
    for (0..b.ss.n) |s_usize| {
        const s: u32 = @intCast(s_usize);
        if (s == primary) continue;
        if ((reserved_mask & (@as(u16, 1) << @intCast(s))) != 0) continue;
        if (b.tree.isShadow(s)) continue;
        if (b.ss.states[s].pos == 0 and b.ss.states[s].pending == null and b.pend[s] == null and k.slots[s].len == 0) {
            if (n_free < out.len) {
                out[n_free] = s;
                n_free += 1;
            }
        }
    }
    return n_free;
}

/// Maximum total rows a parallel shadow-slot tree forward may emit (16 in batch-invariant rounds).
pub fn parallelTreeCap(cap: u32, batch_invariant: bool) u32 {
    return @import("batch_target.zig").packCap(cap, batch_invariant);
}

/// True when a parsed tree fits parallel shadow-slot execution within the active forward row cap.
pub fn parallelTreeEligible(n_branches: usize, n_free: usize, total_rows: usize, cap: u32, batch_invariant: bool, has_logprobs: bool) bool {
    const tree_cap = parallelTreeCap(cap, batch_invariant);
    return n_branches >= 2 and n_free >= n_branches - 1 and total_rows <= tree_cap and !has_logprobs;
}

/// Execute a tree segment via parallel shadow slots in one forward, falling back to serial chains when needed.
pub fn targetTreeWindow(b: *Batch, sg: iface.Segment, choice_out: []u32, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks, more: bool, reserved_mask: u16) !void {
    var masked: [gg.max_rows]gg.Row = undefined;
    if ((try gg.segmentRows(&masked, &.{sg})).len > 0 and grammar == null) return error.StructuresUnsupported;
    if (sg.logrows.len != (if (sg.logprobs != null) sg.tokens.len else @as(usize, 0))) return error.LogprobRow;
    if (samp.sampled(sg.sampling) and sampler == null) return error.Sampling;
    if (sg.slot >= b.ss.n) return error.Slots;
    const parsed = try parseSegment(sg, choice_out);

    var free_slots: [max_branches]u32 = undefined;
    const n_free = findFreeShadows(b, sg.slot, reserved_mask, &free_slots);

    const batch_inv = @import("batch.zig").rowOptions(b.f).batch_invariant;
    if (parallelTreeEligible(parsed.n_branches, n_free, parsed.total_rows, b.cap, batch_inv, sg.logprobs != null)) {
        if (!more) try b.settle();
        const masked_rows = try treeMaskedRows(&masked, sg, parsed);
        var forked: usize = 0;
        var window_started = false;
        var grammar_staged = false;
        errdefer {
            for (0..forked) |fi| unforkShadow(b, free_slots[fi]) catch {};
            if (window_started and b.pend[sg.slot] != null) b.drop(sg.slot) catch {};
            if (grammar_staged) if (grammar) |g| g.stage(&.{}) catch {};
            b.tree.clearSlot(sg.slot);
        }
        for (1..parsed.n_branches) |bi| {
            try forkShadow(b, sg.slot, free_slots[bi - 1], sg.start);
            forked += 1;
        }
        var mix: [max_branches]rowtab.Seg = undefined;
        var ids: [64]u32 = undefined;
        var picks: [64]u32 = undefined;
        var flat_draws: [64]u64 = undefined;
        var draws_buf: [max_branches][max_nodes]u64 = undefined;
        var local: SlotTree = .{};
        var total: usize = 0;
        for (0..parsed.n_branches) |bi| {
            const sl = if (bi == 0) sg.slot else free_slots[bi - 1];
            const blen = parsed.lens[bi];
            local.branch_slots[bi] = sl;
            local.branch_base[bi] = @intCast(total);
            local.branch_lens[bi] = blen;
            @memcpy(local.branch_rows[bi][0..blen], parsed.rows[bi][0..blen]);
            mix[bi] = .{ .slot = sl, .start = sg.start, .rows = blen };
            for (0..blen) |j| {
                const tr = parsed.rows[bi][j];
                ids[total] = sg.tokens[tr];
                flat_draws[total] = sg.draws[tr];
                draws_buf[bi][j] = sg.draws[tr];
                if (local.map[tr] == branches.unrun) local.map[tr] = @intCast(total);
                total += 1;
            }
        }
        if (grammar) |g| {
            try g.stage(masked_rows);
            grammar_staged = masked_rows.len > 0;
        }
        window_started = true;
        try b.window(mix[0..parsed.n_branches], ids[0..total], more);

        if (samp.sampled(sg.sampling)) {
            const smp = sg.sampling.?;
            const is_nuc = smp.temperature > 0.0 and smp.top_k == 0 and smp.top_p > 0.0 and smp.top_p < 1.0;
            if (is_nuc) {
                try sampler.?.choose(0, @intCast(total), smp, flat_draws[0..total], picks[0..total]);
            } else if (sampler.?.batchable(smp)) {
                var segs: [max_branches]samp.Seg = undefined;
                var a: u32 = 0;
                for (0..parsed.n_branches) |bi| {
                    const blen = parsed.lens[bi];
                    segs[bi] = .{ .row0 = a, .n = blen, .s = smp, .positions = draws_buf[bi][0..blen], .out = picks[a..][0..blen] };
                    a += blen;
                }
                try sampler.?.chooseSegments(segs[0..parsed.n_branches]);
            } else {
                var a: u32 = 0;
                for (0..parsed.n_branches) |bi| {
                    const blen = parsed.lens[bi];
                    try sampler.?.choose(a, blen, smp, draws_buf[bi][0..blen], picks[a..][0..blen]);
                    a += blen;
                }
            }
        } else {
            try b.f.greedy(picks[0..total]);
        }

        @memset(choice_out[0..sg.tokens.len], branches.unrun);
        var a: usize = 0;
        for (0..parsed.n_branches) |bi| {
            const blen = parsed.lens[bi];
            for (0..blen) |j| {
                const tr = parsed.rows[bi][j];
                if (choice_out[tr] == branches.unrun) choice_out[tr] = picks[a + j];
            }
            a += blen;
        }
        local.active = true;
        local.pending = true;
        local.start = sg.start;
        local.tree_n = @intCast(sg.tokens.len);
        local.taps_rows = @intCast(total);
        local.n_branches = parsed.n_branches;
        b.tree.slots[sg.slot] = local;
        b.tree.stats.parallel += 1;
        return;
    }

    b.tree.stats.fallbacks += 1;
    var br: branches.Resolver = .{};
    const Ctx = struct { b: *Batch, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks, br: *branches.Resolver, masks: []const u32, tree_rows: usize, more: bool };
    var ctx: Ctx = .{ .b = b, .sampler = sampler, .grammar = grammar, .br = &br, .masks = sg.masks, .tree_rows = sg.tokens.len, .more = more };
    const vt: branches.Chains.VTable = .{
        .run = struct {
            fn f(ptr: *anyopaque, slot: u32, start: u64, toks: []const u32, drs: []const u64, smp: ?@import("lanes").Sampling, out: []u32) anyerror!void {
                const c: *Ctx = @ptrCast(@alignCast(ptr));
                const cm = try @import("target_masks.zig").chain(c.b.gpa, c.masks, c.tree_rows, c.br.rows[0..toks.len]);
                defer c.b.gpa.free(cm);
                const one_seg: iface.Segment = .{ .slot = slot, .start = start, .tokens = toks, .parents = null, .draws = drs, .sampling = smp, .masks = cm };
                try @import("batch_target.zig").runOneChain(c.b, one_seg, out, c.sampler, c.grammar, c.more);
            }
        }.f,
        .drop = struct {
            fn f(ptr: *anyopaque, slot: u32) anyerror!void {
                const c: *Ctx = @ptrCast(@alignCast(ptr));
                try c.b.drop(slot);
            }
        }.f,
        .scored = struct {
            fn f(ptr: *anyopaque, s: iface.Segment, out: []u32) anyerror!void {
                const c: *Ctx = @ptrCast(@alignCast(ptr));
                const cm = try @import("target_masks.zig").chain(c.b.gpa, c.masks, c.tree_rows, c.br.rows[0..s.tokens.len]);
                defer c.b.gpa.free(cm);
                var chain = s;
                chain.masks = cm;
                try @import("batch_target.zig").runOneChain(c.b, chain, out, c.sampler, c.grammar, c.more);
            }
        }.f,
    };
    try br.window(.{ .ptr = &ctx, .vtable = &vt }, sg, choice_out);
    var local: SlotTree = .{};
    local.active = true;
    local.pending = false;
    local.start = sg.start;
    local.tree_n = br.tree_rows;
    local.taps_rows = br.n;
    local.n_branches = 1;
    local.branch_slots[0] = sg.slot;
    local.branch_lens[0] = br.n;
    @memcpy(local.branch_rows[0][0..br.n], br.rows[0..br.n]);
    @memcpy(local.map[0..br.tree_rows], br.of[0..br.tree_rows]);
    b.tree.slots[sg.slot] = local;
}

/// Commit winning `path` (tree row indices starting with 0) for an active tree on `slot`.
pub fn keepTreePath(b: *Batch, slot: u32, path: []const u32) !void {
    if (slot >= b.tree.slots.len or path.len == 0) return error.NotAChain;
    const st = &b.tree.slots[slot];
    if (!st.active) return error.NotAChain;
    var win: ?usize = null;
    for (0..st.n_branches) |bi| {
        const blen = st.branch_lens[bi];
        if (path.len > blen) continue;
        var match = true;
        for (path, 0..) |tr, i| {
            if (st.branch_rows[bi][i] != tr) {
                match = false;
                break;
            }
        }
        if (match) {
            win = bi;
            break;
        }
    }
    const wi = win orelse return error.NotAChain;
    try b.f.engramCheck();
    const win_slot = st.branch_slots[wi];
    const was_stashed = if (b.pend[win_slot]) |p| p.stashed else false;
    if (!st.pending) {
        try b.keep(slot, @intCast(path.len - 1));
        if (was_stashed) {
            st.stashed_slot = slot;
            st.taps_rows = st.branch_lens[0];
            for (0..st.branch_lens[0]) |j| st.map[st.branch_rows[0][j]] = @intCast(j);
        }
        return;
    }
    if (wi == 0) {
        b.tree.stats.main_wins += 1;
        try b.keep(slot, @intCast(path.len - 1));
    } else {
        b.tree.stats.sib_wins += 1;
        try takeShadow(b, slot, win_slot, st.start, @intCast(path.len - 1));
    }
    @memset(st.map[0..st.tree_n], branches.unrun);
    if (was_stashed) {
        st.stashed_slot = win_slot;
        st.taps_rows = st.branch_lens[wi];
        for (0..st.branch_lens[wi]) |j| st.map[st.branch_rows[wi][j]] = @intCast(j);
    } else {
        const win_base = st.branch_base[wi];
        for (0..st.branch_lens[wi]) |j| st.map[st.branch_rows[wi][j]] = win_base + @as(u32, @intCast(j));
    }
    for (1..st.n_branches) |bi| try unforkShadow(b, st.branch_slots[bi]);
    st.pending = false;
}

test "parseBranches decomposes first-position sibling tree into root-to-leaf chains" {
    const parents = [_]i32{ -1, 0, 1, 2, 0, 4, 0 };
    const draws = [_]u64{ 10, 11, 12, 13, 11, 12, 11 };
    const p = try parseBranches(&parents, &draws);
    try std.testing.expectEqual(@as(u8, 3), p.n_branches);
    try std.testing.expectEqual(@as(u32, 4 + 3 + 2), p.total_rows);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3 }, p.rows[0][0..p.lens[0]]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 4, 5 }, p.rows[1][0..p.lens[1]]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 6 }, p.rows[2][0..p.lens[2]]);
}

test "parseBranches refuses malformed parent arrays, draw jumps and branch overflow" {
    try std.testing.expectError(error.TreeWindow, parseBranches(&.{ 0, 0 }, &.{ 1, 2 }));
    try std.testing.expectError(error.TreeWindow, parseBranches(&.{ -1, 0, 1 }, &.{ 1, 3, 4 }));
    try std.testing.expectError(error.TreeWindow, parseBranches(&.{ -1, 0, 0, 0, 0, 0 }, &.{ 1, 2, 2, 2, 2, 2 }));
}
