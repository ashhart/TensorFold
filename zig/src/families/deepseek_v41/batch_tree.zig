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

/// Active parallel shadow-slot tree state owned by `Batch`.
pub const State = struct {
    slot: ?u32 = null,
    pending: bool = false,
    start: u64 = 0,
    tree_n: u8 = 0,
    taps_rows: u32 = 0,
    n_branches: u8 = 0,
    branch_slots: [max_branches]u32 = @splat(0),
    branch_base: [max_branches]u32 = @splat(0),
    branch_lens: [max_branches]u8 = @splat(0),
    branch_rows: [max_branches][max_nodes]u8 = undefined,
    map: [max_nodes]u32 = @splat(branches.unrun),
    stats: Stats = .{},

    pub const Stats = struct {
        parallel: u64 = 0,
        main_wins: u64 = 0,
        sib_wins: u64 = 0,
        fallbacks: u64 = 0,
    };

    pub fn clearTaps(s: *State) void {
        s.slot = null;
        s.tree_n = 0;
        s.taps_rows = 0;
    }
};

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

/// Clone `src` slot's committed prefix state at `start` onto idle shadow slot `sh` (local rank).
pub fn forkShadowLocal(b: *Batch, src: u32, sh: u32, start: u64) !void {
    if (src >= b.ss.n or sh >= b.ss.n or src == sh) return error.Slots;
    const k = b.f.kv orelse return error.RowsNeedPool;
    const page = k.pool.page;
    if (k.slots[sh].len != 0 or b.pend[sh] != null) return error.BadWindow;
    try b.ss.deactivate();
    const full_pages: u32 = @intCast(start / page);
    const rem: u64 = start % page;
    const src_mapped = k.slots[src].mapped();
    if (full_pages > 0) try k.slots[sh].adopt(src_mapped[0..full_pages]);
    if (rem > 0) {
        const partial_src_pg = src_mapped[full_pages];
        const partial_dst_pg = try k.pool.takeAt(full_pages);
        try k.slots[sh].push(partial_dst_pg);
        try copyKvPage(b, partial_src_pg, partial_dst_pg);
    }
    try copyStacked(b, src, sh, true);
    b.ss.states[sh] = b.ss.states[src];
    b.ss.states[sh].pending = null;
}

/// Broadcast `op_rows_fork` to peers, then run `forkShadowLocal`.
pub fn forkShadow(b: *Batch, src: u32, sh: u32, start: u64) !void {
    if (b.ss.leads()) try b.f.link.?.send(&.{ slots_mod.op_rows_fork, src, sh, @intCast(start) });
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
        const src_comp = r.addressOf(try std.fmt.bufPrint(&nb, "w.L{d}.comp", .{L})) orelse return error.Unbound;
        try r.kernels.others(r.stream).carry(src_comp, w, 0, p.a + accepted, w, dst.base + src * dst.bytes);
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

/// Release any lingering shadow slots from a dropped tree window.
pub fn cleanupPendingShadows(b: *Batch) !void {
    if (!b.tree.pending) return;
    for (1..b.tree.n_branches) |bi| try unforkShadow(b, b.tree.branch_slots[bi]);
    b.tree.pending = false;
    b.tree.clearTaps();
}

/// Execute a lone tree segment via parallel shadow slots in one forward, falling back to serial chains when needed.
pub fn targetTreeWindow(b: *Batch, sg: iface.Segment, choice_out: []u32, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks) !void {
    var masked: [gg.max_rows]gg.Row = undefined;
    if ((try gg.segmentRows(&masked, &.{sg})).len > 0 and grammar == null) return error.StructuresUnsupported;
    if (sg.logrows.len != (if (sg.logprobs != null) sg.tokens.len else @as(usize, 0))) return error.LogprobRow;
    if (samp.sampled(sg.sampling) and sampler == null) return error.Sampling;
    if (sg.slot >= b.ss.n) return error.Slots;
    const parents = sg.parents orelse return error.TreeWindow;
    const parsed = try parseBranches(parents, sg.draws);

    var free_slots: [max_branches]u32 = undefined;
    var n_free: usize = 0;
    const k = b.f.kv orelse return error.RowsNeedPool;
    for (0..b.ss.n) |s_usize| {
        const s: u32 = @intCast(s_usize);
        if (s == sg.slot) continue;
        if (b.ss.states[s].pos == 0 and b.ss.states[s].pending == null and b.pend[s] == null and k.slots[s].len == 0) {
            if (n_free < free_slots.len) {
                free_slots[n_free] = s;
                n_free += 1;
            }
        }
    }

    if (parsed.n_branches >= 2 and n_free >= parsed.n_branches - 1 and parsed.total_rows <= b.cap and sg.masks.len == 0 and sg.logprobs == null) {
        try b.settle();
        var forked: usize = 0;
        errdefer {
            for (0..forked) |fi| unforkShadow(b, free_slots[fi]) catch {};
            b.tree.pending = false;
            b.tree.clearTaps();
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
        var total: usize = 0;
        @memset(b.tree.map[0..sg.tokens.len], branches.unrun);
        for (0..parsed.n_branches) |bi| {
            const sl = if (bi == 0) sg.slot else free_slots[bi - 1];
            const blen = parsed.lens[bi];
            b.tree.branch_slots[bi] = sl;
            b.tree.branch_base[bi] = @intCast(total);
            b.tree.branch_lens[bi] = blen;
            @memcpy(b.tree.branch_rows[bi][0..blen], parsed.rows[bi][0..blen]);
            mix[bi] = .{ .slot = sl, .start = sg.start, .rows = blen };
            for (0..blen) |j| {
                const tr = parsed.rows[bi][j];
                ids[total] = sg.tokens[tr];
                flat_draws[total] = sg.draws[tr];
                draws_buf[bi][j] = sg.draws[tr];
                if (b.tree.map[tr] == branches.unrun) b.tree.map[tr] = @intCast(total);
                total += 1;
            }
        }
        try b.window(mix[0..parsed.n_branches], ids[0..total], false);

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
        b.tree.slot = sg.slot;
        b.tree.pending = true;
        b.tree.start = sg.start;
        b.tree.tree_n = @intCast(sg.tokens.len);
        b.tree.taps_rows = @intCast(total);
        b.tree.n_branches = parsed.n_branches;
        b.tree.stats.parallel += 1;
        return;
    }

    b.tree.stats.fallbacks += 1;
    var br: branches.Resolver = .{};
    const Ctx = struct { b: *Batch, sampler: ?*samp.GpuSampler, grammar: ?*gg.Masks, br: *branches.Resolver, masks: []const u32, tree_rows: usize };
    var ctx: Ctx = .{ .b = b, .sampler = sampler, .grammar = grammar, .br = &br, .masks = sg.masks, .tree_rows = sg.tokens.len };
    const vt: branches.Chains.VTable = .{
        .run = struct {
            fn f(ptr: *anyopaque, slot: u32, start: u64, toks: []const u32, drs: []const u64, smp: ?@import("lanes").Sampling, out: []u32) anyerror!void {
                const c: *Ctx = @ptrCast(@alignCast(ptr));
                const cm = try @import("target_masks.zig").chain(c.b.gpa, c.masks, c.tree_rows, c.br.rows[0..toks.len]);
                defer c.b.gpa.free(cm);
                var one_seg = [_]iface.Segment{.{ .slot = slot, .start = start, .tokens = toks, .parents = null, .draws = drs, .sampling = smp, .masks = cm }};
                var one_out = [_][]u32{out};
                try @import("batch_target.zig").targetWindow(c.b, &one_seg, &one_out, c.sampler, c.grammar);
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
                var one_seg = [_]iface.Segment{chain};
                var one_out = [_][]u32{out};
                try @import("batch_target.zig").targetWindow(c.b, &one_seg, &one_out, c.sampler, c.grammar);
            }
        }.f,
    };
    try br.window(.{ .ptr = &ctx, .vtable = &vt }, sg, choice_out);
    b.tree.slot = sg.slot;
    b.tree.pending = false;
    b.tree.start = sg.start;
    b.tree.tree_n = br.tree_rows;
    b.tree.taps_rows = br.n;
    b.tree.n_branches = 1;
    b.tree.branch_slots[0] = sg.slot;
    b.tree.branch_lens[0] = br.n;
    @memcpy(b.tree.branch_rows[0][0..br.n], br.rows[0..br.n]);
    @memcpy(b.tree.map[0..br.tree_rows], br.of[0..br.tree_rows]);
}

/// Commit winning `path` (tree row indices starting with 0) for an active tree on `slot`.
pub fn keepTreePath(b: *Batch, slot: u32, path: []const u32) !void {
    if (b.tree.slot != slot or path.len == 0) return error.NotAChain;
    var win: ?usize = null;
    for (0..b.tree.n_branches) |bi| {
        const blen = b.tree.branch_lens[bi];
        if (path.len > blen) continue;
        var match = true;
        for (path, 0..) |tr, i| {
            if (b.tree.branch_rows[bi][i] != tr) {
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
    if (!b.tree.pending) {
        try b.keep(slot, @intCast(path.len - 1));
        return;
    }
    if (wi == 0) {
        b.tree.stats.main_wins += 1;
        try b.keep(slot, @intCast(path.len - 1));
    } else {
        b.tree.stats.sib_wins += 1;
        try takeShadow(b, slot, b.tree.branch_slots[wi], b.tree.start, @intCast(path.len - 1));
    }
    const win_base = b.tree.branch_base[wi];
    for (0..b.tree.branch_lens[wi]) |j| b.tree.map[b.tree.branch_rows[wi][j]] = win_base + @as(u32, @intCast(j));
    for (1..b.tree.n_branches) |bi| try unforkShadow(b, b.tree.branch_slots[bi]);
    b.tree.pending = false;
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
