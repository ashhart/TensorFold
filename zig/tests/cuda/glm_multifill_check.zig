//! glm-multifill-check (GPU): TF_GLM_MULTI_FILL's batched resumed prefill against solo chunk fills, byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

const max_prompts = 8;
const scratch = max_prompts; // a slot clear of the prompts' (0..max_prompts) for the state-keeping pass

/// One resumed prompt: its depth, the kept state it resumes there, and a distinct suffix past it.
const Prompt = struct { depth: usize, id: u64, suffix: []const u32, marks: []const u32 = &.{}, kept: usize = 0 };

/// What one arm leaves per prompt: first token, position, next window's tokens and logits.
const Rec = struct { first: u32, pos: usize, mtp_len: usize, outs: [4]u32, logits: []const u16 };

/// A fresh pass's marks keep one state at each grid depth, in order.
const Keep = struct {
    e: *@import("glm_cuda").engine.Engine,
    ids: [max_prompts]u64 = @splat(0),
    n: usize = 0,
    fn call(ctx: *anyopaque, _: u32) void {
        const k: *@This() = @ptrCast(@alignCast(ctx));
        if (k.n == max_prompts) return;
        k.ids[k.n] = k.e.keepState() catch 0;
        k.n += 1;
    }
};

fn ids(a: std.mem.Allocator, base: []const u32, p: Prompt) ![]const u32 {
    return std.mem.concat(a, u32, &.{ base[0..p.depth], p.suffix });
}

/// The slot's prompt is filled (last row drawn as `first`): its position and a verify window over the next tokens.
fn record(x: @import("glm_cuda").follow.Leader, a: std.mem.Allocator, slot: u32, first: u32, V: usize) !Rec {
    const e = x.e;
    try x.bind(slot);
    const pos = e.cur.st.pos;
    const mtp_len = e.cur.st.mtp_len;
    const win = [_]u32{ first, 101, 202, 303 };
    var outs: [4]u32 = undefined;
    try x.verify(&win, &outs, 0);
    const logits = try a.alloc(u16, win.len * V);
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(logits.ptr, e.bd.logits, logits.len * 2), "cuMemcpyDtoH");
    return .{ .first = first, .pos = pos, .mtp_len = mtp_len, .outs = outs, .logits = logits };
}

/// The solo arm: each prompt restored on its own slot and filled a chunk a call, as the knob-off path does.
fn solo(x: @import("glm_cuda").follow.Leader, a: std.mem.Allocator, base: []const u32, ps: []const Prompt, V: usize, out: []Rec, kept: []usize) !void {
    const Resume = @import("glm_cuda").engine.Resume;
    for (ps, 0..) |p, i| {
        try x.bind(@intCast(i));
        try x.begin(null);
        const full = try ids(a, base, p);
        var start = p.depth;
        var kp: Keep = .{ .e = x.e };
        defer {
            for (kp.ids[0..kp.n]) |id| if (id != 0) x.e.dropState(id);
            kept[i] = kp.n;
        }
        const first = while (true) {
            const c = try x.chunk(full, start, false, if (start == p.depth and p.id != 0) Resume{ .id = p.id, .at = p.depth } else null, null, marksOf(&kp, p));
            if (c.first) |f| break f;
            start += c.rows;
        };
        out[i] = try record(x, a, @intCast(i), first, V);
    }
    for (ps, 0..) |_, i| try x.release(@intCast(i));
}

/// The marks a prompt's fill fires, each keeping a state into `k` (null: the prompt has none).
fn marksOf(k: *Keep, p: Prompt) ?@import("glm_cuda").engine.Marks {
    return if (p.marks.len == 0) null else .{ .at = p.marks, .ctx = k, .call = Keep.call };
}

/// The batched arm: the served loop's plan (lanes_fill.plan) to the end, a pass of pieces each, then each window.
fn batched(x: @import("glm_cuda").follow.Leader, a: std.mem.Allocator, base: []const u32, ps: []const Prompt, V: usize, out: []Rec, kept: []usize, passes: *usize) !void {
    const g = @import("glm_cuda");
    const pp = g.prompt_pieces;
    const max = g.engine.max_together;
    var fulls: [max][]const u32 = undefined;
    var at: [max]usize = undefined;
    var from: [max]?g.engine.Resume = undefined;
    var keeps: [max]Keep = undefined;
    var mks: [max]?g.engine.Marks = undefined;
    var lens: [max]usize = undefined;
    var firsts: [max]?u32 = @splat(null);
    for (ps, 0..) |p, i| {
        try x.bind(@intCast(i));
        try x.begin(null);
        fulls[i] = try ids(a, base, p);
        lens[i] = fulls[i].len;
        at[i] = p.depth;
        from[i] = if (p.id != 0) .{ .id = p.id, .at = p.depth } else null;
        keeps[i] = .{ .e = x.e };
        mks[i] = marksOf(&keeps[i], p);
    }
    passes.* = 0;
    while (true) {
        var picks: [max]g.lanes_fill.Pick = undefined;
        const k = g.lanes_fill.plan(lens[0..ps.len], at[0..ps.len], &picks);
        if (k == 0) break;
        passes.* += 1;
        var pcs: [max]pp.Piece = undefined;
        var mk: [max]?g.engine.Marks = undefined;
        var fs: [max]?u32 = undefined;
        for (picks[0..k], 0..) |pk, j| {
            const i = pk.who;
            const marked = at[i] > 0 and std.mem.indexOfScalar(u32, ps[i].marks, @intCast(at[i])) != null;
            pcs[j] = .{ .slot = @intCast(i), .start = at[i], .rows = pk.end - at[i], .len = lens[i], .part = fulls[i][at[i]..@min(lens[i], pk.end + 1)], .from = from[i], .mark = marked };
            mk[j] = mks[i];
        }
        try x.prefillPieces(pcs[0..k], mk[0..k], fs[0..k]);
        for (picks[0..k], pcs[0..k], fs[0..k]) |pk, pc, f| {
            at[pk.who] = pc.start + pc.rows;
            from[pk.who] = null;
            if (f) |t| firsts[pk.who] = t;
        }
    }
    for (ps, 0..) |_, i| {
        out[i] = try record(x, a, @intCast(i), firsts[i] orelse return error.NoFirst, V);
        kept[i] = keeps[i].n;
        for (keeps[i].ids[0..keeps[i].n]) |id| if (id != 0) x.e.dropState(id);
    }
    for (ps, 0..) |_, i| try x.release(@intCast(i));
}

/// With a drafter: a state kept at a mark of a two-piece fill keeps the ring origin the pass over `len` ids left.
fn drafterRing(x: @import("glm_cuda").follow.Leader, a: std.mem.Allocator, base: []const u32) !void {
    const g = @import("glm_cuda");
    const e = x.e;
    const C = g.engine.prompt_rows;
    if (!e.snap_drafter) { // the ring is kept in snapshots at TP=1 or with request starts only
        std.debug.print("FAIL multifill drafter: kept states carry no DFlash2 ring here; run with TF_GLM_REQUEST_STARTS=1\n", .{});
        return error.DrafterRingNotKept;
    }
    const full = try a.dupe(u32, base[0 .. C + 300]);
    const marks = [_]u32{@intCast(C)};
    const want: i64 = @as(i64, @intCast(full.len)) - g.dflash.WIN; // the pass tapped only its last WIN rows
    if (want <= 0 or want >= C) return error.TestFailed; // else the origin would equal 0 or the mark
    var mtp: [2]usize = undefined;
    for (0..2) |arm| { // arm 0: solo chunk fills and resume, arm 1: pieces and a pieces resume
        var keep: Keep = .{ .e = e };
        try x.bind(0);
        try x.begin(null);
        e.pass_len = 0; // a stale value, as a pass that never set it leaves
        const mk: g.engine.Marks = .{ .at = &marks, .ctx = &keep, .call = Keep.call };
        var start: usize = 0;
        if (arm == 0) {
            while (true) {
                const c = try x.chunk(full, start, false, null, null, mk);
                if (c.first != null) break;
                start += c.rows;
            }
        } else {
            var firsts: [1]?u32 = .{null};
            while (firsts[0] == null) {
                var picks: [g.engine.max_together]g.lanes_fill.Pick = undefined;
                var at: [1]usize = .{start};
                var lens: [1]usize = .{full.len};
                if (g.lanes_fill.plan(&lens, &at, &picks) == 0) break;
                const rows = picks[0].end - start;
                const pc: [1]g.prompt_pieces.Piece = .{.{ .slot = 0, .start = start, .rows = rows, .len = full.len, .part = full[start..@min(full.len, picks[0].end + 1)], .mark = start == C }};
                const mks: [1]?g.engine.Marks = .{mk};
                try x.prefillPieces(&pc, &mks, &firsts);
                start += rows;
            }
        }
        try x.bind(0);
        mtp[arm] = e.cur.st.mtp_len;
        try x.release(0);
        if (keep.n != 1 or keep.ids[0] == 0) return error.TestFailed;
        const id = keep.ids[0];
        const kept = if (e.snaps.get(id)) |sn| sn.drafter_from else null;
        if (kept != want) {
            std.debug.print("FAIL multifill drafter: arm {d} kept ring origin {any}, wanted {d}\n", .{ arm, kept, want });
            return error.TestFailed;
        }
        try x.bind(1);
        try x.begin(null);
        if (arm == 0) {
            var at: usize = C;
            while (true) {
                const c = try x.chunk(full, at, false, if (at == C) g.engine.Resume{ .id = id, .at = C } else null, null, null);
                if (c.first != null) break;
                at += c.rows;
            }
        } else {
            const pc: [1]g.prompt_pieces.Piece = .{.{ .slot = 1, .start = C, .rows = full.len - C, .len = full.len, .part = full[C..], .from = .{ .id = id, .at = C } }};
            const mks: [1]?g.engine.Marks = .{null};
            var firsts: [1]?u32 = .{null};
            try x.prefillPieces(&pc, &mks, &firsts);
            if (firsts[0] == null) return error.TestFailed;
        }
        const from = (try e.drafter.?.snapshotSlot(1)).from;
        if (from != want) {
            std.debug.print("FAIL multifill drafter: arm {d} resumed with ring origin {d}, wanted {d}\n", .{ arm, from, want });
            return error.TestFailed;
        }
        try x.release(1);
        e.dropState(id);
    }
    if (mtp[0] != mtp[1]) {
        std.debug.print("FAIL multifill drafter: MTP rows after the fill differ, solo {d} pieces {d}\n", .{ mtp[0], mtp[1] });
        return error.TestFailed;
    }
    check.pass("multifill drafter: a state kept at a mark and resumed by a solo chunk fill and by pieces holds ring origin {d}, and no MTP rows", .{want});
}

/// Two records equal: same first token, position, window tokens and logits.
fn same(x: Rec, y: Rec) bool {
    return x.first == y.first and x.pos == y.pos and x.mtp_len == y.mtp_len and std.mem.eql(u32, &x.outs, &y.outs) and std.mem.eql(u16, x.logits, y.logits);
}

/// `drafter_dir`: DFlash2's folder, loaded so the check reaches the drafter paths.
pub fn multifillCheck(gpu: Gpu, checkpoint: []const u8, rank: c_int, world: c_int, id_path: []const u8, drafter_dir: ?[]const u8) !void {
    const glm = @import("glm_cuda");
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, &lib, rank, world, id_path);
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    const set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    const capacity = 1 << 16;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, &lib, comm, @intCast(rank), @intCast(world), .{ .capacity = capacity, .mtp = true, .settings = set, .drafter = drafter_dir != null });
    defer e.deinit();
    if (drafter_dir) |dd| e.drafter = try glm.dflash_load.load(gpu.gpa, gpu.io, e, dd, @intCast(rank), @intCast(world), 4);
    var link = try glm.follow.Link.init(gpu.gpa, gpu.d, &lib, comm, e.stream, capacity);
    defer link.deinit();
    if (rank != 0) {
        try glm.follow.follow(e, &link);
        check.pass("rank {d} followed rank 0's solo and batched resumed prompt passes", .{rank});
        return;
    }
    const x: glm.follow.Leader = .{ .e = e, .link = &link };
    defer x.end() catch {};
    try x.snapshots(2 << 30);
    const V = e.share.vocab.len();

    // one shared prefix; keep states at the chunk grid's depths (a mark fires at a chunk start)
    const C = glm.engine.prompt_rows;
    const base = try a.alloc(u32, 3 * C + 352);
    for (base, 0..) |*u, j| u.* = @intCast(100 + (j * 7919) % 5000);
    const mark_at = [_]u32{ @intCast(C), @intCast(2 * C), @intCast(3 * C) };
    var keep: Keep = .{ .e = e };
    try x.bind(scratch);
    try x.begin(null);
    var start: usize = 0;
    while (true) {
        const c = try x.chunk(base, start, false, null, null, glm.engine.Marks{ .at = &mark_at, .ctx = &keep, .call = Keep.call });
        if (c.first != null) break;
        start += c.rows;
    }
    try x.release(scratch);
    if (keep.n != mark_at.len or keep.ids[0] == 0 or keep.ids[1] == 0 or keep.ids[2] == 0) {
        std.debug.print("FAIL multifill: kept {d} of {d} states (ids {d}/{d}/{d})\n", .{ keep.n, mark_at.len, keep.ids[0], keep.ids[1], keep.ids[2] });
        return error.TestFailed;
    }

    // suffix seeds: distinct per prompt so the forks never share a first token or a window
    const S = struct {
        fn make(al: std.mem.Allocator, seed: usize, n: usize) ![]u32 {
            const s = try al.alloc(u32, n);
            for (s, 0..) |*u, j| u.* = @intCast(200 + (j * 6007 + seed * 101) % 4000);
            return s;
        }
    };
    const deep = keep.ids[2]; // the forks cell: several short suffixes off one long prefix
    const ps = [_]Prompt{
        .{ .depth = 3 * C, .id = deep, .suffix = try S.make(a, 1, 20) },
        .{ .depth = 3 * C, .id = deep, .suffix = try S.make(a, 2, 20) },
        .{ .depth = 3 * C, .id = deep, .suffix = try S.make(a, 3, 20) },
        .{ .depth = 3 * C, .id = deep, .suffix = try S.make(a, 4, 20) },
        .{ .depth = C, .id = keep.ids[0], .suffix = try S.make(a, 5, 20) }, // dense, a different depth
        .{ .depth = 2 * C, .id = keep.ids[1], .suffix = try S.make(a, 6, 40) }, // longer
        // marked at each prompt's second piece start (resumed and fresh)
        .{ .depth = C, .id = keep.ids[0], .suffix = try S.make(a, 7, C + 300), .marks = &.{@intCast(2 * C)} },
        .{ .depth = 0, .id = 0, .suffix = try S.make(a, 8, C + 200), .marks = &.{@intCast(C)} },
    };

    var rsolo: [ps.len]Rec = undefined;
    var rbatch: [ps.len]Rec = undefined;
    var rred: [ps.len]Rec = undefined;
    var ksolo: [ps.len]usize = undefined;
    var kbatch: [ps.len]usize = undefined;
    var passes: usize = 0;
    try solo(x, a, base, &ps, V, &rsolo, &ksolo);
    try batched(x, a, base, &ps, V, &rbatch, &kbatch, &passes);
    if (passes < 2) { // the marked prompts' second pieces need a later pass
        std.debug.print("FAIL multifill: expected a multi-pass plan over the marked prompts, got {d} pass(es)\n", .{passes});
        return error.TestFailed;
    }
    if (ksolo[ps.len - 2] != 1 or ksolo[ps.len - 1] != 1) { // each mark fires in the solo reference
        std.debug.print("FAIL multifill: the solo reference kept {any}, wanted one state at each marked prompt\n", .{ksolo});
        return error.TestFailed;
    }
    if (!std.mem.eql(usize, &ksolo, &kbatch)) {
        std.debug.print("FAIL multifill: states kept by marks differ, solo {any} batched {any}\n", .{ ksolo, kbatch });
        return error.TestFailed;
    }

    // red control: one fork's last suffix token changed; its records must differ and no other piece may move
    var red = ps;
    const rs = try a.dupe(u32, ps[0].suffix);
    rs[rs.len - 1] = if (rs[rs.len - 1] == 4321) 4322 else 4321;
    red[0].suffix = rs;
    var kred: [ps.len]usize = undefined;
    var pred: usize = 0;
    try batched(x, a, base, &red, V, &rred, &kred, &pred);

    var fails: usize = 0;
    for (rsolo, rbatch, 0..) |s, b, i| {
        if (!same(s, b)) {
            std.debug.print("FAIL multifill: prompt {d} (depth {d}, suffix {d}) batched differs from solo (first {d}/{d}, pos {d}/{d})\n", .{ i, ps[i].depth, ps[i].suffix.len, s.first, b.first, s.pos, b.pos });
            fails += 1;
        }
    }
    for (rbatch, rred, 0..) |b, r, i| {
        const eq = same(b, r);
        if (i == 0 and eq) {
            std.debug.print("FAIL multifill: the red control (prompt 0's suffix changed) left its first token, window and logits unchanged\n", .{});
            fails += 1;
        }
        if (i != 0 and !eq) {
            std.debug.print("FAIL multifill: prompt 0's change bled into prompt {d} (pieces are not independent)\n", .{i});
            fails += 1;
        }
    }
    for ([_]u64{ keep.ids[0], keep.ids[1], keep.ids[2] }) |id| e.dropState(id);
    if (fails != 0) return error.TestFailed;
    if (drafter_dir != null) try drafterRing(x, a, base);
    check.pass("multifill at TP={d}: {d} prompts, marked pieces and a multi-pass plan included (four forks of one depth-{d} state, a dense depth-{d}, one longer) batched in one pass equal their solo chunk fills in first token, window tokens and logits, and their positions; the red control differed only on its own piece", .{ world, ps.len, 3 * C, C });
}
