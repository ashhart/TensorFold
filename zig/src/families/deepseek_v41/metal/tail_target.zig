//! Disaggregated 3-node Metal tail target driver: MCDMA front RPC, C1 lockstep KV sync, and chunked CED replay.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const forward = @import("forward.zig");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const tail_input = @import("tail_input.zig");
const pick = @import("pick.zig");
const picks = @import("picks.zig");
const round_prof = @import("round_prof.zig");
const Slot = @import("target_slot.zig").Slot;

const front_rpc = host.front_rpc;
const front_sync = host.front_sync;
const iface = host.iface;
const lanes = host.lanes;
const Allocator = std.mem.Allocator;
const R = pipelines.max_rows;

/// Owned front-stage RPC client + lockstep KV synchronization state attached to a tail `Target`.
pub const FrontState = struct {
    gpa: Allocator,
    client: *front_rpc.Client,
    sync: front_sync.FrontSync,
    timing: bool,

    pub fn init(gpa: Allocator, client: *front_rpc.Client, timing: bool) !*FrontState {
        const fs = try gpa.create(FrontState);
        fs.* = .{
            .gpa = gpa,
            .client = client,
            .sync = front_sync.FrontSync.init(gpa),
            .timing = timing,
        };
        return fs;
    }

    pub fn deinit(fs: *FrontState) void {
        fs.sync.deinit();
        fs.client.shutdown() catch {};
        fs.client.close();
        fs.gpa.destroy(fs);
    }

    pub fn ops(fs: *FrontState) front_sync.Ops {
        return .{
            .ptr = fs.client,
            .keep = keepOp,
            .drop = dropOp,
            .reset = resetOp,
        };
    }

    fn keepOp(ptr: *anyopaque, accepted: u32) anyerror!u32 {
        const c: *front_rpc.Client = @ptrCast(@alignCast(ptr));
        return c.keep(accepted);
    }

    fn dropOp(ptr: *anyopaque) anyerror!void {
        const c: *front_rpc.Client = @ptrCast(@alignCast(ptr));
        return c.drop();
    }

    fn resetOp(ptr: *anyopaque) anyerror!void {
        const c: *front_rpc.Client = @ptrCast(@alignCast(ptr));
        return c.reset();
    }
};

fn installKvChunk(ctx: *anyopaque, first: u32, pool: []const front_rpc.PoolRow, keys: []const front_rpc.KeyRow) anyerror!void {
    const slot: *const kv.Slot = @ptrCast(@alignCast(ctx));
    try tail_input.installCacheRows(slot, first, pool, keys);
}

/// Run a <= R (16) row slice of a tail forward on Metal (CED replay chunk or decode/verify window).
fn runTailSlice(t: anytype, s: *Slot, pos: u32, input: tail_input.Input, rows: u32, wlo: u32, run_head: bool, rec: ?*round_prof.Round) !void {
    const e = t.env;
    try input.install(&s.kv, &t.b, e.s, rows);
    try e.s.writeRowsFloor(e.c, pos, rows, wlo);
    if (rec) |r| r.lap(.prepare);
    const x: ctx_.Ctx = .{
        .c = e.c,
        .p = e.p,
        .s = e.s,
        .slot = &s.kv,
        .tables = e.tables,
        .p0 = pos,
        .rows = rows,
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try forward.runTail(&x, e.queue, e.model, &t.b, .{ .ctx = undefined }, rec, run_head);
}

/// Disaggregated prefill: front stage runs CED prefill on layers 0..31, streams missing layer-20 KV + replay tail.
pub fn prefill(t: anytype, fs: *FrontState, slot: u32, ids: []const u32, smp: ?lanes.Sampling, draw: u64) !u32 {
    if (slot != 0 or slot >= t.slots.len) return error.NoSlot;
    const s = &t.slots[slot];
    const c = t.env.c;
    if (s.live or s.filling) return error.SlotLive;
    if (ids.len == 0) return error.EmptyPrompt;
    if (ids.len >= t.opt.limit) return error.PastLimit;
    for (ids) |id| if (id >= c.vocab) return error.BadToken;

    const keep_kv = fs.sync.prefixHit(ids);
    fs.sync.beginPrefill();
    try fs.client.reset();
    t.stats.prompts += 1;

    if (ids.len > 1) {
        const res = try fs.client.prefill(ids[0 .. ids.len - 1], keep_kv, &s.kv, installKvChunk);
        if (res.tail_m > 0) {
            // Replay tail in <= R (16) row chunks with SWA lower bound wlo = tail_r0 so layers 32..39 SWA rings match.
            var done: u32 = 0;
            while (done < res.tail_m) {
                const n: u32 = @min(R, res.tail_m - done);
                const pos = res.tail_r0 + done;
                const d_usize: usize = done;
                const n_usize: usize = n;
                const cands: ?[]const i32 = if (res.candidates) |ca|
                    ca[d_usize * front_rpc.cand_blocks ..][0 .. n_usize * front_rpc.cand_blocks]
                else
                    null;
                runTailSlice(t, s, pos, .{
                    .position = pos,
                    .residual = res.residual[d_usize * front_rpc.residual_words_per_row ..][0 .. n_usize * front_rpc.residual_words_per_row],
                    .premix = res.premix[d_usize * front_rpc.premix_words_per_row ..][0 .. n_usize * front_rpc.premix_words_per_row],
                    .pool = res.tail_pool[d_usize..][0..n_usize],
                    .index = res.tail_keys[d_usize..][0..n_usize],
                    .candidates = cands,
                    .ced_replay = true,
                }, n, res.tail_r0, false, null) catch |err| return t.fail(err);
                s.base = pos;
                s.rows = n;
                t.commitTaps(s, n);
                done += n;
            }
        }
    }

    const last_pos: u32 = @intCast(ids.len - 1);
    const want_cand = ids.len > 16384;
    const win = try fs.client.window(last_pos, ids[ids.len - 1 .. ids.len], want_cand);
    runTailSlice(t, s, last_pos, .{
        .position = last_pos,
        .residual = win.residual,
        .premix = win.premix,
        .pool = win.pool,
        .index = win.keys,
        .candidates = win.candidates,
    }, 1, 0, true, null) catch |err| return t.fail(err);
    _ = try fs.client.keep(0);
    fs.sync.recordPrefill(ids);

    s.base = last_pos;
    s.rows = 1;
    t.commitTaps(s, 1);
    s.hist.clearRetainingCapacity();
    try s.hist.appendSlice(t.a, ids);
    s.high = @max(s.high, ids.len);
    s.resumed = keep_kv;
    s.open = false;
    s.live = true;
    s.whole = true;
    t.stats.prompt_rows += ids.len - keep_kv;
    t.stats.cached_rows += keep_kv;
    if (keep_kv > 0) t.stats.hits += 1;
    t.fillPromptTaps(s, @intCast(ids.len));
    const choice = try pick.choose(t, t.b.logitsOf(c, 1)[0..c.vocab], draw, smp);
    s.base = ids.len;
    return choice;
}

/// Disaggregated decode/verify window: defensive C1 flush -> front RPC -> Metal tail layers 32..39 -> sample.
pub fn windowGroup(t: anytype, fs: *FrontState, group: []const iface.Segment, choices: [][]u32) !void {
    if (group.len != 1 or group[0].slot != 0) return error.NoSlot;
    const g = group[0];
    const out = choices[0];
    const s = &t.slots[0];
    const c = t.env.c;
    const V: usize = c.vocab;
    const n: u32 = @intCast(g.tokens.len);
    if (!s.live) return error.SlotNotLive;
    if (g.start != s.hist.items.len) return error.PositionMismatch;
    if (n == 0 or n > R or g.draws.len != n or out.len < n) return error.BadRows;
    if (g.start + n > s.kv.limit) return error.PastLimit;
    if (g.parents) |ps| for (ps, 0..) |q, r| if (q != @as(i32, @intCast(r)) - 1) return error.TreeWindow;
    for (g.tokens) |id| if (id >= c.vocab) return error.BadToken;

    var rec: ?round_prof.Round = if (t.prof) |p| p.begin(1, n) else null;
    // C1 defensive flush: if the prior window skipped keep(), commit all pending rows on the front stage first.
    try fs.sync.beforeWindow(fs.ops());
    if (s.open) t.commitTaps(s, s.rows);
    s.whole = false;

    const pos: u32 = @intCast(g.start);
    const want_cand = pos + n > 16384;
    const t0: f64 = if (fs.timing) mtl.clock.seconds() else 0;
    const win = try fs.client.window(pos, g.tokens, want_cand);
    const t1: f64 = if (fs.timing) mtl.clock.seconds() else 0;
    runTailSlice(t, s, pos, .{
        .position = pos,
        .residual = win.residual,
        .premix = win.premix,
        .pool = win.pool,
        .index = win.keys,
        .candidates = win.candidates,
    }, n, 0, true, if (rec) |*r| r else null) catch |err| return t.fail(err);
    if (fs.timing) {
        const t2 = mtl.clock.seconds();
        std.log.info("3node verify: pos={d} rows={d} front_rdma={d:.2}ms tail={d:.2}ms", .{
            pos,
            n,
            (t1 - t0) * 1e3,
            (t2 - t1) * 1e3,
        });
    }
    fs.sync.afterWindow(g.tokens);

    try s.hist.appendSlice(t.a, g.tokens);
    s.high = @max(s.high, s.hist.items.len);
    const lg = t.b.logitsOf(c, n);
    const keyed = if (g.sampling) |smp| smp.temperature > 0 and n > 1 else false;
    if (keyed) try picks.keyed(lg[0 .. n * V], g.draws, g.sampling.?, t.pick_vals, t.pick_ids, out[0..n]) else {
        for (0..n) |r| out[r] = try pick.choose(t, lg[r * V ..][0..V], g.draws[r], g.sampling);
    }
    s.base = g.start;
    s.rows = n;
    s.open = true;
    s.after_prompt = false;
    s.whole = true;
    t.stats.windows += 1;
    t.stats.rows += n;
    t.stats.launches += 1;
    if (rec) |*r| {
        r.lap(.choose);
        r.end();
    }
}

/// Disaggregated keep: always commits on front stage including 100%-acceptance (`kept == rows`) to avoid KV desync.
pub fn keep(t: anytype, fs: *FrontState, slot: u32, path: []const u32) !void {
    if (slot != 0 or slot >= t.slots.len) return error.NoSlot;
    const s = &t.slots[0];
    if (!s.open) return error.NoWindow;
    for (path, 0..) |r, i| if (r != i) return error.NotAPath;
    if (path.len == 0 or path.len > s.rows) return error.NotAPath;
    s.open = false;
    const m: u32 = @intCast(path.len);
    t.commitTaps(s, m);
    const committed: ?[]const u32 = if (m < s.rows) s.hist.items[@intCast(s.base)..@intCast(s.base + m)] else null;
    try fs.sync.keep(fs.ops(), m, s.rows, committed);
    if (m == s.rows) return;
    s.hist.shrinkRetainingCapacity(@intCast(s.base + m));
    t.stats.rewinds += 1;
}

/// Disaggregated release: clear pending tracking and reset front stage.
pub fn release(t: anytype, fs: *FrontState, slot: u32) void {
    if (slot != 0 or slot >= t.slots.len) return;
    const s = &t.slots[0];
    fs.sync.release(fs.ops());
    if (!s.live) return;
    s.live = false;
    if (s.open) t.commitTaps(s, s.rows);
    s.open = false;
}
