//! The Ling engine's steps against their twins byte for byte, and the plain pass's logits against float64.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const ling = @import("ling_cuda");
const rig = @import("ling_lanes_rig.zig");
const frig = @import("ling_forward_rig.zig");
const synth = @import("ling_forward_synth.zig");

const Cover = rig.Cover;
const Engine = rig.Engine;
const F = ling.forward;

/// Kept-state ids by mark, as a direct engine pass keeps them.
const Marked = struct {
    e: *Engine,
    ids: [8]u64 = undefined,
    n: usize = 0,
    fn at(ptr: *anyopaque, pos: u32) void {
        _ = pos;
        const m: *Marked = @ptrCast(@alignCast(ptr));
        m.ids[m.n] = m.e.keepState() catch return;
        m.n += 1;
    }
};

fn logitsRows(e: *Engine, a: std.mem.Allocator, ptr: u64, rows: usize) ![]u8 {
    const out = try a.alloc(u8, rows * e.c.vocab * 2);
    try e.stream.synchronize();
    const b: cuda.DeviceBuffer = .{ .d = e.d, .ptr = ptr, .len = out.len };
    try b.download(0, out);
    return out;
}

/// A fresh pass of `ids` on `slot` with `rows`-row chunks (and `marks`), or resumed from `from`; its first token.
fn pass(e: *Engine, slot: u32, ids: []const u32, rows: usize, from: ?ling.engine.Resume, marks: ?ling.engine.Marks) !u32 {
    try e.bind(slot);
    try e.begin(null);
    e.chunk = rows;
    return e.prefill(ids, from, null, marks);
}

pub fn engineChecks(c: *Cover, e: *Engine, prompt: []const u32, w: []const u32) !void {
    const a = c.a;
    const keep_chunk = e.chunk;
    defer e.chunk = keep_chunk;
    const t10 = try pass(e, 10, prompt, 512, null, null);
    const t11 = try pass(e, 11, prompt, 37, null, null);
    const t12 = try pass(e, 12, prompt, 16, null, null);
    try c.expect(t10 == t11 and t10 == t12, "first tokens: whole {d}, 37-row chunks {d}, 16-row chunks {d}", .{ t10, t11, t12 });
    try rig.sameSeq(c, e, "prompt in 37-row chunks == whole", 11, 10);
    try rig.sameSeq(c, e, "prompt in 16-row chunks == whole", 12, 10);
    var mk: Marked = .{ .e = e };
    const marks = [_]u32{ 101, 263, 349 };
    _ = try pass(e, 13, prompt, 48, null, .{ .at = &marks, .ctx = &mk, .call = Marked.at });
    try c.expect(mk.n == marks.len, "a pass kept {d} states at marks 101, 263, 349", .{mk.n});
    for (mk.ids[0..mk.n], marks[0..mk.n]) |id, at| {
        const t = try pass(e, 14, prompt, 37, .{ .id = id, .at = at }, null);
        try c.expect(t == t10, "resumed at {d}: first token {d}, the whole pass's {d}", .{ at, t, t10 });
        try rig.sameSeq(c, e, try std.fmt.allocPrint(a, "resumed at {d} == whole", .{at}), 14, 10);
        e.dropState(id);
    }
    // a 9-row window, keep 4, a 5-row window == 9 single rows on the twin (tokens, logits, states)
    var g: [10]u32 = undefined;
    g[0] = t11;
    const lone = try a.alloc([]u8, 9);
    try e.bind(11);
    for (0..9) |r| {
        try e.verify(g[r .. r + 1], g[r + 1 .. r + 2]);
        lone[r] = try logitsRows(e, a, e.bd.logits, 1);
        try e.keep(1);
    }
    try e.bind(10);
    var got: [9]u32 = undefined;
    try e.verify(g[0..9], &got);
    const win = try logitsRows(e, a, e.bd.logits, 9);
    var same_rows = std.mem.eql(u32, &got, g[1..10]);
    for (0..9) |r| same_rows = same_rows and std.mem.eql(u8, win[r * lone[r].len ..][0..lone[r].len], lone[r]);
    try e.keep(4);
    try e.verify(g[4..9], got[0..5]);
    const win2 = try logitsRows(e, a, e.bd.logits, 5);
    same_rows = same_rows and std.mem.eql(u32, got[0..5], g[5..10]);
    for (0..5) |r| same_rows = same_rows and std.mem.eql(u8, win2[r * lone[4 + r].len ..][0..lone[4 + r].len], lone[4 + r]);
    try e.keep(5);
    try c.expect(same_rows, "a 9-row window and, after keeping 4, a 5-row window: tokens and logits == 9 single rows", .{});
    try rig.sameSeq(c, e, "9-row window, keep 4, 5-row window == 9 single rows", 10, 11);
    try sharedChecks(c, e, prompt, w);
    try capacityRefusal(c, e, prompt, w);
    try scratchRefusal(c, e, prompt, w);
    try keptSlotChecks(c, e, prompt);
    for ([_]u32{ 10, 11, 12, 13, 14 }) |s| e.release(s);
}

/// States kept on slot 2 while other streams use the cache resume on another slot and their own as a fresh pass.
fn keptSlotChecks(c: *Cover, e: *Engine, prompt: []const u32) !void {
    const a = c.a;
    const t0 = try pass(e, 3, prompt, 37, null, null);
    const ref = try logitsRows(e, a, e.bp.logits, 1);
    var mk: Marked = .{ .e = e };
    const marks = [_]u32{ 101, 263 };
    _ = try pass(e, 2, prompt, 37, null, .{ .at = &marks, .ctx = &mk, .call = Marked.at });
    try c.expect(mk.n == marks.len, "slot rows: a pass on slot 2 kept {d} states at marks 101, 263", .{mk.n});
    e.release(2);
    // other streams: another prompt on two new slots, then four decode rows on one of them
    const other = try a.dupe(u32, prompt);
    std.mem.reverse(u32, other);
    var g: [5]u32 = undefined;
    g[0] = try pass(e, 4, other, 37, null, null);
    _ = try pass(e, 5, other, 48, null, null);
    try e.bind(4);
    for (0..4) |r| {
        try e.verify(g[r .. r + 1], g[r + 1 .. r + 2]);
        try e.keep(1);
    }
    e.release(4);
    e.release(5);
    const tries = [_][2]u32{ .{ 6, 1 }, .{ 2, 1 }, .{ 2, 0 } }; // slot, mark
    for (tries) |x| {
        const at = marks[x[1]];
        const id = mk.ids[x[1]];
        const held = e.holds(id);
        const t = pass(e, x[0], prompt, 37, .{ .id = id, .at = at }, null) catch |err| {
            try c.expect(false, "slot rows: resumed at {d} on slot {d}: {s}", .{ at, x[0], @errorName(err) });
            continue;
        };
        const same = std.mem.eql(u8, try logitsRows(e, a, e.bp.logits, 1), ref);
        try c.expect(held and t == t0 and same, "slot rows: resumed at {d} on slot {d}: held {}, token {d} against {d}, same logits {}", .{ at, x[0], held, t, t0, same });
        try rig.sameSeq(c, e, try std.fmt.allocPrint(a, "slot rows: resumed at {d} on slot {d} == fresh", .{ at, x[0] }), x[0], 3);
    }
    for (mk.ids[0..mk.n]) |id| e.dropState(id);
    for ([_]u32{ 2, 3, 6 }) |s| e.release(s);
}

/// A sequence's arena as it stands: the layers' caches and states.
fn arenas(c: *Cover, e: *Engine, slot: u32) ![]u8 {
    const st = &e.seqs.items[slot].?.st.arena.buf;
    return rig.back(e, c.a, st.ptr, st.len);
}

/// Rows past the capacity refused with the arenas unchanged; the next window and a new request then equal twins'.
fn capacityRefusal(c: *Cover, e: *Engine, prompt: []const u32, w: []const u32) !void {
    const a = c.a;
    const cap = e.capacity;
    const long = try a.alloc(u32, cap + 40);
    for (long, 0..) |*x, i| x.* = prompt[i % prompt.len];
    var pend: [2]u32 = undefined;
    for (0..2) |k| { // twins at cap - 12: a pass of cap - 24 rows, a 12-row window kept whole
        const t = try pass(e, @intCast(50 + k), long[0 .. cap - 24], 512, null, null);
        var ids: [12]u32 = undefined;
        var out: [12]u32 = undefined;
        ids[0] = t;
        @memcpy(ids[1..], w[0..11]);
        try e.verify(&ids, &out);
        try e.keep(12);
        pend[k] = out[11];
    }
    try e.bind(50);
    const before = try arenas(c, e, 50);
    const q = e.seqs.items[50].?;
    const cur = try a.dupe(u1, q.st.cur);
    const pos = q.st.pos;
    var refused: usize = 0;
    // a prompt chunk of 30 rows (its KDA layers would commit in place), then a 16-row window
    e.chunk = 512;
    if (e.prefillChunk(long[0 .. cap + 18], pos, null, null)) |_| {} else |err| refused += @intFromBool(err == error.CacheFull);
    var ids: [16]u32 = undefined;
    var out: [16]u32 = undefined;
    ids[0] = pend[0];
    @memcpy(ids[1..], w[20..35]);
    if (e.verify(&ids, &out)) |_| {} else |err| refused += @intFromBool(err == error.CacheFull);
    const asked: usize = 2;
    const after = try arenas(c, e, 50);
    const same = std.mem.eql(u8, before, after) and std.mem.eql(u1, cur, q.st.cur) and q.st.pos == pos and q.st.pending == 0;
    try c.expect(refused == asked and same, "{d} of {d} requests past the capacity ({d} at {d}) refused with CacheFull, the arena ({d} bytes) and position as they were", .{ refused, asked, cap, pos, before.len });
    try afterRefusal(c, e, prompt, w, pend, 50);
}

/// The next window on twins `s` (refused) and s + 1, then a new request on `s` and on a fresh slot s + 2.
fn afterRefusal(c: *Cover, e: *Engine, prompt: []const u32, w: []const u32, pend: [2]u32, s: u32) !void {
    var got: [2][4]u32 = undefined;
    var lo: [2][]u8 = undefined;
    for (0..2) |k| {
        try e.bind(s + @as(u32, @intCast(k)));
        var win: [4]u32 = .{ pend[k], w[40], w[41], w[42] };
        try e.verify(&win, &got[k]);
        lo[k] = try logitsRows(e, c.a, e.bd.logits, 4);
        try e.keep(4);
    }
    try c.expect(std.mem.eql(u32, &got[0], &got[1]) and std.mem.eql(u8, lo[0], lo[1]), "the window after the refusals: tokens and logits == the twin's", .{});
    try rig.sameSeq(c, e, "after the refusals and a window, the twin", s, s + 1);
    const t0 = try pass(e, s, prompt, 37, null, null);
    const t2 = try pass(e, s + 2, prompt, 37, null, null);
    try c.expect(t0 == t2, "a new request on the refused slot: first token {d}, on a fresh slot {d}", .{ t0, t2 });
    try rig.sameSeq(c, e, "a new request on the refused slot == on a fresh slot", s, s + 2);
    for ([_]u32{ s, s + 1, s + 2 }) |x| e.release(x);
}

/// Scratch for half the sequences' capacity: a prompt chunk and a window past it refused, nothing changed.
fn scratchRefusal(c: *Cover, e: *Engine, prompt: []const u32, w: []const u32) !void {
    const a = c.a;
    const half = e.capacity / 2;
    const long = try a.alloc(u32, half + 40);
    for (long, 0..) |*x, i| x.* = prompt[i % prompt.len];
    var pend: [2]u32 = undefined;
    for (0..2) |k| pend[k] = try pass(e, @intCast(60 + k), long[0 .. half - 12], 512, null, null); // twins at half - 12
    var bp = try F.Buffers.init(e.d, &e.m, &e.w, 64, true, half, null);
    defer bp.deinit();
    var bd = try F.Buffers.init(e.d, &e.m, &e.w, F.window_rows, false, half, null);
    defer bd.deinit();
    try e.bind(60);
    const q = e.seqs.items[60].?;
    const before = try arenas(c, e, 60);
    const cur = try a.dupe(u1, q.st.cur);
    const pos = q.st.pos;
    var refused: usize = 0;
    const seg = [_]F.Seg{.{ .st = &q.st, .row0 = 0, .rows = 30 }}; // fits the sequence, not the scratch
    if (e.forward(&bp).run(&seg, @ptrCast(long[pos..][0..30]))) |_| {} else |err| refused += @intFromBool(err == error.CacheFull);
    const win = [_]F.Seg{.{ .st = &q.st, .row0 = 0, .rows = 16 }};
    if (e.forward(&bd).run(&win, @ptrCast(w[20..36]))) |_| {} else |err| refused += @intFromBool(err == error.CacheFull);
    const asked: usize = 2;
    const after = try arenas(c, e, 60);
    const same = std.mem.eql(u8, before, after) and std.mem.eql(u1, cur, q.st.cur) and q.st.pos == pos and q.st.pending == 0;
    try c.expect(refused == asked and same, "{d} of {d} requests past the scratch ({d} of {d}, at {d}) refused with CacheFull, the arenas and position as they were", .{ refused, asked, half, e.capacity, pos });
    try afterRefusal(c, e, prompt, w, pend, 60);
}

/// Two streams' windows in one shared forward against lone twins over 8 rounds: logits, tokens, then states.
fn sharedChecks(c: *Cover, e: *Engine, prompt: []const u32, w: []const u32) !void {
    const a = c.a;
    const pa = prompt[0..120];
    const pb = prompt[50..250];
    var pend: [2]u32 = undefined;
    for ([_]u32{ 20, 21, 22, 23 }, 0..) |slot, k| pend[k % 2] = try pass(e, slot, if (k % 2 == 0) pa else pb, 37, null, null);
    var ok = true;
    var rows_seen: usize = 0;
    for (0..8) |round| {
        var ids: [2][16]u32 = undefined;
        var outs: [2][16]u32 = undefined;
        var twin: [2][16]u32 = undefined;
        var parts: [2]ling.engine.Part = undefined;
        for (0..2) |k| {
            const rows = 1 + (round * 5 + k * 7) % 16;
            ids[k][0] = pend[k];
            for (1..rows) |r| ids[k][r] = w[(round * 13 + k * 31 + r) % w.len];
            parts[k] = .{ .slot = @intCast(20 + k), .ids = ids[k][0..rows], .out = outs[k][0..rows] };
        }
        try e.verifyShared(&parts);
        const sh = try logitsRows(e, a, e.bs.logits, parts[0].ids.len + parts[1].ids.len);
        var row0: usize = 0;
        for (0..2) |k| {
            const rows = parts[k].ids.len;
            try e.bind(@intCast(22 + k));
            try e.verify(parts[k].ids, twin[k][0..rows]);
            const lo = try logitsRows(e, a, e.bd.logits, rows);
            const V2 = e.c.vocab * 2;
            if (!std.mem.eql(u8, sh[row0 * V2 ..][0 .. rows * V2], lo) or !std.mem.eql(u32, outs[k][0..rows], twin[k][0..rows])) ok = false;
            row0 += rows;
            rows_seen += rows;
            const keep = 1 + (round * 3 + k) % rows;
            for ([_]u32{ @intCast(20 + k), @intCast(22 + k) }) |s| {
                try e.bind(s);
                try e.keep(keep);
            }
            pend[k] = outs[k][keep - 1];
        }
    }
    try c.expect(ok, "shared windows: {d} rows of 2 streams over 8 rounds (1 to 16 rows each) == lone twins' logits and tokens", .{rows_seen});
    try rig.sameSeq(c, e, "shared stream 0 after 8 rounds == its lone twin", 20, 22);
    try rig.sameSeq(c, e, "shared stream 1 after 8 rounds == its lone twin", 21, 23);
    for ([_]u32{ 20, 21, 22, 23 }) |s| e.release(s);
}

/// The plain pass serially (whole prompt, then one row at a time) with its picks; files for ling_forward.py --ids.
pub fn serial(c: *Cover, gpu: check.Gpu, e: *Engine, p: []const u32, w: []const u32, out: []const u8, ref_path: ?[]const u8) !void {
    const a = c.a;
    const ids = try a.alloc(i32, p.len + w.len - 1);
    for (ids, 0..) |*x, k| x.* = @intCast(if (k < p.len) p[k] else w[k - p.len]);
    const T = ids.len;
    const P = p.len;
    const V: usize = e.c.vocab;
    const top: usize = e.c.topk;
    var nm: usize = 0;
    for (e.main.layers) |l| nm += @intFromBool(l.ffn == .moe);
    var r: frig.Rig = .{ .gpu = gpu, .a = a, .s = e.stream, .m = &e.m, .g = &e.g };
    defer r.deinit();
    try e.bind(30);
    try e.begin(null);
    const st = &e.cur.st;
    const logits = try a.alloc(u16, T * V);
    const picks = try a.alloc(i32, nm * T * top);
    const pp = try r.zeros(nm * P * (top + 1) * 4);
    @memcpy(logits[0 .. P * V], try r.run(&e.bp, &.{.{ .st = st, .row0 = 0, .rows = P }}, ids[0..P], pp));
    const sp = try frig.sortedPicks(a, try r.back(pp, nm * P * (top + 1) * 4), nm, P, top);
    for (0..nm) |l| @memcpy(picks[l * T * top ..][0 .. P * top], sp[l * P * top ..][0 .. P * top]);
    try r.fwd(&e.bp, null).commit(st, P);
    const dp = try r.zeros(nm * (top + 1) * 4);
    for (P..T) |t| {
        @memcpy(logits[t * V ..][0..V], try r.run(&e.bd, &.{.{ .st = st, .row0 = 0, .rows = 1 }}, ids[t .. t + 1], dp));
        const one = try frig.sortedPicks(a, try r.back(dp, nm * (top + 1) * 4), nm, 1, top);
        for (0..nm) |l| @memcpy(picks[(l * T + t) * top ..][0..top], one[l * top ..][0..top]);
        try r.fwd(&e.bd, null).commit(st, 1);
    }
    e.release(30);
    var agree: usize = 0;
    for (P - 1..T) |t| {
        var best: usize = 0;
        for (0..V) |j| if (frig.bfOf(logits[t * V + j]) > frig.bfOf(logits[t * V + best])) {
            best = j;
        };
        const next: u32 = if (t + 1 < T) @intCast(ids[t + 1]) else w[w.len - 1];
        agree += @intFromBool(best == next);
    }
    try c.expect(agree == T - P + 1, "the lanes' greedy reply == the serial forward's argmax at all {d} of {d} rows", .{ agree, T - P + 1 });
    var name: [512]u8 = undefined;
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}.ids", .{out}), .data = std.mem.sliceAsBytes(ids) });
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}.picks", .{out}), .data = std.mem.sliceAsBytes(picks) });
    const path = ref_path orelse return;
    const ref = try synth.readRef(a, gpu.io, path);
    try c.expect(ref.T == T and ref.V == V and ref.forced and std.mem.eql(i32, ref.ids, ids), "reference: {d} tokens routed on these picks, the same ids", .{ref.T});
    const flipped = try a.alloc(bool, T);
    @memset(flipped, false);
    const nf = frig.flips(picks, ref.picks, nm, T, 0, T, top, flipped);
    const d64 = frig.distance(logits, ref.l64, T, V, flipped);
    const dbf = frig.distance(logits, ref.lbf, T, V, flipped);
    var bd: f64 = 0;
    var bw: f64 = 0;
    for (ref.lbf, ref.l64) |x, y| {
        bd += (x - y) * (x - y);
        bw += y * y;
    }
    const base = @sqrt(bd / bw);
    std.debug.print("RESULT   served logits vs float64 (same picks): rel L2 {e:.3}, worst row {e:.3}, argmax {d}/{d}; vs bf16 points {e:.3}; bf16 points vs float64 {e:.3}\n", .{ d64.rel, d64.worst_row, d64.argmax, T, dbf.rel, base });
    try c.expect(nf == 0 and d64.rel <= 1.5 * base and dbf.rel <= base, "served logits within 1.5x the bf16 points' rel L2 of float64 ({e:.3} <= 1.5 x {e:.3}), within it of the bf16 points", .{ d64.rel, base });
}
