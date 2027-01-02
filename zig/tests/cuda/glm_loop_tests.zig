//! GLM-5.4's layer runs on a small random checkpoint against the transformers model's hidden rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

const tail = 8; // the reference keeps each pass's last rows
const Prompt = struct { name: []const u8, len: usize };
const prompts = [_]Prompt{ .{ .name = "short", .len = 100 }, .{ .name = "window", .len = 128 }, .{ .name = "long", .len = 2300 }, .{ .name = "wrap", .len = 2500 } };

/// Squared distances from the fp32 reference, summed over rows: this engine's, its bf16 run's, and fp32's own size.
const Sums = struct {
    ours: f64 = 0,
    theirs: f64 = 0,
    size: f64 = 0,

    fn add(s: *Sums, got: []const f32, near: []const f32, want: []const f32) void {
        for (got, near, want) |g, n, w| {
            s.ours += (@as(f64, g) - w) * (@as(f64, g) - w);
            s.theirs += (@as(f64, n) - w) * (@as(f64, n) - w);
            s.size += @as(f64, w) * w;
        }
    }

    /// Our distance is at most `most` times the bf16 reference's: the same arithmetic in another order.
    fn within(s: Sums, most: f64, name: []const u8) !void {
        const ours = @sqrt(s.ours / s.size);
        const theirs = @sqrt(s.theirs / s.size);
        try check.expect(ours <= most * theirs, "{s}: {e:.3} from fp32, the bf16 reference {e:.3}", .{ name, ours, theirs });
        check.pass("{s}: {e:.3} from fp32, the bf16 reference {e:.3}", .{ name, ours, theirs });
    }
};

fn floats(a: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8) ![]f32 {
    const x = try ck.get(name);
    const out = try a.alloc(f32, x.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), x.bytes);
    return out;
}

/// The last row's picked tokens, as the last layer attended them, against the fp32 reference's.
fn picks(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, fp32: *core.Checkpoint, name: []const u8, layer: u32, rows: usize) !void {
    const w = e.c.i_topk;
    const lists = if (layer < e.c.loop.prelude) e.bp.dsa else e.bp.loop.?.lists(&e.c, e.bp.dsa, layer);
    var count: i32 = 0;
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(&count, lists.counts + (rows - 1) * 4, 4), "cuMemcpyDtoH");
    const got = try a.alloc(i32, w);
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(got.ptr, lists.tokens + (rows - 1) * w * 4, w * 4), "cuMemcpyDtoH");
    const x = try fp32.get(try std.fmt.allocPrint(a, "{s}.step0.picks{d}", .{ name, layer }));
    const want = try a.alloc(i32, x.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(want), x.bytes);
    var seen: std.AutoHashMapUnmanaged(i32, void) = .empty;
    for (want) |t| try seen.put(a, t, {});
    var other: usize = 0;
    for (got[0..@intCast(count)]) |t| other += @intFromBool(!seen.contains(t));
    std.debug.print("{s} after run {d}: {d} picks, {d} of them not the reference's\n", .{ name, layer, count, other });
}

const Refs = struct { fp32: *core.Checkpoint, bf16: *core.Checkpoint };

/// Next tokens other than the fp32 reference's: this engine's, and the reference's own bf16 run's.
const Tokens = struct {
    rows: usize = 0,
    ours: usize = 0,
    theirs: usize = 0,
    row: []f32 = &.{}, // a reference logits row, reused from step to step
    seen: std.crypto.hash.sha2.Sha256 = .init(.{}), // each pass's last row and token

    /// The token of the logits row at `at`, made from the row at `hidden`, against step `step` of the reference `name`.
    fn add(t: *Tokens, a: std.mem.Allocator, e: *glm.engine.Engine, refs: Refs, at: u64, hidden: u64, name: []const u8, step: usize) !void {
        const V = e.c.vocab;
        if (t.row.len == 0) t.row = try a.alloc(f32, V);
        var got: [1]u32 = undefined;
        try e.draw(at, 1, step, 0, &got); // greedy, over every share of the vocabulary
        const last = try a.alloc(u8, e.c.hidden * 2);
        try e.stream.synchronize();
        try cuda.memory.download(e.d, hidden, last);
        t.seen.update(last);
        t.seen.update(std.mem.asBytes(&got));
        const key = try std.fmt.allocPrint(a, "{s}.logits", .{name});
        var picked: [2]usize = undefined;
        for (&picked, [_]*core.Checkpoint{ refs.fp32, refs.bf16 }) |*y, ck| {
            const x = try ck.get(key);
            @memcpy(std.mem.sliceAsBytes(t.row), x.bytes[step * V * 4 ..][0 .. V * 4]);
            y.* = std.mem.indexOfMax(f32, t.row);
        }
        t.rows += 1;
        t.ours += @intFromBool(got[0] != picked[0]);
        t.theirs += @intFromBool(picked[1] != picked[0]);
    }

    /// At most 1.25 times the bf16 run's misses: near ties fall either way.
    fn within(t: Tokens, name: []const u8) !void {
        try check.expect(t.ours * 4 <= t.theirs * 5, "{s}: {d} of {d} tokens are not fp32's, the bf16 reference {d}", .{ name, t.ours, t.rows, t.theirs });
        check.pass("{s}: {d} of {d} tokens are fp32's, the bf16 reference {d}", .{ name, t.rows - t.ours, t.rows, t.rows - t.theirs });
        var seen = t.seen;
        std.debug.print("rows and tokens of {d} passes: sha256 {s}\n", .{ t.rows, std.fmt.bytesToHex(seen.finalResult(), .lower) });
    }
};

/// The last `n` of `rows` rows at `hidden` against the reference's `name`: at most 1.5 times its bf16 run's distance.
fn compare(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, refs: Refs, hidden: u64, rows: usize, n: usize, name: []const u8, pooled: *Sums) !void {
    const D = e.c.hidden;
    const half = try a.alloc(u16, n * D);
    const got = try a.alloc(f32, n * D);
    try e.stream.synchronize();
    try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(half.ptr, hidden + (rows - n) * D * 2, half.len * 2), "cuMemcpyDtoH");
    for (got, half) |*f, h| f.* = @bitCast(@as(u32, h) << 16);
    const all = try floats(a, refs.fp32, name);
    const want = all[all.len - got.len ..];
    const near = try floats(a, refs.bf16, name);
    var one: Sums = .{};
    one.add(got, near[near.len - got.len ..], want);
    pooled.add(got, near[near.len - got.len ..], want);
    try one.within(1.5, name);
}

/// The second key set of one looped layer, row by row as each was first listed: later lists must reach the same bytes.
const Shadow = struct {
    layer: u32,
    rows: std.AutoHashMapUnmanaged(usize, []const u8) = .empty,

    /// The last row's list at position `q`: the first cycle's keys, then the last 128 positions' own rows, unchanged.
    fn verify(x: *Shadow, gpu: Gpu, a: std.mem.Allocator, f: *const glm.forward.Forward, e: *glm.engine.Engine, rows: usize) !void {
        const c = &e.c;
        const r = f.ranks[0];
        const k: glm.dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops() };
        try glm.loop.keyLists(k, f.stream, r, x.layer, rows);
        try f.stream.synchronize();
        const q = r.st.pos + rows - 1;
        const w = c.keyWidth() + c.loop.window;
        const list = try a.alloc(i32, w);
        var count: i32 = 0;
        try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(&count, r.b.dsa.counts + (rows - 1) * 4, 4), "cuMemcpyDtoH");
        try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(list.ptr, r.b.dsa.tokens + (rows - 1) * w * 4, w * 4), "cuMemcpyDtoH");
        const own = @min(q + 1, c.loop.window);
        const first = @min(q + 1, c.keyWidth());
        try check.expect(count == first + own, "layer {d} at {d}: {d} keys, not {d} and {d}", .{ x.layer, q, count, first, own });
        for (list[0..first], 0..) |t, i| try check.expect(t >= 0 and t <= q and (q >= c.keyWidth() or t == i), "layer {d} at {d}: key {d} is row {d}", .{ x.layer, q, i, t });
        for (list[first..][0..own], 0..) |t, i| {
            const p = q + 1 - own + i;
            const row = try a.alloc(u8, c.latentRow() * 2);
            const at = @as(i64, @intCast(r.st.caches[x.layer].lc)) + @as(i64, t) * @as(i64, @intCast(row.len));
            try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(row.ptr, @intCast(at), row.len), "cuMemcpyDtoH");
            const had = try x.rows.getOrPut(a, p);
            if (!had.found_existing) {
                try check.expect(!std.mem.allEqual(u8, row, 0), "layer {d} at {d}: position {d}'s own key was never written", .{ x.layer, q, p });
                had.value_ptr.* = row;
            } else try check.expect(std.mem.eql(u8, had.value_ptr.*, row), "layer {d} at {d}: position {d}'s own key is not the row written for it", .{ x.layer, q, p });
        }
    }
};

/// One-token steps on the reference's ids from the prompt's end; with `drafts`, wrong rows follow each and are dropped.
fn steps(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, refs: Refs, p: Prompt, ids: []const u32, drafts: usize, shadows: []Shadow, tokens: *Tokens) !void {
    var one: [1]glm.forward.Rank = undefined;
    const f = e.view(&e.bd, &one);
    var pooled: Sums = .{};
    for (1..141) |step| {
        var window: [8]i32 = @splat(7);
        window[0] = @intCast(ids[p.len + step - 1]);
        try f.run(window[0 .. 1 + drafts]);
        try tokens.add(a, e, refs, e.bd.logits, e.bd.hidden, p.name, step);
        for ([_]usize{ 1, 27, 28, 29, 60, 61, 62, 140 }) |s| if (s == step)
            try compare(gpu, a, e, refs, e.bd.hidden, 1, 1, try std.fmt.allocPrint(a, "{s}.step{d}.final", .{ p.name, step }), &pooled);
        if (drafts == 0) for (shadows) |*x| try x.verify(gpu, a, &f, e, 1);
        try f.commit(1);
    }
    try pooled.within(1, try std.fmt.allocPrint(a, "{s}: the steps together", .{p.name})); // one row's near-tied picks average out
}

/// The gate on rows from tiny to large against float64: a row near torch's epsilon shows which one the norm adds.
fn gate(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine) !void {
    const D = e.c.hidden;
    const sizes = [_]f32{ 1e-4, 1e-3, 0.05, 1, 40 };
    var rng = std.Random.DefaultPrng.init(54);
    const r = rng.random();
    const half = struct {
        fn of(v: f32) u16 {
            return core.bf16_round.bits(v);
        }
        fn up(h: u16) f64 {
            return @as(f32, @bitCast(@as(u32, h) << 16));
        }
    };
    const x0 = try a.alloc(u16, sizes.len * D);
    const x = try a.alloc(u16, sizes.len * D);
    const w = try a.alloc(u16, D + 1);
    for (x0, x, 0..) |*u, *v, i| {
        u.* = half.of(sizes[i / D] * r.floatNorm(f32));
        v.* = half.of(sizes[i / D] * r.floatNorm(f32));
    }
    for (w[0..D]) |*v| v.* = half.of(2 * r.floatNorm(f32) / @sqrt(@as(f32, @floatFromInt(D))));
    w[D] = half.of(0.25);
    var dx0 = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x0));
    defer dx0.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x));
    defer dx.free();
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(w));
    defer dw.free();
    try glm.loop.gateRows(e.m.ops(), e.stream, dx0.ptr, dx.ptr, dw.ptr, D, sizes.len);
    try e.stream.synchronize();
    const got = try a.alloc(u16, x.len);
    try dx.download(0, std.mem.sliceAsBytes(got));
    for (sizes, 0..) |size, row| {
        var squares: f64 = 0;
        var dot: f64 = 0;
        for (x0[row * D ..][0..D], w[0..D]) |u, v| {
            squares += half.up(u) * half.up(u);
            dot += half.up(u) * half.up(v);
        }
        const z = dot / @sqrt(squares / @as(f64, @floatFromInt(D)) + 0x1p-23) + half.up(w[D]);
        const beta = 1 / (1 + @exp(-z));
        for (0..D) |i| {
            const u = half.up(x0[row * D + i]);
            const v = half.up(x[row * D + i]);
            const want = u + beta * (v - u);
            // half a bf16 step of the rounding, and as much again for the fp32 sums at the inputs' size
            const room = (@abs(want) + (@abs(u) + @abs(v)) * 0x1p-10) * 0x1p-7;
            try check.expect(@abs(half.up(got[row * D + i]) - want) <= room, "gate at size {e}: value {d} is {e}, not {e}", .{ size, i, half.up(got[row * D + i]), want });
        }
    }
    check.pass("gate: {d} rows from {e} to {e} within a bf16 step of float64", .{ sizes.len, sizes[0], sizes[sizes.len - 1] });
}

/// The hidden row of each of `out.len` one-token steps on `ids`, as stored.
fn trail(gpu: Gpu, e: *glm.engine.Engine, ids: []const u32, out: [][]u16) !void {
    var one: [1]glm.forward.Rank = undefined;
    const f = e.view(&e.bd, &one);
    for (out, ids[0..out.len]) |row, id| {
        try f.run(&.{@intCast(id)});
        try f.commit(1);
        try e.stream.synchronize();
        try gpu.d.check(gpu.d.api.cuMemcpyDtoH_v2(row.ptr, e.bd.hidden, row.len * 2), "cuMemcpyDtoH");
    }
}

/// Every rank runs this check, so each keeps and drops its own state: rank 0 has nothing to tell the others.
fn keepHere(e: *glm.engine.Engine) !u64 {
    defer e.announce = 0;
    return e.keepState();
}

fn dropHere(e: *glm.engine.Engine, id: u64) void {
    e.dropState(id);
    e.dropped.clearRetainingCapacity();
}

/// Resumed equals fresh, byte for byte, for 140 steps: past the 128-token window's wrap, and past the key rows' move.
fn resumed(gpu: Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, ids: []const u32) !void {
    const D = e.c.hidden;
    const more = 140;
    try e.prepareSnapshots(8 * e.stateBytes(4096));
    const sets = try a.alloc([more][]u16, 2);
    for (sets) |*set| for (set) |*row| {
        row.* = try a.alloc(u16, D);
    };
    const fresh, const again = .{ &sets[0], &sets[1] };
    const same = struct {
        fn rows(x: *const [more][]u16, y: *const [more][]u16, name: []const u8, at: usize) !void {
            for (x, y, 1..) |u, v, step| try check.expect(std.mem.eql(u16, u, v), "resumed at {d}, {s}: step {d} differs from the fresh run", .{ at, name, step });
            check.pass("resumed at {d}, {s}: 140 steps equal the fresh run's bytes", .{ at, name });
        }
    };
    for ([_][2]usize{ .{ 60, 0 }, .{ 100, 60 }, .{ 2300, 7 }, .{ 2470, 30 } }) |c| {
        const at = c[0] + c[1];
        try e.begin(null);
        _ = try e.prefill(ids[0..c[0]], null, null, null);
        try trail(gpu, e, ids[c[0]..], again[0..c[1]]);
        const id = try keepHere(e);
        try trail(gpu, e, ids[at..], fresh);
        try e.restoreState(id); // from the slot it was kept in
        try trail(gpu, e, ids[at..], again);
        try same.rows(fresh, again, "in its own slot", at);
        try e.begin(null);
        _ = try e.prefill(ids[150..2550], null, null, null); // another prompt takes the slot
        try trail(gpu, e, ids[7..], again[0..70]);
        try e.restoreState(id);
        try trail(gpu, e, ids[at..], again);
        try same.rows(fresh, again, "after another prompt", at);
        dropHere(e, id);
    }
    // a prompt resumed at its first cut, against the whole prompt at once
    const cut = glm.engine.prompt_rows;
    const len = cut + 300;
    try e.begin(null);
    _ = try e.prefill(ids[0..len], null, null, null);
    try trail(gpu, e, ids[len..], fresh);
    try e.begin(null);
    _ = try e.prefill(ids[0..cut], null, null, null);
    const id = try keepHere(e);
    try e.begin(null);
    _ = try e.prefill(ids[150..400], null, null, null);
    try e.begin(null);
    _ = try e.prefill(ids[0..len], .{ .id = id, .at = cut }, null, null);
    try trail(gpu, e, ids[len..], again);
    try same.rows(fresh, again, "as a prompt", cut);
    dropHere(e, id);
}

/// `glm-loop-resume <ckpt> <refs> <rank> <world> <id file>`: `resumed` on every rank of two or more, one a GPU.
pub fn resumeRun(gpu: Gpu, checkpoint: []const u8, refs: []const u8, rank: c_int, world: c_int, id_path: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, &lib, rank, world, id_path);
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, &lib, comm, @intCast(rank), @intCast(world), .{ .capacity = 4096, .mtp = false, .settings = set });
    defer e.deinit();
    try check.expect(e.c.loop.body > 0, "glm-loop-resume takes a glm_loop checkpoint", .{});
    var fp32 = try core.Checkpoint.openModelPrefix(gpu.gpa, gpu.io, try std.fs.path.join(a, &.{ refs, "fp32" }), "ids");
    defer core.checkpoint.cache.close(&fp32);
    const x = try fp32.get("ids");
    const ids = try a.alloc(u32, x.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(ids), x.bytes);
    try resumed(gpu, a, e, ids);
}

/// `glm-loop-check <ckpt> <refs> <layers> [<shares> | <rank> <world> <id file>]`: a prompt; whole, 140 steps too.
pub fn run(gpu: Gpu, checkpoint: []const u8, refs: []const u8, layers_text: []const u8, more: []const [:0]const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const layers = try std.fmt.parseInt(u32, layers_text, 10);
    if (more.len == 2 or more.len > 3) return error.InvalidArgument;
    const alone = more.len < 3;
    const shares = if (more.len == 1) try std.fmt.parseInt(u32, more[0], 10) else 0;
    const rank = if (alone) 0 else try std.fmt.parseInt(c_int, more[0], 10);
    const world = if (alone) 1 else try std.fmt.parseInt(c_int, more[1], 10);
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, &lib, rank, world, if (alone) "" else more[2]);
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    set.layers = layers;
    set.shares = shares;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, &lib, comm, @intCast(rank), @intCast(world), .{ .capacity = 4096, .mtp = false, .settings = set });
    defer e.deinit();
    const loop = e.c.loop;
    try check.expect(loop.body > 0, "glm-loop-check takes a glm_loop checkpoint", .{});
    if (shares > 0) try check.expect(e.share.world == shares and e.local.len + 1 == shares, "{d} shares held of {d}, not {d}", .{ e.local.len + 1, e.share.world, shares });
    std.debug.print("{d} of {d} shares here\n", .{ e.local.len + 1, e.share.world });
    try gate(gpu, a, e);
    var fp32 = try core.Checkpoint.openModelPrefix(gpu.gpa, gpu.io, try std.fs.path.join(a, &.{ refs, "fp32" }), "");
    defer core.checkpoint.cache.close(&fp32);
    var bf16 = try core.Checkpoint.openModelPrefix(gpu.gpa, gpu.io, try std.fs.path.join(a, &.{ refs, "bf16" }), "");
    defer core.checkpoint.cache.close(&bf16);
    const ids_t = try fp32.get("ids");
    const ids = try a.alloc(u32, ids_t.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(ids), ids_t.bytes);
    const both: Refs = .{ .fp32 = &fp32, .bf16 = &bf16 };
    const whole = layers == e.c.layers;
    var tokens: Tokens = .{};
    for ([_]usize{ 0, 3 }) |drafts| for (prompts) |p| {
        if (drafts > 0 and !whole) continue;
        try e.begin(null);
        _ = try e.prefill(ids[0..p.len], null, null, null);
        const rows = if (p.len % glm.engine.prompt_rows == 0) glm.engine.prompt_rows else p.len % glm.engine.prompt_rows;
        if (p.len > e.c.i_topk and !whole) try picks(gpu, a, e, &fp32, p.name, layers - 1, rows);
        const name = if (whole) try std.fmt.allocPrint(a, "{s}.step0.final", .{p.name}) else try std.fmt.allocPrint(a, "{s}.step0.run{d}", .{ p.name, layers - 1 });
        var pass: Sums = .{};
        try compare(gpu, a, e, both, e.bp.hidden, rows, tail, name, &pass);
        if (!whole) continue;
        var shadows = [_]Shadow{ .{ .layer = loop.prelude }, .{ .layer = loop.prelude + loop.body - 1 } };
        try tokens.add(a, e, both, e.bp.logits, e.bp.hidden + (rows - 1) * e.c.hidden * 2, p.name, 0);
        try steps(gpu, a, e, both, p, ids, drafts, &shadows, &tokens);
        if (drafts == 0) check.pass("{s}: every key list of 140 steps reaches the rows written for it, layers {d} and {d}", .{ p.name, shadows[0].layer, shadows[1].layer });
    };
    if (whole) try tokens.within("next tokens after four prompts, drafts and none");
}
