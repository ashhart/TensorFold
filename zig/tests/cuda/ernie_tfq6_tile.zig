//! Compare the original A8 loop, prequantized inputs and the 32-row strip on the same picks, and the served choice.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const data = @import("ernie_tfq6_tile_data.zig");
const Rig = @import("contract_rig.zig").Rig;
const Device = cuda.DeviceBuffer;
const moe = cuda.tfq6.moe_rt;
const Functions = moe.tile.Functions;
const Plan = data.Plan;
const width = data.dims;
const top = data.topk;
const passes = 9;
const sizes = [_]usize{ 1, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 832, 1024, 1280, 1856, 2048 };

const Route = enum { former, x16, strip, served };
const routes = [_]Route{ .former, .x16, .strip };

const Fixture = struct {
    r: *Rig,
    k: *cuda.tfq6.Kernels,
    l: moe.MoeLayer,
    x: u64,
    act: Device,
    ey: Device,
    n: usize,
    strip: Functions,

    fn clear(b: Fixture) !void {
        const s = b.r.s.handle;
        try b.act.fill8(0xff, s);
        try b.ey.fill8(0xff, s);
        try b.k.moe_xq.?.fill8(0xff, s);
        try b.k.moe_batch.?.fill8(0xff, s);
    }

    /// Include the bucket and both prepasses. `strip` runs it at any row count, `served` where launchMoe picks it.
    fn execute(b: Fixture, p: Plan, route: Route) !void {
        if (route == .former) return data.former(b.k, b.r.s, b.l, b.x, p, b.act.ptr, b.ey.ptr, false);
        if (route == .strip) return moe.tile.run(b.k, b.r.s, b.strip, .{
            .layer = b.l,
            .kind = .batch_a8,
            .take = b.n,
            .top_k = top,
            .mode = .swiglu_softcap,
            .input_f32 = false,
            .act_f32 = false,
            .output_f32 = true,
            .ahead = true,
        }, b.x, width, p.ids, top, b.act.ptr, b.ey.ptr, top, 4, 25);
        try moe.launchMoe(b.k, b.r.s, b.l, b.x, width, p.ids, top, b.ey.ptr, top, b.n, top, .swiglu_softcap, 4, 25, false, true, .{
            .ptr = b.act.ptr,
            .elements = b.n * top * width,
            .fp32 = false,
            .prompt32 = if (route == .served) b.strip else null,
        });
    }

    fn snapshot(b: Fixture, a: std.mem.Allocator, ptr: u64, size: usize) ![]u8 {
        return a.dupe(u8, try b.r.bytes(ptr, size));
    }

    fn compare(b: Fixture, name: []const u8, ptr: u64, expected: []const u8) !void {
        try check.sameBytes(name, try b.r.bytes(ptr, expected.len), expected);
    }

    fn prep(b: Fixture, p: Plan) ![4]u64 {
        const q = moe.xqRegions(b.k);
        try moe.launchPrepXA8Pf(b.k, b.r.s, b.l, b.x, p.ids, q[0], q[1], q[2], q[3], b.n, top, top, width, false);
        return q;
    }

    fn batch(b: Fixture, p: Plan) !moe.tile.Batch {
        const buf = b.k.moe_batch.?.ptr;
        const slots = buf + try moe.tilesRegionBytes(b.n * top);
        return moe.tile.Batch.make(b.k, b.r.s, b.l, p.ids, @intCast(b.n), top, top, buf, slots);
    }

    /// Check dispatch from the actual emitted buckets, not just the host's planned choice.
    fn checkTiles(b: Fixture, p: Plan, bm: u32) !void {
        const m = try moe.maxTiles(@intCast(b.n), top, data.count, bm);
        const tiles = try b.r.bytes(b.k.moe_batch.?.ptr, m * 16);
        var live: usize = 0;
        var slots: usize = 0;
        for (0..m) |i| {
            const entry = tiles[i * 16 ..][0..16];
            const nb = std.mem.readInt(u32, entry[8..12], .little);
            const expert = std.mem.readInt(u32, entry[0..4], .little);
            try check.expect(nb <= bm, "tile {d} of {d} exceeds {d}", .{ i, nb, bm });
            slots += nb;
            live += @intFromBool(nb > 0 and expert < data.count);
        }
        try check.expect(slots == b.n * top and live == p.tiles[@intFromBool(bm == 32)], "wrong tile plan: {d} slots, {d} live", .{ slots, live });
    }

    fn exact(b: Fixture, p: Plan) !void {
        var arena = std.heap.ArenaAllocator.init(b.r.gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        try b.clear();
        try b.execute(p, .former);
        const act = try b.snapshot(a, b.act.ptr, b.act.len);
        const ey = try b.snapshot(a, b.ey.ptr, b.ey.len);
        for (p.host, 0..) |e, i| {
            const aa = act[i * width * 2 ..][0 .. width * 2];
            const yy = ey[i * width * 4 ..][0 .. width * 4];
            if (e < 0) {
                try check.expect(std.mem.allEqual(u8, aa, 0xff) and std.mem.allEqual(u8, yy, 0), "bad remote slot {d}", .{i});
            } else {
                try check.expect(!std.mem.allEqual(u8, aa, 0xff) and !std.mem.allEqual(u8, yy, 0xff), "unwritten slot {d}", .{i});
            }
        }
        const mem = b.k.moe_xq.?;
        try b.clear();
        _ = try b.prep(p);
        const gu_x = try b.snapshot(a, mem.ptr, mem.len);
        try b.execute(p, .x16);
        try b.compare("bf16 act", b.act.ptr, act);
        try b.compare("fp32 ey", b.ey.ptr, ey);
        try b.checkTiles(p, 16);
        const down_x = try b.snapshot(a, mem.ptr, mem.len);
        if (b.n == 65) try quantized(b, p, act, gu_x, down_x);
        try b.clear();
        try b.execute(p, .served);
        try b.compare("served bf16 act", b.act.ptr, act);
        try b.compare("served fp32 ey", b.ey.ptr, ey);
        try b.compare("served down X", mem.ptr, down_x);
        try b.checkTiles(p, if (b.n >= moe.tile.min_rows) 32 else 16);
        // Also force the tile on tails and snapshot gate's regions before down overwrites them.
        try b.clear();
        const q = try b.prep(p);
        const tile = try b.batch(p);
        try tile.gu(b.r.s, b.strip.gu, b.l, q, b.act.ptr, .swiglu_softcap, 4, 25);
        try b.compare("gate/up codes and scales", mem.ptr, gu_x);
        try b.compare("forced bf16 act", b.act.ptr, act);
        try moe.launchA8Xq(b.k, b.r.s, b.l, b.act.ptr, false, p.ids, top, top, q[0], q[1], @intCast(b.n * top));
        try b.compare("down codes and scales", mem.ptr, down_x);
        try tile.down(b.r.s, b.strip.down, b.l, q[0], q[1], b.ey.ptr, top, top, true);
        try b.compare("forced fp32 ey", b.ey.ptr, ey);
        try b.checkTiles(p, 32);
    }

    fn controls(b: Fixture, p: Plan) !void {
        var arena = std.heap.ArenaAllocator.init(b.r.gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        try b.clear();
        try b.execute(p, .x16);
        const want = try b.snapshot(a, b.ey.ptr, b.ey.len);
        const ref_act = try b.snapshot(a, b.act.ptr, b.act.len);
        const mem = b.k.moe_xq.?;
        const ref_x = try b.snapshot(a, mem.ptr, mem.len);
        const raw = try data.scratch(b.r, b.act.len * 2);
        const Fault = enum { pair17, scale, unrounded };
        for ([_]Fault{ .pair17, .scale, .unrounded }) |fault| {
            try b.clear();
            const q = try b.prep(p);
            const t = try b.batch(p);
            const s = b.r.s;
            if (fault == .pair17) {
                const buf = b.k.moe_batch.?;
                const meta = try b.r.bytes(buf.ptr, t.count * 16);
                for (0..t.count) |i| {
                    const item = meta[i * 16 ..][0..16];
                    if (std.mem.readInt(u32, item[0..4], .little) != 4) continue;
                    if (std.mem.readInt(u32, item[8..12], .little) != 17) return error.BadBoundary;
                    try buf.upload(i * 16 + 8, &.{ 16, 0, 0, 0 });
                    break;
                } else return error.MissingBoundary;
            }
            if (fault == .scale) {
                const xs = try b.r.bytes(q[1], b.n * top * 64);
                for (p.host, 0..) |id, i| {
                    if (id < 0) continue;
                    const v = xs[i * 64 ..][0..8];
                    for (0..4) |j| std.mem.swap(u8, &v[j], &v[j + 4]);
                }
                try mem.upload(@intCast(q[1] - mem.ptr), xs);
            }
            if (fault == .unrounded) {
                try data.former(b.k, s, b.l, b.x, p, raw.ptr, b.ey.ptr, true);
            } else {
                try t.gu(s, b.strip.gu, b.l, q, b.act.ptr, .swiglu_softcap, 4, 25);
                try check.expect(!std.mem.eql(u8, ref_act, try b.r.bytes(b.act.ptr, b.act.len)), "control {s} missed act", .{@tagName(fault)});
            }
            const skip = fault == .unrounded;
            try moe.launchA8Xq(b.k, s, b.l, if (skip) raw.ptr else b.act.ptr, skip, p.ids, top, top, q[0], q[1], @intCast(b.n * top));
            try check.expect(!std.mem.eql(u8, ref_x, try b.r.bytes(mem.ptr, mem.len)), "control {s} missed X", .{@tagName(fault)});
            // The former call rebuilt the bucket at 16, so always restore a complete 32-row plan for down.
            const full = try b.batch(p);
            try full.down(s, b.strip.down, b.l, q[0], q[1], b.ey.ptr, top, top, true);
            try check.expect(!std.mem.eql(u8, want, try b.r.bytes(b.ey.ptr, b.ey.len)), "control {s} missed ey", .{@tagName(fault)});
            std.debug.print("CONTROL ernie-tfq6-a8-tile {s}=red\n", .{@tagName(fault)});
        }
    }

    fn measure(b: Fixture, ps: []const Plan, route: Route) !f64 {
        var begin = try cuda.Event.init(b.r.gpu.d, true);
        defer begin.deinit();
        var end = try cuda.Event.init(b.r.gpu.d, true);
        defer end.deinit();
        try begin.record(b.r.s);
        for (ps) |p| try b.execute(p, route);
        try end.record(b.r.s);
        try end.synchronize();
        const elapsed = try begin.elapsedMs(end);
        if (elapsed <= 0 or !std.math.isFinite(elapsed)) return error.InvalidTiming;
        return @as(f64, elapsed) / @as(f64, @floatFromInt(ps.len));
    }
};

/// Independent check of all three input regions at the explicit pair-count boundaries.
fn quantized(b: Fixture, p: Plan, act: []const u8, gu: []const u8, down: []const u8) !void {
    const tf = cuda.tfq6_format;
    const block = @import("contract_tfq6_a8.zig").quantBlock;
    const metas = try b.r.gpu.gpa.alloc(tf.ExpertMeta, data.count);
    defer b.r.gpu.gpa.free(metas);
    try cuda.memory.download(b.r.gpu.d, b.l.metas, std.mem.sliceAsBytes(metas));
    const su = try b.r.gpu.gpa.alloc(u16, data.count * 3 * 2 * width);
    defer b.r.gpu.gpa.free(su);
    try cuda.memory.download(b.r.gpu.d, b.l.su_sv, std.mem.sliceAsBytes(su));
    const x = try b.r.bytes(b.x, b.n * width * 2);
    const size = p.host.len * width;
    for (p.host, 0..) |id, sl| {
        if (id < 0) continue;
        const m = metas[@intCast(id)];
        const offsets = [_]u32{ m.gate_su_off, m.up_su_off, m.down_su_off };
        for (offsets, [_]u32{ 1, 4, 16 }, 0..) |off, flag, part| {
            const src = if (part == 2) act else x;
            const input_row = if (part == 2) sl else sl / top;
            const mem = if (part == 2) down else gu;
            const region: usize = @intFromBool(part == 1);
            for (0..width / 128) |bc| {
                var v: [128]f32 = undefined;
                for (&v, 0..) |*out, j| {
                    const col = bc * 128 + j;
                    const i = (input_row * width + col) * 2;
                    const h = std.mem.readInt(u16, src[i..][0..2], .little);
                    const val = @as(f32, @bitCast(@as(u32, h) << 16));
                    out.* = if (m.flags & flag == 0) val else val * @as(f32, @floatCast(@as(f16, @bitCast(su[off + col]))));
                }
                var codes: [128]u8 = undefined;
                const scale = block(&v, &codes);
                const ci = region * size + sl * width + bc * 128;
                const si = 2 * size + region * (size / 32) + (sl * (width / 128) + bc) * 4;
                try check.sameBytes("host codes", mem[ci..][0..128], &codes);
                try check.sameBytes("host scale", mem[si..][0..4], std.mem.asBytes(&scale));
            }
        }
    }
}

/// The rounds at a row count the strip serves, and those whose median beat every 16-row sample.
const Verdict = struct { served: usize = 0, faster: usize = 0 };

fn timings(b: Fixture, ps: []const Plan, how: data.Picks, verdict: *Verdict) !void {
    var nt: [2]usize = @splat(0);
    for (ps) |p| for (&nt, p.tiles) |*n, v| {
        n.* += v;
    };
    for (0..2) |round| {
        var times: [routes.len][passes]f64 = undefined;
        for (0..passes + 1) |j| {
            for (0..routes.len) |at| {
                const i = if (round == 0) at else routes.len - 1 - at;
                const ms = try b.measure(ps, routes[i]);
                if (j != 0) times[i][j - 1] = ms;
            }
        }
        var median: [routes.len]f64 = undefined;
        for (&times, &median) |*values, *m| {
            std.mem.sort(f64, values, {}, std.sort.asc(f64));
            m.* = values[passes / 2];
        }
        const noise = times[1][passes - 1] - times[1][0];
        const saved = 42 * (median[1] - median[2]);
        const wide = b.n >= moe.tile.min_rows;
        if (wide) {
            verdict.served += 1;
            verdict.faster += @intFromBool(median[2] < times[1][0]);
        }
        std.debug.print("RESULT ernie-tfq6-a8-tile rows={d} picks={s} round={d} plans={d} samples={d} tile={d} " ++
            "live16_sum={d} live32_sum={d} former_ms={d:.6} x16_ms={d:.6} strip_ms={d:.6} " ++
            "strip_saved42_ms={d:.6} x16_range_ms={d:.6} bytes=equal\n", .{
            b.n,   @tagName(how), round + 1, ps.len,    passes,    @as(u32, if (wide) 32 else 16),
            nt[0], nt[1],         median[0], median[1], median[2], saved,
            noise,
        });
    }
}

fn exercise(gpu: check.Gpu, s: cuda.Stream, k: *cuda.tfq6.Kernels, layer: moe.MoeLayer, rng: std.Random, zipf: *const data.Zipf, n: usize, how: data.Picks, verdict: *Verdict) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var rig: Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    const slots = n * top;
    k.moe_batch = try data.scratch(&rig, try moe.batchScratchBytes(slots));
    k.moe_batch_slots = slots;
    defer {
        k.moe_batch = null;
        k.moe_batch_slots = 0;
    }
    k.moe_xq = try data.scratch(&rig, slots * 2 * (width + width / 128 * 4));
    k.moe_xq_pairs = slots;
    k.moe_xq_width = width;
    defer {
        k.moe_xq = null;
        k.moe_xq_pairs = 0;
        k.moe_xq_width = 0;
    }
    const h = try a.alloc(u16, n * width);
    for (h) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) * 2 - 1)) >> 16);
    const b: Fixture = .{
        .r = &rig,
        .k = k,
        .l = layer,
        .x = try rig.input(std.mem.sliceAsBytes(h)),
        .act = try data.scratch(&rig, slots * width * 2),
        .ey = try data.scratch(&rig, slots * width * 4),
        .n = n,
        .strip = try Functions.load(k),
    };
    var ps: [data.reps]Plan = undefined;
    const plans = ps[0..if (how == .boundary) @as(usize, 1) else data.reps];
    for (plans) |*p| {
        p.* = try Plan.make(&rig, a, n, how, zipf, rng);
        try b.exact(p.*);
    }
    if (how == .boundary) try b.controls(ps[0]) else try timings(b, plans, how, verdict);
    try check.expect(try rig.intact(), "A8 tile guard overwritten", .{});
}

fn resources(name: []const u8, f: Functions) !void {
    for ([_]cuda.Function{ f.gu, f.down }, 0..) |fun, i| {
        std.debug.print("RESOURCE route={s} part={s} regs={d} shared={d} local={d} blocks={d}\n", .{
            name,                                  if (i == 0) "gu" else "down",         try fun.attribute(.num_regs),
            try fun.attribute(.shared_size_bytes), try fun.attribute(.local_size_bytes), try fun.occupancy(256, 0),
        });
    }
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var k = try cuda.tfq6.Kernels.load(gpu.d);
    defer k.unload();
    try resources("x16", .{ .gu = k.moe_gu_a8_batched, .down = k.moe_down_a8_batched });
    try resources("strip", try Functions.load(&k));
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const zipf = data.Zipf.init(rng);
    var owned = try data.upload(gpu, rng);
    defer owned.deinit();
    try check.expect(owned.layer.prefers_a8, "expected A8 weights", .{});
    var verdict: Verdict = .{};
    // Cover shared su and absent su in the boundary case only; restore the synthetic distribution before timing.
    var original: [3]cuda.tfq6_format.ExpertMeta = undefined;
    try owned.metas.download(0, std.mem.sliceAsBytes(&original));
    var special = original;
    special[1].up_su_off = special[1].gate_su_off;
    special[2].flags &= ~@as(u32, 1 | 4 | 16);
    try owned.metas.upload(0, std.mem.sliceAsBytes(&special));
    try exercise(gpu, s, &k, owned.layer, rng, &zipf, 65, .boundary, &verdict);
    try owned.metas.upload(0, std.mem.sliceAsBytes(&original));
    for ([_]data.Picks{ .spread, .zipf }) |how| {
        for (sizes) |n| try exercise(gpu, s, &k, owned.layer, rng, &zipf, n, how, &verdict);
    }
    const ok = verdict.served > 0 and verdict.faster == verdict.served;
    std.debug.print("SUMMARY ernie-tfq6-a8-tile plans={d} bytes=equal controls=3/3 strip_faster={d}/{d} from={d} ok={}\n", .{
        1 + sizes.len * 2 * data.reps, verdict.faster, verdict.served, moe.tile.min_rows, ok,
    });
    try check.expect(ok, "the served 32-row strip failed timing", .{});
    check.pass("ernie-tfq6-a8-tile", .{});
}
