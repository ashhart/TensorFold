//! The opt-in grouped EXL3 TensorOps MoE against float64 and the fast routed lane, each stage within its derived bound.
const std = @import("std");
const tf = @import("tensorfold");
const c = @import("contract").spec;
const mtl = @import("metal");
const d = @import("exl3_derived_bounds.zig");
const rig_ = @import("rig.zig");

const ex = tf.exl3_projection;
const fmt = ex.format;
const moe = tf.exl3_tensorops_moe;
const to = tf.exl3_tensorops;
const lane = tf.dsv41_metal.exl3_lane;
const Proj = @import("metal_dsv41_exl3_tensorops_moe.zig").Proj;

/// One matrix kind's per-expert storage: the trellis words, scales and bias the test holds, its decoded fp16 weights.
pub const Table = struct {
    a: std.mem.Allocator,
    k: usize = 0,
    n: usize = 0,
    words: []const []i16 = &.{},
    su: []const []f16 = &.{},
    sv: []const []f16 = &.{},
    bias: []const []f16 = &.{},
    halves: []const u16 = &.{},
    books: []const fmt.Codebook = &.{},
    wq: [][]f16 = &.{},

    /// The expert's decoded fp16 weights [k][n], unpacked from its trellis on first use.
    pub fn weights(t: *Table, e: usize) ![]const f16 {
        if (t.wq[e].len == 0) {
            t.wq[e] = try t.a.alloc(f16, t.k * t.n);
            fmt.unpack(.{ .halves = t.halves[e] }, t.books[e], t.words[e], t.k / 16, t.n / 16, t.wq[e]);
        }
        return t.wq[e];
    }

    pub fn clear(t: *Table) void {
        for (t.wq) |*w| {
            t.a.free(w.*);
            w.* = &.{};
        }
    }
};

/// What a comparison found: the worst share of each allowance, and how many inputs the lanes disagree on.
pub const Report = struct {
    gate: f64 = 0,
    act: f64 = 0,
    act_unproven: usize = 0,
    rotated_moved: usize = 0,
    max_abs: f64 = 0,
    rel: f64 = 0,
    ulps: f64 = 0,
    ratio: f64 = 0,
    at: usize = 0,
};

/// The shared expert's comparison: its gate and up against float64, its SwiGLU and act_quant against the exact lane.
pub const GateUp = struct { gate: f64 = 0, max_abs: f64 = 0, rel: f64 = 0, ulps: f64 = 0, ratio: f64 = 0, at: usize = 0, moved: usize = 0, step: f64 = 0, nonfinite: [2]usize = .{ 0, 0 } };

/// Both lanes' buffers after one call, every slot row in slot order.
pub const Lane = struct {
    hidden: usize,
    width: usize,
    picks: usize,
    limit: f32,
    x: []const u16,
    ids: []const u32,
    wts: []const f32,
    shared: []const u16,
    y: []const u8,
    ry: []const u8,
    act: []const u8,
    gu: [2][]const u8,
    xrot_t: []const f16,
    xrot_r: []const f16,
};

/// A comparison's reference and allowance, for its planted control.
pub const Keep = struct { want: []f64, allow: []f64, quantized: []f64 = &.{}, qallow: []f64 = &.{}, y_bytes: []const u8 = &.{}, act_bytes: []const u8 = &.{} };

/// Both lanes' bf16 outputs side by side: the worst distance, and how many share bytes, differ, or differ in class.
pub const Diff = struct { max_abs: f64, rel: f64, nonfinite: usize, bad: usize, exact: usize, moved: usize = 0 };

pub fn diffBytes(got: []const u8, want: []const u8, n: usize) Diff {
    var diff: Diff = .{ .max_abs = 0, .rel = 0, .nonfinite = 0, .bad = 0, .exact = 0 };
    var max_ref: f64 = 0;
    for (0..n) |i| {
        const gv = c.read(.bf16, got, i);
        const wv = c.read(.bf16, want, i);
        if (std.math.isNan(gv) and std.math.isNan(wv)) {
            diff.nonfinite += 1;
            diff.exact += 1;
            continue;
        }
        if (!std.math.isFinite(gv) or !std.math.isFinite(wv)) {
            diff.nonfinite += 1;
            if (gv != wv) diff.bad += 1;
            continue;
        }
        const delta = @abs(gv - wv);
        if (std.mem.eql(u8, got[2 * i ..][0..2], want[2 * i ..][0..2])) diff.exact += 1 else diff.moved += 1;
        diff.max_abs = @max(diff.max_abs, delta);
        max_ref = @max(max_ref, @abs(wv));
    }
    diff.rel = diff.max_abs / @max(max_ref, 1e-20);
    return diff;
}

/// Why `diff` is not the fast kernels' result: a non-finite class differs. A finite output's rounding is gate 3's own.
pub fn classMiss(diff: Diff) ?[]const u8 {
    if (diff.bad != 0) return "non-finite classes differ from the fast kernels";
    return null;
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn flat(_: c.Shape) usize {
    return 1;
}

fn stageDepth(s: c.Shape) usize {
    return s.k + 16;
}
/// The dense registration's float64 bound (depth k + 16, four ops): a grouped projection sums the same k products.
const stage_spec = c.Spec{ .name = "exl3 tensorops moe stage", .accum = .f32, .depth = stageDepth, .ops = 4, .out = .bf16, .served = &.{.{ .rows = 1, .n = 128, .k = 128 }} };

/// One lane's output roundings: the epilogue's scales, the route weight, the combine's last add, then the output's own.
const out_spec = c.Spec{ .name = "exl3 tensorops output", .accum = .f32, .depth = flat, .ops = 8, .out = .bf16, .served = &.{.{ .rows = 1, .n = 128, .k = 128 }} };

fn outRounding(v: f64) f64 {
    return c.boundExact(out_spec, v);
}

fn bf16At(bytes: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
}

/// The lane's rotated down rows in slot order from its plan's tiles; every tile must hold its slots' own experts.
pub fn gather(a: std.mem.Allocator, plan: *const moe.Plan, x_rot: []const u8, ids: []const u32, width: usize, out: []f16, msg: []u8) !?[]const u8 {
    const slots = out.len / width;
    const cover = try a.alloc(u8, slots);
    defer a.free(cover);
    @memset(cover, 0);
    for (plan.flat[0..@min(plan.total_tiles, plan.flat.len)]) |tile| {
        if (tile.tile_rows > 16) return try std.fmt.bufPrint(msg, "a tile holds {d} rows", .{tile.tile_rows});
        for (0..tile.tile_rows) |r| {
            const at = tile.slot_start + r;
            if (at >= plan.order.len or at >= slots) return try std.fmt.bufPrint(msg, "a tile reads slot {d} past the {d} routed", .{ at, slots });
            const s = plan.order[at];
            if (s >= slots) return try std.fmt.bufPrint(msg, "slot {d} of the plan names routed slot {d} past the {d} there are", .{ at, s, slots });
            if (ids[s] != tile.expert_id) return try std.fmt.bufPrint(msg, "the plan routes slot {d} to expert {d}, not its own {d}", .{ s, tile.expert_id, ids[s] });
            cover[s] += 1;
            const row = tile.x_rot_tile_idx * 16 + r;
            if ((row + 1) * width * 2 > x_rot.len) return try std.fmt.bufPrint(msg, "a tile's rotated row {d} lies past the rotated buffer", .{row});
            const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, x_rot[row * width * 2 ..][0 .. width * 2]));
            @memcpy(out[s * width ..][0..width], src);
        }
    }
    for (cover, 0..) |times, s| if (times != 1) return try std.fmt.bufPrint(msg, "the plan covers slot {d} {d} times", .{ s, times });
    return null;
}

const Stage = struct { ideal: []f64, mag: []f64 };

/// One row's projection in float64 over its rotated row: the ideal each lane rounds to bf16, each sum's term magnitude.
fn ideal(t: std.mem.Allocator, wq: []const f16, rot: []const f16, n: usize, sv: []const f16, bias: []const f16) !Stage {
    const sums = try t.alloc(f64, n);
    const terms = try t.alloc(f64, n);
    d.sums(wq, rot, n, sums, terms);
    fmt.rotate(sums, 1, n, 1);
    const want = try t.alloc(f64, n);
    const mag = try t.alloc(f64, n);
    for (0..n) |j| {
        const sc: f64 = sv[j];
        want[j] = sc * sums[j] + (if (bias.len != 0) bias[j] else 0);
        mag[j] = @abs(sc) * d.blockMag(terms, j);
    }
    return .{ .ideal = want, .mag = mag };
}

/// A stage's allowance per output: the dense bound of its ideal, with `both` the other lane's rounding of it too.
fn stageAllow(allow: []f64, s: Stage, n: usize, k: usize, both: bool) void {
    const shape: c.Shape = .{ .rows = 1, .n = n, .k = k };
    for (allow, s.ideal, s.mag) |*al, wv, m| al.* = c.bound(stage_spec, shape, wv, m) * @as(f64, if (both) 2 else 1);
}

fn clip(x: f32, lo: f32, hi: f32) f32 {
    return if (std.math.isNan(x)) x else std.math.clamp(x, lo, hi);
}

/// tf_exl3_to_swiglu_actq's fp32 SwiGLU of the clamped bf16 gate and up, its route weight applied last.
fn swiglu(gate16: u16, up16: u16, w: f32, limit: f32) f32 {
    @setFloatMode(.strict);
    const g = clip(c.fromBf16(gate16), -std.math.inf(f32), limit);
    const u = clip(c.fromBf16(up16), -limit, limit);
    return (g / (1.0 + @exp(-g))) * u * w;
}

/// One 32-value block of the lane's act_quant against the quantized SwiGLU of its own gate and up bytes.
fn actBlock(w: f32, limit: f32, s: usize, b: usize, gate: []const u8, up: []const u8, act: []const u8, rep: *Report, msg: []u8) !?[]const u8 {
    var values: [32]f32 = undefined;
    var input: [32]f32 = undefined;
    var codes: [32]u16 = undefined;
    var proven = true;
    for (0..32) |i| {
        values[i] = swiglu(bf16At(gate, b + i), bf16At(up, b + i), w, limit);
        input[i] = c.fromBf16(c.toBf16(values[i]));
        proven = proven and d.roundsTo(values[i], d.swiglu_reach);
    }
    d.actQuant(&input, &codes);
    if (proven) {
        for (codes, 0..) |cc, i| if (bf16At(act, b + i) != cc) return try std.fmt.bufPrint(msg, "slot {d} column {d}: act_quant stores 0x{x:0>4} where its own gate and up bytes quantize to 0x{x:0>4}", .{ s, b + i, bf16At(act, b + i), cc });
        return null;
    }
    rep.act_unproven += 1;
    var mine: [32]f64 = undefined;
    var step: [32]f64 = undefined;
    var amax: f32 = 0;
    for (codes, 0..) |cc, i| {
        mine[i] = c.fromBf16(cc);
        amax = @max(amax, @abs(input[i]));
    }
    const e_mine = d.e4m3Exp(amax);
    // an unproven bf16 midpoint moves amax by at most one bf16 ulp: the lane's exponent is e_mine or e_mine + 1
    for (0..32) |i| step[i] = d.e4m3Step(mine[i], e_mine) + d.e4m3Step(mine[i], e_mine + 1);
    var worst: d.Worst = .{};
    if (d.check(act[b * 2 ..][0..64], .bf16, &mine, &step, &worst)) |m| return try std.fmt.bufPrint(msg, "slot {d} column {d}: act_quant stores {e:.6} where its own SwiGLU quantizes to {e:.6}: {d:.2} of a grid step", .{ s, b + m.at, m.got, m.want, m.ratio });
    rep.act = @max(rep.act, worst.ratio);
    return null;
}

/// The lane's plan and gate/up against float64, its act_quant against its own SwiGLU, its output against the fast lane.
pub fn parity(a: std.mem.Allocator, l: Lane, tab: [3]*Table, rep: *Report, msg: []u8, keep: ?*Keep) !?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const slots = l.ids.len;
    const rows = slots / l.picks;
    const hidden = l.hidden;
    const width = l.width;
    const n = rows * hidden;
    const want = try t.alloc(f64, n);
    const allow = try t.alloc(f64, n);
    const comb = try t.alloc(f64, n);
    for (0..n) |i| {
        want[i] = c.read(.bf16, l.ry, i);
        allow[i] = 0;
        comb[i] = @abs(c.fromBf16(l.shared[i]));
    }
    const down_depth: f64 = @floatFromInt(width + 16);
    const combine_depth: f64 = @floatFromInt(l.picks + 1);
    const allow1 = try t.alloc(f64, width);
    for (0..slots) |s| {
        const row = s / l.picks;
        const e = l.ids[s];
        const w: f64 = @abs(l.wts[s]);
        const xrow = l.x[row * hidden ..][0..hidden];
        const own = l.xrot_t[s * width ..][0..width];
        const theirs = l.xrot_r[s * width ..][0..width];
        const gate = l.gu[0][s * width * 2 ..][0 .. width * 2];
        const up = l.gu[1][s * width * 2 ..][0 .. width * 2];
        const act = l.act[s * width * 2 ..][0 .. width * 2];
        // rotate_in of the lane's own act_quant output under its expert's su: the same fp32 butterflies, the same fp16
        const down_rot = try t.alloc(f16, width);
        const act16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, act));
        d.rotateIn(act16, tab[2].su[e], down_rot);
        for (down_rot, own, 0..) |mine, stored, j| if (mine != stored) return try std.fmt.bufPrint(msg, "slot {d} column {d}: the rotated down input 0x{x:0>4} is not rotate_in of the act_quant output under expert {d}'s su, 0x{x:0>4}", .{ s, j, @as(u16, @bitCast(stored)), e, @as(u16, @bitCast(mine)) });
        for (own, theirs) |mine, stored| rep.rotated_moved += @intFromBool(mine != stored);
        for (0..2) |which| {
            const rot = try t.alloc(f16, hidden);
            d.rotateIn(xrow, tab[which].su[e], rot);
            const ref = try ideal(t, try tab[which].weights(e), rot, width, tab[which].sv[e], tab[which].bias[e]);
            stageAllow(allow1, ref, width, hidden, false);
            var worst: d.Worst = .{};
            const got: []const u8 = if (which == 0) gate else up;
            if (d.check(got, .bf16, ref.ideal, allow1, &worst)) |m| return try std.fmt.bufPrint(msg, "slot {d} {s} column {d} is {e:.6} where float64 gives {e:.6}: {d:.2} of its bound", .{ s, if (which == 0) "gate" else "up", m.at, m.got, m.want, m.ratio });
            rep.gate = @max(rep.gate, worst.ratio);
        }
        var b: usize = 0;
        while (b < width) : (b += 32) if (try actBlock(l.wts[s], l.limit, s, b, gate, up, act, rep, msg)) |why| return why;
        // the down projection: both lanes' fp32 sums of their own rotated rows, the drift between them, the lane's bf16
        const w2 = try tab[2].weights(e);
        const ref = try ideal(t, w2, own, hidden, tab[2].sv[e], &.{});
        const other = try ideal(t, w2, theirs, hidden, tab[2].sv[e], &.{});
        for (0..hidden) |j| {
            const ref_v = ref.ideal[j];
            const slip = d.halfUlpBf16(ref_v) + c.gamma(down_depth, c.unit(.f32)) * (ref.mag[j] + other.mag[j]) + @abs(ref_v - other.ideal[j]);
            allow[row * hidden + j] += w * slip;
            comb[row * hidden + j] += w * (@abs(ref_v) + slip);
        }
    }
    // the combine's sums in both lanes, then both lanes' last roundings of the ideal each holds
    for (0..n) |i| {
        allow[i] += 2 * c.gamma(combine_depth, c.unit(.f32)) * comb[i];
        allow[i] += outRounding(want[i]) + outRounding(@abs(want[i]) + allow[i]);
    }
    var worst: d.Worst = .{};
    if (d.check(l.y, .bf16, want, allow, &worst)) |m| return try std.fmt.bufPrint(msg, "output {d} is {e:.6} where the fast kernels give {e:.6}: {d:.2} of its derived bound", .{ m.at, m.got, m.want, m.ratio });
    rep.max_abs = worst.max_abs;
    rep.rel = worst.max_abs / @max(worst.max_ref, 1e-30);
    rep.ulps = worst.ulps;
    rep.ratio = worst.ratio;
    rep.at = worst.at;
    if (keep) |k| {
        @memcpy(k.want, want);
        @memcpy(k.allow, allow);
    }
    return null;
}

/// The shared gate and up against float64, the SwiGLU within silu's slope of the exact lane, act_quant on their grid.
pub fn gateUp(a: std.mem.Allocator, tab: [2]*Table, xrot: [2][]const f16, gt: []const u8, ut: []const u8, y: []const u8, yq: []const u8, ry: []const u8, ryq: []const u8, limit: f32, rep: *GateUp, msg: []u8, keep: ?*Keep) !?[]const u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t = arena.allocator();
    const n = tab[0].n;
    const rows = xrot[0].len / tab[0].k;
    const count = rows * n;
    const want = try t.alloc(f64, count);
    const allow = try t.alloc(f64, count);
    const quantized = try t.alloc(f64, count);
    const qallow = try t.alloc(f64, count);
    const slip: [2][]f64 = .{ try t.alloc(f64, count), try t.alloc(f64, count) };
    for (0..2) |which| {
        const k = tab[which].k;
        const wq = try tab[which].weights(0);
        const sums = try t.alloc(f64, count);
        const terms = try t.alloc(f64, count);
        for (0..rows) |r| d.sums(wq, xrot[which][r * k ..][0..k], n, sums[r * n ..][0..n], terms[r * n ..][0..n]);
        fmt.rotate(sums, rows, n, 1);
        const ref = Stage{ .ideal = try t.alloc(f64, count), .mag = try t.alloc(f64, count) };
        const sv = tab[which].sv[0];
        const bias = tab[which].bias[0];
        for (0..count) |i| {
            const j = i % n;
            const sc: f64 = sv[j];
            ref.ideal[i] = sc * sums[i] + (if (bias.len != 0) bias[j] else 0);
            ref.mag[i] = @abs(sc) * d.blockMag(terms[(i / n) * n ..][0..n], j);
        }
        const got: []const u8 = if (which == 0) gt else ut;
        stageAllow(allow, ref, n, k, false);
        var worst: d.Worst = .{};
        if (d.check(got, .bf16, ref.ideal, allow, &worst)) |m| return try std.fmt.bufPrint(msg, "row {d} {s} column {d} is {e:.6} where float64 gives {e:.6}: {d:.2} of its bound", .{ m.at / n, if (which == 0) "gate" else "up", m.at % n, m.got, m.want, m.ratio });
        rep.gate = @max(rep.gate, worst.ratio);
        stageAllow(slip[which], ref, n, k, true);
    }
    // |silu'| is at most 1.1 and |silu|, |u| at most the clamp: a gate or up drift moves the SwiGLU by slope * clamp
    const clamp: f64 = limit;
    for (0..count) |i| {
        want[i] = c.read(.bf16, ry, i);
        const slip_total = d.silu_slope * clamp * slip[0][i] + clamp * slip[1][i];
        allow[i] = slip_total + outRounding(want[i]) + outRounding(@abs(want[i]) + slip_total);
    }
    for (want, 0..) |wv, i| {
        rep.nonfinite[0] += @intFromBool(!std.math.isFinite(wv));
        rep.nonfinite[1] += @intFromBool(!std.math.isFinite(c.read(.bf16, y, i)));
    }
    var worst: d.Worst = .{};
    if (d.check(y, .bf16, want, allow, &worst)) |m| return try std.fmt.bufPrint(msg, "row {d} column {d}: the SwiGLU gives {e:.6} where the exact lane gives {e:.6}: {d:.2} of its derived bound", .{ m.at / n, m.at % n, m.got, m.want, m.ratio });
    rep.max_abs = worst.max_abs;
    rep.rel = worst.max_abs / @max(worst.max_ref, 1e-30);
    rep.ulps = worst.ulps;
    rep.ratio = worst.ratio;
    rep.at = worst.at;
    // the same SwiGLU bytes quantize to the same bytes; where they differ, a value may move one step of either exponent
    @memset(qallow, 0);
    for (0..count) |i| quantized[i] = c.read(.bf16, ryq, i);
    var b: usize = 0;
    while (b < count) : (b += 32) {
        if (std.mem.eql(u8, y[b * 2 ..][0..64], ry[b * 2 ..][0..64])) continue;
        rep.moved += 1;
        var amax_t: f32 = 0;
        var amax_r: f32 = 0;
        for (0..32) |i| {
            amax_t = @max(amax_t, @abs(c.fromBf16(bf16At(y, b + i))));
            amax_r = @max(amax_r, @abs(c.fromBf16(bf16At(ry, b + i))));
        }
        const e_t = d.e4m3Exp(amax_t);
        const e_r = d.e4m3Exp(amax_r);
        for (0..32) |i| qallow[b + i] = d.e4m3Step(quantized[b + i], e_r) + d.e4m3Step(c.read(.bf16, yq, b + i), e_t) * @as(f64, if (e_t != e_r) 1 else 0);
    }
    var qworst: d.Worst = .{};
    if (d.check(yq, .bf16, quantized, qallow, &qworst)) |m| return try std.fmt.bufPrint(msg, "row {d} column {d}: act_quant stores {e:.6} where the exact lane gives {e:.6}: {d:.2} of a grid step", .{ m.at / n, m.at % n, m.got, m.want, m.ratio });
    rep.step = qworst.ratio;
    if (keep) |k| {
        @memcpy(k.want, want);
        @memcpy(k.allow, allow);
        @memcpy(k.quantized, quantized);
        @memcpy(k.qallow, qallow);
        k.y_bytes = y;
        k.act_bytes = yq;
    }
    return null;
}

/// The lane's plan, gate, up and act_quant against the host's truth and float64, its down and combine vs the fast lane.
pub fn diagnose(p: *Proj, keep: ?*Keep) !?[]const u8 {
    const s = p.shape;
    const picks: usize = @intCast(p.wts_h.len / s.rows);
    const slots = s.rows * picks;
    const mp = &p.pipes.tensorops_moe.?;
    // the down projection's plan and rotated rows, before another launch reuses both
    const plan: *const moe.Plan = @ptrCast(@alignCast(mp.plan_buf.contents()));
    const xrot = p.xrot_t[0 .. slots * s.n];
    if (try gather(p.a, plan, mp.x_rot.contents()[0..moe.x_rot_bytes], p.ids_h, s.n, xrot, &p.msg)) |why| return why;
    const rot_r: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, p.rrig.bytes(p.r_scratch, slots * s.n * 2)));
    // the gate and up projections alone, as encodeLaunch runs them
    const bytes = slots * s.n * 2;
    const gu = [2]rig_.Ref{ try p.rig.scratch(bytes), try p.rig.scratch(bytes) };
    const pass = p.rig.begin();
    for (p.backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
    for (&gu, 0..) |*out, which| moe.encodeProjection(mp, pass.e, p.descView(p.descs, which), view(p.picks_ref), view(p.x), view(out.*), @intCast(s.rows), experts(p), @intCast(picks), @intCast(s.k), @intCast(s.n), s.k, 0);
    try p.rig.finish(pass);
    p.rep = .{};
    return parity(p.a, .{
        .hidden = s.k,
        .width = s.n,
        .picks = picks,
        .limit = swiglu_clamp,
        .x = p.x_h,
        .ids = p.ids_h,
        .wts = p.wts_h,
        .shared = p.shared_h,
        .y = try p.rig.outputBytes(),
        .ry = try p.rrig.outputBytes(),
        .act = p.rig.bytes(p.act, bytes),
        .gu = .{ p.rig.bytes(gu[0], bytes), p.rig.bytes(gu[1], bytes) },
        .xrot_t = xrot,
        .xrot_r = rot_r,
    }, .{ &p.tab[0], &p.tab[1], &p.tab[2] }, &p.rep, &p.msg, keep);
}

/// The routed and shared calls' SwiGLU clamp.
pub const swiglu_clamp: f32 = 10.0;

fn experts(p: *const Proj) u32 {
    return @intCast(p.words[0].len);
}

/// The shared expert's tensor lane against the exact lane: both lanes' gate and up, the SwiGLU, then its act_quant.
pub fn sharedGateUp(p: *Proj, rep: *GateUp, keep: ?*Keep) !?[]const u8 {
    const s = p.shape;
    const a = p.a;
    const rows: u32 = @intCast(s.rows);
    const n = s.rows * s.n;
    const w1 = p.matrix(&p.gpu_refs, .gate, 0);
    const w3 = p.matrix(&p.gpu_refs, .up, 0);
    const rs: ex.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
    const one = try ex.scratchBytes(w1.k, w1.n, rows);
    const bufs: [7]rig_.Ref = .{ try p.rig.scratch(n * 2), try p.rig.scratch(n * 2), try p.rig.scratch(n * 2), try p.rig.scratch(n * 2), try p.rig.scratch(try ex.gate_up.scratchBytes(w1.k, w1.n, rows)), try p.rig.scratch(n * 2), try p.rig.scratch(n * 2) };
    const y = bufs[0];
    const yq = bufs[1];
    const ry = bufs[2];
    const ryq = bufs[3];
    const scratch = bufs[4];
    const glue_y = bufs[5];
    const glue_yq = bufs[6];
    {
        const pass = p.rig.begin();
        for (p.backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        try std.testing.expect(try to.encodeDense(&p.pipes.tensorops.?, pass.e, w1, view(p.x), view(y), rs));
        try std.testing.expect(try to.encodeDense(&p.pipes.tensorops.?, pass.e, w3, view(p.x), view(yq), rs));
        try ex.gate_up.encode(&p.pipes.proj, &p.pipes.gate_up, pass.e, w1, w3, view(p.x), view(ry), view(ryq), view(scratch), rs, swiglu_clamp);
        try lane.gateUp(&p.pipes, pass.e, w1, w3, .{ .buf = p.x.buf, .off = p.x.off }, .{ .buf = glue_y.buf, .off = glue_y.off }, .{ .buf = glue_yq.buf, .off = glue_yq.off }, rows, swiglu_clamp, .{ .buf = scratch.buf, .off = scratch.off });
        try p.rig.finish(pass);
    }
    // the tensor lane's gate and up before its SwiGLU overwrites them
    const gt = try a.dupe(u8, p.rig.bytes(y, n * 2));
    defer a.free(gt);
    const ut = try a.dupe(u8, p.rig.bytes(yq, n * 2));
    defer a.free(ut);
    {
        const pass = p.rig.begin();
        moe.encodeSwigluActq(&p.pipes.tensorops_moe.?, pass.e, view(y), view(yq), view(y), view(yq), rows, @intCast(s.n), swiglu_clamp);
        try p.rig.finish(pass);
    }
    const yb = p.rig.bytes(y, n * 2);
    const yqb = p.rig.bytes(yq, n * 2);
    // the glue's fused call gives the same bytes as the three calls it makes
    for ([_]struct { mine: []const u8, fused: []const u8, what: []const u8 }{ .{ .mine = yb, .fused = p.rig.bytes(glue_y, n * 2), .what = "SwiGLU" }, .{ .mine = yqb, .fused = p.rig.bytes(glue_yq, n * 2), .what = "act_quant" } }) |pair| {
        if (std.mem.indexOfDiff(u8, pair.mine, pair.fused)) |at| return try std.fmt.bufPrint(&p.msg, "column {d}: lane.gateUp's {s} gives 0x{x:0>4} where its three calls give 0x{x:0>4}", .{ at / 2, pair.what, std.mem.readInt(u16, pair.fused[at..][0..2], .little), std.mem.readInt(u16, pair.mine[at..][0..2], .little) });
    }
    // the exact lane's rotated fp16 gate and up rows (the tensor prepass gives the same bits)
    const all = p.rig.bytes(scratch, try ex.gate_up.scratchBytes(w1.k, w1.n, rows));
    const gate_rot: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, all[0 .. s.rows * w1.k * 2]));
    const up_rot: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, all[one..][0 .. s.rows * w3.k * 2]));
    return gateUp(a, .{ &p.tab[0], &p.tab[1] }, .{ gate_rot, up_rot }, gt, ut, yb, yqb, p.rig.bytes(ry, n * 2), p.rig.bytes(ryq, n * 2), swiglu_clamp, rep, &p.msg, keep);
}
