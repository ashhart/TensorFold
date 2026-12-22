//! NemoChonk's FFN branch on HIP: the latent shortcut MoE over two expert tiers, and the dense FFN (clamped ReLU²).
const std = @import("std");
const hip = @import("hip");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const point = @import("probe.zig").mark;
const project = @import("project.zig").project;

const nc = hip.launches.nemochonk;
const ops = hip.ops;
const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = weights.Projection;

/// The widths and constants the branch reads from the config.
pub const Shape = struct {
    d: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    scale: f32,
    clamp: f32,
    eps: f32,

    pub fn of(c: *const config.Config) Shape {
        return .{ .d = c.hidden, .experts = c.experts, .top_k = c.topk, .latent = c.latent, .inter = c.moe_inter, .scale = c.routed_scale, .clamp = c.clamp_scale, .eps = c.norm_eps };
    }
};

fn act(o: Ops) Kind {
    return if (o.bf16) .bf16 else .f16;
}

/// relu(c tanh(x / c)) squared of `n` values, in the activation kind.
fn relu2(o: Ops, x: Tensor, n: usize, clamp: f32) ops.Error!Tensor {
    const out: Tensor = .{ .ptr = try o.arena.take(n * 2), .kind = act(o) };
    try nc.relu2(o.l, x.ptr, @backingInt(x.kind), out.ptr, @backingInt(out.kind), n, clamp, o.stream);
    return out;
}

/// w2(relu2(w1 x)) of `rows` rows: fp32 [rows, w2.n].
pub fn dense(o: Ops, w1: Projection, w2: Projection, x: Tensor, rows: usize, clamp: f32) ops.Error!Tensor {
    const h = try project(o, x, w1, rows, true);
    return project(o, try relu2(o, h, rows * w1.n, clamp), w2, rows, true);
}

/// Each pair's expert output from one tier: fp32 [pairs, latent], zero for a pair whose expert is elsewhere.
fn tier(o: Ops, t: weights.Tier, s: Shape, z: Tensor, pick: u64, pairs: usize) ops.Error!u64 {
    return tierBy(o, t, s, z, pick, pairs, groupable(t, pairs));
}

/// `tier`, its pairs grouped by expert or a pair a row (`group` needs `groupable`).
pub fn tierBy(o: Ops, t: weights.Tier, s: Shape, z: Tensor, pick: u64, pairs: usize, group: bool) ops.Error!u64 {
    const local = try o.arena.of(i32, pairs);
    try o.moeLocalize(pick, t.remap, local, pairs, t.count);
    if (group) return grouped(o, t, s, z, local, pairs);
    const h = try o.arena.of(f32, pairs * s.inter);
    try ops.exl3.routed(o, z, s.top_k, t.w1, local, pairs, h, s.inter);
    const a = try relu2(o, .{ .ptr = h, .kind = .f32 }, pairs * s.inter, s.clamp);
    const y = try o.arena.of(f32, pairs * s.latent);
    try ops.exl3.routed(o, a, 1, t.w2, local, pairs, y, s.latent);
    return y;
}

/// Prompt pairs whose tier the grouped linear takes: enough rows to share an expert, 3-bit stacks within the sort.
pub fn groupable(t: weights.Tier, pairs: usize) bool {
    const w1 = t.w1.exl3 orelse return false;
    const w2 = t.w2.exl3 orelse return false;
    const ok = std.mem.indexOfScalar(u32, &nc.grouped_widths, w1.halves) != null and w1.halves == w2.halves;
    return pairs >= 64 and ok and t.count <= nc.sort_experts and !w1.mul24 and !w2.mul24 and !w1.packed_nb and !w2.packed_nb;
}

/// `tier` with the pairs sorted by expert: each expert's tiles are read once for all its rows.
fn grouped(o: Ops, t: weights.Tier, s: Shape, z: Tensor, local: u64, pairs: usize) ops.Error!u64 {
    const w1 = t.w1.exl3.?;
    const w2 = t.w2.exl3.?;
    const order = try o.arena.of(i32, pairs);
    const slot = try o.arena.of(i32, pairs);
    const offsets = try o.arena.of(i32, t.count + 1);
    try nc.sortPairs(o.l, local, pairs, t.count, order, slot, offsets, o.stream);
    const xh1 = try o.arena.take(pairs * s.latent * 2);
    try nc.rotInSorted(o.l, z.ptr, @backingInt(z.kind), s.top_k, true, w1.suh, local, order, offsets, t.count, xh1, pairs, s.latent, o.stream);
    const h = try o.arena.of(f32, pairs * s.inter);
    try nc.linearGrouped(o.l, xh1, w1.trellis, w1.halves, w1.svh, offsets, t.count, h, pairs, s.latent, s.inter, o.stream);
    const a = try relu2(o, .{ .ptr = h, .kind = .f32 }, pairs * s.inter, s.clamp);
    const xh2 = try o.arena.take(pairs * s.inter * 2);
    try nc.rotInSorted(o.l, a.ptr, @backingInt(a.kind), 1, false, w2.suh, local, order, offsets, t.count, xh2, pairs, s.inter, o.stream);
    const ys = try o.arena.of(f32, pairs * s.latent);
    try nc.linearGrouped(o.l, xh2, w2.trellis, w2.halves, w2.svh, offsets, t.count, ys, pairs, s.inter, s.latent, o.stream);
    const y = try o.arena.of(f32, pairs * s.latent);
    try nc.gatherRows(o.l, ys, slot, y, pairs, s.latent, o.stream);
    return y;
}

/// The host tier with its chosen experts copied once into the stage's VRAM (host stack layout) for a prompt's pairs.
fn staged(o: Ops, t: weights.Tier, st: weights.Stage, pick: u64, pairs: usize) !weights.Tier {
    // the counting stream copies nothing, so the picks stay unknown
    if (o.stream == hip.counting or pairs > st.ids.len) return t;
    const hw = t.host.?;
    const buf = st.buf;
    const ids = st.ids[0..pairs];
    try hip.raw.downloadAddr(buf.r, pick, std.mem.sliceAsBytes(ids), o.stream);
    try hip.runtime.check(buf.r.api.hipStreamSynchronize(o.stream));
    const seen = st.seen[0..t.count];
    @memset(seen, false);
    const e1 = hw.w1.len / t.count;
    const e2 = hw.w2.len / t.count;
    for (ids) |p| {
        const slot = hw.slots[@intCast(p)];
        if (slot < 0 or seen[@intCast(slot)]) continue;
        const at: usize = @intCast(slot);
        seen[at] = true;
        try hip.raw.upload(buf, at * e1, hw.w1[at * e1 ..][0..e1], o.stream);
        try hip.raw.upload(buf, hw.w1.len + at * e2, hw.w2[at * e2 ..][0..e2], o.stream);
    }
    var out = t;
    out.w1.exl3.?.trellis = buf.base();
    out.w2.exl3.?.trellis = buf.base() + hw.w1.len;
    return out;
}

/// The routed picks and weights a MoE layer chose, as the forward keeps them for a test or a route tap.
pub const Route = struct { pick: u64, wts: u64 };

/// The routed branch's input: the shortcut reader of `pre` (the streams of `pre_kind` before the mixer), normed.
pub fn shortcut(o: Ops, m: weights.Moe, s: Shape, pre: u64, pre_kind: c_int, rows: usize) ops.Error!Tensor {
    const kind = act(o);
    const x_sc: Tensor = .{ .ptr = try o.arena.take(rows * s.d * 2), .kind = kind };
    try nc.readNorm(o.l, pre, pre_kind, m.reader, m.pre_norm, x_sc.ptr, @backingInt(kind), rows, s.d, s.eps, o.stream);
    return x_sc;
}

/// The shortcut MoE: routed experts on `x_sc` (`shortcut`), the shared one on `x_ffn`; fp32 [rows, d].
pub fn moe(o: Ops, m: weights.Moe, s: Shape, x_sc: Tensor, x_ffn: Tensor, rows: usize, route: ?*Route, stage: ?weights.Stage) !Tensor {
    const kind = act(o);
    const logits = try project(o, x_sc, m.gate, rows, true);
    point("moe.gate");
    const pairs = rows * s.top_k;
    const pick = try o.arena.of(i32, pairs);
    const wts = try o.arena.of(f32, pairs);
    try nc.route(o.l, logits.ptr, m.bias, pick, wts, rows, s.experts, s.top_k, s.scale, o.stream);
    if (route) |r| r.* = .{ .pick = pick, .wts = wts };
    point("moe.route");
    const z = try project(o, x_sc, m.down, rows, false);
    point("moe.down");
    // a prompt's host experts are read once each, from VRAM; a decode row reads its few over PCIe
    const host: ?weights.Tier = if (m.host) |h| (if (rows > 1 and stage != null) try staged(o, h, stage.?, pick, pairs) else h) else null;
    point("moe.stage");
    // each tier writes its pairs and zeros elsewhere: the first present one's output, plus the other's
    const first = m.vram orelse host.?;
    const y = try tier(o, first, s, z, pick, pairs);
    point("moe.vram");
    if (m.vram != null) if (host) |h| {
        const yh: Tensor = .{ .ptr = try tier(o, h, s, z, pick, pairs), .kind = .f32 };
        try o.add(.{ .ptr = y, .kind = .f32 }, yh, .{ .ptr = y, .kind = .f32 }, pairs * s.latent);
        point("moe.host");
    };
    const sum: Tensor = .{ .ptr = try o.arena.take(rows * s.latent * 2), .kind = kind };
    try o.moeCombine(y, wts, sum, rows, s.top_k, s.latent);
    const normed: Tensor = .{ .ptr = try o.arena.take(rows * s.latent * 2), .kind = kind };
    try o.rms(sum, m.latent_norm, normed, rows, s.latent, s.eps);
    const routed = try project(o, normed, m.up, rows, true);
    point("moe.up");
    const shared = try dense(o, m.shared_w1, m.shared_w2, x_ffn, rows, s.clamp);
    try o.add(routed, shared, routed, rows * s.d);
    point("moe.shared");
    return routed;
}
