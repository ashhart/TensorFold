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
    const local = try o.arena.of(i32, pairs);
    try o.moeLocalize(pick, t.remap, local, pairs, t.count);
    const h = try o.arena.of(f32, pairs * s.inter);
    try ops.exl3.routed(o, z, s.top_k, t.w1, local, pairs, h, s.inter);
    const a = try relu2(o, .{ .ptr = h, .kind = .f32 }, pairs * s.inter, s.clamp);
    const y = try o.arena.of(f32, pairs * s.latent);
    try ops.exl3.routed(o, a, 1, t.w2, local, pairs, y, s.latent);
    return y;
}

/// The host tier with its chosen experts copied once into `buf` (VRAM, the host stack's layout) for a prompt's pairs.
fn staged(o: Ops, t: weights.Tier, buf: hip.memory.DeviceBuffer, pick: u64, pairs: usize) !weights.Tier {
    const hw = t.host.?;
    const ids = try std.heap.page_allocator.alloc(i32, pairs);
    defer std.heap.page_allocator.free(ids);
    try hip.raw.downloadAddr(buf.r, pick, std.mem.sliceAsBytes(ids), o.stream);
    try hip.runtime.check(buf.r.api.hipStreamSynchronize(o.stream));
    const seen = try std.heap.page_allocator.alloc(bool, t.count);
    defer std.heap.page_allocator.free(seen);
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
pub fn moe(o: Ops, m: weights.Moe, s: Shape, x_sc: Tensor, x_ffn: Tensor, rows: usize, route: ?*Route, stage: ?hip.memory.DeviceBuffer) !Tensor {
    const kind = act(o);
    const logits = try project(o, x_sc, m.gate, rows, true);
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
