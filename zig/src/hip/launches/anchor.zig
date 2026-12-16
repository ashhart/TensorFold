//! Deferred anchor GDN replay and rolling conv ring launch wrappers (exact FP32 GDN state).

const Launcher = @import("../launches.zig").Launcher;
const util = @import("util.zig");
const planes = @import("planes.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// Matches AnchorSlot in decode/anchor.hpp.
pub const AnchorSlot = extern struct {
    conv: u64 = 0,
    state: u64 = 0,
    samples: u64 = 0,
    prev_kept: u64 = 0,
    cur_kept: u64 = 0,
};

/// Matches AnchorRound in decode/anchor.hpp.
pub const AnchorRound = extern struct {
    first: u64 = 0,
    count: u64 = 0,
    prev_n: u64 = 0,
    prev_idx: u64 = 0,
    layer_slots: u64 = 0,
};

/// Matches ConvRingArgs in decode/conv_ring.hpp.
pub const ConvRingArgs = extern struct {
    x: u64 = 0,
    kind: c_int = 0,
    weight: u64 = 0,
    qn: u64 = 0,
    channels: c_int = 0,
    kernel: c_int = 0,
    kw: c_int = 0,
    vw: c_int = 0,
    qw: u64 = 0,
    kw_w: u64 = 0,
    eps: f32 = 0,
    norm: c_int = 0,
    ga: u64 = 0,
    gb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    heads: c_int = 0,
    li: c_int = 0,
    slots: c_int = 0,
    max_window: c_int = 0,
    round: AnchorRound = .{},
    x_in: u64 = 0,
    x_k: c_int = 0,
};

/// Matches GdnConvAnchorArgs in recurrence/gdn_conv_anchor.hpp.
pub const GdnConvAnchorArgs = extern struct {
    x: u64 = 0,
    kind: c_int = 0,
    weight: u64 = 0,
    qw: u64 = 0,
    kw_w: u64 = 0,
    eps: f32 = 0,
    ga: u64 = 0,
    gb: u64 = 0,
    a_log: u64 = 0,
    dt_bias: u64 = 0,
    x_in: u64 = 0,
    x_k: c_int = 0,
    y: u64 = 0,
    flags: u64 = 0,
    round: AnchorRound = .{},
    li: c_int = 0,
    slots: c_int = 0,
    max_window: c_int = 0,
    channels: c_int = 0,
    kernel: c_int = 0,
    key_heads: c_int = 0,
    value_heads: c_int = 0,
    dv: c_int = 0,
};

pub fn convSplitRing(l: *const Launcher, c: ConvRingArgs, s: S) Error!void {
    if (c.slots <= 0 or c.channels <= 0 or c.kernel < 1 or c.kernel > 8) return invalid("conv split ring");
    const conv_blocks = cdiv(c.channels, 128);
    const gate_blocks: usize = if (c.x_in != 0 and c.x_k > 0) @intCast(c.heads) else cdiv(c.heads * c.max_window, 128);
    var a: Args = .{};
    try a.add(c);
    try l.go(l.dec.conv_split_ring, dim(conv_blocks + gate_blocks, c.slots, 1), dim(128, 1, 1), 0, s, &a);
}

pub fn convFlushRing(l: *const Launcher, r: AnchorRound, slots: usize, linear_layers: usize, channels: usize, kept: usize, max_window: usize, s: S) Error!void {
    if (slots == 0 or linear_layers == 0 or channels == 0 or kept == 0) return invalid("conv flush ring");
    var a: Args = .{};
    try a.add(r);
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(channels)));
    try a.add(@as(c_int, @intCast(kept)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.dec.conv_flush_ring, dim(cdiv(channels, 128), slots, linear_layers), dim(128, 1, 1), 0, s, &a);
}

pub fn planGdnAnchor(l: *const Launcher, q: u64, y: u64, r: AnchorRound, li: usize, slots: usize, key_heads: usize, value_heads: usize, dv: usize, max_window: usize, s: S) Error!void {
    if (slots == 0 or @rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0) return invalid("gdn anchor");
    var a: Args = .{};
    try a.add(q);
    try a.add(y);
    try a.add(r);
    try a.add(@as(c_int, @intCast(li)));
    try a.add(@as(c_int, @intCast(slots)));
    try a.add(@as(c_int, @intCast(key_heads)));
    try a.add(@as(c_int, @intCast(value_heads)));
    try a.add(@as(c_int, @intCast(dv)));
    try a.add(@as(c_int, @intCast(max_window)));
    try l.go(l.plan.gdn_anchor, dim(@divExact(dv, 8), value_heads, slots), dim(32, 8, 1), 0, s, &a);
}

pub fn planGdnAnchorFlush(l: *const Launcher, r: AnchorRound, slots: usize, linear_layers: usize, key_heads: usize, value_heads: usize, dv: usize, max_window: usize, s: S) Error!void {
    if (slots == 0 or linear_layers == 0 or @rem(dv, 8) != 0 or key_heads < 1 or @rem(value_heads, key_heads) != 0) return invalid("gdn anchor flush");
    // plane li * slots + slot reads layer_slots[plane]: past the z limit, whole layers a launch from their entries
    const layers = planes.runs(linear_layers, slots) orelse return invalid("gdn anchor flush: slots past grid z");
    for (0..layers.count()) |i| {
        const run = layers.at(i);
        var at = r;
        at.layer_slots = planes.shift(r.layer_slots, run.first * slots * @sizeOf(AnchorSlot));
        var a: Args = .{};
        try a.add(at);
        try a.add(@as(c_int, @intCast(slots)));
        try a.add(@as(c_int, @intCast(key_heads)));
        try a.add(@as(c_int, @intCast(value_heads)));
        try a.add(@as(c_int, @intCast(dv)));
        try a.add(@as(c_int, @intCast(max_window)));
        try l.go(l.plan.gdn_anchor_flush, dim(@divExact(dv, 8), value_heads, run.len * slots), dim(32, 8, 1), 0, s, &a);
    }
}

/// Fused 1-launch GDN verify step (conv + SiLU + Q/K norm + optional a/b dot + anchor replay + recurrence).
pub fn planGdnConvAnchor(l: *const Launcher, arg: GdnConvAnchorArgs, max_steps: usize, s: S) Error!void {
    if (arg.slots <= 0 or arg.dv <= 0 or @rem(arg.dv, 32) != 0 or arg.key_heads < 1 or @rem(arg.value_heads, arg.key_heads) != 0)
        return invalid("gdn conv anchor");
    if (arg.flags == 0 or (arg.kind != 1 and arg.kind != 2) or arg.kernel < 1 or arg.kernel > 8)
        return invalid("gdn conv anchor");
    var a: Args = .{};
    try a.add(arg);
    const f = if (max_steps <= 8) l.plan.gdn_conv_anchor_m8 else l.plan.gdn_conv_anchor;
    try l.go(f, dim(@as(usize, @intCast(@divExact(arg.dv, 32))), @as(usize, @intCast(arg.value_heads)), @as(usize, @intCast(arg.slots))), dim(256, 1, 1), 0, s, &a);
}
