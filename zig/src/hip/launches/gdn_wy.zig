//! Chunked WY-form gated delta prefill on gfx12 WMMA (recurrence/gdn_wy.hip): conv4, in-place prep and fused rec+gnorm.

const std = @import("std");
const runtime = @import("../runtime.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const Event = @import("../stream.zig").Event;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Chunk size (BT), head width (DK = DV), and per-chunk LW element stride (W + U + P in fp16).
pub const chunk_rows: usize = 64;
pub const head_dim: usize = 128;
pub const lw_stride: usize = 2 * chunk_rows * head_dim + chunk_rows * chunk_rows;
/// Sub-pass token count (multiple of chunk_rows): 2 overlapped slots + shared vb_sub fit inside R9700's 64 MiB MALL.
pub const sub_tokens: usize = 768;

/// Auxiliary stream and ordering events for overlapping `conv + prep` (caller stream) with `rec + gnorm` (32 CUs).
pub const Aux = struct {
    stream: Stream,
    ready: [2]Event,
    free_ws: [2]Event,

    fn init(r: *const runtime.Runtime) Error!Aux {
        var stream = try Stream.init(r);
        errdefer stream.deinit();
        var r0 = try Event.init(r, false);
        errdefer r0.deinit();
        var r1 = try Event.init(r, false);
        errdefer r1.deinit();
        var f0 = try Event.init(r, false);
        errdefer f0.deinit();
        var f1 = try Event.init(r, false);
        errdefer f1.deinit();
        return .{ .stream = stream, .ready = .{ r0, r1 }, .free_ws = .{ f0, f1 } };
    }

    fn deinit(self: *Aux) void {
        for (&self.ready) |*e| e.deinit();
        for (&self.free_ws) |*e| e.deinit();
        self.stream.deinit();
        self.* = undefined;
    }
};

pub const Fns = struct {
    conv: Function,
    prep: Function,
    rec: Function,
    rec_rot: Function,
    rec_f16: Function,
    rec_rot_f16: Function,
    wmma12: bool,
    aux: ?Aux = null,

    pub fn load(r: *const runtime.Runtime, m: Module, wmma12: bool) Error!Fns {
        const conv = try m.function("tf_gdn_wy_conv");
        const prep = try m.function("tf_gdn_wy_prep");
        const rec = try m.function("tf_gdn_wy_rec");
        const rec_rot = try m.function("tf_gdn_wy_rec_rot");
        const rec_f16 = try m.function("tf_gdn_wy_rec_f16");
        const rec_rot_f16 = try m.function("tf_gdn_wy_rec_rot_f16");
        const aux: ?Aux = if (wmma12) try Aux.init(r) else null;
        return .{ .conv = conv, .prep = prep, .rec = rec, .rec_rot = rec_rot, .rec_f16 = rec_f16, .rec_rot_f16 = rec_rot_f16, .wmma12 = wmma12, .aux = aux };
    }

    pub fn unload(self: *Fns) void {
        if (self.aux) |*a| {
            a.deinit();
            self.aux = null;
        }
    }
};

/// Mirrors `tf::rocm::WyConvArgs` in `recurrence/gdn_wy_common.hpp`.
pub const ConvArgs = extern struct {
    qkv: u64,
    cw: u64,
    cst: u64,
    nst: u64,
    qw: u64,
    kw_w: u64,
    qk_eps: f32,
    _pad0: u32 = 0,
    a_in: u64,
    b_in: u64,
    a_log: u64,
    dt_bias: u64,
    q_sub: u64,
    k_sub: u64,
    vb_sub: u64,
    g2_sub: u64,
    b_sub: u64,
    bg_sub: u64,
    kind: c_int,
    sub_off: c_int,
    sub_len: c_int,
    total_len: c_int,
    key_heads: c_int,
    value_heads: c_int,
};

/// Mirrors `tf::rocm::WyRecArgs` in `recurrence/gdn_wy_common.hpp`.
pub const RecArgs = extern struct {
    q_sub: u64,
    kt_sub: u64,
    lw_buf: u64,
    g2_sub: u64,
    state: u64,
    norm_w: u64,
    z: u64,
    out: u64,
    suh: u64 = 0,
    norm_eps: f32,
    kind: c_int,
    sigmoid_gate: c_int,
    sub_len: c_int,
    key_heads: c_int,
    value_heads: c_int,
};

/// Sub-pass workspace addresses sliced from scratch (`k_kt_sub` holds K before prep and K^T in-place after prep).
pub const Workspace = struct {
    q_sub: u64,
    k_kt_sub: u64,
    vb_sub: u64,
    lw_buf: u64,
    g2_sub: u64,
    b_sub: u64,
    bg_sub: u64,

    fn alignUp(n: usize) usize {
        return (n + 255) & ~@as(usize, 255);
    }

    fn slotBytes(sub_len: usize, key_heads: usize, value_heads: usize) usize {
        const sc = (sub_len + chunk_rows - 1) / chunk_rows;
        const qk_b = alignUp(sc * key_heads * chunk_rows * head_dim * 2);
        const lw_b = alignUp(sc * value_heads * lw_stride * 2);
        const g_b = alignUp(sc * value_heads * chunk_rows * 4);
        return qk_b * 2 + lw_b + g_b * 3;
    }

    fn vbBytes(sub_len: usize, value_heads: usize) usize {
        const sc = (sub_len + chunk_rows - 1) / chunk_rows;
        return alignUp(sc * value_heads * chunk_rows * head_dim * 2);
    }

    /// Bytes for one sub-pass slot (used when `total_len <= sub_len`).
    pub fn bytes(sub_len: usize, key_heads: usize, value_heads: usize) usize {
        return slotBytes(sub_len, key_heads, value_heads) + vbBytes(sub_len, value_heads);
    }

    /// Bytes for `total_len`: 1 slot for a single sub-pass, or 2 overlapped slots sharing one `vb_sub` for multi-pass.
    pub fn bytesFor(total_len: usize, sub_len: usize, key_heads: usize, value_heads: usize) usize {
        const step = @max(chunk_rows, sub_len);
        const span = @min(step, @max(@as(usize, 1), total_len));
        const slots: usize = if (total_len > step) 2 else 1;
        return slotBytes(span, key_heads, value_heads) * slots + vbBytes(span, value_heads);
    }

    fn sliceSlot(base: u64, vb_sub: u64, sub_len: usize, key_heads: usize, value_heads: usize) Workspace {
        const sc = (sub_len + chunk_rows - 1) / chunk_rows;
        const qk_b = alignUp(sc * key_heads * chunk_rows * head_dim * 2);
        const lw_b = alignUp(sc * value_heads * lw_stride * 2);
        const g_b = alignUp(sc * value_heads * chunk_rows * 4);
        var at = base;
        const q_sub = at;
        at += qk_b;
        const k_kt_sub = at;
        at += qk_b;
        const lw_buf = at;
        at += lw_b;
        const g2_sub = at;
        at += g_b;
        const b_sub = at;
        at += g_b;
        const bg_sub = at;
        return .{
            .q_sub = q_sub,
            .k_kt_sub = k_kt_sub,
            .vb_sub = vb_sub,
            .lw_buf = lw_buf,
            .g2_sub = g2_sub,
            .b_sub = b_sub,
            .bg_sub = bg_sub,
        };
    }

    pub fn slice(base: u64, sub_len: usize, key_heads: usize, value_heads: usize) Workspace {
        const vb_b = vbBytes(sub_len, value_heads);
        return sliceSlot(base + vb_b, base, sub_len, key_heads, value_heads);
    }

    pub fn slicePair(base: u64, sub_len: usize, key_heads: usize, value_heads: usize) [2]Workspace {
        const vb_b = vbBytes(sub_len, value_heads);
        const sb = slotBytes(sub_len, key_heads, value_heads);
        return .{
            sliceSlot(base + vb_b, base, sub_len, key_heads, value_heads),
            sliceSlot(base + vb_b + sb, base, sub_len, key_heads, value_heads),
        };
    }
};

/// Inputs and outputs for one full fused GDN prefill layer (conv4 + QK-norm + gate/beta + WY scan + fused gnorm).
pub const PrefillArgs = struct {
    qkv: u64,
    cw: u64,
    cst: u64,
    nst: u64,
    qw: u64,
    kw_w: u64,
    qk_eps: f32,
    a_in: u64,
    b_in: u64,
    a_log: u64,
    dt_bias: u64,
    state: u64,
    norm_w: u64,
    z: u64,
    out: u64,
    /// Optional EXL3 out_proj `suh` (fp16 [value_heads, 128]). Non-zero fuses bit-exact fwht128 -> fp16 `out`.
    suh: u64 = 0,
    norm_eps: f32,
    sigmoid_gate: bool,
    kind: c_int,
    length: usize,
    key_heads: usize,
    value_heads: usize,
    scratch: u64,
    sub_len: usize = sub_tokens,
    state_f16: bool = false,
};

/// Shapes the gfx12 WY prefill serves: conv kernel 4, dk = dv = 128, fp16/bf16 acts, positive aligned heads.
pub fn fits(length: usize, key_heads: usize, value_heads: usize, dk: usize, dv: usize, conv: usize, kind: c_int) bool {
    return length > 0 and key_heads > 0 and value_heads >= key_heads and value_heads % key_heads == 0 and
        dk == head_dim and dv == head_dim and conv == 4 and (kind == 1 or kind == 2);
}

pub fn launchConv(l: *const Launcher, p: PrefillArgs, w: Workspace, off: usize, sl: usize, write_nst: bool, s: S) Error!void {
    const sc = (sl + chunk_rows - 1) / chunk_rows;
    const total_heads = 2 * p.key_heads + p.value_heads;
    const ch = total_heads * head_dim;
    const n_main = sc * ((total_heads + 3) / 4);
    const n_g = (sc * p.value_heads + 1) / 2;
    const n_d = if (write_nst and p.nst != 0) (3 * ch + 63) / 64 else 0;
    const ca: ConvArgs = .{
        .qkv = p.qkv,
        .cw = p.cw,
        .cst = p.cst,
        .nst = if (write_nst) p.nst else 0,
        .qw = p.qw,
        .kw_w = p.kw_w,
        .qk_eps = p.qk_eps,
        .a_in = p.a_in,
        .b_in = p.b_in,
        .a_log = p.a_log,
        .dt_bias = p.dt_bias,
        .q_sub = w.q_sub,
        .k_sub = w.k_kt_sub,
        .vb_sub = w.vb_sub,
        .g2_sub = w.g2_sub,
        .b_sub = w.b_sub,
        .bg_sub = w.bg_sub,
        .kind = p.kind,
        .sub_off = @intCast(off),
        .sub_len = @intCast(sl),
        .total_len = @intCast(p.length),
        .key_heads = @intCast(p.key_heads),
        .value_heads = @intCast(p.value_heads),
    };
    var a: Args = .{};
    try a.add(ca);
    try l.go(l.gdn_wy.conv, dim(n_main + n_g + n_d, 1, 1), dim(64, 1, 1), 0, s, &a);
}

pub fn launchPrep(l: *const Launcher, p: PrefillArgs, w: Workspace, sl: usize, s: S) Error!void {
    const sc = (sl + chunk_rows - 1) / chunk_rows;
    var a: Args = .{};
    try a.add(w.q_sub);
    try a.add(w.k_kt_sub);
    try a.add(w.vb_sub);
    try a.add(w.g2_sub);
    try a.add(w.b_sub);
    try a.add(w.bg_sub);
    try a.add(w.lw_buf);
    try a.add(@as(c_int, @intCast(sl)));
    try a.add(@as(c_int, @intCast(p.key_heads)));
    try a.add(@as(c_int, @intCast(p.value_heads)));
    try l.go(l.gdn_wy.prep, dim(sc, p.key_heads, 1), dim(256, 1, 1), 0, s, &a);
}

pub fn launchRec(l: *const Launcher, p: PrefillArgs, w: Workspace, off: usize, sl: usize, s: S) Error!void {
    const row_byte_off = off * p.value_heads * head_dim * 2;
    const ra: RecArgs = .{
        .q_sub = w.q_sub,
        .kt_sub = w.k_kt_sub,
        .lw_buf = w.lw_buf,
        .g2_sub = w.g2_sub,
        .state = p.state,
        .norm_w = p.norm_w,
        .z = p.z + row_byte_off,
        .out = p.out + row_byte_off,
        .suh = p.suh,
        .norm_eps = p.norm_eps,
        .kind = p.kind,
        .sigmoid_gate = @intFromBool(p.sigmoid_gate),
        .sub_len = @intCast(sl),
        .key_heads = @intCast(p.key_heads),
        .value_heads = @intCast(p.value_heads),
    };
    var a: Args = .{};
    try a.add(ra);
    const fn_rec = if (p.state_f16)
        (if (p.suh != 0) l.gdn_wy.rec_rot_f16 else l.gdn_wy.rec_f16)
    else
        (if (p.suh != 0) l.gdn_wy.rec_rot else l.gdn_wy.rec);
    try l.go(fn_rec, dim(p.value_heads, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Runs the fused GDN prefill in MALL-resident `p.sub_len` sub-passes (2-stream overlap when >1 pass).
pub fn prefill(l: *const Launcher, p: PrefillArgs, s: S) Error!void {
    if (!l.gdn_wy.wmma12) return invalid("gdn wy requires gfx12 wmma");
    if (!fits(p.length, p.key_heads, p.value_heads, head_dim, head_dim, 4, p.kind)) return invalid("gdn wy shape");
    const step = @max(chunk_rows, p.sub_len);
    if (s == util.counting or p.length <= step or l.gdn_wy.aux == null) {
        const w = Workspace.slice(p.scratch, @min(step, p.length), p.key_heads, p.value_heads);
        var off: usize = 0;
        while (off < p.length) {
            const sl = @min(step, p.length - off);
            const last = off + sl >= p.length;
            try launchConv(l, p, w, off, sl, last, s);
            try launchPrep(l, p, w, sl, s);
            try launchRec(l, p, w, off, sl, s);
            off += sl;
        }
        return;
    }
    const aux = l.gdn_wy.aux.?;
    const caller: Stream = .{ .r = l.r, .handle = s };
    const pair = Workspace.slicePair(p.scratch, step, p.key_heads, p.value_heads);
    var off: usize = 0;
    var pass: usize = 0;
    while (off < p.length) : (pass += 1) {
        const sl = @min(step, p.length - off);
        const last = off + sl >= p.length;
        const b = pass & 1;
        if (pass >= 2) try caller.wait(aux.free_ws[b]);
        try launchConv(l, p, pair[b], off, sl, last, s);
        try launchPrep(l, p, pair[b], sl, s);
        try aux.ready[b].record(caller);
        try aux.stream.wait(aux.ready[b]);
        try launchRec(l, p, pair[b], off, sl, aux.stream.handle);
        try aux.free_ws[b].record(aux.stream);
        off += sl;
    }
    try caller.wait(aux.free_ws[(pass - 1) & 1]);
}

test "gdn wy shape admission, workspace sizing and ABI layouts" {
    try std.testing.expect(fits(1, 16, 32, 128, 128, 4, 2));
    try std.testing.expect(fits(8192, 16, 48, 128, 128, 4, 1));
    try std.testing.expect(!fits(0, 16, 32, 128, 128, 4, 2));
    try std.testing.expect(!fits(64, 16, 30, 128, 128, 4, 2));
    try std.testing.expect(!fits(64, 16, 32, 64, 128, 4, 2));
    try std.testing.expect(!fits(64, 16, 32, 128, 128, 3, 2));
    try std.testing.expect(!fits(64, 16, 32, 128, 128, 4, 0));
    const single = Workspace.bytesFor(768, 768, 16, 32);
    const pair_b = Workspace.bytesFor(8192, 768, 16, 32);
    try std.testing.expect(single < 28 * 1024 * 1024);
    try std.testing.expect(pair_b < 50 * 1024 * 1024);
    const p = Workspace.slicePair(0x10000, 768, 16, 32);
    try std.testing.expectEqual(p[0].vb_sub, p[1].vb_sub);
    try std.testing.expect(p[1].bg_sub + 768 * 32 * 4 <= 0x10000 + pair_b);
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(RecArgs));
}
