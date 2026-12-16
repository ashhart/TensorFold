//! A sequence's state (KDA states by slot, MLA caches, the MTP head's last) and a window's scratch.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const Ref = @import("weights.zig").Ref;
const hc = @import("../../core/hc.zig");

pub const max_rows = 16;
/// MLA caches: the backbone's 11 layers, then the MTP head's.
pub const max_mla = 12;
pub const max_kda = 34;

/// Bump allocation inside shared buffers, 256-byte aligned.
pub const Arena = struct {
    device: mtl.Device,
    gpa: std.mem.Allocator,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    bytes: usize = 0,
    dry: bool = false, // count the bytes only (a size for a plan)
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn buffer(a: *Arena, len: usize) !Ref {
        if (comptime @import("builtin").os.tag != .macos) {
            std.debug.assert(a.dry);
            a.bytes += @max(len, 16);
            return .{ .buf = .{ .id = undefined } };
        }
        if (a.dry) {
            a.bytes += @max(len, 16);
            return .{ .buf = .{ .id = undefined } };
        }
        const b = try a.device.buffer(@max(len, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        a.buffers.append(a.gpa, b) catch |err| {
            b.deinit();
            return err;
        };
        a.bytes += @max(len, 16);
        @memset(b.contents()[0..@max(len, 16)], 0);
        if (a.follow) |f| f.join(f.ctx, b);
        return .{ .buf = b };
    }

    pub fn deinit(a: *Arena) void {
        if (comptime @import("builtin").os.tag != .macos) {
            a.buffers.deinit(a.gpa);
            return;
        }
        for (a.buffers.items) |b| {
            if (a.follow) |f| f.leave(f.ctx, b);
            b.deinit();
        }
        a.buffers.deinit(a.gpa);
    }
};

const Carve = struct {
    base: Ref,
    at: usize = 0,

    fn take(c: *Carve, len: usize) Ref {
        const r = c.base.at(c.at);
        c.at = std.mem.alignForward(usize, c.at + len, 256);
        return r;
    }
};

pub const Kda = struct {
    st: [2]Ref, // fp32 [heads, dim, dim]
    cs: [2]Ref, // bf16 [taps - 1, 3 width]
    cur: u1 = 0, // which of each pair holds the state now
    proj: Ref, // the last window's stacked projections [rows, proj] (a partial keep replays them)
};

pub const Mla = struct { keys: Ref, ik: Ref, ig: Ref, pool: Ref };

pub const State = struct {
    cap: u32,
    pos: u32 = 0, // backbone tokens in the caches
    mtp_pos: u32 = 0, // the MTP head's rows in its cache
    kda_n: u32 = max_kda,
    kda_st_bytes: usize = 64 * 128 * 128 * 4,
    kda_cs_bytes: usize = 3 * 3 * 8192 * 2,
    activation: cfg.Activation = .bf16,
    kda: [max_kda]Kda = undefined,
    mla: [max_mla]Mla = undefined,

    pub fn reset(s: *State) void {
        s.pos = 0;
        s.mtp_pos = 0;
        for (s.kda[0..s.kda_n]) |*k| {
            k.cur = 0;
            @memset(k.st[0].addr()[0..s.kda_st_bytes], 0);
            @memset(k.cs[0].addr()[0..s.kda_cs_bytes], 0);
        }
    }
};

pub const Scratch = struct {
    ids: Ref, // u32 [rows]: the window's tokens
    next: Ref, // u32 [rows]: tokens after each row (the MTP head's inputs)
    x: [2]Ref, // bf16 [rows, 4, D] streams, alternating at each write-back
    h: Ref, // bf16 [rows, D] embedding rows
    normed: Ref,
    branch: Ref,
    post: Ref,
    comb: Ref,
    inv: Ref,
    mixes: Ref, // fp32 [rows, slices, 25]: each boundary slice's partial mixes and squares
    z: Ref,
    y: Ref, // KDA output [rows, width]
    xp: Ref,
    qr: Ref,
    qp: Ref,
    ql: Ref, // [rows * heads, rank]: dense rows' scores kernel scales them as it loads
    scores: Ref, // bf16 [rows, heads, 2048]
    probs: Ref,
    att: Ref, // [rows * heads, rank]
    vals: Ref, // [rows, heads * v]
    iw: Ref,
    sscore: Ref, // fp32 [rows, cap / 4]
    indices: Ref, // i32 [rows, key width]
    bits: Ref, // u32 [rows, selectWords]: the decode select's marked blocks (glm_select.metal)
    xf: Ref,
    logits_r: Ref, // router fp32 [rows, experts]
    pick: Ref,
    wts: Ref,
    uids: Ref,
    umem: Ref,
    ucount: Ref,
    none: Ref,
    acts: Ref,
    ys: Ref,
    act: Ref,
    ye: Ref,
    gu: Ref,
    actd: Ref,
    raw: Ref,
    hidden: Ref, // bf16 [rows, D]: final-normed rows (the LM head's and the MTP head's input)
    logits: Ref, // bf16 [rows, vocab]
    picks: Ref, // u32 [rows]
    // the MTP head
    m_emb: Ref,
    m_eh: Ref,
    m_x: Ref,
    m_xn: Ref,
    m_out: Ref,
    m_hn: Ref,
    m_logits: Ref,
    m_picks: Ref,
    rl: Ref, // one Mac's route lists: the picks it computes, the peer's (none), their counts and the count's word
    yp: Ref, // fp32 [rows * topk, D]: expert parallel by rows, each pick's down partial
    apart: Ref, // fp32 decode attention blocks: values [rows, blocks, heads, rank], then maxes and sums [rows, blocks, heads]
};

/// The decode select's bitmap words a row: a bit for each of `cap` tokens' pooled blocks.
pub fn selectWords(cap: u32, kpool: u32) u32 {
    return (cap / kpool + 1 + 31) / 32;
}

const Layout = struct { n_kda: u32, n_mla: u32, st_bytes: usize, cs_bytes: usize, proj_bytes: usize, kda_total: usize, mla_bytes: usize };

fn stateLayout(c: *const cfg.Config, cap: u32, shared: bool) !Layout {
    const A = c.actBytes();
    const n_kda = c.countKind(.kda);
    const n_mla = c.countKind(.mla) + @as(u32, if (c.mtp > 0) 1 else 0);
    if (n_kda > max_kda or n_mla > max_mla) return error.BadLayerCount;
    const st_bytes = try std.math.mul(usize, try std.math.mul(usize, c.kda_heads, c.kda_dim), try std.math.mul(usize, c.kda_dim, 4));
    const cs_bytes = try std.math.mul(usize, try std.math.mul(usize, c.conv - 1, 3), try std.math.mul(usize, c.kdaWidth(), A));
    const proj_bytes = if (shared) 0 else try std.math.mul(usize, max_rows, try std.math.mul(usize, c.kdaProj(), A));
    const kda_one = try std.math.add(usize, try std.math.add(usize, try std.math.mul(usize, 2, st_bytes), try std.math.mul(usize, 2, cs_bytes)), try std.math.add(usize, proj_bytes, 5 * 256));
    const kda_total = try std.math.mul(usize, n_kda, kda_one);
    const tok_bytes = try std.math.mul(usize, cap, try std.math.mul(usize, c.kv_lora + 2 * c.i_dim, A));
    const pool_bytes = try std.math.mul(usize, cap / c.kpool + 1, try std.math.mul(usize, c.i_dim, A));
    const mla_bytes = try std.math.add(usize, try std.math.add(usize, tok_bytes, pool_bytes), 4 * 256);
    return .{ .n_kda = n_kda, .n_mla = n_mla, .st_bytes = st_bytes, .cs_bytes = cs_bytes, .proj_bytes = proj_bytes, .kda_total = kda_total, .mla_bytes = mla_bytes };
}

/// The bytes `initState` takes for `cap` tokens (`shared`: with another state's projections).
pub fn stateBytes(c: *const cfg.Config, cap: u32, shared: bool) usize {
    const l = stateLayout(c, cap, shared) catch unreachable;
    return l.kda_total + l.n_mla * l.mla_bytes;
}

/// One sequence's caches for `cap` tokens; with `share`, its KDA projections are `share`'s (any stream's window rows).
pub fn initState(arena: *Arena, c: *const cfg.Config, cap: u32, share: ?*const State) !State {
    const l = try stateLayout(c, cap, share != null);
    if (share) |o| if (o.activation != c.activation or o.kda_n != l.n_kda) return error.IncompatibleStateShare;
    var s: State = .{ .cap = cap, .kda_n = l.n_kda, .kda_st_bytes = l.st_bytes, .kda_cs_bytes = l.cs_bytes, .activation = c.activation };
    var kc: Carve = .{ .base = try arena.buffer(l.kda_total) };
    for (0..l.n_kda) |i| s.kda[i] = .{
        .st = .{ kc.take(l.st_bytes), kc.take(l.st_bytes) },
        .cs = .{ kc.take(l.cs_bytes), kc.take(l.cs_bytes) },
        .proj = if (share) |o| o.kda[i].proj else kc.take(l.proj_bytes),
    };
    const A = c.actBytes();
    for (0..l.n_mla) |i| {
        var m: Carve = .{ .base = try arena.buffer(l.mla_bytes) };
        s.mla[i] = .{
            .keys = m.take(@as(usize, cap) * c.kv_lora * A),
            .ik = m.take(@as(usize, cap) * c.i_dim * A),
            .ig = m.take(@as(usize, cap) * c.i_dim * A),
            .pool = m.take(@as(usize, cap / c.kpool + 1) * c.i_dim * A),
        };
    }
    return s;
}

/// The sequence state for `cap` tokens and the scratch for windows of up to 16 rows.
pub fn init(arena: *Arena, c: *const cfg.Config, cap: u32) !struct { state: State, scratch: Scratch } {
    const R: usize = max_rows;
    const D: usize = c.hidden;
    const A: usize = c.actBytes();
    if (c.kdaWidth() > c.dense_inter) return error.ScratchTooSmall; // kdaStep puts f_b and g_b products made apart in gu
    const s = try initState(arena, c, cap, null);
    const H: usize = c.mla_heads;
    const V: usize = c.vocab;
    const sw: usize = if (c.isF32()) c.keyWidth() else c.i_topk;
    const sizes = [_]usize{
        R * 4,                                                                   R * 4,                    R * 4 * D * A,               R * 4 * D * A,                                R * D * A,
        R * D * A,                                                               R * D * A,                R * 4 * 4,                   R * 16 * 4,                                   R * 4,
        R * hc.partBytes(.{ .width = @intCast(D), .sinkhorn = 0, .eps_e9 = 0 }), 64,                       R * c.kdaWidth() * A,        R * c.xProj() * A,                            R * c.q_lora * A,
        R * c.qrProj() * A,                                                      R * H * c.kv_lora * A,    R * H * sw * A,              R * H * sw * A,                               R * H * c.kv_lora * A,
        R * H * c.v_dim * A,                                                     R * c.i_heads * A,        R * (cap / c.kpool + 1) * 4, R * c.keyWidth() * 4,                         R * selectWords(cap, c.kpool) * 4,
        R * D * 4,                                                               R * c.experts * 4,        R * c.topk * 4,              R * c.topk * 4,                               R * c.topk * 4 + 64,
        R * c.topk * R * 4,                                                      64,                       64,                          R * c.moe_inter * A,                          R * D * A,
        R * (c.topk + 1) * c.moe_inter * A,                                      R * (c.topk + 1) * D * A, R * 2 * c.dense_inter * A,   R * c.dense_inter * A,                        R * D * A,
        R * D * A,                                                               R * V * A,                R * 4,                       R * D * A,                                    R * 2 * D * A,
        R * D * A,                                                               R * D * A,                R * D * A,                   R * D * A,                                    R * V * A,
        R * 4,                                                                   R * c.topk * 4 * 2 + 256, R * c.topk * D * 4,          R * c.attnBlocks() * H * (c.kv_lora + 2) * 4,
    };
    var total: usize = 0;
    for (sizes) |n| total += std.mem.alignForward(usize, n, 256);
    var sc: Carve = .{ .base = try arena.buffer(total) };
    var refs: [sizes.len]Ref = undefined;
    for (sizes, 0..) |n, i| refs[i] = sc.take(n);
    var scratch: Scratch = undefined;
    const info = @typeInfo(Scratch).@"struct";
    inline for (info.field_names, info.field_types, 0..) |name, T, i| {
        if (T == Ref) {
            @field(scratch, name) = refs[flat(i)];
        } else {
            @field(scratch, name) = .{ refs[flat(i)], refs[flat(i) + 1] };
        }
    }
    return .{ .state = s, .scratch = scratch };
}

/// The `sizes` index of Scratch field i (the stream pair `x` takes two).
fn flat(comptime i: usize) usize {
    return if (i <= 2) i else i + 1;
}

test "the scratch sizes line up with its fields" {
    const n = @typeInfo(Scratch).@"struct".field_names.len;
    try std.testing.expectEqual(@as(usize, 53), n);
}
