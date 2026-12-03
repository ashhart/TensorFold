//! Per-stream ring lanes, scratch buffers, and snapshot state for Dory 2DSD-DFlash.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");

const Stream = lanes.Stream;
const Config = dp.Config;
const max_block = dp.max_block;
const TapSegDesc = dp.TapSegDesc;
const B = fwd.B;

pub const Lane = struct {
    k: [dc.max_layers]mtl.Buffer,
    v: [dc.max_layers]mtl.Buffer,
    made: bool = false,
    pre_opened: bool = false,
    end: u64 = 0,
    from: u64 = 0,
    held: [max_block]u32 = @splat(0),
    held_len: u32 = 0,
};

pub const max_hold_batch: usize = dc.max_streams;

pub fn holdBatchFor(dev: mtl.Device, high_core: bool) usize {
    const ws_gib = dev.maxWorkingSet() >> 30;
    if (ws_gib >= 128) return 16;
    if (high_core) return 8;
    return 4;
}

/// RAM-scaled drafter Split-KV partial capacity on Metal 3: 0 extra bytes on 8 GB Macs, full batched 4K window on.
pub fn poBlocksFor(dev: mtl.Device, key_blocks: usize, hold_batch: usize) usize {
    const ws_gib = dev.maxWorkingSet() >> 30;
    if (ws_gib <= 6) return key_blocks;
    return key_blocks * hold_batch;
}

pub const Scratch = struct {
    ids: mtl.Buffer, // shared u32 [hold_batch]
    resid: mtl.Buffer, // private bf16 [b_rows, D]
    x: mtl.Buffer, // private bf16 [align64(b_rows + 1), D]
    q: mtl.Buffer, // private bf16 [b_rows, Q]
    k: mtl.Buffer, // private bf16 [max(absorb_rows, b_rows), KV]
    v: mtl.Buffer, // private bf16 [max(absorb_rows, b_rows), KV]
    qn: mtl.Buffer, // private bf16 [b_rows, Q]
    attn: mtl.Buffer, // private bf16 [b_rows, Q]
    y: mtl.Buffer, // private bf16 [b_rows, D]
    y_sk4: mtl.Buffer, // private f32 [max(8*min(max(b_rows,blk),16), 4*max(min(absorb_rows,64), b_rows)), D]
    mg: mtl.Buffer, // private bf16 [b_rows, F]
    mu: mtl.Buffer, // private bf16 [b_rows, F]
    act: mtl.Buffer, // private bf16 [b_rows, F]
    absorb_in: mtl.Buffer, // private bf16 [b_rows, tap_count * D]
    fcx: mtl.Buffer, // private bf16 [max(absorb_rows, b_rows), D]
    hctx: mtl.Buffer, // private bf16 [max(absorb_rows, b_rows), D]
    raw_logits: mtl.Buffer, // private bf16/f32 logits or fused argmax pairs
    seq: mtl.Buffer, // shared u32 [b_rows]
    pm: mtl.Buffer, // private f32 [parts]
    pl: mtl.Buffer, // private f32 [parts]
    po: mtl.Buffer, // private f32 [parts * DH]
    inv: mtl.Buffer, // shared f32 [DH/2]
    exl3_head: ?mtl.Buffer = null, // private EXL3 scratch when target lm_head is non-NAX EXL3

    pub fn bytes(c: *const Config, hold_batch: usize, absorb_rows: usize, key_blocks: usize, use_nax: bool, fused_head: bool, exl3_head_bytes: usize) usize {
        const blk: usize = c.block;
        const b_rows: usize = hold_batch * blk;
        const max_slots: usize = hold_batch * (blk - 1);
        const d: usize = c.hidden;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const ffn: usize = c.ffn;
        const v: usize = c.vocab;
        const part_rows = if (use_nax) b_rows else blk;
        const parts = @as(usize, c.heads) * part_rows * key_blocks;
        const x_rows = std.mem.alignForward(usize, b_rows + 1, 64);
        const abs_rows = @max(absorb_rows, b_rows);
        const sk_rows = @max(@min(absorb_rows, @as(usize, 64)), b_rows);
        const sk_bytes = @max(8 * @min(@max(b_rows, blk), @as(usize, 16)) * d * 4, @as(usize, 4) * sk_rows * d * 4);
        const argmax_bytes = @max(((v + 31) / 32) * 8, max_slots * ((v + 63) / 64) * 8);
        const raw_bytes = if (use_nax)
            @max(@max(max_slots * v * 2, v * 4), argmax_bytes)
        else if (fused_head)
            argmax_bytes
        else
            @max(@max(blk * v * 2, v * 4), argmax_bytes);
        return @max(hold_batch * 4, 16) +
            2 * @max(b_rows * d * 2, 16) +
            @max(sk_bytes, 16) +
            @max(x_rows * d * 2, 16) +
            3 * @max(b_rows * qd * 2, 16) +
            2 * @max(abs_rows * kvd * 2, 16) +
            3 * @max(b_rows * ffn * 2, 16) +
            @max(b_rows * @as(usize, c.tap_count) * d * 2, 16) +
            2 * @max(abs_rows * d * 2, 16) +
            @max(raw_bytes, 16) +
            @max(b_rows * 4, 16) +
            2 * @max(parts * 4, 16) +
            @max(parts * c.head_dim * 4, 16) +
            @max((c.head_dim / 2) * 4, 16) +
            if (exl3_head_bytes > 0) @max(exl3_head_bytes, 16) else 0;
    }

    pub fn init(device: mtl.Device, c: *const Config, hold_batch: usize, absorb_rows: usize, key_blocks: usize, use_nax: bool, fused_head: bool, exl3_head_bytes: usize) !Scratch {
        const blk: usize = c.block;
        const b_rows: usize = hold_batch * blk;
        const max_slots: usize = hold_batch * (blk - 1);
        const d: usize = c.hidden;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const ffn: usize = c.ffn;
        const v: usize = c.vocab;
        const part_rows = if (use_nax) b_rows else blk;
        const parts = @as(usize, c.heads) * part_rows * key_blocks;
        const abs_rows = @max(absorb_rows, b_rows);
        const sk_rows = @max(@min(absorb_rows, @as(usize, 64)), b_rows);
        const sk_bytes = @max(8 * @min(@max(b_rows, blk), @as(usize, 16)) * d * 4, @as(usize, 4) * sk_rows * d * 4);
        const argmax_bytes = @max(((v + 31) / 32) * 8, max_slots * ((v + 63) / 64) * 8);
        const raw_bytes = if (use_nax)
            @max(@max(max_slots * v * 2, v * 4), argmax_bytes)
        else if (fused_head)
            argmax_bytes
        else
            @max(@max(blk * v * 2, v * 4), argmax_bytes);
        const priv = mtl.ResourceOptions.private;
        const sh = mtl.ResourceOptions.shared;

        var s: Scratch = undefined;
        s.ids = try device.buffer(@max(hold_batch * 4, 16), sh);
        errdefer s.ids.deinit();
        s.resid = try device.buffer(@max(b_rows * d * 2, 16), priv);
        errdefer s.resid.deinit();
        s.x = try device.buffer(@max(std.mem.alignForward(usize, b_rows + 1, 64) * d * 2, 16), priv);
        errdefer s.x.deinit();
        s.q = try device.buffer(@max(b_rows * qd * 2, 16), priv);
        errdefer s.q.deinit();
        s.k = try device.buffer(@max(abs_rows * kvd * 2, 16), priv);
        errdefer s.k.deinit();
        s.v = try device.buffer(@max(abs_rows * kvd * 2, 16), priv);
        errdefer s.v.deinit();
        s.qn = try device.buffer(@max(b_rows * qd * 2, 16), priv);
        errdefer s.qn.deinit();
        s.attn = try device.buffer(@max(b_rows * qd * 2, 16), priv);
        errdefer s.attn.deinit();
        s.y = try device.buffer(@max(b_rows * d * 2, 16), priv);
        errdefer s.y.deinit();
        s.y_sk4 = try device.buffer(@max(sk_bytes, 16), priv);
        errdefer s.y_sk4.deinit();
        s.mg = try device.buffer(@max(b_rows * ffn * 2, 16), priv);
        errdefer s.mg.deinit();
        s.mu = try device.buffer(@max(b_rows * ffn * 2, 16), priv);
        errdefer s.mu.deinit();
        s.act = try device.buffer(@max(b_rows * ffn * 2, 16), priv);
        errdefer s.act.deinit();
        s.absorb_in = try device.buffer(@max(b_rows * @as(usize, c.tap_count) * d * 2, 16), priv);
        errdefer s.absorb_in.deinit();
        s.fcx = try device.buffer(@max(abs_rows * d * 2, 16), priv);
        errdefer s.fcx.deinit();
        s.hctx = try device.buffer(@max(abs_rows * d * 2, 16), priv);
        errdefer s.hctx.deinit();
        s.raw_logits = try device.buffer(@max(raw_bytes, 16), priv);
        errdefer s.raw_logits.deinit();
        s.seq = try device.buffer(@max(b_rows * 4, 16), sh);
        errdefer s.seq.deinit();
        s.pm = try device.buffer(@max(parts * 4, 16), priv);
        errdefer s.pm.deinit();
        s.pl = try device.buffer(@max(parts * 4, 16), priv);
        errdefer s.pl.deinit();
        s.po = try device.buffer(@max(parts * c.head_dim * 4, 16), priv);
        errdefer s.po.deinit();
        const half = c.head_dim / 2;
        s.inv = try device.buffer(@max(half * 4, 16), sh);
        errdefer s.inv.deinit();
        core.rope_freq.inverseFrequencies(c.theta, c.head_dim, s.inv.slice(f32, half));
        s.exl3_head = if (exl3_head_bytes > 0) try device.buffer(@max(exl3_head_bytes, 16), priv) else null;
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        if (s.exl3_head) |buf| buf.deinit();
        s.inv.deinit();
        s.po.deinit();
        s.pl.deinit();
        s.pm.deinit();
        s.seq.deinit();
        s.raw_logits.deinit();
        s.hctx.deinit();
        s.fcx.deinit();
        s.absorb_in.deinit();
        s.act.deinit();
        s.mu.deinit();
        s.mg.deinit();
        s.y_sk4.deinit();
        s.y.deinit();
        s.attn.deinit();
        s.qn.deinit();
        s.v.deinit();
        s.k.deinit();
        s.q.deinit();
        s.x.deinit();
        s.resid.deinit();
        s.ids.deinit();
    }

    pub fn setResident(s: *Scratch, f: mtl.ResidencySet.Follow, on: bool) void {
        inline for (.{ s.ids, s.resid, s.x, s.q, s.k, s.v, s.qn, s.attn, s.y, s.y_sk4, s.mg, s.mu, s.act, s.absorb_in, s.fcx, s.hctx, s.raw_logits, s.seq, s.pm, s.pl, s.po, s.inv }) |buf| {
            if (on) f.join(f.ctx, buf) else f.leave(f.ctx, buf);
        }
        if (s.exl3_head) |buf| {
            if (on) f.join(f.ctx, buf) else f.leave(f.ctx, buf);
        }
    }
};

pub const Snap = struct {
    buf: ?mtl.Buffer = null,
    from: u64 = 0,
    end: u64 = 0,
    bytes: u64 = 0,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn setResident(self: *Snap, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| if (self.buf) |bf| f.leave(f.ctx, bf);
        self.follow = hook;
        if (hook) |f| if (self.buf) |bf| f.join(f.ctx, bf);
    }

    pub fn deinit(self: *Snap) void {
        self.setResident(null);
        if (self.buf) |bf| bf.deinit();
        self.buf = null;
    }
};

pub const HoldBlock = struct {
    stream: ?*Stream = null,
    lane: *Lane,
    pending: u32,
    anchor: u64,
    depth: u32,
};

pub fn blockWidth(c: *const Config, blocks: []const HoldBlock) usize {
    var max_depth: usize = 1;
    for (blocks) |hb| {
        if (hb.depth > max_depth) max_depth = hb.depth;
    }
    return @min(@as(usize, c.block), max_depth + 1);
}

pub const AbsorbBatch = struct {
    tap_segs: [dc.max_streams]TapSegDesc,
    lanes: [dc.max_streams]*Lane,
    p0s: [dc.max_streams]u64,
    src_ids: [dc.max_streams]mtl.objc.Id,
    single_src: B,
    n_segs: usize,
    total_rows: usize,
    max_seg_rows: usize,
};
