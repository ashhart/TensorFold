// Exact prefix-cache snapshots for NemoChonk CUDA (32 GDP states + 8 exact BF16 DSA KV/IX + MTP DSA + h_last).
const std = @import("std");
const config = @import("../config.zig");
const state_mod = @import("state.zig");
const df2_state = @import("dflash2_state.zig");

const Config = config.Config;
const A = std.mem.Allocator;

pub const Snap = struct {
    at: u32,
    has_mtp: bool,
    last_argmax: u32,
    gdp_s: []u8,
    gdp_conv: []u8,
    dsa_kv: []u8,
    dsa_ix: []u8,
    mtp_kv: []u8,
    mtp_ix: []u8,
    h_last: []u8,
    last_logits: []f32,
    df2: ?df2_state.Snap = null,

    pub fn charge(s: *const Snap) u64 {
        const d: u64 = if (s.df2) |*x| x.charge() else 0;
        return s.gdp_s.len + s.gdp_conv.len + s.dsa_kv.len + s.dsa_ix.len + s.mtp_kv.len + s.mtp_ix.len + s.h_last.len + s.last_logits.len * 4 + d;
    }

    pub fn deinit(s: *const Snap, a: A) void {
        if (s.df2) |*x| x.deinit(a);
        a.free(s.gdp_s);
        a.free(s.gdp_conv);
        a.free(s.dsa_kv);
        a.free(s.dsa_ix);
        a.free(s.mtp_kv);
        a.free(s.mtp_ix);
        a.free(s.h_last);
        a.free(s.last_logits);
        a.destroy(s);
    }
};

pub fn bound(c: *const Config, at: u32, has_mtp: bool) u64 {
    return boundLocal(c, c.gdp_heads, at, has_mtp);
}

pub fn boundLocal(c: *const Config, local_gdp_heads: u32, at: u32, has_mtp: bool) u64 {
    const H_num: u64 = local_gdp_heads;
    const dk: u64 = c.gdp_qk_dim;
    const dv: u64 = c.gdp_v_dim;
    const nh: u64 = c.gdp_householder;
    const head_ch: u64 = dk + nh * dk + nh * dv;
    const gdp_s = @as(u64, c.num_gdp) * H_num * dv * dk * 4;
    const gdp_conv = @as(u64, c.num_gdp) * H_num * (c.gdp_conv - 1) * head_ch * 2;
    const dsa = @as(u64, c.num_dsa) * at * (1024 + 132);
    const mtp: u64 = if (has_mtp) @as(u64, at) * (1024 + 132) else 0;
    return gdp_s + gdp_conv + dsa + mtp + @as(u64, c.hidden) * 2 + @as(u64, c.vocab) * 4;
}

pub fn contiguousRunLen(ptrs: []const u64, start: usize, stride_bytes: usize) usize {
    if (start >= ptrs.len or stride_bytes == 0) return 0;
    var run: usize = 1;
    const stride: u64 = @intCast(stride_bytes);
    while (start + run < ptrs.len) : (run += 1) {
        const want = std.math.add(u64, ptrs[start + run - 1], stride) catch break;
        if (ptrs[start + run] != want) break;
    }
    return run;
}

fn transferGdpField(st: *const state_mod.State, is_s: bool, slot: usize, one_bytes: usize, buf: []u8, to_host: bool) !void {
    if (one_bytes == 0 or st.gdp.len == 0) return;
    var i: usize = 0;
    while (i < st.gdp.len) {
        var ptrs: [64]u64 = undefined;
        const chunk = @min(st.gdp.len - i, ptrs.len);
        for (0..chunk) |k| {
            const b = if (is_s) st.gdp[i + k].S else st.gdp[i + k].conv;
            ptrs[k] = b.ptr + slot * one_bytes;
        }
        const run = contiguousRunLen(ptrs[0..chunk], 0, one_bytes);
        const bytes = run * one_bytes;
        const host_slice = buf[i * one_bytes ..][0..bytes];
        const base = ptrs[0];
        const in_slab = if (run > 1 and base >= st.slab.ptr) blk: {
            const off_u64 = base - st.slab.ptr;
            break :blk off_u64 <= st.slab.len and bytes <= st.slab.len - @as(usize, @intCast(off_u64));
        } else false;
        if (in_slab) {
            const off: usize = @intCast(base - st.slab.ptr);
            if (to_host) try st.slab.download(off, host_slice) else try st.slab.upload(off, host_slice);
        } else {
            for (0..run) |k| {
                const b = if (is_s) st.gdp[i + k].S else st.gdp[i + k].conv;
                const s = buf[(i + k) * one_bytes ..][0..one_bytes];
                if (to_host) try b.download(slot * one_bytes, s) else try b.upload(slot * one_bytes, s);
            }
        }
        i += run;
    }
}

pub fn save(a: A, st: *const state_mod.State, slot: u32, at: u32, h_last_slice: []const u8, logits_slice: []const f32, last_argmax: u32) !*Snap {
    const c = &st.c;
    const H_num: usize = st.local_gdp_heads;
    const dk: usize = c.gdp_qk_dim;
    const dv: usize = c.gdp_v_dim;
    const nh: usize = c.gdp_householder;
    const head_ch: usize = dk + nh * dk + nh * dv;
    const s_one = H_num * dv * dk * 4;
    const conv_one = H_num * (c.gdp_conv - 1) * head_ch * 2;
    const kv_row: usize = 1024;
    const ix_row: usize = 132;
    const max_ctx: usize = st.limits.max_ctx;
    const has_mtp = st.mtp_dsa != null;
    const mtp_rows: usize = if (has_mtp and at > 0) at - 1 else 0;

    const snap = try a.create(Snap);
    errdefer a.destroy(snap);
    const gdp_s = try a.alloc(u8, c.num_gdp * s_one);
    errdefer a.free(gdp_s);
    const gdp_conv = try a.alloc(u8, c.num_gdp * conv_one);
    errdefer a.free(gdp_conv);
    const dsa_kv = try a.alloc(u8, c.num_dsa * at * kv_row);
    errdefer a.free(dsa_kv);
    const dsa_ix = try a.alloc(u8, c.num_dsa * at * ix_row);
    errdefer a.free(dsa_ix);
    const mtp_kv = try a.alloc(u8, mtp_rows * kv_row);
    errdefer a.free(mtp_kv);
    const mtp_ix = try a.alloc(u8, mtp_rows * ix_row);
    errdefer a.free(mtp_ix);
    const h_last = try a.dupe(u8, h_last_slice);
    errdefer a.free(h_last);
    const last_logits = try a.dupe(f32, logits_slice);
    errdefer a.free(last_logits);

    const sl: usize = slot;
    try transferGdpField(st, true, sl, s_one, gdp_s, true);
    try transferGdpField(st, false, sl, conv_one, gdp_conv, true);
    for (st.dsa, 0..) |da, i| {
        if (at > 0) {
            try da.kv.download(sl * max_ctx * kv_row, dsa_kv[i * at * kv_row ..][0 .. at * kv_row]);
            try da.ix.download(sl * max_ctx * ix_row, dsa_ix[i * at * ix_row ..][0 .. at * ix_row]);
        }
    }
    if (st.mtp_dsa) |md| if (mtp_rows > 0) {
        try md.kv.download(sl * max_ctx * kv_row, mtp_kv);
        try md.ix.download(sl * max_ctx * ix_row, mtp_ix);
    };

    snap.* = .{
        .at = at,
        .has_mtp = has_mtp,
        .last_argmax = last_argmax,
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return snap;
}

pub fn restore(st: *state_mod.State, slot: u32, snap: *const Snap, h_last_dst: []u8, logits_dst: []f32) !void {
    if (snap.at > st.limits.max_ctx) return error.SnapshotIncompatible;
    const c = &st.c;
    const H_num: usize = st.local_gdp_heads;
    const dk: usize = c.gdp_qk_dim;
    const dv: usize = c.gdp_v_dim;
    const nh: usize = c.gdp_householder;
    const head_ch: usize = dk + nh * dk + nh * dv;
    const s_one = H_num * dv * dk * 4;
    const conv_one = H_num * (c.gdp_conv - 1) * head_ch * 2;
    const kv_row: usize = 1024;
    const ix_row: usize = 132;
    const max_ctx: usize = st.limits.max_ctx;
    const at: usize = snap.at;
    const sl: usize = slot;

    try transferGdpField(st, true, sl, s_one, snap.gdp_s, false);
    try transferGdpField(st, false, sl, conv_one, snap.gdp_conv, false);
    for (st.dsa, 0..) |da, i| {
        if (at > 0) {
            try da.kv.upload(sl * max_ctx * kv_row, snap.dsa_kv[i * at * kv_row ..][0 .. at * kv_row]);
            try da.ix.upload(sl * max_ctx * ix_row, snap.dsa_ix[i * at * ix_row ..][0 .. at * ix_row]);
        }
    }
    if (st.mtp_dsa) |md| if (snap.mtp_kv.len > 0) {
        const mtp_rows = snap.mtp_kv.len / kv_row;
        try md.kv.upload(sl * max_ctx * kv_row, snap.mtp_kv[0 .. mtp_rows * kv_row]);
        try md.ix.upload(sl * max_ctx * ix_row, snap.mtp_ix[0 .. mtp_rows * ix_row]);
    };
    @memcpy(h_last_dst, snap.h_last);
    @memcpy(logits_dst, snap.last_logits);
    st.streams[slot] = .{ .pos = snap.at, .kept = 0 };
}
