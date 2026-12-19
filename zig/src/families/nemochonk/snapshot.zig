//! Exact prefix-cache snapshots for NemoChonk (32 GDP recurrent states + 8 DSA KV/IX caches + MTP DSA cache +.
const std = @import("std");
const config = @import("config.zig");
const state_mod = @import("state.zig");
const df2_state = @import("dflash2_state.zig");

const Config = config.Config;
const A = std.mem.Allocator;

pub const Snap = struct {
    at: u32,
    has_mtp: bool,
    ix_q8: bool = false,
    last_argmax: u32,
    gdp_s: []u8,
    gdp_conv: []u8,
    dsa_kv: []u8,
    dsa_ix: []u8,
    dsa_ix_scale: []u8 = &.{},
    mtp_kv: []u8,
    mtp_ix: []u8,
    mtp_ix_scale: []u8 = &.{},
    h_last: []u8,
    last_logits: []f32,
    df2: ?df2_state.Snap = null,

    pub fn charge(s: *const Snap) u64 {
        const d: u64 = if (s.df2) |*x| x.charge() else 0;
        return s.gdp_s.len + s.gdp_conv.len + s.dsa_kv.len + s.dsa_ix.len + s.dsa_ix_scale.len + s.mtp_kv.len + s.mtp_ix.len + s.mtp_ix_scale.len + s.h_last.len + s.last_logits.len * 4 + d;
    }

    pub fn deinit(s: *const Snap, a: A) void {
        if (s.df2) |*x| x.deinit(a);
        a.free(s.gdp_s);
        a.free(s.gdp_conv);
        a.free(s.dsa_kv);
        a.free(s.dsa_ix);
        a.free(s.dsa_ix_scale);
        a.free(s.mtp_kv);
        a.free(s.mtp_ix);
        a.free(s.mtp_ix_scale);
        a.free(s.h_last);
        a.free(s.last_logits);
        a.destroy(s);
    }
};

pub fn bound(c: *const Config, at: u32, has_mtp: bool, ix_q8: bool) u64 {
    const H_num: u64 = c.gdp_heads;
    const dk: u64 = c.gdp_qk_dim;
    const dv: u64 = c.gdp_v_dim;
    const nh: u64 = c.gdp_householder;
    const head_ch: u64 = dk + nh * dk + nh * dv;
    const gdp_s = @as(u64, c.num_gdp) * H_num * dv * dk * 4;
    const gdp_conv = @as(u64, c.num_gdp) * H_num * (c.gdp_conv - 1) * head_ch * 2;
    const kv_row: u64 = 1024;
    const ix_row: u64 = if (ix_q8) 128 + 4 else 256;
    const dsa = @as(u64, c.num_dsa) * at * (kv_row + ix_row);
    const mtp: u64 = if (has_mtp) @as(u64, at) * (1024 + ix_row) else 0;
    return gdp_s + gdp_conv + dsa + mtp + @as(u64, c.hidden) * 2 + @as(u64, c.vocab) * 4;
}

pub fn save(a: A, st: *const state_mod.State, slot: u32, at: u32, h_last_slice: []const u8, logits_slice: []const f32, last_argmax: u32) !*Snap {
    const c = &st.c;
    const H_num: usize = c.gdp_heads;
    const dk: usize = c.gdp_qk_dim;
    const dv: usize = c.gdp_v_dim;
    const nh: usize = c.gdp_householder;
    const head_ch: usize = dk + nh * dk + nh * dv;
    const s_one = H_num * dv * dk * 4;
    const conv_one = H_num * (c.gdp_conv - 1) * head_ch * 2;
    const kv_row: usize = 1024;
    const ix_q8 = st.limits.ix_q8;
    const ix_row: usize = if (ix_q8) 128 else 256;
    const ixs_row: usize = if (ix_q8) 4 else 0;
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
    const dsa_ix_scale = try a.alloc(u8, c.num_dsa * at * ixs_row);
    errdefer a.free(dsa_ix_scale);
    const mtp_kv = try a.alloc(u8, mtp_rows * 1024);
    errdefer a.free(mtp_kv);
    const mtp_ix = try a.alloc(u8, mtp_rows * ix_row);
    errdefer a.free(mtp_ix);
    const mtp_ix_scale = try a.alloc(u8, mtp_rows * ixs_row);
    errdefer a.free(mtp_ix_scale);
    const h_last = try a.dupe(u8, h_last_slice);
    errdefer a.free(h_last);
    const last_logits = try a.dupe(f32, logits_slice);
    errdefer a.free(last_logits);

    const sl: usize = slot;
    for (st.gdp, 0..) |g, i| {
        const s_all = g.S.slice(u8, st.limits.slots * s_one);
        @memcpy(gdp_s[i * s_one ..][0..s_one], s_all[sl * s_one ..][0..s_one]);
        const c_all = g.conv.slice(u8, st.limits.slots * conv_one);
        @memcpy(gdp_conv[i * conv_one ..][0..conv_one], c_all[sl * conv_one ..][0..conv_one]);
    }
    for (st.dsa, 0..) |d, i| {
        if (at > 0) {
            const k_all = d.kv.slice(u8, st.limits.slots * max_ctx * kv_row);
            @memcpy(dsa_kv[i * at * kv_row ..][0 .. at * kv_row], k_all[sl * max_ctx * kv_row ..][0 .. at * kv_row]);
            const x_all = d.ix.slice(u8, st.limits.slots * max_ctx * ix_row);
            @memcpy(dsa_ix[i * at * ix_row ..][0 .. at * ix_row], x_all[sl * max_ctx * ix_row ..][0 .. at * ix_row]);
            if (d.ix_scale) |sc| {
                const sc_all = sc.slice(u8, st.limits.slots * max_ctx * 4);
                @memcpy(dsa_ix_scale[i * at * 4 ..][0 .. at * 4], sc_all[sl * max_ctx * 4 ..][0 .. at * 4]);
            }
        }
    }
    if (st.mtp_dsa) |md| if (mtp_rows > 0) {
        const mk_all = md.kv.slice(u8, st.limits.slots * max_ctx * 1024);
        @memcpy(mtp_kv, mk_all[sl * max_ctx * 1024 ..][0 .. mtp_rows * 1024]);
        const mx_all = md.ix.slice(u8, st.limits.slots * max_ctx * ix_row);
        @memcpy(mtp_ix, mx_all[sl * max_ctx * ix_row ..][0 .. mtp_rows * ix_row]);
        if (md.ix_scale) |msc| {
            const msc_all = msc.slice(u8, st.limits.slots * max_ctx * 4);
            @memcpy(mtp_ix_scale, msc_all[sl * max_ctx * 4 ..][0 .. mtp_rows * 4]);
        }
    };

    snap.* = .{
        .at = at,
        .has_mtp = has_mtp,
        .ix_q8 = ix_q8,
        .last_argmax = last_argmax,
        .gdp_s = gdp_s,
        .gdp_conv = gdp_conv,
        .dsa_kv = dsa_kv,
        .dsa_ix = dsa_ix,
        .dsa_ix_scale = dsa_ix_scale,
        .mtp_kv = mtp_kv,
        .mtp_ix = mtp_ix,
        .mtp_ix_scale = mtp_ix_scale,
        .h_last = h_last,
        .last_logits = last_logits,
    };
    return snap;
}

pub fn restore(st: *state_mod.State, slot: u32, snap: *const Snap, h_last_dst: []u8, logits_dst: []f32) !void {
    if (snap.at > st.limits.max_ctx or snap.ix_q8 != st.limits.ix_q8) return error.SnapshotIncompatible;
    const c = &st.c;
    const H_num: usize = c.gdp_heads;
    const dk: usize = c.gdp_qk_dim;
    const dv: usize = c.gdp_v_dim;
    const nh: usize = c.gdp_householder;
    const head_ch: usize = dk + nh * dk + nh * dv;
    const s_one = H_num * dv * dk * 4;
    const conv_one = H_num * (c.gdp_conv - 1) * head_ch * 2;
    const kv_row: usize = 1024;
    const ix_row: usize = if (st.limits.ix_q8) 128 else 256;
    const max_ctx: usize = st.limits.max_ctx;
    const at: usize = snap.at;
    const sl: usize = slot;

    for (st.gdp, 0..) |g, i| {
        const s_all = g.S.slice(u8, st.limits.slots * s_one);
        @memcpy(s_all[sl * s_one ..][0..s_one], snap.gdp_s[i * s_one ..][0..s_one]);
        const c_all = g.conv.slice(u8, st.limits.slots * conv_one);
        @memcpy(c_all[sl * conv_one ..][0..conv_one], snap.gdp_conv[i * conv_one ..][0..conv_one]);
    }
    for (st.dsa, 0..) |d, i| {
        if (at > 0) {
            const k_all = d.kv.slice(u8, st.limits.slots * max_ctx * kv_row);
            @memcpy(k_all[sl * max_ctx * kv_row ..][0 .. at * kv_row], snap.dsa_kv[i * at * kv_row ..][0 .. at * kv_row]);
            const x_all = d.ix.slice(u8, st.limits.slots * max_ctx * ix_row);
            @memcpy(x_all[sl * max_ctx * ix_row ..][0 .. at * ix_row], snap.dsa_ix[i * at * ix_row ..][0 .. at * ix_row]);
            if (d.ix_scale) |sc| {
                const sc_all = sc.slice(u8, st.limits.slots * max_ctx * 4);
                @memcpy(sc_all[sl * max_ctx * 4 ..][0 .. at * 4], snap.dsa_ix_scale[i * at * 4 ..][0 .. at * 4]);
            }
        }
    }
    if (st.mtp_dsa) |md| if (snap.mtp_kv.len > 0) {
        const mtp_rows = snap.mtp_kv.len / 1024;
        const mk_all = md.kv.slice(u8, st.limits.slots * max_ctx * 1024);
        @memcpy(mk_all[sl * max_ctx * 1024 ..][0 .. mtp_rows * 1024], snap.mtp_kv);
        const mx_all = md.ix.slice(u8, st.limits.slots * max_ctx * ix_row);
        @memcpy(mx_all[sl * max_ctx * ix_row ..][0 .. mtp_rows * ix_row], snap.mtp_ix);
        if (md.ix_scale) |msc| {
            const msc_all = msc.slice(u8, st.limits.slots * max_ctx * 4);
            @memcpy(msc_all[sl * max_ctx * 4 ..][0 .. mtp_rows * 4], snap.mtp_ix_scale);
        }
    };
    @memcpy(h_last_dst, snap.h_last);
    @memcpy(logits_dst, snap.last_logits);
    st.streams[slot] = .{ .pos = snap.at, .kept = 0 };
}

test "nemochonk snapshot bound accounts for INT8 ix_cache savings" {
    const c = Config{};
    const b_bf16 = bound(&c, 1048576, true, false);
    const b_q8 = bound(&c, 1048576, true, true);
    try std.testing.expectEqual(@as(u64, 9) * 1048576 * 124, b_bf16 - b_q8);
}
