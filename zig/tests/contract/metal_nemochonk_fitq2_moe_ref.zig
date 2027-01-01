//! Routed NemoChonk FITQ 2.0 MoE fixtures and canonical FP64 reference.
const std = @import("std");
const ref = @import("metal_nemochonk_fitq2_ref.zig");

pub const MoeFixture = struct {
    a: std.mem.Allocator,
    gu: []ref.PackedDense,
    dn: []ref.PackedDense,
    shared_sign: []u8,
    w_slab: []u8,
    s_slab: []u8,
    gu_w_off: []usize,
    dn_w_off: []usize,
    gu_s_off: []usize,
    gu_sout_off: []usize,
    dn_s_off: []usize,
    dn_sout_off: []usize,
    dn_sin_off: []usize,
    experts: u32,
    latent: u32,
    inter: u32,

    pub fn deinit(m: *MoeFixture) void {
        for (m.gu) |*g| g.deinit(m.a);
        for (m.dn) |*d| d.deinit(m.a);
        m.a.free(m.gu);
        m.a.free(m.dn);
        m.a.free(m.shared_sign);
        m.a.free(m.w_slab);
        m.a.free(m.s_slab);
        m.a.free(m.gu_w_off);
        m.a.free(m.dn_w_off);
        m.a.free(m.gu_s_off);
        m.a.free(m.gu_sout_off);
        m.a.free(m.dn_s_off);
        m.a.free(m.dn_sout_off);
        m.a.free(m.dn_sin_off);
    }
};

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

pub fn makeMoe(a: std.mem.Allocator, experts: u32, latent: u32, inter: u32, code: u32, seed: u32) !MoeFixture {
    const E: usize = experts;
    const gu = try a.alloc(ref.PackedDense, E);
    errdefer a.free(gu);
    const dn = try a.alloc(ref.PackedDense, E);
    errdefer a.free(dn);
    var made: usize = 0;
    errdefer for (0..made) |i| {
        gu[i].deinit(a);
        dn[i].deinit(a);
    };
    var s = seed;
    for (0..E) |i| {
        s +%= 0x9E3779B9;
        gu[i] = try ref.makePackedDense(a, inter, latent, code, 128, 128, s, false);
        dn[i] = try ref.makePackedDense(a, latent, inter, code, 128, 128, s ^ 0x5A17, true);
        made += 1;
    }
    const sign_len = (latent + 31) / 32 * 4;
    const shared_sign = try a.alloc(u8, sign_len);
    var ss = s ^ 0x0DDBA11;
    for (shared_sign) |*b| b.* = @truncate(ref.randNext(&ss));
    var w_total: usize = 0;
    for (0..E) |i| {
        w_total = align16(w_total) + gu[i].streams.len;
        w_total = align16(w_total) + dn[i].streams.len;
    }
    var s_total: usize = 0;
    for (0..E) |i| {
        s_total = align16(s_total) + gu[i].s_row.len;
        s_total = align16(s_total) + gu[i].out_signs.len;
        s_total = align16(s_total) + dn[i].s_row.len;
        s_total = align16(s_total) + dn[i].out_signs.len;
        s_total = align16(s_total) + dn[i].sign_in.?.len;
    }
    const w_slab = try a.alloc(u8, @max(w_total, 1));
    errdefer a.free(w_slab);
    const s_slab = try a.alloc(u8, @max(s_total, 1));
    errdefer a.free(s_slab);
    const gu_w_off = try a.alloc(usize, E);
    errdefer a.free(gu_w_off);
    const dn_w_off = try a.alloc(usize, E);
    errdefer a.free(dn_w_off);
    const gu_s_off = try a.alloc(usize, E);
    errdefer a.free(gu_s_off);
    const gu_sout_off = try a.alloc(usize, E);
    errdefer a.free(gu_sout_off);
    const dn_s_off = try a.alloc(usize, E);
    errdefer a.free(dn_s_off);
    const dn_sout_off = try a.alloc(usize, E);
    errdefer a.free(dn_sout_off);
    const dn_sin_off = try a.alloc(usize, E);
    errdefer a.free(dn_sin_off);
    var wc: usize = 0;
    var sc: usize = 0;
    for (0..E) |i| {
        wc = align16(wc);
        gu_w_off[i] = wc;
        @memcpy(w_slab[wc..][0..gu[i].streams.len], gu[i].streams);
        wc += gu[i].streams.len;
        wc = align16(wc);
        dn_w_off[i] = wc;
        @memcpy(w_slab[wc..][0..dn[i].streams.len], dn[i].streams);
        wc += dn[i].streams.len;
        sc = align16(sc);
        gu_s_off[i] = sc;
        @memcpy(s_slab[sc..][0..gu[i].s_row.len], gu[i].s_row);
        sc += gu[i].s_row.len;
        sc = align16(sc);
        gu_sout_off[i] = sc;
        @memcpy(s_slab[sc..][0..gu[i].out_signs.len], gu[i].out_signs);
        sc += gu[i].out_signs.len;
        sc = align16(sc);
        dn_s_off[i] = sc;
        @memcpy(s_slab[sc..][0..dn[i].s_row.len], dn[i].s_row);
        sc += dn[i].s_row.len;
        sc = align16(sc);
        dn_sout_off[i] = sc;
        @memcpy(s_slab[sc..][0..dn[i].out_signs.len], dn[i].out_signs);
        sc += dn[i].out_signs.len;
        sc = align16(sc);
        dn_sin_off[i] = sc;
        @memcpy(s_slab[sc..][0..dn[i].sign_in.?.len], dn[i].sign_in.?);
        sc += dn[i].sign_in.?.len;
    }
    return .{
        .a = a,
        .gu = gu,
        .dn = dn,
        .shared_sign = shared_sign,
        .w_slab = w_slab,
        .s_slab = s_slab,
        .gu_w_off = gu_w_off,
        .dn_w_off = dn_w_off,
        .gu_s_off = gu_s_off,
        .gu_sout_off = gu_sout_off,
        .dn_s_off = dn_s_off,
        .dn_sout_off = dn_sout_off,
        .dn_sin_off = dn_sin_off,
        .experts = experts,
        .latent = latent,
        .inter = inter,
    };
}

pub const DecodedMoe = struct {
    a: std.mem.Allocator,
    gu: []?[]f32,
    dn: []?[]f32,

    pub fn deinit(m: *DecodedMoe) void {
        for (m.gu) |opt| if (opt) |w| m.a.free(w);
        for (m.dn) |opt| if (opt) |w| m.a.free(w);
        m.a.free(m.gu);
        m.a.free(m.dn);
    }
};

pub fn decodeWeights(a: std.mem.Allocator, mf: *const MoeFixture) !DecodedMoe {
    const E: usize = mf.experts;
    const gu = try a.alloc(?[]f32, E);
    errdefer a.free(gu);
    @memset(gu, null);
    const dn = try a.alloc(?[]f32, E);
    errdefer a.free(dn);
    @memset(dn, null);
    var made: usize = 0;
    errdefer for (0..made) |i| {
        if (gu[i]) |w| a.free(w);
        if (dn[i]) |w| a.free(w);
    };
    for (0..E) |i| {
        var g = mf.gu[i];
        g.sign_in = mf.shared_sign;
        gu[i] = try ref.decodeOriginalWeights(a, &g);
        dn[i] = try ref.decodeOriginalWeights(a, &mf.dn[i]);
        made += 1;
    }
    return .{ .a = a, .gu = gu, .dn = dn };
}

/// Canonical routed-MoE result: GU -> BF16 -> clamped ReLU2 -> BF16 -> DN, all in FP64.
pub fn canonicalMoe(
    a: std.mem.Allocator,
    mf: *const MoeFixture,
    decoded: *const DecodedMoe,
    x_bf16: []const u16,
    rows: usize,
    topk: usize,
    tids: []const u32,
    clamp_scale: f32,
    want: []f64,
    mag: ?[]f64,
) !void {
    const inter: usize = mf.inter;
    const latent: usize = mf.latent;
    const pairs = rows * topk;
    const yg = try a.alloc(f64, inter);
    defer a.free(yg);
    const act = try a.alloc(f64, inter);
    defer a.free(act);
    for (0..pairs) |pair| {
        const row = pair / topk;
        const e: usize = @intCast(tids[pair]);
        ref.dotDenseF64(x_bf16[row * latent ..][0..latent], decoded.gu[e].?, 1, inter, latent, yg, null);
        for (0..inter) |c| {
            const g = ref.bf16RoundF64(yg[c]);
            act[c] = ref.bf16RoundF64(ref.clampedRelu2F64(g, @floatCast(clamp_scale)));
        }
        ref.dotF64F32(act, decoded.dn[e].?, 1, latent, inter, want[pair * latent ..][0..latent], if (mag) |m| m[pair * latent ..][0..latent] else null);
    }
}
