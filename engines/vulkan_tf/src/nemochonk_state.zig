//! NemoChonk recurrent GDP/DSA state, prefix snapshots, and scratch buffers (MAX_CHUNK_ROWS=2048).
const std = @import("std");
const gpu = @import("gpu.zig");
const nc_cfg = @import("nemochonk_config.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");
const kgdp_qkv = @import("nemochonk_kernels_gdp_qkv.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");
pub const Pipelines = @import("nemochonk_pipes.zig").Pipelines;

const Buffer = gpu.Buffer;
const Config = nc_cfg.Config;

pub const MAX_CHUNK_ROWS: u32 = 2048;
pub const LOG_ROWS: u32 = 16;

pub const TREE_STACK_SLOTS: usize = 7;

pub const GdpWyOffs = struct {
    q: usize = 0,
    k: usize = 0,
    v: usize = 0,
    w: usize = 0,
    u: usize = 0,
    kdt: usize = 0,
    m: usize = 0,
    lg: usize = 0,
    bt: usize = 0,
    gend: usize = 0,
    total: usize = 0,

    pub fn compute(max_rows: u32) GdpWyOffs {
        const nc: usize = (max_rows + kgdp_qkv.C_TOK - 1) / kgdp_qkv.C_TOK;
        const H: usize = kgdp.H_NUM;
        var o = GdpWyOffs{};
        var cur: usize = 0;
        const align256 = struct {
            fn f(x: usize) usize {
                return (x + 255) & ~@as(usize, 255);
            }
        }.f;
        o.q = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_QT * kgdp.DK * 2);
        o.k = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * kgdp.DK * 2);
        o.v = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * kgdp.DV * 2);
        o.w = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * kgdp.DK * 2);
        o.u = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * kgdp.DV * 2);
        o.kdt = cur;
        cur = align256(cur + H * nc * kgdp.DK * kgdp_qkv.C_STEP * 2);
        o.m = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_QT * kgdp_qkv.C_STEP * 2);
        o.lg = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * 4);
        o.bt = cur;
        cur = align256(cur + H * nc * kgdp_qkv.C_STEP * 4);
        o.gend = cur;
        cur = align256(cur + H * nc * 4);
        o.total = cur;
        return o;
    }
};

pub const GdpState = struct {
    S: Buffer = .{}, // [24, 64, 128] f32 (768 KiB)
    conv: Buffer = .{}, // [24, 3, 704] bf16 (101 KiB)
    log_g: Buffer = .{}, // [LOG_ROWS, 24] f32
    log_k: Buffer = .{}, // [LOG_ROWS, 24, 3, 128] f32
    log_u: Buffer = .{}, // [LOG_ROWS, 24, 3, 64] f32
    log_x: Buffer = .{}, // [LOG_ROWS, 24, 704] bf16
};

pub const DsaState = struct {
    kv: Buffer = .{}, // [max_ctx, 1024B exact bf16]
    ix: Buffer = .{}, // [max_ctx, 256B exact bf16]
};

fn mulSz(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.ContextTooLarge;
}

fn addSz(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch return error.ContextTooLarge;
}

fn mulSz3(a: usize, b: usize, c: usize) !usize {
    return mulSz(try mulSz(a, b), c);
}

fn addU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch return error.ContextTooLarge;
}

pub const State = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    c: Config,
    max_ctx: u32,
    gdp: []GdpState,
    dsa: []DsaState,
    mtp_dsa: ?DsaState = null,
    pos: u32 = 0,
    kept: u32 = 0,
    kept_path: u64 = 0x76543210,
    mtp_pos: u32 = 0,
    total_bytes: u64 = 0,

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, c: Config, max_ctx: u32, has_mtp: bool) !State {
        if (max_ctx == 0 or max_ctx > c.max_pos) return error.ContextTooLarge;
        try c.validate();
        const gdp = try a.alloc(GdpState, c.num_gdp);
        var owned_gdp = false;
        errdefer if (!owned_gdp) a.free(gdp);
        @memset(gdp, .{});
        const dsa = try a.alloc(DsaState, c.num_dsa);
        @memset(dsa, .{});
        var st = State{
            .a = a,
            .ctx = ctx,
            .c = c,
            .max_ctx = max_ctx,
            .gdp = gdp,
            .dsa = dsa,
        };
        owned_gdp = true;
        errdefer st.deinit();

        if (st.gdp.len > 0) {
            const h_num: usize = c.gdp_heads;
            const s_bytes = try mulSz(h_num, kgdp.DV * kgdp.DK * 4);
            const conv_bytes = try mulSz(h_num, (kgdp.TAPS - 1) * kgdp.HEAD_CH * 2);
            const lg_bytes = try mulSz(h_num, LOG_ROWS * 4);
            const lk_bytes = try mulSz(h_num, LOG_ROWS * kgdp.NH * kgdp.DK * 4);
            const lu_bytes = try mulSz(h_num, LOG_ROWS * kgdp.NH * kgdp.DV * 4);
            const lx_bytes = try mulSz(h_num, LOG_ROWS * kgdp.HEAD_CH * 2);
            const per_gdp: u64 = try addU64(
                try addU64(s_bytes, conv_bytes),
                try addU64(try addU64(lg_bytes, lk_bytes), try addU64(lu_bytes, lx_bytes)),
            );
            for (st.gdp) |*g| {
                g.S = try ctx.allocDeviceBuffer(s_bytes);
                g.conv = try ctx.allocDeviceBuffer(conv_bytes);
                g.log_g = try ctx.allocDeviceBuffer(lg_bytes);
                g.log_k = try ctx.allocDeviceBuffer(lk_bytes);
                g.log_u = try ctx.allocDeviceBuffer(lu_bytes);
                g.log_x = try ctx.allocDeviceBuffer(lx_bytes);
                st.total_bytes = try addU64(st.total_bytes, per_gdp);
            }
        }

        if (st.dsa.len > 0 or has_mtp) {
            const kv_bytes = try mulSz(@as(usize, max_ctx), kdsa.BF16_KV_ROW);
            const ix_bytes = try mulSz(@as(usize, max_ctx), kdsa.BF16_IX_ROW);
            const per_dsa = try addU64(kv_bytes, ix_bytes);
            for (st.dsa) |*d| {
                d.kv = try ctx.allocDeviceBuffer(kv_bytes);
                d.ix = try ctx.allocDeviceBuffer(ix_bytes);
                st.total_bytes = try addU64(st.total_bytes, per_dsa);
            }
            if (has_mtp) {
                st.mtp_dsa = .{};
                st.mtp_dsa.?.kv = try ctx.allocDeviceBuffer(kv_bytes);
                st.mtp_dsa.?.ix = try ctx.allocDeviceBuffer(ix_bytes);
                st.total_bytes = try addU64(st.total_bytes, per_dsa);
            }
        }

        st.reset();
        return st;
    }

    pub fn reset(self: *State) void {
        self.pos = 0;
        self.kept = 0;
        self.kept_path = 0x76543210;
        self.mtp_pos = 0;
        for (self.gdp) |g| {
            if (g.S.ptr) |p| {
                @memset(p[0..g.S.len], 0);
                self.ctx.flushMapped(g.S, 0, g.S.len);
            }
            if (g.conv.ptr) |p| {
                @memset(p[0..g.conv.len], 0);
                self.ctx.flushMapped(g.conv, 0, g.conv.len);
            }
        }
    }

    pub fn deinit(self: *State) void {
        if (self.mtp_dsa) |m| {
            self.ctx.freeBuffer(m.kv);
            self.ctx.freeBuffer(m.ix);
        }
        for (self.dsa) |d| {
            self.ctx.freeBuffer(d.kv);
            self.ctx.freeBuffer(d.ix);
        }
        for (self.gdp) |g| {
            self.ctx.freeBuffer(g.S);
            self.ctx.freeBuffer(g.conv);
            self.ctx.freeBuffer(g.log_g);
            self.ctx.freeBuffer(g.log_k);
            self.ctx.freeBuffer(g.log_u);
            self.ctx.freeBuffer(g.log_x);
        }
        self.a.free(self.dsa);
        self.a.free(self.gdp);
    }
};

/// Exact DFlash2 KV-ring snapshot for lossless prompt-cache reuse across multi-turn requests.
pub const Df2RingSnap = struct {
    from: u32,
    end: u32,
    layers: u32,
    row_bytes: u32,
    counts: [8]u32,
    data: []u8,

    pub fn deinit(self: *Df2RingSnap, a: std.mem.Allocator) void {
        a.free(self.data);
    }
};

/// Exact full-state prompt prefix snapshot (saves GDP S+conv + DSA kv+ix + MTP kv+ix + optional DFlash2 rings + last h_final & argmax).
pub const PrefixSnapshot = struct {
    tokens: []u32 = &.{},
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    last_argmax: u32 = 0,
    h_last: []u8 = &.{}, // [H * 2] bf16
    gdp_s: [][]u8 = &.{},
    gdp_conv: [][]u8 = &.{},
    dsa_kv: [][]u8 = &.{},
    dsa_ix: [][]u8 = &.{},
    mtp_kv: ?[]u8 = null,
    mtp_ix: ?[]u8 = null,
    df2: ?Df2RingSnap = null,

    pub fn save(a: std.mem.Allocator, ctx: *gpu.Context, st: *const State, tokens: []const u32, h_last_buf: Buffer, h_last_off: usize, last_argmax: u32) !PrefixSnapshot {
        const H: usize = st.c.hidden;
        var snap = PrefixSnapshot{
            .pos = st.pos,
            .mtp_pos = st.mtp_pos,
            .last_argmax = last_argmax,
        };
        errdefer snap.deinit(a);

        snap.tokens = try a.dupe(u32, tokens);
        snap.h_last = try a.alloc(u8, H * 2);
        snap.gdp_s = try a.alloc([]u8, st.gdp.len);
        @memset(snap.gdp_s, &.{});
        snap.gdp_conv = try a.alloc([]u8, st.gdp.len);
        @memset(snap.gdp_conv, &.{});
        snap.dsa_kv = try a.alloc([]u8, st.dsa.len);
        @memset(snap.dsa_kv, &.{});
        snap.dsa_ix = try a.alloc([]u8, st.dsa.len);
        @memset(snap.dsa_ix, &.{});
        try ctx.download(h_last_buf, h_last_off, snap.h_last);

        for (st.gdp, 0..) |g, i| {
            snap.gdp_s[i] = try a.alloc(u8, g.S.len);
            snap.gdp_conv[i] = try a.alloc(u8, g.conv.len);
            try ctx.download(g.S, 0, snap.gdp_s[i]);
            try ctx.download(g.conv, 0, snap.gdp_conv[i]);
        }

        const kv_row: usize = kdsa.BF16_KV_ROW;
        const kv_used: usize = @as(usize, st.pos) * kv_row;
        const ix_used: usize = @as(usize, st.pos) * kdsa.BF16_IX_ROW;
        for (st.dsa, 0..) |d, i| {
            snap.dsa_kv[i] = try a.alloc(u8, kv_used);
            snap.dsa_ix[i] = try a.alloc(u8, ix_used);
            if (kv_used > 0) try ctx.download(d.kv, 0, snap.dsa_kv[i]);
            if (ix_used > 0) try ctx.download(d.ix, 0, snap.dsa_ix[i]);
        }

        if (st.mtp_dsa) |md| {
            const mkv_used: usize = @as(usize, st.mtp_pos) * kdsa.BF16_KV_ROW;
            const mix_used: usize = @as(usize, st.mtp_pos) * kdsa.BF16_IX_ROW;
            snap.mtp_kv = try a.alloc(u8, mkv_used);
            snap.mtp_ix = try a.alloc(u8, mix_used);
            if (mkv_used > 0) try ctx.download(md.kv, 0, snap.mtp_kv.?);
            if (mix_used > 0) try ctx.download(md.ix, 0, snap.mtp_ix.?);
        }
        return snap;
    }

    pub fn restore(self: *const PrefixSnapshot, ctx: *gpu.Context, st: *State, h_last_dst: Buffer) !void {
        for (st.gdp, 0..) |g, i| {
            try ctx.upload(g.S, 0, self.gdp_s[i]);
            try ctx.upload(g.conv, 0, self.gdp_conv[i]);
        }
        for (st.dsa, 0..) |d, i| {
            if (self.dsa_kv[i].len > 0) try ctx.upload(d.kv, 0, self.dsa_kv[i]);
            if (self.dsa_ix[i].len > 0) try ctx.upload(d.ix, 0, self.dsa_ix[i]);
        }
        if (st.mtp_dsa) |md| {
            if (self.mtp_kv) |mkv| if (mkv.len > 0) try ctx.upload(md.kv, 0, mkv);
            if (self.mtp_ix) |mix| if (mix.len > 0) try ctx.upload(md.ix, 0, mix);
        }
        try ctx.upload(h_last_dst, 0, self.h_last);
        st.pos = self.pos;
        st.kept = 0;
        st.kept_path = 0x76543210;
        st.mtp_pos = self.mtp_pos;
    }

    pub fn deinit(self: *PrefixSnapshot, a: std.mem.Allocator) void {
        if (self.tokens.len > 0) a.free(self.tokens);
        if (self.h_last.len > 0) a.free(self.h_last);
        for (self.gdp_s) |b| if (b.len > 0) a.free(b);
        for (self.gdp_conv) |b| if (b.len > 0) a.free(b);
        for (self.dsa_kv) |b| if (b.len > 0) a.free(b);
        for (self.dsa_ix) |b| if (b.len > 0) a.free(b);
        if (self.gdp_s.len > 0) a.free(self.gdp_s);
        if (self.gdp_conv.len > 0) a.free(self.gdp_conv);
        if (self.dsa_kv.len > 0) a.free(self.dsa_kv);
        if (self.dsa_ix.len > 0) a.free(self.dsa_ix);
        if (self.mtp_kv) |b| if (b.len > 0) a.free(b);
        if (self.mtp_ix) |b| if (b.len > 0) a.free(b);
        if (self.df2) |*d| d.deinit(a);
    }
};

pub const Scratch = struct {
    ctx: *gpu.Context,
    rows_max: u32,
    ix_rows_max: u32,
    logits_rows_max: u32,
    ids: Buffer = .{}, // [rows_max + 8] u32
    streams: Buffer = .{}, // [rows_max, 3, H] bf16
    x_mixer: Buffer = .{}, // [rows_max, H] bf16
    x_shortcut: Buffer = .{}, // [rows_max, H] bf16
    x_ffn: Buffer = .{}, // [rows_max, H] bf16
    m_out: Buffer = .{}, // [rows_max, H] bf16
    f_out: Buffer = .{}, // [rows_max, H] bf16
    s_out: Buffer = .{}, // [rows_max, H] bf16
    h_final: Buffer = .{}, // [rows_max, H] bf16
    qkvg: Buffer = .{}, // [rows_max, 18528] bf16
    gdp_y: Buffer = .{}, // [rows_max, 1536] bf16
    gdp_u: Buffer = .{},
    gdp_wy_offs: GdpWyOffs = .{},
    gdp_wy: Buffer = .{},
    dsa_qkv: Buffer = .{}, // [rows_max, 4736] bf16
    dsa_y: Buffer = .{}, // [rows_max, 4096] bf16
    ix_qn: Buffer = .{}, // [rows_max, H] bf16
    ix_q: Buffer = .{}, // [rows_max, 512] bf16
    ix_w: Buffer = .{}, // [rows_max, 4] bf16
    ix_scores: Buffer = .{}, // [ix_rows_max, max_ctx] f32
    topk_idx: Buffer = .{}, // [rows_max, 2048] u32
    dsa_partial: Buffer = .{}, // [16, 16, 16, 258] f32
    dense_act: Buffer = .{}, // [rows_max, 12288] bf16
    rlogits: Buffer = .{}, // [rows_max, 512] f32
    tids: Buffer = .{}, // [rows_max * 10] u32
    tw: Buffer = .{}, // [rows_max * 10] f32
    slots: Buffer = .{}, // [512 * 3] u32
    nslots: Buffer = .{}, // [4] u32
    pairs: Buffer = .{}, // [rows_max * 10] u32
    where: Buffer = .{}, // [rows_max * 10] u32
    xp_tiles: Buffer = .{}, // [tiles_max] v4u32
    xp_ind: Buffer = .{}, // [16] u32 (4 VkDispatchIndirectCommand)
    lat_in: Buffer = .{}, // [rows_max, 768] bf16
    xp_x_sorted: Buffer = .{},
    xp_act: Buffer = .{}, // [rows_max * 10, 4096] bf16
    xp_out: Buffer = .{}, // [rows_max * 10, 768] bf16
    lat_norm: Buffer = .{}, // [rows_max, 768] bf16
    sh_act: Buffer = .{}, // [rows_max, 4096] bf16
    // MTP scratch
    mtp_sync_ids: Buffer = .{}, // [rows_max + 8] u32
    mtp_cat: Buffer = .{}, // [rows_max, 2*H] bf16
    mtp_res: Buffer = .{}, // [rows_max, H] bf16
    mtp_h_out: Buffer = .{}, // [rows_max, H] bf16
    mtp_h_b: Buffer = .{}, // [H] bf16
    mtp_h_in: Buffer = .{}, // [16, H] bf16
    mtp_h_pool: Buffer = .{}, // [16, H] bf16
    // Tree MTP shared DFS stack + masks + top-3 readback
    gdp_tree_S: Buffer = .{}, // [3, 24, 64, 128] f32 (2.25 MiB)
    gdp_tree_conv: Buffer = .{}, // [3, 24, 3, 704] bf16 (303 KiB)
    tree_mask: Buffer = .{}, // [18] u32 (host)
    copy_idx: Buffer = .{}, // [16] u32 (host)
    tree_top3_part: Buffer = .{}, // [4, 128, 32B]
    tree_top3: Buffer = .{}, // [4, 32B] Top3Row (host)
    // Head + Argmax
    logits: Buffer = .{}, // [logits_rows_max, vocab] f32
    argmax_part: Buffer = .{}, // [logits_rows_max, 128] v2u32
    tokens: Buffer = .{}, // [rows_max + 8] u32 (host-cached for instant CPU readback!)
    total_bytes: u64 = 0,

    pub fn init(ctx: *gpu.Context, c: *const Config, rows_max: u32, max_ctx: u32) !Scratch {
        if (rows_max == 0 or max_ctx == 0 or max_ctx > c.max_pos) return error.ContextTooLarge;
        try c.validate();
        const R: usize = rows_max;
        const H: usize = c.hidden;
        const ix_rows: u32 = @min(rows_max, 32);
        const logits_rows: u32 = 16;
        const ids_b = try mulSz(try addSz(R, 8), 4);
        const rh_b = try mulSz3(R, H, 2);

        var sc = Scratch{
            .ctx = ctx,
            .rows_max = rows_max,
            .ix_rows_max = ix_rows,
            .logits_rows_max = logits_rows,
        };
        errdefer sc.deinit();

        sc.ids = try ctx.allocHostBuffer(ids_b);
        sc.streams = try ctx.allocDeviceBuffer(try mulSz(rh_b, 3));
        sc.x_mixer = try ctx.allocDeviceBuffer(rh_b);
        sc.x_shortcut = try ctx.allocDeviceBuffer(rh_b);
        sc.x_ffn = try ctx.allocDeviceBuffer(rh_b);
        sc.m_out = try ctx.allocDeviceBuffer(rh_b);
        sc.f_out = try ctx.allocDeviceBuffer(rh_b);
        sc.s_out = try ctx.allocDeviceBuffer(rh_b);
        sc.h_final = try ctx.allocDeviceBuffer(rh_b);
        if (c.num_gdp > 0) {
            const h_num: usize = c.gdp_heads;
            sc.qkvg = try ctx.allocDeviceBuffer(try mulSz3(R, c.gdpQkvgDbDim(), 2));
            sc.gdp_y = try ctx.allocDeviceBuffer(try mulSz3(R, c.gdpOutDim(), 2));
            sc.gdp_u = try ctx.allocDeviceBuffer(try mulSz3(R, c.gdpOutDim(), 4));
            if (c.gdp_heads == kgdp.H_NUM) {
                sc.gdp_wy_offs = GdpWyOffs.compute(rows_max);
                sc.gdp_wy = try ctx.allocDeviceBuffer(sc.gdp_wy_offs.total);
            }
            sc.gdp_tree_S = try ctx.allocDeviceBuffer(try mulSz(h_num, TREE_STACK_SLOTS * kgdp.DV * kgdp.DK * 4));
            sc.gdp_tree_conv = try ctx.allocDeviceBuffer(try mulSz(h_num, TREE_STACK_SLOTS * (kgdp.TAPS - 1) * kgdp.HEAD_CH * 2));
        }
        if (c.num_dsa > 0 or c.mtp != null) {
            const ix_q_dim = try mulSz(c.ix_heads, c.ix_dim);
            const head_p = try addSz(c.head_dim, 2);
            sc.dsa_qkv = try ctx.allocDeviceBuffer(try mulSz3(R, c.dsaQkvIxDim(), 2));
            sc.dsa_y = try ctx.allocDeviceBuffer(try mulSz3(R, c.dsaOutDim(), 2));
            sc.ix_qn = try ctx.allocDeviceBuffer(rh_b);
            sc.ix_q = try ctx.allocDeviceBuffer(try mulSz3(R, ix_q_dim, 2));
            sc.ix_w = try ctx.allocDeviceBuffer(try mulSz3(R, c.ix_heads, 2));
            sc.ix_scores = try ctx.allocDeviceBuffer(try mulSz3(ix_rows, max_ctx, 4));
            sc.topk_idx = try ctx.allocDeviceBuffer(try mulSz3(R, c.dsa_topk, 4));
            sc.dsa_partial = try ctx.allocDeviceBuffer(try mulSz3(16 * 16 * 4, c.attn_heads, head_p));
            sc.tree_mask = try ctx.allocHostBuffer(18 * 4);
        }
        if (c.num_dense_ffn > 0) {
            sc.dense_act = try ctx.allocDeviceBuffer(try mulSz3(R, c.dense_inter, 2));
        }
        if (c.num_moe > 0 or (c.mtp != null and c.mtp.?.is_moe)) {
            const experts: usize = c.experts;
            const latent: usize = c.latent;
            const moe_inter: usize = c.moe_inter;
            const P = try mulSz(R, c.topk);
            const p_u32 = try mulSz(P, 4);
            const r_lat = try mulSz3(R, latent, 2);
            const tiles_max = @max(try addSz(try addSz(P / kmxfp4.XP_TM, experts), 16), 3 * @as(usize, kmxfp4.XP_BUCKET_STRIDE));
            sc.rlogits = try ctx.allocDeviceBuffer(try mulSz3(R, experts, 4));
            sc.tids = try ctx.allocDeviceBuffer(p_u32);
            sc.tw = try ctx.allocDeviceBuffer(p_u32);
            sc.slots = try ctx.allocDeviceBuffer(try mulSz(@max(experts, kmxfp4.XP_BUCKET_STRIDE), 12));
            sc.nslots = try ctx.allocDeviceBuffer(16);
            sc.pairs = try ctx.allocDeviceBuffer(p_u32);
            sc.where = try ctx.allocDeviceBuffer(p_u32);
            sc.xp_tiles = try ctx.allocDeviceBuffer(try mulSz(tiles_max, 16));
            sc.xp_ind = try ctx.allocDeviceBuffer(128);
            sc.lat_in = try ctx.allocDeviceBuffer(r_lat);
            sc.xp_x_sorted = try ctx.allocDeviceBuffer(try mulSz3(P, latent, 2));
            sc.xp_act = try ctx.allocDeviceBuffer(try mulSz3(P, moe_inter, 2));
            sc.xp_out = try ctx.allocDeviceBuffer(try mulSz3(P, latent, 2));
            sc.lat_norm = try ctx.allocDeviceBuffer(r_lat);
            if (c.shared_experts > 0) sc.sh_act = try ctx.allocDeviceBuffer(try mulSz3(R, moe_inter, 2));
        }
        if (c.mtp != null) {
            const h16 = try mulSz3(16, H, 2);
            sc.mtp_sync_ids = try ctx.allocHostBuffer(ids_b);
            sc.mtp_cat = try ctx.allocDeviceBuffer(try mulSz(rh_b, 2));
            sc.mtp_res = try ctx.allocDeviceBuffer(rh_b);
            sc.mtp_h_out = try ctx.allocDeviceBuffer(rh_b);
            sc.mtp_h_b = try ctx.allocDeviceBuffer(try mulSz(H, 2));
            sc.mtp_h_in = try ctx.allocDeviceBuffer(h16);
            sc.mtp_h_pool = try ctx.allocDeviceBuffer(try mulSz(h16, 2));
            sc.copy_idx = try ctx.allocHostBuffer(16 * 4);
            sc.tree_top3_part = try ctx.allocDeviceBuffer(4 * 128 * 32);
            sc.tree_top3 = try ctx.allocHostBuffer(4 * 32);
        }
        sc.logits = try ctx.allocDeviceBuffer(try mulSz3(logits_rows, c.vocab, 4));
        sc.argmax_part = try ctx.allocDeviceBuffer(try mulSz3(logits_rows, 128, 8));
        sc.tokens = try ctx.allocHostBuffer(ids_b);

        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |fname, FT| {
            if (FT == Buffer) sc.total_bytes = try addU64(sc.total_bytes, @field(sc, fname).len);
        }
        return sc;
    }

    pub fn deinit(self: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |fname, FT| {
            if (FT == Buffer) self.ctx.freeBuffer(@field(self, fname));
        }
    }
};
