//! Per-stream GPU caches: 32 GDP states, 8 DSA exact BF16 KV/ix caches, tree snapshots, and 1 MTP DSA cache.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("kernels.zig");

pub const Limits = struct {
    slots: u32 = 1,
    log_rows: u32 = 8,
    max_ctx: u32 = 8192,
    ix_q8: bool = false,
};

pub const Stream = struct {
    pos: u32 = 0,
    kept: u32 = 0,
    mtp_pos: u32 = 0,
};

const GdpArena = struct {
    S: mtl.Buffer,
    conv: mtl.Buffer,
    log_g: mtl.Buffer,
    log_k: mtl.Buffer,
    log_u: mtl.Buffer,
    log_x: mtl.Buffer,
    S_tree: mtl.Buffer,
    conv_tree: mtl.Buffer,
};

pub const DsaArena = struct {
    kv: mtl.Buffer, // [slots, max_ctx, 1024B exact bf16]
    ix: mtl.Buffer, // [slots, max_ctx, 256B bf16 or 128B int8 when ix_q8]
    ix_scale: ?mtl.Buffer = null, // [slots, max_ctx, 4B f32] when ix_q8
    qkv_tree: mtl.Buffer, // [16, 4736] bf16 live tree QKV snapshot

    pub fn ixScaleRef(d: DsaArena) ?kernels.Ref {
        return if (d.ix_scale) |b| .{ .buf = b } else null;
    }
};

pub const State = struct {
    gpa: std.mem.Allocator,
    c: Config,
    limits: Limits,
    gdp: []GdpArena,
    dsa: []DsaArena,
    mtp_dsa: ?DsaArena = null,
    streams: []Stream,
    total_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, c: Config, limits: Limits, has_mtp: bool) !State {
        var s = State{
            .gpa = gpa,
            .c = c,
            .limits = limits,
            .gdp = try gpa.alloc(GdpArena, c.num_gdp),
            .dsa = try gpa.alloc(DsaArena, c.num_dsa),
            .streams = try gpa.alloc(Stream, limits.slots),
        };
        var gdp_ok: usize = 0;
        var dsa_ok: usize = 0;
        errdefer {
            if (s.mtp_dsa) |m| {
                m.kv.deinit();
                m.ix.deinit();
                if (m.ix_scale) |b| b.deinit();
                m.qkv_tree.deinit();
            }
            for (s.dsa[0..dsa_ok]) |d| {
                d.kv.deinit();
                d.ix.deinit();
                if (d.ix_scale) |b| b.deinit();
                d.qkv_tree.deinit();
            }
            for (s.gdp[0..gdp_ok]) |g| {
                g.S.deinit();
                g.conv.deinit();
                g.log_g.deinit();
                g.log_k.deinit();
                g.log_u.deinit();
                g.log_x.deinit();
                g.S_tree.deinit();
                g.conv_tree.deinit();
            }
            gpa.free(s.streams);
            gpa.free(s.dsa);
            gpa.free(s.gdp);
        }
        @memset(s.streams, .{});

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const priv_opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
        const n: usize = limits.slots;
        const lr: usize = limits.log_rows;
        const H_num: usize = c.gdp_heads; // 24
        const dk: usize = c.gdp_qk_dim; // 128
        const dv: usize = c.gdp_v_dim; // 64
        const nh: usize = c.gdp_householder; // 3
        const head_ch: usize = dk + nh * dk + nh * dv; // 704

        const s_bytes = n * H_num * dv * dk * 4;
        const conv_bytes = n * H_num * (c.gdp_conv - 1) * head_ch * 2;
        const lg_bytes = n * lr * H_num * 4;
        const lk_bytes = n * lr * H_num * nh * dk * 4;
        const lu_bytes = n * lr * H_num * nh * dv * 4;
        const lx_bytes = n * lr * H_num * head_ch * 2;
        const s_tree_bytes = 16 * H_num * dv * dk * 4;
        const conv_tree_bytes = 16 * H_num * (c.gdp_conv - 1) * head_ch * 2;

        for (s.gdp) |*g| {
            g.* = .{
                .S = try device.buffer(s_bytes, opts),
                .conv = try device.buffer(conv_bytes, opts),
                .log_g = try device.buffer(lg_bytes, opts),
                .log_k = try device.buffer(lk_bytes, opts),
                .log_u = try device.buffer(lu_bytes, opts),
                .log_x = try device.buffer(lx_bytes, opts),
                .S_tree = try device.buffer(s_tree_bytes, priv_opts),
                .conv_tree = try device.buffer(conv_tree_bytes, priv_opts),
            };
            gdp_ok += 1;
            s.total_bytes += s_bytes + conv_bytes + lg_bytes + lk_bytes + lu_bytes + lx_bytes + s_tree_bytes + conv_tree_bytes;
        }

        const kv_row_bytes: usize = 1024;
        const kv_bytes = n * limits.max_ctx * kv_row_bytes;
        const ix_row_bytes: usize = if (limits.ix_q8) 128 else 256;
        const ix_bytes = n * limits.max_ctx * ix_row_bytes;
        const ix_scale_bytes = n * limits.max_ctx * 4;
        const qkv_tree_bytes: usize = 16 * c.dsaQkvIxDim() * 2;
        for (s.dsa) |*d| {
            const kv_b = try device.buffer(kv_bytes, opts);
            errdefer kv_b.deinit();
            const ix_b = try device.buffer(ix_bytes, opts);
            errdefer ix_b.deinit();
            const ixs_b: ?mtl.Buffer = if (limits.ix_q8) try device.buffer(ix_scale_bytes, opts) else null;
            errdefer if (ixs_b) |b| b.deinit();
            const qt_b = try device.buffer(qkv_tree_bytes, priv_opts);
            d.* = .{ .kv = kv_b, .ix = ix_b, .ix_scale = ixs_b, .qkv_tree = qt_b };
            dsa_ok += 1;
            s.total_bytes += kv_bytes + ix_bytes + (if (limits.ix_q8) ix_scale_bytes else 0) + qkv_tree_bytes;
        }

        if (has_mtp) {
            const mkv_bytes = n * limits.max_ctx * 1024;
            const mkv_b = try device.buffer(mkv_bytes, opts);
            errdefer mkv_b.deinit();
            const mix_b = try device.buffer(ix_bytes, opts);
            errdefer mix_b.deinit();
            const mixs_b: ?mtl.Buffer = if (limits.ix_q8) try device.buffer(ix_scale_bytes, opts) else null;
            errdefer if (mixs_b) |b| b.deinit();
            const mqt_b = try device.buffer(qkv_tree_bytes, priv_opts);
            s.mtp_dsa = .{ .kv = mkv_b, .ix = mix_b, .ix_scale = mixs_b, .qkv_tree = mqt_b };
            s.total_bytes += mkv_bytes + ix_bytes + (if (limits.ix_q8) ix_scale_bytes else 0) + qkv_tree_bytes;
        }

        for (0..limits.slots) |slot| s.reset(@intCast(slot));
        return s;
    }

    pub fn reset(s: *State, slot: u32) void {
        s.streams[slot] = .{};
        const H_num: usize = s.c.gdp_heads;
        const dk: usize = s.c.gdp_qk_dim;
        const dv: usize = s.c.gdp_v_dim;
        const head_ch: usize = dk + s.c.gdp_householder * (dk + dv);
        const s_floats = H_num * dv * dk;
        const c_vals = H_num * (s.c.gdp_conv - 1) * head_ch;
        for (s.gdp) |g| {
            @memset(g.S.slice(f32, (slot + 1) * s_floats)[slot * s_floats ..], 0);
            @memset(g.conv.slice(u16, (slot + 1) * c_vals)[slot * c_vals ..], 0);
        }
    }

    pub fn gdpState(s: *const State, gdp_idx: u32) kernels.GdpState {
        const g = s.gdp[gdp_idx];
        return .{
            .S = g.S.gpuAddress(),
            .conv = g.conv.gpuAddress(),
            .log_g = g.log_g.gpuAddress(),
            .log_k = g.log_k.gpuAddress(),
            .log_u = g.log_u.gpuAddress(),
            .log_x = g.log_x.gpuAddress(),
        };
    }

    pub fn advance(s: *State, slot: u32, rows: u32, commit: bool, kept: u32) void {
        const st = &s.streams[slot];
        if (commit) {
            st.pos += rows;
            st.kept = 0;
        } else {
            std.debug.assert(kept <= rows);
            st.pos += kept;
            st.kept = kept;
        }
    }

    pub fn buffers(s: *const State, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (s.gdp) |g| {
            try out.appendSlice(a, &.{ g.S, g.conv, g.log_g, g.log_k, g.log_u, g.log_x, g.S_tree, g.conv_tree });
        }
        for (s.dsa) |d| {
            try out.appendSlice(a, &.{ d.kv, d.ix, d.qkv_tree });
            if (d.ix_scale) |b| try out.append(a, b);
        }
        if (s.mtp_dsa) |m| {
            try out.appendSlice(a, &.{ m.kv, m.ix, m.qkv_tree });
            if (m.ix_scale) |b| try out.append(a, b);
        }
    }

    pub fn deinit(s: *State) void {
        if (s.mtp_dsa) |m| {
            m.kv.deinit();
            m.ix.deinit();
            if (m.ix_scale) |b| b.deinit();
            m.qkv_tree.deinit();
        }
        for (s.dsa) |d| {
            d.kv.deinit();
            d.ix.deinit();
            if (d.ix_scale) |b| b.deinit();
            d.qkv_tree.deinit();
        }
        for (s.gdp) |g| {
            g.S.deinit();
            g.conv.deinit();
            g.log_g.deinit();
            g.log_k.deinit();
            g.log_u.deinit();
            g.log_x.deinit();
            g.S_tree.deinit();
            g.conv_tree.deinit();
        }
        s.gpa.free(s.streams);
        s.gpa.free(s.dsa);
        s.gpa.free(s.gdp);
    }
};
