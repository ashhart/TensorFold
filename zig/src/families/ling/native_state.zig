//! Multi-stream KDA recurrent state and MLA latent cache for Ling-3.1/3.2, plus exact prompt snapshots.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("native_kernels.zig");

pub const Limits = struct {
    slots: u32,
    log_rows: u32 = 16,
    max_ctx: u32 = 4096,
    has_mtp: bool = false,

    /// Keys of an MLA cache: slots `max_ctx` apart, and room to read the last one's trailing block of four whole.
    pub fn mlaKeys(l: Limits) usize {
        return @as(usize, l.slots) * l.max_ctx + (0 -% l.max_ctx) % 4;
    }
};
pub const Stream = struct { pos: u32 = 0, kept: u32 = 0, mtp_pos: u32 = 0, mrope_delta: i32 = 0 };

const KdaArena = struct {
    S: mtl.Buffer,
    conv: mtl.Buffer,
    log_a: mtl.Buffer,
    log_k: mtl.Buffer,
    log_u: mtl.Buffer,
    log_x: mtl.Buffer,
};

pub const CsaArena = struct {
    idx_k_cache: mtl.Buffer,
    idx_raw_k: mtl.Buffer,
    idx_raw_g: mtl.Buffer,
    idx_raw_cs: mtl.Buffer,
};

pub const csa_ring_blocks: usize = 8;

pub const State = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    limits: Limits,
    max_blocks: u32 = 0,
    kda: []?KdaArena,
    mla: []?mtl.Buffer,
    csa: []?CsaArena,
    mtp_mla: ?mtl.Buffer = null,
    streams: []Stream,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, cfg: Config, limits: Limits) !State {
        const max_blocks: u32 = if (cfg.hasCsaIndexer())
            @max(@as(u32, 1), (limits.max_ctx + cfg.index_compress_ratio - 1) / cfg.index_compress_ratio)
        else
            0;
        var s = State{
            .gpa = gpa,
            .cfg = cfg,
            .limits = limits,
            .max_blocks = max_blocks,
            .kda = try gpa.alloc(?KdaArena, cfg.layers),
            .mla = try gpa.alloc(?mtl.Buffer, cfg.layers),
            .csa = try gpa.alloc(?CsaArena, cfg.layers),
            .streams = try gpa.alloc(Stream, limits.slots),
        };
        @memset(s.kda, null);
        @memset(s.mla, null);
        @memset(s.csa, null);
        @memset(s.streams, .{});
        errdefer s.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const n: usize = limits.slots;
        const sz: usize = @as(usize, cfg.kda_heads) * cfg.kda_dim;
        const W3: usize = 3 * sz;
        for (0..cfg.layers) |i| switch (cfg.kind(@intCast(i))) {
            .kda => s.kda[i] = .{
                .S = try device.buffer(n * sz * cfg.kda_dim * 4, opts),
                .conv = try device.buffer(n * (cfg.conv - 1) * W3 * 2, opts),
                .log_a = try device.buffer(n * limits.log_rows * sz * 4, opts),
                .log_k = try device.buffer(n * limits.log_rows * sz * 4, opts),
                .log_u = try device.buffer(n * limits.log_rows * sz * 4, opts),
                .log_x = try device.buffer(n * limits.log_rows * W3 * 2, opts),
            },
            .mla => {
                s.mla[i] = try device.buffer(limits.mlaKeys() * (cfg.kv_lora + cfg.rope_dim) * 2, opts);
                if (cfg.hasCsaIndexer()) {
                    const ring_rows: usize = csa_ring_blocks * cfg.index_compress_ratio;
                    const idx_d: usize = cfg.index_head_dim;
                    s.csa[i] = .{
                        .idx_k_cache = try device.buffer(n * max_blocks * idx_d * 2, opts),
                        .idx_raw_k = try device.buffer(n * ring_rows * idx_d * 2, opts),
                        .idx_raw_g = try device.buffer(n * ring_rows * idx_d * 2, opts),
                        .idx_raw_cs = try device.buffer(n * csa_ring_blocks * cfg.rope_dim * 4, opts),
                    };
                }
            },
        };
        if (limits.has_mtp) {
            s.mtp_mla = try device.buffer(limits.mlaKeys() * (cfg.kv_lora + cfg.rope_dim) * 2, opts);
        }
        for (0..limits.slots) |slot| s.reset(@intCast(slot));
        return s;
    }

    pub fn reset(s: *State, slot: u32) void {
        s.streams[slot] = .{};
        const sz: usize = @as(usize, s.cfg.kda_heads) * s.cfg.kda_dim;
        for (s.kda) |maybe| if (maybe) |k| {
            const one_s = sz * s.cfg.kda_dim;
            @memset(k.S.slice(f32, (slot + 1) * one_s)[slot * one_s ..], 0);
            const one_c = (s.cfg.conv - 1) * 3 * sz;
            @memset(k.conv.slice(u16, (slot + 1) * one_c)[slot * one_c ..], 0);
        };
        if (s.cfg.hasCsaIndexer()) {
            const ring_rows: usize = csa_ring_blocks * s.cfg.index_compress_ratio;
            const one_r = ring_rows * s.cfg.index_head_dim;
            const one_cs = csa_ring_blocks * s.cfg.rope_dim;
            for (s.csa) |maybe| if (maybe) |ca| {
                @memset(ca.idx_raw_k.slice(u16, (slot + 1) * one_r)[slot * one_r ..], 0);
                @memset(ca.idx_raw_g.slice(u16, (slot + 1) * one_r)[slot * one_r ..], 0);
                @memset(ca.idx_raw_cs.slice(f32, (slot + 1) * one_cs)[slot * one_cs ..], 0);
            };
        }
    }

    pub fn kdaState(s: *const State, layer: u32) kernels.KdaState {
        const k = s.kda[layer].?;
        return .{
            .S = k.S.gpuAddress(),
            .conv = k.conv.gpuAddress(),
            .log_a = k.log_a.gpuAddress(),
            .log_k = k.log_k.gpuAddress(),
            .log_u = k.log_u.gpuAddress(),
            .log_x = k.log_x.gpuAddress(),
        };
    }

    pub fn mlaCache(s: *const State, layer: u32) u64 {
        return s.mla[layer].?.gpuAddress();
    }

    pub fn csaArena(s: *const State, layer: u32) ?CsaArena {
        if (layer >= s.csa.len) return null;
        return s.csa[layer];
    }

    pub fn mtpMlaCache(s: *const State) u64 {
        return s.mtp_mla.?.gpuAddress();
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

    pub fn buffers(s: *const State, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        for (s.kda) |maybe| if (maybe) |k| inline for (@typeInfo(KdaArena).@"struct".field_names) |f| try out.append(gpa, @field(k, f));
        for (s.mla) |maybe| if (maybe) |b| try out.append(gpa, b);
        for (s.csa) |maybe| if (maybe) |ca| inline for (@typeInfo(CsaArena).@"struct".field_names) |f| try out.append(gpa, @field(ca, f));
        if (s.mtp_mla) |b| try out.append(gpa, b);
    }

    pub fn bytesPerStream(c: *const Config, max_ctx: u32, log_rows: u32) u64 {
        const sz: u64 = @as(u64, c.kda_heads) * c.kda_dim;
        const kda_one: u64 = sz * c.kda_dim * 4 + (c.conv - 1) * 3 * sz * 2 + log_rows * (3 * sz * 4 + 3 * sz * 2);
        const mla_one: u64 = std.mem.alignForward(u64, max_ctx, 4) * (c.kv_lora + c.rope_dim) * 2;
        const csa_one: u64 = if (c.hasCsaIndexer()) blk: {
            const blks: u64 = @max(@as(u64, 1), (@as(u64, max_ctx) + c.index_compress_ratio - 1) / c.index_compress_ratio);
            const ring_rows: u64 = csa_ring_blocks * c.index_compress_ratio;
            break :blk blks * c.index_head_dim * 2 + 2 * ring_rows * c.index_head_dim * 2 + csa_ring_blocks * c.rope_dim * 4;
        } else 0;
        return @as(u64, c.countKind(.kda)) * kda_one + (@as(u64, c.countKind(.mla)) + @as(u64, @intFromBool(c.mtp > 0))) * mla_one + @as(u64, c.countKind(.mla)) * csa_one;
    }

    pub fn deinit(s: *State) void {
        for (s.kda) |maybe| if (maybe) |k| inline for (@typeInfo(KdaArena).@"struct".field_names) |f| @field(k, f).deinit();
        for (s.mla) |maybe| if (maybe) |b| b.deinit();
        for (s.csa) |maybe| if (maybe) |ca| inline for (@typeInfo(CsaArena).@"struct".field_names) |f| @field(ca, f).deinit();
        if (s.mtp_mla) |b| b.deinit();
        s.gpa.free(s.kda);
        s.gpa.free(s.mla);
        s.gpa.free(s.csa);
        s.gpa.free(s.streams);
    }
};

test "Ling MLA cache: the last slot's trailing block of four keys lies inside it for every context" {
    for (1..18) |ctx| for (1..4) |slots| {
        const l = Limits{ .slots = @intCast(slots), .max_ctx = @intCast(ctx) };
        const last = (slots - 1) * ctx + (ctx - 1) / 4 * 4 + 4;
        try std.testing.expectEqual(@max(last, slots * ctx), l.mlaKeys());
    };
}
