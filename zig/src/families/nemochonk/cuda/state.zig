// Per-stream CUDA GPU caches backed by 1 single slab: 32 GDP states, 8 exact BF16 DSA KV/IX caches, 1 MTP DSA.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("../config.zig").Config;
const kernels = @import("kernels.zig");

const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;

pub const Limits = struct {
    slots: u32 = 1,
    log_rows: u32 = 16,
    max_ctx: u32 = 16384,
};

pub const StreamState = struct {
    pos: u32 = 0,
    kept: u32 = 0,
    mtp_pos: u32 = 0,
    keep_path: u64 = kernels.chain_keep_path,
};

pub const GdpArena = struct {
    S: DeviceBuffer,
    conv: DeviceBuffer,
    log_g: DeviceBuffer,
    log_k: DeviceBuffer,
    log_u: DeviceBuffer,
    log_x: DeviceBuffer,
};

pub const DsaArena = struct {
    kv: DeviceBuffer,
    ix: DeviceBuffer,
};

fn align256(n: usize) usize {
    return (@max(n, 16) + 255) & ~@as(usize, 255);
}

fn subBuf(d: *const Driver, slab: DeviceBuffer, off: *usize, sz: usize) DeviceBuffer {
    const ptr = slab.ptr + off.*;
    off.* += align256(sz);
    return .{ .d = d, .ptr = ptr, .len = sz, .borrowed = true };
}

pub const State = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    c: Config,
    world: u32 = 1,
    local_gdp_heads: u32 = 24,
    limits: Limits,
    slab: DeviceBuffer,
    gdp: []GdpArena,
    dsa: []DsaArena,
    mtp_dsa: ?DsaArena = null,
    streams: []StreamState,
    total_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const Driver, c: Config, limits: Limits, has_mtp: bool) !State {
        return initEx(gpa, d, c, limits, has_mtp, 1);
    }

    pub fn initEx(gpa: std.mem.Allocator, d: *const Driver, c: Config, limits: Limits, has_mtp: bool, world: u32) !State {
        const n: usize = limits.slots;
        const lr: usize = limits.log_rows;
        const local_h: u32 = c.gdp_heads / world;
        const H_num: usize = local_h;
        const dk: usize = c.gdp_qk_dim;
        const dv: usize = c.gdp_v_dim;
        const nh: usize = c.gdp_householder;
        const head_ch: usize = dk + nh * dk + nh * dv;

        const s_bytes = n * H_num * dv * dk * 4;
        const conv_bytes = n * H_num * (c.gdp_conv - 1) * head_ch * 2;
        const lg_bytes = n * lr * H_num * 4;
        const lk_bytes = n * lr * H_num * nh * dk * 4;
        const lu_bytes = n * lr * H_num * nh * dv * 4;
        const lx_bytes = n * lr * H_num * head_ch * 2;
        const kv_bytes = n * limits.max_ctx * 1024;
        const ix_bytes = n * limits.max_ctx * 132;

        const gdp_one = align256(s_bytes) + align256(conv_bytes) + align256(lg_bytes) + align256(lk_bytes) + align256(lu_bytes) + align256(lx_bytes);
        const dsa_one = align256(kv_bytes) + align256(ix_bytes);
        const total = c.num_gdp * gdp_one + (c.num_dsa + @as(usize, @intFromBool(has_mtp))) * dsa_one;

        var slab = try DeviceBuffer.alloc(d, @max(total, 256));
        errdefer slab.free();

        const gdp = try gpa.alloc(GdpArena, c.num_gdp);
        errdefer gpa.free(gdp);
        const dsa = try gpa.alloc(DsaArena, c.num_dsa);
        errdefer gpa.free(dsa);
        const streams = try gpa.alloc(StreamState, limits.slots);
        errdefer gpa.free(streams);
        @memset(streams, .{});

        var off: usize = 0;
        for (gdp) |*g| {
            g.* = .{
                .S = subBuf(d, slab, &off, s_bytes),
                .conv = subBuf(d, slab, &off, conv_bytes),
                .log_g = subBuf(d, slab, &off, lg_bytes),
                .log_k = subBuf(d, slab, &off, lk_bytes),
                .log_u = subBuf(d, slab, &off, lu_bytes),
                .log_x = subBuf(d, slab, &off, lx_bytes),
            };
        }
        for (dsa) |*da| {
            da.* = .{
                .kv = subBuf(d, slab, &off, kv_bytes),
                .ix = subBuf(d, slab, &off, ix_bytes),
            };
        }
        const mtp_dsa: ?DsaArena = if (has_mtp) .{
            .kv = subBuf(d, slab, &off, kv_bytes),
            .ix = subBuf(d, slab, &off, ix_bytes),
        } else null;

        var s = State{
            .gpa = gpa,
            .d = d,
            .c = c,
            .world = world,
            .local_gdp_heads = local_h,
            .limits = limits,
            .slab = slab,
            .gdp = gdp,
            .dsa = dsa,
            .mtp_dsa = mtp_dsa,
            .streams = streams,
            .total_bytes = slab.len,
        };
        for (0..limits.slots) |slot| try s.reset(@intCast(slot), null);
        return s;
    }

    pub fn reset(s: *State, slot: u32, stream: ?cuda.abi.Stream) !void {
        s.streams[slot] = .{};
        const H_num: usize = s.local_gdp_heads;
        const dk: usize = s.c.gdp_qk_dim;
        const dv: usize = s.c.gdp_v_dim;
        const head_ch: usize = dk + s.c.gdp_householder * (dk + dv);
        const s_bytes = H_num * dv * dk * 4;
        const c_bytes = H_num * (s.c.gdp_conv - 1) * head_ch * 2;
        const sl: usize = slot;
        for (s.gdp) |g| {
            const s_ptr = try g.S.at(sl * s_bytes);
            const c_ptr = try g.conv.at(sl * c_bytes);
            if (stream) |st| {
                try s.d.check(s.d.api.cuMemsetD8Async(s_ptr, 0, s_bytes, st), "cuMemsetD8Async");
                try s.d.check(s.d.api.cuMemsetD8Async(c_ptr, 0, c_bytes, st), "cuMemsetD8Async");
            } else {
                try s.d.check(s.d.api.cuMemsetD8_v2(s_ptr, 0, s_bytes), "cuMemsetD8");
                try s.d.check(s.d.api.cuMemsetD8_v2(c_ptr, 0, c_bytes), "cuMemsetD8");
            }
        }
    }

    pub fn gdpState(s: *const State, gdp_idx: u32, tree_scr_ptr: u64) kernels.GdpState {
        const g = s.gdp[gdp_idx];
        const tree_s_bytes: u64 = 15 * @as(u64, s.local_gdp_heads) * 64 * 128 * 4;
        return .{
            .S = g.S.ptr,
            .conv = g.conv.ptr,
            .log_g = g.log_g.ptr,
            .log_k = g.log_k.ptr,
            .log_u = g.log_u.ptr,
            .log_x = g.log_x.ptr,
            .tree_S = tree_scr_ptr,
            .tree_conv = if (tree_scr_ptr != 0) tree_scr_ptr + tree_s_bytes else 0,
        };
    }

    pub fn advance(s: *State, slot: u32, rows: u32, commit: bool, kept: u32) void {
        const st = &s.streams[slot];
        if (commit) {
            st.pos += rows;
            st.kept = 0;
            st.keep_path = kernels.chain_keep_path;
        } else {
            std.debug.assert(kept <= rows);
            st.pos += kept;
            st.kept = kept;
            st.keep_path = kernels.chain_keep_path;
        }
    }

    pub fn advancePath(s: *State, slot: u32, path: []const u32) u64 {
        var packed_path: u64 = 0;
        for (path, 0..) |r, k| {
            packed_path |= (@as(u64, r & 0xF) << @intCast(k * 4));
        }
        const st = &s.streams[slot];
        st.pos += @intCast(path.len);
        st.kept = @intCast(path.len);
        st.keep_path = packed_path;
        return packed_path;
    }

    pub fn deinit(s: *State) void {
        s.slab.free();
        s.gpa.free(s.streams);
        s.gpa.free(s.dsa);
        s.gpa.free(s.gdp);
    }
};
