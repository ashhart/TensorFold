//! NemoChonk's per-sequence state on HIP: each GDP layer's conv window and recurrence, each DSA layer's KV cache.
const std = @import("std");
const hip = @import("hip");
const config = @import("../config.zig");

const nc = hip.launches.nemochonk;
const DeviceBuffer = hip.memory.DeviceBuffer;
const Allocator = std.mem.Allocator;

/// A GDP layer's two conv windows [taps - 1, channels] (read one, write the other), recurrence [heads, dv, dk]; fp32.
pub const Gdp = struct { conv: [2]u64, rec: u64 };

/// A DSA layer's caches [capacity, width] of the KV kind, keys, values and indexer keys, each with fp8 row scales.
pub const Dsa = struct { k: u64, v: u64, ki: u64, k_scale: u64, v_scale: u64, ki_scale: u64 };

pub const State = struct {
    gpa: Allocator,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    /// The GDP buffers `reset` zeroes.
    zeroed: std.ArrayList(DeviceBuffer) = .empty,
    gdp: []Gdp = &.{},
    dsa: []Dsa = &.{},
    /// Tokens the state holds, and the most it can hold.
    pos: usize = 0,
    capacity: usize,
    kv: c_int,
    /// Which conv window the next forward reads (it writes the other, then flips this).
    flip: u1 = 0,

    pub fn deinit(st: *State) void {
        for (st.buffers.items) |*b| b.free();
        st.buffers.deinit(st.gpa);
        st.zeroed.deinit(st.gpa);
        st.gpa.free(st.gdp);
        st.gpa.free(st.dsa);
        st.* = undefined;
    }

    fn buffer(st: *State, r: *const hip.Runtime, bytes: usize, zero: bool) !u64 {
        var b = try DeviceBuffer.alloc(r, bytes);
        errdefer b.free();
        try st.buffers.append(st.gpa, b);
        if (zero) try st.zeroed.append(st.gpa, b);
        return @intFromPtr(b.ptr);
    }

    /// Zero recurrences: a new sequence (the KV caches need no clearing, `pos` bounds what is read).
    pub fn reset(st: *State) !void {
        for (st.zeroed.items) |b| try b.fill8(0);
        st.pos = 0;
        st.flip = 0;
    }
};

/// Bytes a DSA layer's caches take a token: keys, values and indexer keys, with their fp8 scales.
pub fn kvBytes(c: *const config.Config, kv: c_int) usize {
    const width = 2 * c.head_dim * c.kv_heads + c.ix_dim;
    return if (kv == nc.kv_fp8) width + 3 * 4 else width * 2;
}

/// A zeroed state for `capacity` tokens, KV of kind `kv` (nc.kv_bf16 or nc.kv_fp8).
pub fn init(gpa: Allocator, r: *const hip.Runtime, c: *const config.Config, capacity: usize, kv: c_int) !State {
    if (c.kv_heads != 1 or c.head_dim != nc.head or c.ix_dim != nc.index_dim) return error.UnsupportedNemochonkShape;
    var st: State = .{ .gpa = gpa, .capacity = capacity, .kv = kv };
    errdefer st.deinit();
    const channels: usize = c.gdpQDim() + c.gdpKDim() + c.gdpVDim();
    const conv = (c.gdp_conv - 1) * channels * 4;
    const rec = @as(usize, c.gdp_heads) * c.gdp_v_dim * c.gdp_qk_dim * 4;
    st.gdp = try gpa.alloc(Gdp, c.num_gdp);
    for (st.gdp) |*g| g.* = .{
        .conv = .{ try st.buffer(r, conv, true), try st.buffer(r, conv, true) },
        .rec = try st.buffer(r, rec, true),
    };
    const el: usize = if (kv == nc.kv_fp8) 1 else 2;
    st.dsa = try gpa.alloc(Dsa, c.num_dsa);
    for (st.dsa) |*d| d.* = .{
        .k = try st.buffer(r, capacity * c.head_dim * el, false),
        .v = try st.buffer(r, capacity * c.head_dim * el, false),
        .ki = try st.buffer(r, capacity * c.ix_dim * el, false),
        .k_scale = try st.buffer(r, capacity * 4, false),
        .v_scale = try st.buffer(r, capacity * 4, false),
        .ki_scale = try st.buffer(r, capacity * 4, false),
    };
    try st.reset();
    return st;
}
