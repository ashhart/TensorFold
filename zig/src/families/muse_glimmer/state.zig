//! Resident per-stream KV cache state for Muse Glimmer 1.5 (hybrid full + sliding-window ring caches).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");

pub const Limits = struct {
    slots: u32 = 1,
    max_ctx: u32 = 32768,
    ring_size: u32 = 4096,
};

pub const StreamState = struct {
    pos: u32 = 0,
};

pub const State = struct {
    a: std.mem.Allocator,
    c: config.Config,
    limits: Limits,
    streams: []StreamState,
    full_k: []mtl.Buffer,
    full_v: []mtl.Buffer,
    slide_k: []mtl.Buffer,
    slide_v: []mtl.Buffer,

    pub fn ringSizeFor(c: config.Config, max_batch: u32) u32 {
        return std.math.ceilPowerOfTwo(u32, c.sliding_window + max_batch) catch 4096;
    }

    pub fn kvBytesPerStream(c: config.Config, max_ctx: u32, ring_size: u32) u64 {
        const kv_row: u64 = @as(u64, c.n_kv) * c.head_dim * 2; // bf16
        const full_bytes: u64 = @as(u64, c.full_count) * max_ctx * kv_row * 2;
        const slide_bytes: u64 = @as(u64, c.sliding_count) * ring_size * kv_row * 2;
        return full_bytes + slide_bytes;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, c: config.Config, limits: Limits) !State {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kv_row: usize = @as(usize, c.n_kv) * c.head_dim * 2; // bf16 bytes per token

        const streams = try a.alloc(StreamState, limits.slots);
        errdefer a.free(streams);
        @memset(streams, .{});

        const full_k = try a.alloc(mtl.Buffer, c.full_count);
        errdefer a.free(full_k);
        const full_v = try a.alloc(mtl.Buffer, c.full_count);
        errdefer a.free(full_v);
        const slide_k = try a.alloc(mtl.Buffer, c.sliding_count);
        errdefer a.free(slide_k);
        const slide_v = try a.alloc(mtl.Buffer, c.sliding_count);
        errdefer a.free(slide_v);

        var fi: usize = 0;
        var si: usize = 0;
        errdefer {
            for (0..fi) |i| {
                full_k[i].deinit();
                full_v[i].deinit();
            }
            for (0..si) |i| {
                slide_k[i].deinit();
                slide_v[i].deinit();
            }
        }

        const full_bytes = @as(usize, limits.slots) * limits.max_ctx * kv_row;
        while (fi < c.full_count) : (fi += 1) {
            full_k[fi] = try device.buffer(full_bytes, opts);
            errdefer full_k[fi].deinit();
            full_v[fi] = try device.buffer(full_bytes, opts);
        }

        const slide_bytes = @as(usize, limits.slots) * limits.ring_size * kv_row;
        while (si < c.sliding_count) : (si += 1) {
            slide_k[si] = try device.buffer(slide_bytes, opts);
            errdefer slide_k[si].deinit();
            slide_v[si] = try device.buffer(slide_bytes, opts);
        }

        return .{
            .a = a,
            .c = c,
            .limits = limits,
            .streams = streams,
            .full_k = full_k,
            .full_v = full_v,
            .slide_k = slide_k,
            .slide_v = slide_v,
        };
    }

    pub fn reset(st: *State, slot: u32) void {
        st.streams[slot] = .{};
    }

    pub fn advance(st: *State, slot: u32, kept: u32) void {
        st.streams[slot].pos += kept;
    }

    pub fn buffers(st: *const State, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, st.full_k);
        try out.appendSlice(a, st.full_v);
        try out.appendSlice(a, st.slide_k);
        try out.appendSlice(a, st.slide_v);
    }

    pub fn deinit(st: *State) void {
        for (st.full_k) |b| b.deinit();
        for (st.full_v) |b| b.deinit();
        for (st.slide_k) |b| b.deinit();
        for (st.slide_v) |b| b.deinit();
        st.a.free(st.full_k);
        st.a.free(st.full_v);
        st.a.free(st.slide_k);
        st.a.free(st.slide_v);
        st.a.free(st.streams);
    }
};
