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
    allocated_slots: u32 = 1,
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

        // Allocate Slot 0 eagerly at boot; slots 1..limits.slots-1 grow lazily on first use.
        const init_slots: usize = 1;
        const full_bytes = init_slots * limits.max_ctx * kv_row;
        while (fi < c.full_count) : (fi += 1) {
            full_k[fi] = try device.buffer(full_bytes, opts);
            errdefer full_k[fi].deinit();
            full_v[fi] = try device.buffer(full_bytes, opts);
        }

        const slide_bytes = init_slots * limits.ring_size * kv_row;
        while (si < c.sliding_count) : (si += 1) {
            slide_k[si] = try device.buffer(slide_bytes, opts);
            errdefer slide_k[si].deinit();
            slide_v[si] = try device.buffer(slide_bytes, opts);
        }

        return .{
            .a = a,
            .c = c,
            .limits = limits,
            .allocated_slots = 1,
            .streams = streams,
            .full_k = full_k,
            .full_v = full_v,
            .slide_k = slide_k,
            .slide_v = slide_v,
        };
    }

    pub fn swapResidency(resident: ?mtl.ResidencySet, old_buf: mtl.Buffer, new_buf: mtl.Buffer) void {
        if (resident) |r| {
            r.add(new_buf);
            r.remove(old_buf);
            r.commit();
        }
        old_buf.deinit();
    }

    fn allocGrown(
        device: mtl.Device,
        old_buf: mtl.Buffer,
        old_slots: u32,
        new_slots: u32,
        slot_bytes: usize,
        kv_row: usize,
        streams: []const StreamState,
        full_prefix: bool,
    ) !mtl.Buffer {
        const want_bytes: usize = @as(usize, new_slots) * slot_bytes;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const new_buf = try device.buffer(want_bytes, opts);
        const old_bytes = old_buf.slice(u8, @as(usize, old_slots) * slot_bytes);
        const new_bytes = new_buf.slice(u8, want_bytes);
        for (0..old_slots) |s| {
            const pos = streams[s].pos;
            if (pos == 0) continue;
            const copy_len = if (full_prefix) @min(slot_bytes, @as(usize, pos) * kv_row) else slot_bytes;
            const base = s * slot_bytes;
            @memcpy(new_bytes[base .. base + copy_len], old_bytes[base .. base + copy_len]);
        }
        return new_buf;
    }

    pub fn ensureSlot(st: *State, device: mtl.Device, slot: u32, resident: ?mtl.ResidencySet) !void {
        if (slot >= st.limits.slots) return error.InvalidSlot;
        if (slot < st.allocated_slots) return;
        const old_slots = st.allocated_slots;
        const new_slots = slot + 1;
        const kv_row: usize = @as(usize, st.c.n_kv) * st.c.head_dim * 2;
        const full_slot_bytes: usize = @as(usize, st.limits.max_ctx) * kv_row;
        const slide_slot_bytes: usize = @as(usize, st.limits.ring_size) * kv_row;
        const total = (@as(usize, st.c.full_count) + st.c.sliding_count) * 2;
        const tmp = try st.a.alloc(mtl.Buffer, total);
        defer st.a.free(tmp);
        var built: usize = 0;
        errdefer for (0..built) |i| tmp[i].deinit();
        for (0..st.c.full_count) |fi| {
            tmp[built] = try allocGrown(device, st.full_k[fi], old_slots, new_slots, full_slot_bytes, kv_row, st.streams, true);
            built += 1;
            tmp[built] = try allocGrown(device, st.full_v[fi], old_slots, new_slots, full_slot_bytes, kv_row, st.streams, true);
            built += 1;
        }
        for (0..st.c.sliding_count) |si| {
            tmp[built] = try allocGrown(device, st.slide_k[si], old_slots, new_slots, slide_slot_bytes, kv_row, st.streams, false);
            built += 1;
            tmp[built] = try allocGrown(device, st.slide_v[si], old_slots, new_slots, slide_slot_bytes, kv_row, st.streams, false);
            built += 1;
        }
        var idx: usize = 0;
        for (0..st.c.full_count) |fi| {
            const ok = st.full_k[fi];
            st.full_k[fi] = tmp[idx];
            idx += 1;
            swapResidency(resident, ok, st.full_k[fi]);
            const ov = st.full_v[fi];
            st.full_v[fi] = tmp[idx];
            idx += 1;
            swapResidency(resident, ov, st.full_v[fi]);
        }
        for (0..st.c.sliding_count) |si| {
            const ok = st.slide_k[si];
            st.slide_k[si] = tmp[idx];
            idx += 1;
            swapResidency(resident, ok, st.slide_k[si]);
            const ov = st.slide_v[si];
            st.slide_v[si] = tmp[idx];
            idx += 1;
            swapResidency(resident, ov, st.slide_v[si]);
        }
        if (resident) |r| r.requestResidency();
        st.allocated_slots = new_slots;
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

test "State lazy slot allocation starts at 1 and preserves live KV on growth" {
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const c = config.Config{
        .layers = 2,
        .full_count = 1,
        .sliding_count = 1,
        .n_kv = 2,
        .head_dim = 128,
        .sliding_window = 8,
    };
    const kv_row: usize = @as(usize, c.n_kv) * c.head_dim * 2;
    var st = try State.init(std.testing.allocator, dev, c, .{ .slots = 4, .max_ctx = 16, .ring_size = 8 });
    defer st.deinit();

    try std.testing.expectEqual(@as(u32, 1), st.allocated_slots);
    try std.testing.expectEqual(@as(usize, 16 * kv_row), st.full_k[0].length());
    try std.testing.expectEqual(@as(usize, 8 * kv_row), st.slide_k[0].length());

    st.streams[0].pos = 5;
    @memset(st.full_k[0].slice(u8, 16 * kv_row)[0 .. 5 * kv_row], 0xA5);
    @memset(st.slide_v[0].slice(u8, 8 * kv_row), 0x5A);

    try st.ensureSlot(dev, 1, null);
    try std.testing.expectEqual(@as(u32, 2), st.allocated_slots);
    try std.testing.expectEqual(@as(usize, 32 * kv_row), st.full_k[0].length());
    for (st.full_k[0].slice(u8, 32 * kv_row)[0 .. 5 * kv_row]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
    for (st.slide_v[0].slice(u8, 16 * kv_row)[0 .. 8 * kv_row]) |b| try std.testing.expectEqual(@as(u8, 0x5A), b);

    st.streams[1].pos = 3;
    const s1_full = st.full_k[0].slice(u8, 32 * kv_row)[16 * kv_row ..][0 .. 3 * kv_row];
    @memset(s1_full, 0x3C);
    try st.ensureSlot(dev, 3, null);
    try std.testing.expectEqual(@as(u32, 4), st.allocated_slots);
    for (st.full_k[0].slice(u8, 64 * kv_row)[0 .. 5 * kv_row]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
    for (st.full_k[0].slice(u8, 64 * kv_row)[16 * kv_row ..][0 .. 3 * kv_row]) |b| try std.testing.expectEqual(@as(u8, 0x3C), b);
    try std.testing.expectError(error.InvalidSlot, st.ensureSlot(dev, 4, null));
}
