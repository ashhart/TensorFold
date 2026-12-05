//! Device test of the four-rank QSA index exchange, including the shared publication barrier and tile reuse.
const std = @import("std");
const ze = @import("ze");
const TpComm = @import("xpu_tp").TpComm;
const exchange = @import("src/families/flashnext/xpu_qsa_exchange.zig");

const Copy = struct {
    gpu: *ze.Gpu,
    list: ze.H,
    drop_flag: bool = false,

    pub fn copy(self: Copy, dst: *anyopaque, src: *const anyopaque, bytes: usize) !void {
        try ze.check(self.gpu.api.zeCommandListAppendMemoryCopy(self.list, dst, src, bytes - @as(usize, if (self.drop_flag) 4 else 0), null, 0, null));
    }
};

const Fault = enum { none, wrong_owner, missing_flags };

fn check(gpus: *[4]ze.Gpu, lists: *[4]ze.H, comm: *TpComm, shards: *[4]*anyopaque, rows: usize, capacity: usize, seed: usize, fault: Fault) !void {
    const words = exchange.tile_bytes / 4;
    const tiles = (rows + exchange.tile_rows - 1) / exchange.tile_rows;
    const host = try gpus[0].hostAlloc((tiles + 1) * exchange.tile_bytes);
    defer gpus[0].free(host);
    defer comm.syncAll(gpus, lists) catch {};
    const data: [*]u32 = @ptrCast(@alignCast(host));
    const got = data[tiles * words ..][0..words];
    for (0..tiles) |t| {
        const rank = t % 4;
        const values = data[t * words ..][0..words];
        for (values, 0..) |*v, j| v.* = @truncate((seed + t * 131) *% 0x10001 +% j);
        const off = exchange.tileOffset(t * exchange.tile_rows, 4);
        const ptr: *anyopaque = @ptrFromInt(@intFromPtr(shards[rank]) + off);
        try (Copy{ .gpu = &gpus[rank], .list = lists[rank] }).copy(ptr, values.ptr, exchange.tile_bytes);
    }
    try comm.barrier(gpus, lists);
    for (0..4) |rank| {
        const dev = Copy{ .gpu = &gpus[rank], .list = lists[rank] };
        var peer = dev;
        peer.drop_flag = fault == .missing_flags;
        if (peer.drop_flag) {
            @memset(got, 0);
            const recv: *anyopaque = @ptrFromInt(@intFromPtr(shards[rank]) + exchange.shardBytes(capacity, 4) - exchange.tile_bytes);
            try dev.copy(recv, got.ptr, exchange.tile_bytes);
            try ze.check(dev.gpu.api.zeCommandListHostSynchronize(dev.list, std.math.maxInt(u64)));
        }
        for (0..tiles) |t| {
            const actual = if (fault == .wrong_owner) (t + 1) % tiles else t;
            const tile = try exchange.pull(peer, shards, rank, actual * exchange.tile_rows, capacity);
            @memset(got, 0);
            try dev.copy(got.ptr, tile, exchange.tile_bytes);
            try ze.check(dev.gpu.api.zeCommandListHostSynchronize(dev.list, std.math.maxInt(u64)));
            if (!std.mem.eql(u32, data[t * words ..][0..words], got)) return error.ReceivedTileDiffers;
        }
    }
    try comm.syncAll(gpus, lists);
}

pub fn main() !void {
    var gpus: [4]ze.Gpu = undefined;
    try @import("device_id").openPeers(&gpus);
    defer ze.Gpu.closePeers(&gpus);
    var lists: [4]ze.H = undefined;
    const capacity = 4096;
    const bytes = exchange.shardBytes(capacity, 4);
    var shards: [4]*anyopaque = undefined;
    for (&gpus, 0..) |*gpu, rk| {
        lists[rk] = try gpu.immediate(0, 0);
        shards[rk] = try gpu.deviceAlloc(bytes);
        for (&gpus, 0..) |*peer, other| if (rk != other) try peer.makeResident(shards[rk], bytes);
    }
    var comm = try TpComm.init(&gpus, &@import("xpu_tp_kernels").tp, 4096);
    for ([_]usize{ 2048, 4096 }) |cap| {
        for (0..2) |repeat| {
            for ([_]usize{ 256, 257, cap - 1, cap }) |rows| try check(&gpus, &lists, &comm, &shards, rows, cap, repeat + 1, .none);
        }
    }
    for ([_]Fault{ .wrong_owner, .missing_flags }) |fault| {
        if (check(&gpus, &lists, &comm, &shards, 257, capacity, 3, fault)) |_| return error.MissedControl else |err| if (err != error.ReceivedTileDiffers) return err;
        try comm.syncAll(&gpus, &lists);
        std.debug.print("RED QSA exchange {t}: detected mismatched tile\n", .{fault});
    }
    std.debug.print("PASS QSA exchange: 4 GPUs, 16 repeated cases, 2 planted controls detected\n", .{});
}
