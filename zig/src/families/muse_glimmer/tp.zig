//! Muse Glimmer 1.5 Tensor Parallelism (TP=1, 2, 4) over NCCL (switchless RoCE ring or switched fabric).
const std = @import("std");
const cuda = @import("cuda");

const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

/// Maximum payload bytes sent in one rank-0 control broadcast (headers + chains + prompt tokens).
pub const max_payload: usize = 65536;
/// Inline payload carried inside the first 256-byte broadcast frame (saves 1 NCCL round-trip on every decode/draft op).
pub const inline_payload: usize = 256 - @sizeOf(Header); // 216 bytes
pub const frame_bytes: usize = 256;

pub const Op = enum(u32) {
    stop = 0,
    attach = 1,
    map_pages = 2,
    unmap_pages = 3,
    set_taps = 4,
    forward = 5,
    snap_save = 6,
    snap_restore = 7,
    snap_drop = 8,
    df_reserve = 9,
    df_absorb = 10,
    df_block = 11,
};

pub const Header = extern struct {
    op: u32,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    d: u32 = 0,
    payload_bytes: u32 = 0,
    x0: u64 = 0,
    x1: u64 = 0,

    comptime {
        std.debug.assert(@sizeOf(Header) == 40);
    }
};

pub const ChainWire = extern struct {
    slot: u32,
    p0: u32,
    len: u32,
};

pub const AbsorbWire = extern struct {
    lane_id: u32,
    slot: u32,
    rows: u32,
    pad: u32 = 0,
    start: u64,
    keep_from: u64,
    offset: u64,
};

pub const BlockWire = extern struct {
    lane_id: u32,
    pending: u32,
    anchor: u64,
    from: u64,
};

pub const Comm = struct {
    d: *const cuda.Driver,
    lib: cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    rank: usize,
    world: usize,
    ctrl_dev: DeviceBuffer, // [@sizeOf(Header) + max_payload]
    ctrl_host: []align(8) u8,
    gpa: std.mem.Allocator,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, rank: usize, world: usize) !Comm {
        var lib = try cuda.nccl.Library.open();
        errdefer lib.close();
        var id: cuda.nccl.UniqueId = undefined;
        if (rank == 0) {
            try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
            cuda.tp_watch.sendId(&id.internal);
        } else {
            id.internal = try cuda.tp_watch.takeId(io);
        }
        var comm: cuda.nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(world), id, @intCast(rank)), "ncclCommInitRank");
        errdefer _ = lib.api.ncclCommDestroy(comm);

        var ctrl_dev = try DeviceBuffer.alloc(d, @sizeOf(Header) + max_payload);
        errdefer ctrl_dev.free();
        const ctrl_host = try gpa.alignedAlloc(u8, .@"8", @sizeOf(Header) + max_payload);
        errdefer gpa.free(ctrl_host);

        return .{
            .d = d,
            .lib = lib,
            .comm = comm,
            .rank = rank,
            .world = world,
            .ctrl_dev = ctrl_dev,
            .ctrl_host = ctrl_host,
            .gpa = gpa,
        };
    }

    pub fn deinit(self: *Comm) void {
        self.gpa.free(self.ctrl_host);
        self.ctrl_dev.free();
        _ = self.lib.api.ncclCommDestroy(self.comm);
        self.lib.close();
        self.* = undefined;
    }

    /// FP32 AllGather of `count` f32 elements per rank into `recv` [world, count] (graph-capturable).
    pub fn allGatherF32(self: *const Comm, send: u64, recv: u64, count: usize, s: Stream) !void {
        if (count == 0) return;
        try self.lib.check(
            self.lib.api.ncclAllGather(send, recv, count, .f32, self.comm, s.handle),
            "ncclAllGather(f32)",
        );
    }

    /// In-place FP32 sum AllReduce over `count` f32 elements (graph-capturable on NCCL 2.30).
    pub fn allReduceF32(self: *const Comm, ptr: u64, count: usize, s: Stream) !void {
        if (count == 0) return;
        try self.lib.check(
            self.lib.api.ncclAllReduce(ptr, ptr, count, .f32, .sum, self.comm, s.handle),
            "ncclAllReduce(f32)",
        );
    }

    /// In-place BF16 sum AllReduce over `count` BF16 elements (graph-capturable on NCCL 2.30).
    pub fn allReduceBf16(self: *const Comm, ptr: u64, count: usize, s: Stream) !void {
        if (count == 0) return;
        try self.lib.check(
            self.lib.api.ncclAllReduce(ptr, ptr, count, .bf16, .sum, self.comm, s.handle),
            "ncclAllReduce(bf16)",
        );
    }

    /// Byte AllGather: each rank contributes `bytes` from `send`, receives `world * bytes` in `recv`.
    pub fn allGatherBytes(self: *const Comm, send: u64, recv: u64, bytes: usize, s: Stream) !void {
        if (bytes == 0) return;
        try self.lib.check(
            self.lib.api.ncclAllGather(send, recv, bytes, .u8, self.comm, s.handle),
            "ncclAllGather",
        );
    }

    /// Rank 0 broadcasts a control Header + payload (<=216 B inline in one 256 B frame).
    pub fn sendOp(self: *Comm, s: Stream, hdr: Header, payload: []const u8) !void {
        if (payload.len > max_payload) return error.TpPayloadTooLarge;
        var h = hdr;
        h.payload_bytes = @intCast(payload.len);
        @memcpy(self.ctrl_host[0..@sizeOf(Header)], std.mem.asBytes(&h));
        const inl = @min(payload.len, inline_payload);
        if (inl > 0) @memcpy(self.ctrl_host[@sizeOf(Header)..][0..inl], payload[0..inl]);
        try cuda.copy_source.enqueue(self.d, self.ctrl_dev.ptr, self.ctrl_host[0..frame_bytes], s);
        try self.lib.check(
            self.lib.api.ncclBroadcast(self.ctrl_dev.ptr, self.ctrl_dev.ptr, frame_bytes, .u8, 0, self.comm, s.handle),
            "ncclBroadcast(frame)",
        );
        if (payload.len > inline_payload) {
            const tail = payload[inline_payload..];
            try cuda.copy_source.enqueue(self.d, self.ctrl_dev.ptr + frame_bytes, tail, s);
            try self.lib.check(
                self.lib.api.ncclBroadcast(self.ctrl_dev.ptr + frame_bytes, self.ctrl_dev.ptr + frame_bytes, tail.len, .u8, 0, self.comm, s.handle),
                "ncclBroadcast(tail)",
            );
        }
    }

    /// Worker rank receives a control Header + 8-byte-aligned payload slice (valid until next recvOp).
    pub fn recvOp(self: *Comm, s: Stream) !struct { hdr: Header, payload: []align(8) const u8 } {
        try self.lib.check(
            self.lib.api.ncclBroadcast(self.ctrl_dev.ptr, self.ctrl_dev.ptr, frame_bytes, .u8, 0, self.comm, s.handle),
            "ncclBroadcast(frame)",
        );
        try s.synchronize();
        try self.ctrl_dev.download(0, self.ctrl_host[0..frame_bytes]);
        var hdr: Header = undefined;
        @memcpy(std.mem.asBytes(&hdr), self.ctrl_host[0..@sizeOf(Header)]);
        if (hdr.payload_bytes > max_payload) return error.TpPayloadTooLarge;
        if (hdr.payload_bytes > inline_payload) {
            const rem = hdr.payload_bytes - inline_payload;
            try self.lib.check(
                self.lib.api.ncclBroadcast(self.ctrl_dev.ptr + frame_bytes, self.ctrl_dev.ptr + frame_bytes, rem, .u8, 0, self.comm, s.handle),
                "ncclBroadcast(tail)",
            );
            try s.synchronize();
            try self.ctrl_dev.download(frame_bytes, self.ctrl_host[frame_bytes..][0..rem]);
        }
        const pay: []align(8) const u8 = @alignCast(self.ctrl_host[@sizeOf(Header)..][0..hdr.payload_bytes]);
        return .{ .hdr = hdr, .payload = pay };
    }
};

/// Validates TP world size for Muse Glimmer 1.5 (1, 2, or 4).
pub fn admitWorld(world: usize, rank: usize) !void {
    if ((world != 1 and world != 2 and world != 4) or rank >= world) return error.UnsupportedMuseGlimmerTp;
}

test "tp wire layouts and world admission" {
    try admitWorld(1, 0);
    try admitWorld(2, 1);
    try admitWorld(4, 3);
    try std.testing.expectError(error.UnsupportedMuseGlimmerTp, admitWorld(3, 0));
    try std.testing.expectError(error.UnsupportedMuseGlimmerTp, admitWorld(4, 4));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Header));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(ChainWire));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(AbsorbWire));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(BlockWire));
}
