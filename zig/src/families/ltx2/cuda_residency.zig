//! Dual-mode official BF16 residency for LTX-2.5 (resident GB10 Spark vs double-buffered streamed RTX 5090).
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const ckpt = @import("checkpoint.zig");

pub const Mode = enum {
    auto,
    resident,
    streamed,

    pub fn parse(raw: []const u8) !Mode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "resident")) return .resident;
        if (std.mem.eql(u8, raw, "streamed")) return .streamed;
        return error.InvalidResidencyMode;
    }
};

pub const ResolvedMode = enum {
    resident,
    streamed,
};

/// Minimum free VRAM headroom preserved above full-resident weight banks in `.auto` mode.
pub const resident_headroom_bytes: usize = 10 * (1 << 30);

pub const tensor_align: usize = 256;

pub fn alignUp(n: usize, alignment: usize) usize {
    return (n + alignment - 1) & ~(alignment - 1);
}

/// Chooses `.resident` when free VRAM fits `needed_bytes + headroom`, else `.streamed`.
pub fn resolveForFree(requested: Mode, free_vram: usize, needed_bytes: usize) ResolvedMode {
    return switch (requested) {
        .resident => .resident,
        .streamed => .streamed,
        .auto => if (free_vram >= (needed_bytes +| resident_headroom_bytes)) .resident else .streamed,
    };
}

fn linuxMemAvailableBytes() ?usize {
    if (comptime builtin.os.tag != .linux) return null;
    const fd = std.posix.openat(std.posix.AT.FDCWD, "/proc/meminfo", .{}, 0) catch return null;
    defer _ = std.c.close(fd);
    var buf: [2048]u8 = undefined;
    const rc = std.c.read(fd, &buf, buf.len);
    if (rc <= 0) return null;
    const n: usize = @intCast(rc);
    var lines = std.mem.splitScalar(u8, buf[0..n], '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var it = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            const kb = std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null;
            return kb *| 1024;
        }
    }
    return null;
}

/// Queries live free VRAM (or Linux MemAvailable on integrated unified GPUs like GB10) for `.auto`.
pub fn resolveMode(ctx: *const cuda.Context, requested: Mode, needed_bytes: usize) !ResolvedMode {
    if (requested != .auto) return resolveForFree(requested, 0, needed_bytes);
    const info = try ctx.memInfo();
    var avail = info.free;
    var integrated: c_int = 0;
    if (ctx.d.api.cuDeviceGetAttribute(&integrated, .integrated, ctx.device) == cuda.abi.success and integrated != 0) {
        if (linuxMemAvailableBytes()) |mem_avail| avail = @max(avail, mem_avail);
    }
    return resolveForFree(.auto, avail, needed_bytes);
}

/// Describes one block's ordered tensor names to pack into a 256-byte-aligned slab.
pub const BlockNames = struct {
    names: []const []const u8,
};

/// Holds N transformer blocks either fully in VRAM (`.resident`) or pinned host RAM + 2 ping-pong VRAM slots.
pub const BlockBank = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    mode: ResolvedMode,
    num_blocks: usize,
    max_block_bytes: usize,
    total_bytes: usize,
    block_bytes: []usize,
    offsets: [][]usize,
    dev_blocks: []cuda.DeviceBuffer = &.{},
    host_blocks: []cuda.HostBuffer = &.{},
    slots: [2]?cuda.DeviceBuffer = .{ null, null },
    copy_stream: ?cuda.Stream = null,
    copy_done: [2]?cuda.Event = .{ null, null },
    compute_done: [2]?cuda.Event = .{ null, null },
    slot_armed: [2]bool = .{ false, false },

    /// Packs every block's tensors from `tf` into either GPU memory or pinned host memory with async ping-pong.
    pub fn initFromSafetensors(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        ctx: *const cuda.Context,
        requested: Mode,
        tf: *const ckpt.TensorFile,
        blocks: []const BlockNames,
    ) !BlockBank {
        const n = blocks.len;
        const block_bytes = try gpa.alloc(usize, n);
        errdefer gpa.free(block_bytes);
        const offsets = try gpa.alloc([]usize, n);
        var built_offsets: usize = 0;
        errdefer {
            for (offsets[0..built_offsets]) |row| gpa.free(row);
            gpa.free(offsets);
        }

        var total_bytes: usize = 0;
        var max_block_bytes: usize = 0;
        for (blocks, 0..) |blk, bi| {
            const row = try gpa.alloc(usize, blk.names.len);
            offsets[bi] = row;
            built_offsets += 1;
            var cursor: usize = 0;
            for (blk.names, 0..) |name, ti| {
                const tensor = tf.file.get(name) orelse return error.MissingTensor;
                row[ti] = cursor;
                cursor += alignUp(tensor.bytes.len, tensor_align);
            }
            block_bytes[bi] = cursor;
            total_bytes += cursor;
            if (cursor > max_block_bytes) max_block_bytes = cursor;
        }

        const mode = try resolveMode(ctx, requested, total_bytes);
        var bank: BlockBank = .{
            .gpa = gpa,
            .d = d,
            .mode = mode,
            .num_blocks = n,
            .max_block_bytes = max_block_bytes,
            .total_bytes = total_bytes,
            .block_bytes = block_bytes,
            .offsets = offsets,
        };
        errdefer bank.deinit();

        if (mode == .resident) {
            const devs = try gpa.alloc(cuda.DeviceBuffer, n);
            var allocated: usize = 0;
            errdefer {
                for (devs[0..allocated]) |*b| b.free();
                gpa.free(devs);
            }
            const staging = try gpa.alloc(u8, max_block_bytes);
            defer gpa.free(staging);
            for (blocks, 0..) |blk, bi| {
                const sz = block_bytes[bi];
                for (blk.names, 0..) |name, ti| {
                    const tensor = tf.file.get(name) orelse return error.MissingTensor;
                    const off = offsets[bi][ti];
                    const end = off + tensor.bytes.len;
                    @memcpy(staging[off..end], tensor.bytes);
                    const padded = alignUp(end, tensor_align);
                    if (padded > end) @memset(staging[end..padded], 0);
                }
                devs[bi] = try cuda.DeviceBuffer.fromHost(d, staging[0..sz]);
                allocated += 1;
            }
            bank.dev_blocks = devs;
        } else {
            const hosts = try gpa.alloc(cuda.HostBuffer, n);
            var allocated: usize = 0;
            errdefer {
                for (hosts[0..allocated]) |*h| h.free();
                gpa.free(hosts);
            }
            for (blocks, 0..) |blk, bi| {
                const sz = block_bytes[bi];
                var hb = try cuda.HostBuffer.alloc(d, sz);
                errdefer hb.free();
                for (blk.names, 0..) |name, ti| {
                    const tensor = tf.file.get(name) orelse return error.MissingTensor;
                    const off = offsets[bi][ti];
                    const end = off + tensor.bytes.len;
                    @memcpy(hb.bytes[off..end], tensor.bytes);
                    const padded = alignUp(end, tensor_align);
                    if (padded > end) @memset(hb.bytes[end..padded], 0);
                }
                hosts[bi] = hb;
                allocated += 1;
            }
            bank.host_blocks = hosts;
            bank.slots[0] = try cuda.DeviceBuffer.alloc(d, max_block_bytes);
            bank.slots[1] = try cuda.DeviceBuffer.alloc(d, max_block_bytes);
            bank.copy_stream = try cuda.Stream.init(d, true);
            bank.copy_done[0] = try cuda.Event.init(d, false);
            bank.copy_done[1] = try cuda.Event.init(d, false);
            bank.compute_done[0] = try cuda.Event.init(d, false);
            bank.compute_done[1] = try cuda.Event.init(d, false);
        }
        return bank;
    }

    pub fn deinit(self: *BlockBank) void {
        if (self.copy_stream) |*cs| {
            cs.synchronize() catch {};
            cs.deinit();
        }
        for (&self.copy_done) |*ev| if (ev.*) |*e| e.deinit();
        for (&self.compute_done) |*ev| if (ev.*) |*e| e.deinit();
        for (&self.slots) |*sl| if (sl.*) |*b| b.free();
        for (self.dev_blocks) |*b| b.free();
        if (self.dev_blocks.len > 0) self.gpa.free(self.dev_blocks);
        for (self.host_blocks) |*h| h.free();
        if (self.host_blocks.len > 0) self.gpa.free(self.host_blocks);
        for (self.offsets) |row| self.gpa.free(row);
        self.gpa.free(self.offsets);
        self.gpa.free(self.block_bytes);
        self.* = undefined;
    }

    /// Starts async prefetch of block 0 into slot 0 before a streamed forward pass; no-op when resident.
    pub fn beginPass(self: *BlockBank) !void {
        if (self.mode == .resident or self.num_blocks == 0) return;
        const cs = self.copy_stream.?;
        if (self.slot_armed[0]) try cs.wait(self.compute_done[0].?);
        try self.d.check(
            self.d.api.cuMemcpyHtoDAsync_v2(
                self.slots[0].?.ptr,
                self.host_blocks[0].bytes.ptr,
                self.block_bytes[0],
                cs.handle,
            ),
            "cuMemcpyHtoDAsync",
        );
        try self.copy_done[0].?.record(cs);
    }

    /// Waits for block `i` in VRAM, kicks off async prefetch of `i + 1` in the alternate slot, returns base ptr.
    pub fn acquire(self: *BlockBank, block_idx: usize, compute_stream: cuda.Stream) !u64 {
        if (self.mode == .resident) return self.dev_blocks[block_idx].ptr;
        const slot = block_idx & 1;
        try compute_stream.wait(self.copy_done[slot].?);
        if (block_idx + 1 < self.num_blocks) {
            const next = (block_idx + 1) & 1;
            const cs = self.copy_stream.?;
            if (self.slot_armed[next]) try cs.wait(self.compute_done[next].?);
            try self.d.check(
                self.d.api.cuMemcpyHtoDAsync_v2(
                    self.slots[next].?.ptr,
                    self.host_blocks[block_idx + 1].bytes.ptr,
                    self.block_bytes[block_idx + 1],
                    cs.handle,
                ),
                "cuMemcpyHtoDAsync",
            );
            try self.copy_done[next].?.record(cs);
        }
        return self.slots[slot].?.ptr;
    }

    /// Marks compute completion on block `i`'s ping-pong slot so the copy stream may safely reuse it.
    pub fn release(self: *BlockBank, block_idx: usize, compute_stream: cuda.Stream) !void {
        if (self.mode == .resident) return;
        const slot = block_idx & 1;
        try self.compute_done[slot].?.record(compute_stream);
        self.slot_armed[slot] = true;
    }

    /// Returns the 256-byte-aligned device pointer for tensor `tensor_idx` inside block `block_idx`.
    pub fn tensorPtr(self: *const BlockBank, base: u64, block_idx: usize, tensor_idx: usize) u64 {
        return base + self.offsets[block_idx][tensor_idx];
    }

    /// Reports live device bytes held by this block bank (all blocks in resident, 2 slots in streamed).
    pub fn deviceBytes(self: *const BlockBank) usize {
        return if (self.mode == .resident) self.total_bytes else 2 * self.max_block_bytes;
    }
};

test "residency: resolveForFree selects resident on GB10 Spark and streamed on 32 GiB RTX 5090" {
    const dit_bytes: usize = 42 * (1 << 30);
    const spark_free: usize = 115 * (1 << 30);
    const rtx5090_free: usize = 31 * (1 << 30);
    try std.testing.expectEqual(ResolvedMode.resident, resolveForFree(.auto, spark_free, dit_bytes));
    try std.testing.expectEqual(ResolvedMode.streamed, resolveForFree(.auto, rtx5090_free, dit_bytes));
    try std.testing.expectEqual(ResolvedMode.streamed, resolveForFree(.streamed, spark_free, dit_bytes));
    try std.testing.expectEqual(ResolvedMode.resident, resolveForFree(.resident, rtx5090_free, dit_bytes));
    try std.testing.expectEqual(@as(usize, 256), alignUp(1, tensor_align));
    try std.testing.expectEqual(@as(usize, 512), alignUp(257, tensor_align));
}
