//! Direct io_uring / O_DIRECT 4 KiB-aligned reader and unified slot slab for DeepSeek-V4.1 SSD expert packs.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const espa = core.espa_expert_stream;
const pack = @import("ssd_expert_pack.zig");
const manifest = @import("ssd_expert_manifest.zig");

const Io = std.Io;
const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};

pub const page_align: usize = @intCast(espa.page_align);
pub const max_batch_depth: usize = 32;

pub const ReaderError = error{
    UnalignedOffset,
    UnalignedLength,
    UnalignedBuffer,
    OutOfBounds,
    ShortRead,
    ReadFailed,
    StatFailed,
    SlotOutOfRange,
    InvalidSlotCount,
    SlabSizeMismatch,
    Overflow,
};

pub const ReadBackend = enum { io_uring, pread, portable };

pub const OpenOptions = struct {
    verify_rows: bool = false,
    prefer_direct: bool = true,
    prefer_uring: bool = true,
};

pub const RawSpan = struct {
    offset: u64,
    buf: []u8,
};

pub const ReadRequest = struct {
    expert: espa.ExpertId,
    dst: []align(page_align) u8,
};

pub const SlotRead = struct {
    expert: espa.ExpertId,
    slot: u32,
};

pub const ReadStats = struct {
    rows_read: u64 = 0,
    bytes_read: u64 = 0,
    batches: u64 = 0,
    short_read_retries: u64 = 0,
    verifications: u64 = 0,
};

/// Contiguous 4 KiB-aligned slot slab (owned host memory or external CUDA unified/managed memory).
pub const SlotSlab = struct {
    allocator: ?std.mem.Allocator = null,
    base: [*]align(page_align) u8,
    slot_count: u32,
    stride_bytes: usize,
    total_bytes: usize,

    pub fn initOwned(allocator: std.mem.Allocator, slot_count: u32, stride_bytes: u64) !SlotSlab {
        if (slot_count == 0) return error.InvalidSlotCount;
        if (stride_bytes == 0 or (stride_bytes & (page_align - 1)) != 0) return error.UnalignedLength;
        const stride = std.math.cast(usize, stride_bytes) orelse return error.Overflow;
        const total = std.math.mul(usize, slot_count, stride) catch return error.Overflow;
        const mem = try allocator.alignedAlloc(u8, .fromByteUnits(page_align), total);
        return .{
            .allocator = allocator,
            .base = mem.ptr,
            .slot_count = slot_count,
            .stride_bytes = stride,
            .total_bytes = total,
        };
    }

    /// Wraps a caller-supplied 4 KiB-aligned unified or pinned slab without taking ownership.
    pub fn initExternal(buf: []align(page_align) u8, slot_count: u32, stride_bytes: u64) ReaderError!SlotSlab {
        if (slot_count == 0) return error.InvalidSlotCount;
        if (stride_bytes == 0 or (stride_bytes & (page_align - 1)) != 0) return error.UnalignedLength;
        const stride = std.math.cast(usize, stride_bytes) orelse return error.Overflow;
        const total = std.math.mul(usize, slot_count, stride) catch return error.Overflow;
        if (buf.len != total) return error.SlabSizeMismatch;
        return .{
            .allocator = null,
            .base = buf.ptr,
            .slot_count = slot_count,
            .stride_bytes = stride,
            .total_bytes = total,
        };
    }

    pub fn deinit(self: *SlotSlab) void {
        if (self.allocator) |a| {
            a.free(self.base[0..self.total_bytes]);
        }
        self.* = undefined;
    }

    pub fn slotSlice(self: *SlotSlab, slot: u32) ReaderError![]align(page_align) u8 {
        if (slot >= self.slot_count) return error.SlotOutOfRange;
        const off = @as(usize, slot) * self.stride_bytes;
        return @alignCast(self.base[off .. off + self.stride_bytes]);
    }

    pub fn slotConstSlice(self: *const SlotSlab, slot: u32) ReaderError![]align(page_align) const u8 {
        if (slot >= self.slot_count) return error.SlotOutOfRange;
        const off = @as(usize, slot) * self.stride_bytes;
        return @alignCast(self.base[off .. off + self.stride_bytes]);
    }
};

/// Test-only Linux pread override for deterministic short-read and EINVAL fault injection.
pub const LinuxPreadFn = if (is_linux) *const fn (linux.fd_t, [*]u8, usize, i64) usize else void;
pub var test_linux_pread: if (builtin.is_test and is_linux) ?LinuxPreadFn else void = if (builtin.is_test and is_linux) null else {};

fn sysPread(fd: if (is_linux) linux.fd_t else void, buf: [*]u8, len: usize, off: i64) usize {
    if (comptime builtin.is_test and is_linux) {
        if (test_linux_pread) |f| return f(fd, buf, len, off);
    }
    if (comptime is_linux) return linux.pread(fd, buf, len, off);
    unreachable;
}

/// Fail-closed 4 KiB-aligned SSD expert row reader using Linux io_uring + O_DIRECT with portable fallback.
pub const Reader = struct {
    allocator: std.mem.Allocator,
    io: Io,
    loaded: manifest.Loaded,
    file_size: u64,
    verify_rows: bool,
    direct_io: bool,
    backend: ReadBackend,
    stats: ReadStats = .{},
    fd: if (is_linux) linux.fd_t else Io.File,
    ring: if (is_linux) ?linux.IoUring else void = if (is_linux) null else {},

    /// Opens rank `rank` of `world`'s pack binary and manifest, validating header, file length, and layout.
    pub fn open(
        allocator: std.mem.Allocator,
        io: Io,
        dir: Io.Dir,
        rank: u32,
        world: u32,
        opts: OpenOptions,
    ) !Reader {
        var loaded = try manifest.read(allocator, io, dir, rank, world);
        errdefer loaded.deinit();

        var name_buf: [64]u8 = undefined;
        const name = try pack.packFileName(&name_buf, rank, world);

        if (comptime is_linux) {
            return openLinux(allocator, io, dir, name, rank, world, loaded, opts);
        }
        return openPortable(allocator, io, dir, name, rank, world, loaded, opts);
    }

    pub fn deinit(self: *Reader) void {
        if (comptime is_linux) {
            if (self.ring) |*r| r.deinit();
            _ = linux.close(self.fd);
        } else {
            self.fd.close(self.io);
        }
        self.loaded.deinit();
        self.* = undefined;
    }

    pub fn layout(self: *const Reader) espa.RowLayout {
        return self.loaded.pack_manifest.layout;
    }

    pub fn exl3Meta(self: *const Reader, id: espa.ExpertId) !?[3]manifest.Exl3ProjMeta {
        const meta = self.loaded.exl3_meta orelse return null;
        const flat = try self.layout().flatIndex(id);
        return meta[flat];
    }

    /// Validates 4 KiB offset/length/buffer alignment and file-size bounds before any I/O syscall.
    pub fn validateSpan(self: *const Reader, span: RawSpan) ReaderError!void {
        if (span.buf.len == 0 or (span.buf.len & (page_align - 1)) != 0) return error.UnalignedLength;
        if ((span.offset & (page_align - 1)) != 0) return error.UnalignedOffset;
        if ((@intFromPtr(span.buf.ptr) & (page_align - 1)) != 0) return error.UnalignedBuffer;
        const end = std.math.add(u64, span.offset, @as(u64, span.buf.len)) catch return error.OutOfBounds;
        if (end > self.file_size) return error.OutOfBounds;
    }

    /// Reads one 4 KiB-aligned raw byte span into a 4 KiB-aligned destination buffer, fail-closed on short reads.
    pub fn readRawSpan(self: *Reader, offset: u64, dst: []u8) !void {
        const one = [_]RawSpan{.{ .offset = offset, .buf = dst }};
        try self.readRawSpans(&one);
    }

    /// Reads a batch of 4 KiB-aligned spans via Linux io_uring, Linux pread, or portable positional reads.
    pub fn readRawSpans(self: *Reader, spans: []const RawSpan) !void {
        if (spans.len == 0) return;
        for (spans) |sp| try self.validateSpan(sp);

        var start: usize = 0;
        while (start < spans.len) {
            const count = @min(max_batch_depth, spans.len - start);
            const chunk = spans[start .. start + count];
            if (comptime is_linux) {
                if (self.ring) |*ring| {
                    try self.readChunkUring(ring, chunk);
                } else {
                    try self.readChunkLinuxPread(chunk);
                }
            } else {
                try self.readChunkPortable(chunk);
            }
            for (chunk) |sp| self.stats.bytes_read += sp.buf.len;
            self.stats.batches += 1;
            start += count;
        }
    }

    /// Reads one expert row into a 4 KiB-aligned destination buffer and verifies it when `verify_rows` is true.
    pub fn readRow(self: *Reader, id: espa.ExpertId, dst: []align(page_align) u8) !void {
        const req = [_]ReadRequest{.{ .expert = id, .dst = dst }};
        try self.readBatch(&req);
    }

    /// Reads a batch of expert rows into 4 KiB-aligned buffers with zero hot-path heap allocations.
    pub fn readBatch(self: *Reader, requests: []const ReadRequest) !void {
        if (requests.len == 0) return;
        const lay = self.layout();
        for (requests) |req| {
            _ = try lay.flatIndex(req.expert);
            if (req.dst.len != lay.stride_bytes) return error.RowSizeMismatch;
        }

        var raw_buf: [max_batch_depth]RawSpan = undefined;
        var start: usize = 0;
        while (start < requests.len) {
            const count = @min(max_batch_depth, requests.len - start);
            const chunk = requests[start .. start + count];
            for (chunk, 0..) |req, i| {
                raw_buf[i] = .{
                    .offset = try lay.rowOffset(req.expert),
                    .buf = req.dst,
                };
            }
            try self.readRawSpans(raw_buf[0..count]);
            if (self.verify_rows) {
                for (chunk) |req| {
                    try self.loaded.pack_manifest.verifyExpertRow(req.expert, req.dst);
                    self.stats.verifications += 1;
                }
            }
            self.stats.rows_read += count;
            start += count;
        }
    }

    /// Reads one expert row directly into `slab` at `slot`.
    pub fn readRowIntoSlab(self: *Reader, slab: *SlotSlab, expert: espa.ExpertId, slot: u32) !void {
        const dst = try slab.slotSlice(slot);
        try self.readRow(expert, dst);
    }

    /// Reads a batch of `(expert, slot)` transfers directly into `slab` with zero hot-path allocations.
    pub fn readBatchIntoSlab(self: *Reader, slab: *SlotSlab, items: []const SlotRead) !void {
        if (items.len == 0) return;
        const lay = self.layout();
        for (items) |it| {
            _ = try lay.flatIndex(it.expert);
            if (it.slot >= slab.slot_count) return error.SlotOutOfRange;
        }
        if (slab.stride_bytes != lay.stride_bytes) return error.RowSizeMismatch;

        var req_buf: [max_batch_depth]ReadRequest = undefined;
        var start: usize = 0;
        while (start < items.len) {
            const count = @min(max_batch_depth, items.len - start);
            for (items[start .. start + count], 0..) |it, i| {
                req_buf[i] = .{
                    .expert = it.expert,
                    .dst = try slab.slotSlice(it.slot),
                };
            }
            try self.readBatch(req_buf[0..count]);
            start += count;
        }
    }

    fn readChunkPortable(self: *Reader, chunk: []const RawSpan) !void {
        for (chunk) |sp| {
            const got = self.fd.readPositionalAll(self.io, sp.buf, sp.offset) catch return error.ReadFailed;
            if (got != sp.buf.len) return error.ShortRead;
        }
    }

    fn readChunkLinuxPread(self: *Reader, chunk: []const RawSpan) !void {
        if (comptime !is_linux) unreachable;
        for (chunk) |sp| {
            var done: usize = 0;
            while (done < sp.buf.len) {
                const off_i64 = std.math.cast(i64, sp.offset + done) orelse return error.OutOfBounds;
                const rc = sysPread(self.fd, sp.buf.ptr + done, sp.buf.len - done, off_i64);
                switch (linux.errno(rc)) {
                    .SUCCESS => {},
                    .INTR => continue,
                    else => return error.ReadFailed,
                }
                if (rc == 0) return error.ShortRead;
                if (rc > sp.buf.len - done) return error.ReadFailed;
                if (self.direct_io and rc < sp.buf.len - done and (rc & (page_align - 1)) != 0) {
                    return error.ShortRead;
                }
                done += rc;
                if (done < sp.buf.len) self.stats.short_read_retries += 1;
            }
        }
    }

    fn readChunkUring(self: *Reader, ring: *linux.IoUring, chunk: []const RawSpan) !void {
        if (comptime !is_linux) unreachable;
        const State = enum { pending, inflight, done };
        var states: [max_batch_depth]State = @splat(.pending);
        var remaining: [max_batch_depth]usize = @splat(0);
        for (chunk, 0..) |sp, i| remaining[i] = sp.buf.len;

        var done_count: usize = 0;
        var in_flight: usize = 0;
        var first_err: ?anyerror = null;
        var cqes: [max_batch_depth]linux.io_uring_cqe = undefined;

        while ((first_err == null and done_count < chunk.len) or in_flight > 0) {
            if (first_err == null) {
                var submitted: usize = 0;
                for (0..chunk.len) |i| {
                    if (in_flight + submitted >= max_batch_depth) break;
                    if (states[i] != .pending) continue;
                    const sp = chunk[i];
                    const done = sp.buf.len - remaining[i];
                    const slice = sp.buf[done..];
                    const off = sp.offset + done;
                    _ = ring.read(@intCast(i), self.fd, .{ .buffer = slice }, off) catch {
                        first_err = error.ReadFailed;
                        break;
                    };
                    states[i] = .inflight;
                    submitted += 1;
                }
                if (submitted > 0) {
                    const taken = ring.submit() catch {
                        first_err = first_err orelse error.ReadFailed;
                        break;
                    };
                    in_flight += taken;
                    if (taken < submitted) first_err = first_err orelse error.ReadFailed;
                } else if (in_flight == 0 and first_err == null) {
                    return error.ReadFailed;
                }
            }
            if (in_flight == 0) break;

            const n = ring.copy_cqes(cqes[0..], 1) catch {
                first_err = first_err orelse error.ReadFailed;
                break;
            };
            for (cqes[0..n]) |c| {
                if (in_flight == 0) {
                    first_err = first_err orelse error.ReadFailed;
                    break;
                }
                in_flight -= 1;
                if (c.user_data >= chunk.len) {
                    first_err = first_err orelse error.ReadFailed;
                    continue;
                }
                const idx: usize = @intCast(c.user_data);
                if (c.res < 0) {
                    if (c.res == -@as(i32, @backingInt(linux.E.INTR))) {
                        states[idx] = .pending;
                        continue;
                    }
                    first_err = first_err orelse error.ReadFailed;
                    states[idx] = .done;
                    continue;
                }
                if (c.res == 0) {
                    first_err = first_err orelse error.ShortRead;
                    states[idx] = .done;
                    continue;
                }
                const got: usize = @intCast(c.res);
                if (got > remaining[idx]) {
                    first_err = first_err orelse error.ReadFailed;
                    states[idx] = .done;
                    continue;
                }
                if (self.direct_io and got < remaining[idx] and (got & (page_align - 1)) != 0) {
                    first_err = first_err orelse error.ShortRead;
                    states[idx] = .done;
                    continue;
                }
                remaining[idx] -= got;
                if (remaining[idx] == 0) {
                    states[idx] = .done;
                    done_count += 1;
                } else {
                    states[idx] = .pending;
                    self.stats.short_read_retries += 1;
                }
            }
        }
        if (first_err) |err| return err;
    }
};

fn layoutsMatch(a: espa.RowLayout, b: espa.RowLayout) bool {
    if (a.num_layers != b.num_layers or a.experts_per_layer != b.experts_per_layer or
        a.format != b.format or a.base_offset != b.base_offset or
        a.tensor_count != b.tensor_count or a.payload_bytes != b.payload_bytes or
        a.stride_bytes != b.stride_bytes or a.total_bytes != b.total_bytes) return false;
    for (0..a.tensor_count) |i| {
        const sa = a.tensor_spans[i];
        const sb = b.tensor_spans[i];
        if (sa.offset != sb.offset or sa.byte_len != sb.byte_len or sa.align_bytes != sb.align_bytes) return false;
    }
    return true;
}

fn openPortable(
    allocator: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    name: []const u8,
    rank: u32,
    world: u32,
    loaded: manifest.Loaded,
    opts: OpenOptions,
) !Reader {
    const file = try dir.openFile(io, name, .{});
    errdefer file.close(io);
    const stat = try file.stat(io);
    if (stat.size < pack.header_bytes) return error.PackSizeMismatch;

    var head_raw: [pack.header_bytes]u8 align(page_align) = undefined;
    const got = try file.readPositionalAll(io, &head_raw, 0);
    if (got != pack.header_bytes) return error.ShortRead;
    const hdr = try pack.Header.parse(&head_raw, stat.size);
    if (hdr.rank != rank or hdr.world != world or !layoutsMatch(hdr.layout, loaded.pack_manifest.layout)) {
        return error.HeaderMismatch;
    }
    return .{
        .allocator = allocator,
        .io = io,
        .loaded = loaded,
        .file_size = stat.size,
        .verify_rows = opts.verify_rows,
        .direct_io = false,
        .backend = .portable,
        .fd = file,
    };
}

fn clearLinuxDirect(fd: if (is_linux) linux.fd_t else void) !void {
    if (comptime !is_linux) unreachable;
    const flags = linux.fcntl(fd, linux.F.GETFL, 0);
    if (linux.errno(flags) != .SUCCESS) return error.ReadFailed;
    const direct_flag: usize = @as(u32, @bitCast(linux.O{ .DIRECT = true }));
    if (linux.errno(linux.fcntl(fd, linux.F.SETFL, flags & ~direct_flag)) != .SUCCESS) return error.ReadFailed;
}

fn readLinuxHeader(fd: if (is_linux) linux.fd_t else void, direct: *bool, dst: []align(page_align) u8) !void {
    if (comptime !is_linux) unreachable;
    var done: usize = 0;
    while (done < dst.len) {
        const rc = sysPread(fd, dst.ptr + done, dst.len - done, @intCast(done));
        switch (linux.errno(rc)) {
            .SUCCESS => {},
            .INTR => continue,
            .INVAL => if (direct.* and done == 0) {
                try clearLinuxDirect(fd);
                direct.* = false;
                continue;
            } else return error.ReadFailed,
            else => return error.ReadFailed,
        }
        if (rc == 0) return error.ShortRead;
        if (rc > dst.len - done) return error.ReadFailed;
        done += rc;
    }
}

fn openLinux(
    allocator: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    name: []const u8,
    rank: u32,
    world: u32,
    loaded: manifest.Loaded,
    opts: OpenOptions,
) !Reader {
    if (comptime !is_linux) unreachable;
    var name_z_buf: [65]u8 = undefined;
    if (name.len >= name_z_buf.len) return error.BadHeader;
    @memcpy(name_z_buf[0..name.len], name);
    name_z_buf[name.len] = 0;
    const name_z: [:0]const u8 = name_z_buf[0..name.len :0];

    var direct = opts.prefer_direct;
    var rc = if (direct)
        linux.openat(dir.handle, name_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true }, 0)
    else
        linux.openat(dir.handle, name_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (direct and linux.errno(rc) != .SUCCESS) {
        direct = false;
        rc = linux.openat(dir.handle, name_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    }
    if (linux.errno(rc) != .SUCCESS) return error.FileNotFound;
    const fd: linux.fd_t = @intCast(rc);
    errdefer _ = linux.close(fd);

    var st: linux.Statx = undefined;
    if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &st)) != .SUCCESS) {
        return error.StatFailed;
    }
    if (st.size < pack.header_bytes) return error.PackSizeMismatch;

    var head_raw: [pack.header_bytes]u8 align(page_align) = undefined;
    try readLinuxHeader(fd, &direct, &head_raw);
    const hdr = try pack.Header.parse(&head_raw, st.size);
    if (hdr.rank != rank or hdr.world != world or !layoutsMatch(hdr.layout, loaded.pack_manifest.layout)) {
        return error.HeaderMismatch;
    }

    const ring: ?linux.IoUring = if (opts.prefer_uring)
        (linux.IoUring.init(@intCast(max_batch_depth), 0) catch null)
    else
        null;
    const backend: ReadBackend = if (ring != null) .io_uring else .pread;

    return .{
        .allocator = allocator,
        .io = io,
        .loaded = loaded,
        .file_size = st.size,
        .verify_rows = opts.verify_rows,
        .direct_io = direct,
        .backend = backend,
        .fd = fd,
        .ring = ring,
    };
}
