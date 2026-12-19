//! Automatic NVMe SSD Engram and N-Gram table offload policy and paged direct-IO reader.

const std = @import("std");
const cache = @import("cache.zig");
const direct_file = @import("direct_file.zig");

const Allocator = std.mem.Allocator;

/// Empty slot key sentinel in an open-addressed Engram table.
pub const empty_key: u64 = std.math.maxInt(u64);

/// Binary header magic for TensorFold paged Engram tables.
pub const table_magic = "TFENG1\x00\x00".*;

/// Current binary format version for paged Engram tables.
pub const table_version: u32 = 1;

/// Fixed serialized header size in bytes (located at offset 0 of page 0).
pub const header_bytes: usize = 32;

/// Default host safety reserve kept free before forcing Engram tables onto NVMe SSD (8 GiB).
pub const default_safety_reserve: u64 = 8 * (1024 * 1024 * 1024);

/// Residency policy override mode for Engram tables.
pub const Mode = enum(u8) {
    auto,
    resident,
    ssd_offload,
};

/// Inputs to the automatic NVMe SSD Engram offload decision.
pub const PolicyRequest = struct {
    table_bytes: u64,
    ram_headroom_bytes: u64,
    vram_headroom_bytes: u64 = 0,
    safety_reserve_bytes: u64 = default_safety_reserve,
    page_bytes: usize = cache.direct_alignment,
    mode: Mode = .auto,
};

/// Automatic residency policy output for Engram tables (desired policy, distinct from runtime handle mode).
pub const PolicyDecision = struct {
    offloaded: bool,
    direct_io: bool,
    table_bytes: u64,
    headroom_bytes: u64,
    threshold_bytes: u64,
    page_bytes: usize,
    reason: []const u8,
};

/// Decides whether an Engram table stays host-resident or automatically offloads to NVMe SSD.
pub fn decidePolicy(req: PolicyRequest) !PolicyDecision {
    if (req.page_bytes < 4096 or !std.math.isPowerOfTwo(req.page_bytes)) return error.InvalidPageSize;
    const headroom = req.ram_headroom_bytes +| req.vram_headroom_bytes;
    const threshold = req.table_bytes +| req.safety_reserve_bytes;
    if (req.table_bytes == 0) {
        return .{
            .offloaded = false,
            .direct_io = false,
            .table_bytes = 0,
            .headroom_bytes = headroom,
            .threshold_bytes = threshold,
            .page_bytes = req.page_bytes,
            .reason = "empty_table",
        };
    }
    return switch (req.mode) {
        .ssd_offload => .{
            .offloaded = true,
            .direct_io = true,
            .table_bytes = req.table_bytes,
            .headroom_bytes = headroom,
            .threshold_bytes = threshold,
            .page_bytes = req.page_bytes,
            .reason = "forced_ssd_offload",
        },
        .resident => .{
            .offloaded = false,
            .direct_io = false,
            .table_bytes = req.table_bytes,
            .headroom_bytes = headroom,
            .threshold_bytes = threshold,
            .page_bytes = req.page_bytes,
            .reason = "forced_resident",
        },
        .auto => if (headroom < threshold) .{
            .offloaded = true,
            .direct_io = true,
            .table_bytes = req.table_bytes,
            .headroom_bytes = headroom,
            .threshold_bytes = threshold,
            .page_bytes = req.page_bytes,
            .reason = "host_headroom_below_resident_threshold",
        } else .{
            .offloaded = false,
            .direct_io = false,
            .table_bytes = req.table_bytes,
            .headroom_bytes = headroom,
            .threshold_bytes = threshold,
            .page_bytes = req.page_bytes,
            .reason = "fits_in_host_headroom",
        },
    };
}

/// Key-value row inserted when building a paged Engram table image.
pub const Entry = struct {
    key: u64,
    value: []const u8,
};

/// Decoded Engram binary table header.
pub const Header = struct {
    version: u32,
    page_bytes: u32,
    slot_count: u32,
    value_bytes: u32,
    page_count: u32,

    pub fn rowBytes(self: Header) usize {
        return 8 + @as(usize, self.value_bytes);
    }

    pub fn dataOffset(self: Header) u64 {
        return @intCast(self.page_bytes);
    }

    pub fn dataBytes(self: Header) u64 {
        return @as(u64, self.page_count) * @as(u64, self.page_bytes);
    }

    pub fn crcOffset(self: Header) u64 {
        return self.dataOffset() + self.dataBytes();
    }

    pub fn totalBytes(self: Header) u64 {
        return self.crcOffset() + @as(u64, self.page_count) * 4;
    }
};

fn encodeHeader(h: Header, out: *[header_bytes]u8) void {
    @memcpy(out[0..8], &table_magic);
    std.mem.writeInt(u32, out[8..12], h.version, .little);
    std.mem.writeInt(u32, out[12..16], h.page_bytes, .little);
    std.mem.writeInt(u32, out[16..20], h.slot_count, .little);
    std.mem.writeInt(u32, out[20..24], h.value_bytes, .little);
    std.mem.writeInt(u32, out[24..28], h.page_count, .little);
    const crc = std.hash.Crc32.hash(out[0..28]);
    std.mem.writeInt(u32, out[28..32], crc, .little);
}

/// Decodes and validates a serialized Engram header and its CRC32.
pub fn parseHeader(buf: []const u8) !Header {
    if (buf.len < header_bytes) return error.TruncatedTable;
    if (!std.mem.eql(u8, buf[0..8], &table_magic)) return error.BadHeader;
    const expected_crc = std.mem.readInt(u32, buf[28..32], .little);
    if (std.hash.Crc32.hash(buf[0..28]) != expected_crc) return error.ChecksumMismatch;
    const h = Header{
        .version = std.mem.readInt(u32, buf[8..12], .little),
        .page_bytes = std.mem.readInt(u32, buf[12..16], .little),
        .slot_count = std.mem.readInt(u32, buf[16..20], .little),
        .value_bytes = std.mem.readInt(u32, buf[20..24], .little),
        .page_count = std.mem.readInt(u32, buf[24..28], .little),
    };
    if (h.version != table_version) return error.UnsupportedVersion;
    if (h.page_bytes < 4096 or !std.math.isPowerOfTwo(h.page_bytes)) return error.BadHeader;
    if (h.slot_count == 0 or h.value_bytes == 0 or h.page_count == 0) return error.BadHeader;
    const needed = std.math.mul(u64, h.slot_count, @intCast(h.rowBytes())) catch return error.BadHeader;
    const expected_pages = (needed + h.page_bytes - 1) / h.page_bytes;
    if (expected_pages != h.page_count) return error.BadHeader;
    return h;
}

/// Builds a page-aligned, per-page CRC32-verified open-addressed Engram table image.
pub fn buildTableImage(
    gpa: Allocator,
    page_bytes: u32,
    slot_count: u32,
    value_bytes: u32,
    entries: []const Entry,
) ![]u8 {
    if (page_bytes < 4096 or !std.math.isPowerOfTwo(page_bytes)) return error.InvalidPageSize;
    if (slot_count == 0 or value_bytes == 0) return error.InvalidTableShape;
    if (entries.len >= slot_count) return error.TableFull;
    const row_bytes: usize = 8 + @as(usize, value_bytes);
    const data_len_u64 = std.math.mul(u64, slot_count, @intCast(row_bytes)) catch return error.Overflow;
    const page_count_u64 = (data_len_u64 + page_bytes - 1) / page_bytes;
    const page_count = std.math.cast(u32, page_count_u64) orelse return error.Overflow;
    const header = Header{
        .version = table_version,
        .page_bytes = page_bytes,
        .slot_count = slot_count,
        .value_bytes = value_bytes,
        .page_count = page_count,
    };
    const total_len = std.math.cast(usize, header.totalBytes()) orelse return error.Overflow;
    const image = try gpa.alloc(u8, total_len);
    errdefer gpa.free(image);
    @memset(image, 0);

    encodeHeader(header, image[0..header_bytes]);
    const data_start: usize = @intCast(header.dataOffset());
    for (0..slot_count) |slot| {
        const off = data_start + slot * row_bytes;
        std.mem.writeInt(u64, image[off..][0..8], empty_key, .little);
    }

    for (entries) |entry| {
        if (entry.key == empty_key) return error.ReservedKey;
        if (entry.value.len != value_bytes) return error.ValueLengthMismatch;
        var slot: usize = @intCast(entry.key % slot_count);
        var probes: u32 = 0;
        while (probes < slot_count) : (probes += 1) {
            const off = data_start + slot * row_bytes;
            const cur = std.mem.readInt(u64, image[off..][0..8], .little);
            if (cur == empty_key or cur == entry.key) {
                std.mem.writeInt(u64, image[off..][0..8], entry.key, .little);
                @memcpy(image[off + 8 .. off + row_bytes], entry.value);
                break;
            }
            slot = (slot + 1) % slot_count;
        }
    }

    const crc_start: usize = @intCast(header.crcOffset());
    for (0..page_count) |p| {
        const p_off = data_start + p * page_bytes;
        const page_crc = std.hash.Crc32.hash(image[p_off .. p_off + page_bytes]);
        std.mem.writeInt(u32, image[crc_start + p * 4 ..][0..4], page_crc, .little);
    }
    return image;
}

/// Host-RAM resident Engram table reader used as the canonical bit-exact baseline.
pub const RamTable = struct {
    header: Header,
    image: []const u8,
    lookups: u64 = 0,
    bytes_read: u64 = 0,

    pub fn open(image: []const u8) !RamTable {
        const header = try parseHeader(image);
        if (image.len < header.totalBytes()) return error.TruncatedTable;
        const data_start: usize = @intCast(header.dataOffset());
        const crc_start: usize = @intCast(header.crcOffset());
        for (0..header.page_count) |p| {
            const p_off = data_start + p * header.page_bytes;
            const want = std.mem.readInt(u32, image[crc_start + p * 4 ..][0..4], .little);
            const got = std.hash.Crc32.hash(image[p_off .. p_off + header.page_bytes]);
            if (got != want) return error.ChecksumMismatch;
        }
        return .{ .header = header, .image = image };
    }

    /// Reads an exact row by slot index into `out_value`, returning the stored slot key.
    pub fn readRow(self: *RamTable, slot: u32, out_value: []u8) !u64 {
        if (slot >= self.header.slot_count) return error.OutOfBounds;
        if (out_value.len < self.header.value_bytes) return error.BufferTooSmall;
        const row_bytes = self.header.rowBytes();
        const off: usize = @intCast(self.header.dataOffset() + @as(u64, slot) * @as(u64, @intCast(row_bytes)));
        const key = std.mem.readInt(u64, self.image[off..][0..8], .little);
        @memcpy(out_value[0..self.header.value_bytes], self.image[off + 8 .. off + row_bytes]);
        self.bytes_read += row_bytes;
        return key;
    }

    /// Looks up `key` via open addressing and writes exact bytes into `out_value`.
    pub fn lookup(self: *RamTable, key: u64, out_value: []u8) !bool {
        if (key == empty_key) return error.ReservedKey;
        if (out_value.len < self.header.value_bytes) return error.BufferTooSmall;
        self.lookups += 1;
        var slot: u32 = @intCast(key % self.header.slot_count);
        var probes: u32 = 0;
        while (probes < self.header.slot_count) : (probes += 1) {
            const found = try self.readRow(slot, out_value);
            if (found == empty_key) return false;
            if (found == key) return true;
            slot = (slot + 1) % self.header.slot_count;
        }
        return false;
    }
};

/// Injectable positional reader for SSD page fetches, strict alignment tests, and fault injection.
pub const PageReader = struct {
    ctx: *anyopaque,
    readFn: *const fn (*anyopaque, []u8, u64) anyerror!usize,
    isDirectFn: ?*const fn (*anyopaque) bool = null,
};

const Backing = union(enum) {
    io_file: struct { io: std.Io, file: std.Io.File },
    direct: struct { io: std.Io, file: direct_file.DirectFile },
    custom: PageReader,

    fn liveDirect(self: *const Backing) bool {
        return switch (self.*) {
            .io_file => false,
            .direct => |*s| s.file.isDirect(),
            .custom => |r| if (r.isDirectFn) |f| f(r.ctx) else false,
        };
    }
};

/// File-backed paged direct-IO NVMe SSD Engram reader with double-buffered CRC staging.
pub const SsdTable = struct {
    gpa: Allocator,
    backing: Backing,
    header: Header,
    page_crcs: []u32,
    page_buf: []align(cache.direct_alignment) u8,
    staging_buf: []align(cache.direct_alignment) u8,
    cached_page: u32 = cache.none,
    direct_io: bool = false,
    lookups: u64 = 0,
    bytes_read: u64 = 0,

    pub fn open(gpa: Allocator, io: std.Io, file: std.Io.File) !SsdTable {
        var meta_backing = Backing{ .io_file = .{ .io = io, .file = file } };
        return initWithMetadata(gpa, &meta_backing, .{ .io_file = .{ .io = io, .file = file } });
    }

    /// Opens an Engram table keeping metadata reads off the O_DIRECT data handle so bypass stays active.
    pub fn openDirect(gpa: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !SsdTable {
        const meta_file = try dir.openFile(io, name, .{});
        defer meta_file.close(io);
        var meta_backing = Backing{ .io_file = .{ .io = io, .file = meta_file } };

        var df = try direct_file.DirectFile.openInDir(io, dir, name);
        errdefer df.close(io);
        return initWithMetadata(gpa, &meta_backing, .{ .direct = .{ .io = io, .file = df } });
    }

    /// Opens an Engram table over an injectable positional PageReader using aligned metadata staging.
    pub fn openWithReader(gpa: Allocator, reader: PageReader) !SsdTable {
        var backing = Backing{ .custom = reader };
        return initAlignedMetadata(gpa, &backing);
    }

    fn initWithMetadata(gpa: Allocator, meta_backing: *Backing, data_backing: Backing) !SsdTable {
        var hdr_raw: [header_bytes]u8 = undefined;
        const got_hdr = try readBacking(meta_backing, &hdr_raw, 0);
        if (got_hdr < header_bytes) return error.TruncatedTable;
        const header = try parseHeader(&hdr_raw);

        const crc_bytes_len = std.math.mul(usize, header.page_count, 4) catch return error.Overflow;
        const crc_raw = try gpa.alloc(u8, crc_bytes_len);
        defer gpa.free(crc_raw);
        const got_crc = try readBacking(meta_backing, crc_raw, header.crcOffset());
        if (got_crc < crc_bytes_len) return error.TruncatedTable;

        return finishInit(gpa, data_backing, header, crc_raw);
    }

    fn initAlignedMetadata(gpa: Allocator, backing: *Backing) !SsdTable {
        const hdr_desc = try cache.DirectIoDescriptor.plan(0, header_bytes, cache.direct_alignment);
        const hdr_buf = try gpa.alignedAlloc(u8, .fromByteUnits(cache.direct_alignment), hdr_desc.aligned_len);
        defer gpa.free(hdr_buf);
        const got_hdr = try readBacking(backing, hdr_buf, hdr_desc.aligned_offset);
        if (got_hdr < header_bytes) return error.TruncatedTable;
        const header = try parseHeader(hdr_buf[0..header_bytes]);

        const crc_bytes_len = std.math.mul(usize, header.page_count, 4) catch return error.Overflow;
        const crc_desc = try cache.DirectIoDescriptor.plan(header.crcOffset(), crc_bytes_len, cache.direct_alignment);
        const crc_buf = try gpa.alignedAlloc(u8, .fromByteUnits(cache.direct_alignment), crc_desc.aligned_len);
        defer gpa.free(crc_buf);
        const got_crc = try readBacking(backing, crc_buf, crc_desc.aligned_offset);
        if (got_crc < crc_desc.head_pad + crc_bytes_len) return error.TruncatedTable;

        return finishInit(gpa, backing.*, header, crc_buf[crc_desc.head_pad .. crc_desc.head_pad + crc_bytes_len]);
    }

    fn finishInit(gpa: Allocator, data_backing: Backing, header: Header, crc_raw: []const u8) !SsdTable {
        const page_crcs = try gpa.alloc(u32, header.page_count);
        errdefer gpa.free(page_crcs);
        for (0..header.page_count) |p| {
            page_crcs[p] = std.mem.readInt(u32, crc_raw[p * 4 ..][0..4], .little);
        }

        const page_buf = try gpa.alignedAlloc(u8, .fromByteUnits(cache.direct_alignment), header.page_bytes);
        errdefer gpa.free(page_buf);
        const staging_buf = try gpa.alignedAlloc(u8, .fromByteUnits(cache.direct_alignment), header.page_bytes);
        @memset(page_buf, 0);
        @memset(staging_buf, 0);

        return .{
            .gpa = gpa,
            .backing = data_backing,
            .header = header,
            .page_crcs = page_crcs,
            .page_buf = page_buf,
            .staging_buf = staging_buf,
            .direct_io = data_backing.liveDirect(),
        };
    }

    pub fn deinit(self: *SsdTable) void {
        if (self.backing == .direct) {
            self.backing.direct.file.close(self.backing.direct.io);
        }
        self.gpa.free(self.staging_buf);
        self.gpa.free(self.page_buf);
        self.gpa.free(self.page_crcs);
        self.* = undefined;
    }

    /// Returns whether OS cache bypass is currently active on the live data handle.
    pub fn isDirect(self: *const SsdTable) bool {
        return self.direct_io;
    }

    /// Reads an exact row by slot index across page boundaries, verifying every page CRC32.
    pub fn readRow(self: *SsdTable, slot: u32, out_value: []u8) !u64 {
        if (slot >= self.header.slot_count) return error.OutOfBounds;
        if (out_value.len < self.header.value_bytes) return error.BufferTooSmall;
        const row_bytes = self.header.rowBytes();
        const rel_start: u64 = @as(u64, slot) * @as(u64, @intCast(row_bytes));
        var key_buf: [8]u8 = undefined;
        try self.readRange(rel_start, &key_buf);
        try self.readRange(rel_start + 8, out_value[0..self.header.value_bytes]);
        return std.mem.readInt(u64, &key_buf, .little);
    }

    /// Looks up `key` on the SSD-backed Engram table with bit-exact parity against RamTable.
    pub fn lookup(self: *SsdTable, key: u64, out_value: []u8) !bool {
        if (key == empty_key) return error.ReservedKey;
        if (out_value.len < self.header.value_bytes) return error.BufferTooSmall;
        self.lookups += 1;
        var slot: u32 = @intCast(key % self.header.slot_count);
        var probes: u32 = 0;
        while (probes < self.header.slot_count) : (probes += 1) {
            const found = try self.readRow(slot, out_value);
            if (found == empty_key) return false;
            if (found == key) return true;
            slot = (slot + 1) % self.header.slot_count;
        }
        return false;
    }

    fn readRange(self: *SsdTable, rel_offset: u64, dst: []u8) !void {
        var remaining = dst.len;
        var dst_pos: usize = 0;
        var cur = rel_offset;
        const page_u64: u64 = self.header.page_bytes;
        while (remaining > 0) {
            const page_idx: u32 = @intCast(cur / page_u64);
            const in_page: usize = @intCast(cur % page_u64);
            const take = @min(remaining, @as(usize, self.header.page_bytes) - in_page);
            try self.loadPage(page_idx);
            @memcpy(dst[dst_pos .. dst_pos + take], self.page_buf[in_page .. in_page + take]);
            dst_pos += take;
            cur += take;
            remaining -= take;
        }
    }

    fn loadPage(self: *SsdTable, page_idx: u32) !void {
        if (page_idx >= self.header.page_count) return error.OutOfBounds;
        if (self.cached_page == page_idx) return;
        const file_off = self.header.dataOffset() + @as(u64, page_idx) * @as(u64, self.header.page_bytes);
        const align_bytes = @min(@as(usize, self.header.page_bytes), cache.direct_alignment);
        const desc = try cache.DirectIoDescriptor.plan(file_off, self.header.page_bytes, align_bytes);
        // Refresh applied direct_io even if reading falls back or returns an error.
        defer self.direct_io = self.backing.liveDirect();
        const got = try readBacking(&self.backing, self.staging_buf[0..desc.aligned_len], desc.aligned_offset);
        if (got < self.header.page_bytes) return error.TruncatedTable;
        const actual = std.hash.Crc32.hash(self.staging_buf[0..self.header.page_bytes]);
        if (actual != self.page_crcs[page_idx]) return error.ChecksumMismatch;
        std.mem.swap([]align(cache.direct_alignment) u8, &self.page_buf, &self.staging_buf);
        self.cached_page = page_idx;
        self.bytes_read += self.header.page_bytes;
    }

    fn readBacking(backing: *Backing, dst: []u8, offset: u64) !usize {
        return switch (backing.*) {
            .io_file => |s| s.file.readPositionalAll(s.io, dst, offset),
            .direct => |*s| s.file.readPositionalAll(s.io, dst, offset),
            .custom => |r| r.readFn(r.ctx, dst, offset),
        };
    }
};
