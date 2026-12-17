//! Host unit tests for NVMe SSD Engram offload, strict direct IO, atomic staging, and OOM.

const std = @import("std");
const cache = @import("cache.zig");
const engram_ssd = @import("engram_ssd.zig");

const gib: u64 = 1024 * 1024 * 1024;

test "engram ssd policy: auto-offloads on 96GB M3 Ultra and 128GB DGX Spark headroom" {
    const m3_ultra = try engram_ssd.decidePolicy(.{
        .table_bytes = 18 * gib,
        .ram_headroom_bytes = 10 * gib,
        .vram_headroom_bytes = 0,
    });
    try std.testing.expect(m3_ultra.offloaded);
    try std.testing.expect(m3_ultra.direct_io);
    try std.testing.expectEqualStrings("host_headroom_below_resident_threshold", m3_ultra.reason);

    const dgx_spark = try engram_ssd.decidePolicy(.{
        .table_bytes = 24 * gib,
        .ram_headroom_bytes = 14 * gib,
        .vram_headroom_bytes = 2 * gib,
    });
    try std.testing.expect(dgx_spark.offloaded);

    const generous = try engram_ssd.decidePolicy(.{
        .table_bytes = 16 * gib,
        .ram_headroom_bytes = 40 * gib,
        .vram_headroom_bytes = 8 * gib,
    });
    try std.testing.expect(!generous.offloaded);
    try std.testing.expectEqualStrings("fits_in_host_headroom", generous.reason);
}

test "engram ssd table: bit-exact RAM vs DirectFile SSD lookup parity across page boundaries" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const value_bytes: u32 = 63;
    const slot_count: u32 = 160;
    const entry_count: usize = 96;
    var values: [entry_count][value_bytes]u8 = undefined;
    var entries: [entry_count]engram_ssd.Entry = undefined;
    for (0..entry_count) |i| {
        const key: u64 = if (i % 7 == 0) @as(u64, i / 7) * slot_count + 5 else (@as(u64, i) *% 2654435761) + 11;
        for (0..value_bytes) |j| {
            values[i][j] = @truncate((i *% 53) ^ (j *% 19) ^ 0x3C);
        }
        entries[i] = .{ .key = key, .value = &values[i] };
    }

    const image = try engram_ssd.buildTableImage(gpa, 4096, slot_count, value_bytes, &entries);
    defer gpa.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.tfe", .data = image });

    var ram = try engram_ssd.RamTable.open(image);
    var ssd = try engram_ssd.SsdTable.openDirect(gpa, io, tmp.dir, "engram.tfe");
    defer ssd.deinit();
    try std.testing.expect(ssd.header.page_count >= 3);

    var ram_out: [value_bytes]u8 = undefined;
    var ssd_out: [value_bytes]u8 = undefined;
    for (entries) |entry| {
        @memset(&ram_out, 0);
        @memset(&ssd_out, 0);
        try std.testing.expect(try ram.lookup(entry.key, &ram_out));
        try std.testing.expect(try ssd.lookup(entry.key, &ssd_out));
        try std.testing.expectEqualSlices(u8, entry.value, &ram_out);
        try std.testing.expectEqualSlices(u8, &ram_out, &ssd_out);
    }

    for ([_]u64{ 1, 2, 3, 999_999_999 }) |miss_key| {
        try std.testing.expect(!(try ram.lookup(miss_key, &ram_out)));
        try std.testing.expect(!(try ssd.lookup(miss_key, &ssd_out)));
    }
}

test "engram ssd table: R01-1 strict aligned direct-IO backend retains bypass and fallback updates truthfully" {
    const gpa = std.testing.allocator;
    const val0 = "strict-aligned-engram-value-0001".*;
    const val1 = "strict-aligned-engram-value-0002".*;
    const entries = [_]engram_ssd.Entry{
        .{ .key = 1, .value = &val0 },
        .{ .key = 130, .value = &val1 },
    };
    const image = try engram_ssd.buildTableImage(gpa, 4096, 160, val0.len, &entries);
    defer gpa.free(image);

    const StrictReader = struct {
        data: []const u8,
        direct: bool = true,
        drop_direct_on_data_read: bool = false,
        reads: u32 = 0,

        fn read(ctx: *anyopaque, dst: []u8, offset: u64) anyerror!usize {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.reads += 1;
            const req_align = @min(@as(usize, 4096), cache.direct_alignment);
            if (offset % req_align != 0 or dst.len % req_align != 0 or !std.mem.isAligned(@intFromPtr(dst.ptr), req_align)) {
                return error.UnalignedIo;
            }
            if (self.drop_direct_on_data_read and offset == 4096) self.direct = false;
            const start: usize = @intCast(offset);
            const avail = self.data.len -| start;
            const n = @min(dst.len, avail);
            @memcpy(dst[0..n], self.data[start .. start + n]);
            return n;
        }

        fn isDirect(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.direct;
        }
    };

    var strict = StrictReader{ .data = image };
    var ssd = try engram_ssd.SsdTable.openWithReader(gpa, .{
        .ctx = &strict,
        .readFn = StrictReader.read,
        .isDirectFn = StrictReader.isDirect,
    });
    defer ssd.deinit();
    try std.testing.expect(ssd.isDirect());

    var out: [val0.len]u8 = undefined;
    try std.testing.expect(try ssd.lookup(1, &out));
    try std.testing.expectEqualSlices(u8, &val0, &out);
    try std.testing.expect(try ssd.lookup(130, &out));
    try std.testing.expectEqualSlices(u8, &val1, &out);
    try std.testing.expect(ssd.isDirect());
    try std.testing.expect(strict.reads >= 4);

    // Buffered fallback during a data page read must immediately flip ssd.isDirect() to false.
    var fallback = StrictReader{ .data = image, .drop_direct_on_data_read = true };
    var fb_ssd = try engram_ssd.SsdTable.openWithReader(gpa, .{
        .ctx = &fallback,
        .readFn = StrictReader.read,
        .isDirectFn = StrictReader.isDirect,
    });
    defer fb_ssd.deinit();
    try std.testing.expect(fb_ssd.isDirect());
    try std.testing.expect(try fb_ssd.lookup(1, &out));
    try std.testing.expect(!fb_ssd.isDirect());
}

test "engram ssd table: T01-2 failed replacement read never corrupts cached page identity or bytes" {
    const gpa = std.testing.allocator;
    const value_bytes: u32 = 64;
    const slot_count: u32 = 140;
    const val0 = "page-zero-canonical-payload-bytes-0123456789abcdef0123456789abcd".*;
    const val_far = "page-two-canonical-payload-bytes-fedcba9876543210fedcba987654321".*;
    const entries = [_]engram_ssd.Entry{
        .{ .key = 0, .value = &val0 },
        .{ .key = 130, .value = &val_far },
    };
    const image = try engram_ssd.buildTableImage(gpa, 4096, slot_count, value_bytes, &entries);
    defer gpa.free(image);

    const FaultReader = struct {
        data: []const u8,
        fail_offset: u64 = std.math.maxInt(u64),
        short_offset: u64 = std.math.maxInt(u64),

        fn read(ctx: *anyopaque, dst: []u8, offset: u64) anyerror!usize {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (offset == self.fail_offset) {
                @memset(dst, 0xDE);
                return error.ReadFailed;
            }
            if (offset == self.short_offset) {
                @memset(dst, 0xAD);
                return 128;
            }
            const start: usize = @intCast(offset);
            const avail = self.data.len -| start;
            const n = @min(dst.len, avail);
            @memcpy(dst[0..n], self.data[start .. start + n]);
            return n;
        }
    };

    var fr = FaultReader{ .data = image };
    var ssd = try engram_ssd.SsdTable.openWithReader(gpa, .{ .ctx = &fr, .readFn = FaultReader.read });
    defer ssd.deinit();

    var out: [value_bytes]u8 = undefined;
    try std.testing.expect(try ssd.lookup(0, &out));
    try std.testing.expectEqualSlices(u8, &val0, &out);

    fr.fail_offset = ssd.header.dataOffset() + 2 * 4096;
    try std.testing.expectError(error.ReadFailed, ssd.lookup(130, &out));
    @memset(&out, 0);
    try std.testing.expect(try ssd.lookup(0, &out));
    try std.testing.expectEqualSlices(u8, &val0, &out);

    fr.fail_offset = std.math.maxInt(u64);
    fr.short_offset = ssd.header.dataOffset() + 2 * 4096;
    try std.testing.expectError(error.TruncatedTable, ssd.lookup(130, &out));
    @memset(&out, 0);
    try std.testing.expect(try ssd.lookup(0, &out));
    try std.testing.expectEqualSlices(u8, &val0, &out);

    fr.short_offset = std.math.maxInt(u64);
    try std.testing.expect(try ssd.lookup(130, &out));
    try std.testing.expectEqualSlices(u8, &val_far, &out);
}

test "engram ssd table: planted bit-flip corruption, bounds controls, and complete builder+open OOM sweeps" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const val = "exact-engram-payload-bytes-01234".*;
    const entries = [_]engram_ssd.Entry{.{ .key = 42, .value = &val }};

    var b_fail: usize = 0;
    var b_failures: usize = 0;
    var b_ok = false;
    while (b_fail < 8) : (b_fail += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = b_fail, .resize_fail_index = 0 });
        if (engram_ssd.buildTableImage(failing.allocator(), 4096, 64, val.len, &entries)) |img| {
            failing.allocator().free(img);
            b_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            b_failures += 1;
        }
    }
    try std.testing.expect(b_failures > 0 and b_ok);

    const image = try engram_ssd.buildTableImage(gpa, 4096, 64, val.len, &entries);
    defer gpa.free(image);

    const corrupt = try gpa.dupe(u8, image);
    defer gpa.free(corrupt);
    corrupt[4096 + 17] ^= 0x04;
    try std.testing.expectError(error.ChecksumMismatch, engram_ssd.RamTable.open(corrupt));

    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt.tfe", .data = corrupt });
    const cfile = try tmp.dir.openFile(io, "corrupt.tfe", .{});
    defer cfile.close(io);
    var c_ssd = try engram_ssd.SsdTable.open(gpa, io, cfile);
    defer c_ssd.deinit();

    var out: [val.len]u8 = undefined;
    try std.testing.expectError(error.ChecksumMismatch, c_ssd.lookup(42, &out));
    try std.testing.expectError(error.OutOfBounds, c_ssd.readRow(64, &out));
    try std.testing.expectError(error.BufferTooSmall, c_ssd.readRow(0, out[0..4]));
    try std.testing.expectError(error.ReservedKey, c_ssd.lookup(engram_ssd.empty_key, &out));

    try tmp.dir.writeFile(io, .{ .sub_path = "oom.tfe", .data = image });
    const ofile = try tmp.dir.openFile(io, "oom.tfe", .{});
    defer ofile.close(io);

    var fail_idx: usize = 0;
    var o_failures: usize = 0;
    var o_ok = false;
    while (fail_idx < 12) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        if (engram_ssd.SsdTable.open(failing.allocator(), io, ofile)) |*t| {
            var owned = t.*;
            owned.deinit();
            o_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            o_failures += 1;
        }
    }
    try std.testing.expect(o_failures >= 4 and o_ok);
}
