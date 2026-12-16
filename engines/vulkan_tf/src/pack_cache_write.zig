//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const page_size = owner.page_size;
const max_name_len = owner.max_name_len;
const FORMAT_QK4_256 = owner.FORMAT_QK4_256;
const FileHeader = owner.FileHeader;
const TensorEntry = owner.TensorEntry;
const align4K = owner.align4K;
const currentPid = owner.currentPid;
const atomicRename = owner.atomicRename;
const removeFile = owner.removeFile;
const StreamFile = owner.StreamFile;
const isDisabled = owner.isDisabled;
const computeFingerprint = owner.computeFingerprint;
const computeGgufFingerprint = owner.computeGgufFingerprint;
const cacheFilePath = owner.cacheFilePath;

pub const PendingTensor = struct {
    name: []u8,
    n: u32,
    k: u32,
    format: u32,
    data: []u8,
};

pub const Writer = struct {
    a: std.mem.Allocator,
    items: std.ArrayList(PendingTensor) = .empty,

    pub fn init(a: std.mem.Allocator) Writer {
        return .{ .a = a };
    }

    pub fn deinit(self: *Writer) void {
        for (self.items.items) |it| {
            self.a.free(it.name);
            self.a.free(it.data);
        }
        self.items.deinit(self.a);
    }

    pub fn addBytes(self: *Writer, name: []const u8, n: u32, k: u32, format: u32, data: []const u8) !void {
        if (name.len == 0 or name.len >= max_name_len) return error.NameTooLong;
        const name_copy = try self.a.dupe(u8, name);
        errdefer self.a.free(name_copy);
        const data_copy = try self.a.dupe(u8, data);
        errdefer self.a.free(data_copy);
        try self.items.append(self.a, .{
            .name = name_copy,
            .n = n,
            .k = k,
            .format = format,
            .data = data_copy,
        });
    }

    pub fn addGpuBuffer(self: *Writer, ctx: *gpu.Context, name: []const u8, n: u32, k: u32, buf: gpu.Buffer, byte_off: usize, byte_len: usize) !void {
        if (name.len == 0 or name.len >= max_name_len) return error.NameTooLong;
        const name_copy = try self.a.dupe(u8, name);
        errdefer self.a.free(name_copy);
        const data_copy = try self.a.alloc(u8, byte_len);
        errdefer self.a.free(data_copy);
        try ctx.download(buf, byte_off, data_copy);
        try self.items.append(self.a, .{
            .name = name_copy,
            .n = n,
            .k = k,
            .format = FORMAT_QK4_256,
            .data = data_copy,
        });
    }

    pub fn save(self: *const Writer, model_dir: []const u8, c: cfg_mod.ModelConfig) !void {
        if (isDisabled()) return;
        const fp = computeFingerprint(self.a, model_dir, c);
        const dst_path = try cacheFilePath(self.a, fp);
        defer self.a.free(dst_path);
        try self.saveToPath(dst_path, fp);
    }

    pub fn saveGguf(self: *const Writer, gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig) !void {
        if (isDisabled()) return;
        const fp = computeGgufFingerprint(gguf_path, file_size, c);
        const dst_path = try cacheFilePath(self.a, fp);
        defer self.a.free(dst_path);
        try self.saveToPath(dst_path, fp);
    }

    pub fn saveToPath(self: *const Writer, dst_path: []const u8, fingerprint: u64) !void {
        if (std.fs.path.dirname(dst_path)) |parent| {
            os.ensureDir(self.a, parent);
        }
        const tmp_path = try std.fmt.allocPrint(self.a, "{s}.tmp.{d}", .{ dst_path, currentPid() });
        defer self.a.free(tmp_path);

        const n_entries = self.items.items.len;
        const raw_hdr_len = @sizeOf(FileHeader) + n_entries * @sizeOf(TensorEntry);
        const data_offset = align4K(raw_hdr_len);

        const hdr_buf = try self.a.alloc(u8, data_offset);
        defer self.a.free(hdr_buf);
        @memset(hdr_buf, 0);

        var cur_data_off: usize = 0;
        for (self.items.items, 0..) |it, i| {
            var e = TensorEntry{
                .data_off = @intCast(cur_data_off),
                .byte_len = @intCast(it.data.len),
                .n = it.n,
                .k = it.k,
                .format = it.format,
            };
            @memcpy(e.name[0..it.name.len], it.name);
            const entry_off = @sizeOf(FileHeader) + i * @sizeOf(TensorEntry);
            @memcpy(hdr_buf[entry_off..][0..@sizeOf(TensorEntry)], std.mem.asBytes(&e));
            cur_data_off += align4K(it.data.len);
        }

        const hdr = FileHeader{
            .fingerprint = fingerprint,
            .num_entries = @intCast(n_entries),
            .data_offset = @intCast(data_offset),
            .data_bytes = @intCast(cur_data_off),
            .total_file_bytes = @intCast(data_offset + cur_data_off),
        };
        @memcpy(hdr_buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&hdr));

        var f = try StreamFile.create(self.a, tmp_path);
        errdefer {
            f.close();
            removeFile(self.a, tmp_path);
        }

        try f.writeAll(hdr_buf);
        const pad_zeros: [page_size]u8 = @splat(0);
        for (self.items.items) |it| {
            if (it.data.len > 0) try f.writeAll(it.data);
            const rem = align4K(it.data.len) - it.data.len;
            if (rem > 0) try f.writeAll(pad_zeros[0..rem]);
        }
        f.close();
        try atomicRename(self.a, tmp_path, dst_path);
    }
};

test "Writer.saveToPath handles non-8-byte-aligned header buffers from FixedBufferAllocator" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);

    const names = [_][]const u8{ "a.vktf", "ab.vktf" };
    const payload = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const fp: u64 = 0xCAFEBABE_12345678;

    for (names) |fname| {
        var backing: [32 * 1024]u8 align(8) = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&backing);
        const fa = fba.allocator();

        const path = try std.fs.path.join(std.testing.allocator, &.{ dir, fname });
        defer std.testing.allocator.free(path);

        var w = Writer.init(fa);
        defer w.deinit();
        try w.addBytes("layers.0.q_proj", 4, 256, FORMAT_QK4_256, &payload);
        try w.saveToPath(path, fp);

        const mapped = try os.mapFile(std.testing.allocator, path);
        defer os.unmapFile(mapped);
        const parsed = try owner.validateMapped(mapped, fp);
        try std.testing.expectEqual(@as(u32, 1), parsed.hdr.num_entries);
        try std.testing.expectEqualStrings("layers.0.q_proj", parsed.entries[0].nameSlice());
        const base: usize = @intCast(parsed.hdr.data_offset);
        try std.testing.expectEqualSlices(u8, &payload, mapped[base..][0..payload.len]);
    }
}
