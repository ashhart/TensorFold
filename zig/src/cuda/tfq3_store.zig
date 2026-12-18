//! TFQ3 device ownership and current hybrid/row-TP shard loading.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const DenseWeight = @import("tfq3.zig").DenseWeight;
const MoeLayer = @import("tfq3.zig").MoeLayer;
pub const uploadTfpwLayerHybrid = @import("tfq3_tp.zig").uploadTfpwLayerHybrid;

pub const OwnedMoeLayer = struct {
    layer: MoeLayer,
    w_buf: DeviceBuffer,
    s_buf: DeviceBuffer,
    m_buf: DeviceBuffer,

    pub fn deinit(self: *OwnedMoeLayer) void {
        self.m_buf.free();
        self.s_buf.free();
        self.w_buf.free();
    }
};

pub fn uploadTables(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8) !DeviceBuffer {
    const path = try std.fs.path.join(gpa, &.{ dir, "pw_v3_tables.bin" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 10));
    defer gpa.free(bytes);
    try fmt.validateTables(bytes);
    return DeviceBuffer.fromHost(d, bytes);
}

pub fn uploadTfpwLayer(
    io: std.Io,
    d: *const Driver,
    path: []const u8,
    tables_ptr: u64,
    expect_experts: ?u32,
    expect_hidden: ?u32,
    expect_inter: ?u32,
    expect_layer: ?u32,
) !OwnedMoeLayer {
    return uploadTfpwLayerHybrid(io, d, path, tables_ptr, 0, 0, expect_experts, expect_hidden, expect_inter, expect_layer);
}

pub const TfpnStore = struct {
    gpa: std.mem.Allocator,
    tables: DeviceBuffer,
    owns_tables: bool = true,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    tensors: std.StringHashMapUnmanaged(DenseWeight) = .empty,
    bytes: usize = 0,

    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, prefix: []const u8) !TfpnStore {
        const paths = try fmt.listShards(gpa, io, dir, prefix);
        defer fmt.freePaths(gpa, paths);
        if (paths.len == 0) return error.InvalidTfq3Shard;

        const tables = try uploadTables(gpa, io, d, dir);
        var store: TfpnStore = .{ .gpa = gpa, .tables = tables, .owns_tables = true, .bytes = tables.len };
        errdefer store.deinit();
        for (paths) |path| try store.addFile(io, d, path);
        return store;
    }

    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, file: []const u8) !TfpnStore {
        const path = try std.fs.path.join(gpa, &.{ dir, file });
        defer gpa.free(path);
        const tables = try uploadTables(gpa, io, d, dir);
        var store: TfpnStore = .{ .gpa = gpa, .tables = tables, .owns_tables = true, .bytes = tables.len };
        errdefer store.deinit();
        try store.addFile(io, d, path);
        return store;
    }

    /// Loads one `TFPN` shard sharing a caller-owned `pw_v3_tables.bin` device buffer.
    pub fn loadFileWithTables(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, file: []const u8, tables_ptr: u64) !TfpnStore {
        const path = try std.fs.path.join(gpa, &.{ dir, file });
        defer gpa.free(path);
        var store: TfpnStore = .{
            .gpa = gpa,
            .tables = .{ .d = d, .ptr = tables_ptr, .len = fmt.tables_file_bytes },
            .owns_tables = false,
            .bytes = 0,
        };
        errdefer store.deinit();
        try store.addFile(io, d, path);
        return store;
    }

    pub fn addFile(store: *TfpnStore, io: std.Io, d: *const Driver, path: []const u8) !void {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer {
            @import("file_cache.zig").drop(f);
            f.close(io);
        }
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq3Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const mapped = map.memory;
        var bad_name: []const u8 = "";
        const parsed = fmt.validateTfpnNamed(mapped, &bad_name) catch |err| {
            if (err == error.MisalignedTfq3Tensor) std.log.err("TFQ3 tensor {s}: word_off must be a multiple of 4", .{bad_name});
            if (err == error.Tfq3SharedRange) std.log.err("TFQ3 tensor {s}: its words or scales overlap an earlier tensor's", .{bad_name});
            return err;
        };
        const h = parsed.header;
        const sc_slice = mapped[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const w_slice = mapped[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];
        var incoming: std.StringHashMapUnmanaged(DenseWeight) = .empty;
        defer {
            var it = incoming.keyIterator();
            while (it.next()) |key| store.gpa.free(key.*);
            incoming.deinit(store.gpa);
        }
        for (parsed.metas) |m| {
            const name = fmt.canonicalName(m.nameSlice());
            if (store.tensors.contains(name) or incoming.contains(name)) return error.DuplicateTfq3Tensor;
            const owned = try store.gpa.dupe(u8, name);
            errdefer store.gpa.free(owned);
            try incoming.put(store.gpa, owned, .{
                .words = m.word_off * 4,
                .scales = @as(u64, m.sc_off) * 2,
                .tables = store.tables.ptr,
                .n = m.r,
                .k = m.c,
                .bits = @intCast(m.b_bits),
            });
        }
        try store.buffers.ensureUnusedCapacity(store.gpa, 2);
        try store.tensors.ensureUnusedCapacity(store.gpa, incoming.count());
        const added_bytes = try std.math.add(usize, sc_slice.len, w_slice.len);
        const total_bytes = try std.math.add(usize, store.bytes, added_bytes);
        var s_buf = try DeviceBuffer.fromHost(d, sc_slice);
        errdefer s_buf.free();
        var w_buf = try DeviceBuffer.fromHost(d, w_slice);
        errdefer w_buf.free();
        // No fallible operation follows the ownership transfer.
        store.buffers.appendAssumeCapacity(s_buf);
        store.buffers.appendAssumeCapacity(w_buf);
        var it = incoming.iterator();
        while (it.next()) |entry| {
            var w = entry.value_ptr.*;
            w.words += w_buf.ptr;
            w.scales += s_buf.ptr;
            store.tensors.putAssumeCapacityNoClobber(entry.key_ptr.*, w);
        }
        incoming.clearRetainingCapacity();
        store.bytes = total_bytes;
    }

    pub fn find(store: *const TfpnStore, name: []const u8) ?DenseWeight {
        return store.tensors.get(fmt.canonicalName(name));
    }

    pub fn findChecked(store: *const TfpnStore, name: []const u8, n: usize, k: usize) !DenseWeight {
        const w = store.find(name) orelse return error.MissingTfq3Tensor;
        if (w.n != n or w.k != k) return error.Tfq3Shape;
        return w;
    }

    pub fn deinit(store: *TfpnStore) void {
        var it = store.tensors.keyIterator();
        while (it.next()) |k| store.gpa.free(k.*);
        store.tensors.deinit(store.gpa);
        for (store.buffers.items) |*b| b.free();
        store.buffers.deinit(store.gpa);
        if (store.owns_tables) store.tables.free();
    }
};
