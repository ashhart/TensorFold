//! CUDA `TFP5` v5 dense shard store (uniform and `FLAG_PER_ROWBLK_RATE` mixed tensors) on device memory.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq5 = fmt.tfq5;
const driver = @import("driver.zig");
const memory = @import("memory.zig");
const base = @import("tfq5.zig");

const Driver = driver.Driver;
const DeviceBuffer = memory.DeviceBuffer;

/// Collection of `TFP5` v5 dense shards uploaded to device memory (uniform and `FLAG_PER_ROWBLK_RATE` mixed).
pub const Tfp5Store = struct {
    gpa: std.mem.Allocator,
    tables: base.UploadedTables,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    tensors: std.StringHashMapUnmanaged(base.DenseWeight) = .empty,
    bytes: usize = 0,

    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, file: []const u8) !Tfp5Store {
        const path = try std.fs.path.join(gpa, &.{ dir, file });
        defer gpa.free(path);
        const tables = try base.uploadTables(gpa, io, d, dir);
        var store: Tfp5Store = .{ .gpa = gpa, .tables = tables, .bytes = tables.buf.len };
        errdefer store.deinit();
        try store.addFile(io, d, path);
        return store;
    }

    /// Loads `pw_v5_tables.bin` and every non-MoE `.tffp5` shard in `dir` (sorted deterministically).
    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8) !Tfp5Store {
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |n| gpa.free(n);
            names.deinit(gpa);
        }
        var dir_h = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer dir_h.close(io);
        var it = dir_h.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".tffp5")) continue;
            if (std.mem.startsWith(u8, ent.name, "moe_L")) continue;
            try names.append(gpa, try gpa.dupe(u8, ent.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn less(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.less);
        const tables = try base.uploadTables(gpa, io, d, dir);
        var store: Tfp5Store = .{ .gpa = gpa, .tables = tables, .bytes = tables.buf.len };
        errdefer store.deinit();
        for (names.items) |name| {
            const path = try std.fs.path.join(gpa, &.{ dir, name });
            defer gpa.free(path);
            try store.addFile(io, d, path);
        }
        return store;
    }

    pub fn addFile(store: *Tfp5Store, io: std.Io, d: *const Driver, path: []const u8) !void {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer {
            @import("file_cache.zig").drop(f);
            f.close(io);
        }
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try tfq5.validateTfp5Shard(map.memory);
        const h = parsed.header;
        const sc_slice = map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const su_sv_slice = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
        const w_slice = map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];

        var d_sc = try DeviceBuffer.fromHost(d, sc_slice);
        errdefer d_sc.free();
        var d_susv: ?DeviceBuffer = if (su_sv_slice.len > 0) try DeviceBuffer.fromHost(d, su_sv_slice) else null;
        errdefer if (d_susv) |*b| b.free();
        var d_w = try DeviceBuffer.fromHost(d, w_slice);
        errdefer d_w.free();

        var rb_host: std.ArrayList(u8) = .empty;
        defer rb_host.deinit(store.gpa);
        const rb_offsets = try store.gpa.alloc(struct { r_off: usize, o_off: usize }, parsed.metas.len);
        defer store.gpa.free(rb_offsets);
        for (parsed.metas, 0..) |*m, mi| {
            if (parsed.rowblkMeta(m)) |rm| {
                const r_off = rb_host.items.len;
                try rb_host.appendSlice(store.gpa, rm.rates);
                const pad = (8 - (rb_host.items.len & 7)) & 7;
                try rb_host.appendNTimes(store.gpa, 0, pad);
                const o_off = rb_host.items.len;
                try rb_host.appendSlice(store.gpa, std.mem.sliceAsBytes(rm.word_offs));
                rb_offsets[mi] = .{ .r_off = r_off, .o_off = o_off };
            } else {
                rb_offsets[mi] = .{ .r_off = 0, .o_off = 0 };
            }
        }
        var d_rb: ?DeviceBuffer = if (rb_host.items.len > 0) try DeviceBuffer.fromHost(d, rb_host.items) else null;
        errdefer if (d_rb) |*b| b.free();

        const susv_ptr: u64 = if (d_susv) |b| b.ptr else 0;
        const rb_ptr: u64 = if (d_rb) |b| b.ptr else 0;
        for (parsed.metas, 0..) |m, mi| {
            const name = fmt.canonicalName(m.nameSlice());
            if (store.tensors.contains(name)) return error.DuplicateTfq5Tensor;
            const owned = try store.gpa.dupe(u8, name);
            errdefer store.gpa.free(owned);
            try store.tensors.put(store.gpa, owned, .{
                .words = d_w.ptr + m.word_off * 4,
                .scales = d_sc.ptr + @as(u64, m.sc_off) * 2,
                .lut_fp16 = store.tables.lutFp16Ptr(),
                .lut_e4m3 = store.tables.lutE4m3Ptr(),
                .su = if (m.hasSu()) susv_ptr + @as(u64, m.su_off) * 2 else 0,
                .sv = if (m.hasSv()) susv_ptr + @as(u64, m.sv_off) * 2 else 0,
                .rowblk_rates = if (m.isMixed()) rb_ptr + rb_offsets[mi].r_off else 0,
                .rowblk_word_offs = if (m.isMixed()) rb_ptr + rb_offsets[mi].o_off else 0,
                .n = m.r,
                .k = m.c,
                .rate_x2 = @intCast(m.rate_x2),
            });
        }
        try store.buffers.append(store.gpa, d_sc);
        if (d_susv) |b| try store.buffers.append(store.gpa, b);
        try store.buffers.append(store.gpa, d_w);
        if (d_rb) |b| try store.buffers.append(store.gpa, b);
        store.bytes += sc_slice.len + su_sv_slice.len + w_slice.len + rb_host.items.len;
    }

    pub fn get(store: *const Tfp5Store, name: []const u8) ?base.DenseWeight {
        return store.tensors.get(fmt.canonicalName(name));
    }

    pub fn findChecked(store: *const Tfp5Store, name: []const u8, n: u32, k: u32) !base.DenseWeight {
        const w = store.get(name) orelse return error.MissingTfq5Tensor;
        if (w.n != n or w.k != k) return error.InvalidTfq5Geometry;
        return w;
    }

    pub fn deinit(store: *Tfp5Store) void {
        var it = store.tensors.keyIterator();
        while (it.next()) |key| store.gpa.free(key.*);
        store.tensors.deinit(store.gpa);
        for (store.buffers.items) |*b| b.free();
        store.buffers.deinit(store.gpa);
        store.tables.deinit();
        store.* = undefined;
    }
};
