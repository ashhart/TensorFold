//! TFQ dense checkpoint storage and named activation-group validation.
const std = @import("std");
const tfq6 = @import("tfq3_format.zig").tfq6;
const Driver = @import("driver.zig").Driver;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const DenseWeight = @import("tfq6.zig").DenseWeight;

pub const Tfp6Store = struct {
    gpa: std.mem.Allocator,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    tensors: std.StringHashMapUnmanaged(DenseWeight) = .empty,
    bytes: usize = 0,

    pub fn loadFile(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, path: []const u8) !Tfp6Store {
        var store: Tfp6Store = .{ .gpa = gpa };
        errdefer store.deinit();
        try store.addFile(io, d, path);
        return store;
    }

    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8) !Tfp6Store {
        var names: std.ArrayList([]u8) = .empty;
        defer {
            for (names.items) |n| gpa.free(n);
            names.deinit(gpa);
        }
        var dir_h = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer dir_h.close(io);
        var it = dir_h.iterate();
        while (try it.next(io)) |ent| {
            if (!std.mem.endsWith(u8, ent.name, ".tffp6") or std.mem.startsWith(u8, ent.name, "moe_L")) continue;
            try names.append(gpa, try gpa.dupe(u8, ent.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn less(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.less);
        var store: Tfp6Store = .{ .gpa = gpa };
        errdefer store.deinit();
        for (names.items) |name| {
            const path = try std.fs.path.join(gpa, &.{ dir, name });
            defer gpa.free(path);
            try store.addFile(io, d, path);
        }
        return store;
    }

    pub fn addFile(store: *Tfp6Store, io: std.Io, d: *const Driver, path: []const u8) !void {
        const info = try std.Io.Dir.cwd().statFile(io, path, .{});
        if (info.kind != .file or info.size == 0) return error.InvalidTfq6Shard;
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer {
            @import("file_cache.zig").drop(f);
            f.close(io);
        }
        const len: usize = std.math.cast(usize, (try f.stat(io)).size) orelse return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try tfq6.validateTfp6Shard(map.memory);
        try @import("tfq6_flags.zig").validateDenseMetas(path, parsed.metas);
        const h = parsed.header;
        const sc_slice = map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const su_sv_slice = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
        const w_slice = map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];

        // the buffers are this call's to free until store.buffers takes them; after that store.deinit frees them
        var stored = false;
        var d_sc = try DeviceBuffer.fromHost(d, sc_slice);
        errdefer if (!stored) d_sc.free();
        var d_susv: ?DeviceBuffer = if (su_sv_slice.len > 0) try DeviceBuffer.fromHost(d, su_sv_slice) else null;
        errdefer if (!stored) if (d_susv) |*b| b.free();
        var d_w = try DeviceBuffer.fromHost(d, w_slice);
        errdefer if (!stored) d_w.free();

        var rb_host: std.ArrayList(u8) = .empty;
        defer rb_host.deinit(store.gpa);
        const rb_offs = try store.gpa.alloc(struct { r_off: usize, o_off: usize }, parsed.metas.len);
        defer store.gpa.free(rb_offs);
        for (parsed.metas, 0..) |*m, mi| {
            if (parsed.rowblkMeta(m)) |rm| {
                const r_off = rb_host.items.len;
                try rb_host.appendSlice(store.gpa, rm.rates);
                try rb_host.appendNTimes(store.gpa, 0, (8 - (rb_host.items.len & 7)) & 7);
                const o_off = rb_host.items.len;
                try rb_host.appendSlice(store.gpa, std.mem.sliceAsBytes(rm.word_offs));
                rb_offs[mi] = .{ .r_off = r_off, .o_off = o_off };
            } else rb_offs[mi] = .{ .r_off = 0, .o_off = 0 };
        }
        var d_rb: ?DeviceBuffer = if (rb_host.items.len > 0) try DeviceBuffer.fromHost(d, rb_host.items) else null;
        errdefer if (!stored) if (d_rb) |*b| b.free();

        const sc_ptr = d_sc.ptr;
        const susv_ptr: u64 = if (d_susv) |b| b.ptr else 0;
        const w_ptr = d_w.ptr;
        const rb_ptr: u64 = if (d_rb) |b| b.ptr else 0;
        const add_b = d_sc.len + (if (d_susv) |b| b.len else 0) + d_w.len + (if (d_rb) |b| b.len else 0);
        try store.buffers.ensureUnusedCapacity(store.gpa, 4);
        store.buffers.appendAssumeCapacity(d_sc);
        if (d_susv) |b| store.buffers.appendAssumeCapacity(b);
        store.buffers.appendAssumeCapacity(d_w);
        if (d_rb) |b| store.buffers.appendAssumeCapacity(b);
        stored = true;
        store.bytes += add_b;

        for (parsed.metas, 0..) |*m, mi| {
            const key = try store.gpa.dupe(u8, m.nameSlice());
            errdefer store.gpa.free(key);
            const dw: DenseWeight = .{
                .words = w_ptr + m.word_off * 4,
                .scales = sc_ptr + @as(u64, m.sc_off) * 2,
                .su = if (m.hasSu()) susv_ptr + @as(u64, m.su_off) * 2 else 0,
                .sv = if (m.hasSv()) susv_ptr + @as(u64, m.sv_off) * 2 else 0,
                .rowblk_rates = if (m.isMixed()) rb_ptr + rb_offs[mi].r_off else 0,
                .rowblk_word_offs = if (m.isMixed()) rb_ptr + rb_offs[mi].o_off else 0,
                .n = m.r,
                .k = m.c,
                .orig_n = m.origR(),
                .orig_k = m.origC(),
                .rate_x2 = @intCast(m.rate_x2),
                .flags = m.flags,
                .name = m.name,
            };
            const gop = try store.tensors.getOrPut(store.gpa, key);
            // a later shard must not silently replace an earlier shard's tensor
            if (gop.found_existing) return error.DuplicateTfq6Tensor;
            gop.key_ptr.* = key;
            gop.value_ptr.* = dw;
        }
    }

    pub fn get(store: *const Tfp6Store, name: []const u8) ?DenseWeight {
        return store.tensors.get(name);
    }
    pub fn free(store: *Tfp6Store) void {
        store.deinit();
    }
    pub fn deinit(store: *Tfp6Store) void {
        var it = store.tensors.keyIterator();
        while (it.next()) |kp| store.gpa.free(kp.*);
        store.tensors.deinit(store.gpa);
        for (store.buffers.items) |*b| b.free();
        store.buffers.deinit(store.gpa);
        store.* = undefined;
    }
};
