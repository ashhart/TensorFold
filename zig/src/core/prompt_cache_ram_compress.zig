//! Live host-RAM compressed Snapshots adapter: wraps any rows-capable Snapshots with lossless kv_compress_lossless.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pc = @import("prompt_cache.zig");
const image = @import("rows_image.zig");
const comp = @import("prompt_cache_compress.zig");

/// Compressed host-RAM entry stored as `pc.Saved` inside `prompt_cache.Store`.
pub const CompressedEntry = struct {
    at: u32,
    payload: comp.StoredPayload,
};

pub const Stats = struct {
    saves: u64 = 0,
    compressed_saves: u64 = 0,
    literal_fallbacks: u64 = 0,
    restores: u64 = 0,
    corrupt_refusals: u64 = 0,
    raw_bytes_total: u64 = 0,
    stored_bytes_total: u64 = 0,
};

/// Wraps a rows-capable `pc.Snapshots` so kept RAM snapshots store verified lossless compressed KV bytes.
pub const CompressedSnapshots = struct {
    gpa: Allocator,
    inner: pc.Snapshots,
    dtype: comp.Dtype = .auto,
    enabled: bool = true,
    stats: Stats = .{},
    rows_vtable: pc.rows.Image = .{
        .parts = partsFn,
        .gather = gatherFn,
        .blank = blankFn,
        .scatter = scatterFn,
    },
    vtable: pc.Snapshots.VTable = .{
        .bytes = bytesFn,
        .save = saveFn,
        .restore = restoreFn,
        .drop = dropFn,
        .charged = chargedFn,
        .compressed_ram = true,
    },

    pub fn init(gpa: Allocator, inner: pc.Snapshots, dtype: comp.Dtype, enabled: bool) CompressedSnapshots {
        const on = comp.enabledFromEnv(enabled);
        var out: CompressedSnapshots = .{ .gpa = gpa, .inner = inner, .dtype = dtype, .enabled = on };
        out.initVtables();
        return out;
    }

    fn initVtables(self: *CompressedSnapshots) void {
        const iv = self.inner.vtable;
        self.rows_vtable = .{
            .parts = partsFn,
            .gather = gatherFn,
            .blank = blankFn,
            .scatter = scatterFn,
            .header = if (iv.rows) |r| r.header else null,
            .whole = if (iv.rows) |r| (if (r.whole != null) wholeFn else null) else null,
        };
        self.vtable = .{
            .bytes = bytesFn,
            .save = saveFn,
            .restore = restoreFn,
            .drop = dropFn,
            .charged = chargedFn,
            .spare = if (iv.spare != null) spareFn else null,
            .trim = if (iv.trim != null) trimFn else null,
            .reuses = if (iv.reuses != null) reusesFn else null,
            .reclaimable = if (iv.reclaimable != null) reclaimableFn else null,
            .pressure_error = iv.pressure_error,
            .rows = &self.rows_vtable,
            .compressed_ram = self.enabled,
        };
    }

    pub fn snapshots(self: *CompressedSnapshots) pc.Snapshots {
        self.vtable.rows = &self.rows_vtable;
        return .{ .ptr = self, .vtable = &self.vtable };
    }

    /// Attaches a store-owned lossless RAM compression adapter when rules and family capabilities allow it.
    pub fn attach(s: *pc.Store, dtype: comp.Dtype) Allocator.Error!bool {
        if (!s.rules.lossless_compress or s.ram_compress != null or s.family.vtable.compressed_ram) return false;
        if (s.family.vtable.rows == null or s.family.vtable.write != null or s.family.vtable.read != null) return false;
        const adapter = try s.gpa.create(CompressedSnapshots);
        adapter.* = .init(s.gpa, s.family, dtype, s.rules.lossless_compress);
        if (!adapter.enabled) {
            s.gpa.destroy(adapter);
            return false;
        }
        s.ram_compress = adapter;
        s.family = adapter.snapshots();
        return true;
    }

    /// Materializes a verified native family `pc.Saved` from a compressed RAM entry for async lane restore.
    pub fn materialize(self: *CompressedSnapshots, saved: pc.Saved) anyerror!pc.Saved {
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        const entry: *const CompressedEntry = @ptrCast(@alignCast(saved));
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(self.gpa);
        const expected = try self.partRanges(entry.at, &ranges);
        if (expected != entry.payload.raw_len) {
            self.stats.corrupt_refusals += 1;
            return error.CorruptCompressedSnapshot;
        }
        const raw = entry.payload.restoreAlloc(self.gpa) catch {
            self.stats.corrupt_refusals += 1;
            return error.CorruptCompressedSnapshot;
        };
        defer self.gpa.free(raw);
        const temp = try img.blank(self.inner.ptr, entry.at);
        errdefer self.inner.vtable.drop(self.inner.ptr, temp);
        if (ranges.items.len > 0) try img.scatter(self.inner.ptr, temp, ranges.items, raw);
        self.stats.restores += 1;
        return temp;
    }

    pub fn dropMaterialized(self: *CompressedSnapshots, inner_saved: pc.Saved) void {
        self.inner.vtable.drop(self.inner.ptr, inner_saved);
    }

    fn of(ptr: *anyopaque) *CompressedSnapshots {
        return @ptrCast(@alignCast(ptr));
    }

    fn wholeFn(_: *anyopaque, _: pc.Saved) bool {
        return true;
    }

    fn spareFn(ptr: *anyopaque) u64 {
        const self = of(ptr);
        return if (self.inner.vtable.spare) |f| f(self.inner.ptr) else 0;
    }

    fn trimFn(ptr: *anyopaque, target: u64) void {
        const self = of(ptr);
        if (self.inner.vtable.trim) |f| f(self.inner.ptr, target);
    }

    fn reusesFn(ptr: *anyopaque, at: u32) bool {
        const self = of(ptr);
        return if (self.inner.vtable.reuses) |f| f(self.inner.ptr, at) else false;
    }

    fn reclaimableFn(_: *anyopaque, _: pc.Saved) bool {
        return true;
    }

    fn bytesFn(ptr: *anyopaque, at: u32) u64 {
        const self = of(ptr);
        return self.inner.vtable.bytes(self.inner.ptr, at);
    }

    fn totalImageBytes(self: *const CompressedSnapshots, at: u32) !u64 {
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        var list: std.ArrayList(image.Part) = .empty;
        defer list.deinit(self.gpa);
        try img.parts(self.inner.ptr, at, &list, self.gpa);
        return image.imageBytes(list.items);
    }

    fn partRanges(self: *const CompressedSnapshots, at: u32, out: *std.ArrayList(image.Range)) !u64 {
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        var list: std.ArrayList(image.Part) = .empty;
        defer list.deinit(self.gpa);
        try img.parts(self.inner.ptr, at, &list, self.gpa);
        var off: u64 = 0;
        for (list.items) |p| {
            if (p.bytes > 0) try out.append(self.gpa, .{ .off = off, .len = p.bytes });
            off += p.bytes;
        }
        return off;
    }

    fn saveFn(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        const live = try self.inner.vtable.save(self.inner.ptr, owner, at);
        defer self.inner.vtable.drop(self.inner.ptr, live);
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(self.gpa);
        const total = try self.partRanges(at, &ranges);
        const raw = try self.gpa.alloc(u8, @intCast(total));
        var owns_raw = true;
        errdefer if (owns_raw) self.gpa.free(raw);
        if (ranges.items.len > 0) try img.gather(self.inner.ptr, live, ranges.items, raw);
        var payload = try comp.StoredPayload.encodeOwned(self.gpa, raw, self.dtype, self.enabled);
        owns_raw = false;
        errdefer payload.deinit(self.gpa);
        const entry = try self.gpa.create(CompressedEntry);
        entry.* = .{ .at = at, .payload = payload };
        self.stats.saves += 1;
        if (payload.compressed) self.stats.compressed_saves += 1 else self.stats.literal_fallbacks += 1;
        self.stats.raw_bytes_total += payload.raw_len;
        self.stats.stored_bytes_total += payload.storedBytes();
        return entry;
    }

    fn restoreFn(ptr: *anyopaque, owner: ?*anyopaque, saved: pc.Saved) anyerror!void {
        const self = of(ptr);
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        const entry: *const CompressedEntry = @ptrCast(@alignCast(saved));
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(self.gpa);
        const expected = try self.partRanges(entry.at, &ranges);
        if (expected != entry.payload.raw_len) {
            self.stats.corrupt_refusals += 1;
            return error.CorruptCompressedSnapshot;
        }
        const raw = entry.payload.restoreAlloc(self.gpa) catch {
            self.stats.corrupt_refusals += 1;
            return error.CorruptCompressedSnapshot;
        };
        defer self.gpa.free(raw);
        const temp = try img.blank(self.inner.ptr, entry.at);
        defer self.inner.vtable.drop(self.inner.ptr, temp);
        if (ranges.items.len > 0) try img.scatter(self.inner.ptr, temp, ranges.items, raw);
        try self.inner.vtable.restore(self.inner.ptr, owner, temp);
        self.stats.restores += 1;
    }

    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const self = of(ptr);
        const entry: *CompressedEntry = @ptrCast(@alignCast(saved));
        entry.payload.deinit(self.gpa);
        self.gpa.destroy(entry);
    }

    fn chargedFn(_: *anyopaque, saved: pc.Saved) u64 {
        const entry: *const CompressedEntry = @ptrCast(@alignCast(saved));
        return entry.payload.storedBytes();
    }

    fn partsFn(ptr: *anyopaque, at: u32, out: *std.ArrayList(image.Part), a: Allocator) anyerror!void {
        const self = of(ptr);
        const img = self.inner.vtable.rows orelse return error.RowsUnsupported;
        try img.parts(self.inner.ptr, at, out, a);
    }

    fn gatherFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, out: []u8) anyerror!void {
        const self = of(ptr);
        const entry: *const CompressedEntry = @ptrCast(@alignCast(saved));
        const raw = entry.payload.restoreAlloc(self.gpa) catch {
            self.stats.corrupt_refusals += 1;
            return error.CorruptCompressedSnapshot;
        };
        defer self.gpa.free(raw);
        var pos: usize = 0;
        for (ranges) |r| {
            const off: usize = @intCast(r.off);
            const len: usize = @intCast(r.len);
            if (off + len > raw.len or pos + len > out.len) return error.BadKeptRange;
            @memcpy(out[pos .. pos + len], raw[off .. off + len]);
            pos += len;
        }
    }

    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const self = of(ptr);
        const total = try self.totalImageBytes(at);
        const raw = try self.gpa.alloc(u8, @intCast(total));
        errdefer self.gpa.free(raw);
        @memset(raw, 0);
        const entry = try self.gpa.create(CompressedEntry);
        entry.* = .{
            .at = at,
            .payload = .{ .data = raw, .raw_len = raw.len, .raw_crc32 = comp.crc32(raw), .compressed = false, .dtype = self.dtype },
        };
        return entry;
    }

    fn scatterFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const image.Range, in: []const u8) anyerror!void {
        const self = of(ptr);
        const entry: *CompressedEntry = @ptrCast(@alignCast(saved));
        const raw = if (entry.payload.compressed) try entry.payload.restoreAlloc(self.gpa) else entry.payload.data;
        const owned_raw = entry.payload.compressed;
        errdefer if (owned_raw) self.gpa.free(raw);
        var pos: usize = 0;
        for (ranges) |r| {
            const off: usize = @intCast(r.off);
            const len: usize = @intCast(r.len);
            if (off + len > raw.len or pos + len > in.len) return error.BadKeptRange;
            @memcpy(raw[off .. off + len], in[pos .. pos + len]);
            pos += len;
        }
        if (owned_raw) {
            entry.payload.deinit(self.gpa);
            entry.payload = try comp.StoredPayload.encodeOwned(self.gpa, raw, self.dtype, self.enabled);
        } else {
            const updated = try comp.StoredPayload.encodeOwned(self.gpa, raw, self.dtype, self.enabled);
            entry.payload = updated;
        }
    }
};
