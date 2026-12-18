//! Per-layer immutable attention descriptors and cache pointer tables split out of attention.zig.
const std = @import("std");
const mtl = @import("metal");
const Ref = @import("projection.zig").Ref;
const attn = @import("attention.zig");
const planning = attn.planning;
const Plan = attn.Plan;
const Cache = attn.Cache;
const CachePtrs = attn.CachePtrs;
const PagedPtrs = attn.PagedPtrs;
const Limits = attn.Limits;
const BindingField = attn.BindingField;
const validLimits = attn.validLimits;
const pageCount = attn.pageCount;
const views = @import("attention_views.zig");
const spanAligned = views.spanAligned;
const disjoint = views.disjoint;
const fingerprint = views.fingerprint;
const cacheBytes = views.cacheBytes;

pub const Binding = struct {
    buffers: [3]mtl.Buffer,
    limits: Limits,
    uploaded: ?[32]u8 = null,
    streams: u32 = 0,
    pointers: [planning.max_streams]CachePtrs = @splat(.{ .keys = 0, .values = 0 }),
    paged: bool = false,
    strides: [planning.max_streams][2]u32 = @splat(.{ 0, 0 }),
    kept: ?u32 = null,
    pub fn init(device: mtl.Device, limits: Limits) !Binding {
        try validLimits(limits);
        var buffers: [3]mtl.Buffer = undefined;
        var made: usize = 0;
        errdefer for (buffers[0..made]) |buffer| buffer.deinit();
        for ([_]usize{ (planning.global_words + planning.max_streams * planning.stream_words) * 4, planning.max_streams * @sizeOf(PagedPtrs), limits.rows * 16 }, &buffers) |allocation_bytes, *buffer| {
            buffer.* = try device.buffer(allocation_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            made += 1;
        }
        return .{ .buffers = buffers, .limits = limits };
    }
    pub fn deinit(b: *Binding) void {
        for (b.buffers) |buffer| buffer.deinit();
    }
    pub fn get(b: *const Binding, field: BindingField) Ref {
        return .{ .buffer = b.buffers[@backingInt(field)] };
    }
    pub const Staged = struct {
        meta: @FieldType(Plan, "meta"),
        cache_ptrs: [planning.max_streams]CachePtrs,
        paged_ptrs: [planning.max_streams]PagedPtrs,
        paged: bool,
    };

    /// Computes meta and cache tables and updates host state without overwriting live GPU buffers (for blit staging).
    pub fn prepareStage(b: *Binding, plan: Plan, caches: []const Cache) !Staged {
        if (plan.rows > b.limits.rows or plan.streams > b.limits.streams or caches.len != plan.streams or !plan.geometry.sameShape(b.limits.geometry)) return error.AttentionLimits;
        var out: Staged = .{ .meta = plan.meta, .cache_ptrs = @splat(.{ .keys = 0, .values = 0 }), .paged_ptrs = @splat(.{ .keys = 0, .values = 0, .table = 0, .page_bytes = 0 }), .paged = caches.len > 0 and caches[0].pages != null };
        for (caches, 0..) |cache, i| {
            const at = 8 + i * 12;
            const start: u32 = @intCast(out.meta[at + 4]);
            const rows: u32 = @intCast(out.meta[at + 2]);
            if (cache.capacity == 0 or cache.capacity > std.math.maxInt(i32) / b.limits.geometry.dim or @as(u64, start) + rows > cache.capacity) return error.AttentionCapacity;
            if ((cache.pages != null) != out.paged) return error.AttentionMixedPages;
            if (cache.pages) |p| {
                try spanAligned(p.table, pageCount(cache.capacity) * 4, 4);
                if (cache.key_stride != 0 or cache.value_stride != 0 or p.page_bytes % 16 != 0) return error.AttentionCacheStride;
                out.cache_ptrs[i] = .{ .keys = cache.keys.buffer.gpuAddress() + cache.keys.offset, .values = cache.values.buffer.gpuAddress() + cache.values.offset };
                out.paged_ptrs[i] = .{ .keys = out.cache_ptrs[i].keys, .values = out.cache_ptrs[i].values, .table = p.table.buffer.gpuAddress() + p.table.offset, .page_bytes = p.page_bytes };
                out.meta[at + 7] = @intCast(cache.capacity * b.limits.geometry.dim);
                out.meta[at + 8] = @intCast(cache.capacity * b.limits.geometry.dim);
                continue;
            }
            const ks = if (cache.key_stride == 0) cache.capacity * b.limits.geometry.dim else cache.key_stride;
            const vs = if (cache.value_stride == 0) cache.capacity * b.limits.geometry.dim else cache.value_stride;
            if (ks < @as(u64, cache.capacity) * b.limits.geometry.dim or vs < @as(u64, cache.capacity) * b.limits.geometry.dim or ks > std.math.maxInt(i32) or vs > std.math.maxInt(i32)) return error.AttentionCacheStride;
            try spanAligned(cache.keys, cacheBytes(cache, true, b.limits.geometry), 16);
            try spanAligned(cache.values, cacheBytes(cache, false, b.limits.geometry), 16);
            try disjoint(cache.keys, cacheBytes(cache, true, b.limits.geometry), cache.values, cacheBytes(cache, false, b.limits.geometry));
            for (caches[0..i]) |prior| {
                for ([_]bool{ true, false }) |key| for ([_]bool{ true, false }) |prior_key| try disjoint(if (key) cache.keys else cache.values, cacheBytes(cache, key, b.limits.geometry), if (prior_key) prior.keys else prior.values, cacheBytes(prior, prior_key, b.limits.geometry));
            }
            out.cache_ptrs[i] = .{ .keys = cache.keys.buffer.gpuAddress() + cache.keys.offset, .values = cache.values.buffer.gpuAddress() + cache.values.offset };
            out.meta[at + 7] = @intCast(ks);
            out.meta[at + 8] = @intCast(vs);
        }
        b.uploaded = fingerprint(plan);
        b.streams = plan.streams;
        b.pointers = out.cache_ptrs;
        b.paged = out.paged;
        for (caches, 0..) |_, i| b.strides[i] = .{ @intCast(out.meta[8 + i * 12 + 7]), @intCast(out.meta[8 + i * 12 + 8]) };
        b.kept = null;
        return out;
    }

    pub fn upload(b: *Binding, plan: Plan, caches: []const Cache) !void {
        const staged = try b.prepareStage(plan, caches);
        if (staged.paged) @memcpy(b.get(.caches).buffer.slice(PagedPtrs, planning.max_streams), &staged.paged_ptrs) else @memcpy(b.get(.caches).buffer.slice(CachePtrs, planning.max_streams), &staged.cache_ptrs);
        @memcpy(b.get(.meta).buffer.slice(i32, staged.meta.len), &staged.meta);
    }
    pub fn check(b: *const Binding, plan: Plan, caches: []const Cache) !void {
        const uploaded = b.uploaded orelse return error.AttentionNotUploaded;
        if (!std.mem.eql(u8, &uploaded, &fingerprint(plan))) return error.AttentionNotUploaded;
        try b.checkCaches(caches);
        for (caches, 0..) |cache, i| {
            const at = 8 + i * 12;
            if (@as(u64, @intCast(plan.meta[at + 4])) + @as(u32, @intCast(plan.meta[at + 2])) > cache.capacity) return error.AttentionCapacity;
        }
    }
    pub fn checkCaches(b: *const Binding, caches: []const Cache) !void {
        if (b.uploaded == null or caches.len != b.streams) return error.AttentionNotUploaded;
        for (caches, 0..) |cache, i| {
            if ((cache.pages != null) != b.paged) return error.AttentionNotUploaded;
            if (cache.pages != null) {
                if (cache.keys.buffer.gpuAddress() + cache.keys.offset != b.pointers[i].keys or cache.values.buffer.gpuAddress() + cache.values.offset != b.pointers[i].values) return error.AttentionNotUploaded;
                continue;
            }
            if (cache.capacity == 0 or cache.capacity > std.math.maxInt(i32) / b.limits.geometry.dim or cache.keys.buffer.gpuAddress() + cache.keys.offset != b.pointers[i].keys or cache.values.buffer.gpuAddress() + cache.values.offset != b.pointers[i].values) return error.AttentionNotUploaded;
            const ks = if (cache.key_stride == 0) cache.capacity * b.limits.geometry.dim else cache.key_stride;
            const vs = if (cache.value_stride == 0) cache.capacity * b.limits.geometry.dim else cache.value_stride;
            if (ks != b.strides[i][0] or vs != b.strides[i][1]) return error.AttentionNotUploaded;
        }
    }
    pub fn admitDeviceKeep(b: *Binding, plan: Plan, caches: []const Cache, dispatch_rows: u32) !void {
        try b.check(plan, caches);
        if (dispatch_rows == 0 or dispatch_rows > plan.rows or dispatch_rows > b.limits.rows) return error.AttentionKeep;
        b.kept = dispatch_rows;
    }
    pub fn uploadKeep(b: *Binding, plan: Plan, caches: []const Cache, paths: []const []const u32) !u32 {
        try b.check(plan, caches);
        const rows = try plan.keepRows(plan.gpa, paths);
        defer plan.gpa.free(rows);
        if (rows.len > b.limits.rows) return error.AttentionKeep;
        @memcpy(b.get(.keep_map).buffer.slice(planning.KeepRow, rows.len), rows);
        b.kept = @intCast(rows.len);
        return b.kept.?;
    }
};
