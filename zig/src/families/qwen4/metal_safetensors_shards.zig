//! 16 KiB page-aligned mmap shard mapping, host-fenced first-touch residency, and span coalescing.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const st = core.safetensors;
const plan_mod = @import("metal_safetensors_moe_plan.zig");

pub const page_size: u64 = plan_mod.page_size;

pub const FirstTouchStats = struct {
    pages_touched: usize = 0,
    bytes_touched: usize = 0,
    fenced: bool = false,
    checksum: u8 = 0,
};

var first_touch_fence: std.atomic.Value(u32) = .init(0);

/// Host-fenced MADV_WILLNEED + volatile 16 KiB page-stride touch before GPU reads mmapped pages.
pub fn touchSpanResident(bytes: []const u8) FirstTouchStats {
    if (bytes.len == 0) return .{};
    if (comptime builtin.os.tag != .windows) {
        const page = std.heap.pageSize();
        const start = @intFromPtr(bytes.ptr) & ~(page - 1);
        const end = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        _ = std.c.madvise(@ptrFromInt(start), end - start, std.c.MADV.WILLNEED);
    }
    const stride: usize = @intCast(page_size);
    var stats: FirstTouchStats = .{};
    var off: usize = 0;
    while (off < bytes.len) : (off += stride) {
        const vptr: *const volatile u8 = @ptrCast(bytes.ptr + off);
        stats.checksum ^= vptr.*;
        stats.pages_touched += 1;
        stats.bytes_touched += @min(stride, bytes.len - off);
    }
    _ = first_touch_fence.fetchAdd(1, .seq_cst);
    stats.fenced = true;
    std.mem.doNotOptimizeAway(stats.checksum);
    return stats;
}

/// Read-only safetensors shard mapped at 16 KiB alignment with length rounded up to whole 16 KiB pages.
pub const MappedShard = struct {
    raw: []align(std.heap.page_size_min) u8,
    bytes: []align(page_size) u8,
    file_size: usize,
    data_offset: usize,
    header: st.Header,
    arena: std.heap.ArenaAllocator,

    pub fn open(a: std.mem.Allocator, io: std.Io, path: []const u8) !MappedShard {
        if (comptime builtin.os.tag == .windows) return error.Unsupported;
        var file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const raw_len = try file.length(io);
        const file_size = std.math.cast(usize, raw_len) orelse return error.BadSafetensors;
        if (file_size < 8) return error.BadSafetensors;
        const mapped_u64 = try plan_mod.alignUpPage(@intCast(file_size));
        const mapped_len = std.math.cast(usize, mapped_u64) orelse return error.IntegerOverflow;
        const map_pair = try mmapAligned16k(file.handle, mapped_len);
        errdefer std.posix.munmap(map_pair.raw);
        const header_len = try st.headerSize(std.mem.readInt(u64, map_pair.bytes[0..8], .little), @intCast(file_size));
        var arena: std.heap.ArenaAllocator = .init(a);
        errdefer arena.deinit();
        const header = try st.parseHeader(arena.allocator(), map_pair.bytes[8..][0..header_len], file_size - 8 - header_len);
        return .{
            .raw = map_pair.raw,
            .bytes = map_pair.bytes,
            .file_size = file_size,
            .data_offset = 8 + header_len,
            .header = header,
            .arena = arena,
        };
    }

    pub fn deinit(self: *MappedShard) void {
        self.arena.deinit();
        if (comptime builtin.os.tag != .windows) {
            std.posix.munmap(self.raw);
        }
        self.* = undefined;
    }

    pub fn baseAddr(self: *const MappedShard) u64 {
        return @intFromPtr(self.bytes.ptr);
    }
};

fn mmapAligned16k(
    fd: std.posix.fd_t,
    mapped_len: usize,
) !struct { raw: []align(std.heap.page_size_min) u8, bytes: []align(page_size) u8 } {
    if (comptime builtin.os.tag == .windows) return error.Unsupported;
    const os_page = std.heap.pageSize();
    const p16: usize = @intCast(page_size);
    if (os_page >= p16) {
        const mem = try std.posix.mmap(null, mapped_len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
        if ((@intFromPtr(mem.ptr) % p16) != 0) {
            std.posix.munmap(mem);
            return error.BasePointerUnaligned;
        }
        const aligned: [*]align(page_size) u8 = @alignCast(mem.ptr);
        return .{ .raw = mem, .bytes = aligned[0..mapped_len] };
    }
    const reserve_len = try std.math.add(usize, mapped_len, p16);
    const reserve = try std.posix.mmap(null, reserve_len, .{}, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    errdefer std.posix.munmap(reserve);
    const aligned_addr = std.mem.alignForward(usize, @intFromPtr(reserve.ptr), p16);
    const fixed_ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(aligned_addr);
    _ = try std.posix.mmap(fixed_ptr, mapped_len, .{ .READ = true }, .{ .TYPE = .SHARED, .FIXED = true }, fd, 0);
    const aligned: [*]align(page_size) u8 = @ptrFromInt(aligned_addr);
    return .{ .raw = reserve, .bytes = aligned[0..mapped_len] };
}

pub const TensorLoc = struct {
    shard_idx: u32,
    entry: st.Entry,
    file_offset: u64,
    byte_len: u64,
    window: plan_mod.NoCopyWindow,
};

pub const SpanPlan = struct {
    shard_idx: u32,
    window_offset: u64,
    window_len: u64,
};

pub fn lookupTensor(shards: []const MappedShard, name: []const u8) !TensorLoc {
    for (shards, 0..) |*shard, si| {
        if (shard.header.get(name)) |entry| {
            const win = try plan_mod.computeSafetensorsWindow(
                shard.baseAddr(),
                @intCast(shard.file_size),
                @intCast(shard.bytes.len),
                @intCast(shard.data_offset),
                @intCast(entry.begin),
                @intCast(entry.end),
            );
            return .{
                .shard_idx = @intCast(si),
                .entry = entry,
                .file_offset = @as(u64, @intCast(shard.data_offset)) + @as(u64, @intCast(entry.begin)),
                .byte_len = @intCast(entry.end - entry.begin),
                .window = win,
            };
        }
    }
    return error.MissingTensor;
}

pub fn checkEntry(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var nbytes: usize = dtype.size();
    for (dims) |d| nbytes = std.math.mul(usize, nbytes, d) catch return false;
    return e.end >= e.begin and e.end - e.begin == nbytes;
}

pub fn readPositiveScalarF32(shards: []const MappedShard, name: []const u8) !f32 {
    const loc = try lookupTensor(shards, name);
    if (!checkEntry(loc.entry, .f32, &.{}) and !checkEntry(loc.entry, .f32, &.{1})) {
        return error.GlobalScaleSizeMismatch;
    }
    const off: usize = @intCast(loc.file_offset);
    const bits = std.mem.readInt(u32, shards[loc.shard_idx].bytes[off..][0..4], .little);
    const val: f32 = @bitCast(bits);
    if (!std.math.isFinite(val)) return error.NonFiniteScale;
    if (val <= 0.0) return error.NonPositiveGlobalScale;
    return val;
}

fn spanLessThan(_: void, lhs: plan_mod.ShardWindowRef, rhs: plan_mod.ShardWindowRef) bool {
    if (lhs.shard_id != rhs.shard_id) return lhs.shard_id < rhs.shard_id;
    if (lhs.window_offset != rhs.window_offset) return lhs.window_offset < rhs.window_offset;
    return lhs.window_len < rhs.window_len;
}

pub fn coalesceSpans(
    a: std.mem.Allocator,
    refs: []const plan_mod.ShardWindowRef,
    max_buffer_len: u64,
) ![]SpanPlan {
    if (refs.len == 0) return a.alloc(SpanPlan, 0);
    const sorted = try a.dupe(plan_mod.ShardWindowRef, refs);
    defer a.free(sorted);
    std.mem.sort(plan_mod.ShardWindowRef, sorted, {}, spanLessThan);
    var out: std.ArrayList(SpanPlan) = .empty;
    errdefer out.deinit(a);
    var cur_shard = sorted[0].shard_id;
    var cur_begin = sorted[0].window_offset;
    var cur_end = sorted[0].window_offset + sorted[0].window_len;
    if (max_buffer_len > 0 and (cur_end - cur_begin) > max_buffer_len) return error.NoBuffer;
    for (sorted[1..]) |w| {
        const w_end = w.window_offset + w.window_len;
        if (max_buffer_len > 0 and w.window_len > max_buffer_len) return error.NoBuffer;
        const merged_end = @max(cur_end, w_end);
        const fits = max_buffer_len == 0 or (merged_end - cur_begin) <= max_buffer_len;
        if (w.shard_id == cur_shard and w.window_offset <= cur_end and fits) {
            cur_end = merged_end;
        } else {
            try out.append(a, .{ .shard_idx = cur_shard, .window_offset = cur_begin, .window_len = cur_end - cur_begin });
            cur_shard = w.shard_id;
            cur_begin = w.window_offset;
            cur_end = w_end;
        }
    }
    try out.append(a, .{ .shard_idx = cur_shard, .window_offset = cur_begin, .window_len = cur_end - cur_begin });
    return out.toOwnedSlice(a);
}

pub fn findSpanIndex(spans: []const SpanPlan, shard_idx: u32, file_offset: u64, byte_len: u64) !usize {
    const file_end = try std.math.add(u64, file_offset, byte_len);
    for (spans, 0..) |s, i| {
        if (s.shard_idx == shard_idx and file_offset >= s.window_offset and file_end <= s.window_offset + s.window_len) {
            return i;
        }
    }
    return error.OutOfBounds;
}
