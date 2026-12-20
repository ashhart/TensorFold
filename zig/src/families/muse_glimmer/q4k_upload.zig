//! GGUF Q4_K upload planning: page-aligned zero-copy buffer windows over one mapping, and exact BF16 norm copies.
const std = @import("std");

/// A tensor's absolute byte range in the mapped file.
pub const Span = struct { offset: u64, bytes: u64 };

/// One zero-copy buffer: `len` bytes of the mapping from the page-aligned `start`.
pub const Window = struct { start: u64, len: u64 };

/// Where a span lands: the window that holds all of it, and its offset inside that window.
pub const Place = struct { window: u32, offset: u64 };

pub const Error = error{ TensorExceedsMaxBuffer, TensorOutsideFile, BadPage, OutOfMemory };

pub const Plan = struct {
    windows: []Window,
    places: []Place,

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        a.free(p.windows);
        a.free(p.places);
    }
};

/// Greedy windows in file order; each covers whole tensors, starts on a page and ends inside the page-rounded map.
pub fn plan(a: std.mem.Allocator, spans: []const Span, file_size: u64, page: u64, max_len: u64) Error!Plan {
    if (page == 0 or !std.math.isPowerOfTwo(page) or max_len < page) return error.BadPage;
    const order = try a.alloc(u32, spans.len);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, order, spans, struct {
        fn less(s: []const Span, x: u32, y: u32) bool {
            return s[x].offset < s[y].offset;
        }
    }.less);
    const places = try a.alloc(Place, spans.len);
    errdefer a.free(places);
    var windows: std.ArrayList(Window) = .empty;
    errdefer windows.deinit(a);
    const map_len = std.mem.alignForward(u64, file_size, page);
    for (order) |i| {
        const s = spans[i];
        const end = std.math.add(u64, s.offset, s.bytes) catch return error.TensorOutsideFile;
        if (s.bytes == 0 or end > file_size) return error.TensorOutsideFile;
        const start = std.mem.alignBackward(u64, s.offset, page);
        if (std.mem.alignForward(u64, end, page) - start > max_len) return error.TensorExceedsMaxBuffer;
        const fits = if (windows.items.len == 0) false else blk: {
            const w = windows.items[windows.items.len - 1];
            break :blk std.mem.alignForward(u64, end, page) - w.start <= max_len;
        };
        if (!fits) try windows.append(a, .{ .start = start, .len = 0 });
        const w = &windows.items[windows.items.len - 1];
        w.len = @min(@max(w.len, std.mem.alignForward(u64, end, page) - w.start), map_len - w.start);
        places[i] = .{ .window = @intCast(windows.items.len - 1), .offset = s.offset - w.start };
    }
    return .{ .windows = try windows.toOwnedSlice(a), .places = places };
}

/// Copies one norm as BF16: BF16 bytes verbatim, F32 values by their top half (admission proved them exact).
pub fn normBf16(src: []const u8, is_f32: bool, dst: []u8) void {
    if (!is_f32) return @memcpy(dst, src);
    std.debug.assert(dst.len * 2 == src.len);
    for (0..dst.len / 2) |i| {
        const v = std.mem.readInt(u32, src[i * 4 ..][0..4], .little);
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], @truncate(v >> 16), .little);
    }
}
