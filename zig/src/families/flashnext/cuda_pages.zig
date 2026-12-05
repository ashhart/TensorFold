//! Flash Next's attention caches as pages: per attention layer, keys, values, indexer keys, then pooled rows (bf16).

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Pg = @import("cuda_glue.zig").Pg;
const kv4 = @import("cuda_kv_nvfp4.zig");

const kv_row = wt.kv_heads * wt.head_dim * 2;
const kv_row_nvfp4 = wt.kv_heads * kv4.head_bytes;
const index_row = wt.index_dim * 2;
const ratio = wt.index_ratio;

pub const Part = enum { key, value, index, pooled };

fn kvRow(nvfp4: bool) usize {
    return if (nvfp4) kv_row_nvfp4 else kv_row;
}

/// Bytes one row of `part` takes: a position's (a block's for pooled).
pub fn rowBytes(part: Part) usize {
    return rowBytesMode(part, false);
}

pub fn rowBytesMode(part: Part, nvfp4: bool) usize {
    return switch (part) {
        .key, .value => kvRow(nvfp4),
        .index, .pooled => index_row,
    };
}

/// Rows of `part` a page of `tokens` positions holds.
pub fn rows(part: Part, tokens: usize) usize {
    return if (part == .pooled) tokens / ratio else tokens;
}

/// Bytes one attention layer's share of a page takes.
pub fn layerBytes(tokens: usize) usize {
    return layerBytesMode(tokens, false);
}

pub fn layerBytesMode(tokens: usize, nvfp4: bool) usize {
    const kr = kvRow(nvfp4);
    return tokens * (2 * kr + index_row) + tokens / ratio * index_row;
}

/// Bytes a page takes: every attention layer's share.
pub fn pageBytes(tokens: usize) usize {
    return pageBytesOf(tokens, wt.attn_n);
}

/// Bytes a page of `layers` attention layers takes (the model's, and the MTP head's cache when it drafts).
pub fn pageBytesOf(tokens: usize, layers: usize) usize {
    return pageBytesOfMode(tokens, layers, false);
}

pub fn pageBytesOfMode(tokens: usize, layers: usize, nvfp4: bool) usize {
    return layers * layerBytesMode(tokens, nvfp4);
}

/// Where `part` of attention layer `layer` starts inside a page.
pub fn offset(tokens: usize, layer: usize, part: Part) usize {
    return offsetMode(tokens, layer, part, false);
}

pub fn offsetMode(tokens: usize, layer: usize, part: Part, nvfp4: bool) usize {
    const kr = kvRow(nvfp4);
    const at = layer * layerBytesMode(tokens, nvfp4);
    return at + switch (part) {
        .key => 0,
        .value => tokens * kr,
        .index => 2 * tokens * kr,
        .pooled => 2 * tokens * kr + tokens * index_row,
    };
}

/// A page size the kernels take: whole blocks of the indexer's ratio.
pub fn valid(tokens: usize) bool {
    return tokens > 0 and tokens <= wt.window and tokens <= std.math.maxInt(c_int) and tokens % ratio == 0;
}

/// TF_FLASHNEXT_KV_PAGE_TEST=n: each stream's caches read through reversed n-position pages; 0 when unset or blank.
pub fn pageTest() !usize {
    const n = (try @import("sys").environment.read(?usize, "TF_FLASHNEXT_KV_PAGE_TEST", null)) orelse return 0;
    if (!valid(n)) return error.BadFlashNextPageTest;
    return n;
}

/// A bounded diagnostic allocation: the padded arena, table, and their combined device charge.
pub const Layout = struct { pages: usize, arena: usize, table: usize, total: usize };

pub fn checkedLayout(cap: usize, tokens: usize) !Layout {
    return checkedLayoutMode(cap, tokens, false);
}

pub fn checkedLayoutMode(cap: usize, tokens: usize, nvfp4: bool) !Layout {
    if (cap == 0 or cap > wt.window or !valid(tokens)) return error.BadFlashNextPageTest;
    const n = cap / tokens + @intFromBool(cap % tokens != 0);
    if (n > std.math.maxInt(c_int)) return error.BadFlashNextPageTest;
    const kr = kvRow(nvfp4);
    const stride = std.math.mul(usize, tokens, wt.attn_n * (2 * kr + index_row + index_row / ratio)) catch return error.BadFlashNextPageTest;
    const arena = std.math.mul(usize, n, stride) catch return error.BadFlashNextPageTest;
    const table = std.math.mul(usize, n, @sizeOf(u32)) catch return error.BadFlashNextPageTest;
    if (arena / 2 > std.math.maxInt(i64)) return error.BadFlashNextPageTest;
    const total = std.math.add(usize, arena, table) catch return error.BadFlashNextPageTest;
    return .{ .pages = n, .arena = arena, .table = table, .total = total };
}

/// One stream's pages: page i of its positions at `base` + ids[i] pages.
pub const Paged = struct {
    /// Where page 0 of the arena starts.
    base: u64,
    /// The stream's table on the device, an int a page (`ids` uploaded).
    table: cuda.DeviceBuffer,
    ids: []u32,
    /// Positions a page holds.
    tokens: usize,
    /// The paged state owns `ids` (the page test's); a pool's lane maps its lease's.
    own_ids: bool = true,
    /// The page test's own arena.
    arena: ?cuda.DeviceBuffer = null,
    /// Attention layers a page holds: the model's, and the MTP head's after them in a pool's pages.
    layers: usize = wt.attn_n,
    stream: ?cuda.Stream = null,
    /// Whether K/V rows in this page arena use 144 B/head NVFP4 format (IKC & pooled stay BF16).
    kv_nvfp4: bool = false,

    pub fn pg(p: *const Paged) Pg {
        return .{ .pt = p.table.ptr, .ps = @intCast(pageBytesOfMode(p.tokens, p.layers, p.kv_nvfp4) / 2), .ptok = @intCast(p.tokens) };
    }

    /// `part` of attention layer `layer` in page 0: the cache pointer a kernel takes beside pg().
    pub fn at(p: *const Paged, layer: usize, part: Part) u64 {
        return p.base + offsetMode(p.tokens, layer, part, p.kv_nvfp4);
    }

    /// Byte address of row `row` of `part` of `layer` (a position, or a block for pooled).
    pub fn rowAt(p: *const Paged, layer: usize, part: Part, row: usize) u64 {
        const per = rows(part, p.tokens);
        return p.base + @as(u64, p.ids[row / per]) * pageBytesOfMode(p.tokens, p.layers, p.kv_nvfp4) + offsetMode(p.tokens, layer, part, p.kv_nvfp4) + (row % per) * rowBytesMode(part, p.kv_nvfp4);
    }

    /// Borrowed views of each attention layer's `part` in page 0 (what kc, vc, ikc and pooled hold when paged).
    pub fn views(p: *const Paged, gpa: std.mem.Allocator, d: *const cuda.Driver, part: Part) ![]cuda.DeviceBuffer {
        const out = try gpa.alloc(cuda.DeviceBuffer, wt.attn_n);
        for (out, 0..) |*b, layer| b.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
        return out;
    }

    pub fn deinit(p: *Paged, gpa: std.mem.Allocator) void {
        if (p.stream) |stream| cuda.completion.drain(p.table.d, stream, "diagnostic pages did not drain");
        p.table.free();
        if (p.own_ids) gpa.free(p.ids);
        if (p.arena) |*a| a.free();
    }
};

/// The page test's zeroed pages for `cap` positions in one buffer, in reverse order (no contiguous layout matches).
pub fn testPages(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, cap: usize, tokens: usize) !Paged {
    return testPagesMode(gpa, d, stream, cap, tokens, false);
}

pub fn testPagesMode(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, cap: usize, tokens: usize, nvfp4: bool) !Paged {
    const layout = try checkedLayoutMode(cap, tokens, nvfp4);
    const n = layout.pages;
    var arena = try cuda.DeviceBuffer.alloc(d, layout.arena);
    errdefer arena.free();
    const ids = try gpa.alloc(u32, n);
    errdefer gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(n - 1 - i);
    var table = try cuda.DeviceBuffer.alloc(d, layout.table);
    errdefer table.free();
    errdefer cuda.completion.drain(d, stream, "diagnostic page construction did not drain");
    try arena.fill8(0, stream.handle);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(table.ptr, ids.ptr, layout.table, stream.handle), "cuMemcpyHtoDAsync");
    try stream.synchronize();
    return .{ .base = arena.ptr, .table = table, .ids = ids, .tokens = tokens, .arena = arena, .stream = stream, .kv_nvfp4 = nvfp4 };
}

test "a page's parts tile it in order and pooled rows follow their positions' page" {
    const t = 16;
    try std.testing.expectEqual(@as(usize, 0), offset(t, 0, .key));
    try std.testing.expectEqual(t * kv_row, offset(t, 0, .value));
    try std.testing.expectEqual(offset(t, 0, .pooled) + t / ratio * index_row, offset(t, 1, .key));
    try std.testing.expectEqual(pageBytes(t), offset(t, wt.attn_n - 1, .pooled) + t / ratio * index_row);
    try std.testing.expect(!valid(6) and valid(8) and !valid(0));
    var ids = [_]u32{ 2, 0, 1 };
    const p: Paged = .{ .base = 1 << 20, .table = .{ .d = undefined, .ptr = 0, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t };
    // position 17 is page 1 (id 0) row 1; block 5 (positions 20..23) is page 1 row 1 of the pooled rows
    try std.testing.expectEqual(p.base + offset(t, 3, .value) + kv_row, p.rowAt(3, .value, 17));
    try std.testing.expectEqual(p.base + offset(t, 3, .pooled) + index_row, p.rowAt(3, .pooled, 5));
    try std.testing.expectEqual(p.base + 2 * pageBytes(t) + offset(t, 0, .index), p.rowAt(0, .index, 0));
}

test "blank TF_FLASHNEXT_KV_PAGE_TEST: unset, empty or whitespace-only text reads 0 pages, a size keeps its meaning" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_FLASHNEXT_KV_PAGE_TEST";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(@as(usize, 0), try pageTest());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(@as(usize, 0), try pageTest());
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(name, "8", 1));
    try t.expectEqual(@as(usize, 8), try pageTest());
}

test {
    _ = @import("cuda_page_test_safety.zig");
    _ = @import("cuda_kv_nvfp4.zig");
}
