//! Opt-in Qwen4 KV pages on the host: exact page arithmetic, switch refusals, and plans with it unset and set.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const state_layout = @import("state_layout.zig");
const admission = @import("native_admission.zig");
const pages = @import("kv_pages.zig");
fn ultra(p: *cfg.Problem) !cfg.Config {
    return cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), p);
}

test "Qwen4 KV pages: Ultra's 10 full-attention layers tile 23,680 B a position, as state_layout reserves them" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const page = try pages.Page.of(&c, 256, 0, &p);
    try t.expectEqual(@as(usize, 10), page.count);
    for (page.layers[0..page.count], 0..) |layer, i| try t.expectEqual(@as(u16, @intCast(4 * i + 3)), layer);
    try t.expectEqual(@as(usize, 2368), page.layerBytes() / 256);
    try t.expectEqual(@as(usize, 23680), page.tokenBytes());
    try t.expectEqual(@as(usize, 6062080), page.pageBytes());
    try t.expectEqual(@as(usize, 1024), page.rowBytes(.key));
    try t.expectEqual(@as(usize, 1024), page.rowBytes(.value));
    try t.expectEqual(@as(usize, 256), page.rowBytes(.index));
    try t.expectEqual(@as(usize, 256), page.rowBytes(.pooled));
    try t.expectEqual(@as(usize, 64), page.rows(.pooled));
    try t.expectEqual(@as(?usize, 0), page.slot(3));
    try t.expectEqual(@as(?usize, 9), page.slot(39));
    try t.expectEqual(@as(?usize, null), page.slot(0));
    // A frame is 30 x (49,152 + 2,097,152) + 147,456 B; the reserved plan holds window + 2 of them a stream.
    try t.expectEqual(@as(usize, 64536576), (try state_layout.Layout.of(&c, 256)).state_bytes);
    var n: usize = 4;
    while (n <= 1024) : (n += 4) {
        const pg = try pages.Page.of(&c, n, 0, &p);
        try t.expectEqual(n * 23680, pg.pageBytes());
        // Parts follow one another without a gap or overlap and fill the page exactly.
        var end: usize = 0;
        for (0..pg.count) |s| for ([_]pages.Part{ .key, .value, .index, .pooled }) |part| {
            try t.expectEqual(end, pg.offset(s, part));
            try t.expectEqual(pg.part[@backingInt(part)], pg.rows(part) * pg.rowBytes(part));
            end += pg.part[@backingInt(part)];
        };
        try t.expectEqual(pg.pageBytes(), end);
        // Whole pages over a context hold exactly the KV bytes the reserved layout gives one stream.
        for ([_]usize{ n, 4 * n, 8192 / n * n }) |cap| {
            try t.expectEqual((try state_layout.Layout.of(&c, cap)).kv_bytes, pg.pagesFor(cap) * pg.pageBytes());
        }
    }
}

test "Qwen4 KV pages: a pooled block lives in the page of its positions, and rows land in order" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var n = c.index_ratio;
    while (n <= c.context) : (n += c.index_ratio) {
        const pg = try pages.Page.of(&c, n, 0, &p);
        const ordinary = 2 * c.kv_heads * c.head_dim * 2 + c.index_dim * 2;
        try t.expectEqual(pg.count * (n * ordinary + n / c.index_ratio * c.index_dim * 2), pg.pageBytes());
        for (0..4 * n) |pos| {
            const at = pg.locate(.key, pos);
            try t.expectEqual(pos, at.page * n + at.row);
            const block = pg.locate(.pooled, pos / c.index_ratio);
            try t.expectEqual(at.page, block.page);
            try t.expectEqual(at.row / c.index_ratio, block.row);
            try t.expect(block.row < pg.rows(.pooled));
        }
        const indexed = for (c.kinds[0..c.layers], 0..) |kind, i| {
            if (kind == .indexed_attention) break i;
        } else return error.TestNoIndexedAttention;
        const last_key = try pg.location(indexed, .key, n - 1);
        const next_key = try pg.location(indexed, .key, n);
        try t.expectEqual(@as(usize, 0), last_key.page);
        try t.expectEqual(@as(usize, 1), next_key.page);
        try t.expectEqual(pg.component_layers[indexed].key.offset + (n - 1) * pg.component_layers[indexed].key.row_bytes, last_key.offset);
        const last_pool = try pg.location(indexed, .pooled, n / c.index_ratio - 1);
        const next_pool = try pg.location(indexed, .pooled, n / c.index_ratio);
        try t.expectEqual(@as(usize, 0), last_pool.page);
        try t.expectEqual(@as(usize, 1), next_pool.page);
        const linear = for (c.kinds[0..c.layers], 0..) |kind, i| {
            if (kind == .linear_attention) break i;
        } else return error.TestNoLinearAttention;
        try t.expectError(error.Qwen4PagedComponent, pg.location(linear, .key, 0));
        try t.expectEqual(@as(usize, 0), pg.pagesFor(0));
        try t.expectEqual(@as(usize, 1), pg.pagesFor(1));
        try t.expectEqual(@as(usize, 1), pg.pagesFor(n));
        try t.expectEqual(@as(usize, 2), pg.pagesFor(n + 1));
    }
}

test "Qwen4 KV pages: TF_QWEN4_KV_PAGES is off unset, empty or 0, and refuses every other malformed or out-of-range value" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    try t.expectEqual(@as(usize, 0), try pages.parse(null, &c, &p));
    try t.expectEqual(@as(usize, 0), try pages.parse("", &c, &p));
    try t.expectEqual(@as(usize, 0), try pages.parse("0", &c, &p));
    try t.expectEqual(@as(usize, 0), try pages.parse("000", &c, &p));
    try t.expectEqual(@as(usize, 4), try pages.parse("4", &c, &p));
    try t.expectEqual(@as(usize, 256), try pages.parse("256", &c, &p));
    try t.expectEqual(c.context, try pages.parse("1048576", &c, &p));
    const bad = [_][]const u8{ " ", " 256", "256 ", "256\n", "+256", "-4", "0x100", "1_024", "2.5e2", "256k", "abc", "on", "2", "6", "258", "1048580", "2147483648", "99999999999999999999999999" };
    for (bad) |raw| {
        p = .{};
        try t.expectError(error.BadQwen4KvPages, pages.parse(raw, &c, &p));
        try t.expect(std.mem.startsWith(u8, p.name(), "TF_QWEN4_KV_PAGES="));
    }
    p = .{};
    _ = pages.parse("6", &c, &p) catch {};
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES=6: a page size must be a multiple of 4 from 4 to the context (1048576)", p.name());
    p = .{};
    _ = pages.parse("+256", &c, &p) catch {};
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES=\"+256\": not a whole number; use 0 (off) or a page size, a multiple of 4", p.name());
}

test "Qwen4 KV pages: unsupported backends, execution modes and QSA shapes are refused" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const o: admission.Options = .{ .capacity = 8192, .streams = 4, .budget = std.math.maxInt(u64), .page_tokens = 256 };
    for ([_]admission.Backend{ .metal, .vulkan }) |backend| {
        try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, backend, 0, o, &p));
        try t.expectEqualStrings("paged KV backend", p.name());
    }
    var looped = o;
    looped.loops = 2;
    try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, .cuda, 0, looped, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "loop4hc or HC cascade") != null);
    var cascade = o;
    cascade.hc_cascade = "x";
    try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, .cuda, 0, cascade, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "loop4hc or HC cascade") != null);
    c.index_heads = 8;
    try t.expectError(error.UnsupportedQwen4, admission.Plan.make(&c, .cuda, 0, o, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "runtime-head paged QSA") != null);
}

test "Qwen4 KV pages: the MTP head pages as an 11th layer, and a frame run rounds up at the actual page size" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    try t.expect(c.mtp_layers > 0);
    const ten = try pages.Page.of(&c, 256, 0, &p);
    const eleven = try pages.Page.of(&c, 256, 1, &p);
    try t.expectEqual(@as(?usize, null), ten.headSlot());
    try t.expectEqual(@as(?usize, 10), eleven.headSlot());
    try t.expectEqual(@as(usize, 11), eleven.slots());
    try t.expectEqual(@as(usize, 6668288), eleven.pageBytes());
    try t.expectEqual(ten.layerBytes(), eleven.layerBytes());
    try t.expectEqual(eleven.pageBytes() - eleven.layerBytes(), eleven.offset(10, .key));
    // 18 frames of 64,536,576 B: 192 ten-layer pages, but 175 eleven-layer ones.
    const frames: usize = 18 * 64536576;
    try t.expectEqual(@as(usize, 192), ten.runFor(frames));
    try t.expectEqual(@as(usize, 175), eleven.runFor(frames));
    try t.expectEqual(@as(usize, 1), ten.runFor(1));
    try t.expectEqual(@as(usize, 1), ten.runFor(ten.pageBytes()));
    try t.expectEqual(@as(usize, 2), ten.runFor(ten.pageBytes() + 1));
    // A model without a head refuses the head layer by name.
    var no_head = try ultra(&p);
    defer no_head.deinit();
    no_head.mtp_layers = 0;
    p = .{};
    try t.expectError(error.BadQwen4KvPages, pages.Page.of(&no_head, 256, 1, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "no MTP head") != null);
}
