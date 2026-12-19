//! Opt-in Qwen4 KV pages on the host: exact page arithmetic, switch refusals, and plans with it unset and set.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const state_layout = @import("state_layout.zig");
const admission = @import("native_admission.zig");
const pages = @import("kv_pages.zig");
const GiB: u64 = 1 << 30;
/// 256-row pages, frames per lane, no head, a fixed prompt cache.
const fixed256: pages.Policy = .{ .tokens = 256, .cache_fixed = true };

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

test "Qwen4 KV pages: Metal, Vulkan, --loops, the HC cascade and other attention shapes refuse the switch by name" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const o: admission.Options = .{ .capacity = 8192, .streams = 4, .budget = std.math.maxInt(u64) };
    try pages.refusal(&c, .cuda, o, &p);
    for ([_]admission.Backend{ .metal, .vulkan }) |backend| {
        try t.expectError(error.BadQwen4KvPages, pages.plan(&c, backend, 0, o, fixed256, &p));
        try t.expect(std.mem.indexOf(u8, p.name(), "CUDA only") != null);
    }
    var looped = o;
    looped.loops = 2;
    try t.expectError(error.BadQwen4KvPages, pages.plan(&c, .cuda, 0, looped, fixed256, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "--loops") != null);
    var cascade = o;
    cascade.hc_cascade = "x";
    try t.expectError(error.BadQwen4KvPages, pages.plan(&c, .cuda, 0, cascade, fixed256, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "HC cascade") != null);
    c.index_heads = 8;
    try t.expectError(error.BadQwen4KvPages, pages.plan(&c, .cuda, 0, o, fixed256, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "4 indexer heads") != null);
}

/// Plan.make's outcome, compared whole: the plan, or its error with the Problem's name and fit hint.
fn same(c: *const cfg.Config, backend: admission.Backend, weights: u64, o: admission.Options) !void {
    var want: cfg.Problem = .{};
    var got: cfg.Problem = .{};
    const reserved = admission.Plan.make(c, backend, weights, o, &want);
    const chosen = pages.choose(c, backend, weights, o, .{ .tokens = try pages.parse(null, c, &got) }, &got);
    if (reserved) |plan| {
        const choice = try chosen;
        try t.expect(choice == .reserved);
        try t.expectEqual(plan, choice.reserved);
    } else |err| try t.expectError(err, chosen);
    try t.expectEqualStrings(want.name(), got.name());
    try t.expectEqualStrings(want.fit_hint[0..want.fit_hint_len], got.fit_hint[0..got.fit_hint_len]);
}

test "Qwen4 KV pages: with the switch unset every plan is Plan.make's, field for field, refusals included" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const weights = 26 * GiB;
    for ([_]admission.Backend{ .cuda, .metal }) |backend| for ([_]usize{ 4096, 65536, 131072 }) |cap| for ([_]usize{ 1, 2, 8, 64 }) |streams| {
        const o: admission.Options = .{ .capacity = cap, .streams = streams, .budget = std.math.maxInt(u64) };
        try same(&c, backend, weights, o);
        const full = try admission.Plan.make(&c, backend, weights, o, &p);
        for ([_]u64{ full.device, full.device - 1, full.device / 2 }) |budget| {
            var tight = o;
            tight.budget = budget;
            try same(&c, backend, weights, tight);
        }
    };
    try same(&c, .cuda, weights, .{ .capacity = 0, .budget = std.math.maxInt(u64) });
    try same(&c, .cuda, weights, .{ .capacity = 4096, .window = 17, .budget = std.math.maxInt(u64) });
}

/// Three fixed policies: frames per lane (A), frames as a run (B), and B with the MTP head's layer and bytes.
fn policies() [3]pages.Policy {
    const head: pages.Head = .{ .layers = 1, .weights = 3 * GiB, .scratch = 5 << 20, .lane = 8192 };
    return .{ fixed256, .{ .tokens = 256, .frames = .run, .cache_fixed = true }, .{ .tokens = 256, .frames = .run, .head = head, .cache_fixed = true } };
}

test "Qwen4 KV pages: the paged plan keeps the lanes, rows, scratch, head and frames at every budget; only the pool moves" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const weights = 26 * GiB;
    for (policies()) |policy| for ([_]usize{ 8192, 131072 }) |cap| for ([_]usize{ 1, 8, 64 }) |streams| {
        const o: admission.Options = .{ .capacity = cap, .streams = streams, .budget = std.math.maxInt(u64) };
        const reserved = try admission.Plan.make(&c, .cuda, weights, o, &p);
        const roomy = try pages.plan(&c, .cuda, weights, o, policy, &p);
        try t.expectEqual(streams, roomy.lanes);
        try t.expectEqual(reserved.rows, roomy.rows);
        try t.expectEqual(reserved.scratch, roomy.scratch);
        try t.expectEqual(reserved.auxiliary, roomy.auxiliary);
        try t.expectEqual(reserved.last_logits, roomy.last_logits);
        try t.expectEqual(reserved.state, try (try state_layout.Layout.ofCompact(&c, cap)).deviceBytes(o.window));
        try t.expectEqual(roomy.frames, (o.window + 2) * (try state_layout.Layout.of(&c, cap)).state_bytes);
        try t.expectEqual((cap + 16 + 255) / 256, roomy.lane_pages);
        try t.expectEqual(roomy.lane_pages * 4, roomy.table);
        // Every fixed byte, summed independently: nothing besides the pool is left out or counted twice.
        const own: u64 = if (policy.frames == .lane) roomy.frames else 0;
        const lane = own + roomy.last_logits + roomy.table + policy.head.lane;
        try t.expectEqual(reserved.auxiliary + weights + reserved.scratch + policy.head.weights + policy.head.scratch + streams * lane, roomy.fixed);
        try t.expectEqual(if (policy.frames == .run) (roomy.frames + roomy.page_bytes - 1) / roomy.page_bytes else 0, roomy.run_pages);
        const stream = roomy.lane_pages + roomy.run_pages;
        try t.expectEqual(stream, roomy.need(cap, 0, 16));
        // Unbounded room: the pool stops at every lane's full window, one more forward and its run.
        try t.expectEqual(streams * stream, roomy.pages);
        const least = roomy.fixed + stream * roomy.page_bytes;
        var last: usize = 0;
        for ([_]u64{ least, least + 1, least + roomy.page_bytes - 1, least + roomy.page_bytes, least + 40 * GiB, least + 400 * GiB }) |budget| {
            var given = o;
            given.budget = budget;
            const paged = try pages.plan(&c, .cuda, weights, given, policy, &p);
            var same_rest = paged;
            same_rest.pages = roomy.pages;
            same_rest.pool = roomy.pool;
            same_rest.device = roomy.device;
            try t.expectEqual(roomy, same_rest);
            try t.expectEqual(@min((budget - paged.fixed) / paged.page_bytes, streams * stream), paged.pages);
            try t.expectEqual(paged.fixed + paged.pages * paged.page_bytes, paged.device);
            try t.expect(paged.device <= budget);
            try t.expect(paged.pages >= last);
            last = paged.pages;
        }
        var short = o;
        short.budget = least - 1;
        p = .{};
        try t.expectError(error.Qwen4PathDoesNotFit, pages.plan(&c, .cuda, weights, short, policy, &p));
        try t.expect(std.mem.startsWith(u8, p.fit_hint[0..p.fit_hint_len], "TF_QWEN4_KV_PAGES=256: fixed "));
    };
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
    const o: admission.Options = .{ .capacity = 8192, .streams = 4, .budget = std.math.maxInt(u64) };
    const policy = policies()[2];
    const pl = try pages.plan(&c, .cuda, 26 * GiB, o, policy, &p);
    try t.expectEqual(@as(usize, 175), pl.run_pages);
    try t.expectEqual(@as(usize, 6668288), pl.page_bytes);
    try t.expectEqual(pl.lane_pages + 175, pl.need(8192, 0, 16));
    try t.expectEqual((8000 + 100 + 16 + 255) / 256 + 175, pl.need(8000, 100, 16));
    // A model without a head refuses the head layer by name.
    var no_head = try ultra(&p);
    defer no_head.deinit();
    no_head.mtp_layers = 0;
    p = .{};
    try t.expectError(error.BadQwen4KvPages, pages.Page.of(&no_head, 256, 1, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "no MTP head") != null);
}

test "Qwen4 KV pages: the paged plan refuses a prompt cache sized from free memory" {
    var p: cfg.Problem = .{};
    var c = try ultra(&p);
    defer c.deinit();
    const o: admission.Options = .{ .capacity = 8192, .streams = 4, .budget = std.math.maxInt(u64) };
    try t.expectError(error.BadQwen4KvPages, pages.plan(&c, .cuda, 0, o, .{ .tokens = 256 }, &p));
    try t.expectEqualStrings("TF_QWEN4_KV_PAGES: needs --prompt-cache-gib; the default cache follows free memory", p.name());
    _ = try pages.plan(&c, .cuda, 0, o, fixed256, &p);
}

test "Qwen4 KV pages: no served file imports the paged plan yet" {
    const served = [_][]const u8{ @embedFile("engine.zig"), @embedFile("native_host.zig"), @embedFile("native_admission.zig"), @embedFile("mapped_admission.zig"), @embedFile("state.zig"), @embedFile("cuda_gpu.zig"), @embedFile("lanes_adapter.zig"), @embedFile("snapshot.zig") };
    for (served) |text| try t.expect(std.mem.indexOf(u8, text, "kv_pages") == null);
}
