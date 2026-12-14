//! One rendered PDF page at a time: a scripted render worker answers each call in turn, the sink counts them per page.
const std = @import("std");
const builtin = @import("builtin");
const picture = @import("core").picture;
const jpeg_out = @import("../jpeg_out.zig");
const log = @import("../log.zig");
const pdf = @import("../pdf.zig");
const worker = @import("../pdf_worker.zig");
const run = @import("run.zig");
const types = @import("types.zig");
const budget = @import("budget.zig");
const harness = @import("harness_test.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const Gone = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

/// The script the server starts as its render worker: it reads the request and answers the n-th call with reply<n>.bin.
const script =
    \\#!/bin/sh
    \\cd "$(dirname "$0")" || exit 1
    \\cat >/dev/null
    \\n=$(cat calls 2>/dev/null || echo 0)
    \\echo $((n + 1)) >calls
    \\exec cat "reply$n.bin"
;

/// A worker reply frame for a two-page document: each page at 400 x 400 and 144 DPI with `jpeg` (empty: measured).
fn frame(a: Allocator, indices: []const u32, jpeg: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.append(a, 0);
    for ([_]u32{ @intCast(indices.len), 2 }) |v| try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u32, v)));
    for (indices) |i| {
        for ([_]u32{ i, 400, 400, 144, @intCast(jpeg.len) }) |v| try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u32, v)));
        try out.appendSlice(a, jpeg);
    }
    return out.items;
}

/// Records, as each page reaches the sink, how many times the render worker had been started.
const Order = struct {
    dir: std.Io.Dir,
    calls: std.ArrayList(u32) = .empty,
    indices: std.ArrayList(u32) = .empty,
    widths: std.ArrayList(u32) = .empty,
    doc_pages: std.ArrayList(u32) = .empty,
    fn sink(o: *Order) run.PageSink {
        return .{ .ctx = o, .page = page };
    }
    fn page(ctx: *anyopaque, a: Allocator, _: u32, p: *const types.OcrPage, rgb: picture.Rgb, _: *budget.Encodes, _: *types.Fault) run.Step!void {
        const o: *Order = @ptrCast(@alignCast(ctx));
        const calls: u32 = blk: { // 0 when the count cannot be read, which the test then reports
            const text = o.dir.readFileAlloc(t.io, "calls", a, .limited(64)) catch break :blk 0;
            break :blk std.fmt.parseInt(u32, std.mem.trim(u8, text, " \n"), 10) catch 0;
        };
        try o.calls.append(a, calls);
        try o.indices.append(a, p.index);
        try o.widths.append(a, @intCast(rgb.width));
        try o.doc_pages.append(a, p.doc_pages);
    }
};

test "ocr run: PDF pages are measured first, and page k renders only after page k-1's sink returned" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest; // the worker is POSIX only; Windows renders in process
    log.init(t.io, false);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // the parent opens PDFium before it starts a worker; the pages decode through the pinned libjpeg-turbo
    if (jpeg_out.loadDynLib(pdf.PdfiumFns, .pdfium, a) == null) return error.SkipZigTest;
    const rgb = try a.alloc(u8, 400 * 400 * 3);
    @memset(rgb, 0xC0);
    const jpeg = jpeg_out.encodeRgb(a, rgb, 400, 400, 85) catch |e| return if (e == error.NoLibrary) error.SkipZigTest else e;
    _ = picture.decode(t.io, a, jpeg) catch |e| return switch (e) {
        error.NoJpegLibrary, error.JpegLibraryVersion => error.SkipZigTest,
        else => e,
    };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // call 0 measures both pages (no JPEG bytes); calls 1 and 2 render page 0 and page 1, one page each
    try tmp.dir.writeFile(t.io, .{ .sub_path = "reply0.bin", .data = try frame(a, &.{ 0, 1 }, "") });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "reply1.bin", .data = try frame(a, &.{0}, jpeg) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "reply2.bin", .data = try frame(a, &.{1}, jpeg) });
    // then the same document cut to its first page: call 3 measures page 0 of 2, call 4 renders it
    try tmp.dir.writeFile(t.io, .{ .sub_path = "reply3.bin", .data = try frame(a, &.{0}, "") });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "reply4.bin", .data = try frame(a, &.{0}, jpeg) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "worker", .data = script, .flags = .{ .permissions = .fromMode(0o755) } });
    const saved = worker.server_exe;
    defer worker.server_exe = saved;
    worker.server_exe = try std.fs.path.join(a, &.{ try tmp.dir.realPathFileAlloc(t.io, ".", a), "worker" });
    var h: harness.Harness = .{ .replies = &.{ .{ .text = "text 0 0 10 10\na" }, .{ .text = "text 0 0 10 10\nb" }, .{ .text = "text 0 0 10 10\nc" } } };
    try h.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_pdf = true });
    defer h.stop();
    var order: Order = .{ .dir = tmp.dir };
    var fault: types.Fault = undefined;
    const doc: types.Source = .{ .name = "d", .bytes = pdf.minimal_two_page_pdf, .kind = .pdf, .sel = .{ .all_within = 16 } };
    run.run(h.srv, a, &.{doc}, order.sink(), &fault, Gone{}) catch |e| {
        if (e == error.Faulted) std.debug.print("ocr run: {s}\n", .{fault.message});
        return e;
    };
    try t.expectEqualSlices(u32, &.{ 0, 1 }, order.indices.items);
    try t.expectEqualSlices(u32, &.{ 400, 400 }, order.widths.items);
    // page 0's sink saw the measure and its own render only; page 1 rendered after it returned
    try t.expectEqualSlices(u32, &.{ 2, 3 }, order.calls.items);
    try t.expectEqualSlices(u32, &.{ 2, 2 }, order.doc_pages.items);
    try t.expectEqual(@as(usize, 2), h.next);
    // a cut document reads its first page and still reports both pages to the sink
    var cut: Order = .{ .dir = tmp.dir };
    const first: types.Source = .{ .name = "d", .bytes = pdf.minimal_two_page_pdf, .kind = .pdf, .sel = .{ .first = 1 } };
    try run.run(h.srv, a, &.{first}, cut.sink(), &fault, Gone{});
    try t.expectEqualSlices(u32, &.{0}, cut.indices.items);
    try t.expectEqualSlices(u32, &.{2}, cut.doc_pages.items);
    try t.expectEqual(@as(usize, 3), h.next);
}

test "ocr run: decoded image limits honor lowered, reader default and raised settings" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const Sink = struct {
        widths: std.ArrayList(u32) = .empty,
        heights: std.ArrayList(u32) = .empty,
        fn page(ctx: *anyopaque, al: Allocator, _: u32, p: *const types.OcrPage, _: picture.Rgb, _: *budget.Encodes, _: *types.Fault) run.Step!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            try s.widths.append(al, p.width);
            try s.heights.append(al, p.height);
        }
        fn sink(s: *@This()) run.PageSink {
            return .{ .ctx = s, .page = page };
        }
    };

    const sq = try picture.test_png.solid(a, 512, 512);
    const scan = try picture.test_png.solid(a, 4576, 3900);
    const a4 = try picture.test_png.solid(a, 4960, 7016);
    const sq_src: types.Source = .{ .name = "sq.png", .bytes = sq, .kind = .image, .sel = .{ .all_within = 1 } };
    const scan_src: types.Source = .{ .name = "scan.png", .bytes = scan, .kind = .image, .sel = .{ .all_within = 1 } };
    const a4_src: types.Source = .{ .name = "a4.png", .bytes = a4, .kind = .image, .sel = .{ .all_within = 1 } };

    // geometry == .none (GLM-OCR reader): default preserves 32 MiP (accepts 4576x3900, refuses 4960x7016)
    var h_none: harness.Harness = .{ .replies = &.{.{ .text = "page\nok" }} };
    h_none.reader.?.geometry = .none;
    try h_none.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false });
    defer h_none.stop();
    var s1: Sink = .{};
    var f1: types.Fault = undefined;
    try run.run(h_none.srv, a, &.{scan_src}, s1.sink(), &f1, Gone{});
    try t.expectEqualSlices(u32, &.{4576}, s1.widths.items);
    try t.expectError(error.Faulted, run.run(h_none.srv, a, &.{a4_src}, s1.sink(), &f1, Gone{}));
    try t.expectEqualStrings(picture.problem(error.Oversized), f1.message);

    // lowered --vision-max-pixels 100000 refuses 512x512 before generation and reports resolved ceilings
    var h_low: harness.Harness = .{ .replies = &.{.{ .text = "page\nok" }} };
    h_low.reader.?.geometry = .none;
    try h_low.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 100_000, .pixels_set = true } });
    defer h_low.stop();
    var s2: Sink = .{};
    var f2: types.Fault = undefined;
    try t.expectError(error.Faulted, run.run(h_low.srv, a, &.{sq_src}, s2.sink(), &f2, Gone{}));
    try t.expectEqual(@as(usize, 0), h_low.next);
    try t.expectEqualStrings("image exceeds the limits: 8192 pixels a side, 100000 pixels", f2.message);

    // side-only --vision-max-side 256 on .none reader keeps 32 megapixels default in the refusal text
    var h_side: harness.Harness = .{ .replies = &.{.{ .text = "page\nok" }} };
    h_side.reader.?.geometry = .none;
    try h_side.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_side = 256, .side_set = true } });
    defer h_side.stop();
    var f_side: types.Fault = undefined;
    try t.expectError(error.Faulted, run.run(h_side.srv, a, &.{sq_src}, s2.sink(), &f_side, Gone{}));
    try t.expectEqualStrings("image exceeds the limits: 256 pixels a side, 32 megapixels", f_side.message);

    // explicit default --vision-max-pixels 16777216 on .none reader overrides 32 MiP and names 16 megapixels
    var h_exp: harness.Harness = .{ .replies = &.{.{ .text = "page\nok" }} };
    h_exp.reader.?.geometry = .none;
    try h_exp.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 16 << 20, .pixels_set = true } });
    defer h_exp.stop();
    var f_exp: types.Fault = undefined;
    try t.expectError(error.Faulted, run.run(h_exp.srv, a, &.{scan_src}, s2.sink(), &f_exp, Gone{}));
    try t.expectEqualStrings("image exceeds the limits: 8192 pixels a side, 16 megapixels", f_exp.message);

    // raised --vision-max-pixels 40000000 admits A4 4960x7016 (34.8 MP) through header, decode and chat
    var h_a4: harness.Harness = .{ .replies = &.{.{ .text = "page\na4" }} };
    h_a4.reader.?.geometry = .none;
    try h_a4.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 40_000_000, .pixels_set = true } });
    defer h_a4.stop();
    var s3: Sink = .{};
    var f3: types.Fault = undefined;
    try run.run(h_a4.srv, a, &.{a4_src}, s3.sink(), &f3, Gone{});
    try t.expectEqualSlices(u32, &.{4960}, s3.widths.items);
    try t.expectEqualSlices(u32, &.{7016}, s3.heights.items);

    // geometry == .block (16 MiP reader): default refuses 4576x3900 with legacy text, raised 20M admits it
    var h_blk: harness.Harness = .{ .replies = &.{.{ .text = "text 0 0 10 10\nok" }} };
    try h_blk.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false });
    defer h_blk.stop();
    var s4: Sink = .{};
    var f4: types.Fault = undefined;
    try t.expectError(error.Faulted, run.run(h_blk.srv, a, &.{scan_src}, s4.sink(), &f4, Gone{}));
    try t.expectEqualStrings(picture.problem(error.Oversized), f4.message);
    var h_blk_hi: harness.Harness = .{ .replies = &.{.{ .text = "text 0 0 10 10\nok" }} };
    try h_blk_hi.start(.{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .vision_limits = .{ .max_pixels = 20_000_000, .pixels_set = true } });
    defer h_blk_hi.stop();
    try run.run(h_blk_hi.srv, a, &.{scan_src}, s4.sink(), &f4, Gone{});
    try t.expectEqualSlices(u32, &.{4576}, s4.widths.items);
}
