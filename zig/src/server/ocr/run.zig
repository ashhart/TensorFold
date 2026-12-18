//! The OCR page loop: sources to page images, one greedy generation a page, parsed and validated blocks to a sink.
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const json = @import("json");
const picture = @import("core").picture;
const chat = @import("../chat.zig");
const errors = @import("../errors.zig");
const images = @import("../images.zig");
const messages = @import("../messages.zig");
const http_body = @import("../http_body.zig");
const ids = @import("../ids.zig");
const log = @import("../log.zig");
const pdf = @import("../pdf.zig");
const loop_stop = @import("../loop_stop.zig");
const Server = @import("../server.zig").Server;
const types = @import("types.zig");
const budget = @import("budget.zig");
const geometry = @import("geometry.zig");
const size = @import("size.zig");
const Fault = types.Fault;
const OcrPage = types.OcrPage;
const Source = types.Source;
const Cx = errors.Cx;

/// What every OCR step returns: a fault (details in the request's ``*Fault``), a client that left, or no memory.
pub const Step = types.Faulted || error{ Cancelled, OutOfMemory };

/// The dialect's per-page encoder, called in page order.
pub const PageSink = struct {
    ctx: *anyopaque,
    /// Called once per page while its pixels live; ``source`` indexes ``run``'s sources; encodes go into ``a``.
    page: *const fn (ctx: *anyopaque, a: Allocator, source: u32, page: *const OcrPage, rgb: picture.Rgb, enc: *budget.Encodes, fault: *Fault) Step!void,
};

/// The gate's refusal for a model without a reader (docs/api.md OCR).
pub const no_reader = "this model has no OCR reader; use POST /v1/chat/completions";
/// The gate's refusal for a server started without --vision.
pub const no_vision = "OCR needs image input; start the server with --vision";
/// The decoded-pixel limit of one page: GLM-OCR's processor input limit, the larger of the two reader families'.
pub const max_page_pixels = 32 << 20;

/// The gate's message when the engine has no OCR reader or the server reads no images, else null.
pub fn gateRefusal(srv: *const Server) ?[]const u8 {
    if (srv.info.ocr == null) return no_reader;
    if (srv.info.vision == null) return no_vision;
    return null;
}

fn defaultPageLimits(reader: api.ocr.Ocr) picture.Limits {
    return .{ .side = picture.max_side, .pixels = if (reader.geometry == .none) max_page_pixels else picture.max_pixels };
}

/// Decoded side and pixel limits for one OCR page: explicit server overrides over the reader's default.
pub fn pageLimits(srv: *const Server, reader: api.ocr.Ocr) picture.Limits {
    return srv.config.vision_limits.resolvePictureLimits(defaultPageLimits(reader));
}

/// Refuses as bad input unless the engine has an OCR reader and the server reads images.
pub fn gate(srv: *const Server, a: Allocator, fault: *Fault) Step!void {
    if (gateRefusal(srv)) |m| return fault.fail(a, .bad_input, "{s}", .{m});
}

/// Where a page's encoded image comes from: an image source's bytes, or a measured PDF page rendered just before use.
const Origin = union(enum) { image: []const u8, pdf: struct { bytes: []const u8, width: u32, height: u32 } };
/// One page to read: its source, its index in that source, where its image comes from, its DPI and its pixel count.
const Planned = struct { source: u32, index: u32, origin: Origin, dpi: u32, pixels: u64, doc_pages: u32 = 1 };

/// Reads every page of ``sources`` in order into ``sink``; ``a`` is the request arena, ``gone`` says the client left.
pub fn run(srv: *Server, a: Allocator, sources: []const Source, sink: PageSink, fault: *Fault, gone: anytype) Step!void {
    return runSalted(srv, a, sources, sink, fault, gone, 0);
}

/// The same page loop with the API key's prompt-cache salt, set by the OCR route.
pub fn runSalted(srv: *Server, a: Allocator, sources: []const Source, sink: PageSink, fault: *Fault, gone: anytype, salt: u64) Step!void {
    try gate(srv, a, fault);
    const reader = srv.info.ocr.?;
    const id = try ids.make(a, "ocr-", 24);
    if (gone.check()) return error.Cancelled;
    const pages = try plan(srv, a, sources, fault, gone);
    var total: u64 = 0;
    for (pages) |p| total +|= p.pixels;
    // one limit for the whole request, from every page's pixels, so no encode depends on the order of the pages
    var enc = budget.Encodes.init(total, pages.len);
    for (pages) |p| {
        if (gone.check()) return error.Cancelled;
        try onePage(srv, a, reader, id, p, sink, &enc, fault, gone, salt);
    }
}

/// Every source's pages within one page budget; PDFs are measured here, so a bad page fails before any inference.
fn plan(srv: *const Server, a: Allocator, sources: []const Source, fault: *Fault, gone: anytype) Step![]const Planned {
    var left = budget.Pages.init();
    const cap = left.left;
    // pdf.zig's running budget; images count among its pages, so its page-limit refusal names the request's totals
    var used: pdf.Budget = .{};
    var cx: Cx = .{ .a = a };
    var out: std.ArrayList(Planned) = .empty;
    for (sources, 0..) |s, k| {
        const source: u32 = @intCast(k);
        switch (s.kind) {
            .image => {
                if (!left.take(1)) return overBudget(a, fault, cap);
                used.pdf_pages_used += 1;
                const px = try imagePixels(srv, a, s.bytes, fault);
                try out.append(a, .{ .source = source, .index = 0, .origin = .{ .image = s.bytes }, .dpi = 72, .pixels = px });
            },
            .pdf => {
                if (!srv.config.vision_pdf) return fault.fail(a, .bad_input, "{s}", .{pdf.off_message});
                const sel: pdf.Selection = switch (s.sel) {
                    .all_within => |n| .{ .all_within = @min(n, left.left) },
                    .first => |n| .{ .first = @min(n, left.left) },
                    .list => |l| if (l.len > left.left) return overBudget(a, fault, cap) else s.sel,
                };
                // a client that left must not hold the shared renderer for its deadline
                if (gone.check()) return error.Cancelled;
                // sizes and DPI only: each page renders alone just before its generation (onePage)
                const r = pdf.measurePages(&cx, s.bytes, sel, pdf.ocrCaps(cap), &used, gone) catch |e| return switch (e) {
                    error.Cancelled => error.Cancelled, // it left while another request held the renderer
                    else => |refusal| refused(a, &cx, fault, refusal),
                };
                if (!left.take(@intCast(r.pages.len))) return overBudget(a, fault, cap);
                for (r.pages) |p| {
                    const origin: Origin = .{ .pdf = .{ .bytes = s.bytes, .width = p.width, .height = p.height } };
                    try out.append(a, .{ .source = source, .index = p.index, .origin = origin, .dpi = p.dpi, .pixels = @as(u64, p.width) * p.height, .doc_pages = r.total });
                }
            },
        }
    }
    return out.items;
}

/// An image's pixel count from its header, else from one decode within the page limit (freed at once).
fn imagePixels(srv: *const Server, a: Allocator, bytes: []const u8, fault: *Fault) Step!u64 {
    const limits = pageLimits(srv, srv.info.ocr.?);
    // An over-limit header fails here, before page rendering or generation.
    if (size.of(bytes)) |wh| {
        limits.fits(wh[0], wh[1]) catch |e| return decodeFault(srv, a, fault, limits, e);
        return @as(u64, wh[0]) * wh[1];
    }
    var rgb = picture.decodeWithLimits(srv.io, srv.gpa, bytes, limits) catch |e| return decodeFault(srv, a, fault, limits, e);
    defer rgb.deinit(srv.gpa);
    return @as(u64, rgb.width) * rgb.height;
}

fn decodeFault(srv: *const Server, a: Allocator, fault: *Fault, limits: picture.Limits, e: picture.Error) Step {
    return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Oversized => if (srv.config.vision_limits.sideExplicit() or srv.config.vision_limits.pixelsExplicit())
            fault.fail(a, .bad_input, "image exceeds the limits: {d} pixels a side, {s}", .{ limits.side, try @import("../vision_limits_cli.zig").formatPixels(a, limits.pixels) })
        else
            fault.fail(a, .bad_input, "{s}", .{picture.problem(e)}),
        else => fault.fail(a, .bad_input, "{s}", .{picture.problem(e)}),
    };
}

fn overBudget(a: Allocator, fault: *Fault, cap: u32) Step {
    return fault.fail(a, .bad_input, "a request may read at most {d} pages (TENSORFOLD_MAX_PDF_PAGES); this one selects more", .{cap});
}

fn refused(a: Allocator, cx: *const Cx, fault: *Fault, e: errors.Refused) Step {
    return switch (e) {
        error.Refused => Fault.fromCx(a, cx, fault),
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// One measured PDF page rendered alone into ``pa``; a size other than its measure's is an internal fault.
fn renderOne(a: Allocator, pa: Allocator, doc: []const u8, index: u32, width: u32, height: u32, fault: *Fault, gone: anytype) Step![]const u8 {
    var cx: Cx = .{ .a = pa };
    var used: pdf.Budget = .{};
    const list = [_]u32{index};
    const r = pdf.renderPages(&cx, doc, .{ .list = &list }, pdf.ocrCaps(1), &used, gone) catch |e| return switch (e) {
        error.Cancelled => error.Cancelled, // it left while another request held the renderer
        else => |refusal| refused(a, &cx, fault, refusal),
    };
    if (r.pages.len != 1 or r.pages[0].width != width or r.pages[0].height != height)
        return fault.fail(a, .internal, "page {d}: the rendered page's size differs from its measure", .{index});
    return r.pages[0].jpeg;
}

/// One page in its own arena: decode, generate, parse, validate, then the sink while the pixels live.
fn onePage(srv: *Server, a: Allocator, reader: api.ocr.Ocr, id: []const u8, p: Planned, sink: PageSink, enc: *budget.Encodes, fault: *Fault, gone: anytype, salt: u64) Step!void {
    var arena = std.heap.ArenaAllocator.init(srv.gpa);
    defer arena.deinit();
    const pa = arena.allocator();
    // a PDF page's JPEG lives in the page arena and goes with it, so one rendered page is in memory at a time
    const bytes = switch (p.origin) {
        .image => |b| b,
        .pdf => |doc| try renderOne(a, pa, doc.bytes, p.index, doc.width, doc.height, fault, gone),
    };
    const limits = pageLimits(srv, reader);
    const rgb = picture.decodeWithLimits(srv.io, pa, bytes, limits) catch |e| return decodeFault(srv, a, fault, limits, e);
    const w: u32 = @intCast(rgb.width);
    const h: u32 = @intCast(rgb.height);
    // the budget was planned from the header; pixels that disagree (an EXIF turn keeps the product) fail the request
    if (@min(@as(u64, w) * h, limits.pixels) != p.pixels) return fault.fail(a, .bad_input, "page {d}: the image's header and its pixels disagree", .{p.index});
    var pcx: Cx = .{ .a = pa, .cache_salt = salt };
    const got = try generate(srv, &pcx, a, reader, id, p, bytes, limits, fault, gone);
    const parsed = reader.parse(pa, got.content, .{ .width = w, .height = h }, got.frame) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (e != error.Unreadable) return fault.fail(a, .internal, "page {d}: the OCR reader failed ({s})", .{ p.index, @errorName(e) });
        if (srv.config.confidential) log.line("{s}: page {d}: the model's output does not follow its format", .{ id, p.index }) else log.line("{s}: page {d}: the model's output does not follow its format: {s}", .{ id, p.index, got.content });
        return fault.fail(a, .unreadable, "page {d}: the model's output does not follow its format", .{p.index});
    };
    const blocks = try a.alloc(api.ocr.OcrBlock, parsed.len);
    for (parsed, blocks) |b, *o| {
        const quad: ?api.ocr.Quad = if (b.quad) |q| geometry.validate(q, w, h) catch {
            if (srv.config.confidential) log.line("{s}: page {d}: a box is not finite", .{ id, p.index }) else log.line("{s}: page {d}: a box is not finite: {s}", .{ id, p.index, got.content });
            return fault.fail(a, .unreadable, "page {d}: the model's output has a box that is not finite", .{p.index});
        } else null;
        o.* = .{ .content = try a.dupe(u8, b.content), .quad = quad, .kind = b.kind };
    }
    const page: OcrPage = .{ .index = p.index, .width = w, .height = h, .dpi = p.dpi, .blocks = blocks, .doc_pages = p.doc_pages };
    try sink.page(sink.ctx, a, p.source, &page, rgb, enc, fault);
}

const Generated = struct { content: []const u8, frame: api.Size };

/// The page as one user turn (image, then the reader's prompt) through chat.prepare and chat.generate, greedy.
fn generate(srv: *Server, pcx: *Cx, a: Allocator, reader: api.ocr.Ocr, id: []const u8, p: Planned, bytes: []const u8, limits: picture.Limits, fault: *Fault, gone: anytype) Step!Generated {
    const pa = pcx.a;
    const mime: []const u8 = switch (images.sniff(bytes)) {
        .png => "image/png",
        .jpeg => "image/jpeg",
        .webp => "image/webp",
        else => return fault.fail(a, .bad_input, "{s}", .{picture.problem(error.Invalid)}),
    };
    const turn = try userTurn(pa, try pdf.makeDataUrl(pa, mime, bytes), reader.prompt);
    const normalized = messages.normalizeWith(pcx, turn, "system", srv.needs_user_after_tool, srv.media()) catch |e| return chatFault(a, pcx, fault, e);
    const fields = try json.newObject(pa);
    try fields.put(pa, "enable_thinking", .{ .bool = false });
    try fields.put(pa, "temperature", .{ .float = 0 });
    const input: chat.Input = .{ .messages = normalized, .fields = .{ .object = fields }, .temperature = 0, .fill_room = true, .image_bytes = .{ .each = http_body.limit, .total = http_body.limit }, .image_picture = limits, .id = id };
    const prepared = chat.prepare(srv, pcx, input, gone) catch |e| return chatFault(a, pcx, fault, e);
    const frame = (if (prepared.frames.len > 0) prepared.frames[0] else null) orelse {
        srv.release(prepared.preparing, prepared.request); // generate owns the request only once it is called
        return fault.fail(a, .internal, "the model's image step reported no frame", .{});
    };
    const reply = chat.generate(srv, pcx, prepared, null, gone) catch |e| return chatFault(a, pcx, fault, e);
    finished(a, fault, reply.finish_reason, p.index, gone) catch |e| {
        if (e == error.Faulted and fault.class == .unreadable) if (srv.config.confidential) log.line("{s}: {s}", .{ id, fault.message }) else log.line("{s}: {s}: {s}", .{ id, fault.message, reply.content }); // the message names the page
        return e;
    };
    return .{ .content = reply.content, .frame = frame };
}

/// ``[{"role": "user", "content": [image part, text part]}]``, the text part left out when ``prompt`` is empty.
fn userTurn(a: Allocator, url: []const u8, prompt: []const u8) Allocator.Error!json.Value {
    const inner = try json.newObject(a);
    try inner.put(a, "url", .{ .string = url });
    const image = try json.newObject(a);
    try image.put(a, "type", .{ .string = "image_url" });
    try image.put(a, "image_url", .{ .object = inner });
    var parts: std.ArrayList(json.Value) = .empty;
    try parts.append(a, .{ .object = image });
    if (prompt.len > 0) {
        const text = try json.newObject(a);
        try text.put(a, "type", .{ .string = "text" });
        try text.put(a, "text", .{ .string = prompt });
        try parts.append(a, .{ .object = text });
    }
    const user = try json.newObject(a);
    try user.put(a, "role", .{ .string = "user" });
    try user.put(a, "content", .{ .array = parts.items });
    return .{ .array = try a.dupe(json.Value, &.{.{ .object = user }}) };
}

/// A chat failure as the request's fault; its message is copied into ``a`` before the page arena goes.
fn chatFault(a: Allocator, cx: *const Cx, fault: *Fault, e: chat.Failure) Step {
    return switch (e) {
        error.Refused => Fault.fromCx(a, cx, fault),
        error.Cancelled => error.Cancelled,
        error.OutOfMemory => error.OutOfMemory,
        error.Failed => fault.fail(a, .internal, "{s}", .{if (cx.message.len > 0) cx.message else "the engine failed the page"}),
    };
}

/// Only a reply that stopped on its end token is a finished page; every other finish fails the request.
pub fn finished(a: Allocator, fault: *Fault, reason: []const u8, index: u32, gone: anytype) Step!void {
    if (std.mem.eql(u8, reason, "stop")) return;
    if (std.mem.eql(u8, reason, "length")) return fault.fail(a, .unreadable, "page {d}: the model's output was cut at the context limit", .{index});
    if (std.mem.eql(u8, reason, loop_stop.finish_reason)) return fault.fail(a, .unreadable, "page {d}: the model's output repeated without end", .{index});
    if (std.mem.eql(u8, reason, "cancelled")) {
        if (gone.check()) return error.Cancelled;
        fault.* = .{ .class = .capacity, .message = "the engine stopped the page; retry", .retry_after = 1 }; // it closed or drained
        return error.Faulted;
    }
    return fault.fail(a, .internal, "page {d}: the engine ended the page with finish reason {s}", .{ index, reason });
}
