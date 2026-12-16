//! Image input (--vision): image_url parts to the engine's tower input, the prompt's placeholders to image tokens.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const messages_mod = @import("messages.zig");
const model_text = @import("model_text.zig");
const media_fetch = @import("media_fetch.zig");
const videos = @import("videos.zig");
const image_key = @import("image_key.zig");
const image_pieces = @import("image_pieces.zig");
const Value = json.Value;
const Cx = errors.Cx;

/// images.py's limits: an image's and a request's encoded bytes, and the visual tokens of a low-detail image.
pub const max_image_bytes = 10 << 20;
pub const max_request_bytes = 20 << 20;
const low_detail_tokens = 256;

fn fastExpandEnabled() bool {
    const raw = std.c.getenv("TF_THOR_V166_MP4_FAST_EXPAND") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

// ---------------------------------------------------------------------------
// V16.6 Persistent Zero-Idle-CPU Expand Worker Pool (replaces per-request thread spawns)
// ---------------------------------------------------------------------------

var pool_io: std.Io.Threaded = .init_single_threaded;

const ExpandPool = struct {
    const max_bg_workers: usize = 7; // + caller thread = 8 parallel workers

    busy: std.atomic.Mutex = .unlocked,
    mu: std.Io.Mutex = .init,
    work_cv: std.Io.Condition = .init,
    done_cv: std.Io.Condition = .init,
    spawned: bool = false,
    worker_count: usize = 0,
    gen: u64 = 0,
    ctx: ?*anyopaque = null,
    task_fn: ?*const fn (*anyopaque, usize) void = null,
    count: usize = 0,
    next: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),

    fn ensureSpawned(self: *ExpandPool) void {
        self.mu.lockUncancelable(pool_io.io());
        defer self.mu.unlock(pool_io.io());
        if (self.spawned) return;
        self.spawned = true;
        for (0..max_bg_workers) |_| {
            const th = std.Thread.spawn(.{}, workerLoop, .{self}) catch break;
            th.detach();
            self.worker_count += 1;
        }
    }

    fn workerLoop(self: *ExpandPool) void {
        var seen_gen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(pool_io.io());
            while (self.gen == seen_gen) {
                self.work_cv.waitUncancelable(pool_io.io(), &self.mu);
            }
            seen_gen = self.gen;
            const ctx = self.ctx.?;
            const func = self.task_fn.?;
            const total = self.count;
            self.mu.unlock(pool_io.io());

            var finished_here: usize = 0;
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= total) break;
                func(ctx, idx);
                finished_here += 1;
            }
            if (finished_here > 0) {
                const prev = self.done.fetchAdd(finished_here, .release);
                if (prev + finished_here == total) {
                    self.mu.lockUncancelable(pool_io.io());
                    self.done_cv.signal(pool_io.io());
                    self.mu.unlock(pool_io.io());
                }
            }
        }
    }

    fn parallelFor(self: *ExpandPool, total: usize, ctx: *anyopaque, task_fn: *const fn (*anyopaque, usize) void) void {
        if (total == 0) return;
        if (total == 1) {
            task_fn(ctx, 0);
            return;
        }
        // If another concurrent HTTP request owns the pool, run inline without blocking or deadlocking.
        if (!self.busy.tryLock()) {
            for (0..total) |i| task_fn(ctx, i);
            return;
        }
        defer self.busy.unlock();
        self.ensureSpawned();
        if (self.worker_count == 0) {
            for (0..total) |i| task_fn(ctx, i);
            return;
        }

        self.mu.lockUncancelable(pool_io.io());
        self.ctx = ctx;
        self.task_fn = task_fn;
        self.count = total;
        self.next.store(0, .monotonic);
        self.done.store(0, .monotonic);
        self.gen +%= 1;
        self.work_cv.broadcast(pool_io.io());
        self.mu.unlock(pool_io.io());

        var finished_here: usize = 0;
        while (true) {
            const idx = self.next.fetchAdd(1, .monotonic);
            if (idx >= total) break;
            task_fn(ctx, idx);
            finished_here += 1;
        }
        if (finished_here > 0) {
            _ = self.done.fetchAdd(finished_here, .release);
        }

        if (self.done.load(.acquire) < total) {
            self.mu.lockUncancelable(pool_io.io());
            while (self.done.load(.acquire) < total) {
                self.done_cv.waitUncancelable(pool_io.io(), &self.mu);
            }
            self.mu.unlock(pool_io.io());
        }
    }
};

var global_expand_pool: ExpandPool = .{};

fn v19LruFastEnabled() bool {
    const raw = std.c.getenv("TF_THOR_V19_VIDEO_LRU_FAST") orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

const Base64CacheEntry = struct {
    valid: bool = false,
    h_lo: u64 = 0,
    h_hi: u64 = 0,
    payload_len: usize = 0,
    decoded: []u8 = &.{},
};

const Base64Cache = struct {
    mu: std.Io.Mutex = .init,
    entries: [64]Base64CacheEntry = @splat(.{}),
    cursor: usize = 0,

    fn hashPayload(payload: []const u8) struct { u64, u64 } {
        return .{
            std.hash.Wyhash.hash(0x243f6a8885a308d3, payload),
            std.hash.Wyhash.hash(0x13198a2e03707344, payload),
        };
    }

    fn lookupCopy(self: *Base64Cache, a: std.mem.Allocator, h_lo: u64, h_hi: u64, payload_len: usize, max: usize) !?[]u8 {
        self.mu.lockUncancelable(pool_io.io());
        defer self.mu.unlock(pool_io.io());
        for (self.entries) |e| {
            if (e.valid and e.payload_len == payload_len and e.h_lo == h_lo and e.h_hi == h_hi) {
                if (e.decoded.len == 0 or e.decoded.len > max) return null;
                return try a.dupe(u8, e.decoded);
            }
        }
        return null;
    }

    fn insert(self: *Base64Cache, h_lo: u64, h_hi: u64, payload_len: usize, decoded: []const u8) void {
        const copy = std.heap.page_allocator.dupe(u8, decoded) catch return;
        self.mu.lockUncancelable(pool_io.io());
        defer self.mu.unlock(pool_io.io());
        if (self.entries[self.cursor].valid and self.entries[self.cursor].decoded.len > 0) {
            std.heap.page_allocator.free(self.entries[self.cursor].decoded);
        }
        self.entries[self.cursor] = .{
            .valid = true,
            .h_lo = h_lo,
            .h_hi = h_hi,
            .payload_len = payload_len,
            .decoded = copy,
        };
        self.cursor = (self.cursor + 1) % self.entries.len;
    }
};

var global_b64_cache: Base64Cache = .{};

/// Parallel chunked standard base64 decode for large payloads (bit-exact with `std.base64.standard.Decoder.decode`).
fn decodeBase64Parallel(out: []u8, payload: []const u8) error{ InvalidCharacter, InvalidPadding, NoSpaceLeft }!void {
    const d = std.base64.standard.Decoder;
    // Keep last 4-char quantum (may contain '=' padding) on caller thread; parallelize all earlier 4-char quads.
    const full_quads = (payload.len / 4) -| 1;
    if (full_quads < 16384) {
        return d.decode(out, payload);
    }
    const n_chunks: usize = @min(@as(usize, 8), (full_quads + 4095) / 4096);
    const quads_per_chunk = (full_quads + n_chunks - 1) / n_chunks;
    const B64Ctx = struct {
        out: []u8,
        payload: []const u8,
        full_quads: usize,
        quads_per_chunk: usize,
        failed: std.atomic.Value(u8) = .init(0),

        fn run(ptr: *anyopaque, ci: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const q0 = ci * self.quads_per_chunk;
            const q1 = @min(self.full_quads, q0 + self.quads_per_chunk);
            if (q0 >= q1) return;
            std.base64.standard.Decoder.decode(
                self.out[q0 * 3 .. q1 * 3],
                self.payload[q0 * 4 .. q1 * 4],
            ) catch {
                self.failed.store(1, .release);
            };
        }
    };
    var bctx: B64Ctx = .{
        .out = out,
        .payload = payload,
        .full_quads = full_quads,
        .quads_per_chunk = quads_per_chunk,
    };
    global_expand_pool.parallelFor(n_chunks, &bctx, B64Ctx.run);
    if (bctx.failed.load(.acquire) != 0) return error.InvalidCharacter;
    const tail_in = payload[full_quads * 4 ..];
    const tail_out = out[full_quads * 3 ..];
    try d.decode(tail_out, tail_in);
}

/// A request's encoded image bytes: each image's and all of them together; the defaults are chat's.
pub const ByteLimits = struct {
    each: usize = max_image_bytes,
    total: usize = max_request_bytes,

    /// Chat's own limits, whose refusals keep images.py's words; a route with its own limits gets refusals naming them.
    pub fn isChat(l: ByteLimits) bool {
        return l.each == max_image_bytes and l.total == max_request_bytes;
    }
};

pub const Expanded = struct {
    ids: []const u32,
    history_len: usize,
    images: []const api.Image,
    cache_key: []const u32, // one compact word per model row; the core also checks exact Image metadata
    frames: []const ?api.Size = &.{}, // one per image part, in part order: the size its tower input was resized to
};

/// `bytes` as the refusals name it: "10 MB", "10.5 MB" for a part of one, or "2 bytes" below a tenth of one.
fn megabytes(a: std.mem.Allocator, bytes: usize) error{OutOfMemory}![]const u8 {
    const mb = 1 << 20;
    if (bytes % mb == 0) return std.fmt.allocPrint(a, "{d} MB", .{bytes / mb});
    if (bytes < mb / 10) return std.fmt.allocPrint(a, "{d} bytes", .{bytes});
    return std.fmt.allocPrint(a, "{d:.1} MB", .{@as(f64, @floatFromInt(bytes)) / mb});
}

const Part = struct { video: bool = false, url: []const u8, low: bool = false };

/// The image and video parts of normalized `messages`, in the order the template meets them.
fn parts(cx: *Cx, messages: Value, image_type: []const u8) errors.Refused![]const Part {
    var out: std.ArrayList(Part) = .empty;
    if (messages != .array) return out.items;
    for (messages.array) |m| {
        const content = m.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array) |p| {
            const kind = p.get("type") orelse continue;
            if (kind != .string) continue;
            if (std.mem.eql(u8, kind.string, "image_url") or std.mem.eql(u8, kind.string, image_type)) {
                const iu = p.get("image_url").?;
                const detail = iu.get("detail");
                try out.append(cx.a, .{ .url = iu.get("url").?.string, .low = detail != null and std.mem.eql(u8, detail.?.string, "low") });
            } else if (std.mem.eql(u8, kind.string, "video_url")) {
                try out.append(cx.a, .{ .video = true, .url = p.get("video_url").?.get("url").?.string });
            }
        }
    }
    return out.items;
}

/// --vision-urls: how a public HTTPS image's bytes are fetched (media_fetch.zig, or a test's fixtures).
pub const Fetch = struct {
    ctx: ?*anyopaque = null,
    io: std.Io,
    get: *const fn (ctx: ?*anyopaque, a: std.mem.Allocator, io: std.Io, url: []const u8, max_bytes: usize, deadline: std.Io.Timestamp, media: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8,

    /// The network, as media_fetch checks it.
    pub fn network(io: std.Io) Fetch {
        return .{ .io = io, .get = struct {
            fn get(_: ?*anyopaque, a: std.mem.Allocator, i: std.Io, url: []const u8, max_bytes: usize, deadline: std.Io.Timestamp, media: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8 {
                return (try media_fetch.fetch(a, i, url, max_bytes, deadline, media, f)).data;
            }
        }.get };
    }
};

/// An image part's bytes within `limits`, `used` already taken: a data URL's, or with --vision-urls an HTTPS URL's.
pub fn sourceBytes(cx: *Cx, fetch: ?Fetch, url: []const u8, limits: ByteLimits, used: usize, deadline: std.Io.Timestamp) errors.Refused![]const u8 {
    const limit = @min(limits.each, limits.total - used);
    if (std.ascii.startsWithIgnoreCase(url, "data:")) {
        if (limits.isChat()) { // images.py's words: the image's own cap, then the request's 20 MB
            const bytes = try dataBytes(cx, url);
            if (bytes.len > limit) return cx.refuse("the request's images exceed 20 MB encoded");
            return bytes;
        }
        return dataBytesOf(cx, url, limit, "image") catch |e| {
            // a size refusal names the limit in use
            if (e != error.Refused or !std.mem.endsWith(u8, cx.message, "the encoded byte limit")) return e;
            return cx.refuse(try std.fmt.allocPrint(cx.a, "{s} of {s}", .{ cx.message, try megabytes(cx.a, limit) }));
        };
    }
    if (!std.mem.startsWith(u8, url, "https://")) return cx.refuse("images require data URLs or public HTTPS URLs");
    const f = fetch orelse return cx.refuse("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls");
    if (url.len > media_fetch.max_url_chars) return cx.refuse("image URL is too long");
    var failure: media_fetch.Failure = .{};
    const bytes = f.get(f.ctx, cx.a, f.io, url, limit, media_fetch.within(f.io, deadline, media_fetch.timeout_s), &media_fetch.image_media, &failure) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Media => return cx.refuse(failure.text),
    };
    if (bytes.len == 0) return cx.refuse("image is empty or exceeds the encoded byte limit");
    return bytes;
}

/// A data URL's bytes (base64 or percent-encoded).
pub fn dataBytes(cx: *Cx, url: []const u8) errors.Refused![]const u8 {
    return dataBytesOf(cx, url, max_image_bytes, "image");
}

/// A data URL's bytes, at most `max` of them; `noun` names the medium in the refusals.
pub fn dataBytesOf(cx: *Cx, url: []const u8, max: usize, comptime noun: []const u8) errors.Refused![]const u8 {
    if (!std.ascii.startsWithIgnoreCase(url, "data:")) return cx.refuse("invalid " ++ noun ++ " data URL");
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return cx.refuse("invalid " ++ noun ++ " data URL");
    const header = url[5..comma];
    const payload = url[comma + 1 ..];
    if (header.len > 256) return cx.refuse("invalid " ++ noun ++ " data URL");
    var it = std.mem.splitScalar(u8, header, ';');
    _ = it.next();
    const enc = it.next();
    if (it.next() != null or (enc != null and !std.ascii.eqlIgnoreCase(enc.?, "base64"))) return cx.refuse(noun ++ " data URL supports only optional base64 encoding");
    if (enc != null) {
        if (payload.len > 4 * ((max + 2) / 3)) return cx.refuse(noun ++ " data URL exceeds the encoded byte limit");
        const use_b64_cache = v19LruFastEnabled() and payload.len > 0 and payload.len <= 2 * 1024 * 1024;
        var b64_h: struct { u64, u64 } = .{ 0, 0 };
        if (use_b64_cache) {
            b64_h = Base64Cache.hashPayload(payload);
            if (try global_b64_cache.lookupCopy(cx.a, b64_h[0], b64_h[1], payload.len, max)) |hit| {
                return hit;
            }
        }
        const d = std.base64.standard.Decoder;
        const n = d.calcSizeForSlice(payload) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
        const out = try cx.a.alloc(u8, n);
        if (fastExpandEnabled() and payload.len >= 256 * 1024) {
            decodeBase64Parallel(out, payload) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
        } else {
            d.decode(out, payload) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
        }
        if (out.len == 0 or out.len > max) return cx.refuse(noun ++ " is empty or exceeds the encoded byte limit");
        if (use_b64_cache) {
            global_b64_cache.insert(b64_h[0], b64_h[1], payload.len, out);
        }
        return out;
    }
    if (payload.len > max * 3) return cx.refuse(noun ++ " data URL exceeds the encoded byte limit");
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < payload.len) : (i += 1) {
        if (payload[i] == '%' and i + 2 < payload.len) {
            const b = std.fmt.parseInt(u8, payload[i + 1 .. i + 3], 16) catch return cx.refuse("invalid " ++ noun ++ " data URL encoding");
            try out.append(cx.a, b);
            i += 2;
        } else try out.append(cx.a, payload[i]);
    }
    if (out.items.len == 0 or out.items.len > max) return cx.refuse(noun ++ " is empty or exceeds the encoded byte limit");
    return out.items;
}

pub const Format = enum { png, jpeg, gif, webp, other };

/// The image's format from its first bytes, before any decoder sees it.
pub fn sniff(bytes: []const u8) Format {
    if (std.mem.startsWith(u8, bytes, "\x89PNG\r\n\x1a\n")) return .png;
    if (std.mem.startsWith(u8, bytes, "\xff\xd8\xff")) return .jpeg;
    if (std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a")) return .gif;
    if (bytes.len >= 12 and std.mem.eql(u8, bytes[0..4], "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP")) return .webp;
    return .other;
}

fn refusal(cx: *Cx, v: api.Vision, i: usize, each: usize, err: anyerror) errors.Refused {
    if (v.explain) |words| if (words(err)) |w| return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: {s}", .{ i + 1, w }));
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Oversized => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} exceeds the limits: {s} encoded, 8192 pixels a side, 16 megapixels", .{ i + 1, try megabytes(cx.a, each) })),
        error.Animated => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: animated and multipage images are unsupported; send a single frame", .{i + 1})),
        error.ImageTooSmall => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d}: the visual-token budget is too small for an image", .{i + 1})),
        else => cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} could not be decoded; send PNG, JPEG or WebP", .{i + 1})),
    };
}

/// The prompt with image placeholders expanded to tokens and video ones to frame groups, its images and cache ids.
pub fn expand(vision: ?api.Vision, fetch: ?Fetch, text: model_text.Text, cx: *Cx, messages: Value, ids: []const u32, history_len: usize) errors.Refused!?Expanded {
    return expandWith(vision, fetch, text, cx, messages, ids, history_len, .{});
}

const LockedAllocator = struct {
    child: std.mem.Allocator,
    mu: std.atomic.Mutex = .unlocked,

    fn allocator(self: *LockedAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn lock(self: *LockedAllocator) void {
        while (!self.mu.tryLock()) std.atomic.spinLoopHint();
    }
    fn alloc(ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(ptr));
        self.lock();
        defer self.mu.unlock();
        return self.child.rawAlloc(len, alignment, ret_addr);
    }
    fn resize(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *LockedAllocator = @ptrCast(@alignCast(ptr));
        self.lock();
        defer self.mu.unlock();
        return self.child.rawResize(buf, alignment, new_len, ret_addr);
    }
    fn remap(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *LockedAllocator = @ptrCast(@alignCast(ptr));
        self.lock();
        defer self.mu.unlock();
        return self.child.rawRemap(buf, alignment, new_len, ret_addr);
    }
    fn free(ptr: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *LockedAllocator = @ptrCast(@alignCast(ptr));
        self.lock();
        defer self.mu.unlock();
        self.child.rawFree(buf, alignment, ret_addr);
    }
};

const ImgJob = struct {
    bytes: []const u8,
    b64_payload: ?[]const u8 = null,
    b64_out: ?[]u8 = null,
    b64_err: bool = false,
    bad_format: bool = false,
    cap: u32,
    out: api.PreparedImage = undefined,
    err: ?anyerror = null,
};

fn prepareImageRange(v: api.Vision, alloc: std.mem.Allocator, jobs: []ImgJob, start: usize, end: usize) void {
    for (start..end) |i| {
        jobs[i].out = v.prepare(v.ctx, alloc, jobs[i].bytes, jobs[i].cap) catch |e| {
            jobs[i].err = e;
            continue;
        };
    }
}

/// Parse a base64 `data:` image URL header & decoded length without decoding the body (returns null if non-base64/invalid).
fn tryParseBase64DataUrl(url: []const u8) ?struct { payload: []const u8, decoded_len: usize } {
    if (!std.ascii.startsWithIgnoreCase(url, "data:")) return null;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return null;
    const header = url[5..comma];
    const payload = url[comma + 1 ..];
    if (header.len > 256) return null;
    var it = std.mem.splitScalar(u8, header, ';');
    _ = it.next();
    const enc = it.next() orelse return null;
    if (it.next() != null or !std.ascii.eqlIgnoreCase(enc, "base64")) return null;
    const n = std.base64.standard.Decoder.calcSizeForSlice(payload) catch return null;
    if (n == 0) return null;
    return .{ .payload = payload, .decoded_len = n };
}

/// `expand` with the request's own encoded-byte limits in place of chat's.
pub fn expandWith(vision: ?api.Vision, fetch: ?Fetch, text: model_text.Text, cx: *Cx, messages: Value, ids: []const u32, history_len: usize, limits: ByteLimits) errors.Refused!?Expanded {
    const v = vision orelse return null;
    const ps = try parts(cx, messages, v.part_type);
    var n_images: usize = 0;
    for (ps) |p| n_images += @intFromBool(!p.video);
    const n_videos = ps.len - n_images;
    const video_token: ?u32 = if (v.video) |o| o.video_token else null;
    // the template's placeholders alone, one per part (request text cannot match a marker)
    var marks: usize = 0;
    var video_marks: usize = 0;
    for (ids) |t| {
        marks += @intFromBool(t == v.image_token);
        video_marks += @intFromBool(video_token != null and t == video_token.?);
    }
    // none at all: the template has no image path (it swaps media parts for text), a configuration problem
    if (marks == 0 and n_images > 0) return cx.fail(.server, "the chat template wrote no image placeholder for {d} image part{s}; a template that turns media parts into text has no image path: serve with --chat-template naming one that writes the image token", .{ n_images, if (n_images == 1) "" else "s" });
    if (marks != n_images) return cx.fail(.server, "the chat template wrote {d} image placeholders for {d} image parts", .{ marks, n_images });
    if (video_marks != n_videos) return cx.fail(.server, "the chat template wrote {d} video placeholders for {d} video parts", .{ video_marks, n_videos });
    if (ps.len == 0) return null;
    if (n_images > v.max_images) return cx.refuse(try std.fmt.allocPrint(cx.a, "a request may hold at most {d} images (--vision-max-images); it has {d}", .{ v.max_images, n_images }));
    if (v.video) |o| if (n_videos > o.max_videos) return cx.refuse(try std.fmt.allocPrint(cx.a, "a request supports at most {d} videos", .{o.max_videos}));
    // the tokens one image takes: --vision-image-share request splits by this request's count, fixed by the image limit
    const budget: u32 = if (n_images == 0) 0 else switch (v.image_share) {
        .request => v.image_tokens / @as(u32, @intCast(n_images)),
        .fixed => v.image_tokens / v.max_images,
    };
    if (n_images > 0 and budget < 1) return switch (v.image_share) {
        .request => cx.refuse("the image count exceeds the visual-token budget"),
        .fixed => cx.refuse(try std.fmt.allocPrint(cx.a, "image 1: the visual-token budget (--vision-image-tokens {d}) leaves no share for {d} images (--vision-max-images)", .{ v.image_tokens, v.max_images })),
    };
    const prepared = try cx.a.alloc(api.PreparedImage, n_images);
    const frames = try cx.a.alloc(?api.Size, n_images);
    const clips = try cx.a.alloc(api.PreparedVideo, n_videos);
    var bytes_total: usize = 0;
    // every URL's download inside one request's seconds (images.py total_timeout_seconds, videos.py's)
    const deadline: std.Io.Timestamp = if (fetch) |f| std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(media_fetch.total_s)) else .{ .nanoseconds = 0 };
    var video_budget: videos.Budget = .{ .deadline = if (fetch) |f| std.Io.Clock.awake.now(f.io).addDuration(.fromSeconds(videos.total_s)) else .{ .nanoseconds = 0 } };
    if (n_images >= 2 and n_videos == 0) {
        const jobs = try cx.a.alloc(ImgJob, n_images);
        const fast_expand = fastExpandEnabled();
        // Fast path: if all parts are valid-header base64 data URLs within limits, run base64 decode + sniff + prepare
        // in parallel on the persistent worker pool while keeping exact sequential error/limit ordering!
        var all_b64_fast = fast_expand;
        if (all_b64_fast) {
            var probe_total: usize = 0;
            for (ps, 0..) |p, i| {
                const parsed = tryParseBase64DataUrl(p.url) orelse {
                    all_b64_fast = false;
                    break;
                };
                const limit = @min(limits.each, limits.total -| probe_total);
                if (parsed.decoded_len > limit or parsed.payload.len > 4 * ((limit + 2) / 3)) {
                    all_b64_fast = false;
                    break;
                }
                probe_total += parsed.decoded_len;
                const out_buf = try cx.a.alloc(u8, parsed.decoded_len);
                jobs[i] = .{
                    .bytes = out_buf,
                    .b64_payload = parsed.payload,
                    .b64_out = out_buf,
                    .cap = if (p.low) @min(budget, low_detail_tokens) else budget,
                };
            }
            if (all_b64_fast) bytes_total = probe_total;
        }
        if (all_b64_fast) {
            var locked: LockedAllocator = .{ .child = cx.a };
            const alloc = locked.allocator();
            const PoolCtx = struct {
                v: api.Vision,
                alloc: std.mem.Allocator,
                jobs: []ImgJob,
                fn run(ptr: *anyopaque, idx: usize) void {
                    const self: *@This() = @ptrCast(@alignCast(ptr));
                    const j = &self.jobs[idx];
                    std.base64.standard.Decoder.decode(j.b64_out.?, j.b64_payload.?) catch {
                        j.b64_err = true;
                        return;
                    };
                    switch (sniff(j.bytes)) {
                        .png, .jpeg, .webp => {},
                        .gif, .other => {
                            j.bad_format = true;
                            return;
                        },
                    }
                    j.out = self.v.prepare(self.v.ctx, self.alloc, j.bytes, j.cap) catch |e| {
                        j.err = e;
                        return;
                    };
                }
            };
            var pctx: PoolCtx = .{ .v = v, .alloc = alloc, .jobs = jobs };
            global_expand_pool.parallelFor(n_images, &pctx, PoolCtx.run);
            for (jobs, 0..) |j, i| {
                if (j.b64_err) return cx.refuse("invalid image data URL encoding");
                if (j.bad_format) return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} is not PNG, JPEG or WebP; send one of those", .{i + 1}));
                if (j.err) |e| return refusal(cx, v, i, limits.each, e);
                prepared[i] = j.out;
                if (prepared[i].tokens == 0 or prepared[i].tokens > j.cap) return cx.refuse("the image processor exceeded the per-image visual-token budget");
                frames[i] = prepared[i].frame;
            }
        } else {
            // Sequential byte fetch & format validation keeps exact byte-limit/order refusals; decode/resize/patchify in parallel!
            var ii: usize = 0;
            for (ps) |p| {
                const i = ii;
                ii += 1;
                const bytes = try sourceBytes(cx, fetch, p.url, limits, bytes_total, deadline);
                bytes_total += bytes.len;
                switch (sniff(bytes)) {
                    .png, .jpeg, .webp => {},
                    .gif, .other => return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} is not PNG, JPEG or WebP; send one of those", .{i + 1})),
                }
                jobs[i] = .{ .bytes = bytes, .cap = if (p.low) @min(budget, low_detail_tokens) else budget };
            }
            var locked: LockedAllocator = .{ .child = cx.a };
            const alloc = locked.allocator();
            if (fast_expand) {
                const PoolCtx = struct {
                    v: api.Vision,
                    alloc: std.mem.Allocator,
                    jobs: []ImgJob,
                    fn run(ptr: *anyopaque, idx: usize) void {
                        const self: *@This() = @ptrCast(@alignCast(ptr));
                        self.jobs[idx].out = self.v.prepare(self.v.ctx, self.alloc, self.jobs[idx].bytes, self.jobs[idx].cap) catch |e| {
                            self.jobs[idx].err = e;
                            return;
                        };
                    }
                };
                var pctx: PoolCtx = .{ .v = v, .alloc = alloc, .jobs = jobs };
                global_expand_pool.parallelFor(n_images, &pctx, PoolCtx.run);
            } else {
                const nw: usize = @min(@as(usize, 8), n_images);
                var threads: [7]?std.Thread = @splat(null);
                const chunk = (n_images + nw - 1) / nw;
                for (1..nw) |wi| {
                    const start = wi * chunk;
                    const end = @min(n_images, start + chunk);
                    if (start >= end) continue;
                    threads[wi - 1] = std.Thread.spawn(.{}, prepareImageRange, .{ v, alloc, jobs, start, end }) catch blk: {
                        prepareImageRange(v, alloc, jobs, start, end);
                        break :blk null;
                    };
                }
                prepareImageRange(v, alloc, jobs, 0, @min(n_images, chunk));
                for (threads) |th| if (th) |x| x.join();
            }
            for (jobs, 0..) |j, i| {
                if (j.err) |e| return refusal(cx, v, i, limits.each, e);
                prepared[i] = j.out;
                if (prepared[i].tokens == 0 or prepared[i].tokens > j.cap) return cx.refuse("the image processor exceeded the per-image visual-token budget");
                frames[i] = prepared[i].frame;
            }
        }
    } else {
        var ii: usize = 0;
        var vi: usize = 0;
        for (ps) |p| {
            if (p.video) {
                const o = v.video.?;
                clips[vi] = try videos.prepare(cx, o, v.ctx, fetch, p.url, vi, o.video_tokens / @as(u32, @intCast(n_videos)), &video_budget);
                vi += 1;
                continue;
            }
            const i = ii;
            ii += 1;
            const bytes = try sourceBytes(cx, fetch, p.url, limits, bytes_total, deadline);
            bytes_total += bytes.len;
            switch (sniff(bytes)) { // the Python frontend's formats (images.py: JPEG, PNG, WebP)
                .png, .jpeg, .webp => {},
                .gif, .other => return cx.refuse(try std.fmt.allocPrint(cx.a, "image {d} is not PNG, JPEG or WebP; send one of those", .{i + 1})),
            }
            const cap = if (p.low) @min(budget, low_detail_tokens) else budget;
            prepared[i] = v.prepare(v.ctx, cx.a, bytes, cap) catch |e| return refusal(cx, v, i, limits.each, e);
            if (prepared[i].tokens == 0 or prepared[i].tokens > cap) return cx.refuse("the image processor exceeded the per-image visual-token budget");
            frames[i] = prepared[i].frame;
        }
    }
    var out_ids: std.ArrayList(u32) = .empty;
    var key: std.ArrayList(u32) = .empty;
    var imgs: std.ArrayList(api.Image) = .empty;
    var hist = history_len;
    var k: usize = 0;
    var kv: usize = 0;
    var close: ?u32 = null; // the cache word an image gives the marker right after its rows
    for (ids, 0..) |t, src| {
        const before = out_ids.items.len;
        const after = close;
        close = null;
        if (t == v.image_token and prepared[k].pieces.len > 0) {
            try image_pieces.place(cx.a, &out_ids, &key, &imgs, t, prepared[k]);
            k += 1;
        } else if (t == v.image_token) {
            const img = prepared[k];
            k += 1;
            if (v.wrap) |w| try both(cx.a, &out_ids, &key, w[0]);
            try placeImage(cx.a, &out_ids, &key, &imgs, t, img, v.wrap != null or (src > 0 and image_key.isMarker(v, ids[src - 1])));
            if (v.wrap) |w| { // the server's own wrapper closes the image: its word carries the identity's other half
                try out_ids.append(cx.a, w[1]);
                try key.append(cx.a, image_key.close(img.hash));
            } else close = image_key.close(img.hash);
        } else if (video_token != null and t == video_token.?) {
            const o = v.video.?;
            const clip = clips[kv];
            kv += 1;
            for (clip.groups, clip.times, 0..) |g, secs, gi| {
                if (clip.labels.len > gi) { // the family's own words before the group, its time among them
                    const words = text.encodePlain(cx.a, clip.labels[gi]) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's label", .{});
                    try out_ids.appendSlice(cx.a, words);
                    try key.appendSlice(cx.a, words);
                }
                if (clip.labels.len == 0 and o.time_first != null) try appendTime(cx, text, &out_ids, &key, secs, true);
                try out_ids.append(cx.a, o.group_open);
                try key.append(cx.a, o.group_open);
                try placeImage(cx.a, &out_ids, &key, &imgs, o.time_first orelse v.image_token, g, true);
                try out_ids.append(cx.a, o.group_close);
                try key.append(cx.a, image_key.close(g.hash));
                if (clip.labels.len > 0) continue;
                if (o.time_first == null) try appendTime(cx, text, &out_ids, &key, secs, false);
            }
        } else {
            try out_ids.append(cx.a, t);
            try key.append(cx.a, if (after != null and image_key.isMarker(v, t)) after.? else t);
        }
        if (src < history_len) hist += out_ids.items.len - before - 1;
    }
    return .{ .ids = out_ids.items, .history_len = hist, .images = imgs.items, .cache_key = key.items, .frames = frames };
}

/// A video group's time as text at the end of `ids`; Qwen's "<X.Y seconds>" when `angle`.
fn appendTime(cx: *Cx, text: model_text.Text, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), secs: f64, angle: bool) errors.Refused!void {
    var buf: [64]u8 = undefined;
    var wrapped: [66]u8 = undefined;
    const words = videos.seconds(&buf, secs) catch unreachable; // a time within the hour's limit
    const shown = if (angle) std.fmt.bufPrint(&wrapped, "<{s}>", .{words}) catch unreachable else words;
    const time = text.encodePlain(cx.a, shown) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.fail(.server, "the tokenizer could not encode a video group's time", .{});
    try ids.appendSlice(cx.a, time);
    try key.appendSlice(cx.a, time);
}

/// Appends a token to the prompt and its cache key alike.
pub fn both(a: std.mem.Allocator, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), t: u32) !void {
    try ids.append(a, t);
    try key.append(a, t);
}

/// Appends one image's rows, its engine entry and its cache words; `named`: the word before them is its marker's.
fn placeImage(a: std.mem.Allocator, ids: *std.ArrayList(u32), key: *std.ArrayList(u32), imgs: *std.ArrayList(api.Image), token: u32, img: api.PreparedImage, named: bool) !void {
    if (named) key.items[key.items.len - 1] = image_key.open(img.hash);
    try imgs.append(a, .{ .pixels = img.pixels, .gh = img.gh, .gw = img.gw, .at = @intCast(ids.items.len), .tokens = img.tokens, .content_size = img.content_size, .hash = img.hash, .raw = img.raw });
    for (0..img.tokens) |j| {
        try ids.append(a, token);
        try key.append(a, image_key.row(img.hash, j));
    }
}

test "data URLs decode; remote URLs are refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    try std.testing.expectEqualStrings("hi!", try dataBytes(&cx, "data:image/png;base64,aGkh"));
    try std.testing.expectEqualStrings("a b", try dataBytes(&cx, "data:text/plain,a%20b"));
    try std.testing.expectError(error.Refused, dataBytes(&cx, "data:image/png;base64,***"));
    // without --vision-urls an https URL is refused with the flag's name; other schemes always
    const never: std.Io.Timestamp = .{ .nanoseconds = 0 };
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "https://example.com/x.png", .{}, 0, never));
    try std.testing.expectEqualStrings("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls", cx.message);
    for ([_][]const u8{ "http://example.com/x.png", "ftp://example.com/x.png", "HTTPS://example.com/x.png", "file:///etc/passwd" }) |u| {
        try std.testing.expectError(error.Refused, sourceBytes(&cx, null, u, .{}, 0, never));
        try std.testing.expectEqualStrings("images require data URLs or public HTTPS URLs", cx.message);
    }
    // chat's limits keep images.py's words: 3 bytes past the 2 left of the request's 20 MB
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "data:,abc", .{}, max_request_bytes - 2, never));
    try std.testing.expectEqualStrings("the request's images exceed 20 MB encoded", cx.message);
    // a route with its own limits is told which limit it crossed
    try std.testing.expectError(error.Refused, sourceBytes(&cx, null, "data:,abc", .{ .each = 2, .total = 32 << 20 }, 0, never));
    try std.testing.expectEqualStrings("image is empty or exceeds the encoded byte limit of 2 bytes", cx.message);
}

fn fakePrepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    _ = ctx;
    _ = max_tokens;
    const tokens: u32 = @intCast(bytes.len - 3); // the test's images: a JPEG's first bytes, then one token a byte
    return .{ .pixels = try a.alloc(f32, 0), .gh = 2, .gw = 2 * tokens, .tokens = tokens, .content_size = .{ 16, 16 }, .hash = bytes[3] };
}

test "placeholders expand to each image's tokens, the history and cache key with them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}, {"type": "text", "text": "x"}]},
        \\ {"role": "assistant", "content": "y"},
        \\ {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFcde"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const ids = [_]u32{ 1, 9, 2, 3, 9, 4 };
    const x = (try expand(v, null, MarkText.text(), &cx, msgs, &ids, 4)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 9, 9, 2, 3, 9, 9, 9, 4 }, x.ids);
    try std.testing.expectEqual(@as(usize, 5), x.history_len); // the first image is in the history, the second not
    try std.testing.expectEqual(@as(u32, 1), x.images[0].at);
    try std.testing.expectEqual(@as(u32, 5), x.images[1].at);
    try std.testing.expectEqualDeep(@as(?[2]u32, .{ 16, 16 }), x.images[0].content_size);
    try std.testing.expectEqualDeep(@as(?[2]u32, .{ 16, 16 }), x.images[1].content_size);
    try std.testing.expect(x.cache_key[1] >= 0x8000_0000 and x.cache_key[1] != x.cache_key[2]);
    try std.testing.expectEqual(@as(u32, 2), x.cache_key[3]);
    // a placeholder the images do not account for is refused
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 9, 9, 9 }, 0));
    _ = messages_mod;
}

test "a wrapped image: the server writes the wrapper around each image's rows, in the history count too" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .wrap = .{ 7, 8 }, .image_tokens = 64, .max_images = 4 };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]},
        \\ {"role": "assistant", "content": "y"},
        \\ {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFc"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const x = (try expand(v, null, MarkText.text(), &cx, msgs, &[_]u32{ 1, 9, 2, 9, 3 }, 3)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 7, 9, 9, 8, 2, 7, 9, 8, 3 }, x.ids);
    try std.testing.expectEqual(@as(usize, 6), x.history_len); // the first image and its wrapper are history
    try std.testing.expectEqual(@as(u32, 2), x.images[0].at);
    try std.testing.expectEqual(@as(u32, 7), x.images[1].at);
    try std.testing.expectEqual(image_key.open('a'), x.cache_key[1]); // the wrapper's words carry the image's identity
    try std.testing.expectEqual(image_key.close('a'), x.cache_key[4]);
    try std.testing.expect(x.cache_key[2] >= 0x8000_0000);
}

fn noLibrary(_: *anyopaque, _: std.mem.Allocator, _: []const u8, _: u32) anyerror!api.PreparedImage {
    return error.NoJpegLibrary;
}

fn libraryWords(err: anyerror) ?[]const u8 {
    return if (err == error.NoJpegLibrary) "JPEG images need the decoder library" else null;
}

test "a prepare error the engine words is refused in the engine's words, others in the server's" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const msgs = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const worded: api.Vision = .{ .ctx = &dummy, .prepare = noLibrary, .image_token = 9, .image_tokens = 64, .max_images = 4, .explain = libraryWords };
    try std.testing.expectError(error.Refused, expand(worded, null, MarkText.text(), &cx, msgs, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image 1: JPEG images need the decoder library", cx.message);
    var plain = worded;
    plain.explain = null;
    try std.testing.expectError(error.Refused, expand(plain, null, MarkText.text(), &cx, msgs, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image 1 could not be decoded; send PNG, JPEG or WebP", cx.message);
}

test "--vision-urls: an https part's bytes come from the fetch, within what the request has left" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4 };
    const Pages = struct {
        var limits: [4]usize = undefined;
        var n: usize = 0;
        fn get(_: ?*anyopaque, al: std.mem.Allocator, _: std.Io, url: []const u8, max_bytes: usize, _: std.Io.Timestamp, _: []const []const u8, f: *media_fetch.Failure) media_fetch.Error![]const u8 {
            limits[n] = max_bytes;
            n += 1;
            if (std.mem.eql(u8, url, "https://e.com/a.jpg")) return al.dupe(u8, "\xff\xd8\xffxyz");
            f.text = "image download returned HTTP 404";
            return error.Media;
        }
    };
    const fetch: Fetch = .{ .io = std.testing.io, .get = Pages.get };
    const text =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,%FF%D8%FFab"}},
        \\  {"type": "image_url", "image_url": {"url": "https://e.com/a.jpg"}}]}]
    ;
    const msgs = switch (try json.parseText(a, text)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    const x = (try expand(v, fetch, MarkText.text(), &cx, msgs, &[_]u32{ 1, 9, 9, 2 }, 0)).?;
    try std.testing.expectEqualSlices(u32, &.{ 1, 9, 9, 9, 9, 9, 2 }, x.ids); // 2 tokens, then the fetched image's 3
    try std.testing.expectEqual(@as(u32, 3), x.images[1].at);
    try std.testing.expectEqual(@as(usize, max_image_bytes), Pages.limits[0]); // 5 bytes used of 20 MB: 10 MB left
    // the fetch's refusal is the request's; without the fetch the URL is refused by the flag's name
    const missing = switch (try json.parseText(a, "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"https://e.com/gone.png\"}}]}]")) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    try std.testing.expectError(error.Refused, expand(v, fetch, MarkText.text(), &cx, missing, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image download returned HTTP 404", cx.message);
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, missing, &[_]u32{9}, 0));
    try std.testing.expectEqualStrings("image URLs are off on this server; send the image as a data URL, or start the server with --vision-urls", cx.message);
}

pub const MarkText = @import("mark_text.zig").MarkText;

test "a marker the text spells stays text: only the template's markers are image tokens (#511)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const conversation =
        \\[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,ab"}}, {"type": "text", "text": "what is <|image|>?"}]},
        \\ {"role": "tool", "content": "source: x = '<|image|>'"}]
    ;
    const msgs = switch (try json.parseText(a, conversation)) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    // the "template": one marker per image part, then each message's text
    var rendered: std.ArrayList(u8) = .empty;
    try rendered.appendSlice(a, "<|image|>");
    try rendered.appendSlice(a, msgs.array[0].get("content").?.array[1].get("text").?.string);
    try rendered.appendSlice(a, msgs.array[1].get("content").?.string);
    const prompt_text = model_text.Rendered{ .text = rendered.items, .spans = &.{.{ 9, rendered.items.len }} };
    var problem: []const u8 = "";
    const ids = try prompt_text.encode(MarkText.text(), a, &problem);
    var marks: usize = 0;
    for (ids) |t| marks += @intFromBool(t == 9);
    try std.testing.expectEqual(@as(usize, 1), marks);
    // the quoted markers read as their characters, and text without one is exactly encode's
    try std.testing.expectEqualSlices(u32, try MarkText.encode(undefined, a, "<|image|>what is ", false), ids[0..9]);
    try std.testing.expectEqual(@as(u32, '<' + 100), ids[9]);
    const plain_text = "no markers here";
    try std.testing.expectEqualSlices(u32, try MarkText.encode(undefined, a, plain_text, false), try (model_text.Rendered{ .text = plain_text, .spans = &.{.{ 0, plain_text.len }} }).encode(MarkText.text(), a, &problem));
}

test "formats from their first bytes" {
    try std.testing.expectEqual(Format.png, sniff("\x89PNG\r\n\x1a\nrest"));
    try std.testing.expectEqual(Format.jpeg, sniff("\xff\xd8\xff\xe0"));
    try std.testing.expectEqual(Format.gif, sniff("GIF89a..."));
    try std.testing.expectEqual(Format.webp, sniff("RIFF\x10\x00\x00\x00WEBPVP8 "));
    try std.testing.expectEqual(Format.other, sniff("\x00\x00\x00\x18ftypheic"));
}

fn fakeVideo(ctx: *anyopaque, a: std.mem.Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
    _ = ctx;
    _ = max_frames;
    _ = max_tokens;
    // the test's videos: one group a 10 frames, 2 tokens a group, each group 0.5 s after the last
    const n: usize = @intCast(src.frames / 10);
    const groups = try a.alloc(api.PreparedImage, n);
    const times = try a.alloc(f64, n);
    for (groups, times, 0..) |*g, *t, i| {
        g.* = .{ .pixels = try a.alloc(f32, 0), .gh = 2, .gw = 4, .tokens = 2, .hash = 100 + i };
        t.* = @as(f64, @floatFromInt(i)) * 0.5;
    }
    return .{ .groups = groups, .times = times };
}

test "video parts: counted from the request, refused past two, and the template's placeholders checked" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    var dummy: u8 = 0;
    const offer: api.VideoOffer = .{ .prepare = fakeVideo, .video_token = 8, .group_open = 6, .group_close = 7, .video_tokens = 64, .max_videos = 2, .max_frames = 256 };
    const v: api.Vision = .{ .ctx = &dummy, .prepare = fakePrepare, .image_token = 9, .image_tokens = 64, .max_images = 4, .video = offer };
    const three = switch (try json.parseText(a,
        \\[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        \\  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        \\  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}]}]
    )) {
        .ok => |m| m,
        .err => return error.TestUnexpectedResult,
    };
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, three, &[_]u32{ 8, 8, 8 }, 0));
    try std.testing.expectEqualStrings("a request supports at most 2 videos", cx.message);
    // a template that wrote fewer video placeholders than the request has parts is the server's fault
    try std.testing.expectError(error.Refused, expand(v, null, MarkText.text(), &cx, three, &[_]u32{8}, 0));
    try std.testing.expectEqual(errors.Kind.server, cx.kind);
}

test "V16.6 parallel base64 decode and persistent ExpandPool match std.base64 bit-for-bit across edge lengths" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 3, 4, 256 * 1024 + 1, 300 * 1024 + 2, 512 * 1024 }) |raw_len| {
        const raw = try a.alloc(u8, raw_len);
        defer a.free(raw);
        for (raw, 0..) |*b, i| b.* = @truncate(i *% 37 +% 13);
        const enc = try a.alloc(u8, std.base64.standard.Encoder.calcSize(raw_len));
        defer a.free(enc);
        _ = std.base64.standard.Encoder.encode(enc, raw);
        const dec = try a.alloc(u8, raw_len);
        defer a.free(dec);
        try decodeBase64Parallel(dec, enc);
        try std.testing.expectEqualSlices(u8, raw, dec);
        if (enc.len >= 300 * 1024) {
            enc[100_000] = '*'; // corrupt character in an interior worker chunk
            try std.testing.expectError(error.InvalidCharacter, decodeBase64Parallel(dec, enc));
        }
    }
}
