//! Video input expansion via the DeepSeek-V4.1 vision sidecar (`TF_DSV41_VISION_ADDR`) (0074).
//! Replaces `video_url` / `video` / `input_video` parts in chat messages with `[Video N (Xs):]`,
//! `[Timestamp: Ts]` + `image_url` frame parts, and `[End of video N]` so frames flow through `images.zig`.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;

fn isVideoPart(p: Value) bool {
    if (p != .object) return false;
    const t = p.get("type") orelse return false;
    if (t != .string) return false;
    return std.mem.eql(u8, t.string, "video_url") or std.mem.eql(u8, t.string, "video") or std.mem.eql(u8, t.string, "input_video");
}

fn isImagePart(p: Value) bool {
    if (p != .object) return false;
    const t = p.get("type") orelse return false;
    if (t != .string) return false;
    return std.mem.eql(u8, t.string, "image_url") or std.mem.eql(u8, t.string, "image") or std.mem.eql(u8, t.string, "input_image");
}

fn extractVideoRecord(cx: *Cx, p: Value) errors.Refused!Value {
    const out = try json.newObject(cx.a);
    const url_v: ?Value = blk: {
        if (p.get("video_url")) |vu| {
            if (vu == .string) break :blk vu;
            if (vu == .object) break :blk vu.get("url");
        }
        if (p.get("video")) |v| {
            if (v == .string) break :blk v;
            if (v == .object) break :blk v.get("url");
        }
        if (p.get("input_video")) |iv| {
            if (iv == .string) break :blk iv;
            if (iv == .object) break :blk iv.get("url");
        }
        break :blk p.get("url");
    };
    if (url_v) |u| {
        if (u == .string and u.string.len > 0) {
            try out.put(cx.a, "url", u);
            return .{ .object = out };
        }
    }
    return cx.refuse("video part must contain a non-empty url or base64 data URL");
}

fn parseAddr(raw: []const u8) ?struct { host: [4]u8, port: u16 } {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    const colon = std.mem.lastIndexOfScalar(u8, s, ':') orelse return null;
    const host_s = s[0..colon];
    const port = std.fmt.parseInt(u16, s[colon + 1 ..], 10) catch return null;
    if (port == 0) return null;
    if (std.mem.eql(u8, host_s, "localhost") or std.mem.eql(u8, host_s, "127.0.0.1")) {
        return .{ .host = .{ 127, 0, 0, 1 }, .port = port };
    }
    var octs: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host_s, '.');
    for (&octs) |*o| {
        const tok = it.next() orelse return null;
        o.* = std.fmt.parseInt(u8, tok, 10) catch return null;
    }
    if (it.next() != null) return null;
    return .{ .host = octs, .port = port };
}

fn writeAll(fd: std.c.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.send(fd, data.ptr + off, data.len - off, 0);
        if (n <= 0) return error.VisionIo;
        off += @intCast(n);
    }
}

fn readExact(fd: std.c.fd_t, buf: []u8) !void {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.recv(fd, buf.ptr + off, buf.len - off, 0);
        if (n <= 0) return error.VisionIo;
        off += @intCast(n);
    }
}

fn callVideos(a: std.mem.Allocator, host: [4]u8, port: u16, req_json: []const u8) !Value {
    const fd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
    if (fd < 0) return error.VisionConnect;
    defer _ = std.c.close(fd);
    var addr: std.c.sockaddr.in = .{
        .family = std.posix.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast(host),
    };
    if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.VisionConnect;
    var len_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_buf, @intCast(req_json.len), .little);
    try writeAll(fd, &len_buf);
    try writeAll(fd, req_json);

    var hdr_len_buf: [4]u8 = undefined;
    try readExact(fd, &hdr_len_buf);
    const hdr_len = std.mem.readInt(u32, &hdr_len_buf, .little);
    if (hdr_len == 0 or hdr_len > (128 << 20)) return error.VisionProtocol;
    const hdr_bytes = try a.alloc(u8, hdr_len);
    try readExact(fd, hdr_bytes);

    var blob_len_buf: [8]u8 = undefined;
    try readExact(fd, &blob_len_buf);
    const blob_len = std.mem.readInt(u64, &blob_len_buf, .little);
    if (blob_len > 0) {
        var skip: [4096]u8 = undefined;
        var rem: u64 = blob_len;
        while (rem > 0) {
            const take: usize = @intCast(@min(rem, skip.len));
            try readExact(fd, skip[0..take]);
            rem -= take;
        }
    }

    return switch (try json.parseText(a, hdr_bytes)) {
        .ok => |v| v,
        .err => error.VisionProtocol,
    };
}

/// If `messages` contains any `video_url` / `video` / `input_video` parts and `TF_DSV41_VISION_ADDR` is set,
/// decode them through the sidecar and return a rewritten messages array with frame `image_url` parts.
pub fn expand(cx: *Cx, messages_opt: ?Value, max_images: u32) errors.Refused!?Value {
    const messages = messages_opt orelse return null;
    if (messages != .array) return null;
    var videos: std.ArrayList(Value) = .empty;
    var n_images: usize = 0;
    for (messages.array) |m| {
        if (m != .object) continue;
        const c = m.get("content") orelse continue;
        if (c != .array) continue;
        for (c.array) |p| {
            if (isVideoPart(p)) try videos.append(cx.a, try extractVideoRecord(cx, p)) else if (isImagePart(p)) n_images += 1;
        }
    }
    if (videos.items.len == 0) return null;
    const raw_addr = @import("sys").environment.rawText("TF_DSV41_VISION_ADDR") orelse return cx.refuse("video input requires TF_DSV41_VISION_ADDR");
    const hp = parseAddr(raw_addr) orelse return cx.refuse("invalid TF_DSV41_VISION_ADDR");
    if (n_images >= max_images or videos.items.len > max_images - n_images) {
        return cx.refuse(try std.fmt.allocPrint(cx.a, "at most {d} images and video frames combined per request", .{max_images}));
    }
    const budget: u32 = max_images - @as(u32, @intCast(n_images));
    const req_obj = try json.newObject(cx.a);
    try req_obj.put(cx.a, "videos", .{ .array = videos.items });
    try req_obj.put(cx.a, "max_frames", .{ .int = try std.fmt.allocPrint(cx.a, "{d}", .{budget}) });
    const req_bytes = json.stringify(cx.a, .{ .object = req_obj }, .{ .ascii = false }) catch return error.OutOfMemory;

    const reply = callVideos(cx.a, hp.host, hp.port, req_bytes) catch |e| {
        return cx.fail(.server, "video encoder sidecar error ({s})", .{@errorName(e)});
    };
    if (reply != .object) return cx.fail(.server, "video encoder sidecar returned invalid JSON", .{});
    const ok = reply.get("ok") orelse Value{ .bool = false };
    if (ok != .bool or !ok.bool) {
        const msg = if (reply.get("error")) |ev| (if (ev == .string) ev.string else "video decode failed") else "video decode failed";
        return cx.refuse(msg);
    }
    const clips = reply.get("videos") orelse return cx.fail(.server, "video encoder missing videos array", .{});
    if (clips != .array or clips.array.len != videos.items.len) return cx.fail(.server, "video encoder returned wrong clip count", .{});

    var new_msgs: std.ArrayList(Value) = .empty;
    var clip_idx: usize = 0;
    for (messages.array) |m| {
        if (m != .object) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        const c = m.get("content") orelse {
            try new_msgs.append(cx.a, m);
            continue;
        };
        if (c != .array) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        var has_vid = false;
        for (c.array) |p| if (isVideoPart(p)) {
            has_vid = true;
            break;
        };
        if (!has_vid) {
            try new_msgs.append(cx.a, m);
            continue;
        }
        var new_parts: std.ArrayList(Value) = .empty;
        for (c.array) |p| {
            if (!isVideoPart(p)) {
                try new_parts.append(cx.a, p);
                continue;
            }
            const clip = clips.array[clip_idx];
            clip_idx += 1;
            const dur_v = clip.get("duration") orelse Value{ .float = 0 };
            const dur = dur_v.float64() orelse 0;
            const frames = (clip.get("frames") orelse Value{ .array = &.{} });
            if (frames != .array) return cx.fail(.server, "video encoder missing frames", .{});

            const open_txt = try json.newObject(cx.a);
            try open_txt.put(cx.a, "type", .{ .string = "text" });
            try open_txt.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[Video {d} ({d:.1}s):]", .{ clip_idx, dur }) });
            try new_parts.append(cx.a, .{ .object = open_txt });

            for (frames.array) |fr| {
                const ts = if (fr.get("timestamp")) |tv| (tv.float64() orelse 0) else 0;
                const url = (fr.get("url") orelse continue);
                if (url != .string) continue;
                const ts_obj = try json.newObject(cx.a);
                try ts_obj.put(cx.a, "type", .{ .string = "text" });
                try ts_obj.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[Timestamp: {d:.1}s]", .{ts}) });
                try new_parts.append(cx.a, .{ .object = ts_obj });

                const iu_inner = try json.newObject(cx.a);
                try iu_inner.put(cx.a, "url", url);
                const iu_obj = try json.newObject(cx.a);
                try iu_obj.put(cx.a, "type", .{ .string = "image_url" });
                try iu_obj.put(cx.a, "image_url", .{ .object = iu_inner });
                try new_parts.append(cx.a, .{ .object = iu_obj });
            }

            const close_txt = try json.newObject(cx.a);
            try close_txt.put(cx.a, "type", .{ .string = "text" });
            try close_txt.put(cx.a, "text", .{ .string = try std.fmt.allocPrint(cx.a, "[End of video {d}]", .{clip_idx}) });
            try new_parts.append(cx.a, .{ .object = close_txt });
        }
        const new_m = try json.newObject(cx.a);
        for (m.object.keys(), m.object.values()) |k, v| {
            if (std.mem.eql(u8, k, "content")) {
                try new_m.put(cx.a, k, .{ .array = new_parts.items });
            } else {
                try new_m.put(cx.a, k, v);
            }
        }
        try new_msgs.append(cx.a, .{ .object = new_m });
    }
    return .{ .array = new_msgs.items };
}
