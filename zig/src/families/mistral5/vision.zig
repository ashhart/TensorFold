//! Mistral 5 Pixtral vision sidecar TCP client and multimodal prompt row-splice planner (0 GiB steady-state VRAM).
const std = @import("std");
const chat = @import("chat.zig");
const Allocator = std.mem.Allocator;
const c = std.c;
const posix = std.posix;

pub const EncodedImage = struct {
    rows: u32,
    grid: chat.ImageGrid,
    hash: u64,
};

pub const VisionBatch = struct {
    a: Allocator,
    images: []EncodedImage,
    /// Concatenated BF16 [total_rows, dim] bytes in image order (2 bytes per element).
    bf16_bytes: []u8,

    pub fn deinit(self: *VisionBatch) void {
        self.a.free(self.images);
        self.a.free(self.bf16_bytes);
        self.* = undefined;
    }

    pub fn totalRows(self: *const VisionBatch) usize {
        var total: usize = 0;
        for (self.images) |img| total += img.rows;
        return total;
    }
};

pub const SidecarEndpoint = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 18950,
    max_rows: u32 = 40000,
};

/// Parses a `host:port` string into a SidecarEndpoint.
pub fn parseEndpoint(spec: []const u8) !SidecarEndpoint {
    const colon = std.mem.lastIndexOfScalar(u8, spec, ':') orelse return error.BadVisionEndpoint;
    const host = spec[0..colon];
    if (host.len == 0) return error.BadVisionEndpoint;
    const port = try std.fmt.parseInt(u16, spec[colon + 1 ..], 10);
    if (port == 0) return error.BadVisionEndpoint;
    return .{ .host = host, .port = port };
}

/// Builds the JSON payload for the Pixtral sidecar TCP RPC (`u32 len + JSON`).
pub fn buildRpcRequest(a: Allocator, b64_images: []const []const u8, max_rows: u32) ![]u8 {
    if (b64_images.len == 0) return error.NoImages;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"images\":[");
    for (b64_images, 0..) |b64, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"data\":\"");
        try out.appendSlice(a, b64);
        try out.appendSlice(a, "\"}");
    }
    var tail_buf: [64]u8 = undefined;
    const tail = try std.fmt.bufPrint(&tail_buf, "],\"max_rows\":{d}}}", .{max_rows});
    try out.appendSlice(a, tail);
    return out.toOwnedSlice(a);
}

/// Parses the JSON header returned by the Pixtral sidecar and validates byte length against `dim`.
pub fn parseRpcReplyHeader(a: Allocator, hdr_json: []const u8, blob_len: usize, dim: u32) ![]EncodedImage {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, hdr_json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadVisionReply;
    const o = parsed.value.object;
    const ok_v = o.get("ok") orelse return error.BadVisionReply;
    if (ok_v != .bool or !ok_v.bool) return error.VisionSidecarError;
    const imgs_v = o.get("images") orelse return error.BadVisionReply;
    if (imgs_v != .array) return error.BadVisionReply;

    var out: std.ArrayList(EncodedImage) = .empty;
    errdefer out.deinit(a);
    var total_rows: usize = 0;
    for (imgs_v.array.items) |item| {
        if (item != .object) return error.BadVisionReply;
        const rows_v = item.object.get("rows") orelse return error.BadVisionReply;
        const grid_v = item.object.get("grid") orelse return error.BadVisionReply;
        if (rows_v != .integer or rows_v.integer <= 0) return error.BadVisionReply;
        if (grid_v != .array or grid_v.array.items.len < 4) return error.BadVisionReply;
        const llm_h: u32 = @intCast(grid_v.array.items[2].integer);
        const llm_w: u32 = @intCast(grid_v.array.items[3].integer);
        const rows: u32 = @intCast(rows_v.integer);
        if (rows != llm_h * llm_w) return error.BadVisionGrid;
        const hash: u64 = if (item.object.get("hash")) |hv| switch (hv) {
            .integer => |iv| @bitCast(iv),
            .number_string => |s| std.fmt.parseInt(u64, s, 10) catch 0,
            else => 0,
        } else 0;
        try out.append(a, .{ .rows = rows, .grid = .{ .merged_rows = llm_h, .merged_cols = llm_w }, .hash = hash });
        total_rows += rows;
    }
    const expected_bytes = total_rows * @as(usize, dim) * 2;
    if (blob_len != expected_bytes) return error.VisionByteLengthMismatch;
    return out.toOwnedSlice(a);
}

/// Maps each prompt token to either `-1` (text/delimiter token) or its visual row index in `vision_embeds`.
pub fn buildVisionRowMap(a: Allocator, token_ids: []const u32, image_token_id: u32, expected_rows: usize) ![]i32 {
    const map = try a.alloc(i32, token_ids.len);
    errdefer a.free(map);
    var vis_idx: usize = 0;
    for (token_ids, 0..) |tid, i| {
        if (tid == image_token_id) {
            if (vis_idx >= expected_rows) return error.VisionRowOverflow;
            map[i] = @intCast(vis_idx);
            vis_idx += 1;
        } else {
            map[i] = -1;
        }
    }
    if (vis_idx != expected_rows) return error.VisionRowUnderflow;
    return map;
}

/// Extracts base64 payload from an OpenAI `data:image/...;base64,...` URL or raw base64 string.
pub fn extractBase64Payload(url_or_b64: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, url_or_b64, "data:")) {
        const comma = std.mem.indexOfScalar(u8, url_or_b64, ',') orelse return error.BadDataUrl;
        const hdr = url_or_b64[0..comma];
        if (std.mem.indexOf(u8, hdr, ";base64") == null) return error.UnsupportedDataUrl;
        const payload = url_or_b64[comma + 1 ..];
        if (payload.len == 0) return error.EmptyImagePayload;
        return payload;
    }
    if (std.mem.startsWith(u8, url_or_b64, "http://") or std.mem.startsWith(u8, url_or_b64, "https://")) {
        return error.RemoteImageUrlsDisabled;
    }
    if (url_or_b64.len == 0) return error.EmptyImagePayload;
    return url_or_b64;
}

/// Encodes one or more inline base64 images via the Pixtral vision sidecar over TCP.
pub fn encodeImagesTcp(a: Allocator, ep: SidecarEndpoint, b64_images: []const []const u8, dim: u32) !VisionBatch {
    const req_json = try buildRpcRequest(a, b64_images, ep.max_rows);
    defer a.free(req_json);

    const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (fd < 0) return error.VisionConnectFailed;
    defer _ = c.close(fd);

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.port = std.mem.nativeToBig(u16, ep.port);
    addr.addr = parseIpv4(ep.host) catch return error.BadVisionHost;
    if (c.connect(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.VisionConnectFailed;

    var len_buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_buf, @intCast(req_json.len), .little);
    try writeAllFd(fd, &len_buf);
    try writeAllFd(fd, req_json);

    try readExactFd(fd, &len_buf);
    const hdr_len: usize = std.mem.readInt(u32, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > (16 << 20)) return error.BadVisionReply;
    const hdr_buf = try a.alloc(u8, hdr_len);
    defer a.free(hdr_buf);
    try readExactFd(fd, hdr_buf);

    var blob_len_buf: [8]u8 = undefined;
    try readExactFd(fd, &blob_len_buf);
    const blob_len: usize = @intCast(std.mem.readInt(u64, &blob_len_buf, .little));
    if (blob_len > (1 << 30)) return error.BadVisionReply;

    const images = try parseRpcReplyHeader(a, hdr_buf, blob_len, dim);
    errdefer a.free(images);
    const blob = try a.alloc(u8, blob_len);
    errdefer a.free(blob);
    try readExactFd(fd, blob);

    return .{ .a = a, .images = images, .bf16_bytes = blob };
}

fn parseIpv4(host: []const u8) !u32 {
    if (std.mem.eql(u8, host, "localhost")) return std.mem.nativeToBig(u32, 0x7f000001);
    var octets: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    for (0..4) |i| {
        const part = it.next() orelse return error.BadIpv4;
        octets[i] = try std.fmt.parseInt(u8, part, 10);
    }
    if (it.next() != null) return error.BadIpv4;
    return @bitCast(octets);
}

fn writeAllFd(fd: c_int, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.write(fd, data.ptr + sent, data.len - sent);
        if (n <= 0) return error.VisionIoError;
        sent += @intCast(n);
    }
}

fn readExactFd(fd: c_int, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        const n = c.read(fd, dst.ptr + got, dst.len - got);
        if (n <= 0) return error.VisionIoError;
        got += @intCast(n);
    }
}

test "mistral5 vision: RPC framing, reply parsing, data-URL extraction, and row splice map" {
    const a = std.testing.allocator;
    const ep = try parseEndpoint("127.0.0.1:18950");
    try std.testing.expectEqual(@as(u16, 18950), ep.port);

    const b64 = try extractBase64Payload("data:image/png;base64,iVBORw0KGgo=");
    try std.testing.expectEqualStrings("iVBORw0KGgo=", b64);
    try std.testing.expectError(error.RemoteImageUrlsDisabled, extractBase64Payload("https://example.com/a.png"));

    const req = try buildRpcRequest(a, &.{b64}, 4096);
    defer a.free(req);
    try std.testing.expectEqualStrings("{\"images\":[{\"data\":\"iVBORw0KGgo=\"}],\"max_rows\":4096}", req);

    // 2x3 merged grid = 6 visual rows, dim = 5632 -> 6 * 5632 * 2 = 67584 bytes (u64 hash >= 2^63).
    const hdr = "{\"ok\":true,\"images\":[{\"rows\":6,\"hash\":18446744073709551615,\"grid\":[4,6,2,3],\"ms\":12.5,\"bytes\":64}]}";
    const imgs = try parseRpcReplyHeader(a, hdr, 6 * 5632 * 2, 5632);
    defer a.free(imgs);
    try std.testing.expectEqual(@as(usize, 1), imgs.len);
    try std.testing.expectEqual(@as(u32, 6), imgs[0].rows);
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u64)), imgs[0].hash);

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(a);
    try prompt_ids.append(a, chat.Special.bos);
    try prompt_ids.append(a, chat.Special.inst);
    try chat.appendPixtralImageTokens(a, &prompt_ids, imgs[0].grid);
    try prompt_ids.append(a, chat.Special.inst_end);

    const rmap = try buildVisionRowMap(a, prompt_ids.items, chat.Special.image, 6);
    defer a.free(rmap);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, 0, 1, 2, -1, 3, 4, 5, -1, -1 }, rmap);
}
