//! TCP client for the DeepSeek-V4.1 vision/video sidecar (`tools/vision/vision_encoder.py`) (0074).
const std = @import("std");
const Allocator = std.mem.Allocator;
const api = @import("engine_api");
const json = @import("json");

pub const Sidecar = struct {
    host: [4]u8 = .{ 127, 0, 0, 1 },
    port: u16 = 18950,
    max_images: u32 = 50,
    max_rows: u32 = 40000,
    dim: u32 = 5120,

    pub fn parseAddr(raw: []const u8) ?struct { host: [4]u8, port: u16 } {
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

    fn connect(self: *const Sidecar) !std.c.fd_t {
        const fd = std.c.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
        if (fd < 0) return error.VisionConnect;
        errdefer _ = std.c.close(fd);
        var addr: std.c.sockaddr.in = .{
            .family = std.posix.AF.INET,
            .port = std.mem.nativeToBig(u16, self.port),
            .addr = @bitCast(self.host),
        };
        if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.VisionConnect;
        return fd;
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

    pub fn rpc(self: *const Sidecar, a: Allocator, req_json: []const u8) !struct { hdr: json.Value, blob: []u8 } {
        const fd = try self.connect();
        defer _ = std.c.close(fd);
        var len_buf: [4]u8 = undefined;
        std.mem.writeInt(u32, &len_buf, @intCast(req_json.len), .little);
        try writeAll(fd, &len_buf);
        try writeAll(fd, req_json);

        var hdr_len_buf: [4]u8 = undefined;
        try readExact(fd, &hdr_len_buf);
        const hdr_len = std.mem.readInt(u32, &hdr_len_buf, .little);
        if (hdr_len == 0 or hdr_len > (64 << 20)) return error.VisionProtocol;
        const hdr_bytes = try a.alloc(u8, hdr_len);
        try readExact(fd, hdr_bytes);

        var blob_len_buf: [8]u8 = undefined;
        try readExact(fd, &blob_len_buf);
        const blob_len = std.mem.readInt(u64, &blob_len_buf, .little);
        if (blob_len > (512 << 20)) return error.VisionProtocol;
        const blob = try a.alloc(u8, @intCast(blob_len));
        if (blob_len > 0) try readExact(fd, blob);

        const parsed = switch (try json.parseText(a, hdr_bytes)) {
            .ok => |v| v,
            .err => return error.VisionProtocol,
        };
        if (parsed != .object) return error.VisionProtocol;
        const ok = parsed.get("ok") orelse return error.VisionProtocol;
        if (ok != .bool or !ok.bool) return error.VisionFailed;
        return .{ .hdr = parsed, .blob = blob };
    }

    /// `api.Vision.prepare` callback: sends one image's raw bytes to `vision_encoder.py`,
    /// receives BF16 [rows, 5120] rows packed into `PreparedImage.pixels` ([]f32).
    pub fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const self: *const Sidecar = @ptrCast(@alignCast(ctx));
        const enc_len = std.base64.standard.Encoder.calcSize(bytes.len);
        const b64 = try a.alloc(u8, enc_len);
        defer a.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, bytes);

        const cap = @min(max_tokens, self.max_rows);
        const req = try std.fmt.allocPrint(a, "{{\"images\":[{{\"data\":\"{s}\"}}],\"max_rows\":{d}}}", .{ b64, cap });
        defer a.free(req);

        const res = try self.rpc(a, req);
        const imgs = res.hdr.get("images") orelse return error.VisionProtocol;
        if (imgs != .array or imgs.array.len != 1 or imgs.array[0] != .object) return error.VisionProtocol;
        const info = imgs.array[0];
        const rows_v = info.get("rows") orelse return error.VisionProtocol;
        const rows_i = rows_v.int64() orelse return error.VisionProtocol;
        if (rows_i <= 0 or rows_i > max_tokens) return error.VisionProtocol;
        const rows: u32 = @intCast(rows_i);
        const hash_v = info.get("hash") orelse return error.VisionProtocol;
        const hash: u64 = if (hash_v == .int) (std.fmt.parseInt(u64, hash_v.int, 10) catch 0) else 0;

        const expected_bytes: usize = @as(usize, rows) * self.dim * 2;
        if (res.blob.len != expected_bytes) return error.VisionProtocol;
        const f32_len = expected_bytes / 4;
        const pixels = try a.alloc(f32, f32_len);
        @memcpy(std.mem.sliceAsBytes(pixels), res.blob);
        return .{
            .pixels = pixels,
            .gh = rows,
            .gw = self.dim,
            .tokens = rows,
            .hash = hash,
        };
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.VisionConnect => "vision encoder sidecar is unreachable (TF_DSV41_VISION_ADDR)",
            error.VisionFailed => "vision encoder rejected the image or exceeded --max-rows",
            error.VisionProtocol, error.VisionIo => "vision encoder sidecar protocol error",
            else => null,
        };
    }
};
