//! HTTP/1.1 framing, JSON helpers, CLI parsing, and SSE token streaming for Mistral 5 HIP server.
const std = @import("std");
const hip_types = @import("hip_types.zig");
const hip_api = @import("hip_api.zig");
const chat_mod = @import("chat.zig");
const vision_mod = @import("vision.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;
const c = std.c;

pub const ServerCli = struct {
    model_dir: []const u8 = "",
    kernels_dir: []const u8 = ".",
    name: []const u8 = "",
    port: u16 = 8080,
    max_seq: u32 = 512_000,
    num_slots: u32 = 4,
    tp_size: usize = 2,
    devices: [2]hip_api.HipDevice = .{ 0, 1 },
    policy: hip_types.HipPolicy = .{},
    vision_enabled: bool = true,
    vision_ep: vision_mod.SidecarEndpoint = .{},
};

pub fn parseCli(a: Allocator, minimal_args: std.process.Args, env: *const std.process.Environ.Map) !ServerCli {
    var it = try minimal_args.iterateAllocator(a);
    defer it.deinit();
    _ = it.next();
    var cli: ServerCli = .{};
    if (env.get("TF_POLICY")) |env_pol| {
        const dup = try a.dupe(u8, env_pol);
        try cli.policy.apply(dup);
    }
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "serve") or std.mem.eql(u8, arg, "--no-update-check") or std.mem.eql(u8, arg, "--vision")) {
            continue;
        } else if (std.mem.eql(u8, arg, "--no-vision")) {
            cli.vision_enabled = false;
        } else if (std.mem.eql(u8, arg, "--no-mtp") or std.mem.eql(u8, arg, "--no-drafts")) {
            cli.policy.mtp = false;
        } else if (std.mem.eql(u8, arg, "--model")) {
            cli.model_dir = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--kernels")) {
            cli.kernels_dir = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--host")) {
            _ = it.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--port")) {
            cli.port = try std.fmt.parseInt(u16, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--context")) {
            cli.max_seq = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--parallel")) {
            cli.num_slots = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--tp")) {
            cli.tp_size = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--devices")) {
            const ds = it.next() orelse return error.MissingArgValue;
            var dit = std.mem.splitScalar(u8, ds, ',');
            var di: usize = 0;
            while (dit.next()) |tok| {
                if (di < cli.devices.len) cli.devices[di] = try std.fmt.parseInt(hip_api.HipDevice, tok, 10);
                di += 1;
            }
        } else if (std.mem.eql(u8, arg, "--policy")) {
            const ps = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
            try cli.policy.apply(ps);
        } else if (std.mem.eql(u8, arg, "--kv-dir")) {
            cli.policy.kv_dir = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--name")) {
            cli.name = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
        } else if (std.mem.eql(u8, arg, "--vision-endpoint")) {
            const ep_s = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
            cli.vision_ep = try vision_mod.parseEndpoint(ep_s);
            cli.vision_enabled = true;
        } else if (std.mem.eql(u8, arg, "--mtp-depth")) {
            const d = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
            cli.policy.mtp = d > 0;
            if (d > 0) cli.policy.mtp_depth = @min(d, 7);
        } else if (std.mem.eql(u8, arg, "--mtp-batch-depth")) {
            const d = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
            cli.policy.mtp_batch_depth = @min(d, 7);
        } else if (std.mem.eql(u8, arg, "--mtp-adaptive")) {
            cli.policy.mtp_adaptive = true;
        } else if (std.mem.eql(u8, arg, "--no-mtp-adaptive")) {
            cli.policy.mtp_adaptive = false;
        } else if (std.mem.eql(u8, arg, "--mtp-head-bits")) {
            const b = try std.fmt.parseInt(u8, it.next() orelse return error.MissingArgValue, 10);
            if (b != 2 and b != 4 and b != 8) return error.BadPolicyValue;
            cli.policy.mtp_head_bits = b;
        } else if (std.mem.eql(u8, arg, "--mtp-shortlist")) {
            cli.policy.mtp_shortlist = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--prompt-cache-disk")) {
            const pcd = try a.dupe(u8, it.next() orelse return error.MissingArgValue);
            if (std.mem.eql(u8, cli.policy.kv_dir, "/tmp") and pcd.len > 0) cli.policy.kv_dir = pcd;
        } else if (std.mem.eql(u8, arg, "--prompt-cache-gib") or std.mem.eql(u8, arg, "--vision-image-share")) {
            _ = it.next() orelse return error.MissingArgValue;
        } else if (cli.model_dir.len == 0 and !std.mem.startsWith(u8, arg, "-")) {
            cli.model_dir = try a.dupe(u8, arg);
        } else {
            return error.UnknownCliArg;
        }
    }
    if (cli.model_dir.len == 0) return error.MissingModelDir;
    return cli;
}

pub fn isPeerClosed(fd: c_int) bool {
    var b: [1]u8 = undefined;
    const n = c.recv(fd, &b, 1, std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT);
    if (n == 0) return true;
    if (n < 0) {
        const e = std.posix.errno(n);
        return e != .AGAIN and e != .INTR;
    }
    return false;
}

pub fn writeAll(fd: c_int, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.write(fd, data.ptr + sent, data.len - sent);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
}

pub fn readHttpRequest(a: Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.ensureTotalCapacity(a, 4096);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;
    while (true) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try buf.appendSlice(a, tmp[0..@intCast(n)]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
                header_end = idx + 4;
                content_len = parseContentLength(buf.items[0..idx]);
                const need = idx + 4 + content_len;
                if (need > 64 * 1024 * 1024) return error.RequestTooLarge;
                if (need > buf.capacity) try buf.ensureTotalCapacity(a, need);
            }
        }
        if (header_end) |he| {
            if (buf.items.len >= he + content_len) break;
        }
        if (buf.items.len > 64 * 1024 * 1024) return error.RequestTooLarge;
    }
    return buf.toOwnedSlice(a);
}

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            return std.fmt.parseInt(usize, std.mem.trim(u8, line[15..], " \t"), 10) catch 0;
        }
    }
    return 0;
}

pub fn sendText(a: Allocator, fd: c_int, status: []const u8, content_type: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, content_type, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

pub fn sendJson(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    return sendText(a, fd, status, "application/json", body);
}

pub const sse_headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

pub fn sendSseHeaders(fd: c_int) !void {
    try writeAll(fd, sse_headers);
}

pub fn appendJsonEscaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var b: [6]u8 = undefined;
                try out.appendSlice(a, try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch}));
            },
            else => try out.append(a, ch),
        }
    }
    try out.append(a, '"');
}

pub fn getJsonF32(o: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

pub fn getJsonU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    return if (v == .integer and v.integer > 0) @intCast(v.integer) else default;
}

pub fn getJsonBool(o: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = o.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

pub fn handleTokenize(a: Allocator, fd: c_int, tk: *const tekken.Tekken, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    if (parsed.value != .object) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"expected object\"}");
    const o = parsed.value.object;
    const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
    const add_spec = if (o.get("add_special_tokens")) |v| (if (v == .bool) v.bool else true) else true;
    const enc = try tk.encode(prompt, false);
    defer a.free(enc);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"tokens\":[");
    var first = true;
    if (add_spec) {
        try out.appendSlice(a, "1");
        first = false;
    }
    for (enc) |id| {
        if (!first) try out.append(a, ',');
        first = false;
        var b: [16]u8 = undefined;
        try out.appendSlice(a, try std.fmt.bufPrint(&b, "{d}", .{id}));
    }
    try out.appendSlice(a, "]}");
    return sendJson(a, fd, "200 OK", out.items);
}

/// Builds a frequency-ranked shortlist of `target_count` token IDs (specials + pure-ASCII in rank order).
pub fn buildDraftVocabIds(a: Allocator, tk: *const tekken.Tekken, target_count: u32) ![]u32 {
    const cap: usize = @intCast(target_count);
    if (cap == 0 or cap >= tk.vocab_size or (cap % 256) != 0) return &.{};
    var out = try a.alloc(u32, cap);
    errdefer a.free(out);
    var n: usize = 0;
    const n_spec: usize = @min(@as(usize, tk.num_special_tokens), cap);
    for (0..n_spec) |sid| {
        out[n] = @intCast(sid);
        n += 1;
    }
    var used = try a.alloc(bool, tk.tokens.items.len);
    defer a.free(used);
    @memset(used, false);
    for (tk.tokens.items, 0..) |bytes, rank| {
        if (n >= cap) break;
        var ascii = bytes.len > 0;
        for (bytes) |b| {
            if (b >= 0x80) {
                ascii = false;
                break;
            }
        }
        if (ascii) {
            out[n] = tk.num_special_tokens + @as(u32, @intCast(rank));
            used[rank] = true;
            n += 1;
        }
    }
    for (0..tk.tokens.items.len) |rank| {
        if (n >= cap) break;
        if (!used[rank]) {
            out[n] = tk.num_special_tokens + @as(u32, @intCast(rank));
            n += 1;
        }
    }
    if (n < cap) {
        a.free(out);
        return &.{};
    }
    return out;
}

test "http_util: buildDraftVocabIds prioritizes specials and pure-ASCII tokens in Tekken rank order" {
    const a = std.testing.allocator;
    const json =
        \\{"config":{"default_num_special_tokens":2,"default_vocab_size":260},
        \\"special_tokens":[{"rank":0,"token_str":"<unk>","is_control":true},{"rank":1,"token_str":"<s>","is_control":true}],
        \\"vocab":[
    ;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, json);
    for (0..258) |i| {
        if (i > 0) try buf.append(a, ',');
        const b64 = if (i == 0) "w6k=" else "YQ=="; // rank 0 non-ASCII "é", ranks 1..257 ASCII "a"
        const entry = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ i, b64 });
        defer a.free(entry);
        try buf.appendSlice(a, entry);
    }
    try buf.appendSlice(a, "]}");
    var tk = try tekken.Tekken.parse(a, buf.items);
    defer tk.deinit();
    const ids = try buildDraftVocabIds(a, &tk, 256);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 256), ids.len);
    try std.testing.expectEqual(@as(u32, 0), ids[0]);
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
    try std.testing.expectEqual(@as(u32, 3), ids[2]); // skipped non-ASCII rank 0 (id 2), picked ASCII rank 1 (id 3)!
}
