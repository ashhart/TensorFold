//! OpenAI-compatible HTTP/1.1 inference server for Mistral 5 Flash (450K/stream, Pixtral vision sidecar, MTP3).
const std = @import("std");
const engine_mod = @import("cuda_engine.zig");
const chat_mod = @import("chat.zig");
const vision_mod = @import("vision.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

const MODEL_ID = "NemoChonk-Flash-422B-A24B-Preview";

const c = std.c;
const posix = std.posix;

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();

    const model_dir = args.next() orelse return error.MissingModelDir;
    const cubin_path = args.next() orelse "mistral5_ops.cubin";
    const port: u16 = if (args.next()) |s| try std.fmt.parseInt(u16, s, 10) else 8080;
    const max_seq: u32 = if (args.next()) |s| try std.fmt.parseInt(u32, s, 10) else 460800;
    const num_slots: u32 = if (args.next()) |s| try std.fmt.parseInt(u32, s, 10) else 4;
    const vision_ep: ?vision_mod.SidecarEndpoint = if (args.next()) |s| try vision_mod.parseEndpoint(s) else null;

    std.debug.print("Loading Tekken v15 tokenizer from {s}...\n", .{model_dir});
    var tk = try tekken.Tekken.load(io, a, model_dir);
    defer tk.deinit();

    std.debug.print("Loading Mistral 5 CUDA engine (max_seq={d}, slots={d}, FP8 KV)...\n", .{ max_seq, num_slots });
    const t0 = std.Io.Clock.awake.now(io);
    var eng = try engine_mod.Engine.loadWithSlots(io, a, model_dir, cubin_path, max_seq, num_slots);
    defer eng.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    const load_s = @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e9;
    std.debug.print("Mistral 5 ready in {d:.2}s on port {d} (max_seq={d}, slots={d}, mtp={}, vision={})\n", .{
        load_s,
        port,
        max_seq,
        num_slots,
        eng.mtp.enabled,
        vision_ep != null,
    });

    const listen_fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (listen_fd < 0) return error.SocketFailed;
    defer _ = c.close(listen_fd);

    var yes: c_int = 1;
    _ = c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr: posix.sockaddr.in = std.mem.zeroes(posix.sockaddr.in);
    addr.family = posix.AF.INET;
    addr.addr = 0;
    addr.port = std.mem.nativeToBig(u16, port);

    if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) < 0) return error.BindFailed;
    if (c.listen(listen_fd, 64) < 0) return error.ListenFailed;

    var shared = try SharedState.init(a, io, &eng, &tk, num_slots, vision_ep);
    defer shared.deinit();

    var req_counter: u64 = 1;
    while (true) {
        const fd = c.accept(listen_fd, null, null);
        if (fd < 0) continue;
        var nodelay: c_int = 1;
        _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));

        const id = req_counter;
        req_counter += 1;
        const th = std.Thread.spawn(.{}, workerEntry, .{ &shared, fd, id }) catch {
            _ = c.close(fd);
            continue;
        };
        th.detach();
    }
}

const SharedState = struct {
    a: Allocator,
    io: std.Io,
    eng: *engine_mod.Engine,
    tk: *const tekken.Tekken,
    vision_ep: ?vision_mod.SidecarEndpoint,
    gpu_mu: std.Io.Mutex = .init,
    slot_mu: std.Io.Mutex = .init,
    slot_busy: []bool,

    fn init(a: Allocator, io: std.Io, eng: *engine_mod.Engine, tk: *const tekken.Tekken, num_slots: u32, vision_ep: ?vision_mod.SidecarEndpoint) !SharedState {
        const busy = try a.alloc(bool, num_slots);
        @memset(busy, false);
        return .{ .a = a, .io = io, .eng = eng, .tk = tk, .vision_ep = vision_ep, .slot_busy = busy };
    }

    fn deinit(self: *SharedState) void {
        self.a.free(self.slot_busy);
    }

    fn acquireSlot(self: *SharedState) ?usize {
        self.slot_mu.lockUncancelable(self.io);
        defer self.slot_mu.unlock(self.io);
        for (self.slot_busy, 0..) |*b, i| {
            if (!b.*) {
                b.* = true;
                return i;
            }
        }
        return null;
    }

    fn releaseSlot(self: *SharedState, slot: usize) void {
        self.slot_mu.lockUncancelable(self.io);
        defer self.slot_mu.unlock(self.io);
        self.slot_busy[slot] = false;
    }
};

fn workerEntry(shared: *SharedState, fd: c_int, req_id: u64) void {
    defer _ = c.close(fd);
    _ = shared.eng.cuda.cuCtxSetCurrent(shared.eng.cuda.ctx);
    var rng = std.Random.DefaultPrng.init(0x5eed1234abcd5678 ^ req_id);
    handleConn(shared, fd, &rng, req_id) catch |err| {
        std.debug.print("Request #{d} error: {s}\n", .{ req_id, @errorName(err) });
    };
}

fn writeAll(fd: c_int, data: []const u8) !void {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.write(fd, data.ptr + sent, data.len - sent);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
}

fn readHttpRequest(a: Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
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
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn sendJson(a: Allocator, fd: c_int, status: []const u8, body: []const u8) !void {
    const hdr = try std.fmt.allocPrint(
        a,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    );
    defer a.free(hdr);
    try writeAll(fd, hdr);
    try writeAll(fd, body);
}

fn sendSseHeaders(fd: c_int) !void {
    try writeAll(
        fd,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    );
}

fn appendJsonEscaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
                const esc = try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch});
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, ch),
        }
    }
    try out.append(a, '"');
}

fn handleConn(shared: *SharedState, fd: c_int, rng: *std.Random.DefaultPrng, req_id: u64) !void {
    const a = shared.a;
    const raw = try readHttpRequest(a, fd);
    defer a.free(raw);
    if (raw.len == 0) return;

    const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return;
    const req_line = raw[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const path_raw = parts.next() orelse return;
    const path = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;
    const body_start = (std.mem.indexOf(u8, raw, "\r\n\r\n") orelse raw.len) + 4;
    const body = if (body_start <= raw.len) raw[body_start..] else "";

    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/healthz"))) {
        return sendJson(a, fd, "200 OK", "{\"status\":\"ok\"}");
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        const resp = try std.fmt.allocPrint(
            a,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"mistralai\",\"max_model_len\":{d}}}]}}",
            .{ MODEL_ID, shared.eng.max_seq },
        );
        defer a.free(resp);
        return sendJson(a, fd, "200 OK", resp);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/tokenize")) {
        return handleTokenize(a, fd, shared.tk, body);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, false);
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
        return handleCompletions(shared, fd, rng, req_id, body, true);
    }
    return sendJson(a, fd, "404 Not Found", "{\"error\":\"not found\"}");
}

fn handleTokenize(a: Allocator, fd: c_int, tk: *const tekken.Tekken, body: []const u8) !void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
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

fn getJsonF32(o: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = o.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

fn getJsonU32(o: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = o.get(key) orelse return default;
    return if (v == .integer and v.integer > 0) @intCast(v.integer) else default;
}

fn getJsonBool(o: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const v = o.get(key) orelse return default;
    return if (v == .bool) v.bool else default;
}

fn handleCompletions(
    shared: *SharedState,
    fd: c_int,
    rng: *std.Random.DefaultPrng,
    req_id: u64,
    body: []const u8,
    is_chat: bool,
) !void {
    const a = shared.a;
    const io = shared.io;
    const eng = shared.eng;
    const tk = shared.tk;

    const slot = shared.acquireSlot() orelse {
        return sendJson(a, fd, "503 Service Unavailable", "{\"error\":\"all slots busy, retry shortly\"}");
    };
    defer shared.releaseSlot(slot);

    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
    };
    defer parsed.deinit();
    if (parsed.value != .object) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"expected object\"}");
    const o = parsed.value.object;

    const max_tokens = getJsonU32(o, "max_tokens", getJsonU32(o, "max_completion_tokens", 1024));
    const temperature = getJsonF32(o, "temperature", 0.0);
    const top_p = getJsonF32(o, "top_p", 1.0);
    const min_p = getJsonF32(o, "min_p", 0.005);
    const stream = getJsonBool(o, "stream", false);

    var vis_batch: ?vision_mod.VisionBatch = null;
    defer if (vis_batch) |*vb| vb.deinit();
    var vis_row_map: ?[]i32 = null;
    defer if (vis_row_map) |rm| a.free(rm);

    var in_ids: []u32 = undefined;
    if (is_chat) {
        const msgs_val = o.get("messages") orelse return sendJson(a, fd, "400 Bad Request", "{\"error\":\"missing messages\"}");
        if (msgs_val != .array) return sendJson(a, fd, "400 Bad Request", "{\"error\":\"messages must be array\"}");
        var b64_images: std.ArrayList([]const u8) = .empty;
        defer b64_images.deinit(a);
        for (msgs_val.array.items) |mv| {
            if (mv != .object) continue;
            if (mv.object.get("content")) |cv| if (cv == .array) {
                for (cv.array.items) |part| {
                    if (part != .object) continue;
                    if (part.object.get("image_url")) |iu| if (iu == .object) {
                        if (iu.object.get("url")) |uv| if (uv == .string) {
                            const payload = vision_mod.extractBase64Payload(uv.string) catch {
                                return sendJson(a, fd, "400 Bad Request", "{\"error\":\"invalid image_url payload\"}");
                            };
                            try b64_images.append(a, payload);
                        };
                    };
                }
            };
        }
        if (b64_images.items.len > 0) {
            const ep = shared.vision_ep orelse {
                return sendJson(a, fd, "400 Bad Request", "{\"error\":\"vision sidecar not configured\"}");
            };
            vis_batch = vision_mod.encodeImagesTcp(a, ep, b64_images.items, eng.cfg.dim) catch {
                return sendJson(a, fd, "502 Bad Gateway", "{\"error\":\"vision sidecar encoding failed\"}");
            };
        }

        var msgs: std.ArrayList(chat_mod.Message) = .empty;
        defer msgs.deinit(a);
        var parts_arena = std.heap.ArenaAllocator.init(a);
        defer parts_arena.deinit();
        const pa = parts_arena.allocator();
        var img_cursor: usize = 0;

        for (msgs_val.array.items) |mv| {
            if (mv != .object) continue;
            const role = if (mv.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
            if (mv.object.get("content")) |cv| {
                if (cv == .string) {
                    try msgs.append(a, .{ .role = role, .content = cv.string });
                } else if (cv == .array) {
                    var cparts: std.ArrayList(chat_mod.ContentPart) = .empty;
                    for (cv.array.items) |part| {
                        if (part != .object) continue;
                        if (part.object.get("text")) |tv| if (tv == .string) {
                            try cparts.append(pa, .{ .text = tv.string });
                        };
                        if (part.object.get("image_url") != null and vis_batch != null and img_cursor < vis_batch.?.images.len) {
                            try cparts.append(pa, .{ .image = vis_batch.?.images[img_cursor].grid });
                            img_cursor += 1;
                        }
                    }
                    try msgs.append(a, .{ .role = role, .parts = try cparts.toOwnedSlice(pa) });
                }
            }
        }
        in_ids = try chat_mod.formatMessages(a, tk, msgs.items);
        if (vis_batch) |*vb| {
            vis_row_map = try vision_mod.buildVisionRowMap(a, in_ids, chat_mod.Special.image, vb.totalRows());
        }
    } else {
        const prompt = if (o.get("prompt")) |v| (if (v == .string) v.string else "") else "";
        const raw_enc = try tk.encode(prompt, false);
        defer a.free(raw_enc);
        in_ids = try a.alloc(u32, raw_enc.len + 1);
        in_ids[0] = chat_mod.Special.bos;
        @memcpy(in_ids[1..], raw_enc);
    }
    defer a.free(in_ids);

    if (in_ids.len + 1 >= eng.max_seq) {
        return sendJson(a, fd, "400 Bad Request", "{\"error\":\"prompt exceeds max_seq\"}");
    }

    const row_bytes: usize = @as(usize, eng.cfg.dim) * 2;
    {
        shared.gpu_mu.lockUncancelable(io);
        defer shared.gpu_mu.unlock(io);
        try eng.resetSlot(slot);
    }
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    for (in_ids, 0..) |tid, i| {
        const is_last = (i + 1 == in_ids.len);
        var vis_row: ?[]const u8 = null;
        if (vis_row_map) |rm| {
            if (rm[i] >= 0 and vis_batch != null) {
                const r_idx: usize = @intCast(rm[i]);
                vis_row = vis_batch.?.bf16_bytes[r_idx * row_bytes .. (r_idx + 1) * row_bytes];
            }
        }
        shared.gpu_mu.lockUncancelable(io);
        defer shared.gpu_mu.unlock(io);
        next_tok = try eng.forwardTokenSlot(slot, tid, pos, vis_row, is_last, temperature, top_p, min_p, rng);
        pos += 1;
    }

    if (stream) try sendSseHeaders(fd);

    var gen_content: std.ArrayList(u8) = .empty;
    defer gen_content.deinit(a);
    var gen_reason: std.ArrayList(u8) = .empty;
    defer gen_reason.deinit(a);
    var in_think = false;
    var comp_tokens: u32 = 0;
    var finish_reason: []const u8 = "length";

    var step: u32 = 0;
    while (step < max_tokens and pos < eng.max_seq) : (step += 1) {
        const tok = next_tok;
        if (tok == chat_mod.Special.eos) {
            finish_reason = "stop";
            break;
        }
        comp_tokens += 1;
        var is_control = false;
        if (is_chat and tok == chat_mod.Special.think) {
            in_think = true;
            is_control = true;
        } else if (is_chat and tok == chat_mod.Special.think_end) {
            in_think = false;
            is_control = true;
        }
        if (!is_control) {
            const single = [_]u32{tok};
            const piece = try tk.decode(&single, true);
            defer a.free(piece);
            if (stream) {
                try writeSseToken(a, fd, req_id, is_chat, in_think, piece);
            } else if (in_think) {
                try gen_reason.appendSlice(a, piece);
            } else {
                try gen_content.appendSlice(a, piece);
            }
        }
        if (step + 1 < max_tokens and pos < eng.max_seq) {
            shared.gpu_mu.lockUncancelable(io);
            defer shared.gpu_mu.unlock(io);
            next_tok = try eng.forwardTokenSlot(slot, tok, pos, null, true, temperature, top_p, min_p, rng);
            pos += 1;
        }
    }

    if (stream) {
        const obj_type = if (is_chat) "chat.completion.chunk" else "text_completion";
        const done = try std.fmt.allocPrint(
            a,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"{s}\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{ req_id, obj_type, MODEL_ID, finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens },
        );
        defer a.free(done);
        try writeAll(fd, done);
        return;
    }

    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    if (is_chat) {
        const hdr = try std.fmt.allocPrint(a, "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":", .{ req_id, MODEL_ID });
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try appendJsonEscaped(a, &resp, gen_content.items);
        if (gen_reason.items.len > 0) {
            try resp.appendSlice(a, ",\"reasoning_content\":");
            try appendJsonEscaped(a, &resp, gen_reason.items);
        }
        const tail = try std.fmt.allocPrint(a, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens });
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    } else {
        const hdr = try std.fmt.allocPrint(a, "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":", .{ req_id, MODEL_ID });
        defer a.free(hdr);
        try resp.appendSlice(a, hdr);
        try appendJsonEscaped(a, &resp, gen_content.items);
        const tail = try std.fmt.allocPrint(a, ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{ finish_reason, in_ids.len, comp_tokens, in_ids.len + comp_tokens });
        defer a.free(tail);
        try resp.appendSlice(a, tail);
    }
    return sendJson(a, fd, "200 OK", resp.items);
}

fn writeSseToken(a: Allocator, fd: c_int, req_id: u64, is_chat: bool, in_think: bool, piece: []const u8) !void {
    var chunk: std.ArrayList(u8) = .empty;
    defer chunk.deinit(a);
    var idb: [24]u8 = undefined;
    const id_s = try std.fmt.bufPrint(&idb, "{d}", .{req_id});
    if (is_chat) {
        const field = if (in_think) "reasoning_content" else "content";
        try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
        try chunk.appendSlice(a, id_s);
        try chunk.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"" ++ MODEL_ID ++ "\",\"choices\":[{\"index\":0,\"delta\":{\"");
        try chunk.appendSlice(a, field);
        try chunk.appendSlice(a, "\":");
        try appendJsonEscaped(a, &chunk, piece);
        try chunk.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
    } else {
        try chunk.appendSlice(a, "data: {\"id\":\"cmpl-");
        try chunk.appendSlice(a, id_s);
        try chunk.appendSlice(a, "\",\"object\":\"text_completion\",\"model\":\"" ++ MODEL_ID ++ "\",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonEscaped(a, &chunk, piece);
        try chunk.appendSlice(a, ",\"finish_reason\":null}]}\n\n");
    }
    try writeAll(fd, chunk.items);
}
