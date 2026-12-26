//! HTTP client and abstract responder vtable for `tensorfold verify`.

const std = @import("std");
const seal = @import("verify_seal.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const user_agent = "TensorFold-verify/1";
pub const max_response_bytes: usize = 8 << 20;
pub const default_timeout_s: u32 = @import("verify_args.zig").default_timeout_s;

pub const Message = struct {
    role: []const u8,
    content: []const u8,
};

pub const Request = struct {
    model: []const u8,
    messages: []const Message,
    max_tokens: u32,
    temperature: f64 = 0.0,
    draft: ?bool = null,
    cache_salt: ?[]const u8 = null,
    return_token_ids: bool = true,
    logprobs: bool = false,
    top_logprobs: ?u8 = null,
    ignore_eos: bool = true,
    // Diagnostic metadata for in-process mock/engine harnesses; not serialized on the wire.
    check_tag: []const u8 = "",
    lane_index: u32 = 0,
};

pub const CallError = error{
    InvalidUrl,
    InvalidApiKey,
    ConnectFailed,
    HttpRefused,
    UnsupportedCacheSalt,
    InvalidResponse,
    TokenShaMismatch,
    ResponseTooLarge,
    MissingTokenEvidence,
    TokenCountMismatch,
    MissingLogprobEvidence,
    Timeout,
    DeadlineUnavailable,
    OutOfMemory,
};

/// The logprob rows a request asked for, which its reply must carry for every token.
pub const Want = struct {
    logprobs: bool = false,
    top_logprobs: ?u8 = null,

    pub fn of(req: Request) Want {
        return .{ .logprobs = req.logprobs, .top_logprobs = if (req.logprobs) req.top_logprobs else null };
    }
};

/// Backend-agnostic completion responder: implemented by HttpResponder and by host test harnesses.
pub const Responder = struct {
    ctx: *anyopaque,
    call_fn: *const fn (*anyopaque, Allocator, Request) CallError!seal.Reply,

    pub fn call(self: Responder, a: Allocator, req: Request) CallError!seal.Reply {
        return self.call_fn(self.ctx, a, req);
    }
};

/// Formats the chat completions endpoint URL from a base URL, adding `/v1` when absent.
pub fn chatEndpoint(a: Allocator, base_url: []const u8) CallError![]u8 {
    const trimmed = std.mem.trimEnd(u8, base_url, "/");
    const uri = std.Uri.parse(trimmed) catch return error.InvalidUrl;
    const is_http = std.ascii.eqlIgnoreCase(uri.scheme, "http") or std.ascii.eqlIgnoreCase(uri.scheme, "https");
    if (!is_http or uri.user != null or uri.password != null) return error.InvalidUrl;
    const host = (uri.host orelse return error.InvalidUrl).percent_encoded;
    if (host.len == 0) return error.InvalidUrl;
    if (uri.query != null or uri.fragment != null) return error.InvalidUrl;
    if (std.mem.endsWith(u8, trimmed, "/v1/chat/completions")) return a.dupe(u8, trimmed);
    if (std.mem.endsWith(u8, trimmed, "/v1")) {
        return std.fmt.allocPrint(a, "{s}/chat/completions", .{trimmed});
    }
    return std.fmt.allocPrint(a, "{s}/v1/chat/completions", .{trimmed});
}

fn writeJsonString(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0x08 => try w.writeAll("\\b"),
        0x0c => try w.writeAll("\\f"),
        else => if (ch < 0x20) {
            try w.print("\\u{x:0>4}", .{ch});
        } else {
            try w.writeByte(ch);
        },
    };
    try w.writeByte('"');
}

/// Serializes one deterministic `/v1/chat/completions` JSON request body.
pub fn buildRequestBody(a: Allocator, req: Request) Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    w.writeAll("{\"model\":") catch return error.OutOfMemory;
    writeJsonString(w, req.model) catch return error.OutOfMemory;
    w.writeAll(",\"messages\":[") catch return error.OutOfMemory;
    for (req.messages, 0..) |m, idx| {
        if (idx > 0) w.writeByte(',') catch return error.OutOfMemory;
        w.writeAll("{\"role\":") catch return error.OutOfMemory;
        writeJsonString(w, m.role) catch return error.OutOfMemory;
        w.writeAll(",\"content\":") catch return error.OutOfMemory;
        writeJsonString(w, m.content) catch return error.OutOfMemory;
        w.writeByte('}') catch return error.OutOfMemory;
    }
    w.print(
        "],\"max_tokens\":{d},\"temperature\":{d},\"stream\":false,\"return_token_ids\":{s},\"ignore_eos\":{s}",
        .{
            req.max_tokens,
            req.temperature,
            if (req.return_token_ids) "true" else "false",
            if (req.ignore_eos) "true" else "false",
        },
    ) catch return error.OutOfMemory;
    w.writeAll(",\"presence_penalty\":0,\"frequency_penalty\":0") catch return error.OutOfMemory;
    w.writeAll(",\"chat_template_kwargs\":{\"enable_thinking\":false}") catch return error.OutOfMemory;
    if (req.draft) |d| {
        w.print(",\"draft\":{s}", .{if (d) "true" else "false"}) catch return error.OutOfMemory;
    }
    if (req.cache_salt) |salt| {
        w.writeAll(",\"cache_salt\":") catch return error.OutOfMemory;
        writeJsonString(w, salt) catch return error.OutOfMemory;
    }
    if (req.logprobs) {
        w.writeAll(",\"logprobs\":true") catch return error.OutOfMemory;
        if (req.top_logprobs) |top| {
            w.print(",\"top_logprobs\":{d}", .{top}) catch return error.OutOfMemory;
        }
    }
    w.writeByte('}') catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

fn jsonU64(val: ?std.json.Value) u64 {
    const v = val orelse return 0;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else 0,
        else => 0,
    };
}

/// A usage count: null when absent or null, refused when present but not a non-negative integer.
fn usageCount(val: ?std.json.Value) CallError!?u64 {
    const v = val orelse return null;
    return switch (v) {
        .null => null,
        .integer => |n| if (n >= 0) @intCast(n) else error.InvalidResponse,
        else => error.InvalidResponse,
    };
}

fn jsonFloatBits(val: ?std.json.Value) ?u64 {
    const v = val orelse return null;
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return null,
    };
    return @bitCast(f);
}

/// A non-negative integer member, null when absent or null; any other value refuses the reply.
fn optCount(o: std.json.ObjectMap, key: []const u8) CallError!?u64 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .null => null,
        .integer => |n| if (n >= 0) @intCast(n) else error.InvalidResponse,
        else => error.InvalidResponse,
    };
}

fn putTagged(h: *Sha256, tag: u8, bytes: []const u8) void {
    var buf: [9]u8 = undefined;
    buf[0] = tag;
    std.mem.writeInt(u64, buf[1..9], bytes.len, .little);
    h.update(&buf);
    h.update(bytes);
}

fn putU64(h: *Sha256, tag: u8, val: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, val, .little);
    putTagged(h, tag, &buf);
}

/// An entry's bytes and token ID where given, rank, logprob bits, then its text; with neither, `unverified`.
fn logprobEntry(h: *Sha256, v: std.json.Value, rank: u64, unverified: *u64) CallError!void {
    if (v != .object) return error.MissingLogprobEvidence;
    const o = v.object;
    const tok = o.get("token") orelse return error.MissingLogprobEvidence;
    if (tok != .string) return error.MissingLogprobEvidence;
    const bits = jsonFloatBits(o.get("logprob")) orelse return error.MissingLogprobEvidence;
    var identified = false;
    switch (o.get("bytes") orelse @as(std.json.Value, .null)) {
        .null => putTagged(h, 'b', ""),
        .array => |list| {
            for (list.items) |item| {
                if (item != .integer or item.integer < 0 or item.integer > 255) return error.MissingLogprobEvidence;
            }
            putTagged(h, 'B', "");
            putU64(h, 'n', list.items.len);
            for (list.items) |item| h.update(&.{@as(u8, @intCast(item.integer))});
            identified = true;
        },
        else => return error.MissingLogprobEvidence,
    }
    const id = optCount(o, "token_id") catch return error.MissingLogprobEvidence;
    if (id) |n| {
        if (n > std.math.maxInt(u32)) return error.MissingLogprobEvidence;
        putU64(h, 'I', n);
        identified = true;
    } else putTagged(h, 'i', "");
    putU64(h, 'R', rank);
    putU64(h, 'L', bits);
    putTagged(h, 'T', tok.string);
    if (!identified) unverified.* += 1;
}

pub const LogprobDigest = struct { sha256: [64]u8, unverified: u64 };

/// Versioned digest of the exposed logprobs, a row per token in order; a missing, extra or malformed row refuses.
pub fn logprobDigest(rows: []const std.json.Value, tokens: u64, top: ?u8, server: ?[64]u8) CallError!LogprobDigest {
    if (rows.len != tokens) return error.MissingLogprobEvidence;
    var h = Sha256.init(.{});
    h.update("tensorfold-logprobs-v3");
    h.update(if (server) |*d| d else "-");
    var unverified: u64 = 0;
    putU64(&h, 'N', rows.len);
    for (rows) |row| {
        try logprobEntry(&h, row, 0, &unverified);
        const n = top orelse continue;
        const alts = row.object.get("top_logprobs") orelse return error.MissingLogprobEvidence;
        if (alts != .array or alts.array.items.len > n) return error.MissingLogprobEvidence;
        putU64(&h, 'A', alts.array.items.len);
        for (alts.array.items, 1..) |alt, rank| try logprobEntry(&h, alt, rank, &unverified);
    }
    return .{ .sha256 = std.fmt.bytesToHex(h.finalResult(), .lower), .unverified = unverified };
}

/// The server's decode seconds as nanoseconds; anything but a finite, non-negative number is no evidence.
fn decodeNs(val: ?std.json.Value) ?u64 {
    const v = val orelse return null;
    const secs: f64 = switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return null,
    };
    if (!(secs >= 0 and secs < 1e9)) return null;
    return @intFromFloat(secs * std.time.ns_per_s);
}

/// Parses a `/v1/chat/completions` reply; refuses one without complete token evidence or the logprobs `want` names.
pub fn parseCompletionResponse(a: Allocator, body: []const u8, want: Want) CallError!seal.Reply {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.InvalidResponse;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidResponse;
    const root = parsed.value.object;

    const choices_val = root.get("choices") orelse return error.InvalidResponse;
    if (choices_val != .array or choices_val.array.items.len == 0) return error.InvalidResponse;
    const first_choice = choices_val.array.items[0];
    if (first_choice != .object) return error.InvalidResponse;
    const choice_obj = first_choice.object;

    const msg_val = choice_obj.get("message") orelse return error.InvalidResponse;
    if (msg_val != .object) return error.InvalidResponse;
    const content_raw = if (msg_val.object.get("content")) |cv| switch (cv) {
        .string => |s| s,
        .null => "",
        else => return error.InvalidResponse,
    } else "";
    const content = try a.dupe(u8, content_raw);
    errdefer a.free(content);
    const content_sha = seal.sha256Hex(content);
    const finish_reason: ?[]const u8 = if (choice_obj.get("finish_reason")) |fv| switch (fv) {
        .string => |text| try a.dupe(u8, text),
        .null => null,
        else => return error.InvalidResponse,
    } else null;
    errdefer if (finish_reason) |f| a.free(f);

    var token_ids_list: std.ArrayList(u32) = .empty;
    errdefer token_ids_list.deinit(a);
    var ids_present = false;
    var server_token_sha256: ?[]const u8 = null;
    var server_token_sha_short: ?[]const u8 = null;
    var logit_sha: ?[64]u8 = null;
    var drafts_enabled: ?bool = null;
    var drafted_tokens: ?u64 = null;
    var accepted_tokens: ?u64 = null;
    var decode_ns: ?u64 = null;

    if (root.get("tensorfold")) |tf_val| {
        if (tf_val == .object) {
            const tf_obj = tf_val.object;
            if (tf_obj.get("token_ids")) |ids_val| {
                if (ids_val != .array) return error.InvalidResponse;
                ids_present = true;
                for (ids_val.array.items) |item| {
                    if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                        return error.InvalidResponse;
                    }
                    try token_ids_list.append(a, @intCast(item.integer));
                }
            }
            if (tf_obj.get("token_sha256")) |v| {
                if (v != .string or !seal.isLowerHex64(v.string)) return error.InvalidResponse;
                server_token_sha256 = v.string;
            }
            if (tf_obj.get("token_sha")) |v| {
                if (v == .string and v.string.len >= 12) server_token_sha_short = v.string;
            }
            if (tf_obj.get("logit_sha256")) |v| {
                if (v != .string or !seal.isLowerHex64(v.string)) return error.InvalidResponse;
                logit_sha = v.string[0..64].*;
            }
            if (tf_obj.get("drafts")) |v| {
                if (v != .bool) return error.InvalidResponse;
                drafts_enabled = v.bool;
            }
            decode_ns = decodeNs(tf_obj.get("seconds"));
        }
    }

    if (root.get("speculative")) |spec_val| {
        if (spec_val != .object) return error.InvalidResponse;
        if (spec_val.object.get("drafted")) |v| {
            if (v != .integer or v.integer < 0) return error.InvalidResponse;
            drafted_tokens = @intCast(v.integer);
        }
        if (spec_val.object.get("accepted")) |v| {
            if (v != .integer or v.integer < 0) return error.InvalidResponse;
            accepted_tokens = @intCast(v.integer);
        }
    }

    var reported_tokens: ?u64 = null;
    var prompt_tokens: u64 = 0;
    var cached_tokens: ?u64 = null;
    if (root.get("usage")) |u_val| {
        if (u_val == .object) {
            const uo = u_val.object;
            prompt_tokens = jsonU64(uo.get("prompt_tokens"));
            reported_tokens = try usageCount(uo.get("completion_tokens"));
            if (uo.get("prompt_tokens_details")) |d_val| {
                if (d_val == .object) cached_tokens = try optCount(d_val.object, "cached_tokens");
            }
        }
    }

    const token_ids = try token_ids_list.toOwnedSlice(a);
    errdefer a.free(token_ids);

    // only a positive, complete token stream qualifies: content bytes and short fingerprints never stand in for it
    var token_sha: [64]u8 = undefined;
    var evidence: seal.TokenEvidence = undefined;
    var completion_tokens: u64 = 0;
    if (ids_present) {
        if (token_ids.len == 0) return error.MissingTokenEvidence;
        if (reported_tokens) |n| if (n != token_ids.len) return error.TokenCountMismatch;
        token_sha = seal.tokenIdsSha256Hex(token_ids);
        if (server_token_sha256) |s64| {
            if (!std.mem.eql(u8, s64, &token_sha)) return error.TokenShaMismatch;
        }
        if (server_token_sha_short) |s12| {
            const cmp_len = @min(s12.len, token_sha.len);
            if (!std.mem.eql(u8, s12[0..cmp_len], token_sha[0..cmp_len])) return error.TokenShaMismatch;
        }
        evidence = .token_ids;
        completion_tokens = token_ids.len;
    } else if (server_token_sha256) |s64| {
        completion_tokens = reported_tokens orelse return error.MissingTokenEvidence;
        if (completion_tokens == 0) return error.MissingTokenEvidence;
        token_sha = s64[0..64].*;
        evidence = .canonical_hash;
    } else return error.MissingTokenEvidence;

    var logprob_unverified: u64 = 0;
    if (want.logprobs) {
        const lp_val = choice_obj.get("logprobs") orelse return error.MissingLogprobEvidence;
        if (lp_val != .object) return error.MissingLogprobEvidence;
        const rows = lp_val.object.get("content") orelse return error.MissingLogprobEvidence;
        if (rows != .array or rows.array.items.len == 0) return error.MissingLogprobEvidence;
        const got = try logprobDigest(rows.array.items, completion_tokens, want.top_logprobs, logit_sha);
        logit_sha = got.sha256;
        logprob_unverified = got.unverified;
    }

    return .{
        .token_evidence = evidence,
        .token_ids = token_ids,
        .token_sha256 = token_sha,
        .content = content,
        .content_sha256 = content_sha,
        .logit_sha256 = logit_sha,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = completion_tokens,
        .cached_tokens = cached_tokens,
        .finish_reason = finish_reason,
        .drafts_enabled = drafts_enabled,
        .drafted_tokens = drafted_tokens,
        .accepted_tokens = accepted_tokens,
        .decode_ns = decode_ns,
        .logprob_unverified = logprob_unverified,
    };
}

/// One request and its reply, run as a task so the caller can stop waiting at the deadline.
const Exchange = struct {
    a: Allocator,
    io: std.Io,
    uri: std.Uri,
    payload: []const u8,
    auth: std.http.Client.Request.Headers.Value,
    want: Want,
    done: std.atomic.Value(bool) = .init(false),
    out: CallError!seal.Reply = error.ConnectFailed,

    fn run(x: *Exchange) void {
        defer x.done.store(true, .release);
        x.out = x.send();
    }

    fn send(x: *Exchange) CallError!seal.Reply {
        // One client per call allows concurrent verification lanes to run in parallel threads safely.
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = x.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();

        var http_req = client.request(.POST, x.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .content_type = .{ .override = "application/json" },
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = x.auth,
            },
        }) catch return error.ConnectFailed;
        defer http_req.deinit();

        http_req.sendBodyComplete(@constCast(x.payload)) catch return error.ConnectFailed;
        var resp = http_req.receiveHead(&.{}) catch return error.ConnectFailed;

        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        const body = reader.allocRemaining(x.a, .limited(max_response_bytes)) catch |err| switch (err) {
            error.StreamTooLong => return error.ResponseTooLarge,
            else => return error.ConnectFailed,
        };
        defer x.a.free(body);

        if (resp.head.status.class() != .success) {
            if (@backingInt(resp.head.status) == 400 and std.mem.indexOf(u8, body, "cache_salt") != null) {
                return error.UnsupportedCacheSalt;
            }
            return error.HttpRefused;
        }
        return parseCompletionResponse(x.a, body, x.want);
    }
};

fn now(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

/// Runs `x` under a deadline covering connect, send, head and body; past it the task is canceled and joined.
fn exchangeBounded(io: std.Io, x: *Exchange, timeout_s: u32) CallError!seal.Reply {
    const deadline = now(io) + @as(i96, timeout_s) * std.time.ns_per_s;
    var future = io.concurrent(Exchange.run, .{x}) catch return error.DeadlineUnavailable;
    while (!x.done.load(.acquire)) {
        if (now(io) >= deadline) {
            future.cancel(io);
            return error.Timeout;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            future.cancel(io);
            return error.Timeout;
        };
    }
    future.await(io);
    return x.out;
}

/// Real HTTP responder talking to a running TensorFold OpenAI-compatible server.
pub const HttpResponder = struct {
    io: std.Io,
    base_url: []const u8,
    api_key: ?[]const u8 = null,
    timeout_s: u32 = default_timeout_s,

    pub fn responder(self: *HttpResponder) Responder {
        return .{ .ctx = self, .call_fn = callImpl };
    }

    fn callImpl(ctx: *anyopaque, a: Allocator, req: Request) CallError!seal.Reply {
        const self: *HttpResponder = @ptrCast(@alignCast(ctx));
        if (self.timeout_s == 0) return error.DeadlineUnavailable;
        const endpoint = try chatEndpoint(a, self.base_url);
        defer a.free(endpoint);
        const uri = std.Uri.parse(endpoint) catch return error.InvalidUrl;
        const payload = try buildRequestBody(a, req);
        defer a.free(payload);

        var auth_buf: [520]u8 = undefined;
        var auth_header: std.http.Client.Request.Headers.Value = .default;
        if (self.api_key) |key| {
            if (key.len > 0) {
                for (key) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidApiKey;
                const bearer = std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{key}) catch return error.InvalidApiKey;
                auth_header = .{ .override = bearer };
            }
        }

        var x: Exchange = .{
            .a = a,
            .io = self.io,
            .uri = uri,
            .payload = payload,
            .auth = auth_header,
            .want = .of(req),
        };
        // the reply's whole server-side life falls inside this window, which bounds its decode time
        const sent = now(self.io);
        var reply = try exchangeBounded(self.io, &x, self.timeout_s);
        reply.sent_ns = @intCast(@max(0, sent));
        reply.received_ns = @intCast(@max(0, now(self.io)));
        return reply;
    }
};
