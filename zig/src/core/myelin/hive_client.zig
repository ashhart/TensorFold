//! Pure-Zig Myelin Hive registry HTTP/HTTPS sync client for hive-server/worker.js.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Ed25519 = std.crypto.sign.Ed25519;
pub const schema = "myelin.pckg.v2";
pub const service_name = "tensorfold-myelin-hive";
pub const user_agent = "TensorFold-hive/1";
pub const max_response_bytes: usize = 512 * 1024;
pub const max_genome_request_bytes: usize = 256 * 1024;
pub const max_vote_request_bytes: usize = 16 * 1024;
pub const max_url_bytes = @import("hive_client_url.zig").max_bytes;
pub const max_genome_id_bytes: usize = 64;
pub const max_filter_bytes: usize = 128;
pub const max_bearer_bytes: usize = 512;
pub const ClientError = error{ OutOfMemory, InvalidUrl, UrlRefused, InvalidGenomeId, InvalidRequest, RequestTooLarge, ResponseTooLarge, InvalidResponse, HttpStatus, RedirectRefused, InvalidAuthorization, TransportFailure, Timeout, SignatureInvalid, MissingSignature };
pub const Method = enum { GET, POST };
pub const Request = struct {
    method: Method,
    url: []const u8,
    body: []const u8 = "",
    content_type: ?[]const u8 = null,
    accept: []const u8 = "application/json",
    authorization: ?[]const u8 = null,
    timeout_ms: u32 = 10_000,
};
pub const Response = struct {
    status: u16,
    body: []u8,
    pub fn deinit(self: *Response, allocator: Allocator) void {
        allocator.free(self.body);
        self.* = undefined;
    }
};
pub const Transport = struct {
    ctx: ?*anyopaque = null,
    send_fn: *const fn (?*anyopaque, Allocator, Request) ClientError!Response,
    pub fn send(self: Transport, allocator: Allocator, request: Request) ClientError!Response {
        return self.send_fn(self.ctx, allocator, request);
    }
};
pub const VerifyFn = *const fn (allocator: Allocator, genome: Value) ClientError!void;
pub const RetryPolicy = struct {
    max_attempts: u8 = 3,
    base_backoff_ms: u32 = 250,
    max_backoff_ms: u32 = 5_000,
    pub fn clamped(self: RetryPolicy) RetryPolicy {
        const base = std.math.clamp(self.base_backoff_ms, 50, 10_000);
        const max = @max(base, std.math.clamp(self.max_backoff_ms, 100, 60_000));
        return .{ .max_attempts = std.math.clamp(self.max_attempts, 1, 8), .base_backoff_ms = base, .max_backoff_ms = max };
    }
    pub fn retryDelayMs(self: RetryPolicy, attempt: u8) u32 {
        const p = self.clamped();
        const shift: u6 = @intCast(@min(attempt, 16));
        const scaled: u64 = @as(u64, p.base_backoff_ms) << shift;
        return @intCast(@min(scaled, @as(u64, p.max_backoff_ms)));
    }
};
pub const Options = struct {
    bearer_token: ?[]const u8 = null,
    verify_fn: ?VerifyFn = null,
    retry: RetryPolicy = .{},
    timeout_ms: u32 = 10_000,
};
pub const GenomeFilter = struct {
    chip: ?[]const u8 = null,
    arch: ?[]const u8 = null,
    backend: ?[]const u8 = null,
};
pub const Health = struct { pinned_publishers: u64 };
pub const Genome = struct {
    arena: std.heap.ArenaAllocator,
    genome_id: []const u8,
    publisher_pubkey: []const u8,
    signature: []const u8,
    code_sha256: []const u8,
    gain_pct: f64,
    chip_norm: []const u8,
    backend: []const u8,
    arch: ?[]const u8,
    verifications: u64,
    pub fn deinit(self: *Genome) void {
        self.arena.deinit();
        self.* = undefined;
    }
};
pub const GenomeList = struct {
    genomes: []Genome,
    pub fn deinit(self: *GenomeList, allocator: Allocator) void {
        for (self.genomes) |*g| g.deinit();
        allocator.free(self.genomes);
        self.* = undefined;
    }
};
pub const Mutation = struct {
    genome_id_buf: [max_genome_id_bytes]u8 = undefined,
    genome_id_len: u8 = 0,
    verifications: u64,
};
pub const Client = struct {
    allocator: Allocator,
    transport: Transport,
    base_url: []u8,
    bearer_token: ?[]u8,
    verify_fn: ?VerifyFn,
    retry: RetryPolicy,
    timeout_ms: u32,
    last_status: u16 = 0,
    pub fn init(allocator: Allocator, base_url: []const u8, transport: Transport, options: Options) ClientError!Client {
        if (base_url.len > max_url_bytes or std.mem.indexOfScalar(u8, base_url, '?') != null) return error.UrlRefused;
        const base = std.mem.trimEnd(u8, base_url, "/");
        if (!urlAllowed(base)) return error.UrlRefused;
        const base_copy = try allocator.dupe(u8, base);
        errdefer allocator.free(base_copy);
        var token_copy: ?[]u8 = null;
        if (options.bearer_token) |token| {
            if (!validBearer(token)) return error.InvalidAuthorization;
            token_copy = try allocator.dupe(u8, token);
        }
        return .{
            .allocator = allocator,
            .transport = transport,
            .base_url = base_copy,
            .bearer_token = token_copy,
            .verify_fn = options.verify_fn,
            .retry = options.retry.clamped(),
            .timeout_ms = std.math.clamp(options.timeout_ms, 100, 120_000),
        };
    }
    pub fn deinit(self: *Client) void {
        if (self.bearer_token) |token| {
            @memset(token, 0);
            self.allocator.free(token);
        }
        self.allocator.free(self.base_url);
        self.* = undefined;
    }
    pub fn diagnostic(self: *const Client, buf: []u8, err: ClientError) []const u8 {
        return std.fmt.bufPrint(buf, "hive client error: {s} (status {d})", .{ @errorName(err), self.last_status }) catch "hive client error";
    }
    fn perform(self: *Client, allocator: Allocator, method: Method, path: []const u8, body: []const u8, send_auth: bool) ClientError!Response {
        self.last_status = 0;
        if (body.len > max_genome_request_bytes) return error.RequestTooLarge;
        var url_buf: [max_url_bytes]u8 = undefined;
        const url = std.fmt.bufPrint(&url_buf, "{s}{s}", .{ self.base_url, path }) catch return error.UrlRefused;
        if (!urlAllowed(url)) return error.UrlRefused;
        var auth_buf: [max_bearer_bytes + 8]u8 = undefined;
        var auth: ?[]const u8 = null;
        if (send_auth) if (self.bearer_token) |token| {
            auth = std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{token}) catch return error.InvalidAuthorization;
        };
        const request: Request = .{
            .method = method,
            .url = url,
            .body = body,
            .content_type = if (method == .POST) "application/json" else null,
            .accept = "application/json",
            .authorization = auth,
            .timeout_ms = self.timeout_ms,
        };
        defer @memset(&auth_buf, 0);
        var response = try self.transport.send(allocator, request);
        errdefer response.deinit(allocator);
        if (response.status >= 300 and response.status < 400) return error.RedirectRefused;
        if (response.body.len > max_response_bytes) return error.ResponseTooLarge;
        if (response.status < 200 or response.status >= 300) {
            self.last_status = response.status;
            return error.HttpStatus;
        }
        return response;
    }
    pub fn health(self: *Client, allocator: Allocator) ClientError!Health {
        var response = try self.perform(allocator, .GET, "/v1/health", "", false);
        defer response.deinit(allocator);
        var parsed = try parseDoc(allocator, response.body);
        defer parsed.deinit();
        const obj = try objectOf(parsed.value);
        if (!try boolField(obj, "ok")) return error.InvalidResponse;
        if (!std.mem.eql(u8, try strField(obj, "service"), service_name)) return error.InvalidResponse;
        if (!std.mem.eql(u8, try strField(obj, "schema"), schema)) return error.InvalidResponse;
        return .{ .pinned_publishers = try uintField(obj, "pinned_publishers") };
    }
    pub fn listGenomes(self: *Client, allocator: Allocator, filter: GenomeFilter) ClientError!GenomeList {
        var path_buf: [max_url_bytes]u8 = undefined;
        const path = try buildGenomesPath(&path_buf, filter);
        var response = try self.perform(allocator, .GET, path, "", false);
        defer response.deinit(allocator);
        var parsed = try parseDoc(allocator, response.body);
        defer parsed.deinit();
        const obj = try objectOf(parsed.value);
        const list = try fieldArray(obj, "genomes");
        const out = try allocator.alloc(Genome, list.len);
        errdefer allocator.free(out);
        var count: usize = 0;
        errdefer for (out[0..count]) |*g| g.deinit();
        for (list) |item| {
            out[count] = try parseGenome(allocator, item, self.verify_fn);
            count += 1;
        }
        return .{ .genomes = out };
    }
    pub fn fetchGenome(self: *Client, allocator: Allocator, genome_id: []const u8) ClientError!Genome {
        if (!validGenomeId(genome_id)) return error.InvalidGenomeId;
        var path_buf: [max_url_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "/v1/genomes/{s}", .{genome_id}) catch return error.InvalidGenomeId;
        var response = try self.perform(allocator, .GET, path, "", false);
        defer response.deinit(allocator);
        var parsed = try parseDoc(allocator, response.body);
        defer parsed.deinit();
        const obj = try objectOf(parsed.value);
        if (!try boolField(obj, "ok")) return error.InvalidResponse;
        var genome = try parseGenome(allocator, obj.get("genome") orelse return error.InvalidResponse, self.verify_fn);
        if (!std.mem.eql(u8, genome.genome_id, genome_id)) {
            genome.deinit();
            return error.InvalidResponse;
        }
        return genome;
    }
    pub fn publishGenome(self: *Client, allocator: Allocator, envelope: []const u8) ClientError!Mutation {
        if (envelope.len > max_genome_request_bytes) return error.RequestTooLarge;
        return self.mutate(allocator, "/v1/genomes", envelope);
    }
    pub fn submitVote(self: *Client, allocator: Allocator, envelope: []const u8) ClientError!Mutation {
        if (envelope.len > max_vote_request_bytes) return error.RequestTooLarge;
        return self.mutate(allocator, "/v1/votes", envelope);
    }
    fn mutate(self: *Client, allocator: Allocator, path: []const u8, envelope: []const u8) ClientError!Mutation {
        var response = try self.perform(allocator, .POST, path, envelope, true);
        defer response.deinit(allocator);
        var parsed = try parseDoc(allocator, response.body);
        defer parsed.deinit();
        const obj = try objectOf(parsed.value);
        if (!try boolField(obj, "ok")) return error.InvalidResponse;
        const gid = try strField(obj, "genome_id");
        if (!validGenomeId(gid)) return error.InvalidResponse;
        var out: Mutation = .{ .verifications = try uintField(obj, "verifications") };
        @memcpy(out.genome_id_buf[0..gid.len], gid);
        out.genome_id_len = @intCast(gid.len);
        return out;
    }
};
fn parseDoc(allocator: Allocator, body: []const u8) ClientError!std.json.Parsed(Value) {
    if (body.len == 0) return error.InvalidResponse;
    var scanner = std.json.Scanner.initCompleteInput(allocator, body);
    defer scanner.deinit();
    while (true) {
        const token = scanner.next() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidResponse;
        switch (token) {
            .end_of_document => break,
            .number => |raw| {
                const n = std.fmt.parseFloat(f64, raw) catch return error.InvalidResponse;
                if (!std.math.isFinite(n) or (n == 0 and std.math.signbit(n))) return error.InvalidResponse;
            },
            else => {},
        }
    }
    return std.json.parseFromSlice(Value, allocator, body, .{ .parse_numbers = true, .max_value_len = max_response_bytes }) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidResponse,
    };
}
fn objectOf(value: Value) ClientError!std.json.ObjectMap {
    return if (value == .object) value.object else error.InvalidResponse;
}
fn strField(obj: std.json.ObjectMap, key: []const u8) ClientError![]const u8 {
    const v = obj.get(key) orelse return error.InvalidResponse;
    return if (v == .string) v.string else error.InvalidResponse;
}
fn boolField(obj: std.json.ObjectMap, key: []const u8) ClientError!bool {
    const v = obj.get(key) orelse return error.InvalidResponse;
    return if (v == .bool) v.bool else error.InvalidResponse;
}
fn uintField(obj: std.json.ObjectMap, key: []const u8) ClientError!u64 {
    const v = obj.get(key) orelse return error.InvalidResponse;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.InvalidResponse,
        else => error.InvalidResponse,
    };
}
fn numField(obj: std.json.ObjectMap, key: []const u8) ClientError!f64 {
    const v = obj.get(key) orelse return error.InvalidResponse;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| if (std.math.isFinite(f)) f else error.InvalidResponse,
        else => error.InvalidResponse,
    };
}
fn fieldArray(obj: std.json.ObjectMap, key: []const u8) ClientError![]const Value {
    const v = obj.get(key) orelse return error.InvalidResponse;
    return if (v == .array) v.array.items else error.InvalidResponse;
}
fn validGenomeId(id: []const u8) bool {
    if (id.len == 0 or id.len > max_genome_id_bytes) return false;
    for (id) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}
fn validHex(text: []const u8, comptime n: usize, lower_only: bool) bool {
    if (text.len != n * 2) return false;
    for (text) |c| if ((lower_only and !(std.ascii.isDigit(c) or (c >= 'a' and c <= 'f'))) or (!lower_only and !std.ascii.isHex(c))) return false;
    return true;
}
fn decodeHex(comptime n: usize, text: []const u8) ?[n]u8 {
    if (text.len != n * 2) return null;
    var out: [n]u8 = undefined;
    for (0..n) |i| out[i] = ((std.fmt.charToDigit(text[i * 2], 16) catch return null) << 4) |
        (std.fmt.charToDigit(text[i * 2 + 1], 16) catch return null);
    return out;
}
/// Verifies an Ed25519 signature encoded as hex over `message`.
pub fn verifyEd25519Hex(pubkey_hex: []const u8, message: []const u8, signature_hex: []const u8) bool {
    if (!validHex(pubkey_hex, 32, true) or !validHex(signature_hex, 64, true)) return false;
    const pk_bytes = decodeHex(32, pubkey_hex) orelse return false;
    const sig_bytes = decodeHex(64, signature_hex) orelse return false;
    const pk = Ed25519.PublicKey.fromBytes(pk_bytes) catch return false;
    const sig = Ed25519.Signature.fromBytes(sig_bytes);
    sig.verify(message, pk) catch return false;
    return true;
}
fn parseGenome(allocator: Allocator, value: Value, verify_fn: ?VerifyFn) ClientError!Genome {
    const obj = try objectOf(value);
    if (!std.mem.eql(u8, try strField(obj, "schema"), schema)) return error.InvalidResponse;
    const genome_id = try strField(obj, "genome_id");
    if (!validGenomeId(genome_id)) return error.InvalidResponse;
    const pubkey = try strField(obj, "publisher_pubkey");
    if (!validHex(pubkey, 32, true)) return error.InvalidResponse;
    const sig_value = obj.get("signature") orelse return error.MissingSignature;
    if (sig_value != .string or !validHex(sig_value.string, 64, true)) return error.MissingSignature;
    const payload = try objectOf(obj.get("payload") orelse return error.InvalidResponse);
    const code_sha = try strField(payload, "code_sha256");
    if (!validHex(code_sha, 32, true)) return error.InvalidResponse;
    const proof = try objectOf(obj.get("proof") orelse return error.InvalidResponse);
    if (!try boolField(proof, "bit_exact")) return error.InvalidResponse;
    const gain = try numField(proof, "gain_pct");
    if (gain < 0 or gain > 500) return error.InvalidResponse;
    const hardware = try objectOf(obj.get("hardware") orelse return error.InvalidResponse);
    const chip = try strField(hardware, "chip_norm");
    const backend = try strField(hardware, "backend");
    var chip_named = false;
    for (chip) |c| if (std.ascii.isAlphanumeric(c)) {
        chip_named = true;
        break;
    };
    if (!chip_named or std.mem.trim(u8, backend, " \t\r\n").len == 0) return error.InvalidResponse;
    var arch: ?[]const u8 = null;
    if (obj.get("target")) |t| if (t == .object) if (t.object.get("arch")) |a| {
        if (a == .string) arch = a.string;
    };
    var verifications: u64 = 0;
    if (obj.get("hive")) |h| if (h == .object) if (h.object.get("verifications")) |c| {
        verifications = switch (c) {
            .integer => |i| if (i >= 0) @intCast(i) else return error.InvalidResponse,
            else => return error.InvalidResponse,
        };
    };
    if (verify_fn) |verify| try verify(allocator, value);
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const genome_id_copy = try aa.dupe(u8, genome_id);
    const pubkey_copy = try aa.dupe(u8, pubkey);
    const sig_copy = try aa.dupe(u8, sig_value.string);
    const sha_copy = try aa.dupe(u8, code_sha);
    const chip_copy = try aa.dupe(u8, chip);
    const backend_copy = try aa.dupe(u8, backend);
    const arch_copy: ?[]const u8 = if (arch) |a| try aa.dupe(u8, a) else null;
    return .{
        .arena = arena,
        .genome_id = genome_id_copy,
        .publisher_pubkey = pubkey_copy,
        .signature = sig_copy,
        .code_sha256 = sha_copy,
        .gain_pct = gain,
        .chip_norm = chip_copy,
        .backend = backend_copy,
        .arch = arch_copy,
        .verifications = verifications,
    };
}
fn buildGenomesPath(buf: *[max_url_bytes]u8, filter: GenomeFilter) ClientError![]const u8 {
    var writer = std.Io.Writer.fixed(buf);
    writer.writeAll("/v1/genomes") catch return error.UrlRefused;
    var first = true;
    if (filter.chip) |v| try appendQuery(&writer, &first, "chip", v);
    if (filter.arch) |v| try appendQuery(&writer, &first, "arch", v);
    if (filter.backend) |v| try appendQuery(&writer, &first, "backend", v);
    return writer.buffered();
}
fn appendQuery(writer: *std.Io.Writer, first: *bool, key: []const u8, value: []const u8) ClientError!void {
    if (value.len > max_filter_bytes) return error.InvalidRequest;
    if (!std.unicode.utf8ValidateSlice(value)) return error.InvalidRequest;
    for (value) |c| if (c < 0x20 or c == 0x7f) return error.InvalidRequest;
    writer.writeByte(if (first.*) '?' else '&') catch return error.UrlRefused;
    first.* = false;
    writer.writeAll(key) catch return error.UrlRefused;
    writer.writeByte('=') catch return error.UrlRefused;
    const hex = "0123456789ABCDEF";
    for (value) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.' or c == '~') {
            writer.writeByte(c) catch return error.UrlRefused;
        } else {
            writer.writeAll(&.{ '%', hex[c >> 4], hex[c & 15] }) catch return error.UrlRefused;
        }
    }
}
fn validBearer(token: []const u8) bool {
    if (token.len == 0 or token.len > max_bearer_bytes) return false;
    for (token) |c| if (c < 0x21 or c > 0x7e) return false;
    return true;
}
pub const urlAllowed = @import("hive_client_url.zig").allowed;
pub const StdHttpTransport = @import("hive_client_transport.zig").Adapter(@This());
