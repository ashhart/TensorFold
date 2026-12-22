const std = @import("std");
const hive = @import("hive_client.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;
const Ed25519 = std.crypto.sign.Ed25519;

pub const Mock = struct {
    status: u16 = 200,
    body: []const u8 = "",
    calls: usize = 0,
    last_method: hive.Method = .GET,
    url_buf: [512]u8 = undefined,
    url_len: usize = 0,
    body_len: usize = 0,
    body_buf: [64]u8 = undefined,
    auth_buf: [128]u8 = undefined,
    auth_len: usize = 0,
    content_type_ok: bool = false,
    accept_buf: [32]u8 = undefined,
    accept_len: usize = 0,
    timeout_ms: u32 = 0,
    fail_with: ?hive.ClientError = null,

    pub fn transport(self: *Mock) hive.Transport {
        return .{ .ctx = self, .send_fn = send };
    }

    pub fn send(ctx: ?*anyopaque, allocator: Allocator, req: hive.Request) hive.ClientError!hive.Response {
        const self: *Mock = @ptrCast(@alignCast(ctx.?));
        self.calls += 1;
        self.last_method = req.method;
        self.url_len = @min(req.url.len, self.url_buf.len);
        @memcpy(self.url_buf[0..self.url_len], req.url[0..self.url_len]);
        self.body_len = req.body.len;
        const body_copy_len = @min(req.body.len, self.body_buf.len);
        @memcpy(self.body_buf[0..body_copy_len], req.body[0..body_copy_len]);
        self.auth_len = 0;
        if (req.authorization) |auth| {
            self.auth_len = @min(auth.len, self.auth_buf.len);
            @memcpy(self.auth_buf[0..self.auth_len], auth[0..self.auth_len]);
        }
        self.content_type_ok = req.content_type != null and std.mem.eql(u8, req.content_type.?, "application/json");
        self.accept_len = @min(req.accept.len, self.accept_buf.len);
        @memcpy(self.accept_buf[0..self.accept_len], req.accept[0..self.accept_len]);
        self.timeout_ms = req.timeout_ms;
        if (self.fail_with) |err| return err;
        return .{ .status = self.status, .body = try allocator.dupe(u8, self.body) };
    }

    pub fn url(self: *const Mock) []const u8 {
        return self.url_buf[0..self.url_len];
    }

    pub fn authHeader(self: *const Mock) []const u8 {
        return self.auth_buf[0..self.auth_len];
    }

    pub fn accept(self: *const Mock) []const u8 {
        return self.accept_buf[0..self.accept_len];
    }
};

pub fn v4(a: Allocator, x: u8, y: u8, z: u8, w: u8) ![]u8 {
    return std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ x, y, z, w });
}

pub fn repeatChar(a: Allocator, c: u8, n: usize) ![]u8 {
    const out = try a.alloc(u8, n);
    @memset(out, c);
    return out;
}

pub fn genomeJson(a: Allocator, id: []const u8, gain: []const u8, signed: bool) ![]u8 {
    const pubkey = try repeatChar(a, 'a', 64);
    defer a.free(pubkey);
    const sig = try repeatChar(a, 'b', 128);
    defer a.free(sig);
    const sha = try repeatChar(a, 'c', 64);
    defer a.free(sha);
    const sig_field = if (signed) try std.fmt.allocPrint(a, "\"signature\":\"{s}\",", .{sig}) else try a.dupe(u8, "");
    defer a.free(sig_field);
    return std.fmt.allocPrint(a, "{{\"schema\":\"myelin.pckg.v2\",\"genome_id\":\"{s}\",\"publisher_pubkey\":\"{s}\",{s}" ++
        "\"payload\":{{\"code_sha256\":\"{s}\"}},\"proof\":{{\"bit_exact\":true,\"gain_pct\":{s}}}," ++
        "\"hardware\":{{\"chip_norm\":\"apple-m5\",\"backend\":\"metal\"}},\"target\":{{\"arch\":\"llama\"}}," ++
        "\"hive\":{{\"verifications\":2}}}}", .{ id, pubkey, sig_field, sha, gain });
}

pub fn fetchResponse(a: Allocator, genome: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"ok\":true,\"genome\":{s}}}", .{genome});
}

pub fn rejectHook(_: Allocator, _: std.json.Value) hive.ClientError!void {
    return error.SignatureInvalid;
}
