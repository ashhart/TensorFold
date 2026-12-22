const std = @import("std");
const policy = @import("hive_client_url.zig");

pub fn Adapter(comptime Wire: type) type {
    return struct {
        io: std.Io,
        const Self = @This();
        const Error = Wire.ClientError;
        const Run = struct {
            io: std.Io,
            allocator: std.mem.Allocator,
            request: Wire.Request,
            done: std.atomic.Value(bool) = .init(false),
            result: Error!Wire.Response = error.TransportFailure,

            fn run(self: *Run) void {
                defer self.done.store(true, .release);
                self.result = self.exec();
            }
            fn exec(self: *Run) Error!Wire.Response {
                var uri = std.Uri.parse(self.request.url) catch return error.InvalidUrl;
                uri.scheme = if (std.ascii.eqlIgnoreCase(uri.scheme, "https")) "https" else "http";
                const protocol: std.http.Client.Protocol = if (std.mem.eql(u8, uri.scheme, "https")) .tls else .plain;
                var host_buf: [policy.max_bytes]u8 = undefined;
                const component = uri.host orelse return error.InvalidUrl;
                var host = component.toRaw(&host_buf) catch return error.InvalidUrl;
                if (host.len >= 2 and host[0] == '[') host = host[1 .. host.len - 1];
                const port = uri.port orelse if (protocol == .tls) @as(u16, 443) else @as(u16, 80);
                const ip = try policy.resolve(self.io, host, port);
                var ip_buf: [80]u8 = undefined;
                const numeric = switch (ip) {
                    .ip4 => |v| std.fmt.bufPrint(&ip_buf, "{d}.{d}.{d}.{d}", .{ v.bytes[0], v.bytes[1], v.bytes[2], v.bytes[3] }) catch unreachable,
                    .ip6 => |v| std.fmt.bufPrint(&ip_buf, "{f}", .{std.Io.net.Ip6Address.Unresolved{ .bytes = v.bytes, .interface_name = null }}) catch unreachable,
                };
                var client: std.http.Client = .{ .allocator = self.allocator, .io = self.io };
                client.connection_pool.free_size = 0;
                defer client.deinit();
                if (protocol == .tls) {
                    client.now = std.Io.Clock.real.now(self.io);
                    client.ca_bundle.rescan(self.allocator, self.io, client.now.?) catch |err| return mapError(err);
                }
                // Connect to the checked numeric address; retain the original host for TLS identity and HTTP Host.
                const connection = client.connectTcpOptions(.{
                    .host = .{ .bytes = numeric },
                    .port = port,
                    .protocol = protocol,
                    .proxied_host = .{ .bytes = host },
                    .proxied_port = port,
                }) catch |err| return mapError(err);
                const headers: std.http.Client.Request.Headers = .{
                    .content_type = if (self.request.content_type) |ct| .{ .override = ct } else .default,
                    .accept_encoding = .{ .override = "identity" },
                    .user_agent = .{ .override = Wire.user_agent },
                    .authorization = if (self.request.authorization) |auth| .{ .override = auth } else .default,
                };
                const extra = [_]std.http.Header{.{ .name = "accept", .value = self.request.accept }};
                const method: std.http.Method = switch (self.request.method) {
                    .GET => .GET,
                    .POST => .POST,
                };
                var req = client.request(method, uri, .{
                    .connection = connection,
                    .keep_alive = false,
                    .redirect_behavior = .unhandled,
                    .headers = headers,
                    .extra_headers = &extra,
                }) catch |err| {
                    client.connection_pool.release(connection, self.io);
                    return mapError(err);
                };
                defer req.deinit();
                if (method == .POST) {
                    req.sendBodyComplete(@constCast(self.request.body)) catch |err| return mapError(err);
                } else req.sendBodiless() catch |err| return mapError(err);
                var response = req.receiveHead(&.{}) catch |err| return mapError(err);
                const status: u16 = @backingInt(response.head.status);
                if (status >= 300 and status < 400) return error.RedirectRefused;
                if (response.head.content_length) |len| if (len > Wire.max_response_bytes) return error.ResponseTooLarge;
                var transfer: [16 << 10]u8 = undefined;
                const body = response.reader(&transfer).allocRemaining(self.allocator, .limited(Wire.max_response_bytes)) catch |err| return mapError(err);
                return .{ .status = status, .body = body };
            }
        };
        fn mapError(err: anyerror) Error {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.Canceled => error.Timeout,
                error.StreamTooLong => error.ResponseTooLarge,
                error.TooManyHttpRedirects => error.RedirectRefused,
                else => error.TransportFailure,
            };
        }
        fn headerAllowed(value: []const u8) bool {
            if (value.len > Wire.max_bearer_bytes + 8) return false;
            for (value) |c| if (c < 0x20 or c > 0x7e) return false;
            return true;
        }
        pub fn transport(self: *Self) Wire.Transport {
            return .{ .ctx = self, .send_fn = send };
        }
        pub fn send(ctx: ?*anyopaque, allocator: std.mem.Allocator, request: Wire.Request) Error!Wire.Response {
            const self: *Self = @ptrCast(@alignCast(ctx orelse return error.TransportFailure));
            if (!policy.allowed(request.url)) return error.UrlRefused;
            if (!headerAllowed(request.accept)) return error.InvalidRequest;
            if (request.content_type) |ct| if (!headerAllowed(ct)) return error.InvalidRequest;
            if (request.authorization) |auth| if (!headerAllowed(auth)) return error.InvalidAuthorization;
            if (request.body.len > Wire.max_genome_request_bytes) return error.RequestTooLarge;
            if (request.timeout_ms == 0) return error.Timeout;
            var state: Run = .{ .io = self.io, .allocator = allocator, .request = request };
            const deadline = std.Io.Clock.awake.now(self.io).toNanoseconds() + @as(i96, @min(request.timeout_ms, 120_000)) * std.time.ns_per_ms;
            var future = self.io.concurrent(Run.run, .{&state}) catch return error.TransportFailure;
            while (!state.done.load(.acquire)) {
                if (std.Io.Clock.awake.now(self.io).toNanoseconds() >= deadline) break;
                self.io.sleep(.fromMilliseconds(1), .awake) catch break;
            }
            if (!state.done.load(.acquire) or std.Io.Clock.awake.now(self.io).toNanoseconds() >= deadline) {
                future.cancel(self.io);
                if (state.result) |body| {
                    var response = body;
                    response.deinit(allocator);
                } else |_| {}
                return error.Timeout;
            }
            future.await(self.io);
            return state.result;
        }
    };
}
