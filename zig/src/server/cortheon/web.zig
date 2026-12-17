//! Cortheon's web reads: public addresses only, each hop's address checked and pinned, bounded in bytes and time.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const HostName = Io.net.HostName;

pub const Limits = struct { max_bytes: usize = 2 << 20, timeout_ms: i64 = 15_000, redirects: u8 = 5 };

pub const Response = struct { url: []const u8, status: u16, content_type: []const u8, body: []const u8, truncated: bool };

pub const Error = error{ BadUrl, NotPublic, Redirects, Timeout, Network, OutOfMemory, Carries, Ipv6Only };

/// Bytes of query and fragment a page address may carry; more reads as data leaving through the URL.
pub const max_query = 256;

/// Whether `url` can go on a request line: no spaces or control bytes, and at most `query` bytes of query when given.
pub fn plainUrl(url: []const u8, query: ?usize) Error!void {
    for (url) |ch| if (ch <= 0x20 or ch == 0x7f) return error.BadUrl;
    const cap = query orelse return;
    const q = std.mem.indexOfAny(u8, url, "?#") orelse return;
    if (url.len - q > cap) return error.Carries;
}

const address_policy = @import("../public_address.zig");
pub const publicIp4 = address_policy.publicIp4;
pub const publicIp6 = address_policy.publicIp6;
const publicAddress = address_policy.publicIp;

/// How long loaded root certificates, and the clock reading certificates are judged by, stay in use.
pub const trust_ms = 60 * 60 * 1000;

/// Whether a clock reading taken at `at` still serves at `now`: under an hour old, and not from a clock set back.
fn fresh(at: Io.Timestamp, now: Io.Timestamp) bool {
    const age = now.toMilliseconds() - at.toMilliseconds();
    return age >= 0 and age < trust_ms;
}

test "the clock certificates are judged by is read again after an hour, or when the clock was set back" {
    const at: Io.Timestamp = .fromNanoseconds(1_700_000_000 * std.time.ns_per_s);
    const later = struct {
        fn by(from: Io.Timestamp, ms: i64) Io.Timestamp {
            return .fromNanoseconds(from.toNanoseconds() + @as(i96, ms) * std.time.ns_per_ms);
        }
    }.by;
    try std.testing.expect(fresh(at, at) and fresh(at, later(at, trust_ms - 1)));
    try std.testing.expect(!fresh(at, later(at, trust_ms)) and !fresh(at, later(at, 400 * 24 * trust_ms)));
    try std.testing.expect(!fresh(at, later(at, -1)));
}

pub const Client = struct {
    http: std.http.Client,
    user_agent: []const u8,

    pub fn init(gpa: Allocator, io: Io, user_agent: []const u8) Client {
        return .{ .http = .{ .allocator = gpa, .io = io }, .user_agent = user_agent };
    }

    pub fn deinit(c: *Client) void {
        c.http.deinit();
    }

    /// GET `url` into `a` through redirects on public addresses; `limits.timeout_ms` bounds the whole read.
    pub fn get(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits) Error!Response {
        return c.getVia(a, url, headers, limits, c);
    }

    fn getVia(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits, via: anytype) Error!Response {
        const io = c.http.io;
        const deadline = Io.Clock.awake.now(io).toMilliseconds() + limits.timeout_ms;
        var current = url;
        var kept_headers = headers;
        var hops: u8 = 0;
        while (true) : (hops += 1) {
            var hop_limits = limits;
            hop_limits.timeout_ms = deadline - Io.Clock.awake.now(io).toMilliseconds();
            if (hop_limits.timeout_ms <= 0) return error.Timeout;
            const step = try via.timed(a, current, kept_headers, hop_limits);
            const next = step.redirect orelse return step.response;
            if (hops >= limits.redirects) return error.Redirects;
            if (!sameOrigin(current, next)) kept_headers = &.{};
            current = next;
        }
    }

    const Step = struct { response: Response = undefined, redirect: ?[]const u8 = null };
    const Outcome = struct { step: Step = .{}, err: ?Error = null };

    /// One hop raced against `limits.timeout_ms`: a hop that loses is cancelled wherever it is blocked.
    fn timed(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits) Error!Step {
        const io = c.http.io;
        var outcome: Outcome = .{};
        const U = union(enum) { done: void, timer: void };
        var buf: [2]U = undefined;
        var sel = Io.Select(U).init(io, &buf);
        return c.race(a, url, headers, limits, &outcome, &sel);
    }

    fn race(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits, outcome: *Outcome, sel: anytype) Error!Step {
        sel.concurrent(.done, work, .{ c, a, url, headers, limits, outcome }) catch return error.Network;
        sel.concurrent(.timer, sleep, .{ c.http.io, limits.timeout_ms }) catch {
            while (sel.cancel()) |_| {}
            return error.Timeout;
        };
        const first = sel.await() catch .timer;
        while (sel.cancel()) |_| {}
        if (first == .timer) return error.Timeout;
        return if (outcome.err) |e| e else outcome.step;
    }

    fn sleep(io: Io, ms: i64) void {
        Io.sleep(io, .fromMilliseconds(ms), .awake) catch {};
    }

    fn work(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits, out: *Outcome) void {
        out.step = c.hop(a, url, headers, limits) catch |e| {
            out.err = e;
            return;
        };
    }

    /// Loads the system's root certificates and reads the clock before the first TLS connection, then hourly.
    fn trust(c: *Client) Error!void {
        const io = c.http.io;
        const now = Io.Clock.real.now(io);
        c.http.ca_bundle_lock.lockShared(io) catch return error.Network;
        const loaded = c.http.now;
        c.http.ca_bundle_lock.unlockShared(io);
        if (loaded) |at| if (fresh(at, now)) return;
        var bundle: std.crypto.Certificate.Bundle = .empty;
        defer bundle.deinit(c.http.allocator);
        const scanned = if (bundle.rescan(c.http.allocator, io, now)) true else |_| false;
        // a later scan that fails keeps the roots already loaded, and still moves the clock
        if (!scanned and loaded == null) return error.Network;
        c.http.ca_bundle_lock.lock(io) catch return error.Network;
        defer c.http.ca_bundle_lock.unlock(io);
        if (c.http.now) |at| if (fresh(at, now)) return;
        c.http.now = now;
        if (scanned) std.mem.swap(std.crypto.Certificate.Bundle, &c.http.ca_bundle, &bundle);
    }

    fn hop(c: *Client, a: Allocator, url: []const u8, headers: []const std.http.Header, limits: Limits) Error!Step {
        try plainUrl(url, null);
        const uri = std.Uri.parse(url) catch return error.BadUrl;
        const tls = std.ascii.eqlIgnoreCase(uri.scheme, "https");
        if (!tls and !std.ascii.eqlIgnoreCase(uri.scheme, "http")) return error.BadUrl;
        if (uri.user != null or uri.password != null) return error.BadUrl;
        const raw_host = (uri.host orelse return error.BadUrl).toRawMaybeAlloc(a) catch return error.OutOfMemory;
        const host = std.mem.trim(u8, raw_host, "[]");
        if (host.len == 0) return error.BadUrl;
        const port: u16 = uri.port orelse if (tls) 443 else 80;
        const deadline = Io.Clock.awake.now(c.http.io).addDuration(.fromMilliseconds(limits.timeout_ms));
        const pin = try c.resolve(a, host, port, deadline);
        if (tls) try c.trust();
        const name = HostName.init(host) catch null;
        const conn = c.http.connectTcpOptions(.{
            .host = HostName.init(pin) catch return error.BadUrl,
            .port = port,
            .protocol = if (tls) .tls else .plain,
            .proxied_host = name, // TLS checks the certificate against the name while TCP goes to the checked address
            .proxied_port = port,
        }) catch return error.Network;
        var req = c.http.request(.GET, uri, .{
            .connection = conn,
            .redirect_behavior = .unhandled,
            .keep_alive = false,
            .headers = .{ .user_agent = .{ .override = c.user_agent }, .accept_encoding = .{ .override = "gzip, deflate" } },
            .extra_headers = headers,
        }) catch return error.Network;
        defer req.deinit();
        req.sendBodiless() catch return error.Network;
        var response = req.receiveHead(&.{}) catch return error.Network;
        const status: u16 = @backingInt(response.head.status);
        if (status >= 300 and status < 400) if (response.head.location) |loc| return .{ .redirect = try resolveUrl(a, url, loc) };
        const content_type = try a.dupe(u8, response.head.content_type orelse "");
        const window: []u8 = switch (response.head.content_encoding) {
            .identity => &.{},
            .zstd => try a.alloc(u8, std.compress.zstd.default_window_len),
            .deflate, .gzip => try a.alloc(u8, std.compress.flate.max_window_len),
            .compress => return error.Network,
        };
        var transfer: [64]u8 = undefined;
        var decompress: std.http.Decompress = undefined;
        const reader = response.readerDecompressing(&transfer, &decompress, window);
        var body: std.ArrayList(u8) = .empty;
        var chunk: [16 << 10]u8 = undefined;
        while (body.items.len < limits.max_bytes) {
            const room = @min(chunk.len, limits.max_bytes - body.items.len);
            const n = reader.readSliceShort(chunk[0..room]) catch return error.Network;
            if (n == 0) break;
            try body.appendSlice(a, chunk[0..n]);
        }
        return .{ .response = .{ .url = url, .status = status, .content_type = content_type, .body = body.items, .truncated = body.items.len >= limits.max_bytes } };
    }

    /// The IPv4 address to connect to: an IP literal itself, else the first public IPv4; every address must be public.
    fn resolve(c: *Client, a: Allocator, host: []const u8, port: u16, deadline: Io.Timestamp) Error![]const u8 {
        if (!address_policy.publicHost(host)) return error.NotPublic;
        if (Io.net.IpAddress.parse(host, port)) |ip| {
            if (!publicAddress(ip)) return error.NotPublic;
            return if (ip == .ip4) host else error.Ipv6Only; // only an IPv4 address can be pinned under a TLS name
        } else |_| {}
        _ = HostName.init(host) catch return error.BadUrl;
        // A libc lookup may ignore cancellation; the shared resolver waits to its deadline and caps live workers.
        const media = @import("../media_fetch.zig");
        const resolver = @import("../media_fetch_net.zig");
        var failure: media.Failure = .{};
        const addresses = resolver.resolve(a, c.http.io, host, deadline, &failure) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Media => {
                if (std.mem.eql(u8, failure.text, "image URLs must resolve only to public internet addresses")) return error.NotPublic;
                if (std.mem.endsWith(u8, failure.text, "timed out")) return error.Timeout;
                return error.Network;
            },
        };
        defer a.free(addresses);
        // Resolution uses a service port only to obtain addresses; the caller connects to its original URL port.
        for (addresses) |addr| if (addr == .ip4) {
            const bytes = addr.ip4.bytes;
            return std.fmt.allocPrint(a, "{d}.{d}.{d}.{d}", .{ bytes[0], bytes[1], bytes[2], bytes[3] });
        };
        return error.Ipv6Only; // connecting by name would let a rebinding name swap in a private address

    }
};

fn sameOrigin(first: []const u8, next: []const u8) bool {
    const from = std.Uri.parse(first) catch return false;
    const to = std.Uri.parse(next) catch return false;
    if (!std.ascii.eqlIgnoreCase(from.scheme, to.scheme)) return false;
    const default_port: u16 = if (std.ascii.eqlIgnoreCase(from.scheme, "https")) 443 else 80;
    if ((from.port orelse default_port) != (to.port orelse default_port)) return false;
    var from_buf: [HostName.max_len]u8 = undefined;
    var to_buf: [HostName.max_len]u8 = undefined;
    const from_host = (from.host orelse return false).toRaw(&from_buf) catch return false;
    const to_host = (to.host orelse return false).toRaw(&to_buf) catch return false;
    return std.ascii.eqlIgnoreCase(from_host, to_host);
}

/// Drops the last path segment and the slash before it. An empty output stays empty.
fn popSegment(out: *std.ArrayList(u8), floor: usize) void {
    if (out.items.len <= floor) return;
    if (out.items[out.items.len - 1] != '/') while (out.items.len > floor and out.items[out.items.len - 1] != '/') out.shrinkRetainingCapacity(out.items.len - 1);
    if (out.items.len > floor) out.shrinkRetainingCapacity(out.items.len - 1);
}

/// `url` with `.` and `..` path segments removed. Empty segments stay, so a trailing slash does too.
fn withoutDots(a: Allocator, url: []const u8) Allocator.Error![]const u8 {
    const scheme_end = std.mem.indexOf(u8, url, "://") orelse return a.dupe(u8, url);
    const path_start = std.mem.indexOfAnyPos(u8, url, scheme_end + 3, "/?#") orelse return a.dupe(u8, url);
    if (url[path_start] != '/') return a.dupe(u8, url);
    const path_end = std.mem.indexOfAnyPos(u8, url, path_start, "?#") orelse url.len;
    const path = url[path_start..path_end];
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, url[0..path_start]);
    const floor = out.items.len;
    var i: usize = 0;
    while (i < path.len) {
        if (std.mem.startsWith(u8, path[i..], "../")) {
            i += 3;
        } else if (std.mem.startsWith(u8, path[i..], "./")) {
            i += 2;
        } else if (std.mem.startsWith(u8, path[i..], "/../")) {
            popSegment(&out, floor); // a dot segment never climbs above the host
            i += 3;
        } else if (std.mem.startsWith(u8, path[i..], "/..") and i + 3 == path.len) {
            popSegment(&out, floor);
            try out.append(a, '/');
            i = path.len;
        } else if (std.mem.startsWith(u8, path[i..], "/./")) {
            i += 2;
        } else if (std.mem.startsWith(u8, path[i..], "/.") and i + 2 == path.len) {
            try out.append(a, '/');
            i = path.len;
        } else if (std.mem.eql(u8, path[i..], ".") or std.mem.eql(u8, path[i..], "..")) {
            i = path.len;
        } else {
            const start = i;
            if (path[i] == '/') i += 1;
            while (i < path.len and path[i] != '/') i += 1; // an empty segment is a slash of its own
            try out.appendSlice(a, path[start..i]);
        }
    }
    try out.appendSlice(a, url[path_end..]);
    return out.items;
}

/// Whether `url` begins with a scheme: a letter, then letters, digits, `+`, `-` or `.`, then `:`.
fn hasScheme(url: []const u8) bool {
    if (url.len == 0 or !std.ascii.isAlphabetic(url[0])) return false;
    var i: usize = 1;
    while (i < url.len) : (i += 1) {
        const ch = url[i];
        if (ch == ':') return true;
        if (ch == '/' or ch == '?' or ch == '#') return false;
        if (!(std.ascii.isAlphanumeric(ch) or ch == '+' or ch == '-' or ch == '.')) return false;
    }
    return false;
}

/// `location` with tab and newline removed, then other whitespace trimmed off the ends.
fn cleanLocation(a: Allocator, location: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (location) |ch| if (!(ch == '\t' or ch == '\n' or ch == '\r')) try out.append(a, ch);
    return std.mem.trim(u8, out.items, &std.ascii.whitespace);
}

/// `location` resolved against `base` (absolute, scheme-relative, root-relative or path-relative).
pub fn resolveUrl(a: Allocator, base: []const u8, location: []const u8) Allocator.Error![]const u8 {
    const loc = try cleanLocation(a, location);
    if (std.ascii.startsWithIgnoreCase(loc, "http://") or std.ascii.startsWithIgnoreCase(loc, "https://")) return withoutDots(a, try a.dupe(u8, loc));
    if (hasScheme(loc)) return a.dupe(u8, loc); // an absolute URL of another scheme stays itself
    const scheme_end = std.mem.indexOf(u8, base, "://") orelse return a.dupe(u8, loc);
    if (std.mem.startsWith(u8, loc, "//")) return withoutDots(a, try std.fmt.allocPrint(a, "{s}:{s}", .{ base[0..scheme_end], loc }));
    const host_start = scheme_end + 3;
    const path_start = std.mem.indexOfAnyPos(u8, base, host_start, "/?#") orelse base.len;
    if (std.mem.startsWith(u8, loc, "#")) {
        const cut = std.mem.indexOfScalarPos(u8, base, path_start, '#') orelse base.len; // a fragment stays on this page, query included
        return withoutDots(a, try std.fmt.allocPrint(a, "{s}{s}", .{ base[0..cut], loc }));
    }
    if (std.mem.startsWith(u8, loc, "?")) {
        const cut = std.mem.indexOfAnyPos(u8, base, path_start, "?#") orelse base.len; // a query replaces the old one and its fragment
        return withoutDots(a, try std.fmt.allocPrint(a, "{s}{s}", .{ base[0..cut], loc }));
    }
    if (std.mem.startsWith(u8, loc, "/")) return withoutDots(a, try std.fmt.allocPrint(a, "{s}{s}", .{ base[0..path_start], loc }));
    const query = std.mem.indexOfAnyPos(u8, base, path_start, "?#") orelse base.len;
    const dir_end = if (std.mem.lastIndexOfScalar(u8, base[path_start..query], '/')) |s| path_start + s + 1 else path_start;
    if (dir_end == path_start) return withoutDots(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ base[0..path_start], loc }));
    return withoutDots(a, try std.fmt.allocPrint(a, "{s}{s}", .{ base[0..dir_end], loc }));
}

test "public addresses only" {
    for ([_][4]u8{ .{ 127, 0, 0, 1 }, .{ 10, 1, 2, 3 }, .{ 172, 16, 0, 1 }, .{ 172, 31, 9, 9 }, .{ 192, 168, 1, 1 }, .{ 169, 254, 169, 254 }, .{ 100, 64, 0, 1 }, .{ 100, 127, 255, 255 }, .{ 0, 0, 0, 0 }, .{ 224, 0, 0, 1 }, .{ 255, 255, 255, 255 }, .{ 192, 0, 2, 7 }, .{ 198, 18, 0, 1 } }) |b| try std.testing.expect(!publicIp4(b));
    for ([_][4]u8{ .{ 1, 1, 1, 1 }, .{ 8, 8, 8, 8 }, .{ 172, 15, 0, 1 }, .{ 172, 32, 0, 1 }, .{ 100, 63, 0, 1 }, .{ 104, 20, 23, 154 } }) |b| try std.testing.expect(publicIp4(b));
    const loop6: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    const mapped_private: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 168, 0, 1 };
    const mapped_public: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 8, 8, 8, 8 };
    const ula: [16]u8 = .{ 0xfd, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    const link: [16]u8 = .{ 0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    const global: [16]u8 = .{ 0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x11, 0x11 };
    try std.testing.expect(!publicIp6(loop6) and !publicIp6(mapped_private) and !publicIp6(ula) and !publicIp6(link));
    try std.testing.expect(!publicIp6(mapped_public));
    try std.testing.expect(publicIp6(global));
}

test "redirect locations resolve against the page" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://b.org/x", try resolveUrl(a, "https://a.org/p/q", "https://b.org/x"));
    try std.testing.expectEqualStrings("https://c.org/y", try resolveUrl(a, "https://a.org/p/q", "//c.org/y"));
    try std.testing.expectEqualStrings("https://a.org/root", try resolveUrl(a, "https://a.org/p/q?z=1", "/root"));
    try std.testing.expectEqualStrings("https://a.org/p/sib", try resolveUrl(a, "https://a.org/p/q", "sib"));
    try std.testing.expectEqualStrings("https://a.org/sib", try resolveUrl(a, "https://a.org", "sib"));
    try std.testing.expectEqualStrings("ftp://files.example/a", try resolveUrl(a, "https://a.org/docs/intro", "ftp://files.example/a"));
    try std.testing.expectEqualStrings("https://a.org/login?next=https://a.org/x", try resolveUrl(a, "https://a.org/docs/intro", "/login?next=https://a.org/x"));
}

test "a link whose ends are a newline still resolves" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://b.org/x", try resolveUrl(a, "https://a.org/p/q", "\nhttps://b.org/x"));
    try std.testing.expectEqualStrings("https://b.org/y", try resolveUrl(a, "https://a.org/p/q", "https://b.org/y\r"));
    try std.testing.expectEqualStrings("https://a.org/root", try resolveUrl(a, "https://a.org/p/q", "\n/root"));
}

test "a tab or newline wrapped inside a link is not part of it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://b.org/path", try resolveUrl(a, "https://a.org/p/q", "https://b.org/pa\nth"));
    try std.testing.expectEqualStrings("https://b.org/path", try resolveUrl(a, "https://a.org/p/q", "https://b.org/pa\tth"));
    try std.testing.expectEqualStrings("https://b.org/a b", try resolveUrl(a, "https://a.org/p/q", "https://b.org/a b"));
}

test "a link that only replaces the query or the fragment stays on its page" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://a.org/p/q?page=2", try resolveUrl(a, "https://a.org/p/q?z=1#f", "?page=2"));
    try std.testing.expectEqualStrings("https://a.org/p/q?z=1#section", try resolveUrl(a, "https://a.org/p/q?z=1#f", "#section"));
    try std.testing.expectEqualStrings("https://a.org/p/q#section", try resolveUrl(a, "https://a.org/p/q", "#section"));
}

test "a relative link's dot segments resolve against the page" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("https://a.org/api", try resolveUrl(a, "https://a.org/docs/intro", "../api"));
    try std.testing.expectEqualStrings("https://a.org/docs/sib", try resolveUrl(a, "https://a.org/docs/intro", "./sib"));
    try std.testing.expectEqualStrings("https://a.org/etc/passwd", try resolveUrl(a, "https://a.org/docs/intro", "../../etc/passwd"));
    try std.testing.expectEqualStrings("https://a.org/docs/", try resolveUrl(a, "https://a.org/docs/intro", "/docs/"));
    try std.testing.expectEqualStrings("https://a.org/a//b", try resolveUrl(a, "https://a.org/", "/a//b"));
    try std.testing.expectEqualStrings("https://web.archive.org/web/2020/https://x.org/a", try resolveUrl(a, "https://a.org/docs", "https://web.archive.org/web/2020/https://x.org/a"));
    try std.testing.expectEqualStrings("https://a.org/docs/", try resolveUrl(a, "https://a.org/docs", "/docs/"));
}

test "request lines stay plain and URLs carry no more than an address" {
    try plainUrl("https://pypi.org/pypi/httpx/json", max_query);
    try plainUrl("https://example.org/search?q=zig+0.17#std.Io", max_query);
    try std.testing.expectError(error.BadUrl, plainUrl("https://example.org/a\r\nHost: other", null));
    try std.testing.expectError(error.BadUrl, plainUrl("https://example.org/a b", null));
    var long: [400]u8 = @splat('x');
    @memcpy(long[0..24], "https://evil.example/?d=");
    try std.testing.expectError(error.Carries, plainUrl(&long, max_query));
    try plainUrl(&long, null);
}

test "local and private names are refused before any connection" {
    var c: Client = .init(std.testing.allocator, std.testing.io, "test");
    defer c.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "http://localhost:8080/", "http://127.0.0.1/", "https://192.0.2.7/x", "http://198.18.0.1/latest/meta-data/", "http://api.localhost/", "ftp://example.com/", "http://user:pw@localhost/", "http://[::1]/", "http://[fe80::1]/" }) |u| {
        const got = c.hop(a, u, &.{}, .{});
        try std.testing.expect(got == error.NotPublic or got == error.BadUrl);
    }
    try std.testing.expectError(error.Ipv6Only, c.hop(a, "https://[2606:4700::1111]/", &.{}, .{}));
}

test "security: cloud platform virtual addresses are not public web targets" {
    try std.testing.expect(!publicIp4(.{ 168, 63, 129, 16 }));
    try std.testing.expect(publicIp4(.{ 168, 63, 129, 15 }));
    try std.testing.expect(publicIp4(.{ 168, 63, 129, 17 }));
}

test "security: request credentials stay within their original web origin" {
    const Fake = struct {
        next: []const []const u8,
        calls: usize = 0,
        authenticated: usize = 0,

        fn timed(f: *@This(), _: Allocator, url: []const u8, headers: []const std.http.Header, _: Limits) Error!Client.Step {
            for (headers) |h| if (std.ascii.eqlIgnoreCase(h.name, "X-Subscription-Token")) {
                f.authenticated += 1;
            };
            const index = f.calls;
            f.calls += 1;
            if (index < f.next.len) return .{ .redirect = f.next[index] };
            return .{ .response = .{ .url = url, .status = 200, .content_type = "text/plain", .body = "ok", .truncated = false } };
        }
    };
    const cases = [_]struct { next: []const u8, count: usize }{
        .{ .next = "https://other.example/path", .count = 1 },
        .{ .next = "http://api.example/path", .count = 1 },
        .{ .next = "https://api.example:8443/path", .count = 1 },
        .{ .next = "https://API.EXAMPLE:443/path", .count = 2 },
    };
    const headers = [_]std.http.Header{.{ .name = "X-Subscription-Token", .value = "fixture-secret" }};
    var c = Client.init(std.testing.allocator, std.testing.io, "fixture");
    defer c.deinit();
    for (cases) |case| {
        var fake: Fake = .{ .next = &.{case.next} };
        _ = try c.getVia(std.testing.allocator, "https://api.example/search", &headers, .{}, &fake);
        try std.testing.expectEqual(case.count, fake.authenticated);
    }
    var returning: Fake = .{ .next = &.{ "https://other.example/path", "https://api.example/back" } };
    _ = try c.getVia(std.testing.allocator, "https://api.example/search", &headers, .{}, &returning);
    try std.testing.expectEqual(@as(usize, 1), returning.authenticated);
}

test "security: an unschedulable fetch or deadline refuses and leaves no worker" {
    const Fake = struct {
        const Tag = enum { done, timer };
        fail: Tag,
        scheduled: usize = 0,
        cancelled: usize = 0,

        fn concurrent(f: *@This(), tag: Tag, _: anytype, _: anytype) !void {
            if (tag == f.fail) return error.NoTask;
            f.scheduled += 1;
        }

        fn await(_: *@This()) !Tag {
            return .done;
        }

        fn cancel(f: *@This()) ?void {
            f.cancelled += 1;
            return null;
        }
    };
    var c = Client.init(std.testing.allocator, std.testing.io, "test");
    defer c.deinit();
    for ([_]Fake.Tag{ .done, .timer }) |fail| {
        var fake: Fake = .{ .fail = fail };
        var outcome: Client.Outcome = .{};
        const got = c.race(std.testing.allocator, "https://example.com", &.{}, .{}, &outcome, &fake);
        try std.testing.expectError(if (fail == .done) error.Network else error.Timeout, got);
        try std.testing.expectEqual(@as(usize, if (fail == .done) 0 else 1), fake.scheduled);
        try std.testing.expectEqual(@as(usize, if (fail == .done) 0 else 1), fake.cancelled);
    }
}
