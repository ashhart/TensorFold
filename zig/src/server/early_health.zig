//! Opt-in startup listener: bounded requests, ordinary auth and browser gates, then the same socket at readiness.
const std = @import("std");
const boot = @import("core").boot_progress;
const cli = @import("cli.zig");
const auth = @import("auth.zig");
const guard = @import("request_guard.zig");
const Conn = @import("http_conn.zig").Conn;
const Listener = @import("listener.zig").Listener;
const posix = @import("sys").posix;
const Allocator = std.mem.Allocator;

pub const Early = struct {
    state: boot.State,
    listener: Listener,
    keys: auth.Store,
    browser: guard.Policy,
    gpa: Allocator,
    io: std.Io,
    thread: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    handed: bool = false,

    pub fn start(e: *Early) !void {
        if (boot.active.cmpxchgStrong(null, &e.state, .acq_rel, .acquire) != null) return error.StartupAlreadyActive;
        errdefer boot.active.store(null, .release);
        e.thread = try std.Thread.spawn(.{}, run, .{e});
    }

    pub fn join(e: *Early) void {
        e.stop.store(true, .release);
        if (e.thread) |t| t.join();
        e.thread = null;
    }

    pub fn handoff(e: *Early) void {
        e.join();
        e.handed = true;
    }

    /// Before an exec: closes an owned endpoint for the rebind; an inherited one stays open, deinit's if exec fails.
    pub fn release(e: *Early) void {
        if (e.listener.inherited) return e.join();
        e.handoff();
        e.listener.close();
    }

    pub fn handle(e: *Early, conn: *Conn, a: Allocator) void {
        conn.close = true;
        if (!guard.allow(conn, e.browser, a)) return;
        if (!@import("auth_gate.zig").admit(&e.keys, conn, a)) return;
        respond(&e.state, conn, a, now(e.io));
    }

    pub fn deinit(e: *Early) void {
        _ = e.state.fail(.startup_failed);
        e.join();
        boot.active.store(null, .release);
        if (!e.handed) e.listener.close();
        e.keys.deinit();
    }

    fn run(e: *Early) void {
        while (e.listener.accept(&e.stop)) |accepted| {
            defer _ = posix.system.close(accepted.fd);
            var conn = Conn.init(e.gpa, accepted.fd, "startup") catch continue;
            defer conn.deinit();
            conn.timeouts = .{ .idle_ms = 250, .read_ms = 250, .write_ms = 250, .request = .{ .head_ms = 500 } };
            conn.quiet_log = true;
            var arena: std.heap.ArenaAllocator = .init(e.gpa);
            defer arena.deinit();
            const a = arena.allocator();
            if ((conn.readRequest(a, false) catch continue) != .ready) continue;
            e.handle(&conn, a);
        }
    }
};

pub fn now(io: std.Io) i64 {
    return std.Io.Clock.awake.now(io).toMilliseconds();
}

pub fn spawnFailed(early: ?*Early, socket: Listener) u8 {
    if (early) |e| _ = e.state.fail(.startup_failed);
    socket.close();
    return 1;
}

pub fn enabled(args: cli.Args) bool {
    const follower = (@import("sys").environment.read(u32, "TF_STAGE_RANK", 0) catch 0) > 0;
    return args.early_health and args.check_request == null and args.rank == 0 and !follower;
}

pub fn begin(gpa: Allocator, io: std.Io, args: cli.Args, env: *const std.process.Environ.Map, inherited: ?Listener) !?*Early {
    if (!enabled(args)) return null;
    const e = try gpa.create(Early);
    errdefer gpa.destroy(e);
    var problem: []const u8 = "";
    var keys = try auth.Store.init(gpa, args.api_key, env.get("TENSORFOLD_API_KEY") orelse "", args.api_key_file, args.metrics_open, &problem);
    errdefer keys.deinit();
    const host = auth.loopback_policy.unwrapBracketedHost(args.host);
    const address = if (std.ascii.eqlIgnoreCase(host, "localhost")) std.Io.net.IpAddress{ .ip4 = .loopback(args.port) } else std.Io.net.IpAddress.parse(host, args.port) catch try std.Io.net.IpAddress.resolve(io, host, args.port);
    const unix_path = if (args.unix_socket) |path| try gpa.dupeSentinel(u8, path, 0) else null;
    errdefer if (unix_path) |path| gpa.free(path);
    const listener = inherited orelse if (unix_path) |path| try Listener.openUnix(path) else try Listener.open(address);
    errdefer listener.close();
    e.* = .{
        .state = .{ .started_ms = now(io) },
        .listener = listener,
        .keys = keys,
        .browser = .{ .loopback_bind = args.unix_socket != null or inherited != null or auth.loopbackAddress(address), .allowed_hosts = args.allowed_host, .allowed_origins = args.allowed_origin, .cors_origins = args.cors_origin },
        .gpa = gpa,
        .io = io,
    };
    try e.start();
    return e;
}

pub fn finish(gpa: Allocator, early: ?*Early) void {
    if (early) |e| {
        const unix_path = e.listener.unix_path;
        e.deinit();
        if (unix_path) |path| gpa.free(path);
        gpa.destroy(e);
    }
}

pub fn respond(state: *boot.State, conn: *Conn, a: Allocator, time: i64) void {
    const s = state.snapshot(time);
    const path = auth.routePath(conn.path);
    const get = std.mem.eql(u8, conn.method, "GET");
    const health = get and (path.len == 0 or std.mem.eql(u8, path, "/health"));
    const progress = get and (std.mem.eql(u8, path, "/v1/boot/progress") or std.mem.eql(u8, path, "/v1/status"));
    const retry: []const [2][]const u8 = &.{.{ "Retry-After", "1" }};
    if (health or progress) {
        var body: std.Io.Writer.Allocating = .init(a);
        defer body.deinit();
        s.json(&body.writer) catch return;
        const code: u16 = if (s.ready or (s.phase != .failed and (progress or allowLoading(conn.path)))) 200 else 503;
        conn.sendJsonWith(code, body.written(), if (code == 503) retry else &.{});
        return;
    }
    const code = if (s.phase == .failed) "model_load_failed" else "model_loading";
    const wait = @import("wait_reason.zig");
    var message: [96]u8 = undefined;
    var body: [512]u8 = undefined;
    const w: wait.Wait = .{ .code = code, .message = std.fmt.bufPrint(&message, "Model startup: {d}% complete", .{s.percent}) catch unreachable, .percent = s.percent };
    conn.sendJsonWith(503, if (@import("anthropic_route.zig").route(conn.path)) wait.anthropicBody(&body, w) else wait.body(&body, w), retry);
}

fn allowLoading(path: []const u8) bool {
    const q = std.mem.indexOfScalar(u8, path, '?') orelse return false;
    var fields = std.mem.splitScalar(u8, path[q + 1 ..], '&');
    while (fields.next()) |field| if (std.mem.eql(u8, field, "allow_loading=1")) return true;
    return false;
}
