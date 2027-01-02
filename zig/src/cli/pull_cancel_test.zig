const std = @import("std");
const cancel = @import("pull_cancel.zig");
const http = @import("pull_http.zig");
const pull = @import("pull.zig");
const ranged = @import("pull_parts.zig");
const single = @import("pull_file.zig");
const FakeHub = @import("pull_fake_hub.zig").FakeHub;
const Client = @import("pull_test_client.zig").Client;
const platform = @import("sys");
const t = std.testing;
const net = std.Io.net;
const windows = @import("builtin").os.tag == .windows;

const Stop = struct {
    var calls: u32 = 0;
    fn requested() bool {
        calls += 1;
        return calls >= 4;
    }
    fn always() bool {
        return true;
    }
};

fn openPipe() error{PipeFailed}![2]std.c.fd_t {
    var ends: [2]std.c.fd_t = undefined;
    if (std.c.pipe(&ends) != 0) return error.PipeFailed;
    return ends;
}

const StalledRead = union(enum) {
    tcp: struct { stream: net.Stream, peer: net.Stream },
    pipe: [2]std.c.fd_t,

    fn open(io: std.Io) !StalledRead {
        return openTcp(io) catch |err| {
            if (windows or err == error.Canceled) return err;
            // Sandbox denials can surface as Unexpected at any stage of TCP setup.
            return .{ .pipe = try openPipe() };
        };
    }

    fn openTcp(io: std.Io) !StalledRead {
        const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
        var server = loopback.listen(io, .{}) catch |err| {
            if (windows and (err == error.AddressFamilyUnsupported or err == error.NetworkDown)) return error.SkipZigTest;
            return err;
        };
        defer server.deinit(io);
        const stream = try server.socket.address.connect(io, .{ .mode = .stream });
        errdefer stream.close(io);
        return .{ .tcp = .{ .stream = stream, .peer = try server.accept(io) } };
    }

    fn handle(read: StalledRead) net.Socket.Handle {
        return switch (read) {
            .tcp => |pair| pair.stream.socket.handle,
            .pipe => |ends| if (windows) unreachable else ends[0],
        };
    }

    fn deinit(read: StalledRead, io: std.Io) void {
        switch (read) {
            .tcp => |pair| {
                pair.peer.close(io);
                pair.stream.close(io);
            },
            .pipe => |ends| {
                if (windows) unreachable;
                for (ends) |fd| _ = std.c.close(fd);
            },
        }
    }
};

fn expectStalledReadCanceled(io: std.Io, handle: net.Socket.Handle) !void {
    const route = @import("pull_route.zig");
    const old_stall = route.settings.stall_s;
    defer route.settings.stall_s = old_stall;
    route.settings.stall_s = 1;
    Stop.calls = 0;
    cancel.active.store(Stop.requested, .release);
    defer cancel.active.store(null, .release);
    var byte: [1]u8 = undefined;
    var buffers = [_][]u8{&byte};
    const start = std.Io.Clock.awake.now(io);
    try t.expectError(error.Canceled, io.vtable.operate(io.userdata, .{ .net_read = .{ .socket_handle = handle, .data = &buffers } }));
    try t.expect(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds() < std.time.ns_per_s);
    try t.expect(Stop.calls >= 4);
}

test "boot pull cancellation: a stalled worker read observes the managed stop before the stall timeout" {
    const io = http.forClient(t.io);
    const read = try StalledRead.open(io);
    defer read.deinit(io);
    try expectStalledReadCanceled(io, read.handle());
}

const DeniedLoopback = struct {
    const Stage = enum { listen, connect, accept };
    stage: Stage,
    opened: [2]?std.c.fd_t = @splat(null),

    // Real descriptors stand in for partially opened sockets without needing any network access.
    fn descriptor(denied: *DeniedLoopback, address: *const net.IpAddress, index: usize) error{SystemResources}!net.Socket {
        const ends = openPipe() catch return error.SystemResources;
        _ = std.c.close(ends[1]);
        denied.opened[index] = ends[0];
        return .{ .handle = ends[0], .address = address.* };
    }

    fn listen(userdata: ?*anyopaque, address: *const net.IpAddress, _: net.IpAddress.ListenOptions) net.IpAddress.ListenError!net.Socket {
        const denied: *DeniedLoopback = @ptrCast(@alignCast(userdata));
        if (denied.stage == .listen) return error.Unexpected;
        return denied.descriptor(address, 0);
    }

    fn connect(userdata: ?*anyopaque, address: *const net.IpAddress, _: net.IpAddress.ConnectOptions) net.IpAddress.ConnectError!net.Socket {
        const denied: *DeniedLoopback = @ptrCast(@alignCast(userdata));
        if (denied.stage == .connect) return error.AccessDenied;
        return denied.descriptor(address, 1);
    }

    fn accept(_: ?*anyopaque, _: net.Socket.Handle, _: net.Server.AcceptOptions) net.Server.AcceptError!net.Socket {
        return error.BlockedByFirewall;
    }

    fn close(_: ?*anyopaque, sockets: []const net.Socket) void {
        for (sockets) |socket| _ = std.c.close(socket.handle);
    }
};

test "boot pull cancellation: denied POSIX loopback falls back to a pipe and closes every descriptor" {
    if (comptime windows) return error.SkipZigTest;
    const io = http.forClient(t.io);
    var vtable = io.vtable.*;
    vtable.netListenIp = DeniedLoopback.listen;
    vtable.netConnectIp = DeniedLoopback.connect;
    vtable.netAccept = DeniedLoopback.accept;
    vtable.netClose = DeniedLoopback.close;
    for ([_]DeniedLoopback.Stage{ .listen, .connect, .accept }) |stage| {
        var denied: DeniedLoopback = .{ .stage = stage };
        const setup: std.Io = .{ .userdata = &denied, .vtable = &vtable };
        const ends = blk: {
            const read = try StalledRead.open(setup);
            defer read.deinit(setup);
            try t.expect(read == .pipe);
            try expectStalledReadCanceled(io, read.handle());
            break :blk read.pipe;
        };
        try t.expectEqual(stage != .listen, denied.opened[0] != null);
        try t.expectEqual(stage == .accept, denied.opened[1] != null);
        for (denied.opened) |maybe_fd| if (maybe_fd) |fd| {
            try t.expectEqual(.BADF, std.posix.errno(std.c.fcntl(fd, std.c.F.GETFD)));
        };
        for (ends) |fd| try t.expectEqual(.BADF, std.posix.errno(std.c.fcntl(fd, std.c.F.GETFD)));
    }
}

test "boot pull cancellation: a pre-cancelled managed pull makes no cache or network changes" {
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var progress: pull.Progress = .{ .writer = &discard.writer, .cancelled = Stop.always };
    try t.expectError(error.Canceled, pull.runManaged(t.allocator, t.io, &discard.writer, &discard.writer, null, null, "example/model", &progress));
    try t.expect(cancel.active.load(.acquire) == null);
}

fn waitFor(flag: *const std.atomic.Value(bool)) void {
    const deadline = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (!flag.load(.acquire)) {
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() >= deadline) return;
        std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch return;
    }
}

const Managed = struct {
    const Stage = enum { revision, tree, small };
    const Phase = enum { head, body };
    var target: Stage = undefined;
    var phase: Phase = undefined;
    var armed = std.atomic.Value(bool).init(false);
    var observed = std.atomic.Value(bool).init(false);
    var configs = std.atomic.Value(u32).init(0);
    var retries: usize = 0;
    var original: *const std.Io.VTable = undefined;

    fn requested() bool {
        if (!armed.load(.acquire)) return false;
        observed.store(true, .release);
        return true;
    }

    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        const match = switch (target) {
            .revision => std.mem.startsWith(u8, head, "GET /api/models/Org/DFlash/revision/"),
            .tree => std.mem.startsWith(u8, head, "GET /api/models/Org/DFlash/tree/"),
            // The first config is for admission, the second is the actual small-file download.
            .small => std.mem.startsWith(u8, head, "GET /Org/DFlash/resolve/") and configs.fetchAdd(1, .acq_rel) == 1,
        };
        if (!match) return null;
        if (phase == .head) {
            armed.store(true, .release);
        } else {
            fake.sendAll(conn, "HTTP/1.1 200 OK\r\nContent-Length: 32\r\n\r\n~");
        }
        waitFor(&observed);
        return false;
    }

    // Arm after the client received the partial body, not when the hub sent its headers.
    fn operate(userdata: ?*anyopaque, op: std.Io.Operation) std.Io.Cancelable!std.Io.Operation.Result {
        const result = try original.operate(userdata, op);
        if (phase == .body and op == .net_read) {
            var left = (result.net_read catch return result).data_len;
            for (op.net_read.data) |buf| {
                const len = @min(left, buf.len);
                if (std.mem.indexOfScalar(u8, buf[0..len], '~') != null) armed.store(true, .release);
                left -= len;
                if (left == 0) break;
            }
        }
        return result;
    }

    fn sleep(_: ?*anyopaque, _: std.Io.Timeout) std.Io.Cancelable!void {
        retries += 1;
    }

    fn run(stage: Stage, when: Phase) !void {
        var client: Client = undefined;
        client.init();
        defer client.deinit();
        var state = std.heap.ArenaAllocator.init(client.allocator());
        defer state.deinit();
        const a = state.allocator();
        const base = http.forClient(client.io());
        original = base.vtable;
        var table = original.*;
        table.operate = operate;
        table.sleep = sleep;
        const io = std.Io{ .userdata = base.userdata, .vtable = &table };
        target = stage;
        phase = when;
        retries = 0;
        armed.store(false, .release);
        observed.store(false, .release);
        configs.store(0, .release);
        var hub = FakeHub.open() catch return error.SkipZigTest;
        hub.route = route;
        hub.start();
        defer hub.stopServer();
        var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
        try env.put("HF_ENDPOINT", try hub.endpoint(a));
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        var discard: std.Io.Writer.Discarding = .init(&.{});
        var status: pull.Progress = .{ .writer = &discard.writer, .cancelled = requested };
        const previous = cancel.active.load(.acquire);
        try t.expectError(error.Canceled, pull.runManaged(a, io, &discard.writer, &discard.writer, &env, root, "Org/DFlash", &status));
        try t.expect(observed.load(.acquire));
        try t.expect(cancel.active.load(.acquire) == previous);
        try t.expectEqual(@as(usize, 0), retries);
        try t.expectError(error.FileNotFound, tmp.dir.access(io, "models--Org--DFlash/refs/main", .{}));
    }
};

test "boot pull cancellation: managed revision response head" {
    try Managed.run(.revision, .head);
}
test "boot pull cancellation: managed tree response head" {
    try Managed.run(.tree, .head);
}
test "boot pull cancellation: managed small download response head" {
    try Managed.run(.small, .head);
}
test "boot pull cancellation: managed revision body stalls" {
    try Managed.run(.revision, .body);
}
test "boot pull cancellation: managed tree body stalls" {
    try Managed.run(.tree, .body);
}
test "boot pull cancellation: managed small download body stalls" {
    try Managed.run(.small, .body);
}

const Big = struct {
    var armed = std.atomic.Value(bool).init(false);
    var cfg_git: [40]u8 = undefined;
    fn observe(_: u64, _: u64) void {
        armed.store(true, .release);
    }
    fn requested() bool {
        return armed.load(.acquire);
    }
    fn previous() bool {
        return false;
    }
    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        var fields = std.mem.tokenizeScalar(u8, head, ' ');
        _ = fields.next();
        const path = fields.next() orelse return false;
        if (std.mem.startsWith(u8, path, "/api/models/Org/Flash/tree/")) {
            var buf: [1024]u8 = undefined;
            const tree = std.fmt.bufPrint(&buf, "[{{\"type\":\"file\",\"path\":\"config.json\",\"size\":{d},\"oid\":\"{s}\"}},{{\"type\":\"file\",\"path\":\"weights.safetensors\",\"size\":{d},\"lfs\":{{\"oid\":\"{s}\",\"size\":{d}}}}}]", .{ FakeHub.drafter_config.len, &cfg_git, @as(u64, 64 << 20), fake.weights_sha_hex, @as(u64, 64 << 20) }) catch return false;
            fake.respond(conn, tree);
            return true;
        }
        if (std.mem.eql(u8, path, "/Org/Flash/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa1/config.json")) {
            fake.respond(conn, FakeHub.drafter_config);
            return true;
        }
        if (std.mem.eql(u8, path, FakeHub.weights_path)) {
            waitFor(&armed);
            return false;
        }
        return null;
    }
};

test "boot pull cancellation: a managed multipart stop propagates Canceled and restores the callback" {
    var client: Client = undefined;
    client.init();
    defer client.deinit();
    var state = std.heap.ArenaAllocator.init(client.allocator());
    defer state.deinit();
    const a = state.allocator();
    const io = client.io();
    var hub = FakeHub.open() catch return error.SkipZigTest;
    hub.route = Big.route;
    hub.start();
    defer hub.stopServer();
    var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try env.put("HF_ENDPOINT", try hub.endpoint(a));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const root = try std.fs.path.join(a, &.{ dir, "cache" });
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var status: pull.Progress = .{ .writer = &discard.writer, .observe = Big.observe, .cancelled = Big.requested };
    Big.cfg_git = FakeHub.gitHex(FakeHub.drafter_config);
    Big.armed.store(false, .release);
    cancel.active.store(Big.previous, .release);
    defer cancel.active.store(null, .release);
    try t.expectError(error.Canceled, pull.runManaged(a, io, &discard.writer, &discard.writer, &env, root, "Org/Flash", &status));
    try t.expect(cancel.active.load(.acquire) == Big.previous);
    const blob = try std.fs.path.join(a, &.{ root, "models--Org--Flash/blobs", hub.weights_sha_hex });
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, blob, .{}));
}

const Interrupt = struct {
    var markers: [2]?[:0]const u8 = .{ null, null };
    var requests = std.atomic.Value(u32).init(0);
    fn markerReady() bool {
        for (markers) |m| if (m) |path| if (platform.c.access(path.ptr, 0) == 0) return true;
        return false;
    }
    fn requested() bool {
        return markerReady();
    }
    fn route(fake: *FakeHub, conn: std.Io.net.Stream, head: []const u8) ?bool {
        _ = fake;
        _ = conn;
        var fields = std.mem.tokenizeScalar(u8, head, ' ');
        _ = fields.next();
        const path = fields.next() orelse return false;
        if (!std.mem.eql(u8, path, FakeHub.weights_path)) return null;
        if (requests.fetchAdd(1, .acq_rel) == 0) return null;
        const deadline = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
        while (!markerReady()) {
            if (std.Io.Clock.awake.now(t.io).toNanoseconds() > deadline) break;
            std.Thread.yield() catch {};
        }
        return false;
    }
    fn markersLeft() usize {
        var n: usize = 0;
        for (markers) |m| if (m) |path| if (platform.c.access(path.ptr, 0) == 0) {
            n += 1;
        };
        return n;
    }
};

test "boot pull cancellation: a committed piece survives a stopped parallel fetch and retries clean" {
    var client: Client = undefined;
    client.init();
    defer client.deinit();
    var state = std.heap.ArenaAllocator.init(client.allocator());
    defer state.deinit();
    const a = state.allocator();
    const io = client.io();
    var hub = FakeHub.open() catch return error.SkipZigTest;
    hub.start();
    defer hub.stopServer();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const range_path = try std.fs.path.join(a, &.{ dir, "weights.ranges" });
    const keep_path = try std.fs.path.join(a, &.{ dir, "unrelated.bin" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = keep_path, .data = "untouched" });
    Interrupt.requests.store(0, .release);
    Interrupt.markers = .{ null, null };
    for (0..2) |i| Interrupt.markers[i] = try std.fmt.allocPrintSentinel(a, "{s}.part{d}", .{ range_path, i }, 0);
    hub.route = Interrupt.route;
    const url = try std.fmt.allocPrint(a, "{s}{s}", .{ try hub.endpoint(a), FakeHub.weights_path });
    const file = ranged.File{ .url = url, .path = range_path, .size = 2500 };
    cancel.active.store(Interrupt.requested, .release);
    defer cancel.active.store(null, .release);
    try t.expectError(error.Canceled, ranged.fetch(a, io, &.{file}, 1250, .{}, null));
    const marked = Interrupt.markersLeft();
    try t.expect(marked == 1 or marked == 2);
    const partial = try std.Io.Dir.cwd().readFileAlloc(io, range_path, a, .limited(4096));
    try t.expectEqual(@as(usize, 2500), partial.len);
    for (Interrupt.markers, 0..) |m, i| if (platform.c.access(m.?.ptr, 0) == 0) {
        try t.expectEqualSlices(u8, FakeHub.weights_body[i * 1250 .. (i + 1) * 1250], partial[i * 1250 .. (i + 1) * 1250]);
    };
    hub.route = null;
    cancel.active.store(null, .release);
    const before = hub.weight_requests.load(.monotonic);
    try ranged.fetch(a, io, &.{file}, 1250, .{}, null);
    try t.expectEqual(@as(u32, @intCast(2 - marked)), hub.weight_requests.load(.monotonic) - before);
    const final = try std.Io.Dir.cwd().readFileAlloc(io, range_path, a, .limited(4096));
    try t.expectEqualSlices(u8, FakeHub.weights_body[0..2500], final);
    try t.expectEqual(@as(usize, 0), Interrupt.markersLeft());
    try t.expectEqualStrings("untouched", try std.Io.Dir.cwd().readFileAlloc(io, keep_path, a, .limited(64)));
}

const Publication = struct {
    var original: *const fn (?*anyopaque, std.Io.File) std.Io.File.SyncError!void = undefined;
    var armed = std.atomic.Value(bool).init(false);
    fn sync(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.SyncError!void {
        armed.store(true, .release);
        return original(userdata, file);
    }
    fn requested() bool {
        return armed.load(.acquire);
    }
    fn vtable(base: *const std.Io.VTable) std.Io.VTable {
        var table = base.*;
        original = table.fileSync;
        table.fileSync = sync;
        return table;
    }
};

test "boot pull cancellation: a stop just before publication keeps the completed verified blob" {
    var client: Client = undefined;
    client.init();
    defer client.deinit();
    var state = std.heap.ArenaAllocator.init(client.allocator());
    defer state.deinit();
    const a = state.allocator();
    const raw_io = client.io();
    var table = Publication.vtable(raw_io.vtable);
    const io = std.Io{ .userdata = raw_io.userdata, .vtable = &table };
    Publication.armed.store(false, .release);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const blobs = try std.fs.path.join(a, &.{ dir, "blobs" });
    try std.Io.Dir.cwd().createDirPath(io, blobs);
    var hub = FakeHub.open() catch return error.SkipZigTest;
    hub.start();
    defer hub.stopServer();
    const url = try std.fmt.allocPrint(a, "{s}{s}", .{ try hub.endpoint(a), FakeHub.weights_path });
    const entry = single.Entry{ .path = "weights.safetensors", .size = FakeHub.weights_body.len, .sha256 = single.parseHex(32, hub.weights_sha_hex) orelse return error.BadHex };
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var http_client = http.client(a, io);
    defer http_client.deinit();
    cancel.active.store(Publication.requested, .release);
    defer cancel.active.store(null, .release);
    const name = try single.downloadRetrying(a, io, &http_client, .{}, &discard.writer, url, blobs, entry);
    try t.expect(Publication.armed.load(.acquire));
    try t.expectEqualStrings(hub.weights_sha_hex, name);
    const blob_path = try std.fs.path.join(a, &.{ blobs, name });
    try t.expectEqualSlices(u8, FakeHub.weights_body, try std.Io.Dir.cwd().readFileAlloc(io, blob_path, a, .limited(1 << 20)));
    const partial = try std.fmt.allocPrint(a, "{s}.incomplete", .{blob_path});
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, partial, .{}));
}

const WriterFault = struct {
    var original: *const fn (?*anyopaque, std.Io.File, []const u8, []const []const u8, usize, u64) std.Io.File.WritePositionalError!usize = undefined;
    var fail = std.atomic.Value(bool).init(false);
    var armed = std.atomic.Value(bool).init(false);
    fn write(userdata: ?*anyopaque, file: std.Io.File, header: []const u8, data: []const []const u8, splat: usize, offset: u64) std.Io.File.WritePositionalError!usize {
        if (fail.swap(false, .acq_rel)) {
            armed.store(true, .release);
            return error.InputOutput;
        }
        return original(userdata, file, header, data, splat, offset);
    }
    fn requested() bool {
        return armed.load(.acquire);
    }
    fn vtable(base: *const std.Io.VTable) std.Io.VTable {
        var table = base.*;
        original = table.fileWritePositional;
        table.fileWritePositional = write;
        return table;
    }
};

test "boot pull cancellation: a stop after an injected writer failure keeps resumable pieces for retry" {
    var client: Client = undefined;
    client.init();
    defer client.deinit();
    var state = std.heap.ArenaAllocator.init(client.allocator());
    defer state.deinit();
    const a = state.allocator();
    const raw_io = client.io();
    var table = WriterFault.vtable(raw_io.vtable);
    const io = std.Io{ .userdata = raw_io.userdata, .vtable = &table };
    WriterFault.fail.store(true, .release);
    WriterFault.armed.store(false, .release);
    var hub = FakeHub.open() catch return error.SkipZigTest;
    hub.start();
    defer hub.stopServer();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const range_path = try std.fs.path.join(a, &.{ dir, "weights.ranges" });
    var markers: [2][:0]u8 = undefined;
    for (&markers, 0..) |*m, i| m.* = try std.fmt.allocPrintSentinel(a, "{s}.part{d}", .{ range_path, i }, 0);
    Interrupt.markers = .{ markers[0], markers[1] };
    const url = try std.fmt.allocPrint(a, "{s}{s}", .{ try hub.endpoint(a), FakeHub.weights_path });
    const file = ranged.File{ .url = url, .path = range_path, .size = 2500 };
    cancel.active.store(WriterFault.requested, .release);
    defer cancel.active.store(null, .release);
    try t.expectError(error.Canceled, ranged.fetch(a, io, &.{file}, 1250, .{}, null));
    try t.expect(WriterFault.armed.load(.acquire));
    const marked = Interrupt.markersLeft();
    try t.expect(marked <= 1);
    const partial = try std.Io.Dir.cwd().readFileAlloc(io, range_path, a, .limited(4096));
    try t.expectEqual(@as(usize, 2500), partial.len);
    for (Interrupt.markers, 0..) |m, i| if (platform.c.access(m.?.ptr, 0) == 0) {
        try t.expectEqualSlices(u8, FakeHub.weights_body[i * 1250 .. (i + 1) * 1250], partial[i * 1250 .. (i + 1) * 1250]);
    };
    cancel.active.store(null, .release);
    const raw = client.io();
    try ranged.fetch(a, raw, &.{file}, 1250, .{}, null);
    const final = try std.Io.Dir.cwd().readFileAlloc(raw, range_path, a, .limited(4096));
    try t.expectEqualSlices(u8, FakeHub.weights_body[0..2500], final);
    try t.expectEqual(@as(usize, 0), Interrupt.markersLeft());
}
