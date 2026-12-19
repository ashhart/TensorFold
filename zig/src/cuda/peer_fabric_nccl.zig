//! Seeded point-to-point echoes and collective echoes on the communicator used by serving.
const std = @import("std");
const core = @import("peer_fabric.zig");
const policy = @import("peer_fabric_policy.zig");
const deadline = @import("peer_fabric_deadline.zig");
const nccl = @import("nccl.zig");
const memory = @import("memory.zig");
const streams = @import("stream.zig");
const Driver = @import("driver.zig").Driver;
const abi = @import("abi.zig");

pub const Link = struct {
    ctx: *anyopaque,
    gather: *const fn (*anyopaque, abi.Stream, u64, u64, usize) anyerror!void,
    check: *const fn (*anyopaque) anyerror!void,
    abort: *const fn (*anyopaque) void,
    agree: ?*const fn (*anyopaque) anyerror!void = null,
    chunk_bytes: usize,
};

pub fn verify(d: *const Driver, lib: *const nccl.Library, comm: nccl.Comm, rank: usize, world: usize) !core.Receipt {
    if (world == 1) return .{ .rank = rank, .world = world, .route = .nccl };
    const route: core.Route = if (try policy.forceHost()) .host else .nccl;
    return execute(.{ .d = d, .lib = lib, .comm = comm, .rank = rank, .world = world, .route = route, .limit = try policy.timeoutMs() });
}

pub fn verifyGather(d: *const Driver, lib: ?*const nccl.Library, comm: nccl.Comm, rank: usize, world: usize, route: core.Route, link: Link) !core.Receipt {
    if (world == 1) return .{ .rank = rank, .world = world, .route = route };
    if (link.chunk_bytes == 0) return error.PeerFabricTopology;
    return execute(.{ .d = d, .lib = lib, .comm = comm, .rank = rank, .world = world, .route = route, .limit = try policy.timeoutMs(), .link = link });
}

fn execute(initial: Work) !core.Receipt {
    var work = initial;
    deadline.run(deadline.Clock{}, work.limit, deadline.Stop{ .rank = work.rank, .world = work.world }, &work, Work.run) catch |err| {
        std.log.err("peer-fabric: rank {d}/{d}: {s}; startup refused", .{ work.rank, work.world, @errorName(core.classify(err)) });
        std.c._exit(1);
    };
    emit(work.receipt.?);
    return work.receipt.?;
}

pub fn emit(r: core.Receipt) void {
    if (r.world == 1) return;
    const digest = std.fmt.bytesToHex(r.digest, .lower);
    std.log.info("peer-fabric: rank {d}/{d} route={t} ordered-pairs={d} bytes-per-pair={d} seed=0x{x} sha256={s} verified", .{ r.rank, r.world, r.route, r.pairs, r.bytes_per_pair, core.seed, digest });
}

const Work = struct {
    d: *const Driver,
    lib: ?*const nccl.Library,
    comm: nccl.Comm,
    rank: usize,
    world: usize,
    route: core.Route,
    limit: u64,
    receipt: ?core.Receipt = null,
    link: ?Link = null,
    fn run(w: *Work) !void {
        if (w.world == 0 or w.world > core.max_world or w.rank >= w.world) return error.PeerFabricTopology;
        const all_bytes = try std.math.mul(usize, core.bytes, w.world);
        var stream = try streams.Stream.init(w.d, true);
        defer stream.deinit();
        var send = try memory.DeviceBuffer.alloc(w.d, core.bytes);
        defer send.free();
        var received = try memory.DeviceBuffer.alloc(w.d, all_bytes);
        defer received.free();
        var echoed = try memory.DeviceBuffer.alloc(w.d, all_bytes);
        defer echoed.free();
        var host = try memory.HostBuffer.alloc(w.d, @max(core.bytes, w.world * 4));
        defer host.free();
        var t: Transport = .{ .work = w, .stream = stream, .send = send, .received = received, .echoed = echoed, .host = host };
        var point: ?core.Receipt = null;
        if (w.link == null and !(try policy.ringOnly())) point = try core.verify(std.heap.page_allocator, w.rank, w.world, w.route, w.limit, &t);
        t.collective = true;
        const gathered = try core.verify(std.heap.page_allocator, w.rank, w.world, w.route, w.limit, &t);
        if (point) |r| if (!std.mem.eql(u8, &r.digest, &gathered.digest)) {
            t.abort(error.PeerFabricMismatch);
            return error.PeerFabricMismatch;
        };
        w.receipt = gathered;
    }
};

const Transport = struct {
    work: *Work,
    stream: streams.Stream,
    send: memory.DeviceBuffer,
    received: memory.DeviceBuffer,
    echoed: memory.DeviceBuffer,
    host: memory.HostBuffer,
    collective: bool = false,
    aborted: bool = false,
    source: ?usize = null,
    destination: ?usize = null,
    pub fn now(_: *Transport) u64 {
        return (deadline.Clock{}).now();
    }
    pub fn topology(t: *Transport, rank: usize, world: usize) !void {
        const lib = t.work.lib orelse return;
        const shape = lib.shape(t.work.comm) catch return error.PeerFabricTopology;
        if (shape.rank != rank or shape.world != world) return error.PeerFabricTopology;
    }
    fn result(_: *Transport, code: nccl.Result) !void {
        if (code != 0 and code != nccl.in_progress) return error.PeerFabricCopy;
    }
    fn wait(t: *Transport, until: u64) !void {
        while (true) {
            if (t.now() >= until) return error.PeerFabricTimeout;
            var state: nccl.Result = 0;
            if (t.work.lib) |lib| {
                const code = lib.api.ncclCommGetAsyncError(t.work.comm, &state);
                try t.result(code);
                if (code == nccl.in_progress) state = nccl.in_progress;
            }
            try t.result(state);
            if (t.work.link) |link| try link.check(link.ctx);
            if (state == 0) {
                const done = t.work.d.api.cuStreamQuery(t.stream.handle);
                if (done == 0) return;
                if (done != 600) return error.PeerFabricCopy;
            }
            (deadline.Clock{}).pause();
        }
    }
    fn upload(t: *Transport, bytes: []const u8, until: u64) !void {
        @memcpy(t.host.bytes[0..bytes.len], bytes);
        try t.work.d.check(t.work.d.api.cuMemcpyHtoDAsync_v2(t.send.ptr, t.host.bytes.ptr, bytes.len, t.stream.handle), "peer-fabric upload");
        try t.wait(until);
    }
    fn download(t: *Transport, src: u64, out: []u8, until: u64) !void {
        try t.work.d.check(t.work.d.api.cuMemcpyDtoHAsync_v2(t.host.bytes.ptr, src, out.len, t.stream.handle), "peer-fabric readback");
        try t.wait(until);
        @memcpy(out, t.host.bytes[0..out.len]);
    }
    fn transfer(t: *Transport, source: usize, destination: usize, send: u64, receive: u64, until: u64) !void {
        const w = t.work;
        if (w.rank != source and w.rank != destination) return;
        try t.result(w.lib.?.api.ncclGroupStart());
        const code = if (w.rank == source)
            w.lib.?.api.ncclSend(send, core.bytes, .u8, @intCast(destination), w.comm, t.stream.handle)
        else
            w.lib.?.api.ncclRecv(receive, core.bytes, .u8, @intCast(source), w.comm, t.stream.handle);
        const closed = w.lib.?.api.ncclGroupEnd();
        try t.result(code);
        try t.result(closed);
        try t.wait(until);
    }
    pub fn roundTrip(t: *Transport, source: usize, destination: usize, expected: []const u8, returned: []u8, until: u64) !void {
        const w = t.work;
        t.source = source;
        t.destination = destination;
        if (t.now() >= until) return error.PeerFabricTimeout;
        try t.work.d.check(t.work.d.api.cuMemsetD8Async(t.received.ptr, 0, t.received.len, t.stream.handle), "peer-fabric clear received");
        try t.work.d.check(t.work.d.api.cuMemsetD8Async(t.echoed.ptr, 0, t.echoed.len, t.stream.handle), "peer-fabric clear echoed");
        try t.wait(until);
        if (t.collective) {
            const chunk = if (w.link) |link| @min(link.chunk_bytes, core.bytes) else core.bytes;
            var at: usize = 0;
            while (at < core.bytes) {
                const n = @min(chunk, core.bytes - at);
                if (w.rank == source) {
                    try t.upload(expected[at..][0..n], until);
                } else {
                    core.pattern(t.host.bytes[0..core.bytes], w.rank, destination);
                    std.mem.copyForwards(u8, t.host.bytes[0..n], t.host.bytes[at..][0..n]);
                    try w.d.check(w.d.api.cuMemcpyHtoDAsync_v2(t.send.ptr, t.host.bytes.ptr, n, t.stream.handle), "peer-fabric identity");
                    try t.wait(until);
                }
                try t.gather(t.send.ptr, t.received.ptr, n, until);
                var echo = t.received.ptr + source * n;
                if (w.rank != destination) {
                    for (expected[at..][0..n], t.host.bytes[0..n]) |byte, *out| out.* = byte ^ 255;
                    try w.d.check(w.d.api.cuMemcpyHtoDAsync_v2(t.send.ptr, t.host.bytes.ptr, n, t.stream.handle), "peer-fabric poison non-echo");
                    try t.wait(until);
                    echo = t.send.ptr;
                }
                try t.gather(echo, t.echoed.ptr, n, until);
                if (w.rank == source) try t.download(t.echoed.ptr + destination * n, returned[at..][0..n], until);
                at += n;
            }
        } else {
            if (w.rank == source) try t.upload(expected, until);
            try t.transfer(source, destination, t.send.ptr, t.received.ptr, until);
            try t.transfer(destination, source, t.received.ptr, t.echoed.ptr, until);
            if (w.rank == source) try t.download(t.echoed.ptr, returned, until);
        }
    }
    fn gather(t: *Transport, mine: u64, all: u64, n: usize, until: u64) !void {
        if (t.work.link) |link| {
            try link.gather(link.ctx, t.stream.handle, mine, all, n);
        } else try t.result(t.work.lib.?.api.ncclAllGather(mine, all, n, .u8, t.work.comm, t.stream.handle));
        try t.wait(until);
    }
    pub fn consensus(t: *Transport, until: u64) !void {
        if (t.work.link) |link| if (link.agree) |agree| return agree(link.ctx);
        const mode: u32 = @intFromBool(try policy.forceHost());
        std.mem.writeInt(u32, t.host.bytes[0..4], mode, .little);
        try t.work.d.check(t.work.d.api.cuMemcpyHtoDAsync_v2(t.send.ptr, t.host.bytes.ptr, 4, t.stream.handle), "peer-fabric policy");
        try t.wait(until);
        try t.result(t.work.lib.?.api.ncclAllGather(t.send.ptr, t.received.ptr, 4, .u8, t.work.comm, t.stream.handle));
        try t.wait(until);
        const out = t.host.bytes[0 .. t.work.world * 4];
        try t.work.d.check(t.work.d.api.cuMemcpyDtoHAsync_v2(out.ptr, t.received.ptr, out.len, t.stream.handle), "peer-fabric consensus");
        try t.wait(until);
        for (0..t.work.world) |rank| if (std.mem.readInt(u32, out[rank * 4 ..][0..4], .little) != mode) return error.PeerFabricTopology;
    }
    pub fn abort(t: *Transport, err: anyerror) void {
        if (t.aborted) return;
        t.aborted = true;
        std.log.err("peer-fabric: {s}; rank {d}, ordered pair {any}->{any}; aborting", .{ @errorName(core.classify(err)), t.work.rank, t.source, t.destination });
        if (t.work.link) |link| link.abort(link.ctx);
        if (t.work.lib) |lib| _ = lib.api.ncclCommAbort(t.work.comm);
        while (t.work.d.api.cuStreamQuery(t.stream.handle) != 0) (deadline.Clock{}).pause();
    }
};

test "peer fabric device: production point and collective echoes reject zeros, tail bits, wrong rows and copy errors" {
    try @import("peer_fabric_device_test.zig").run(Transport, Work);
}
