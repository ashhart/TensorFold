//! Reader threads for the expert cache's uncached positional reads.
const std = @import("std");
const sys = @import("sys");
const builtin = @import("builtin");
const fsr = @import("core").fsr;
const q2 = @import("expert_q2.zig");

/// TF_QWEN4_EXPERT_READERS: reader threads (default 8; 0 reads serially on the caller's thread).
pub fn threadsFromEnv() usize {
    return (sys.environment.read(usize, "TF_QWEN4_EXPERT_READERS", 8) catch 8);
}

/// TF_QWEN4_EXPERT_READ_CHUNK_KB (experiment, default 0: off).
pub fn chunkFromEnv() usize {
    return (sys.environment.read(usize, "TF_QWEN4_EXPERT_READ_CHUNK_KB", 0) catch 0) << 10;
}

/// TF_QWEN4_EXPERT_READ_MBPS (diagnostic): emulate a slower flash device.
fn emulatedRate() f64 {
    const v = (sys.environment.read(f64, "TF_QWEN4_EXPERT_READ_MBPS", 0) catch 0);
    return v * 1e6;
}

/// TF_QWEN4_THREAD_QOS (default 1; 0 turns it off, for A/B): whether the cache's threads ask for a QoS class.
pub fn qosFromEnv() bool {
    return (sys.environment.read(bool, "TF_QWEN4_THREAD_QOS", true) catch true);
}

/// TF_QWEN4_EXPERT_AHEAD_QOS=1 (experiment, default off).
pub fn aheadQosFromEnv() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_AHEAD_QOS", false) catch false);
}

extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
/// For a thread's entry on Apple systems: QOS_CLASS_USER_INTERACTIVE, as the thread that waits for it has.
pub fn raiseQos() void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    if (qosFromEnv()) _ = pthread_set_qos_class_self_np(0x21, 0);
}

/// TF_QWEN4_EXPERT_READ_TIME=1 (diagnostic, default off).
pub fn timeFromEnv() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_READ_TIME", false) catch false);
}

/// What TF_QWEN4_EXPERT_READ_TIME adds up: [0] plain reads, [1] 2-bit reads (their FP4 preads).
pub const Times = struct {
    io_ns: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    convert_ns: std.atomic.Value(u64) = .init(0),
    items: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    bytes: [2]std.atomic.Value(u64) = .{ .init(0), .init(0) },
    fn add(t: *Times, kind: usize, io: u64, convert: u64, bytes: u64) void {
        _ = t.io_ns[kind].fetchAdd(io, .monotonic);
        _ = t.convert_ns.fetchAdd(convert, .monotonic);
        _ = t.items[kind].fetchAdd(1, .monotonic);
        _ = t.bytes[kind].fetchAdd(bytes, .monotonic);
    }
    pub fn print(t: *const Times) void {
        const ms = struct {
            fn f(v: *const std.atomic.Value(u64)) f64 {
                return @as(f64, @floatFromInt(v.load(.monotonic))) / 1e6;
            }
        }.f;
        const mb = struct {
            fn f(v: *const std.atomic.Value(u64)) f64 {
                return @as(f64, @floatFromInt(v.load(.monotonic))) / 1048576.0;
            }
        }.f;
        const n1 = @max(1, t.items[1].load(.monotonic));
        std.debug.print("QWEN4_EXPERT_READ_TIME plain_io_ms={d:.1} plain_reads={d} plain_mb={d:.1} q2_io_ms={d:.1} q2_convert_ms={d:.1} q2_reads={d} q2_fp4_mb={d:.1} q2_convert_us_per_read={d:.1} (thread time, summed over the readers)\n", .{ ms(&t.io_ns[0]), t.items[0].load(.monotonic), mb(&t.bytes[0]), ms(&t.io_ns[1]), ms(&t.convert_ns), t.items[1].load(.monotonic), mb(&t.bytes[1]), @as(f64, @floatFromInt(t.convert_ns.load(.monotonic))) / 1e3 / @as(f64, @floatFromInt(n1)) });
    }
};

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

pub const Pool = struct {
    const Batch = struct { left: usize, failed: bool = false, bytes: u64 = 0 };
    /// `q2`: `request.span` is a run of FP4 codes twice the destination's length.
    const Item = struct { fd: c_int, request: fsr.reader.Request, batch: *Batch, q2: bool = false };
    const capacity = 256;

    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = .{},
    done: std.c.pthread_cond_t = .{},
    /// [0] demand, [1] read-ahead: rings of pending reads.
    queues: [2]struct { items: [capacity]Item = undefined, head: usize = 0, len: usize = 0 } = .{ .{}, .{} },
    stop: bool = false,
    threads: []std.Thread = &.{},
    a: std.mem.Allocator,
    rate: f64 = 0,
    chunk: usize = 0,
    device_free_ns: u64 = 0, // under mu: when the emulated device finishes its queued bytes
    /// A thread's buffer for the FP4 codes of a 2-bit read (`create`'s `scratch` bytes each; none without it).
    scratch: [][]u8 = &.{},
    /// TF_QWEN4_EXPERT_READ_TIME: the readers' summed times; null: off.
    times: ?*Times = null,

    /// `scratch`: the longest 2-bit read's FP4 bytes (a longer one is read in pieces of this size), or 0.
    pub fn create(a: std.mem.Allocator, n: usize, scratch: usize) !*Pool {
        const p = try a.create(Pool);
        errdefer a.destroy(p);
        p.* = .{ .a = a, .rate = emulatedRate(), .chunk = chunkFromEnv() };
        if (timeFromEnv()) {
            const t = try a.create(Times);
            t.* = .{};
            p.times = t;
        }
        errdefer if (p.times) |t| a.destroy(t);
        if (n == 0) return p;
        if (scratch != 0) {
            p.scratch = try a.alloc([]u8, n);
            @memset(p.scratch, &.{});
        }
        errdefer p.freeScratch();
        for (p.scratch) |*s| s.* = try std.heap.page_allocator.alloc(u8, scratch & ~@as(usize, 1));
        p.threads = try a.alloc(std.Thread, n);
        var made: usize = 0;
        errdefer {
            p.shutdown(made);
            a.free(p.threads);
        }
        for (p.threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, worker, .{ p, i });
            made += 1;
        }
        return p;
    }

    fn freeScratch(p: *Pool) void {
        for (p.scratch) |s| if (s.len != 0) std.heap.page_allocator.free(s);
        if (p.scratch.len != 0) p.a.free(p.scratch);
        p.scratch = &.{};
    }

    fn shutdown(p: *Pool, made: usize) void {
        _ = std.c.pthread_mutex_lock(&p.mu);
        p.stop = true;
        _ = std.c.pthread_mutex_unlock(&p.mu);
        _ = std.c.pthread_cond_broadcast(&p.work);
        for (p.threads[0..made]) |t| t.join();
    }

    pub fn destroy(p: *Pool) void {
        p.shutdown(p.threads.len);
        if (p.threads.len > 0) p.a.free(p.threads);
        p.freeScratch();
        if (p.times) |t| p.a.destroy(t);
        p.a.destroy(p);
    }

    fn worker(p: *Pool, index: usize) void {
        raiseQos();
        _ = std.c.pthread_mutex_lock(&p.mu);
        while (true) {
            const q = if (p.queues[0].len > 0) &p.queues[0] else if (p.queues[1].len > 0) &p.queues[1] else {
                if (p.stop) break;
                _ = std.c.pthread_cond_wait(&p.work, &p.mu);
                continue;
            };
            const item = q.items[q.head];
            q.head = (q.head + 1) % capacity;
            q.len -= 1;
            var until: u64 = 0;
            if (p.rate > 0) {
                const start = @max(nowNs(), p.device_free_ns);
                p.device_free_ns = start + @as(u64, @intFromFloat(@as(f64, @floatFromInt(item.request.span.length)) / p.rate * 1e9));
                until = p.device_free_ns;
            }
            _ = std.c.pthread_mutex_unlock(&p.mu);
            var spent: [2]u64 = .{ 0, 0 };
            const t0 = if (p.times != null and !item.q2) nowNs() else 0;
            const ok = if (item.q2) (if (readQ2(item.fd, item.request, if (p.scratch.len != 0) p.scratch[index] else &.{}, if (p.times != null) &spent else null)) true else |_| false) else if (readAll(item.fd, item.request)) true else |_| false;
            if (p.times) |t| {
                if (item.q2) t.add(1, spent[0], spent[1], item.request.span.length) else t.add(0, nowNs() - t0, 0, item.request.span.length);
            }
            if (until != 0) {
                const t = nowNs();
                if (t < until) {
                    const d = until - t;
                    var ts: std.c.timespec = .{ .sec = @intCast(d / std.time.ns_per_s), .nsec = @intCast(d % std.time.ns_per_s) };
                    _ = std.c.nanosleep(&ts, &ts);
                }
            }
            _ = std.c.pthread_mutex_lock(&p.mu);
            const b = item.batch;
            if (ok) b.bytes += item.request.span.length else b.failed = true;
            b.left -= 1;
            // also wakes a caller waiting for queue room
            _ = std.c.pthread_cond_broadcast(&p.done);
        }
        _ = std.c.pthread_mutex_unlock(&p.mu);
    }

    fn readAll(fd: c_int, request: fsr.reader.Request) !void {
        var at: usize = 0;
        const dst = request.destination;
        while (at < dst.len) {
            const n = std.c.pread(fd, dst.ptr + at, dst.len - at, @intCast(request.span.offset + at));
            if (n < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.ReadFailed;
            }
            if (n == 0) return error.ShortRead;
            at += @intCast(n);
        }
    }

    /// A 2-bit read: the span's FP4 codes.
    fn readQ2(fd: c_int, request: fsr.reader.Request, scratch: []u8, spent: ?*[2]u64) !void {
        const span = request.span;
        if (span.length != 2 * request.destination.len) return error.InvalidTensorSpan;
        const own: []u8 = if (scratch.len < 2) try std.heap.page_allocator.alloc(u8, span.length) else &.{};
        defer if (own.len != 0) std.heap.page_allocator.free(own);
        const buf = if (own.len != 0) own else scratch;
        var at: usize = 0;
        while (at < span.length) {
            const n = @min(buf.len & ~@as(usize, 1), span.length - at);
            const t0 = if (spent != null) nowNs() else 0;
            try readAll(fd, .{ .span = .{ .file = span.file, .offset = span.offset + at, .length = n }, .destination = buf[0..n] });
            const t1 = if (spent != null) nowNs() else 0;
            q2.transcode(request.destination[at / 2 ..][0 .. n / 2], buf[0..n]);
            if (spent) |sp| {
                sp[0] += t1 - t0;
                sp[1] += nowNs() - t1;
            }
            at += n;
        }
    }

    /// The length of the piece that starts `offset` into the file with `left` bytes of its read to go.
    fn pieceLen(chunk: usize, offset: u64, left: usize) usize {
        if (chunk == 0) return left;
        const to_cut: usize = chunk - @as(usize, @intCast(offset % chunk));
        return @min(left, to_cut);
    }

    /// A 2-bit read's pieces: `chunk` FP4 bytes each from the read's start (0: the whole read), so each is even.
    fn q2Pieces(chunk: usize, request: fsr.reader.Request) usize {
        return if (chunk == 0) 1 else std.math.divCeil(usize, request.span.length, chunk) catch unreachable;
    }

    fn pieces(chunk: usize, request: fsr.reader.Request) usize {
        var n: usize = 0;
        var at: usize = 0;
        while (at < request.destination.len) : (n += 1) at += pieceLen(chunk, request.span.offset + at, request.destination.len - at);
        return n;
    }

    /// Every request read in full before return (`ahead` queues behind demand reads); the first failure is returned.
    pub fn readMany(p: *Pool, files: []const fsr.file.File, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats, ahead: bool) !void {
        return p.readKinds(files, requests, null, stats, ahead);
    }

    /// The same, request i a 2-bit read (`Item.q2`) when `q2s[i]`.
    pub fn readKinds(p: *Pool, files: []const fsr.file.File, requests: []const fsr.reader.Request, q2s: ?[]const bool, stats: *fsr.reader.Stats, ahead: bool) !void {
        if (q2s) |k| if (k.len != requests.len) return error.InvalidTensorSpan;
        for (requests, 0..) |request, i| {
            const two = if (q2s) |k| k[i] else false;
            if (request.span.file >= files.len) return error.NoFile;
            if (request.span.length != (if (two) 2 * request.destination.len else request.destination.len) or request.span.offset > std.math.maxInt(i64)) return error.InvalidTensorSpan;
        }
        if (requests.len == 0) return;
        if (p.threads.len == 0) {
            for (requests, 0..) |request, i| {
                const fd = files[request.span.file].fd;
                if (q2s != null and q2s.?[i]) try readQ2(fd, request, &.{}, null) else try readAll(fd, request);
            }
        } else {
            var batch: Batch = .{ .left = 0 };
            for (requests, 0..) |request, i| batch.left += if (q2s != null and q2s.?[i]) q2Pieces(p.chunk, request) else pieces(p.chunk, request);
            const q = &p.queues[@intFromBool(ahead)];
            _ = std.c.pthread_mutex_lock(&p.mu);
            defer _ = std.c.pthread_mutex_unlock(&p.mu);
            for (requests, 0..) |request, i| {
                const fd = files[request.span.file].fd;
                if (q2s != null and q2s.?[i]) {
                    var at: usize = 0;
                    while (at < request.span.length) {
                        const len = if (p.chunk == 0) request.span.length else @min(p.chunk, request.span.length - at);
                        while (q.len == capacity) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
                        q.items[(q.head + q.len) % capacity] = .{
                            .fd = fd,
                            .request = .{ .span = .{ .file = request.span.file, .offset = request.span.offset + at, .length = len }, .destination = request.destination[at / 2 ..][0 .. len / 2] },
                            .batch = &batch,
                            .q2 = true,
                        };
                        q.len += 1;
                        at += len;
                        _ = std.c.pthread_cond_signal(&p.work);
                    }
                    continue;
                }
                var at: usize = 0;
                while (at < request.destination.len) {
                    const len = pieceLen(p.chunk, request.span.offset + at, request.destination.len - at);
                    while (q.len == capacity) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
                    q.items[(q.head + q.len) % capacity] = .{
                        .fd = fd,
                        .request = .{ .span = .{ .file = request.span.file, .offset = request.span.offset + at, .length = len }, .destination = request.destination[at..][0..len] },
                        .batch = &batch,
                    };
                    q.len += 1;
                    at += len;
                    _ = std.c.pthread_cond_signal(&p.work);
                }
            }
            while (batch.left > 0) _ = std.c.pthread_cond_wait(&p.done, &p.mu);
            if (batch.failed) return error.ReadFailed;
        }
        stats.calls += requests.len;
        // the bytes read from the file: a 2-bit read's FP4 codes, twice what it writes
        for (requests) |request| stats.bytes += request.span.length;
    }
};
