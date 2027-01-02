//! Portable BF16/F32 dense rows and RMS normalization for the Ling CPU path.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("core").safetensors;
const rounding = @import("bf16_round");
const sme2 = @import("cpu_rows_sme2.zig");
const self_mod = @This();
pub const Tensor = st.Tensor;

pub fn value(t: st.Tensor, i: usize) f32 {
    return switch (t.dtype) {
        .bf16 => rounding.value(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little)),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little)),
        else => unreachable,
    };
}

pub fn check(t: st.Tensor, shape: []const usize) !void {
    if (t.dtype != .bf16 and t.dtype != .f32) return error.UnsupportedCpuDType;
    if (t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.CpuTensorShape;
    var n: usize = t.dtype.size();
    for (shape) |d| n = try std.math.mul(usize, n, d);
    if (t.bytes.len != n) return error.CpuTensorShape;
}

pub fn round(x: f32) f32 {
    return rounding.round32(x);
}

pub fn sigmoid(x: f32) f32 {
    if (x >= 0) return 1 / (1 + @exp(-x));
    const e = @exp(x);
    return e / (1 + e);
}

pub fn project(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool) !void {
    try check(t, &.{ outputs, width });
    if (rows == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, rows, width) or
        y.len != try std.math.mul(usize, rows, outputs)) return error.CpuRowShape;
    projectRange(t, x, y, rows, width, outputs, rounded, 0, outputs);
}

// Whole shapes and byte spans are checked by every caller before this dispatcher.
pub fn projectRange(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    if (sme2.on()) return sme2.projectRange(t, x, y, rows, width, outputs, rounded, lo, hi);
    switch (t.dtype) {
        .bf16 => projectRangeTyped(u16, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        .f32 => projectRangeTyped(u32, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        else => unreachable,
    }
}
fn nativeLittle(comptime T: type, v: T) T {
    return if (@import("builtin").cpu.arch.endian() == .little) v else @byteSwap(v);
}
fn weights8(comptime W: type, p: [*]align(1) const W) @Vector(8, f32) {
    const loaded: @Vector(8, W) = @as(*align(1) const [8]W, @ptrCast(p)).*;
    const little = if (@import("builtin").cpu.arch.endian() == .little) loaded else @byteSwap(loaded);
    if (W == u16) {
        const widened: @Vector(8, u32) = @intCast(little);
        return @bitCast(widened << @splat(16));
    }
    return @bitCast(little);
}
fn projectRangeTyped(comptime W: type, bytes: [*]const u8, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    const weights: [*]align(1) const W = @ptrCast(bytes);
    var r: usize = 0;
    // 8-row verify/prefill tiles double weight reuse in L1D while keeping exact single-row arithmetic.
    inline for (.{ 8, 4, 2, 1 }) |batch| {
        while (rows - r >= batch) : (r += batch) {
            projectTile(W, batch, weights, x.ptr + r * width, y.ptr + r * outputs, width, outputs, rounded, lo, hi);
        }
    }
}

fn projectTile(comptime W: type, comptime batch: usize, weights: [*]align(1) const W, x: [*]const f32, y: [*]f32, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    const V = @Vector(8, f32);
    const vector_end = width & ~@as(usize, 7);
    for (lo..hi) |n| {
        const row = weights + n * width;
        var sums: [batch]V = @splat(@splat(0));
        // Load and widen each weight once for the tile without changing any dot's accumulation order.
        var i: usize = 0;
        while (i < vector_end) : (i +%= 8) {
            const w = weights8(W, row + i);
            inline for (0..batch) |r| {
                const a: V = @as(*align(1) const [8]f32, @ptrCast(x + r * width + i)).*;
                sums[r] = @mulAdd(V, a, w, sums[r]);
            }
        }
        var tail: [batch]f32 = undefined;
        inline for (0..batch) |r| tail[r] = @reduce(.Add, sums[r]);
        while (i < width) : (i += 1) {
            const bits = nativeLittle(W, row[i]);
            const v: f32 = if (W == u16) rounding.value(bits) else @bitCast(bits);
            inline for (0..batch) |r| tail[r] = @mulAdd(f32, x[r * width + i], v, tail[r]);
        }
        inline for (0..batch) |r| y[r * outputs + n] = if (rounded) round(tail[r]) else tail[r];
    }
}

const RowJob = struct { t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool };

/// Owned Linux pinned worker pool for dense rows (stable address after first use; zero-sized off Linux).
pub const RowPool = if (builtin.os.tag == .linux) struct {
    const spin_iters: usize = 40_000;
    const wait_op: std.os.linux.FUTEX_OP = .{ .cmd = .WAIT, .private = true };
    const wake_op: std.os.linux.FUTEX_OP = .{ .cmd = .WAKE, .private = true };

    const Slot = struct {
        dispatch: std.atomic.Value(u32) align(64) = .init(0),
        ack: std.atomic.Value(u32) = .init(0),
        parked: std.atomic.Value(u32) = .init(0),
    };

    call_lock: std.atomic.Value(u32) align(64) = .init(0),
    stop: std.atomic.Value(bool) align(64) = .init(false),
    slots: [8]Slot = @splat(.{}),
    topo_ready: bool = false,
    cpus: [8]usize = @splat(0),
    cpu_count: usize = 0,
    spawned: usize = 0,
    workers: [8]std.Thread = undefined,
    job: RowJob = undefined,
    cur_nt: usize = 1,

    fn lock(self: *RowPool) void {
        while (self.call_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) _ = std.os.linux.futex_4arg(&self.call_lock.raw, wait_op, 1, null);
    }

    fn unlock(self: *RowPool) void {
        self.call_lock.store(0, .release);
        _ = std.os.linux.futex_3arg(&self.call_lock.raw, wake_op, 1);
    }

    /// Stops and joins every spawned worker thread, resetting the pool for teardown or reuse.
    pub fn deinit(self: *RowPool) void {
        self.lock();
        defer self.unlock();
        if (self.spawned == 0) return;
        self.stop.store(true, .seq_cst);
        for (0..self.spawned) |id| {
            _ = self.slots[id].dispatch.fetchAdd(1, .seq_cst);
            _ = std.os.linux.futex_3arg(&self.slots[id].dispatch.raw, wake_op, 1);
        }
        for (0..self.spawned) |id| self.workers[id].join();
        for (0..self.spawned) |id| self.slots[id] = .{};
        self.spawned = 0;
        self.stop.store(false, .release);
    }

    fn firstSiblingCpu(cpu: usize) usize {
        var pbuf: [96]u8 = undefined;
        var vbuf: [64]u8 = undefined;
        const s = std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}) catch return cpu;
        pbuf[s.len] = 0;
        const fd_rc = std.os.linux.open(@ptrCast(&pbuf), .{ .ACCMODE = .RDONLY }, 0);
        if (std.os.linux.errno(fd_rc) != .SUCCESS) return cpu;
        const fd: std.os.linux.fd_t = @intCast(fd_rc);
        const n_rc = std.os.linux.read(fd, &vbuf, vbuf.len);
        _ = std.os.linux.close(fd);
        if (std.os.linux.errno(n_rc) != .SUCCESS or n_rc == 0) return cpu;
        var i: usize = 0;
        while (i < n_rc and (vbuf[i] < '0' or vbuf[i] > '9')) : (i += 1) {}
        if (i >= n_rc) return cpu;
        var first: usize = 0;
        while (i < n_rc and vbuf[i] >= '0' and vbuf[i] <= '9') : (i += 1) first = first *| 10 +| (vbuf[i] - '0');
        return first;
    }

    fn initTopo(self: *RowPool) void {
        if (self.topo_ready) return;
        self.topo_ready = true;
        var mask: std.os.linux.cpu_set_t = @splat(0);
        if (std.os.linux.errno(std.os.linux.sched_getaffinity(0, @sizeOf(std.os.linux.cpu_set_t), &mask)) != .SUCCESS) return;
        const bits = @bitSizeOf(usize);
        var sec: [8]usize = @splat(0);
        var prim_n: usize = 0;
        var sec_n: usize = 0;
        for (mask, 0..) |word_init, wi| {
            var w = word_init;
            while (w != 0) {
                const cpu = wi * bits + @ctz(w);
                w &= w - 1;
                if (firstSiblingCpu(cpu) == cpu) {
                    if (prim_n < 8) {
                        self.cpus[prim_n] = cpu;
                        prim_n += 1;
                    }
                } else if (sec_n < 8) {
                    sec[sec_n] = cpu;
                    sec_n += 1;
                }
            }
        }
        self.cpu_count = prim_n;
        for (0..sec_n) |i| {
            if (self.cpu_count >= 8) break;
            self.cpus[self.cpu_count] = sec[i];
            self.cpu_count += 1;
        }
    }

    fn pinCpu(cpu: usize) void {
        const bits = @bitSizeOf(usize);
        var set: std.os.linux.cpu_set_t = @splat(0);
        if (cpu >= set.len * bits) return;
        set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
        std.os.linux.sched_setaffinity(0, &set) catch {};
    }

    fn workerMain(self: *RowPool, id: usize) void {
        if (id < self.cpu_count) pinCpu(self.cpus[id]);
        const slot = &self.slots[id];
        var seen: u32 = 0;
        while (true) {
            var spins: usize = 0;
            while (true) {
                const target = slot.dispatch.load(.acquire);
                if (target != seen) {
                    if (self.stop.load(.acquire)) return;
                    const j = self.job;
                    const n = self.cur_nt;
                    projectRange(j.t, j.x, j.y, j.rows, j.width, j.outputs, j.rounded, id * j.outputs / n, (id + 1) * j.outputs / n);
                    seen = target;
                    slot.ack.store(target, .release);
                    break;
                }
                if (self.stop.load(.acquire)) return;
                if (spins < spin_iters) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    slot.parked.store(1, .seq_cst);
                    if (slot.dispatch.load(.seq_cst) == seen and !self.stop.load(.seq_cst)) _ = std.os.linux.futex_4arg(&slot.dispatch.raw, wait_op, seen, null);
                    slot.parked.store(0, .seq_cst);
                    spins = 0;
                }
            }
        }
    }

    fn run(self: *RowPool, job: RowJob, n: usize) !void {
        if (n <= 1) return projectRange(job.t, job.x, job.y, job.rows, job.width, job.outputs, job.rounded, 0, job.outputs);
        self.lock();
        defer self.unlock();
        self.initTopo();
        while (self.spawned < n) {
            const id = self.spawned;
            self.slots[id] = .{};
            self.workers[id] = try std.Thread.spawn(.{}, workerMain, .{ self, id });
            self.spawned += 1;
        }
        self.job = job;
        self.cur_nt = n;
        var expected: [8]u32 = undefined;
        for (0..n) |id| {
            const slot = &self.slots[id];
            const next = slot.dispatch.load(.monotonic) +% 1;
            expected[id] = next;
            slot.dispatch.store(next, .seq_cst);
            if (slot.parked.load(.seq_cst) != 0) _ = std.os.linux.futex_3arg(&slot.dispatch.raw, wake_op, 1);
        }
        for (0..n) |id| {
            var spins: usize = 0;
            while (self.slots[id].ack.load(.acquire) != expected[id]) {
                if (spins < spin_iters) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else std.Thread.yield() catch {};
            }
        }
    }

    /// Runs `projectOn` over `threads` pinned pool workers, returning only after every active worker acknowledges.
    pub fn projectOn(self: *RowPool, t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
        if (threads == 0 or threads > 8) return error.CpuThreadCount;
        try check(t, &.{ outputs, width });
        if (rows == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, rows, width) or y.len != try std.math.mul(usize, rows, outputs)) return error.CpuRowShape;
        return self.run(.{ .t = t, .x = x, .y = y, .rows = rows, .width = width, .outputs = outputs, .rounded = rounded }, @min(threads, outputs));
    }
} else struct {
    pub fn deinit(_: *@This()) void {}

    pub fn projectOn(_: *@This(), t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
        return self_mod.projectOn(t, x, y, rows, width, outputs, rounded, threads);
    }
};

/// Split output columns only: each dot retains the same reduction order at every thread count.
pub fn projectOn(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
    if (threads == 0 or threads > 8) return error.CpuThreadCount;
    try check(t, &.{ outputs, width });
    if (rows == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, rows, width) or y.len != try std.math.mul(usize, rows, outputs)) return error.CpuRowShape;
    const n = @min(threads, outputs);
    var workers: [7]std.Thread = undefined;
    var made: usize = 0;
    defer for (workers[0..made]) |worker| worker.join();
    for (0..n - 1) |i| {
        workers[made] = try std.Thread.spawn(.{}, projectRange, .{ t, x, y, rows, width, outputs, rounded, i * outputs / n, (i + 1) * outputs / n });
        made += 1;
    }
    projectRange(t, x, y, rows, width, outputs, rounded, (n - 1) * outputs / n, outputs);
}

pub fn norm(x: []const f32, w: []const f32, y: []f32, rows: usize, width: usize, eps: f32) !void {
    if (width == 0 or w.len != width or x.len != rows * width or y.len != x.len) return error.CpuRowShape;
    for (0..rows) |r| {
        const row = x[r * width ..][0..width];
        var ss: f32 = 0;
        for (row) |v| ss += v * v;
        const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(width)) + eps);
        for (row, w, y[r * width ..][0..width]) |v, weight, *out| out.* = round(round(v * inv) * weight);
    }
}

test "dense rows reject malformed views and preserve nonfinite inputs" {
    const bytes = [_]u8{ 0x80, 0x3f, 0x00, 0x40 };
    const w = st.Tensor{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 2, 1, 1, 1 }, .bytes = &bytes };
    var out: [1]f32 = undefined;
    try project(w, &.{ 3, 4 }, &out, 1, 2, 1, false);
    try std.testing.expectEqual(@as(f32, 11), out[0]);
    try std.testing.expectError(error.CpuTensorShape, project(w, &.{3}, &out, 1, 1, 1, false));
    try project(w, &.{ std.math.nan(f32), 4 }, &out, 1, 2, 1, false);
    try std.testing.expect(std.math.isNan(out[0]));
}

test "unaligned BF16 vector loads preserve all encodings including signed zero and NaN payloads" {
    var bytes: [17]u8 = undefined;
    const tensor = Tensor{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 8, 1, 1, 1 }, .bytes = bytes[1..] };
    for (0..8192) |group| {
        for (0..8) |lane| std.mem.writeInt(u16, bytes[1 + lane * 2 ..][0..2], @intCast(group * 8 + lane), .little);
        const got: [8]f32 = weights8(u16, @ptrCast(bytes[1..].ptr));
        for (got, 0..) |v, lane| try std.testing.expectEqual(@as(u32, @bitCast(value(tensor, lane))), @as(u32, @bitCast(v)));
    }
}

test "unaligned F32 vector loads preserve exact payload bits" {
    const bits = [_]u32{ 0, 0x80000000, 0x3f800000, 0xbf800000, 0x00000001, 0x7f800000, 0x7fc00123, 0x7f800001 };
    var bytes: [33]u8 = undefined;
    for (bits, 0..) |v, i| std.mem.writeInt(u32, bytes[1 + i * 4 ..][0..4], v, .little);
    const got: [8]f32 = weights8(u32, @ptrCast(bytes[1..].ptr));
    for (got, bits) |v, want| try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
}

test "dense tiles preserve the single-row arithmetic and output range" {
    const width = 37;
    const outputs = 11;
    var rng = std.Random.DefaultPrng.init(0xde20d581);
    const random = rng.random();
    var x: [8 * width]f32 = undefined;
    for (&x) |*v| v.* = random.float(f32) - 0.5;
    x[4] = -0.0;
    inline for (.{ u16, u32 }) |W| {
        var raw: [1 + outputs * width * @sizeOf(W)]u8 = undefined;
        for (0..outputs * width) |i| {
            const v = random.float(f32) - 0.5;
            const bits: u32 = @bitCast(v);
            const encoded: W = if (W == u16) @truncate(bits >> 16) else bits;
            std.mem.writeInt(W, raw[1 + i * @sizeOf(W) ..][0..@sizeOf(W)], encoded, .little);
        }
        const t: Tensor = .{
            .dtype = if (W == u16) .bf16 else .f32,
            .rank = 2,
            .shape = .{ outputs, width, 1, 1, 1 },
            .bytes = raw[1..],
        };
        for ([_]bool{ false, true }) |rounded| {
            var want: [8 * outputs]f32 = @splat(1234);
            for (0..8) |r| projectRange(t, x[r * width ..][0..width], want[r * outputs ..][0..outputs], 1, width, outputs, rounded, 1, outputs - 1);
            for (2..9) |count| {
                var got: [8 * outputs]f32 = @splat(1234);
                projectRange(t, x[0 .. count * width], got[0 .. count * outputs], count, width, outputs, rounded, 1, outputs - 1);
                try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want)[0 .. count * outputs * 4], std.mem.asBytes(&got)[0 .. count * outputs * 4]);
            }
        }
    }
}

test "RowPool stays bit-exact across shrinking/growing thread counts and joins cleanly on deinit" {
    if (comptime builtin.os.tag != .linux) return std.testing.expectEqual(@as(usize, 0), @sizeOf(RowPool));
    const width = 32;
    const outputs = 40;
    const rows = 8;
    var rng = std.Random.DefaultPrng.init(0x5a7e1234);
    const random = rng.random();
    var x: [rows * width]f32 = undefined;
    for (&x) |*v| v.* = random.float(f32) - 0.5;
    var raw: [outputs * width * 2]u8 = undefined;
    for (0..outputs * width) |i| {
        const bits: u32 = @bitCast(random.float(f32) - 0.5);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], @truncate(bits >> 16), .little);
    }
    const t: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ outputs, width, 1, 1, 1 }, .bytes = &raw };
    var want: [rows * outputs]f32 = undefined;
    projectRange(t, &x, &want, rows, width, outputs, true, 0, outputs);
    var pool: RowPool = .{};
    defer pool.deinit();
    for (0..40) |_| for ([_]usize{ 8, 2, 8, 1, 5, 8, 3, 7, 1, 8 }) |nt| {
        var got: [rows * outputs]f32 = @splat(0);
        try pool.projectOn(t, &x, &got, rows, width, outputs, true, nt);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    };
    pool.deinit();
    try std.testing.expectEqual(@as(usize, 0), pool.spawned);
    for (0..25) |_| {
        var tmp: RowPool = .{};
        var got: [rows * outputs]f32 = @splat(0);
        try tmp.projectOn(t, &x, &got, rows, width, outputs, true, 4);
        tmp.deinit();
        try std.testing.expectEqual(@as(usize, 0), tmp.spawned);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    }
}
