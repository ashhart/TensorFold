//! Header-only tensor spans and offset-sorted parallel positional reads for checkpoint loaders (never maps).

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const Io = std.Io;
const st = @import("safetensors.zig");
const DType = st.DType;

/// Header location and shape of one tensor, without mapping its file.
pub const Span = struct {
    file_idx: usize,
    offset: u64,
    len: usize,
    dtype: DType,
    rank: u8,
    shape: [st.max_rank]usize,

    pub fn is(self: Span, dtype: DType, shape: []const usize) bool {
        return self.dtype == dtype and self.rank == shape.len and std.mem.eql(usize, self.shape[0..self.rank], shape);
    }
};

/// One read target: disjoint writable `dest` valid until return; zero-length entries are validated but not read.
pub const ReadJob = struct {
    file_idx: usize,
    offset: u64,
    dest: []u8,
};

fn fullName(ck: anytype, buf: *[320]u8, short: []const u8) ![]const u8 {
    if (ck.scope.len == 0) return short;
    return std.fmt.bufPrint(buf, "{s}{s}", .{ ck.scope, short });
}

fn spanOf(file_idx: usize, data: usize, e: st.Entry) Span {
    return .{
        .file_idx = file_idx,
        .offset = @intCast(data + e.begin),
        .len = e.end - e.begin,
        .dtype = e.dtype,
        .rank = e.rank,
        .shape = e.shape,
    };
}

/// Header metadata for `short` without mapping its bytes or marking it used.
pub fn meta(ck: anytype, short: []const u8) ?Span {
    var buf: [320]u8 = undefined;
    const name = fullName(ck, &buf, short) catch return null;
    for (ck.files.items, 0..) |f, fi| {
        if (f.names.getEntry(name)) |kv| return spanOf(fi, f.data, kv.value_ptr.*);
    }
    return null;
}

/// Stored-header span: virtual names fail CodedRange/EntropyCodedRange, absent MissingTensor; validates and marks used.
pub fn expectSpan(ck: anytype, short: []const u8, dtype: DType, shape: []const usize) !Span {
    var buf: [320]u8 = undefined;
    const name = try fullName(ck, &buf, short);
    for (ck.files.items, 0..) |f, fi| {
        if (f.names.getEntry(name)) |kv| {
            const sp = spanOf(fi, f.data, kv.value_ptr.*);
            try ck.used.put(ck.gpa, kv.key_ptr.*, {});
            if (!sp.is(dtype, shape)) {
                std.log.err("{s}: {t} {any}, expected {t} {any}", .{ short, sp.dtype, sp.shape[0..sp.rank], dtype, shape });
                return error.UnexpectedTensor;
            }
            return sp;
        }
    }
    // Known virtual tensors have no stored span: fail by kind rather than MissingTensor.
    if (ck.entropy) |e| if (e.holds(name)) return e.refuseRange(name);
    if (ck.coded) |c| if (c.holds(name)) return c.refuseRange(name);
    if (!builtin.is_test) std.log.err("checkpoint has no tensor {s}", .{name});
    return error.MissingTensor;
}

/// Lazy checkpoint open with only names under `prefixes` indexed (an empty list: every name): no shard mapped.
pub fn openLazy(comptime Ck: type, gpa: std.mem.Allocator, io: Io, dir: []const u8, prefixes: []const []const u8) !Ck {
    const mapping = @import("profile").boot_profile.span(.weights_map);
    defer mapping.end();
    try @import("save_guard").check(io, dir);
    const Plan = @import("checkpoint_plan.zig").Plan;
    var plan = try Plan.read(gpa, io, dir);
    defer plan.deinit();
    var ck: Ck = .{ .gpa = gpa, .io = io };
    errdefer ck.close();
    try ck.files.ensureTotalCapacityPrecise(gpa, plan.paths.len);
    try @import("checkpoint_open_shards.zig").openAll(gpa, io, plan.paths, prefixes, .lazy, &ck.files);
    // one count of mappings for the whole checkpoint, kept by its first file
    if (ck.files.items.len > 1) for (ck.files.items[1..]) |*f| {
        f.lazy.?.clock = ck.files.items[0].lazy.?.clock;
    };
    try plan.bind(ck.files.items, prefixes);
    try @import("checkpoint_entropy.zig").attach(&ck, 0);
    return ck;
}

fn destinationsOverlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const a0 = @intFromPtr(a.ptr);
    const b0 = @intFromPtr(b.ptr);
    return if (a0 <= b0) b0 - a0 < a.len else a0 - b0 < b.len;
}

/// Validates every job, including zero-length entries, before any destination is written or read.
fn validate(ck: anytype, jobs: []const ReadJob) !usize {
    const max_off: u64 = @intCast(std.math.maxInt(platform.c.off_t));
    var total: usize = 0;
    for (jobs, 0..) |j, i| {
        if (j.file_idx >= ck.files.items.len) return error.ReadFileOutOfRange;
        const len = std.math.cast(u64, j.dest.len) orelse return error.ReadLengthOverflow;
        const end = std.math.add(u64, j.offset, len) catch return error.ReadLengthOverflow;
        total = std.math.add(usize, total, j.dest.len) catch return error.ReadTotalOverflow;
        const f = &ck.files.items[j.file_idx];
        if (f.snapshot) |snap| {
            const off = std.math.cast(usize, j.offset) orelse return error.ShortRead;
            if (off > snap.len or j.dest.len > snap.len - off) return error.ShortRead;
        } else if (j.offset > max_off or (len > 0 and end > max_off + 1)) {
            return error.ReadOffsetOverflow;
        }
        for (jobs[0..i]) |prev| {
            if (destinationsOverlap(prev.dest, j.dest)) return error.OverlappingDestinations;
        }
    }
    return total;
}

/// Parallel reads (never maps): preflight errors leave buffers untouched; I/O errors may fully or partly write pieces.
pub fn readParallel(ck: anytype, jobs: []const ReadJob, max_threads: usize) !void {
    const total = try validate(ck, jobs);
    if (total == 0) return;
    const chunk_bytes: usize = 4 << 20;

    var pieces: std.ArrayList(ReadJob) = .empty;
    defer pieces.deinit(ck.gpa);
    for (jobs) |j| {
        var at: usize = 0;
        while (at < j.dest.len) {
            const n = @min(chunk_bytes, j.dest.len - at);
            const off = std.math.add(u64, j.offset, @as(u64, @intCast(at))) catch return error.ReadLengthOverflow;
            try pieces.append(ck.gpa, .{ .file_idx = j.file_idx, .offset = off, .dest = j.dest[at..][0..n] });
            at += n;
        }
    }
    // Ascending file-offset order keeps NVMe reads sequential and cuts cold-start I/O jitter.
    if (pieces.items.len > 1) std.mem.sort(ReadJob, pieces.items, {}, byOffset);

    // Linux pread maps I/O failures to ShortRead; other systems propagate readPositionalAll errors.
    if (comptime builtin.os.tag != .linux) {
        for (pieces.items) |p| try readPieceSync(ck, p);
    } else {
        if (max_threads <= 1 or pieces.items.len <= 1 or total < chunk_bytes) {
            for (pieces.items) |p| try readPiecePread(ck, p);
            return;
        }
        const max_readers = @import("checkpoint_prefetch.zig").max_readers;
        const Ck = @TypeOf(ck);
        const Worker = struct {
            ck: Ck,
            items: []const ReadJob,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),

            fn run(w: *@This()) void {
                while (true) {
                    const i = w.next.fetchAdd(1, .monotonic);
                    if (i >= w.items.len) return;
                    readPiecePread(w.ck, w.items[i]) catch {
                        w.failed.store(true, .release);
                        return;
                    };
                }
            }
        };
        var state: Worker = .{ .ck = ck, .items = pieces.items };
        const n_total = @min(max_threads, @min(pieces.items.len, max_readers));
        var threads: [max_readers]?std.Thread = @splat(null);
        var spawned: usize = 0;
        for (0..n_total - 1) |ti| {
            if (std.Thread.spawn(.{}, Worker.run, .{&state})) |th| {
                threads[ti] = th;
                spawned += 1;
            } else |_| break;
        }
        state.run();
        for (threads[0..spawned]) |t| if (t) |th| th.join();
        if (state.failed.load(.acquire)) return error.ShortRead;
    }
}

fn byOffset(_: void, a: ReadJob, b: ReadJob) bool {
    return a.file_idx < b.file_idx or (a.file_idx == b.file_idx and a.offset < b.offset);
}

/// Copies from a snapshot buffer; out-of-range slices are ShortRead.
fn copySnapshot(snap: []const u8, p: ReadJob) !void {
    const off = std.math.cast(usize, p.offset) orelse return error.ShortRead;
    if (off > snap.len or p.dest.len > snap.len - off) return error.ShortRead;
    @memcpy(p.dest, snap[off..][0..p.dest.len]);
}

/// Portable readPositionalAll path: a short count is ShortRead; other I/O errors propagate unchanged.
fn readPieceSync(ck: anytype, p: ReadJob) !void {
    const f = &ck.files.items[p.file_idx];
    if (f.snapshot) |snap| return copySnapshot(snap, p);
    if (try f.file.readPositionalAll(ck.io, p.dest, p.offset) != p.dest.len) return error.ShortRead;
}

/// Linux pread loop: EINTR is retried; EOF or any pread error is ShortRead.
fn readPiecePread(ck: anytype, p: ReadJob) !void {
    const f = &ck.files.items[p.file_idx];
    if (f.snapshot) |snap| return copySnapshot(snap, p);
    const fd = f.file.handle;
    var at: usize = 0;
    while (at < p.dest.len) {
        const pos = std.math.add(u64, p.offset, @as(u64, @intCast(at))) catch return error.ReadOffsetOverflow;
        const off = std.math.cast(platform.c.off_t, pos) orelse return error.ReadOffsetOverflow;
        const n = platform.c.pread(fd, p.dest.ptr + at, p.dest.len - at, off);
        if (n < 0) {
            if (platform.c.errno(n) == .INTR) continue;
            return error.ShortRead;
        }
        if (n == 0) return error.ShortRead;
        at += @intCast(n);
    }
}

test {
    _ = @import("checkpoint_pread_test.zig");
}
