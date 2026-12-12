//! Worker ordering, promises and exact streamed file bytes on host fixtures.
const std = @import("std");
const io = @import("rows_io.zig");
const platform = @import("sys");
const file = @import("rows_file.zig");
const chain = @import("rows_chain.zig");
const Want = @import("rows_write_sync.zig").Want;
const File = io.File;
const Job = io.Job;
const Worker = io.Worker;
const Promised = io.Promised;
const chunk_bytes = io.chunk_bytes;
const nowNs = io.nowNs;
const nap = io.nap;

const testing = std.testing;

fn named(b: u8) chain.Name {
    return @splat(b);
}

fn fileOf(b: u8, kind: file.Kind) File {
    return .{ .trailer = .{ .kind = @backingInt(kind), .payload = 0, .payload_hash = 0, .name = named(b) }, .payload_len = 0 };
}

/// A job as the worker's slots see it: an id, the blocks its state names and the files it writes (the last is its own).
fn job(id: u64, wants: []Want, files: []File) Job {
    return .{ .arena = undefined, .id = id, .generation = 1, .name = undefined, .at = 0, .shared = false, .tokens = &.{}, .spans = &.{}, .starts = &.{}, .wants = wants, .files = files, .bytes = 0, .staged = 1, .chunks = .{ .{ .bytes = &.{} }, .{ .bytes = &.{} } } };
}

fn threadless() Worker {
    return .{ .dir_fd = -1, .io = .{}, .limit = 1 << 20, .thread = undefined };
}

test "rows io: jobs are run and taken in the order they were staged, whatever slot each holds" {
    var w = threadless();
    var jobs = [_]Job{ job(1, &.{}, &.{}), job(2, &.{}, &.{}), job(3, &.{}, &.{}), job(4, &.{}, &.{}) };
    for (jobs[0..3]) |*j| w.submit(j);
    try testing.expectEqual(&jobs[0], w.next().?);
    jobs[0].done.store(true, .release);
    try testing.expectEqual(&jobs[0], w.take().?);
    w.submit(&jobs[3]); // the slot job 1 left: the lowest, though the newest
    for (jobs[1..]) |*j| try testing.expectEqual(j, w.next().?);
    try testing.expectEqual(@as(?*Job, null), w.next());
    for (jobs[1..]) |*j| j.done.store(true, .release);
    for (jobs[1..]) |*j| try testing.expectEqual(j, w.take().?);
    try testing.expectEqual(@as(?*Job, null), w.take());
}

test "rows io: only the blocks a job that can still publish writes are promised" {
    var w = threadless();
    var wants = [_]Want{ .{ .name = named(1), .window = 0, .k = 0, .bytes = 1 }, .{ .name = named(2), .window = 0, .k = 1, .bytes = 1 } };
    var writes = [_]File{ fileOf(1, .block), fileOf(2, .block), fileOf(8, .state) };
    var skips = [_]File{ fileOf(3, .block), fileOf(9, .state) }; // it names blocks 1 and 2 and leaves them to the first job
    var jobs = [_]Job{ job(1, &wants, &writes), job(2, &wants, &skips) };
    for (&jobs) |*j| w.submit(j);
    var set: Promised = .empty;
    defer set.deinit(testing.allocator);
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 3), set.count());
    for ([_]u8{ 1, 2, 3 }) |b| try testing.expect(set.contains(chain.stem(named(b))));
    jobs[0].failure = error.NoSpaceLeft;
    jobs[0].done.store(true, .release);
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 1), set.count());
    try testing.expect(set.contains(chain.stem(named(3))));
    w.fence();
    try w.promised(testing.allocator, &set);
    try testing.expectEqual(@as(u32, 0), set.count());
}

test "rows io: an eviction's promises leave out the job it cannot trust" {
    var w = threadless();
    var wants = [_]Want{ .{ .name = named(1), .window = 0, .k = 0, .bytes = 1 }, .{ .name = named(2), .window = 0, .k = 1, .bytes = 1 } };
    var writes = [_]File{ fileOf(1, .block), fileOf(2, .block), fileOf(8, .state) };
    var skips = [_]File{ fileOf(3, .block), fileOf(9, .state) };
    var jobs = [_]Job{ job(1, &wants, &writes), job(2, &wants, &skips) };
    for (&jobs) |*j| w.submit(j);
    var set: Promised = .empty;
    defer set.deinit(testing.allocator);
    try w.promisedExcept(testing.allocator, &set, &jobs[0]);
    try testing.expectEqual(@as(u32, 1), set.count());
    try testing.expect(set.contains(chain.stem(named(3))));
    try w.promisedExcept(testing.allocator, &set, null);
    try testing.expectEqual(@as(u32, 3), set.count());
}

test "rows io: the idle nap blocks instead of spinning a core" {
    const began = nowNs();
    for (0..5) |_| nap();
    // Five 1 ms sleeps cannot finish this fast unless nap yields instead of sleeping.
    try testing.expect(nowNs() - began >= 2 * std.time.ns_per_ms);
}

fn testJob() !Job {
    var j = job(1, &.{}, &.{});
    for (&j.chunks) |*c| c.bytes = try testing.allocator.alloc(u8, chunk_bytes);
    return j;
}

fn freeChunks(j: *Job) void {
    for (j.chunks) |c| testing.allocator.free(c.bytes);
}

test "rows io: two fixed slots preserve every byte over multiple chunks" {
    const source = try testing.allocator.alloc(u8, 2 * chunk_bytes + 317);
    defer testing.allocator.free(source);
    for (source, 0..) |*b, i| b.* = @truncate(i *% 31 +% i / 251);
    const before = std.hash.Wyhash.hash(7, source);
    var j = try testJob();
    defer freeChunks(&j);
    var w = threadless();
    var hash = std.hash.Wyhash.init(0);
    var off: u64 = 0;
    while (off < source.len) {
        const c = try w.freeChunk(&j);
        const n: usize = @min(c.bytes.len, source.len - @as(usize, @intCast(off)));
        @memcpy(c.bytes[0..n], source[@intCast(off)..][0..n]);
        j.sendChunk(c, 0, off, n);
        off += n;
        if (j.put - j.get < 2) continue; // both slots are live: drain one before reusing it
        const got = try w.takeChunk(&j, 0, j.get * chunk_bytes);
        hash.update(got.bytes[0..got.len]);
        got.state.store(0, .release);
        j.get += 1;
    }
    while (j.get < j.put) {
        const at = j.get * chunk_bytes;
        const got = try w.takeChunk(&j, 0, at);
        hash.update(got.bytes[0..got.len]);
        got.state.store(0, .release);
        j.get += 1;
    }
    try testing.expectEqual(before, std.hash.Wyhash.hash(7, source)); // no source mutation
    try testing.expectEqual(hash.final(), std.hash.Wyhash.hash(0, source));
    for (j.chunks) |c| try testing.expectEqual(@as(usize, chunk_bytes), c.bytes.len);
}

test "rows io: mid-stream failure and cancellation wake both sides without consuming the source" {
    var j = try testJob();
    defer freeChunks(&j);
    var w = threadless();
    @memset(j.chunks[0].bytes[0..1], 42);
    j.sendChunk(&j.chunks[0], 0, 0, 1);
    j.fail(error.GatherFailed);
    try testing.expectError(error.GatherFailed, w.takeChunk(&j, 0, 0));
    try testing.expectError(error.GatherFailed, w.freeChunk(&j));
    try testing.expectEqual(@as(u8, 42), j.chunks[0].bytes[0]);
    var cancelled = try testJob();
    defer freeChunks(&cancelled);
    w.fence();
    try testing.expectError(error.Cancelled, w.freeChunk(&cancelled));
    try testing.expectError(error.Cancelled, w.takeChunk(&cancelled, 0, 0));
}

test "rows io: the real worker seals exact bytes after more than two tiny chunks" {
    var root_buf: [96]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&root_buf, "/tmp/tf-rows-io-stream-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer _ = platform.c.rmdir(dir);
    const source = try testing.allocator.alloc(u8, 5 * 64 + 17);
    defer testing.allocator.free(source);
    for (source, 0..) |*b, i| b.* = @truncate(i *% 73 +% 19);
    const files = try testing.allocator.alloc(File, 1);
    defer testing.allocator.free(files);
    files[0] = .{ .trailer = .{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = named(9), .at = 1 }, .payload_len = source.len };
    var j = job(1, &.{}, files);
    j.streamed = true;
    for (&j.chunks) |*c| c.bytes = try testing.allocator.alloc(u8, 64);
    defer freeChunks(&j);
    var w = threadless();
    w.dir_fd = try @import("rows_dir.zig").openPath(dir);
    defer @import("rows_dir.zig").close(w.dir_fd);
    const Producer = struct {
        fn write(worker: *Worker, job_: *Job, bytes: []const u8) void {
            var off: u64 = 0;
            while (off < bytes.len) {
                const c = worker.freeChunk(job_) catch |err| return job_.fail(err);
                const n = @min(c.bytes.len, bytes.len - @as(usize, @intCast(off)));
                @memcpy(c.bytes[0..n], bytes[@intCast(off)..][0..n]);
                job_.sendChunk(c, 0, off, n);
                off += n;
            }
        }
    };
    const thread = try std.Thread.spawn(.{}, Producer.write, .{ &w, &j, source });
    w.write(&j) catch |err| j.fail(err);
    thread.join();
    if (j.failedError()) |err| return err;
    try testing.expectEqual(j.put, j.get);
    try testing.expect(j.put > 2);
    const sealed = j.files[0].writer.?.tmp[0..j.files[0].writer.?.tmp_len :0];
    defer _ = platform.c.unlinkat(w.dir_fd, sealed.ptr, 0);
    var o = try file.openAt(w.dir_fd, sealed.ptr, .state, files[0].trailer.name);
    defer o.close();
    const stage = try file.stage(testing.allocator, source.len);
    defer testing.allocator.free(stage);
    try testing.expectEqualSlices(u8, source, try file.payload(&o, stage));
}
