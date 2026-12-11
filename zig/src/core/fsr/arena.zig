//! Bounded expert slabs. The owner drains GPU consumers before demand and joins reads before release.
const std = @import("std");
const cache = @import("cache.zig");
const reader = @import("reader.zig");
const park = @import("park.zig");
pub const components = 9;
/// The engine threads' stack: glibc refuses a smaller one when the binary's static TLS needs more (EINVAL).
pub const worker_stack_bytes = 16 << 20;
pub const Expert = [components]reader.Span;

fn nowNs() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

pub fn Arena(comptime Reader: type) type {
    return ArenaOf(Reader, components);
}

pub fn ArenaOf(comptime Reader: type, comptime component_count: usize) type {
    if (component_count == 0) @compileError("an expert needs at least one stored component");
    return struct {
        pub const Expert = [component_count]reader.Span;
        const Self = @This();
        pub const Job = struct { ticket: cache.Ticket, failure: ?anyerror = null };
        a: std.mem.Allocator,
        source: Reader,
        ahead_source: Reader, // the worker's: the source's `forAhead` reader where it offers one, else the source
        experts: []const Self.Expert,
        strides: [component_count]usize,
        slabs: [component_count][]u8,
        clock: cache.Cache,
        jobs: []Job,
        job_count: usize = 0,
        ahead: []Job, // a forecast's reads, which its worker takes in turn
        forecast_limit: ?usize = null, // adaptive readers cap reservations for the next forecast
        ahead_count: usize = 0,
        ahead_taken: usize = 0, // of them, what the worker had when demand stopped it
        ahead_settled: usize = 0, // of them, what the owner has published or given back
        stopped: bool = true,
        next: std.atomic.Value(usize) = .init(0), // the worker's next read
        finished: std.atomic.Value(usize) = .init(0), // the reads it has finished
        /// Where `park.supported`: one thread for the arena's life, started by the first forecast, asleep between them.
        worker: ?std.Thread = null,
        active: bool = false, // from a forecast until the owner has joined it
        park: park.Park = .{},
        file_sizes: []u64,
        ahead_sizes: []u64, // the worker's own, as it can read beside demand
        io: reader.Stats = .{},
        ahead_io: reader.Stats = .{},
        demand_misses: u64 = 0,
        forecast_misses: u64 = 0,
        demand_keys: u64 = 0,
        unique_demand_keys: u64 = 0,
        worker_joins: u64 = 0,
        cancelled_forecasts: u64 = 0,
        ns_join: u64 = 0, // demand waiting for the read-ahead worker
        ns_read: u64 = 0, // demand's own reads

        /// Slabs belong to the GPU owner. No separate selected-expert weight table or staging copy is made.
        pub fn init(a: std.mem.Allocator, source: Reader, experts: []const Self.Expert, strides: [component_count]usize, slabs: [component_count][]u8) !Self {
            return initMapped(a, source, experts, strides, slabs, null);
        }

        pub fn initMapped(a: std.mem.Allocator, source: Reader, experts: []const Self.Expert, strides: [component_count]usize, slabs: [component_count][]u8, map: ?[]i32) !Self {
            if (experts.len == 0) return error.NoExperts;
            if (strides[0] == 0 or slabs[0].len % strides[0] != 0) return error.InvalidSlab;
            const capacity = slabs[0].len / strides[0];
            for (strides, slabs) |stride, slab| {
                if (stride == 0 or slab.len != try std.math.mul(usize, capacity, stride)) return error.InvalidSlab;
            }
            const bound = try std.math.mul(usize, experts.len, component_count);
            var files: usize = 0;
            for (experts) |expert| for (expert, strides) |span, stride| {
                if (span.length > stride) return error.InvalidSlab;
                if (span.file >= bound) return error.NoFile;
                files = @max(files, span.file + 1);
            };
            const sizes = try a.alloc(u64, files);
            errdefer a.free(sizes);
            const ahead_sizes = try a.alloc(u64, files);
            errdefer a.free(ahead_sizes);
            @memset(sizes, reader.unchecked);
            for (experts) |expert| for (expert) |span| {
                if (sizes[span.file] == reader.unchecked) sizes[span.file] = try source.fileSize(span.file);
                try reader.validate(span, sizes[span.file], span.length);
            };
            if (map) |m| if (m.len != experts.len) return error.InvalidPoolShape;
            var clock = if (map) |m| try cache.Cache.initMap(a, m, capacity) else try cache.Cache.init(a, experts.len, capacity);
            errdefer clock.deinit();
            const jobs = try a.alloc(Job, capacity);
            errdefer a.free(jobs);
            const ahead = try a.alloc(Job, capacity);
            const ahead_source = if (comptime @hasDecl(Decls, "forAhead")) source.forAhead() else source;
            return .{ .a = a, .source = source, .ahead_source = ahead_source, .experts = experts, .strides = strides, .slabs = slabs, .clock = clock, .jobs = jobs, .ahead = ahead, .file_sizes = sizes, .ahead_sizes = ahead_sizes };
        }

        pub fn deinit(s: *Self) void {
            s.join() catch {};
            if (comptime park.supported) if (s.worker) |worker| {
                s.park.end();
                worker.join();
                s.worker = null;
            };
            s.clock.release();
            s.clock.deinit();
            s.a.free(s.jobs);
            s.a.free(s.ahead);
            s.a.free(s.file_sizes);
            s.a.free(s.ahead_sizes);
        }

        /// The reader's own declarations: a pointer reader's are its target's.
        const Decls = switch (@typeInfo(Reader)) {
            .pointer => |p| p.child,
            .@"struct", .@"union", .@"enum", .@"opaque" => Reader,
            else => struct {},
        };
        /// Reads the worker takes at once: the reader's `ahead_batch`, else 1.
        const ahead_batch: usize = if (@hasDecl(Decls, "ahead_batch")) Decls.ahead_batch else 1;
        /// A reader may size the batch at run time with `aheadBatch()` (at most `ahead_batch`).
        fn aheadBatch() usize {
            if (comptime @hasDecl(Decls, "aheadBatch")) return std.math.clamp(Decls.aheadBatch(), 1, ahead_batch);
            return ahead_batch;
        }

        /// The thread: asleep until a forecast, then its reads, then idle again; it ends when the arena does.
        fn work(s: *Self) void {
            if (comptime @hasDecl(Decls, "aheadStarted")) s.ahead_source.aheadStarted();
            if (comptime !park.supported) return s.readAhead();
            while (s.park.next()) {
                s.readAhead();
                s.park.done();
            }
        }

        fn readAhead(s: *Self) void {
            const batch = aheadBatch();
            while (true) {
                const i = s.next.fetchAdd(batch, .acq_rel);
                if (i >= s.ahead_count) return;
                if (comptime @hasDecl(Decls, "aheadTook")) s.ahead_source.aheadTook();
                const end = @min(i + batch, s.ahead_count);
                const jobs = s.ahead[i..end];
                reader.batchOf(component_count, s.ahead_source, jobs, s.experts, s.strides, s.slabs, s.ahead_sizes, &s.ahead_io) catch |err| {
                    for (jobs) |*job| job.failure = err;
                };
                s.finished.store(end, .release);
            }
        }

        /// The worker takes no more reads: those it never started give their slots back.
        fn stopAhead(s: *Self) !void {
            if (s.stopped) return;
            s.stopped = true;
            const completed = s.finished.load(.acquire);
            if (s.forecast_limit) |limit| {
                if (completed < s.ahead_count) {
                    s.forecast_limit = completed + 1;
                } else if (completed == limit) s.forecast_limit = limit +| 1;
            }
            s.ahead_taken = @min(s.next.swap(s.ahead_count, .acq_rel), s.ahead_count);
            for (s.ahead[s.ahead_taken..s.ahead_count]) |job| {
                try s.clock.giveBack(job.ticket);
                s.cancelled_forecasts += 1;
            }
        }

        /// Publication stays on the owner's thread: the reads the worker has finished; returns their first failure.
        fn settleAhead(s: *Self) !void {
            var failure: ?anyerror = null;
            const finished = s.finished.load(.acquire);
            for (s.ahead[s.ahead_settled..finished]) |job| {
                if (job.failure) |err| {
                    try s.clock.abort(job.ticket);
                    failure = failure orelse err;
                } else try s.clock.publish(job.ticket);
            }
            s.ahead_settled = finished;
            if (failure) |err| return err;
        }

        /// The reads a stopped worker is still inside: one, or the reader's `ahead_batch` of them.
        fn aheadJobs(s: *const Self) []const Job {
            if (!s.active or !s.stopped) return &.{};
            const at = s.finished.load(.acquire);
            return if (at < s.ahead_taken) s.ahead[at..s.ahead_taken] else &.{};
        }

        /// Of `keys`, the forecast's reads no demand has settled yet: finished, being read, and queued behind those.
        pub fn aheadState(s: *const Self, keys: []const usize) [3]u32 {
            var out: [3]u32 = @splat(0);
            if (!s.active) return out;
            const done = s.finished.load(.acquire);
            const end = if (s.stopped) s.ahead_taken else s.ahead_count;
            const taken = @min(s.next.load(.acquire), end);
            if (s.ahead_settled >= end) return out;
            for (s.ahead[s.ahead_settled..end], s.ahead_settled..) |job, i| {
                if (std.mem.indexOfScalar(usize, keys, job.ticket.key) == null) continue;
                out[if (i < done) 0 else if (i < taken) 1 else 2] += 1;
            }
            return out;
        }

        pub fn readingAhead(s: *const Self) bool {
            return s.aheadJobs().len != 0;
        }

        /// Stops any forecast and waits for the read it has under way; every reservation is settled on return.
        pub fn join(s: *Self) !void {
            try s.stopAhead();
            if (s.active) {
                if (comptime park.supported) s.park.settle() else {
                    s.worker.?.join();
                    s.worker = null;
                }
                s.active = false;
                s.worker_joins += 1;
                s.io.calls += s.ahead_io.calls;
                s.io.bytes += s.ahead_io.bytes;
                s.io.logical_bytes += s.ahead_io.logical_bytes;
                s.io.size_checks += s.ahead_io.size_checks;
                s.ahead_io = .{};
            }
            return s.settleAhead();
        }

        fn execute(s: *Self) void {
            reader.batchOf(component_count, s.source, s.jobs[0..s.job_count], s.experts, s.strides, s.slabs, s.file_sizes, &s.io) catch |err| {
                for (s.jobs[0..s.job_count]) |*job| job.failure = err;
            };
        }

        fn finishDemand(s: *Self) !void {
            var failure: ?anyerror = null;
            for (s.jobs[0..s.job_count]) |job| {
                if (job.failure) |err| {
                    try s.clock.abort(job.ticket);
                    failure = failure orelse err;
                } else try s.clock.publish(job.ticket);
            }
            s.job_count = 0;
            if (failure) |err| return err;
        }

        fn reserve(s: *Self, key: usize) !void {
            if (try s.clock.reserve(key, false)) |ticket| {
                s.jobs[s.job_count] = .{ .ticket = ticket };
                s.job_count += 1;
            }
        }

        /// Caller first drains all commands using the preceding leases; successful return protects this union.
        pub fn demand(s: *Self, keys: []const usize) !void {
            for (keys) |key| if (key >= s.experts.len) {
                try s.join();
                return error.InvalidExpert;
            };
            // a read this union needs is waited for; any other runs on beside demand's own
            try s.stopAhead();
            try s.settleAhead();
            const running = s.aheadJobs();
            const needed = for (running) |job| {
                if (std.mem.indexOfScalar(usize, keys, job.ticket.key) != null) break true;
            } else false;
            const t0 = nowNs();
            if (running.len == 0 or needed) try s.join();
            s.ns_join += nowNs() - t0;
            s.clock.release();
            if (keys.len == 0) return error.NoExperts;
            try s.clock.protect(keys);
            errdefer s.clock.release();
            s.demand_keys += keys.len;
            s.unique_demand_keys += s.clock.current_count;
            std.mem.sort(usize, s.clock.current[0..s.clock.current_count], {}, std.sort.asc(usize));
            for (s.clock.current[0..s.clock.current_count]) |key| s.reserve(key) catch |err| {
                for (s.jobs[0..s.job_count]) |job| try s.clock.abort(job.ticket);
                s.job_count = 0;
                return err;
            };
            s.demand_misses += s.job_count;
            const t1 = nowNs();
            s.execute();
            s.ns_read += nowNs() - t1;
            try s.finishDemand();
            for (s.clock.current[0..s.clock.current_count]) |key| if (try s.clock.resident(key) == null) return error.ExpertNotReady;
        }

        /// Capacity pressure drops predictions, never demand. Input IDs are copied into owned read tickets.
        pub fn forecast(s: *Self, keys: []const usize) !void {
            for (keys) |key| if (key >= s.experts.len) return error.InvalidExpert;
            try s.stopAhead();
            if (s.readingAhead()) return; // the last forecast's read is still under way: the disk has enough to do
            try s.join();
            var count: usize = 0;
            for (keys) |key| {
                const ticket = s.clock.reserve(key, true) catch |err| switch (err) {
                    error.NoEvictableSlot => break,
                    else => return err,
                } orelse continue;
                s.ahead[count] = .{ .ticket = ticket };
                count += 1;
                if (count == s.forecast_limit) break;
            }
            if (count == 0) return;
            s.forecast_misses += count;
            s.ahead_count = count;
            s.ahead_taken = 0;
            s.ahead_settled = 0;
            s.next.store(0, .release);
            s.finished.store(0, .release);
            s.stopped = false;
            if (s.worker == null) s.worker = std.Thread.spawn(.{ .stack_size = worker_stack_bytes }, work, .{s}) catch |err| {
                for (s.ahead[0..count]) |job| try s.clock.giveBack(job.ticket);
                s.stopped = true;
                s.ahead_count = 0;
                return err;
            };
            if (comptime @hasDecl(Decls, "aheadIssued")) s.ahead_source.aheadIssued();
            s.active = true;
            if (comptime park.supported) s.park.start();
        }
    };
}
