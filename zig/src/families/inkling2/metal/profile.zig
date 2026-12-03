//! Opt-in decode GPU stage and per-visit timings; disabled scopes keep the caller's encoder.
const builtin = @import("builtin");
const std = @import("std");
const mtl = @import("metal");

pub const Stage = enum { embedding, conv, attention, mlp, router, norm, head, sampling, cache };
pub const Host = enum { read, sampling };
pub const Visit = struct { conv: f64 = 0, attention: f64 = 0, mlp: f64 = 0, router: f64 = 0 };
pub const max_visits = 48;
pub const report_every = 64;
pub fn now() f64 {
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

pub const Profiler = For(mtl);

pub fn For(comptime Mtl: type) type {
    return struct {
        const Self = @This();
        pub const Scope = struct {
            encoder: Mtl.ComputeEncoder,
            buffer: ?Mtl.CommandBuffer = null,
            trace: ?*Self = null,
            stage: Stage = .embedding,
            visit: usize = 0,
            closed: bool = false,

            pub fn cancel(s: *Scope) void {
                if (s.buffer != null and !s.closed) {
                    s.encoder.end();
                    s.closed = true;
                }
            }

            pub fn end(s: *Scope) !void {
                const cb = s.buffer orelse return;
                s.encoder.end();
                s.closed = true;
                cb.commit();
                cb.wait();
                const p = s.trace.?;
                p.commits += 1;
                p.waits += 1;
                p.record(s.stage, s.visit, cb.gpuSeconds() * 1e3);
                if (cb.failure() != null) return error.Inkling2ProfileGpuFailure;
            }
        };

        queue: Mtl.Queue,
        gpu_ms: [std.enums.values(Stage).len]f64 = @splat(0),
        host_ms: [std.enums.values(Host).len]f64 = @splat(0),
        visits: [max_visits]Visit = @splat(.{}),
        visit_count: usize = 0,
        steps: u64 = 0,
        wall_ms: f64 = 0,
        every: u64 = report_every,
        logging: bool = true,

        commits: u64 = 0,
        waits: u64 = 0,
        host_reads: u64 = 0,

        pub fn begin(p: *Self, encoder: Mtl.ComputeEncoder, stage: Stage, visit: usize) Scope {
            _ = encoder;
            const cb = p.queue.commandBuffer();
            return .{ .encoder = cb.compute(.serial), .buffer = cb, .trace = p, .stage = stage, .visit = visit };
        }

        pub fn record(p: *Self, stage: Stage, visit: usize, ms: f64) void {
            p.gpu_ms[@backingInt(stage)] += ms;
            if (visit >= max_visits) return;
            const v = &p.visits[visit];
            switch (stage) {
                .conv => v.conv += ms,
                .attention => v.attention += ms,
                .mlp => v.mlp += ms,
                .router => v.router += ms,
                else => {},
            }
        }

        pub fn host(p: *Self, kind: Host, ms: f64) void {
            p.host_ms[@backingInt(kind)] += ms;
            if (kind == .read) p.host_reads += 1;
        }
        pub fn noteRead(p: *Self) void {
            p.host_reads += 1;
        }

        pub fn completed(p: *Self, stage: Stage, visit: usize, ms: f64) void {
            p.commits += 1;
            p.waits += 1;
            p.record(stage, visit, ms);
        }

        /// Returns whether this completed decode step crossed a report boundary.
        pub fn step(p: *Self, ms: f64) bool {
            p.steps += 1;
            p.wall_ms += ms;
            if (p.every == 0 or p.steps % p.every != 0) return false;
            if (p.logging) p.report();
            return true;
        }

        pub fn reportRest(p: *const Self) void {
            if (p.steps != 0 and (p.every == 0 or p.steps % p.every != 0)) p.report();
        }

        /// One cumulative line; all timings are milliseconds per completed decode step.
        pub fn render(p: *const Self, buf: []u8) []const u8 {
            if (p.steps == 0) return "";
            var w = std.Io.Writer.fixed(buf);
            const n: f64 = @floatFromInt(p.steps);
            var gpu_ms: f64 = 0;
            for (p.gpu_ms) |ms| gpu_ms += ms;
            w.print("inkling2 prof steps={d} wall_ms={d:.3} gpu_ms={d:.3} commits={d:.3} waits={d:.3} host_reads={d:.3}", .{ p.steps, p.wall_ms / n, gpu_ms / n, @as(f64, @floatFromInt(p.commits)) / n, @as(f64, @floatFromInt(p.waits)) / n, @as(f64, @floatFromInt(p.host_reads)) / n }) catch return w.buffered();
            for (std.enums.values(Stage)) |stage| w.print(" {s}_ms={d:.3}", .{ @tagName(stage), p.gpu_ms[@backingInt(stage)] / n }) catch return w.buffered();
            for (std.enums.values(Host)) |kind| w.print(" host_{s}_ms={d:.3}", .{ @tagName(kind), p.host_ms[@backingInt(kind)] / n }) catch return w.buffered();
            for (p.visits[0..@min(p.visit_count, max_visits)], 0..) |v, i| {
                w.print(" v{d}=conv:{d:.3},attn:{d:.3},mlp:{d:.3},router:{d:.3}", .{ i, v.conv / n, v.attention / n, v.mlp / n, v.router / n }) catch return w.buffered();
            }
            return w.buffered();
        }

        pub fn report(p: *const Self) void {
            var line: [16384]u8 = undefined;
            const text = p.render(&line);
            if (text.len != 0) std.log.info("{s}", .{text});
        }
    };
}

pub fn begin(trace: ?*Profiler, encoder: mtl.ComputeEncoder, stage: Stage, visit: usize) Profiler.Scope {
    return if (trace) |p| p.begin(encoder, stage, visit) else .{ .encoder = encoder };
}

pub fn transition(trace: ?*Profiler, scope: *Profiler.Scope, encoder: *mtl.ComputeEncoder, stage: Stage, visit: usize) !void {
    try scope.end();
    scope.* = begin(trace, encoder.*, stage, visit);
    encoder.* = scope.encoder;
}

const Fake = struct {
    pub var commits: usize = 0;
    pub var waits: usize = 0;
    pub var ends: usize = 0;
    pub const Queue = struct {
        pub fn commandBuffer(_: Queue) CommandBuffer {
            return .{};
        }
    };
    pub const CommandBuffer = struct {
        pub fn compute(_: CommandBuffer, _: anytype) ComputeEncoder {
            return .{};
        }
        pub fn commit(_: CommandBuffer) void {
            commits += 1;
        }
        pub fn wait(_: CommandBuffer) void {
            waits += 1;
        }
        pub fn failure(_: CommandBuffer) ?[]const u8 {
            return null;
        }
        pub fn gpuSeconds(_: CommandBuffer) f64 {
            return 0.25;
        }
    };
    pub const ComputeEncoder = struct {
        pub fn end(_: ComputeEncoder) void {
            ends += 1;
        }
    };
};

test "Inkling profile: disabled scopes keep one uncommitted caller encoder" {
    Fake.commits = 0;
    Fake.waits = 0;
    Fake.ends = 0;
    var scope = begin(null, undefined, .conv, 0);
    try scope.end();
    scope.cancel();
    try std.testing.expectEqual(@as(usize, 0), Fake.commits);
    try std.testing.expectEqual(@as(usize, 0), Fake.waits);
    try std.testing.expectEqual(@as(usize, 0), Fake.ends);
}

test "Inkling profile: enabled scopes attribute GPU time to a stage and visit" {
    const Recording = For(Fake);
    Fake.commits = 0;
    Fake.waits = 0;
    Fake.ends = 0;
    var p = Recording{ .queue = .{}, .every = 0 };
    var scope = p.begin(undefined, .router, 7);
    try scope.end();
    try std.testing.expectEqual(@as(usize, 1), Fake.commits);
    try std.testing.expectEqual(@as(usize, 1), Fake.waits);
    try std.testing.expectEqual(@as(usize, 1), Fake.ends);
    try std.testing.expectEqual(@as(u64, 1), p.commits);
    try std.testing.expectEqual(@as(u64, 1), p.waits);
    try std.testing.expectEqual(@as(f64, 250), p.gpu_ms[@backingInt(Stage.router)]);
    try std.testing.expectEqual(@as(f64, 250), p.visits[7].router);
}

test "Inkling profile: step 64 renders all stages and 48 visits in one line" {
    const Recording = For(Fake);
    var p = Recording{ .queue = .{}, .logging = false };
    p.visit_count = max_visits;
    for (0..max_visits) |i| p.record(.attention, i, 1);
    p.record(.embedding, 0, 2);
    p.host(.read, 3);
    p.host(.sampling, 4);
    for (1..65) |i| try std.testing.expectEqual(i == 64, p.step(10));
    var buf: [16384]u8 = undefined;
    const line = p.render(&buf);
    try std.testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
    for ([_][]const u8{ "steps=64", "wall_ms=10.000", "gpu_ms=0.781", "commits=0.000", "waits=0.000", "host_reads=0.016", "embedding_ms=0.031", "attention_ms=0.750", "host_read_ms=0.047", "host_sampling_ms=0.063", "v0=conv:0.000,attn:0.016,mlp:0.000,router:0.000", "v47=conv:0.000,attn:0.016,mlp:0.000,router:0.000" }) |part| {
        try std.testing.expect(std.mem.indexOf(u8, line, part) != null);
    }
}
