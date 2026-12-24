//! Boot phase times in fixed static storage, never the heap; off, a hook is one atomic load and reads no clock.
const std = @import("std");

/// A cold start's phases, in the order a plain start reaches them; first_token comes after ready.
pub const Phase = enum { cli_parse, model_probe, weights_map, tokenizer_init, gpu_pipeline_compile, kv_pool_alloc, server_bind, first_token };
pub const Event = enum { ready, first_token };
pub const Timings = std.EnumArray(Phase, Timing);
pub const schema = 1;

/// Room for either form of any report, every number at its widest.
pub const max_bytes = 2048;

/// One phase's spans as a union: a moment inside nested, repeated or parallel spans counts once.
pub const Timing = struct {
    start_ns: u64 = 0, // the first span's start; every time counts from main's entry
    end_ns: u64 = 0,
    busy_ns: u64 = 0, // wall time with at least one span open
    calls: u32 = 0,
    open: u32 = 0, // spans not ended yet
    since_ns: u64 = 0, // when `open` last left 0

    fn begin(t: *Timing, at: u64) void {
        if (t.calls == 0) t.start_ns = at;
        if (t.open == 0) t.since_ns = at;
        t.calls +|= 1;
        t.open += 1;
    }

    fn end(t: *Timing, at: u64) void {
        t.open -= 1;
        t.end_ns = @max(t.end_ns, at);
        if (t.open == 0) t.busy_ns += at -| t.since_ns;
    }

    /// The phase as of `at`: a span still open counts up to there and stays marked open.
    fn asOf(t: Timing, at: u64) Timing {
        var out = t;
        if (t.open == 0) return out;
        out.busy_ns += at -| t.since_ns;
        out.end_ns = @max(t.end_ns, at);
        return out;
    }
};

/// The arithmetic alone, with every time passed in: no clock, lock or global.
pub const Recorder = struct {
    phases: Timings = .initFill(.{}),
    any: Timing = .{}, // every phase as one, so time outside all of them shows

    pub fn begin(r: *Recorder, p: Phase, at: u64) void {
        r.phases.getPtr(p).begin(at);
        r.any.begin(at);
    }

    pub fn end(r: *Recorder, p: Phase, at: u64) void {
        r.phases.getPtr(p).end(at);
        r.any.end(at);
    }

    pub fn ready(r: *const Recorder, at: u64) Report {
        var out: Report = .{ .event = .ready, .ready_ns = at, .unattributed_ns = at -| r.any.asOf(at).busy_ns, .phases = r.phases };
        for (&out.phases.values) |*t| t.* = t.asOf(at);
        return out;
    }
};

pub const Report = struct {
    event: Event,
    ready_ns: u64, // main's entry to accepting connections
    unattributed_ns: u64, // the part of ready_ns outside every phase
    phases: Timings,

    /// One line in milliseconds. Phases overlap, so they need not add up; "other" is the time outside all of them.
    pub fn line(r: Report, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (r.event == .first_token) {
            const t = r.phases.get(.first_token);
            return w.print("boot first_token {d:.3} ms (request at {d:.3} ms, token at {d:.3} ms)", .{ ms(t.busy_ns), ms(t.start_ns), ms(t.end_ns) });
        }
        try w.print("boot {d:.3} ms:", .{ms(r.ready_ns)});
        for (std.enums.values(Phase)) |p| {
            const t = r.phases.get(p);
            if (t.calls == 0) continue;
            try w.print(" {t} {d:.3}", .{ p, ms(t.busy_ns) });
            if (t.calls > 1) try w.print(" x{d}", .{t.calls});
            if (t.open > 0) try w.writeAll(" (still open)");
            try w.writeByte(',');
        }
        try w.print(" other {d:.3}", .{ms(r.unattributed_ns)});
    }

    /// One JSON object in nanoseconds; a phase that never ran is null.
    pub fn json(r: Report, w: *std.Io.Writer, port: ?u16) std.Io.Writer.Error!void {
        try w.print("{{\"schema\":{d},\"event\":\"{t}\",\"port\":", .{ schema, r.event });
        if (port) |n| try w.print("{d}", .{n}) else try w.writeAll("null");
        try w.print(",\"ready_ns\":{d},\"unattributed_ns\":{d},\"phases\":{{", .{ r.ready_ns, r.unattributed_ns });
        for (std.enums.values(Phase), 0..) |p, i| {
            const t = r.phases.get(p);
            if (i > 0) try w.writeByte(',');
            try w.print("\"{t}\":", .{p});
            if (t.calls == 0) {
                try w.writeAll("null");
                continue;
            }
            try w.print("{{\"start_ns\":{d},\"end_ns\":{d},\"busy_ns\":{d},\"calls\":{d},\"open\":{d}}}", .{ t.start_ns, t.end_ns, t.busy_ns, t.calls, t.open });
        }
        try w.writeAll("}}");
    }
};

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

const Stage = enum(u8) { off, boot, serving }; // serving: ready is reported and the first token is awaited
var stage: std.atomic.Value(Stage) = .init(.off);
var io: std.Io = undefined;
var origin: i96 = 0;
var lock: std.Io.Mutex = .init;
var recorder: Recorder = .{};
var booted: Report = undefined;

/// Starts recording. `entry` is main's first clock reading, and the time from it to this call is cli_parse.
pub fn enable(clock: std.Io, entry: i96) void {
    io = clock;
    origin = entry;
    recorder = .{};
    recorder.begin(.cli_parse, 0);
    recorder.end(.cli_parse, now());
    stage.store(.boot, .release);
}

pub fn disable() void {
    stage.store(.off, .release);
}

pub const Span = struct {
    phase: ?Phase = null,

    pub fn end(s: Span) void {
        const p = s.phase orelse return;
        lock.lockUncancelable(io);
        defer lock.unlock(io);
        if (stage.load(.monotonic) == .boot) recorder.end(p, now()); // after ready the report has counted it already
    }
};

/// Opens a span of `p`, closed by its `end`. Work after ready is not boot work, so it opens nothing.
pub fn span(p: Phase) Span {
    if (stage.load(.acquire) != .boot) return .{};
    lock.lockUncancelable(io);
    defer lock.unlock(io);
    if (stage.load(.monotonic) != .boot) return .{};
    recorder.begin(p, now());
    return .{ .phase = p };
}

/// The boot report, once, when the server accepts connections; null when off or already taken.
pub fn ready() ?Report {
    if (stage.load(.acquire) != .boot) return null;
    lock.lockUncancelable(io);
    defer lock.unlock(io);
    if (stage.load(.monotonic) != .boot) return null;
    booted = recorder.ready(now());
    stage.store(if (booted.phases.get(.first_token).calls > 0) .off else .serving, .release);
    return booted;
}

/// The report with the first reply token any request got, once; both times are readings of the awake clock.
pub fn firstToken(received: i96, landed: i96) ?Report {
    if (stage.load(.acquire) == .off) return null;
    lock.lockUncancelable(io);
    defer lock.unlock(io);
    const reached = stage.load(.monotonic);
    const t = recorder.phases.getPtr(.first_token);
    if (reached == .off or t.calls > 0) return null;
    t.begin(sinceEntry(received));
    t.end(sinceEntry(landed));
    if (reached == .boot) return null; // it beat the ready report, which carries it
    booted.event = .first_token;
    booted.phases.set(.first_token, t.*);
    stage.store(.off, .release);
    return booted;
}

fn now() u64 {
    return sinceEntry(std.Io.Clock.awake.now(io).toNanoseconds());
}

fn sinceEntry(at: i96) u64 {
    return @intCast(std.math.clamp(at - origin, 0, std.math.maxInt(u64)));
}

const testing = std.testing;

test "boot profile: off, no hook needs a clock and nothing is reported" {
    disable();
    io = undefined;
    span(.weights_map).end();
    try testing.expect(ready() == null);
    try testing.expect(firstToken(1, 2) == null);
}

test "boot profile: nested and parallel spans of a phase count each moment once" {
    var r: Recorder = .{};
    r.begin(.gpu_pipeline_compile, 10);
    r.begin(.gpu_pipeline_compile, 15);
    r.end(.gpu_pipeline_compile, 20);
    r.end(.gpu_pipeline_compile, 40);
    r.begin(.gpu_pipeline_compile, 100);
    r.end(.gpu_pipeline_compile, 130);
    const t = r.ready(200).phases.get(.gpu_pipeline_compile);
    try testing.expectEqual(@as(u64, 10), t.start_ns);
    try testing.expectEqual(@as(u64, 130), t.end_ns);
    try testing.expectEqual(@as(u64, 60), t.busy_ns);
    try testing.expectEqual(@as(u32, 3), t.calls);
}

test "boot profile: time outside every phase is reported, and overlapping phases do not hide it" {
    var r: Recorder = .{};
    r.begin(.cli_parse, 0);
    r.end(.cli_parse, 10);
    r.begin(.tokenizer_init, 10);
    r.begin(.weights_map, 30);
    r.end(.tokenizer_init, 50);
    r.end(.weights_map, 90);
    const got = r.ready(200);
    try testing.expectEqual(@as(u64, 200), got.ready_ns);
    try testing.expectEqual(@as(u64, 110), got.unattributed_ns);
    try testing.expectEqual(@as(u32, 0), got.phases.get(.kv_pool_alloc).calls);
}

test "boot profile: a span still open at ready counts up to it and says so" {
    var r: Recorder = .{};
    r.begin(.gpu_pipeline_compile, 40);
    const got = r.ready(100);
    const t = got.phases.get(.gpu_pipeline_compile);
    try testing.expectEqual(@as(u64, 60), t.busy_ns);
    try testing.expectEqual(@as(u32, 1), t.open);
    var buf: [max_bytes]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try got.line(&w);
    try testing.expectEqualStrings("boot 0.000 ms: gpu_pipeline_compile 0.000 (still open), other 0.000", w.buffered());
}

test "boot profile: ready and the first token are each reported once, and later spans change neither" {
    const clock = testing.io;
    const entry = std.Io.Clock.awake.now(clock).toNanoseconds();
    enable(clock, entry);
    defer disable();
    const late = span(.weights_map);
    const first = ready().?;
    try testing.expectEqual(Event.ready, first.event);
    try testing.expectEqual(@as(u32, 1), first.phases.get(.cli_parse).calls);
    try testing.expectEqual(@as(u32, 1), first.phases.get(.weights_map).open);
    try testing.expect(ready() == null);
    late.end();
    span(.kv_pool_alloc).end();
    const token = firstToken(entry + 500, entry + 900).?;
    try testing.expectEqual(Event.first_token, token.event);
    try testing.expectEqual(@as(u64, 400), token.phases.get(.first_token).busy_ns);
    try testing.expectEqual(first.ready_ns, token.ready_ns);
    try testing.expectEqual(first.phases.get(.weights_map).busy_ns, token.phases.get(.weights_map).busy_ns);
    try testing.expectEqual(@as(u32, 0), token.phases.get(.kv_pool_alloc).calls);
    try testing.expect(firstToken(entry + 1000, entry + 1100) == null);
}

test "boot profile: a token that beats the ready report is carried by it" {
    const clock = testing.io;
    const entry = std.Io.Clock.awake.now(clock).toNanoseconds();
    enable(clock, entry);
    defer disable();
    try testing.expect(firstToken(entry + 5, entry + 25) == null);
    try testing.expect(firstToken(entry + 6, entry + 7) == null);
    try testing.expectEqual(@as(u64, 20), ready().?.phases.get(.first_token).busy_ns);
    try testing.expect(firstToken(entry + 30, entry + 40) == null);
}

test "boot profile: spans from several threads keep every call within the wall time" {
    const clock = testing.io;
    enable(clock, std.Io.Clock.awake.now(clock).toNanoseconds());
    defer disable();
    const Work = struct {
        fn run() void {
            for (0..100) |_| span(.gpu_pipeline_compile).end();
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Work.run, .{});
    for (threads) |t| t.join();
    const got = ready().?;
    const t = got.phases.get(.gpu_pipeline_compile);
    try testing.expectEqual(@as(u32, 400), t.calls);
    try testing.expectEqual(@as(u32, 0), t.open);
    try testing.expect(t.busy_ns <= t.end_ns - t.start_ns);
    try testing.expect(got.unattributed_ns <= got.ready_ns);
}

test "boot profile: the line names only the phases that ran, with a count past one" {
    var r: Recorder = .{};
    r.begin(.cli_parse, 0);
    r.end(.cli_parse, 1_250_000);
    for (0..3) |i| {
        r.begin(.weights_map, 2_000_000 + i * 1_000_000);
        r.end(.weights_map, 2_500_000 + i * 1_000_000);
    }
    var got = r.ready(5_000_000);
    var buf: [max_bytes]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try got.line(&w);
    try testing.expectEqualStrings("boot 5.000 ms: cli_parse 1.250, weights_map 1.500 x3, other 2.250", w.buffered());
    got.event = .first_token;
    got.phases.set(.first_token, .{ .start_ns = 7_000_000, .end_ns = 19_500_000, .busy_ns = 12_500_000, .calls = 1 });
    w = .fixed(&buf);
    try got.line(&w);
    try testing.expectEqualStrings("boot first_token 12.500 ms (request at 7.000 ms, token at 19.500 ms)", w.buffered());
}

test "boot profile: the record is one line of JSON with null for a phase that never ran" {
    var r: Recorder = .{};
    r.begin(.server_bind, 10);
    r.end(.server_bind, 30);
    var buf: [max_bytes]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try r.ready(100).json(&w, 8080);
    try testing.expect(std.mem.indexOfScalar(u8, w.buffered(), '\n') == null);
    const doc = try std.json.parseFromSlice(std.json.Value, testing.allocator, w.buffered(), .{});
    defer doc.deinit();
    const top = doc.value.object;
    try testing.expectEqual(@as(i64, schema), top.get("schema").?.integer);
    try testing.expectEqualStrings("ready", top.get("event").?.string);
    try testing.expectEqual(@as(i64, 8080), top.get("port").?.integer);
    try testing.expectEqual(@as(i64, 80), top.get("unattributed_ns").?.integer);
    const phases = top.get("phases").?.object;
    try testing.expectEqual(std.enums.values(Phase).len, phases.count());
    try testing.expectEqual(@as(i64, 20), phases.get("server_bind").?.object.get("busy_ns").?.integer);
    try testing.expect(phases.get("weights_map").? == .null);
}

test "boot profile: both forms fit max_bytes with every number at its widest" {
    const most = std.math.maxInt(u64);
    const count = std.math.maxInt(u32);
    var got: Report = .{ .event = .ready, .ready_ns = most, .unattributed_ns = most, .phases = .initFill(.{ .start_ns = most, .end_ns = most, .busy_ns = most, .calls = count, .open = count }) };
    var buf: [max_bytes]u8 = undefined;
    for ([_]Event{ .ready, .first_token }) |event| {
        got.event = event;
        var w: std.Io.Writer = .fixed(&buf);
        try got.line(&w);
        w = .fixed(&buf);
        try got.json(&w, std.math.maxInt(u16));
    }
}
