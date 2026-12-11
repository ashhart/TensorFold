//! TF_QWEN4_GPU_STAGES=1 (2: also a line per forward; 3: by kernel).
const std = @import("std");
const sys = @import("sys");

pub const Stage = enum { other, ple, mixer, router, attention, gdn, dense, shared, ahead, early, late, head };
const stages = std.enums.values(Stage);
const places = 12;
const cap = 2040; // passes sampled between two drains: two 8-byte samples each, in a 32 KiB sample buffer
const max_forwards = 4096;

/// What lay between a pass and the one before it: only the change of pass.
pub const Cut = enum(u8) { pass, route, ahead, early, gate, token };
const cuts = std.enums.values(Cut);
/// One idle: the record it falls in, its kind, its seconds and the GPU seconds of the pass after it.
const Gap = struct { record: u16, cut: Cut, idle: f32, next: f32 };
const max_gaps = 1 << 18;
var gaps: []Gap = &.{};
var gap_count: usize = 0;
var pending: Cut = .pass;

/// The session ended a command buffer, or encoded a wait, for `c`: the next pass's idle is of that kind.
pub fn cut(c: Cut) void {
    if (on and @backingInt(c) > @backingInt(pending)) pending = c;
}

pub var on: bool = false;
var detail: bool = false;
var kernels: bool = false;
var want: Stage = .other;
/// The place of the next dispatch in its stage's run (level 3).
var place: usize = 0;
var rows: usize = 0;
var forwards: u32 = 0;

/// One drained stretch of work: normally one forward.
const Record = struct {
    rows: u32 = 0,
    forwards: u32 = 0,
    buffers: u32 = 0,
    blits: u32 = 0,
    passes: u32 = 0,
    forced: u32 = 0,
    /// Passes without samples (the sample buffer was full, or the queue is not a plain one) or with unusable ones.
    unsampled: u32 = 0,
    seconds: [stages.len]f32 = @splat(0),
    count: [stages.len]u16 = @splat(0),
    dispatches: [stages.len]u16 = @splat(0),
    /// Level 3: seconds and dispatches by stage and place.
    kernel: [stages.len * places]f32 = @splat(0),
    kernel_dispatches: [stages.len * places]u16 = @splat(0),
    /// The idle before the record's passes by kind: seconds and count.
    idle: [cuts.len]f32 = @splat(0),
    idle_n: [cuts.len]u16 = @splat(0),
};
var records: []Record = &.{};
var recorded: usize = 0;
var printed = false;

fn spot(s: Stage, p: usize) usize {
    return @as(usize, @backingInt(s)) * places + p;
}

/// The stage of the work encoded from now on.
pub fn at(s: Stage) void {
    if (s != want) place = 0;
    want = s;
}

/// A forward of `n` rows begins.
pub fn forward(n: usize) void {
    rows = n;
    forwards += 1;
}

fn us(x: f64) i64 {
    return @intFromFloat(@round(x * 1e6));
}

/// TF_QWEN4_HEAD_REPEAT=n (measuring only, at most 8).
pub fn headRepeat() usize {
    return (sys.environment.read(usize, "TF_QWEN4_HEAD_REPEAT", 0) catch 0);
}

fn line(i: usize, r: Record) void {
    std.debug.print("QWEN4_GPU_STAGES n={d} rows={d} forwards={d} buffers={d} passes={d} forced={d} blits={d} unsampled={d}", .{ i, r.rows, r.forwards, r.buffers, r.passes, r.forced, r.blits, r.unsampled });
    var sum: f64 = 0;
    for (stages, r.seconds, r.count, r.dispatches) |s, v, c, d| {
        sum += v;
        if (c != 0) std.debug.print(" {s}_us={d}/{d}/{d}", .{ @tagName(s), us(v), c, d });
    }
    std.debug.print(" sum_us={d}\n", .{us(sum)});
}

fn spread(values: []f64) [3]f64 {
    if (values.len == 0) return .{ 0, 0, 0 };
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    var sum: f64 = 0;
    for (values) |v| sum += v;
    return .{ sum / @as(f64, @floatFromInt(values.len)), values[values.len / 2], values[@min(values.len - 1, values.len * 9 / 10)] };
}

const Get = union(enum) { total, buffers, passes, forced, blits, seconds: usize, count: usize, dispatches: usize, kernel: usize, kernel_dispatches: usize, idle: usize, idle_n: usize };

fn value(r: Record, g: Get) f64 {
    switch (g) {
        .total => {
            var sum: f64 = 0;
            for (r.seconds) |v| sum += v;
            return sum;
        },
        .buffers => return @floatFromInt(r.buffers),
        .passes => return @floatFromInt(r.passes),
        .forced => return @floatFromInt(r.forced),
        .blits => return @floatFromInt(r.blits),
        .seconds => |i| return r.seconds[i],
        .count => |i| return @floatFromInt(r.count[i]),
        .dispatches => |i| return @floatFromInt(r.dispatches[i]),
        .kernel => |i| return r.kernel[i],
        .kernel_dispatches => |i| return @floatFromInt(r.kernel_dispatches[i]),
        .idle => |i| return r.idle[i],
        .idle_n => |i| return @floatFromInt(r.idle_n[i]),
    }
}

/// TF_QWEN4_GPU_STAGES_ROWS (default 1).
fn summaryRows() usize {
    const S = struct {
        var value: ?usize = null;
    };
    if (S.value == null) S.value = (sys.environment.read(usize, "TF_QWEN4_GPU_STAGES_ROWS", 1) catch 1);
    return S.value.?;
}

fn decodeToken(r: Record) bool {
    return r.rows == summaryRows() and r.forwards == 1 and r.unsampled == 0;
}

/// The summary's gap lines over the decode tokens `over` takes.
fn gapLines(values: []f64) void {
    const each = std.heap.page_allocator.alloc(f64, @max(gap_count, 1)) catch return;
    defer std.heap.page_allocator.free(each);
    const next = std.heap.page_allocator.alloc(f64, @max(gap_count, 1)) catch return;
    defer std.heap.page_allocator.free(next);
    var first: usize = 0;
    while (first < recorded and !decodeToken(records[first])) first += 1;
    for (cuts, 0..) |c, ci| {
        const count = over(values, .{ .idle_n = ci }).v;
        const sum = over(values, .{ .idle = ci }).v;
        if (count[0] == 0) continue;
        var n: usize = 0;
        for (gaps[0..gap_count]) |g| if (g.cut == c and g.record != first and decodeToken(records[g.record])) {
            each[n] = g.idle;
            n += 1;
        };
        const e = spread(each[0..n]);
        std.debug.print("QWEN4_GPU_STAGES_SUMMARY gap after={s} per_token n={d:.1} idle_us median={d} p90={d} each n={d} idle_us median={d} p90={d} most={d} next_pass_us", .{ @tagName(c), count[0], us(sum[1]), us(sum[2]), n, us(e[1]), us(e[2]), us(if (n > 0) each[n - 1] else 0) });
        for ([_][2]f32{ .{ 0, 100e-6 }, .{ 100e-6, 1e-3 }, .{ 1e-3, std.math.inf(f32) } }, [_][]const u8{ "idle_lt_100us", "idle_lt_1ms", "idle_ge_1ms" }) |range, name| {
            var m: usize = 0;
            for (gaps[0..gap_count]) |g| if (g.cut == c and g.record != first and decodeToken(records[g.record]) and g.idle >= range[0] and g.idle < range[1]) {
                next[m] = g.next;
                m += 1;
            };
            std.debug.print(" {s}={d}/{d}", .{ name, us(spread(next[0..m])[1]), m });
        }
        std.debug.print("\n", .{});
    }
}

/// `g` of every decode token (one forward of one row, every pass sampled) but the first: mean, median, p90.
fn over(values: []f64, g: Get) struct { n: usize, v: [3]f64 } {
    var n: usize = 0;
    var first = true;
    for (records[0..recorded]) |r| {
        if (!decodeToken(r)) continue;
        if (!first) {
            values[n] = value(r, g);
            n += 1;
        }
        first = false;
    }
    return .{ .n = n, .v = spread(values[0..n]) };
}

/// The run's summary over the decode tokens, once.
pub fn summary() void {
    if (!on or printed) return;
    printed = true;
    const values = std.heap.page_allocator.alloc(f64, @max(recorded, 1)) catch return;
    defer std.heap.page_allocator.free(values);
    const all = over(values, .total);
    std.debug.print("QWEN4_GPU_STAGES_SUMMARY tokens={d} drains={d} sum_us mean={d} median={d} p90={d}\n", .{ all.n, recorded, us(all.v[0]), us(all.v[1]), us(all.v[2]) });
    if (all.n == 0) return;
    for ([_]Get{ .buffers, .passes, .forced, .blits }) |g| {
        const x = over(values, g).v;
        std.debug.print("QWEN4_GPU_STAGES_SUMMARY per_token {s} mean={d:.1} median={d:.0} p90={d:.0}\n", .{ @tagName(g), x[0], x[1], x[2] });
    }
    for (stages, 0..) |s, i| {
        const c = over(values, .{ .count = i }).v;
        const d = over(values, .{ .dispatches = i }).v;
        const x = over(values, .{ .seconds = i }).v;
        if (c[0] == 0) continue;
        std.debug.print("QWEN4_GPU_STAGES_SUMMARY per_token {s}_us mean={d} median={d} p90={d} passes={d:.1} dispatches={d:.1} share={d:.1}%\n", .{ @tagName(s), us(x[0]), us(x[1]), us(x[2]), c[0], d[0], if (all.v[0] > 0) 100 * x[0] / all.v[0] else 0 });
    }
    gapLines(values);
    if (!kernels) return;
    for (0..stages.len * places) |i| {
        const d = over(values, .{ .kernel_dispatches = i }).v;
        const x = over(values, .{ .kernel = i }).v;
        if (d[0] == 0) continue;
        std.debug.print("QWEN4_GPU_STAGES_SUMMARY per_token {s}.{d}_us mean={d} median={d} p90={d} dispatches={d:.1} us_each={d:.1} share={d:.1}%\n", .{ @tagName(stages[i / places]), i % places, us(x[0]), us(x[1]), us(x[2]), d[0], x[1] * 1e6 / d[0], if (all.v[0] > 0) 100 * x[0] / all.v[0] else 0 });
    }
}

/// The Metal side: the sample buffer, the pass descriptor and the command session's two hooks.
pub fn Metal(comptime M: type) type {
    return struct {
        const C = M.counters;
        const Session = M.CommandSession;
        var session: ?*Session = null;
        var device: ?M.Device = null;
        var samples: ?C.SampleBuffer = null;
        var pass: ?C.ComputePass = null;
        var base: C.ClockSample = .{};
        var tags: [cap]Stage = undefined;
        var spots: [cap]u8 = undefined;
        var kinds: [cap]Cut = undefined;
        /// The GPU clock at the end of the last pass resolved (0: none).
        var last_end: u64 = 0;
        var used: usize = 0;
        var open_stage: Stage = .other;
        var open_place: usize = 0;
        /// Dispatches in the open pass.
        var filled: u64 = 0;
        var now: Record = .{};
        var seen: struct { commits: u64 = 0, blits: u64 = 0, dispatched: u64 = 0 } = .{};
        const counted = @hasDecl(M.ComputeEncoder, "dispatched");

        /// The dispatches encoded since the last call belong to the pass that was open.
        fn credit() void {
            if (comptime !counted) return;
            const n = M.ComputeEncoder.dispatched;
            now.dispatches[@backingInt(open_stage)] +%= @truncate(n -% seen.dispatched);
            if (kernels) now.kernel_dispatches[spot(open_stage, open_place)] +%= @truncate(n -% seen.dispatched);
            filled += n -% seen.dispatched;
            seen.dispatched = n;
        }

        /// Reads the switch and hooks the session; says once why not when the device cannot do it.
        pub fn init(s: *Session, dev: M.Device) void {
            const level = (sys.environment.read(u32, "TF_QWEN4_GPU_STAGES", 0) catch 0);
            if (level == 0 or on) return;
            const cb = C.query(dev);
            if (cb.mode() == .unsupported) return std.debug.print("QWEN4_GPU_STAGES off: timestamp_set={d} timestamp_counter={d} clock_calibration={d} stage_boundary={d} dispatch_boundary={d}\n", .{ @intFromBool(cb.timestamp_set), @intFromBool(cb.timestamp_counter), @intFromBool(cb.clock_calibration), @intFromBool(cb.stage_boundary), @intFromBool(cb.dispatch_boundary) });
            samples = C.SampleBuffer.init(dev, 2 * cap) catch |err| return std.debug.print("QWEN4_GPU_STAGES off: sample buffer of {d} samples: {s}\n", .{ 2 * cap, @errorName(err) });
            pass = C.ComputePass.init() catch |err| {
                samples.?.deinit();
                samples = null;
                return std.debug.print("QWEN4_GPU_STAGES off: pass descriptor: {s}\n", .{@errorName(err)});
            };
            records = std.heap.page_allocator.alloc(Record, max_forwards) catch &.{};
            gaps = std.heap.page_allocator.alloc(Gap, max_gaps) catch &.{};
            base = C.sampleClocks(dev);
            device = dev;
            session = s;
            seen = .{ .commits = s.commits, .blits = s.blits, .dispatched = if (comptime counted) M.ComputeEncoder.dispatched else 0 };
            detail = level == 2;
            kernels = level >= 3;
            on = true;
            s.stage = .{ .open = &open, .drained = &drained };
            std.debug.print("QWEN4_GPU_STAGES on: a timestamp at each compute pass's start and end, {d} passes between drains; stage_boundary={d} dispatch_boundary={d}\n", .{ cap, @intFromBool(cb.stage_boundary), @intFromBool(cb.dispatch_boundary) });
        }

        /// The session wants a compute encoder: the open one while the stage is the same, else a new pass.
        fn open(cb: M.CommandBuffer, was: ?M.ComputeEncoder, side: bool) M.ComputeEncoder {
            credit();
            if (was) |e| {
                if (open_stage == want and !(kernels and filled != 0 and !side)) return e;
                e.end();
                now.forced += 1;
            } else now.passes += 1;
            open_stage = want;
            open_place = @min(place, places - 1);
            filled = 0;
            if (kernels) place += 1;
            if (used < cap and cb.m4 == null) {
                M.objc.msg(void, pass.?.id, "setDispatchType:", .{@as(usize, @intFromBool(side))});
                if (pass.?.compute(cb, samples.?, 2 * used, 2 * used + 1)) |e| {
                    tags[used] = want;
                    spots[used] = @intCast(open_place);
                    kinds[used] = pending;
                    pending = .pass;
                    used += 1;
                    return e;
                } else |_| {}
            }
            pending = .pass;
            now.unsampled += 1;
            return cb.compute(if (side) .concurrent else .serial);
        }

        /// The session was drained: every sampled pass has run, so its samples are read and the indices start over.
        fn drained(s_commits: u64, s_blits: u64) void {
            credit();
            if (now.passes == 0 and now.forced == 0) return;
            now.rows = @intCast(rows);
            now.forwards = forwards;
            now.buffers = @intCast(s_commits - seen.commits);
            now.blits = @intCast(s_blits - seen.blits);
            seen.commits = s_commits;
            seen.blits = s_blits;
            forwards = 0;
            if (used != 0) resolve();
            used = 0;
            pending = .token;
            if (recorded < records.len) records[recorded] = now;
            if (detail) line(recorded, now);
            recorded += 1;
            recorded = @min(recorded, records.len);
            now = .{};
        }

        fn resolve() void {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const after = C.sampleClocks(device.?);
            const scale: f64 = if (after.cpu > base.cpu and after.gpu > base.gpu) @as(f64, @floatFromInt(after.cpu - base.cpu)) / @as(f64, @floatFromInt(after.gpu - base.gpu)) * 1e-9 else 0;
            const got = samples.?.resolveCompleted(2 * used) catch {
                now.unsampled += @intCast(used);
                return;
            };
            defer got.deinit();
            const v = got.values();
            for (tags[0..used], 0..) |tag, i| {
                const b = v[2 * i].timestamp;
                const e = v[2 * i + 1].timestamp;
                if (scale == 0 or b == 0 or e < b or b == C.error_value or e == C.error_value) {
                    now.unsampled += 1;
                    last_end = 0;
                    continue;
                }
                if (last_end != 0 and b >= last_end) {
                    const idle: f32 = @floatCast(@as(f64, @floatFromInt(b - last_end)) * scale);
                    now.idle[@backingInt(kinds[i])] += idle;
                    now.idle_n[@backingInt(kinds[i])] += 1;
                    if (gap_count < gaps.len and recorded < records.len) {
                        gaps[gap_count] = .{ .record = @intCast(recorded), .cut = kinds[i], .idle = idle, .next = @floatCast(@as(f64, @floatFromInt(e - b)) * scale) };
                        gap_count += 1;
                    }
                }
                last_end = e;
                now.seconds[@backingInt(tag)] += @floatCast(@as(f64, @floatFromInt(e - b)) * scale);
                if (kernels) now.kernel[spot(tag, spots[i])] += @floatCast(@as(f64, @floatFromInt(e - b)) * scale);
                now.count[@backingInt(tag)] += 1;
            }
        }

        /// Unhooks the session and frees the sample buffer (the session is drained).
        pub fn deinit() void {
            summary();
            if (session) |s| s.stage = null;
            session = null;
            if (pass) |p| p.deinit();
            if (samples) |b| b.deinit();
            pass = null;
            samples = null;
        }
    };
}
