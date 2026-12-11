//! TF_QWEN4_EXPERT_TRACE=PATH (diagnostic; off unless set).
const std = @import("std");
const sys = @import("sys");

var file: ?*std.c.FILE = null;
var checked = false;
extern "c" fn fflush(?*std.c.FILE) c_int;

/// TF_QWEN4_EXPERT_CACHE_STATS=N (diagnostic): the cache reports its counters every N demands; 0 or unset: at close.
pub fn statsEvery() usize {
    return (sys.environment.read(usize, "TF_QWEN4_EXPERT_CACHE_STATS", 0) catch 0);
}

pub fn on() bool {
    if (!checked) {
        checked = true;
        var buf: [1024]u8 = undefined;
        const set = sys.environment.path("TF_QWEN4_EXPERT_TRACE", sys.environment.rawText("TF_QWEN4_EXPERT_TRACE")) catch null;
        if (set) |path| file = std.c.fopen(std.mem.printSentinel(&buf, "{s}", .{path}, 0) catch return false, "w");
    }
    return file != null;
}

/// `missed`: the read tickets of the demand or of the forecast (`.ticket.key` = `base` + id).
pub fn write(kind: u8, layer: usize, base: usize, picks: []const u32, rows: usize, stride: usize, topk: usize, missed: anytype) void {
    const f = file orelse return;
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.print("{c} {d} {d}", .{ kind, layer, rows }) catch return;
    for (0..rows) |r| for (picks[r * stride ..][0..topk]) |id| {
        if (w.end + 16 > buf.len) {
            _ = std.c.fwrite(&buf, 1, w.end, f);
            w.end = 0;
        }
        const miss = for (missed) |job| {
            if (job.ticket.key == base + id) break true;
        } else false;
        w.print(" {d}{s}", .{ id, if (miss) "!" else "" }) catch return;
    };
    w.writeByte('\n') catch return;
    _ = std.c.fwrite(&buf, 1, w.end, f);
    _ = fflush(f);
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

pub fn mb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
}

/// The cache's counters (TF_QWEN4_EXPERT_CACHE_STATS), every N demands or at close.
pub fn report(s: anytype, when: []const u8) void {
    const ar = &s.arena;
    const unique = ar.unique_demand_keys;
    const hit = if (unique == 0) 0 else 1.0 - @as(f64, @floatFromInt(ar.demand_misses)) / @as(f64, @floatFromInt(unique));
    const held = ar.clock.occupancy();
    std.debug.print("QWEN4_EXPERT_CACHE_TIME {s} drain_ms={d:.1} demand_ms={d:.1} (join_ms={d:.1} read_ms={d:.1}) host_after_drain_ms={d:.1}\n", .{ when, ms(s.ns_drain), ms(s.ns_demand), ms(s.arena.ns_join), ms(s.arena.ns_read), ms(s.ns_forecast) });
    std.debug.print("QWEN4_EXPERT_CACHE {s} demands={d} keys={d} unique={d} misses={d} hit_rate={d:.4} evictions={d} held={d}/{d} read_mb={d:.1} reads={d} forecasts={d} forecast_reads={d} forecast_cancelled={d} forecast_used={d} forecast_late={d} forecast_wasted={d}\n", .{ when, s.demands, ar.demand_keys, unique, ar.demand_misses, hit, held.evictions, held.held, held.capacity, mb(ar.io.bytes + ar.ahead_io.bytes), ar.io.calls + ar.ahead_io.calls, s.forecasts, ar.forecast_misses, ar.cancelled_forecasts, ar.clock.ahead_used, ar.clock.ahead_late, ar.clock.ahead_wasted });
}
