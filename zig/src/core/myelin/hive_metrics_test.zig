//! Host and concurrency tests for lock-free Hive metrics, latency histograms and redacted exporters.
const std = @import("std");
const t = std.testing;
const hm = @import("hive_metrics.zig");

fn isHex(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isDottedQuadAt(text: []const u8, start: usize) bool {
    if (start > 0 and (std.ascii.isDigit(text[start - 1]) or text[start - 1] == '.')) return false;
    var i = start;
    for (0..4) |part| {
        const begin = i;
        while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
        const len = i - begin;
        if (len == 0 or len > 3) return false;
        if (part < 3) {
            if (i >= text.len or text[i] != '.') return false;
            i += 1;
        }
    }
    return !(i < text.len and (std.ascii.isDigit(text[i]) or text[i] == '.'));
}

fn expectRedacted(text: []const u8) !void {
    try t.expectEqual(@as(?usize, null), std.mem.indexOfScalar(u8, text, 0x40));
    var run: usize = 0;
    for (text) |c| {
        if (isHex(c)) {
            run += 1;
            if (run >= 64) return error.HexLeak;
        } else {
            run = 0;
        }
    }
    for (text, 0..) |c, i| {
        if (std.ascii.isDigit(c) and isDottedQuadAt(text, i)) return error.Ipv4Leak;
    }
}

fn fillCounters(metrics: *hm.HiveMetrics, offset: u64) void {
    inline for (@typeInfo(hm.HiveMetrics).@"struct".field_names, 0..) |name, index| {
        if (comptime @FieldType(hm.HiveMetrics, name) == hm.Counter) {
            @field(metrics, name).add(offset + index + 1);
        }
    }
}

test "snapshot reports every counter and reset clears metrics and histogram" {
    var metrics: hm.HiveMetrics = .{};
    fillCounters(&metrics, 10);
    metrics.verify_latency.observe(12);
    metrics.verify_latency.observe(600);

    const snap = metrics.snapshot();
    inline for (@typeInfo(hm.HiveMetrics).@"struct".field_names, 0..) |name, index| {
        if (comptime @FieldType(hm.HiveMetrics, name) == hm.Counter) {
            try t.expectEqual(@as(u64, 10 + index + 1), @field(snap, name));
        }
    }
    try t.expectEqual(@as(u64, 2), snap.verify_duration_ms_count);
    try t.expectEqual(@as(u64, 612), snap.verify_duration_ms_sum);
    try t.expectEqual(@as(u64, 0), snap.verify_duration_ms_buckets[0]);
    try t.expectEqual(@as(u64, 1), snap.verify_duration_ms_buckets[2]);
    try t.expectEqual(@as(u64, 2), snap.verify_duration_ms_buckets[7]);

    metrics.reset();
    const cleared = metrics.snapshot();
    inline for (@typeInfo(hm.MetricsSnapshot).@"struct".field_names, 0..) |name, index| {
        if (comptime index < 19) {
            try t.expectEqual(@as(u64, 0), @field(cleared, name));
        }
    }
    try t.expectEqual(@as(u64, 0), cleared.verify_duration_ms_count);
    try t.expectEqual(@as(u64, 0), cleared.verify_duration_ms_sum);
    for (cleared.verify_duration_ms_buckets) |value| try t.expectEqual(@as(u64, 0), value);
}

test "histogram bucket boundaries are inclusive and cumulative" {
    var metrics: hm.HiveMetrics = .{};
    const durations = [_]u64{ 0, 10, 11, 50, 5000, 999999 };
    for (durations) |duration| metrics.verify_latency.observe(duration);
    const snap = metrics.snapshot();
    const expected = [_]u64{ 2, 4, 4, 4, 4, 4, 5, 6 };
    try t.expectEqualSlices(u64, expected[0..], snap.verify_duration_ms_buckets[0..]);
    try t.expectEqual(@as(u64, 6), snap.verify_duration_ms_count);
    try t.expectEqual(@as(u64, 1_005_070), snap.verify_duration_ms_sum);
    var previous: u64 = 0;
    for (snap.verify_duration_ms_buckets) |value| {
        try t.expect(value >= previous);
        previous = value;
    }
    try t.expectEqual(snap.verify_duration_ms_count, snap.verify_duration_ms_buckets[hm.bucket_count - 1]);

    for (hm.bucket_limits, 0..) |limit, index| {
        try t.expectEqual(index, hm.VerifyLatencyHistogram.bucketIndex(limit));
        try t.expectEqual(index + 1, hm.VerifyLatencyHistogram.bucketIndex(limit + 1));
    }
    try t.expectEqual(@as(usize, 0), hm.VerifyLatencyHistogram.bucketIndex(0));
    try t.expectEqual(hm.bucket_count - 1, hm.VerifyLatencyHistogram.bucketIndex(std.math.maxInt(u64)));

    var edge_metrics: hm.HiveMetrics = .{};
    const edges = [_]u64{ 100, 101, 250, 251, 500, 501, 1000, 1001, 5001 };
    for (edges) |duration| edge_metrics.verify_latency.observe(duration);
    const edge_snap = edge_metrics.snapshot();
    const edge_expected = [_]u64{ 0, 0, 1, 3, 5, 7, 8, 9 };
    try t.expectEqualSlices(u64, edge_expected[0..], edge_snap.verify_duration_ms_buckets[0..]);
    try t.expectEqual(@as(u64, 9), edge_snap.verify_duration_ms_count);
}

test "counters and histogram saturate without wrapping" {
    var counter: hm.Counter = .{};
    counter.add(std.math.maxInt(u64) - 4);
    counter.add(100);
    try t.expectEqual(std.math.maxInt(u64), counter.get());
    counter.add(1);
    try t.expectEqual(std.math.maxInt(u64), counter.get());
    counter.reset();
    try t.expectEqual(@as(u64, 0), counter.get());

    var histogram: hm.VerifyLatencyHistogram = .{};
    histogram.observe(std.math.maxInt(u64));
    histogram.observe(std.math.maxInt(u64));
    const snap = histogram.snapshot();
    try t.expectEqual(std.math.maxInt(u64), snap.sum_ms);
    try t.expectEqual(@as(u64, 2), snap.count);
    try t.expectEqual(@as(u64, 2), snap.buckets[hm.bucket_count - 1]);
    try t.expectEqual(@as(u64, 0), snap.buckets[0]);

    histogram.buckets[0].add(std.math.maxInt(u64) - 1);
    histogram.buckets[1].add(10);
    histogram.observe(0);
    const saturated = histogram.snapshot();
    for (saturated.buckets) |value| try t.expectEqual(std.math.maxInt(u64), value);
    try t.expectEqual(std.math.maxInt(u64), saturated.count);
}

test "histogram count matches infinity during a partially published observation" {
    var histogram: hm.VerifyLatencyHistogram = .{};
    // Reproduce an observer paused after publishing its bucket, before its other atomic updates.
    histogram.buckets[0].add(1);
    const snap = histogram.snapshot();
    try t.expectEqual(snap.buckets[hm.bucket_count - 1], snap.count);
}

const HistogramRace = struct {
    histogram: hm.VerifyLatencyHistogram = .{},
    counter: hm.Counter = .{},
    start: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(usize) = .init(0),
    with_reset: bool,

    fn run(self: *HistogramRace, id: usize) void {
        while (!self.start.load(.seq_cst)) std.atomic.spinLoopHint();
        for (0..4000) |iteration| {
            if (id == 4) {
                self.histogram.reset();
            } else {
                const durations = [_]u64{ 0, 11, 51, 101, 251, 501, 1001, 5001 };
                self.histogram.observe(durations[(iteration + id) % durations.len]);
                self.counter.add(1);
            }
        }
        _ = self.done.fetchAdd(1, .seq_cst);
    }
};

fn checkHistogramRace(with_reset: bool) !void {
    var race: HistogramRace = .{ .with_reset = with_reset };
    race.counter.add(std.math.maxInt(u64) - 100);
    var threads: [5]std.Thread = undefined;
    var spawned: usize = 0;
    defer {
        race.start.store(true, .seq_cst);
        for (threads[0..spawned]) |thread| thread.join();
    }
    const worker_count: usize = if (race.with_reset) 5 else 4;
    for (0..worker_count) |id| {
        threads[id] = try std.Thread.spawn(.{}, HistogramRace.run, .{ &race, id });
        spawned += 1;
    }
    race.start.store(true, .seq_cst);
    var previous: hm.HistogramSnapshot = .{};
    while (true) {
        const snap = race.histogram.snapshot();
        var prefix: u64 = 0;
        for (snap.buckets, 0..) |value, index| {
            try t.expect(value >= prefix);
            if (!with_reset) try t.expect(value >= previous.buckets[index]);
            prefix = value;
        }
        try t.expectEqual(prefix, snap.count);
        if (!with_reset) {
            try t.expect(snap.count >= previous.count);
            try t.expect(snap.sum_ms >= previous.sum_ms);
        }
        previous = snap;
        if (race.done.load(.seq_cst) == worker_count) break;
    }
    try t.expectEqual(std.math.maxInt(u64), race.counter.get());
    if (!with_reset) try t.expectEqual(@as(u64, 16000), race.histogram.snapshot().count);
    // All workers have finished; a quiescent reset must clear every field.
    race.histogram.reset();
    const cleared = race.histogram.snapshot();
    for (cleared.buckets) |value| try t.expectEqual(@as(u64, 0), value);
    try t.expectEqual(@as(u64, 0), cleared.count);
    try t.expectEqual(@as(u64, 0), cleared.sum_ms);
}

test "histogram snapshots stay cumulative and monotone while observers run" {
    try checkHistogramRace(false);
}

test "histogram snapshots preserve count and cumulative shape during concurrent resets" {
    try checkHistogramRace(true);
}

const Worker = struct {
    metrics: *hm.HiveMetrics,
    iterations: usize,

    fn run(self: *Worker) void {
        for (0..self.iterations) |_| {
            self.metrics.sync_attempts.add(1);
            self.metrics.verify_attempts.add(1);
            self.metrics.quorum_votes_recorded.add(1);
            self.metrics.verify_latency.observe(7);
        }
    }
};

test "atomic counters and histogram lose no updates across four threads" {
    var metrics: hm.HiveMetrics = .{};
    var workers: [4]Worker = undefined;
    var threads: [4]std.Thread = undefined;
    for (&workers) |*worker| worker.* = .{ .metrics = &metrics, .iterations = 500 };
    for (&workers, 0..) |*worker, index| {
        threads[index] = try std.Thread.spawn(.{}, Worker.run, .{worker});
    }
    for (threads) |thread| thread.join();

    const snap = metrics.snapshot();
    try t.expectEqual(@as(u64, 2000), snap.sync_attempts);
    try t.expectEqual(@as(u64, 2000), snap.verify_attempts);
    try t.expectEqual(@as(u64, 2000), snap.quorum_votes_recorded);
    try t.expectEqual(@as(u64, 2000), snap.verify_duration_ms_count);
    try t.expectEqual(@as(u64, 14_000), snap.verify_duration_ms_sum);
    try t.expectEqual(@as(u64, 2000), snap.verify_duration_ms_buckets[0]);
    try t.expectEqual(@as(u64, 2000), snap.verify_duration_ms_buckets[hm.bucket_count - 1]);
}

fn bucketLabelIndex(name_part: []const u8) ?usize {
    const prefix = "myelin_hive_verify_duration_ms_bucket{le=\"";
    if (!std.mem.startsWith(u8, name_part, prefix)) return null;
    if (!std.mem.endsWith(u8, name_part, "\"}")) return null;
    const label = name_part[prefix.len .. name_part.len - 2];
    for (hm.bucket_labels, 0..) |expected, index| {
        if (std.mem.eql(u8, label, expected)) return index;
    }
    return null;
}

fn counterFieldIndex(name: []const u8) ?usize {
    inline for (@typeInfo(hm.MetricsSnapshot).@"struct".field_names, 0..) |field_name, index| {
        if (comptime index < 19) {
            if (std.mem.eql(u8, name, field_name)) return index;
        }
    }
    return null;
}

fn counterValue(snap: hm.MetricsSnapshot, index: usize) u64 {
    inline for (@typeInfo(hm.MetricsSnapshot).@"struct".field_names, 0..) |name, field_index| {
        if (comptime @FieldType(hm.MetricsSnapshot, name) == u64) {
            if (field_index == index) return @field(snap, name);
        }
    }
    unreachable;
}

test "Prometheus export parses line by line and matches the snapshot" {
    var metrics: hm.HiveMetrics = .{};
    fillCounters(&metrics, 200);
    for ([_]u64{ 0, 10, 11, 50, 5000, 999999 }) |duration| metrics.verify_latency.observe(duration);
    const snap = metrics.snapshot();

    const text = try hm.formatPrometheus(snap, t.allocator);
    defer t.allocator.free(text);
    try t.expect(std.unicode.utf8ValidateSlice(text));
    try expectRedacted(text);
    try t.expect(text.len > 0 and text[text.len - 1] == '\n');

    var seen_counters: [19]bool = @splat(false);
    var seen_buckets: [hm.bucket_count]bool = @splat(false);
    var seen_sum = false;
    var seen_count = false;
    var help_lines: usize = 0;
    var type_lines: usize = 0;
    var metric_lines: usize = 0;
    var lines = std.mem.splitScalar(u8, text[0 .. text.len - 1], '\n');
    while (lines.next()) |line| {
        try t.expect(line.len > 0 and line.len <= 120);
        if (std.mem.startsWith(u8, line, "# HELP myelin_hive_")) {
            help_lines += 1;
            try t.expect(std.mem.indexOfScalar(u8, line, ' ') != null);
            continue;
        }
        if (std.mem.startsWith(u8, line, "# TYPE myelin_hive_")) {
            type_lines += 1;
            try t.expect(std.mem.endsWith(u8, line, " counter") or std.mem.endsWith(u8, line, " histogram"));
            continue;
        }
        metric_lines += 1;
        const split = std.mem.lastIndexOfScalar(u8, line, ' ') orelse return error.MissingValue;
        const name_part = line[0..split];
        const value_text = line[split + 1 ..];
        const value = try std.fmt.parseInt(u64, value_text, 10);
        if (std.mem.indexOfScalar(u8, name_part, '{') != null) {
            const index = bucketLabelIndex(name_part) orelse return error.BadBucketLabel;
            try t.expect(!seen_buckets[index]);
            seen_buckets[index] = true;
            try t.expectEqual(snap.verify_duration_ms_buckets[index], value);
            continue;
        }
        const prefix = "myelin_hive_";
        if (!std.mem.startsWith(u8, name_part, prefix)) return error.BadMetricName;
        const short = name_part[prefix.len..];
        if (std.mem.eql(u8, short, "verify_duration_ms_sum")) {
            try t.expect(!seen_sum);
            seen_sum = true;
            try t.expectEqual(snap.verify_duration_ms_sum, value);
        } else if (std.mem.eql(u8, short, "verify_duration_ms_count")) {
            try t.expect(!seen_count);
            seen_count = true;
            try t.expectEqual(snap.verify_duration_ms_count, value);
        } else {
            const index = counterFieldIndex(short) orelse return error.UnknownCounter;
            try t.expect(!seen_counters[index]);
            seen_counters[index] = true;
            try t.expectEqual(counterValue(snap, index), value);
        }
    }
    try t.expectEqual(@as(usize, 20), help_lines);
    try t.expectEqual(@as(usize, 20), type_lines);
    try t.expectEqual(@as(usize, 29), metric_lines);
    try t.expect(seen_sum and seen_count);
    for (seen_counters) |seen| try t.expect(seen);
    for (seen_buckets) |seen| try t.expect(seen);
}

test "JSON export is canonical, redacted and round-trips through the parser" {
    var metrics: hm.HiveMetrics = .{};
    fillCounters(&metrics, 300);
    for ([_]u64{ 0, 10, 11, 50, 5000, 999999 }) |duration| metrics.verify_latency.observe(duration);
    const snap = metrics.snapshot();

    const json = try hm.formatJson(snap, t.allocator);
    defer t.allocator.free(json);
    try t.expect(std.unicode.utf8ValidateSlice(json));
    const repeat = try hm.formatJson(snap, t.allocator);
    defer t.allocator.free(repeat);
    try t.expectEqualStrings(json, repeat);
    try t.expect(std.mem.startsWith(u8, json, "{\"schema\":\"myelin.hive.metrics.v1\","));
    try expectRedacted(json);

    var previous: usize = 0;
    inline for (@typeInfo(hm.MetricsSnapshot).@"struct".field_names) |name| {
        if (comptime !std.mem.startsWith(u8, name, "verify_duration_ms")) {
            var needle_buf: [64]u8 = undefined;
            const needle = try std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{name});
            const position = std.mem.indexOfPos(u8, json, previous, needle) orelse return error.MissingJsonField;
            previous = position + needle.len;
        }
    }

    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqualStrings(hm.schema, root.get("schema").?.string);
    inline for (@typeInfo(hm.MetricsSnapshot).@"struct".field_names) |name| {
        if (comptime !std.mem.startsWith(u8, name, "verify_duration_ms")) {
            const value = root.get(name) orelse return error.MissingJsonField;
            try t.expectEqual(@as(i64, @intCast(@field(snap, name))), value.integer);
        }
    }
    const histogram = root.get("verify_duration_ms").?.object;
    const buckets = histogram.get("buckets").?.array.items;
    try t.expectEqual(@as(usize, hm.bucket_count), buckets.len);
    for (buckets, 0..) |bucket_value, index| {
        const bucket = bucket_value.object;
        try t.expectEqualStrings(hm.bucket_labels[index], bucket.get("le").?.string);
        try t.expectEqual(@as(i64, @intCast(snap.verify_duration_ms_buckets[index])), bucket.get("count").?.integer);
    }
    try t.expectEqual(@as(i64, @intCast(snap.verify_duration_ms_sum)), histogram.get("sum_ms").?.integer);
    try t.expectEqual(@as(i64, @intCast(snap.verify_duration_ms_count)), histogram.get("count").?.integer);
}

test "saturated exports retain exact unsigned integers and deterministic JSON" {
    var metrics: hm.HiveMetrics = .{};
    metrics.sync_attempts.add(std.math.maxInt(u64));
    metrics.verify_latency.buckets[0].add(std.math.maxInt(u64));
    metrics.verify_latency.sum_ms.add(std.math.maxInt(u64));
    const snap = metrics.snapshot();
    const text = try hm.formatPrometheus(snap, t.allocator);
    defer t.allocator.free(text);
    try t.expect(std.unicode.utf8ValidateSlice(text));
    try expectRedacted(text);
    try t.expect(std.mem.indexOf(u8, text, "myelin_hive_sync_attempts 18446744073709551615\n") != null);
    try t.expect(std.mem.indexOf(u8, text, "myelin_hive_verify_duration_ms_count 18446744073709551615\n") != null);
    const json = try hm.formatJson(snap, t.allocator);
    defer t.allocator.free(json);
    const repeat = try hm.formatJson(snap, t.allocator);
    defer t.allocator.free(repeat);
    try t.expectEqualStrings(json, repeat);
    try t.expect(std.unicode.utf8ValidateSlice(json));
    try expectRedacted(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try t.expectEqualStrings("18446744073709551615", root.get("sync_attempts").?.number_string);
    const histogram = root.get("verify_duration_ms").?.object;
    try t.expectEqualStrings("18446744073709551615", histogram.get("sum_ms").?.number_string);
    try t.expectEqualStrings("18446744073709551615", histogram.get("count").?.number_string);
    for (histogram.get("buckets").?.array.items) |bucket| {
        try t.expectEqualStrings("18446744073709551615", bucket.object.get("count").?.number_string);
    }
}

fn exportPrometheusForOom(allocator: std.mem.Allocator, snap: hm.MetricsSnapshot) !void {
    const out = try hm.formatPrometheus(snap, allocator);
    allocator.free(out);
}

fn exportJsonForOom(allocator: std.mem.Allocator, snap: hm.MetricsSnapshot) !void {
    const out = try hm.formatJson(snap, allocator);
    allocator.free(out);
}

test "exporters normalize allocation failures to OutOfMemory with zero leaks" {
    var metrics: hm.HiveMetrics = .{};
    fillCounters(&metrics, 400);
    metrics.verify_latency.observe(5000);
    const snap = metrics.snapshot();
    try t.checkAllAllocationFailures(t.allocator, exportPrometheusForOom, .{snap});
    try t.checkAllAllocationFailures(t.allocator, exportJsonForOom, .{snap});
}
