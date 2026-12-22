//! Lock-free atomic Hive observability counters, verification latency histogram and redacted exporters.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const schema = "myelin.hive.metrics.v1";
pub const bucket_count = 8;
pub const bucket_limits = [_]u64{ 10, 50, 100, 250, 500, 1000, 5000 };
pub const bucket_labels = [_][]const u8{ "10", "50", "100", "250", "500", "1000", "5000", "+Inf" };

pub const Counter = struct {
    value: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn add(self: *Counter, amount: u64) void {
        var current = self.value.load(.seq_cst);
        while (true) {
            const next = current +| amount;
            if (self.value.cmpxchgWeak(current, next, .seq_cst, .seq_cst)) |actual| {
                current = actual;
                continue;
            }
            return;
        }
    }

    pub fn get(self: *const Counter) u64 {
        return self.value.load(.seq_cst);
    }

    pub fn reset(self: *Counter) void {
        self.value.store(0, .seq_cst);
    }
};

pub const HistogramSnapshot = struct {
    buckets: [bucket_count]u64 = @splat(0),
    count: u64 = 0,
    sum_ms: u64 = 0,
};

pub const VerifyLatencyHistogram = struct {
    buckets: [bucket_count]Counter = @splat(.{}),
    sum_ms: Counter = .{},

    pub fn bucketIndex(duration_ms: u64) usize {
        for (bucket_limits, 0..) |limit, index| {
            if (duration_ms <= limit) return index;
        }
        return bucket_count - 1;
    }

    pub fn observe(self: *VerifyLatencyHistogram, duration_ms: u64) void {
        self.buckets[bucketIndex(duration_ms)].add(1);
        self.sum_ms.add(duration_ms);
    }

    /// Count and +Inf share one sampled total; sum is independent. Snapshots are not transactional.
    pub fn snapshot(self: *const VerifyLatencyHistogram) HistogramSnapshot {
        var cumulative: [bucket_count]u64 = @splat(0);
        var running: u64 = 0;
        for (&self.buckets, 0..) |*bucket, index| {
            running +|= bucket.get();
            cumulative[index] = running;
        }
        return .{
            .buckets = cumulative,
            .count = running,
            .sum_ms = self.sum_ms.get(),
        };
    }

    /// Clears atomics independently; racing observations may span resets. Serialize for an exact boundary.
    pub fn reset(self: *VerifyLatencyHistogram) void {
        for (&self.buckets) |*bucket| bucket.reset();
        self.sum_ms.reset();
    }
};

pub const MetricsSnapshot = struct {
    sync_attempts: u64 = 0,
    sync_successes: u64 = 0,
    sync_failures: u64 = 0,
    sync_backoff_skips: u64 = 0,
    verify_attempts: u64 = 0,
    verify_exact_pass: u64 = 0,
    verify_exactness_mismatch: u64 = 0,
    verify_rejected_safety: u64 = 0,
    candidates_promoted: u64 = 0,
    candidates_quarantined: u64 = 0,
    publish_attempts: u64 = 0,
    publish_successes: u64 = 0,
    publish_refused: u64 = 0,
    thermal_budget_ms_used: u64 = 0,
    thermal_deferrals: u64 = 0,
    quorum_votes_recorded: u64 = 0,
    quorum_vetoes: u64 = 0,
    journal_entries_appended: u64 = 0,
    journal_tamper_alerts: u64 = 0,
    verify_duration_ms_buckets: [bucket_count]u64 = @splat(0),
    verify_duration_ms_sum: u64 = 0,
    verify_duration_ms_count: u64 = 0,
};

pub const HiveMetrics = struct {
    sync_attempts: Counter = .{},
    sync_successes: Counter = .{},
    sync_failures: Counter = .{},
    sync_backoff_skips: Counter = .{},
    verify_attempts: Counter = .{},
    verify_exact_pass: Counter = .{},
    verify_exactness_mismatch: Counter = .{},
    verify_rejected_safety: Counter = .{},
    candidates_promoted: Counter = .{},
    candidates_quarantined: Counter = .{},
    publish_attempts: Counter = .{},
    publish_successes: Counter = .{},
    publish_refused: Counter = .{},
    thermal_budget_ms_used: Counter = .{},
    thermal_deferrals: Counter = .{},
    quorum_votes_recorded: Counter = .{},
    quorum_vetoes: Counter = .{},
    journal_entries_appended: Counter = .{},
    journal_tamper_alerts: Counter = .{},
    verify_latency: VerifyLatencyHistogram = .{},

    /// Best-effort sampling, without a transaction across the independent counters and histogram.
    pub fn snapshot(self: *const HiveMetrics) MetricsSnapshot {
        const histogram = self.verify_latency.snapshot();
        return .{
            .sync_attempts = self.sync_attempts.get(),
            .sync_successes = self.sync_successes.get(),
            .sync_failures = self.sync_failures.get(),
            .sync_backoff_skips = self.sync_backoff_skips.get(),
            .verify_attempts = self.verify_attempts.get(),
            .verify_exact_pass = self.verify_exact_pass.get(),
            .verify_exactness_mismatch = self.verify_exactness_mismatch.get(),
            .verify_rejected_safety = self.verify_rejected_safety.get(),
            .candidates_promoted = self.candidates_promoted.get(),
            .candidates_quarantined = self.candidates_quarantined.get(),
            .publish_attempts = self.publish_attempts.get(),
            .publish_successes = self.publish_successes.get(),
            .publish_refused = self.publish_refused.get(),
            .thermal_budget_ms_used = self.thermal_budget_ms_used.get(),
            .thermal_deferrals = self.thermal_deferrals.get(),
            .quorum_votes_recorded = self.quorum_votes_recorded.get(),
            .quorum_vetoes = self.quorum_vetoes.get(),
            .journal_entries_appended = self.journal_entries_appended.get(),
            .journal_tamper_alerts = self.journal_tamper_alerts.get(),
            .verify_duration_ms_buckets = histogram.buckets,
            .verify_duration_ms_sum = histogram.sum_ms,
            .verify_duration_ms_count = histogram.count,
        };
    }

    /// Callers must serialize writers and readers with reset to obtain a single reset boundary.
    pub fn reset(self: *HiveMetrics) void {
        self.sync_attempts.reset();
        self.sync_successes.reset();
        self.sync_failures.reset();
        self.sync_backoff_skips.reset();
        self.verify_attempts.reset();
        self.verify_exact_pass.reset();
        self.verify_exactness_mismatch.reset();
        self.verify_rejected_safety.reset();
        self.candidates_promoted.reset();
        self.candidates_quarantined.reset();
        self.publish_attempts.reset();
        self.publish_successes.reset();
        self.publish_refused.reset();
        self.thermal_budget_ms_used.reset();
        self.thermal_deferrals.reset();
        self.quorum_votes_recorded.reset();
        self.quorum_vetoes.reset();
        self.journal_entries_appended.reset();
        self.journal_tamper_alerts.reset();
        self.verify_latency.reset();
    }
};

const CounterSpec = struct {
    field: std.meta.FieldEnum(MetricsSnapshot),
    help: []const u8,
};

const counter_specs = [_]CounterSpec{
    .{ .field = .sync_attempts, .help = "Total Hive genome sync attempts." },
    .{ .field = .sync_successes, .help = "Successful Hive genome syncs." },
    .{ .field = .sync_failures, .help = "Failed Hive genome syncs." },
    .{ .field = .sync_backoff_skips, .help = "Sync attempts skipped by backoff." },
    .{ .field = .verify_attempts, .help = "Local kernel verification attempts." },
    .{ .field = .verify_exact_pass, .help = "Verifications passing bit-exact checks." },
    .{ .field = .verify_exactness_mismatch, .help = "Verifications failing exactness checks." },
    .{ .field = .verify_rejected_safety, .help = "Verifications rejected by safety pre-screen." },
    .{ .field = .candidates_promoted, .help = "Candidates promoted to served kernels." },
    .{ .field = .candidates_quarantined, .help = "Candidates placed in quarantine." },
    .{ .field = .publish_attempts, .help = "Genome publish attempts." },
    .{ .field = .publish_successes, .help = "Successful genome publishes." },
    .{ .field = .publish_refused, .help = "Genome publishes refused by policy." },
    .{ .field = .thermal_budget_ms_used, .help = "Thermal budget milliseconds consumed." },
    .{ .field = .thermal_deferrals, .help = "Work deferred for thermal budget." },
    .{ .field = .quorum_votes_recorded, .help = "Quorum votes recorded." },
    .{ .field = .quorum_vetoes, .help = "Quorum vetoes recorded." },
    .{ .field = .journal_entries_appended, .help = "Journal entries appended." },
    .{ .field = .journal_tamper_alerts, .help = "Journal tamper alerts raised." },
};

fn writePrometheus(snap: MetricsSnapshot, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    inline for (counter_specs) |spec| {
        const name = @tagName(spec.field);
        try writer.print("# HELP myelin_hive_{s} {s}\n", .{ name, spec.help });
        try writer.print("# TYPE myelin_hive_{s} counter\n", .{name});
        try writer.print("myelin_hive_{s} {d}\n", .{ name, @field(snap, name) });
    }
    try writer.writeAll("# HELP myelin_hive_verify_duration_ms Local kernel verification duration in milliseconds.\n");
    try writer.writeAll("# TYPE myelin_hive_verify_duration_ms histogram\n");
    inline for (0..bucket_count) |index| {
        try writer.print(
            "myelin_hive_verify_duration_ms_bucket{{le=\"{s}\"}} {d}\n",
            .{ bucket_labels[index], snap.verify_duration_ms_buckets[index] },
        );
    }
    try writer.print("myelin_hive_verify_duration_ms_sum {d}\n", .{snap.verify_duration_ms_sum});
    try writer.print("myelin_hive_verify_duration_ms_count {d}\n", .{snap.verify_duration_ms_count});
}

fn writeJson(snap: MetricsSnapshot, stringify: *std.json.Stringify) std.json.Stringify.Error!void {
    try stringify.beginObject();
    try stringify.objectField("schema");
    try stringify.write(schema);
    inline for (counter_specs) |spec| {
        const name = @tagName(spec.field);
        try stringify.objectField(name);
        try stringify.write(@field(snap, name));
    }
    try stringify.objectField("verify_duration_ms");
    try stringify.beginObject();
    try stringify.objectField("buckets");
    try stringify.beginArray();
    inline for (0..bucket_count) |index| {
        try stringify.beginObject();
        try stringify.objectField("le");
        try stringify.write(bucket_labels[index]);
        try stringify.objectField("count");
        try stringify.write(snap.verify_duration_ms_buckets[index]);
        try stringify.endObject();
    }
    try stringify.endArray();
    try stringify.objectField("sum_ms");
    try stringify.write(snap.verify_duration_ms_sum);
    try stringify.objectField("count");
    try stringify.write(snap.verify_duration_ms_count);
    try stringify.endObject();
    try stringify.endObject();
}

pub fn formatPrometheus(snap: MetricsSnapshot, allocator: Allocator) Allocator.Error![]u8 {
    var allocating: std.Io.Writer.Allocating = .init(allocator);
    errdefer allocating.deinit();
    writePrometheus(snap, &allocating.writer) catch return error.OutOfMemory;
    return allocating.toOwnedSlice() catch return error.OutOfMemory;
}

pub fn formatJson(snap: MetricsSnapshot, allocator: Allocator) Allocator.Error![]u8 {
    var allocating: std.Io.Writer.Allocating = .init(allocator);
    errdefer allocating.deinit();
    var stringify: std.json.Stringify = .{ .writer = &allocating.writer };
    writeJson(snap, &stringify) catch return error.OutOfMemory;
    return allocating.toOwnedSlice() catch return error.OutOfMemory;
}
