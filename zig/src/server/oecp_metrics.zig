//! Fixed 32-byte zero-alloc OECP-1 per-step telemetry metrics and race-free atomic seqlock tap.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;
const Value = json.Value;

pub const flag_logit_margin: u32 = 1 << 0;
pub const flag_top1_prob: u32 = 1 << 1;
pub const flag_entropy_nats: u32 = 1 << 2;
pub const flag_kv_bytes_used: u32 = 1 << 3;
pub const flag_decode_us: u32 = 1 << 4;

/// Fixed 32-byte zero-alloc per-step telemetry tap avoiding full-vocabulary logit transfers.
pub const OecpStepMetrics = extern struct {
    logit_margin: f32 = 0,
    top1_prob: f32 = 0,
    entropy_nats: f32 = 0,
    valid_flags: u32 = 0,
    kv_bytes_used: u64 = 0,
    decode_us: u64 = 0,

    /// Computes exact margin, top-1 probability, and Shannon entropy in f64 with zero heap allocations.
    pub fn fromLogits(logits: []const f32, kv_bytes_used: u64, decode_us: u64) OecpStepMetrics {
        var out: OecpStepMetrics = .{
            .kv_bytes_used = kv_bytes_used,
            .decode_us = decode_us,
            .valid_flags = flag_kv_bytes_used | (if (decode_us > 0) flag_decode_us else 0),
        };
        if (logits.len == 0) return out;
        var max1: f64 = -std.math.inf(f64);
        var max2: f64 = -std.math.inf(f64);
        for (logits) |raw| {
            if (!std.math.isFinite(raw)) return out;
            const v: f64 = raw;
            if (v >= max1) {
                max2 = max1;
                max1 = v;
            } else if (v > max2) {
                max2 = v;
            }
        }
        var sum_exp: f64 = 0;
        var sum_shifted_exp: f64 = 0;
        for (logits) |raw| {
            const shifted = @as(f64, raw) - max1;
            const e = @exp(shifted);
            sum_exp += e;
            sum_shifted_exp += shifted * e;
        }
        if (!(sum_exp > 0) or !std.math.isFinite(sum_exp)) return out;
        const p1 = 1.0 / sum_exp;
        const ent = @max(0.0, @log(sum_exp) - (sum_shifted_exp / sum_exp));
        out.top1_prob = @floatCast(p1);
        out.entropy_nats = @floatCast(ent);
        out.valid_flags |= flag_top1_prob | flag_entropy_nats;
        if (logits.len >= 2 and std.math.isFinite(max2)) {
            out.logit_margin = @floatCast(max1 - max2);
            out.valid_flags |= flag_logit_margin;
        }
        return out;
    }

    pub fn toJson(self: OecpStepMetrics, a: Allocator) Allocator.Error!Value {
        const o = try json.newObject(a);
        const margin: f64 = if (std.math.isFinite(self.logit_margin)) self.logit_margin else 0;
        const top1: f64 = if (std.math.isFinite(self.top1_prob)) self.top1_prob else 0;
        const entropy: f64 = if (std.math.isFinite(self.entropy_nats)) self.entropy_nats else 0;
        try o.put(a, "logit_margin", .{ .float = margin });
        try o.put(a, "top1_prob", .{ .float = top1 });
        try o.put(a, "entropy_nats", .{ .float = entropy });
        try o.put(a, "valid_flags", try json.intValue(a, self.valid_flags));
        try o.put(a, "kv_bytes_used", try json.intValue(a, self.kv_bytes_used));
        try o.put(a, "decode_us", try json.intValue(a, self.decode_us));
        return .{ .object = o };
    }
};

comptime {
    if (@sizeOf(OecpStepMetrics) != 32) @compileError("OecpStepMetrics must be exactly 32 bytes");
    if (@alignOf(OecpStepMetrics) != 8) @compileError("OecpStepMetrics must be 8-byte aligned");
    if (@offsetOf(OecpStepMetrics, "logit_margin") != 0) @compileError("logit_margin offset");
    if (@offsetOf(OecpStepMetrics, "top1_prob") != 4) @compileError("top1_prob offset");
    if (@offsetOf(OecpStepMetrics, "entropy_nats") != 8) @compileError("entropy_nats offset");
    if (@offsetOf(OecpStepMetrics, "valid_flags") != 12) @compileError("valid_flags offset");
    if (@offsetOf(OecpStepMetrics, "kv_bytes_used") != 16) @compileError("kv_bytes_used offset");
    if (@offsetOf(OecpStepMetrics, "decode_us") != 24) @compileError("decode_us offset");
}

/// Race-free atomic seqlock tap publishing 32-byte OecpStepMetrics without blocking decode.
pub const StepMetricsTap = struct {
    seq: std.atomic.Value(u64) align(64) = .init(0),
    words: [4]std.atomic.Value(u64) = .{ .init(0), .init(0), .init(0), .init(0) },

    comptime {
        if (@sizeOf([4]u64) != @sizeOf(OecpStepMetrics)) @compileError("StepMetricsTap word count mismatch");
    }

    fn packWords(m: OecpStepMetrics) [4]u64 {
        const w0 = @as(u64, @as(u32, @bitCast(m.logit_margin))) |
            (@as(u64, @as(u32, @bitCast(m.top1_prob))) << 32);
        const w1 = @as(u64, @as(u32, @bitCast(m.entropy_nats))) |
            (@as(u64, m.valid_flags) << 32);
        return .{ w0, w1, m.kv_bytes_used, m.decode_us };
    }

    fn unpackWords(raw: [4]u64) OecpStepMetrics {
        return .{
            .logit_margin = @bitCast(@as(u32, @truncate(raw[0]))),
            .top1_prob = @bitCast(@as(u32, @truncate(raw[0] >> 32))),
            .entropy_nats = @bitCast(@as(u32, @truncate(raw[1]))),
            .valid_flags = @truncate(raw[1] >> 32),
            .kv_bytes_used = raw[2],
            .decode_us = raw[3],
        };
    }

    pub fn publish(self: *StepMetricsTap, m: OecpStepMetrics) void {
        const raw = packWords(m);
        var s: u64 = 0;
        while (true) {
            s = self.seq.load(.acquire);
            if ((s & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            if (self.seq.cmpxchgWeak(s, s + 1, .acq_rel, .monotonic) == null) break;
        }
        inline for (0..4) |i| self.words[i].store(raw[i], .release);
        self.seq.store(s + 2, .release);
    }

    pub fn read(self: *const StepMetricsTap) ?OecpStepMetrics {
        var tries: u32 = 0;
        while (tries < 64) : (tries += 1) {
            const before = self.seq.load(.acquire);
            if ((before & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            var raw: [4]u64 = undefined;
            inline for (0..4) |i| raw[i] = self.words[i].load(.acquire);
            const after = self.seq.load(.acquire);
            if (before == after) return unpackWords(raw);
        }
        return null;
    }
};

test "oecp_metrics: StepMetricsTap concurrent writers and readers are race-free with zero torn reads" {
    const t = std.testing;
    var tap: StepMetricsTap = .{};
    var done: std.atomic.Value(bool) = .init(false);
    var reads_ok: std.atomic.Value(u64) = .init(0);
    var torn: std.atomic.Value(u64) = .init(0);
    var readers_ready: std.atomic.Value(u32) = .init(0);

    const Writer = struct {
        tap: *StepMetricsTap,
        base: u32,
        fn run(self: @This()) void {
            var i: u32 = 1;
            while (i <= 20_000) : (i += 1) {
                const tag = self.base + i;
                self.tap.publish(.{
                    .logit_margin = @floatFromInt(tag),
                    .top1_prob = @floatFromInt(tag + 1),
                    .entropy_nats = @floatFromInt(tag + 2),
                    .valid_flags = tag,
                    .kv_bytes_used = @as(u64, tag) * 4096,
                    .decode_us = @as(u64, tag) * 17,
                });
                // Yield so readers scheduled after thread creation observe the stress snapshots.
                if ((i & 0xff) == 0) std.Thread.yield() catch {};
            }
        }
    };
    const Reader = struct {
        tap: *const StepMetricsTap,
        done: *std.atomic.Value(bool),
        reads_ok: *std.atomic.Value(u64),
        torn: *std.atomic.Value(u64),
        ready: *std.atomic.Value(u32),
        fn run(self: @This()) void {
            _ = self.ready.fetchAdd(1, .release);
            while (!self.done.load(.acquire)) {
                if (self.tap.read()) |snap| {
                    if (snap.valid_flags == 0) continue;
                    const tag = snap.valid_flags;
                    const ok = snap.logit_margin == @as(f32, @floatFromInt(tag)) and
                        snap.top1_prob == @as(f32, @floatFromInt(tag + 1)) and
                        snap.entropy_nats == @as(f32, @floatFromInt(tag + 2)) and
                        snap.kv_bytes_used == @as(u64, tag) * 4096 and
                        snap.decode_us == @as(u64, tag) * 17;
                    if (ok) {
                        _ = self.reads_ok.fetchAdd(1, .monotonic);
                    } else {
                        _ = self.torn.fetchAdd(1, .monotonic);
                    }
                }
            }
        }
    };

    const r1 = try std.Thread.spawn(.{}, Reader.run, .{Reader{
        .tap = &tap,
        .done = &done,
        .reads_ok = &reads_ok,
        .torn = &torn,
        .ready = &readers_ready,
    }});
    const r2 = try std.Thread.spawn(.{}, Reader.run, .{Reader{
        .tap = &tap,
        .done = &done,
        .reads_ok = &reads_ok,
        .torn = &torn,
        .ready = &readers_ready,
    }});
    while (readers_ready.load(.acquire) != 2) std.Thread.yield() catch {};
    const w1 = try std.Thread.spawn(.{}, Writer.run, .{Writer{ .tap = &tap, .base = 100_000 }});
    const w2 = try std.Thread.spawn(.{}, Writer.run, .{Writer{ .tap = &tap, .base = 200_000 }});
    w1.join();
    w2.join();
    done.store(true, .release);
    r1.join();
    r2.join();

    try t.expectEqual(@as(u64, 0), torn.load(.acquire));
    try t.expect(reads_ok.load(.acquire) > 0);
}
