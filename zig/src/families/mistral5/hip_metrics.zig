//! Prometheus `/metrics` (`tensorfold:*`) and `/health` JSON counters for `agent-storage` discovery.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ServerMetrics = struct {
    prompt_tokens_total: std.atomic.Value(u64) = .init(0),
    generation_tokens_total: std.atomic.Value(u64) = .init(0),
    prefix_cache_hits_total: std.atomic.Value(u64) = .init(0),
    requests_running: std.atomic.Value(u64) = .init(0),
    requests_waiting: std.atomic.Value(u64) = .init(0),
    kv_used_tokens: std.atomic.Value(u64) = .init(0),
    kv_cap_tokens: u64 = 1,

    pub fn init(kv_cap_tokens: u64) ServerMetrics {
        return .{ .kv_cap_tokens = @max(kv_cap_tokens, 1) };
    }

    pub fn addPrompt(self: *ServerMetrics, n: u64) void { _ = self.prompt_tokens_total.fetchAdd(n, .monotonic); }
    pub fn addGen(self: *ServerMetrics, n: u64) void { _ = self.generation_tokens_total.fetchAdd(n, .monotonic); }
    pub fn addPrefixHit(self: *ServerMetrics, n: u64) void { _ = self.prefix_cache_hits_total.fetchAdd(n, .monotonic); }
    pub fn incRunning(self: *ServerMetrics) void { _ = self.requests_running.fetchAdd(1, .monotonic); }
    pub fn decRunning(self: *ServerMetrics) void { _ = self.requests_running.fetchSub(1, .monotonic); }
    pub fn incWaiting(self: *ServerMetrics) void { _ = self.requests_waiting.fetchAdd(1, .monotonic); }
    pub fn decWaiting(self: *ServerMetrics) void { _ = self.requests_waiting.fetchSub(1, .monotonic); }

    pub fn kvRatio(self: *const ServerMetrics) f64 {
        const used = self.kv_used_tokens.load(.monotonic);
        const r = @as(f64, @floatFromInt(used)) / @as(f64, @floatFromInt(self.kv_cap_tokens));
        return std.math.clamp(r, 0.0, 1.0);
    }

    pub fn formatPrometheus(self: *const ServerMetrics, a: Allocator, model_id: []const u8) ![]u8 {
        return std.fmt.allocPrint(
            a,
            "# HELP tensorfold:generation_tokens_total Total generated tokens.\n" ++
                "# TYPE tensorfold:generation_tokens_total counter\n" ++
                "tensorfold:generation_tokens_total{{model=\"{s}\"}} {d}\n" ++
                "# HELP tensorfold:prompt_tokens_total Total prompt tokens.\n" ++
                "# TYPE tensorfold:prompt_tokens_total counter\n" ++
                "tensorfold:prompt_tokens_total{{model=\"{s}\"}} {d}\n" ++
                "# HELP tensorfold:prefix_cache_hits_total Total prompt tokens served from prefix cache.\n" ++
                "# TYPE tensorfold:prefix_cache_hits_total counter\n" ++
                "tensorfold:prefix_cache_hits_total{{model=\"{s}\"}} {d}\n" ++
                "# HELP tensorfold:kv_cache_usage_ratio Active hot KV cache usage ratio (0-1).\n" ++
                "# TYPE tensorfold:kv_cache_usage_ratio gauge\n" ++
                "tensorfold:kv_cache_usage_ratio{{model=\"{s}\"}} {d:.4}\n" ++
                "# HELP tensorfold:requests_running Requests currently executing.\n" ++
                "# TYPE tensorfold:requests_running gauge\n" ++
                "tensorfold:requests_running{{model=\"{s}\"}} {d}\n" ++
                "# HELP tensorfold:requests_waiting Requests waiting for a slot.\n" ++
                "# TYPE tensorfold:requests_waiting gauge\n" ++
                "tensorfold:requests_waiting{{model=\"{s}\"}} {d}\n",
            .{
                model_id, self.generation_tokens_total.load(.monotonic),
                model_id, self.prompt_tokens_total.load(.monotonic),
                model_id, self.prefix_cache_hits_total.load(.monotonic),
                model_id, self.kvRatio(),
                model_id, self.requests_running.load(.monotonic),
                model_id, self.requests_waiting.load(.monotonic),
            },
        );
    }

    pub fn formatHealthJson(self: *const ServerMetrics, a: Allocator, model_id: []const u8) ![]u8 {
        return std.fmt.allocPrint(
            a,
            "{{\"status\":\"ok\",\"engine\":\"tensorfold\",\"model\":\"{s}\"," ++
                "\"completion_tokens_total\":{d},\"prompt_tokens_total\":{d}," ++
                "\"prefix_cache_hits_total\":{d},\"requests_running\":{d},\"requests_waiting\":{d}}}",
            .{
                model_id,
                self.generation_tokens_total.load(.monotonic),
                self.prompt_tokens_total.load(.monotonic),
                self.prefix_cache_hits_total.load(.monotonic),
                self.requests_running.load(.monotonic),
                self.requests_waiting.load(.monotonic),
            },
        );
    }
};

test "hip_metrics: emits tensorfold Prometheus series and /health JSON counters" {
    const a = std.testing.allocator;
    var m = ServerMetrics.init(1000);
    m.addPrompt(500);
    m.addPrefixHit(400);
    m.addGen(128);
    m.incRunning();
    _ = m.kv_used_tokens.fetchAdd(250, .monotonic);

    const prom = try m.formatPrometheus(a, "mistral5-nano");
    defer a.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "tensorfold:generation_tokens_total{model=\"mistral5-nano\"} 128") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "tensorfold:prompt_tokens_total{model=\"mistral5-nano\"} 500") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "tensorfold:prefix_cache_hits_total{model=\"mistral5-nano\"} 400") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "tensorfold:kv_cache_usage_ratio{model=\"mistral5-nano\"} 0.2500") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "tensorfold:requests_running{model=\"mistral5-nano\"} 1") != null);

    const health = try m.formatHealthJson(a, "mistral5-nano");
    defer a.free(health);
    try std.testing.expect(std.mem.indexOf(u8, health, "\"engine\":\"tensorfold\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, health, "\"completion_tokens_total\":128") != null);
    try std.testing.expect(std.mem.indexOf(u8, health, "\"requests_running\":1") != null);
}
