//! Prometheus text for GET /metrics, family for family as the Python server writes it.
const std = @import("std");
const process = @import("process_memory.zig");
const resident = @import("process_resident.zig");
const api = @import("engine_api");
const prefix = "tensorfold:";
/// Upper edges shared by the request and time-to-first-token histograms; +Inf is added when rendered.
pub const buckets = [_]f64{ 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0 };
/// Prompt sizes in tokens: vLLM's 1-2-5 series for vllm:request_prompt_tokens, up to a 1M-token window.
pub const prompt_buckets = [_]f64{ 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000 };
pub const tpot_buckets = [_]f64{ 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0 };
fn HistogramType(comptime edges: []const f64) type {
    return struct {
        pub const bucket_edges = edges;
        counts: [edges.len + 1]u64 = @splat(0),
        total: f64 = 0,
        n: u64 = 0,
        pub fn observe(h: *@This(), raw: f64) void {
            const value = @max(0, raw);
            h.n += 1;
            h.total += value;
            for (edges, 0..) |edge, i| if (value <= edge) {
                h.counts[i] += 1;
                return;
            };
            h.counts[edges.len] += 1;
        }
    };
}
pub const Histogram = HistogramType(&buckets);
pub const TpotHistogram = HistogramType(&tpot_buckets);
pub const PromptHistogram = HistogramType(&prompt_buckets);
/// Counters of finished requests; gauges are read from the engine at scrape time.
pub const Metrics = struct {
    gpa: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    prompt: u64 = 0,
    cached: u64 = 0,
    generation: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    draft_sources: api.DraftBreakdown = .{},
    rounds: u64 = 0,
    kept_unoffered: u64 = 0,
    kept_malformed: u64 = 0,
    disconnects: u64 = 0,
    cache: @import("cache_why.zig").Counts = .{}, // finished requests by prompt-cache reason (#3686)
    latency: Histogram = .{},
    ttft: Histogram = .{},
    decode: Histogram = .{},
    prefill: Histogram = .{},
    tpot: TpotHistogram = .{},
    prompt_len: PromptHistogram = .{}, // each finished request's prompt tokens, cached ones included
    queue: Histogram = .{}, // seconds from submission to admission, noted only under `phases`
    phases: bool = false, // TENSORFOLD_PHASE_METRICS=1: the queue histogram renders
    requests: std.ArrayList(struct { key: []const u8, status: u16, count: u64 }) = .empty,

    pub fn deinit(m: *Metrics) void {
        for (m.requests.items) |r| m.gpa.free(r.key);
        m.requests.deinit(m.gpa);
    }

    pub fn note(m: *Metrics, io: std.Io, prompt: usize, cached: usize, generation: usize, drafted: u64, accepted: u64, rounds: u64, latency: f64, ttft: ?f64, decode: ?f64, prefill: ?f64, tpot: ?f64) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.prompt += prompt;
        m.cached += cached;
        m.generation += generation;
        m.drafted += drafted;
        m.accepted += accepted;
        m.rounds += rounds;
        m.latency.observe(latency);
        if (ttft) |t| m.ttft.observe(t);
        if (decode) |d| m.decode.observe(d);
        if (prefill) |p| m.prefill.observe(p);
        if (tpot) |t| m.tpot.observe(t);
        m.prompt_len.observe(@floatFromInt(prompt));
    }

    /// One finished request's per-source speculative draft counters (head, copy, grammar).
    pub fn noteDraftSources(m: *Metrics, io: std.Io, sources: api.DraftBreakdown) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.draft_sources.add(sources);
    }

    /// One finished request's wait for admission; nothing is kept unless the phase families are on.
    pub fn noteQueue(m: *Metrics, io: std.Io, queued: f64) void {
        if (!m.phases) return;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.queue.observe(queued);
    }

    pub fn tpotValue(_: *const Metrics, first: ?i96, last: ?i96, generated: usize) ?f64 {
        if (generated < 2 or first == null or last == null) return null;
        return @max(0, @as(f64, @floatFromInt(last.? - first.?)) / 1e9) / @as(f64, @floatFromInt(generated - 1));
    }

    /// One HTTP reply under its key label, counted once per request.
    pub fn httpRequest(m: *Metrics, io: std.Io, key: []const u8, status: u16) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        for (m.requests.items) |*r| if (r.status == status and std.mem.eql(u8, r.key, key)) {
            r.count += 1;
            return;
        };
        const owned = m.gpa.dupe(u8, key) catch return;
        m.requests.append(m.gpa, .{ .key = owned, .status = status, .count = 1 }) catch m.gpa.free(owned);
    }

    /// One finished request's prompt-cache reason, from an engine whose store says one.
    pub fn noteCache(m: *Metrics, io: std.Io, w: api.prompt_cache.why.Why) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.cache.note(w);
    }

    pub fn disconnected(m: *Metrics, io: std.Io) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.disconnects += 1;
    }

    /// Tool-call envelopes a finished reply kept as text, by an unoffered name and by malformed markup.
    pub fn keptToolCalls(m: *Metrics, io: std.Io, unoffered: usize, malformed: usize) void {
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        m.kept_unoffered += unoffered;
        m.kept_malformed += malformed;
    }

    /// What the ledger says of an engine that cannot render live: parked (no engine values), or its last counts.
    pub const Parked = struct { parked: bool = false, running: u32 = 0, waiting: u32 = 0, generation: u64 = 0 };

    /// The scrape body without an engine read: the request and process families, and no engine value while parked.
    pub fn renderParked(m: *Metrics, io: std.Io, w: *std.Io.Writer, view: Parked) !void {
        var snap: Metrics = undefined;
        const requests = blk: {
            m.mutex.lockUncancelable(io);
            defer m.mutex.unlock(io);
            snap = m.*;
            break :blk try m.gpa.dupe(@TypeOf(m.requests.items[0]), m.requests.items);
        };
        defer m.gpa.free(requests);
        if (requests.len > 0) {
            try family(w, "requests_total", "counter", "HTTP replies by API key label and status.");
            for (requests) |r| try w.print("{s}requests_total{{key=\"{s}\",status=\"{d}\"}} {d}\n", .{ prefix, r.key, r.status, r.count });
        }
        if (!view.parked) {
            try gauge(w, "requests_running", "gauge", "Requests in prefill or decode.", view.running);
            try gauge(w, "requests_waiting", "gauge", "Requests queued or held until a lane is free.", view.waiting);
            try gauge(w, "generation_tokens_running", "gauge", "Generated tokens held by live streams.", view.generation);
        }
        try gauge(w, "prompt_tokens_total", "counter", "Prompt tokens of finished requests.", snap.prompt);
        try gauge(w, "generation_tokens_total", "counter", "Generated tokens of finished requests.", snap.generation);
        try gauge(w, "mtp_drafted_total", "counter", "Draft tokens verified on finished requests.", snap.drafted);
        try gauge(w, "mtp_accepted_total", "counter", "Draft tokens kept on finished requests.", snap.accepted);
        try @import("draft_metrics.zig").render(w, prefix, snap.draft_sources);
        try gauge(w, "kept_tool_calls_unoffered_total", "counter", "Tool-call envelopes kept as text because they named a tool the request did not offer.", snap.kept_unoffered);
        try gauge(w, "kept_tool_calls_malformed_total", "counter", "Tool-call envelopes kept as text because their markup did not parse.", snap.kept_malformed);
        try histogram(w, "request_latency_seconds", "Seconds from arrival to the reply leaving.", snap.latency);
        try histogram(w, "time_to_first_token_seconds", "Seconds from arrival to the first generated token.", snap.ttft);
        try histogram(w, "request_decode_seconds", "Seconds a finished request spent decoding. Its sum over generation_tokens_total is the decode rate.", snap.decode);
        try histogram(w, "request_time_per_output_token_seconds", "Seconds from the first generated token to the last, divided by the tokens less one.", snap.tpot);
        try gauge(w, "decode_rounds_total", "counter", "Decode rounds used by finished requests.", snap.rounds);
        try histogram(w, "request_prefill_seconds", "Seconds a finished request's prompt pass took.", snap.prefill);
        if (snap.phases) try histogram(w, "request_queue_seconds", "Seconds a finished request waited before admission.", snap.queue);
        try processGauges(w, process.read());
        try residentGauges(w, resident.read(io));
        if (!view.parked) {
            try gauge(w, "num_requests_running", "gauge", "Requests in prefill or decode. A mirror of tensorfold:requests_running.", view.running);
            try gauge(w, "num_requests_waiting", "gauge", "Requests queued or held until a lane is free. A mirror of tensorfold:requests_waiting.", view.waiting);
        }
        try histogram(w, "e2e_request_latency_seconds", "Seconds from arrival to the reply leaving, under vLLM's name.", snap.latency);
        try histogram(w, "request_decode_time_seconds", "Seconds a finished request spent decoding, under vLLM's name.", snap.decode);
        try histogram(w, "request_prefill_time_seconds", "Seconds a finished request's prompt pass took, under vLLM's name.", snap.prefill);
        try histogram(w, "request_prompt_tokens", "Prompt tokens of each finished request, cached ones included, under vLLM's name.", snap.prompt_len);
        if (snap.phases) try histogram(w, "request_queue_time_seconds", "Seconds a finished request waited before admission, under vLLM's name.", snap.queue);
        try gauge(w, "client_disconnections_total", "counter", "Requests a client left before the reply left the server.", snap.disconnects);
    }

    /// The scrape body, ending in a newline.
    pub fn render(m: *Metrics, io: std.Io, w: *std.Io.Writer, status: api.Status, streams: []const u32, info: api.Info, memory: ?api.Memory, window: u32) !void {
        var snap: Metrics = undefined;
        const requests = blk: {
            m.mutex.lockUncancelable(io);
            defer m.mutex.unlock(io);
            snap = m.*;
            break :blk try m.gpa.dupe(@TypeOf(m.requests.items[0]), m.requests.items);
        };
        defer m.gpa.free(requests);
        std.mem.sort(@TypeOf(requests[0]), requests, {}, struct {
            fn less(_: void, x: @TypeOf(requests[0]), y: @TypeOf(requests[0])) bool {
                const o = std.mem.order(u8, x.key, y.key);
                return o == .lt or (o == .eq and x.status < y.status);
            }
        }.less);
        if (requests.len > 0) {
            try family(w, "requests_total", "counter", "HTTP replies by API key label and status.");
            for (requests) |r| try w.print("{s}requests_total{{key=\"{s}\",status=\"{d}\"}} {d}\n", .{ prefix, r.key, r.status, r.count });
        }
        try gauge(w, "requests_running", "gauge", "Requests in prefill or decode.", status.running);
        try gauge(w, "requests_waiting", "gauge", "Requests queued or held until a lane is free.", status.waiting);
        try gauge(w, "generation_tokens_running", "gauge", "Generated tokens held by live streams.", status.generation_tokens);
        try gauge(w, "prompt_tokens_total", "counter", "Prompt tokens of finished requests.", snap.prompt);
        if (info.prompt_cache_capacity) |c| {
            try gauge(w, "prompt_cache_budget_bytes", "gauge", "Startup budget for retained prompt states.", c.budget_bytes);
            try gauge(w, "prompt_cache_minimum_state_bytes", "gauge", "Smallest planned retained state, with the family's admission rounding.", c.minimum_state_bytes);
            try gauge(w, "prompt_cache_can_keep_state", "gauge", "Startup budget holds at least one planned state; not current occupancy.", @intFromBool(c.budget_bytes >= c.minimum_state_bytes));
        }
        if (status.prompt_cache) |c| {
            try gauge(w, "prompt_cache_states", "gauge", "All retained prompt states, including long-message interior cuts.", c.states);
            try gauge(w, "prompt_cache_bytes", "gauge", "Storage held by retained prompt states and spare buffers, inside their budget.", c.bytes);
            for (@TypeOf(c).miss_reason_names, c.miss_reasons) |reason, v| if (v > 0)
                try w.print("{s}prompt_cache_miss_total{{reason=\"{s}\"}} {d}\n", .{ prefix, reason, v });
        }
        const keeps = info.prompt_cache;
        if (keeps) try gauge(w, "prompt_tokens_cached_total", "counter", "Prompt tokens of finished requests restored from kept prompt states.", snap.cached);
        if (keeps) try snap.cache.render(w, prefix);
        try gauge(w, "generation_tokens_total", "counter", "Generated tokens of finished requests.", snap.generation);
        const live = streams[0..@min(status.streams, streams.len)];
        try family(w, "kv_cache_usage_ratio", "gauge", "Tokens in a stream cache divided by that stream's context window.");
        try pools(w, "kv_cache_usage_ratio", "pool", live, window);
        try gauge(w, "mtp_drafted_total", "counter", "Draft tokens verified on finished requests.", snap.drafted);
        try gauge(w, "mtp_accepted_total", "counter", "Draft tokens kept on finished requests.", snap.accepted);
        try @import("draft_metrics.zig").render(w, prefix, snap.draft_sources);
        try gauge(w, "kept_tool_calls_unoffered_total", "counter", "Tool-call envelopes kept as text because they named a tool the request did not offer.", snap.kept_unoffered);
        try gauge(w, "kept_tool_calls_malformed_total", "counter", "Tool-call envelopes kept as text because their markup did not parse.", snap.kept_malformed);
        try histogram(w, "request_latency_seconds", "Seconds from arrival to the reply leaving.", snap.latency);
        try histogram(w, "time_to_first_token_seconds", "Seconds from arrival to the first generated token.", snap.ttft);
        try histogram(w, "request_decode_seconds", "Seconds a finished request spent decoding. Its sum over generation_tokens_total is the decode rate.", snap.decode);
        try histogram(w, "request_time_per_output_token_seconds", "Seconds from the first generated token to the last, divided by the tokens less one.", snap.tpot);
        try gauge(w, "decode_rounds_total", "counter", "Decode rounds used by finished requests.", snap.rounds);
        try histogram(w, "request_prefill_seconds", "Seconds a finished request's prompt pass took.", snap.prefill);
        if (snap.phases) try histogram(w, "request_queue_seconds", "Seconds a finished request waited before admission.", snap.queue);
        try processGauges(w, process.read());
        try residentGauges(w, resident.read(io));
        if (memory) |mem| {
            try gauge(w, "device_memory_bytes", "gauge", "Device memory the engine holds now: weights, caches and live streams; only where the backend counts it (CUDA).", mem.active);
            try gauge(w, "device_memory_peak_bytes", "gauge", "The most device memory the engine has held since start or the last /health?reset_peak=1.", mem.peak);
            try gauge(w, "pinned_memory_bytes", "gauge", "Pinned host memory the engine holds now: staging buffers and windows; only where the backend counts it (CUDA).", mem.pinned);
        }
        try gauge(w, "num_requests_running", "gauge", "Requests in prefill or decode. A mirror of tensorfold:requests_running.", status.running);
        try gauge(w, "num_requests_waiting", "gauge", "Requests queued or held until a lane is free. A mirror of tensorfold:requests_waiting.", status.waiting);
        try family(w, "kv_cache_usage_perc", "gauge", "A stream's cache occupancy under vLLM's name; same streams and ratios as tensorfold:kv_cache_usage_ratio.");
        try pools(w, "kv_cache_usage_perc", "stream", live, window);
        try gauge(w, "spec_decode_num_draft_tokens_total", "counter", "Draft tokens verified on finished requests, this server's single draft counter.", snap.drafted);
        try gauge(w, "spec_decode_num_accepted_tokens_total", "counter", "Draft tokens kept on finished requests.", snap.accepted);
        if (keeps) {
            try gauge(w, "prefix_cache_queries_total", "counter", "Prompt tokens of finished requests, looked up in the kept prompt states, under vLLM's name.", snap.prompt);
            try gauge(w, "prefix_cache_hits_total", "counter", "Prompt tokens of finished requests restored from kept prompt states, under vLLM's name.", snap.cached);
        }
        try histogram(w, "e2e_request_latency_seconds", "Seconds from arrival to the reply leaving, under vLLM's name.", snap.latency);
        try histogram(w, "request_decode_time_seconds", "Seconds a finished request spent decoding, under vLLM's name.", snap.decode);
        try histogram(w, "request_prefill_time_seconds", "Seconds a finished request's prompt pass took, under vLLM's name.", snap.prefill);
        try histogram(w, "request_prompt_tokens", "Prompt tokens of each finished request, cached ones included, under vLLM's name.", snap.prompt_len);
        if (snap.phases) try histogram(w, "request_queue_time_seconds", "Seconds a finished request waited before admission, under vLLM's name.", snap.queue);
        try gauge(w, "client_disconnections_total", "counter", "Requests a client left before the reply left the server.", snap.disconnects);
        if (status.preemptions) |p| try gauge(w, "preemptions_total", "counter", "Requests that had to give a lane up to a later one.", p);
    }
};

fn family(w: *std.Io.Writer, name: []const u8, kind: []const u8, help: []const u8) !void {
    try w.print("# HELP {s}{s} {s}\n# TYPE {s}{s} {s}\n", .{ prefix, name, help, prefix, name, kind });
}

fn gauge(w: *std.Io.Writer, name: []const u8, kind: []const u8, help: []const u8, value: u64) !void {
    try family(w, name, kind, help);
    try w.print("{s}{s} {d}\n", .{ prefix, name, value });
}

fn processGauges(w: *std.Io.Writer, sample: ?process.Snapshot) !void {
    const p = sample orelse return;
    try gauge(w, "process_footprint_bytes", "gauge", "Current OS physical footprint including Metal buffers (macOS).", p.physical_footprint_bytes);
    try gauge(w, "process_footprint_peak_bytes", "gauge", "Kernel lifetime peak physical footprint including Metal buffers; never reset by health (macOS).", p.lifetime_peak_physical_footprint_bytes);
}

fn residentGauges(w: *std.Io.Writer, sample: ?resident.Snapshot) !void {
    const r = sample orelse return;
    if (r.resident_bytes) |b| try gauge(w, "process_resident_bytes", "gauge", "Current resident set (VmRSS); device memory is not in it, so it is not a physical footprint (Linux).", b);
    if (r.anon_bytes) |b| try gauge(w, "process_resident_anon_bytes", "gauge", "Current resident anonymous memory (RssAnon): heap, stacks and private maps (Linux).", b);
    if (r.file_bytes) |b| try gauge(w, "process_resident_file_bytes", "gauge", "Current resident file-backed memory (RssFile): the binary, libraries and mapped files (Linux).", b);
    if (r.shmem_bytes) |b| try gauge(w, "process_resident_shmem_bytes", "gauge", "Current resident shared memory (RssShmem): System V shared memory, tmpfs maps and shared anonymous maps (Linux).", b);
    if (r.peak_bytes) |b| try gauge(w, "process_resident_peak_bytes", "gauge", "Kernel lifetime peak resident set (VmHWM); never reset by health (Linux).", b);
}

test "process gauges omit unknown samples and keep current and lifetime peak distinct" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try processGauges(&out.writer, null);
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
    try processGauges(&out.writer, .{ .physical_footprint_bytes = 0, .lifetime_peak_physical_footprint_bytes = 12 });
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold:process_footprint_bytes 0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tensorfold:process_footprint_peak_bytes 12\n") != null);
}

test "resident gauges render each count the kernel reports, and only those" {
    var all: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer all.deinit();
    try residentGauges(&all.writer, .{ .resident_bytes = 4 << 30, .anon_bytes = 3 << 30, .file_bytes = 768 << 20, .shmem_bytes = 256 << 20, .peak_bytes = 5 << 30 });
    const body = all.written();
    try std.testing.expect(std.mem.indexOf(u8, body, "# TYPE tensorfold:process_resident_bytes gauge\ntensorfold:process_resident_bytes 4294967296\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:process_resident_anon_bytes 3221225472\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:process_resident_file_bytes 805306368\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:process_resident_shmem_bytes 268435456\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:process_resident_peak_bytes 5368709120\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "process_footprint") == null); // not a footprint
    var old: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer old.deinit();
    try residentGauges(&old.writer, null);
    try std.testing.expectEqual(@as(usize, 0), old.written().len);
    try residentGauges(&old.writer, .{ .resident_bytes = 1 << 20, .peak_bytes = 2 << 20 }); // a kernel before 4.5
    try std.testing.expect(std.mem.indexOf(u8, old.written(), "tensorfold:process_resident_bytes 1048576\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, old.written(), "process_resident_anon_bytes") == null);
    try std.testing.expect(std.mem.indexOf(u8, old.written(), "process_resident_shmem_bytes") == null);
    try std.testing.expect(std.mem.indexOf(u8, old.written(), "tensorfold:process_resident_peak_bytes 2097152\n") != null);
}

test "only a Linux scrape reports the resident set, parked or not, and never as the footprint" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    const stub: RenderStub = .{};
    var live: std.Io.Writer.Allocating = .init(gpa);
    defer live.deinit();
    try m.render(std.testing.io, &live.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    var parked: std.Io.Writer.Allocating = .init(gpa);
    defer parked.deinit();
    try m.renderParked(std.testing.io, &parked.writer, .{});
    for ([_][]const u8{ live.written(), parked.written() }) |body| {
        if (@import("builtin").os.tag != .linux) {
            try std.testing.expect(std.mem.indexOf(u8, body, "process_resident_") == null);
            continue;
        }
        try std.testing.expect(std.mem.indexOf(u8, body, "process_footprint_bytes") == null);
        const rss = try scraped(body, "\ntensorfold:process_resident_bytes ");
        try std.testing.expect(rss > 0);
        try std.testing.expect(try scraped(body, "\ntensorfold:process_resident_peak_bytes ") >= rss);
        try std.testing.expect(std.mem.indexOf(u8, body, "\ntensorfold:process_resident_anon_bytes ") != null);
    }
}

/// The number after `head` in a rendered body.
fn scraped(body: []const u8, head: []const u8) !u64 {
    const at = std.mem.indexOf(u8, body, head) orelse return error.NoGauge;
    const rest = body[at + head.len ..];
    return std.fmt.parseUnsigned(u64, rest[0 .. std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len], 10);
}

fn pools(w: *std.Io.Writer, name: []const u8, label: []const u8, lengths: []const u32, window: u32) !void {
    if (lengths.len == 0) return w.print("{s}{s}{{{s}=\"0\"}} 0\n", .{ prefix, name, label });
    for (lengths, 0..) |n, i| {
        const ratio: f64 = if (window == 0) 0 else @min(1.0, @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(window)));
        var buf: [40]u8 = undefined;
        try w.print("{s}{s}{{{s}=\"{d}\"}} {s}\n", .{ prefix, name, label, i, num(&buf, ratio) });
    }
}

fn histogram(w: *std.Io.Writer, name: []const u8, help: []const u8, h: anytype) !void {
    try w.print("# HELP {s}{s} {s}\n# TYPE {s}{s} histogram\n", .{ prefix, name, help, prefix, name });
    var cumulative: u64 = 0;
    const edges = @TypeOf(h).bucket_edges;
    for (edges, 0..) |edge, i| {
        cumulative += h.counts[i];
        var buf: [40]u8 = undefined;
        try w.print("{s}{s}_bucket{{le=\"{s}\"}} {d}\n", .{ prefix, name, trimmed(&buf, edge, 4), cumulative });
    }
    try w.print("{s}{s}_bucket{{le=\"+Inf\"}} {d}\n", .{ prefix, name, cumulative + h.counts[edges.len] });
    var buf: [40]u8 = undefined;
    try w.print("{s}{s}_sum {s}\n{s}{s}_count {d}\n", .{ prefix, name, num(&buf, h.total), prefix, name, h.n });
}

/// ``_num``: an integral value as an int, else six decimals without trailing zeros.
fn num(buf: []u8, value: f64) []const u8 {
    if (value == @trunc(value) and @abs(value) < 1e18) return std.fmt.bufPrint(buf, "{d}", .{@as(i64, @intFromFloat(value))}) catch "0";
    return trimmed(buf, value, 6);
}

fn trimmed(buf: []u8, value: f64, comptime places: u8) []const u8 {
    const text = std.fmt.bufPrint(buf, "{d:." ++ std.fmt.comptimePrint("{d}", .{places}) ++ "}", .{value}) catch return "0";
    return std.mem.trimEnd(u8, std.mem.trimEnd(u8, text, "0"), ".");
}

test "edges and numbers" {
    var buf: [40]u8 = undefined;
    try std.testing.expectEqualStrings("0.01", trimmed(&buf, 0.01, 4));
    try std.testing.expectEqualStrings("120", trimmed(&buf, 120.0, 4));
    try std.testing.expectEqualStrings("0.333333", num(&buf, 1.0 / 3.0));
    try std.testing.expectEqualStrings("2", num(&buf, 2.0));
}

test "metrics record rounds prefill and per-token timing" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    m.note(std.testing.io, 10, 0, 3, 0, 0, 2, 1.0, null, null, 0.25, m.tpotValue(1_000_000_000, 1_024_000_000, 3));
    try std.testing.expectEqual(@as(u64, 2), m.rounds);
    try std.testing.expectEqual(@as(u64, 1), m.prefill.n);
    try std.testing.expectEqual(@as(u64, 1), m.tpot.n);
    try std.testing.expectEqual(@as(u64, 1), m.prefill.counts[3]);
    try std.testing.expectEqual(@as(u64, 1), m.tpot.counts[4]);
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try histogram(&out.writer, "request_prefill_seconds", "prefill", m.prefill);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "request_prefill_seconds_sum 0.25") != null);
}

const RenderStub = struct {
    info_value: api.Info = .{},
    status_value: api.Status = .{ .running = 1, .waiting = 2, .generation_tokens = 3 },
    memory_value: ?api.Memory = null,
};

test "render exposes live counters, rounds, prefill and TPOT without cache family" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    m.note(std.testing.io, 10, 0, 3, 0, 0, 2, 1.0, null, null, 0.25, m.tpotValue(1_000_000_000, 3_000_000_000, 3));
    var stub: RenderStub = .{};
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try m.render(std.testing.io, &out.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    const body = out.written();
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:generation_tokens_running 3") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:decode_rounds_total 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_prefill_seconds_sum 0.25") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_time_per_output_token_seconds_sum 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "prompt_tokens_cached_total") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "prefix_cache_hits_total") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "device_memory_bytes") == null); // unknown memory: no gauge
    try std.testing.expect(std.mem.indexOf(u8, body, "pinned_memory_bytes") == null);
    stub.memory_value = .{ .active = 7 << 30, .peak = 8 << 30, .pinned = 1 << 30 };
    var known: std.Io.Writer.Allocating = .init(gpa);
    defer known.deinit();
    try m.render(std.testing.io, &known.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try std.testing.expect(std.mem.indexOf(u8, known.written(), "tensorfold:device_memory_bytes 7516192768\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, known.written(), "tensorfold:device_memory_peak_bytes 8589934592\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, known.written(), "tensorfold:pinned_memory_bytes 1073741824\n") != null);
}

test "render counts restored prompt tokens where the engine keeps prompt states" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    m.note(std.testing.io, 100, 0, 3, 0, 0, 2, 1.0, null, null, null, null);
    m.note(std.testing.io, 120, 96, 3, 0, 0, 2, 1.0, null, null, null, null);
    const stub: RenderStub = .{ .info_value = .{ .prompt_cache = true } };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try m.render(std.testing.io, &out.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    const body = out.written();
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:prompt_tokens_total 220\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:prompt_tokens_cached_total 96\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:prefix_cache_queries_total 220\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:prefix_cache_hits_total 96\n") != null);
    // each request's whole prompt lands in vLLM's request_prompt_tokens histogram
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_prompt_tokens_bucket{le=\"50\"} 0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_prompt_tokens_bucket{le=\"100\"} 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_prompt_tokens_bucket{le=\"200\"} 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tensorfold:request_prompt_tokens_sum 220\ntensorfold:request_prompt_tokens_count 2\n") != null);
}

test "metrics snapshot allocation failure releases the mutex" {
    const io = std.testing.io;
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const gpa = failing.allocator();
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    m.httpRequest(io, "client", 200);
    try std.testing.expectEqual(@as(usize, 1), m.requests.items.len);
    const stub: RenderStub = .{};
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    failing.fail_index = failing.alloc_index;
    try std.testing.expectError(error.OutOfMemory, m.render(io, &out.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096));
    const available = m.mutex.tryLock();
    // No other thread uses m: either tryLock acquired it, or render retained it.
    m.mutex.unlock(io);
    // Release before asserting so the unfixed regression terminates without blocking.
    try std.testing.expect(available);
    try std.testing.expect(failing.has_induced_failure);
    failing.fail_index = std.math.maxInt(usize);
    m.httpRequest(io, "client", 200);
    m.note(io, 10, 0, 3, 0, 0, 2, 1.0, null, null, 0.25, null);
    try m.render(io, &out.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "requests_total{key=\"client\",status=\"200\"} 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "prompt_tokens_total 10") != null);
}

test "request counter append failure frees its label" {
    var bytes: [1024]u8 = undefined;
    var buffer = std.heap.FixedBufferAllocator.init(&bytes);
    var failing = std.testing.FailingAllocator.init(buffer.allocator(), .{ .fail_index = 1 });
    const gpa = failing.allocator();
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    m.httpRequest(std.testing.io, "client", 200);
    try std.testing.expect(failing.has_induced_failure);
    try std.testing.expectEqual(@as(usize, 6), failing.allocated_bytes);
    try std.testing.expectEqual(@as(usize, 0), m.requests.items.len);
    try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);

    failing.fail_index = std.math.maxInt(usize);
    m.httpRequest(std.testing.io, "client", 200);
    try std.testing.expectEqual(@as(usize, 1), m.requests.items.len);
    try std.testing.expectEqualStrings("client", m.requests.items[0].key);
    const allocations = failing.allocations;
    m.httpRequest(std.testing.io, "client", 200);
    try std.testing.expectEqual(@as(u64, 2), m.requests.items[0].count);
    try std.testing.expectEqual(allocations, failing.allocations);
}

test "metrics expose cache budget, minimum and inability to retain a state" {
    var m: Metrics = .{ .gpa = std.testing.allocator };
    defer m.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const info: api.Info = .{ .prompt_cache = true, .prompt_cache_capacity = .{ .budget_bytes = 322122547, .minimum_state_bytes = 384 << 20 } };
    try m.render(std.testing.io, &out.writer, .{}, &.{}, info, null, 262144);
    for ([_][]const u8{ "tensorfold:prompt_cache_budget_bytes 322122547\n", "tensorfold:prompt_cache_minimum_state_bytes 402653184\n", "tensorfold:prompt_cache_can_keep_state 0\n" }) |line| try std.testing.expect(std.mem.indexOf(u8, out.written(), line) != null);
}

test "metrics count interior states in retained occupancy as well as restored tokens" {
    var m: Metrics = .{ .gpa = std.testing.allocator };
    defer m.deinit();
    m.note(std.testing.io, 131072, 129024, 1, 0, 0, 1, 1, null, null, null, null);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try m.render(std.testing.io, &out.writer, .{ .prompt_cache = .{ .states = 3, .bytes = 300000 } }, &.{}, .{ .prompt_cache = true }, null, 262144);
    for ([_][]const u8{ "tensorfold:prompt_cache_states 3\n", "tensorfold:prompt_cache_bytes 300000\n", "tensorfold:prompt_tokens_cached_total 129024\n", "tensorfold:prefix_cache_hits_total 129024\n" }) |line| {
        try std.testing.expect(std.mem.indexOf(u8, out.written(), line) != null);
    }
}

/// --stall-seconds' episode count, only while the sentinel is on: a stalled engine's scrape still carries it.
pub fn renderStalls(w: *std.Io.Writer, status: api.Status) !void {
    if (status.engine_stalls_total) |n| try gauge(w, "engine_stalls_total", "counter", "Engine rounds that stayed open past --stall-seconds.", n);
}

/// Admission's families, only when a flag turned it on; the reasons are fixed, so no request value becomes a label.
pub fn renderAdmission(w: *std.Io.Writer, snap: @import("request_admission.zig").Snapshot) !void {
    try gauge(w, "admission_inflight", "gauge", "Model requests holding an admission reservation.", snap.inflight);
    try gauge(w, "admission_inflight_peak", "gauge", "Most model requests holding reservations at once since start.", snap.peak);
    try gauge(w, "admission_principals", "gauge", "Keys (or the one keyless principal) holding reservations.", snap.principals);
    try gauge(w, "admission_rate_buckets", "gauge", "Per-key rate buckets kept, idle ones refilling included.", snap.rate_buckets);
    try gauge(w, "admission_accepted_total", "counter", "Model requests admitted before their body was read.", snap.admitted);
    try family(w, "admission_rejected_total", "counter", "Model requests refused with 429, by reason.");
    for ([_][]const u8{ "global_limit", "key_limit", "principal_capacity", "rate_limit" }, [_]u64{
        snap.rejected_global, snap.rejected_key, snap.rejected_capacity, snap.rejected_rate,
    }) |reason, value| try w.print("{s}admission_rejected_total{{reason=\"{s}\"}} {d}\n", .{ prefix, reason, value });
}

test "admission metrics name each fixed reason and the reservations held" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try renderAdmission(&out.writer, .{
        .inflight = 2,
        .peak = 4,
        .principals = 1,
        .admitted = 10,
        .rejected_global = 3,
        .rejected_key = 5,
        .rejected_capacity = 0,
        .rejected_rate = 7,
        .rate_buckets = 3,
    });
    for ([_][]const u8{
        "tensorfold:admission_inflight 2\n",                              "tensorfold:admission_inflight_peak 4\n",
        "tensorfold:admission_accepted_total 10\n",                       "tensorfold:admission_rejected_total{reason=\"global_limit\"} 3\n",
        "tensorfold:admission_rejected_total{reason=\"key_limit\"} 5\n",  "tensorfold:admission_rejected_total{reason=\"principal_capacity\"} 0\n",
        "tensorfold:admission_rejected_total{reason=\"rate_limit\"} 7\n", "tensorfold:admission_rate_buckets 3\n",
    }) |line| try std.testing.expect(std.mem.indexOf(u8, out.written(), line) != null);
}

test "the queue phase renders only when phase metrics are on, and adds nothing else" {
    const gpa = std.testing.allocator;
    var off: Metrics = .{ .gpa = gpa };
    var on: Metrics = .{ .gpa = gpa, .phases = true };
    for ([_]*Metrics{ &off, &on }) |m| {
        m.note(std.testing.io, 10, 0, 3, 0, 0, 2, 1.0, null, null, 0.25, null);
        m.noteQueue(std.testing.io, 0.3);
    }
    try std.testing.expectEqual(@as(u64, 0), off.queue.n);
    try std.testing.expectEqual(@as(u64, 1), on.queue.counts[4]); // 0.3 s falls under the 0.5 edge
    const stub: RenderStub = .{};
    var a: std.Io.Writer.Allocating = .init(gpa);
    defer a.deinit();
    var b: std.Io.Writer.Allocating = .init(gpa);
    defer b.deinit();
    try off.render(std.testing.io, &a.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try on.render(std.testing.io, &b.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try std.testing.expect(std.mem.indexOf(u8, a.written(), "request_queue") == null);
    try std.testing.expect(std.mem.indexOf(u8, b.written(), "tensorfold:request_queue_seconds_sum 0.3\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.written(), "tensorfold:request_queue_time_seconds_bucket{le=\"0.5\"} 1\n") != null);
    for ([_]*Metrics{ &off, &on }) |m| {
        var parked: std.Io.Writer.Allocating = .init(gpa);
        defer parked.deinit();
        try m.renderParked(std.testing.io, &parked.writer, .{ .parked = true });
        try std.testing.expectEqual(m.phases, std.mem.indexOf(u8, parked.written(), "request_queue_seconds_count 1\n") != null);
        try std.testing.expectEqual(m.phases, std.mem.indexOf(u8, parked.written(), "request_queue_time_seconds_count 1\n") != null);
    }
    // without the queue families and the live process gauges, the on body is the off body, byte for byte
    var kept: [2]std.ArrayList(u8) = .{ .empty, .empty };
    defer for (&kept) |*k| k.deinit(gpa);
    for ([_][]const u8{ a.written(), b.written() }, &kept) |body, *k| {
        var lines = std.mem.splitScalar(u8, body, '\n');
        while (lines.next()) |line| if (std.mem.indexOf(u8, line, "request_queue") == null and std.mem.indexOf(u8, line, "process_") == null) {
            try k.appendSlice(gpa, line);
            try k.append(gpa, '\n');
        };
    }
    try std.testing.expectEqualStrings(kept[0].items, kept[1].items);
}
