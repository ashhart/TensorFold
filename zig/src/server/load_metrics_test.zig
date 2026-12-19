//! The scrape with the ledger's families: parked, live and stale bodies, each family once, label values escaped.
const std = @import("std");
const api = @import("engine_api");
const ledger = api.load_ledger;
const load_metrics = @import("load_metrics.zig");
const Metrics = @import("metrics.zig").Metrics;

const id: load_metrics.Identity = .{ .model = "glm \"flash\"", .backend = "cuda", .version = "1.2.3" };

fn snapshot(parked: bool) ledger.Snapshot {
    return .{ .instance = @splat('a'), .start_s = 1793200000, .parked = parked, .lanes = 4, .http = @splat(0) };
}

/// Fails when a `# TYPE` line names a family twice.
fn once(body: []const u8) !void {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(std.testing.allocator);
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "# TYPE ")) continue;
        const name = line["# TYPE ".len..std.mem.lastIndexOfScalar(u8, line, ' ').?];
        const had = try seen.fetchPut(std.testing.allocator, name, {});
        if (had != null) {
            std.debug.print("family {s} twice\n", .{name});
            return error.TestFamilyTwice;
        }
    }
}

fn has(body: []const u8, text: []const u8) bool {
    return std.mem.indexOf(u8, body, text) != null;
}

test "a parked scrape shows the server values and no engine value" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try m.renderParked(std.testing.io, &out.writer, .{ .parked = true });
    try load_metrics.render(&out.writer, snapshot(true), id);
    const body = out.written();
    try once(body);
    try std.testing.expect(has(body, "tensorfold:engine_parked 1\n"));
    try std.testing.expect(has(body, "tensorfold:lanes 4\n"));
    try std.testing.expect(has(body, "tensorfold:http_requests_active{route=\"chat_completions\"} 0\n"));
    try std.testing.expect(has(body, "tensorfold:http_requests_active{route=\"other\"} 0\n"));
    for ([_][]const u8{ "requests_running", "requests_prefilling", "requests_decoding", "requests_waiting", "num_requests_running", "num_requests_prefilling", "num_requests_decoding", "generation_tokens_running", "waiting_prompt_tokens", "scheduler_tokens_total", "kv_capacity_mode" }) |name|
        try std.testing.expect(!has(body, name));
}

test "a live scrape shows each group once, beside the request counts metrics.zig renders" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var s = snapshot(false);
    s.http[@backingInt(ledger.RouteGroup.responses)] = 2;
    s.requests = .{ .running = 3, .prefilling = 1, .decoding = 2, .waiting = 2, .waiting_prompt_tokens = 9000, .filling_left = 512, .started = 40, .requeued = 1, .yields = 2 };
    s.work = .{ .prefill_compute = 1000, .prefill_cache = 400, .decode = 300, .prefill_busy_ns = 1_500_000_000 };
    s.capacity = .{ .mode = .paged, .lanes_free = 1 };
    s.pool = .{
        .capacity = 4096,
        .logical_context_tokens = 8192,
        .effective_single_request_tokens = 4096,
        .aggregate_physical_tokens = 12288,
        .quarantined = false,
        .available = 1024,
        .reclaimable = 512,
        .promised = 256,
        .physical_total_pages = 24,
        .physical_free_pages = 6,
        .physical_available_pages = 4,
        .physical_reclaimable_pages = 3,
        .physical_kept_pages = 4,
        .physical_leased_pages = 7,
        .physical_pending_pages = 1,
        .physical_promised_pages = 2,
        .standing_state_pages = 8,
        .standing_state_useful_bytes_per_lane = 9000,
        .standing_state_allocated_bytes_per_lane = 12288,
        .standing_state_padding_bytes_per_lane = 3288,
        .standing_state_frames_per_lane = 18,
        .standing_state_lanes = 2,
        .snapshot_pages = 5,
        .active_token_pages = 7,
        .cache_target_pages = 9,
        .host_metadata_lower_bound_bytes = 65536,
        .dynamic_radix_metadata_bytes = 32768,
        .dynamic_page_list_bytes = 128,
        .retirement_capacity_bytes = 256,
        .sampled_retained_upload_source_pinned_bytes = 0,
        .radix_observer_invocations = 7,
        .radix_observer_cpu_ns = 1234,
    };
    const status: api.Status = .{ .running = 3, .prefilling = 1, .decoding = 2, .waiting = 2, .preemptions = 3 };
    try m.render(std.testing.io, &out.writer, status, &.{}, .{}, null, 4096);
    try load_metrics.render(&out.writer, s, id);
    const body = out.written();
    try once(body);
    for ([_][]const u8{
        "tensorfold:requests_running 3\n",
        "tensorfold:requests_prefilling 1\n",
        "tensorfold:requests_decoding 2\n",
        "tensorfold:num_requests_prefilling 1\n",
        "tensorfold:num_requests_decoding 2\n",
        "tensorfold:engine_parked 0\n",
        "tensorfold:http_requests_active{route=\"responses\"} 2\n",
        "tensorfold:waiting_prompt_tokens 9000\n",
        "tensorfold:filling_prompt_tokens_left 512\n",
        "tensorfold:requests_started_total 40\n",
        "tensorfold:scheduler_tokens_total{mode=\"prefill_compute\"} 1000\n",
        "tensorfold:scheduler_tokens_total{mode=\"decode\"} 300\n",
        "tensorfold:prefill_busy_seconds_total 1.5\n",
        "tensorfold:kv_capacity_mode{mode=\"paged\"} 1\n",
        "# HELP tensorfold:kv_pool_reclaimable_tokens KV page-token equivalents",
        "not reusable prefix length.",
        "# HELP tensorfold:kv_pool_capacity_tokens Healthy-pool aggregate token capacity after standing recurrent-state pages and before active use; zero while quarantined.",
        "tensorfold:lanes_free 1\n",
        "tensorfold:kv_pool_available_tokens{pool=\"main\"} 1024\n",
        "tensorfold:kv_pool_logical_context_tokens{pool=\"main\"} 8192\n",
        "tensorfold:kv_pool_effective_single_request_tokens{pool=\"main\"} 4096\n",
        "tensorfold:kv_pool_aggregate_physical_tokens{pool=\"main\"} 12288\n",
        "tensorfold:kv_pool_quarantined{pool=\"main\"} 0\n",
        "tensorfold:kv_pool_physical_total_pages{pool=\"main\"} 24\n",
        "tensorfold:kv_pool_physical_free_pages{pool=\"main\"} 6\n",
        "tensorfold:kv_pool_physical_available_pages{pool=\"main\"} 4\n",
        "tensorfold:kv_pool_physical_kept_pages{pool=\"main\"} 4\n",
        "tensorfold:kv_pool_physical_leased_pages{pool=\"main\"} 7\n",
        "tensorfold:kv_pool_physical_pending_pages{pool=\"main\"} 1\n",
        "tensorfold:kv_pool_physical_promised_pages{pool=\"main\"} 2\n",
        "tensorfold:kv_pool_standing_state_pages{pool=\"main\"} 8\n",
        "tensorfold:kv_pool_standing_state_useful_bytes_per_lane{pool=\"main\"} 9000\n",
        "tensorfold:kv_pool_standing_state_allocated_bytes_per_lane{pool=\"main\"} 12288\n",
        "tensorfold:kv_pool_standing_state_padding_bytes_per_lane{pool=\"main\"} 3288\n",
        "tensorfold:kv_pool_standing_state_frames_per_lane{pool=\"main\"} 18\n",
        "tensorfold:kv_pool_standing_state_lanes{pool=\"main\"} 2\n",
        "tensorfold:kv_pool_snapshot_pages{pool=\"main\"} 5\n",
        "tensorfold:kv_pool_active_token_pages{pool=\"main\"} 7\n",
        "tensorfold:kv_pool_cache_target_pages{pool=\"main\"} 9\n",
        "tensorfold:kv_pool_host_metadata_lower_bound_bytes{pool=\"main\"} 65536\n",
        "tensorfold:kv_pool_dynamic_radix_metadata_bytes{pool=\"main\"} 32768\n",
        "tensorfold:kv_pool_dynamic_page_list_bytes{pool=\"main\"} 128\n",
        "tensorfold:kv_pool_retirement_capacity_bytes{pool=\"main\"} 256\n",
        "tensorfold:cuda_sampled_retained_upload_source_pinned_bytes{pool=\"main\"} 0\n",
        "tensorfold:kv_pool_radix_observer_invocations_total{pool=\"main\"} 7\n",
        "tensorfold:kv_pool_radix_observer_cpu_nanoseconds_total{pool=\"main\"} 1234\n",
        "tensorfold:preemptions_total 3\n",
    }) |line| try std.testing.expect(has(body, line));
    try std.testing.expect(has(body, "# TYPE tensorfold:kv_pool_radix_observer_invocations_total counter\n"));
    try std.testing.expect(has(body, "# TYPE tensorfold:kv_pool_radix_observer_cpu_nanoseconds_total counter\n"));
    try std.testing.expect(!has(body, "# TYPE tensorfold:kv_pool_radix_observer_invocations_total gauge\n"));
    try std.testing.expect(!has(body, "kv_pool_run_available"));
}

test "an unknown fill leaves its gauge out; a stale resident engine shows the ledger's counts" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var s = snapshot(false);
    s.requests = .{ .running = 2, .waiting = 1, .filling_left = null, .fill_unknown = true };
    try m.renderParked(std.testing.io, &out.writer, .{ .running = 2, .waiting = 1, .generation = 7 });
    try load_metrics.render(&out.writer, s, id);
    const body = out.written();
    try once(body);
    try std.testing.expect(has(body, "tensorfold:requests_running 2\n"));
    try std.testing.expect(has(body, "tensorfold:num_requests_waiting 1\n"));
    try std.testing.expect(has(body, "tensorfold:generation_tokens_running 7\n")); // the status read's, not a zero
    try std.testing.expect(!has(body, "filling_prompt_tokens_left"));
}

test "server_info escapes its label values" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try load_metrics.render(&out.writer, snapshot(false), .{ .model = "a\\b\"c\nd", .backend = "", .version = "" });
    try std.testing.expect(has(out.written(), "server_info{model=\"a\\\\b\\\"c\\nd\",backend=\"\",version=\"\",instance=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"} 1\n"));
}

fn loadBody(arena: std.mem.Allocator, s: ledger.Snapshot) ![]const u8 {
    const json = @import("json");
    const body = try json.stringify(arena, try load_metrics.object(arena, s, 1793200001.5, "glm"), .{});
    return std.mem.replaceOwned(u8, arena, body, " ", ""); // no value here holds a space: keys match either layout
}

test "the /v1/load object carries every group a host fills, and only server values while parked" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = snapshot(false);
    s.http[@backingInt(ledger.RouteGroup.chat_completions)] = 3;
    s.requests = .{ .running = 3, .prefilling = 1, .decoding = 2, .waiting = 2, .waiting_prompt_tokens = 9000, .filling_left = 512, .started = 40, .requeued = 1, .yields = 2 };
    s.work = .{ .prefill_compute = 1000, .prefill_cache = 400, .decode = 300, .prefill_busy_ns = 1_500_000 };
    s.capacity = .{ .mode = .paged, .lanes_free = 1 };
    s.pool = .{ .capacity = 4096, .logical_context_tokens = 8192, .effective_single_request_tokens = 4096, .aggregate_physical_tokens = 12288, .quarantined = false, .available = 1024, .reclaimable = 512, .promised = 256, .run = false, .physical_total_pages = 24, .physical_free_pages = 6, .physical_available_pages = 4, .physical_reclaimable_pages = 3, .physical_kept_pages = 4, .physical_leased_pages = 7, .physical_pending_pages = 1, .physical_promised_pages = 2, .standing_state_pages = 8, .standing_state_useful_bytes_per_lane = 9000, .standing_state_allocated_bytes_per_lane = 12288, .standing_state_padding_bytes_per_lane = 3288, .standing_state_frames_per_lane = 18, .standing_state_lanes = 2, .snapshot_pages = 5, .active_token_pages = 7, .cache_target_pages = 9, .host_metadata_lower_bound_bytes = 65536, .dynamic_radix_metadata_bytes = 32768, .dynamic_page_list_bytes = 128, .retirement_capacity_bytes = 256, .sampled_retained_upload_source_pinned_bytes = 0, .radix_observer_invocations = 7, .radix_observer_cpu_ns = 1234 };
    const live = try loadBody(a, s);
    for ([_][]const u8{
        "\"instance\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"", "\"parked\":false",                              "\"chat_completions\":3",
        "\"running\":3",                                     "\"prefilling\":1",                              "\"decoding\":2",
        "\"waiting_prompt_tokens\":9000",                    "\"filling_prompt_tokens_left\":512",            "\"mode\":\"paged\"",
        "\"available_tokens\":1024",                         "\"physical_total_pages\":24",                   "\"logical_context_tokens\":8192",
        "\"effective_single_request_tokens\":4096",          "\"aggregate_physical_tokens\":12288",           "\"quarantined\":false",
        "\"standing_state_pages\":8",                        "\"snapshot_pages\":5",                          "\"active_token_pages\":7",
        "\"cache_target_pages\":9",                          "\"standing_state_useful_bytes_per_lane\":9000", "\"standing_state_allocated_bytes_per_lane\":12288",
        "\"standing_state_padding_bytes_per_lane\":3288",    "\"standing_state_frames_per_lane\":18",         "\"standing_state_lanes\":2",
        "\"run_available\":false",                           "\"host_metadata_lower_bound_bytes\":65536",     "\"prefill_compute\":1000",
        "\"busy_us\":{\"prefill\":1500}",
    }) |key| {
        if (!has(live, key)) std.debug.print("missing {s} in {s}\n", .{ key, live });
        try std.testing.expect(has(live, key));
    }
    try std.testing.expect(has(live, "\"dynamic_radix_metadata_bytes\":32768"));
    try std.testing.expect(has(live, "\"dynamic_page_list_bytes\":128"));
    try std.testing.expect(has(live, "\"retirement_capacity_bytes\":256"));
    try std.testing.expect(has(live, "\"physical_free_pages\":6"));
    try std.testing.expect(has(live, "\"physical_available_pages\":4"));
    try std.testing.expect(has(live, "\"physical_promised_pages\":2"));
    try std.testing.expect(has(live, "\"sampled_retained_upload_source_pinned_bytes\":0"));
    try std.testing.expect(has(live, "\"radix_observer_invocations\":7"));
    try std.testing.expect(has(live, "\"radix_observer_cpu_ns\":1234"));
    const parked = try loadBody(a, snapshot(true));
    try std.testing.expect(has(parked, "\"parked\":true") and has(parked, "\"http_active\""));
    // as keys: a refusal label such as admission_capacity_exceeded is a server value, shown while parked too
    for ([_][]const u8{ "\"running\":", "\"prefilling\":", "\"decoding\":", "\"tokens\":", "\"capacity\":", "\"busy_us\":", "\"fill_unknown\":" }) |key| try std.testing.expect(!has(parked, key));
}

test "a quarantined pool reports zero schedulable capacity and retains physical census" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var s = snapshot(false);
    s.capacity = .{ .mode = .paged, .lanes_free = 1 };
    s.pool = .{ .capacity = 0, .logical_context_tokens = 8192, .effective_single_request_tokens = 0, .aggregate_physical_tokens = 12288, .quarantined = true, .physical_total_pages = 24, .physical_free_pages = 10, .physical_available_pages = 10 };
    try load_metrics.render(&out.writer, s, id);
    const body = out.written();
    for ([_][]const u8{
        "tensorfold:kv_pool_capacity_tokens{pool=\"main\"} 0\n",
        "tensorfold:kv_pool_logical_context_tokens{pool=\"main\"} 8192\n",
        "tensorfold:kv_pool_effective_single_request_tokens{pool=\"main\"} 0\n",
        "tensorfold:kv_pool_aggregate_physical_tokens{pool=\"main\"} 12288\n",
        "tensorfold:kv_pool_quarantined{pool=\"main\"} 1\n",
        "tensorfold:kv_pool_physical_total_pages{pool=\"main\"} 24\n",
        "tensorfold:kv_pool_physical_free_pages{pool=\"main\"} 10\n",
        "tensorfold:kv_pool_physical_available_pages{pool=\"main\"} 10\n",
    }) |line| try std.testing.expect(has(body, line));
}

test "open connections exports gauge name, type and admitted count" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try load_metrics.renderConnections(&out.writer, 3);
    var help = false;
    var gauge_type = false;
    var sample = false;
    var lines = std.mem.splitScalar(u8, out.written(), '\n');
    while (lines.next()) |line| {
        const help_prefix = "# HELP tensorfold:open_connections ";
        const sample_prefix = "tensorfold:open_connections ";
        if (std.mem.startsWith(u8, line, help_prefix))
            help = std.mem.trim(u8, line[help_prefix.len..], " \t").len > 0;
        if (std.mem.eql(u8, line, "# TYPE tensorfold:open_connections gauge"))
            gauge_type = true;
        if (std.mem.startsWith(u8, line, sample_prefix)) {
            try std.testing.expectEqual(@as(f64, 3), try std.fmt.parseFloat(f64, line[sample_prefix.len..]));
            sample = true;
        }
    }
    try std.testing.expect(help and gauge_type and sample);
}
