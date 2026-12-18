//! Unit tests for request phase gauges (`requests_prefilling` / `requests_decoding`) and admission metrics.
const std = @import("std");
const api = @import("engine_api");
const metrics = @import("metrics.zig");
const Metrics = metrics.Metrics;

fn scrapeU64(body: []const u8, name: []const u8) !u64 {
    var needle_buf: [128]u8 = undefined;
    const needle = try std.fmt.bufPrint(&needle_buf, "tensorfold:{s} ", .{name});
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, needle)) {
            return std.fmt.parseUnsigned(u64, line[needle.len..], 10);
        }
    }
    return error.GaugeMissing;
}

fn expectGaugeHeader(body: []const u8, name: []const u8) !void {
    var help_buf: [128]u8 = undefined;
    var type_buf: [128]u8 = undefined;
    const help_prefix = try std.fmt.bufPrint(&help_buf, "# HELP tensorfold:{s} ", .{name});
    const type_line = try std.fmt.bufPrint(&type_buf, "# TYPE tensorfold:{s} gauge", .{name});
    var saw_help = false;
    var saw_type = false;
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, help_prefix)) {
            saw_help = std.mem.trim(u8, line[help_prefix.len..], " \t").len > 0;
        }
        if (std.mem.eql(u8, line, type_line)) saw_type = true;
    }
    try std.testing.expect(saw_help);
    try std.testing.expect(saw_type);
}

test "admission metrics name each fixed reason and the reservations held" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try metrics.renderAdmission(&out.writer, .{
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

test "metrics name request phase gauges and hold prefilling + decoding == running across states" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();

    const Case = struct {
        status: api.Status,
        want_running: u64,
        want_prefilling: u64,
        want_decoding: u64,
    };
    const cases = [_]Case{
        // Idle: zero running, zero prefilling, zero decoding.
        .{ .status = .{}, .want_running = 0, .want_prefilling = 0, .want_decoding = 0 },
        // Prefilling only (explicit count).
        .{ .status = .{ .running = 2, .prefilling = 2 }, .want_running = 2, .want_prefilling = 2, .want_decoding = 0 },
        // Prefilling inferred from fill_prompt_tokens when prefilling field is unset.
        .{ .status = .{ .running = 1, .fill_prompt_tokens = 512, .fill_tokens_left = 128 }, .want_running = 1, .want_prefilling = 1, .want_decoding = 0 },
        // Prefilling inferred from fill_unknown when prefilling field is unset.
        .{ .status = .{ .running = 1, .fill_unknown = true }, .want_running = 1, .want_prefilling = 1, .want_decoding = 0 },
        // Decoding only.
        .{ .status = .{ .running = 3, .prefilling = 0 }, .want_running = 3, .want_prefilling = 0, .want_decoding = 3 },
        // Mixed concurrent prefilling and decoding.
        .{ .status = .{ .running = 5, .prefilling = 2 }, .want_running = 5, .want_prefilling = 2, .want_decoding = 3 },
        // Overflow guard: prefilling clamps to running so decoding never underflows.
        .{ .status = .{ .running = 2, .prefilling = 7 }, .want_running = 2, .want_prefilling = 2, .want_decoding = 0 },
    };

    for (cases) |c| {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try m.render(std.testing.io, &out.writer, c.status, &.{}, .{}, null, 4096);
        const body = out.written();
        try expectGaugeHeader(body, "requests_running");
        try expectGaugeHeader(body, "requests_prefilling");
        try expectGaugeHeader(body, "requests_decoding");
        const running = try scrapeU64(body, "requests_running");
        const prefilling = try scrapeU64(body, "requests_prefilling");
        const decoding = try scrapeU64(body, "requests_decoding");
        try std.testing.expectEqual(c.want_running, running);
        try std.testing.expectEqual(c.want_prefilling, prefilling);
        try std.testing.expectEqual(c.want_decoding, decoding);
        try std.testing.expectEqual(running, prefilling + decoding);
    }
}

test "metrics name request phase gauges in unparked fallback and omit them while parked" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();

    var live_fallback: std.Io.Writer.Allocating = .init(gpa);
    defer live_fallback.deinit();
    try m.renderParked(std.testing.io, &live_fallback.writer, .{ .parked = false, .running = 4, .prefilling = 1, .waiting = 2 });
    const fb = live_fallback.written();
    try expectGaugeHeader(fb, "requests_prefilling");
    try expectGaugeHeader(fb, "requests_decoding");
    const r = try scrapeU64(fb, "requests_running");
    const p = try scrapeU64(fb, "requests_prefilling");
    const d = try scrapeU64(fb, "requests_decoding");
    try std.testing.expectEqual(@as(u64, 4), r);
    try std.testing.expectEqual(@as(u64, 1), p);
    try std.testing.expectEqual(@as(u64, 3), d);
    try std.testing.expectEqual(r, p + d);

    var parked: std.Io.Writer.Allocating = .init(gpa);
    defer parked.deinit();
    try m.renderParked(std.testing.io, &parked.writer, .{ .parked = true, .running = 4, .prefilling = 1 });
    const pb = parked.written();
    try std.testing.expect(std.mem.indexOf(u8, pb, "requests_running") == null);
    try std.testing.expect(std.mem.indexOf(u8, pb, "requests_prefilling") == null);
    try std.testing.expect(std.mem.indexOf(u8, pb, "requests_decoding") == null);
}
