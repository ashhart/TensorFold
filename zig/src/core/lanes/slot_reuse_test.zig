//! Streams join, end and cancel beside held drafts and reuse freed streams; drafted == plain, token for token.
const std = @import("std");
const cfg_ = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const handover = @import("handover.zig");
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const gpa = std.testing.allocator;

/// A request: the step it may join, its length, and the steps after joining that a cancel comes (null: none).
const Request = struct { join: usize, max_new: u32, cancel: ?usize = null, sampled: bool = false };

/// Arrivals, early ends and cancels across three slots; every request's prompt is 12 tokens (fake's cycle needs one).
const requests = [_]Request{
    .{ .join = 0, .max_new = 30 },                  .{ .join = 0, .max_new = 6, .sampled = true },  .{ .join = 0, .max_new = 40, .cancel = 4 },
    .{ .join = 2, .max_new = 25 },                  .{ .join = 3, .max_new = 12, .sampled = true }, .{ .join = 5, .max_new = 35, .cancel = 9 },
    .{ .join = 6, .max_new = 20, .sampled = true }, .{ .join = 9, .max_new = 18 },
};

/// The window shapes drafted rounds can verify, and the per-stream state a reused slot must not inherit.
const Shape = struct {
    name: []const u8,
    slots: usize = 3,
    mtp: bool = true, // head chains (false: copies alone)
    shared: bool = true, // several streams' windows in one forward
    pipelined: bool = true, // one-token rounds run a step ahead (gpu_tokens)
    tree: bool = false, // suffix-match grafts beside a ranked head chain
    repeat: bool = false, // the reply cycles (fake.zig), so suffix matches find copies
    priced: bool = false, // lone-window pricing and the copy guard, both kept per stream across release
    late: bool = false, // a single-slot backend: a lone stream's next draft waits for the host (late_draft.zig)
};

const shapes = [_]Shape{
    .{ .name = "shared chains" },                                          .{ .name = "solo rounds", .shared = false },
    .{ .name = "copies", .mtp = false, .repeat = true },                   .{ .name = "not pipelined", .pipelined = false },
    .{ .name = "trees", .tree = true, .repeat = true },                    .{ .name = "priced", .priced = true },
    .{ .name = "late drafts", .slots = 1, .shared = false, .late = true },
};

const Run = struct {
    tokens: [requests.len][]const u32 = @splat(&.{}),
    reasons: [requests.len]sm.Reason = @splat(.none),
    drafted: u64 = 0,
    branch_rows: u64 = 0,
    reuses: usize = 0, // requests that took a freed stream's memory
    pending_joins: usize = 0, // of joins, those made while another stream held drafts or a draw in flight
    pending_cancels: usize = 0, // cancels while a stream held drafts or a draw in flight

    fn deinit(r: *Run) void {
        for (r.tokens) |t| gpa.free(t);
    }
};

fn prompt(i: usize) [12]u32 {
    var p: [12]u32 = undefined;
    for (&p, 0..) |*t, j| t.* = @intCast((i * 13 + j * 7 + 3) % 89);
    return p;
}

fn pending(e: *const Engine) bool {
    if (e.late.request != null) return true; // a lone stream's next draft, waiting for the host
    for (e.live.items) |s| if (s.next != null or s.inflight != null) return true;
    return false;
}

/// `reqs` run on one engine as the schedule says; `only` runs one request alone, uncancelled (the reference).
fn stress(sh: Shape, drafts: bool, only: ?usize) !Run {
    var costs: [16]cfg_.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
    var cfg = try cfg_.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = sh.pipelined, .mtp = sh.mtp, .speculate = sh.mtp, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = sh.shared, .batch_rows = 32, .max_streams = 8, .draft_streams = true, .lone_cost_tile = if (sh.priced) 4 else 0, .copy_guard = sh.priced }, 16, 15);
    defer cfg.deinit(gpa);
    if (sh.tree) cfg.fill_lanes = 9;
    var target: fake.Fake = .{ .gpa = gpa, .cycle_after = if (sh.repeat) 0 else null, .probe_prompt = 12, .ranked = sh.tree };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var backend = target.backend();
    backend.defer_lone_draft = sh.late;
    var engine = Engine.init(gpa, &cfg, backend, clock.clock());
    defer engine.deinit();

    var out: Run = .{};
    errdefer out.deinit();
    var slots: [3]sm.Stream = undefined;
    var lookups: [3]SuffixLookup = undefined;
    var held: [3]?usize = @splat(null); // the request each slot's stream serves
    var used: [3]bool = @splat(false);
    var joined: [3]usize = @splat(0); // the step each slot's stream joined
    var prompts: [requests.len][12]u32 = undefined;
    for (&prompts, 0..) |*p, i| p.* = prompt(i);
    defer for (held, 0..) |h, i| if (h != null) {
        slots[i].deinit(gpa);
        lookups[i].deinit();
    };
    var next: usize = if (only) |i| i else 0;
    const last = if (only) |i| i + 1 else requests.len;
    var step: usize = 0;
    while (next < last or std.mem.indexOfNone(?usize, held[0..sh.slots], &.{null}) != null) : (step += 1) {
        if (step > 4000) return error.Stalled;
        for (held[0..sh.slots], 0..) |*h, i| { // a finished stream's job ends: the host frees it, its slot is free
            const r = h.* orelse continue;
            const s = &slots[i];
            const cancel = if (only == null) requests[r].cancel else null;
            if (!s.finished and cancel != null and step >= joined[i] + cancel.?) {
                out.pending_cancels += @intFromBool(pending(&engine));
                handover.discard(&engine, s);
            }
            if (!s.finished) continue;
            out.tokens[r] = try gpa.dupe(u32, s.emitted());
            out.reasons[r] = s.reason;
            out.drafted += s.drafted;
            out.branch_rows += s.branch_rows;
            s.deinit(gpa);
            lookups[i].deinit();
            h.* = null;
        }
        while (next < last and (only != null or requests[next].join <= step)) {
            const i = std.mem.indexOfScalar(?usize, held[0..sh.slots], null) orelse break;
            out.pending_joins += @intFromBool(pending(&engine));
            out.reuses += @intFromBool(used[i]);
            used[i] = true;
            lookups[i] = try SuffixLookup.init(gpa, .{ .min_match = if (sh.tree) 1000 else 4 });
            const q = requests[next];
            slots[i] = try sm.Stream.init(gpa, .{ .id = "reuse", .prompt = &prompts[next], .max_new = q.max_new, .eos = &.{96}, .sampling = if (q.sampled) .{ .seed = 100 + next } else null, .drafts = drafts, .proposer = lookups[i].proposer() });
            held[i] = next;
            joined[i] = step;
            try engine.addStream(&slots[i]);
            next += 1;
        }
        if (engine.activeCount() == 0) continue;
        try engine.step();
        // the cache holds the committed context, never a rejected row
        for (held[0..sh.slots], 0..) |h, i| if (h != null) {
            const s = &slots[i];
            const rows = target.cache(s) orelse continue;
            try std.testing.expect(rows.len == s.context.items.len or rows.len + 1 == s.context.items.len);
            try std.testing.expectEqual(fake.Fake.digest(s.context.items[0..rows.len]), fake.Fake.digest(rows));
        };
    }
    return out;
}

test "slot reuse: drafted replies equal each request's plain reply as streams join, end, cancel and reuse slots" {
    for (shapes) |sh| {
        var drafted = try stress(sh, true, null);
        defer drafted.deinit();
        var plain = try stress(sh, false, null);
        defer plain.deinit();
        for (requests, 0..) |q, i| {
            var alone = try stress(sh, false, i);
            defer alone.deinit();
            const want = alone.tokens[i];
            for ([_]*const Run{ &drafted, &plain }) |got| {
                errdefer std.debug.print("slot reuse: {s}, request {d}: {any} != {any}\n", .{ sh.name, i, got.tokens[i], want });
                if (q.cancel != null and got.reasons[i] == .cancelled) {
                    try std.testing.expect(got.tokens[i].len <= want.len);
                    try std.testing.expectEqualSlices(u32, want[0..got.tokens[i].len], got.tokens[i]);
                } else {
                    try std.testing.expectEqualSlices(u32, want, got.tokens[i]);
                    try std.testing.expectEqual(alone.reasons[i], got.reasons[i]);
                }
            }
        }
        // the schedule did what it is for: reuses, joins and cancels beside pending drafts, and drafted windows
        errdefer std.debug.print("slot reuse: {s}: {any}\n", .{ sh.name, .{ drafted.reuses, drafted.pending_joins, drafted.pending_cancels, drafted.drafted, drafted.branch_rows } });
        try std.testing.expect(drafted.reuses >= 3 and drafted.drafted > 0);
        // copies are made in a round and never held across one, so only a head can hold drafts at a cancel
        if (sh.mtp) try std.testing.expect(drafted.pending_cancels > 0);
        if (sh.slots > 1) try std.testing.expect(drafted.pending_joins > 0);
        if (sh.tree) try std.testing.expect(drafted.branch_rows > 0);
    }
}
