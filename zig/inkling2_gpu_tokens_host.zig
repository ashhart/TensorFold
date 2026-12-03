//! Real Metal backend and lane scheduling with recorded target rows, token draws and completion order.
const std = @import("std");
const m = @import("metal");
const lanes = @import("lanes");
const backend = @import("src/families/inkling2/metal/backend.zig");
const model = @import("src/families/inkling2/metal/model.zig");
const sample = @import("src/families/inkling2/metal/sample.zig");
const glue = @import("src/families/inkling2/metal/glue.zig");
const plan = @import("src/families/inkling2/plan.zig");
const config = @import("src/families/inkling2/config.zig");
const t = std.testing;

test "Inkling GPU default: long depth borrows counted scratch without adding an allocation" {
    const st = @import("src/families/inkling2/metal/state.zig");
    const depth = @import("src/families/inkling2/metal/decode_depth.zig");
    var record: m.Record = .{ .gpa = t.allocator };
    defer record.deinit();
    const device = m.Device{ .record = &record };
    for ([_]usize{ st.batch_rows, st.prompt_rows }) |rows| {
        var scratch = try st.Scratch.init(device, rows);
        defer scratch.deinit();
        var allocated: usize = 0;
        inline for (st.fields) |field| allocated += @field(scratch, field).length();
        try t.expectEqual(st.scratchBytes(rows), allocated);
        const before = device.allocated();
        for ([_]usize{ 65536, 65537, 131072, depth.max_context }) |context| {
            const capacity = scratch.depthStride(context);
            try t.expectEqual(depth.capacity(context, @intCast(rows * st.max_attention_stride)), capacity);
            try t.expect(@as(usize, capacity) * 24 * 128 * 4 <= scratch.part_o.length());
            try t.expect(@as(usize, capacity) * 24 * 8 <= scratch.part_ml.length());
            const stride: u32 = @intCast((context - 1) / 16384 + 1);
            try t.expect(depth.geometry(@intCast(context - 1), stride, capacity) != null);
        }
        try t.expectEqual(before, device.allocated());
    }
}
const Fixture = struct {
    record: m.Record = .{ .gpa = t.allocator },
    target: model.Model = undefined,
    be: *backend.Metal = undefined,
    fn init(f: *Fixture, gpu: ?bool) !void {
        var why: config.Why = .{};
        f.target.config = try config.parse(t.allocator, @import("src/families/inkling2/config_test.zig").mini, &why);
        f.target.config.text.unpadded_vocab = 32;
        var precision: [24]plan.Precision = @splat(.nvfp4);
        f.target.weight_plan = try plan.build(&f.target.config.text, &precision);
        f.target.device = f.record.device();
        f.target.queue = f.record.queue();
        f.target.sample = try sample.SamplePipelines.load(f.target.device);
        f.target.glue = try glue.Pipelines.load(f.target.device);
        var options: backend.Options = .{ .capacity = 96, .streams = 2, .budget = std.math.maxInt(u64) };
        if (gpu) |on| options.gpu_tokens = on;
        f.be = try backend.Metal.init(t.allocator, &f.target, options);
    }
    fn deinit(f: *Fixture) void {
        f.be.deinit();
        f.record.allFreed() catch @panic("recording allocation lifetime");
        f.record.deinit();
    }
};
fn run(f: *Fixture, sampling: ?lanes.Sampling) ![]u32 {
    var facts = f.be.facts();
    facts.exact_width = 1;
    var cfg = try lanes.Config.init(t.allocator, facts, 1, 1);
    defer cfg.deinit(t.allocator);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(t.allocator, &cfg, f.be.backend(), clock.clock());
    defer e.deinit();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "test", .prompt = &.{ 1, 2, 3 }, .max_new = 8, .sampling = sampling });
    defer s.deinit(t.allocator);
    try e.addStream(&s);
    while (e.activeCount() > 0) try e.step();
    return t.allocator.dupe(u32, s.emitted());
}
test "Inkling GPU default: production queue commits without a host draw" {
    var cpu: Fixture = .{};
    try cpu.init(false);
    defer cpu.deinit();
    var gpu: Fixture = .{};
    try gpu.init(true);
    defer gpu.deinit();
    const a = try run(&cpu, null);
    defer t.allocator.free(a);
    const b = try run(&gpu, null);
    defer t.allocator.free(b);
    try t.expectEqualSlices(u32, a, b);
    try t.expect(cpu.record.host_scans > 0);
    try t.expectEqual(@as(usize, 0), gpu.record.host_scans);
}

test "Inkling GPU default: options retain host draws until token flights are explicitly enabled" {
    var b: backend.Metal = undefined;
    b.options = .{ .capacity = 16, .budget = 0 };
    b.prepared = false;
    b.drafter = null;
    b.timed = 0;
    b.shared_timed = 0;
    try t.expect(!b.facts().gpu_tokens);
    b.options.gpu_tokens = true;
    try t.expect(b.facts().gpu_tokens);
}

test "Inkling GPU default: omitted options preserve explicit-host greedy and sampled sequences" {
    for ([_]?lanes.Sampling{ null, .{ .seed = 573, .temperature = 1, .top_k = 20, .top_p = 0.95 } }) |sampling| {
        var default: Fixture = .{};
        try default.init(null);
        defer default.deinit();
        var host: Fixture = .{};
        try host.init(false);
        defer host.deinit();
        const a = try run(&default, sampling);
        defer t.allocator.free(a);
        const b = try run(&host, sampling);
        defer t.allocator.free(b);
        try t.expectEqualSlices(u32, a, b);
        try t.expect(default.record.host_scans > 0);
    }
}

test "Inkling GPU default: tap consumers retain synchronous feature ownership" {
    var f: Fixture = .{};
    try f.init(true);
    defer f.deinit();
    const b = f.be.backend();
    try b.vtable.prepare_features.?(b.ptr, &.{ 5, 23, 41, 48 });
    try t.expect(!f.be.facts().gpu_tokens);
}

const Run = struct {
    width: u32 = 16,
    sampling: ?lanes.Sampling = null,
    streams: usize = 1,
    limit: u32 = 8,
    eos: []const u32 = &.{},
    cancel_after: ?usize = null,
    saved: ?*anyopaque = null,
    logprobs: ?u8 = null,
};
const Result = struct {
    tokens: [2][]u32 = .{ &.{}, &.{} },
    cached: [2]u32 = .{ 0, 0 },
    reason: [2]lanes.stream.Reason = .{ .none, .none },
    fn deinit(x: Result) void {
        for (x.tokens) |ids| t.allocator.free(ids);
    }
};
fn scenario(f: *Fixture, spec: Run) !Result {
    var facts = f.be.facts();
    facts.exact_width = spec.width;
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*cost, i| cost.* = .{ .width = @intCast(i), .ms = @floatFromInt(i) };
    facts.window_costs = costs[0..spec.width];
    var cfg = try lanes.Config.init(t.allocator, facts, spec.width, spec.width);
    defer cfg.deinit(t.allocator);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(t.allocator, &cfg, f.be.backend(), clock.clock());
    defer e.deinit();
    var streams: [2]lanes.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(t.allocator);
    for (streams[0..spec.streams], 0..) |*s, i| {
        s.* = try lanes.Stream.init(t.allocator, .{
            .id = if (i == 0) "left" else "right",
            .prompt = if (i == 0) &.{ 1, 2, 3 } else &.{ 4, 5, 6 },
            .max_new = spec.limit,
            .eos = spec.eos,
            .sampling = spec.sampling,
            .logprobs = spec.logprobs,
            .reuse = if (spec.saved) |saved| .{ .saved = saved, .at = 2 } else .{},
        });
        made += 1;
        try e.addStream(s);
    }
    var steps: usize = 0;
    while (e.activeCount() > 0) {
        try e.step();
        steps += 1;
        if (steps > 100) return error.LaneDidNotFinish;
        if (spec.cancel_after) |n| for (streams[0..made]) |*s| {
            if (!s.finished and s.emitted().len >= n) e.discard(s);
        };
    }
    var out: Result = .{};
    for (streams[0..made], 0..) |*s, i| {
        out.tokens[i] = try t.allocator.dupe(u32, s.emitted());
        out.cached[i] = s.cached;
        out.reason[i] = s.reason;
    }
    try t.expectEqual(@as(usize, 0), f.be.ring.flights.items.len);
    return out;
}
fn compare(spec: Run) !void {
    var cpu: Fixture = .{};
    try cpu.init(false);
    defer cpu.deinit();
    var gpu: Fixture = .{};
    try gpu.init(true);
    defer gpu.deinit();
    const a = try scenario(&cpu, spec);
    defer a.deinit();
    const b = try scenario(&gpu, spec);
    defer b.deinit();
    for (0..spec.streams) |i| {
        try t.expectEqualSlices(u32, a.tokens[i], b.tokens[i]);
        try t.expectEqual(a.reason[i], b.reason[i]);
        try t.expect(a.tokens[i].len <= spec.limit);
        if (spec.cancel_after) |n| {
            try t.expectEqual(n, b.tokens[i].len);
            try t.expectEqual(lanes.stream.Reason.cancelled, b.reason[i]);
        } else if (spec.eos.len > 0) {
            try t.expectEqual(lanes.stream.Reason.stop, b.reason[i]);
            try t.expectEqual(spec.eos[0], b.tokens[i][b.tokens[i].len - 1]);
        } else {
            try t.expectEqual(spec.limit, b.tokens[i].len);
            try t.expectEqual(lanes.stream.Reason.length, b.reason[i]);
        }
    }
    if (spec.logprobs == null) try t.expectEqual(@as(usize, 0), gpu.record.host_scans) else try t.expect(gpu.record.host_scans > 0);
}

test "Inkling GPU default: greedy and temperature one top-k/top-p for one and two streams" {
    const samplings = [_]?lanes.Sampling{
        null,
        .{ .seed = 1234, .temperature = 1, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 18508, .temperature = 1, .top_k = 100, .top_p = 0.9 },
        .{ .seed = 42, .temperature = 1, .top_k = 0, .top_p = 0.95 },
    };
    for (samplings) |s| for ([_]usize{ 1, 2 }) |n| try compare(.{ .sampling = s, .streams = n });
}

test "Inkling GPU default: max-token one and two bounds never emit the queued lookahead" {
    for ([_]?lanes.Sampling{ null, .{ .seed = 1234, .temperature = 1, .top_k = 20, .top_p = 0.95 } }) |sampling|
        for ([_]u32{ 1, 2 }) |n| try compare(.{ .limit = n, .streams = 2, .sampling = sampling });
}

test "Inkling GPU default: stop IDs truncate both routes at the same token" {
    var reference: Fixture = .{};
    try reference.init(false);
    defer reference.deinit();
    for ([_]?lanes.Sampling{ null, .{ .seed = 1234, .temperature = 1, .top_k = 20, .top_p = 0.95 } }) |sampling| {
        const full = try scenario(&reference, .{ .sampling = sampling });
        defer full.deinit();
        try compare(.{ .eos = &.{full.tokens[0][2]}, .sampling = sampling });
    }
}

test "Inkling GPU default: cancel mid-reply drains flights before stream buffers are freed" {
    for ([_]?lanes.Sampling{ null, .{ .seed = 1234, .temperature = 1, .top_k = 20, .top_p = 0.95 } }) |sampling|
        try compare(.{ .cancel_after = 3, .streams = 2, .sampling = sampling });
}

test "Inkling GPU default: resumed prompt has the same tokens and cached count" {
    var cpu: Fixture = .{};
    try cpu.init(false);
    defer cpu.deinit();
    var gpu: Fixture = .{};
    try gpu.init(true);
    defer gpu.deinit();
    var cached = try lanes.Stream.init(t.allocator, .{ .id = "prefix", .prompt = &.{ 1, 2 }, .max_new = 8 });
    defer cached.deinit(t.allocator);
    try gpu.be.backend().prefill(&cached);
    const snap = try backend.Metal.snapSave(gpu.be, &cached, 2);
    defer backend.Metal.snapDrop(gpu.be, snap);
    gpu.be.backend().release(&cached);
    for ([_]?lanes.Sampling{ null, .{ .seed = 1234, .temperature = 1, .top_k = 20, .top_p = 0.95 } }) |sampling| {
        const a = try scenario(&cpu, .{ .sampling = sampling });
        defer a.deinit();
        const b = try scenario(&gpu, .{ .saved = snap, .sampling = sampling });
        defer b.deinit();
        try t.expectEqualSlices(u32, a.tokens[0], b.tokens[0]);
        try t.expectEqual(@as(u32, 0), a.cached[0]);
        try t.expectEqual(@as(u32, 2), b.cached[0]);
    }
    try t.expectEqual(@as(usize, 0), gpu.record.host_scans);
}

test "Inkling GPU default: queue commits a flight before any wait or host logits scan" {
    var f: Fixture = .{};
    try f.init(true);
    defer f.deinit();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "flight", .prompt = &.{ 1, 2, 3 }, .max_new = 8 });
    defer s.deinit(t.allocator);
    const b = f.be.backend();
    try b.prefill(&s);
    defer b.release(&s);
    const first = try b.first(&s, 3);
    const waits = f.record.waits;
    const commits = f.record.commits;
    const h = try b.queue(&s, .{ .handle = first }, 4);
    try t.expectEqual(commits + 1, f.record.commits);
    try t.expectEqual(waits, f.record.waits);
    try t.expectEqual(@as(usize, 0), f.record.host_scans);
    _ = try b.read(h);
    try t.expect(f.record.waits > waits);
}

test "Inkling GPU default: grammar mask and logprobs retain the host path" {
    try compare(.{ .logprobs = 3 });
    var f: Fixture = .{};
    try f.init(true);
    defer f.deinit();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "mask", .prompt = &.{ 1, 2, 3 }, .max_new = 8 });
    defer s.deinit(t.allocator);
    const b = f.be.backend();
    try b.prefill(&s);
    defer b.release(&s);
    const h = try b.vtable.first_masked.?(b.ptr, &s, 3, &.{@as(u32, 1) << 7});
    try t.expectEqual(@as(u32, 7), try b.read(h));
    try t.expect(f.record.host_scans > 0);
}

test "Inkling GPU default: DSpark and DFlash2 tap-backed rounds preserve the CPU target tokens" {
    var plain: Fixture = .{};
    try plain.init(false);
    defer plain.deinit();
    const reference = try scenario(&plain, .{});
    defer reference.deinit();
    for ([_][]const u8{ "DSpark", "DFlash2" }) |kind| {
        var f: Fixture = .{};
        try f.init(true);
        defer f.deinit();
        var d: @import("inkling2_gpu_tokens_draft.zig").CopyDrafter = .{ .kind = kind, .oracle = reference.tokens[0], .prompt_len = 3 };
        defer d.deinit();
        var wrapped = try lanes.drafted.Drafted.init(t.allocator, f.be.backend(), d.drafter());
        defer wrapped.deinit();
        var facts = wrapped.facts(f.be.facts());
        facts.exact_width = 8;
        try t.expect(!facts.gpu_tokens);
        var costs: [8]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, i| c.* = .{ .width = @intCast(i), .ms = @floatFromInt(i) };
        facts.window_costs = &costs;
        var cfg = try lanes.Config.init(t.allocator, facts, 8, 8);
        defer cfg.deinit(t.allocator);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(t.allocator, &cfg, wrapped.backend(), clock.clock());
        defer e.deinit();
        var stream = try lanes.Stream.init(t.allocator, .{ .id = kind, .prompt = &.{ 1, 2, 3 }, .max_new = 8 });
        defer stream.deinit(t.allocator);
        try e.addStream(&stream);
        while (e.activeCount() > 0) try e.step();
        try t.expectEqualSlices(u32, reference.tokens[0], stream.emitted());
        try t.expect(f.record.host_scans > 0);
    }
}

test "Inkling GPU default: explicit opt-out reports host token selection" {
    var f: Fixture = .{};
    try f.init(false);
    defer f.deinit();
    try t.expect(!f.be.facts().gpu_tokens);
    const ids = try scenario(&f, .{});
    defer ids.deinit();
    try t.expect(f.record.host_scans > 0);
}

test "Inkling GPU default: served window width and shared multi-row draws preserve both stream sequences" {
    for ([_]?lanes.Sampling{
        null,
        .{ .seed = 0x123456789abcdef0, .temperature = 1, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 18508, .temperature = 1, .top_k = 100, .top_p = 0.9 },
        .{ .seed = 42, .temperature = 1, .top_k = 0, .top_p = 0.95 },
    }) |sampling| try compare(.{ .width = 16, .streams = 2, .sampling = sampling });
}

test {
    _ = @import("src/families/inkling2/metal/gpu_tokens_test.zig");
}

/// Rows the recording device ranked as core/exact_topk.metal would, by its reference.
fn exactRows(r: *const m.Record) usize {
    var n: usize = 0;
    for (r.commands.items) |c| for (c.ops[0..c.len]) |op| {
        n += @intFromBool(op == .exact);
    };
    return n;
}

const exact_sampling: lanes.Sampling = .{ .seed = 0x5eed_1422, .temperature = 0.8, .top_k = 20, .top_p = 0.9, .min_p = 0.05 };

test "Inkling GPU default: exact candidates draw DSpark and DFlash2 sampled verify rows, tokens as the host's" {
    var plain: Fixture = .{};
    try plain.init(false);
    defer plain.deinit();
    plain.be.options.exact_draws = false;
    const reference = try scenario(&plain, .{ .sampling = exact_sampling });
    defer reference.deinit();
    const wrong = try t.allocator.alloc(u32, reference.tokens[0].len); // every draft rejected at its first token
    defer t.allocator.free(wrong);
    for (wrong, reference.tokens[0]) |*w, x| w.* = (x + 7) % 32;
    for ([_][]const u8{ "DSpark", "DFlash2" }) |kind| for ([_][]const u32{ reference.tokens[0], wrong }) |oracle| {
        var tokens: [2][]u32 = undefined;
        var rows: [2]usize = undefined;
        var scans: [2]usize = undefined;
        for ([_]bool{ false, true }, 0..) |on, j| {
            var f: Fixture = .{};
            try f.init(null);
            defer f.deinit();
            f.be.options.exact_draws = on;
            var d: @import("inkling2_gpu_tokens_draft.zig").CopyDrafter = .{ .kind = kind, .oracle = oracle, .prompt_len = 3 };
            defer d.deinit();
            var wrapped = try lanes.drafted.Drafted.init(t.allocator, f.be.backend(), d.drafter());
            defer wrapped.deinit();
            var facts = wrapped.facts(f.be.facts());
            facts.exact_width = 8;
            var costs: [8]lanes.config.Cost = undefined;
            for (&costs, 1..) |*c, i| c.* = .{ .width = @intCast(i), .ms = @floatFromInt(i) };
            facts.window_costs = &costs;
            var cfg = try lanes.Config.init(t.allocator, facts, 8, 8);
            defer cfg.deinit(t.allocator);
            var clock: lanes.fake.FixedClock = .{};
            var e = lanes.Engine.init(t.allocator, &cfg, wrapped.backend(), clock.clock());
            defer e.deinit();
            var stream = try lanes.Stream.init(t.allocator, .{ .id = kind, .prompt = &.{ 1, 2, 3 }, .max_new = 8, .sampling = exact_sampling });
            defer stream.deinit(t.allocator);
            try e.addStream(&stream);
            while (e.activeCount() > 0) try e.step();
            tokens[j] = try t.allocator.dupe(u32, stream.emitted());
            rows[j] = exactRows(&f.record);
            scans[j] = f.record.host_scans;
        }
        defer for (tokens) |x| t.allocator.free(x);
        try t.expectEqualSlices(u32, reference.tokens[0], tokens[0]);
        try t.expectEqualSlices(u32, tokens[0], tokens[1]);
        try t.expectEqual(@as(usize, 0), rows[0]);
        try t.expect(rows[1] > 0 and scans[1] < scans[0]);
    };
}

test "Inkling GPU default: exact candidates keep interleaved sampled streams at every window width" {
    for ([_]u32{ 1, 2, 4, 8 }) |width| for ([_]usize{ 1, 2 }) |streams| {
        var results: [2]Result = undefined;
        for ([_]bool{ false, true }, 0..) |on, j| {
            var f: Fixture = .{};
            try f.init(false);
            defer f.deinit();
            f.be.options.exact_draws = on;
            results[j] = try scenario(&f, .{ .width = width, .streams = streams, .sampling = exact_sampling });
            try t.expectEqual(on, exactRows(&f.record) > 0);
        }
        defer for (results) |x| x.deinit();
        for (results[0].tokens, results[1].tokens) |a, b| try t.expectEqualSlices(u32, a, b);
    };
}

test "Inkling GPU default: a masked, logprob or penalized row keeps the host draw; others take exact candidates" {
    const policy = @import("src/families/inkling2/metal/gpu_tokens_policy.zig");
    var s = try lanes.Stream.init(t.allocator, .{ .id = "policy", .prompt = &.{1}, .max_new = 1, .sampling = exact_sampling });
    defer s.deinit(t.allocator);
    try t.expect(policy.exact(true, &s, false));
    try t.expect(!policy.exact(false, &s, false) and !policy.exact(true, &s, true));
    s.logprobs = 1;
    try t.expect(!policy.exact(true, &s, false));
    s.logprobs = null;
    s.penalties = .{ .presence = 0.5 };
    try t.expect(!policy.exact(true, &s, false));
    s.penalties = .{};
    for ([_]u32{ 0, 129 }) |k| {
        s.sampling.?.top_k = k;
        try t.expect(!policy.exact(true, &s, false));
    }
    s.sampling.?.top_k = 128;
    s.sampling.?.temperature = 0;
    try t.expect(!policy.exact(true, &s, false));
    s.sampling = null;
    try t.expect(!policy.exact(true, &s, false));
}

test "Inkling GPU default: a sampler library failing after earlier pipelines releases each of them once" {
    for (0..3) |fail| { // the sampler's own two libraries, then the exact candidates' after rule_1024 exists
        var record: m.Record = .{ .gpa = t.allocator };
        defer record.deinit();
        record.fail_library = fail;
        try t.expectError(error.LibraryLoad, sample.SamplePipelines.load(.{ .record = &record }));
        try t.expectEqual(record.pipelines, record.released);
    }
    var record: m.Record = .{ .gpa = t.allocator };
    defer record.deinit();
    var pipes = try sample.SamplePipelines.load(.{ .record = &record });
    try t.expectEqual(@as(usize, 5), record.pipelines);
    pipes.deinit();
    try t.expectEqual(record.pipelines, record.released);
}
