const std = @import("std");
const looped = @import("looped_config.zig");
const schedule = @import("looped_schedule.zig");
const t = std.testing;

const adapter: looped.Adapter = .{
    .core_start = 24,
    .core_end = 40,
    .mixer_rank = 128,
    .entry_rank = 128,
    .lora_rank = 16,
    .lora_alpha = 32,
    .coda_lora_rank = 16,
    .coda_lora_layers = 12,
    .t_max = 4,
};

fn kinds() [64]bool {
    var linear: [64]bool = @splat(true);
    for (0..64) |i| if (i % 4 == 3) {
        linear[i] = false;
    };
    return linear;
}

test "looped schedule: one pass is the plain 64-layer order with no adapter part" {
    const linear = kinds();
    const s = try schedule.build(adapter, &linear, 1);
    try t.expectEqual(@as(usize, 64), s.len);
    try t.expectEqual(@as(usize, 48), s.deltas);
    try t.expectEqual(@as(usize, 16), s.attentions);
    for (s.slice(), 0..) |step, i| {
        try t.expectEqual(i, step.exec.layer);
        try t.expectEqual(@as(usize, 0), step.pass);
        try t.expectEqual(@as(?usize, null), step.core);
        try t.expectEqual(@as(?usize, null), step.coda);
        try t.expect(!step.entry and step.rows == null);
        try t.expectEqual(if (i < 24) schedule.Role.prelude else if (i < 40) schedule.Role.core else schedule.Role.coda, step.role);
    }
}

test "looped schedule: the logical layer count and state slots follow the loop count" {
    const linear = kinds();
    // 64, 80, 96, 112 executions; the core adds 12 linear and 4 attention slots per extra pass.
    for ([_]usize{ 64, 80, 96, 112 }, 1..) |want, n| {
        const s = try schedule.build(adapter, &linear, n);
        try t.expectEqual(want, s.len);
        try t.expectEqual(adapter.logicalLayers(n), s.len);
        try t.expectEqual(48 + 12 * (n - 1), s.deltas);
        try t.expectEqual(16 + 4 * (n - 1), s.attentions);
        // Every execution owns exactly one slot, numbered in order with no gap or reuse.
        var di: usize = 0;
        var ai: usize = 0;
        for (s.slice()) |step| {
            if (linear[step.exec.layer]) {
                try t.expectEqual(@as(?usize, di), step.exec.delta);
                di += 1;
            } else {
                try t.expectEqual(@as(?usize, ai), step.exec.attention);
                ai += 1;
            }
        }
    }
}

test "looped schedule: three passes order, adapter rows and entries" {
    const linear = kinds();
    const s = try schedule.build(adapter, &linear, 3);
    for (s.slice(), 0..) |step, i| {
        const layer: usize = if (i < 24) i else if (i < 72) 24 + (i - 24) % 16 else i - 32;
        try t.expectEqual(layer, step.exec.layer);
        if (i >= 24 and i < 72) {
            const pass = (i - 24) / 16;
            try t.expectEqual(pass, step.pass);
            try t.expectEqual(pass > 0 and layer == 24, step.entry);
            if (pass == 0) {
                try t.expect(step.core == null and step.rows == null);
            } else {
                try t.expectEqual(@as(?usize, layer - 24), step.core);
                // T = 3: pass 1 reads rows (0, 1), pass 2 reads rows (1, 0).
                try t.expectEqual(pass - 1, step.rows.?.pass);
                try t.expectEqual(3 - 1 - pass, step.rows.?.rem);
            }
        } else try t.expect(step.core == null and !step.entry);
        if (i >= 72) {
            try t.expectEqual(schedule.Role.coda, step.role);
            try t.expectEqual(if (layer < 52) @as(?usize, layer - 40) else null, step.coda);
        }
    }
}

test "looped schedule: rem rows depend on the loop count, pass rows do not" {
    const linear = kinds();
    for (2..5) |n| {
        const s = try schedule.build(adapter, &linear, n);
        var seen: [4]bool = @splat(false);
        for (s.slice()) |step| if (step.entry) {
            const r = step.rows.?;
            try t.expectEqual(step.pass - 1, r.pass);
            try t.expectEqual(n - 1 - step.pass, r.rem);
            seen[step.pass] = true;
        };
        for (seen, 0..) |v, p| try t.expectEqual(p >= 1 and p < n, v);
    }
}

fn quiet(_: []const u8) void {}

test "looped schedule: refusals" {
    const linear = kinds();
    const sink = looped.report;
    looped.report = quiet;
    defer looped.report = sink;
    try t.expectError(error.BadLoopCount, schedule.build(adapter, &linear, 0));
    try t.expectError(error.BadLoopCount, schedule.build(adapter, &linear, 5));
    var low = adapter;
    low.t_max = 2;
    try t.expectError(error.BadLoopCount, schedule.build(low, &linear, 3));
    try t.expectError(error.UnsupportedAdapterLayout, schedule.build(adapter, linear[0..32], 2));
}

fn legacySteps(a: looped.Adapter, linear: []const bool, passes: usize) schedule.Schedule {
    const visits = @import("loop_legacy_test_ref.zig").expected(linear, .{
        .start = a.core_start,
        .end = a.core_end,
        .count = passes,
        .mhc = null,
    });
    var out: schedule.Schedule = .{ .passes = passes, .deltas = visits.deltas, .attentions = visits.attentions };
    for (visits.slice(), 0..) |exec, i| {
        var step: schedule.Step = .{
            .exec = exec,
            .role = .prelude,
            .pass = 0,
            .core = null,
            .coda = null,
            .entry = false,
            .rows = null,
        };
        if (exec.layer >= a.core_end) {
            step.role = .coda;
            if (passes > 1 and exec.layer - a.core_end < a.coda_lora_layers) step.coda = exec.layer - a.core_end;
        } else if (exec.layer >= a.core_start) {
            step.role = .core;
            step.pass = (i - a.core_start) / (a.core_end - a.core_start);
            if (step.pass > 0) {
                step.core = exec.layer - a.core_start;
                step.entry = exec.layer == a.core_start;
                step.rows = .{ .pass = step.pass - 1, .rem = passes - 1 - step.pass };
            }
        }
        out.steps[out.len] = step;
        out.len += 1;
    }
    return out;
}

fn firstMismatch(wanted: []const schedule.Step, actual: []const schedule.Step) ?usize {
    for (wanted, actual, 0..) |w, a, i| if (!std.meta.eql(w, a)) return i;
    return null;
}

test "Looped Qwen3.8-27B: every visit, state slot and adapter action matches the legacy schedule at T=1..4" {
    const linear = kinds();
    for (1..adapter.t_max + 1) |passes| {
        const wanted = legacySteps(adapter, &linear, passes);
        var actual = try schedule.build(adapter, &linear, passes);
        try t.expectEqual(wanted.deltas, actual.deltas);
        try t.expectEqual(wanted.attentions, actual.attentions);
        try t.expectEqualDeep(wanted.slice(), actual.slice());
        try t.expectEqual(@as(?usize, null), firstMismatch(wanted.slice(), actual.slice()));
        if (passes > 1) {
            const at = adapter.core_end;
            actual.steps[at].exec.delta = actual.steps[at].exec.delta.? + 1;
            try t.expectEqual(@as(?usize, at), firstMismatch(wanted.slice(), actual.slice()));
        }
    }
}
