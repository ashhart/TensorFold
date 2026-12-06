const std = @import("std");
const t = std.testing;
const config = @import("looped_config.zig");
const plan = @import("looped_plan.zig");
const schedule = @import("loop_schedule.zig");

const adapter: config.Adapter = .{
    .core_start = 24,
    .core_end = 40,
    .mixer_rank = 32,
    .entry_rank = 64,
    .lora_rank = 16,
    .lora_alpha = 32,
    .coda_lora_rank = 16,
    .coda_lora_layers = 12,
    .t_max = 4,
};

test "Qwen3.5 loop adapter plan: T=1 carries no adapter ops" {
    const loop = config.loopConfig(adapter);
    const s = try schedule.build(&@as([64]bool, @splat(true)), loop);
    for (s.slice()) |st| {
        try t.expectEqual(plan.Ops{}, plan.stepOps(adapter, 1, st));
    }
}

test "Qwen3.5 loop adapter plan: T=3 fires entry once, mixer per core step, rem descending" {
    const loop = (try config.loopConfig(adapter).withLoops(3));
    const s = try schedule.build(&@as([64]bool, @splat(true)), loop);
    var entries: usize = 0;
    var mixers: usize = 0;
    for (s.slice()) |st| {
        const ops = plan.stepOps(adapter, 3, st);
        if (st.layer < 24) try t.expectEqual(plan.Ops{}, ops);
        if (ops.entry) {
            entries += 1;
            try t.expect(st.pass > 0 and st.layer == 24);
        }
        if (ops.mixer) {
            mixers += 1;
            try t.expect(st.pass > 0);
            try t.expectEqual(2 - st.pass, ops.rem_idx.?);
        }
        if (st.pass > 0 and st.layer >= 24 and st.layer < 40) {
            try t.expectEqual(st.pass - 1, ops.p_idx.?);
        }
    }
    try t.expectEqual(@as(usize, 2), entries);
    try t.expectEqual(@as(usize, 32), mixers);
}

test "Qwen3.5 loop adapter plan: coda layers get scale-only ops in the tail" {
    const loop = try config.loopConfig(adapter).withLoops(2);
    const s = try schedule.build(&@as([64]bool, @splat(true)), loop);
    var codas: usize = 0;
    for (s.slice()) |st| {
        const ops = plan.stepOps(adapter, 2, st);
        if (ops.coda) {
            codas += 1;
            try t.expect(st.layer >= 40 and st.layer < 52);
            try t.expectEqual(@as(?usize, null), ops.p_idx);
            try t.expect(!ops.entry and !ops.mixer);
        }
        if (st.layer >= 52) try t.expectEqual(plan.Ops{}, ops);
    }
    try t.expectEqual(@as(usize, 12), codas);
}
