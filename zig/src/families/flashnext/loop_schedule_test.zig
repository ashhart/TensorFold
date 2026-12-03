const std = @import("std");
const schedule = @import("loop_schedule.zig");
const config = @import("looped_config.zig");
const t = std.testing;

fn kinds() [config.base_layers]bool {
    var linear: [config.base_layers]bool = undefined;
    for (&linear, 0..) |*is_linear, layer| is_linear.* = layer % 4 != 3;
    return linear;
}

fn expectPhysical(step: schedule.Step, layer: usize) !void {
    try t.expectEqual(layer, step.layer);
    try t.expectEqual(@as(usize, 0), step.pass);
    try t.expect(!step.entry and !step.mixer);
    if (layer % 4 == 3) {
        try t.expectEqual(@as(usize, layer / 4), step.attention.?);
        try t.expect(step.delta == null);
    } else {
        try t.expectEqual(@as(usize, layer - layer / 4), step.delta.?);
        try t.expect(step.attention == null);
    }
}

test "looped Flash Next schedule: T=1 is the exact stock identity with no adapter" {
    const linear = kinds();
    const s = try schedule.build(&linear, 1);
    try t.expectEqual(@as(usize, 48), s.len);
    try t.expectEqual(@as(usize, 36), s.deltas);
    try t.expectEqual(@as(usize, 12), s.attentions);
    for (s.slice(), 0..) |step, layer| {
        try expectPhysical(step, layer);
        try t.expectEqual(schedule.Lora.none, step.lora);
    }
}

test "looped Flash Next schedule: T=2 isolates the extra core and enables only its coda LoRA" {
    const linear = kinds();
    const s = try schedule.build(&linear, 2);
    try t.expectEqual(@as(usize, 64), s.len);
    try t.expectEqual(@as(usize, 48), s.deltas);
    try t.expectEqual(@as(usize, 16), s.attentions);
    for (s.slice()[0..32], 0..) |step, layer| {
        try expectPhysical(step, layer);
        try t.expectEqual(schedule.Lora.none, step.lora);
    }
    for (s.slice()[32..48], 0..) |step, i| {
        const layer = 16 + i;
        try t.expectEqual(layer, step.layer);
        try t.expectEqual(@as(usize, 1), step.pass);
        try t.expect(step.mixer);
        try t.expectEqual(i == 0, step.entry);
        try t.expectEqual(schedule.Lora.core, step.lora);
        if (layer % 4 == 3) {
            try t.expectEqual(@as(usize, 4 + layer / 4), step.attention.?);
        } else {
            try t.expectEqual(@as(usize, 12 + layer - layer / 4), step.delta.?);
        }
    }
    for (s.slice()[48..], 0..) |step, i| {
        const layer = 32 + i;
        try expectPhysical(step, layer);
        try t.expectEqual(if (layer < 40) schedule.Lora.coda else schedule.Lora.none, step.lora);
    }
}

test "looped Flash Next schedule: deeper passes use disjoint states and every core has one entry and mixer" {
    const linear = kinds();
    const s = try schedule.build(&linear, 3);
    try t.expectEqual(@as(usize, 80), s.len);
    for (s.slice()[48..64], 0..) |step, i| {
        const layer = 16 + i;
        try t.expectEqual(layer, step.layer);
        try t.expectEqual(@as(usize, 2), step.pass);
        try t.expectEqual(i == 0, step.entry);
        try t.expect(step.mixer);
        if (layer % 4 == 3) {
            try t.expectEqual(@as(usize, 8 + layer / 4), step.attention.?);
        } else {
            try t.expectEqual(@as(usize, 24 + layer - layer / 4), step.delta.?);
        }
    }
    try t.expectEqual(@as(usize, 24), s.slice()[32].delta.?);
    try t.expectEqual(@as(usize, 35), s.slice()[46].delta.?);
    try t.expectEqual(@as(usize, 47), s.slice()[62].delta.?);
    try t.expectEqual(@as(usize, 8), s.slice()[35].attention.?);
    try t.expectEqual(@as(usize, 12), s.slice()[51].attention.?);
}

test "looped Flash Next schedule: the maximum layout is bounded and invalid inputs are refused" {
    const linear = kinds();
    const s = try schedule.build(&linear, 8);
    try t.expectEqual(@as(usize, 160), s.len);
    try t.expectEqual(@as(usize, 120), s.deltas);
    try t.expectEqual(@as(usize, 40), s.attentions);
    try t.expectEqual(@as(usize, 107), s.slice()[142].delta.?);
    try t.expectEqual(@as(usize, 35), s.slice()[143].attention.?);
    try t.expectEqual(@as(usize, 32), s.slice()[131].attention.?);
    try t.expectError(error.BadLoopCount, schedule.build(&linear, 0));
    try t.expectError(error.BadLoopCount, schedule.build(&linear, 9));
    try t.expectError(error.BadLayerLayout, schedule.build(linear[0..47], 2));
    var wrong = linear;
    wrong[3] = true;
    try t.expectError(error.BadLayerLayout, schedule.build(&wrong, 2));
}
