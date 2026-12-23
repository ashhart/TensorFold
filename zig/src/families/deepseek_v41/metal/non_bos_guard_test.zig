const std = @import("std");
const t = std.testing;
const adapter = @import("non_bos_guard.zig");
const g = @import("glue.zig");
const ctx = @import("ctx.zig");
const weights = @import("weights.zig");

fn ref(id: usize) g.Ref {
    return .{ .buf = .{ .id = @ptrFromInt(id) }, .off = 16 };
}

test "non-BOS Metal: decode and mixed slots select by absolute position, preserving image flags" {
    const cfg: @import("dsv41").config.Config = .{};
    var scratch: @import("scratch.zig").Scratch = undefined;
    scratch.logits = ref(1);
    scratch.image = ref(2);
    scratch.picks = ref(3);
    scratch.wts = ref(4);
    var w: weights.Layer = undefined;
    w.gate_b = ref(5);
    w.gate_bvl = ref(6);
    w.non_bos_bias = ref(7).buf;
    var x: ctx.Ctx = undefined;
    x.c = &cfg;
    x.s = &scratch;
    x.segs = &.{};
    x.rows = 3;
    for ([_]u32{ 0, 9 }) |start| {
        x.p0 = start;
        const r = adapter.decode(&x, &w);
        for (0..3) |row| {
            const part = adapter.slice(r, @intCast(row), cfg.topk);
            try t.expectEqual(if (start + row == 0) w.gate_b.buf.id else w.non_bos_bias.?.id, part.bias.buf.id);
            try t.expectEqual(w.gate_bvl.?.buf.id, part.bias_vl.buf.id);
            try t.expectEqual(scratch.image.buf.id, part.image.buf.id);
            try t.expectEqual(scratch.image.off + row, part.image.off);
        }
    }
    const segs = [_]ctx.Seg{ .{ .slot = undefined, .p0 = 0, .r0 = 0, .n = 2 }, .{ .slot = undefined, .p0 = 7, .r0 = 2, .n = 1 }, .{ .slot = undefined, .p0 = 0, .r0 = 3, .n = 1 } };
    x.segs = &segs;
    const mixed = adapter.decode(&x, &w);
    try t.expectEqual(@as(u64, 9), mixed.guard.?.original_rows);
    w.non_bos_bias = null;
    const off = adapter.decode(&x, &w);
    try t.expect(off.guard == null);
    try t.expectEqual(w.gate_b, off.bias);
    try t.expectEqual(scratch.image, off.image);
}

test "non-BOS Metal: prompt start, chunk offsets, image bias and text-only fallback" {
    const cfg: @import("dsv41").config.Config = .{};
    var scratch: @import("prompt_scratch.zig").Scratch = undefined;
    scratch.logits = ref(1);
    scratch.image = ref(2);
    scratch.picks = ref(3);
    scratch.wts = ref(4);
    var w: weights.Layer = undefined;
    w.gate_b = ref(5);
    w.gate_bvl = ref(6);
    w.non_bos_bias = ref(7).buf;
    var x: @import("prompt_layer.zig").Px = undefined;
    x.c = &cfg;
    x.s = &scratch;
    for ([_]u32{ 0, 1, 2048 }) |start| {
        x.a = start;
        const r = adapter.prompt(&x, &w, start);
        const part = adapter.slice(r, 0, cfg.topk);
        try t.expectEqual(if (start == 0) w.gate_b.buf.id else w.non_bos_bias.?.id, part.bias.buf.id);
        try t.expectEqual(w.gate_bvl.?, part.bias_vl);
        try t.expectEqual(scratch.image, part.image);
        const later = adapter.slice(r, 1, cfg.topk);
        try t.expectEqual(w.non_bos_bias.?.id, later.bias.buf.id);
        try t.expectEqual(scratch.logits.off + cfg.experts * 4, later.logits.off);
        try t.expectEqual(scratch.picks.off + cfg.topk * 4, later.picks.off);
    }
    w.gate_bvl = null;
    const text = adapter.slice(adapter.prompt(&x, &w, 2048), 0, cfg.topk);
    try t.expectEqual(text.bias, text.bias_vl);
}
