//! Actual projection cache construction and encoding at a recording Metal boundary.
const std = @import("std");
const mtl = @import("metal");
const quant = @import("src/families/qwen27/quant_gpu.zig");
const projection = @import("src/families/qwen27/projection.zig");
pub const dflash_projection = @import("src/core/dflash_projection.zig");
pub const lane_projection = @import("src/core/lane_projection.zig");
pub const row_projection = @import("src/core/row_projection.zig");
pub const checkpoint_metal = @import("src/core/checkpoint_metal.zig");
pub const gpu_profile = @import("src/core/gpu_profile.zig");
const a = std.testing.allocator;
const t = std.testing;

test "qwen27 quant: mixed-stack default retains per-row dispatch and batching requires explicit opt-in" {
    for ([_]?bool{ null, false, true }) |setting| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .prompt = true };
        defer k.deinit();
        if (setting) |on| k.stack_rows = on;
        var first = matrix(&r, 128);
        first.bits = 5;
        var second = matrix(&r, 128);
        second.bits = 6;
        const runs = [_]projection.Run{ .{ .linear = first, .first = 0 }, .{ .linear = second, .first = 128 } };
        var stack = matrix(&r, 256);
        stack.runs = &runs;
        const ref: quant.Ref = .{ .buffer = r.virtual() };
        try k.quant(r.encoder(), stack, ref, .{ .ref = ref, .stride = 3 }, ref, ref, 3);
        if (setting orelse false) {
            try t.expectEqual(@as(usize, 4), r.count);
            try t.expectEqualStrings("q27_stack", r.launches[1].name);
            try t.expectEqualStrings("q27_stack", r.launches[3].name);
            try t.expectEqual(@as(usize, 3), r.launches[0].rows);
            try t.expectEqual(@as(usize, 3), r.launches[2].rows);
        } else {
            try t.expectEqual(@as(usize, 6), r.count);
            try t.expect(k.stage == null);
            for (r.launches[0..r.count], 0..) |call, i| {
                try t.expect(!std.mem.eql(u8, call.name, "q27_stack"));
                try t.expectEqual(@as(usize, 1), call.rows);
                try t.expectEqual((i % 3 * 256 + i / 3 * 128) * 2, call.bindings[4].?.offset);
            }
        }
    }
}

test "qwen27 quant: prompt staging joins residency before use and leaves before resize or teardown" {
    const Follow = struct {
        bytes: usize = 0,
        joins: usize = 0,
        leaves: usize = 0,
        fn join(ptr: *anyopaque, b: mtl.Buffer) void {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            f.bytes += b.length();
            f.joins += 1;
        }
        fn leave(ptr: *anyopaque, b: mtl.Buffer) void {
            const f: *@This() = @ptrCast(@alignCast(ptr));
            f.bytes -= b.length();
            f.leaves += 1;
        }
    };
    var r: mtl.Record = .{};
    var k = quant.Kernels{ .allocator = a, .device = r.device() };
    var alive = true;
    defer if (alive) k.deinit();
    var follow: Follow = .{};
    const hook: mtl.ResidencySet.Follow = .{ .ctx = &follow, .join = Follow.join, .leave = Follow.leave };
    _ = try @import("src/families/qwen27/quant_stack.zig").staging(&k, 64);
    k.setResident(hook);
    try t.expectEqual(@as(usize, 64), follow.bytes);
    _ = try @import("src/families/qwen27/quant_stack.zig").staging(&k, 128);
    try t.expectEqual(@as(usize, 128), follow.bytes);
    _ = try @import("src/families/qwen27/quant_stack.zig").staging(&k, 64);
    try t.expectEqual(@as(usize, 2), follow.joins);
    var p = matrix(&r, 128);
    p.bits = 5;
    p.bytes = true;
    try launch(&k, &r, p, 1);
    try t.expectEqual(@as(usize, 128 + 320), follow.bytes);
    try launch(&k, &r, p, 3);
    try t.expectEqual(@as(usize, 128 + 960), follow.bytes);
    k.setResident(null);
    try t.expectEqual(@as(usize, 0), follow.bytes);
    try t.expectEqual(follow.joins, follow.leaves);
    k.setResident(hook);
    try t.expectEqual(@as(usize, 128 + 960), follow.bytes);
    k.deinit();
    alive = false;
    try t.expectEqual(@as(usize, 0), follow.bytes);
    try t.expectEqual(follow.joins, follow.leaves);
    try t.expectEqual(@as(usize, 0), r.live_bytes);
}

test "qwen27 quant: widening five-bit rows preserves every code across word and row boundaries" {
    const width = 64;
    var words: [2 * width * 5 / 32]u32 = @splat(0);
    var expected: [2 * width]u8 = undefined;
    for (0..2) |row| for (0..width) |col| {
        const code: u32 = @intCast((row * 13 + col * 7) % 32);
        const at = row * width * 5 + col * 5;
        words[at / 32] |= code << @intCast(at % 32);
        if (at % 32 > 27) words[at / 32 + 1] |= code >> @intCast(32 - at % 32);
        expected[row * width + col] = @intCast(code);
    };
    var actual: [2 * width]u8 = undefined;
    projection.widenCodes(.{ .words = &words, .scales = &.{}, .biases = &.{}, .rows = 2 }, width, 5, &actual);
    try t.expectEqualSlices(u8, &expected, &actual);

test "qwen27 quant: prepared inline sums reject malformed schedules before allocation" {
    const affine = @import("src/core/affine4_lane.zig");
    const weights: [32 * 64]u16 = @splat(0x3f80);
    var prepared = try affine.cpu.prepare(a, &weights, 32, 64);
    defer prepared.deinit();
    var r: mtl.Record = .{};
    const order = try lane_projection.RegOrder.init(r.device());
    defer order.deinit();
    for ([_]bool{ false, true }) |enabled| for ([_]usize{ 0, 33, std.math.maxInt(usize) }) |sk| {
        try t.expectError(error.InvalidSchedule, affine.Adapter.initWithInlineSums(a, r.device(), prepared, sk, order, enabled));
        try t.expectEqual(@as(usize, 0), r.live_bytes);
        try t.expectEqual(@as(usize, 0), r.count);
    };
}

fn matrix(r: *mtl.Record, n: u32) projection.Linear {
    return .{ .words = .{ .buffer = r.virtual() }, .pairs = .{ .buffer = r.virtual() }, .n = n, .k = 5120, .tile = 32, .slices = 1 };
}

fn launch(k: *quant.Kernels, r: *mtl.Record, p: projection.Linear, rows: u32) !void {
    const ref = quant.Ref{ .buffer = r.virtual() };
    try k.quant(r.encoder(), p, ref, null, ref, ref, rows);
}

test "qwen27 quant: prepared head is the first launch entry after short and long prompts" {
    for ([_]bool{ false, true }) |long_prompt| for ([_]u32{ 128, 129, 2048 }) |prompt_rows| {
        var r: mtl.Record = .{};
        {
            var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = long_prompt };
            defer k.deinit();
            const head = matrix(&r, @import("dflash").runtime_head.width);
            try k.prepareDecode(head);
            try t.expectEqual(@as(u32, 1), k.lanes.count());
            var entries = k.lanes.iterator();
            const first = entries.next().?;
            const prepared = first.key_ptr.*;
            const pipe = first.value_ptr.pipe.id;
            try t.expectEqualDeep(@TypeOf(prepared){ .kind = .projection, .n = 98592, .k = 5120, .slices = 1 }, prepared);
            try t.expectEqual(@as(u32, lane_projection.reg_rows), k.lanes.get(prepared).?.max_rows);
            try t.expectEqual(@as(usize, 1), r.libraries);
            try t.expectEqual(@as(usize, 2), r.pipelines);
            // Intervening target prompt traffic may build long entries, but cannot rename the decoded head.
            k.prompt = true;
            var body = matrix(&r, 34816);
            body.slices = 2;
            try launch(&k, &r, body, prompt_rows);
            k.prompt = false;
            const libraries = r.libraries;
            const pipelines = r.pipelines;
            for ([_]u32{ 1, 31, 128 }) |rows| {
                r.count = 0;
                try launch(&k, &r, head, rows);
                try t.expectEqual(@as(usize, 1), r.count);
                try t.expectEqual(pipe, r.launches[0].pipeline);
                try t.expectEqual(rows, r.launches[0].rows);
                try t.expect(k.lanes.contains(prepared));
                try t.expectEqual(@as(u32, 2), k.lanes.count());
                try t.expectEqual(libraries, r.libraries);
                try t.expectEqual(pipelines, r.pipelines);
            }
            try k.prepareDecode(head);
            try t.expectEqual(libraries, r.libraries);
        }
        try t.expectEqual(@as(usize, 0), r.live_bytes);
        try t.expectEqual(r.pipelines, r.released);
    };
}

test "qwen27 quant: prompt long key stays separate and dispatch takes the entry row capacity" {
    var r: mtl.Record = .{};
    var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = true };
    defer k.deinit();
    const head = matrix(&r, 98592);
    try k.prepareDecode(head);
    try t.expectEqual(@as(u32, 1), k.lanes.count());
    var entries = k.lanes.iterator();
    const first = entries.next().?;
    const short = first.key_ptr.*;
    const pipe = first.value_ptr.pipe.id;
    k.prompt = true;
    try launch(&k, &r, head, 2048);
    try t.expectEqual(@as(u32, 2), k.lanes.count());
    var long = short;
    long.long = true;
    try t.expect(k.lanes.contains(short));
    try t.expect(k.lanes.contains(long));
    const entry = k.lanes.get(long).?;
    try t.expectEqual(@as(u32, lane_projection.max_reg_rows), entry.max_rows);
    try t.expectEqual(@as(usize, 1), r.count);
    try t.expectEqual(entry.pipe.id, r.launches[0].pipeline);
    try t.expectEqual(@as(u32, 2048), r.launches[0].rows);
    try t.expect(entry.pipe.id != pipe);
    k.prompt = false;
    r.count = 0;
    try launch(&k, &r, head, 129);
    try t.expectEqual(@as(usize, 2), r.count);
    try t.expectEqual(pipe, r.launches[0].pipeline);
    try t.expectEqual(pipe, r.launches[1].pipeline);
    try t.expectEqual(@as(u32, 128), r.launches[0].rows);
    try t.expectEqual(@as(u32, 1), r.launches[1].rows);
}

test "qwen27 quant: failed preparation leaves no entry and a retry is reused" {
    var r = mtl.Record{ .fail_pipeline = true };
    var k = quant.Kernels{ .allocator = a, .device = r.device() };
    defer k.deinit();
    const head = matrix(&r, 98592);
    try t.expectError(error.PipelineBuild, k.prepareDecode(head));
    try t.expectEqual(@as(u32, 0), k.lanes.count());
    try t.expectEqual(@as(usize, 0), r.live_bytes);
    r.fail_pipeline = false;
    try k.prepareDecode(head);
    const count = r.pipelines;
    try launch(&k, &r, head, 1);
    try t.expectEqual(count, r.pipelines);
}

test "qwen27 quant: preparation skips projections that cannot take a decode lane" {
    var r: mtl.Record = .{};
    var k = quant.Kernels{ .allocator = a, .device = r.device() };
    defer k.deinit();
    const head = matrix(&r, 98592);
    k.prompt = true;
    try k.prepareDecode(head);
    k.prompt = false;
    var other = head;
    other.tile = 16;
    try k.prepareDecode(other);
    other = head;
    other.raw = .{ .w = r.virtual(), .scales = r.virtual(), .biases = r.virtual(), .n = head.n, .k = head.k };
    try k.prepareDecode(other);
    other = head;
    other.runs = &.{.{ .linear = head, .first = 0 }};
    try k.prepareDecode(other);
    try t.expectEqual(@as(u32, 0), k.lanes.count());
    try t.expectEqual(@as(usize, 0), r.libraries);
}

const wide_formats = [_]lane_projection.Format{
    .{ .bits = 8, .group = 64 }, .{ .bits = 6, .group = 32 }, .{ .bits = 5, .group = 32 },
    .{ .bits = 3, .group = 32 }, .{ .bits = 2, .group = 64 }, .{ .bits = 8, .group = 128 },
};

test "qwen27 quant: non-reg layouts admit whole prompt chunks with row-block source variants" {
    for (wide_formats) |format| {
        const long = lane_projection.Layout{ .n = 64, .k = 5120, .format = format, .rows = 2048, .row_blocks = true };
        try long.validate();
        var short = long;
        short.rows = 16;
        const text = try lane_projection.source(a, long);
        defer a.free(text);
        const old = try lane_projection.source(a, short);
        defer a.free(old);
        try t.expect(std.mem.indexOf(u8, old, "#define TF_ROW_BLOCKS 0\n") != null);
        try t.expect(std.mem.indexOf(u8, text, "#define TF_ROW_BLOCKS 1\n") != null);
        for ([_]usize{ 0, 15, 17, 2064 }) |rows| {
            short.rows = rows;
            try t.expectError(error.InvalidSchedule, short.validate());
        }
    }
}

test "qwen27 quant: each non-reg whole prompt is one projection dispatch" {
    for (wide_formats[1..]) |format| for ([_]u32{ 17, 1065, 2048 }) |rows| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = true, .prompt = true };
        defer k.deinit();
        var p = matrix(&r, 64);
        p.bits = format.bits;
        p.group = @intCast(format.group);
        const ref = quant.Ref{ .buffer = r.virtual() };
        const producer: ?quant.Sums = if (format.bits == 8 and format.group == 64) .{ .ref = ref, .stride = 2080 } else null;
        try k.quant(r.encoder(), p, ref, producer, ref, ref, rows);
        try t.expectEqual(@as(usize, 1), r.count);
        try t.expectEqual(rows, r.launches[0].rows);
        try t.expectEqual(@as(usize, (rows + 15) / 16), r.launches[0].grid.height);
        try t.expectEqual(@as(i32, if (producer != null) 2080 else @intCast((rows + 15) / 16 * 16)), r.launches[0].stride);
        var entries = k.lanes.valueIterator();
        const entry = entries.next().?;
        try t.expectEqual(@as(u32, 2048), entry.max_rows);
        if (entry.sums_buffer) |b| try t.expectEqual(@as(usize, 2048 * (5120 / format.group) * 4), b.length());
        // A decode or verify row still uses the short key and its original 16-row steps.
        k.prompt = false;
        r.count = 0;
        try k.quant(r.encoder(), p, ref, producer, ref, ref, 17);
        try t.expectEqual(@as(usize, 2), r.count);
        try t.expectEqual(@as(u32, 16), r.launches[0].rows);
        try t.expectEqual(@as(u32, 1), r.launches[1].rows);
        try t.expectEqual(@as(usize, 1), r.launches[0].grid.height);
        try t.expectEqual(@as(u32, 2), k.lanes.count());
        k.prompt = true;
        k.long_prompt = false;
        r.count = 0;
        try k.quant(r.encoder(), p, ref, producer, ref, ref, 2048);
        // Tensor units take the row blocks a dispatch at every width; elsewhere 16 rows a dispatch.
        if (r.device().tensorUnits()) {
            try t.expectEqual(@as(usize, 1), r.count);
            try t.expectEqual(@as(u32, 2048), r.launches[0].rows);
            try t.expectEqual(@as(usize, (2048 + 15) / 16), r.launches[0].grid.height);
        } else {
            try t.expectEqual(@as(usize, 128), r.count);
            for (r.launches[0..r.count]) |call| {
                try t.expectEqual(@as(u32, 16), call.rows);
                try t.expectEqual(@as(usize, 1), call.grid.height);
            }
        }
    };
}

test "qwen27 quant: cooperative and older-chip projections keep their 16-row limits" {
    var r: mtl.Record = .{};
    var layout = lane_projection.Layout{ .n = 64, .k = 512, .format = .{ .bits = 4, .group = 64 }, .cooperative = true };
    const coop = try lane_projection.Projection.init(a, r.device(), layout);
    defer coop.deinit();
    try t.expectEqual(@as(u32, 16), coop.max_rows);
    const ref = lane_projection.Ref{ .buf = r.virtual() };
    try coop.encode(r.encoder(), ref, ref, ref, ref, 16);
    try t.expectEqual(@as(usize, 1), r.launches[0].grid.height);
    try t.expectError(error.InvalidRows, coop.encode(r.encoder(), ref, ref, ref, ref, 17));
    layout.rows = 2048;
    try t.expectError(error.InvalidSchedule, layout.validate());
    layout.cooperative = false;
    layout.format = .{ .bits = 6, .group = 32 };
    r.tensor_units = false;
    const old = try lane_projection.Projection.init(a, r.device(), layout);
    defer old.deinit();
    try t.expectEqual(@as(u32, 16), old.max_rows);
    try t.expectError(error.InvalidRows, old.encode(r.encoder(), ref, ref, ref, ref, 17));
    const over_budget = lane_projection.Layout{ .n = 2048, .k = 5120, .format = .{ .bits = 8, .group = 128 }, .sk = 8 };
    try t.expectError(error.ThreadgroupMemoryLimit, over_budget.validate());
}

test "qwen27 quant: default non-reg callers retain scalar source and 16-row capacity" {
    for (wide_formats) |format| {
        var r: mtl.Record = .{};
        const layout = lane_projection.Layout{ .n = 64, .k = 5120, .format = format };
        const text = try lane_projection.source(a, layout);
        defer a.free(text);
        try t.expect(std.mem.indexOf(u8, text, "#define TF_ROW_BLOCKS 0\n") != null);
        const p = try lane_projection.Projection.init(a, r.device(), layout);
        defer p.deinit();
        try t.expectEqual(@as(u32, 16), p.max_rows);
        const ref = lane_projection.Ref{ .buf = r.virtual() };
        try p.encode(r.encoder(), ref, ref, ref, ref, 16);
        try t.expectEqual(@as(usize, 1), r.launches[0].grid.height);
        try t.expectError(error.InvalidRows, p.encode(r.encoder(), ref, ref, ref, ref, 17));
    }
}

test "qwen27 quant: non-reg prompt key opts in only above 16 rows" {
    for (wide_formats[1..]) |format| for ([_]u32{ 16, 17 }) |rows| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = true, .prompt = true };
        defer k.deinit();
        var p = matrix(&r, 64);
        p.bits = format.bits;
        p.group = @intCast(format.group);
        const ref = quant.Ref{ .buffer = r.virtual() };
        const sums: ?quant.Sums = if (format.bits == 8 and format.group == 64) .{ .ref = ref, .stride = 32 } else null;
        try k.quant(r.encoder(), p, ref, sums, ref, ref, rows);
        var entries = k.lanes.iterator();
        const entry = entries.next().?;
        try t.expectEqual(rows > 16, entry.key_ptr.long);
        try t.expectEqual(@as(u32, if (rows > 16) 2048 else 16), entry.value_ptr.max_rows);
        try t.expectEqual(@as(usize, 1), r.count);
        try t.expectEqual(@as(usize, if (rows > 16) 2 else 1), r.launches[0].grid.height);
    };
}

fn rawMatrix(r: *mtl.Record, n: u32, bits: u8, group: u32) projection.Linear {
    var p = matrix(r, n);
    p.raw = .{ .w = r.virtual(), .scales = r.virtual(), .biases = r.virtual(), .n = n, .k = p.k, .bits = bits, .group = group };
    return p;
}

/// Cache decisions only: the recording boundary cannot run the chip's one-time twin byte comparison.
fn twins(k: *quant.Kernels, p: projection.Linear) !void {
    try k.twins.put(a, .{ p.n, p.k }, false);
    try k.pair_twins.put(a, .{ p.n, p.k }, false);
    if (p.raw) |raw| try k.bit_twins.put(a, .{ raw.bits, p.n, p.k, p.gn }, false);
    for (p.runs) |run| try twins(k, run.linear);
}

test "qwen27 quant: independent q/kv and qkv/zba raw writes have one caller barrier" {
    for ([_][2]u32{ .{ 8192, 1024 }, .{ 12288, 6240 } }) |widths| {
        for ([_]u8{ 4, 8 }) |bits| for ([_]u32{ 32, 64 }) |group| {
            var r = mtl.Record{ .tensor_units = false };
            var k = quant.Kernels{ .allocator = a, .device = r.device() };
            defer k.deinit();
            const left = rawMatrix(&r, widths[0], bits, group);
            const right = rawMatrix(&r, widths[1], bits, group);
            try twins(&k, left);
            try twins(&k, right);
            const input = quant.Ref{ .buffer = r.virtual() };
            const q_out = quant.Ref{ .buffer = r.virtual(), .offset = 64 };
            const kv_out = quant.Ref{ .buffer = r.virtual(), .offset = 128 };
            for ([_]u32{ 1, 8, 128, 129 }) |rows| {
                r.count = 0;
                r.barriers = 0;
                const e = r.encoder();
                try k.quant(e, left, input, null, input, q_out, rows);
                const middle = r.count;
                try k.quant(e, right, input, null, input, kv_out, rows);
                e.barrier();
                try t.expect(middle > 0 and r.count > middle);
                for (r.launches[0..r.count], 0..) |l, i| {
                    try t.expectEqual(@as(usize, 0), l.barriers);
                    try t.expectEqual(input.buffer.id, l.input.?.id);
                    try t.expectEqual(if (i < middle) q_out.buffer.id else kv_out.buffer.id, l.output.?.id);
                }
                try t.expectEqual(@as(usize, 1), r.barriers);
            }
        };
    }
}

test "qwen27 quant: mixed raw columns remain unordered until the caller barrier" {
    for ([_]u32{ 32, 64 }) |group| {
        var r = mtl.Record{ .tensor_units = false };
        var k = quant.Kernels{ .allocator = a, .device = r.device() };
        defer k.deinit();
        const members = [_]projection.Run{
            .{ .linear = rawMatrix(&r, 512, 4, group), .first = 0 },
            .{ .linear = rawMatrix(&r, 512, 8, group), .first = 512 },
        };
        var mixed = matrix(&r, 1024);
        mixed.runs = &members;
        try twins(&k, mixed);
        const x = quant.Ref{ .buffer = r.virtual() };
        const y = quant.Ref{ .buffer = r.virtual(), .offset = 64 };
        try k.quant(r.encoder(), mixed, x, null, x, y, 129);
        try t.expectEqual(@as(usize, 4), r.count);
        for (r.launches[0..r.count], 0..) |l, i| {
            try t.expectEqual(@as(usize, 0), l.barriers);
            try t.expectEqual(y.buffer.id, l.output.?.id);
            try t.expectEqual(64 + (i % 2) * 128 * 1024 * 2 + (i / 2) * 512 * 2, l.output.?.offset);
        }
        r.encoder().barrier();
        try t.expectEqual(@as(usize, 1), r.barriers);
    }
}

test "qwen27 quant: norm and MLP compile XS only on tensor units and pad only its grid" {
    const glue = @import("core_delta");
    defer glue.flat_glue = true;
    var r: mtl.Record = .{};
    var k = quant.Kernels{ .allocator = a, .device = r.device(), .raw_tiles = false };
    defer k.deinit();
    const ref = quant.Ref{ .buffer = r.virtual() };
    // The flat glue's row-side MLP takes 16 rows a threadgroup, so its grid is padded rows over 16 on every chip.
    for ([_]bool{ false, true }) |flat| {
        glue.flat_glue = flat;
        for ([_]bool{ false, true, false }) |units| {
            r.tensor_units = units;
            for ([_]u32{ 1, 7, 16, 17 }) |rows| {
                r.count = 0;
                try k.norm(r.encoder(), ref, null, ref, ref, ref, ref, ref, ref, 512, rows);
                try k.norm(r.encoder(), ref, ref, ref, ref, ref, ref, ref, ref, 512, rows);
                try k.mlp(r.encoder(), ref, ref, ref, ref, ref, 1024, rows);
                try t.expectEqual(@as(usize, 3), r.count);
                for (r.launches[0..r.count], 0..) |l, i| {
                    try t.expectEqual(@as(?bool, units), l.xs);
                    const height: usize = if (flat and i == 2) quant.padded(rows) / 16 else if (units) quant.padded(rows) else rows;
                    try t.expectEqual(height, l.grid.height);
                }
            }
        }
    }
    try t.expectEqual(@as(u32, 8), k.cache.count());
    try t.expectEqual(@as(usize, 8), r.libraries);
}

test "qwen27 quant: production flat MLP retains classic and capacity fallbacks" {
    const delta = @import("core_delta");
    const saved = delta.flat_glue;
    defer delta.flat_glue = saved;
    for ([_]bool{ false, true }) |flat| for ([_]bool{ false, true }) |units| for ([_]usize{ 128, 256, 1024 }) |limit| {
        delta.flat_glue = flat;
        var r = mtl.Record{ .tensor_units = units, .max_threads = limit };
        var k = quant.Kernels{ .allocator = a, .device = r.device() };
        defer k.deinit();
        const refs = [_]quant.Ref{
            .{ .buffer = r.virtual(), .offset = 8 },
            .{ .buffer = r.virtual(), .offset = 16 },
            .{ .buffer = r.virtual(), .offset = 24 },
            .{ .buffer = r.virtual(), .offset = 32 },
            .{ .buffer = r.virtual(), .offset = 40 },
        };
        const selected = flat and limit >= 256;
        for ([_]u32{ 1, 7, 16, 17 }) |rows| {
            r.count = 0;
            try k.mlp(r.encoder(), refs[0], refs[1], refs[2], refs[3], refs[4], 1024, rows);
            try t.expectEqual(@as(usize, 1), r.count);
            const l = r.launches[0];
            try t.expectEqualStrings(if (selected) "q27_mlp_rows" else "custom_kernel_q27_mlp_xs_bfloat16_t_bfloat16_t_int32_t_bfloat16_t_float", l.name);
            try t.expectEqual(@as(?bool, units), l.xs);
            try t.expectEqual(@as(usize, 16), l.grid.width);
            try t.expectEqual(@as(usize, if (selected) quant.padded(rows) / 16 else if (units) quant.padded(rows) else rows), l.grid.height);
            try t.expectEqual(@as(usize, if (selected) 256 else 64), l.threads.width);
            try t.expectEqual(@as(u32, if (selected) 1024 else 0), l.width);
            for (refs, 0..) |ref, i| try t.expectEqualDeep(@as(?mtl.Binding, .{ .id = ref.buffer.id, .offset = ref.offset }), l.bindings[i]);
        }
    };
}

test "qwen27 quant: inline sums select fitting Q4 decode pipelines only with the switch on" {
    for ([_]bool{ false, true }) |enabled| {
        for ([_]u8{ 4, 5, 6 }) |bits| {
            var r: mtl.Record = .{};
            var k = quant.Kernels{ .allocator = a, .device = r.device(), .inline_sums = enabled };
            defer k.deinit();
            var p = matrix(&r, 5120);
            p.bits = bits;
            p.slices = 8;
            for ([_]u32{ 17408, 25600 }) |width| {
                p.k = width;
                try k.prepareDecode(p);
                const key = quant.Key{
                    .kind = .projection,
                    .n = p.n,
                    .k = p.k,
                    .bits = bits,
                    .slices = p.slices,
                    .inline_sums = enabled and bits == 4 and width == 17408,
                };
                try t.expectEqual(key.inline_sums, k.lanes.get(key).?.inline_sums);
            }
        }
    }
}

test "qwen27 quant: 5-, 6- and 8-bit g64 use reg lane keys with 128/2048 row capacity and producer sums" {
    for ([_]u8{ 5, 6, 8 }) |bits| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = true };
        defer k.deinit();
        var p = matrix(&r, 64);
        p.bits = bits;
        p.group = 64;
        const ref = quant.Ref{ .buffer = r.virtual() };
        const sums: quant.Sums = .{ .ref = ref, .stride = 2080 };
        try k.prepareDecode(p);
        try k.quant(r.encoder(), p, ref, sums, ref, ref, 128);
        try t.expectEqual(@as(usize, 1), r.count);
        try t.expectEqual(@as(u32, 128), r.launches[0].rows);
        try t.expectEqual(@as(i32, 2080), r.launches[0].stride);
        k.prompt = true;
        r.count = 0;
        try k.quant(r.encoder(), p, ref, sums, ref, ref, 2048);
        try t.expectEqual(@as(usize, 1), r.count);
        try t.expectEqual(@as(u32, 2048), r.launches[0].rows);
        try t.expectEqual(@as(u32, 2), k.lanes.count());
    }
}

test "qwen27 quant: 8-bit g64 keeps its skip and cut refusal on the reg key; 5- and 6-bit take both" {
    for ([_]u8{ 5, 6, 8 }) |bits| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device() };
        defer k.deinit();
        var p = matrix(&r, 128);
        p.bits = bits;
        p.group = 64;
        const ref = quant.Ref{ .buffer = r.virtual() };
        const sums: quant.Sums = .{ .ref = ref, .stride = 128 };
        const skipped = k.quantSkip(r.encoder(), p, ref, sums, ref, ref, 1, 1);
        const cut = k.quantCut(r.encoder(), p, ref, sums, ref, ref, 1, .{ 0, 40 });
        if (bits == 8) {
            try t.expectError(error.BadCoreProjectionRows, skipped);
            try t.expectError(error.BadCoreProjectionRows, cut);
            try t.expectEqual(@as(usize, 0), r.count);
        } else {
            try skipped;
            try cut;
            try t.expectEqual(@as(usize, 2), r.count);
        }
    }
}

test "qwen27 quant: 5-, 6- and 8-bit g64 keep v1.3.4's K split on decode and prompt; 4-bit keeps the M5 tables" {
    // the 27B's projection shapes (n, k): every row of the M5 and prompt tables
    const shapes = [_][2]u32{ .{ 5120, 17408 }, .{ 12288, 5120 }, .{ 10240, 5120 }, .{ 5120, 6144 }, .{ 34816, 5120 }, .{ 2048, 5120 }, .{ 6240, 5120 } };
    for ([_]u8{ 4, 5, 6, 8 }) |bits| for (shapes) |s| {
        const v134 = try projection.split(s[0], s[1]); // prepare's split before #4419 moved 5/6-bit onto the M5 table
        try t.expectEqual(if (bits == 4) @as(u32, 4) else v134, projection.laneSplit(bits, 64, .{ .slices = v134, .m5 = 4 }));
        try t.expectEqual(v134, projection.laneSplit(bits, 64, .{ .slices = v134, .m5 = null }));
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = true };
        defer k.deinit();
        var p = matrix(&r, s[0]);
        p.k = s[1];
        p.bits = bits;
        p.slices = if (bits == 4) projection.laneSplit(4, 64, .{ .slices = v134, .m5 = null }) else v134;
        const ref = quant.Ref{ .buffer = r.virtual() };
        const sums: quant.Sums = .{ .ref = ref, .stride = 2080 };
        try k.prepareDecode(p);
        try k.quant(r.encoder(), p, ref, sums, ref, ref, 1);
        k.prompt = true;
        try k.quant(r.encoder(), p, ref, sums, ref, ref, 128);
        try k.quant(r.encoder(), p, ref, sums, ref, ref, 2048);
        // every entry built for these rows: 5/6/8-bit at v1.3.4's split; 4-bit at main's decode or prompt-table split
        const prompt4 = projection.promptSplit(s[0], s[1]) orelse p.slices;
        var it = k.lanes.keyIterator();
        while (it.next()) |key| {
            if (bits == 4) try t.expect(key.slices == p.slices or key.slices == prompt4) else try t.expectEqual(v134, key.slices);
        }
    };
}
