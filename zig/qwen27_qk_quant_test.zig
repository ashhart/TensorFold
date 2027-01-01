//! qk's one-row options and a mixed stack's decoded rows at a recording Metal boundary.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const qk = @import("src/core/qk_projection.zig");
const quant = @import("src/families/qwen27/quant_gpu.zig");
const projection = @import("src/families/qwen27/projection.zig");
const memory = @import("src/families/qwen27/prompt_memory.zig");
const a = std.testing.allocator;
const t = std.testing;

test "qwen27 quant: qk's shared source is unchanged and one-row options only prepend their defines" {
    const plain = try qk.source(a, 4, 8, false, 0);
    defer a.free(plain);
    const want = try std.fmt.allocPrint(a, "#define TF_SK 4\n#define TF_ROWS 8\n{s}", .{ks.core_qk});
    defer a.free(want);
    try t.expectEqualStrings(want, plain);
    const both = try qk.source(a, 4, 8, true, 40);
    defer a.free(both);
    try t.expect(std.mem.startsWith(u8, both, "#define TF_SK 4\n#define TF_ROWS 8\n#define TF_QK_COMPACT 1\n#define TF_QK_GROUPS 40\n"));
    try t.expect(std.mem.endsWith(u8, both, ks.core_qk));
}

test "qwen27 quant: qk's one-row options reuse the shared pipeline when off and compile one each when on" {
    var r: mtl.Record = .{};
    var q = qk.Pipelines.init(a, r.device());
    defer q.deinit();
    const shared = try q.get(4, 8);
    try t.expectEqual(shared.id, (try q.specialized(4, 8, 0, 40)).id);
    try t.expectEqual((try q.get(1, 8)).id, (try q.specialized(1, 8, 1, 0)).id); // one slice has nothing to compact
    const libraries = r.libraries;
    const compact = try q.specialized(4, 8, 1, 40);
    const fixed = try q.specialized(4, 8, 2, 40);
    try t.expect(compact.id != shared.id and fixed.id != shared.id and fixed.id != compact.id);
    try t.expectEqual(compact.id, (try q.specialized(4, 8, 1, 40)).id);
    try t.expectEqual(libraries + 2, r.libraries);
}

test "qwen27 quant: prompt and decoded rows take one stage, at the bytes startup charges" {
    var r: mtl.Record = .{};
    var k = quant.Kernels{ .allocator = a, .device = r.device(), .staged = 6144 };
    defer k.deinit();
    const c = @import("src/families/qwen27/config.zig").Config{ .hidden = 5120, .intermediate = 17408, .layers = 64, .vocab = 248320, .heads = 24, .kv_heads = 4, .head_dim = 256, .k_heads = 16, .v_heads = 48, .dk = 128, .dv = 128, .conv_kernel = 4, .eps = 1e-6, .rope_dims = 64, .rope_theta = 1e7 };
    const ref: quant.Ref = .{ .buffer = r.virtual() };
    for ([_]u32{ 1024, 6144 }) |n| { // k_proj's columns, then in_proj_z's
        const member = projection.Linear{ .words = .{ .buffer = r.virtual() }, .pairs = .{ .buffer = r.virtual() }, .n = n, .k = 5120, .tile = 32, .slices = 1, .bits = 5 };
        const runs = [_]projection.Run{.{ .linear = member, .first = 0 }};
        var stack = member;
        stack.runs = &runs;
        for ([_]struct { bool, u32 }{ .{ false, 3 }, .{ true, 3 }, .{ true, 2048 } }) |x| {
            k.prompt = x[0];
            r.count = 0;
            try k.quant(r.encoder(), stack, ref, .{ .ref = ref, .stride = x[1] }, ref, ref, x[1]);
            try t.expectEqual(memory.quantStageBytes(c, 512, false, k.staged), k.stage_bytes);
        }
    }
}

test "qwen27 quant: three or more rows of a mixed stack share products of at most 128 rows" {
    for ([_]bool{ false, true }) |prompt| for ([_]u32{ 1, 2, 3, 128, 129, 300 }) |rows| {
        var r: mtl.Record = .{};
        var k = quant.Kernels{ .allocator = a, .device = r.device(), .prompt = prompt };
        defer k.deinit();
        const member = projection.Linear{ .words = .{ .buffer = r.virtual() }, .pairs = .{ .buffer = r.virtual() }, .n = 128, .k = 5120, .tile = 32, .slices = 1, .bits = 5 };
        const runs = [_]projection.Run{ .{ .linear = member, .first = 0 }, .{ .linear = member, .first = 128 } };
        var stack = member;
        stack.n = 256;
        stack.runs = &runs;
        const ref: quant.Ref = .{ .buffer = r.virtual() };
        try k.quant(r.encoder(), stack, ref, .{ .ref = ref, .stride = rows }, ref, ref, rows);
        const blocks: usize = if (rows > 2) (rows + 127) / 128 else 0;
        var lane_rows: usize = 0;
        var placed: usize = 0;
        for (r.launches[0..r.count]) |call| {
            if (std.mem.eql(u8, call.name, "q27_stack")) {
                const first = placed / blocks * 128; // each member's blocks in turn, at its columns
                try t.expectEqual((placed % blocks * 128 * 256 + first) * 2, call.bindings[2].?.offset);
                placed += 1;
            } else { // its rows of the input and of the input's group sums
                const row = lane_rows % rows;
                try t.expectEqual(if (rows > 2) @min(128, rows - row) else 1, @as(usize, call.rows)); // a block a call
                try t.expectEqual(row * 5120 * 2, call.bindings[0].?.offset);
                try t.expectEqual(row * 4, call.bindings[5].?.offset);
                lane_rows += call.rows;
            }
        }
        try t.expectEqual(2 * blocks, placed);
        try t.expectEqual(@as(usize, 2 * rows), lane_rows);
        try t.expectEqual(if (blocks > 0) @as(usize, 128 * 128 * 2) else 0, k.stage_bytes);
    };
}

test "qwen27 quant: 5-, 6- and 8-bit rows past 16 pair their blocks on an Ultra, elsewhere a prompt's groups of eight do" {
    for ([_]u8{ 5, 6, 8 }) |bits| {
        var r: mtl.Record = .{};
        const m = projection.Linear{ .words = .{ .buffer = r.virtual() }, .pairs = .{ .buffer = r.virtual() }, .n = 64, .k = 5120, .tile = 32, .slices = 4, .bits = bits };
        const ref: quant.Ref = .{ .buffer = r.virtual() };
        // chip, pass, rows, launches, the last one's grid: two tiles, by blocks or pairs of blocks
        for ([_]struct { bool, bool, u32, usize, usize, usize }{
            .{ true, false, 16, 1, 2, 1 },   .{ true, false, 17, 1, 1, 2 },  .{ true, false, 48, 1, 2, 2 },  .{ true, false, 128, 1, 4, 2 },
            .{ true, true, 2048, 1, 64, 2 }, .{ true, true, 48, 1, 2, 2 },   .{ false, false, 48, 1, 2, 3 }, .{ false, false, 128, 1, 2, 8 },
            .{ false, true, 48, 1, 2, 3 },   .{ false, true, 128, 1, 2, 4 }, .{ false, true, 144, 2, 2, 1 }, .{ false, true, 300, 3, 2, 3 },
        }) |x| {
            var k = quant.Kernels{ .allocator = a, .device = r.device(), .long_prompt = x[0] };
            defer k.deinit();
            try k.prepareDecode(m);
            const prepared = r.libraries;
            k.prompt = x[1];
            r.count = 0;
            try k.quant(r.encoder(), m, ref, .{ .ref = ref, .stride = 2048 }, ref, ref, x[2]);
            try t.expectEqual(x[3], r.count);
            try t.expectEqual(mtl.Size.of(x[4], x[5], 1), r.launches[r.count - 1].grid);
            if (x[3] > 1) try t.expectEqual(mtl.Size.of(2, 4, 1), r.launches[0].grid); // its whole dispatches pair
            if (!x[1]) try t.expectEqual(prepared, r.libraries); // decoded rows compile nothing after load
            try t.expectError(error.BadCoreProjectionRows, k.quant(r.encoder(), m, ref, .{ .ref = ref, .stride = 2160 }, ref, ref, 2160));
        }
    }
}
