//! Frozen-main library identity through both actual public loaders, with poison and acquisition failures.
const std = @import("std");
const t = std.testing;
const m = @import("metal");
const ex = @import("exl3_proj").exl3_projection;
const lane = @import("lane");
const sources = @import("kernel_sources");
fn clean() !void {
    try t.expectEqual(@as(usize, 0), m.state.live_libs);
    try t.expectEqual(@as(usize, 0), m.state.live_pipes);
    try t.expectEqual(@as(usize, 0), m.state.live_buffers);
}
fn legacy(hash: [32]u8) !void {
    try t.expectEqualStrings("914b9763dc2469b8ba1ce5889559a4404d4a6124e53353d2fad831749b3df727", &std.fmt.bytesToHex(hash, .lower));
}
test "EXL3 walk isolation: actual core and DeepSeek defaults never acquire walk resources" {
    for ([_]?u32{ null, 0, 1 }) |k| {
        m.state = .{ .poison_walk = true };
        {
            var p = if (k) |v| try ex.Pipelines.loadWith(.{}, .{ .split_k = v }) else try ex.Pipelines.load(.{});
            defer p.deinit();
            try t.expect(p.row_walk == null and p.row_walk_mul1 == null and p.row_walk_rot == null and
                p.row_walk_rot_mul1 == null and p.rows_walk == null and p.split_partials == null);
            try legacy(m.state.hashes[0]);
            try t.expectEqual(@as(usize, 1), m.state.libraries);
            try t.expectEqual(@as(usize, 0), m.state.walk_libraries + m.state.walk_pipes);
        }
        try clean();
        m.state = .{ .poison_walk = true };
        {
            var p = if (k) |v| try lane.Pipes.loadWith(.{}, .{ .split_k = v }) else try lane.Pipes.load(.{});
            defer p.deinit();
            try t.expect(p.proj.row_walk == null and p.proj.row_walk_mul1 == null and p.proj.row_walk_rot == null and
                p.proj.row_walk_rot_mul1 == null and p.proj.rows_walk == null and p.proj.split_partials == null);
            try legacy(m.state.hashes[0]);
            try legacy(m.state.hashes[1]);
            try t.expect(p.fast_decode != null);
            try t.expectEqual(@as(usize, 4), m.state.libraries);
            try t.expectEqual(@as(usize, 0), m.state.walk_libraries + m.state.walk_pipes);
        }
        try clean();
        m.state = .{ .poison_walk = true };
        {
            var p = try lane.Pipes.loadWith(.{}, .{ .split_k = k orelse 0, .fast_decode = false });
            defer p.deinit();
            try t.expect(p.fast_decode == null);
            try legacy(m.state.hashes[0]);
            try legacy(m.state.hashes[1]);
            try t.expectEqual(@as(usize, 3), m.state.libraries);
            try t.expectEqual(@as(usize, 0), m.state.walk_libraries + m.state.walk_pipes);
        }
        try clean();
    }
}
test "EXL3 walk isolation: selected acquisition and failed optional loads retain the split fallback" {
    for ([_]u32{ 7, 16, 24 }) |k| for (0..5) |fault| {
        m.state = .{ .fail_walk = fault == 1, .fail_pipe = fault == 2, .fail_buffer = fault == 3, .fail_buffer_at = if (fault == 4) 1 else null };
        if (fault == 3) {
            try t.expectError(error.InjectedBufferFailure, ex.Pipelines.loadWith(.{}, .{ .split_k = k }));
        } else if (fault == 4) {
            try t.expectError(error.InjectedBufferFailure, lane.Pipes.loadWith(.{}, .{ .split_k = k }));
        } else {
            var p = try lane.Pipes.loadWith(.{}, .{ .split_k = k });
            defer p.deinit();
            try legacy(m.state.hashes[0]);
            try t.expectEqual(@as(usize, 1), m.state.walk_libraries);
            try t.expect(p.proj.row_split != null and p.proj.row_reduce != null and p.proj.split_partials != null);
            try t.expectEqual(fault == 0, p.proj.row_walk != null and p.proj.row_walk_mul1 != null and
                p.proj.row_walk_rot != null and p.proj.row_walk_rot_mul1 != null);
            try t.expectEqual(fault == 0, p.proj.rows_walk != null);
            try t.expectEqual(k, p.proj.split_k);
        }
        try clean();
    };
}
test "EXL3 walk isolation: legacy source provider equals frozen main" {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sources.core_exl3_rows, &hash, .{});
    try legacy(hash);
}

fn selection(k: u32, book: ex.format.Codebook, output: ex.Output, threads: usize) !void {
    m.state = .{ .walk_threads = threads };
    var p = try ex.Pipelines.loadWith(.{}, .{ .split_k = k });
    defer p.deinit();
    const b = try m.Device.buffer(.{}, 128 * 1024, 0);
    defer b.deinit();
    p.split_partials = try m.Device.buffer(.{}, @as(usize, k) * 512 * 8, 0);
    p.split_n = 512;
    var a = std.mem.zeroes(ex.Args);
    a.rows = 1;
    a.k = 5120;
    a.n = 512;
    a.halves = 6;
    a.codebook = @intCast(@backingInt(book));
    a.tile_n_stride = 96;
    a.tile_k_stride = 3072;
    a.x_stride = 5120;
    a.y_stride = 512;
    a.output_f32 = @intFromBool(output == .f32);
    a.repeat = 1;
    const Trace = @import("contract/exl3_walk_trace.zig").Trace(m);
    var trace: Trace = .{ .inner = .{}, .walk = if (book == .mul1) p.row_walk_mul1 else p.row_walk, .fused = .{ p.row_walk_rot, p.row_walk_rot_mul1 }, .rotate_in = p.rotate_in, .split = if (book == .mul1) p.row_split_mul1.? else p.row_split.?, .reduce = p.row_reduce.?, .n = 512, .slices = k };
    const v: ex.View = .{ .buffer = b };
    ex.stagesOn(&p, &trace, a, v, v, v, v, v, v, v, v, .{ .count = 1, .x_stride = 5120, .y_stride = 512, .output = output }, .{ .indexed = false });
    if (threads >= k * 32) {
        try trace.requireWalk();
        try trace.requireFused();
        const off = @import("contract/exl3_split_checks.zig").WalkOff(ex.Pipelines).init(&p);
        defer off.deinit();
        trace.reset();
        ex.stagesOn(&p, &trace, a, v, v, v, v, v, v, v, v, .{ .count = 1, .x_stride = 5120, .y_stride = 512, .output = output }, .{ .indexed = false });
        try t.expectError(error.WalkDispatchMissing, trace.requireWalk());
        try trace.requireFallback();
    } else {
        try t.expectError(error.WalkDispatchMissing, trace.requireWalk());
        try trace.requireFallback();
    }
}
fn fallbackTrace(book: ex.format.Codebook, dim_k: u32, input_ids: bool) !void {
    m.state = .{ .walk_threads = 1024 };
    var p = try ex.Pipelines.loadWith(.{}, .{ .split_k = 24 });
    defer p.deinit();
    const b = try m.Device.buffer(.{}, 128 * 1024, 0);
    defer b.deinit();
    p.split_partials = try m.Device.buffer(.{}, 24 * 512 * 8, 0);
    p.split_n = 512;
    var a = std.mem.zeroes(ex.Args);
    a.rows = 1;
    a.k = dim_k;
    a.n = 512;
    a.halves = 6;
    a.codebook = @intCast(@backingInt(book));
    a.tile_n_stride = 96;
    a.tile_k_stride = 3072;
    a.x_stride = dim_k;
    a.y_stride = 512;
    a.output_f32 = 1;
    a.repeat = 1;
    a.input_ids = @intFromBool(input_ids);
    const Trace = @import("contract/exl3_walk_trace.zig").Trace(m);
    var trace: Trace = .{ .inner = .{}, .walk = if (book == .mul1) p.row_walk_mul1 else p.row_walk, .fused = .{ p.row_walk_rot, p.row_walk_rot_mul1 }, .rotate_in = p.rotate_in, .split = if (book == .mul1) p.row_split_mul1.? else p.row_split.?, .reduce = p.row_reduce.?, .n = 512, .slices = 24 };
    const v: ex.View = .{ .buffer = b };
    ex.stagesOn(&p, &trace, a, v, v, v, v, v, v, v, v, .{ .count = 1, .x_stride = dim_k, .y_stride = 512, .output = .f32, .input_ids = if (input_ids) v else null, .input_rows = if (input_ids) 1 else 0 }, .{ .indexed = false });
    try trace.requireRotated();
}

test "EXL3 walk isolation: fused only when the row fits the threadgroup stage" {
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| {
        try fallbackTrace(book, 8320, false);
        try clean();
        try fallbackTrace(book, 5120, true);
        try clean();
    }
}

test "EXL3 walk isolation: production dispatch witness covers both kernels slices and output types" {
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| for ([_]u32{ 7, 16, 24 }) |k| for ([_]ex.Output{ .bf16, .f32 }) |out| {
        try selection(k, book, out, 1024);
        try clean();
    };
}
test "EXL3 walk isolation: insufficient-thread fallback is separate from a passing walk cell" {
    for ([_]ex.format.Codebook{ .mcg, .mul1 }) |book| for ([_]u32{ 7, 16, 24 }) |k| {
        try selection(k, book, .f32, 64);
        try clean();
    };
}

/// One launch of `count` rows at 16 slices through the production emitter, observed.
fn rowsTrace(count: u32, threads: usize, routed: bool, walk_on: bool) !void {
    m.state = .{ .walk_threads = threads };
    var p = try ex.Pipelines.loadWith(.{}, .{ .split_k = 16 });
    defer p.deinit();
    const b = try m.Device.buffer(.{}, 1024 * 1024, 0);
    defer b.deinit();
    var a = std.mem.zeroes(ex.Args);
    a.rows = count;
    a.k = 5120;
    a.n = 512;
    a.halves = 12;
    a.codebook = @intCast(@backingInt(ex.format.Codebook.mcg));
    a.tile_n_stride = 192;
    a.tile_k_stride = 6144;
    a.x_stride = 5120;
    a.y_stride = 512;
    a.repeat = 1;
    a.routed = @intFromBool(routed);
    const off = @import("contract/exl3_split_checks.zig").WalkOff(ex.Pipelines).init(&p);
    if (walk_on) off.deinit();
    defer if (!walk_on) off.deinit();
    const Trace = @import("contract/exl3_walk_trace.zig").Trace(m);
    const set = if (walk_on) p.rows_walk.? else off.rows_walk.?;
    const tile = ex.walk_rows.tile(@max(@min(count, ex.walk_rows.max_rows), 2));
    var trace: Trace = .{ .inner = .{}, .walk = set[tile], .rotate_in = p.rotate_in, .split = p.row_split.?, .reduce = p.row_reduce.?, .n = 512, .slices = 16, .groups = (count + ex.walk_rows.tiles[tile] - 1) / ex.walk_rows.tiles[tile] };
    const v: ex.View = .{ .buffer = b };
    ex.stagesOn(&p, &trace, a, v, v, v, v, v, v, v, v, .{ .count = count, .x_stride = 5120, .y_stride = 512 }, .{ .indexed = false });
    const walked = walk_on and !routed and count >= 2 and count <= ex.walk_rows.max_rows and threads >= 16 * 32;
    if (walked) try trace.requireRotated() else try t.expectError(error.RotateInDispatchMissing, trace.requireRotated());
    try t.expectEqual(@as(usize, 0), trace.seen[1] + trace.seen[2]);
}

test "EXL3 walk isolation: 2 to 16 unrouted rows take the rows walk, a tile of rows a threadgroup row" {
    for ([_]u32{ 2, 3, 4, 5, 8, 9, 16 }) |count| {
        try rowsTrace(count, 1024, false, true);
        try clean();
        try rowsTrace(count, 1024, false, false);
        try clean();
        try rowsTrace(count, 64, false, true);
        try clean();
        try rowsTrace(count, 1024, true, true);
        try clean();
    }
    try rowsTrace(17, 1024, false, true);
    try clean();
    try rowsTrace(32, 1024, false, true);
    try clean();
}

test "EXL3 walk isolation: boundary baseline explicitly uses split-disabled default" {
    const text = @embedFile("contract/metal_dsv41_exl3_row.zig");
    const start = std.mem.indexOf(u8, text, "const counts = [_]u32{ 0, 1, 2, 3, 7, 16, 24, 32 };").?;
    const end = std.mem.indexOfPos(u8, text, start, "for (counts) |count|").?;
    try t.expect(std.mem.indexOf(u8, text[start..end], "const default = try a.dupe(u8, try p.replaced());") != null);
    try t.expect(std.mem.indexOf(u8, text[start..end], "try p.run();") == null);
}

test "EXL3 walk isolation: standalone provider keeps old concatenation and all walk controls are planted" {
    const text = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/build/exl3.zig", t.allocator, .limited(1 << 20));
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, text, "core_exl3_rows = core_exl3_projection ++ @embedFile(\\\"exl3_rows.metal\\\");") != null);
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, sources.core_exl3_walk, "sums[nb + lane] = high + low;"));
}

test "EXL3 walk isolation: small-M false keeps literal default library, true owns one extra pipeline" {
    for ([_]bool{ false, true }) |on| {
        m.state = .{};
        {
            var p = try ex.Pipelines.loadWith(.{}, .{ .small_m = on });
            defer p.deinit();
            try legacy(m.state.hashes[0]);
            try t.expectEqual(@as(usize, if (on) 2 else 1), m.state.libraries);
            try t.expectEqual(on, p.small_rows != null);
            try t.expectEqual(on, p.takesRows(8192, 32));
            try t.expect(p.split_partials == null);
        }
        try clean();
    }
    m.state = .{ .fail_buffer = true };
    try t.expectError(error.InjectedBufferFailure, ex.Pipelines.loadWith(.{}, .{ .small_m = true }));
    try clean();
    m.state = .{ .fail_small_library = true };
    try t.expectError(error.InjectedSmallLibraryFailure, ex.Pipelines.loadWith(.{}, .{ .small_m = true }));
    try clean();
    m.state = .{ .fail_small_pipeline = true };
    try t.expectError(error.InjectedSmallPipelineFailure, ex.Pipelines.loadWith(.{}, .{ .small_m = true }));
    try clean();
}
