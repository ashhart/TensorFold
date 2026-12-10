//! FP8 QSA conversion and speculative rollback boundaries.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const fp8_ref = @import("contract_qsa_fp8_reference.zig");

const lanes = @import("contract_qsa_fp8_pool_lanes.zig");
const pool = lanes.pool;
const scores = lanes.scores;
const selectScores = lanes.selectScores;
const bf16 = lanes.bf16;
const dim = 128;
const ratio = 4;

fn f32FromBf16(word: u16) f32 {
    return @bitCast(@as(u32, word) << 16);
}

/// Exercise the production BF16->FP8 conversion on edge encodings through QSA's real pool kernel.
pub fn conversionEdgeFixture(gpu: check.Gpu, stream: cuda.Stream, pool_fp8: cuda.Function) !void {
    var rig = rig_.Rig{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    const a = gpu.gpa;
    const rows = ratio;
    const raw = try a.alloc(u16, rows * dim);
    defer a.free(raw);
    @memset(raw, 0x3f80);
    const inverse = try a.alloc(f32, dim / 2);
    defer a.free(inverse);
    @memset(inverse, 0);
    const weights = try a.alloc(f32, dim);
    defer a.free(weights);
    const expected_bf16 = try a.alloc(u8, dim * 2);
    defer a.free(expected_bf16);
    @memset(weights, 1.0);
    for (0..dim) |i| std.mem.writeInt(u16, expected_bf16[i * 2 ..][0..2], 0x3f80, .little);
    const edge_values = [_]f32{
        0.0,               -0.0,   0x1p-133, 0x1p-9,  0x1p-10,           3.0 * 0x1p-10,
        1.0625,            1.1875, 1.9375,   448.0,   449.0,             464.0,
        466.0,             480.0,  500.0,    -1.0e30, std.math.inf(f32), -std.math.inf(f32),
        std.math.nan(f32),
    };
    for (edge_values, 0..) |value, i| {
        const word = bf16(value);
        weights[i] = f32FromBf16(word);
        std.mem.writeInt(u16, expected_bf16[i * 2 ..][0..2], word, .little);
    }

    const raw_ptr = try rig.input(std.mem.sliceAsBytes(raw));
    const inverse_ptr = try rig.input(std.mem.sliceAsBytes(inverse));
    const weights_ptr = try rig.input(std.mem.sliceAsBytes(weights));
    const position_host: [1]i32 = .{0};
    const position_ptr = try rig.input(std.mem.sliceAsBytes(&position_host));
    const pooled = try rig.output(dim);
    var args: cuda.Args = .{};
    for ([_]u64{ raw_ptr, pooled, position_ptr, weights_ptr, inverse_ptr }) |v| args.add(v);
    args.add(@as(f32, 0.0));
    args.add(@as(c_int, rows));
    args.add(@as(c_int, dim));
    args.add(@as(c_int, 0)); // zero rotary half keeps the edge values unchanged before conversion
    args.add(@as(c_int, ratio));
    try cuda.launch.launch(pool_fp8, .{ .grid = .{ .x = 3 }, .block = .{ .x = dim } }, stream, &args);
    try stream.synchronize();
    try fp8_ref.expectBf16Encoding(expected_bf16, try rig.bytes(pooled, dim));
    if (!try rig.intact()) return error.QsaFp8ConversionEdgeChangedCanary;
}

/// Compare the replacement block and selection after crossing a rollback boundary.
pub fn rollbackPoolBoundaryFixture(gpu: check.Gpu, stream: cuda.Stream, pool_fp8: cuda.Function, scores_fp8: cuda.Function) !void {
    const a = gpu.gpa;
    const committed: usize = 2049;
    const speculative_rows: usize = 7;
    const speculative_end = committed + speculative_rows;
    const restored: usize = committed + 2;
    const next_committed = restored + 1;
    const pool_rows = next_committed / ratio;
    const max_pool_rows = speculative_end / ratio;
    const stride = max_pool_rows;
    const id_width = next_committed;

    var rig = rig_.Rig{ .gpu = gpu, .s = stream };
    defer rig.deinit();

    const raw_before = try a.alloc(u16, speculative_end * dim);
    defer a.free(raw_before);
    for (raw_before, 0..) |*v, i| {
        const token: usize = i / dim;
        const col: usize = i % dim;
        const centered: i32 = @as(i32, @intCast((token * 13 + col * 7) % 127)) - 63;
        v.* = bf16(@as(f32, @floatFromInt(centered)) / 32.0);
    }
    const raw_after = try a.dupe(u16, raw_before);
    defer a.free(raw_after);
    // The next target token differs from the rejected speculative proposal at this position.
    for (raw_after[restored * dim .. next_committed * dim], 0..) |*v, i| {
        v.* = bf16(2.0 + @as(f32, @floatFromInt(i % dim)) / 64.0);
    }
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(raw_before[0 .. restored * dim]), std.mem.sliceAsBytes(raw_after[0 .. restored * dim]))) return error.QsaRollbackChangedCommittedRawPrefix;

    const weights = try a.alloc(f32, dim);
    defer a.free(weights);
    @memset(weights, 1.0);
    const inverse = try a.alloc(f32, dim / 2);
    defer a.free(inverse);
    @memset(inverse, 0.0);
    const weights_ptr = try rig.input(std.mem.sliceAsBytes(weights));
    const inverse_ptr = try rig.input(std.mem.sliceAsBytes(inverse));
    const raw_before_ptr = try rig.input(std.mem.sliceAsBytes(raw_before));
    const raw_after_ptr = try rig.input(std.mem.sliceAsBytes(raw_after));

    const pos_zero_host: [1]i32 = .{0};
    const pos_spec_host: [1]i32 = .{@intCast(committed)};
    const pos_next_host: [1]i32 = .{@intCast(restored)};
    const pos_zero_ptr = try rig.input(std.mem.sliceAsBytes(&pos_zero_host));
    const pos_spec_ptr = try rig.input(std.mem.sliceAsBytes(&pos_spec_host));
    const pos_next_ptr = try rig.input(std.mem.sliceAsBytes(&pos_next_host));

    const pool_bytes = max_pool_rows * dim;
    const committed_pool = try rig.output(pool_bytes);
    const rolled_pool = try rig.output(pool_bytes);
    const fresh_pool = try rig.output(pool_bytes);
    try pool(pool_fp8, stream, raw_before_ptr, committed_pool, pos_zero_ptr, weights_ptr, inverse_ptr, committed);
    const rolled_buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = rolled_pool, .len = pool_bytes };
    try rolled_buffer.copyFrom(0, committed_pool, (committed / ratio) * dim, stream.handle);
    try pool(pool_fp8, stream, raw_before_ptr, rolled_pool, pos_spec_ptr, weights_ptr, inverse_ptr, speculative_rows);

    const stale_speculative = try a.dupe(u8, try rig.bytes(rolled_pool, pool_bytes));
    defer a.free(stale_speculative);
    if (std.mem.allEqual(u8, stale_speculative[restored / ratio * dim ..][0 .. 2 * dim], 0xff)) return error.QsaRollbackFixtureDidNotCreateSpeculativePoolRows;

    // After rollback, the next accepted token rewrites the stale pooled row from the current raw keys.
    try pool(pool_fp8, stream, raw_after_ptr, rolled_pool, pos_next_ptr, weights_ptr, inverse_ptr, 1);
    try pool(pool_fp8, stream, raw_after_ptr, fresh_pool, pos_zero_ptr, weights_ptr, inverse_ptr, next_committed);
    const rolled_bytes = try a.dupe(u8, try rig.bytes(rolled_pool, pool_bytes));
    defer a.free(rolled_bytes);
    const fresh_bytes = try a.dupe(u8, try rig.bytes(fresh_pool, pool_bytes));
    defer a.free(fresh_bytes);
    if (!std.mem.eql(u8, rolled_bytes[0 .. pool_rows * dim], fresh_bytes[0 .. pool_rows * dim])) return error.QsaRollbackPoolDiffersFromUninterruptedReference;
    if (std.mem.eql(u8, stale_speculative[restored / ratio * dim ..][0..dim], fresh_bytes[restored / ratio * dim ..][0..dim])) return error.QsaRollbackFixtureDidNotExerciseChangedRawKey;

    try std.testing.expectEqual(@as(usize, 514), speculative_end / ratio);
    try std.testing.expectEqual(@as(usize, 512), restored / ratio);
    try std.testing.expectEqual(@as(usize, 513), pool_rows);

    const query = try a.alloc(u8, 4 * dim);
    defer a.free(query);
    @memset(query, 0x38);
    const query_ptr = try rig.input(query);
    const scores_pos_ptr = try rig.input(std.mem.sliceAsBytes(&pos_next_host));
    const rolled_scores = try rig.output(stride * @sizeOf(f32));
    const fresh_scores = try rig.output(stride * @sizeOf(f32));
    try scores(scores_fp8, stream, query_ptr, rolled_pool, scores_pos_ptr, rolled_scores, 1, stride, ratio, 512, stride);
    try scores(scores_fp8, stream, query_ptr, fresh_pool, scores_pos_ptr, fresh_scores, 1, stride, ratio, 512, stride);
    const rolled_score_bytes = try a.dupe(u8, try rig.bytes(rolled_scores, stride * @sizeOf(f32)));
    defer a.free(rolled_score_bytes);
    const fresh_score_bytes = try a.dupe(u8, try rig.bytes(fresh_scores, stride * @sizeOf(f32)));
    defer a.free(fresh_score_bytes);
    if (!std.mem.eql(u8, rolled_score_bytes, fresh_score_bytes)) return error.QsaRollbackScoresDifferFromUninterruptedReference;

    var batch = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer batch.unload();
    const selector = try batch.function("fn_qsa_select");
    const rolled_ids = try rig.output(id_width * @sizeOf(i32));
    const fresh_ids = try rig.output(id_width * @sizeOf(i32));
    const rolled_nk = try rig.output(@sizeOf(i32));
    const fresh_nk = try rig.output(@sizeOf(i32));
    const rolled_sparse = try rig.output(@sizeOf(i32));
    const fresh_sparse = try rig.output(@sizeOf(i32));
    try selectScores(selector, stream, rolled_scores, scores_pos_ptr, rolled_ids, rolled_nk, rolled_sparse, 1, stride, id_width, 512, ratio);
    try selectScores(selector, stream, fresh_scores, scores_pos_ptr, fresh_ids, fresh_nk, fresh_sparse, 1, stride, id_width, 512, ratio);
    for ([_]struct { rolled: u64, fresh: u64, len: usize }{
        .{ .rolled = rolled_ids, .fresh = fresh_ids, .len = id_width * @sizeOf(i32) },
        .{ .rolled = rolled_nk, .fresh = fresh_nk, .len = @sizeOf(i32) },
        .{ .rolled = rolled_sparse, .fresh = fresh_sparse, .len = @sizeOf(i32) },
    }) |pair| {
        const got = try a.dupe(u8, try rig.bytes(pair.rolled, pair.len));
        defer a.free(got);
        const want = try rig.bytes(pair.fresh, pair.len);
        if (!std.mem.eql(u8, got, want)) return error.QsaRollbackSelectionDiffersFromUninterruptedReference;
    }
    if (!try rig.intact()) return error.QsaRollbackBoundaryChangedCanary;
}
