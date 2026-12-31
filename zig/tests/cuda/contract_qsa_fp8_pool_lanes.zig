//! FP8 QSA pooling writes identical bytes through contiguous and multi-lane paths.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const fp8_ref = @import("contract_qsa_fp8_reference.zig");
const score_diag = @import("contract_qsa_fp8_score_diagnostic.zig");

const max_lanes = 32;
const ratio = 4;
const dim = 128;
const half = 32;
const eps: f32 = 1e-6;
const rows0 = 9;
const rows1 = 5;
const score_stride = 16;
const top = 0;

pub fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

pub fn pool(f: cuda.Function, s: cuda.Stream, ikc: u64, pooled: u64, pos: u64, w: u64, inv: u64, rows: usize) !void {
    return poolWithPdl(f, s, ikc, pooled, pos, w, inv, rows, false);
}

fn poolWithPdl(f: cuda.Function, s: cuda.Stream, ikc: u64, pooled: u64, pos: u64, w: u64, inv: u64, rows: usize, pdl: bool) !void {
    var args: cuda.Args = .{};
    args.add(ikc);
    args.add(pooled);
    args.add(pos);
    args.add(w);
    args.add(inv);
    args.add(eps);
    args.add(@as(c_int, @intCast(rows)));
    args.add(@as(c_int, dim));
    args.add(@as(c_int, half));
    args.add(@as(c_int, ratio));
    try cuda.launch.launch(f, .{ .pdl = pdl, .grid = .{ .x = @intCast(rows / ratio + 2) }, .block = .{ .x = dim } }, s, &args);
}

pub fn scores(f: cuda.Function, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, rows: usize, stride: usize, ratio_: usize, top_: usize, max_blocks: usize) !void {
    return scoresWithPdl(f, s, iq, pooled, pos, sc, rows, stride, ratio_, top_, max_blocks, false);
}

fn scoresWithPdl(f: cuda.Function, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, rows: usize, stride: usize, ratio_: usize, top_: usize, max_blocks: usize, pdl: bool) !void {
    var args: cuda.Args = .{};
    args.add(iq);
    args.add(pooled);
    args.add(pos);
    args.add(sc);
    args.add(@as(c_int, @intCast(stride)));
    args.add(@as(c_int, @intCast(ratio_)));
    args.add(@as(c_int, @intCast(top_)));
    args.add(@as(c_int, @intCast(rows)));
    try cuda.launch.launch(f, .{ .pdl = pdl, .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((max_blocks + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
}

fn expectBytes(a: std.mem.Allocator, r: *rig_.Rig, contiguous: u64, lanes: u64, len: usize) !void {
    const want = try a.dupe(u8, try r.bytes(contiguous, len));
    defer a.free(want);
    const got = try r.bytes(lanes, len);
    if (!std.mem.eql(u8, want, got)) return error.Fp8PoolLaneBytesDiffer;
}

fn e4m3fn(raw: u8) f64 {
    const sign: f64 = if (raw & 0x80 == 0) 1.0 else -1.0;
    const exp: u8 = (raw >> 3) & 0x0f;
    const mant = @as(f64, @floatFromInt(raw & 0x07));
    if (exp == 0x0f and raw & 0x07 == 0x07) return std.math.nan(f64);
    const significand = if (exp == 0) mant / 8.0 else 1.0 + mant / 8.0;
    const power: i32 = if (exp == 0) -6 else @as(i32, exp) - 7;
    return sign * significand * std.math.pow(f64, 2.0, @floatFromInt(power));
}

fn toBf16Bytes(a: std.mem.Allocator, fp8: []const u8) ![]u8 {
    const out = try a.alloc(u8, fp8.len * 2);
    errdefer a.free(out);
    for (fp8, 0..) |raw, i| {
        const word = bf16(@floatCast(e4m3fn(raw)));
        std.mem.writeInt(u16, out[i * 2 ..][0..2], word, .little);
    }
    return out;
}

const ScoreReference = struct { unscaled: f64 };

/// Double-precision scalar QSA reference over the exact E4M3 operands stored by the kernels.
fn scoreReference(query: []const u8, pooled: []const u8, query_row0: usize, row: usize, block: usize) ScoreReference {
    var total: f64 = 0;
    for (0..4) |head| {
        var dot: f64 = 0;
        for (0..dim) |col| {
            const q = e4m3fn(query[(query_row0 + row) * 4 * dim + head * dim + col]);
            const k = e4m3fn(pooled[block * dim + col]);
            dot += q * k;
        }
        total += @max(dot, 0.0);
    }
    return .{ .unscaled = total };
}

fn expectedScoreCount(rows: usize, pos0: i32, stride: usize, ratio_: usize, top_: usize) usize {
    const pos: usize = @intCast(pos0);
    var count: usize = 0;
    for (0..rows) |row| {
        const complete = (pos + row + 1) / ratio_;
        if (complete > top_) count += @min(complete, stride);
    }
    return count;
}

/// Confirms every score that should be written is finite/reference-close, while all other slots retain 0xff poison.
fn scoreOutputValid(bytes: []const u8, query: []const u8, pooled: []const u8, query_row0: usize, rows: usize, pos0: i32, stride: usize, ratio_: usize, top_: usize, divisor: f64) bool {
    if (bytes.len != rows * stride * @sizeOf(f32)) return false;
    const pos: usize = @intCast(pos0);
    for (0..rows) |row| {
        const complete = (pos + row + 1) / ratio_;
        const written = if (complete > top_) @min(complete, stride) else 0;
        for (0..stride) |block| {
            const at = (row * stride + block) * @sizeOf(f32);
            const bits = std.mem.readInt(u32, bytes[at..][0..4], .little);
            if (block >= written) {
                if (bits != 0xffffffff) return score_diag.unexpectedWrite(row, query_row0, block, bits);
                continue;
            }
            const actual: f32 = @bitCast(bits);
            if (!std.math.isFinite(actual)) return score_diag.nonfinite(row, query_row0, block, bits);
            const reference = scoreReference(query, pooled, query_row0, row, block);
            const got: f64 = actual;
            const expected = reference.unscaled / divisor;
            const tolerance = 3e-4 * @max(1.0, @abs(expected));
            const abs_error = @abs(got - expected);
            if (abs_error > tolerance) return score_diag.mismatch(query, pooled, query_row0 + row, block, bits, got, expected, abs_error, tolerance, divisor);
        }
    }
    return true;
}

fn scoreArraysEquivalentAfterScale(fp8: []const u8, bf16_scores: []const u8, rows: usize, pos0: i32, stride: usize, ratio_: usize, top_: usize) bool {
    if (fp8.len != bf16_scores.len or fp8.len != rows * stride * @sizeOf(f32)) return false;
    const pos: usize = @intCast(pos0);
    const scale = @sqrt(@as(f64, dim));
    for (0..rows) |row| {
        const complete = (pos + row + 1) / ratio_;
        const written = if (complete > top_) @min(complete, stride) else 0;
        for (0..written) |block| {
            const at = (row * stride + block) * @sizeOf(f32);
            const x: f32 = @bitCast(std.mem.readInt(u32, fp8[at..][0..4], .little));
            const y: f32 = @bitCast(std.mem.readInt(u32, bf16_scores[at..][0..4], .little));
            if (!std.math.isFinite(x) or !std.math.isFinite(y)) return false;
            if (@abs(@as(f64, x) - @as(f64, y) * scale) > 3e-4 * @max(1.0, @abs(@as(f64, x)))) return false;
        }
    }
    return true;
}

fn intAt(bytes: []const u8, index: usize) i32 {
    return @bitCast(std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little));
}

pub fn selectScores(f: cuda.Function, s: cuda.Stream, sc: u64, pos: u64, ids: u64, nk: u64, sparse: u64, rows: usize, nb: usize, idw: usize, top_: usize, ratio_: usize) !void {
    var args: cuda.Args = .{};
    args.add(sc);
    args.add(pos);
    args.add(ids);
    args.add(nk);
    args.add(sparse);
    args.add(@as(c_int, @intCast(nb)));
    args.add(@as(c_int, @intCast(idw)));
    args.add(@as(c_int, @intCast(top_)));
    args.add(@as(c_int, @intCast(ratio_)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &args);
}

const ScoreEntry = struct { score: f64, block: usize };

fn scoreBefore(_: void, a: ScoreEntry, b: ScoreEntry) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.block < b.block;
}

const SelectionReference = struct {
    ids: []i32,
    nk: []i32,
    sparse: []i32,

    fn deinit(ref: SelectionReference, a: std.mem.Allocator) void {
        a.free(ref.ids);
        a.free(ref.nk);
        a.free(ref.sparse);
    }
};

fn selectionReference(a: std.mem.Allocator, query: []const u8, pooled: []const u8, rows: usize, pos0: i32, stride: usize, idw: usize, top_: usize, ratio_: usize) !SelectionReference {
    const pos: usize = @intCast(pos0);
    const ids = try a.alloc(i32, rows * idw);
    errdefer a.free(ids);
    const nk = try a.alloc(i32, rows);
    errdefer a.free(nk);
    const sparse = try a.alloc(i32, rows);
    errdefer a.free(sparse);
    @memset(ids, -1);
    const entries = try a.alloc(ScoreEntry, stride);
    defer a.free(entries);
    const chosen = try a.alloc(bool, stride);
    defer a.free(chosen);
    for (0..rows) |row| {
        const end = pos + row + 1;
        const complete = end / ratio_;
        if (complete > stride) return error.InvalidQsaReferenceStride;
        if (complete <= top_) {
            nk[row] = @intCast(end);
            sparse[row] = 0;
            continue;
        }
        for (entries[0..complete], 0..) |*entry, block| entry.* = .{ .score = scoreReference(query, pooled, 0, row, block).unscaled, .block = block };
        std.mem.sort(ScoreEntry, entries[0..complete], {}, scoreBefore);
        @memset(chosen[0..complete], false);
        for (entries[0..top_]) |entry| chosen[entry.block] = true;
        var at = row * idw;
        for (chosen[0..complete], 0..) |is_chosen, block| if (is_chosen) {
            for (0..ratio_) |offset| {
                ids[at] = @intCast(block * ratio_ + offset);
                at += 1;
            }
        };
        for (complete * ratio_..end) |token| {
            ids[at] = @intCast(token);
            at += 1;
        }
        nk[row] = @intCast(at - row * idw);
        sparse[row] = 1;
    }
    return .{ .ids = ids, .nk = nk, .sparse = sparse };
}

/// Nonzero-position pool boundary plus Qwen4's real top-512 transition, score oracle and token expansion.
fn productionGeometry(gpu: check.Gpu, stream: cuda.Stream, attn: cuda.Module, w: u64, inv: u64, scores_fp8: cuda.Function, scores_bf16: cuda.Function) !void {
    const a = gpu.gpa;
    var rig = rig_.Rig{ .gpu = gpu, .s = stream };
    defer rig.deinit();

    const pool_pos: i32 = 2047;
    const pool_rows: usize = 10;
    const pool_output_rows: usize = 515;
    const raw_rows: usize = 2057;
    const raw = try a.alloc(u16, raw_rows * dim);
    defer a.free(raw);
    for (raw, 0..) |*v, i| {
        const row: f32 = @floatFromInt(i / dim);
        const col: f32 = @floatFromInt(i % dim);
        v.* = bf16(row * 0.003 + col * 0.007 - 2.0);
    }
    const raw_ptr = try rig.input(std.mem.sliceAsBytes(raw));
    const pool_pos_host: [1]i32 = .{pool_pos};
    const pool_pos_ptr = try rig.input(std.mem.sliceAsBytes(&pool_pos_host));
    const pooled_contiguous = try rig.output(pool_output_rows * dim);
    const pooled_lanes = try rig.output(pool_output_rows * dim);
    try pool(try attn.function("fn_qsa_pool_fp8"), stream, raw_ptr, pooled_contiguous, pool_pos_ptr, w, inv, pool_rows);

    var lp: [max_lanes * 4]u64 = @splat(0);
    lp[2] = raw_ptr;
    lp[3] = pooled_lanes;
    var li: [max_lanes * 5]i32 = @splat(0);
    li[max_lanes] = pool_pos;
    li[2 * max_lanes] = @intCast(pool_rows);
    const lp_ptr = try rig.input(std.mem.sliceAsBytes(&lp));
    const li_ptr = try rig.input(std.mem.sliceAsBytes(&li));
    var pool_lane_args: cuda.Args = .{};
    pool_lane_args.add(lp_ptr);
    pool_lane_args.add(li_ptr);
    pool_lane_args.add(w);
    pool_lane_args.add(inv);
    pool_lane_args.add(eps);
    pool_lane_args.add(@as(c_int, dim));
    pool_lane_args.add(@as(c_int, half));
    pool_lane_args.add(@as(c_int, ratio));
    try cuda.launch.launch(try attn.function("fn_qsa_pool_lanes_fp8"), .{ .grid = .{ .x = @intCast(pool_rows / ratio + 2), .y = 1 }, .block = .{ .x = dim } }, stream, &pool_lane_args);
    try expectBytes(a, &rig, pooled_contiguous, pooled_lanes, pool_output_rows * dim);

    const pooled_at_offset = try a.dupe(u8, try rig.bytes(pooled_contiguous, pool_output_rows * dim));
    defer a.free(pooled_at_offset);
    for (pooled_at_offset[0 .. 511 * dim]) |v| if (v != 0xff) return error.Fp8PoolChangedHistoricalPrefix;
    for (pooled_at_offset[511 * dim .. 514 * dim]) |v| if (v == 0xff) return error.Fp8PoolMissedNonzeroPositionBlock;
    for (pooled_at_offset[514 * dim ..]) |v| if (v != 0xff) return error.Fp8PoolWroteIncompleteNonzeroPositionBlock;
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(raw), try rig.bytes(raw_ptr, std.mem.sliceAsBytes(raw).len))) return error.Fp8PoolChangedRawKeys;

    const rows: usize = 10;
    const stride: usize = 514;
    const idw: usize = 2052;
    const top_: usize = 512;
    const score_len = rows * stride * @sizeOf(f32);
    const query = try a.alloc(u8, rows * 4 * dim);
    defer a.free(query);
    @memset(query, 0x38); // E4M3 1.0, exact in BF16 as well.
    var pooled = try a.alloc(u8, stride * dim);
    defer a.free(pooled);
    for (0..stride) |block| @memset(pooled[block * dim ..][0..dim], if (block < 511) 0x3f else 0x30);
    const query_bf16 = try toBf16Bytes(a, query);
    defer a.free(query_bf16);
    const pooled_bf16 = try toBf16Bytes(a, pooled);
    defer a.free(pooled_bf16);

    const query_ptr = try rig.input(query);
    const pooled_ptr = try rig.input(pooled);
    const query_bf16_ptr = try rig.input(query_bf16);
    const pooled_bf16_ptr = try rig.input(pooled_bf16);
    const score_pos_host: [1]i32 = .{pool_pos};
    const score_pos_ptr = try rig.input(std.mem.sliceAsBytes(&score_pos_host));
    const score_fp8 = try rig.output(score_len);
    const score_control = try rig.output(score_len);
    try scores(scores_fp8, stream, query_ptr, pooled_ptr, score_pos_ptr, score_fp8, rows, stride, ratio, top_, stride);
    try scores(scores_bf16, stream, query_bf16_ptr, pooled_bf16_ptr, score_pos_ptr, score_control, rows, stride, ratio, top_, stride);
    const score_bytes = try a.dupe(u8, try rig.bytes(score_fp8, score_len));
    defer a.free(score_bytes);
    const control_bytes = try a.dupe(u8, try rig.bytes(score_control, score_len));
    defer a.free(control_bytes);
    if (expectedScoreCount(rows, pool_pos, stride, ratio, top_) != 3080) return error.Qwen4ScoreCountReferenceChanged;
    if (!scoreOutputValid(score_bytes, query, pooled, 0, rows, pool_pos, stride, ratio, top_, 1.0)) return error.Qwen4Fp8ScoreReferenceMismatch;
    if (!scoreOutputValid(control_bytes, query, pooled, 0, rows, pool_pos, stride, ratio, top_, @sqrt(@as(f64, dim)))) return error.Qwen4Bf16ControlScoreReferenceMismatch;
    if (!scoreArraysEquivalentAfterScale(score_bytes, control_bytes, rows, pool_pos, stride, ratio, top_)) return error.Qwen4Fp8Bf16ScoresDifferBeyondReferenceScale;
    const untouched = try rig.output(score_len);
    const untouched_bytes = try rig.bytes(untouched, score_len);
    if (scoreOutputValid(untouched_bytes, query, pooled, 0, rows, pool_pos, stride, ratio, top_, 1.0)) return error.Qwen4ScoreOracleAcceptedPoison;

    var batch = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer batch.unload();
    const selector = try batch.function("fn_qsa_select");
    const ids_fp8 = try rig.output(rows * idw * @sizeOf(i32));
    const nk_fp8 = try rig.output(rows * @sizeOf(i32));
    const sparse_fp8 = try rig.output(rows * @sizeOf(i32));
    const ids_control = try rig.output(rows * idw * @sizeOf(i32));
    const nk_control = try rig.output(rows * @sizeOf(i32));
    const sparse_control = try rig.output(rows * @sizeOf(i32));
    try selectScores(selector, stream, score_fp8, score_pos_ptr, ids_fp8, nk_fp8, sparse_fp8, rows, stride, idw, top_, ratio);
    try selectScores(selector, stream, score_control, score_pos_ptr, ids_control, nk_control, sparse_control, rows, stride, idw, top_, ratio);

    const expected = try selectionReference(a, query, pooled, rows, pool_pos, stride, idw, top_, ratio);
    defer expected.deinit(a);
    const ids_bytes = try a.dupe(u8, try rig.bytes(ids_fp8, rows * idw * @sizeOf(i32)));
    defer a.free(ids_bytes);
    const ids_control_bytes = try a.dupe(u8, try rig.bytes(ids_control, rows * idw * @sizeOf(i32)));
    defer a.free(ids_control_bytes);
    const nk_bytes = try a.dupe(u8, try rig.bytes(nk_fp8, rows * @sizeOf(i32)));
    defer a.free(nk_bytes);
    const nk_control_bytes = try a.dupe(u8, try rig.bytes(nk_control, rows * @sizeOf(i32)));
    defer a.free(nk_control_bytes);
    const sparse_bytes = try a.dupe(u8, try rig.bytes(sparse_fp8, rows * @sizeOf(i32)));
    defer a.free(sparse_bytes);
    const sparse_control_bytes = try a.dupe(u8, try rig.bytes(sparse_control, rows * @sizeOf(i32)));
    defer a.free(sparse_control_bytes);
    if (!std.mem.eql(u8, ids_bytes, ids_control_bytes) or !std.mem.eql(u8, nk_bytes, nk_control_bytes) or !std.mem.eql(u8, sparse_bytes, sparse_control_bytes)) return error.Qwen4Fp8Bf16SelectedIdsDiffer;
    if (!std.mem.eql(u8, ids_bytes, std.mem.sliceAsBytes(expected.ids)) or !std.mem.eql(u8, nk_bytes, std.mem.sliceAsBytes(expected.nk)) or !std.mem.eql(u8, sparse_bytes, std.mem.sliceAsBytes(expected.sparse))) return error.Qwen4SelectionDiffersFromIndependentReference;
    if (!try rig.intact()) return error.Qwen4Fp8SelectionChangedCanary;
}

pub fn run(gpu: check.Gpu) !void {
    try fp8_ref.verifyEncoderEdges();
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var module = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
    defer module.unload();
    for ([_][:0]const u8{
        "fn_attn_prep_qsa_fp8",        "fn_attn_prep_paged_qsa_fp8",       "fn_attn_prep_lanes_qsa_fp8",
        "fn_attn_prep_media_qsa_fp8",  "fn_attn_prep_media_paged_qsa_fp8", "fn_qsa_scores_tile_fp8",
        "fn_qsa_scores_paged_fp8",     "fn_qsa_scores_lanes_fp8",          "fn_qsa_pool_fp8",
        "fn_qsa_pool_paged_fp8",       "fn_qsa_pool_lanes_fp8",            "fn_qsa_pool_media_fp8",
        "fn_qsa_pool_media_paged_fp8",
    }) |symbol| {
        const threads: i32 = if (std.mem.startsWith(u8, symbol, "fn_qsa_pool")) 128 else 256;
        const f = try module.function(symbol);
        if (try f.attribute(.max_threads_per_block) < threads) return error.QsaLaunchLimit;
    }
    const bf16_contiguous_fn = try module.function("fn_qsa_pool");
    const contiguous_fn = try module.function("fn_qsa_pool_fp8");
    const bf16_lanes_fn = try module.function("fn_qsa_pool_lanes");
    const lanes_fn = try module.function("fn_qsa_pool_lanes_fp8");
    const scores_fn = try module.function("fn_qsa_scores_tile_fp8");
    const scores_bf16_fn = try module.function("_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii");
    const scores_lanes_fn = try module.function("fn_qsa_scores_lanes_fp8");
    const boundary = @import("contract_qsa_fp8_boundary.zig");
    try boundary.conversionEdgeFixture(gpu, stream, contiguous_fn);
    try boundary.rollbackPoolBoundaryFixture(gpu, stream, contiguous_fn, scores_fn);

    var rig = rig_.Rig{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    const a = gpu.gpa;

    const keys0 = try a.alloc(u16, rows0 * dim);
    defer a.free(keys0);
    const keys1 = try a.alloc(u16, rows1 * dim);
    defer a.free(keys1);
    for (keys0, 0..) |*v, i| {
        const row: f32 = @floatFromInt(i / dim);
        const col: f32 = @floatFromInt(i % dim);
        v.* = bf16((row * 0.25 + col * 0.03125) - 1.5);
    }
    for (keys1, 0..) |*v, i| {
        const row: f32 = @floatFromInt(i / dim);
        const col: f32 = @floatFromInt(i % dim);
        v.* = bf16((row * -0.375 + col * 0.015625) + 1.0);
    }

    const weights = try a.alloc(f32, dim);
    defer a.free(weights);
    const inverse = try a.alloc(f32, half);
    defer a.free(inverse);
    for (weights, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i % 17)) / 32.0;
    for (inverse, 0..) |*v, i| v.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half))));

    const ikc0 = try rig.input(std.mem.sliceAsBytes(keys0));
    const ikc1 = try rig.input(std.mem.sliceAsBytes(keys1));
    const pos_host: [1]i32 = .{0};
    const pos = try rig.input(std.mem.sliceAsBytes(&pos_host));
    const w = try rig.input(std.mem.sliceAsBytes(weights));
    const inv = try rig.input(std.mem.sliceAsBytes(inverse));
    const query_bytes = try a.alloc(u8, (rows0 + rows1) * 4 * dim);
    defer a.free(query_bytes);
    const query_pattern = [_]u8{ 0x38, 0xb8, 0x30, 0x28, 0x00, 0x80 };
    for (query_bytes, 0..) |*v, i| v.* = query_pattern[i % query_pattern.len];
    const iq = try rig.input(query_bytes);
    const bytes0 = ((rows0 + ratio - 1) / ratio) * dim;
    const bytes1 = ((rows1 + ratio - 1) / ratio) * dim;
    const contiguous0 = try rig.output(bytes0);
    const contiguous1 = try rig.output(bytes1);
    const pooled0 = try rig.output(bytes0);
    const pooled1 = try rig.output(bytes1);
    const bf16_bytes0 = bytes0 * 2;
    const bf16_bytes1 = bytes1 * 2;
    const bf16_contiguous0 = try rig.output(bf16_bytes0);
    const bf16_contiguous1 = try rig.output(bf16_bytes1);
    const bf16_pooled0 = try rig.output(bf16_bytes0);
    const bf16_pooled1 = try rig.output(bf16_bytes1);
    try pool(contiguous_fn, stream, ikc0, contiguous0, pos, w, inv, rows0);
    try pool(contiguous_fn, stream, ikc1, contiguous1, pos, w, inv, rows1);
    try pool(bf16_contiguous_fn, stream, ikc0, bf16_contiguous0, pos, w, inv, rows0);
    try pool(bf16_contiguous_fn, stream, ikc1, bf16_contiguous1, pos, w, inv, rows1);

    var lp: [max_lanes * 4]u64 = @splat(0);
    lp[2] = ikc0;
    lp[3] = pooled0;
    lp[6] = ikc1;
    lp[7] = pooled1;
    var bf16_lp: [max_lanes * 4]u64 = @splat(0);
    bf16_lp[2] = ikc0;
    bf16_lp[3] = bf16_pooled0;
    bf16_lp[6] = ikc1;
    bf16_lp[7] = bf16_pooled1;
    var li: [max_lanes * 5]i32 = @splat(0);
    li[max_lanes] = 0;
    li[max_lanes + 1] = 0;
    li[2 * max_lanes] = rows0;
    li[2 * max_lanes + 1] = rows1;
    li[3 * max_lanes + 1] = rows0;
    const lp_ptr = try rig.input(std.mem.sliceAsBytes(&lp));
    const bf16_lp_ptr = try rig.input(std.mem.sliceAsBytes(&bf16_lp));
    const li_ptr = try rig.input(std.mem.sliceAsBytes(&li));
    var args: cuda.Args = .{};
    args.add(lp_ptr);
    args.add(li_ptr);
    args.add(w);
    args.add(inv);
    args.add(eps);
    args.add(@as(c_int, dim));
    args.add(@as(c_int, half));
    args.add(@as(c_int, ratio));
    try cuda.launch.launch(lanes_fn, .{ .grid = .{ .x = @intCast(rows0 / ratio + 2), .y = 2 }, .block = .{ .x = dim } }, stream, &args);
    var bf16_args: cuda.Args = .{};
    bf16_args.add(bf16_lp_ptr);
    bf16_args.add(li_ptr);
    bf16_args.add(w);
    bf16_args.add(inv);
    bf16_args.add(eps);
    bf16_args.add(@as(c_int, dim));
    bf16_args.add(@as(c_int, half));
    bf16_args.add(@as(c_int, ratio));
    try cuda.launch.launch(bf16_lanes_fn, .{ .grid = .{ .x = @intCast(rows0 / ratio + 2), .y = 2 }, .block = .{ .x = dim } }, stream, &bf16_args);

    const query_bf16_bytes = try toBf16Bytes(a, query_bytes);
    defer a.free(query_bf16_bytes);
    const query_bf16 = try rig.input(query_bf16_bytes);
    const pooled0_host = try a.dupe(u8, try rig.bytes(pooled0, bytes0));
    defer a.free(pooled0_host);
    const pooled1_host = try a.dupe(u8, try rig.bytes(pooled1, bytes1));
    defer a.free(pooled1_host);
    const pooled0_bf16_bytes = try toBf16Bytes(a, pooled0_host);
    defer a.free(pooled0_bf16_bytes);
    const pooled1_bf16_bytes = try toBf16Bytes(a, pooled1_host);
    defer a.free(pooled1_bf16_bytes);
    const pooled0_bf16 = try rig.input(pooled0_bf16_bytes);
    const pooled1_bf16 = try rig.input(pooled1_bf16_bytes);

    const score_bytes0 = rows0 * score_stride * @sizeOf(f32);
    const score_bytes1 = rows1 * score_stride * @sizeOf(f32);
    const score_contiguous0 = try rig.output(score_bytes0);
    const score_contiguous1 = try rig.output(score_bytes1);
    const score_control0 = try rig.output(score_bytes0);
    const score_control1 = try rig.output(score_bytes1);
    const score_lanes = try rig.output((rows0 + rows1) * score_stride * @sizeOf(f32));
    try scores(scores_fn, stream, iq, contiguous0, pos, score_contiguous0, rows0, score_stride, ratio, top, (rows0 + ratio - 1) / ratio);
    try scores(scores_fn, stream, iq + rows0 * 4 * dim, contiguous1, pos, score_contiguous1, rows1, score_stride, ratio, top, (rows1 + ratio - 1) / ratio);
    try scores(scores_bf16_fn, stream, query_bf16, pooled0_bf16, pos, score_control0, rows0, score_stride, ratio, top, (rows0 + ratio - 1) / ratio);
    try scores(scores_bf16_fn, stream, query_bf16 + rows0 * 4 * dim * 2, pooled1_bf16, pos, score_control1, rows1, score_stride, ratio, top, (rows1 + ratio - 1) / ratio);
    var score_lane_args: cuda.Args = .{};
    score_lane_args.add(iq);
    score_lane_args.add(lp_ptr);
    score_lane_args.add(li_ptr);
    score_lane_args.add(score_lanes);
    score_lane_args.add(@as(c_int, score_stride));
    score_lane_args.add(@as(c_int, ratio));
    score_lane_args.add(@as(c_int, top));
    try cuda.launch.launch(scores_lanes_fn, .{ .grid = .{ .x = @intCast((rows0 + 7) / 8), .y = 1, .z = 2 }, .block = .{ .x = 256 } }, stream, &score_lane_args);
    try stream.synchronize();

    if (expectedScoreCount(rows0, 0, score_stride, ratio, top) != 8 or expectedScoreCount(rows1, 0, score_stride, ratio, top) != 2) return error.Fp8ScoreExpectedWriteCountChanged;
    if ((try gpu.ctx.capability()) >= 90) {
        const pdl_pool = try rig.output(bytes0);
        const pdl_scores = try rig.output(score_bytes0);
        try poolWithPdl(contiguous_fn, stream, ikc0, pdl_pool, pos, w, inv, rows0, true);
        try scoresWithPdl(scores_fn, stream, iq, pdl_pool, pos, pdl_scores, rows0, score_stride, ratio, top, (rows0 + ratio - 1) / ratio, true);
        try expectBytes(a, &rig, contiguous0, pdl_pool, bytes0);
        try expectBytes(a, &rig, score_contiguous0, pdl_scores, score_bytes0);
        std.debug.print("PASS FP8 QSA PDL on and off match for contiguous pooled keys and scores\n", .{});
    }
    const score0_host = try a.dupe(u8, try rig.bytes(score_contiguous0, score_bytes0));
    defer a.free(score0_host);
    const score1_host = try a.dupe(u8, try rig.bytes(score_contiguous1, score_bytes1));
    defer a.free(score1_host);
    const control0_host = try a.dupe(u8, try rig.bytes(score_control0, score_bytes0));
    defer a.free(control0_host);
    const control1_host = try a.dupe(u8, try rig.bytes(score_control1, score_bytes1));
    defer a.free(control1_host);
    const lane_score_host = try a.dupe(u8, try rig.bytes(score_lanes, (rows0 + rows1) * score_stride * @sizeOf(f32)));
    defer a.free(lane_score_host);
    if (!scoreOutputValid(score0_host, query_bytes, pooled0_host, 0, rows0, 0, score_stride, ratio, top, 1.0)) return error.Fp8ScoreContiguousOracleMismatch;
    if (!scoreOutputValid(score1_host, query_bytes, pooled1_host, rows0, rows1, 0, score_stride, ratio, top, 1.0)) return error.Fp8ScoreContiguousOracleMismatch;
    if (!scoreOutputValid(control0_host, query_bytes, pooled0_host, 0, rows0, 0, score_stride, ratio, top, @sqrt(@as(f64, dim)))) return error.Fp8ScoreBf16ControlOracleMismatch;
    if (!scoreOutputValid(control1_host, query_bytes, pooled1_host, rows0, rows1, 0, score_stride, ratio, top, @sqrt(@as(f64, dim)))) return error.Fp8ScoreBf16ControlOracleMismatch;
    if (!scoreOutputValid(lane_score_host[0..score_bytes0], query_bytes, pooled0_host, 0, rows0, 0, score_stride, ratio, top, 1.0)) return error.Fp8ScoreLaneOracleMismatch;
    if (!scoreOutputValid(lane_score_host[score_bytes0..][0..score_bytes1], query_bytes, pooled1_host, rows0, rows1, 0, score_stride, ratio, top, 1.0)) return error.Fp8ScoreLaneOracleMismatch;
    if (!scoreArraysEquivalentAfterScale(score0_host, control0_host, rows0, 0, score_stride, ratio, top) or
        !scoreArraysEquivalentAfterScale(score1_host, control1_host, rows1, 0, score_stride, ratio, top)) return error.Fp8ScoresDifferFromReconstructedBf16Control;
    const untouched_score = try rig.output(score_bytes0);
    if (scoreOutputValid(try rig.bytes(untouched_score, score_bytes0), query_bytes, pooled0_host, 0, rows0, 0, score_stride, ratio, top, 1.0)) return error.Fp8ScoreOracleAcceptedPoison;

    try expectBytes(a, &rig, contiguous0, pooled0, bytes0);
    try expectBytes(a, &rig, contiguous1, pooled1, bytes1);
    try expectBytes(a, &rig, bf16_contiguous0, bf16_pooled0, bf16_bytes0);
    try expectBytes(a, &rig, bf16_contiguous1, bf16_pooled1, bf16_bytes1);
    const bf16_contiguous0_host = try a.dupe(u8, try rig.bytes(bf16_contiguous0, bf16_bytes0));
    defer a.free(bf16_contiguous0_host);
    const fp8_contiguous0_host = try a.dupe(u8, try rig.bytes(contiguous0, bytes0));
    defer a.free(fp8_contiguous0_host);
    try fp8_ref.expectBf16Encoding(bf16_contiguous0_host, fp8_contiguous0_host);
    const bf16_lanes0_host = try a.dupe(u8, try rig.bytes(bf16_pooled0, bf16_bytes0));
    defer a.free(bf16_lanes0_host);
    const fp8_lanes0_host = try a.dupe(u8, try rig.bytes(pooled0, bytes0));
    defer a.free(fp8_lanes0_host);
    try fp8_ref.expectBf16Encoding(bf16_lanes0_host, fp8_lanes0_host);
    const bf16_contiguous1_host = try a.dupe(u8, try rig.bytes(bf16_contiguous1, bf16_bytes1));
    defer a.free(bf16_contiguous1_host);
    const fp8_contiguous1_host = try a.dupe(u8, try rig.bytes(contiguous1, bytes1));
    defer a.free(fp8_contiguous1_host);
    try fp8_ref.expectBf16Encoding(bf16_contiguous1_host, fp8_contiguous1_host);
    const bf16_lanes1_host = try a.dupe(u8, try rig.bytes(bf16_pooled1, bf16_bytes1));
    defer a.free(bf16_lanes1_host);
    const fp8_lanes1_host = try a.dupe(u8, try rig.bytes(pooled1, bytes1));
    defer a.free(fp8_lanes1_host);
    try fp8_ref.expectBf16Encoding(bf16_lanes1_host, fp8_lanes1_host);
    try expectBytes(a, &rig, score_contiguous0, score_lanes, score_bytes0);
    try expectBytes(a, &rig, score_contiguous1, score_lanes + score_bytes0, score_bytes1);
    const out0 = try rig.bytes(pooled0, bytes0);
    var wrote = false;
    for (out0[0 .. (rows0 / ratio) * dim]) |v| if (v != 0xff) {
        wrote = true;
        break;
    };
    if (!wrote) return error.Fp8PoolDidNotWriteCompleteBlocks;
    for (out0[(rows0 / ratio) * dim ..]) |v| if (v != 0xff) return error.Fp8PoolWroteIncompleteBlock;
    const out1 = try rig.bytes(pooled1, bytes1);
    for (out1[(rows1 / ratio) * dim ..]) |v| if (v != 0xff) return error.Fp8PoolWroteIncompleteBlock;
    const bf16_out0 = try rig.bytes(bf16_pooled0, bf16_bytes0);
    var bf16_wrote = false;
    for (bf16_out0[0 .. (rows0 / ratio) * dim * 2]) |v| if (v != 0xff) {
        bf16_wrote = true;
        break;
    };
    if (!bf16_wrote) return error.Bf16PoolControlDidNotWriteCompleteBlocks;
    for (bf16_out0[(rows0 / ratio) * dim * 2 ..]) |v| if (v != 0xff) return error.Bf16PoolControlWroteIncompleteBlock;
    if (!try rig.intact()) return error.Fp8PoolChangedCanary;
    try productionGeometry(gpu, stream, module, w, inv, scores_fn, scores_bf16_fn);
    try @import("contract_qsa_fp8_pages.zig").run(gpu, stream, module);
    try @import("contract_qsa_fp8_prep.zig").run(gpu, stream, module);
}
