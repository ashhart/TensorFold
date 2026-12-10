//! Nonsequential page-table contract for FP8 QSA pooling and scores.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const flash = @import("flashnext");

const dim = 128;
const half = 32;
const ratio = 4;
const top = 512;
const idw = top * ratio + ratio;
const ptok = 512;
const page_count = 5;
const blocks_per_page = ptok / ratio;
const page_elems = ptok * dim * 2; // BF16-element stride, including an untouched second slot.
const page_bytes = page_elems * 2;
const raw_rows = 2057;
const pool_pos: i32 = 2047;
const pool_rows = 10;
const pool_blocks = 515;
const score_rows = 10;
const score_stride = 514;
const eps: f32 = 1e-6;
const pages = [_]i32{ 3, 0, 4, 1, 2 };

fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn pageOffset(block: usize) usize {
    const logical = block / blocks_per_page;
    const physical: usize = @intCast(pages[logical]);
    return physical * page_bytes + (block % blocks_per_page) * dim;
}

fn pool(f: cuda.Function, s: cuda.Stream, raw: u64, pooled: u64, pos: u64, w: u64, inv: u64, rows: usize) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ raw, pooled, pos, w, inv }) |v| args.add(v);
    args.add(eps);
    for ([_]usize{ rows, dim, half, ratio }) |v| args.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows / ratio + 2) }, .block = .{ .x = dim } }, s, &args);
}

fn poolPaged(f: cuda.Function, s: cuda.Stream, raw: u64, pooled: u64, pos: u64, w: u64, inv: u64, rows: usize, pg: flash.Pg) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ raw, pooled, pos, w, inv }) |v| args.add(v);
    args.add(eps);
    for ([_]usize{ rows, dim, half, ratio }) |v| args.add(@as(c_int, @intCast(v)));
    args.add(pg);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows / ratio + 2) }, .block = .{ .x = dim } }, s, &args);
}

fn scores(f: cuda.Function, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ iq, pooled, pos, sc }) |v| args.add(v);
    for ([_]usize{ nb, ratio, top, rows }) |v| args.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((blocks + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
}

fn scoresPaged(f: cuda.Function, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: flash.Pg) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ iq, pooled, pos, sc }) |v| args.add(v);
    for ([_]usize{ nb, ratio, top, rows }) |v| args.add(@as(c_int, @intCast(v)));
    args.add(pg);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((rows + 7) / 8), .y = @intCast((blocks + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
}

fn select(f: cuda.Function, s: cuda.Stream, sc: u64, pos: u64, ids: u64, nk: u64, sparse: u64) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ sc, pos, ids, nk, sparse }) |v| args.add(v);
    for ([_]usize{ score_stride, idw, top, ratio }) |v| args.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(f, .{ .grid = .{ .x = score_rows }, .block = .{ .x = 1024 } }, s, &args);
}

pub fn run(gpu: check.Gpu, stream: cuda.Stream, attn: cuda.Module) !void {
    var rig = rig_.Rig{ .gpu = gpu, .s = stream };
    defer rig.deinit();
    const a = gpu.gpa;
    const pt = try rig.input(std.mem.sliceAsBytes(&pages));
    const pg: flash.Pg = .{ .pt = pt, .ps = page_elems, .ptok = ptok };

    const raw = try a.alloc(u16, raw_rows * dim);
    defer a.free(raw);
    for (raw, 0..) |*v, i| v.* = bf16(@as(f32, @floatFromInt(i % 251)) * 0.0078125 - 0.75);
    const raw_ptr = try rig.input(std.mem.sliceAsBytes(raw));
    const raw_paged = try a.alloc(u16, page_count * page_elems);
    defer a.free(raw_paged);
    @memset(raw_paged, 0x5a5a);
    for (0..raw_rows) |row| {
        const physical: usize = @intCast(pages[row / ptok]);
        const dst = physical * page_elems + row % ptok * dim;
        @memcpy(raw_paged[dst..][0..dim], raw[row * dim ..][0..dim]);
    }
    const raw_paged_ptr = try rig.input(std.mem.sliceAsBytes(raw_paged));
    const history_pos_host = [_]i32{0};
    const history_pos = try rig.input(std.mem.sliceAsBytes(&history_pos_host));
    const boundary_pos_host = [_]i32{pool_pos};
    const boundary_pos = try rig.input(std.mem.sliceAsBytes(&boundary_pos_host));
    const weights = try a.alloc(f32, dim);
    defer a.free(weights);
    const inverse = try a.alloc(f32, half);
    defer a.free(inverse);
    for (weights, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i % 17)) / 32.0;
    for (inverse, 0..) |*v, i| v.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / half));
    const w = try rig.input(std.mem.sliceAsBytes(weights));
    const inv = try rig.input(std.mem.sliceAsBytes(inverse));

    const pool_fp8 = try attn.function("fn_qsa_pool_fp8");
    const pool_paged_fp8 = try attn.function("fn_qsa_pool_paged_fp8");
    const pooled_contiguous = try rig.output(pool_blocks * dim);
    const pooled_pages = try rig.output(page_count * page_bytes);
    try pool(pool_fp8, stream, raw_ptr, pooled_contiguous, history_pos, w, inv, 2047);
    try poolPaged(pool_paged_fp8, stream, raw_paged_ptr, pooled_pages, history_pos, w, inv, 2047, pg);
    try pool(pool_fp8, stream, raw_ptr, pooled_contiguous, boundary_pos, w, inv, pool_rows);
    try poolPaged(pool_paged_fp8, stream, raw_paged_ptr, pooled_pages, boundary_pos, w, inv, pool_rows, pg);
    const contiguous_pool = try a.dupe(u8, try rig.bytes(pooled_contiguous, pool_blocks * dim));
    defer a.free(contiguous_pool);
    const paged_pool = try a.dupe(u8, try rig.bytes(pooled_pages, page_count * page_bytes));
    defer a.free(paged_pool);
    for (0..514) |block| {
        const at = pageOffset(block);
        if (!std.mem.eql(u8, contiguous_pool[block * dim ..][0..dim], paged_pool[at..][0..dim])) return error.PagedPoolBytesDiffer;
    }
    for (pages, 0..) |physical, logical| {
        const start = @as(usize, @intCast(physical)) * page_bytes;
        const first = logical * blocks_per_page;
        const end: usize = @min((logical + 1) * blocks_per_page, raw_rows / ratio);
        const written = (end - first) * dim;
        for (paged_pool[start + written .. start + page_bytes], 0..) |value, offset| {
            if (value == 0xff) continue;
            std.debug.print(
                "Paged FP8 pool wrote outside valid rows: logical_page={d} physical_page={d} byte={d} value={d} written={d}\n",
                .{ logical, physical, offset + written, value, written },
            );
            return error.PagedPoolChangedOtherPageSlot;
        }
    }
    for (contiguous_pool[514 * dim ..]) |v| if (v != 0xff) return error.PagedPoolPublishedPartialBlock;

    const query = try a.alloc(u8, score_rows * 4 * dim);
    defer a.free(query);
    @memset(query, 0x38);
    const query_ptr = try rig.input(query);
    const score_contiguous = try rig.output(score_rows * score_stride * @sizeOf(f32));
    const score_paged = try rig.output(score_rows * score_stride * @sizeOf(f32));
    try scores(try attn.function("fn_qsa_scores_tile_fp8"), stream, query_ptr, pooled_contiguous, boundary_pos, score_contiguous, score_stride, score_rows, score_stride);
    try scoresPaged(try attn.function("fn_qsa_scores_paged_fp8"), stream, query_ptr, pooled_pages, boundary_pos, score_paged, score_stride, score_rows, score_stride, pg);
    const contiguous_scores = try a.dupe(u8, try rig.bytes(score_contiguous, score_rows * score_stride * @sizeOf(f32)));
    defer a.free(contiguous_scores);
    const paged_score_bytes = try a.dupe(u8, try rig.bytes(score_paged, score_rows * score_stride * @sizeOf(f32)));
    defer a.free(paged_score_bytes);
    if (!std.mem.eql(u8, contiguous_scores, paged_score_bytes)) return error.PagedScoresDiffer;

    var batch = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_batch);
    defer batch.unload();
    const ids_contiguous = try rig.output(score_rows * idw * @sizeOf(i32));
    const nk_contiguous = try rig.output(score_rows * @sizeOf(i32));
    const sparse_contiguous = try rig.output(score_rows * @sizeOf(i32));
    const ids_paged = try rig.output(score_rows * idw * @sizeOf(i32));
    const nk_paged = try rig.output(score_rows * @sizeOf(i32));
    const sparse_paged = try rig.output(score_rows * @sizeOf(i32));
    const selector = try batch.function("fn_qsa_select");
    try select(selector, stream, score_contiguous, boundary_pos, ids_contiguous, nk_contiguous, sparse_contiguous);
    try select(selector, stream, score_paged, boundary_pos, ids_paged, nk_paged, sparse_paged);
    for ([_][2]u64{
        .{ ids_contiguous, ids_paged },
        .{ nk_contiguous, nk_paged },
        .{ sparse_contiguous, sparse_paged },
    }) |pair| {
        const len: usize = if (pair[0] == ids_contiguous) score_rows * idw * @sizeOf(i32) else score_rows * @sizeOf(i32);
        const left = try a.dupe(u8, try rig.bytes(pair[0], len));
        defer a.free(left);
        const right = try a.dupe(u8, try rig.bytes(pair[1], len));
        defer a.free(right);
        if (!std.mem.eql(u8, left, right)) return error.PagedSelectionDiffers;
    }
    if (!try rig.intact()) return error.PagedQsaContractChangedCanary;
    std.debug.print("PASS FP8 QSA pages: nonsequential table, cross-page pool/score/IDs, untouched page slots and partial block\n", .{});
}
