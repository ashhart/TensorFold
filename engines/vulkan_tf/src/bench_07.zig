//! Part 7 of 7 of bench.zig: benchMoeBucketParFold.
const gpu = @import("gpu.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const outPrint = @import("bench_01.zig").outPrint;
const std = @import("bench_01.zig").std;

pub fn benchMoeBucketParFold(a: std.mem.Allocator, ctx: *gpu.Context) !bool {
    const rows: u32 = 2048;
    const topk: u32 = 8;
    const tile_m: u32 = 64;
    const n_chunks: u32 = kprefill.MOE_BUCKET_PAR_CHUNKS;
    const pairs: usize = @as(usize, rows) * @as(usize, topk);
    const max_tiles = kprefill.maxBucketTilesTiled(rows, topk, tile_m);

    outPrint("[9b] Inkling-2 MoE par_bucket sort fold: rows={d} topk={d} tile_m={d} ({d} chunks)\n", .{ rows, topk, tile_m, n_chunks });

    var route_ids = try a.alloc(u32, pairs);
    defer a.free(route_ids);
    for (0..rows) |r| {
        for (0..topk) |k| {
            route_ids[r * topk + k] = @intCast((r * 17 + k * 13 + (r >> 3) * 5 + 3) % kprefill.NUM_EXPERTS);
        }
    }

    const spv_hist = try kprefill.buildInk2MoeBucketParHist(a);
    defer a.free(spv_hist);
    const spv_prefix = try kprefill.buildInk2MoeBucketParPrefix(a);
    defer a.free(spv_prefix);
    const spv_scatter = try kprefill.buildInk2MoeBucketParScatter(a);
    defer a.free(spv_scatter);
    const p_hist = try ctx.createPipeline(spv_hist, "ink2_moe_bucket_par_hist", false);
    defer ctx.destroyPipeline(p_hist);
    const p_prefix = try ctx.createPipeline(spv_prefix, "ink2_moe_bucket_par_prefix", false);
    defer ctx.destroyPipeline(p_prefix);
    const p_scatter = try ctx.createPipeline(spv_scatter, "ink2_moe_bucket_par_scatter", false);
    defer ctx.destroyPipeline(p_scatter);

    const route_buf = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(route_buf);
    const cnt_buf = try ctx.allocDeviceBuffer(n_chunks * kprefill.NUM_EXPERTS * 4);
    defer ctx.freeBuffer(cnt_buf);
    const off_buf = try ctx.allocDeviceBuffer(n_chunks * kprefill.NUM_EXPERTS * 4);
    defer ctx.freeBuffer(off_buf);
    const tok_buf_a = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(tok_buf_a);
    const inv_buf_a = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(inv_buf_a);
    const tok_buf_b = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(tok_buf_b);
    const inv_buf_b = try ctx.allocDeviceBuffer(pairs * 4);
    defer ctx.freeBuffer(inv_buf_b);
    const meta_buf_a = try ctx.allocDeviceBuffer((@as(usize, max_tiles) * 3 + 6) * 4);
    defer ctx.freeBuffer(meta_buf_a);
    const meta_buf_b = try ctx.allocDeviceBuffer((@as(usize, max_tiles) * 3 + 6) * 4);
    defer ctx.freeBuffer(meta_buf_b);
    const tt_buf_a = try ctx.allocDeviceBuffer(64);
    defer ctx.freeBuffer(tt_buf_a);
    const tt_buf_b = try ctx.allocDeviceBuffer(64);
    defer ctx.freeBuffer(tt_buf_b);

    try ctx.upload(route_buf, 0, std.mem.sliceAsBytes(route_ids));

    // Reference outputs from the 3-dispatch path.
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_prefix);
        enc.setBuffer(cnt_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(meta_buf_a, 0, 2);
        enc.setBuffer(tt_buf_a, 0, 3);
        enc.setU32Pair(n_chunks, tile_m, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(1, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_scatter);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(tok_buf_a, 0, 2);
        enc.setBuffer(inv_buf_a, 0, 3);
        enc.setU32Pair(rows, topk, 4);
        enc.setU32Pair(n_chunks, 0, 5);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }
    const spv_meta = try kprefill.buildInk2MoeBucketParScatterMeta(a);
    defer a.free(spv_meta);
    const p_meta = try ctx.createPipeline(spv_meta, "ink2_moe_bucket_par_scatter_meta", false);
    defer ctx.destroyPipeline(p_meta);
    // Fused 2-dispatch path outputs.
    {
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_meta);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setBuffer(tok_buf_b, 0, 2);
        enc.setBuffer(inv_buf_b, 0, 3);
        enc.setBuffer(meta_buf_b, 0, 4);
        enc.setBuffer(tt_buf_b, 0, 5);
        enc.setU32Pair(rows, topk, 6);
        enc.setU32Pair(n_chunks, tile_m, 7);
        enc.setU32Pair(0, 0, 8);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.end();
        try cb.commit();
        try ctx.waitIdle();
    }

    var ok = true;
    const tok_a = try a.alloc(u32, pairs);
    defer a.free(tok_a);
    const tok_b = try a.alloc(u32, pairs);
    defer a.free(tok_b);
    const inv_a = try a.alloc(u32, pairs);
    defer a.free(inv_a);
    const inv_b = try a.alloc(u32, pairs);
    defer a.free(inv_b);
    const meta_a = try a.alloc(u32, max_tiles * 3 + 6);
    defer a.free(meta_a);
    const meta_b = try a.alloc(u32, max_tiles * 3 + 6);
    defer a.free(meta_b);
    var tt_a: [16]u32 = @splat(0);
    var tt_b: [16]u32 = @splat(0);

    try ctx.download(tok_buf_a, 0, std.mem.sliceAsBytes(tok_a));
    try ctx.download(tok_buf_b, 0, std.mem.sliceAsBytes(tok_b));
    try ctx.download(inv_buf_a, 0, std.mem.sliceAsBytes(inv_a));
    try ctx.download(inv_buf_b, 0, std.mem.sliceAsBytes(inv_b));
    try ctx.download(meta_buf_a, 0, std.mem.sliceAsBytes(meta_a));
    try ctx.download(meta_buf_b, 0, std.mem.sliceAsBytes(meta_b));
    try ctx.download(tt_buf_a, 0, std.mem.sliceAsBytes(&tt_a));
    try ctx.download(tt_buf_b, 0, std.mem.sliceAsBytes(&tt_b));

    var bad_tok: usize = 0;
    var bad_inv: usize = 0;
    var bad_meta: usize = 0;
    for (0..pairs) |i| {
        if (tok_a[i] != tok_b[i]) bad_tok += 1;
        if (inv_a[i] != inv_b[i]) bad_inv += 1;
    }
    for (0..@as(usize, tt_a[0]) * 3) |i| {
        if (meta_a[i] != meta_b[i]) bad_meta += 1;
    }
    outPrint("    outputs: total_tiles {d} vs {d} | bucket_tok diffs={d} inv_pos diffs={d} tile_meta diffs={d}\n", .{ tt_a[0], tt_b[0], bad_tok, bad_inv, bad_meta });
    if (tt_a[0] != tt_b[0] or bad_tok != 0 or bad_inv != 0 or bad_meta != 0) {
        outPrint("    FAIL: fused outputs differ from the 3-dispatch reference\n", .{});
        ok = false;
    }

    // Warmup both paths once (rebuild chunk_cnt first: scatter_meta leaves it intact).
    const iters: u32 = 50;
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.writeTimestamp(0);
    for (0..iters) |_| {
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_prefix);
        enc.setBuffer(cnt_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(meta_buf_a, 0, 2);
        enc.setBuffer(tt_buf_a, 0, 3);
        enc.setU32Pair(n_chunks, tile_m, 4);
        enc.setU32Pair(0, 0, 5);
        enc.dispatchGroups(1, 1, 1);
        enc.barrier();
        enc.setPipeline(p_scatter);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(off_buf, 0, 1);
        enc.setBuffer(tok_buf_a, 0, 2);
        enc.setBuffer(inv_buf_a, 0, 3);
        enc.setU32Pair(rows, topk, 4);
        enc.setU32Pair(n_chunks, 0, 5);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(1);
    for (0..iters) |_| {
        enc.setPipeline(p_hist);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setU32Pair(rows, topk, 2);
        enc.setU32Pair(n_chunks, 0, 3);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
        enc.setPipeline(p_meta);
        enc.setBuffer(route_buf, 0, 0);
        enc.setBuffer(cnt_buf, 0, 1);
        enc.setBuffer(tok_buf_b, 0, 2);
        enc.setBuffer(inv_buf_b, 0, 3);
        enc.setBuffer(meta_buf_b, 0, 4);
        enc.setBuffer(tt_buf_b, 0, 5);
        enc.setU32Pair(rows, topk, 6);
        enc.setU32Pair(n_chunks, tile_m, 7);
        enc.setU32Pair(0, 0, 8);
        enc.dispatchGroups(n_chunks, 1, 1);
        enc.barrier();
    }
    enc.writeTimestamp(2);
    enc.end();
    try cb.commit();
    try ctx.waitIdle();

    var ts: [3]u64 = .{ 0, 0, 0 };
    try ctx.readTimestampNs(0, 3, &ts);
    const a_ns = @as(f64, @floatFromInt(ts[1] -| ts[0])) / @as(f64, iters);
    const b_ns = @as(f64, @floatFromInt(ts[2] -| ts[1])) / @as(f64, iters);
    outPrint("    3-dispatch: {d:.1} us/pass-group | fused 2-dispatch: {d:.1} us | delta {d:.1}%\n", .{ a_ns / 1e3, b_ns / 1e3, (b_ns - a_ns) / a_ns * 100.0 });
    if (!ok) {
        outPrint("    FAIL\n", .{});
    }
    return ok;
}
