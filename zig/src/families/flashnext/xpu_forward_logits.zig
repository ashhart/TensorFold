//! Host logit readout and multi-stream verify logit argmax helpers for XPU Flash Next.
const std = @import("std");
const ld = @import("xpu_load.zig");
const vocab = ld.vocab;
const off = @import("xpu_store.zig").off;

pub fn fetchRowLogits(r: anytype, out: []f32) !void {
    const rows = out.len / vocab;
    const d0 = &r.devs[0];
    const a0 = &r.acts[0];
    for (0..rows) |row_i| {
        const src = off(a0.logits_bf16.?, row_i * vocab * 2);
        try d0.launch(d0.k.bf16_to_f32, .{ .x = (vocab + 255) / 256 }, .{ src, a0.row_f32.?, @as(i32, vocab) });
        try d0.sync();
        const dst_bytes = std.mem.sliceAsBytes(out[row_i * vocab ..][0..vocab]);
        if (d0.staging.len == 0) {
            const cap: usize = 8 << 20;
            d0.staging = @as([*]u8, @ptrCast(try d0.g.hostAlloc(cap)))[0..cap];
        }
        var done: usize = 0;
        while (done < dst_bytes.len) {
            const n = @min(d0.staging.len, dst_bytes.len - done);
            try d0.copy(d0.staging.ptr, off(a0.row_f32.?, done), n);
            try d0.sync();
            @memcpy(dst_bytes[done .. done + n], d0.staging[0..n]);
            done += n;
        }
    }
}

pub fn gatherAndArgmax(r: anytype, total: usize) !void {
    if (r.tp > 1) {
        const d0 = &r.devs[0];
        const dst_base = r.acts[0].logits_bf16.?;
        const vp = r.shp.vocab_per;
        for (0..total) |row_i| {
            for (0..r.tp) |src_rk| {
                const dst = off(dst_base, (row_i * vocab + src_rk * vp) * 2);
                const src = off(r.acts[src_rk].shard_logits, row_i * vp * 2);
                try d0.copy(dst, src, vp * 2);
            }
        }
    }
    const d0 = &r.devs[0];
    const a0 = &r.acts[0];
    try d0.launch(d0.k.logits_part, .{ .x = 256, .y = @intCast(total) }, .{
        a0.logits_bf16.?, @as(i32, vocab), a0.part_v.?, a0.part_i.?, a0.part_s.?,
    });
    try d0.launch(d0.k.logits_best, .{ .x = @intCast(total) }, .{
        a0.part_v.?, a0.part_i.?, a0.part_s.?, a0.out_tok.?, a0.out_best.?,
    });
    try d0.copy(r.host_tok.ptr, a0.out_tok.?, total * 4);
    try d0.sync();
}

pub fn rowCandidates(r: anytype, row: u32, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
    const d0 = &r.devs[0];
    const a0 = &r.acts[0];
    try d0.launch(d0.k.topk64_part, .{ .x = 256 }, .{
        a0.logits_bf16.?, @as(i32, vocab), @as(i32, @intCast(row)), a0.top64_v.?, a0.top64_i.?,
    });
    try d0.copy(r.host_topv.ptr, a0.top64_v.?, 256 * 64 * 4);
    try d0.copy(r.host_topi.ptr, a0.top64_i.?, 256 * 64 * 4);
    try d0.sync();

    // Merge each of the 256 sorted 64-element runs on CPU in O(256 * k) (< 15 us!)
    var cursor: [256]usize = @splat(0);
    const want = @min(k, 64);
    for (0..want) |out_idx| {
        var best_v: f32 = -std.math.inf(f32);
        var best_id: i32 = std.math.maxInt(i32);
        var best_g: usize = 0;
        for (0..256) |g| {
            const c = cursor[g];
            if (c >= 64) continue;
            const v = r.host_topv[g * 64 + c];
            const id = r.host_topi[g * 64 + c];
            if (v > best_v or (v == best_v and id < best_id)) {
                best_v = v;
                best_id = id;
                best_g = g;
            }
        }
        cursor[best_g] += 1;
        v_out[out_idx] = best_v;
        id_out[out_idx] = @intCast(best_id);
    }
}
