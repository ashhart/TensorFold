//! CUDA lexical convolution dispatch and optional history receipts.
const std = @import("std");
pub fn encode(comptime C: type, comptime Ple: type, comptime view: anytype, comptime raw: anytype, g: anytype, scratch: anytype, w: anytype, state: anytype, layer: usize, projections: anytype, h: anytype, gated: anytype, normed: anytype, cin: anytype) !void {
    const l = state.layout.layers[layer];
    const tail = try state.current(l.ple);
    const kept = try state.rowSpan(l.ple);
    const last_only = g.prompt_active or (g.last_state_only and h.rows > 1);
    const sums = try scratch.take(h.rows, g.c.streams, .f32);
    const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, if (cin) |tmp| tmp.buffer else kept.buffer, kept.buffer };
    var views: [12]Ple.View = undefined;
    for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
    views[0] = try view(Ple.View, &projections);
    views[1] = try view(Ple.View, &h);
    views[5] = try view(Ple.View, &gated);
    views[6] = try view(Ple.View, &normed);
    views[7] = try view(Ple.View, &sums);
    if (cin) |tmp| {
        views[10] = try view(Ple.View, &tmp);
        views[10].buffer = &buffers[10];
    }
    views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
    views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
    const stride = if (last_only) 0 else state.layout.state_bytes;
    if (cin == null) {
        try g.lexical.?.encodeFused(g.backend, h.rows, views, stride, last_only);
    } else if (g.prompt_active) {
        try g.lexical.?.encodePrompt(g.backend, h.rows, views, state.layout.state_bytes);
    } else try g.lexical.?.encodeLastOnly(g.backend, h.rows, views, stride, last_only);
    if (g.ple_diagnostics) {
        try g.backend.drain();
        const tail_bytes = l.ple.bytes;
        const kept_rows = if (last_only) @as(usize, 1) else h.rows;
        const expected_copies: usize = if (g.prompt_active) (if (try normed.bytes() < tail_bytes) @as(usize, 2) else 1) else 2 + kept_rows;
        const expected_bytes = if (g.prompt_active) tail_bytes else tail_bytes * (1 + kept_rows) + try normed.bytes();
        const memory = C.usage(false);
        std.debug.print("qwen4_ple_tail rows={d} fused={any} copies_completed={d} copy_bytes={d} saved_copy_bytes={d} scratch_high_water_bytes={d} kept_bytes={d} pinned_peak_bytes={d} device_peak_bytes={d}\n", .{
            h.rows,       cin == null,            if (cin == null) @as(usize, 0) else expected_copies, if (cin == null) @as(usize, 0) else expected_bytes, if (cin == null) expected_bytes else 0,
            scratch.peak, kept_rows * tail_bytes, memory.host_peak,                                    memory.peak,
        });
        const bytes = try std.heap.page_allocator.alloc(u8, tail_bytes);
        defer std.heap.page_allocator.free(bytes);
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        for (0..kept_rows) |r| {
            try g.backend.read(kept.buffer, kept.offset + r * stride, bytes);
            sha.update(bytes);
        }
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        std.debug.print("qwen4_ple_saved_rows_sha256 layer={d} rows={d} bytes={d} sha256={s}\n", .{ layer, h.rows, kept_rows * tail_bytes, &hex });
    }
}
