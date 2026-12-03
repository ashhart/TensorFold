//! The VRAM pre-flight's fuller count: the loader's own small-tensor layout, the optional buffers, UMA and padding.
const std = @import("std");
const alloc = @import("inkling2_alloc.zig");
const vram = @import("vram.zig");
const C = @import("inkling2.zig");

const base: vram.Count = .{ .max_context = 65536, .chunk_rows = 2048, .buckets = false, .splitk = false, .uma = false };

test "the load count includes the small tensors, the optional bucket and split-k buffers, and UMA's host-visible ones" {
    const plain = vram.extraFor(base, C.DEFAULT_VOCAB, C.DEFAULT_UNPADDED_VOCAB);
    // the small tensors are the loader's own layout (it reads alloc.smallLayout), and they are counted
    const small = alloc.smallLayout().total_bytes;
    try std.testing.expect(small > 0);
    const old_terms = vram.scratchBytes(2048) + vram.kvBytes(@min(65536, C.SWA_WINDOW + 2048), C.INITIAL_GLOBAL_RING, false);
    try std.testing.expect(plain >= old_terms + small); // what #5985 counted, and the small tensors on top
    var with = base;
    with.buckets = true;
    with.splitk = true;
    const plan = alloc.Scratch.init(2048, C.DEFAULT_VOCAB, C.DEFAULT_UNPADDED_VOCAB, true, true);
    const bare = alloc.Scratch.init(2048, C.DEFAULT_VOCAB, C.DEFAULT_UNPADDED_VOCAB, false, false);
    try std.testing.expectEqual(plan.deviceBytes(false) - bare.deviceBytes(false), vram.extraFor(with, C.DEFAULT_VOCAB, C.DEFAULT_UNPADDED_VOCAB) - plain);
    try std.testing.expect(plan.deviceBytes(false) - bare.deviceBytes(false) >= C.SPLITK_BUF_BYTES);
    var uma = base;
    uma.uma = true;
    // on UMA the token buffers and the logits take device memory too; the CPU host_logits never do
    const host_side: u64 = @max(64, 2048 * 4) + 64 + @as(u64, C.DEFAULT_VOCAB) * 4;
    try std.testing.expectEqual(host_side, vram.extraFor(uma, C.DEFAULT_VOCAB, C.DEFAULT_UNPADDED_VOCAB) - plain);
}

test "paged global KV drops exactly the eight global K/V ring pairs at the initial ring" {
    const local = @min(65536, C.SWA_WINDOW + 2048);
    const global = vram.kvBytes(local, C.INITIAL_GLOBAL_RING, false) - vram.kvBytes(local, C.INITIAL_GLOBAL_RING, true);
    try std.testing.expectEqual(16 * @as(u64, C.NUM_KV_HEADS) * C.INITIAL_GLOBAL_RING * C.HEAD_DIM * 2, global);
}

test "every scratch buffer is counted at the allocator's size: at least 64 bytes, 16-byte aligned" {
    const s = alloc.Scratch.init(1, 7, 7, false, false);
    var want: u64 = 0;
    for (s.entries[0..s.n]) |e| if (e.kind == .device) {
        want += @max(64, (e.bytes + 15) & ~@as(usize, 15));
    };
    try std.testing.expectEqual(want, s.deviceBytes(false));
    try std.testing.expect(s.deviceBytes(false) > s.alwaysDeviceBytes()); // rows = 1: the padding shows
}
