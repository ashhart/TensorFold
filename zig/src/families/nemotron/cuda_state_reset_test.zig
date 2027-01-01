const std = @import("std");
const cuda = @import("cuda");
const kern = @import("cuda_kernels.zig");
const Buffers = @import("cuda_state.zig").Buffers;

const ResetHost = struct {
    const Clear = struct { ptr: u64, value: u32, words: usize };
    var clears: [7]Clear = undefined;
    var count: usize = 0;

    fn fill(ptr: u64, value: c_uint, words: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        clears[count] = .{ .ptr = ptr, .value = value, .words = words };
        count += 1;
        @memset(@as([*]u32, @ptrFromInt(ptr))[0..words], value);
        return cuda.abi.success;
    }
};

test "Nemotron copies: reset clears fixed state exactly and leaves contiguous and paged KV canaries untouched" {
    const state_bytes: [7]usize = .{ 512, 512, 16, 20, 24, 28, 32 };
    var words: [7][128]u32 = @splat(@splat(0xa5a5_a5a5));
    var b: Buffers = undefined;
    b.k_cache = @intFromPtr(&words[0]);
    b.v_cache = @intFromPtr(&words[1]);
    b.ssm = @intFromPtr(&words[2]);
    b.conv_base = @intFromPtr(&words[3]);
    b.raw = @intFromPtr(&words[4]);
    b.xc = @intFromPtr(&words[5]);
    b.dt = @intFromPtr(&words[6]);
    b.state_bytes = state_bytes;

    var d: cuda.Driver = undefined;
    d.api.cuMemsetD32Async = ResetHost.fill;
    var k: kern.Kernels = undefined;
    k.d = &d;
    const ops: kern.Ops = .{ .k = &k, .s = .{ .d = &d, .handle = @ptrFromInt(1) } };

    for ([_]u64{ 0, 1 }) |table| {
        b.table = table;
        ResetHost.count = 0;
        @memset(std.mem.sliceAsBytes(&words), 0xa5);
        const before = words;
        try b.reset(ops);
        try std.testing.expectEqual(@as(usize, 5), ResetHost.count);
        for (ResetHost.clears[0..ResetHost.count], 2..) |clear, i| {
            try std.testing.expectEqual(b.planes()[i], clear.ptr);
            try std.testing.expectEqual(@as(u32, 0), clear.value);
            try std.testing.expectEqual(state_bytes[i] / 4, clear.words);
        }
        for (0..2) |i| try std.testing.expectEqualSlices(u32, &before[i], &words[i]);
        for (2..7) |i| {
            const used = state_bytes[i] / 4;
            for (words[i][0..used]) |word| try std.testing.expectEqual(@as(u32, 0), word);
            try std.testing.expectEqualSlices(u32, before[i][used..], words[i][used..]);
        }
    }
}

test "Nemotron L2 persistence: contiguous SSM+conv recurrent spans fit sm_120 and gate conservatively on sm_121" {
    const state_mod = @import("cuda_state.zig");
    const Config = @import("config.zig").Config;
    const l2_persist = cuda.memory_receipt.l2_persist;
    const MiB: usize = 1024 * 1024;
    const rtx: l2_persist.Caps = .{ .l2_bytes = 96 * MiB, .max_persisting = 64 * MiB, .max_window = 128 * MiB };
    const spark: l2_persist.Caps = .{ .l2_bytes = 24 * MiB, .max_persisting = 18 * MiB, .max_window = 64 * MiB };

    // Compact Mamba-2 Nano-like state (6 MiB SSM + 256 KiB conv aligned at +6 MiB): pins on both RTX 6000 and GB10.
    var b: Buffers = undefined;
    b.ssm = 0x2000_0000;
    b.conv_base = b.ssm + 6 * MiB;
    b.state_bytes = .{ 0, 0, 6 * MiB, 256 * 1024, 0, 0, 0 };
    const compact = b.recurrentSpan();
    try std.testing.expectEqual(b.ssm, compact.ptr);
    try std.testing.expectEqual(6 * MiB + 256 * 1024, compact.bytes);
    try std.testing.expectEqual(@as(f32, 1.0), l2_persist.computePlan(rtx, compact.ptr, compact.bytes).?.hit_ratio);
    try std.testing.expectEqual(@as(f32, 1.0), l2_persist.computePlan(spark, compact.ptr, compact.bytes).?.hit_ratio);

    // Large Mamba-2 Super-like state (32 MiB SSM + 1 MiB conv): pins on RTX 6000, skips on GB10 24 MiB L2.
    b.conv_base = b.ssm + 32 * MiB;
    b.state_bytes[2] = 32 * MiB;
    b.state_bytes[3] = 1 * MiB;
    const large = b.recurrentSpan();
    try std.testing.expectEqual(33 * MiB, large.bytes);
    try std.testing.expectEqual(@as(usize, 33 * MiB), l2_persist.computePlan(rtx, large.ptr, large.bytes).?.persist_bytes);
    try std.testing.expectEqual(l2_persist.Outcome.skipped_oversized_for_small_l2, l2_persist.classify(spark, large.ptr, large.bytes).outcome);

    // Seq.recurrentSpan uses mambaPlanes(c) and handles non-contiguous fallback safely.
    var c: Config = .{
        .hidden = 256,
        .vocab = 64,
        .layers = 2,
        .mamba_heads = 8,
        .mamba_head_dim = 64,
        .groups = 2,
        .state = 64,
        .conv_kernel = 4,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 64,
        .experts = 4,
        .top_k = 2,
        .expert_width = 64,
        .shared_width = 64,
        .routed_scaling = 1,
        .eps = 1e-5,
    };
    c.kinds[0] = .mamba;
    c.kinds[1] = .attention;
    const m = state_mod.mambaPlanes(c);
    try std.testing.expect(m[0] > 0 and m[1] > 0);
    var seq: state_mod.Seq = .{ .arena = null, .ptr = @splat(0) };
    seq.ptr[2] = 0x3000_0000;
    seq.ptr[3] = std.mem.alignForward(u64, seq.ptr[2] + m[0], 256);
    const ss = seq.recurrentSpan(c);
    try std.testing.expectEqual(seq.ptr[2], ss.ptr);
    try std.testing.expectEqual(@as(usize, @intCast(seq.ptr[3] + m[1] - seq.ptr[2])), ss.bytes);
}
