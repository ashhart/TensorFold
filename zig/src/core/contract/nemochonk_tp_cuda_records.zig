//! NemoChonk CUDA TP=2 helper launches (nc_tp.cu): all 11 symbols across sm_80/86/89/120/121.
const std = @import("std");
const registry = @import("registry.zig");
const R = registry.CudaRecord;

// Measured with nvcc 13.0.88 (identical under nvcc 13.2.86) across sm_80, sm_86, sm_89, sm_120, sm_121.
pub const cuda = [_]R{
    .{ .launch = .{ .name = "nemochonk_tp nc_put_words", .symbol = "nc_put_words", .image = "nc_tp", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 8, .static = 0, .bound = 128 }, .{ .regs = 8, .static = 0, .bound = 128 }, .{ .regs = 8, .static = 0, .bound = 128 }, .{ .regs = 10, .static = 0, .bound = 128 }, .{ .regs = 10, .static = 0, .bound = 128 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_embed_shard", .symbol = "nc_embed_shard", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_replicate_wide", .symbol = "nc_replicate_wide", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 }, .{ .regs = 16, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_mtp_prep_emb", .symbol = "nc_mtp_prep_emb", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 }, .{ .regs = 40, .static = 64, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_reduce_add_bf16", .symbol = "nc_reduce_add_bf16", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_reduce_add_f32", .symbol = "nc_reduce_add_f32", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 }, .{ .regs = 36, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_pack_bf16_f32", .symbol = "nc_pack_bf16_f32", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_unpack_reduce_bf16_f32", .symbol = "nc_unpack_reduce_bf16_f32", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_argmax_parts_to_pairs", .symbol = "nc_argmax_parts_to_pairs", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 24, .static = 64, .bound = 256 }, .{ .regs = 22, .static = 64, .bound = 256 }, .{ .regs = 22, .static = 64, .bound = 256 }, .{ .regs = 32, .static = 64, .bound = 256 }, .{ .regs = 32, .static = 64, .bound = 256 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_argmax_pairs_reduce", .symbol = "nc_argmax_pairs_reduce", .image = "nc_tp", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 48, .static = 0, .bound = 32 }, .{ .regs = 48, .static = 0, .bound = 32 }, .{ .regs = 48, .static = 0, .bound = 32 }, .{ .regs = 42, .static = 0, .bound = 32 }, .{ .regs = 42, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "nemochonk_tp nc_deinterleave_logits", .symbol = "nc_deinterleave_logits", .image = "nc_tp", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } } },
};

pub const cuda_132 = [_]registry.Override{};

test "NemoChonk nc_tp records: all 11 symbols unique, on nc_tp image, fit every supported SM" {
    try std.testing.expectEqual(@as(usize, 11), cuda.len);
    for (cuda, 0..) |r, i| {
        try std.testing.expect(std.mem.startsWith(u8, r.launch.symbol, "nc_"));
        try std.testing.expectEqualStrings("nc_tp", r.launch.image);
        try std.testing.expectEqual(@as(u32, 80), r.launch.min_sm);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
        for (cuda[i + 1 ..]) |o| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, o.launch.symbol));
    }
}
