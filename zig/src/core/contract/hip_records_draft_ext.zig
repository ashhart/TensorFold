//! Gate 5 launch records for fused/batched draft.hip and gfx12 draft_wmma.hip DFlash2 drafter kernels.
const Record = @import("hip_records.zig").Record;
const U = @import("limits.zig").HipUsage;

const unserved: U = .{ .vgprs = 0, .served = false };

fn draftRec(comptime sym: [:0]const u8, threads: u32, usage: [4]U) Record {
    return .{
        .launch = .{ .name = "draft " ++ sym, .symbol = sym, .image = "draft", .threads = threads },
        .usage = usage,
    };
}

fn wmmaRec(comptime sym: [:0]const u8, threads: u32, g12: U) Record {
    return .{
        .launch = .{ .name = "draft_wmma " ++ sym, .symbol = sym, .image = "draft_wmma", .threads = threads },
        .usage = .{ unserved, unserved, unserved, g12 },
    };
}

pub const records = [_]Record{
    draftRec("tf_draft_gather_batch", 256, .{
        .{ .vgprs = 9, .sgprs = 23, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 23, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 23, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_ring_put_batch", 256, .{
        .{ .vgprs = 12, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 11, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 11, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 11, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_rms", 256, .{
        .{ .vgprs = 41, .sgprs = 17, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 41, .sgprs = 18, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 41, .sgprs = 18, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 41, .sgprs = 18, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_dyn_conv_rms", 256, .{
        .{ .vgprs = 57, .sgprs = 40, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 57, .sgprs = 44, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 57, .sgprs = 42, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 57, .sgprs = 46, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_dyn_conv_mask_rms", 256, .{
        .{ .vgprs = 55, .sgprs = 40, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 38, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 38, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 55, .sgprs = 40, .lds = 16388, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_qk_rope", 256, .{
        .{ .vgprs = 32, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 41, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 32, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 32, .sgprs = 19, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    }),
    draftRec("tf_draft_chain_probs", 640, .{
        .{ .vgprs = 24, .sgprs = 78, .lds = 168, .private = 0, .bound = 640, .wave = 32 },
        .{ .vgprs = 24, .sgprs = 78, .lds = 168, .private = 0, .bound = 640, .wave = 32 },
        .{ .vgprs = 24, .sgprs = 78, .lds = 168, .private = 0, .bound = 640, .wave = 32 },
        .{ .vgprs = 25, .sgprs = 82, .lds = 168, .private = 0, .bound = 640, .wave = 32 },
    }),
    wmmaRec("tf_draft_bf16_gemm_16x64", 128, .{ .vgprs = 80, .sgprs = 16, .lds = 23040, .private = 0, .bound = 128, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_32x32_k128", 128, .{ .vgprs = 114, .sgprs = 18, .lds = 32768, .private = 0, .bound = 128, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_32x32_k256", 128, .{ .vgprs = 186, .sgprs = 18, .lds = 65536, .private = 0, .bound = 128, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_64x64", 128, .{ .vgprs = 160, .sgprs = 18, .lds = 32768, .private = 0, .bound = 128, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_64x64_k128", 256, .{ .vgprs = 140, .sgprs = 18, .lds = 65536, .private = 0, .bound = 256, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_128x64", 256, .{ .vgprs = 142, .sgprs = 18, .lds = 55296, .private = 0, .bound = 256, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_128x64_k128", 256, .{ .vgprs = 186, .sgprs = 32, .lds = 32768, .private = 0, .bound = 256, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_128x128", 256, .{ .vgprs = 202, .sgprs = 18, .lds = 65536, .private = 0, .bound = 256, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_16x16_wk8", 256, .{ .vgprs = 50, .sgprs = 18, .lds = 8192, .private = 0, .bound = 256, .wave = 32 }),
    wmmaRec("tf_draft_bf16_gemm_32x16_wk8", 256, .{ .vgprs = 77, .sgprs = 18, .lds = 16384, .private = 0, .bound = 256, .wave = 32 }),
};
