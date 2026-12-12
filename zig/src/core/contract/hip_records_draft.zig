//! Gate 5's records of the DFlash2 drafter's kernels (draft.hip and gfx12 affine_wmma12 tiles).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A draft.hip launch and its (VGPRs, SGPRs, LDS bytes) on each chip, wave32 with no scratch.
fn drafter(comptime name: []const u8, threads: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    const symbol = "tf_draft_" ++ name;
    return .{ .launch = .{ .name = "drafter " ++ symbol, .symbol = symbol, .image = "draft", .threads = threads }, .usage = usage };
}

/// A gfx1201-only WMMA kernel in `image` (unserved on RDNA2/RDNA3; 0 spills on gfx1201).
fn wmma12(comptime image: []const u8, comptime prefix: []const u8, comptime name: []const u8, threads: u32, vgprs: u32, sgprs: u32, lds: u32) Record {
    const unserved: U = .{ .vgprs = 0, .served = false };
    const symbol = prefix ++ name;
    return .{
        .launch = .{ .name = "drafter " ++ symbol, .symbol = symbol, .image = image, .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = vgprs, .sgprs = sgprs, .lds = lds, .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    drafter("gather", 256, .{ .{ 5, 23, 0 }, .{ 5, 23, 0 }, .{ 5, 23, 0 }, .{ 5, 24, 0 } }),
    drafter("ring_put", 256, .{ .{ 12, 23, 0 }, .{ 11, 23, 0 }, .{ 11, 23, 0 }, .{ 11, 27, 0 } }),
    drafter("dyn_conv", 256, .{ .{ 12, 38, 0 }, .{ 11, 38, 0 }, .{ 11, 38, 0 }, .{ 11, 38, 0 } }),
    drafter("mask_rows", 256, .{ .{ 5, 24, 0 }, .{ 6, 24, 0 }, .{ 6, 24, 0 }, .{ 6, 28, 0 } }),
    drafter("attn_partial", 128, .{ .{ 213, 51, 3616 }, .{ 213, 51, 3616 }, .{ 213, 51, 3616 }, .{ 212, 56, 3616 } }),
    drafter("attn_merge", 32, .{ .{ 21, 19, 0 }, .{ 21, 19, 0 }, .{ 19, 20, 0 }, .{ 19, 20, 0 } }),
};

pub const wmma12_records = [_]Record{
    drafter("gather_pass", 256, .{ .{ 5, 24, 0 }, .{ 5, 24, 0 }, .{ 5, 24, 0 }, .{ 5, 24, 0 } }),
    drafter("ring_put_pass", 256, .{ .{ 12, 27, 0 }, .{ 11, 27, 0 }, .{ 11, 27, 0 }, .{ 11, 27, 0 } }),
    drafter("absorb_kv", 32, .{ .{ 21, 26, 0 }, .{ 29, 26, 0 }, .{ 20, 26, 0 }, .{ 20, 26, 0 } }),
    drafter("absorb_kv_pass", 32, .{ .{ 21, 28, 0 }, .{ 29, 28, 0 }, .{ 20, 28, 0 }, .{ 20, 29, 0 } }),
    drafter("qk_rope", 32, .{ .{ 22, 32, 0 }, .{ 30, 32, 0 }, .{ 21, 32, 0 }, .{ 21, 30, 0 } }),
    drafter("dyn_conv_rms", 256, .{ .{ 58, 58, 64 }, .{ 57, 58, 64 }, .{ 57, 58, 64 }, .{ 56, 59, 64 } }),
    wmma12("draft", "tf_draft_", "attn_wmma12_f16", 256, 130, 55, 33284),
    wmma12("draft", "tf_draft_", "attn_wmma12_bf16", 256, 130, 55, 33284),
    wmma12("draft", "tf_draft_", "attn_wmma12_rope_bf16", 256, 134, 59, 33284),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_g32", 256, 55, 31, 4096),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_g64", 256, 84, 36, 4096),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_g128", 256, 85, 31, 4096),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n2_g32", 256, 80, 34, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n2_g64", 256, 102, 41, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n2_g128", 256, 120, 34, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n4_g32", 256, 132, 30, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n4_g64", 256, 157, 37, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n4_g128", 256, 179, 36, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n1_g32", 256, 89, 33, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n1_g64", 256, 110, 37, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n1_g128", 256, 140, 30, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n2_g32", 256, 132, 31, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n2_g64", 256, 159, 39, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n2_g128", 256, 187, 34, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n4_g32", 256, 210, 31, 32768),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n4_g64", 256, 253, 38, 32768),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_n4_g128", 256, 234, 34, 32768),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m3_n1_g32", 256, 124, 33, 12288),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m3_n1_g64", 256, 155, 39, 12288),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m3_n1_g128", 256, 190, 33, 12288),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m4_n1_g32", 256, 158, 32, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m4_n1_g64", 256, 195, 39, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m4_n1_g128", 256, 248, 32, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_pair_g32", 256, 77, 40, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_pair_g64", 256, 105, 41, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_pair_g128", 256, 112, 40, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_pair_g32", 256, 112, 38, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_pair_g64", 256, 156, 42, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m2_pair_g128", 256, 183, 38, 16384),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_dynconv_g32", 256, 78, 49, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_dynconv_g64", 256, 89, 44, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_dynconv_g128", 256, 93, 49, 8192),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_rms_dynconv_g32", 256, 53, 58, 4128),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_rms_dynconv_g64", 256, 56, 60, 4128),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_rms_dynconv_g128", 256, 58, 58, 4128),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_rms_dynconv_g32", 256, 58, 79, 8224),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_rms_dynconv_g64", 256, 85, 79, 8224),
    wmma12("affine_tiles", "tf_affine_wmma12_", "m1_n1_rms_dynconv_g128", 256, 85, 79, 8224),
};
