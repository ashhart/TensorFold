//! Gate 5's records of the gfx12 opt-in DFlash2 drafter 4-bit MLX WMMA tiles (`affine_tiles` image).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A gfx1201-only WMMA kernel record in `affine_tiles` (unserved on RDNA2/RDNA3; wave32).
fn wmma12(comptime name: []const u8, threads: u32, vgprs: u32, sgprs: u32, lds: u32) Record {
    const unserved: U = .{ .vgprs = 0, .served = false };
    const symbol = "tf_affine_wmma12_" ++ name;
    return .{
        .launch = .{ .name = "drafter " ++ symbol, .symbol = symbol, .image = "affine_tiles", .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = vgprs, .sgprs = sgprs, .lds = lds, .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    wmma12("m1_n1_g32", 256, 55, 31, 4096),
    wmma12("m1_n1_g64", 256, 84, 33, 4096),
    wmma12("m1_n1_g128", 256, 85, 31, 4096),
    wmma12("m1_n2_g32", 256, 80, 34, 8192),
    wmma12("m1_n2_g64", 256, 102, 39, 8192),
    wmma12("m1_n2_g128", 256, 120, 34, 8192),
    wmma12("m1_n4_g32", 256, 132, 30, 16384),
    wmma12("m1_n4_g64", 256, 157, 37, 16384),
    wmma12("m1_n4_g128", 256, 179, 36, 16384),
    wmma12("m2_n1_g32", 256, 89, 33, 8192),
    wmma12("m2_n1_g64", 256, 110, 34, 8192),
    wmma12("m2_n1_g128", 256, 140, 30, 8192),
    wmma12("m2_n2_g32", 256, 132, 31, 16384),
    wmma12("m2_n2_g64", 256, 159, 37, 16384),
    wmma12("m2_n2_g128", 256, 187, 34, 16384),
    wmma12("m2_n4_g32", 256, 210, 31, 32768),
    wmma12("m2_n4_g64", 256, 253, 37, 32768),
    wmma12("m2_n4_g128", 256, 234, 34, 32768),
    wmma12("m3_n1_g32", 256, 124, 33, 12288),
    wmma12("m3_n1_g64", 256, 155, 37, 12288),
    wmma12("m3_n1_g128", 256, 190, 33, 12288),
    wmma12("m4_n1_g32", 256, 158, 32, 16384),
    wmma12("m4_n1_g64", 256, 195, 37, 16384),
    wmma12("m4_n1_g128", 256, 248, 32, 16384),
    wmma12("m1_pair_g32", 256, 77, 40, 8192),
    wmma12("m1_pair_g64", 256, 105, 41, 8192),
    wmma12("m1_pair_g128", 256, 112, 40, 8192),
    wmma12("m2_pair_g32", 256, 112, 38, 16384),
    wmma12("m2_pair_g64", 256, 156, 42, 16384),
    wmma12("m2_pair_g128", 256, 183, 38, 16384),
    wmma12("m1_dynconv_g32", 256, 78, 49, 8192),
    wmma12("m1_dynconv_g64", 256, 89, 44, 8192),
    wmma12("m1_dynconv_g128", 256, 93, 49, 8192),
    wmma12("m1_rms_dynconv_g32", 256, 53, 58, 8196),
    wmma12("m1_rms_dynconv_g64", 256, 56, 60, 8196),
    wmma12("m1_rms_dynconv_g128", 256, 58, 58, 8196),
    wmma12("m1_n1_rms_dynconv_g32", 256, 57, 79, 12292),
    wmma12("m1_n1_rms_dynconv_g64", 256, 85, 79, 12292),
    wmma12("m1_n1_rms_dynconv_g128", 256, 85, 79, 12292),
};
