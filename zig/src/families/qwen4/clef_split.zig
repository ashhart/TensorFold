//! GB10 cuBLAS 130101 reduction schedules for Clef's BF16 projections.
//! Extract shape ranges with CUBLASLT_LOG_LEVEL=5 for common.cuh linear, m=1..8192, aligned inputs, 32 MiB workspace.
//! Coalesce adjacent identical reduction plans by algo, tile, option, numSplitsK and reductionScheme.

const Plan = [2]u32;
const serial: Plan = .{ 0, 0 };

// Modes 2–4 partition contiguous K in 64-wide tiles, tail truncated at K.
fn contiguous(k: u32, count: u32, mode: u32) Plan {
    const tiles = (k / 64 + count - 1) / count;
    return .{ tiles * 64, mode };
}

fn inject(m: usize) Plan {
    // OUTPUT_TYPE rounds each partial to BF16 before the FP32 sum. INPLACE rounds after adding each partial.
    const count: u32 = switch (m) {
        1 => return .{ 29, 12 },
        2...16 => 25,
        17...63, 161...192, 257...288, 673...704, 707...720, 730...736, 753...768, 1025...1152 => 16,
        64...128, 417...512 => 24,
        129...160, 289...292, 302...320, 513...579, 583...640, 1153...1184 => 19,
        193...256, 293...301, 321...416, 913...1024 => 12,
        580...582, 705...706, 721...729, 737...752, 865...912 => 20,
        641...672 => 18,
        769...864 => return contiguous(8192, 7, 4),
        1185...2368 => return contiguous(8192, 13, 4),
        3073...4096 => return contiguous(8192, 8, 4),
        6145...8192 => return contiguous(8192, 3, 4),
        else => return serial,
    };
    return contiguous(8192, count, 3);
}

// Modes 5–9 interleave 64-wide tiles between parts. Modes 6–9 use three accumulators per part.
fn bottleneck(m: usize, k: usize) Plan {
    if (m <= 16) {
        if (k == 8192) return contiguous(8192, if (m == 1) 43 else 9, 3);
        if (m >= 4) return contiguous(2048, 9, 3);
        return serial;
    }
    if (m <= 32) return .{ 12, 8 };
    if (m <= 94) return .{ 4, 8 };
    if (m <= 128) return .{ 3, 7 };
    if (k == 8192) return switch (m) {
        129...288, 321...527, 577 => .{ 4, 5 },
        289...320 => .{ 1, 7 },
        528...576, 578...636 => .{ 1, 8 },
        else => serial,
    };
    return switch (m) {
        129...161 => .{ 4, 5 },
        162...288, 385...388 => .{ 1, 7 },
        289...320 => .{ 1, 8 },
        321...384 => .{ 1, 9 },
        else => serial,
    };
}

fn delta(m: usize) Plan {
    return switch (m) {
        17...31 => .{ 8, 7 },
        32...48, 65...114 => .{ 16, 6 },
        49...64 => .{ 16, 8 },
        115...120, 129, 145...245 => .{ 8, 8 },
        121...128, 130...144 => .{ 8, 6 },
        246...443 => .{ 4, 7 },
        444...1120 => .{ 1, 6 },
        1121...2235, 2241...2279, 2337...2368, 5793...6144, 6529...7872 => .{ 1, 7 },
        2236...2240, 2280...2336, 2369...2688 => contiguous(2048, 13, 4),
        2689...2816, 3361...3840, 4609...4864, 4897...5120 => contiguous(2048, 6, 4),
        2817...3360, 3841...4608, 4865...4896 => contiguous(2048, 5, 4),
        else => serial,
    };
}

fn sharedGate(m: usize) Plan {
    if (m > 1 and m < 55 and m % 2 == 1) return .{ 14, 12 };
    // cuBLASLt GEMV custom options 11 and 13 reduce 16 independent lanes in ascending order.
    if (m >= 1266 and m % 2 == 0 and m % 8 != 0 and (m < 3050 or m > 3072)) {
        const chunk: u32 = switch (m) {
            1298...1535, 1730...1919, 2162...2447, 2594...2831, 3026...3049 => 512,
            else => 256,
        };
        return .{ chunk, 13 };
    }
    if (m < 1024 or (m % 2 == 1 and switch (m) {
        1201...1247, 1345...1391, 1441...1535, 1585...1669 => true,
        else => false,
    })) return .{ 32, 10 };
    return .{ 16, 10 };
}

pub fn split(m: usize, n: usize, k: usize) Plan {
    if (m == 0 or m > 8192) return serial;
    if (n == 4 and k == 8192) return inject(m);
    if (m == 1 and k == 2048) return if (n >= 1024) .{ 16, 10 } else .{ 32, 10 };
    if (m == 1 and n == 2048 and k == 4096) return .{ 16, 10 };
    if (n == 256 and (k == 2048 or k == 8192)) return bottleneck(m, k);
    if (n == 2048 and k == 4096) return switch (m) {
        17, 29 => .{ 1, 8 },
        18...28, 30...32 => .{ 1, 7 },
        33...64 => contiguous(4096, 8, 4),
        65...96 => contiguous(4096, 5, 4),
        else => serial,
    };
    if (k != 2048) return serial;
    return switch (n) {
        1 => sharedGate(m),
        32 => delta(m),
        512 => switch (m) {
            2...16 => contiguous(2048, 9, 3),
            17...64 => .{ 1, 6 },
            65...178, 257...259 => .{ 1, 7 },
            else => serial,
        },
        640 => switch (m) {
            2...12 => contiguous(2048, 9, 3),
            17...32 => .{ 1, 6 },
            33...38 => .{ 1, 8 },
            39...192, 241...256 => .{ 1, 7 },
            else => serial,
        },
        2048 => switch (m) {
            17...27, 33...64 => .{ 1, 7 },
            28...32 => .{ 1, 8 },
            else => serial,
        },
        4096 => if (m >= 17 and m <= 32) contiguous(2048, 8, 4) else serial,
        else => serial,
    };
}

// Joint schema head uses the first cuBLASLt heuristic with FP32 compute and the same 32 MiB workspace.
pub fn head(m: usize, n: usize, k: usize) Plan {
    if (m == 0 or m > 8192) return serial;
    if (n == 1 and k == 1024) {
        if (m > 1 and m < 55 and m % 2 == 1) return .{ 14, 12 };
        return if (m < 2048) .{ 32, 10 } else .{ 16, 10 };
    }
    if (n == 4096 and k == 1024) return switch (m) {
        1 => .{ 16, 10 },
        17...32 => contiguous(1024, 8, 4),
        else => serial,
    };
    if (n != 1024) return serial;
    return switch (k) {
        1024 => switch (m) {
            1 => .{ 32, 10 },
            17...64, 81...93 => .{ 1, 7 },
            else => serial,
        },
        2048 => switch (m) {
            1 => .{ 16, 10 },
            17...19, 65...80 => .{ 1, 7 },
            20...32 => .{ 1, 6 },
            33...64 => .{ 1, 8 },
            else => serial,
        },
        4096 => switch (m) {
            1 => .{ 16, 10 },
            2...5 => contiguous(4096, 9, 3),
            17...32 => .{ 1, 6 },
            33...41, 60...65 => .{ 1, 8 },
            42...59, 66...115, 129...160 => .{ 1, 7 },
            else => serial,
        },
        else => serial,
    };
}

test "Clef-2 GB10 projections select a reduction by full record shape" {
    const t = @import("std").testing;
    try t.expectEqual(Plan{ 704, 3 }, split(300, 4, 8192));
    try t.expectEqual(Plan{ 448, 3 }, split(313, 4, 8192));
    try t.expectEqual(Plan{ 1, 7 }, split(300, 256, 8192));
    try t.expectEqual(Plan{ 4, 5 }, split(330, 256, 8192));
    try t.expectEqual(Plan{ 4, 7 }, split(300, 32, 2048));
    try t.expectEqual(Plan{ 256, 13 }, split(1690, 1, 2048));
    try t.expectEqual(Plan{ 512, 13 }, split(1730, 1, 2048));
    try t.expectEqual(Plan{ 16, 10 }, split(2048, 1, 2048));
    try t.expectEqual(Plan{ 16, 10 }, split(2049, 1, 2048));
    try t.expectEqual(Plan{ 256, 13 }, split(2050, 1, 2048));
    try t.expectEqual(Plan{ 16, 10 }, split(2051, 1, 2048));
    try t.expectEqual(Plan{ 16, 10 }, split(8192, 1, 2048));
    try t.expectEqual(Plan{ 128, 4 }, head(24, 4096, 1024));
    try t.expectEqual(Plan{ 512, 3 }, head(3, 1024, 4096));
}

test "Clef-2 split schedules terminate and cover complete 16-element groups" {
    const t = @import("std").testing;
    for (1..8193) |m| {
        for ([_]Plan{ split(m, 4, 8192), split(m, 256, 8192), split(m, 256, 2048), split(m, 32, 2048), split(m, 1, 2048), head(m, 1024, 1024), head(m, 1024, 4096) }) |plan| {
            const size, const mode = plan;
            switch (mode) {
                0 => try t.expectEqual(0, size),
                1...4 => try t.expect(size != 0 and size % 64 == 0),
                5...9 => try t.expect(size != 0),
                10, 11 => try t.expect(size == 16 or size == 32),
                12 => try t.expect(size != 0 and size <= 32),
                13 => try t.expect(size == 256 or size == 512),
                else => return error.UnknownClefReduction,
            }
        }
    }
}
