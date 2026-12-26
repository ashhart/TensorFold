//! Every byte's value as a table built when a suite is compiled, for references that decode whole matrices.
const Exact = @import("exact.zig").Exact;
const codes = @import("codes.zig");

pub const singles = Values(f32);
pub const doubles = Values(f64);

/// Each stored byte's 256 values as T: fp32 already holds all of them, a scale byte's 2^-127 included.
fn Values(comptime T: type) type {
    return struct {
        pub const e4m3 = every(codes.e4m3);
        pub const e2m1 = every(codes.e2m1);
        pub const ue8m0 = every(codes.ue8m0);

        fn every(comptime decode: fn (u8) Exact) [256]T {
            @setEvalBranchQuota(100_000);
            var values: [256]T = undefined;
            for (&values, 0..) |*v, i| {
                const stored = decode(@intCast(i));
                v.* = if (T == f32) stored.toF32() else stored.toF64();
            }
            return values;
        }
    };
}
