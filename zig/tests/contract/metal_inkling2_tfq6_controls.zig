const std = @import("std");
const source = @import("kernel_sources").inkling2_tfq6;
pub const Control = enum {
    production,
    swap,
    calibration,
    rounding,
    up_rounding,
    nan_zero,
    mutate_input,
    tail,
    row_tile,
    pub fn name(c: Control) []const u8 {
        return switch (c) {
            .production => "metal inkling2 tfq6 tf_ink2_tfq6_gu_softcap_a8",
            .swap => "control: inkling2 tfq6 gate/up swapped",
            .calibration => "control: inkling2 tfq6 calibration omitted",
            .rounding => "control: inkling2 tfq6 gate BF16 node omitted",
            .up_rounding => "control: inkling2 tfq6 up BF16 node omitted",
            .nan_zero => "control: inkling2 tfq6 NaN zeroed",
            .mutate_input => "control: inkling2 tfq6 input mutated",
            .tail => "control: inkling2 tfq6 output block dropped",
            .row_tile => "control: inkling2 tfq6 16th tile row dropped",
        };
    }
    pub fn gate(c: Control) ?@import("contract").gates.Gate {
        return switch (c) {
            .production => null,
            .nan_zero => .nonfinite,
            .mutate_input => .repeat,
            else => .shapes,
        };
    }
};
pub fn text(a: std.mem.Allocator, control: Control) ![]u8 {
    const change: [2][]const u8 = switch (control) {
        .production => return a.dupe(u8, source),
        .swap => .{ "const float gate = float(bfloat(g));", "const float gate = float(bfloat(u));" },
        .calibration => .{ "gv *= float4(float(svp[lane])", "gv *= 0.0f * float4(float(svp[lane])" },
        .rounding => .{ "const float gate = float(bfloat(g));", "const float gate = g;" },
        .up_rounding => .{ "const float up = float(bfloat(u));", "const float up = u;" },
        .nan_zero => .{ "const float gate = float(bfloat(g));", "if (!isfinite(g) || !isfinite(u)) return 0.0f; const float gate = float(bfloat(g));" },
        .mutate_input => .{ "constant Tfq6MoeParams& P = G.p;", "if (gid.x == 0u && gid.y == 0u && tid == 0u) const_cast<device uint*>(W)[0] ^= 1u; constant Tfq6MoeParams& P = G.p;" },
        .tail => .{ "if (r0 >= P.n) return;\n    Tfq6MoeTile tl = tiles[gid.x];", "if (r0 + 128u >= P.n) return;\n    Tfq6MoeTile tl = tiles[gid.x];" },
        .row_tile => .{ "for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {", "for (uint rl = uint(sg); rl < min(tl.nb, 15u); rl += 8u) {" },
    };
    const offset = std.mem.lastIndexOf(u8, source, change[0]) orelse return error.Tfq6ControlSourceDrift;
    return std.mem.concat(a, u8, &.{ source[0..offset], change[1], source[offset + change[0].len ..] });
}
