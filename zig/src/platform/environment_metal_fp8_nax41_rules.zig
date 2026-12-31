//! TF_METAL_FP8_NAX41: Ling, Dory and Inkling 2 load their Metal 4.1 FP8 `*_nax41` pipelines only when it is 1.
const std = @import("std");
const environment = @import("environment.zig");
const Rule = environment.Rule;

pub const name = "TF_METAL_FP8_NAX41";

pub const rules = [_]Rule{
    .{ .name = "TF_METAL_FP8_NAX41", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps the v1.5.1 Metal 4 FP8 kernels; 1 loads the Metal 4.1 native FP8 tensor-unit kernels for Ling FP8 MoE, the Dory FP8 head and Inkling 2 EXL3 FP8, which have no on-device bit-equality receipt yet)" },
};

/// False when unset or exactly 0, true only for exactly 1; blank or any other text is `error.InvalidEnvironment`.
pub fn enabled(raw: ?[]const u8) environment.Error!bool {
    return environment.value(bool, name, raw, false);
}

/// The process setting, read where each family loads its pipelines; a malformed value is logged by name and refused.
pub fn read() environment.Error!bool {
    return enabled(environment.rawText(name));
}

test "TF_METAL_FP8_NAX41 is off unless exactly 1, and blank or other text is refused" {
    const t = std.testing;
    try t.expect(!try enabled(null));
    try t.expect(!try enabled("0"));
    try t.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "true", "on", "yes", "2", " 1", "1 ", "01", "0x1", "-1" }) |bad|
        try t.expectError(error.InvalidEnvironment, enabled(bad));
    const r = environment.rule(name);
    try t.expectEqual(environment.Scope.metal, r.scope);
    try t.expect(std.mem.indexOf(u8, r.forms, "default 0") != null);
}
