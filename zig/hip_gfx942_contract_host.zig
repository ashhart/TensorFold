//! Contract dtype selection refuses unsupported identities instead of defaulting to BF16.
const std = @import("std");
const kit = @import("tests/hip/contract_kit.zig");
const scope = @import("build/hip_audit_scope.zig");
const core = @import("core");
const hip = @import("hip");
test "contract dtype follows native capabilities and refuses unknown targets" {
    try std.testing.expectEqual(kit.Kind.bf16, try kit.actFor("gfx942:sramecc+:xnack-"));
    try std.testing.expectEqual(kit.Kind.f16, try kit.actFor("gfx1030"));
    try std.testing.expectEqual(kit.Kind.bf16, try kit.actFor("gfx1151"));
    try std.testing.expectError(error.UnknownArchitecture, kit.actFor("gfx943"));
    try std.testing.expectError(error.UnknownArchitecture, kit.actFor("gfx942:"));
}

test "default HIP audit plans every measured RDNA row and RED control while gfx942 uses separate compiler-bound records" {
    const t = std.testing;
    const limits = core.contract.limits;
    const records = core.contract.hip_records;
    const measured = scope.arches(.measured);
    try t.expectEqual(@as(usize, 4), measured.len);
    try t.expectEqual(limits.rdna.len, measured.len);
    for (measured, 0..) |arch, i| {
        try t.expectEqualStrings(limits.rdna[i].name, arch);
        try t.expectEqual(i, try hip.caps.resourceIndex(arch, limits.rdna));
    }
    try t.expectEqual(@as(usize, 0), try records.check(t.allocator, &records.records, false));
    try t.expect(records.controls.len > 0);
    for (records.controls) |control|
        try t.expectEqual(@as(usize, 0), try records.controlProblems(t.allocator, control, false));
    const bringup = scope.arches(.bringup);
    try t.expectEqual(measured.len + 1, bringup.len);
    try t.expectEqualStrings("gfx942", bringup[measured.len]);
    try t.expectError(error.UnqualifiedArchitecture, hip.caps.resourceIndex(bringup[measured.len], limits.rdna));
    const cdna = records.gfx942;
    try cdna.validate();
    try t.expectEqual(@as(usize, 0), try hip.caps.resourceIndex(bringup[measured.len], [_]cdna.Architecture{cdna.architecture}));
}
