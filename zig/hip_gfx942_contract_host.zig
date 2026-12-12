//! Contract dtype selection refuses unsupported identities instead of defaulting to BF16.
const std = @import("std");
const kit = @import("tests/hip/contract_kit.zig");
test "contract dtype follows native capabilities and refuses unknown targets" {
    try std.testing.expectEqual(kit.Kind.f16, try kit.actFor("gfx942:sramecc+:xnack-"));
    try std.testing.expectEqual(kit.Kind.f16, try kit.actFor("gfx1030"));
    try std.testing.expectEqual(kit.Kind.bf16, try kit.actFor("gfx1151"));
    try std.testing.expectError(error.UnknownArchitecture, kit.actFor("gfx943"));
    try std.testing.expectError(error.UnknownArchitecture, kit.actFor("gfx942:"));
}
