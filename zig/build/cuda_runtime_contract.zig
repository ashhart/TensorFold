//! Pure catalog availability rules shared by CUDA runtime construction and its host tests.
const std = @import("std");

pub const SelectionError = error{ BadCatalogIndex, MissingRequiredImage, UnknownKernel };

/// The shared runtime advertises kernels only when every catalog image is present.
pub fn complete(present: []const bool, catalog_len: usize) bool {
    if (present.len != catalog_len) return false;
    for (present) |image| if (!image) return false;
    return true;
}

/// A fixed gate may use a partial catalog, but every selected image must exist when requested.
pub fn selected(present: []const bool, names: []const []const u8, required: []const []const u8, requested: bool) SelectionError!bool {
    if (present.len != names.len) return error.BadCatalogIndex;
    if (!requested) return false;
    for (required) |name| {
        var found = false;
        for (names, present) |candidate, image| if (std.mem.eql(u8, candidate, name)) {
            found = true;
            if (!image) return error.MissingRequiredImage;
            break;
        };
        if (!found) return error.UnknownKernel;
    }
    return true;
}

test "shared CUDA availability requires the complete catalog" {
    try std.testing.expect(!complete(&.{ true, false, true }, 3));
    try std.testing.expect(!complete(&.{ true, true }, 3));
    try std.testing.expect(complete(&.{ true, true, true }, 3));
}

test "selected CUDA runtime checks every required image and remains host-only when unrequested" {
    const names = [_][]const u8{ "qwen4_projection", "qwen4_gdn", "unrelated" };
    const required = [_][]const u8{ "qwen4_projection", "qwen4_gdn" };
    try std.testing.expectError(error.MissingRequiredImage, selected(&.{ true, false, true }, &names, &required, true));
    try std.testing.expectError(error.BadCatalogIndex, selected(&.{ true, true }, &names, &required, true));
    try std.testing.expectError(error.UnknownKernel, selected(&.{ true, true, true }, &names, &.{"missing"}, true));
    try std.testing.expect(!(try selected(&.{ false, false, false }, &names, &required, false)));
    try std.testing.expect(try selected(&.{ true, true, false }, &names, &required, true));
}
