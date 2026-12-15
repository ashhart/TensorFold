//! TF_CUDA_EP_SHARED_OVERLAP: its registry row and the startup gate both CUDA entry points share.
const std = @import("std");
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_CUDA_EP_SHARED_OVERLAP", .scope = .cuda, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 is refused until the shared-expert overlap's live wiring is device-qualified)" },
};

pub const Mode = enum { off, on };

/// Unset or "0" is off, "1" is on; anything else, blank included, is malformed (the registry row's own reading).
pub fn mode(raw: ?[]const u8) error{InvalidEnvironment}!Mode {
    const text = raw orelse return .off;
    if (std.mem.eql(u8, text, "0")) return .off;
    if (std.mem.eql(u8, text, "1")) return .on;
    return error.InvalidEnvironment;
}

pub const unwired = "TF_CUDA_EP_SHARED_OVERLAP=1: the shared-expert overlap's live multi-GPU graph capture awaits " ++
    "device qualification, so this build refuses it; unset it or set 0";
pub const malformed = "TF_CUDA_EP_SHARED_OVERLAP: expected 0 or 1";

/// Each CUDA entry point's verdict before any device or checkpoint work: null keeps the default path.
pub fn refusal(raw: ?[]const u8) ?[]const u8 {
    return switch (mode(raw) catch return malformed) {
        .off => null,
        .on => unwired,
    };
}
