//! TF_METAL_IDLE_RESIDENCY_HOLD: its registry row and the startup gate every serving entry point shares.
const std = @import("std");
const environment = @import("environment.zig");
const Rule = environment.Rule;

pub const name = "TF_METAL_IDLE_RESIDENCY_HOLD";

pub const rules = [_]Rule{
    .{ .name = "TF_METAL_IDLE_RESIDENCY_HOLD", .scope = .metal, .kind = .u32, .min = 1, .max = 600_000, .zero_ok = true, .blank_default = false, .forms = "0 (default, off) or a Metal weight hold window in whole milliseconds from 1 to 600000; nonzero is refused until live serving is wired" },
};

/// Null when off (unset or "0"), else the hold window in milliseconds; blank, other text or out of range is malformed.
pub fn window(raw: ?[]const u8) error{InvalidEnvironment}!?u32 {
    const n = (try environment.parse(name, raw)) orelse return null;
    return if (n == 0) null else @intCast(n);
}

pub const malformed = name ++ ": expected 0 or whole milliseconds from 1 to 600000";
pub const unwired = name ++ ": the idle residency hold is not wired into live Metal serving yet, so this build " ++
    "refuses it; unset it or set 0";
pub const non_metal = name ++ ": it holds Metal weight residency only, so this non-Metal entry point refuses it; " ++
    "unset it or set 0";

pub const Boundary = enum { metal_serving, non_metal };

/// An entry point's verdict before any model or device work: null keeps the default path, untouched.
pub fn refusal(raw: ?[]const u8, at: Boundary) ?[]const u8 {
    _ = (window(raw) catch return malformed) orelse return null;
    return switch (at) {
        .metal_serving => unwired,
        .non_metal => non_metal,
    };
}
