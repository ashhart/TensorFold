//! Explicit residency policy shared by load validation and host controls.
const std = @import("std");

pub fn flag(text: ?[]const u8) error{BadResidency}!bool {
    const value = text orelse return true;
    if (std.mem.eql(u8, value, "0")) return false;
    if (std.mem.eql(u8, value, "1")) return true;
    return error.BadResidency;
}

pub const invalid_flag = "GLM_RESIDENCY must be 0 or 1; unset keeps eligible Metal buffers resident by default";

test "residency GLM: the unset default and exact zero and one overrides" {
    try std.testing.expect(try flag(null));
    try std.testing.expect(!try flag("0"));
    try std.testing.expect(try flag("1"));
}

test "residency GLM: every other flag value refuses" {
    for ([_][]const u8{ "", "00", "01", "yes", "true", "2", " 0", "1 " }) |text|
        try std.testing.expectError(error.BadResidency, flag(text));
}

/// GLM_RESIDENCY_REQUEST_ONLY: unset or 0 attached, 1 detached from submissions, 2 detached with serial part probes.
pub const Attach = enum { attached, detached, serial };

pub fn requestOnly(text: ?[]const u8) error{BadResidencyRequest}!Attach {
    const value = text orelse return .attached;
    if (std.mem.eql(u8, value, "0")) return .attached;
    if (std.mem.eql(u8, value, "1")) return .detached;
    if (std.mem.eql(u8, value, "2")) return .serial;
    return error.BadResidencyRequest;
}

pub const invalid_request_only = "GLM_RESIDENCY_REQUEST_ONLY must be 0, 1 or 2; unset keeps every residency part attached to submissions";

/// A held owner's keepalive target for `attach`: detach before the target is built, and probe parts serially for 2.
pub fn publish(attach: Attach, owner: anytype) @TypeOf(owner.target()) {
    if (attach != .attached) owner.detachFromSubmissions();
    var t = owner.target();
    if (attach == .serial) t.serial_sets = owner.sets();
    return t;
}

test "residency GLM request-only: unset and 0 attach, 1 detaches, 2 detaches with serial probes" {
    try std.testing.expectEqual(Attach.attached, try requestOnly(null));
    try std.testing.expectEqual(Attach.attached, try requestOnly("0"));
    try std.testing.expectEqual(Attach.detached, try requestOnly("1"));
    try std.testing.expectEqual(Attach.serial, try requestOnly("2"));
}

test "residency GLM request-only: blank, padded and every other value refuses" {
    for ([_][]const u8{ "", " ", "00", "01", "02", "3", "-1", "yes", "true", "on", " 1", "2 ", "1\n", "\t0" }) |text|
        try std.testing.expectError(error.BadResidencyRequest, requestOnly(text));
}
