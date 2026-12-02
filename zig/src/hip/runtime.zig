//! Complete model-free HIP runtime admission; partial symbol tables never escape.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const abi = @import("abi.zig");
pub const Error = error{
    DriverUnavailable,
    MissingSymbol,
    HipFailed,
    Invalid,
    MappedHostProbeFailed,
    HostMappingUnsupported,
    HostMemoryExhausted,
};

/// Prefer Windows' versioned runtimes because the unversioned driver DLL can carry an older ABI.
const names: []const []const u8 = if (builtin.os.tag == .windows)
    &.{ "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" }
else
    &.{"libamdhip64.so"};

pub const Runtime = struct {
    lib: platform.DynLib,
    api: abi.Api,

    pub fn open() Error!Runtime {
        return openWithCandidates(platform.getenv("TENSORFOLD_HIP"), names);
    }

    pub fn openWithCandidates(override: ?[]const u8, candidates: []const []const u8) Error!Runtime {
        if (override) |path| return openPath(path);
        var failure: Error = error.DriverUnavailable;
        for (candidates) |path| {
            return openPath(path) catch |err| switch (err) {
                error.DriverUnavailable => continue,
                error.MissingSymbol => {
                    failure = err;
                    continue;
                },
                else => return err,
            };
        }
        return failure;
    }

    pub fn openPath(path: []const u8) Error!Runtime {
        var lib = platform.DynLib.open(path) catch return error.DriverUnavailable;
        errdefer lib.close();
        const api = try @import("symbols.zig").resolve(abi.Api, &lib);
        if (builtin.os.tag == .windows and lib.lookup(abi.DeviceProperties, abi.device_properties_symbol) == null)
            return error.MissingSymbol;
        try check(api.hipInit(0));
        return .{ .lib = lib, .api = api };
    }

    /// HIP's name for a failed call's result, for logs (`hipErrorOutOfMemory` ...).
    pub fn errorName(self: *const Runtime, result: abi.Result) []const u8 {
        const name = self.api.hipGetErrorName(result) orelse return "unknown HIP error";
        return std.mem.span(name);
    }

    /// The GPUs this process sees.
    pub fn deviceCount(self: *const Runtime) Error!c_int {
        var n: c_int = 0;
        try check(self.api.hipGetDeviceCount(&n));
        return n;
    }

    pub fn close(self: *Runtime) void {
        self.lib.close();
        self.* = undefined;
    }
};

pub fn check(result: abi.Result) Error!void {
    if (result != 0) return error.HipFailed;
}

test "complete runtime refuses absent library" {
    try std.testing.expectError(error.DriverUnavailable, Runtime.openPath("/nonexistent/hip-runtime.so"));
}

test "default HIP library names in order" {
    const expected = if (builtin.os.tag == .windows)
        &[_][]const u8{ "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" }
    else
        &[_][]const u8{"libamdhip64.so"};
    try std.testing.expectEqual(expected.len, names.len);
    for (expected, names) |want, name| try std.testing.expectEqualStrings(want, name);
}
