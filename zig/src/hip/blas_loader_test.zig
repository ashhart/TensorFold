const std = @import("std");
const sys = @import("sys");
const libs = sys.optional_libraries;
const Blas = @import("blas.zig").Blas;
const Fixed = @import("blas_fixed.zig").Fixed;
const Runtime = @import("runtime.zig").Runtime;
const abi = @import("abi.zig");
const t = std.testing;
const names = [_][:0]const u8{ "rocblas.dll", "hipblaslt.dll" };
const ids = [_]libs.Id{ .rocblas, .hipblaslt };
const complete = "complete SDK";
const alternate = "alternate SDK";
const incomplete = "incomplete SDK";
const helper = "tf_hip_blas_fixture_helper.dll";
const dimensions = [_]@import("blas_fixed.zig").Dimensions{.{ .n = 32, .k = 16 }};

extern "kernel32" fn GetModuleHandleW(name: [*:0]const u16) callconv(.winapi) ?*anyopaque;

test "Windows SDK bin paths require a fully qualified root" {
    const sdkBinPath = libs.hip_blas.sdkBinPath;
    var buf: [256]u8 = undefined;
    const name = "rocblas.dll";
    for ([_][]const u8{ "C:\\AMD ROCm", "C:\\AMD ROCm\\", "C:\\AMD ROCm//", " \"C:\\AMD ROCm/\\\"\t" }) |root|
        try t.expectEqualStrings("C:\\AMD ROCm\\bin\\rocblas.dll", sdkBinPath(&buf, root, name).?);
    try t.expectEqualStrings("D:\\bin\\rocblas.dll", sdkBinPath(&buf, "D:/", name).?);
    const unc = "\\\\server\\share\\";
    try t.expectEqualStrings(unc ++ "bin\\rocblas.dll", sdkBinPath(&buf, unc, name).?);
    for ([_][]const u8{ "", " ", "\"\"", "relative", "C:sdk", "\\sdk", "\"C:\\sdk", "C:\\sd\x00k" }) |root|
        try t.expect(sdkBinPath(&buf, root, name) == null);
    try t.expect(sdkBinPath(&buf, "\\\\", name) == null);
    try t.expect(sdkBinPath(&buf, "\\\\server\\", name) == null);
    try t.expect(sdkBinPath(&buf, "\\\\?\\", name) == null);
    try t.expect(sdkBinPath(&buf, "\\\\.\\", name) == null);
    try t.expectEqualStrings("\\\\?\\C:\\SDK\\bin\\rocblas.dll", sdkBinPath(&buf, "\\\\?\\C:\\SDK\\", name).?);
    try t.expect(sdkBinPath(buf[0..3], "C:\\sdk", name) == null);
}

test "POSIX BLAS lookup stops at the first loadable soname when an export is missing" {
    const Posix = struct {
        pub const windows = false;
        pub const DynLib = struct {
            var opened: usize = 0;
            var closed: usize = 0;

            pub fn open(name: []const u8) !@This() {
                opened += 1;
                if (std.mem.eql(u8, name, "missing.so")) return error.FileNotFound;
                if (!std.mem.eql(u8, name, "incomplete.so")) return error.UnexpectedCandidate;
                return .{};
            }

            pub fn lookup(_: *@This(), comptime T: type, _: [:0]const u8) ?T {
                return null;
            }

            pub fn close(_: *@This()) void {
                closed += 1;
            }
        };
    };
    const Api = struct { required: *const fn () callconv(.c) void };
    const candidates = &.{ "missing.so", "incomplete.so", "unused.so" };
    try t.expectError(error.MissingSymbol, libs.hip_blas.open(Posix, Api, candidates));
    try t.expectEqual(@as(usize, 2), Posix.DynLib.opened);
    try t.expectEqual(@as(usize, 1), Posix.DynLib.closed);
}

fn checkFixtureIsolation() !void {
    if (comptime !sys.windows) return error.SkipZigTest;
    if (sys.getenv("PATH")) |path| try t.expectEqualStrings("", path);
    for (names) |name| {
        if (sys.DynLib.open(name)) |opened| {
            var lib = opened;
            lib.close();
            return error.SkipZigTest; // A system-wide copy can supersede the bare-name negative control.
        } else |err| try t.expectEqual(error.FileNotFound, err);
    }
}

fn fixtureRoots(hip: []const u8, rocm: []const u8) !void {
    const cwd = try std.process.currentPathAlloc(t.io, t.allocator);
    defer t.allocator.free(cwd);
    for ([_][:0]const u8{ "HIP_PATH", "ROCM_PATH" }, [_][]const u8{ hip, rocm }) |key, root| {
        const value = if (root.len == 0)
            try t.allocator.dupeSentinel(u8, "", 0)
        else
            try std.fmt.allocPrintSentinel(t.allocator, "\"{s}\\{s}/\"", .{ cwd, root }, 0);
        defer t.allocator.free(value);
        try t.expectEqual(@as(c_int, 0), sys.env.setenv(key, value, 1));
    }
}

fn clearRoots() void {
    _ = sys.env.unsetenv("HIP_PATH");
    _ = sys.env.unsetenv("ROCM_PATH");
}

fn synchronize(_: abi.Stream) callconv(.c) abi.Result {
    return 0;
}

fn fixtureRuntime() Runtime {
    var runtime: Runtime = undefined;
    runtime.api.hipStreamSynchronize = synchronize;
    return runtime;
}

fn expectRocblas(root: []const u8, rejected: ?[]const u8) !void {
    {
        const runtime = fixtureRuntime();
        var blas = try Blas.open(.{ .r = &runtime, .handle = null });
        defer blas.close();
        try expectSelection(root, names[0], rejected);
    }
    try expectUnloaded(root);
}

fn expectHipblaslt(root: []const u8, rejected: ?[]const u8) !void {
    {
        const runtime = fixtureRuntime();
        var fixed = try Fixed.open(.{ .r = &runtime, .handle = null }, &dimensions);
        defer fixed.close();
        try expectSelection(root, names[1], rejected);
    }
    try expectUnloaded(root);
}

fn expectDiagnostics(root: []const u8, rejected: ?[]const u8) !void {
    for (ids, names) |id, name| {
        {
            var lib = libs.open(libs.spec(id), t.allocator, sys, null) orelse return error.FixtureNotFound;
            defer lib.close();
            try expectSelection(root, name, rejected);
        }
        try expectUnloaded(root);
    }
}

fn expectModule(root: []const u8, name: []const u8, loaded: bool) !void {
    const cwd = try std.process.currentPathAlloc(t.io, t.allocator);
    defer t.allocator.free(cwd);
    const path = try std.fs.path.join(t.allocator, &.{ cwd, root, "bin", name });
    defer t.allocator.free(path);
    const wide = try std.unicode.wtf8ToWtf16LeAllocZ(t.allocator, path);
    defer t.allocator.free(wide);
    try t.expectEqual(loaded, GetModuleHandleW(wide.ptr) != null);
}

fn expectUnloaded(root: []const u8) !void {
    for (names ++ [_][:0]const u8{helper}) |name| try expectModule(root, name, false);
}

fn expectSelection(root: []const u8, name: []const u8, rejected: ?[]const u8) !void {
    try expectModule(root, name, true);
    try expectModule(root, helper, true);
    if (rejected) |other| try expectUnloaded(other);
}

test "Windows BLAS fixture: SDK bin rocBLAS with a sibling DLL and empty PATH" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots(complete, "");
    try expectRocblas(complete, null);
}

test "Windows BLAS fixture: SDK bin hipBLASLt with a sibling DLL and empty PATH" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots("missing SDK", complete);
    try expectHipblaslt(complete, null);
}

test "Windows BLAS fixture: SDK bin optional-library discovery with empty PATH" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots("", complete);
    try expectDiagnostics(complete, null);
}

test "Windows BLAS fixture: incomplete first SDK falls back and releases its DLLs" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots(incomplete, complete);
    try expectRocblas(complete, incomplete);
    try expectHipblaslt(complete, incomplete);
    try expectDiagnostics(complete, incomplete);
}

test "Windows BLAS fixture: HIP_PATH takes precedence over another complete ROCM_PATH SDK" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots(alternate, "");
    try expectRocblas(alternate, null);
    try expectHipblaslt(alternate, null);
    try fixtureRoots(complete, alternate);
    try expectRocblas(complete, alternate);
    try expectHipblaslt(complete, alternate);
    try expectDiagnostics(complete, alternate);
}

test "Windows BLAS fixture: only incomplete DLLs produce a symbol failure and unload" {
    if (comptime !sys.windows) return error.SkipZigTest;
    try checkFixtureIsolation();
    defer clearRoots();
    try fixtureRoots(incomplete, "missing SDK");
    const runtime = fixtureRuntime();
    const stream: @import("stream.zig").Stream = .{ .r = &runtime, .handle = null };
    try t.expectError(error.MissingSymbol, Blas.open(stream));
    try expectUnloaded(incomplete);
    try t.expectError(error.MissingSymbol, Fixed.open(stream, &dimensions));
    try expectUnloaded(incomplete);
    for (ids) |id| try t.expect(!libs.found(libs.spec(id), t.allocator, sys, null));
    try expectUnloaded(incomplete);
}
