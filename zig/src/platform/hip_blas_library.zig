//! Windows HIP SDK BLAS discovery and the export tables shared with the HIP callers.
const std = @import("std");

const P = ?*anyopaque;
const C = ?*const anyopaque;
pub const Algo = extern struct { data: [16]u8, max_workspace: usize };
pub const Result = extern struct { algo: Algo, workspace: usize, state: c_int, waves: f32, reserved: [4]c_int };

pub fn Rocblas(comptime Stream: type) type {
    return struct {
        rocblas_create_handle: *const fn (*P) callconv(.c) c_int,
        rocblas_destroy_handle: *const fn (P) callconv(.c) c_int,
        rocblas_set_stream: *const fn (P, Stream) callconv(.c) c_int,
        rocblas_gemm_ex: *const fn (P, c_int, c_int, c_int, c_int, c_int, C, C, c_int, c_int, C, c_int, c_int, C, C, c_int, c_int, P, c_int, c_int, c_int, c_int, i32, u32) callconv(.c) c_int,
        rocblas_gemm_strided_batched_ex: *const fn (P, c_int, c_int, c_int, c_int, c_int, C, C, c_int, c_int, i64, C, c_int, c_int, i64, C, C, c_int, c_int, i64, P, c_int, c_int, i64, c_int, c_int, c_int, i32, u32) callconv(.c) c_int,
    };
}

pub fn Hipblaslt(comptime Stream: type) type {
    return struct {
        hipblasLtCreate: *const fn (*P) callconv(.c) c_int,
        hipblasLtDestroy: *const fn (P) callconv(.c) c_int,
        hipblasLtMatmulDescCreate: *const fn (*P, c_int, c_int) callconv(.c) c_int,
        hipblasLtMatmulDescDestroy: *const fn (P) callconv(.c) c_int,
        hipblasLtMatmulDescSetAttribute: *const fn (P, c_int, C, usize) callconv(.c) c_int,
        hipblasLtMatrixLayoutCreate: *const fn (*P, c_int, u64, u64, i64) callconv(.c) c_int,
        hipblasLtMatrixLayoutDestroy: *const fn (P) callconv(.c) c_int,
        hipblasLtMatrixLayoutSetAttribute: *const fn (P, c_int, C, usize) callconv(.c) c_int,
        hipblasLtMatmulPreferenceCreate: *const fn (*P) callconv(.c) c_int,
        hipblasLtMatmulPreferenceDestroy: *const fn (P) callconv(.c) c_int,
        hipblasLtMatmulAlgoGetHeuristic: *const fn (P, P, P, P, P, P, P, c_int, *Result, *c_int) callconv(.c) c_int,
        hipblasLtMatmul: *const fn (P, P, C, C, P, C, P, C, C, P, P, P, *const Algo, P, usize, Stream) callconv(.c) c_int,
    };
}

pub fn sdkBinPath(buf: []u8, value: []const u8, name: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, value, " \t\r\n");
    const root = if (trimmed.len >= 2 and trimmed[0] == '"' and trimmed[trimmed.len - 1] == '"')
        trimmed[1 .. trimmed.len - 1]
    else
        trimmed;
    if (std.mem.indexOfAny(u8, root, "\"\x00") != null) return null;
    switch (std.fs.path.getWin32PathType(u8, root)) {
        .drive_absolute => {},
        .local_device => if (std.mem.trimEnd(u8, root[4..], "/\\").len == 0) return null,
        .unc_absolute => {
            var parts = std.mem.splitAny(u8, root[2..], "/\\");
            if (parts.first().len == 0 or (parts.next() orelse return null).len == 0) return null;
        },
        else => return null,
    }
    return std.fmt.bufPrint(buf, "{s}\\bin\\{s}", .{ std.mem.trimEnd(u8, root, "/\\"), name }) catch null;
}

const Error = error{ FileNotFound, MissingSymbol };

pub fn Loaded(comptime Lib: type, comptime Api: type) type {
    return struct { lib: Lib, api: Api };
}

fn openPath(comptime Lib: type, comptime Api: type, path: []const u8) Error!Loaded(Lib, Api) {
    var lib = Lib.open(path) catch return error.FileNotFound;
    errdefer lib.close();
    var api: Api = undefined;
    const fields = @typeInfo(Api).@"struct";
    inline for (fields.field_names, fields.field_types) |field, T|
        @field(api, field) = lib.lookup(T, field) orelse return error.MissingSymbol;
    return .{ .lib = lib, .api = api };
}

/// On Windows an ABI mismatch outranks load errors if every candidate fails.
pub fn open(comptime Sys: type, comptime Api: type, names: []const []const u8) Error!Loaded(Sys.DynLib, Api) {
    var failure: Error = error.FileNotFound;
    if (Sys.windows) {
        var buf: [3072]u8 = undefined;
        for (Sys.hipSdkRoots()) |root| {
            const path = sdkBinPath(&buf, root orelse continue, names[0]) orelse continue;
            if (openPath(Sys.DynLib, Api, path)) |loaded| return loaded else |err| {
                if (err == error.MissingSymbol) failure = err;
            }
        }
    }
    for (names) |name| {
        if (openPath(Sys.DynLib, Api, name)) |loaded| return loaded else |err| {
            if (err == error.MissingSymbol) {
                if (!Sys.windows) return err;
                failure = err;
            }
        }
    }
    return failure;
}
