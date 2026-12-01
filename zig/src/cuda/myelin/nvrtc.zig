//! Dynamic NVRTC runtime JIT compiler for Cross-Vendor CUDA Myelin (zero link-time CUDA dependency).
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const Allocator = std.mem.Allocator;

pub const Result = c_int;
pub const Program = ?*opaque {};
pub const success: Result = 0;

pub const Error = error{
    NvrtcUnavailable,
    MissingSymbol,
    CompileFailed,
    OutOfMemory,
    InvalidArch,
};

pub const Api = struct {
    nvrtcVersion: *const fn (*c_int, *c_int) callconv(.c) Result,
    nvrtcCreateProgram: *const fn (*Program, [*:0]const u8, ?[*:0]const u8, c_int, ?[*]const [*:0]const u8, ?[*]const [*:0]const u8) callconv(.c) Result,
    nvrtcDestroyProgram: *const fn (*Program) callconv(.c) Result,
    nvrtcCompileProgram: *const fn (Program, c_int, ?[*]const [*:0]const u8) callconv(.c) Result,
    nvrtcGetProgramLogSize: *const fn (Program, *usize) callconv(.c) Result,
    nvrtcGetProgramLog: *const fn (Program, [*]u8) callconv(.c) Result,
    nvrtcGetPTXSize: *const fn (Program, *usize) callconv(.c) Result,
    nvrtcGetPTX: *const fn (Program, [*]u8) callconv(.c) Result,
};

/// IEEE subnormals, division and square root: the byte check's inputs never reach the cases fast math changes.
pub const ieee_options = [_][*:0]const u8{ "--std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" };

pub const Nvrtc = struct {
    lib: platform.DynLib,
    api: Api,
    major: c_int = 0,
    minor: c_int = 0,

    pub fn open() Error!Nvrtc {
        const candidates: []const []const u8 = switch (builtin.os.tag) {
            .windows => &.{ "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_120.dll", "nvrtc64_112_0.dll" },
            .macos => &.{"libnvrtc.dylib"},
            else => &.{
                "libnvrtc.so.13",
                "libnvrtc.so.12",
                "libnvrtc.so",
                "/usr/local/cuda/lib64/libnvrtc.so.13",
                "/usr/local/cuda/lib64/libnvrtc.so.12",
                "/usr/local/cuda/lib64/libnvrtc.so",
            },
        };
        for (candidates) |path| {
            if (openPath(path)) |n| return n else |_| {}
        }
        return error.NvrtcUnavailable;
    }

    pub fn openPath(path: []const u8) Error!Nvrtc {
        var lib = platform.DynLib.open(path) catch return error.NvrtcUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse return error.MissingSymbol;
        }
        var maj: c_int = 0;
        var min: c_int = 0;
        _ = api.nvrtcVersion(&maj, &min);
        return .{ .lib = lib, .api = api, .major = maj, .minor = min };
    }

    pub fn close(self: *Nvrtc) void {
        self.lib.close();
    }

    /// Compiles CUDA C++ source to null-terminated PTX targeting `compute_{sm}` (e.g. 120 for RTX 5090).
    pub fn compileToPtx(
        self: *const Nvrtc,
        a: Allocator,
        source: []const u8,
        sm: u32,
        log_buf: []u8,
        log_len: *usize,
    ) Error![:0]u8 {
        log_len.* = 0;
        if (sm < 70 or sm > 200) return error.InvalidArch;
        const src_z = a.allocSentinel(u8, source.len, 0) catch return error.OutOfMemory;
        defer a.free(src_z);
        @memcpy(src_z, source);

        var prog: Program = null;
        if (self.api.nvrtcCreateProgram(&prog, src_z.ptr, "myelin_cand.cu", 0, null, null) != success) {
            return error.CompileFailed;
        }
        defer _ = self.api.nvrtcDestroyProgram(&prog);

        var arch_buf: [48]u8 = undefined;
        const arch_slice = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}", .{sm}) catch return error.InvalidArch;
        arch_buf[arch_slice.len] = 0;
        const arch_opt: [:0]const u8 = arch_buf[0..arch_slice.len :0];
        const opts = [_][*:0]const u8{arch_opt.ptr} ++ ieee_options;
        const rc = self.api.nvrtcCompileProgram(prog, opts.len, &opts);
        self.captureLog(prog, log_buf, log_len);
        if (rc != success) return error.CompileFailed;

        var ptx_size: usize = 0;
        if (self.api.nvrtcGetPTXSize(prog, &ptx_size) != success or ptx_size == 0) return error.CompileFailed;
        const buf = a.allocSentinel(u8, ptx_size, 0) catch return error.OutOfMemory;
        errdefer a.free(buf);
        if (self.api.nvrtcGetPTX(prog, buf.ptr) != success) return error.CompileFailed;
        return buf;
    }

    fn captureLog(self: *const Nvrtc, prog: Program, out: []u8, out_len: *usize) void {
        var sz: usize = 0;
        if (self.api.nvrtcGetProgramLogSize(prog, &sz) != success or sz <= 1 or out.len == 0) return;
        const n = @min(sz, out.len);
        if (sz <= out.len) {
            if (self.api.nvrtcGetProgramLog(prog, out.ptr) == success) {
                out_len.* = std.mem.indexOfScalar(u8, out[0..n], 0) orelse n;
            }
        } else {
            // Allocate temporary exact buffer to read full log, then truncate cleanly into caller slice.
            var tmp: [4096]u8 = undefined;
            if (sz <= tmp.len and self.api.nvrtcGetProgramLog(prog, &tmp) == success) {
                const actual = std.mem.indexOfScalar(u8, tmp[0..sz], 0) orelse sz;
                const copy_n = @min(actual, out.len);
                @memcpy(out[0..copy_n], tmp[0..copy_n]);
                out_len.* = copy_n;
            }
        }
    }
};

test "nvrtc mock compiles CUDA source to PTX and captures error logs fail-closed" {
    const Mock = struct {
        var fail: bool = false;
        fn ver(ma: *c_int, mi: *c_int) callconv(.c) Result {
            ma.* = 13;
            mi.* = 0;
            return success;
        }
        fn create(p: *Program, _: [*:0]const u8, _: ?[*:0]const u8, _: c_int, _: ?[*]const [*:0]const u8, _: ?[*]const [*:0]const u8) callconv(.c) Result {
            p.* = @ptrFromInt(0x10);
            return success;
        }
        fn destroy(_: *Program) callconv(.c) Result {
            return success;
        }
        fn compile(_: Program, _: c_int, _: ?[*]const [*:0]const u8) callconv(.c) Result {
            return if (fail) 6 else success;
        }
        fn logSz(_: Program, sz: *usize) callconv(.c) Result {
            sz.* = if (fail) 17 else 1;
            return success;
        }
        fn logGet(_: Program, dst: [*]u8) callconv(.c) Result {
            if (fail) @memcpy(dst[0..17], "syntax error: ;!\x00") else dst[0] = 0;
            return success;
        }
        fn ptxSz(_: Program, sz: *usize) callconv(.c) Result {
            sz.* = 12;
            return success;
        }
        fn ptxGet(_: Program, dst: [*]u8) callconv(.c) Result {
            @memcpy(dst[0..12], ".version 8\n\x00");
            return success;
        }
    };
    const nv: Nvrtc = .{
        .lib = undefined,
        .api = .{
            .nvrtcVersion = Mock.ver,
            .nvrtcCreateProgram = Mock.create,
            .nvrtcDestroyProgram = Mock.destroy,
            .nvrtcCompileProgram = Mock.compile,
            .nvrtcGetProgramLogSize = Mock.logSz,
            .nvrtcGetProgramLog = Mock.logGet,
            .nvrtcGetPTXSize = Mock.ptxSz,
            .nvrtcGetPTX = Mock.ptxGet,
        },
        .major = 13,
        .minor = 0,
    };
    var log: [128]u8 = undefined;
    var log_len: usize = 0;
    Mock.fail = false;
    const ptx = try nv.compileToPtx(std.testing.allocator, "extern \"C\" __global__ void k() {}", 120, &log, &log_len);
    defer std.testing.allocator.free(ptx);
    try std.testing.expect(std.mem.startsWith(u8, ptx, ".version 8"));

    Mock.fail = true;
    try std.testing.expectError(error.CompileFailed, nv.compileToPtx(std.testing.allocator, "bad", 120, &log, &log_len));
    try std.testing.expectEqualStrings("syntax error: ;!", log[0..log_len]);
}

test "nvrtc compiles a candidate with IEEE subnormals, division and square root, never fast math" {
    const Rec = struct {
        var seen: [8][]const u8 = undefined;
        var count: usize = 0;
        fn ver(ma: *c_int, mi: *c_int) callconv(.c) Result {
            ma.* = 13;
            mi.* = 0;
            return success;
        }
        fn create(p: *Program, _: [*:0]const u8, _: ?[*:0]const u8, _: c_int, _: ?[*]const [*:0]const u8, _: ?[*]const [*:0]const u8) callconv(.c) Result {
            p.* = @ptrFromInt(0x10);
            return success;
        }
        fn destroy(_: *Program) callconv(.c) Result {
            return success;
        }
        fn compile(_: Program, n: c_int, opts: ?[*]const [*:0]const u8) callconv(.c) Result {
            count = @intCast(n);
            for (0..count) |i| seen[i] = std.mem.span(opts.?[i]);
            return success;
        }
        fn logSz(_: Program, sz: *usize) callconv(.c) Result {
            sz.* = 1;
            return success;
        }
        fn logGet(_: Program, dst: [*]u8) callconv(.c) Result {
            dst[0] = 0;
            return success;
        }
        fn ptxSz(_: Program, sz: *usize) callconv(.c) Result {
            sz.* = 2;
            return success;
        }
        fn ptxGet(_: Program, dst: [*]u8) callconv(.c) Result {
            dst[0] = '.';
            dst[1] = 0;
            return success;
        }
    };
    const nv: Nvrtc = .{ .lib = undefined, .api = .{ .nvrtcVersion = Rec.ver, .nvrtcCreateProgram = Rec.create, .nvrtcDestroyProgram = Rec.destroy, .nvrtcCompileProgram = Rec.compile, .nvrtcGetProgramLogSize = Rec.logSz, .nvrtcGetProgramLog = Rec.logGet, .nvrtcGetPTXSize = Rec.ptxSz, .nvrtcGetPTX = Rec.ptxGet } };
    var log: [8]u8 = undefined;
    var log_len: usize = 0;
    const ptx = try nv.compileToPtx(std.testing.allocator, "extern \"C\" __global__ void k() {}", 121, &log, &log_len);
    defer std.testing.allocator.free(ptx);
    const opts = Rec.seen[0..Rec.count];
    try std.testing.expectEqualStrings("--gpu-architecture=compute_121", opts[0]);
    for ([_][]const u8{ "--ftz=false", "--prec-div=true", "--prec-sqrt=true" }) |want| {
        for (opts) |o| {
            if (std.mem.eql(u8, o, want)) break;
        } else return error.MissingIeeeOption;
    }
    for (opts) |o| for ([_][]const u8{ "--use_fast_math", "-use_fast_math", "--ftz=true", "--prec-div=false", "--prec-sqrt=false" }) |bad| {
        try std.testing.expect(!std.mem.eql(u8, o, bad));
    };
}
