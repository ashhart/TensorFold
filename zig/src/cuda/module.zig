//! Loaded GPU code: cubin, fatbin or PTX images, their kernels by symbol name and their device globals.

const std = @import("std");
const abi = @import("abi.zig");
const kernels = @import("kernels.zig");
const Driver = @import("driver.zig").Driver;
const Error = @import("driver.zig").Error;

const c_stdio = struct {
    const FILE = opaque {};
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fseek(stream: *FILE, offset: c_long, whence: c_int) c_int;
    extern "c" fn ftell(stream: *FILE) c_long;
    extern "c" fn fread(ptr: [*]u8, size: usize, nmemb: usize, stream: *FILE) usize;
    extern "c" fn fclose(stream: *FILE) c_int;
};

fn readExternalFatbin(dir: []const u8, name: []const u8) ?[]align(16) u8 {
    var path_buf: [1024]u8 = undefined;
    const path = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}.fatbin", .{ dir, name }) catch return null;
    path_buf[path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(path_buf[0..path.len :0].ptr);
    const fp = c_stdio.fopen(path_z, "rb") orelse return null;
    defer _ = c_stdio.fclose(fp);
    if (c_stdio.fseek(fp, 0, c_stdio.SEEK_END) != 0) return null;
    const sz_long = c_stdio.ftell(fp);
    if (sz_long <= 0 or sz_long > 64 * 1024 * 1024) return null;
    if (c_stdio.fseek(fp, 0, c_stdio.SEEK_SET) != 0) return null;
    const size: usize = @intCast(sz_long);
    const buf = std.heap.c_allocator.alignedAlloc(u8, .@"16", size) catch return null;
    const n = c_stdio.fread(buf.ptr, 1, size, fp);
    if (n != size) {
        std.heap.c_allocator.free(buf);
        return null;
    }
    return buf;
}

fn fatbinOverrideDir() ?[]const u8 {
    const v = std.c.getenv("TF_THOR_FATBIN_DIR") orelse return null;
    const s = std.mem.span(v);
    return if (s.len > 0) s else null;
}

pub const Module = struct {
    d: *const Driver,
    handle: abi.Module,

    /// A cubin or fatbin image (8-byte aligned); the driver picks the SASS for this device and copies what it needs.
    /// If `TF_THOR_FATBIN_DIR` is set and `<dir>/<name>.fatbin` exists for this embedded image, loads the disk fatbin instead.
    pub fn load(d: *const Driver, image: []const u8) Error!Module {
        if (fatbinOverrideDir()) |dir| {
            if (kernels.nameOf(image)) |name| {
                if (readExternalFatbin(dir, name)) |buf| {
                    defer std.heap.c_allocator.free(buf);
                    var m: abi.Module = null;
                    try d.check(d.api.cuModuleLoadData(&m, buf.ptr), "cuModuleLoadData");
                    std.log.info("thor fatbin hot-swap: loaded {s}/{s}.fatbin ({d} bytes)", .{ dir, name, buf.len });
                    return .{ .d = d, .handle = m };
                }
            }
        }
        if (image.len == 0) {
            std.log.err("empty GPU image: this binary was built without kernels (-Dnvcc or -Dfatbins)", .{});
            return error.Invalid;
        }
        if (@intFromPtr(image.ptr) % 8 != 0) return error.Invalid;
        var m: abi.Module = null;
        try d.check(d.api.cuModuleLoadData(&m, image.ptr), "cuModuleLoadData");
        return .{ .d = d, .handle = m };
    }

    /// Load a standalone `<name>.fatbin` from `TF_THOR_FATBIN_DIR` (or fallback directory if provided).
    /// Enables new v0.7 CUDA modules (`thor_ple4`, `thor_qtip_moe`, `thor_head1b`, `thor_dspark16`) to load cleanly
    /// without editing `kernels.zig` or triggering an 8-minute monolith relink.
    pub fn loadExternal(d: *const Driver, name: []const u8, fallback_dir: ?[]const u8) Error!Module {
        if (fatbinOverrideDir()) |dir| {
            if (readExternalFatbin(dir, name)) |buf| {
                defer std.heap.c_allocator.free(buf);
                var m: abi.Module = null;
                try d.check(d.api.cuModuleLoadData(&m, buf.ptr), "cuModuleLoadData");
                std.log.info("thor external fatbin: loaded {s}/{s}.fatbin ({d} bytes)", .{ dir, name, buf.len });
                return .{ .d = d, .handle = m };
            }
        }
        if (fallback_dir) |dir| {
            if (dir.len > 0) {
                if (readExternalFatbin(dir, name)) |buf| {
                    defer std.heap.c_allocator.free(buf);
                    var m: abi.Module = null;
                    try d.check(d.api.cuModuleLoadData(&m, buf.ptr), "cuModuleLoadData");
                    std.log.info("thor external fatbin: loaded {s}/{s}.fatbin ({d} bytes)", .{ dir, name, buf.len });
                    return .{ .d = d, .handle = m };
                }
            }
        }
        std.log.err("external fatbin not found: {s}.fatbin (set TF_THOR_FATBIN_DIR)", .{name});
        return error.Invalid;
    }

    /// PTX text JIT-compiled by the driver; its error log is written into `log` on failure.
    pub fn loadPtx(d: *const Driver, ptx: [:0]const u8, log: []u8) Error!Module {
        @memset(log, 0);
        var opts = [_]c_int{ abi.jit_error_log_buffer, abi.jit_error_log_buffer_size };
        var vals = [_]?*anyopaque{ log.ptr, @ptrFromInt(log.len) };
        var m: abi.Module = null;
        try d.check(d.api.cuModuleLoadDataEx(&m, ptx.ptr, opts.len, &opts, &vals), "cuModuleLoadDataEx");
        return .{ .d = d, .handle = m };
    }

    pub fn unload(self: *Module) void {
        _ = self.d.api.cuModuleUnload(self.handle);
        self.* = undefined;
    }

    /// A kernel by its exact (mangled or extern "C") symbol; the function lives as long as the module.
    pub fn function(self: Module, name: [:0]const u8) Error!Function {
        var f: abi.Function = null;
        self.d.check(self.d.api.cuModuleGetFunction(&f, self.handle, name.ptr), "cuModuleGetFunction") catch |e| {
            std.log.err("kernel symbol not in module: {s}", .{name});
            return e;
        };
        return .{ .d = self.d, .handle = f };
    }

    pub const Global = struct { ptr: abi.DevicePtr, len: usize };

    pub fn global(self: Module, name: [:0]const u8) Error!Global {
        var g: Global = .{ .ptr = 0, .len = 0 };
        try self.d.check(self.d.api.cuModuleGetGlobal_v2(&g.ptr, &g.len, self.handle, name.ptr), "cuModuleGetGlobal");
        return g;
    }

    /// Whether the loaded image defines device global `name`; any driver failure answers false, never an error.
    pub fn holds(self: Module, name: [:0]const u8) bool {
        var g: Global = .{ .ptr = 0, .len = 0 };
        return self.d.api.cuModuleGetGlobal_v2(&g.ptr, &g.len, self.handle, name.ptr) == abi.success;
    }
};

pub const Function = struct {
    d: *const Driver,
    handle: abi.Function,

    pub fn attribute(self: Function, a: abi.FunctionAttribute) Error!c_int {
        var v: c_int = 0;
        try self.d.check(self.d.api.cuFuncGetAttribute(&v, a, self.handle), "cuFuncGetAttribute");
        return v;
    }

    pub fn setAttribute(self: Function, a: abi.FunctionAttribute, value: c_int) Error!void {
        try self.d.check(self.d.api.cuFuncSetAttribute(self.handle, a, value), "cuFuncSetAttribute");
    }

    /// Resident blocks an SM holds of this kernel at `threads` a block and `shared` dynamic bytes.
    pub fn occupancy(self: Function, threads: u32, shared: usize) Error!u32 {
        var n: c_int = 0;
        try self.d.check(self.d.api.cuOccupancyMaxActiveBlocksPerMultiprocessor(&n, self.handle, @intCast(threads), shared), "cuOccupancyMaxActiveBlocksPerMultiprocessor");
        return @intCast(@max(n, 0));
    }

    /// Dynamic shared memory above 48 KiB must be opted into per kernel before launch.
    pub fn allowDynamicShared(self: Function, bytes: u32) Error!void {
        try self.setAttribute(.max_dynamic_shared_size_bytes, @intCast(bytes));
    }
};

test "holds answers whether the image defines a global, and false on any driver failure" {
    const Fake = struct {
        fn getGlobal(ptr: *abi.DevicePtr, len: *usize, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
            const n = std.mem.span(name);
            if (std.mem.eql(u8, n, "marker")) {
                ptr.* = 0x1000;
                len.* = 4;
                return abi.success;
            }
            // CUDA_ERROR_INVALID_CONTEXT: a failure that is not a missing name
            return if (std.mem.eql(u8, n, "lost")) 201 else abi.error_not_found;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleGetGlobal_v2 = Fake.getGlobal;
    const m: Module = .{ .d = &d, .handle = null };
    try std.testing.expect(m.holds("marker"));
    try std.testing.expect(!m.holds("absent"));
    try std.testing.expect(!m.holds("lost"));
}
