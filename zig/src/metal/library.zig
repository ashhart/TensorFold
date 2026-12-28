//! Libraries (a build-time metallib, or source compiled at run time) and compute pipelines.
const std = @import("std");
const boot_diet = @import("boot_diet");
const objc = @import("objc.zig");
const platform = @import("sys");
const metal4 = @import("metal4.zig");
const types = @import("types.zig");
const Device = @import("device.zig").Device;
const built = @import("built.zig");

const Id = objc.Id;

pub const Error = error{ LibraryLoad, NoFunction, PipelineBuild };

var timeline_on: std.atomic.Value(u8) = .init(2);

/// TF_METAL4_TIMELINE set above 0, read once.
fn timelineOn() bool {
    const v = timeline_on.load(.monotonic);
    if (v != 2) return v == 1;
    const on: u8 = @intFromBool((platform.environment.read(u32, "TF_METAL4_TIMELINE", 0) catch 0) > 0);
    timeline_on.store(on, .monotonic);
    return on == 1;
}

extern "c" fn dispatch_data_create(buffer: *const anyopaque, size: usize, queue: ?*anyopaque, destructor: ?*anyopaque) ?*anyopaque;
extern "c" fn dispatch_release(object: *anyopaque) void;

/// MTLCompileOptions for a run-time compile; `mlx()` gives what mx.fast.metal_kernel uses on this macOS.
pub const CompileOptions = struct {
    math_mode: types.MathMode = .safe,
    math_functions: types.MathFunctions = .fast,
    language: usize = types.languageVersion(4, 0),

    /// Safe math, fast fp32 functions (Metal's default), and MLX's language version for this OS.
    pub fn mlx() CompileOptions {
        return .{ .language = mlxLanguage(objc.osVersion().major) };
    }

    /// Safe math, precise fp32 functions, and MLX's language version for this OS.
    pub fn mlxPrecise() CompileOptions {
        var o = mlx();
        o.math_functions = .precise;
        return o;
    }
};

/// MLX's custom-kernel language version on macOS `major`: 4.1 from 27, 4.0 on 26, 3.2 on 15, else 3.1.
pub fn mlxLanguage(major: isize) usize {
    if (major >= 27) return types.languageVersion(4, 1);
    if (major >= 26) return types.languageVersion(4, 0);
    if (major >= 15) return types.languageVersion(3, 2);
    return types.languageVersion(3, 1);
}

test "MLX's language version follows the OS" {
    try std.testing.expectEqual(types.languageVersion(4, 0), mlxLanguage(26));
    try std.testing.expectEqual(types.languageVersion(3, 2), mlxLanguage(15));
    try std.testing.expect(objc.osVersion().major >= 11);
}

pub const Library = struct {
    id: Id,

    /// A metallib file on disk.
    pub fn fromFile(device: Device, path: []const u8) Error!Library {
        built.missed(); // bytes from outside the binary: a watching witness covers less than the load
        const str = objc.string(path);
        defer objc.release(str);
        const url = objc.msg(Id, objc.class("NSURL"), "fileURLWithPath:", .{str});
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithURL:error:", .{ url, &err });
        return .{ .id = id orelse return fail("metallib {s}: {s}", path, err) };
    }

    /// A metallib held in memory, plain or as the build packs the ones it embeds; Metal copies the bytes.
    pub fn fromBytes(device: Device, bytes: []const u8) Error!Library {
        if (!boot_diet.isPacked(bytes)) return fromPlain(device, bytes);
        const a = std.heap.page_allocator;
        const plain = boot_diet.unpack(a, bytes) catch |err| {
            std.log.err("embedded metallib ({d} bytes packed): {t}", .{ bytes.len, err });
            return error.LibraryLoad;
        };
        defer a.free(plain);
        return fromPlain(device, plain);
    }
    /// A watched load hashes these bytes, so packing an image leaves its digest as it was.
    fn fromPlain(device: Device, bytes: []const u8) Error!Library {
        built.report(bytes, null);
        const data = dispatch_data_create(bytes.ptr, bytes.len, null, null) orelse return error.LibraryLoad;
        defer dispatch_release(data);
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithData:error:", .{ data, &err });
        return .{ .id = id orelse return fail("embedded metallib ({d} bytes): {s}", bytes.len, err) };
    }

    /// Metal source compiled now with `options`.
    pub fn fromSource(device: Device, source: []const u8, options: CompileOptions) Error!Library {
        return fromSourceImpl(device, source, options, true, null);
    }
    /// The same compile, for callers whose expected failure must not log an error.
    pub fn fromSourceNoLog(device: Device, source: []const u8, options: CompileOptions) Error!Library {
        return fromSourceImpl(device, source, options, false, null);
    }
    /// The same quiet compile, copying any Metal compiler error text into `err_buf` (`err_len` bytes).
    pub fn fromSourceWithLog(device: Device, source: []const u8, options: CompileOptions, err_buf: []u8, err_len: *usize) Error!Library {
        return fromSourceImpl(device, source, options, false, .{ .buf = err_buf, .len = err_len });
    }
    const Capture = struct { buf: []u8, len: *usize };
    fn fromSourceImpl(device: Device, source: []const u8, options: CompileOptions, comptime log_errors: bool, capture: ?Capture) Error!Library {
        if (capture) |c| c.len.* = 0;
        const timing = @import("profile").startup_receipt.span(.metal_source_build);
        defer timing.end();
        const compiling = @import("profile").boot_profile.span(.gpu_pipeline_compile);
        defer compiling.end();
        built.report(source, .{ @intCast(@backingInt(options.math_mode)), @intCast(@backingInt(options.math_functions)), options.language });
        const str = objc.string(source);
        defer objc.release(str);
        const opts = objc.msg(Id, objc.msg(Id, objc.class("MTLCompileOptions"), "alloc", .{}), "init", .{});
        defer objc.release(opts);
        objc.msg(void, opts, "setMathMode:", .{@backingInt(options.math_mode)});
        objc.msg(void, opts, "setMathFloatingPointFunctions:", .{@backingInt(options.math_functions)});
        objc.msg(void, opts, "setLanguageVersion:", .{options.language});
        var err: ?Id = null;
        const id = objc.msg(?Id, device.id, "newLibraryWithSource:options:error:", .{ str, opts, &err });
        if (id) |value| return .{ .id = value };
        if (capture) |c| copyErrText(c.buf, c.len, err);
        if (log_errors) return fail("source ({d} bytes): {s}", source.len, err);
        return error.LibraryLoad;
    }

    pub fn function(self: Library, name: []const u8) Error!Id {
        return self.functionImpl(name, false);
    }

    fn functionImpl(self: Library, name: []const u8, quiet: bool) Error!Id {
        const str = objc.string(name);
        defer objc.release(str);
        return objc.msg(?Id, self.id, "newFunctionWithName:", .{str}) orelse {
            if (!quiet) std.log.err("no function {s} in the library", .{name});
            return error.NoFunction;
        };
    }

    pub fn deinit(self: Library) void {
        objc.release(self.id);
    }
};

fn copyErrText(dst: []u8, out_len: *usize, err: ?Id) void {
    const txt = std.mem.span(objc.errorText(err));
    const n = @min(dst.len, txt.len);
    @memcpy(dst[0..n], txt[0..n]);
    out_len.* = n;
}

fn fail(comptime fmt: []const u8, what: anytype, err: ?Id) Error {
    std.log.err("library " ++ fmt, .{ what, objc.errorText(err) });
    return error.LibraryLoad;
}

pub const Pipeline = struct {
    id: Id,

    /// Whether pipelines made from now on carry their kernel's name (tests reading the timeline set it on).
    pub fn labels(on: bool) void {
        timeline_on.store(@intFromBool(on), .monotonic);
    }

    /// The kernel `name` of `library`; `indirect` lets indirect command buffers use it.
    pub fn init(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, false, false, &dummy, &dummy_len, false);
    }

    /// `init` for a pipeline the caller can do without: a failed build is logged as info, not as an error.
    pub fn initOptional(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, false, true, &dummy, &dummy_len, false);
    }

    /// `init` with `threadGroupSizeIsMultipleOfThreadExecutionWidth = true` for SIMD-width-aligned dispatches.
    pub fn initAligned(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, true, false, &dummy, &dummy_len, false);
    }

    /// `initAligned` for a pipeline the caller can do without: a failed build is logged as info, not as an error.
    pub fn initAlignedOptional(device: Device, library: Library, name: []const u8, indirect: bool) Error!Pipeline {
        var dummy: [1]u8 = undefined;
        var dummy_len: usize = 0;
        return make(device, library, name, indirect, true, true, &dummy, &dummy_len, false);
    }

    /// `init` that captures any missing-function or pipeline error message into `err_buf` without spamming logs.
    pub fn initWithLog(device: Device, library: Library, name: []const u8, indirect: bool, err_buf: []u8, err_len: *usize) Error!Pipeline {
        return make(device, library, name, indirect, false, true, err_buf, err_len, true);
    }

    fn make(device: Device, library: Library, name: []const u8, indirect: bool, aligned: bool, optional: bool, err_buf: []u8, err_len: *usize, capture: bool) Error!Pipeline {
        err_len.* = 0;
        const timing = @import("profile").startup_receipt.span(.metal_pipeline_build);
        defer timing.end();
        const compiling = @import("profile").boot_profile.span(.gpu_pipeline_compile);
        defer compiling.end();
        const func = library.functionImpl(name, capture) catch |e| {
            if (capture) {
                const msg = std.fmt.bufPrint(err_buf, "missing kernel entry point: {s}", .{name}) catch err_buf[0..0];
                err_len.* = msg.len;
            }
            return e;
        };
        defer objc.release(func);
        var err: ?Id = null;
        const desc = objc.msg(Id, objc.msg(Id, objc.class("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
        defer objc.release(desc);
        objc.msg(void, desc, "setComputeFunction:", .{func});
        objc.msg(void, desc, "setSupportIndirectCommandBuffers:", .{indirect});
        if (aligned) {
            objc.msg(void, desc, "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:", .{true});
        }
        // the kernel's name on the pipeline, for the Metal 4 timeline only (TF_METAL4_TIMELINE): nothing else reads it
        if (metal4.enabled and timelineOn()) {
            const label = objc.string(name);
            defer objc.release(label);
            objc.msg(void, desc, "setLabel:", .{label});
        }
        const id = objc.msg(?Id, device.id, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, @as(usize, 0), @as(?*anyopaque, null), &err });
        const resolved = id orelse {
            if (capture) {
                copyErrText(err_buf, err_len, err);
            } else if (optional) {
                std.log.info("pipeline {s}: {s}", .{ name, objc.errorText(err) });
            } else {
                std.log.err("pipeline {s}: {s}", .{ name, objc.errorText(err) });
            }
            return error.PipelineBuild;
        };
        built.reportPipeline(name, indirect);
        return .{ .id = resolved };
    }

    pub fn maxThreads(self: Pipeline) usize {
        return objc.msg(usize, self.id, "maxTotalThreadsPerThreadgroup", .{});
    }

    pub fn simdWidth(self: Pipeline) usize {
        return objc.msg(usize, self.id, "threadExecutionWidth", .{});
    }

    pub fn staticThreadgroupBytes(self: Pipeline) usize {
        return objc.msg(usize, self.id, "staticThreadgroupMemoryLength", .{});
    }

    /// Compile `source` with `options` and build one non-indirect pipeline `name`, releasing the library on return.
    pub fn fromSource(device: Device, source: []const u8, options: CompileOptions, name: []const u8) Error!Pipeline {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        return init(device, lib, name, false);
    }

    /// Build `names.len` pipelines from `library` into `out`, rolling back earlier pipelines on failure.
    pub fn loadAll(device: Device, library: Library, names: anytype, out: []Pipeline, indirect: bool) Error!void {
        std.debug.assert(out.len == names.len);
        var built_count: usize = 0;
        errdefer deinitAll(out[0..built_count]);
        for (names, 0..) |name, i| {
            out[i] = try init(device, library, name, indirect);
            built_count += 1;
        }
    }

    /// Compile `source` with `options` and build `names.len` non-indirect pipelines into `out`.
    pub fn fromSourceAll(device: Device, source: []const u8, options: CompileOptions, names: anytype, out: []Pipeline) Error!void {
        const lib = try Library.fromSource(device, source, options);
        defer lib.deinit();
        try loadAll(device, lib, names, out, false);
    }

    pub fn deinitAll(pipes: []const Pipeline) void {
        for (pipes) |p| p.deinit();
    }

    pub fn deinit(self: Pipeline) void {
        objc.release(self.id);
    }
};

/// Fixed-size table of Metal compute pipelines addressed by comptime kernel name or index.
pub fn PipelineTable(comptime names: anytype) type {
    return struct {
        const Self = @This();
        items: [names.len]Pipeline,

        pub fn init(device: Device, library: Library) Error!Self {
            return initIndirect(device, library, false);
        }

        pub fn initIndirect(device: Device, library: Library, indirect: bool) Error!Self {
            var out: Self = undefined;
            try Pipeline.loadAll(device, library, names, &out.items, indirect);
            return out;
        }

        pub fn fromSource(device: Device, source: []const u8, options: CompileOptions) Error!Self {
            var out: Self = undefined;
            try Pipeline.fromSourceAll(device, source, options, names, &out.items);
            return out;
        }

        pub fn get(self: *const Self, comptime key: []const u8) Pipeline {
            inline for (names, 0..) |name, i| if (comptime std.mem.eql(u8, name, key)) return self.items[i];
            @compileError("unknown Metal pipeline " ++ key);
        }

        pub fn deinit(self: *Self) void {
            Pipeline.deinitAll(&self.items);
        }
    };
}

test "PipelineTable: mlxPrecise preserves mlx language and comptime table resolves names" {
    const base = CompileOptions.mlx();
    const precise = CompileOptions.mlxPrecise();
    try std.testing.expectEqual(base.language, precise.language);
    try std.testing.expectEqual(types.MathMode.safe, precise.math_mode);
    try std.testing.expectEqual(types.MathFunctions.precise, precise.math_functions);
    const Table = PipelineTable([_][:0]const u8{ "alpha", "beta" });
    var table: Table = .{ .items = .{ .{ .id = @ptrFromInt(16) }, .{ .id = @ptrFromInt(32) } } };
    try std.testing.expectEqual(@as(usize, 16), @intFromPtr(table.get("alpha").id));
    try std.testing.expectEqual(@as(usize, 32), @intFromPtr(table.get("beta").id));
}
