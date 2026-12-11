//! Kernel launches: argument values packed where cuLaunchKernel reads them, plus the extended launch attributes.

const std = @import("std");
const abi = @import("abi.zig");
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const driver = @import("driver.zig");
const Error = driver.Error;

pub const Dim3 = abi.Dim3;

/// Rows a row kernel's call takes as decode-sized: one row spread over small blocks, as Triton's tuned glue does.
pub const few_rows = 16;

/// Threads a block for a row kernel: `few` for decode-sized calls, `many` for prompt rows (bits never depend on it).
pub fn rowThreads(rows: usize, many: u32, few: u32) u32 {
    return if (rows <= few_rows) few else many;
}

/// Argument values in kernel order; each must have exactly the C type of its kernel parameter.
pub const Args = struct {
    pub const max_args = 48;
    pub const max_bytes = 2048;

    storage: [max_bytes]u8 align(16) = undefined,
    offsets: [max_args]u16 = undefined,
    sizes: [max_args]u16 = undefined,
    ptrs: [max_args]?*anyopaque = undefined,
    used: usize = 0,
    count: usize = 0,

    /// Copies `value` (a pointer-sized address, scalar, or extern struct passed by value) at its C alignment.
    pub fn add(self: *Args, value: anytype) void {
        const T = @TypeOf(value);
        comptime std.debug.assert(@sizeOf(T) > 0);
        const at = std.mem.alignForward(usize, self.used, @alignOf(T));
        std.debug.assert(self.count < max_args and at + @sizeOf(T) <= max_bytes);
        @memcpy(self.storage[at..][0..@sizeOf(T)], std.mem.asBytes(&value));
        self.offsets[self.count] = @intCast(at);
        self.sizes[self.count] = @sizeOf(T);
        self.count += 1;
        self.used = at + @sizeOf(T);
    }

    /// Argument `i` read back as an unsigned integer (4- and 8-byte values only).
    pub fn integer(self: *const Args, i: usize) ?u64 {
        if (i >= self.count) return null;
        const at = self.storage[self.offsets[i]..];
        return switch (self.sizes[i]) {
            4 => std.mem.readInt(u32, at[0..4], .little),
            8 => std.mem.readInt(u64, at[0..8], .little),
            else => null,
        };
    }

    /// The address array, rebuilt here so a moved Args never hands out stale addresses.
    pub fn pointers(self: *Args) ?[*]?*anyopaque {
        if (self.count == 0) return null;
        for (self.offsets[0..self.count], 0..) |off, i| self.ptrs[i] = &self.storage[off];
        return &self.ptrs;
    }
};

pub const Config = struct {
    grid: Dim3,
    block: Dim3,
    shared: u32 = 0,
    cluster: ?Dim3 = null,
    cluster_spread: bool = false,
    pdl: bool = false,
    cooperative: bool = false,

    fn plain(self: Config) bool {
        return self.cluster == null and !self.pdl and !self.cooperative;
    }

    pub fn validate(self: Config) Error!void {
        const g = self.grid;
        const b = self.block;
        if (g.x == 0 or g.y == 0 or g.z == 0 or b.x == 0 or b.y == 0 or b.z == 0) return error.Invalid;
        if (@as(u64, b.x) * b.y * b.z > 1024) return error.Invalid;
    }
};

/// Cached per-context opt-in dynamic shared memory ceiling, refcounted to match `context_health.zig`.
const SharedLimitSlot = struct { ctx: abi.Context = null, refs: usize = 0, optin: u32 = 0 };
var shared_limits_mutex: std.atomic.Mutex = .unlocked;
var shared_limits: [64]SharedLimitSlot = @splat(.{});
threadlocal var current_ctx: abi.Context = null;

fn lockLimits() void {
    while (!shared_limits_mutex.tryLock()) std.Thread.yield() catch {};
}

fn unlockLimits() void {
    shared_limits_mutex.unlock();
}

/// Tracks the calling thread's current CUDA context for `smem_optin` checks without coupling to `copy_source`.
pub fn setCurrentContext(ctx: abi.Context) void {
    current_ctx = ctx;
}

pub fn currentContext() abi.Context {
    return current_ctx;
}

/// Retains a refcounted `smem_optin` ceiling for `ctx`; refuses a 65th distinct context rather than dropping one.
pub fn retainSharedOptin(ctx: abi.Context, optin: u32) Error!void {
    if (ctx == null or optin == 0) return error.Invalid;
    lockLimits();
    defer unlockLimits();
    for (&shared_limits) |*slot| if (slot.refs > 0 and slot.ctx == ctx) {
        slot.refs += 1;
        return;
    };
    for (&shared_limits) |*slot| if (slot.refs == 0) {
        slot.* = .{ .ctx = ctx, .refs = 1, .optin = optin };
        return;
    };
    return error.OutOfMemory;
}

/// Releases one retain of `ctx`'s `smem_optin` slot; returns true when the final release cleared it.
pub fn releaseSharedOptin(ctx: abi.Context) bool {
    if (ctx == null) return true;
    lockLimits();
    defer unlockLimits();
    for (&shared_limits) |*slot| if (slot.refs > 0 and slot.ctx == ctx) {
        slot.refs -= 1;
        if (slot.refs == 0) {
            slot.* = .{};
            return true;
        }
        return false;
    };
    return true;
}

/// Returns the recorded opt-in dynamic shared memory limit for `ctx` (0 if null or unrecorded).
fn sharedOptinFor(ctx: abi.Context) u32 {
    if (ctx == null) return 0;
    lockLimits();
    defer unlockLimits();
    for (shared_limits) |slot| {
        if (slot.refs > 0 and slot.ctx == ctx) return slot.optin;
    }
    return 0;
}

/// Returns the recorded opt-in dynamic shared memory limit for the calling thread's current context (0 if unrecorded).
pub fn currentSharedOptin() u32 {
    return sharedOptinFor(current_ctx);
}

/// Architectural 48 KB floor used as a fail-closed fallback when querying `smem_optin` fails.
pub const min_shared_optin: u32 = 48 * 1024;

/// Refuses any launch requesting dynamic shared memory when `optin` is unknown (`0`) or exceeded (`shared > optin`).
pub fn checkDynamicShared(shared: u32, optin: u32) Error!void {
    if (shared > 0 and (optin == 0 or shared > optin)) return error.Invalid;
}

fn resolveContext(ctx: abi.Context, d: *const driver.Driver) abi.Context {
    if (ctx != null) return ctx;
    var driver_ctx: abi.Context = null;
    if (d.api.cuCtxGetCurrent(&driver_ctx) == abi.success) return driver_ctx;
    return null;
}

fn validateDynamicSharedFor(ctx: abi.Context, f: Function, shared: u32, allow_contextless_host_mock: bool) Error!void {
    if (shared == 0) return;
    if (allow_contextless_host_mock and ctx == null) return;
    const optin = sharedOptinFor(resolveContext(ctx, f.d));
    if (optin == 0 or shared > optin) {
        if (!@import("builtin").is_test) {
            std.log.err("cuda launch refused: dynamic shared memory {d} B exceeds device smem_optin {d} B ({s})", .{ shared, optin, f.d.functionName(f.handle) });
        }
        return error.Invalid;
    }
}

/// Fails closed when dynamic shared memory exceeds `smem_optin` or is unrecorded; falls back to `cuCtxGetCurrent`.
pub fn validateDynamicShared(f: Function, shared: u32) Error!void {
    return validateDynamicSharedFor(current_ctx, f, shared, @import("builtin").is_test);
}

/// Strict `validateDynamicShared` against a live or fake driver with `cuCtxGetCurrent` (no contextless test bypass).
pub fn validateDynamicSharedLive(f: Function, shared: u32) Error!void {
    return validateDynamicSharedFor(current_ctx, f, shared, false);
}

/// cuLaunchKernel for plain launches, cuLaunchKernelEx when a cluster, PDL or cooperative attribute is set.
pub fn launch(f: Function, cfg: Config, stream: Stream, args: *Args) Error!void {
    try cfg.validate();
    try validateDynamicShared(f, cfg.shared);
    const d = f.d;
    const g = cfg.grid;
    const b = cfg.block;
    if (cfg.plain()) {
        return launched(f, cfg, d.api.cuLaunchKernel(f.handle, g.x, g.y, g.z, b.x, b.y, b.z, cfg.shared, stream.handle, args.pointers(), null), "cuLaunchKernel");
    }
    var attrs: [4]abi.LaunchAttribute = undefined;
    const n = fillAttributes(cfg, &attrs);
    const lc: abi.LaunchConfig = .{
        .grid_x = g.x,
        .grid_y = g.y,
        .grid_z = g.z,
        .block_x = b.x,
        .block_y = b.y,
        .block_z = b.z,
        .shared_bytes = cfg.shared,
        .stream = stream.handle,
        .attrs = &attrs,
        .num_attrs = @intCast(n),
    };
    try launched(f, cfg, d.api.cuLaunchKernelEx(&lc, f.handle, args.pointers(), null), "cuLaunchKernelEx");
}

/// A launch's result; a failure names the kernel and its configuration with the code.
fn launched(f: Function, cfg: Config, res: abi.Result, what: []const u8) Error!void {
    if (res == abi.success) return;
    if (res == abi.error_not_ready) return error.NotReady;
    const d = f.d;
    _ = d.result(res) catch {};
    var buf: [160]u8 = undefined;
    std.log.err("{s}: {s} ({d}) {s}; {s}{s}", .{ what, d.errorName(res), res, d.errorText(res), describe(&buf, d.functionName(f.handle), cfg), driver.shutdownNote(res) });
    return driver.Driver.errorOf(res);
}

/// "kernel <name>, grid XxYxZ, block XxYxZ, shared N B" (+ cluster / PDL / cooperative when set).
pub fn describe(buf: []u8, name: []const u8, cfg: Config) []const u8 {
    const g = cfg.grid;
    const b = cfg.block;
    var w = std.Io.Writer.fixed(buf);
    w.print("kernel {s}, grid {d}x{d}x{d}, block {d}x{d}x{d}, shared {d} B", .{ name, g.x, g.y, g.z, b.x, b.y, b.z, cfg.shared }) catch return w.buffered();
    if (cfg.cluster) |c| w.print(", cluster {d}x{d}x{d}", .{ c.x, c.y, c.z }) catch return w.buffered();
    if (cfg.pdl) w.writeAll(", pdl") catch return w.buffered();
    if (cfg.cooperative) w.writeAll(", cooperative") catch return w.buffered();
    return w.buffered();
}

test "a failed launch's description: the kernel, its grid, block and shared bytes, bounded" {
    var buf: [160]u8 = undefined;
    const cfg: Config = .{ .grid = .{ .x = 70000, .y = 2, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .shared = 49152, .pdl = true };
    try std.testing.expectEqualStrings("kernel _stream_pf, grid 70000x2x1, block 128x1x1, shared 49152 B, pdl", describe(&buf, "_stream_pf", cfg));
    var small: [24]u8 = undefined;
    try std.testing.expect(describe(&small, "a_very_long_kernel_symbol_name", cfg).len <= small.len);
}

fn attribute(id: abi.LaunchAttributeId) abi.LaunchAttribute {
    return .{ .id = id, .value = .{ .pad = @splat(0) } };
}

fn fillAttributes(cfg: Config, out: *[4]abi.LaunchAttribute) usize {
    var n: usize = 0;
    if (cfg.pdl) {
        out[n] = attribute(.programmatic_stream_serialization);
        out[n].value.int = 1;
        n += 1;
    }
    if (cfg.cooperative) {
        out[n] = attribute(.cooperative);
        out[n].value.int = 1;
        n += 1;
    }
    if (cfg.cluster) |c| {
        out[n] = attribute(.cluster_dimension);
        out[n].value.cluster_dim = .{ .x = c.x, .y = c.y, .z = c.z };
        n += 1;
        if (cfg.cluster_spread) {
            out[n] = attribute(.cluster_scheduling_policy_preference);
            out[n].value.int = abi.cluster_scheduling_spread;
            n += 1;
        }
    }
    return n;
}

test "args keep C alignment and sizes" {
    var a: Args = .{};
    a.add(@as(u64, 0x1122334455667788));
    a.add(@as(i32, -3));
    a.add(@as(bool, true));
    a.add(@as(f64, 2.5));
    const S = extern struct { p: u64, n: c_int, s: f32 };
    a.add(S{ .p = 7, .n = 8, .s = 9 });
    try std.testing.expectEqualSlices(u16, &.{ 0, 8, 12, 16, 24 }, a.offsets[0..a.count]);
    const ptrs = a.pointers().?;
    try std.testing.expectEqual(@as(i32, -3), @as(*align(1) const i32, @ptrCast(ptrs[1].?)).*);
    try std.testing.expectEqual(@as(f64, 2.5), @as(*align(1) const f64, @ptrCast(ptrs[3].?)).*);
}

test "dynamic shared memory guard fails closed when unrecorded and refuses launches exceeding smem_optin" {
    const fake_ctx: abi.Context = @ptrFromInt(0x7000);
    const prior = currentContext();
    defer setCurrentContext(prior);
    const Fake = struct {
        var calls: usize = 0;
        var driver_ctx: abi.Context = null;
        var get_res: abi.Result = abi.success;
        fn launchFn(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            return abi.success;
        }
        fn getCurrent(out: *abi.Context) callconv(.c) abi.Result {
            out.* = driver_ctx;
            return get_res;
        }
    };
    var d: driver.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Fake.launchFn;
    d.api.cuCtxGetCurrent = Fake.getCurrent;
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(2) };
    var a: Args = .{};

    // Production fail-closed check when current context is null: shared > 0 refused, shared == 0 allowed.
    setCurrentContext(null);
    Fake.driver_ctx = null;
    Fake.get_res = abi.success;
    try std.testing.expectEqual(@as(u32, 0), currentSharedOptin());
    try checkDynamicShared(0, 0);
    try std.testing.expectError(error.Invalid, checkDynamicShared(1, 0));
    try validateDynamicSharedFor(null, f, 0, false);
    try std.testing.expectError(error.Invalid, validateDynamicSharedFor(null, f, 1, false));

    // Active context with no optin slot recorded: launch() fails closed for shared > 0, allows shared == 0.
    setCurrentContext(fake_ctx);
    try std.testing.expectEqual(@as(u32, 0), currentSharedOptin());
    Fake.calls = 0;
    try std.testing.expectError(error.Invalid, launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 4096 }, s, &a));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 0 }, s, &a);
    try std.testing.expectEqual(@as(usize, 1), Fake.calls);

    // Recorded V100 96 KB opt-in ceiling: <= 98_304 allowed, 98_305 refused.
    try retainSharedOptin(fake_ctx, 98_304);
    defer _ = releaseSharedOptin(fake_ctx);
    try std.testing.expectEqual(@as(u32, 98_304), currentSharedOptin());
    try checkDynamicShared(98_304, currentSharedOptin());
    try std.testing.expectError(error.Invalid, checkDynamicShared(98_305, currentSharedOptin()));
    Fake.calls = 0;
    try std.testing.expectError(error.Invalid, launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_305 }, s, &a));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try launch(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_304 }, s, &a);
    try std.testing.expectEqual(@as(usize, 1), Fake.calls);
}

test "dynamic shared memory guard falls back to cuCtxGetCurrent on worker threads and fails closed on errors" {
    const recorded_ctx: abi.Context = @ptrFromInt(0x7100);
    const unknown_ctx: abi.Context = @ptrFromInt(0x7101);
    try retainSharedOptin(recorded_ctx, 98_304);
    defer _ = releaseSharedOptin(recorded_ctx);

    const Fake = struct {
        var driver_ctx: abi.Context = null;
        var get_res: abi.Result = abi.success;
        var get_calls: usize = 0;
        fn getCurrent(out: *abi.Context) callconv(.c) abi.Result {
            get_calls += 1;
            out.* = driver_ctx;
            return get_res;
        }
        fn worker(d: *const driver.Driver, out_err: *?anyerror) void {
            const f: Function = .{ .d = d, .handle = @ptrFromInt(1) };
            out_err.* = blk: {
                if (currentContext() != null) break :blk error.UnexpectedContext;
                driver_ctx = recorded_ctx;
                get_res = abi.success;
                validateDynamicSharedFor(currentContext(), f, 98_304, false) catch |e| break :blk e;
                if (validateDynamicSharedFor(currentContext(), f, 98_305, false)) {
                    break :blk error.ExpectedInvalid;
                } else |e| if (e != error.Invalid) break :blk e;
                if (currentContext() != null) break :blk error.UnexpectedPinnedContext;

                driver_ctx = unknown_ctx;
                if (validateDynamicSharedFor(currentContext(), f, 1, false)) {
                    break :blk error.ExpectedInvalid;
                } else |e| if (e != error.Invalid) break :blk e;

                driver_ctx = recorded_ctx;
                get_res = 1;
                if (validateDynamicSharedFor(currentContext(), f, 1, false)) {
                    break :blk error.ExpectedInvalid;
                } else |e| if (e != error.Invalid) break :blk e;
                validateDynamicSharedFor(currentContext(), f, 0, false) catch |e| break :blk e;
                break :blk null;
            };
        }
    };
    var d: driver.Driver = undefined;
    d.func_name = null;
    d.api.cuCtxGetCurrent = Fake.getCurrent;
    Fake.get_calls = 0;
    var worker_err: ?anyerror = null;
    const t = try std.Thread.spawn(.{}, Fake.worker, .{ &d, &worker_err });
    t.join();
    if (worker_err) |e| return e;
    try std.testing.expectEqual(@as(usize, 4), Fake.get_calls);
}

test "shared_limits refcounts slots and refuses a 65th distinct live context without silent drops" {
    const prior = currentContext();
    defer setCurrentContext(prior);
    var held: usize = 0;
    defer for (0..held) |i| {
        _ = releaseSharedOptin(@ptrFromInt(0x20000 + i));
    };
    for (0..64) |i| {
        const ctx: abi.Context = @ptrFromInt(0x20000 + i);
        try retainSharedOptin(ctx, 49_152 + @as(u32, @intCast(i)));
        held += 1;
    }
    try std.testing.expectError(error.OutOfMemory, retainSharedOptin(@ptrFromInt(0x30000), 98_304));
    // Re-retaining an existing context succeeds even when all 64 slots are occupied and survives one release.
    const first: abi.Context = @ptrFromInt(0x20000);
    try retainSharedOptin(first, 98_304);
    try std.testing.expect(!releaseSharedOptin(first));
    setCurrentContext(first);
    try std.testing.expectEqual(@as(u32, 49_152), currentSharedOptin());
    setCurrentContext(@ptrFromInt(0x2003f));
    try std.testing.expectEqual(@as(u32, 49_152 + 63), currentSharedOptin());
}
