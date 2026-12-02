//! HIP contract probes and runs for mapped host embedding cases.
const std = @import("std");
const builtin = @import("builtin");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const embed = @import("contract_embed.zig");
const head_k = @import("contract_head.zig");
const rig_ = @import("contract_rig.zig");

const g = core.contract.gates;

pub const UnavailableKind = enum { unsupported, resources };
pub const Probe = union(enum) {
    ready,
    unavailable: struct { kind: UnavailableKind, operation: []const u8, detail: []const u8 },
    failed: struct { operation: []const u8, detail: []const u8 },
};

pub const OptionalSummary = struct { passed: usize = 0, unavailable: usize = 0, failed: usize = 0 };
pub const OptionalCase = struct {
    kernel: g.Kernel,
    checked_cleanup: *const fn (*anyopaque) anyerror!void,
};
const OptionalResult = enum { passed, unavailable, failed };

fn cleanupReceipt(
    summary: *OptionalSummary,
    name: []const u8,
    ctx: *anyopaque,
    cleanup: *const fn (*anyopaque) anyerror!void,
) bool {
    cleanup(ctx) catch |err| {
        if (!builtin.is_test) std.debug.print("FAIL cleanup {s}: {t}\n", .{ name, err });
        summary.failed += 1;
        return false;
    };
    return true;
}

fn completeOptionalCase(
    summary: *OptionalSummary,
    name: []const u8,
    ctx: *anyopaque,
    cleanup: *const fn (*anyopaque) anyerror!void,
    result: OptionalResult,
) bool {
    if (!cleanupReceipt(summary, name, ctx, cleanup)) return false;
    switch (result) {
        .passed => summary.passed += 1,
        .unavailable => summary.unavailable += 1,
        .failed => summary.failed += 1,
    }
    return true;
}

/// Probe a mapped FP32 table with a one-element gather before running the mapped contracts.
pub fn probe(r: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) Probe {
    const table_bytes = @sizeOf(f32);
    const len = table_bytes + 8;
    var host: hip.abi.DevicePtr = null;
    const alloc_status = r.api.hipHostMalloc(&host, len, hip.abi.host_malloc_portable | hip.abi.host_malloc_mapped);
    if (alloc_status != 0) return probeStatus(r, "hipHostMalloc", alloc_status);
    if (host == null) return .{ .failed = .{ .operation = "hipHostMalloc", .detail = "returned a null host pointer" } };
    var live = true;
    defer if (live) {
        s.drain();
        freeProbeOrExit(r, host.?);
    };

    var device: hip.abi.DevicePtr = null;
    const map_status = r.api.hipHostGetDevicePointer(&device, host, 0);
    if (map_status != 0) return probeStatus(r, "hipHostGetDevicePointer", map_status);
    if (device == null) return .{ .failed = .{ .operation = "hipHostGetDevicePointer", .detail = "returned a null device pointer" } };

    const bytes: [*]u8 = @ptrCast(host.?);
    const value: f32 = 1.25;
    const row: i32 = 0;
    @memcpy(bytes[0..4], std.mem.asBytes(&value));
    @memcpy(bytes[table_bytes..][0..4], std.mem.asBytes(&row));
    @memset(bytes[table_bytes + 4 .. len], 0xa5);
    const base = @intFromPtr(device.?);
    const ids = std.math.add(usize, base, table_bytes) catch
        return .{ .failed = .{ .operation = "mapped address", .detail = "device pointer arithmetic overflow" } };
    const out = std.math.add(usize, ids, 4) catch
        return .{ .failed = .{ .operation = "mapped address", .detail = "device pointer arithmetic overflow" } };
    l.tf_embed_dense(@ptrFromInt(base), 0, @ptrFromInt(ids), 1, 1, @ptrFromInt(out), 0, s.handle) catch |err| {
        return .{ .failed = .{ .operation = "tf_embed_dense mapped read", .detail = @errorName(err) } };
    };
    s.synchronize() catch |err| {
        return .{ .failed = .{ .operation = "tf_embed_dense synchronization", .detail = @errorName(err) } };
    };
    const got = std.mem.readInt(u32, bytes[table_bytes + 4 ..][0..4], .little);
    if (got != @as(u32, @bitCast(value))) {
        return .{ .failed = .{ .operation = "tf_embed_dense mapped read", .detail = "output did not match the mapped FP32 sentinel" } };
    }
    const free_status = r.api.hipHostFree(host.?);
    if (free_status != 0) {
        live = false;
        std.log.err("HIP mapped-memory probe release failed ({s}); terminating without retry", .{r.errorName(free_status)});
        std.c._exit(1);
    }
    live = false;
    return .ready;
}

fn freeProbeOrExit(r: *const hip.Runtime, host: hip.abi.DevicePtr) void {
    const status = r.api.hipHostFree(host);
    if (status != 0) {
        std.log.err("HIP mapped-memory probe cleanup failed ({s}); terminating before the host handle is lost", .{r.errorName(status)});
        std.c._exit(1);
    }
}

/// Keep strict receipts within the hardware scope accepted by LightOnOCR's production loader.
fn productionScopeFailure(caps: hip.Caps, integrated: bool, unified: bool) ?[]const u8 {
    if (caps.act != .bf16) return "LightOnOCR production embeddings require BF16 activations";
    if (integrated) return "LightOnOCR host-offload requires a discrete GPU";
    if (unified) return "LightOnOCR host-offload requires separate device memory";
    return null;
}

/// Run only mapped embedding cases; the strict mode never turns unavailable resources into N/A.
pub fn runStrict(a: std.mem.Allocator, io: std.Io, r: *const hip.Runtime, ctx: hip.Context, s: hip.Stream, l: *const hip.Launcher) !usize {
    const caps = hip.Caps.of(hip.kernels.arch) orelse {
        std.debug.print("FAIL strict host-offload scope: kernel architecture has no production capability record\n", .{});
        return 1;
    };
    const integrated = ctx.attribute(.integrated) catch |err| {
        std.debug.print("FAIL strict host-offload scope: cannot read integrated-device attribute ({t})\n", .{err});
        return 1;
    };
    if (productionScopeFailure(caps, integrated != 0, false)) |reason| {
        std.debug.print("FAIL strict host-offload scope: {s}\n", .{reason});
        return 1;
    }
    const pool = hip.admission.budget(a, io, ctx) catch |err| {
        std.debug.print("FAIL strict host-offload scope: cannot establish device-memory class ({t})\n", .{err});
        return 1;
    };
    if (productionScopeFailure(caps, integrated != 0, pool.unified)) |reason| {
        std.debug.print("FAIL strict host-offload scope: {s}\n", .{reason});
        return 1;
    }
    switch (probe(r, s, l)) {
        .ready => {},
        .unavailable => |info| {
            std.debug.print("FAIL strict host-offload unavailable {t} at {s}: {s}\n", .{ info.kind, info.operation, info.detail });
            return 1;
        },
        .failed => |info| {
            std.debug.print("FAIL strict host-offload probe {s}: {s}\n", .{ info.operation, info.detail });
            return 1;
        },
    }
    var ctl = try hip.Module.load(r, &controls.bytes);
    defer ctl.unload();
    var tally: g.Tally = .{};
    const t0 = ms(io);
    {
        var mapped_embed = try embed.Embed.init(a, r, s, l, ctl, .mapped_f32_table, true);
        var cleaned = false;
        defer if (!cleaned) mapped_embed.deinit();
        const cases = [_]g.Kernel{mapped_embed.kernelCheckedCleanup()};
        try g.runAll(a, &cases, 0x6b63, &tally);
        mapped_embed.deinitChecked() catch |err| {
            std.debug.print("FAIL strict host-offload cleanup mapped gather: {t}\n", .{err});
            return 1;
        };
        cleaned = true;
    }
    {
        var head = head_k.Head.init(a, r, s, l, true);
        var cleaned = false;
        defer if (!cleaned) head.deinit();
        const cases = [_]g.Kernel{head.kernelCheckedCleanup()};
        try g.runAll(a, &cases, 0x6b63, &tally);
        head.deinitChecked() catch |err| {
            std.debug.print("FAIL strict host-offload cleanup tied head: {t}\n", .{err});
            return 1;
        };
        cleaned = true;
    }
    std.debug.print("SUMMARY host-offload HIP {s}: {d} cases passed, {d} failed; gates {d} ms\n", .{
        hip.kernels.arch, tally.passed, tally.failed, ms(io) - t0,
    });
    return tally.problems();
}

/// Optional mapped cases treat only typed mapping/resource outcomes as N/A.
pub fn runOptional(a: std.mem.Allocator, cases: []const OptionalCase, seed: u64) !OptionalSummary {
    var summary: OptionalSummary = .{};
    for (cases) |case| {
        var hooks = case.kernel.vt.*;
        hooks.release = null;
        var kernel = case.kernel;
        kernel.vt = &hooks;
        const result = runOneOptional(a, kernel, seed) catch |err| {
            if (case.kernel.init_error == null and
                !cleanupReceipt(&summary, case.kernel.spec.name, case.kernel.ctx, case.checked_cleanup))
            {
                continue;
            }
            return err;
        };
        if (case.kernel.init_error == null) {
            if (!completeOptionalCase(&summary, case.kernel.spec.name, case.kernel.ctx, case.checked_cleanup, result)) continue;
        } else {
            switch (result) {
                .passed => summary.passed += 1,
                .unavailable => summary.unavailable += 1,
                .failed => summary.failed += 1,
            }
        }
    }
    return summary;
}

test "failed mapped release is retained and cannot produce a passed receipt" {
    const Mock = struct {
        var fail_free = true;
        var free_calls: usize = 0;
        var device_allocations: usize = 0;
        var device_releases: usize = 0;

        fn hostMalloc(ptr: *hip.abi.DevicePtr, len: usize, _: c_uint) callconv(.c) hip.abi.Result {
            ptr.* = std.c.malloc(len) orelse return 1;
            return 0;
        }

        fn hostFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            free_calls += 1;
            if (fail_free) return 1;
            std.c.free(ptr);
            return 0;
        }

        fn hostDevice(ptr: *hip.abi.DevicePtr, host: ?*anyopaque, _: c_uint) callconv(.c) hip.abi.Result {
            ptr.* = host;
            return 0;
        }

        fn deviceMalloc(ptr: *hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
            ptr.* = std.c.malloc(len) orelse return 1;
            device_allocations += 1;
            return 0;
        }

        fn deviceFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            std.c.free(ptr);
            device_releases += 1;
            return 0;
        }

        fn copy(dst: hip.abi.DevicePtr, src: hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
            const to: [*]u8 = @ptrCast(dst.?);
            const from: [*]const u8 = @ptrCast(src.?);
            @memcpy(to[0..len], from[0..len]);
            return 0;
        }

        fn download(dst: [*]u8, src: hip.abi.DevicePtr, len: usize) callconv(.c) hip.abi.Result {
            const from: [*]const u8 = @ptrCast(src.?);
            @memcpy(dst[0..len], from[0..len]);
            return 0;
        }

        fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize) callconv(.c) hip.abi.Result {
            const to: [*]u8 = @ptrCast(dst.?);
            @memcpy(to[0..len], src[0..len]);
            return 0;
        }

        fn streamSync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return 0;
        }

        fn errorName(_: hip.abi.Result) callconv(.c) ?[*:0]const u8 {
            return "hipErrorInvalidValue";
        }
    };
    const Cleanup = struct {
        fn reset(ctx: *anyopaque) anyerror!void {
            const owner: *rig_.Rig = @ptrCast(@alignCast(ctx));
            return owner.resetChecked();
        }
    };

    var runtime: hip.Runtime = undefined;
    runtime.api.hipHostMalloc = Mock.hostMalloc;
    runtime.api.hipHostFree = Mock.hostFree;
    runtime.api.hipHostGetDevicePointer = Mock.hostDevice;
    runtime.api.hipMalloc = Mock.deviceMalloc;
    runtime.api.hipFree = Mock.deviceFree;
    runtime.api.hipMemcpyDtoD = Mock.copy;
    runtime.api.hipMemcpyDtoH = Mock.download;
    runtime.api.hipMemcpyHtoD = Mock.upload;
    runtime.api.hipStreamSynchronize = Mock.streamSync;
    runtime.api.hipGetErrorName = Mock.errorName;
    Mock.fail_free = true;
    Mock.free_calls = 0;
    Mock.device_allocations = 0;
    Mock.device_releases = 0;
    const before = hip.usage(false).host;
    var owner = rig_.Rig{ .a = std.testing.allocator, .r = &runtime, .s = .{ .r = &runtime, .handle = null } };
    var deinitialized = false;
    defer if (!deinitialized) {
        Mock.fail_free = false;
        owner.release_uncertain = false;
        owner.deinitChecked() catch unreachable;
    };
    const data = [_]u8{ 0x18, 0x29, 0x3a };
    _ = try owner.mappedInput(&data);
    try std.testing.expectEqual(@as(usize, 1), Mock.device_allocations);
    try std.testing.expectEqual(@as(usize, 1), Mock.device_releases);
    const ptr = owner.mapped.items[0].buf.bytes.ptr;
    try std.testing.expectEqual(before + data.len + 2 * rig_.guard, hip.usage(false).host);

    var summary: OptionalSummary = .{};
    const receipt = completeOptionalCase(&summary, "injected mapped case", &owner, Cleanup.reset, .passed);
    try std.testing.expect(!receipt);
    try std.testing.expectEqual(@as(usize, 1), summary.failed);
    try std.testing.expectEqual(@as(usize, 0), summary.passed);
    try std.testing.expectEqual(@as(usize, 0), summary.unavailable);
    try std.testing.expectEqual(@as(usize, 1), owner.mapped.items.len);
    try std.testing.expectEqual(ptr, owner.mapped.items[0].buf.bytes.ptr);
    try std.testing.expectEqual(@as(usize, 1), Mock.free_calls);
    try std.testing.expectError(error.HipFailed, owner.resetChecked());
    try std.testing.expectEqual(@as(usize, 1), Mock.free_calls);
    owner.mapped.items[0].buf.bytes[rig_.guard] = 0xd4;
    try std.testing.expectEqual(@as(u8, 0xd4), owner.mapped.items[0].buf.bytes[rig_.guard]);
    try std.testing.expectEqual(before + data.len + 2 * rig_.guard, hip.usage(false).host);

    Mock.fail_free = false;
    // This mock's failed free has no side effect, so this test can safely retry the retained allocation.
    owner.release_uncertain = false;
    try owner.deinitChecked();
    deinitialized = true;
    try std.testing.expectEqual(@as(usize, 2), Mock.free_calls);
    try std.testing.expectEqual(before, hip.usage(false).host);
}

fn runOneOptional(a: std.mem.Allocator, kernel: g.Kernel, seed: u64) !OptionalResult {
    if (kernel.init_error) |err| {
        if (isUnavailable(err)) {
            std.debug.print("N/A  {s}: mapped host memory unavailable during setup ({t})\n", .{ kernel.spec.name, err });
            return .unavailable;
        }
        std.debug.print("FAIL init {s}: {t}\n", .{ kernel.spec.name, err });
        return .failed;
    }
    defer if (kernel.vt.release) |release| release(kernel.ctx);
    const input_seed = g.inputSeed(seed, kernel.spec.name, kernel.input_group);
    var failed = false;
    for ([_]g.Gate{ .nonfinite, .repeat, .shapes, .sums }) |gate| {
        const verdict = g.one(a, gate, kernel, input_seed) catch |err| {
            if (isUnavailable(err)) {
                if (failed) {
                    std.debug.print("FAIL {t} {s}: mapped-host resource unavailable after a prior failure\n", .{ gate, kernel.spec.name });
                    return .failed;
                }
                std.debug.print("N/A  {t} {s}: mapped-host resources unavailable ({t})\n", .{ gate, kernel.spec.name, err });
                return .unavailable;
            }
            std.debug.print("FAIL {t} {s}: {t}\n", .{ gate, kernel.spec.name, err });
            failed = true;
            continue;
        };
        failed = failed or verdict == .fail;
    }
    return if (failed) .failed else .passed;
}

fn isUnavailable(err: anyerror) bool {
    return err == error.OutOfMemory or err == error.HostMappingUnsupported or err == error.HostMemoryExhausted;
}

fn probeStatus(r: *const hip.Runtime, operation: []const u8, status: hip.abi.Result) Probe {
    const detail = r.errorName(status);
    const unsupported = std.mem.eql(u8, detail, "hipErrorNotSupported");
    const exhausted = std.mem.eql(u8, detail, "hipErrorOutOfMemory") or std.mem.eql(u8, detail, "hipErrorMemoryAllocation");
    const kind: ?UnavailableKind = if (unsupported) .unsupported else if (exhausted) .resources else null;
    if (kind) |unavailable| {
        return .{ .unavailable = .{ .kind = unavailable, .operation = operation, .detail = detail } };
    }
    return .{ .failed = .{ .operation = operation, .detail = detail } };
}

fn ms(io: std.Io) i96 {
    return @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds(), std.time.ns_per_ms);
}
