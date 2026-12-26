//! Opt-in Inkling 2 Mini CUDA boot VRAM packer (TF_INKLING2_PACK_VRAM=1, default 0) over cuda.pack.Pack.
const std = @import("std");
const builtin = @import("builtin");
const quiet = @import("builtin").is_test;
const cuda = @import("cuda");
const sys = @import("sys");
const env = sys.environment;

/// Active BootPack on this thread so transient boot allocations can pause packing without disturbing other hooks.
threadlocal var active_pack: ?*BootPack = null;

/// Return whether opt-in Inkling 2 Mini CUDA boot VRAM packing is enabled (default false).
pub fn enabled() env.Error!bool {
    return env.read(bool, "TF_INKLING2_PACK_VRAM", false);
}

/// Pause the active BootPack (if installed and open) without touching non-BootPack hooks such as test recorders.
pub fn pause() ?*BootPack {
    const bp = active_pack orelse return null;
    if (!bp.pack.open) return null;
    bp.end();
    return bp;
}

/// Resume a BootPack previously paused by `pause()`.
pub fn resumePack(saved: ?*BootPack) void {
    const bp = saved orelse return;
    bp.begin();
}

/// Run `func` with any active BootPack paused; custom non-BootPack hooks remain installed and unaffected.
pub fn callPaused(comptime func: anytype, args: anytype) @TypeOf(@call(.auto, func, args)) {
    const saved = pause();
    defer resumePack(saved);
    return @call(.auto, func, args);
}

/// Heap-owned boot packer with a stable address for cuda.pack.Pack's memory.Hook and backend pointers.
pub const BootPack = struct {
    vmm: cuda.arena.Vmm = undefined,
    plain: cuda.arena.Plain = undefined,
    pack: cuda.pack.Pack = undefined,
    vmm_open: bool = false,
    primary_range: ?[2]u64 = null,
    primary_release: ?cuda.arena.Backend = null,
    fallback_release: ?cuda.arena.Backend = null,
    driver: ?*const cuda.Driver = null,

    /// Reserve a disjoint VMM virtual range (2x device VRAM) with automatic cuMemAlloc-segment fallback.
    pub fn init(gpa: std.mem.Allocator, ctx: *const cuda.Context) !*BootPack {
        const d = ctx.d;
        var total: usize = 0;
        try d.check(d.api.cuDeviceTotalMem_v2(&total, ctx.device), "cuDeviceTotalMem");
        const bp = try gpa.create(BootPack);
        errdefer gpa.destroy(bp);
        bp.* = .{
            .plain = .{ .d = d },
            .driver = d,
        };
        const va_bytes: usize = @max(total *| 2, 1 << 30);
        if (comptime builtin.os.tag == .windows) {
            if (!quiet) std.log.warn("Inkling 2 Mini VRAM pack: CUDA VMM unavailable on Windows; packing on cuMemAlloc segments", .{});
            bp.fallback_release = bp.plain.backend();
            bp.pack = cuda.pack.Pack.init(gpa, bp.fallback_release.?);
            bp.pack.contiguous = false;
        } else if (cuda.arena.Vmm.open(d, ctx.device, va_bytes)) |v| {
            bp.vmm = v;
            bp.vmm_open = true;
            bp.primary_range = .{ bp.vmm.va, bp.vmm.va + bp.vmm.va_len };
            bp.primary_release = bp.vmm.backend();
            bp.fallback_release = bp.plain.backend();
            bp.pack = cuda.pack.Pack.init(gpa, bp.primary_release.?);
            bp.pack.fallback = bp.fallback_release;
        } else |e| {
            if (!quiet) std.log.warn("Inkling 2 Mini VRAM pack: CUDA VMM unavailable ({t}); packing on cuMemAlloc segments", .{e});
            bp.fallback_release = bp.plain.backend();
            bp.pack = cuda.pack.Pack.init(gpa, bp.fallback_release.?);
            bp.pack.contiguous = false;
        }
        return bp;
    }

    /// Construct a BootPack over injected backends for deterministic CPU host unit tests.
    pub fn initForTest(
        gpa: std.mem.Allocator,
        primary: cuda.arena.Backend,
        primary_range: ?[2]u64,
        fallback: ?cuda.arena.Backend,
        contiguous: bool,
    ) !*BootPack {
        const bp = try gpa.create(BootPack);
        errdefer gpa.destroy(bp);
        bp.* = .{
            .primary_range = primary_range,
            .primary_release = primary,
            .fallback_release = fallback,
            .pack = cuda.pack.Pack.init(gpa, primary),
        };
        bp.pack.fallback = fallback;
        bp.pack.contiguous = contiguous;
        return bp;
    }

    /// Install the hook and open packing for a boot or startup-reserve phase.
    pub fn begin(bp: *BootPack) void {
        bp.pack.install();
        bp.pack.begin();
        active_pack = bp;
    }

    /// Seal packing and uninstall the hook so runtime allocations and graph captures bypass Pack.
    pub fn end(bp: *BootPack) void {
        bp.pack.end();
        bp.pack.uninstall();
        if (active_pack == bp) active_pack = null;
    }

    /// Log cumulative packing stats after a boot phase, warning if any packed buffer was freed during boot.
    pub fn logSummary(bp: *const BootPack, phase: []const u8) void {
        if (quiet) return;
        const p = &bp.pack;
        const gib_val = @as(f64, @floatFromInt(p.stats.bytes)) / (1 << 30);
        const slack_mib = @as(f64, @floatFromInt(p.slack())) / (1 << 20);
        std.log.info(
            "Inkling 2 Mini VRAM pack ({s}): {d} boot buffers packed, {d:.2} GiB in {d} mapping(s), {d:.2} MiB slack, {d} freed during boot",
            .{ phase, p.stats.buffers, gib_val, p.segments.items.len, slack_mib, p.stats.freed },
        );
        if (bp.vmm_open) if (bp.vmm.failed) |f| {
            std.log.warn(
                "Inkling 2 Mini VRAM pack ({s}): VMM chunk failed ({s}: CUresult {d}); fell back to cuMemAlloc segments of {d} MiB",
                .{ phase, f.call, f.code, p.seg_min >> 20 },
            );
        };
        if (p.stats.freed > 0) {
            std.log.warn(
                "Inkling 2 Mini VRAM pack ({s}): {d} packed buffer(s) freed during boot (unguarded transient allocation)",
                .{ phase, p.stats.freed },
            );
        }
        if (p.stats.buffers == 0) {
            std.log.warn(
                "Inkling 2 Mini VRAM pack ({s}): packed 0 buffers (every boot buffer fell back to cuMemAlloc)",
                .{phase},
            );
        }
    }

    /// Called last at teardown, after drafter, backend, model, kernels, and weights have freed their buffers.
    pub fn deinit(bp: *BootPack, gpa: std.mem.Allocator) void {
        bp.end();
        if (bp.driver) |d| _ = d.api.cuCtxSynchronize();
        for (bp.pack.segments.items) |s| {
            const be = if (bp.primary_range) |r|
                (if (s[0] >= r[0] and s[0] < r[1]) bp.primary_release.? else bp.fallback_release orelse bp.primary_release.?)
            else
                bp.fallback_release orelse bp.primary_release.?;
            be.release(be.ctx, s[0], @intCast(s[1]));
        }
        bp.pack.deinit();
        if (comptime builtin.os.tag != .windows) if (bp.vmm_open) bp.vmm.close();
        gpa.destroy(bp);
    }
};

const FakeVmmBackend = struct {
    base: u64 = 0x100_0000_0000,
    next: u64 = 0x100_0000_0000,
    va_len: u64 = 64 << 30,
    granularity: usize = 2 << 20,
    fail_after_chunks: ?u32 = null,
    chunks_made: u32 = 0,
    live_bytes: u64 = 0,
    releases: u32 = 0,
    release_order_ref: ?*std.ArrayList(u8) = null,
    release_tag: u8 = 'V',
    gap: bool = false,

    fn range(f: *const FakeVmmBackend) [2]u64 {
        return .{ f.base, f.base + f.va_len };
    }

    fn backend(f: *FakeVmmBackend) cuda.arena.Backend {
        return .{ .ctx = f, .granularity = f.granularity, .chunk = chunk, .release = release, .name = "fake-vmm" };
    }

    fn chunk(ctx: *anyopaque, len: usize) ?u64 {
        const f: *FakeVmmBackend = @ptrCast(@alignCast(ctx));
        if (f.fail_after_chunks) |lim| if (f.chunks_made >= lim) return null;
        if (f.gap) f.next += 4096;
        if (f.next + len > f.base + f.va_len) return null;
        const at = f.next;
        f.next += len;
        f.chunks_made += 1;
        f.live_bytes += len;
        return at;
    }

    fn release(ctx: *anyopaque, _: u64, len: usize) void {
        const f: *FakeVmmBackend = @ptrCast(@alignCast(ctx));
        f.live_bytes -= len;
        f.releases += 1;
        if (f.release_order_ref) |log| log.appendAssumeCapacity(f.release_tag);
    }
};

test "cuda_pack: TF_INKLING2_PACK_VRAM defaults off, accepts 0 or 1, and rejects invalid values" {
    const t = std.testing;
    const prev = if (sys.getenv("TF_INKLING2_PACK_VRAM")) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer {
        if (prev) |v| {
            _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", v.ptr, 1);
            t.allocator.free(v);
        } else {
            _ = sys.env.unsetenv("TF_INKLING2_PACK_VRAM");
        }
    }

    _ = sys.env.unsetenv("TF_INKLING2_PACK_VRAM");
    try t.expect(!try enabled());

    _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", "", 1);
    try t.expect(!try enabled());

    _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", "0", 1);
    try t.expect(!try enabled());

    _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", "1", 1);
    try t.expect(try enabled());

    for ([_][:0]const u8{ "2", "-1", "true", "false", "yes", "on" }) |bad| {
        _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", bad.ptr, 1);
        try t.expectError(error.InvalidEnvironment, enabled());
    }
}

test "cuda_pack: boot and reserve phases pack 512B-aligned, callPaused guards transients with 0 leak, freed last" {
    const t = std.testing;
    const MockDriver = struct {
        var next: cuda.abi.DevicePtr = 0x200_0000_0000;
        var alloc_calls: usize = 0;
        var free_calls: usize = 0;

        fn reset() void {
            next = 0x200_0000_0000;
            alloc_calls = 0;
            free_calls = 0;
        }
        fn memAlloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
            alloc_calls += 1;
            p.* = next;
            next += std.mem.alignForward(usize, len, 256);
            return cuda.abi.success;
        }
        fn memFree(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            free_calls += 1;
            return cuda.abi.success;
        }
        fn allocTransient(drv: *const cuda.Driver, len: usize) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(drv, len);
        }
    };
    MockDriver.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = MockDriver.memAlloc;
    d.api.cuMemFree_v2 = MockDriver.memFree;

    var order_buf: [8]u8 = undefined;
    var order: std.ArrayList(u8) = .initBuffer(&order_buf);
    var vmm_be: FakeVmmBackend = .{ .release_order_ref = &order, .release_tag = 'P' };
    var plain_be: FakeVmmBackend = .{ .base = 0x300_0000_0000, .next = 0x300_0000_0000, .gap = true };

    const bp = try BootPack.initForTest(t.allocator, vmm_be.backend(), vmm_be.range(), plain_be.backend(), true);
    var bp_freed = false;
    defer if (!bp_freed) bp.deinit(t.allocator);

    try t.expect(cuda.memory.currentHook() == null);

    var target_bufs: std.ArrayList(cuda.DeviceBuffer) = .empty;
    defer {
        for (target_bufs.items) |*b| b.free();
        target_bufs.deinit(t.allocator);
    }
    var drafter_bufs: std.ArrayList(cuda.DeviceBuffer) = .empty;
    defer {
        for (drafter_bufs.items) |*b| b.free();
        drafter_bufs.deinit(t.allocator);
    }
    var logical_total: u64 = 0;
    var rounded_2mib_total: u64 = 0;

    // Phase 1: open() packs scratch and backend buffers while pausing transient slot-0 cache setup.
    bp.begin();
    try t.expect(cuda.memory.currentHook() != null);
    for ([_]usize{ 6_401_856, 102_429_696, 37_748_736, 16_777_216 }) |sz| {
        const b = try cuda.DeviceBuffer.alloc(&d, sz);
        try t.expectEqual(@as(u64, 0), b.ptr % 512);
        try t.expect(b.owner != null);
        try target_bufs.append(t.allocator, b);
        logical_total += sz;
        rounded_2mib_total += if (sz > (1 << 20)) std.mem.alignForward(u64, sz, 2 << 20) else sz;
    }
    var transient_slot0 = try callPaused(MockDriver.allocTransient, .{ &d, 20_447_232 });
    try t.expect(transient_slot0.owner == null);
    try t.expectEqual(@as(usize, 1), MockDriver.alloc_calls);
    try t.expect(cuda.memory.currentHook() != null);
    bp.end();
    try t.expect(cuda.memory.currentHook() == null);

    // Phase 2: openDrafter() packs DFlash2 scratch + lane 0 rings (4.25 MiB each -> 1.75 MiB slack each unpacked).
    bp.begin();
    for (0..10) |_| {
        const ring_sz: usize = 2176 * 1024 * 2;
        const b = try cuda.DeviceBuffer.alloc(&d, ring_sz);
        try t.expectEqual(@as(u64, 0), b.ptr % 512);
        try t.expect(b.owner != null);
        try drafter_bufs.append(t.allocator, b);
        logical_total += ring_sz;
        rounded_2mib_total += std.mem.alignForward(u64, ring_sz, 2 << 20);
    }
    bp.end();
    try t.expect(cuda.memory.currentHook() == null);

    // Phase 3: reserve(8) drops unpacked slot 0 first, then packs permanent 8 slots and remaining 70 DFlash2 rings.
    transient_slot0.free();
    try t.expectEqual(@as(usize, 1), MockDriver.free_calls);
    try t.expectEqual(@as(u64, 0), bp.pack.stats.freed);

    bp.begin();
    for (0..8) |_| {
        for ([_]usize{ 3_833_856, 20_447_232, 800_232 }) |sz| {
            const b = try cuda.DeviceBuffer.alloc(&d, sz);
            try t.expectEqual(@as(u64, 0), b.ptr % 512);
            try target_bufs.append(t.allocator, b);
            logical_total += sz;
            rounded_2mib_total += if (sz > (1 << 20)) std.mem.alignForward(u64, sz, 2 << 20) else sz;
        }
    }
    bp.end();

    bp.begin();
    for (0..70) |_| {
        const ring_sz: usize = 2176 * 1024 * 2;
        const b = try cuda.DeviceBuffer.alloc(&d, ring_sz);
        try t.expectEqual(@as(u64, 0), b.ptr % 512);
        try drafter_bufs.append(t.allocator, b);
        logical_total += ring_sz;
        rounded_2mib_total += std.mem.alignForward(u64, ring_sz, 2 << 20);
    }
    bp.end();
    try t.expect(cuda.memory.currentHook() == null);
    try t.expectEqual(@as(u64, 0), bp.pack.stats.freed);

    // All four phases share one contiguous VMM mapping, reclaiming >145 MiB of 2 MiB granule slack.
    try t.expectEqual(@as(usize, 1), bp.pack.segments.items.len);
    try t.expectEqual(logical_total, bp.pack.stats.bytes);
    try t.expect(bp.pack.slack() < (3 << 20));
    try t.expect(rounded_2mib_total - logical_total > (145 << 20));

    // Phase 4: serving runtime allocations bypass Pack completely.
    const mapped_before_serve = bp.pack.stats.mapped;
    var runtime_snap = try cuda.DeviceBuffer.alloc(&d, 3 << 20);
    try t.expect(runtime_snap.owner == null);
    try t.expectEqual(@as(usize, 2), MockDriver.alloc_calls);
    try t.expectEqual(mapped_before_serve, bp.pack.stats.mapped);
    runtime_snap.free();
    try t.expectEqual(@as(usize, 2), MockDriver.free_calls);

    // Phase 5: teardown releases drafter, then target, then BootPack last.
    for (drafter_bufs.items) |*b| b.free();
    drafter_bufs.clearRetainingCapacity();
    order.appendAssumeCapacity('D');
    try t.expect(vmm_be.live_bytes > 0);

    for (target_bufs.items) |*b| b.free();
    target_bufs.clearRetainingCapacity();
    order.appendAssumeCapacity('M');
    try t.expect(vmm_be.live_bytes > 0);

    bp.deinit(t.allocator);
    bp_freed = true;
    try t.expectEqualStrings("DMP", order.items);
    try t.expectEqual(@as(u64, 0), vmm_be.live_bytes);
    try t.expectEqual(@as(u64, 0), plain_be.live_bytes);
    try t.expectEqual(@as(u32, 1), vmm_be.releases);
    try t.expectEqual(MockDriver.alloc_calls, MockDriver.free_calls);
}

test "cuda_pack: callPaused leaves non-BootPack hooks installed and untouched" {
    const t = std.testing;
    const Custom = struct {
        allocs: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.allocs += 1;
            const p = c.next;
            c.next += std.mem.alignForward(u64, len, 512);
            return p;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
        fn run(drv: *const cuda.Driver) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(drv, 4096);
        }
    };
    const prev = cuda.memory.currentHook();
    var custom: Custom = .{};
    cuda.memory.setHook(.{ .ctx = &custom, .alloc = Custom.alloc, .free = Custom.free });
    defer cuda.memory.setHook(prev);

    const fake_drv: *const cuda.Driver = @ptrFromInt(0x1000);
    var b = try callPaused(Custom.run, .{fake_drv});
    defer b.free();
    try t.expectEqual(@as(usize, 1), custom.allocs);
    try t.expect(cuda.memory.currentHook() != null);
}

test "cuda_pack: VMM chunk failure falls back to Plain backend and releases every segment to its owner" {
    const t = std.testing;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    var vmm_be: FakeVmmBackend = .{ .fail_after_chunks = 1 };
    var plain_be: FakeVmmBackend = .{ .base = 0x300_0000_0000, .next = 0x300_0000_0000, .gap = true };

    const bp = try BootPack.initForTest(t.allocator, vmm_be.backend(), vmm_be.range(), plain_be.backend(), true);
    bp.pack.seg_min = 4 << 20;
    bp.begin();

    var b1 = try cuda.DeviceBuffer.alloc(&d, 1 << 20);
    var b2 = try cuda.DeviceBuffer.alloc(&d, 3 << 20);
    try t.expectEqual(@as(u64, 0), b1.ptr % 512);
    try t.expectEqual(@as(u64, 0), b2.ptr % 512);
    try t.expect(b1.ptr >= vmm_be.base and b1.ptr < vmm_be.base + vmm_be.va_len);
    try t.expect(b2.ptr >= plain_be.base and b2.ptr < plain_be.base + plain_be.va_len);
    try t.expectEqual(@as(u64, 1), bp.pack.stats.fell_back);
    try t.expectEqual(@as(usize, 2), bp.pack.segments.items.len);

    bp.end();
    try t.expect(cuda.memory.currentHook() == null);

    b2.free();
    b1.free();
    bp.deinit(t.allocator);

    try t.expectEqual(@as(u64, 0), vmm_be.live_bytes);
    try t.expectEqual(@as(u64, 0), plain_be.live_bytes);
    try t.expectEqual(@as(u32, 1), vmm_be.releases);
    try t.expectEqual(@as(u32, 1), plain_be.releases);
}
