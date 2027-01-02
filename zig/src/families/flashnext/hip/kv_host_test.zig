//! Deterministic fake-HIP regression tests for Flash Next `kv=host` mapped KV and `kv=device` invariance.
const std = @import("std");
const hip = @import("hip");
const abi = hip.abi;
const cache = @import("cache.zig");
const config = @import("../config.zig");
const exl3_admit = @import("exl3_admit.zig");
const kv_host = @import("kv_host.zig");
const model = @import("model.zig");
const snapshot = @import("snapshot.zig");

fn mockErrorName(_: abi.Result) callconv(.c) ?[*:0]const u8 {
    return "hipErrorInvalidValue";
}

const FakeHip = struct {
    const alias_base: u64 = 0x2000_0000;
    const cast_fn: abi.Function = @ptrFromInt(0x4000);
    const stream_handle: abi.Stream = @ptrFromInt(0x5000);
    const Fault = enum {
        none,
        mapping,
        misaligned_alias,
        kernel_read_sync,
        kernel_write_sync,
        kernel_tail_sync,
        kernel_noop,
        device_alloc_at,
    };

    const HostAlloc = struct { slice: []u8, dev_alias: u64 };
    const DevAlloc = struct { slice: []u8 };

    var fault: Fault = .none;
    var fail_dev_alloc_n: usize = 0;
    var host_allocs: [8]?HostAlloc = @splat(null);
    var dev_allocs: [16]?DevAlloc = @splat(null);
    var next_alias: u64 = alias_base;
    var host_malloc_calls: usize = 0;
    var host_malloc_flags: c_uint = 0;
    var host_get_dev_calls: usize = 0;
    var dev_alloc_calls: usize = 0;
    var kernel_reads: usize = 0;
    var kernel_writes: usize = 0;
    var pending_sync_err: bool = false;

    fn reset(f: Fault) hip.Runtime {
        for (host_allocs) |a| std.debug.assert(a == null);
        for (dev_allocs) |a| std.debug.assert(a == null);
        fault = f;
        fail_dev_alloc_n = 0;
        next_alias = alias_base;
        host_malloc_calls = 0;
        host_malloc_flags = 0;
        host_get_dev_calls = 0;
        dev_alloc_calls = 0;
        kernel_reads = 0;
        kernel_writes = 0;
        pending_sync_err = false;
        var r: hip.Runtime = undefined;
        r.api.hipGetErrorName = mockErrorName;
        r.api.hipHostMalloc = hostMalloc;
        r.api.hipHostFree = hostFree;
        r.api.hipHostGetDevicePointer = getDevicePtr;
        r.api.hipMalloc = devMalloc;
        r.api.hipFree = devFree;
        r.api.hipMemset = memset;
        r.api.hipMemcpyDtoD = copyDtoD;
        r.api.hipMemcpyHtoD = copyHtoD;
        r.api.hipMemcpyDtoH = copyDtoH;
        r.api.hipStreamSynchronize = sync;
        r.api.hipModuleLaunchKernel = launchKernel;
        return r;
    }

    fn launcherOf(r: *const hip.Runtime) hip.Launcher {
        var l: hip.Launcher = undefined;
        l.r = r;
        l.op.cast = .{ .r = r, .handle = cast_fn };
        return l;
    }

    fn findHostByPtr(p: u64) ?HostAlloc {
        for (host_allocs) |slot| if (slot) |a| if (@intFromPtr(a.slice.ptr) == p) return a;
        return null;
    }

    fn findHostByAlias(addr: u64, n: usize) ?struct { a: HostAlloc, off: usize } {
        for (host_allocs) |slot| if (slot) |a| {
            const end = a.dev_alias + a.slice.len;
            if (addr >= a.dev_alias and addr + n <= end) return .{ .a = a, .off = @intCast(addr - a.dev_alias) };
        };
        return null;
    }

    fn findDev(addr: u64, n: usize) ?struct { slice: []u8, off: usize } {
        for (dev_allocs) |slot| if (slot) |a| {
            const base = @intFromPtr(a.slice.ptr);
            if (addr >= base and addr + n <= base + a.slice.len) return .{ .slice = a.slice, .off = @intCast(addr - base) };
        };
        return null;
    }

    fn hostMalloc(out: *abi.DevicePtr, n: usize, flags: c_uint) callconv(.c) abi.Result {
        host_malloc_calls += 1;
        host_malloc_flags = flags;
        for (&host_allocs) |*slot| if (slot.* == null) {
            const mem = std.testing.allocator.alloc(u8, n) catch return 2;
            @memset(mem, 0xaa);
            const dev_alias = next_alias;
            next_alias += std.mem.alignForward(u64, n, 4096) + 4096;
            slot.* = .{ .slice = mem, .dev_alias = dev_alias };
            out.* = mem.ptr;
            return 0;
        };
        return 2;
    }

    fn hostFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        const addr = @intFromPtr(p);
        for (&host_allocs) |*slot| if (slot.*) |a| if (@intFromPtr(a.slice.ptr) == addr) {
            std.testing.allocator.free(a.slice);
            slot.* = null;
            return 0;
        };
        return 1;
    }

    fn getDevicePtr(out: *abi.DevicePtr, p: ?*anyopaque, flags: c_uint) callconv(.c) abi.Result {
        std.debug.assert(flags == 0);
        host_get_dev_calls += 1;
        if (fault == .mapping) return 700;
        const a = findHostByPtr(@intFromPtr(p)) orelse return 1;
        // Let allocMapped's 64-byte probe pass first so Storage's 16-byte alignment check runs.
        const bad_align = fault == .misaligned_alias and host_get_dev_calls >= 2;
        out.* = @ptrFromInt(if (bad_align) a.dev_alias + 8 else a.dev_alias);
        return 0;
    }

    fn devMalloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        dev_alloc_calls += 1;
        if (fault == .device_alloc_at and dev_alloc_calls == fail_dev_alloc_n) return 2;
        for (&dev_allocs) |*slot| if (slot.* == null) {
            const mem = std.testing.allocator.alloc(u8, n) catch return 2;
            @memset(mem, 0xcd);
            slot.* = .{ .slice = mem };
            out.* = mem.ptr;
            return 0;
        };
        return 2;
    }

    fn devFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        const addr = @intFromPtr(p);
        for (&dev_allocs) |*slot| if (slot.*) |a| if (@intFromPtr(a.slice.ptr) == addr) {
            std.testing.allocator.free(a.slice);
            slot.* = null;
            return 0;
        };
        return 1;
    }

    fn memset(dst: abi.DevicePtr, val: c_int, n: usize) callconv(.c) abi.Result {
        const d = findDev(@intFromPtr(dst), n) orelse return 700;
        @memset(d.slice[d.off..][0..n], @truncate(@as(u32, @bitCast(val))));
        return 0;
    }

    fn copyDtoD(dst: abi.DevicePtr, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        const s_addr = @intFromPtr(src);
        const d_addr = @intFromPtr(dst);
        if (findHostByAlias(s_addr, n)) |h| {
            const d = findDev(d_addr, n) orelse return 700;
            @memcpy(d.slice[d.off..][0..n], h.a.slice[h.off..][0..n]);
            return 0;
        }
        if (findHostByAlias(d_addr, n)) |h| {
            const s = findDev(s_addr, n) orelse return 700;
            @memcpy(h.a.slice[h.off..][0..n], s.slice[s.off..][0..n]);
            return 0;
        }
        const s = findDev(s_addr, n) orelse return 700;
        const d = findDev(d_addr, n) orelse return 700;
        @memcpy(d.slice[d.off..][0..n], s.slice[s.off..][0..n]);
        return 0;
    }

    fn copyHtoD(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
        const d = findDev(@intFromPtr(dst), n) orelse return 700;
        @memcpy(d.slice[d.off..][0..n], src[0..n]);
        return 0;
    }

    fn copyDtoH(dst: [*]u8, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        const s = findDev(@intFromPtr(src), n) orelse return 700;
        @memcpy(dst[0..n], s.slice[s.off..][0..n]);
        return 0;
    }

    fn sync(s: abi.Stream) callconv(.c) abi.Result {
        if (s != null) {
            std.debug.assert(s == stream_handle);
            if (pending_sync_err) {
                pending_sync_err = false;
                return 700;
            }
        }
        return 0;
    }

    fn launchKernel(
        func: abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        stream: abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        std.debug.assert(func == cast_fn and stream == stream_handle);
        const args = params orelse return 1;
        const src = @as(*align(1) const u64, @ptrCast(args[0].?)).*;
        const skind = @as(*align(1) const c_int, @ptrCast(args[1].?)).*;
        const dst = @as(*align(1) const u64, @ptrCast(args[2].?)).*;
        const dkind = @as(*align(1) const c_int, @ptrCast(args[3].?)).*;
        const words: usize = @intCast(@as(*align(1) const c_longlong, @ptrCast(args[4].?)).*);
        if (skind != 0 or dkind != 0 or words == 0) return 1;
        const n = words * @sizeOf(f32);
        if (findHostByAlias(src, n)) |h| {
            const d = findDev(dst, n) orelse return 700;
            kernel_reads += 1;
            if (fault == .kernel_read_sync or (fault == .kernel_tail_sync and h.off > 0)) {
                pending_sync_err = true;
                return 0;
            }
            if (fault == .kernel_noop) return 0;
            @memcpy(d.slice[d.off..][0..n], h.a.slice[h.off..][0..n]);
            return 0;
        }
        if (findHostByAlias(dst, n)) |h| {
            const s = findDev(src, n) orelse return 700;
            kernel_writes += 1;
            if (fault == .kernel_write_sync) {
                pending_sync_err = true;
                return 0;
            }
            if (fault == .kernel_noop) return 0;
            @memcpy(h.a.slice[h.off..][0..n], s.slice[s.off..][0..n]);
            return 0;
        }
        return 700;
    }

    fn expectClean(before: hip.Usage) !void {
        for (host_allocs) |a| try std.testing.expect(a == null);
        for (dev_allocs) |a| try std.testing.expect(a == null);
        const after = hip.usage(false);
        try std.testing.expectEqual(before.device, after.device);
        try std.testing.expectEqual(before.host, after.host);
    }
};

fn tinyDims() model.Dims {
    return .{
        .hidden = 16,
        .streams = 2,
        .low = 4,
        .vocab = 32,
        .layers = 4,
        .eps = 1e-6,
        .heads = 2,
        .kv_heads = 2,
        .head_dim = 16,
        .rotary = 8,
        .theta = 10000.0,
        .key_heads = 1,
        .value_heads = 1,
        .key_dim = 8,
        .value_dim = 8,
        .conv = 4,
        .index_heads = 1,
        .index_dim = 8,
        .index_ratio = 4,
        .index_top = 8,
        .ple_dim = 8,
        .ple_taps = 2,
        .ngram = 1,
        .vocab_rows = 32,
        .gate = .silu,
    };
}

const tiny_kinds = [_]bool{ true, false, true, false };

test "HIP kv=host: caches use mapped hipHostGetDevicePointer alias for sparse KV and VRAM for linear state" {
    const before = hip.usage(false);
    var r = FakeHip.reset(.none);
    const l = FakeHip.launcherOf(&r);
    const stream: hip.Stream = .{ .r = &r, .handle = FakeHip.stream_handle };
    const dims = tinyDims();
    const layout = cache.Layout.of(dims, &tiny_kinds, 64, .bf16);
    {
        var c = try cache.Caches.initHost(std.testing.allocator, &r, &l, stream, dims, &tiny_kinds, 64, .bf16, 2, 0);
        defer c.deinit(std.testing.allocator);
        try std.testing.expectEqual(abi.host_malloc_portable | abi.host_malloc_mapped, FakeHip.host_malloc_flags);
        try std.testing.expect(c.host_kv != null);
        const hk = c.host_kv.?;
        try std.testing.expect(hk.dev == FakeHip.alias_base and hk.dev != @intFromPtr(hk.host.bytes.ptr));
        try std.testing.expectEqual(hk.dev, c.sparseBase());
        try std.testing.expectEqual(c.mem.base(), c.restBase());
        try std.testing.expectEqual(layout.restBytes(), c.mem.len);
        try std.testing.expectEqual(layout.sparse * layout.sparseBytes(), hk.host.bytes.len);
        try std.testing.expectEqual(@as(usize, 2), FakeHip.kernel_reads);
        try std.testing.expectEqual(@as(usize, 2), FakeHip.kernel_writes);
        for ([_]usize{ 1, 3 }, 0..) |layer, slot| {
            const sv = c.sparse(layer);
            const expected = hk.dev + slot * layout.sparseBytes();
            try std.testing.expectEqual(expected, sv.k);
            try std.testing.expectEqual(expected + layout.kv_bytes, sv.v);
            try std.testing.expectEqual(expected + 2 * layout.kv_bytes, sv.raw);
            try std.testing.expectEqual(expected + 2 * layout.kv_bytes + layout.raw_bytes, sv.pooled);
        }
        const linear_stride = layout.conv_bytes + layout.state_bytes;
        for ([_]usize{ 0, 2 }, 0..) |layer, slot| {
            const lv = c.linearAt(layer);
            try std.testing.expectEqual(c.mem.base() + slot * linear_stride, lv.conv);
            try std.testing.expectEqual(lv.conv + layout.conv_bytes, lv.state);
        }
        try std.testing.expectEqual(c.mem.base() + layout.linear * linear_stride, c.tail());
        for (hk.host.bytes) |b| try std.testing.expectEqual(@as(u8, 0), b);
        @memset(hk.host.bytes, 0x55);
        try c.reset(9);
        for (hk.host.bytes) |b| try std.testing.expectEqual(@as(u8, 0), b);
        try std.testing.expectEqual([2]i64{ 9, 9 }, c.history);
    }
    try FakeHip.expectClean(before);
}

test "HIP kv=host: admission and cache init release all host and device memory on every fault path" {
    const faults = [_]FakeHip.Fault{ .mapping, .misaligned_alias, .kernel_read_sync, .kernel_write_sync, .kernel_tail_sync, .kernel_noop };
    for (faults) |f| {
        const before = hip.usage(false);
        var r = FakeHip.reset(f);
        const l = FakeHip.launcherOf(&r);
        const stream: hip.Stream = .{ .r = &r, .handle = FakeHip.stream_handle };
        try std.testing.expectError(error.MappedHostProbeFailed, kv_host.admit(&r, &l, stream));
        try FakeHip.expectClean(before);
    }
    // Fail DeviceBuffer.alloc for mem, window, and cin after host_kv succeeds (probes use allocs 1 and 2).
    for ([_]usize{ 3, 4, 5 }) |fail_at| {
        const before = hip.usage(false);
        var r = FakeHip.reset(.device_alloc_at);
        FakeHip.fail_dev_alloc_n = fail_at;
        const l = FakeHip.launcherOf(&r);
        const stream: hip.Stream = .{ .r = &r, .handle = FakeHip.stream_handle };
        try std.testing.expectError(
            error.HipFailed,
            cache.Caches.initHost(std.testing.allocator, &r, &l, stream, tinyDims(), &tiny_kinds, 64, .bf16, 2, 0),
        );
        try FakeHip.expectClean(before);
    }
}

test "HIP kv=host: kv=device stays byte-identical with zero host allocations and unchanged sparse/linear addresses" {
    const before = hip.usage(false);
    var r = FakeHip.reset(.none);
    const dims = tinyDims();
    const layout = cache.Layout.of(dims, &tiny_kinds, 64, .bf16);
    {
        var c = try cache.Caches.initWith(std.testing.allocator, &r, dims, &tiny_kinds, 64, .bf16, 2, 0, null);
        defer c.deinit(std.testing.allocator);
        try std.testing.expect(c.host_kv == null);
        try std.testing.expectEqual(@as(usize, 0), FakeHip.host_malloc_calls);
        try std.testing.expectEqual(layout.bytes(), c.mem.len);
        try std.testing.expectEqual(c.mem.base(), c.sparseBase());
        try std.testing.expectEqual(c.mem.base() + layout.sparse * layout.sparseBytes(), c.restBase());
        try std.testing.expectEqual(c.mem.base() + layout.sparseBytes(), c.sparse(3).k);
        const linear_stride = layout.conv_bytes + layout.state_bytes;
        try std.testing.expectEqual(c.mem.base() + layout.sparse * layout.sparseBytes() + linear_stride, c.linearAt(2).conv);
    }
    try FakeHip.expectClean(before);
}

test "HIP kv=host: snapshots save and restore both mapped host sparse KV and VRAM linear state" {
    const before = hip.usage(false);
    var r = FakeHip.reset(.none);
    const l = FakeHip.launcherOf(&r);
    const stream: hip.Stream = .{ .r = &r, .handle = FakeHip.stream_handle };
    const dims = tinyDims();
    {
        var src = try cache.Caches.initHost(std.testing.allocator, &r, &l, stream, dims, &tiny_kinds, 64, .bf16, 2, 0);
        defer src.deinit(std.testing.allocator);
        var dst = try cache.Caches.initHost(std.testing.allocator, &r, &l, stream, dims, &tiny_kinds, 64, .bf16, 2, 0);
        defer dst.deinit(std.testing.allocator);
        for (src.host_kv.?.host.bytes, 0..) |*b, i| b.* = @truncate(i *% 13 +% 3);
        const rest_pat = try std.testing.allocator.alloc(u8, src.mem.len);
        defer std.testing.allocator.free(rest_pat);
        for (rest_pat, 0..) |*b, i| b.* = @truncate(i *% 7 +% 1);
        try src.mem.upload(0, rest_pat);
        src.len = 16;
        src.pooled = 4;
        src.history = .{ 11, 22 };
        const saved = try snapshot.save(std.testing.allocator, .{ .d = &r }, stream, &src, null, 16, dims.index_ratio);
        defer snapshot.drop(std.testing.allocator, saved);
        try snapshot.restoreAgreed(std.testing.allocator, .{ .d = &r }, stream, saved, &dst, null, dims.index_ratio, 2, null);
        try std.testing.expectEqual(@as(usize, 16), dst.len);
        try std.testing.expectEqual([2]i64{ 11, 22 }, dst.history);
        const got_rest = try std.testing.allocator.alloc(u8, dst.mem.len);
        defer std.testing.allocator.free(got_rest);
        try dst.mem.download(0, got_rest);
        try std.testing.expectEqualSlices(u8, rest_pat, got_rest);
        const row_k = 16 * dims.head_dim * 2;
        try std.testing.expectEqualSlices(u8, src.host_kv.?.host.bytes[0..row_k], dst.host_kv.?.host.bytes[0..row_k]);
    }
    try FakeHip.expectClean(before);
}

test "HIP kv=host: EXL3 admission admits long context on 32 GiB VRAM while kv=device stays VRAM-bounded" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const gib: u64 = 1 << 30;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"metadata\": {\"total_size\": 24000000000}, \"weight_map\": {");
    for ([_][]const u8{
        "model.language_model.embed_tokens.weight",
        "lm_head.trellis",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    }) |n| try out.print(a, "\"{s}\": \"m.safetensors\",", .{n});
    var buf: [128]u8 = undefined;
    for (0..c.layers) |i| {
        const stem = try @import("tensors.zig").transformers.layerName(&buf, i);
        for ([_][]const u8{
            "attn_hyper_connection.hc_norm.weight", "mlp_hyper_connection.hc_norm.weight",
            "mlp.gate.weight",                      "mlp.shared_expert.down_proj.trellis",
            "mlp.experts.0.gate_proj.trellis",      "linear_attn.in_proj_qkv.trellis",
            "self_attn.q_proj.trellis",             "ple.key_proj.weight",
        }) |p| try out.print(a, "\"{s}.{s}\": \"m.safetensors\",", .{ stem, p });
        try out.print(a, "\"{s}.mlp.experts.{d}.down_proj.trellis\": \"m.safetensors\",", .{ stem, c.experts - 1 });
    }
    out.items[out.items.len - 1] = '}';
    try out.append(a, '}');
    var missing: []const u8 = "";
    const dev_fit = try exl3_admit.admitWithKv(a, &c, out.items, 1, 460800, 29 * gib, 2 * gib, false, &missing);
    const host_fit = try exl3_admit.admitWithKv(a, &c, out.items, 1, 460800, 29 * gib, 2 * gib, true, &missing);
    try std.testing.expect(!dev_fit.fits);
    try std.testing.expect(host_fit.fits);
    try std.testing.expect(host_fit.host > dev_fit.host);
}

test "HIP kv=host: cache pool tracks mapped host device pointer and resets both tiers without reallocating" {
    const before = hip.usage(false);
    var r = FakeHip.reset(.none);
    const l = FakeHip.launcherOf(&r);
    const stream: hip.Stream = .{ .r = &r, .handle = FakeHip.stream_handle };
    const dims = tinyDims();
    const Maker = struct {
        r: *const hip.Runtime,
        l: *const hip.Launcher,
        s: hip.Stream,
        dims: model.Dims,
        made: usize = 0,
        pub fn caches(m: *@This(), cap: usize) !cache.Caches {
            m.made += 1;
            return cache.Caches.initHost(std.testing.allocator, m.r, m.l, m.s, m.dims, &tiny_kinds, cap, .bf16, 2, 0);
        }
    };
    {
        var pool: cache.Pool = .{};
        defer pool.deinit(std.testing.allocator);
        var maker: Maker = .{ .r = &r, .l = &l, .s = stream, .dims = dims };
        var c = try pool.lease(std.testing.allocator, 0, stream, 2, 64, &maker);
        const first_dev = c.host_kv.?.dev;
        try std.testing.expect(pool.holds(&c));
        var foreign = c;
        foreign.host_kv.?.dev += 4096;
        try std.testing.expect(!pool.holds(&foreign));
        @memset(c.host_kv.?.host.bytes, 0x77);
        c.len = 9;
        pool.unlease(c);
        c = try pool.lease(std.testing.allocator, 0, stream, 2, 64, &maker);
        try std.testing.expectEqual(@as(usize, 1), maker.made);
        try std.testing.expectEqual(first_dev, c.host_kv.?.dev);
        try std.testing.expectEqual(@as(usize, 0), c.len);
        for (c.host_kv.?.host.bytes) |b| try std.testing.expectEqual(@as(u8, 0), b);
        pool.unlease(c);
    }
    try FakeHip.expectClean(before);
}
