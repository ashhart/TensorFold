//! Level Zero opened with dlopen and no C header: only the entries the XPU backend uses; a missing symbol fails closed.
const std = @import("std");

pub const H = ?*anyopaque;
pub const Error = error{ LoaderUnavailable, MissingSymbol, ZeFailed, NoDevice, OutOfMemory };

pub const Api = struct {
    zeInit: *const fn (u32) callconv(.c) u32,
    zeDriverGet: *const fn (*u32, ?[*]H) callconv(.c) u32,
    zeDeviceGet: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zeDeviceGetProperties: *const fn (H, *DeviceProperties) callconv(.c) u32,
    zeContextCreate: *const fn (H, *const ContextDesc, *H) callconv(.c) u32,
    zeCommandQueueCreate: *const fn (H, H, *const QueueDesc, *H) callconv(.c) u32,
    zeCommandQueueExecuteCommandLists: *const fn (H, u32, [*]H, H) callconv(.c) u32,
    zeCommandQueueSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeCommandQueueDestroy: *const fn (H) callconv(.c) u32,
    zeCommandListCreate: *const fn (H, H, *const ListDesc, *H) callconv(.c) u32,
    zeCommandListCreateImmediate: *const fn (H, H, *const QueueDesc, *H) callconv(.c) u32,
    zeCommandListClose: *const fn (H) callconv(.c) u32,
    zeCommandListReset: *const fn (H) callconv(.c) u32,
    zeCommandListHostSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeCommandListAppendLaunchKernel: *const fn (H, H, *const GroupCount, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendMemoryCopy: *const fn (H, ?*anyopaque, ?*const anyopaque, usize, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendBarrier: *const fn (H, H, u32, ?[*]H) callconv(.c) u32,
    zeCommandListAppendSignalEvent: *const fn (H, H) callconv(.c) u32,
    zeCommandListAppendWaitOnEvents: *const fn (H, u32, [*]H) callconv(.c) u32,
    zeCommandListAppendEventReset: *const fn (H, H) callconv(.c) u32,
    zeDeviceCanAccessPeer: *const fn (H, H, *u8) callconv(.c) u32,
    zeContextMakeMemoryResident: *const fn (H, H, ?*anyopaque, usize) callconv(.c) u32,
    zeMemAllocDevice: *const fn (H, *const DeviceAllocDesc, usize, usize, H, *?*anyopaque) callconv(.c) u32,
    zeMemAllocHost: *const fn (H, *const HostAllocDesc, usize, usize, *?*anyopaque) callconv(.c) u32,
    zeMemFree: *const fn (H, ?*anyopaque) callconv(.c) u32,
    zeModuleCreate: *const fn (H, H, *const ModuleDesc, *H, ?*H) callconv(.c) u32,
    zeKernelCreate: *const fn (H, *const KernelDesc, *H) callconv(.c) u32,
    zeKernelSetGroupSize: *const fn (H, u32, u32, u32) callconv(.c) u32,
    zeKernelSetArgumentValue: *const fn (H, u32, usize, ?*const anyopaque) callconv(.c) u32,
    zeKernelSetIndirectAccess: *const fn (H, u32) callconv(.c) u32,
    zeKernelGetProperties: *const fn (H, *KernelProperties) callconv(.c) u32,
    zeEventPoolCreate: *const fn (H, *const EventPoolDesc, u32, ?[*]H, *H) callconv(.c) u32,
    zeEventCreate: *const fn (H, *const EventDesc, *H) callconv(.c) u32,
    zeEventHostSynchronize: *const fn (H, u64) callconv(.c) u32,
    zeEventHostReset: *const fn (H) callconv(.c) u32,
    zeEventQueryKernelTimestamp: *const fn (H, *KernelTimestampResult) callconv(.c) u32,
    zeEventDestroy: *const fn (H) callconv(.c) u32,
    zeEventPoolDestroy: *const fn (H) callconv(.c) u32,
    zeKernelDestroy: *const fn (H) callconv(.c) u32,
    zeModuleDestroy: *const fn (H) callconv(.c) u32,
    zeCommandListDestroy: *const fn (H) callconv(.c) u32,
    zeContextDestroy: *const fn (H) callconv(.c) u32,
};

/// The core memory table, Gpu.memory's fallback where Sysman cannot run.
pub const MemApi = struct {
    zeDeviceGetMemoryProperties: *const fn (H, *u32, ?[*]DeviceMemoryProperties) callconv(.c) u32,
};
/// ze_device_memory_properties_t.
pub const DeviceMemoryProperties = extern struct {
    stype: u32 = 0x5, // ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES
    pNext: ?*anyopaque = null,
    flags: u32 = 0,
    max_clock_rate: u32 = 0,
    max_bus_width: u32 = 0,
    total_size: u64 = 0,
    name: [256]u8 = @splat(0),
};

/// Sysman needs DRM: under WSL2 (/dev/dxg, no /dev/dri) NEO 23.43's zesInit faults in libze_intel_gpu (C2 receipt).
fn sysmanUsable() bool {
    return std.c.access("/dev/dri", 0) == 0 or std.c.access("/dev/dxg", 0) != 0;
}

/// Sysman, for the free memory of the device's own memory modules (Gpu.freeMemory).
pub const SysApi = struct {
    zesInit: *const fn (u32) callconv(.c) u32,
    zesDriverGet: *const fn (*u32, ?[*]H) callconv(.c) u32,
    zesDeviceGet: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zesDeviceGetProperties: *const fn (H, *SysDeviceProperties) callconv(.c) u32,
    zesDeviceEnumMemoryModules: *const fn (H, *u32, ?[*]H) callconv(.c) u32,
    zesMemoryGetProperties: *const fn (H, *MemProperties) callconv(.c) u32,
    zesMemoryGetState: *const fn (H, *MemState) callconv(.c) u32,
};
/// zes_device_properties_t: the core properties, then strings this backend does not read.
pub const SysDeviceProperties = extern struct {
    stype: u32 = 0x1, // ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES
    pNext: ?*anyopaque = null,
    core: DeviceProperties = .{ .stype = 0x3 }, // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES
    num_subdevices: u32 = 0,
    strings: [6][64]u8 = @splat(@splat(0)), // serial, board, brand, model, vendor, driver version
};
pub const MemProperties = extern struct {
    stype: u32 = 0xb, // ZES_STRUCTURE_TYPE_MEM_PROPERTIES
    pNext: ?*anyopaque = null,
    type: u32 = 0,
    on_subdevice: u8 = 0,
    subdevice_id: u32 = 0,
    location: u32 = 0, // 1: on-board device memory
    physical_size: u64 = 0,
    bus_width: i32 = 0,
    channels: i32 = 0,
};
pub const MemState = extern struct {
    stype: u32 = 0x1e, // ZES_STRUCTURE_TYPE_MEM_STATE
    pNext: ?*const anyopaque = null,
    health: u32 = 0,
    free: u64 = 0,
    size: u64 = 0,
};

/// ZE_extension_record_replay_graph: capture an immediate list into a graph, then replay it.
pub const GraphApi = struct {
    zeCommandListBeginGraphCaptureExt: *const fn (H, ?*const anyopaque) callconv(.c) u32,
    zeCommandListEndGraphCaptureExt: *const fn (H, ?*const anyopaque, *H) callconv(.c) u32,
    zeGraphInstantiateExt: *const fn (H, ?*const anyopaque, *H) callconv(.c) u32,
    zeCommandListAppendGraphExt: *const fn (H, H, ?*const anyopaque, H, u32, ?[*]H) callconv(.c) u32,
    zeGraphDestroyExt: *const fn (H) callconv(.c) u32,
    zeExecutableGraphDestroyExt: *const fn (H) callconv(.c) u32,
    zeCommandListIsGraphCaptureEnabledExt: *const fn (H) callconv(.c) u32,
};

pub const DeviceProperties = extern struct {
    stype: u32 = 0x00020006, // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: timerResolution in cycles per second
    pNext: ?*anyopaque = null,
    type: u32 = 0,
    vendorId: u32 = 0,
    deviceId: u32 = 0,
    flags: u32 = 0,
    subdeviceId: u32 = 0,
    coreClockRate: u32 = 0,
    maxMemAllocSize: u64 = 0,
    maxHardwareContexts: u32 = 0,
    maxCommandQueuePriority: u32 = 0,
    numThreadsPerEU: u32 = 0,
    physicalEUSimdWidth: u32 = 0,
    numEUsPerSubslice: u32 = 0,
    numSubslicesPerSlice: u32 = 0,
    numSlices: u32 = 0,
    timerResolution: u64 = 0,
    timestampValidBits: u32 = 0,
    kernelTimestampValidBits: u32 = 0,
    uuid: [16]u8 = @splat(0),
    name: [256]u8 = @splat(0),
};
pub const ContextDesc = extern struct { stype: u32 = 0xd, pNext: ?*const anyopaque = null, flags: u32 = 0 };
pub const QueueDesc = extern struct {
    stype: u32 = 0xe,
    pNext: ?*const anyopaque = null,
    ordinal: u32 = 0,
    index: u32 = 0,
    flags: u32 = 0,
    mode: u32 = 0, // 1 synchronous, 2 asynchronous
    priority: u32 = 0, // 0 normal, 1 low, 2 high
};
pub const queue_in_order: u32 = 1 << 1;
pub const ListDesc = extern struct { stype: u32 = 0xf, pNext: ?*const anyopaque = null, ordinal: u32 = 0, flags: u32 = 0 };
pub const list_in_order: u32 = 1 << 3;
pub const DeviceAllocDesc = extern struct { stype: u32 = 0x15, pNext: ?*const anyopaque = null, flags: u32 = 0, ordinal: u32 = 0 };
/// ZE_extension_memory_compression_hints descriptor (stype 0x1000b) chained on DeviceAllocDesc.pNext.
pub const MemoryCompressionHintsExtDesc = extern struct { stype: u32 = 0x1000b, pNext: ?*const anyopaque = null, flags: u32 = compression_uncompressed };
/// ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED: keep P2P spin buffers and epoch flags out of render compression.
pub const compression_uncompressed: u32 = 1 << 1;
pub const HostAllocDesc = extern struct { stype: u32 = 0x16, pNext: ?*const anyopaque = null, flags: u32 = 0 };
pub const ModuleDesc = extern struct {
    stype: u32 = 0x1b,
    pNext: ?*const anyopaque = null,
    format: u32 = 1, // ZE_MODULE_FORMAT_NATIVE
    inputSize: usize,
    pInputModule: [*]const u8,
    pBuildFlags: ?[*:0]const u8 = null,
    pConstants: ?*const anyopaque = null,
};
pub const KernelDesc = extern struct { stype: u32 = 0x1d, pNext: ?*const anyopaque = null, flags: u32 = 0, pKernelName: [*:0]const u8 };
pub const KernelProperties = extern struct {
    stype: u32 = 0x1e,
    pNext: ?*anyopaque = null,
    numKernelArgs: u32 = 0,
    requiredGroupSize: [3]u32 = @splat(0),
    requiredNumSubGroups: u32 = 0,
    requiredSubgroupSize: u32 = 0,
    maxSubgroupSize: u32 = 0,
    maxNumSubgroups: u32 = 0,
    localMemSize: u32 = 0,
    privateMemSize: u32 = 0,
    spillMemSize: u32 = 0,
    uuid: [32]u8 = @splat(0),
};
pub const GroupCount = extern struct { x: u32, y: u32 = 1, z: u32 = 1 };
pub const EventPoolDesc = extern struct { stype: u32 = 0x10, pNext: ?*const anyopaque = null, flags: u32 = 0, count: u32 };
pub const pool_host_visible: u32 = 1 << 0;
pub const pool_kernel_timestamp: u32 = 1 << 2;
pub const EventDesc = extern struct { stype: u32 = 0x11, pNext: ?*const anyopaque = null, index: u32, signal: u32 = 1 << 2, wait: u32 = 1 << 2 };
pub const KernelTimestampResult = extern struct { global_start: u64 = 0, global_end: u64 = 0, context_start: u64 = 0, context_end: u64 = 0 };

pub fn check(r: u32) Error!void {
    if (r != 0) {
        std.debug.print("Level Zero : 0x{x}\n", .{r});
        return error.ZeFailed;
    }
}

pub fn resolve(comptime Table: type, lib: *std.DynLib) Error!Table {
    var api: Table = undefined;
    const info = @typeInfo(Table).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = lib.lookup(T, name) orelse {
            std.debug.print("missing Level Zero symbol: {s}\n", .{name});
            return error.MissingSymbol;
        };
    }
    return api;
}

/// The loader, a context and the first device whose PCI id is `device_id`.
pub const Gpu = struct {
    lib: std.DynLib,
    api: Api,
    driver: H,
    device: H,
    context: H,
    props: DeviceProperties,
    shared_ctx: bool = false, // true on non-owning peers opened by openPeers; closePeers releases the group
    owned: Owned = .{}, // what close() gives back

    /// Every allocation, kernel, module, list and event made through this Gpu, destroyed by close().
    const Owned = struct {
        mems: std.AutoHashMapUnmanaged(usize, void) = .empty,
        kernels: std.ArrayList(H) = .empty,
        modules: std.ArrayList(H) = .empty,
        lists: std.ArrayList(H) = .empty,
        reg_lists: std.ArrayList(H) = .empty,
        queues: std.ArrayList(H) = .empty,
        events: std.ArrayList(H) = .empty,
        pools: std.ArrayList(H) = .empty,
    };
    const own_alloc = std.heap.c_allocator;

    fn keep(list: *std.ArrayList(H), h: H, destroy: *const fn (H) callconv(.c) u32) Error!H {
        list.append(own_alloc, h) catch {
            _ = destroy(h);
            return error.OutOfMemory;
        };
        return h;
    }

    fn keepMem(g: *Gpu, p: *anyopaque) Error!*anyopaque {
        g.owned.mems.put(own_alloc, @intFromPtr(p), {}) catch {
            _ = g.api.zeMemFree(g.context, p);
            return error.OutOfMemory;
        };
        return p;
    }

    /// Waits for every list this Gpu made, then destroys what it made and the context (startup errors included).
    pub fn close(g: *Gpu) void {
        if (g.shared_ctx) {
            _ = releasePeer(&g.api, g.context, &g.owned, false);
            return;
        }
        if (release(&g.api, g.context, &g.owned)) g.lib.close();
    }

    /// Drains all peer command lists first, then frees resources across the group and closes the shared context.
    pub fn closePeers(gpus: []Gpu) void {
        if (gpus.len == 0) return;
        for (gpus) |*g| if (!drain(&g.api, &g.owned)) {
            std.log.warn("XPU: a command list did not drain at closePeers; memory and context stay until the process ends", .{});
            return;
        };
        var idx = gpus.len;
        while (idx > 1) {
            idx -= 1;
            _ = releasePeer(&gpus[idx].api, gpus[idx].context, &gpus[idx].owned, false);
        }
        if (releasePeer(&gpus[0].api, gpus[0].context, &gpus[0].owned, true)) gpus[0].lib.close();
    }

    fn drain(api: *const Api, o: *const Owned) bool {
        for (o.lists.items) |l| if (api.zeCommandListHostSynchronize(l, std.math.maxInt(u64)) != 0) return false;
        for (o.queues.items) |q| if (api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)) != 0) return false;
        return true;
    }

    /// `close` before the loader: false, with nothing destroyed, when a list does not drain (it may still run).
    fn release(api: *const Api, context: H, o: *Owned) bool {
        return releasePeer(api, context, o, true);
    }

    fn releasePeer(api: *const Api, context: H, o: *Owned, destroy_ctx: bool) bool {
        if (!drain(api, o)) {
            std.log.warn("XPU: a command list did not drain at close; its memory and context stay until the process ends", .{});
            return false;
        }
        for (o.events.items) |e| _ = api.zeEventDestroy(e);
        for (o.pools.items) |p| _ = api.zeEventPoolDestroy(p);
        for (o.kernels.items) |k| _ = api.zeKernelDestroy(k);
        for (o.modules.items) |m| _ = api.zeModuleDestroy(m);
        for (o.lists.items) |l| _ = api.zeCommandListDestroy(l);
        for (o.reg_lists.items) |l| _ = api.zeCommandListDestroy(l);
        for (o.queues.items) |q| _ = api.zeCommandQueueDestroy(q);
        var it = o.mems.keyIterator();
        while (it.next()) |p| _ = api.zeMemFree(context, @ptrFromInt(p.*));
        o.mems.deinit(own_alloc);
        inline for (.{ &o.kernels, &o.modules, &o.lists, &o.reg_lists, &o.queues, &o.events, &o.pools }) |l| l.deinit(own_alloc);
        if (destroy_ctx) _ = api.zeContextDestroy(context);
        return true;
    }

    pub fn open(device_id: u32) Error!Gpu {
        var out: [1]Gpu = undefined;
        try openPeers(device_id, &out);
        return out[0];
    }

    /// Opens `out.len` peer-accessible devices of `device_id` on one driver and one shared Level Zero context.
    pub fn openPeers(device_id: u32, out: []Gpu) Error!void {
        if (out.len == 0 or out.len > 8) return error.NoDevice;
        var lib = try openLoader();
        errdefer lib.close();
        const api = try resolve(Api, &lib);
        try check(api.zeInit(1)); // ZE_INIT_FLAG_GPU_ONLY
        var nd: u32 = 0;
        try check(api.zeDriverGet(&nd, null));
        var drivers: [8]H = @splat(null);
        nd = @min(nd, drivers.len);
        try check(api.zeDriverGet(&nd, &drivers));
        for (drivers[0..nd]) |drv| {
            if (drv == null) continue;
            var nv: u32 = 0; // the count first, as context.enumerate (a padded list holds nulls)
            try check(api.zeDeviceGet(drv, &nv, null));
            var devs: [16]H = @splat(null);
            nv = @min(nv, devs.len);
            try check(api.zeDeviceGet(drv, &nv, &devs));
            var picked: [8]H = @splat(null);
            var props: [8]DeviceProperties = @splat(.{});
            var found: usize = 0;
            for (devs[0..nv]) |dev| {
                if (dev == null) continue;
                var p: DeviceProperties = .{};
                try check(api.zeDeviceGetProperties(dev, &p));
                if (p.deviceId != device_id) continue;
                picked[found] = dev;
                props[found] = p;
                found += 1;
                if (found == out.len) break;
            }
            if (found < out.len) continue;
            if (out.len > 1) {
                for (0..out.len) |i| for (0..out.len) |j| if (i != j) {
                    var can: u8 = 0;
                    try check(api.zeDeviceCanAccessPeer(picked[i], picked[j], &can));
                    if (can == 0) return error.ZeFailed;
                };
            }
            var ctx: H = null;
            try check(api.zeContextCreate(drv, &.{}, &ctx));
            for (out, 0..) |*g, i| {
                g.* = .{
                    // Peers borrow the loader handle for late-resolved queries; rank 0 closes it.
                    .lib = lib,
                    .api = api,
                    .driver = drv,
                    .device = picked[i],
                    .context = ctx,
                    .props = props[i],
                    .shared_ctx = i > 0,
                };
            }
            return;
        }
        return error.NoDevice;
    }

    pub fn makeResident(g: *Gpu, ptr: *anyopaque, size: usize) Error!void {
        try check(g.api.zeContextMakeMemoryResident(g.context, g.device, ptr, size));
    }

    /// Allocates a pool of `count` device-scoped events visible across `gpus` (owned by `gpus[0]`).
    pub fn sharedEvents(gpus: []Gpu, out_events: []H) Error!void {
        var devs: [8]H = @splat(null);
        for (gpus, 0..) |*g, i| devs[i] = g.device;
        var pool: H = null;
        try check(gpus[0].api.zeEventPoolCreate(gpus[0].context, &.{ .flags = pool_host_visible, .count = @intCast(out_events.len) }, @intCast(gpus.len), &devs, &pool));
        _ = try keep(&gpus[0].owned.pools, pool, gpus[0].api.zeEventPoolDestroy);
        for (out_events, 0..) |*e, i| {
            // signal=2, wait=2 (ZE_EVENT_SCOPE_FLAG_DEVICE): peer cards wait on these, without host round-trips
            try check(gpus[0].api.zeEventCreate(pool, &.{ .index = @intCast(i), .signal = 2, .wait = 2 }, e));
            _ = try keep(&gpus[0].owned.events, e.*, gpus[0].api.zeEventDestroy);
        }
    }

    /// On-board bytes free and in all by Sysman (by UUID); without Sysman (WSL2) both are the core total, less nothing.
    pub fn memory(g: *Gpu) Error!struct { free: u64, size: u64 } {
        if (!sysmanUsable()) {
            const total = try g.coreMemory();
            return .{ .free = total, .size = total };
        }
        const sys = try resolve(SysApi, &g.lib);
        try check(sys.zesInit(0));
        var nd: u32 = 0; // counts first: loader 1.16 + NEO 23.43 keep a larger count as asked, padded with nulls
        try check(sys.zesDriverGet(&nd, null));
        var drivers: [8]H = @splat(null);
        nd = @min(nd, drivers.len);
        try check(sys.zesDriverGet(&nd, &drivers));
        for (drivers[0..nd]) |drv| {
            if (drv == null) continue;
            var nv: u32 = 0;
            try check(sys.zesDeviceGet(drv, &nv, null));
            var devs: [8]H = @splat(null);
            nv = @min(nv, devs.len);
            try check(sys.zesDeviceGet(drv, &nv, &devs));
            for (devs[0..nv]) |dev| {
                if (dev == null) continue;
                var p: SysDeviceProperties = .{};
                try check(sys.zesDeviceGetProperties(dev, &p));
                if (!std.mem.eql(u8, &p.core.uuid, &g.props.uuid)) continue;
                var nm: u32 = 0;
                try check(sys.zesDeviceEnumMemoryModules(dev, &nm, null));
                var mods: [16]H = @splat(null);
                nm = @min(nm, mods.len);
                try check(sys.zesDeviceEnumMemoryModules(dev, &nm, &mods));
                var left: u64 = 0;
                var all: u64 = 0;
                for (mods[0..nm]) |m| {
                    if (m == null) continue;
                    var mp: MemProperties = .{};
                    try check(sys.zesMemoryGetProperties(m, &mp));
                    if (mp.location != 1) continue;
                    var st: MemState = .{};
                    try check(sys.zesMemoryGetState(m, &st));
                    left += st.free;
                    all += if (mp.physical_size > 0) mp.physical_size else st.size;
                }
                return .{ .free = left, .size = all };
            }
        }
        return error.NoDevice;
    }

    /// The memory modules' total by the core API, asked with room for 8 (NEO answers a count query with 0).
    pub fn coreMemory(g: *Gpu) Error!u64 {
        const mem = try resolve(MemApi, &g.lib);
        var props: [8]DeviceMemoryProperties = @splat(.{});
        var n: u32 = props.len;
        try check(mem.zeDeviceGetMemoryProperties(g.device, &n, &props));
        var total: u64 = 0;
        for (props[0..@min(n, props.len)]) |m| total += m.total_size;
        return total;
    }

    pub fn deviceAlloc(g: *Gpu, size: usize) Error!*anyopaque {
        var p: ?*anyopaque = null;
        try check(g.api.zeMemAllocDevice(g.context, &.{}, size, 4096, g.device, &p));
        return g.keepMem(p.?);
    }

    pub fn deviceAllocUncompressed(g: *Gpu, size: usize) Error!*anyopaque {
        const hint: MemoryCompressionHintsExtDesc = .{};
        const desc: DeviceAllocDesc = .{ .pNext = &hint };
        var p: ?*anyopaque = null;
        const rc = g.api.zeMemAllocDevice(g.context, &desc, size, 4096, g.device, &p);
        if (rc != 0 or p == null) return g.deviceAlloc(size);
        return g.keepMem(p.?);
    }

    pub fn hostAlloc(g: *Gpu, size: usize) Error!*anyopaque {
        var p: ?*anyopaque = null;
        try check(g.api.zeMemAllocHost(g.context, &.{}, size, 4096, &p));
        return g.keepMem(p.?);
    }

    pub fn free(g: *Gpu, p: *anyopaque) void {
        _ = g.owned.mems.remove(@intFromPtr(p));
        _ = g.api.zeMemFree(g.context, p);
    }

    /// In-order immediate list on queue group `ordinal` (0 compute, 1 copy on the B70).
    pub fn immediate(g: *Gpu, ordinal: u32, priority: u32) Error!H {
        var l: H = null;
        try check(g.api.zeCommandListCreateImmediate(g.context, g.device, &.{ .ordinal = ordinal, .flags = queue_in_order, .mode = 2, .priority = priority }, &l));
        return keep(&g.owned.lists, l, g.api.zeCommandListDestroy);
    }

    /// Immediate list without the in-order flag: commands with no barrier or event between them may overlap.
    pub fn immediateUnordered(g: *Gpu, ordinal: u32) Error!H {
        var l: H = null;
        try check(g.api.zeCommandListCreateImmediate(g.context, g.device, &.{ .ordinal = ordinal, .flags = 0, .mode = 2, .priority = 0 }, &l));
        return keep(&g.owned.lists, l, g.api.zeCommandListDestroy);
    }

    pub fn regularQueue(g: *Gpu, ordinal: u32, priority: u32) Error!H {
        var q: H = null;
        try check(g.api.zeCommandQueueCreate(g.context, g.device, &.{ .ordinal = ordinal, .flags = queue_in_order, .mode = 2, .priority = priority }, &q));
        return keep(&g.owned.queues, q, g.api.zeCommandQueueDestroy);
    }

    pub fn regularList(g: *Gpu, ordinal: u32) Error!H {
        var l: H = null;
        try check(g.api.zeCommandListCreate(g.context, g.device, &.{ .ordinal = ordinal, .flags = list_in_order }, &l));
        return keep(&g.owned.reg_lists, l, g.api.zeCommandListDestroy);
    }

    pub fn closeList(g: *Gpu, l: H) Error!void {
        try check(g.api.zeCommandListClose(l));
    }
    pub fn execList(g: *Gpu, q: H, l: H) Error!void {
        var one = [1]H{l};
        try check(g.api.zeCommandQueueExecuteCommandLists(q, 1, &one, null));
    }
    pub fn syncQueue(g: *Gpu, q: H) Error!void {
        try check(g.api.zeCommandQueueSynchronize(q, std.math.maxInt(u64)));
    }
    pub fn destroyList(g: *Gpu, l: H) void {
        for (g.owned.reg_lists.items, 0..) |x, i| if (x == l) {
            _ = g.owned.reg_lists.swapRemove(i);
            break;
        };
        _ = g.api.zeCommandListDestroy(l);
    }

    pub fn module(g: *Gpu, bin: []const u8) Error!H {
        var m: H = null;
        try check(g.api.zeModuleCreate(g.context, g.device, &.{ .inputSize = bin.len, .pInputModule = bin.ptr }, &m, null));
        return keep(&g.owned.modules, m, g.api.zeModuleDestroy);
    }

    pub fn kernel(g: *Gpu, m: H, name: [*:0]const u8) Error!H {
        var k: H = null;
        try check(g.api.zeKernelCreate(m, &.{ .pKernelName = name }, &k));
        _ = try keep(&g.owned.kernels, k, g.api.zeKernelDestroy);
        var kp: KernelProperties = .{};
        try check(g.api.zeKernelGetProperties(k, &kp));
        if (kp.spillMemSize != 0) std.debug.print("warning: {s} spills {d} bytes of registers\n", .{ name, kp.spillMemSize });
        return k;
    }

    /// The kernel reads device memory through addresses held in buffers: the driver keeps every allocation resident
    pub fn indirect(g: *Gpu, k: H) Error!void {
        try check(g.api.zeKernelSetIndirectAccess(k, 1 << 1)); // ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE
    }

    pub fn arg(g: *Gpu, k: H, i: u32, v: anytype) Error!void {
        try check(g.api.zeKernelSetArgumentValue(k, i, @sizeOf(@TypeOf(v)), @ptrCast(&v)));
    }

    /// Host-visible timestamped events (GPU time of each kernel).
    pub fn events(g: *Gpu, comptime n: usize) Error![n]H {
        return g.eventsWithFlags(n, pool_host_visible | pool_kernel_timestamp);
    }

    /// Host-visible events without kernel timestamps (lower signal overhead for DMA pipelines).
    pub fn eventsHost(g: *Gpu, comptime n: usize) Error![n]H {
        return g.eventsWithFlags(n, pool_host_visible);
    }

    fn eventsWithFlags(g: *Gpu, comptime n: usize, flags: u32) Error![n]H {
        @setEvalBranchQuota(100000);
        var pool: H = null;
        try check(g.api.zeEventPoolCreate(g.context, &.{ .flags = flags, .count = n }, 1, @ptrCast(&g.device), &pool));
        _ = try keep(&g.owned.pools, pool, g.api.zeEventPoolDestroy);
        var out: [n]H = @splat(null);
        for (&out, 0..) |*e, i| {
            try check(g.api.zeEventCreate(pool, &.{ .index = @intCast(i) }, e));
            _ = try keep(&g.owned.events, e.*, g.api.zeEventDestroy);
        }
        return out;
    }

    /// GPU duration of a kernel signalled on `ev`, in seconds.
    pub fn seconds(g: *Gpu, ev: H) Error!f64 {
        var r: KernelTimestampResult = .{};
        try check(g.api.zeEventQueryKernelTimestamp(ev, &r));
        return @as(f64, @floatFromInt(r.global_end -% r.global_start)) / @as(f64, @floatFromInt(g.props.timerResolution));
    }
};

test "close drains every list before it destroys anything, and destroys nothing while one will not drain" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const Fake = struct {
        var calls: [16]u8 = undefined;
        var n: usize = 0;
        var stuck = true;
        fn note(c: u8) void {
            calls[n] = c;
            n += 1;
        }
        fn sync(_: H, _: u64) callconv(.c) u32 {
            note('s');
            return @intFromBool(stuck);
        }
        fn destroy(_: H) callconv(.c) u32 {
            note('d');
            return 0;
        }
        fn free(_: H, _: ?*anyopaque) callconv(.c) u32 {
            note('f');
            return 0;
        }
    };
    var api: Api = undefined;
    api.zeCommandListHostSynchronize = Fake.sync;
    inline for (.{ "zeEventDestroy", "zeEventPoolDestroy", "zeKernelDestroy", "zeModuleDestroy", "zeCommandListDestroy", "zeContextDestroy" }) |f| @field(api, f) = Fake.destroy;
    api.zeMemFree = Fake.free;
    var o: Gpu.Owned = .{};
    for ([_]usize{ 0x10, 0x18 }) |l| try o.lists.append(Gpu.own_alloc, @ptrFromInt(l));
    try o.kernels.append(Gpu.own_alloc, @ptrFromInt(0x20));
    try o.mems.put(Gpu.own_alloc, 0x30, {});
    // a queued fill that never completes: the first list's wait fails, and the kernel, the memory and the context stay
    try std.testing.expect(!Gpu.release(&api, null, &o));
    try std.testing.expectEqualStrings("s", Fake.calls[0..Fake.n]);
    Fake.n = 0;
    Fake.stuck = false;
    try std.testing.expect(Gpu.release(&api, null, &o));
    // both lists drained, then the kernel, both lists, the memory and the context
    try std.testing.expectEqualStrings("ssdddfd", Fake.calls[0..Fake.n]);
}

/// Level Zero's loader file; --confidential's loader policy does not list it, so a confined process never opens it.
pub const loader = "libze_loader.so.1";

/// The loader, after --confidential's loader policy (sys.load_policy) allows it: every Level Zero open comes here.
pub fn openLoader() error{LoaderUnavailable}!std.DynLib {
    if (!@import("sys").load_policy.allows(loader)) return error.LoaderUnavailable;
    return std.DynLib.open(loader) catch error.LoaderUnavailable;
}
