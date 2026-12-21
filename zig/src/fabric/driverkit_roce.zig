//! DriverKit RoCEv2 user-client transport adapter and conservative path MTU 1024 guard for macOS 26.x M1 Ultra.
const std = @import("std");
const rdma = @import("rdma.zig");

const Allocator = std.mem.Allocator;

pub const conservative_mtu: u32 = 1024;
pub const supported_mtus = [_]u32{ 1024, 2048, 4096 };

pub const Error = error{
    TransportUnavailable,
    InvalidMtu,
    InvalidConfig,
    SessionOpenFailed,
    WindowRegFailed,
    NeighborPinRequired,
    OutOfMemory,
};

pub const HostOs = enum {
    macos,
    linux,
    other,
};

pub const TransportBackend = enum {
    iordma_kext,
    driverkit_user_client,
    linux_ibverbs,
};

/// Host capability snapshot for choosing RoCEv2 transport when kernel RDMA extensions are absent.
pub const HostProfile = struct {
    os: HostOs,
    os_major: u16 = 0,
    os_minor: u16 = 0,
    os_patch: u16 = 0,
    hw_model: []const u8 = "",
    iordma_kext_present: bool = false,
    driverkit_service_present: bool = false,
    libibverbs_present: bool = false,
};

/// True for Apple M1 Ultra machines running macOS 26.x where kernel cache omits the legacy kext.
pub fn isM1UltraMacOs26(profile: HostProfile) bool {
    if (profile.os != .macos or profile.os_major != 26) return false;
    return std.mem.eql(u8, profile.hw_model, "Mac13,2") or
        std.mem.eql(u8, profile.hw_model, "mac13j") or
        std.mem.eql(u8, profile.hw_model, "t6002");
}

/// Select RoCEv2 transport backend, routing macOS hosts without kext support to DriverKit user-client.
pub fn selectBackend(profile: HostProfile) Error!TransportBackend {
    return switch (profile.os) {
        .linux => if (profile.libibverbs_present) .linux_ibverbs else error.TransportUnavailable,
        .macos => blk: {
            if (!profile.iordma_kext_present) {
                if (profile.driverkit_service_present) break :blk .driverkit_user_client;
                break :blk error.TransportUnavailable;
            }
            if (isM1UltraMacOs26(profile) and profile.driverkit_service_present) {
                break :blk .driverkit_user_client;
            }
            break :blk .iordma_kext;
        },
        .other => error.TransportUnavailable,
    };
}

pub const MtuObservation = struct {
    local_active_mtu: u32,
    peer_active_mtu: u32,
    operational_pmtu: ?u32 = null,
    driverkit_adapter: bool = true,
    m1_ultra_26: bool = false,
};

/// Choose safe RC path MTU: holds conservative 1024 on DriverKit/M1 Ultra until operational PMTU matches.
pub fn selectPathMtu(obs: MtuObservation) Error!u32 {
    if (obs.local_active_mtu < conservative_mtu or obs.peer_active_mtu < conservative_mtu) {
        return error.InvalidMtu;
    }
    const ceiling = @min(obs.local_active_mtu, obs.peer_active_mtu);
    if (obs.driverkit_adapter or obs.m1_ultra_26) {
        const verified = obs.operational_pmtu orelse return conservative_mtu;
        if (verified < conservative_mtu) return error.InvalidMtu;
        return clampSupportedMtu(@min(ceiling, verified));
    }
    const effective = if (obs.operational_pmtu) |p| @min(ceiling, p) else ceiling;
    if (effective < conservative_mtu) return error.InvalidMtu;
    return clampSupportedMtu(effective);
}

fn clampSupportedMtu(limit: u32) u32 {
    var best: u32 = conservative_mtu;
    for (supported_mtus) |candidate| {
        if (candidate <= limit) best = candidate;
    }
    return best;
}

/// Diagnostic hint emitted when a DriverKit RoCEv2 link needs a permanent IPv6/ARP neighbor pin.
pub const NeighborPinAdvice = struct {
    required: bool,
    interface: []const u8,
    peer_addr: []const u8,
    summary: []const u8,
};

pub fn neighborPinAdvice(backend: TransportBackend, iface: []const u8, peer_addr: []const u8) NeighborPinAdvice {
    if (backend == .driverkit_user_client) {
        return .{
            .required = true,
            .interface = iface,
            .peer_addr = peer_addr,
            .summary = "pin permanent neighbor entry on the RoCEv2 interface to avoid DriverKit ND expiry",
        };
    }
    return .{
        .required = false,
        .interface = iface,
        .peer_addr = peer_addr,
        .summary = "kernel neighbor table handles RoCEv2 resolution",
    };
}

pub const ClientHandle = u64;

/// User-client transport callbacks bridging DriverKit IOUserClient or libibverbs without kernel kexts.
pub const UserClientOps = struct {
    ptr: *anyopaque,
    open_client: *const fn (ptr: *anyopaque, service_name: []const u8, mtu: u32) Error!ClientHandle,
    close_client: *const fn (ptr: *anyopaque, handle: ClientHandle) void,
    query_pmtu: *const fn (ptr: *anyopaque, handle: ClientHandle) ?u32,
    write: *const fn (
        ptr: *anyopaque,
        handle: ClientHandle,
        peer: u32,
        offset: usize,
        bytes: []const u8,
    ) rdma.Error!void,
    signal: *const fn (
        ptr: *anyopaque,
        handle: ClientHandle,
        peer: u32,
        offset: usize,
        value: u64,
    ) rdma.Error!void,
    read: *const fn (
        ptr: *anyopaque,
        handle: ClientHandle,
        peer: u32,
        offset: usize,
        out: []u8,
    ) rdma.Error!void,
    flush: *const fn (ptr: *anyopaque, handle: ClientHandle) rdma.Error!void,
};

pub const SessionConfig = struct {
    rank: u32,
    ranks: u32,
    service_name: []const u8 = "tf-roce-userclient",
    window_bytes: usize,
    profile: HostProfile,
    local_active_mtu: u32 = 4096,
    peer_active_mtu: u32 = 4096,
    operational_pmtu: ?u32 = null,
};

/// Live DriverKit RoCEv2 session implementing `rdma.Rdma` with conservative MTU bring-up and PMTU probing.
pub const Session = struct {
    gpa: Allocator,
    ops: UserClientOps,
    backend: TransportBackend,
    handle: ClientHandle,
    rank_id: u32,
    world_size: u32,
    path_mtu: u32,
    local_active_mtu: u32,
    peer_active_mtu: u32,
    m1_ultra_26: bool,
    window_mem: []align(rdma.page) u8,

    pub fn open(gpa: Allocator, ops: UserClientOps, cfg: SessionConfig) Error!*Session {
        if (cfg.ranks == 0 or cfg.rank >= cfg.ranks) return error.InvalidConfig;
        if (cfg.window_bytes == 0 or cfg.window_bytes % rdma.layout_align != 0) return error.InvalidConfig;
        const backend = try selectBackend(cfg.profile);
        const m1u26 = isM1UltraMacOs26(cfg.profile);
        const mtu = try selectPathMtu(.{
            .local_active_mtu = cfg.local_active_mtu,
            .peer_active_mtu = cfg.peer_active_mtu,
            .operational_pmtu = cfg.operational_pmtu,
            .driverkit_adapter = backend == .driverkit_user_client,
            .m1_ultra_26 = m1u26,
        });
        const win = try gpa.alignedAlloc(u8, .fromByteUnits(rdma.page), cfg.window_bytes);
        errdefer gpa.free(win);
        @memset(win, 0);
        const handle = try ops.open_client(ops.ptr, cfg.service_name, mtu);
        errdefer ops.close_client(ops.ptr, handle);
        const s = try gpa.create(Session);
        s.* = .{
            .gpa = gpa,
            .ops = ops,
            .backend = backend,
            .handle = handle,
            .rank_id = cfg.rank,
            .world_size = cfg.ranks,
            .path_mtu = mtu,
            .local_active_mtu = cfg.local_active_mtu,
            .peer_active_mtu = cfg.peer_active_mtu,
            .m1_ultra_26 = m1u26,
            .window_mem = win,
        };
        return s;
    }

    pub fn deinit(self: *Session) void {
        self.ops.close_client(self.ops.ptr, self.handle);
        self.gpa.free(self.window_mem);
        self.gpa.destroy(self);
    }

    /// Re-query firmware operational PMTU and raise path MTU only when verified against both ends.
    pub fn probeAndUpgradeMtu(self: *Session) Error!u32 {
        const queried = self.ops.query_pmtu(self.ops.ptr, self.handle) orelse return self.path_mtu;
        const updated = try selectPathMtu(.{
            .local_active_mtu = self.local_active_mtu,
            .peer_active_mtu = self.peer_active_mtu,
            .operational_pmtu = queried,
            .driverkit_adapter = self.backend == .driverkit_user_client,
            .m1_ultra_26 = self.m1_ultra_26,
        });
        self.path_mtu = updated;
        return updated;
    }

    pub fn rdmaEndpoint(self: *Session) rdma.Rdma {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: rdma.Rdma.VTable = .{
        .rank = rankFn,
        .size = sizeFn,
        .window = windowFn,
        .write = writeFn,
        .signal = signalFn,
        .fetch_add = fetchAddFn,
        .read = readFn,
        .flush = flushFn,
        .link = linkFn,
        .caps = capsFn,
    };

    fn from(ptr: *anyopaque) *Session {
        return @ptrCast(@alignCast(ptr));
    }

    fn rankFn(ptr: *anyopaque) u32 {
        return from(ptr).rank_id;
    }

    fn sizeFn(ptr: *anyopaque) u32 {
        return from(ptr).world_size;
    }

    fn windowFn(ptr: *anyopaque) []align(rdma.page) u8 {
        return from(ptr).window_mem;
    }

    fn writeFn(ptr: *anyopaque, peer: u32, offset: usize, bytes: []const u8) rdma.Error!void {
        const s = from(ptr);
        if (peer >= s.world_size) return error.NoSuchRank;
        if (offset > s.window_mem.len or bytes.len > s.window_mem.len - offset) return error.OutOfBounds;
        if (peer == s.rank_id) {
            @memcpy(s.window_mem[offset..][0..bytes.len], bytes);
            return;
        }
        return s.ops.write(s.ops.ptr, s.handle, peer, offset, bytes);
    }

    fn signalFn(ptr: *anyopaque, peer: u32, offset: usize, value: u64) rdma.Error!void {
        const s = from(ptr);
        if (peer >= s.world_size) return error.NoSuchRank;
        if (offset % 8 != 0) return error.Unaligned;
        if (s.window_mem.len < 8 or offset > s.window_mem.len - 8) return error.OutOfBounds;
        if (peer == s.rank_id) {
            @atomicStore(u64, @as(*u64, @ptrCast(@alignCast(s.window_mem.ptr + offset))), value, .release);
            return;
        }
        return s.ops.signal(s.ops.ptr, s.handle, peer, offset, value);
    }

    fn fetchAddFn(_: *anyopaque, _: u32, _: usize, _: u64) rdma.Error!u64 {
        return error.AccessDenied;
    }

    fn readFn(ptr: *anyopaque, peer: u32, offset: usize, out: []u8) rdma.Error!void {
        const s = from(ptr);
        if (peer >= s.world_size) return error.NoSuchRank;
        if (offset > s.window_mem.len or out.len > s.window_mem.len - offset) return error.OutOfBounds;
        if (peer == s.rank_id) {
            @memcpy(out, s.window_mem[offset..][0..out.len]);
            return;
        }
        return s.ops.read(s.ops.ptr, s.handle, peer, offset, out);
    }

    fn flushFn(ptr: *anyopaque) rdma.Error!void {
        const s = from(ptr);
        return s.ops.flush(s.ops.ptr, s.handle);
    }

    fn linkFn(ptr: *anyopaque, peer: u32) rdma.LinkKind {
        return if (peer == from(ptr).rank_id) .local else .cx5;
    }

    fn capsFn(ptr: *anyopaque) rdma.Capabilities {
        const s = from(ptr);
        return .{
            .persistent_qp_pool = true,
            .refcounted_mr = true,
            .barrier = if (s.backend == .driverkit_user_client) .metal_shared_event else .host_poll,
            .driver = switch (s.backend) {
                .driverkit_user_client => .driverkit_roce,
                .iordma_kext => .mcdma_kext,
                .linux_ibverbs => .native_verbs,
            },
            .path_mtu = s.path_mtu,
        };
    }
};

const LoopbackUserClient = struct {
    opened_mtu: u32 = 0,
    queried_pmtu: ?u32 = null,
    writes: u64 = 0,
    signals: u64 = 0,
    flushes: u64 = 0,
    peer_buf: [rdma.layout_align]u8 align(64) = @splat(0),

    fn ops(self: *LoopbackUserClient) UserClientOps {
        return .{
            .ptr = self,
            .open_client = openClient,
            .close_client = closeClient,
            .query_pmtu = queryPmtu,
            .write = write,
            .signal = signal,
            .read = read,
            .flush = flush,
        };
    }

    fn from(ptr: *anyopaque) *LoopbackUserClient {
        return @ptrCast(@alignCast(ptr));
    }

    fn openClient(ptr: *anyopaque, _: []const u8, mtu: u32) Error!ClientHandle {
        from(ptr).opened_mtu = mtu;
        return 42;
    }

    fn closeClient(_: *anyopaque, _: ClientHandle) void {}

    fn queryPmtu(ptr: *anyopaque, _: ClientHandle) ?u32 {
        return from(ptr).queried_pmtu;
    }

    fn write(ptr: *anyopaque, _: ClientHandle, _: u32, offset: usize, bytes: []const u8) rdma.Error!void {
        const self = from(ptr);
        if (offset > self.peer_buf.len or bytes.len > self.peer_buf.len - offset) return error.OutOfBounds;
        @memcpy(self.peer_buf[offset..][0..bytes.len], bytes);
        self.writes += 1;
    }

    fn signal(ptr: *anyopaque, _: ClientHandle, _: u32, offset: usize, value: u64) rdma.Error!void {
        const self = from(ptr);
        if (self.peer_buf.len < 8 or offset > self.peer_buf.len - 8) return error.OutOfBounds;
        std.mem.writeInt(u64, self.peer_buf[offset..][0..8], value, .little);
        self.signals += 1;
    }

    fn read(ptr: *anyopaque, _: ClientHandle, _: u32, offset: usize, out: []u8) rdma.Error!void {
        const self = from(ptr);
        if (offset > self.peer_buf.len or out.len > self.peer_buf.len - offset) return error.OutOfBounds;
        @memcpy(out, self.peer_buf[offset..][0..out.len]);
    }

    fn flush(ptr: *anyopaque, _: ClientHandle) rdma.Error!void {
        from(ptr).flushes += 1;
    }
};

test "M1 Ultra macOS 26.x without IORDMAFamily selects DriverKit RoCEv2 and conservative MTU 1024" {
    const m1u: HostProfile = .{
        .os = .macos,
        .os_major = 26,
        .os_minor = 6,
        .os_patch = 2,
        .hw_model = "Mac13,2",
        .iordma_kext_present = false,
        .driverkit_service_present = true,
    };
    try std.testing.expect(isM1UltraMacOs26(m1u));
    try std.testing.expectEqual(TransportBackend.driverkit_user_client, try selectBackend(m1u));

    const mtu_initial = try selectPathMtu(.{
        .local_active_mtu = 4096,
        .peer_active_mtu = 4096,
        .operational_pmtu = null,
        .driverkit_adapter = true,
        .m1_ultra_26 = true,
    });
    try std.testing.expectEqual(conservative_mtu, mtu_initial);

    const mtu_verified = try selectPathMtu(.{
        .local_active_mtu = 4096,
        .peer_active_mtu = 2048,
        .operational_pmtu = 4096,
        .driverkit_adapter = true,
        .m1_ultra_26 = true,
    });
    try std.testing.expectEqual(@as(u32, 2048), mtu_verified);

    const advice = neighborPinAdvice(.driverkit_user_client, "en7", "fe80::2");
    try std.testing.expect(advice.required);
}

test "DriverKit RoCEv2 session adapts rdma.Rdma and upgrades MTU only after PMTU probe" {
    var client: LoopbackUserClient = .{};
    const m1u: HostProfile = .{
        .os = .macos,
        .os_major = 26,
        .os_minor = 6,
        .hw_model = "mac13j",
        .iordma_kext_present = false,
        .driverkit_service_present = true,
    };
    const session = try Session.open(std.testing.allocator, client.ops(), .{
        .rank = 0,
        .ranks = 2,
        .window_bytes = rdma.layout_align,
        .profile = m1u,
        .local_active_mtu = 4096,
        .peer_active_mtu = 4096,
    });
    defer session.deinit();

    try std.testing.expectEqual(@as(u32, 1024), client.opened_mtu);
    try std.testing.expectEqual(@as(u32, 1024), session.rdmaEndpoint().capabilities().path_mtu);
    try std.testing.expectEqual(rdma.DriverKind.driverkit_roce, session.rdmaEndpoint().capabilities().driver);

    try std.testing.expectEqual(@as(u32, 1024), try session.probeAndUpgradeMtu());
    client.queried_pmtu = 2048;
    try std.testing.expectEqual(@as(u32, 2048), try session.probeAndUpgradeMtu());
    try std.testing.expectEqual(@as(u32, 2048), session.rdmaEndpoint().capabilities().path_mtu);

    const ep = session.rdmaEndpoint();
    try ep.write(1, 128, "rocev2-ok");
    try ep.signal(1, 0, 0x100000009);
    try ep.flush();
    var out: [9]u8 = undefined;
    try ep.read(1, 128, &out);
    try std.testing.expectEqualStrings("rocev2-ok", &out);
    try std.testing.expectEqual(@as(u64, 1), client.writes);
    try std.testing.expectEqual(@as(u64, 1), client.signals);
    try std.testing.expectEqual(@as(u64, 1), client.flushes);

    // Near-maxInt aligned offsets must fail closed with OutOfBounds instead of overflowing usize.
    const near_max = std.math.maxInt(usize) - 7;
    try std.testing.expectError(error.OutOfBounds, ep.signal(1, near_max, 1));
    try std.testing.expectError(error.OutOfBounds, ep.signal(0, near_max, 1));
    try std.testing.expectError(error.OutOfBounds, ep.write(1, near_max, "abcdefgh"));
    try std.testing.expectError(error.OutOfBounds, ep.read(1, near_max, &out));
}
