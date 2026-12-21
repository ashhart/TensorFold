//! Software cache-line maintenance (x86_64 clwb/clflush, aarch64 dc cvac/civac), locks, arbiters, and clock.
const std = @import("std");
const builtin = @import("builtin");

pub const cache_line_bytes: usize = 64;

pub const BoundsError = error{OutOfBounds};

pub const ByteRange = struct { start: usize, end: usize };

/// Checked 64-byte upward alignment that rejects u64 wrap-around instead of overflowing.
pub fn checkedAlignUp64(n: u64) BoundsError!u64 {
    const padded = std.math.add(u64, n, cache_line_bytes - 1) catch return error.OutOfBounds;
    return padded & ~@as(u64, cache_line_bytes - 1);
}

/// Checked slice range validation preventing offset truncation or wrap-around before memory access.
pub fn checkedByteRange(region_len: usize, offset: u64, len: usize) BoundsError!ByteRange {
    const off = std.math.cast(usize, offset) orelse return error.OutOfBounds;
    if (off > region_len or len > region_len - off) return error.OutOfBounds;
    return .{ .start = off, .end = off + len };
}

/// Monotonic nanosecond clock source for lease acquisition, renewal, and commit-time fencing.
pub const Clock = struct {
    ctx: ?*anyopaque = null,
    now_ns_fn: *const fn (ctx: ?*anyopaque) u64 = monotonicNowNs,

    pub fn nowNs(self: Clock) u64 {
        return self.now_ns_fn(self.ctx);
    }
};

/// Default monotonic nanosecond clock via Zig's cross-platform awake clock.
pub fn monotonicNowNs(_: ?*anyopaque) u64 {
    const ns = std.Io.Clock.awake.now(std.Options.debug_io).nanoseconds;
    if (ns <= 0) return 0;
    return std.math.cast(u64, ns) orelse std.math.maxInt(u64);
}

/// Thread-safe manual nanosecond clock for deterministic lease and commit-fence tests.
pub const ManualClock = struct {
    now_ns: std.atomic.Value(u64),

    pub fn init(start_ns: u64) ManualClock {
        return .{ .now_ns = .init(start_ns) };
    }

    pub fn set(self: *ManualClock, ns: u64) void {
        self.now_ns.store(ns, .release);
    }

    pub fn advance(self: *ManualClock, delta_ns: u64) void {
        _ = self.now_ns.fetchAdd(delta_ns, .acq_rel);
    }

    pub fn clock(self: *ManualClock) Clock {
        return .{ .ctx = self, .now_ns_fn = onNow };
    }

    fn onNow(ctx: ?*anyopaque) u64 {
        const self: *ManualClock = @ptrCast(@alignCast(ctx.?));
        return self.now_ns.load(.acquire);
    }
};

/// Software cache-line maintenance vtable (hardware clwb/dc-cvac by default; custom ops require a fabric arbiter).
pub const CacheOps = struct {
    ctx: ?*anyopaque = null,
    flush_fn: *const fn (ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void = hwFlush,
    invalidate_fn: *const fn (ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void = hwInvalidate,
    fence_fn: *const fn (ctx: ?*anyopaque) void = hwFence,
    coherent_view: ?bool = null,

    /// True only when all nodes share one coherent backing where in-region atomic CAS is fabric-visible.
    pub fn isCoherentView(self: CacheOps) bool {
        if (self.coherent_view) |explicit| return explicit;
        return self.ctx == null and
            self.flush_fn == hwFlush and
            self.invalidate_fn == hwInvalidate and
            self.fence_fn == hwFence;
    }

    pub fn flush(self: CacheOps, region: []u8, offset: u64, len: usize) BoundsError!void {
        _ = try checkedByteRange(region.len, offset, len);
        self.flush_fn(self.ctx, region, offset, len);
    }

    pub fn invalidate(self: CacheOps, region: []u8, offset: u64, len: usize) BoundsError!void {
        _ = try checkedByteRange(region.len, offset, len);
        self.invalidate_fn(self.ctx, region, offset, len);
    }

    pub fn fence(self: CacheOps) void {
        self.fence_fn(self.ctx);
    }
};

/// Node-local tier-1 lock shared across handles on the same host before touching shared fabric state.
pub const NodeLock = struct {
    held: std.atomic.Value(u32) = .init(0),

    pub fn lock(self: *NodeLock) void {
        while (self.held.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    pub fn unlock(self: *NodeLock) void {
        self.held.store(0, .release);
    }
};

pub const ArbiterError = error{ OutOfBounds, BadAlignment };

/// Injectable fabric-level lease arbitration lock (shared control-plane or coherent in-region CAS gate).
pub const LeaseArbiter = struct {
    ctx: ?*anyopaque = null,
    lock_fn: *const fn (ctx: ?*anyopaque, region: []u8, gate_offset: u64) ArbiterError!void = regionCasLock,
    unlock_fn: *const fn (ctx: ?*anyopaque, region: []u8, gate_offset: u64) void = regionCasUnlock,
    is_fabric_wide: bool = false,

    pub const in_region_cas: LeaseArbiter = .{ .is_fabric_wide = false };

    pub fn lock(self: LeaseArbiter, region: []u8, gate_offset: u64) ArbiterError!void {
        return self.lock_fn(self.ctx, region, gate_offset);
    }

    pub fn unlock(self: LeaseArbiter, region: []u8, gate_offset: u64) void {
        self.unlock_fn(self.ctx, region, gate_offset);
    }
};

/// Out-of-band fabric controller arbiter for non-coherent nodes holding distinct local views.
pub const FabricLeaseController = struct {
    gate: NodeLock = .{},

    pub fn arbiter(self: *FabricLeaseController) LeaseArbiter {
        return .{ .ctx = self, .lock_fn = onLock, .unlock_fn = onUnlock, .is_fabric_wide = true };
    }

    fn onLock(ctx: ?*anyopaque, _: []u8, _: u64) ArbiterError!void {
        const self: *FabricLeaseController = @ptrCast(@alignCast(ctx.?));
        self.gate.lock();
    }

    fn onUnlock(ctx: ?*anyopaque, _: []u8, _: u64) void {
        const self: *FabricLeaseController = @ptrCast(@alignCast(ctx.?));
        self.gate.unlock();
    }
};

fn gatePtr(region: []u8, gate_offset: u64) ArbiterError!*std.atomic.Value(u32) {
    const r = try checkedByteRange(region.len, gate_offset, @sizeOf(u32));
    const addr = std.math.add(usize, @intFromPtr(region.ptr), r.start) catch return error.OutOfBounds;
    if (addr % @alignOf(u32) != 0) return error.BadAlignment;
    return @ptrCast(@alignCast(region.ptr + r.start));
}

fn regionCasLock(_: ?*anyopaque, region: []u8, gate_offset: u64) ArbiterError!void {
    const gate = try gatePtr(region, gate_offset);
    while (gate.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn regionCasUnlock(_: ?*anyopaque, region: []u8, gate_offset: u64) void {
    const gate = gatePtr(region, gate_offset) catch return;
    gate.store(0, .release);
}

var fallback_barrier: std.atomic.Value(u32) = .init(0);

fn fallbackFence(comptime order: std.builtin.AtomicOrder) void {
    _ = fallback_barrier.rmw(.Add, 0, order);
}

var clwb_probed: std.atomic.Value(u8) = .init(0);

fn cpuid(leaf: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (eax),
          [_] "={ebx}" (ebx),
          [_] "={ecx}" (ecx),
          [_] "={edx}" (edx),
        : [_] "{eax}" (leaf),
          [_] "{ecx}" (@as(u32, 0)),
    );
    return .{ eax, ebx, ecx, edx };
}

/// True when the running x86_64 CPU advertises CLWB (CPUID leaf 7, EBX bit 24).
pub fn x86HasClwb() bool {
    if (comptime builtin.cpu.arch != .x86_64) return false;
    if (comptime std.Target.x86.featureSetHas(builtin.cpu.features, .clwb)) return true;
    return switch (clwb_probed.load(.acquire)) {
        1 => true,
        2 => false,
        else => blk: {
            const has = builtin.zig_backend == .stage2_llvm and
                cpuid(0)[0] >= 7 and (cpuid(7)[1] & (@as(u32, 1) << 24)) != 0;
            clwb_probed.store(if (has) 1 else 2, .release);
            break :blk has;
        },
    };
}

fn checkedAddrSpan(region: []u8, offset: u64, len: usize) ?struct { start: usize, end: usize } {
    if (len == 0) return null;
    const r = checkedByteRange(region.len, offset, len) catch return null;
    const base_addr = @intFromPtr(region.ptr);
    const start_addr = std.math.add(usize, base_addr, r.start) catch return null;
    const end_addr = std.math.add(usize, base_addr, r.end) catch return null;
    return .{ .start = start_addr & ~(cache_line_bytes - 1), .end = end_addr };
}

/// Hardware cache-line writeback before epoch publish: clwb on x86_64 (clflush fallback), dc cvac on aarch64.
pub fn hwFlush(_: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
    const span = checkedAddrSpan(region, offset, len) orelse return;
    var addr = span.start;
    if (comptime builtin.cpu.arch == .x86_64) {
        if (comptime builtin.zig_backend == .stage2_llvm) {
            const use_clwb = x86HasClwb();
            while (addr < span.end) {
                if (use_clwb) {
                    asm volatile ("clwb (%%rax)"
                        :
                        : [_] "{rax}" (addr),
                        : .{ .memory = true });
                } else {
                    asm volatile ("clflush (%%rax)"
                        :
                        : [_] "{rax}" (addr),
                        : .{ .memory = true });
                }
                addr = std.math.add(usize, addr, cache_line_bytes) catch break;
            }
        } else {
            while (addr < span.end) {
                asm volatile ("clflush (%%rax)"
                    :
                    : [_] "{rax}" (addr),
                    : .{ .memory = true });
                addr = std.math.add(usize, addr, cache_line_bytes) catch break;
            }
        }
        asm volatile ("sfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        while (addr < span.end) {
            asm volatile ("dc cvac, %[p]"
                :
                : [p] "r" (addr),
                : .{ .memory = true });
            addr = std.math.add(usize, addr, cache_line_bytes) catch break;
        }
        asm volatile ("dsb ish" ::: .{ .memory = true });
    } else {
        fallbackFence(.release);
    }
}

/// Hardware cache-line invalidation before read: clflush on x86_64, EL0-safe dc civac on aarch64.
pub fn hwInvalidate(_: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
    const span = checkedAddrSpan(region, offset, len) orelse return;
    var addr = span.start;
    if (comptime builtin.cpu.arch == .x86_64) {
        while (addr < span.end) {
            asm volatile ("clflush (%%rax)"
                :
                : [_] "{rax}" (addr),
                : .{ .memory = true });
            addr = std.math.add(usize, addr, cache_line_bytes) catch break;
        }
        asm volatile ("mfence\nlfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        while (addr < span.end) {
            asm volatile ("dc civac, %[p]"
                :
                : [p] "r" (addr),
                : .{ .memory = true });
            addr = std.math.add(usize, addr, cache_line_bytes) catch break;
        }
        asm volatile ("dsb ish\nisb" ::: .{ .memory = true });
    } else {
        fallbackFence(.acquire);
    }
}

/// Full memory barrier pairing software cache maintenance with directory epoch visibility.
pub fn hwFence(_: ?*anyopaque) void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("mfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dsb ish" ::: .{ .memory = true });
    } else {
        fallbackFence(.seq_cst);
    }
}
