//! Real-heap allocation cap probe (boot-cached) and per-session cached hot flag reader for Vulkan.
const std = @import("std");
const builtin = @import("builtin");

pub const gib: u64 = 1 << 30;
pub const max_probe_chunks: usize = 1024;
pub const cache_schema_version: u32 = 1;

pub const ProbeError = error{
    InvalidConfig,
    AllocationRefused,
    DeviceFailure,
};

pub const ProbeConfig = struct {
    reported_heap_bytes: u64,
    step_bytes: u64 = gib,
    headroom_bytes: u64 = 0,
    max_chunks: usize = max_probe_chunks,
};

pub const ProbeResult = struct {
    reported_bytes: u64,
    probed_bytes: u64,
    usable_bytes: u64,
    step_bytes: u64,
    chunks_allocated: u32,
    hit_refusal: bool,
    from_cache: bool = false,

    /// Bytes reported by the driver that could not actually be committed concurrently.
    pub fn overreportBytes(self: ProbeResult) u64 {
        return self.reported_bytes -| self.probed_bytes;
    }

    /// True when the probed cap falls materially below driver-reported heap size.
    pub fn hasDiscrepancy(self: ProbeResult) bool {
        return self.hit_refusal and self.probed_bytes < self.reported_bytes;
    }
};

/// Backend-agnostic allocation hooks so the probe runs against live Vulkan or deterministic fakes.
pub const AllocatorHooks = struct {
    ctx: *anyopaque,
    alloc_chunk: *const fn (ctx: *anyopaque, bytes: u64) ProbeError!u64,
    free_chunk: *const fn (ctx: *anyopaque, handle: u64) void,
};

/// Probes real concurrent allocatable heap capacity in step_bytes increments, freeing all chunks before return.
pub fn probeHeapCap(hooks: AllocatorHooks, cfg: ProbeConfig) ProbeError!ProbeResult {
    if (cfg.reported_heap_bytes == 0 or cfg.step_bytes == 0) return error.InvalidConfig;
    if (cfg.max_chunks == 0 or cfg.max_chunks > max_probe_chunks) return error.InvalidConfig;

    var handles: [max_probe_chunks]u64 = undefined;
    var count: usize = 0;
    defer {
        var i = count;
        while (i > 0) {
            i -= 1;
            hooks.free_chunk(hooks.ctx, handles[i]);
        }
    }

    const max_by_reported = cfg.reported_heap_bytes / cfg.step_bytes;
    const limit: usize = @intCast(@min(max_by_reported, cfg.max_chunks));
    var hit_refusal = false;

    while (count < limit) {
        const handle = hooks.alloc_chunk(hooks.ctx, cfg.step_bytes) catch |err| switch (err) {
            error.AllocationRefused => {
                hit_refusal = true;
                break;
            },
            else => return err,
        };
        handles[count] = handle;
        count += 1;
    }

    const probed_bytes = @as(u64, count) * cfg.step_bytes;
    const usable_bytes = probed_bytes -| cfg.headroom_bytes;
    return .{
        .reported_bytes = cfg.reported_heap_bytes,
        .probed_bytes = probed_bytes,
        .usable_bytes = usable_bytes,
        .step_bytes = cfg.step_bytes,
        .chunks_allocated = @intCast(count),
        .hit_refusal = hit_refusal,
        .from_cache = false,
    };
}

pub const CacheRecord = struct {
    schema: u32 = cache_schema_version,
    boot_id: []const u8,
    device_key: []const u8,
    reported_bytes: u64,
    probed_bytes: u64,
    step_bytes: u64,
    hit_refusal: bool,
};

/// Serializes one boot-scoped probe record as deterministic single-line key=value text.
pub fn formatCacheRecordAlloc(a: std.mem.Allocator, rec: CacheRecord) std.mem.Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        a,
        "schema={d}\nboot_id={s}\ndevice_key={s}\nreported_bytes={d}\nprobed_bytes={d}\nstep_bytes={d}\nrefusal={d}\n",
        .{
            rec.schema,
            rec.boot_id,
            rec.device_key,
            rec.reported_bytes,
            rec.probed_bytes,
            rec.step_bytes,
            @as(u8, @intFromBool(rec.hit_refusal)),
        },
    );
}

/// Parses a cache record; returns null on malformed text, wrong schema, or mismatched boot/device identity.
pub fn parseCacheRecord(
    text: []const u8,
    expect_boot_id: []const u8,
    expect_device_key: []const u8,
    headroom_bytes: u64,
) ?ProbeResult {
    var schema: ?u32 = null;
    var boot_id: ?[]const u8 = null;
    var device_key: ?[]const u8 = null;
    var reported: ?u64 = null;
    var probed: ?u64 = null;
    var step: ?u64 = null;
    var refusal: ?bool = null;

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return null;
        const k = line[0..eq];
        const v = line[eq + 1 ..];
        if (std.mem.eql(u8, k, "schema")) {
            schema = std.fmt.parseInt(u32, v, 10) catch return null;
        } else if (std.mem.eql(u8, k, "boot_id")) {
            boot_id = v;
        } else if (std.mem.eql(u8, k, "device_key")) {
            device_key = v;
        } else if (std.mem.eql(u8, k, "reported_bytes")) {
            reported = std.fmt.parseInt(u64, v, 10) catch return null;
        } else if (std.mem.eql(u8, k, "probed_bytes")) {
            probed = std.fmt.parseInt(u64, v, 10) catch return null;
        } else if (std.mem.eql(u8, k, "step_bytes")) {
            step = std.fmt.parseInt(u64, v, 10) catch return null;
        } else if (std.mem.eql(u8, k, "refusal")) {
            if (std.mem.eql(u8, v, "0")) {
                refusal = false;
            } else if (std.mem.eql(u8, v, "1")) {
                refusal = true;
            } else return null;
        } else {
            return null;
        }
    }

    if (schema != cache_schema_version) return null;
    const bid = boot_id orelse return null;
    const dkey = device_key orelse return null;
    if (bid.len == 0 or dkey.len == 0) return null;
    if (!std.mem.eql(u8, bid, expect_boot_id)) return null;
    if (!std.mem.eql(u8, dkey, expect_device_key)) return null;
    const rep = reported orelse return null;
    const prb = probed orelse return null;
    const stp = step orelse return null;
    const ref = refusal orelse return null;
    if (rep == 0 or stp == 0 or prb > rep) return null;
    const chunks = prb / stp;
    if (chunks > max_probe_chunks) return null;
    return .{
        .reported_bytes = rep,
        .probed_bytes = prb,
        .usable_bytes = prb -| headroom_bytes,
        .step_bytes = stp,
        .chunks_allocated = @intCast(chunks),
        .hit_refusal = ref,
        .from_cache = true,
    };
}

/// Reads the Linux per-boot UUID from /proc/sys/kernel/random/boot_id, or returns null when unavailable.
pub fn readLinuxBootId(io: std.Io, buf: *[64]u8) ?[]const u8 {
    if (comptime builtin.os.tag != .linux) return null;
    return readTrimmedFile(io, "/proc/sys/kernel/random/boot_id", buf);
}

fn readTrimmedFile(io: std.Io, path: []const u8, buf: *[64]u8) ?[]const u8 {
    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null;
    defer file.close(io);
    const n = file.readPositionalAll(io, buf, 0) catch return null;
    const trimmed = std.mem.trim(u8, buf[0..n], " \t\r\n");
    return if (trimmed.len > 0) trimmed else null;
}

/// Loads a boot-cached probe result from cache_path when valid, else runs hooks and atomically writes the cache.
pub fn probeHeapCapCached(
    a: std.mem.Allocator,
    io: std.Io,
    cache_dir: std.Io.Dir,
    cache_name: []const u8,
    boot_id: []const u8,
    device_key: []const u8,
    hooks: AllocatorHooks,
    cfg: ProbeConfig,
) ProbeError!ProbeResult {
    if (cache_dir.openFile(io, cache_name, .{})) |file| {
        defer file.close(io);
        var buf: [512]u8 = undefined;
        if (file.readPositionalAll(io, &buf, 0)) |n| {
            if (parseCacheRecord(buf[0..n], boot_id, device_key, cfg.headroom_bytes)) |cached| {
                if (cached.reported_bytes == cfg.reported_heap_bytes and cached.step_bytes == cfg.step_bytes) {
                    return cached;
                }
            }
        } else |_| {}
    } else |_| {}

    const fresh = try probeHeapCap(hooks, cfg);
    writeCacheAtomic(a, io, cache_dir, cache_name, .{
        .boot_id = boot_id,
        .device_key = device_key,
        .reported_bytes = fresh.reported_bytes,
        .probed_bytes = fresh.probed_bytes,
        .step_bytes = fresh.step_bytes,
        .hit_refusal = fresh.hit_refusal,
    });
    return fresh;
}

var stage_seq = std.atomic.Value(u64).init(1);

fn currentPid() u64 {
    return switch (builtin.os.tag) {
        .linux => @intCast(std.os.linux.getpid()),
        .windows => std.os.windows.GetCurrentProcessId(),
        else => @intCast(std.c.getpid()),
    };
}

/// Exclusive per-writer staging file that syncs and atomically renames into place without inode aliasing.
pub const StagedCacheWrite = struct {
    tmp_name: []u8,
    file: std.Io.File,
    closed: bool = false,

    pub fn openExclusive(
        a: std.mem.Allocator,
        io: std.Io,
        dir: std.Io.Dir,
        name: []const u8,
    ) !StagedCacheWrite {
        const pid = currentPid();
        for (0..16) |_| {
            const seq = stage_seq.fetchAdd(1, .monotonic);
            var rnd: [8]u8 = undefined;
            io.random(&rnd);
            const nonce = std.mem.readInt(u64, &rnd, .little);
            const tmp_name = try std.fmt.allocPrint(a, "{s}.{d}.{d}.{x:0>16}.tmp", .{ name, pid, seq, nonce });
            const file = dir.createFile(io, tmp_name, .{ .exclusive = true, .truncate = false }) catch |err| {
                a.free(tmp_name);
                if (err == error.PathAlreadyExists) continue;
                return err;
            };
            return .{ .tmp_name = tmp_name, .file = file };
        }
        return error.PathAlreadyExists;
    }

    pub fn finishAndPublish(
        self: *StagedCacheWrite,
        io: std.Io,
        dir: std.Io.Dir,
        name: []const u8,
        body: []const u8,
    ) !void {
        errdefer self.abort(io, dir);
        try self.file.writeStreamingAll(io, body);
        try self.file.sync(io);
        self.file.close(io);
        self.closed = true;
        try dir.rename(self.tmp_name, dir, name, io);
    }

    pub fn abort(self: *StagedCacheWrite, io: std.Io, dir: std.Io.Dir) void {
        if (!self.closed) {
            self.file.close(io);
            self.closed = true;
        }
        dir.deleteFile(io, self.tmp_name) catch {};
    }

    pub fn deinit(self: *StagedCacheWrite, a: std.mem.Allocator) void {
        a.free(self.tmp_name);
        self.* = undefined;
    }
};

pub fn writeCacheAtomic(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    rec: CacheRecord,
) void {
    const body = formatCacheRecordAlloc(a, rec) catch return;
    defer a.free(body);
    var staged = StagedCacheWrite.openExclusive(a, io, dir, name) catch return;
    defer staged.deinit(a);
    staged.finishAndPublish(io, dir, name, body) catch return;
}

/// Lock-free per-session cached hot flag table backed by a single atomic u64 bitmask (zero hot-path syscalls).
pub fn SessionFlagCache(comptime FlagEnum: type) type {
    const vals = std.enums.values(FlagEnum);
    if (vals.len == 0 or vals.len > 64) {
        @compileError("SessionFlagCache supports enums with 1..64 flags");
    }

    return struct {
        const Self = @This();

        bits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        generation: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

        /// Populates all flags once at session start via caller-supplied validated reader (e.g. platform.environment).
        pub fn initFrom(reader: anytype) Self {
            var self: Self = .{};
            self.refresh(reader);
            return self;
        }

        /// Re-reads all flags at a session boundary and publishes them atomically with release ordering.
        pub fn refresh(self: *Self, reader: anytype) void {
            var mask: u64 = 0;
            inline for (vals, 0..) |flag, idx| {
                if (reader.read(flag)) {
                    mask |= (@as(u64, 1) << @intCast(idx));
                }
            }
            self.bits.store(mask, .release);
            _ = self.generation.fetchAdd(1, .release);
        }

        /// O(1) hot-path flag check with acquire ordering and zero environment syscalls.
        pub inline fn isEnabled(self: *const Self, flag: FlagEnum) bool {
            const idx = enumBitIndex(flag);
            return (self.bits.load(.acquire) & (@as(u64, 1) << idx)) != 0;
        }

        /// Returns the raw bitmask snapshot for diagnostic telemetry or fast branch checks.
        pub fn snapshot(self: *const Self) u64 {
            return self.bits.load(.acquire);
        }

        /// Number of session refreshes completed so far.
        pub fn refreshCount(self: *const Self) u64 {
            return self.generation.load(.acquire);
        }

        fn enumBitIndex(flag: FlagEnum) u6 {
            inline for (vals, 0..) |v, idx| {
                if (flag == v) return @intCast(idx);
            }
            unreachable;
        }
    };
}

/// Default Vulkan hot-path feature switches cached once per serving session.
pub const VulkanHotFlag = enum {
    online_decode_sdpa,
    fused_qknorm_rope,
    fused_gate_up_swiglu,
    mid_round_bf16,
    heap_probe_cache,
};

test {
    _ = @import("vkprobe_test.zig");
}
