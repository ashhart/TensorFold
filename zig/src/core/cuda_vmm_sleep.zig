//! Opt-in CUDA VMM sleep/wake: physical memory released and remapped at the same reserved virtual addresses.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

/// Strict and off by default; `1` is refused at startup until a server endpoint drives sleep and wake.
pub const env_name = "TF_CUDA_VMM_SLEEP_WAKE";
pub const unwired = "TF_CUDA_VMM_SLEEP_WAKE=1: GPU sleep/wake has no server endpoint yet; unset it or set 0";

/// Null when unset or 0; the registry's refusal for a malformed value; `unwired` for 1.
pub fn refusal(a: Allocator, environment: anytype) !?[]const u8 {
    const settings = @import("sys").environment;
    const raw = environment.get(env_name) orelse return null;
    const on = settings.parse(env_name, raw) catch return try settings.describe(a, env_name, raw);
    return if ((on orelse 0) == 1) unwired else null;
}

pub const Error = error{
    BadGranularity,
    Overflow,
    OutOfRange,
    ReserveFailed,
    ActiveLanes,
    NotAwake,
    NotAsleep,
    Broken,
    OutOfMemory,
    MapFailed,
    AccessFailed,
    UnmapFailed,
    ReleaseFailed,
    FreeFailed,
    CopyFailed,
    ShortSource,
    SourceHashMismatch,
    WeightHashMismatch,
    KvMismatch,
    UnknownGraph,
    GraphsBlocked,
};

/// The driver calls the region makes; the CUDA one is cuda_vmm_sleep_cuda.zig, tests inject their own.
pub const Driver = struct {
    ctx: *anyopaque,
    vt: *const VTable,

    pub const VTable = struct {
        reserve: *const fn (*anyopaque, len: usize, alignment: usize) ?u64,
        free_va: *const fn (*anyopaque, va: u64, len: usize) bool,
        create: *const fn (*anyopaque, len: usize) ?u64,
        release: *const fn (*anyopaque, handle: u64) bool,
        map: *const fn (*anyopaque, va: u64, len: usize, handle: u64) bool,
        set_access: *const fn (*anyopaque, va: u64, len: usize) bool,
        unmap: *const fn (*anyopaque, va: u64, len: usize) bool,
        write: *const fn (*anyopaque, va: u64, bytes: []const u8) bool,
        read: *const fn (*anyopaque, va: u64, out: []u8) bool,
    };
};

/// The checkpoint's bytes of tensor `index` from `offset`, filling `out`; false when the source cannot.
pub const Source = struct {
    ctx: *anyopaque,
    read: *const fn (*anyopaque, index: usize, offset: usize, out: []u8) bool,
};

pub const Tensor = struct { name: []const u8, offset: usize, len: usize, sha256: [32]u8 = @splat(0) };
const Kv = struct { offset: usize, len: usize, spill: []u8 = &.{}, sha256: [32]u8 = @splat(0) };

pub const Options = struct {
    /// Bytes the region must hold; rounded up to whole chunks.
    bytes: usize,
    /// The driver's allocation granularity: a nonzero power of two.
    granularity: usize,
    /// Bytes per physical handle, a multiple of `granularity` (0: one granularity).
    chunk: usize = 0,
    /// Host bytes streamed per copy while a wake re-reads the checkpoint.
    staging: usize = 1 << 20,
};

pub const State = enum { asleep, awake, broken };

pub const Stats = struct { sleeps: u64 = 0, wakes: u64 = 0, reserves: u64 = 0, captures: u64 = 0 };

/// `x` rounded up to a multiple of the power of two `to`, or Overflow.
pub fn alignUp(x: usize, to: usize) Error!usize {
    if (to == 0 or !std.math.isPowerOfTwo(to)) return error.BadGranularity;
    const bumped = std.math.add(usize, x, to - 1) catch return error.Overflow;
    return bumped & ~(to - 1);
}

/// One reserved virtual range whose physical chunks sleep and wake; tensors and KV keep their addresses.
pub const Region = struct {
    gpa: Allocator,
    driver: Driver,
    va: u64,
    len: usize,
    chunk: usize,
    staging: usize,
    handles: []?u64,
    mapped: []bool,
    reserved: bool = true,
    used: usize = 0,
    tensors: std.ArrayList(Tensor) = .empty,
    kv: std.ArrayList(Kv) = .empty,
    graphs: std.ArrayList(u64) = .empty,
    state: State = .asleep,
    loaded: bool = false,
    verified: bool = false,
    stats: Stats = .{},

    /// Reserves the whole range once; nothing is mapped until `load`.
    pub fn init(gpa: Allocator, driver: Driver, o: Options) Error!Region {
        _ = try alignUp(0, o.granularity);
        const chunk = if (o.chunk == 0) o.granularity else o.chunk;
        if (chunk % o.granularity != 0) return error.BadGranularity;
        if (o.bytes == 0 or o.staging == 0) return error.OutOfRange;
        const len = try alignUpMultiple(o.bytes, chunk);
        const handles = gpa.alloc(?u64, len / chunk) catch return error.OutOfMemory;
        errdefer gpa.free(handles);
        @memset(handles, null);
        const mapped = gpa.alloc(bool, len / chunk) catch return error.OutOfMemory;
        errdefer gpa.free(mapped);
        @memset(mapped, false);
        const va = driver.vt.reserve(driver.ctx, len, o.granularity) orelse return error.ReserveFailed;
        if (va % o.granularity != 0) {
            return if (driver.vt.free_va(driver.ctx, va, len)) error.ReserveFailed else error.FreeFailed;
        }
        _ = std.math.add(u64, va, len) catch {
            return if (driver.vt.free_va(driver.ctx, va, len)) error.Overflow else error.FreeFailed;
        };
        return .{ .gpa = gpa, .driver = driver, .va = va, .len = len, .chunk = chunk, .staging = o.staging, .handles = handles, .mapped = mapped, .stats = .{ .reserves = 1 } };
    }

    /// Unmaps and releases every chunk, frees the reservation, then host buffers; a failure keeps the rest owned.
    pub fn deinit(r: *Region) Error!void {
        r.verified = false;
        try r.releaseAll();
        if (r.reserved) {
            if (!r.driver.vt.free_va(r.driver.ctx, r.va, r.len)) {
                r.state = .broken;
                return error.FreeFailed;
            }
            r.reserved = false;
        }
        for (r.kv.items) |k| r.gpa.free(k.spill);
        r.kv.deinit(r.gpa);
        r.tensors.deinit(r.gpa);
        r.graphs.deinit(r.gpa);
        r.gpa.free(r.handles);
        r.gpa.free(r.mapped);
    }

    /// A broken region's retry: unmaps and releases what it still holds; once nothing is held it is asleep again.
    pub fn recover(r: *Region) Error!void {
        if (r.state != .broken) return error.NotAsleep;
        try r.releaseAll();
        r.state = .asleep;
    }

    fn bump(r: *Region, len: usize, alignment: usize) Error!usize {
        if (len == 0) return error.OutOfRange;
        const next = std.math.add(u64, r.va, r.used) catch return error.Overflow;
        const at: usize = @intCast(try alignUp(@intCast(next), alignment) - r.va);
        const end = std.math.add(usize, at, len) catch return error.Overflow;
        if (end > r.len) return error.OutOfRange;
        r.used = end;
        return at;
    }

    /// The virtual address of a new weight tensor; placing is only allowed before the first load.
    pub fn place(r: *Region, name: []const u8, len: usize, alignment: usize) Error!u64 {
        if (r.loaded) return error.NotAsleep;
        const at = try r.bump(len, alignment);
        r.tensors.append(r.gpa, .{ .name = name, .offset = at, .len = len }) catch return error.OutOfMemory;
        return r.va + at;
    }

    /// The virtual address of a KV range whose raw bytes a sleep spills to host and a wake restores.
    pub fn placeKv(r: *Region, len: usize, alignment: usize) Error!u64 {
        if (r.loaded) return error.NotAsleep;
        const at = try r.bump(len, alignment);
        const spill = r.gpa.alloc(u8, len) catch return error.OutOfMemory;
        errdefer r.gpa.free(spill);
        r.kv.append(r.gpa, .{ .offset = at, .len = len, .spill = spill }) catch return error.OutOfMemory;
        return r.va + at;
    }

    /// Records a graph exec captured against the region's addresses; wakes keep it, so it is never captured again.
    pub fn capture(r: *Region, exec: u64) Error!void {
        r.graphs.append(r.gpa, exec) catch return error.OutOfMemory;
        r.stats.captures += 1;
    }

    /// Whether `exec` may launch: awake, every chunk mapped, and every tensor's bytes verified since the last map.
    pub fn admitLaunch(r: *const Region, exec: u64) Error!void {
        if (std.mem.indexOfScalar(u64, r.graphs.items, exec) == null) return error.UnknownGraph;
        if (r.state != .awake or !r.verified) return error.GraphsBlocked;
        for (r.handles) |h| if (h == null) return error.GraphsBlocked;
    }

    /// The first map: streams every tensor, records its SHA-256 and verifies the device bytes against it.
    pub fn load(r: *Region, src: Source) Error!void {
        if (r.state != .asleep or r.loaded) return error.NotAsleep;
        try r.mapAll();
        r.fill(src, true) catch |err| {
            r.releaseAll() catch {};
            return err;
        };
        r.loaded = true;
        r.verified = true;
        r.state = .awake;
    }

    /// Spills KV raw bytes, closes the launch gate, then unmaps and releases every chunk; addresses stay reserved.
    pub fn sleep(r: *Region, active_lanes: usize) Error!void {
        if (r.state == .broken) return error.Broken;
        if (r.state != .awake) return error.NotAwake;
        if (active_lanes != 0) return error.ActiveLanes;
        for (r.kv.items) |*k| {
            if (!r.driver.vt.read(r.driver.ctx, r.va + k.offset, k.spill)) return error.CopyFailed;
            Sha256.hash(k.spill, &k.sha256, .{});
        }
        r.verified = false;
        for (r.handles, r.mapped, 0..) |*slot, *mapped, i| {
            const h = slot.* orelse continue;
            if (mapped.* and !r.driver.vt.unmap(r.driver.ctx, r.va + i * r.chunk, r.chunk)) {
                r.state = .broken;
                return error.UnmapFailed;
            }
            mapped.* = false;
            if (!r.driver.vt.release(r.driver.ctx, h)) {
                r.state = .broken;
                return error.ReleaseFailed;
            }
            slot.* = null;
        }
        r.state = .asleep;
        r.stats.sleeps += 1;
    }

    /// Maps new physical chunks at the same addresses, re-streams and verifies every tensor, restores KV bytes.
    pub fn wake(r: *Region, src: Source) Error!void {
        if (r.state == .broken) return error.Broken;
        if (r.state != .asleep or !r.loaded) return error.NotAsleep;
        try r.mapAll();
        r.fill(src, false) catch |err| {
            r.releaseAll() catch {};
            return err;
        };
        r.restoreKv() catch |err| {
            r.releaseAll() catch {};
            return err;
        };
        r.verified = true;
        r.state = .awake;
        r.stats.wakes += 1;
    }

    /// Every chunk mapped in order, each handle and mapping owned as soon as it exists; a failure cleans up after it.
    fn mapAll(r: *Region) Error!void {
        for (r.handles, r.mapped, 0..) |*slot, *mapped, i| {
            const at = r.va + i * r.chunk;
            slot.* = r.driver.vt.create(r.driver.ctx, r.chunk) orelse {
                r.releaseAll() catch {};
                return error.OutOfMemory;
            };
            if (!r.driver.vt.map(r.driver.ctx, at, r.chunk, slot.*.?)) {
                r.releaseAll() catch {};
                return error.MapFailed;
            }
            mapped.* = true;
            if (!r.driver.vt.set_access(r.driver.ctx, at, r.chunk)) {
                r.releaseAll() catch {};
                return error.AccessFailed;
            }
        }
    }

    /// Unmaps then releases every held chunk; a failed unmap or release keeps that chunk owned and the region broken.
    fn releaseAll(r: *Region) Error!void {
        r.verified = false;
        var stuck = false;
        var unreleased = false;
        for (r.handles, r.mapped, 0..) |*slot, *mapped, i| {
            const h = slot.* orelse continue;
            if (mapped.*) {
                if (!r.driver.vt.unmap(r.driver.ctx, r.va + i * r.chunk, r.chunk)) {
                    stuck = true;
                    continue;
                }
                mapped.* = false;
            }
            if (!r.driver.vt.release(r.driver.ctx, h)) {
                unreleased = true;
                continue;
            }
            slot.* = null;
        }
        if (stuck or unreleased) {
            r.state = .broken;
            return if (stuck) error.UnmapFailed else error.ReleaseFailed;
        }
        if (r.state != .broken) r.state = .asleep;
    }

    /// Streams each tensor through a staging buffer; `record` keeps its SHA-256, otherwise it must match the kept one.
    fn fill(r: *Region, src: Source, record: bool) Error!void {
        const stage = r.gpa.alloc(u8, r.staging) catch return error.OutOfMemory;
        defer r.gpa.free(stage);
        for (r.tensors.items, 0..) |*tensor, index| {
            var streamed = Sha256.init(.{});
            var done: usize = 0;
            while (done < tensor.len) {
                const n = @min(stage.len, tensor.len - done);
                if (!src.read(src.ctx, index, done, stage[0..n])) return error.ShortSource;
                streamed.update(stage[0..n]);
                if (!r.driver.vt.write(r.driver.ctx, r.va + tensor.offset + done, stage[0..n])) return error.CopyFailed;
                done += n;
            }
            const sum = streamed.finalResult();
            if (record) tensor.sha256 = sum else if (!std.mem.eql(u8, &sum, &tensor.sha256)) return error.SourceHashMismatch;
            if (!std.mem.eql(u8, &(try r.deviceSha(tensor.offset, tensor.len, stage)), &tensor.sha256))
                return error.WeightHashMismatch;
        }
    }

    /// The raw spilled KV bytes written back, then read back and compared by SHA-256.
    fn restoreKv(r: *Region) Error!void {
        const stage = r.gpa.alloc(u8, r.staging) catch return error.OutOfMemory;
        defer r.gpa.free(stage);
        for (r.kv.items) |k| {
            if (!r.driver.vt.write(r.driver.ctx, r.va + k.offset, k.spill)) return error.CopyFailed;
            if (!std.mem.eql(u8, &(try r.deviceSha(k.offset, k.len, stage)), &k.sha256)) return error.KvMismatch;
        }
    }

    fn deviceSha(r: *Region, offset: usize, len: usize, stage: []u8) Error![32]u8 {
        var h = Sha256.init(.{});
        var done: usize = 0;
        while (done < len) {
            const n = @min(stage.len, len - done);
            if (!r.driver.vt.read(r.driver.ctx, r.va + offset + done, stage[0..n])) return error.CopyFailed;
            h.update(stage[0..n]);
            done += n;
        }
        return h.finalResult();
    }

    /// Physical bytes the region holds now: whole chunks, zero while asleep.
    pub fn residentBytes(r: *const Region) usize {
        var n: usize = 0;
        for (r.handles) |h| n += @intFromBool(h != null);
        return n * r.chunk;
    }
};

/// `x` rounded up to a multiple of `to` (any nonzero size), or Overflow.
fn alignUpMultiple(x: usize, to: usize) Error!usize {
    if (to == 0) return error.BadGranularity;
    const rem = x % to;
    if (rem == 0) return x;
    return std.math.add(usize, x, to - rem) catch error.Overflow;
}
