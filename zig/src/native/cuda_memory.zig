//! CUDA memory admission arithmetic, and the host pool read from /proc/meminfo and validated, without a device.
const cuda = @import("cuda");
const std = @import("std");
const parked_pages = @import("parked_pages.zig");
const gib: f64 = 1 << 30;

/// Bytes of the checkpoint's safetensors (the weight map's files, else the folder's own), near enough to refuse early.
pub fn weightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    return mapped(gpa, io, d) catch |err| switch (err) {
        error.NoIndex, error.NoWeightMap => try listed(io, d),
        else => return err,
    };
}

/// The files model.safetensors.index.json's weight map names, each once.
fn mapped(gpa: std.mem.Allocator, io: std.Io, d: std.Io.Dir) !u64 {
    const text = d.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(1 << 26)) catch |err| {
        if (err == error.FileNotFound) return error.NoIndex;
        return err;
    };
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const map = if (parsed.value == .object) parsed.value.object.get("weight_map") else null;
    if (map == null) return error.NoWeightMap;
    if (map.? != .object) return error.InvalidWeightMap;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);
    var total: u64 = 0;
    var it = map.?.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string or !@import("checkpoint_config").index.shardName(e.value_ptr.string)) return error.InvalidWeightMap;
        if ((try seen.getOrPut(gpa, e.value_ptr.string)).found_existing) continue;
        const st = try d.statFile(io, e.value_ptr.string, .{});
        if (st.kind != .file) return error.InvalidWeightFile;
        total = std.math.add(u64, total, st.size) catch return error.WeightSizeOverflow;
    }
    return total;
}

/// The folder's own *.safetensors, for a checkpoint without an index.
fn listed(io: std.Io, d: std.Io.Dir) !u64 {
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        const st = try d.statFile(io, e.name, .{});
        if (st.kind != .file) return error.InvalidWeightFile;
        total = std.math.add(u64, total, st.size) catch return error.WeightSizeOverflow;
    }
    return total;
}

/// What /proc/meminfo says: MemTotal and MemAvailable in bytes (the page cache counts as available).
pub const MemInfo = struct { total: u64, available: u64 };

pub fn meminfo(text: []const u8) ?MemInfo {
    var total: ?u64 = null;
    var available: ?u64 = null;
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t");
        const key = words.next() orelse continue;
        const is_total = std.mem.eql(u8, key, "MemTotal");
        if (!is_total and !std.mem.eql(u8, key, "MemAvailable")) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB") or words.next() != null) return null;
        const bytes = std.math.mul(u64, kib, 1024) catch return null;
        if (is_total) {
            if (total != null) return null;
            total = bytes;
        } else {
            if (available != null) return null;
            available = bytes;
        }
    }
    const t = total orelse return null;
    const a = available orelse return null;
    return if (t > 0 and a <= t) .{ .total = t, .available = a } else null;
}

/// MemAvailable plus the free pages parked on the per-CPU lists (`zones`, read after it), at most MemTotal.
pub fn counting(m: MemInfo, zones: ?[]const u8) MemInfo {
    const parked = parked_pages.bytes(zones orelse return m, std.heap.pageSize());
    return .{ .total = m.total, .available = @min(m.total, m.available +| parked) };
}

/// Pinned host-cache room, after the CUDA streams when memory is unified.
pub fn hostCacheBytes(a: std.mem.Allocator, io: std.Io, asked: ?f64, room: u64, streams: u64, unified: bool) u64 {
    const m = hostMemory(a, io) orelse return 0;
    return hostCacheBudget(asked, m.available, room, streams, unified);
}

/// This host's own memory counters (meminfo, or GlobalMemoryStatusEx), which the switch's host domain reads.
pub fn hostMemory(a: std.mem.Allocator, io: std.Io) ?MemInfo {
    if (@import("builtin").os.tag == .windows) return windowsMem();
    const text = procText(a, io, "/proc/meminfo") orelse return null;
    const zones = procText(a, io, "/proc/zoneinfo");
    return counting(meminfo(text) orelse return null, zones);
}

/// Half the remaining room, with the old default as a floor, never beyond the room.
pub fn automaticCache(room: u64, minimum: u64) u64 {
    return @min(room, @max(minimum, room / 2));
}

/// Unified caches scale after streams; discrete cards retain the 8 GiB host default unless explicitly sized.
pub fn hostCacheBudget(asked: ?f64, available: u64, room: u64, streams: u64, unified: bool) u64 {
    const left = if (unified) @min(available -| streams, room -| streams) else available;
    if (asked) |g| {
        const want = if (g > 0) std.math.lossyCast(u64, g * (1 << 30)) else 0;
        return @min(want, available / 2);
    }
    return if (unified) automaticCache(left, 8 << 30) else @min(8 << 30, available / 2);
}

/// Physical host room for an explicit mapped allocation, including free pages parked on per-CPU lists.
pub fn hostPinnedRoom(a: std.mem.Allocator, io: std.Io, reserve_text: ?[]const u8) ?u64 {
    const m = hostMemInfo(a, io) orelse return null;
    const reserve = reserveBytes(reserve_text, m.total, false) catch return null;
    return m.available -| reserve;
}

/// The OS's physical memory counts, with Linux's parked pages included; null when they cannot be measured.
pub fn hostMemInfo(a: std.mem.Allocator, io: std.Io) ?MemInfo {
    if (@import("builtin").os.tag == .windows) return windowsMem();
    const text = procText(a, io, "/proc/meminfo") orelse return null;
    defer a.free(text);
    const zones = procText(a, io, "/proc/zoneinfo");
    defer if (zones) |bytes| a.free(bytes);
    return counting(meminfo(text) orelse return null, zones);
}

/// What GlobalMemoryStatusEx says about physical memory, in bytes (Windows; null where the call fails).
fn windowsMem() ?MemInfo {
    var s: MemoryStatusEx = std.mem.zeroes(MemoryStatusEx);
    s.dwLength = @sizeOf(MemoryStatusEx);
    if (GlobalMemoryStatusEx(&s) == 0) return null;
    return .{ .total = s.ullTotalPhys, .available = s.ullAvailPhys };
}

const BOOL = c_int;
const MemoryStatusEx = extern struct {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
};
extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *MemoryStatusEx) BOOL;

/// A /proc file's text, streamed: procfs reports size 0, and a positional read (readFileAlloc) stops there.
pub fn procText(a: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

/// CUDA allocation room after the reserve and optional process-memory cap.
pub const Pool = struct {
    free: u64,
    total: u64,
    reserve: u64,
    limit: ?u64,
    unified: bool,
    parked: u64 = 0, // the part of `free` parked on the per-CPU page lists

    /// Bytes the engine may still allocate on top of `held`.
    pub fn room(p: Pool, held: u64) u64 {
        const left = p.free -| p.reserve;
        return if (p.limit) |cap| @min(left, cap -| held) else left;
    }
};

/// The reserve's default share and floor, and the least GiB a variable may set: unified memory is the OS's too.
pub const Floor = struct { least: f64, at_least: u64, share: u64 };

pub fn floor(unified: bool) Floor {
    return if (unified) .{ .least = 2, .at_least = 4 << 30, .share = 10 } else .{ .least = 0.5, .at_least = 1 << 30, .share = 32 };
}

/// TENSORFOLD_MEMORY_RESERVE_GIB (from the floor's least up to the pool's size), else the floor's share of the pool.
pub fn reserveBytes(text: ?[]const u8, total: u64, unified: bool) error{Invalid}!u64 {
    const f = floor(unified);
    const t = std.mem.trim(u8, text orelse "", " ");
    if (t.len == 0) return @max(f.at_least, total / f.share);
    const g = std.fmt.parseFloat(f64, t) catch return error.Invalid;
    if (!(g >= f.least)) return error.Invalid;
    const bytes = try scaledBytes(g);
    return if (bytes <= total) bytes else error.Invalid;
}

/// TENSORFOLD_CUDA_MEMORY_LIMIT_GB in bytes; null when unset.
pub fn limitBytes(text: ?[]const u8) error{Invalid}!?u64 {
    const t = std.mem.trim(u8, text orelse return null, " ");
    if (t.len == 0) return null;
    const g = std.fmt.parseFloat(f64, t) catch return error.Invalid;
    return try scaledBytes(g);
}

fn scaledBytes(g: f64) error{Invalid}!u64 {
    const bytes = g * gib;
    const upper: f64 = 0x1p64;
    if (!std.math.isFinite(bytes) or bytes < 1 or bytes >= upper) return error.Invalid;
    return @intFromFloat(bytes);
}

/// Free streams use no room; admit all asked when they fit, refusing zero or an oversized fixed count.
pub fn admit(room: u64, stream: u64, free: u32, asked: u32, fixed: bool) error{ NoStream, TooMany }!u32 {
    const more = if (stream == 0) asked else std.math.cast(u32, room / stream) orelse std.math.maxInt(u32);
    const fits = free +| more;
    if (fits == 0) return error.NoStream;
    if (fits >= asked) return asked;
    return if (fixed) error.TooMany else fits;
}

/// The room admission adds streams in: none for a family that allocated at open every stream it can serve.
pub fn growRoom(room: u64, grows: bool) u64 {
    return if (grows) room else 0;
}

/// Device cache after the streams: an explicit budget, else half the room with the old 16 GiB floor.
pub fn cacheBytes(asked: ?f64, room: u64, streams: u64) u64 {
    const left = room -| streams;
    if (asked) |g| return @min(left, if (g > 0) std.math.lossyCast(u64, g * gib) else 0);
    // A sentinel asks for the historical floor while placement has not counted streams yet.
    return if (room == std.math.maxInt(u64)) @min(left, 16 << 30) else automaticCache(left, 16 << 30);
}

/// Rows past a stream's window its pages hold: the width a family's load set (`windowRows()`), else `window_rows`.
pub fn windowRows(comptime F: type) u64 {
    if (comptime @hasDecl(F, "windowRows")) return F.windowRows();
    return if (comptime @hasDecl(F, "window_rows")) F.window_rows else 0;
}

/// Integrated devices count procfs on Linux; Windows and WSL2 (`wsl_pool`: procfs is WSL's RAM) read CUDA's pool.
pub fn hostCounts(unified: bool, windows: bool, wsl_pool: bool) bool {
    return unified and !windows and !wsl_pool;
}

/// TENSORFOLD_UNIFIED_HOST_COUNTS (its registry row takes only 0 or 1): 0 reads the pool; unset, WSL2 reads it.
pub fn wslPool(override: ?[]const u8, wsl_distro: ?[]const u8) error{InvalidEnvironment}!bool {
    const procfs = try @import("sys").environment.parse("TENSORFOLD_UNIFIED_HOST_COUNTS", override) orelse return wsl_distro != null;
    return procfs == 0;
}

/// `wslPool` for the process environment; a malformed override is refused by name in `problem`.
fn processWslPool(a: std.mem.Allocator, problem: *[]const u8) !?bool {
    const settings = @import("sys").environment;
    const raw = settings.Process.get(.{}, "TENSORFOLD_UNIFIED_HOST_COUNTS");
    return wslPool(raw, @import("sys").getenv("WSL_DISTRO_NAME")) catch {
        problem.* = try settings.describe(a, "TENSORFOLD_UNIFIED_HOST_COUNTS", raw.?);
        return null;
    };
}

test "integrated counts: procfs on Linux, the CUDA pool under WSL2 or when asked" {
    try std.testing.expect(!try wslPool(null, null)); // native Linux (a GB10): procfs
    try std.testing.expect(try wslPool(null, "Ubuntu")); // WSL2: the WDDM pool
    try std.testing.expect(try wslPool(" ", "Ubuntu")); // blank reads as unset, as for every registered setting
    try std.testing.expect(!try wslPool("1", "Ubuntu")); // forced procfs
    try std.testing.expect(try wslPool("0", null)); // forced CUDA pool
    for ([_][]const u8{ "2", "01", "true", "yes", " 1" }) |typo| try std.testing.expectError(error.InvalidEnvironment, wslPool(typo, "Ubuntu"));
    try std.testing.expect(hostCounts(true, false, false));
    try std.testing.expect(!hostCounts(true, false, true));
    try std.testing.expect(!hostCounts(true, true, false));
    try std.testing.expect(!hostCounts(false, false, false));
}

/// Integrated GPUs on Linux require validated /proc/meminfo counts; Windows and discrete devices use CUDA's counts.
pub fn counts(unified: bool, card: MemInfo, text: ?[]const u8) error{HostMemoryUnavailable}!MemInfo {
    if (unified) return meminfo(text orelse return error.HostMemoryUnavailable) orelse error.HostMemoryUnavailable;
    return card;
}

/// Unified free: MemAvailable when CUDA fits the checkpoint's bytes, else those bytes added back (#1857).
pub fn boundFree(host_counts: bool, counted: u64, card_free: u64, cached: u64) u64 {
    if (!host_counts) return counted; // discrete cards and Windows keep their own counts
    return if (card_free < cached) @min(counted, card_free +| cached) else counted;
}

test "the memory plan: reserve, cap, and admission that fails closed" {
    const g: u64 = 1 << 30;
    try std.testing.expectEqual(4 * g, try reserveBytes(null, 24 * g, true)); // unified: at least 4 GiB
    try std.testing.expectEqual(12 * g, try reserveBytes("", 120 * g, true)); // a tenth
    try std.testing.expectEqual(3 * g, try reserveBytes("3", 120 * g, true));
    try std.testing.expectError(error.Invalid, reserveBytes("1", 120 * g, true));
    try std.testing.expectError(error.Invalid, reserveBytes("200", 120 * g, true));
    try std.testing.expectEqual(g, try reserveBytes(null, 24 * g, false)); // a 24 GiB card: at least 1 GiB
    try std.testing.expectEqual(3 * g, try reserveBytes(null, 96 * g, false)); // a 32nd
    try std.testing.expectEqual(g / 2, try reserveBytes("0.5", 24 * g, false));
    try std.testing.expectError(error.Invalid, reserveBytes("0.25", 24 * g, false));
    try std.testing.expectEqual(@as(?u64, null), try limitBytes(null));
    try std.testing.expectEqual(@as(?u64, 40 * g), try limitBytes("40"));
    try std.testing.expectError(error.Invalid, limitBytes("0"));
    const p: Pool = .{ .free = 70 * g, .total = 96 * g, .reserve = 10 * g, .limit = null, .unified = false };
    try std.testing.expectEqual(60 * g, p.room(20 * g));
    const capped: Pool = .{ .free = 70 * g, .total = 96 * g, .reserve = 10 * g, .limit = 30 * g, .unified = false };
    try std.testing.expectEqual(10 * g, capped.room(20 * g)); // the cap less what the engine holds
    try std.testing.expectEqual(@as(u32, 8), try admit(60 * g, g, 0, 8, false));
    try std.testing.expectEqual(@as(u32, 5), try admit(5 * g + 1, g, 0, 8, false)); // auto serves what fits
    try std.testing.expectError(error.TooMany, admit(5 * g, g, 0, 8, true)); // a fixed --parallel refuses
    try std.testing.expectError(error.NoStream, admit(g - 1, g, 0, 8, false));
    // one stream on the engine's own buffers
    try std.testing.expectEqual(@as(u32, 2), try admit(2 * g, g + g / 2, 1, 4, false));
    try std.testing.expectEqual(@as(u32, 1), try admit(g - 1, g, 1, 8, false));
    try std.testing.expectError(error.TooMany, admit(2 * g, g, 1, 4, true));
}

test "a family that allocates every stream at open is admitted only the streams it holds" {
    const g: u64 = 1 << 30;
    // 64 slots allocated, room for one more: a fixed 65 refuses instead of adopting a lane with no slot
    try std.testing.expectError(error.TooMany, admit(growRoom(g, false), g, 64, 65, true));
    // auto planned 3 that fit: room left over for another stream adds no lane
    try std.testing.expectEqual(@as(u32, 3), try admit(growRoom(g, false), g, 3, 8, false));
    // streams paid for at open stay admitted when nothing is left
    try std.testing.expectEqual(@as(u32, 8), try admit(growRoom(0, false), g, 8, 8, true));
    // a family that grows streams after its open keeps the room
    try std.testing.expectEqual(@as(u32, 65), try admit(growRoom(g, true), g, 64, 65, true));
}

test "the prompt cache: half the streams' room with a floor unless the flag sizes it" {
    const g: u64 = 1 << 30;
    try std.testing.expectEqual(26 * g, cacheBytes(null, 60 * g, 8 * g));
    try std.testing.expectEqual(10 * g, cacheBytes(null, 18 * g, 8 * g)); // the streams' room comes first
    try std.testing.expectEqual(4 * g, cacheBytes(4, 60 * g, 8 * g));
    try std.testing.expectEqual(52 * g, cacheBytes(64, 60 * g, 8 * g));
    try std.testing.expectEqual(@as(u64, 0), cacheBytes(0, 60 * g, 8 * g));
    try std.testing.expectEqual(@as(u64, 0), cacheBytes(null, 6 * g, 8 * g));
}

test "this host's /proc/meminfo reads whole and parses (Linux)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const text = procText(a, std.testing.io, "/proc/meminfo") orelse return error.Unreadable;
    defer a.free(text);
    try std.testing.expect(meminfo(text) != null);
}

test "this host's physical memory reads (Windows)" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest;
    const m = windowsMem() orelse return error.SkipZigTest;
    try std.testing.expect(m.total > 0 and m.available <= m.total);
    try std.testing.expect(hostCacheBytes(std.testing.allocator, std.testing.io, null, 0, 0, false) > 0);
}

test "meminfo: total and available in bytes" {
    const m = meminfo("MemTotal:       131072 kB\nMemFree:          1024 kB\nMemAvailable:    65536 kB\n").?;
    try std.testing.expectEqual(@as(u64, 131072 * 1024), m.total);
    try std.testing.expectEqual(@as(u64, 65536 * 1024), m.available);
    try std.testing.expect(meminfo("MemTotal: 5 kB\n") == null);
}

test "unified admission refuses missing or malformed host memory" {
    const card: MemInfo = .{ .total = 128 << 30, .available = 100 << 30 };
    for ([_]?[]const u8{
        null,
        "",
        "MemTotal: 131072 kB\n",
        "MemTotal: bad kB\nMemAvailable: 1024 kB\n",
        "MemTotal: 131072 MB\nMemAvailable: 1024 MB\n",
        "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        "MemTotal: 1024 kB\nMemAvailable: 2048 kB\n",
        "MemTotal: 18014398509481984 kB\nMemAvailable: 1024 kB\n",
        "MemTotal: 131072 kB\nMemTotal: 131072 kB\nMemAvailable: 1024 kB\n",
    }) |text| {
        try std.testing.expectError(error.HostMemoryUnavailable, counts(true, card, text));
    }
    try std.testing.expectEqual(card, try counts(false, card, null));
    try std.testing.expectEqual(MemInfo{ .total = 131072 * 1024, .available = 65536 * 1024 }, try counts(true, card, "MemTotal: 131072 kB\nMemAvailable: 65536 kB\n"));
}

test "counting: the per-CPU lists' parked pages raise MemAvailable, at most MemTotal; nothing without them" {
    const page = std.heap.pageSize();
    const m: MemInfo = .{ .total = 128 << 30, .available = 96 << 30 };
    const zones = try std.fmt.allocPrint(std.testing.allocator, "  pagesets\n    cpu: 0\n      count: {d}\n      high_min: 10\n", .{10 + (6 << 30) / page});
    defer std.testing.allocator.free(zones);
    try std.testing.expectEqual(MemInfo{ .total = 128 << 30, .available = 102 << 30 }, counting(m, zones));
    try std.testing.expectEqual(MemInfo{ .total = 128 << 30, .available = 128 << 30 }, counting(.{ .total = 128 << 30, .available = 125 << 30 }, zones));
    try std.testing.expectEqual(m, counting(m, null));
    try std.testing.expectEqual(m, counting(m, "  pagesets\n    cpu: 0\n      count: x\n"));
}

test {
    _ = parked_pages;
}

test "memory limit refuses an oversized finite value and the rounded u64 boundary" {
    try std.testing.expectError(error.Invalid, limitBytes("1e300"));
    try std.testing.expectError(error.Invalid, limitBytes("17179869184"));
    try std.testing.expectError(error.Invalid, limitBytes("17179869183.9999995")); // parses to 2^34: 2^64 bytes
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64) - 2047), try limitBytes("17179869183.9999980926513671875"));
}

pub fn readPool(a: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, problem: *[]const u8) !?Pool {
    const unified = (try ctx.attribute(.integrated)) != 0;
    const card = try ctx.memInfo();
    const wsl_pool = try processWslPool(a, problem) orelse return null;
    const host_counts = hostCounts(unified, @import("sys").windows, wsl_pool);
    const text = if (host_counts) procText(a, io, "/proc/meminfo") else null;
    defer if (text) |bytes| a.free(bytes);
    const zones = if (host_counts) procText(a, io, "/proc/zoneinfo") else null;
    defer if (zones) |bytes| a.free(bytes);
    const measured = counts(host_counts, .{ .total = card.total, .available = card.free }, text) catch {
        problem.* = "cannot read or parse /proc/meminfo's MemTotal and MemAvailable; refusing CUDA unified-memory admission";
        return null;
    };
    const available = counting(measured, zones);
    const free = boundFree(host_counts, available.available, card.free, 0);
    const reserve_text = @import("sys").environment.rawText("TENSORFOLD_MEMORY_RESERVE_GIB");
    const limit_text = @import("sys").environment.rawText("TENSORFOLD_CUDA_MEMORY_LIMIT_GB");
    const reserve = reserveBytes(reserve_text, available.total, unified) catch {
        problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_MEMORY_RESERVE_GIB={s}: a number of GiB from {d} to the memory's size", .{ reserve_text orelse "", floor(unified).least });
        return null;
    };
    const limit = limitBytes(limit_text) catch {
        problem.* = try std.fmt.allocPrint(a, "TENSORFOLD_CUDA_MEMORY_LIMIT_GB={s}: a positive number of GiB whose byte count fits in a 64-bit size", .{limit_text orelse ""});
        return null;
    };
    return .{ .free = free, .total = available.total, .reserve = reserve, .limit = limit, .unified = unified, .parked = free -| measured.available };
}

test "the weights' bytes: each file the weight map names once, under a folder too; without an index the folder's own" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = &@as([10]u8, @splat('w')) });
    try tmp.dir.writeFile(io, .{ .sub_path = "tensors/native-QB.safetensors", .data = &@as([7]u8, @splat('q')) });
    try tmp.dir.writeFile(io, .{ .sub_path = "stray.safetensors", .data = &@as([100]u8, @splat('s')) });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try std.testing.expectEqual(@as(u64, 110), try weightBytes(a, io, dir)); // no index: model and stray, not tensors/
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00001-of-00001.safetensors","b":"tensors/native-QB.safetensors","c":"model-00001-of-00001.safetensors"}}
    });
    try std.testing.expectEqual(@as(u64, 17), try weightBytes(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "[]" }); // no weight map: the folder's own
    try std.testing.expectEqual(@as(u64, 110), try weightBytes(a, io, dir));
}

fn checkedWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return weightBytes(a, io, dir);
}

test "named shard failures and malformed indexes cannot become a smaller estimate" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":"tensors/missing.safetensors"}}
    });
    try std.testing.expectError(error.FileNotFound, checkedWeightBytes(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":7}}
    });
    try std.testing.expectError(error.InvalidWeightMap, checkedWeightBytes(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"tensors"}}
    });
    try std.testing.expectError(error.InvalidWeightFile, checkedWeightBytes(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{" });
    if (checkedWeightBytes(a, io, dir)) |_| return error.TestUnexpectedResult else |_| {}
}

test "an index allocation failure is reported instead of counting the flat directory" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors"}}
    });
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var bytes: [0]u8 = .{};
    var fixed = std.heap.FixedBufferAllocator.init(&bytes);
    try std.testing.expectError(error.OutOfMemory, checkedWeightBytes(fixed.allocator(), io, dir));
}

test "a GB10's /proc files: its lists' parked pages raise MemAvailable and stay under MemTotal" {
    const m = meminfo(@embedFile("fixtures/gb10_parked/meminfo_draining")) orelse return error.TestUnexpectedResult;
    const parked = parked_pages.bytes(@embedFile("fixtures/gb10_parked/zoneinfo_draining"), 4096); // GB10's page size
    try std.testing.expectEqual(@as(u64, 32813016 * 1024), m.available);
    try std.testing.expect(parked > 0 and m.available + parked < m.total);
    try std.testing.expect(meminfo(@embedFile("fixtures/gb10_parked/meminfo_at_budget")) != null);
}

test "a just-read checkpoint keeps 1.3.2's budget when CUDA can fit its bytes" {
    const g: u64 = 1 << 30;
    const host: u64 = 121477530 * 1024; // the 6 Nov GB10's MemAvailable, 115.85 GiB
    const card: u64 = 6017 * g / 100; // CUDA's 60.17 GiB after a 60 GB checkpoint read
    try std.testing.expectEqual(host, boundFree(true, host, card, 60 * g)); // 1.3.2's number
    try std.testing.expectEqual(60 * g + 10 * g, boundFree(true, host, 10 * g, 60 * g)); // #1857: CUDA cannot fit the checkpoint
    try std.testing.expectEqual(40 * g, boundFree(false, 40 * g, 30 * g, 99 * g)); // discrete unchanged
}

test "CUDA cache default counts streams before taking half the unified room" {
    const GiB: u64 = 1 << 30;
    const room = 88 * GiB;
    const stream_bytes = 6 * GiB;
    const n = try admit(room, stream_bytes, 0, 8, false);
    try std.testing.expectEqual(@as(u32, 8), n);
    try std.testing.expectEqual(@as(u64, 20 * GiB), hostCacheBudget(null, 96 * GiB, room, n * stream_bytes, true));
    try std.testing.expectEqual(@as(u64, 20 * GiB), cacheBytes(null, room, n * stream_bytes));
    try std.testing.expectEqual(@as(u64, 8 * GiB), hostCacheBudget(null, 16 * GiB, 16 * GiB, 6 * GiB, true));
    try std.testing.expectEqual(@as(u64, 4 * GiB), hostCacheBudget(null, 16 * GiB, 8 * GiB, 4 * GiB, true));
    try std.testing.expectEqual(@as(u64, 0), hostCacheBudget(0, 96 * GiB, room, n * stream_bytes, true));
    try std.testing.expectEqual(@as(u64, 12 * GiB), hostCacheBudget(12, 96 * GiB, room, n * stream_bytes, true));
    try std.testing.expectEqual(@as(u64, 12 * GiB), hostCacheBudget(12, 96 * GiB, 8 * GiB, 16 * GiB, true));
    try std.testing.expectEqual(@as(u64, 8 * GiB), hostCacheBudget(null, 96 * GiB, 2 * GiB, 48 * GiB, false));
    try std.testing.expectEqual(@as(u64, 0), cacheBytes(0, room, n * stream_bytes));
    try std.testing.expectEqual(@as(u64, 12 * GiB), cacheBytes(12, room, n * stream_bytes));
}

test "CUDA cache default on discrete CUDA keeps eight GiB of host snapshots on a large host unless asked" {
    const GiB: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 8 * GiB), hostCacheBudget(null, 700 * GiB, 88 * GiB, 56 * GiB, false));
    try std.testing.expectEqual(@as(u64, 4 * GiB), hostCacheBudget(null, 8 * GiB, 88 * GiB, 56 * GiB, false));
    try std.testing.expectEqual(@as(u64, 32 * GiB), hostCacheBudget(32, 700 * GiB, 88 * GiB, 56 * GiB, false));
    try std.testing.expectEqual(@as(u64, 0), hostCacheBudget(0, 700 * GiB, 88 * GiB, 56 * GiB, false));
}

test "CUDA cache default: weightBytes refuses shard path traversal in weight_map" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "victim.safetensors", .data = "0123456789ab" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const model = try std.fs.path.join(a, &.{ root, "model" });
    defer a.free(model);
    for ([_][]const u8{ "{\"weight_map\":{\"w\":\"../victim.safetensors\"}}", "{\"weight_map\":{\"w\":\"/etc/passwd\"}}" }) |idx| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = idx });
        try std.testing.expectError(error.InvalidWeightMap, checkedWeightBytes(a, io, model));
    }
}
