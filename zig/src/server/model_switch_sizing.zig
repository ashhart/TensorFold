//! A model switch's non-loading cold-start plan (#4816): the candidate's validated shape, the footprint and the fit.
const std = @import("std");
const builtin = @import("builtin");
const json = @import("json");
const cli_args = @import("cli_args.zig");
const Allocator = std.mem.Allocator;

pub const PlanError = error{ NoWeights, NoConfig, NoContext, BadIndex, UnreadableShard, OutOfMemory };
pub const FitError = error{ Unevaluable, TooLarge };

/// A checkpoint's shape as a cold start reads it, from validated files: weights, KV, drafter and the shared reserve.
pub const Plan = struct {
    model_type: []const u8 = "",
    weights: u64 = 0,
    kv: u64 = 0,
    drafter: u64 = 0,
    reserve: u64 = @import("sys").memory_policy.margin,
    context: u64 = 0,
    streams: u64 = 1,
    /// Whether the checkpoint carries a vision tower of its own.
    vision: bool = false,

    pub fn need(p: Plan) u64 {
        return p.weights +| p.kv +| p.drafter +| p.reserve;
    }

    pub fn describe(p: Plan, a: Allocator) ![]const u8 {
        return std.fmt.allocPrint(a, "{d} MiB of weights, a {d}-token KV over {d} streams and {d} MiB of drafter", .{ p.weights >> 20, p.context, p.streams, p.drafter >> 20 });
    }
};

/// The pre-load reading a switch compares against: this process's footprint and this host's room before any load.
pub const Baseline = struct {
    footprint: u64 = 0,
    host_free: u64 = 0,
};

/// The plan for `dir` under `args`: every number comes from a validated file or the argument itself, never a guess.
pub fn plan(a: Allocator, io: std.Io, dir: []const u8, args: cli_args.Args, drafter: u64) PlanError!Plan {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.NoWeights;
    defer d.close(io);
    const weights = try weightBytes(io, d, 0);
    if (weights == 0) return error.NoWeights;
    const text = std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}{c}config.json", .{ dir, std.fs.path.sep }), a, .limited(1 << 20)) catch return error.NoConfig;
    const v = switch (json.parse(a, text) catch return error.NoConfig) {
        .ok => |x| x,
        .err => return error.NoConfig,
    };
    if (v != .object) return error.NoConfig;
    const model_type = v.strField("model_type") orelse return error.NoConfig;
    if (model_type.len == 0 or std.mem.eql(u8, model_type, "unknown")) return error.NoConfig;
    // a nested text tower (GLM, DeepSeek, vision-language checkpoints) names its geometry under text_config
    const text_config = if (v.get("text_config")) |nested| (if (nested == .object) nested else v) else v;
    const layers = intField(text_config, "num_hidden_layers") orelse intField(v, "num_hidden_layers") orelse 0;
    const heads = intField(text_config, "num_attention_heads") orelse intField(v, "num_attention_heads") orelse 0;
    const kv_heads = intField(text_config, "num_key_value_heads") orelse intField(v, "num_key_value_heads") orelse heads;
    const head_dim = intField(text_config, "head_dim") orelse intField(v, "head_dim") orelse
        (if (heads > 0) (intField(text_config, "hidden_size") orelse intField(v, "hidden_size") orelse 0) / heads else 0);
    const configured = intField(text_config, "max_position_embeddings") orelse intField(v, "max_position_embeddings") orelse
        intField(text_config, "model_max_length") orelse intField(v, "model_max_length") orelse 0;
    const context = if (args.context) |c| @as(u64, @intCast(@max(c, 0))) else configured;
    if (context == 0) return error.NoContext;
    // "auto" is up to 8 requests at once (cli.parallel), so a pre-flight must size for the most it may take
    const streams: u64 = std.fmt.parseInt(u64, std.mem.trim(u8, args.parallel, " \t"), 10) catch 8;
    if (layers == 0 or kv_heads == 0 or head_dim == 0) return error.NoContext; // no geometry: the KV cannot be sized
    const elem: u64 = if (std.mem.eql(u8, args.kv_cache, "fp8")) 1 else 2;
    const kv = streams *| context *| layers *| kv_heads *| head_dim *| 2 *| elem;
    return .{
        .model_type = model_type,
        .weights = weights,
        .kv = kv,
        .drafter = drafter,
        .context = context,
        .streams = streams,
        .vision = v.get("vision_config") != null,
    };
}

/// The checkpoint's weight bytes from its own index: every shard it names must be readable.
fn weightBytes(io: std.Io, d: std.Io.Dir, depth: u8) PlanError!u64 {
    if (try indexedBytes(io, d)) |indexed| return indexed;
    var it = d.iterate();
    var sum: u64 = 0;
    while (it.next(io) catch return error.UnreadableShard) |e| {
        if (e.kind == .file or e.kind == .sym_link) {
            if (!std.mem.endsWith(u8, e.name, ".safetensors") and !std.mem.endsWith(u8, e.name, ".gguf")) continue;
            const st = d.statFile(io, e.name, .{}) catch return error.UnreadableShard; // a dangling shard is never free
            sum +|= st.size;
        } else if (e.kind == .directory and depth < 2 and e.name.len > 0 and e.name[0] != '.') {
            var sub = d.openDir(io, e.name, .{ .iterate = true }) catch return error.UnreadableShard;
            defer sub.close(io);
            sum +|= try weightBytes(io, sub, depth + 1);
        }
    }
    return sum;
}

/// A `*.safetensors.index.json`'s named shards, each once; null: the folder keeps no index.
fn indexedBytes(io: std.Io, d: std.Io.Dir) PlanError!?u64 {
    // the iterator's name buffer does not outlive `next`, so the index's own name is copied out first
    var buf: [256]u8 = undefined;
    var len: usize = 0;
    var scan = d.iterate();
    while (scan.next(io) catch return error.UnreadableShard) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors.index.json")) continue;
        if (e.name.len > buf.len) return error.BadIndex;
        @memcpy(buf[0..e.name.len], e.name);
        len = e.name.len;
    }
    if (len == 0) return null;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = d.readFileAlloc(io, buf[0..len], a, .limited(16 << 20)) catch return error.BadIndex;
    const doc = switch (json.parse(a, bytes) catch return error.BadIndex) {
        .ok => |x| x,
        .err => return error.BadIndex,
    };
    const named = switch (doc.get("weight_map") orelse return error.BadIndex) {
        .object => |o| o,
        else => return error.BadIndex,
    };
    var sum: u64 = 0;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var files = named.iterator();
    while (files.next()) |entry| {
        const shard = switch (entry.value_ptr.*) {
            .string => |s| s,
            else => return error.BadIndex,
        };
        const put = seen.getOrPut(a, shard) catch return error.OutOfMemory;
        if (put.found_existing) continue;
        if (shard.len == 0 or std.mem.indexOfScalar(u8, shard, 0) != null) return error.BadIndex;
        const st = d.statFile(io, shard, .{}) catch return error.UnreadableShard; // a named shard that is missing
        sum +|= st.size;
    }
    return sum;
}

fn intField(v: json.Value, name: []const u8) ?u64 {
    const f = v.get(name) orelse return null;
    return switch (f) {
        .int => |text| std.fmt.parseUnsigned(u64, text, 10) catch null,
        .float => |x| (if (std.math.isFinite(x) and x > 0 and x < 1e18) @as(u64, @intFromFloat(x)) else null),
        else => null,
    };
}

/// The drafter's own weights, validated the same way; a drafter that cannot be read is never priced at zero.
pub fn drafterWeights(io: std.Io, dir: []const u8) PlanError!u64 {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.UnreadableShard;
    defer d.close(io);
    const bytes = try weightBytes(io, d, 0);
    return if (bytes == 0) error.UnreadableShard else bytes;
}

/// Cold-start admission for a plan: this host's room plus what the resident model will return, never a guess.
pub fn admit(needed: u64, host_free: u64, reclaimable: u64) FitError!void {
    const room = host_free +| reclaimable;
    if (needed > room) return error.TooLarge;
}

/// A relayed diagnostic for a plan refusal, as the route reports it.
pub fn planProblem(e: PlanError) []const u8 {
    return switch (e) {
        error.NoWeights, error.UnreadableShard => "the folder's weights are missing or unreadable",
        error.NoConfig => "the folder holds no readable config.json; a switch opens a checkpoint, not a bare folder",
        error.NoContext => "the checkpoint's context or KV geometry cannot be read, so its fit cannot be planned",
        error.BadIndex => "the checkpoint's weight index is malformed, so its weight bytes cannot be planned",
        error.OutOfMemory => "out of memory",
    };
}

/// The tolerance for reclaimable pools a close may leave: the engine's cache and allocator retention, bounded.
pub fn tolerance(baseline: u64) u64 {
    return @max(@as(u64, 64) << 20, baseline / 100); // 64 MiB, or 1% of the pre-load footprint
}

/// The release rule: this process's footprint must come back to the pre-load baseline within the tolerance.
pub fn releasedToBaseline(baseline: Baseline, after: ?u64) bool {
    const now = after orelse return false;
    if (baseline.footprint == 0) return false;
    return now <= baseline.footprint +| tolerance(baseline.footprint);
}

/// This process's own footprint, the same domain its engine allocations live in; null where it cannot be read.
pub fn footprint(io: std.Io) ?u64 {
    if (comptime builtin.os.tag == .linux) {
        const snap = @import("sys").process_resident.read(io) orelse return null;
        return snap.resident_bytes orelse snap.anon_bytes;
    }
    if (comptime builtin.os.tag == .macos) return @import("sys").memory_policy.footprint();
    if (comptime builtin.os.tag == .windows) return windowsFootprint();
    return null;
}

const ProcessMemoryCounters = extern struct {
    cb: u32 = @sizeOf(ProcessMemoryCounters),
    PageFaultCount: u32 = 0,
    PeakWorkingSetSize: usize = 0,
    WorkingSetSize: usize = 0,
    QuotaPeakPagedPoolUsage: usize = 0,
    QuotaPagedPoolUsage: usize = 0,
    QuotaPeakNonPagedPoolUsage: usize = 0,
    QuotaNonPagedPoolUsage: usize = 0,
    PagefileUsage: usize = 0,
    PeakPagefileUsage: usize = 0,
};

extern "kernel32" fn GetCurrentProcess() callconv(.winapi) *anyopaque;
extern "kernel32" fn K32GetProcessMemoryInfo(process: *anyopaque, counters: *ProcessMemoryCounters, size: u32) callconv(.winapi) c_int;

/// Windows' private working set: this process's own committed, resident bytes.
fn windowsFootprint() ?u64 {
    var c: ProcessMemoryCounters = .{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &c, @sizeOf(ProcessMemoryCounters)) == 0) return null;
    return if (c.WorkingSetSize > 0) c.WorkingSetSize else null;
}

/// This host's free bytes, the room a load may spend; null where it cannot be read.
pub const Probe = *const fn (io: std.Io) ?u64;

pub fn hostFree(io: std.Io) ?u64 {
    if (comptime builtin.os.tag == .windows) return windowsFree();
    if (comptime builtin.os.tag == .macos) {
        const paced = @import("core").paced_read;
        const mem = paced.memory() orelse return null;
        return mem.room();
    }
    if (comptime builtin.os.tag == .linux) return procFree(io);
    return null;
}

const MemoryStatusEx = extern struct {
    dwLength: u32 = 0,
    dwMemoryLoad: u32 = 0,
    ullTotalPhys: u64 = 0,
    ullAvailPhys: u64 = 0,
    ullTotalPageFile: u64 = 0,
    ullAvailPageFile: u64 = 0,
    ullTotalVirtual: u64 = 0,
    ullAvailVirtual: u64 = 0,
    ullAvailExtendedVirtual: u64 = 0,
};

extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *MemoryStatusEx) callconv(.winapi) c_int;

fn windowsFree() ?u64 {
    var s: MemoryStatusEx = .{};
    s.dwLength = @sizeOf(MemoryStatusEx);
    if (GlobalMemoryStatusEx(&s) == 0) return null;
    return s.ullAvailPhys;
}

fn procFree(io: std.Io) ?u64 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/meminfo", std.heap.page_allocator, .limited(64 << 10)) catch return null;
    defer std.heap.page_allocator.free(text);
    return memAvailable(text);
}

/// `/proc/meminfo`'s `MemAvailable` row: kilobytes, as the kernel prints it (`MemAvailable:   12345 kB`).
pub fn memAvailable(text: []const u8) ?u64 {
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t\r");
        const key = words.next() orelse continue;
        if (!std.mem.eql(u8, key, "MemAvailable")) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB")) return null;
        return std.math.mul(u64, kib, 1024) catch null;
    }
    return null;
}

test "sizing: MemAvailable's kilobytes become bytes, and a row without its unit is no reading" {
    const text =
        \\MemTotal:       131072000 kB
        \\MemFree:         2000000 kB
        \\MemAvailable:    97100000 kB
        \\Buffers:          100000 kB
    ;
    try std.testing.expectEqual(@as(?u64, 97100000 * 1024), memAvailable(text));
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemAvailable:   97100000\n"));
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemAvailable: lots kB\n"));
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemTotal: 1 kB\n"));
}

test "sizing: the release rule compares this process's footprint with the pre-load baseline, not machine free memory" {
    const base: Baseline = .{ .footprint = 10 << 30, .host_free = 0 };
    try std.testing.expect(releasedToBaseline(base, (10 << 30) + tolerance(10 << 30)));
    try std.testing.expect(!releasedToBaseline(base, (10 << 30) + tolerance(10 << 30) + 1));
    try std.testing.expect(!releasedToBaseline(base, null)); // no reading is never a pass
    try std.testing.expect(!releasedToBaseline(.{}, 0)); // no baseline is never a pass
    // 16 GiB resident and only 8 GiB returned: the footprint keeps the other half, so the release is unproven
    try std.testing.expect(!releasedToBaseline(base, (base.footprint + (8 << 30))));
}

test "sizing: a nested text config gives the KV geometry, and a missing one is refused rather than priced at zero" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDirPath(io, "nested");
    try tmp.dir.writeFile(io, .{ .sub_path = "nested/model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "nested/config.json", .data =
        \\{"model_type":"glm5_next","text_config":{"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"max_position_embeddings":4096},"vision_config":{}}
    });
    const dir = try tmp.dir.realPathFileAlloc(io, "nested", a);
    const p = try plan(a, io, dir, .{ .parallel = "1", .kv_cache = "bf16" }, 0);
    try std.testing.expectEqual(@as(u64, 4096), p.context);
    try std.testing.expectEqual(@as(u64, 4096 * 2 * 2 * 8 * 2 * 2), p.kv);
    try std.testing.expectEqual(@as(u64, 10), p.weights);
    try std.testing.expect(p.vision);
    // no context anywhere: the plan refuses instead of treating a zero-token KV as fitting
    try tmp.dir.createDirPath(io, "flat");
    try tmp.dir.writeFile(io, .{ .sub_path = "flat/model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "flat/config.json", .data = "{\"model_type\":\"stub\",\"num_hidden_layers\":2,\"num_attention_heads\":2,\"head_dim\":8}" });
    const flat = try tmp.dir.realPathFileAlloc(io, "flat", a);
    try std.testing.expectError(error.NoContext, plan(a, io, flat, .{}, 0));
}

test "sizing: an index names the shards that count, and a missing or malformed one is refused" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "spare.safetensors", .data = "unused" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"stub","num_hidden_layers":1,"num_attention_heads":1,"head_dim":4,"max_position_embeddings":8}
    });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try std.testing.expectEqual(@as(u64, 16), (try plan(a, io, dir, .{}, 0)).weights); // no index: every shard counts
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":"model.safetensors"}}
    });
    try std.testing.expectEqual(@as(u64, 10), (try plan(a, io, dir, .{}, 0)).weights);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"gone.safetensors"}}
    });
    try std.testing.expectError(error.UnreadableShard, plan(a, io, dir, .{}, 0)); // a named shard that is missing
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{" });
    try std.testing.expectError(error.BadIndex, plan(a, io, dir, .{}, 0));
}

test "sizing: admission refuses a plan beyond this host's room and passes one within it" {
    const base: Baseline = .{ .footprint = 10 << 30, .host_free = 24 << 30 };
    try admit(30 << 30, base.host_free, 6 << 30); // 24 free now plus the 6 the close returns
    try std.testing.expectError(error.TooLarge, admit(31 << 30, base.host_free, 6 << 30));
}
