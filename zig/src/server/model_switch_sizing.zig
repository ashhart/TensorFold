//! A model switch's cold-start sizing (#4816): the candidate's shape, this host's room and the admission verdict.
const std = @import("std");
const builtin = @import("builtin");
const json = @import("json");
const cli_args = @import("cli_args.zig");
const Allocator = std.mem.Allocator;

/// A checkpoint's shape as a cold start reads it: weights, the KV its context and streams need, and its family.
pub const Shape = struct {
    weights: u64 = 0,
    /// --context when given, else the checkpoint's own trained window.
    context: u64 = 0,
    layers: u64 = 0,
    kv_heads: u64 = 0,
    head_dim: u64 = 0,
    model_type: []const u8 = "",
    /// The drafter checkpoint's weight bytes when the candidate is served with the startup drafter.
    drafter: u64 = 0,

    pub fn describe(s: Shape, a: Allocator) ![]const u8 {
        if (s.context == 0) return std.fmt.allocPrint(a, "{d} MiB of weights", .{s.weights >> 20});
        return std.fmt.allocPrint(a, "{d} MiB of weights and a {d}-token KV", .{ s.weights >> 20, s.context });
    }
};

/// The checkpoint's weight bytes and its config.json's KV shape; a folder without either is refused.
pub fn readShape(a: Allocator, io: std.Io, dir: []const u8, args: cli_args.Args) !Shape {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.NoWeights;
    defer d.close(io);
    const weights = try weightBytes(io, d, dir, 0);
    if (weights == 0) return error.NoWeights;
    const text = std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}{c}config.json", .{ dir, std.fs.path.sep }), a, .limited(1 << 20)) catch return error.NoConfig;
    const parsed = json.parse(a, text) catch return error.NoConfig;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return error.NoConfig,
    };
    if (v != .object) return error.NoConfig;
    const model_type = v.strField("model_type") orelse return error.NoConfig;
    if (model_type.len == 0 or std.mem.eql(u8, model_type, "unknown")) return error.NoConfig;
    const layers = intField(v, "num_hidden_layers") orelse 0;
    const heads = intField(v, "num_attention_heads") orelse 0;
    const kv_heads = intField(v, "num_key_value_heads") orelse heads;
    const head_dim = intField(v, "head_dim") orelse (if (heads > 0) (intField(v, "hidden_size") orelse 0) / heads else 0);
    const configured = intField(v, "max_position_embeddings") orelse intField(v, "model_max_length") orelse 0;
    const context = if (args.context) |c| @as(u64, @intCast(@max(c, 0))) else configured;
    return .{ .weights = weights, .context = context, .layers = layers, .kv_heads = kv_heads, .head_dim = head_dim, .model_type = model_type };
}

/// A frozen memory is a checkpoint folder's `.safetensors` and `.gguf` files, following a cached repo's symlinks.
fn weightBytes(io: std.Io, d: std.Io.Dir, dir: []const u8, depth: u8) !u64 {
    var it = d.iterate();
    var sum: u64 = 0;
    while (try it.next(io)) |e| {
        // a Hugging Face cache snapshot holds symlinks into blobs/: the file's own size is the real one
        if (e.kind == .file or e.kind == .sym_link) {
            if (!std.mem.endsWith(u8, e.name, ".safetensors") and !std.mem.endsWith(u8, e.name, ".gguf")) continue;
            const st = d.statFile(io, e.name, .{}) catch continue; // a dangling symlink adds nothing
            sum +|= st.size;
        } else if (e.kind == .directory and depth < 2 and e.name.len > 0 and e.name[0] != '.') {
            var sub = d.openDir(io, e.name, .{ .iterate = true }) catch continue; // tensors/ beside the weights
            defer sub.close(io);
            sum +|= try weightBytes(io, sub, dir, depth + 1);
        }
    }
    return sum;
}

/// The drafter's own weights, when this candidate is served with the startup drafter (same family); 0 otherwise.
pub fn drafterBytes(io: std.Io, args: cli_args.Args, startup_model_type: []const u8, candidate_model_type: []const u8) u64 {
    if (args.no_drafts or args.drafter == null) return 0;
    if (!std.mem.eql(u8, startup_model_type, candidate_model_type)) return 0; // a drafter is trained for one family
    const dir = args.drafter.?;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    return weightBytes(io, d, dir, 0) catch 0;
}

fn intField(v: json.Value, name: []const u8) ?u64 {
    const f = v.get(name) orelse return null;
    const n = f.int64() orelse return null;
    return if (n > 0) @intCast(n) else 0;
}

/// What the candidate holds the way a cold start would: weights, KV, the drafter's weights and a reserve.
pub fn need(s: Shape, args: cli_args.Args) u64 {
    // "auto" is up to 8 requests at once (cli.parallel), so a pre-flight must size for the most it may take
    const streams: u64 = std.fmt.parseInt(u64, std.mem.trim(u8, args.parallel, " \t"), 10) catch 8;
    const elem: u64 = if (std.mem.eql(u8, args.kv_cache, "fp8")) 1 else 2;
    const kv = streams *| s.context *| s.layers *| s.kv_heads *| s.head_dim *| 2 *| elem;
    return s.weights +| kv +| s.drafter +| @import("sys").memory_policy.margin;
}

/// What this host can offer a candidate: its free memory and the device's own limit when the engine reports one.
pub const Capacity = struct {
    /// Available host memory, the number a unified-memory device's load spends.
    host_free: ?u64 = null,
    /// The device's capacity (api.Memory.limit), where it is smaller than the host: a discrete GPU's VRAM.
    device_limit: ?u64 = null,
    /// The bytes /memory reports for the resident model: the close returns them to `host_free`.
    release: u64 = 0,
};

pub const Verdict = union(enum) {
    fits,
    /// The candidate needs more than the host's free bytes plus what the current model releases.
    host: u64,
    /// The candidate could never fit the device the engine runs on.
    device: u64,
    /// No reading to decide on: nothing may be torn down.
    unevaluable,
};

/// Cold-start admission for `need` bytes: the device first (a hard ceiling), then this host's room.
pub fn admit(needed: u64, c: Capacity) Verdict {
    if (c.device_limit) |limit| if (needed > limit) return .{ .device = limit };
    const free = c.host_free orelse return .unevaluable;
    const budget = free +| c.release;
    return if (needed > budget) .{ .host = budget } else .fits;
}

/// This host's free bytes, the number the sizing and the close's rule both use; null where it cannot be read.
pub const Probe = *const fn (io: std.Io) ?u64;

/// The free bytes on this host: Windows' available physical, a Mac's paced room, Linux's MemAvailable.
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

/// Windows' available physical memory: what a load can take without swapping.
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
        if (!std.mem.eql(u8, words.next() orelse return null, "kB")) return null; // no unit: not the row we know
        return std.math.mul(u64, kib, 1024) catch null;
    }
    return null;
}

test "sizing: a cached snapshot's symlinked shards count at their blobs' size" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/shard", .data = "0123456789" });
    // a Hugging Face cache snapshot holds symlinks, not copies: the load reads the blob's bytes
    tmp.dir.symLink(io, "blobs/shard", "model.safetensors", .{}) catch return error.SkipZigTest;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"stub","num_hidden_layers":1,"num_attention_heads":1,"head_dim":4,"max_position_embeddings":8}
    });
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const shape = try readShape(a, io, dir, .{});
    try std.testing.expectEqual(@as(u64, 10), shape.weights);
    try std.testing.expectEqual(@as(u64, 8), shape.context);
}

test "sizing: MemAvailable's kilobytes become bytes, and a row without its unit is no reading" {
    const text =
        \\MemTotal:       131072000 kB
        \\MemFree:         2000000 kB
        \\MemAvailable:    97100000 kB
        \\Buffers:          100000 kB
    ;
    try std.testing.expectEqual(@as(?u64, 97100000 * 1024), memAvailable(text));
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemAvailable:   97100000\n")); // no unit
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemAvailable: lots kB\n"));
    try std.testing.expectEqual(@as(?u64, null), memAvailable("MemTotal: 1 kB\n"));
}

test "sizing: admission holds the device ceiling, then the host's free bytes plus what the close returns" {
    const need_bytes: u64 = 30 << 30;
    try std.testing.expectEqual(Verdict.fits, admit(need_bytes, .{ .host_free = 8 << 30, .release = 24 << 30 }));
    try std.testing.expectEqual(@as(u64, 32 << 30), admit(40 << 30, .{ .host_free = 8 << 30, .release = 24 << 30 }).host);
    try std.testing.expectEqual(Verdict.fits, admit(need_bytes, .{ .host_free = 8 << 30, .device_limit = 32 << 30, .release = 24 << 30 }));
    try std.testing.expectEqual(@as(u64, 24 << 30), admit(need_bytes, .{ .host_free = 64 << 30, .device_limit = 24 << 30 }).device);
    try std.testing.expectEqual(Verdict.unevaluable, admit(need_bytes, .{})); // no host reading: refuse before teardown
    try std.testing.expectEqual(Verdict.unevaluable, admit(need_bytes, .{ .device_limit = 64 << 30 }));
}

test "sizing: the estimate adds weights, the KV for the streams and context, the drafter and a reserve" {
    const shape: Shape = .{ .weights = 1000, .context = 4096, .layers = 2, .kv_heads = 2, .head_dim = 8 };
    const bf16 = need(shape, .{ .parallel = "1", .kv_cache = "bf16" });
    // 1 stream × 4096 × 2 layers × 2 heads × 8 × 2 (K and V) × 2 bytes = 1 MiB of KV, plus the reserve
    try std.testing.expectEqual(@as(u64, 1000 + 4096 * 2 * 2 * 8 * 2 * 2 + @import("sys").memory_policy.margin), bf16);
    const fp8 = need(shape, .{ .parallel = "1", .kv_cache = "fp8" });
    try std.testing.expect(fp8 < bf16);
    const two = need(shape, .{ .parallel = "2", .kv_cache = "bf16" });
    try std.testing.expectEqual(bf16 + 4096 * 2 * 2 * 8 * 2 * 2, two);
    // --parallel auto is up to eight lanes, so the pre-flight sizes for eight
    const auto = need(shape, .{ .parallel = "auto", .kv_cache = "bf16" });
    try std.testing.expectEqual(need(shape, .{ .parallel = "8", .kv_cache = "bf16" }), auto);
    const drafted = need(.{ .weights = 1000, .context = 0, .drafter = 500 }, .{ .parallel = "1", .kv_cache = "bf16" });
    try std.testing.expectEqual(@as(u64, 1500 + @import("sys").memory_policy.margin), drafted);
}
