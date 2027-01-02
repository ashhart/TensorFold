const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
pub const experts = @import("moe_geometry.zig").experts;
pub const top = @import("moe_geometry.zig").top;
const tables = "pw_v5_tables.bin";

pub fn shardName(buffer: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buffer, "moe_L{d:0>2}.tffp5", .{layer});
}

/// Whether `dir` holds a TFQ5 routed pack.
pub fn hasPack(io: std.Io, dir: []const u8) bool {
    var folder = std.Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer folder.close(io);
    folder.access(io, "moe_L00.tffp5", .{}) catch return false;
    return true;
}

pub fn geometry(c: *const cfg.Config) !void {
    return @import("moe_geometry.zig").routerGeometry(c);
}

pub fn shape(t: anytype, rows: usize, width: usize, kind: arena.Kind) !void {
    if (rows == 0 or t.rows != rows or t.width != width or t.kind != kind) return error.Qwen4RouterShape;
}

pub fn fileError(p: *cfg.Problem, file: []const u8, cause: anyerror) anyerror {
    const detail = std.fmt.bufPrint(&p.bytes, "{s}: {s}", .{ file, @errorName(cause) }) catch return p.reject(file);
    p.len = detail.len;
    if (cause == error.FileNotFound) return if (std.mem.eql(u8, file, tables)) error.Qwen4MoeTablesMissing else error.Qwen4MoeShardMissing;
    return cause;
}

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp")) return false;
    const shard = std.fs.path.join(a, &.{ dir, "moe_L00.tffp5" }) catch return false;
    defer a.free(shard);
    std.Io.Dir.cwd().access(io, shard, .{}) catch {
        const path = std.fs.path.join(a, &.{ dir, tables }) catch return false;
        defer a.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    };
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const config_text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(config_text);
    var doc = std.json.parseFromSlice(std.json.Value, a, config_text, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const t = doc.value.object.get("model_type") orelse return false;
    const c = doc.value.object.get("text_config") orelse return false;
    if (c != .object) return false;
    const h = c.object.get("hidden_size") orelse return false;
    return t == .string and std.mem.eql(u8, t.string, "qwen4_moe") and h == .integer and h.integer == 2048;
}

/// MLX quantises the dense layers (no `quant_method`): this engine refuses that, the Flash Next 35B build serves it.
pub fn mlxDense(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(text);
    return mlxDenseText(a, text);
}

fn mlxDenseText(a: std.mem.Allocator, text: []const u8) bool {
    var doc = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const q = doc.value.object.get("quantization_config") orelse return false;
    return q == .object and q.object.get("quant_method") == null;
}

/// Bound persistent allocations by the stored shards plus per-expert launch metadata.
pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: anytype, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    var result: usize = 0;
    for (0..c.layers + 1) |i| {
        var buf: [64]u8 = undefined;
        const file = if (i == c.layers) tables else try shardName(&buf, i);
        const path = try std.fs.path.join(a, &.{ dir, file });
        defer a.free(path);
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return fileError(p, file, err);
        if (st.kind != .file) return fileError(p, file, error.Qwen4MoeExpectedFile);
        result = try std.math.add(usize, result, @intCast(st.size));
    }
    const metadata = try std.math.mul(usize, try std.math.mul(usize, c.layers, c.experts), 128);
    return try std.math.add(usize, result, metadata);
}

test "Qwen4 routed tensors reject width, row and dtype mismatches before dispatch" {
    const t = .{ .rows = @as(usize, 2), .width = @as(usize, experts), .kind = arena.Kind.bf16 };
    try shape(t, 2, experts, .bf16);
    try std.testing.expectError(error.Qwen4RouterShape, shape(t, 2, top, .bf16));
    try std.testing.expectError(error.Qwen4RouterShape, shape(t, 1, experts, .bf16));
    try std.testing.expectError(error.Qwen4RouterShape, shape(t, 2, experts, .i32));
}
test "Qwen4 missing packed files retain their name and distinguish shards from tables" {
    var p: cfg.Problem = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const path = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(path);
    const fixture = .{ .experts = @as(usize, experts), .layers = @as(usize, 2) };
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "fixture" });
    try std.testing.expectError(error.Qwen4MoeShardMissing, bytes(std.testing.allocator, io, path, fixture, &p));
    try std.testing.expectEqualStrings("moe_L01.tffp5: FileNotFound", p.name());
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = "fixture" });
    try std.testing.expectError(error.Qwen4MoeTablesMissing, bytes(std.testing.allocator, io, path, fixture, &p));
    try std.testing.expectEqualStrings("pw_v5_tables.bin: FileNotFound", p.name());
    try std.testing.expectEqual(error.InvalidTfq5Geometry, fileError(&p, "moe_L07.tffp5", error.InvalidTfq5Geometry));
    try std.testing.expectEqualStrings("moe_L07.tffp5: InvalidTfq5Geometry", p.name());
}
test "Qwen4 TFQ5 packs with MLX-quantised dense layers are told apart from ModelOpt and bf16 ones" {
    const a = std.testing.allocator;
    try std.testing.expect(mlxDenseText(a, "{\"quantization_config\":{\"group_size\":32,\"bits\":4,\"mode\":\"affine\"}}"));
    try std.testing.expect(!mlxDenseText(a, "{\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}"));
    try std.testing.expect(!mlxDenseText(a, "{\"model_type\":\"qwen4_moe\"}"));
}

/// Include the grouped prompt workspace only on backends that allocate it.
pub fn residentBytes(comptime G: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: anytype, o: anytype, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    const packed_bytes = try bytes(a, io, dir, c, p);
    if (!@hasDecl(G, "tfq5ScratchBytes")) return packed_bytes;
    const rows = try @import("native_admission.zig").maxBatchRows(o);
    return std.math.add(usize, packed_bytes, try G.tfq5ScratchBytes(c, rows));
}

test "Qwen4 dense admission: grouped TFQ5 scratch is never planned for zero experts" {
    const t = std.testing;
    const G = struct {
        pub fn tfq5ScratchBytes(_: *const cfg.Config, _: usize) !usize {
            return error.UnexpectedRoutedScratch;
        }
    };
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    const o: @import("native_admission.zig").Options = .{
        .capacity = 32,
        .window = 16,
        .streams = 2,
        .budget = std.math.maxInt(u64),
    };
    try t.expectEqual(@as(usize, 0), try residentBytes(G, t.allocator, t.io, "", &c, o, &p));
}
