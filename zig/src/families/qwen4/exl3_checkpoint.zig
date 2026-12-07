//! The Qwen4 EXL3 export uses MUL1 matrix tiles and a distinct, disk-mapped n-gram sidecar.
const std = @import("std");
const core = @import("core");
const cfg = @import("config.zig");
const checkpoint_config = @import("checkpoint_config");
const f = @import("fields.zig");
const st = core.safetensors;

pub const sidecar = "ngram_embedding.safetensors";
pub const row_dim = 128;
pub const matrix_tails: []const []const u8 = &.{ "trellis", "suh", "svh", "mul1" };
pub const expert_projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    // the dispatch tag and the checkpoint's own model_type both arrive under either spelling
    if (!std.mem.eql(u8, checkpoint_config.canonicalModelType(tag), "qwen4_exp")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const config = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)) catch return false;
    defer a.free(config);
    const doc = std.json.parseFromSlice(std.json.Value, a, config, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const root = doc.value.object;
    const declared = root.get("model_type") orelse return false;
    if (declared != .string) return false;
    if (!std.mem.eql(u8, checkpoint_config.canonicalModelType(declared.string), "qwen4_exp")) return false;
    const quant = root.get("quantization_config") orelse return false;
    if (quant != .object) return false;
    return f.word(quant.object.get("quant_method") orelse return false, "exl3");
}

pub fn hasMatrix(map: st.Header, stem: []const u8) bool {
    var buf: [320]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}.trellis", .{stem}) catch return false;
    return map.contains(name);
}

pub fn matrixHalves(map: st.Header, stem: []const u8, n: usize, k: usize, p: *cfg.Problem) !u16 {
    if (n == 0 or k == 0 or n % 128 != 0 or k % 128 != 0) return p.reject(stem);
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.trellis", .{stem});
    const tile = map.get(name) orelse return p.reject(name);
    const words = tile.shape[2];
    if (tile.dtype != .i16 or tile.rank != 3 or tile.shape[0] != k / 16 or tile.shape[1] != n / 16 or
        words < 16 or words > 128 or words % 8 != 0) return p.reject(name);
    try expect(map, stem, "suh", .f16, &.{k}, p);
    try expect(map, stem, "svh", .f16, &.{n}, p);
    try expect(map, stem, "mul1", .i32, &.{}, p);
    return @intCast(words / 8);
}

fn expect(map: st.Header, stem: []const u8, tail: []const u8, dtype: st.DType, shape: []const usize, p: *cfg.Problem) !void {
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, tail });
    const e = map.get(name) orelse return p.reject(name);
    if (e.dtype != dtype or e.rank != shape.len or !std.mem.eql(usize, e.shape[0..shape.len], shape)) return p.reject(name);
}

pub fn sidecarMetadata(a: std.mem.Allocator, file: *st.File, p: *cfg.Problem) !void {
    var doc = try std.json.parseFromSlice(std.json.Value, a, file.map.memory[8..file.data], .{});
    defer doc.deinit();
    if (doc.value != .object) return p.reject(sidecar);
    const metadata = doc.value.object.get("__metadata__") orelse return p.reject(sidecar);
    if (metadata != .object) return p.reject(sidecar);
    const map = metadata.object;
    if (!f.word(map.get("format") orelse .null, "exl3_ngram_trellis") or
        !f.word(map.get("version") orelse .null, "1") or !f.word(map.get("K") orelse .null, "8") or
        !f.word(map.get("codebook") orelse .null, "mul1") or !f.word(map.get("row_dim") orelse .null, "128")) return p.reject(sidecar);
}

test "EXL3 admission matches both model_type spellings and only the EXL3 quantization" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const exl3 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}";
    const exl3_exp = "{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}";
    const plain = "{\"model_type\":\"qwen4_moe\"}";
    const mlx = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"mlx\"}}";
    const bits = "{\"model_type\":\"qwen4_moe\",\"quantization\":{\"bits\":4}}";
    for ([_][2][]const u8{ .{ exl3, "qwen4_exp" }, .{ exl3_exp, "qwen4_exp" }, .{ exl3, "qwen4_moe" }, .{ exl3_exp, "qwen4_moe" } }) |case| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = case[0] });
        try std.testing.expect(matches(a, io, dir, case[1]));
    }
    // a declared EXL3 shape without the codebook still names the gate: the config parser
    // refuses it later, but the opt-in is required either way, so it is not a non-match here
    for ([_][]const u8{ plain, mlx, bits }) |config| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
        try std.testing.expect(!matches(a, io, dir, "qwen4_exp"));
        try std.testing.expect(!matches(a, io, dir, "qwen4_moe"));
    }
}
