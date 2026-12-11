//! Qwen4 EXL3 checkpoints: MUL1/MCG/3inst matrix tiles with either inline PLE shards or a disk-mapped n-gram sidecar.
const std = @import("std");
const core = @import("core");
const canonicalModelType = @import("checkpoint_config").canonicalModelType;
const cfg = @import("config.zig");
const f = @import("fields.zig");
const st = core.safetensors;

pub const Codebook = @import("quant.zig").Exl3Codebook;
pub const MatrixSpec = struct { halves: u16, codebook: Codebook };
pub const sidecar = "ngram_embedding.safetensors";
pub const row_dim = 128;
pub const expert_projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, canonicalModelType(tag), "qwen4_exp")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const config = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)) catch return false;
    defer a.free(config);
    const doc = std.json.parseFromSlice(std.json.Value, a, config, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const root = doc.value.object;
    const mt = root.get("model_type") orelse return false;
    if (mt != .string or !std.mem.eql(u8, canonicalModelType(mt.string), "qwen4_exp")) return false;
    const quant = root.get("quantization_config") orelse return false;
    if (quant != .object) return false;
    return f.word(quant.object.get("quant_method") orelse return false, "exl3");
}

pub fn hasSidecar(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, sidecar }) catch return false;
    defer a.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

pub fn hasMatrix(map: st.Header, stem: []const u8) bool {
    var buf: [320]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}.trellis", .{stem}) catch return false;
    return map.contains(name);
}

pub fn markerTail(codebook: Codebook) ?[]const u8 {
    return switch (codebook) {
        .mul1 => "mul1",
        .mcg => "mcg",
        .inst3 => null,
    };
}

pub fn matrixSpec(map: st.Header, stem: []const u8, n: usize, k: usize, expected: Codebook, p: *cfg.Problem) !MatrixSpec {
    if (n == 0 or k == 0 or n % 128 != 0 or k % 128 != 0) return p.reject(stem);
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.trellis", .{stem});
    const tile = map.get(name) orelse return p.reject(name);
    const words = tile.shape[2];
    if (tile.dtype != .i16 or tile.rank != 3 or tile.shape[0] != k / 16 or tile.shape[1] != n / 16 or
        words < 16 or words > 128 or words % 8 != 0) return p.reject(name);
    const halves: u16 = @intCast(words / 8);
    try expect(map, stem, "suh", .f16, &.{k}, p);
    try expect(map, stem, "svh", .f16, &.{n}, p);
    const has_mul1 = hasTail(map, stem, "mul1");
    const has_mcg = hasTail(map, stem, "mcg");
    if (has_mul1 and has_mcg) return p.reject(stem);
    const codebook: Codebook = if (has_mul1) .mul1 else if (has_mcg) .mcg else .inst3;
    if (codebook != expected) return p.reject(stem);
    if (halves % 2 == 1 and codebook != .mul1) return p.reject(name);
    if (markerTail(codebook)) |tail| try expect(map, stem, tail, .i32, &.{}, p);
    return .{ .halves = halves, .codebook = codebook };
}

pub fn matrixHalves(map: st.Header, stem: []const u8, n: usize, k: usize, p: *cfg.Problem) !u16 {
    return (try matrixSpec(map, stem, n, k, .mul1, p)).halves;
}

fn hasTail(map: st.Header, stem: []const u8, tail: []const u8) bool {
    var buf: [320]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, tail }) catch return false;
    return map.contains(name);
}

fn expect(map: st.Header, stem: []const u8, tail: []const u8, dtype: st.DType, shape: []const usize, p: *cfg.Problem) !void {
    var buf: [320]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, tail });
    const e = map.get(name) orelse return p.reject(name);
    if (e.dtype != dtype or e.rank != shape.len or !std.mem.eql(usize, e.shape[0..shape.len], shape)) return p.reject(name);
}

pub fn sidecarMetadata(a: std.mem.Allocator, file: *st.File, p: *cfg.Problem) !u8 {
    var doc = try std.json.parseFromSlice(std.json.Value, a, file.map.memory[8..file.data], .{});
    defer doc.deinit();
    if (doc.value != .object) return p.reject(sidecar);
    const metadata = doc.value.object.get("__metadata__") orelse return p.reject(sidecar);
    if (metadata != .object) return p.reject(sidecar);
    const map = metadata.object;
    const cb = map.get("codebook") orelse .null;
    if (!f.word(map.get("format") orelse .null, "exl3_ngram_trellis") or
        !f.word(map.get("version") orelse .null, "1") or
        (!f.word(cb, "mul1") and !f.word(cb, "mcg")) or !f.word(map.get("row_dim") orelse .null, "128")) return p.reject(sidecar);
    // Trellis width K in 1..8 shares the one ring format (core exl3_ngram.decodeK); wider than 8 the
    // format does not define, and zero is meaningless.
    const km = map.get("K") orelse .null;
    if (km != .string or km.string.len != 1 or km.string[0] < '1' or km.string[0] > '8') return p.reject(sidecar);
    return km.string[0] - '0';
}
