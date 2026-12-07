//! Host-side FITQ checkpoint detection, admission, int8row lookup decoding, and byte sizing for Qwen4.
const std = @import("std");
const core = @import("core");
const fitq = core.fitq;
const st = core.safetensors;
const quant = core.quant;
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const moe = @import("moe_quant.zig");

pub const filename = "model.fitq";

/// True when `path` contains a regular `model.fitq` file.
pub fn marked(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    defer dir.close(io);
    const stat = dir.statFile(io, filename, .{}) catch return false;
    return stat.kind == .file;
}

/// True when `dir` is a Qwen4 MoE (`qwen4_moe`) FITQ checkpoint routed through canonical tag `qwen4_exp`.
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp")) return false;
    if (!marked(io, dir)) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return false;
    defer a.free(text);
    var doc = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const t = doc.value.object.get("model_type") orelse return false;
    return t == .string and std.mem.eql(u8, t.string, "qwen4_moe");
}

/// Maps a FITQ matrix record (`packed` t2..t6 or `plain8`) to its CUDA code index (0..7).
pub fn matrixCodeIndex(r: *const fitq.Record) !u8 {
    return switch (r.kind) {
        .@"packed" => switch (r.code orelse return error.UnsupportedFitqCode) {
            .t2 => 0,
            .t2p5 => 1,
            .t3 => 2,
            .t3p5 => 3,
            .t4 => 4,
            .t5 => 5,
            .t6 => 6,
        },
        .plain8 => 7,
        else => error.UnsupportedFitqKind,
    };
}

/// Words per 16x16 tile for code index 0..7 (matches cuda/fitq_plan.zig Code.words).
pub fn tileWords(code_idx: u8) !usize {
    return switch (code_idx) {
        0 => 16,
        1 => 20,
        2 => 24,
        3 => 28,
        4 => 32,
        5 => 40,
        6 => 48,
        7 => 64,
        else => error.UnsupportedFitqCode,
    };
}

/// Repacked kernel-order byte size of a `[n, k]` FITQ matrix (matches cuda/fitq_plan.zig layout).
pub fn repackedBytes(code_idx: u8, n: usize, k: usize) !usize {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.FitqMatrixShape;
    const words = try tileWords(code_idx);
    const nb = (n + 127) / 128;
    const kt = (k + 63) / 64;
    return std.math.mul(usize, try std.math.mul(usize, nb, kt), try std.math.mul(usize, words, 128));
}

/// Decodes one row of an `int8row` FITQ record into BF16 (`bf16(fl32(scale[row]) * fl32(u8 - 128))`).
pub fn decodeInt8Row(r: *const fitq.Record, row: usize, out: []u16) !void {
    if (r.kind != .int8row or r.rank != 2) return error.Qwen4LookupShape;
    const rows = r.shape[0];
    const width = r.shape[1];
    if (row >= rows or width != out.len) return error.Qwen4LookupShape;
    const scale_bytes = r.parts.scale;
    const u8_bytes = r.parts.u8;
    if (scale_bytes.len == 0 or u8_bytes.len == 0) return error.Qwen4LookupShape;
    const s_off = try std.math.mul(usize, row, 2);
    const u_off = try std.math.mul(usize, row, width);
    if (s_off + 2 > scale_bytes.len or u_off + width > u8_bytes.len) return error.Qwen4LookupShape;
    const s_bits = std.mem.readInt(u16, scale_bytes[s_off..][0..2], .little);
    const s_f32: f32 = @floatCast(@as(f16, @bitCast(s_bits)));
    if (!std.math.isFinite(s_f32)) return error.Qwen4ScaleStorage;
    const src = u8_bytes[u_off..][0..width];
    for (out, src) |*dst, byte| {
        const val = s_f32 * @as(f32, @floatFromInt(@as(i32, byte) - 128));
        dst.* = quant.convert.bf16(val);
    }
}

/// Converts a FITQ `exact` record into a safetensors `Tensor` view over its mapped bytes.
pub fn exactTensor(r: *const fitq.Record) !st.Tensor {
    if (r.kind != .exact) return error.Qwen4FitqExpectedExact;
    const dt = r.dtype orelse return error.Qwen4FitqExpectedExact;
    const data = r.parts.data;
    if (data.len == 0) return error.Qwen4FitqExpectedExact;
    var shape: [st.max_rank]usize = @splat(1);
    const n = @min(@as(usize, r.rank), st.max_rank);
    @memcpy(shape[0..n], r.shape[0..n]);
    return .{
        .dtype = dt,
        .rank = r.rank,
        .shape = shape,
        .bytes = data,
    };
}

/// Detects the Qwen4 tensor namespace inside an open FITQ file.
pub fn namespace(file: *const fitq.File, p: *cfg.Problem) !schema.Namespace {
    var result: ?schema.Namespace = null;
    var name: [128]u8 = undefined;
    for (std.enums.values(schema.Namespace)) |ns| {
        const key = try std.fmt.bufPrint(&name, "{s}embed_tokens.weight", .{ns.prefix()});
        if (file.record(key) == null) continue;
        if (result != null) return p.reject("embed_tokens.weight namespace");
        result = ns;
    }
    return result orelse p.reject("embed_tokens.weight");
}

fn exactMatches(r: *const fitq.Record, dtype: st.DType, dims: []const usize) bool {
    if (r.kind != .exact or r.dtype != dtype or r.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (r.shape[i] != d) return false;
    const data = r.parts.data;
    var bytes: usize = dtype.size();
    for (dims) |d| bytes = std.math.mul(usize, bytes, d) catch return false;
    return data.len == bytes;
}

fn matrixShapeMatches(r: *const fitq.Record, n: usize, k: usize) bool {
    return r.rank == 2 and r.shape[0] == n and r.shape[1] == k;
}

/// Validates every tensor required by Qwen4 in an open FITQ file (dense projections, norms, PLE tables, experts).
pub fn admit(c: *const cfg.Config, ns: schema.Namespace, file: *const fitq.File, p: *cfg.Problem) !schema.Stats {
    if (file.partial != null) return p.reject("meta.partial");
    var sink: AdmitSink = .{ .file = file, .p = p, .stats = .{ .packed_ple = .int8row, .shared_expert = .safetensors } };
    try schema.walkLayout(c, ns, .int8row, .safetensors, &sink, p);
    if (c.experts > 0) {
        try moe.geometry(c);
        const pre = ns.prefix();
        var buf: [256]u8 = undefined;
        for (0..c.layers) |l| {
            var gu_sign_ref: ?[]const u8 = null;
            var gu_rot_ref: usize = 0;
            var dn_rot_ref: usize = 0;
            for (0..c.experts) |e| {
                const gu_name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e });
                const gu = file.record(gu_name) orelse return p.reject(gu_name);
                if ((gu.kind != .@"packed" and gu.kind != .plain8) or !matrixShapeMatches(gu, 2 * c.intermediate, c.hidden))
                    return p.reject(gu_name);
                if (gu.rot_in > 8192 or gu.rot_out > 128) return p.reject(gu_name);
                if (gu.sign_in) |sn| if (file.record(sn) == null) return p.reject(sn);

                const dn_name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e });
                const dn = file.record(dn_name) orelse return p.reject(dn_name);
                if ((dn.kind != .@"packed" and dn.kind != .plain8) or !matrixShapeMatches(dn, c.hidden, c.intermediate))
                    return p.reject(dn_name);
                if (dn.rot_in > 8192 or dn.rot_out > 128) return p.reject(dn_name);
                if (dn.sign_in) |sn| if (file.record(sn) == null) return p.reject(sn);

                if (e == 0) {
                    gu_sign_ref = gu.sign_in;
                    gu_rot_ref = gu.rot_in;
                    dn_rot_ref = dn.rot_in;
                } else {
                    if (gu.rot_in != gu_rot_ref or dn.rot_in != dn_rot_ref) return p.reject(gu_name);
                    const s0 = gu_sign_ref orelse "";
                    const s1 = gu.sign_in orelse "";
                    if (!std.mem.eql(u8, s0, s1)) return p.reject(gu_name);
                }
                sink.stats.tensors += 2;
                sink.stats.matrices += 2;
            }
        }
    }
    return sink.stats;
}

const AdmitSink = struct {
    file: *const fitq.File,
    p: *cfg.Problem,
    stats: schema.Stats,

    pub fn take(s: *@This(), name: []const u8, w: schema.Want) !void {
        var buf: [320]u8 = undefined;
        switch (w.role) {
            .integer_vector => {
                const r = s.file.record(name) orelse return s.p.reject(name);
                if (!exactMatches(r, .i64, w.shape.dims[0..w.shape.rank])) return s.p.reject(name);
                s.stats.tensors += 1;
            },
            .int8row_table => {
                const r = s.file.record(name) orelse return s.p.reject(name);
                if (r.kind != .int8row or !matrixShapeMatches(r, w.shape.dims[0], w.shape.dims[1]))
                    return s.p.reject(name);
                s.stats.tensors += 1;
            },
            .norm, .conv, .scalar_vector => {
                const r = s.file.record(name) orelse return s.p.reject(name);
                const dims = w.shape.dims[0..w.shape.rank];
                if (!exactMatches(r, .bf16, dims) and !exactMatches(r, .f32, dims)) return s.p.reject(name);
                s.stats.tensors += 1;
            },
            .embedding => {
                const key = try std.fmt.bufPrint(&buf, "{s}.weight", .{name});
                const r = s.file.record(key) orelse return s.p.reject(key);
                const n = w.shape.dims[0];
                const k = w.shape.dims[1];
                const ok = (r.kind == .int8row and matrixShapeMatches(r, n, k)) or exactMatches(r, .bf16, &.{ n, k });
                if (!ok) return s.p.reject(key);
                s.stats.tensors += 1;
                s.stats.matrices += 1;
            },
            .matrix => {
                const key = try std.fmt.bufPrint(&buf, "{s}.weight", .{name});
                const r = s.file.record(key) orelse return s.p.reject(key);
                const n = w.shape.dims[0];
                const k = w.shape.dims[1];
                switch (r.kind) {
                    .exact => if (!exactMatches(r, .bf16, &.{ n, k })) return s.p.reject(key),
                    .@"packed", .plain8 => {
                        if (!matrixShapeMatches(r, n, k)) return s.p.reject(key);
                        if (r.rot_in > 8192 or r.rot_out > 128) return s.p.reject(key);
                        if (r.sign_in) |sn| if (s.file.record(sn) == null) return s.p.reject(sn);
                    },
                    else => return s.p.reject(key),
                }
                s.stats.tensors += 1;
                s.stats.matrices += 1;
            },
            else => return s.p.reject(name),
        }
    }
};

pub fn expertBytes(comptime G: type, a: std.mem.Allocator, c: *const cfg.Config, reader: anytype, rows: usize, p: *cfg.Problem) !usize {
    if (!@hasDecl(G, "fitqBytes")) return error.Qwen4RoutedLayer;
    return G.fitqBytes(a, c, reader, rows, p);
}

pub fn loadInto(comptime G: type, gpu: *G, a: std.mem.Allocator, reader: anytype, matrices: []const []const u8, rows: usize, p: *cfg.Problem) !void {
    if (!@hasDecl(G, "loadFitq")) return error.Qwen4RoutedLayer;
    return gpu.loadFitq(a, reader, matrices, rows, p);
}

test "Qwen4 FITQ marked and matches filter qwen4_moe without stealing qwen4_exp" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expect(!marked(io, dir));
    try std.testing.expect(!matches(a, io, dir, "qwen4_exp"));
    try tmp.dir.writeFile(io, .{ .sub_path = filename, .data = "FITQ" });
    try std.testing.expect(marked(io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try std.testing.expect(!matches(a, io, dir, "qwen4_exp"));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    try std.testing.expect(matches(a, io, dir, "qwen4_exp"));
    try std.testing.expect(!matches(a, io, dir, "qwen4"));
}

test "Qwen4 FITQ decodeInt8Row matches row formula and refuses non-finite scales or bad shapes" {
    var u = [_]u8{ 128, 129, 127, 255, 1, 200, 50, 128 };
    var sc: [4]u8 = undefined;
    std.mem.writeInt(u16, sc[0..2], @bitCast(@as(f16, 0.5)), .little);
    std.mem.writeInt(u16, sc[2..4], @bitCast(@as(f16, 0.25)), .little);
    var shape: [st.max_rank]usize = @splat(1);
    shape[0] = 2;
    shape[1] = 4;
    const rec: fitq.Record = .{
        .name = "t",
        .kind = .int8row,
        .layer = -1,
        .role = "table",
        .rank = 2,
        .shape = shape,
        .parts = .{ .u8 = &u, .scale = &sc },
    };
    var row0: [4]u16 = undefined;
    var row1: [4]u16 = undefined;
    try decodeInt8Row(&rec, 0, &row0);
    try decodeInt8Row(&rec, 1, &row1);
    try std.testing.expectEqual(quant.convert.bf16(0.0), row0[0]);
    try std.testing.expectEqual(quant.convert.bf16(0.5), row0[1]);
    try std.testing.expectEqual(quant.convert.bf16(-0.5), row0[2]);
    try std.testing.expectEqual(quant.convert.bf16(63.5), row0[3]);
    try std.testing.expectEqual(quant.convert.bf16(-127.0 * 0.25), row1[0]);
    try std.testing.expectEqual(quant.convert.bf16(72.0 * 0.25), row1[1]);
    try std.testing.expectEqual(quant.convert.bf16(-78.0 * 0.25), row1[2]);
    try std.testing.expectEqual(quant.convert.bf16(0.0), row1[3]);

    try std.testing.expectError(error.Qwen4LookupShape, decodeInt8Row(&rec, 2, &row0));
    var bad_sc: [4]u8 = sc;
    std.mem.writeInt(u16, bad_sc[0..2], 0x7e00, .little);
    var bad_rec = rec;
    bad_rec.parts.scale = &bad_sc;
    try std.testing.expectError(error.Qwen4ScaleStorage, decodeInt8Row(&bad_rec, 0, &row0));
    try std.testing.expectError(error.FitqMatrixShape, repackedBytes(4, 15, 64));
    try std.testing.expectError(error.UnsupportedFitqCode, tileWords(8));
}
