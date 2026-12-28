//! Host unit tests for zero-GPU streaming safetensors/GGUF auditing, MAD-z outliers, and cross-quant monotonicity.

const std = @import("std");
const verify = @import("verify.zig");
const audit = @import("verify_audit.zig");
const formats = audit.gguf;
const t = std.testing;

fn writeSafetensorsFile(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    tensor_name: []const u8,
    rows: usize,
    cols: usize,
    values: []const f32,
) !void {
    const byte_len = values.len * 4;
    const header = try std.fmt.allocPrint(
        a,
        "{{\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}",
        .{ tensor_name, rows, cols, byte_len },
    );
    var buf: std.ArrayList(u8) = .empty;
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, header.len, .little);
    try buf.appendSlice(a, &len_le);
    try buf.appendSlice(a, header);
    for (values) |v| {
        var raw: [4]u8 = undefined;
        std.mem.writeInt(u32, &raw, @bitCast(v), .little);
        try buf.appendSlice(a, &raw);
    }
    try dir.writeFile(io, .{ .sub_path = name, .data = buf.items });
}

const GgufSpec = struct {
    name: []const u8,
    kind: formats.GgufType,
    ne0: u64,
    ne1: u64,
};

fn writeSyntheticGguf(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    filename: []const u8,
    specs: []const GgufSpec,
) !void {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "GGUF");
    try appendInt(a, &out, u32, 3);
    try appendInt(a, &out, u64, specs.len);
    try appendInt(a, &out, u64, 1);

    try appendGgufStr(a, &out, "general.architecture");
    try appendInt(a, &out, u32, 8);
    try appendGgufStr(a, &out, "demo");

    var offset: u64 = 0;
    var total_payload: u64 = 0;
    for (specs) |sp| {
        const bs = sp.kind.spec();
        const elems = sp.ne0 * sp.ne1;
        const blen = if (elems % bs.values == 0) (elems / bs.values) * bs.bytes else 0;
        try appendGgufStr(a, &out, sp.name);
        try appendInt(a, &out, u32, 2);
        try appendInt(a, &out, u64, sp.ne0);
        try appendInt(a, &out, u64, sp.ne1);
        try appendInt(a, &out, u32, @backingInt(sp.kind));
        try appendInt(a, &out, u64, offset);
        const aligned_len = ((blen + 31) / 32) * 32;
        offset += aligned_len;
        total_payload = offset;
    }

    const pad = (32 - (out.items.len % 32)) % 32;
    try out.appendNTimes(a, 0, pad);
    try out.appendNTimes(a, 0, @intCast(total_payload));
    try dir.writeFile(io, .{ .sub_path = filename, .data = out.items });
}

fn appendInt(a: std.mem.Allocator, out: *std.ArrayList(u8), comptime T: type, val: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, val, .little);
    try out.appendSlice(a, &buf);
}

fn appendGgufStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try appendInt(a, out, u64, s.len);
    try out.appendSlice(a, s);
}

test "verify audit: streaming safetensors W_E/W_U MAD-z catches exploded and NaN rows while clean matrix passes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);

    const rows: usize = 24;
    const cols: usize = 8;
    const clean = try a.alloc(f32, rows * cols);
    for (0..rows) |r| {
        const angle: f32 = @as(f32, @floatFromInt(r)) * 0.17;
        for (0..cols) |c| {
            const phase: f32 = angle + @as(f32, @floatFromInt(c)) * 0.55;
            clean[r * cols + c] = @sin(phase);
        }
    }
    try writeSafetensorsFile(a, io, tmp.dir, "clean.safetensors", "model.embed_tokens.weight", rows, cols, clean);
    const clean_path = try std.fs.path.join(a, &.{ dir_path, "clean.safetensors" });

    const rep_ok = try audit.auditWeights(a, io, clean_path, audit.default_max_z);
    try t.expectEqualStrings("PASS", rep_ok.verdict);
    try t.expectEqual(@as(usize, 1), rep_ok.matrix_audits.len);
    try t.expect(rep_ok.matrix_audits[0].passed);
    try t.expectEqual(@as(u64, 0), rep_ok.matrix_audits[0].norm_outliers);

    // Plant an exploded outlier row at index 13 and confirm MAD-z localizes exact row 13.
    const outlier = try a.dupe(f32, clean);
    for (0..cols) |c| outlier[13 * cols + c] *= 50.0;
    try writeSafetensorsFile(a, io, tmp.dir, "outlier.safetensors", "lm_head.weight", rows, cols, outlier);
    const out_path = try std.fs.path.join(a, &.{ dir_path, "outlier.safetensors" });

    const rep_bad = try audit.auditWeights(a, io, out_path, audit.default_max_z);
    try t.expectEqualStrings("FAIL", rep_bad.verdict);
    try t.expectEqual(@as(usize, 1), rep_bad.matrix_audits.len);
    try t.expect(!rep_bad.matrix_audits[0].passed);
    try t.expectEqual(@as(u64, 13), rep_bad.matrix_audits[0].worst_norm_row);
    try t.expect(rep_bad.matrix_audits[0].norm_outliers >= 1);

    // Plant NaN in row 5 and confirm non-finite counter triggers FAIL.
    const nan_vals = try a.dupe(f32, clean);
    nan_vals[5 * cols] = std.math.nan(f32);
    try writeSafetensorsFile(a, io, tmp.dir, "nan.safetensors", "model.embed_tokens.weight", rows, cols, nan_vals);
    const nan_path = try std.fs.path.join(a, &.{ dir_path, "nan.safetensors" });
    const rep_nan = try audit.auditWeights(a, io, nan_path, audit.default_max_z);
    try t.expectEqualStrings("FAIL", rep_nan.verdict);
    try t.expectEqual(@as(u64, 1), rep_nan.matrix_audits[0].non_finite_rows);
}

test "verify audit: git-LFS pointer resolution reports promised oid sha256 without loading payload" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const lfs_oid = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" ++ lfs_oid ++ "\nsize 4294967296\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = pointer });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const p = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });

    const rep = try audit.auditWeights(a, io, p, audit.default_max_z);
    try t.expectEqualStrings("PASS", rep.verdict);
    try t.expectEqual(@as(usize, 1), rep.files.len);
    try t.expect(rep.files[0].lfs_pointer);
    try t.expectEqualStrings(lfs_oid, rep.files[0].lfs_oid_sha256.?);
    try t.expectEqual(@as(u64, 4294967296), rep.files[0].lfs_size.?);
    try t.expectEqual(@as(usize, 1), rep.warning_count);
}

test "verify audit: GGUF ne[0]%256 K-quant check, K/V <4 bpw warning, and cross-quant monotonicity" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);

    // Misaligned K-quant (ne0 = 300, not divisible by 256) and K/V projection at Q2_K (< 4 bpw).
    try writeSyntheticGguf(a, io, tmp.dir, "bad-align.gguf", &.{
        .{ .name = "blk.0.ffn_gate.weight", .kind = .q4_k, .ne0 = 300, .ne1 = 4 },
        .{ .name = "blk.0.attn_k.weight", .kind = .q2_k, .ne0 = 256, .ne1 = 4 },
    });
    const bad_p = try std.fs.path.join(a, &.{ dir_path, "bad-align.gguf" });
    const rep_bad = try audit.auditGguf(a, io, &.{bad_p}, audit.default_max_z);
    try t.expectEqualStrings("FAIL", rep_bad.verdict);
    try t.expect(rep_bad.error_count >= 1);
    try t.expectEqual(@as(usize, 1), rep_bad.warning_count);

    // Cross-quant monotonicity: Q4_K vs Q6_K where Q6_K silently demotes blk.0.attn_q.weight to Q3_K.
    try writeSyntheticGguf(a, io, tmp.dir, "q4.gguf", &.{
        .{ .name = "blk.0.attn_q.weight", .kind = .q4_k, .ne0 = 256, .ne1 = 4 },
        .{ .name = "blk.0.ffn_up.weight", .kind = .q4_k, .ne0 = 256, .ne1 = 16 },
    });
    try writeSyntheticGguf(a, io, tmp.dir, "q6-demoted.gguf", &.{
        .{ .name = "blk.0.attn_q.weight", .kind = .q3_k, .ne0 = 256, .ne1 = 4 },
        .{ .name = "blk.0.ffn_up.weight", .kind = .q6_k, .ne0 = 256, .ne1 = 16 },
    });
    try writeSyntheticGguf(a, io, tmp.dir, "q6-clean.gguf", &.{
        .{ .name = "blk.0.attn_q.weight", .kind = .q6_k, .ne0 = 256, .ne1 = 4 },
        .{ .name = "blk.0.ffn_up.weight", .kind = .q6_k, .ne0 = 256, .ne1 = 16 },
    });
    const q4_p = try std.fs.path.join(a, &.{ dir_path, "q4.gguf" });
    const q6_dem = try std.fs.path.join(a, &.{ dir_path, "q6-demoted.gguf" });
    const q6_ok = try std.fs.path.join(a, &.{ dir_path, "q6-clean.gguf" });

    const rep_mono_fail = try audit.auditGguf(a, io, &.{ q4_p, q6_dem }, audit.default_max_z);
    try t.expectEqualStrings("FAIL", rep_mono_fail.verdict);
    try t.expectEqual(@as(usize, 1), rep_mono_fail.monotonicity_violations.len);
    try t.expectEqualStrings("blk.0.attn_q.weight", rep_mono_fail.monotonicity_violations[0].tensor);

    const rep_mono_ok = try audit.auditGguf(a, io, &.{ q4_p, q6_ok }, audit.default_max_z);
    try t.expectEqualStrings("PASS", rep_mono_ok.verdict);
    try t.expectEqual(@as(usize, 0), rep_mono_ok.monotonicity_violations.len);

    // End-to-end CLI invocation via verify.run with --audit-gguf --compare-gguf --json.
    var env: std.process.Environ.Map = .init(a);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc_pass = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--audit-gguf",
        q4_p,
        "--compare-gguf",
        q6_ok,
        "--json",
    });
    try t.expectEqual(@as(u8, 0), rc_pass);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expectEqualStrings("PASS", parsed.value.object.get("verdict").?.string);

    out.clearRetainingCapacity();
    const rc_fail = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--audit-gguf",
        q4_p,
        "--compare-gguf",
        q6_dem,
    });
    try t.expectEqual(@as(u8, 1), rc_fail);
    try t.expect(std.mem.indexOf(u8, out.written(), "monotonicity demotion") != null);
}

fn writeRawGgufHeader(
    a: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    filename: []const u8,
    tensor_name: []const u8,
    kind: formats.GgufType,
    ne0: u64,
    ne1: u64,
) !void {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "GGUF");
    try appendInt(a, &out, u32, 3);
    try appendInt(a, &out, u64, 1);
    try appendInt(a, &out, u64, 0);
    try appendGgufStr(a, &out, tensor_name);
    try appendInt(a, &out, u32, 2);
    try appendInt(a, &out, u64, ne0);
    try appendInt(a, &out, u64, ne1);
    try appendInt(a, &out, u32, @backingInt(kind));
    try appendInt(a, &out, u64, 0);
    const pad = (32 - (out.items.len % 32)) % 32;
    try out.appendNTimes(a, 0, pad);
    try dir.writeFile(io, .{ .sub_path = filename, .data = out.items });
}

test "verify audit: GGUF overflow dims [2^63,2], [2^62,1], and token_embd overflow fail closed without abort" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);

    const cases = [_]struct { file: []const u8, name: []const u8, ne0: u64, ne1: u64 }{
        .{ .file = "ovf-elems.gguf", .name = "blk.0.w.weight", .ne0 = @as(u64, 1) << 63, .ne1 = 2 },
        .{ .file = "ovf-bytes.gguf", .name = "blk.0.w.weight", .ne0 = @as(u64, 1) << 62, .ne1 = 1 },
        .{ .file = "ovf-embd.gguf", .name = "token_embd.weight", .ne0 = @as(u64, 1) << 62, .ne1 = 2 },
    };
    for (cases) |c| {
        try writeRawGgufHeader(a, io, tmp.dir, c.file, c.name, .f32, c.ne0, c.ne1);
        const p = try std.fs.path.join(a, &.{ dir_path, c.file });
        const rep = try audit.auditGguf(a, io, &.{p}, audit.default_max_z);
        try t.expectEqualStrings("FAIL", rep.verdict);
        try t.expect(rep.error_count >= 1);
    }

    // Direct streaming matrix call with overflowing cols fails closed with MatrixExtentOverflow.
    const f = try tmp.dir.openFile(io, "ovf-embd.gguf", .{});
    defer f.close(io);
    try t.expectError(error.MatrixExtentOverflow, audit.auditMatrixStreaming(a, io, f, .{
        .file_path = "ovf-embd.gguf",
        .tensor_name = "token_embd.weight",
        .role = .embed,
        .dtype = .f32,
        .data_offset = 0,
        .rows = 2,
        .cols = @as(u64, 1) << 62,
    }, audit.default_max_z));
}

test "verify audit: auditMatrixStreaming frees all allocations cleanly on OOM" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0, 1.1, 2.1, 3.1, 4.1 };
    var raw: [vals.len * 4]u8 = undefined;
    for (vals, 0..) |v, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(v), .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "mat.bin", .data = &raw });
    const f = try tmp.dir.openFile(io, "mat.bin", .{});
    defer f.close(io);

    const Runner = struct {
        io: std.Io,
        file: std.Io.File,
        fn run(alloc: std.mem.Allocator, self: @This()) !void {
            const ma = try audit.auditMatrixStreaming(alloc, self.io, self.file, .{
                .file_path = "mat.bin",
                .tensor_name = "token_embd.weight",
                .role = .embed,
                .dtype = .f32,
                .data_offset = 0,
                .rows = 2,
                .cols = 4,
            }, audit.default_max_z);
            alloc.free(ma.file);
            alloc.free(ma.tensor);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Runner.run, .{Runner{ .io = io, .file = f }});
}

test "verify audit: index shard names that leave the model folder are reported, never opened" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "evil.safetensors", .data = "outside" });
    const index =
        \\{"weight_map": {"a": "../evil.safetensors", "b": "/etc/passwd", "c": "sub\\x.safetensors", "d": "x\u0000.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = index });
    const model = try tmp.dir.realPathFileAlloc(io, "model", a);
    const rep = try audit.auditWeights(a, io, model, audit.default_max_z);
    try t.expectEqualStrings("FAIL", rep.verdict);
    try t.expectEqual(@as(usize, 1), rep.files.len);
    try t.expectEqual(@as(usize, 4), rep.files[0].issues.len);
    for (rep.files[0].issues) |issue| try t.expect(std.mem.startsWith(u8, issue, "indexed shard outside the model folder: "));
}
