//! Zero-GPU streaming weight and GGUF integrity auditor (`--audit-weights`, `--audit-gguf`) for `tensorfold verify`.

const std = @import("std");
pub const st = @import("verify_audit_safetensors.zig");
const shardName = @import("checkpoint_config").index.shardName;
pub const gguf = @import("verify_audit_gguf.zig");
pub const matrix = @import("verify_audit_matrix.zig");
const Allocator = std.mem.Allocator;

pub const default_max_z = matrix.default_max_z;
pub const MatrixRole = matrix.MatrixRole;
pub const RowDType = matrix.RowDType;
pub const MatrixSpec = matrix.MatrixSpec;
pub const MatrixAudit = matrix.MatrixAudit;
pub const classifyEmbedRole = matrix.classifyEmbedRole;
pub const computeMadZ = matrix.computeMadZ;
pub const auditMatrixStreaming = matrix.auditMatrixStreaming;

pub const MonotonicityViolation = struct {
    tensor: []const u8,
    lower_file: []const u8,
    lower_type: []const u8,
    lower_bpw: f64,
    higher_file: []const u8,
    higher_type: []const u8,
    higher_bpw: f64,
};

pub const FileReport = struct {
    path: []const u8,
    format: []const u8,
    file_size: u64,
    tensor_count: usize,
    avg_bpw: f64 = 0.0,
    lfs_pointer: bool = false,
    lfs_oid_sha256: ?[]const u8 = null,
    lfs_size: ?u64 = null,
    issues: [][]const u8 = &.{},
    warnings: [][]const u8 = &.{},
};

pub const AuditReport = struct {
    schema_version: u32 = 1,
    mode: []const u8,
    verdict: []const u8,
    max_z: f64,
    files: []FileReport,
    matrix_audits: []MatrixAudit,
    monotonicity_violations: []MonotonicityViolation,
    error_count: usize,
    warning_count: usize,
};

fn auditEmbedChecked(
    a: Allocator,
    io: std.Io,
    file: std.Io.File,
    spec: MatrixSpec,
    max_z: f64,
    matrices: *std.ArrayList(MatrixAudit),
    err_count: *usize,
) !void {
    const ma = auditMatrixStreaming(a, io, file, spec, max_z) catch {
        err_count.* += 1;
        return;
    };
    if (!ma.passed) err_count.* += 1;
    try matrices.append(a, ma);
}

fn safeToRowDType(dt: st.SafeDType) ?RowDType {
    return switch (dt) {
        .f32_t => .f32,
        .f16_t => .f16,
        .bf16_t => .bf16,
        else => null,
    };
}

fn ggufToRowDType(kind: gguf.GgufType) ?RowDType {
    return switch (kind) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        else => null,
    };
}

const ShardList = struct { paths: [][]const u8, missing: [][]const u8 };

fn collectSafetensorsPaths(a: Allocator, io: std.Io, target: []const u8) !ShardList {
    var paths: std.ArrayList([]const u8) = .empty;
    var missing: std.ArrayList([]const u8) = .empty;
    var dir = std.Io.Dir.cwd().openDir(io, target, .{ .iterate = true }) catch {
        try paths.append(a, try a.dupe(u8, target));
        return .{ .paths = try paths.toOwnedSlice(a), .missing = try missing.toOwnedSlice(a) };
    };
    defer dir.close(io);

    // When a shard index exists, verify every referenced shard is present on disk.
    if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(16 << 20))) |raw| {
        if (std.json.parseFromSlice(std.json.Value, a, raw, .{})) |parsed| {
            if (parsed.value == .object) {
                if (parsed.value.object.get("weight_map")) |wm| {
                    if (wm == .object) {
                        var seen: std.StringHashMapUnmanaged(void) = .empty;
                        var it = wm.object.iterator();
                        while (it.next()) |kv| {
                            if (kv.value_ptr.* != .string) continue;
                            const shard = kv.value_ptr.string;
                            if (seen.contains(shard)) continue;
                            try seen.put(a, shard, {});
                            if (!shardName(shard)) { // never joined: '..', absolute paths, backslashes, control bytes
                                try missing.append(a, try std.fmt.allocPrint(a, "indexed shard outside the model folder: {s}", .{shard}));
                                continue;
                            }
                            const full = try std.fs.path.join(a, &.{ target, shard });
                            if (std.Io.Dir.cwd().openFile(io, full, .{})) |f| {
                                f.close(io);
                                try paths.append(a, full);
                            } else |_| {
                                const msg = try std.fmt.allocPrint(a, "missing indexed shard: {s}", .{shard});
                                try missing.append(a, msg);
                            }
                        }
                    }
                }
            }
        } else |_| {}
    } else |_| {}

    if (paths.items.len == 0 and missing.items.len == 0) {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".safetensors")) {
                try paths.append(a, try std.fs.path.join(a, &.{ target, entry.name }));
            }
        }
    }
    std.mem.sort([]const u8, paths.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);
    return .{ .paths = try paths.toOwnedSlice(a), .missing = try missing.toOwnedSlice(a) };
}

fn lfsFileReport(a: Allocator, path: []const u8, file_size: u64, ptr: st.LfsPointer, issues: [][]const u8) !FileReport {
    var warns: std.ArrayList([]const u8) = .empty;
    const msg = try std.fmt.allocPrint(
        a,
        "git-LFS pointer unresolved (oid sha256:{s}, size {d})",
        .{ &ptr.oid_sha256, ptr.size },
    );
    try warns.append(a, msg);
    return .{
        .path = try a.dupe(u8, path),
        .format = "git-lfs-pointer",
        .file_size = file_size,
        .tensor_count = 0,
        .lfs_pointer = true,
        .lfs_oid_sha256 = try a.dupe(u8, &ptr.oid_sha256),
        .lfs_size = ptr.size,
        .issues = issues,
        .warnings = try warns.toOwnedSlice(a),
    };
}

/// Audits a safetensors checkpoint file or directory with streaming headers, LFS check, and W_E/W_U MAD-z.
pub fn auditWeights(a: Allocator, io: std.Io, target: []const u8, max_z: f64) !AuditReport {
    const found = try collectSafetensorsPaths(a, io, target);
    var files: std.ArrayList(FileReport) = .empty;
    var matrices: std.ArrayList(MatrixAudit) = .empty;
    var err_count: usize = found.missing.len;
    var warn_count: usize = 0;

    if (found.missing.len > 0) {
        try files.append(a, .{
            .path = try a.dupe(u8, target),
            .format = "safetensors-index",
            .file_size = 0,
            .tensor_count = 0,
            .issues = found.missing,
        });
    }
    if (found.paths.len == 0 and found.missing.len == 0) {
        var iss: std.ArrayList([]const u8) = .empty;
        try iss.append(a, "no safetensors files found at target path");
        err_count += 1;
        try files.append(a, .{
            .path = try a.dupe(u8, target),
            .format = "safetensors",
            .file_size = 0,
            .tensor_count = 0,
            .issues = try iss.toOwnedSlice(a),
        });
    }

    for (found.paths) |p| {
        const hdr = st.readSafetensorsHeader(a, io, p) catch |e| {
            var iss: std.ArrayList([]const u8) = .empty;
            try iss.append(a, try std.fmt.allocPrint(a, "cannot open safetensors file: {s}", .{@errorName(e)}));
            err_count += 1;
            try files.append(a, .{
                .path = p,
                .format = "safetensors",
                .file_size = 0,
                .tensor_count = 0,
                .issues = try iss.toOwnedSlice(a),
            });
            continue;
        };
        if (hdr.lfs) |ptr| {
            warn_count += 1;
            err_count += hdr.issues.len;
            try files.append(a, try lfsFileReport(a, p, hdr.file_size, ptr, hdr.issues));
            continue;
        }
        err_count += hdr.issues.len;
        if (hdr.issues.len == 0) {
            const f = try std.Io.Dir.cwd().openFile(io, p, .{});
            defer f.close(io);
            for (hdr.tensors) |t| {
                const role = classifyEmbedRole(t.name) orelse continue;
                const rdt = safeToRowDType(t.dtype) orelse continue;
                if (t.rank != 2 or t.shape[0] < 2 or t.shape[1] == 0) continue;
                const off = std.math.add(u64, hdr.data_offset, t.begin) catch {
                    err_count += 1;
                    continue;
                };
                try auditEmbedChecked(a, io, f, .{
                    .file_path = p,
                    .tensor_name = t.name,
                    .role = role,
                    .dtype = rdt,
                    .data_offset = off,
                    .rows = t.shape[0],
                    .cols = t.shape[1],
                }, max_z, &matrices, &err_count);
            }
        }
        try files.append(a, .{
            .path = p,
            .format = "safetensors",
            .file_size = hdr.file_size,
            .tensor_count = hdr.tensors.len,
            .issues = hdr.issues,
        });
    }

    return .{
        .mode = "audit_weights",
        .verdict = if (err_count == 0) "PASS" else "FAIL",
        .max_z = max_z,
        .files = try files.toOwnedSlice(a),
        .matrix_audits = try matrices.toOwnedSlice(a),
        .monotonicity_violations = &.{},
        .error_count = err_count,
        .warning_count = warn_count,
    };
}

/// Audits one or more GGUF files for header bounds, ne[0]%256 alignment, W_E/W_U MAD-z, and cross-quant monotonicity.
pub fn auditGguf(a: Allocator, io: std.Io, paths: []const []const u8, max_z: f64) !AuditReport {
    const ParsedFile = struct { path: []const u8, hdr: gguf.GgufHeader };
    var parsed: std.ArrayList(ParsedFile) = .empty;
    var files: std.ArrayList(FileReport) = .empty;
    var matrices: std.ArrayList(MatrixAudit) = .empty;
    var violations: std.ArrayList(MonotonicityViolation) = .empty;
    var err_count: usize = 0;
    var warn_count: usize = 0;

    for (paths) |p| {
        const hdr = gguf.readGgufHeader(a, io, p) catch |e| {
            var iss: std.ArrayList([]const u8) = .empty;
            try iss.append(a, try std.fmt.allocPrint(a, "cannot read GGUF file: {s}", .{@errorName(e)}));
            err_count += 1;
            try files.append(a, .{
                .path = try a.dupe(u8, p),
                .format = "gguf",
                .file_size = 0,
                .tensor_count = 0,
                .issues = try iss.toOwnedSlice(a),
            });
            continue;
        };
        if (hdr.lfs) |ptr| {
            warn_count += 1;
            try files.append(a, try lfsFileReport(a, p, hdr.file_size, ptr, hdr.issues));
            continue;
        }
        err_count += hdr.issues.len;
        warn_count += hdr.warnings.len;
        if (hdr.issues.len == 0) {
            const f = try std.Io.Dir.cwd().openFile(io, p, .{});
            defer f.close(io);
            for (hdr.tensors) |t| {
                const role = classifyEmbedRole(t.name) orelse continue;
                const k = t.kind orelse continue;
                const rdt = ggufToRowDType(k) orelse continue;
                if (t.rank != 2 or t.ne[1] < 2 or t.ne[0] == 0) continue;
                const off = std.math.add(u64, hdr.data_offset, t.offset) catch {
                    err_count += 1;
                    continue;
                };
                try auditEmbedChecked(a, io, f, .{
                    .file_path = p,
                    .tensor_name = t.name,
                    .role = role,
                    .dtype = rdt,
                    .data_offset = off,
                    .rows = t.ne[1],
                    .cols = t.ne[0],
                }, max_z, &matrices, &err_count);
            }
        }
        try files.append(a, .{
            .path = try a.dupe(u8, p),
            .format = "gguf",
            .file_size = hdr.file_size,
            .tensor_count = hdr.tensors.len,
            .avg_bpw = hdr.avg_bpw,
            .issues = hdr.issues,
            .warnings = hdr.warnings,
        });
        try parsed.append(a, .{ .path = try a.dupe(u8, p), .hdr = hdr });
    }

    if (parsed.items.len >= 2) {
        std.mem.sort(ParsedFile, parsed.items, {}, struct {
            fn less(_: void, x: ParsedFile, y: ParsedFile) bool {
                return x.hdr.avg_bpw < y.hdr.avg_bpw;
            }
        }.less);
        for (0..parsed.items.len - 1) |i| {
            const lo = parsed.items[i];
            const hi = parsed.items[i + 1];
            if (hi.hdr.avg_bpw <= lo.hdr.avg_bpw + 1e-6) continue;
            var lo_map: std.StringHashMapUnmanaged(gguf.GgufTensorInfo) = .empty;
            for (lo.hdr.tensors) |t| try lo_map.put(a, t.name, t);
            for (hi.hdr.tensors) |ht| {
                const lt = lo_map.get(ht.name) orelse continue;
                if (ht.bpw + 1e-6 < lt.bpw) {
                    try violations.append(a, .{
                        .tensor = ht.name,
                        .lower_file = lo.path,
                        .lower_type = if (lt.kind) |k| @tagName(k) else "unknown",
                        .lower_bpw = lt.bpw,
                        .higher_file = hi.path,
                        .higher_type = if (ht.kind) |k| @tagName(k) else "unknown",
                        .higher_bpw = ht.bpw,
                    });
                    err_count += 1;
                }
            }
        }
    }

    return .{
        .mode = "audit_gguf",
        .verdict = if (err_count == 0) "PASS" else "FAIL",
        .max_z = max_z,
        .files = try files.toOwnedSlice(a),
        .matrix_audits = try matrices.toOwnedSlice(a),
        .monotonicity_violations = try violations.toOwnedSlice(a),
        .error_count = err_count,
        .warning_count = warn_count,
    };
}

/// Encodes an AuditReport as indented JSON.
pub fn encodeJsonAlloc(a: Allocator, rep: AuditReport) ![]u8 {
    return std.json.Stringify.valueAlloc(a, rep, .{ .whitespace = .indent_2 });
}

/// Renders a crisp terminal summary of weight/GGUF audit findings.
pub fn renderSummary(w: *std.Io.Writer, rep: AuditReport) !void {
    try w.print("TensorFold Weight & GGUF Audit ({s})\n", .{rep.mode});
    for (rep.files) |f| {
        const tag = if (f.issues.len == 0) "PASS" else "FAIL";
        try w.print("  [{s}] {s} ({s}, {d} tensors, ", .{ tag, f.path, f.format, f.tensor_count });
        try w.print("{d:.2} avg bpw)\n", .{f.avg_bpw});
        for (f.issues) |iss| try w.print("         ERROR: {s}\n", .{iss});
        for (f.warnings) |wrn| try w.print("         WARN:  {s}\n", .{wrn});
    }
    for (rep.matrix_audits) |m| {
        const tag = if (m.passed) "PASS" else "FAIL";
        try w.print("  [{s}] {s} ({s}, {d}x{d}, {s}): ", .{
            tag,
            m.tensor,
            @tagName(m.role),
            m.rows,
            m.cols,
            @tagName(m.dtype),
        });
        try w.print("norm_z={d:.2} (out={d}, row={d}) ", .{ m.max_norm_z, m.norm_outliers, m.worst_norm_row });
        try w.print("cos_z={d:.2} (out={d}, row={d}) ", .{ m.max_cos_z, m.cos_outliers, m.worst_cos_row });
        try w.print("nonfin={d} zero={d}\n", .{ m.non_finite_rows, m.zero_rows });
    }
    for (rep.monotonicity_violations) |v| {
        try w.print("  [FAIL] monotonicity demotion on {s}: ", .{v.tensor});
        try w.print("{s} ({s}, {d:.2} bpw) -> ", .{ v.lower_file, v.lower_type, v.lower_bpw });
        try w.print("{s} ({s}, {d:.2} bpw)\n", .{ v.higher_file, v.higher_type, v.higher_bpw });
    }
    try w.print("Verdict: {s} ({d} error(s), {d} warning(s))\n", .{ rep.verdict, rep.error_count, rep.warning_count });
}

/// Runs `--audit-weights` or `--audit-gguf` and writes either JSON or human summary.
pub fn runCli(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    is_gguf: bool,
    paths: []const []const u8,
    max_z: f64,
    as_json: bool,
) !u8 {
    const rep = if (is_gguf)
        try auditGguf(a, io, paths, max_z)
    else
        try auditWeights(a, io, paths[0], max_z);
    if (as_json) {
        const encoded = try encodeJsonAlloc(a, rep);
        try out.print("{s}\n", .{encoded});
    } else {
        try renderSummary(out, rep);
    }
    return if (std.mem.eql(u8, rep.verdict, "PASS")) 0 else 1;
}
