//! Manifest-only `utq.v1` summary for `tensorfold info` without opening weight shards.

const std = @import("std");
const core = @import("core");
const utq = core.utq;

fn writeList(out: *std.Io.Writer, items: []const []const u8) !void {
    if (items.len == 0) {
        try out.writeAll("none");
        return;
    }
    for (items, 0..) |item, i| {
        if (i != 0) try out.writeAll(", ");
        try out.writeAll(item);
    }
}

/// Reports a `utq.v1` directory's declared manifest metadata; returns null for non-UTQ folders.
pub fn report(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, model: []const u8, dir: []const u8) !?u8 {
    if (!(try utq.manifest_info.hasManifest(a, io, dir))) return null;
    var mi = utq.manifest_info.inspectManifest(a, io, dir) catch |err| {
        if (err == error.OutOfMemory) return err;
        try out.print("{s}: UTQ manifest refused: {s}\n", .{ model, @errorName(err) });
        return 1;
    };
    defer mi.deinit();

    try out.print("format: UTQ ({s})\n", .{mi.schema_version});
    try out.print("packaging: {s}\n", .{@tagName(mi.packaging_mode)});
    try out.print("min reader version: {d}\n", .{mi.min_reader_version});
    try out.writeAll("required features: ");
    try writeList(out, mi.required_features);
    try out.writeAll("\n");
    if (!mi.reader_version_supported) {
        try out.print("reader compatibility: unsupported (max supported reader version is {d})\n", .{utq.format.max_reader_version});
    } else if (mi.unsupported_features.len > 0) {
        try out.writeAll("unsupported features: ");
        try writeList(out, mi.unsupported_features);
        try out.writeAll("\n");
        try out.writeAll("reader compatibility: unsupported by CPU reader\n");
    } else {
        try out.writeAll("reader compatibility: supported by CPU reader\n");
    }
    if (mi.ple_embedding_dtype) |ple| try out.print("ple embedding dtype: {s}\n", .{ple});
    if (mi.encoder_tag) |tag| try out.print("encoder tag: {s}\n", .{tag});
    if (mi.repackaged_from) |src| try out.print("repackaged from: {s}\n", .{src});
    if (mi.has_plan) try out.writeAll("plan metadata: present\n");
    if (mi.pv_tuned) try out.writeAll("pv tuning: present\n");
    if (mi.declared_tensors > 0 or mi.declared_shards > 0) {
        try out.print("declared manifest entries: {d} tensors, {d} shards\n", .{ mi.declared_tensors, mi.declared_shards });
    }
    try out.writeAll("verification: manifest-only summary (weight files not opened; run utq-inspect dir to verify shards)\n");
    if (mi.cpu_supported and mi.packaging_mode == .complete) {
        try out.writeAll("serving: manifest-only (check model family and backend at serve time)\n");
    } else {
        try out.writeAll("serving: unsupported\n");
    }
    return 0;
}

test "info_utq reports valid manifests without shards, refuses unsafe paths, and keeps non-UTQ unchanged" {
    const info = @import("info.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const sha0 = "0000000000000000000000000000000000000000000000000000000000000000";

    // 1. Complete manifest with embedding + group-64 INT8/NF4 features and ZERO shard files present.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"is_complete\":true,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
                "\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
                "\"signs_dtype\":\"packed_1bit_u32\",\"ple_embedding_dtype\":\"nf4_gs64\"," ++
                "\"encoder_metadata\":{\"encoder_tag\":\"137edd42b440\"},\"repackaged_from\":\"src-pack\"," ++
                "\"required_features\":[\"lsb_ring\",\"embedding\",\"int8_gs64\",\"nf4_ple_gs64\",\"nf4_mtp_gs64\",\"rate_1p0\",\"rate_high\"]," ++
                "\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}},\"shard_sha256\":{\"s0.safetensors\":\"" ++ sha0 ++ "\"}}",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_plan.json", .data = "{}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "pv_tuning_manifest.json", .data = "{}" });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        const txt = out.written();
        try std.testing.expect(std.mem.indexOf(u8, txt, "format: UTQ (utq.v1)") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "packaging: complete") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "embedding") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "int8_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "nf4_ple_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "rate_1p0") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "rate_high") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "ple embedding dtype: nf4_gs64") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "encoder tag: 137edd42b440") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "repackaged from: src-pack") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "plan metadata: present") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "pv tuning: present") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "serving: manifest-only") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "supported by CPU reader") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "manifest-only summary") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "utq-inspect dir") != null);
    }

    // 2. Unsupported feature (`future_feature`) is flagged explicitly by name.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
                "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
                "\"required_features\":[\"lsb_ring\",\"future_feature\"]," ++
                "\"tensors\":{\"proj\":{\"shard\":\"s0.safetensors\"}}}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try info.run(a, io, &out.writer, null, null, dir));
        const txt = out.written();
        try std.testing.expect(std.mem.indexOf(u8, txt, "unsupported features: future_feature") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "unsupported by CPU reader") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "serving: unsupported") != null);
    }

    // 3. Path traversal in declared shard paths is refused (never reported as CPU-reader supported).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "utq_config.json",
            .data = "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
                "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
                "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
                "\"tensors\":{\"proj\":{\"shard\":\"../escape.safetensors\"}}}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ manifest refused: UnsafeShardPath") != null);
    }

    // 4. Malformed manifest fails cleanly with exit code 1.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = "{not-json" });
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 1), try info.run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ manifest refused: InvalidManifestJson") != null);
    }

    // 5. Unreadable or nonexistent non-UTQ directory falls through without claiming a UTQ manifest.
    {
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(?u8, null), try report(a, io, &out.writer, "missing", "/nonexistent-utq-probe-dir"));
        try std.testing.expectEqual(@as(usize, 0), out.written().len);
    }

    // 6. Ordinary non-UTQ directory keeps its existing output unchanged.
    {
        const hub = @import("hub.zig");
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        try tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen3_5\"}",
        });
        var out: std.Io.Writer.Allocating = .init(a);
        const code = try info.run(a, io, &out.writer, null, null, dir);
        if (hub.family("qwen3_5") != null) {
            try std.testing.expectEqual(@as(u8, 0), code);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "format: full precision") != null);
        } else {
            try std.testing.expectEqual(@as(u8, 1), code);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), "serves model_type qwen3_5") != null);
        }
        try std.testing.expect(std.mem.indexOf(u8, out.written(), "UTQ") == null);
    }
}
