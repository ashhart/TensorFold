//! A FITQ 1.0 or 2.0 model folder as a checkpoint: `exact` records are ordinary tensors, coded ones are in `fitq`.
const std = @import("std");
pub const format = @import("fitq.zig");
const fitq = format;
const Checkpoint = @import("checkpoint.zig").Checkpoint;

/// Opens a FITQ 2.0 (`fitq_manifest.json` + shards) or FITQ 1.0 (`model.fitq`) folder with full checks.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checkpoint {
    var why: fitq.Why = .{};
    if (try fitq.v2.isDir(io, dir)) {
        return fitq.v2.openCheckpoint(Checkpoint, gpa, io, dir, .{ .why = &why }) catch |e| {
            std.log.warn("{s}/{s}: {s}", .{ dir, fitq.v2.manifest_filename, why.text() });
            return e;
        };
    }
    const path = try std.fs.path.join(gpa, &.{ dir, fitq.folder.model_filename });
    defer gpa.free(path);
    var file = fitq.File.open(gpa, io, path, .{ .why = &why }) catch |e| {
        std.log.warn("{s}: {s}", .{ path, why.text() });
        return e;
    };
    errdefer file.close(io);
    var ck: Checkpoint = .{ .gpa = gpa, .io = io, .fitq = file.index };
    try ck.files.append(gpa, file.base);
    return ck;
}

test "FITQ checkpoint: exact records answer get, coded ones stay in the index, a flipped byte is refused" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    var f = try @import("fitq_fixture.zig").standard(arena.allocator());
    try tmp.dir.writeFile(t.io, .{ .sub_path = fitq.folder.model_filename, .data = try f.image(.{}) });
    {
        var ck = try open(t.allocator, t.io, dir);
        defer ck.close();
        const x = try ck.get("x.bf16");
        try t.expect(x.is(.bf16, &.{ 2, 3 }));
        try t.expectEqualSlices(u8, f.part("x.bf16", "data"), x.bytes);
        const packed_rows = ck.fitq.?.find("m.t4") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(u8, f.part("m.t4", "streams"), packed_rows.parts.streams);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = fitq.folder.model_filename, .data = try f.image(.{ .flip = .{ "x.bf16", "data", 0 } }) });
    if (open(t.allocator, t.io, dir)) |opened| {
        var ck = opened;
        ck.close();
        return error.TestExpectedError;
    } else |_| {}
}

test "FITQ 2.0 checkpoint: exact records answer get and coded records stay in the index" {
    const t = std.testing;
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const exact_bytes = [_]u8{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
    const streams_bytes: [32 * 4]u8 = @splat(0);
    var srow_bytes: [16 * 4]u8 = undefined;
    for (0..16) |i| std.mem.writeInt(u32, srow_bytes[4 * i ..][0..4], @bitCast(@as(f32, 0.5)), .little);
    const st_hdr =
        "{\"m.fq4.s_row\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[0,64]}," ++
        "\"m.fq4.streams\":{\"dtype\":\"U32\",\"shape\":[1,1,32],\"data_offsets\":[64,192]}," ++
        "\"x.bf16\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[192,200]}}";
    const doff = std.mem.alignForward(usize, 8 + st_hdr.len, 256);
    const shard = try a.alloc(u8, doff + 200);
    std.mem.writeInt(u64, shard[0..8], doff - 8, .little);
    @memcpy(shard[8..][0..st_hdr.len], st_hdr);
    @memset(shard[8 + st_hdr.len .. doff], ' ');
    @memcpy(shard[doff..][0..64], &srow_bytes);
    @memcpy(shard[doff + 64 ..][0..128], &streams_bytes);
    @memcpy(shard[doff + 192 ..][0..8], &exact_bytes);
    var sdig: [32]u8 = undefined;
    Sha256.hash(shard, &sdig, .{});
    var sh_hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&sh_hex, "{x}", .{sdig}) catch unreachable;
    var h_m = Sha256.init(.{});
    h_m.update(&srow_bytes);
    h_m.update(&streams_bytes);
    var hm_hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hm_hex, "{x}", .{h_m.finalResult()}) catch unreachable;
    var hx_dig: [32]u8 = undefined;
    Sha256.hash(&exact_bytes, &hx_dig, .{});
    var hx_hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hx_hex, "{x}", .{hx_dig}) catch unreachable;
    const tsha = try std.fmt.allocPrint(a, "{{\"m.fq4\":\"{s}\",\"x.bf16\":\"{s}\"}}", .{ hm_hex, hx_hex });
    const logical = try std.fmt.allocPrint(a, "{{\"tensor_sha256\":{s},\"tensors\":{{\"m.fq4\":{{\"code\":\"fq4\",\"effort\":\"default\",\"kind\":\"packed\",\"layer\":0,\"role\":\"core\",\"rot_in\":1,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":null,\"tile_order\":\"input_major\",\"unit\":\"3df62acf\"}},\"x.bf16\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[2,2]}}}}}}", .{tsha});
    var wdig: [32]u8 = undefined;
    Sha256.hash(logical, &wdig, .{});
    var w_hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&w_hex, "{x}", .{wdig}) catch unreachable;
    const z64 = "0000000000000000000000000000000000000000000000000000000000000000";
    const unsigned = try std.fmt.allocPrint(a, "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{{\"m.fq4\":{{\"code\":\"fq4\",\"effort\":\"default\",\"kind\":\"packed\",\"layer\":0,\"parts\":{{\"s_row\":\"m.fq4.s_row\",\"streams\":\"m.fq4.streams\"}},\"role\":\"core\",\"rot_in\":1,\"rot_out\":1,\"shape\":[16,16],\"shard\":0,\"sign_in\":null,\"tile_order\":\"input_major\",\"unit\":0.12019883841276169}},\"x.bf16\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"x.bf16\"}},\"role\":\"native\",\"shape\":[2,2],\"shard\":0}}}},\"tile_order\":\"input_major\",\"version\":2}}", .{ shard.len, doff, sh_hex, z64, tsha, w_hex });
    var sigd: [32]u8 = undefined;
    Sha256.hash(unsigned, &sigd, .{});
    var sig_hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&sig_hex, "{x}", .{sigd}) catch unreachable;
    const manifest = try a.dupe(u8, unsigned);
    const sig_at = std.mem.indexOf(u8, manifest, "\"signature\":\"" ++ z64 ++ "\"").? + "\"signature\":\"".len;
    @memcpy(manifest[sig_at..][0..64], &sig_hex);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = shard });
    try tmp.dir.writeFile(t.io, .{ .sub_path = fitq.v2.manifest_filename, .data = manifest });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"test_v2\",\"quantization_config\":{\"quant_method\":\"fitq\",\"manifest\":\"fitq_manifest.json\"}}" });
    var ck = try open(t.allocator, t.io, dir);
    defer ck.close();
    const x = try ck.get("x.bf16");
    try t.expect(x.is(.bf16, &.{ 2, 2 }));
    try t.expectEqualSlices(u8, &exact_bytes, x.bytes);
    const r = ck.fitq.?.find("m.fq4") orelse return error.TestUnexpectedResult;
    try t.expect(r.isFitq2() and r.code2 == .fq4 and r.s_row_f32 and r.input_major);
    try t.expectEqualSlices(u8, &streams_bytes, r.parts.streams);
}

test "FITQ 2.0 checkpoint: fitq.decode.rows and original match fitq2_codes on mixed16 plain8 and packed records" {
    const t = std.testing;
    const dir = "zig/tests/fixtures/fitq2_golden/mixed16";
    var ck = try open(t.allocator, t.io, dir);
    defer ck.close();
    const index = ck.fitq orelse return error.TestUnexpectedResult;
    try t.expect(index.isFitq2());
    var checked: usize = 0;
    for (index.records) |*r| {
        if (r.kind != .@"packed" and r.kind != .plain8) continue;
        const n = r.shape[0];
        const k = r.shape[1];
        const q = try t.allocator.alloc(u8, n * k);
        defer t.allocator.free(q);
        const w = try t.allocator.alloc(f32, n * k);
        defer t.allocator.free(w);
        const ref_rot = try t.allocator.alloc(f32, n * k);
        defer t.allocator.free(ref_rot);
        fitq.decode.rows(r, 0, n, q, w);
        const src = if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
        fitq.codes2.decodeMatrixRotated(r.code2, src, r.parts.s_row, n, k, r.unit32(), ref_rot);
        for (w, ref_rot) |got, want| try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        if (std.mem.eql(u8, r.name, "m.plain8")) try t.expectEqual(@as(f32, -32.0), w[0]);
        if (n >= 32) {
            const q2 = try t.allocator.alloc(u8, 16 * k);
            defer t.allocator.free(q2);
            const w2 = try t.allocator.alloc(f32, 16 * k);
            defer t.allocator.free(w2);
            fitq.decode.rows(r, 16, 32, q2, w2);
            for (w2, ref_rot[16 * k .. 32 * k]) |got, want| try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
        const si = if (r.sign_in) |sn| index.find(sn).?.parts.bits else &.{};
        const orig = try t.allocator.alloc(f32, n * k);
        defer t.allocator.free(orig);
        const ref_orig = try t.allocator.alloc(f32, n * k);
        defer t.allocator.free(ref_orig);
        const scratch = try t.allocator.alloc(f64, n * k);
        defer t.allocator.free(scratch);
        fitq.decode.original(r, si, 0, n, w, orig, scratch);
        fitq.codes2.decodeMatrixOriginal(r.code2, src, r.parts.s_row, si, r.parts.out_signs, n, k, r.rot_in, r.rot_out, r.unit32(), ref_orig, scratch);
        for (orig, ref_orig) |got, want| try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        checked += 1;
    }
    try t.expectEqual(@as(usize, 6), checked);
}
