//! FITQ 1.0 reader: valid file of every kind, one malformed variant per SPEC §3.4 refusal rule, and header-only.

const std = @import("std");
const fitq = @import("fitq.zig");
const fixture = @import("fitq_fixture.zig");
const decode = @import("fitq_decode.zig");
const codes = @import("fitq_codes.zig");

fn tmpPath(buf: []u8, tmp: anytype, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

test "FITQ 1.0 reader: valid file of every kind opens and decodes as SPEC §5 says" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "all.fitq", .data = try f.image(.{}) });
    var buf: [128]u8 = undefined;
    var why: fitq.Why = .{};
    var file = fitq.File.open(std.testing.allocator, io, try tmpPath(&buf, tmp, "all.fitq"), .{ .why = &why }) catch |err| {
        std.debug.print("refused: {s}\n", .{why.text()});
        return err;
    };
    defer file.close(io);
    try std.testing.expectEqual(@as(usize, 13), file.records().len);
    try std.testing.expectEqualStrings("m.plain8", file.records()[0].name);

    const t3 = file.record("m.t3").?;
    try std.testing.expectEqual(fitq.Kind.@"packed", t3.kind);
    try std.testing.expectEqual(fitq.Code.t3, t3.code.?);
    try std.testing.expectEqual(@as(f32, 0.02089974470436573), t3.unit32());
    try std.testing.expectEqual(@as(usize, 32), t3.rot_in);
    try std.testing.expectEqualStrings("s.in32", t3.sign_in.?);
    try std.testing.expectEqual(@as(usize, 2 * 2 * 24 * 4), t3.parts.streams.len);
    try std.testing.expectEqual(@as(usize, 4), t3.parts.out_signs.len);
    var q: [32 * 32]u8 = undefined;
    var w: [32 * 32]f32 = undefined;
    decode.rows(t3, 0, 32, &q, &w);
    var tile: [256]u8 = undefined;
    codes.decodeRing(.t3, t3.parts.streams[0 .. 24 * 4], &tile);
    try std.testing.expectEqualSlices(u8, tile[0..16], q[0..16]);
    try std.testing.expectEqualSlices(u8, tile[16..32], q[32..48]);
    codes.decodeRing(.t3, t3.parts.streams[24 * 4 .. 48 * 4], &tile);
    try std.testing.expectEqualSlices(u8, tile[0..16], q[16..32]);
    const s0 = codes.f16ToF32(std.mem.readInt(u16, t3.parts.s_row[0..2], .little));
    try std.testing.expectEqual(((@as(f32, @floatFromInt(q[5])) - 126.35546875) * t3.unit32()) * s0, w[5]);

    const x = file.record("x.bf16").?;
    const t = x.tensor().?;
    try std.testing.expect(t.is(.bf16, &.{ 2, 3 }));
    try std.testing.expectEqualSlices(u8, f.part("x.bf16", "data"), t.bytes);
    const scalar = file.record("x.scalar").?.tensor().?;
    try std.testing.expectEqual(@as(u8, 0), scalar.rank);
    try std.testing.expectEqual(@as(usize, 1), scalar.numel());
    try std.testing.expect(file.record("m.t3").?.tensor() == null);
    try std.testing.expectEqual(fitq.Kind.signs, file.record("s.odd").?.kind);
    try std.testing.expectEqual(@as(usize, 16), file.record("s.odd").?.block);

    const e = file.record("t.int8row").?;
    var q8: [60]u8 = undefined;
    var w8: [60]f32 = undefined;
    decode.rows(e, 0, 3, &q8, &w8);
    const se0 = codes.f16ToF32(std.mem.readInt(u16, e.parts.scale[0..2], .little));
    try std.testing.expectEqual(@as(u8, 0), e.parts.u8[0]);
    try std.testing.expectEqual(se0 * -128.0, w8[0]);
    try std.testing.expectEqual(se0 * 127.0, w8[1]);
    const se = codes.f16ToF32(std.mem.readInt(u16, e.parts.scale[2..4], .little));
    try std.testing.expectEqual(se * (@as(f32, @floatFromInt(e.parts.u8[25])) - 128.0), w8[25]);

    const p4 = file.record("t.prow4").?;
    try std.testing.expectEqual(fitq.Kind.packedrow, p4.kind);
    try std.testing.expectEqual(fitq.Code.t4, p4.code.?);
    var qp: [2 * 288]u8 = undefined;
    var wp: [2 * 288]f32 = undefined;
    decode.rows(p4, 0, 2, &qp, &wp);
    const rb4 = 4 * codes.rowWords(.t4, 288);
    var tail: [32]u8 = undefined;
    codes.decodeRing(.t4, p4.parts.streams[rb4 + 128 ..][0..16], &tail);
    try std.testing.expectEqualSlices(u8, &tail, qp[288 + 256 ..][0..32]);

    var hdr = try fitq.Header.read(std.testing.allocator, io, try tmpPath(&buf, tmp, "all.fitq"), &why);
    defer hdr.deinit();
    try std.testing.expectEqualSlices(u8, &file.weights_sha256, &hdr.weights_sha256);
    try std.testing.expectEqual(file.records().len, hdr.index().records.len);
}

/// H_b[i, j] = (-1)^popcount(i & j) / sqrt(b): the dense rotation of SPEC §7.1.
fn dense(n: usize, b: usize, signs: []const u8, out: []f64) void {
    @memset(out, 0);
    const root = @sqrt(@as(f64, @floatFromInt(b)));
    for (0..n) |i| for (0..n) |j| {
        if (i / b != j / b) continue;
        const v: f64 = if (@popCount((i % b) & (j % b)) % 2 == 0) 1.0 / root else -1.0 / root;
        out[i * n + j] = if (codes.signBit(signs, j) == 1) -v else v;
    };
}

test "FITQ 1.0 reader: original basis undoes both rotations (W = diag(s_out) had_out W~ had_in diag(s_in))" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "all.fitq", .data = try f.image(.{}) });
    var buf: [128]u8 = undefined;
    var file = try fitq.File.open(std.testing.allocator, io, try tmpPath(&buf, tmp, "all.fitq"), .{});
    defer file.close(io);
    const r = file.record("m.plain8").?;
    const n = 32;
    var q: [n * n]u8 = undefined;
    var wt: [n * n]f32 = undefined;
    decode.rows(r, 0, n, &q, &wt);
    var orig: [n * n]f32 = undefined;
    var scratch: [n * n]f64 = undefined;
    const sin = file.record("s.in32").?.parts.bits;
    decode.original(r, sin, 0, n, &wt, &orig, &scratch);
    var u: [n * n]f64 = undefined;
    var v: [n * n]f64 = undefined;
    dense(n, r.rot_in, sin, &u);
    dense(n, r.rot_out, r.parts.out_signs, &v);
    for (0..n) |i| for (0..n) |j| {
        var s: f64 = 0;
        for (0..n) |p| for (0..n) |c| {
            s += v[p * n + i] * wt[p * n + c] * u[c * n + j];
        };
        try std.testing.expectApproxEqAbs(s, orig[i * n + j], 1e-5);
    };
}

const Case = struct {
    name: []const u8,
    err: anyerror,
    field: []const u8,
    tamper: fixture.Tamper = .{},
    edit: ?*const fn (*fixture.Fixture) anyerror!void = null,
};

fn setUnit(f: *fixture.Fixture) !void {
    try f.set("m.t3", "unit", "0.1");
}
fn setUnitZero(f: *fixture.Fixture) !void {
    try f.set("m.t4", "unit", "0.0");
}
fn setCentre(f: *fixture.Fixture) !void {
    try f.set("m.t3", "centre", "126.8");
}
fn setCentreInt(f: *fixture.Fixture) !void {
    try f.set("m.t4", "centre", "28");
}
fn setL(f: *fixture.Fixture) !void {
    try f.set("m.t3", "L", "24");
}
fn packedRowWidth16(f: *fixture.Fixture) !void {
    try f.set("t.prow", "shape", "[2,272]");
}
fn dropKeyE(f: *fixture.Fixture) !void {
    f.drop("m.plain8", "rot_out");
}
fn badShape(f: *fixture.Fixture) !void {
    try f.set("m.t2", "shape", "[16,24]");
}
fn rankSix(f: *fixture.Fixture) !void {
    try f.set("x.i64", "shape", "[1,1,1,1,1,2]");
}
fn emptyExact(f: *fixture.Fixture) !void {
    try f.set("x.i64", "shape", "[0]");
}
fn hugeMatrixDim(f: *fixture.Fixture) !void {
    // 2^64 - 16: passes multiple-of-16 checks and would overflow signs4 if unchecked.
    try f.set("m.t2", "shape", "[18446744073709551600,16]");
}
fn hugeExactProduct(f: *fixture.Fixture) !void {
    // 2^62 * 4 = 2^64: would overflow exact element count if unchecked.
    try f.set("x.i64", "shape", "[4611686018427387904,4]");
}
fn overflowExactProduct(f: *fixture.Fixture) !void {
    // Each dimension is at max_dim (2^40), but their product (2^80) overflows u64.
    try f.set("x.i64", "shape", "[1099511627776,1099511627776]");
}
fn overflowPackedTiles(f: *fixture.Fixture) !void {
    // Each dimension is <= max_dim (2^36) and a multiple of 16, but tile count (2^64) overflows u64.
    try f.set("m.t2", "shape", "[68719476736,68719476736]");
}
fn rotIn(f: *fixture.Fixture) !void {
    try f.set("m.t2", "rot_in", "3");
}
fn rotOut(f: *fixture.Fixture) !void {
    try f.set("m.t2", "rot_out", "32");
}
fn signInNull(f: *fixture.Fixture) !void {
    try f.set("m.plain8", "sign_in", "null");
}
fn signInMissing(f: *fixture.Fixture) !void {
    try f.set("m.plain8", "sign_in", "\"s.none\"");
}
fn signInBlock(f: *fixture.Fixture) !void {
    try f.set("m.plain8", "rot_in", "16");
}
fn signInNotSigns(f: *fixture.Fixture) !void {
    try f.set("m.plain8", "sign_in", "\"x.bool\"");
}
fn signInWithRot1(f: *fixture.Fixture) !void {
    try f.set("m.t2", "sign_in", "\"s.in32\"");
}
fn signsN(f: *fixture.Fixture) !void {
    try f.set("s.odd", "n", "47");
}
fn signsBlock(f: *fixture.Fixture) !void {
    try f.set("s.odd", "block", "32");
}
fn layerType(f: *fixture.Fixture) !void {
    try f.set("x.i64", "layer", "1.0");
}
fn roleType(f: *fixture.Fixture) !void {
    try f.set("x.i64", "role", "3");
}
fn nType(f: *fixture.Fixture) !void {
    try f.set("s.odd", "n", "48.0");
}
fn signInType(f: *fixture.Fixture) !void {
    try f.set("m.plain8", "sign_in", "7");
}
fn missingPart(f: *fixture.Fixture) !void {
    _ = f.tensor("m.t4").parts.orderedRemove(0);
}
fn partSize(f: *fixture.Fixture) !void {
    const p = &f.tensor("x.i64").parts.items[0];
    p.bytes = p.bytes[0..8];
}
fn zeroScale(f: *fixture.Fixture) !void {
    @memset(f.part("m.t2", "s_row")[6..8], 0);
}
fn infScale(f: *fixture.Fixture) !void {
    std.mem.writeInt(u16, f.part("t.prow", "scale")[0..2], 0xFC00, .little);
}
fn signBits(f: *fixture.Fixture) !void {
    f.part("s.odd", "bits")[7] = 0x80;
}
fn outSignBits(f: *fixture.Fixture) !void {
    f.part("m.t4", "out_signs")[3] = 1;
}
fn boolTwo(f: *fixture.Fixture) !void {
    f.part("x.bool", "data")[2] = 2;
}
fn noTensors(f: *fixture.Fixture) !void {
    f.tensors.clearRetainingCapacity();
}
fn addLegacySizes(f: *fixture.Fixture) !void {
    try f.meta.append(f.a, .{ .key = "sizes", .text = "{}" });
}
fn nonZeroPadBit(f: *fixture.Fixture) !void {
    const buf = try fixture.fill(f.a, 4 * codes.rowWords(.t2p5, 32), 99);
    codes.clearRowPadBits(.t2p5, buf, 32);
    // t2p5 d=32 has 32/4*10 = 80 bits in 3 u32 words -> low 16 bits of word 2 are pad bits.
    buf[buf.len - 4] |= 0x01;
    try f.add("t.pad", "packedrow", &.{ 1, 32 }, &.{
        .{ .key = "code", .text = "\"t2p5\"" },            .{ .key = "effort", .text = "\"1x\"" },
        .{ .key = "unit", .text = "0.02089974470436573" }, .{ .key = "centre", .text = "126.35546875" },
        .{ .key = "L", .text = "32" },                     .{ .key = "kS", .text = "10" },
        .{ .key = "V", .text = "4" },
    }, &.{ .{ .name = "scale", .bytes = try fixture.scales(f.a, 1) }, .{ .name = "streams", .bytes = buf } });
}
fn nonZeroSplitPadBit(f: *fixture.Fixture) !void {
    const buf = try fixture.fill(f.a, 4 * codes.rowWords(.t3p5, 32), 100);
    codes.clearRowPadBits(.t3p5, buf, 32);
    // t3p5 d=32 has 8*6 = 48 coarse bits in 2 u32 words -> low 16 bits of word 1 are coarse pad bits.
    buf[4] |= 0x01;
    try f.add("t.pad35", "packedrow", &.{ 1, 32 }, &.{
        .{ .key = "code", .text = "\"t3p5\"" },            .{ .key = "effort", .text = "\"1x\"" },
        .{ .key = "unit", .text = "0.14546477794647217" }, .{ .key = "centre", .text = "21.0" },
        .{ .key = "L", .text = "24" },                     .{ .key = "kS", .text = "14" },
        .{ .key = "V", .text = "4" },
    }, &.{ .{ .name = "scale", .bytes = try fixture.scales(f.a, 1) }, .{ .name = "streams", .bytes = buf } });
}

const cases = [_]Case{
    .{ .name = "magic", .err = error.BadMagic, .field = "magic", .tamper = .{ .magic = "XFMT" } },
    .{ .name = "container version", .err = error.BadContainerVersion, .field = "container version", .tamper = .{ .container_version = 2 } },
    .{ .name = "header past the file", .err = error.BadHeaderLength, .field = "header length", .tamper = .{ .h_delta = 1 << 40 } },
    .{ .name = "header length not 64-aligned", .err = error.BadHeaderLength, .field = "header length", .tamper = .{ .h_delta = -1 } },
    .{ .name = "padding not minimal", .err = error.BadHeaderPadding, .field = "header padding", .tamper = .{ .pad_extra = 1 } },
    .{ .name = "whitespace", .err = error.HeaderNotCanonical, .field = "header", .tamper = .{ .edit = .{ .from = "\"format\":", .to = "\"format\": " } } },
    .{ .name = "real spelling", .err = error.HeaderNotCanonical, .field = "header", .tamper = .{ .edit = .{ .from = "\"centre\":126.35546875", .to = "\"centre\":1.2635546875e2" } } },
    .{ .name = "keys out of order", .err = error.HeaderNotCanonical, .field = "header", .tamper = .{ .edit = .{ .from = "\"kind\":\"exact\",\"layer\":-1", .to = "\"layer\":-1,\"kind\":\"exact\"" } } },
    .{ .name = "duplicate key", .err = error.DuplicateKey, .field = "duplicate key", .tamper = .{ .edit = .{ .from = "\"layer\":-1", .to = "\"layer\":-1,\"layer\":-1" } } },
    .{ .name = "top-level key", .err = error.BadTopLevel, .field = "header keys", .tamper = .{ .edit = .{ .from = "{\"format\"", .to = "{\"extra\":1,\"format\"" } } },
    .{ .name = "format", .err = error.BadFormatName, .field = "format", .tamper = .{ .format = "FITX" } },
    .{ .name = "version", .err = error.BadVersion, .field = "version", .tamper = .{ .edit = .{ .from = "\"version\":1}", .to = "\"version\":2}" } } },
    .{ .name = "empty tensors", .err = error.EmptyTensors, .field = "tensors", .edit = noTensors },
    .{ .name = "meta.names missing", .err = error.BadNames, .field = "meta.names", .tamper = .{ .drop_meta = "names", .resign = true } },
    .{ .name = "meta.names not object", .err = error.BadNames, .field = "meta.names", .tamper = .{ .meta_override = .{ .key = "names", .text = "[]" }, .resign = true } },
    .{ .name = "meta.names missing key", .err = error.BadNames, .field = "meta.names", .tamper = .{ .meta_override = .{ .key = "names", .text = "{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\"}" }, .resign = true } },
    .{ .name = "meta.names empty string", .err = error.BadNames, .field = "meta.names.layers", .tamper = .{ .meta_override = .{ .key = "names", .text = "{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"\"}" }, .resign = true } },
    .{ .name = "meta.names extra key", .err = error.BadNames, .field = "meta.names", .tamper = .{ .meta_override = .{ .key = "names", .text = "{\"embedding\":\"e\",\"experts\":\"x\",\"extra\":\"z\",\"head\":\"h\",\"layers\":\"l\"}" }, .resign = true } },
    .{ .name = "packedrow width not multiple of 32", .err = error.BadShape, .field = "tensors['t.prow'].shape", .edit = packedRowWidth16 },
    .{ .name = "key missing", .err = error.BadRecordKeys, .field = "tensors['m.plain8']: key rot_out missing", .edit = dropKeyE },
    .{ .name = "matrix shape", .err = error.BadShape, .field = "tensors['m.t2'].shape", .edit = badShape },
    .{ .name = "rank above five", .err = error.UnsupportedRank, .field = "tensors['x.i64'].shape", .edit = rankSix },
    .{ .name = "exact without elements", .err = error.BadShape, .field = "tensors['x.i64'].shape", .edit = emptyExact },
    .{ .name = "matrix dimension 2^64-16", .err = error.BadShape, .field = "tensors['m.t2'].shape", .edit = hugeMatrixDim },
    .{ .name = "exact shape 2^62 x 4", .err = error.BadShape, .field = "tensors['x.i64'].shape", .edit = hugeExactProduct },
    .{ .name = "exact shape product overflow within dim cap", .err = error.BadShape, .field = "tensors['x.i64'].shape", .edit = overflowExactProduct },
    .{ .name = "packed tile count overflow within dim cap", .err = error.BadShape, .field = "tensors['m.t2'].shape", .edit = overflowPackedTiles },
    .{ .name = "rot_in", .err = error.BadRotation, .field = "tensors['m.t2'].rot_in", .edit = rotIn },
    .{ .name = "rot_out", .err = error.BadRotation, .field = "tensors['m.t2'].rot_out", .edit = rotOut },
    .{ .name = "sign_in null with rot_in > 1", .err = error.BadSignIn, .field = "tensors['m.plain8'].sign_in", .edit = signInNull },
    .{ .name = "sign_in with rot_in 1", .err = error.BadSignIn, .field = "tensors['m.t2'].sign_in", .edit = signInWithRot1 },
    .{ .name = "sign_in names nothing", .err = error.BadSignIn, .field = "tensors['m.plain8'].sign_in", .edit = signInMissing },
    .{ .name = "sign_in names no signs", .err = error.BadSignIn, .field = "tensors['m.plain8'].sign_in", .edit = signInNotSigns },
    .{ .name = "sign_in block", .err = error.BadSignIn, .field = "tensors['m.plain8'].sign_in", .edit = signInBlock },
    .{ .name = "signs n", .err = error.BadSigns, .field = "tensors['s.odd'].n", .edit = signsN },
    .{ .name = "signs block", .err = error.BadSigns, .field = "tensors['s.odd'].block", .edit = signsBlock },
    .{ .name = "centre", .err = error.BadCodeConstant, .field = "tensors['m.t3'].centre", .edit = setCentre },
    .{ .name = "L", .err = error.BadCodeConstant, .field = "tensors['m.t3'].L", .edit = setL },
    .{ .name = "unit not fp32", .err = error.BadUnit, .field = "tensors['m.t3'].unit", .edit = setUnit },
    .{ .name = "unit zero", .err = error.BadUnit, .field = "tensors['m.t4'].unit", .edit = setUnitZero },
    .{ .name = "centre an integer", .err = error.BadFieldType, .field = "tensors['m.t4'].centre", .edit = setCentreInt },
    .{ .name = "layer a real", .err = error.BadFieldType, .field = "tensors['x.i64'].layer", .edit = layerType },
    .{ .name = "role a number", .err = error.BadFieldType, .field = "tensors['x.i64'].role", .edit = roleType },
    .{ .name = "n a real", .err = error.BadFieldType, .field = "tensors['s.odd'].n", .edit = nType },
    .{ .name = "sign_in a number", .err = error.BadFieldType, .field = "tensors['m.plain8'].sign_in", .edit = signInType },
    .{ .name = "part missing", .err = error.BadParts, .field = "tensors['m.t4'].parts", .edit = missingPart },
    .{ .name = "part size", .err = error.BadPartSize, .field = "tensors['x.i64'].parts['data']", .edit = partSize },
    .{ .name = "part misplaced", .err = error.BadLayout, .field = "tensors['m.plain8'].parts['out_signs']", .tamper = .{ .edit = .{ .from = "\"out_signs\":[0,4]", .to = "\"out_signs\":[64,4]" } } },
    .{ .name = "part out of the file", .err = error.BadLayout, .field = "tensors['x.scalar'].parts['data']", .tamper = .{ .truncate = 1 } },
    .{ .name = "uppercase tensor hash", .err = error.BadTensorHashes, .field = "meta.tensor_sha256['m.plain8']", .tamper = .{ .upper_hash = true } },
    .{ .name = "gap byte", .err = error.NonZeroGap, .field = "non-zero gap", .tamper = .{ .gap_byte = true } },
    .{ .name = "trailing bytes", .err = error.TrailingBytes, .field = "file size", .tamper = .{ .trailing = 1 } },
    .{ .name = "integrity key missing", .err = error.MissingIntegrity, .field = "meta.signature", .tamper = .{ .drop_meta = "signature" } },
    .{ .name = "weights_sha256 missing", .err = error.MissingIntegrity, .field = "meta.weights_sha256", .tamper = .{ .drop_meta = "weights_sha256", .resign = true } },
    .{ .name = "weights_sha256 mismatch", .err = error.WeightsMismatch, .field = "meta.weights_sha256", .tamper = .{ .meta_override = .{ .key = "weights_sha256", .text = "\"0000000000000000000000000000000000000000000000000000000000000000\"" }, .resign = true } },
    .{ .name = "legacy meta.sizes refused", .err = error.BadSizes, .field = "meta.sizes", .edit = addLegacySizes },
    .{ .name = "tensor hash form", .err = error.BadTensorHashes, .field = "meta.tensor_sha256", .tamper = .{ .meta_override = .{ .key = "tensor_sha256", .text = "{}" } } },
    .{ .name = "signature", .err = error.SignatureMismatch, .field = "meta.signature", .tamper = .{ .meta_override = .{ .key = "partial", .text = "true" } } },
    .{ .name = "tensor hash", .err = error.TensorHashMismatch, .field = "meta.tensor_sha256['m.t3']", .tamper = .{ .flip = .{ "m.t3", "streams", 9 } } },
    .{ .name = "row scale zero", .err = error.BadRowScale, .field = "tensors['m.t2'].parts['s_row']", .edit = zeroScale },
    .{ .name = "row scale infinite", .err = error.BadRowScale, .field = "tensors['t.prow'].parts['scale']", .edit = infScale },
    .{ .name = "unused sign bits", .err = error.BadSignBits, .field = "tensors['s.odd'].parts['bits']", .edit = signBits },
    .{ .name = "unused out_signs bits", .err = error.BadSignBits, .field = "tensors['m.t4'].parts['out_signs']", .edit = outSignBits },
    .{ .name = "BOOL byte 2", .err = error.BadBool, .field = "tensors['x.bool'].parts['data']", .edit = boolTwo },
    .{ .name = "packedrow non-zero pad bit", .err = error.BadPadBits, .field = "tensors['t.pad'].parts['streams']", .edit = nonZeroPadBit },
    .{ .name = "packedrow split non-zero coarse pad bit", .err = error.BadPadBits, .field = "tensors['t.pad35'].parts['streams']", .edit = nonZeroSplitPadBit },
};

test "FITQ 1.0 reader: one malformed variant per refusal rule, each refused naming its field" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const path = try tmpPath(&buf, tmp, "bad.fitq");
    var failed: usize = 0;
    for (cases) |c| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        var f = try fixture.standard(arena.allocator());
        if (c.edit) |e| try e(&f);
        try tmp.dir.writeFile(io, .{ .sub_path = "bad.fitq", .data = try f.image(c.tamper) });
        var why: fitq.Why = .{};
        if (fitq.File.open(std.testing.allocator, io, path, .{ .why = &why })) |opened| {
            var file = opened;
            file.close(io);
            std.debug.print("case '{s}' opened\n", .{c.name});
            failed += 1;
        } else |err| if (err != c.err or std.mem.indexOf(u8, why.text(), c.field) == null) {
            std.debug.print("case '{s}': {t} '{s}', expected {t} naming '{s}'\n", .{ c.name, err, why.text(), c.err, c.field });
            failed += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

test "FITQ 1.0 reader: retired packed4row kind is rejected (every=true and when looked up)" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try f.set("t.prow4", "kind", "\"packed4row\"");
    try tmp.dir.writeFile(io, .{ .sub_path = "p4.fitq", .data = try f.image(.{}) });
    var buf: [128]u8 = undefined;
    const path = try tmpPath(&buf, tmp, "p4.fitq");
    var why: fitq.Why = .{};
    try std.testing.expectError(error.UnknownKind, fitq.File.open(std.testing.allocator, io, path, .{ .why = &why, .every = true }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "tensors['t.prow4'].kind") != null);
    var file = try fitq.File.open(std.testing.allocator, io, path, .{});
    defer file.close(io);
    try std.testing.expectError(error.UnknownKind, file.index.lookup("t.prow4", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "tensors['t.prow4'].kind") != null);
}

test "FITQ 1.0 reader: multi-threaded payload check passes valid files and refuses corruption" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.fitq", .data = try f.image(.{}) });
    var buf: [128]u8 = undefined;
    var file = try fitq.File.open(std.testing.allocator, io, try tmpPath(&buf, tmp, "m.fitq"), .{ .threads = 16 });
    file.close(io);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.fitq", .data = try f.image(.{ .flip = .{ "m.t3", "streams", 9 } }) });
    var why: fitq.Why = .{};
    try std.testing.expectError(error.TensorHashMismatch, fitq.File.open(std.testing.allocator, io, try tmpPath(&buf, tmp, "bad.fitq"), .{ .threads = 16, .why = &why }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "meta.tensor_sha256['m.t3']") != null);
}

test "FITQ reader: expectedParts returns null on hostile dimension overflows" {
    var out: [3]fitq.PartRef = undefined;
    const huge_signs: fitq.Record = .{
        .name = "s.huge",
        .kind = .signs,
        .layer = -1,
        .role = "test",
        .rank = 1,
        .shape = .{ std.math.maxInt(usize) - 15, 1, 1, 1, 1 },
    };
    try std.testing.expect(fitq.expectedParts(&huge_signs, &out) == null);

    const huge_packed: fitq.Record = .{
        .name = "m.huge",
        .kind = .@"packed",
        .layer = -1,
        .role = "test",
        .rank = 2,
        .shape = .{ @as(usize, 1) << 36, @as(usize, 1) << 36, 1, 1, 1 },
        .code = .t2,
    };
    try std.testing.expect(fitq.expectedParts(&huge_packed, &out) == null);

    const huge_exact: fitq.Record = .{
        .name = "x.huge",
        .kind = .exact,
        .layer = -1,
        .role = "test",
        .rank = 2,
        .shape = .{ @as(usize, 1) << 62, 4, 1, 1, 1 },
        .dtype = .i64,
    };
    try std.testing.expect(fitq.expectedParts(&huge_exact, &out) == null);
}
