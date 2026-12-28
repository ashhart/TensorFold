//! Host unit tests for Qwen4 Metal FITQ 2.0 folder detection, reader, record checks, sizing and budgeting.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const cfg = @import("config.zig");
const reader_mod = @import("reader.zig");
const v2r = @import("metal_fitq2_reader.zig");
const fixture = @import("metal_fitq_fixture.zig");
const ngram = @import("hybrid_ngram");
const t = std.testing;

const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";
const StPart = struct { logical: []const u8, st_name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 };
const RecSpec = struct {
    name: []const u8,
    kind: []const u8,
    layer: i64,
    role: []const u8,
    shape: []const usize,
    parts: []const StPart,
    dtype: ?[]const u8 = null,
    code: ?fq.Code2 = null,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    n: usize = 0,
    block: usize = 0,
};

fn fillDet(a: std.mem.Allocator, len: usize, seed: u32) ![]u8 {
    const out = try a.alloc(u8, len);
    var x: u32 = seed | 1;
    for (out) |*b| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        b.* = @truncate(x);
    }
    return out;
}

fn signBytes(a: std.mem.Allocator, n: usize, seed: u32) ![]u8 {
    const out = try fillDet(a, ((n + 31) / 32) * 4, seed);
    if (n % 32 != 0) {
        const tail = out[out.len - 4 ..][0..4];
        std.mem.writeInt(u32, tail, std.mem.readInt(u32, tail, .little) & ((@as(u32, 1) << @as(u5, @intCast(n % 32))) - 1), .little);
    }
    return out;
}

fn f32Scales(a: std.mem.Allocator, n: usize, seed: u32) ![]u8 {
    const out = try a.alloc(u8, n * 4);
    const vals = [_]f32{ 0.125, 0.25, 0.5, 0.75, 1.0, 1.5 };
    for (0..n) |i| std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(vals[(i + seed) % vals.len]), .little);
    return out;
}

fn shaHex(slices: []const []const u8) [64]u8 {
    var h = Sha256.init(.{});
    for (slices) |s| h.update(s);
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{h.finalResult()}) catch unreachable;
    return hex;
}

fn appendList(a: std.mem.Allocator, out: *std.ArrayList(u8), shape: []const usize) !void {
    try out.append(a, '[');
    for (shape, 0..) |d, i| {
        if (i > 0) try out.append(a, ',');
        try out.print(a, "{d}", .{d});
    }
    try out.append(a, ']');
}

fn writeRec(a: std.mem.Allocator, out: *std.ArrayList(u8), rec: RecSpec, full: bool) !void {
    try out.print(a, "\"{s}\":{{", .{rec.name});
    if (std.mem.eql(u8, rec.kind, "signs")) {
        try out.print(a, "\"block\":{d},\"kind\":\"signs\",\"layer\":{d},\"n\":{d}", .{ rec.block, rec.layer, rec.n });
    } else if (std.mem.eql(u8, rec.kind, "exact")) {
        try out.print(a, "\"dtype\":\"{s}\",\"kind\":\"exact\",\"layer\":{d}", .{ rec.dtype.?, rec.layer });
    } else if (std.mem.eql(u8, rec.kind, "plain8")) {
        try out.print(a, "\"kind\":\"plain8\",\"layer\":{d}", .{rec.layer});
    } else {
        const s = rec.code.?.spec();
        try out.print(a, "\"L\":{d},\"V\":{d},\"centre\":{d},\"code\":\"{s}\",\"effort\":\"default\",\"kS\":{d},\"kind\":\"packed\",\"layer\":{d}", .{ s.L, s.V, s.centre(), rec.code.?.name(), s.kS, rec.layer });
    }
    if (full) {
        try out.appendSlice(a, ",\"parts\":{");
        for (rec.parts, 0..) |p, i| {
            if (i > 0) try out.append(a, ',');
            try out.print(a, "\"{s}\":\"{s}\"", .{ p.logical, p.st_name });
        }
        try out.append(a, '}');
    }
    const is_mat = std.mem.eql(u8, rec.kind, "packed") or std.mem.eql(u8, rec.kind, "plain8");
    try out.print(a, ",\"role\":\"{s}\"", .{rec.role});
    if (is_mat) try out.print(a, ",\"rot_in\":{d},\"rot_out\":{d}", .{ rec.rot_in, rec.rot_out });
    try out.appendSlice(a, ",\"shape\":");
    try appendList(a, out, rec.shape);
    if (full) try out.appendSlice(a, ",\"shard\":0");
    if (is_mat) {
        if (rec.sign_in) |sn| try out.print(a, ",\"sign_in\":\"{s}\"", .{sn}) else try out.appendSlice(a, ",\"sign_in\":null");
    }
    if (rec.code) |cd| {
        const s = cd.spec();
        if (full)
            try out.print(a, ",\"tile_order\":\"input_major\",\"unit\":{d}", .{@as(f64, s.unit32())})
        else
            try out.print(a, ",\"tile_order\":\"input_major\",\"unit\":\"{x:0>8}\"", .{s.unit_bits});
    }
    try out.append(a, '}');
}

const SynthV2 = struct {
    a: std.mem.Allocator,
    recs: std.ArrayList(RecSpec) = .empty,

    fn addSigns(s: *SynthV2, name: []const u8, n: usize, block: usize, seed: u32) !void {
        const parts = try s.a.dupe(StPart, &.{.{ .logical = "bits", .st_name = try std.fmt.allocPrint(s.a, "{s}.bits", .{name}), .dtype = "U32", .shape = try s.a.dupe(usize, &.{(n + 31) / 32}), .data = try signBytes(s.a, n, seed) }});
        try s.recs.append(s.a, .{ .name = try s.a.dupe(u8, name), .kind = "signs", .layer = 0, .role = "signs", .shape = try s.a.dupe(usize, &.{n}), .parts = parts, .n = n, .block = block });
    }

    fn addExact(s: *SynthV2, name: []const u8, dt: []const u8, shape: []const usize, data: []const u8) !void {
        const sh = try s.a.dupe(usize, shape);
        const dn = try s.a.dupe(u8, name);
        const parts = try s.a.dupe(StPart, &.{.{ .logical = "data", .st_name = dn, .dtype = dt, .shape = sh, .data = data }});
        try s.recs.append(s.a, .{ .name = dn, .kind = "exact", .layer = -1, .role = "native", .shape = sh, .parts = parts, .dtype = dt });
    }

    fn addMatrix(s: *SynthV2, name: []const u8, code: ?fq.Code2, n: usize, k: usize, ri: usize, ro: usize, si: ?[]const u8, seed: u32) !void {
        var parts: std.ArrayList(StPart) = .empty;
        if (ro > 1) try parts.append(s.a, .{ .logical = "out_signs", .st_name = try std.fmt.allocPrint(s.a, "{s}.out_signs", .{name}), .dtype = "U32", .shape = try s.a.dupe(usize, &.{(n + 31) / 32}), .data = try signBytes(s.a, n, seed +% 31) });
        try parts.append(s.a, .{ .logical = "s_row", .st_name = try std.fmt.allocPrint(s.a, "{s}.s_row", .{name}), .dtype = "F32", .shape = try s.a.dupe(usize, &.{n}), .data = try f32Scales(s.a, n, seed +% 7) });
        if (code) |cd| {
            const w: usize = cd.spec().W;
            try parts.append(s.a, .{ .logical = "streams", .st_name = try std.fmt.allocPrint(s.a, "{s}.streams", .{name}), .dtype = "U32", .shape = try s.a.dupe(usize, &.{ k / 16, n / 16, w }), .data = try fillDet(s.a, (n / 16) * (k / 16) * w * 4, seed +% 13) });
        } else try parts.append(s.a, .{ .logical = "u8", .st_name = try std.fmt.allocPrint(s.a, "{s}.q", .{name}), .dtype = "U8", .shape = try s.a.dupe(usize, &.{ n, k }), .data = try fillDet(s.a, n * k, seed +% 19) });
        try s.recs.append(s.a, .{ .name = try s.a.dupe(u8, name), .kind = if (code != null) "packed" else "plain8", .layer = 0, .role = "core", .shape = try s.a.dupe(usize, &.{ n, k }), .parts = parts.items, .code = code, .rot_in = ri, .rot_out = ro, .sign_in = si });
    }

    fn writeSub(s: *SynthV2, io: std.Io, tmp: std.testing.TmpDir, root: []const u8, sub: []const u8, model_type: []const u8) ![]u8 {
        const a = s.a;
        try tmp.dir.createDirPath(io, sub);
        var dir = try tmp.dir.openDir(io, sub, .{});
        defer dir.close(io);
        std.mem.sort(RecSpec, s.recs.items, {}, struct {
            fn lt(_: void, x: RecSpec, y: RecSpec) bool {
                return std.mem.order(u8, x.name, y.name) == .lt;
            }
        }.lt);
        const cj = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"quantization_config\":{{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\",\"tile_order\":\"input_major\",\"version\":\"2.0-dev\"}}}}", .{model_type});
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cj });
        try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\"}" });
        var hdr: std.ArrayList(u8) = .empty;
        try hdr.append(a, '{');
        var off: usize = 0;
        var all_p: std.ArrayList(StPart) = .empty;
        for (s.recs.items) |rec| try all_p.appendSlice(a, rec.parts);
        for (all_p.items, 0..) |p, i| {
            if (i > 0) try hdr.append(a, ',');
            try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype });
            try appendList(a, &hdr, p.shape);
            try hdr.print(a, ",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
            off += p.data.len;
        }
        try hdr.append(a, '}');
        const data_off = std.mem.alignForward(usize, 8 + hdr.items.len, 256);
        const shard = try a.alloc(u8, data_off + off);
        std.mem.writeInt(u64, shard[0..8], data_off - 8, .little);
        @memcpy(shard[8..][0..hdr.items.len], hdr.items);
        @memset(shard[8 + hdr.items.len .. data_off], ' ');
        var cur = data_off;
        for (all_p.items) |p| {
            @memcpy(shard[cur..][0..p.data.len], p.data);
            cur += p.data.len;
        }
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });
        var tsha: std.ArrayList(u8) = .empty;
        var tensors: std.ArrayList(u8) = .empty;
        var logical: std.ArrayList(u8) = .empty;
        try tsha.append(a, '{');
        try tensors.append(a, '{');
        try logical.append(a, '{');
        for (s.recs.items, 0..) |rec, ri| {
            const sep: []const u8 = if (ri > 0) "," else "";
            try tsha.appendSlice(a, sep);
            try tensors.appendSlice(a, sep);
            try logical.appendSlice(a, sep);
            const slices = try a.alloc([]const u8, rec.parts.len);
            for (rec.parts, slices) |p, *dst| dst.* = p.data;
            try tsha.print(a, "\"{s}\":\"{s}\"", .{ rec.name, shaHex(slices) });
            try writeRec(a, &tensors, rec, true);
            try writeRec(a, &logical, rec, false);
        }
        try tsha.append(a, '}');
        try tensors.append(a, '}');
        try logical.append(a, '}');
        const w_in = try std.fmt.allocPrint(a, "{{\"tensor_sha256\":{s},\"tensors\":{s}}}", .{ tsha.items, logical.items });
        const unsigned = try std.fmt.allocPrint(a, "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.layers.\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}", .{ shard.len, data_off, shaHex(&.{shard}), zeros64, tsha.items, shaHex(&.{w_in}), tensors.items });
        const sig = shaHex(&.{unsigned});
        const at = std.mem.indexOf(u8, unsigned, "\"signature\":\"" ++ zeros64 ++ "\"") orelse return error.TestUnexpectedResult;
        @memcpy(unsigned[at + "\"signature\":\"".len ..][0..64], &sig);
        try dir.writeFile(io, .{ .sub_path = fq.v2.manifest_filename, .data = unsigned });
        return std.fs.path.join(a, &.{ root, sub });
    }
};

fn addI64(b: *SynthV2, name: []const u8, vals: []const i64) !void {
    const raw = try b.a.alloc(u8, vals.len * 8);
    for (vals, 0..) |v, i| std.mem.writeInt(i64, raw[8 * i ..][0..8], v, .little);
    try b.addExact(name, "I64", &.{vals.len}, raw);
}

fn addPleLayer(b: *SynthV2, c: *const cfg.Config, layer: usize, ordinal: usize, scaled_fp8: bool, bad_mult: bool) !void {
    const a = b.a;
    const pre = try std.fmt.allocPrint(a, "model.layers.{d}.ple.ple_embedding", .{layer});
    const mults = try a.alloc(i64, c.ngram);
    for (0..c.ngram) |i| mults[i] = try ngram.multiplier(c.seed, ordinal, i, c.vocab);
    if (bad_mult) mults[0] +%= 1;
    try addI64(b, try std.fmt.allocPrint(a, "{s}.layer_multipliers", .{pre}), mults);
    const heads = (c.ngram - 1) * c.ngram_heads;
    const sizes = try a.alloc(i64, heads);
    const offs = try a.alloc(i64, heads);
    var prime: u64 = c.ngram_vocab - 1;
    for (0..ordinal * heads) |_| prime = try ngram.nextPrime(prime);
    var off: i64 = 0;
    for (0..heads) |i| {
        prime = try ngram.nextPrime(prime);
        sizes[i] = @intCast(prime);
        offs[i] = off;
        off += @intCast(prime);
    }
    try addI64(b, try std.fmt.allocPrint(a, "{s}.ngram_heads_vocab_sizes", .{pre}), sizes);
    try addI64(b, try std.fmt.allocPrint(a, "{s}.ngram_heads_offsets", .{pre}), offs);
    const rows = try ngram.tableRows(c.ngram_vocab, heads, ordinal, c.ngram_divisor);
    const dim = c.ple_dim / heads;
    if (scaled_fp8) {
        const sr = rows / c.ngram_parts;
        const fp8 = try a.alloc(u8, sr * dim);
        @memset(fp8, 0x38);
        try b.addExact(try std.fmt.allocPrint(a, "{s}.ngram_embedding.shard_0.weight", .{pre}), "F8_E4M3", &.{ sr, dim }, fp8);
        var sc: [4]u8 = undefined;
        std.mem.writeInt(u32, &sc, @bitCast(@as(f32, 0.5)), .little);
        try b.addExact(try std.fmt.allocPrint(a, "{s}.ngram_embedding.weight_scale", .{pre}), "F32", &.{1}, try a.dupe(u8, &sc));
    } else {
        const bf16 = try a.alloc(u8, rows * dim * 2);
        @memset(bf16, 0);
        try b.addExact(try std.fmt.allocPrint(a, "{s}.ngram_embedding.weight", .{pre}), "BF16", &.{ rows, dim }, bf16);
    }
}

test "Qwen4 Metal FITQ2: marked detects FITQ 2.0 folders and refuses competing packed markers" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);

    // Nonexistent, empty, and FITQ 1.0-only dirs return false; non-regular manifest fails closed.
    try t.expect(!(try v2r.marked(io, try std.fs.path.join(a, &.{ root, "missing" }))));
    try t.expect(!(try v2r.marked(io, root)));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = "FITQ" });
    try t.expect(!(try v2r.marked(io, root)));
    try tmp.dir.deleteFile(io, "model.fitq");
    try tmp.dir.createDirPath(io, "nonreg/fitq_manifest.json");
    try t.expectError(error.NotRegularFile, v2r.marked(io, try std.fs.path.join(a, &.{ root, "nonreg" })));

    // Clean FITQ 2.0 folder (and bundled drafter.fitq) passes; competing packed markers fail closed.
    try tmp.dir.writeFile(io, .{ .sub_path = fq.v2.manifest_filename, .data = "{}" });
    try t.expect(try v2r.marked(io, root));
    try tmp.dir.writeFile(io, .{ .sub_path = "drafter.fitq", .data = "FITQ" });
    try t.expect(try v2r.marked(io, root));
    try tmp.dir.deleteFile(io, "drafter.fitq");

    try tmp.dir.createDirPath(io, "dense");
    for ([_][]const u8{
        "model.fitq",                  "weights.fitq",                  "moe_L00.tffp5",                "moe_L00.tffp6",
        "layer_00.tffpw",              "pw_v3_tables.bin",              "pw_v4_e8p_tables.bin",         "pw_v5_tables.bin",
        "model.gguf",                  "exl3-vocab.safetensors",        "exlr8-vocab.safetensors",      "exl3_config.json",
        "ngram_embedding.safetensors", "weights.npz",                   "mlx_config.json",              "mlx_model.safetensors",
        "mlx",                         "dense/exlr8-vocab.safetensors", "dense/exl3-vocab.safetensors",
    }) |m| {
        try tmp.dir.writeFile(io, .{ .sub_path = m, .data = "competing" });
        try t.expectError(error.AmbiguousFolder, v2r.marked(io, root));
        try tmp.dir.deleteFile(io, m);
    }
    try t.expect(try v2r.marked(io, root));
}

test "Qwen4 Metal FITQ2: openReader accepts BF16 and scaled FP8 PLE and fails closed on bad folders" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.denseConfig(a);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const embed_raw = try a.alloc(u8, c.vocab * c.hidden * 2);
    @memset(embed_raw, 0);

    // Valid synthetic Qwen4 FITQ 2.0 folder with BF16 PLE.
    var b_bf16: SynthV2 = .{ .a = a };
    try b_bf16.addExact("model.embed_tokens.weight", "BF16", &.{ c.vocab, c.hidden }, embed_raw);
    try b_bf16.addSigns("s.in128", c.hidden, 128, 11);
    try b_bf16.addMatrix("lm_head.weight", .fq4, c.vocab, c.hidden, 128, 1, "s.in128", 23);
    try addPleLayer(&b_bf16, &c, 0, 0, false, false);
    const dir_bf16 = try b_bf16.writeSub(io, tmp, root, "bf16_ple", "qwen4");
    var prob: cfg.Problem = .{};
    var r_bf16 = try v2r.openReader(t.allocator, io, dir_bf16, &c, &prob);
    defer r_bf16.close();
    try t.expectEqual(@import("weights.zig").PackedPle.bf16, r_bf16.stats.packed_ple);
    try t.expect((try r_bf16.get("model.embed_tokens.weight")).is(.bf16, &.{ c.vocab, c.hidden }));
    try t.expectEqual(fq.Code2.fq4, r_bf16.checkpoint.fitq.?.find("lm_head.weight").?.code2.?);

    // Valid synthetic Qwen4-MoE FITQ 2.0 folder with scaled FP8 PLE and 256/8 router geometry.
    var c_moe = try fixture.denseConfig(a);
    defer c_moe.deinit();
    c_moe.experts = 256;
    c_moe.top_k = 8;
    var b_fp8: SynthV2 = .{ .a = a };
    try b_fp8.addExact("model.embed_tokens.weight", "BF16", &.{ c_moe.vocab, c_moe.hidden }, embed_raw);
    try b_fp8.addMatrix("lm_head.weight", null, c_moe.vocab, c_moe.hidden, 1, 1, null, 41);
    try addPleLayer(&b_fp8, &c_moe, 0, 0, true, false);
    const dir_fp8 = try b_fp8.writeSub(io, tmp, root, "fp8_ple", "qwen4_moe");
    var r_fp8 = try v2r.openReader(t.allocator, io, dir_fp8, &c_moe, &prob);
    defer r_fp8.close();
    try t.expectEqual(@import("weights.zig").PackedPle.scaled_fp8, r_fp8.stats.packed_ple);

    // Refusals: bad router geometry, hybrid markers, wrong model_type, v1 manifest, v1-only, bad PLE.
    var c_bad_moe = try fixture.moeConfig(a, 4, 2);
    defer c_bad_moe.deinit();
    try t.expectError(error.Qwen4RouterGeometry, v2r.openReader(t.allocator, io, dir_fp8, &c_bad_moe, &prob));
    var d_bf16 = try tmp.dir.openDir(io, "bf16_ple", .{});
    defer d_bf16.close(io);
    for ([_][]const u8{ "model.fitq", "exl3_config.json", "mlx_config.json", "moe_L00.tffp6" }) |marker| {
        try d_bf16.writeFile(io, .{ .sub_path = marker, .data = "competing" });
        try t.expectError(error.AmbiguousFolder, v2r.openReader(t.allocator, io, dir_bf16, &c, &prob));
        try d_bf16.deleteFile(io, marker);
    }
    const dir_bt = try b_bf16.writeSub(io, tmp, root, "bad_type", "llama");
    try t.expectError(error.UnsupportedQwen4, v2r.openReader(t.allocator, io, dir_bt, &c, &prob));
    try t.expectEqualStrings("FITQ 2.0 model_type", prob.name());

    try tmp.dir.createDirPath(io, "v1_manifest");
    try tmp.dir.writeFile(io, .{ .sub_path = "v1_manifest/config.json", .data = "{\"model_type\":\"qwen4\",\"quantization_config\":{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "v1_manifest/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "v1_manifest/fitq_manifest.json", .data = "{\"format\":\"FITQ\",\"meta\":{},\"tensors\":{},\"tile_order\":\"input_major\",\"version\":1}" });
    try t.expectError(error.BadVersion, v2r.openReader(t.allocator, io, try std.fs.path.join(a, &.{ root, "v1_manifest" }), &c, &prob));

    try tmp.dir.createDirPath(io, "v1_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "v1_only/model.fitq", .data = "FITQ" });
    try t.expectError(error.MissingFitq, v2r.openReader(t.allocator, io, try std.fs.path.join(a, &.{ root, "v1_only" }), &c, &prob));

    var b_bp: SynthV2 = .{ .a = a };
    try b_bp.addExact("model.embed_tokens.weight", "BF16", &.{ c.vocab, c.hidden }, embed_raw);
    try addPleLayer(&b_bp, &c, 0, 0, false, true);
    const dir_bp = try b_bp.writeSub(io, tmp, root, "bad_ple", "qwen4");
    try t.expectError(error.UnsupportedQwen4, v2r.openReader(t.allocator, io, dir_bp, &c, &prob));
}

test "Qwen4 Metal FITQ2: validateRecordV2 covers all 16 codes and refuses malformed or v1 records" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s128: fq.Record = .{ .name = "s.128", .kind = .signs, .layer = 0, .role = "signs", .rank = 1, .shape = .{ 128, 1, 1, 1, 1 }, .n = 128, .block = 128, .parts = .{ .bits = try signBytes(a, 128, 7) } };
    const s256: fq.Record = .{ .name = "s.256", .kind = .signs, .layer = 0, .role = "signs", .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .n = 256, .block = 256, .parts = .{ .bits = try signBytes(a, 256, 9) } };
    const idx: fq.Index = .{ .records = &.{ s128, s256 } };
    const srow = try f32Scales(a, 128, 3);
    const osign = try signBytes(a, 128, 5);

    // All 15 FITQ 2.0 packed codes + plain8 pass validation and map to indices 0..15.
    for (std.enums.values(fq.Code2), 0..) |cd, ci| {
        const pay = try a.alloc(u8, 64 * @as(usize, cd.spec().W) * 4);
        @memset(pay, 0);
        const rec: fq.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "core", .rank = 2, .shape = .{ 128, 128, 1, 1, 1 }, .code2 = cd, .s_row_f32 = true, .input_major = true, .unit = cd.spec().unit32(), .rot_in = 128, .rot_out = 128, .sign_in = "s.128", .parts = .{ .streams = pay, .s_row = srow, .out_signs = osign } };
        try v2r.validateRecordV2(idx, &rec, 128, 128);
        try t.expectEqual(@as(u32, @intCast(ci)), try v2r.codeIndex(&rec));
    }
    const p8_pay = try a.alloc(u8, 128 * 256);
    @memset(p8_pay, 128);
    const valid_p8: fq.Record = .{ .name = "p8", .kind = .plain8, .layer = 0, .role = "core", .rank = 2, .shape = .{ 128, 256, 1, 1, 1 }, .s_row_f32 = true, .rot_in = 256, .rot_out = 1, .sign_in = "s.256", .parts = .{ .u8 = p8_pay, .s_row = srow } };
    try v2r.validateRecordV2(idx, &valid_p8, 128, 256);
    try t.expectEqual(@as(u32, 15), try v2r.codeIndex(&valid_p8));

    const pay_fq4 = try a.alloc(u8, 64 * @as(usize, fq.Code2.fq4.spec().W) * 4);
    @memset(pay_fq4, 0);
    const base: fq.Record = .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "core", .rank = 2, .shape = .{ 128, 128, 1, 1, 1 }, .code2 = .fq4, .s_row_f32 = true, .input_major = true, .unit = fq.Code2.fq4.spec().unit32(), .rot_in = 128, .rot_out = 128, .sign_in = "s.128", .parts = .{ .streams = pay_fq4, .s_row = srow, .out_signs = osign } };

    // FITQ 1.0 records, non-coded kinds, bad shapes, non-16 dims, and invalid rotations refused.
    var bad = base;
    bad.s_row_f32 = false;
    bad.code2 = null;
    bad.code = .t4;
    bad.input_major = false;
    try t.expectError(error.UnsupportedFitqKind, v2r.validateRecordV2(idx, &bad, null, null));
    bad = base;
    bad.code = .t4;
    try t.expectError(error.UnsupportedFitqCode, v2r.validateRecordV2(idx, &bad, null, null));
    bad = base;
    bad.kind = .exact;
    try t.expectError(error.UnsupportedFitqKind, v2r.validateRecordV2(idx, &bad, null, null));
    try t.expectError(error.UnsupportedFitqKind, v2r.codeIndex(&bad));
    bad = base;
    bad.input_major = false;
    try t.expectError(error.UnsupportedFitqCode, v2r.validateRecordV2(idx, &bad, null, null));
    bad = valid_p8;
    bad.code2 = .fq4;
    try t.expectError(error.UnsupportedFitqCode, v2r.validateRecordV2(idx, &bad, null, null));

    try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &base, 64, 128));
    try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &base, 128, 64));
    bad = base;
    bad.rank = 1;
    try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &bad, null, null));
    bad = base;
    bad.shape = .{ 24, 128, 1, 1, 1 };
    bad.rot_out = 1;
    bad.parts.out_signs = &.{};
    try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &bad, null, null));
    bad = base;
    bad.shape = .{ 128, 20, 1, 1, 1 };
    bad.rot_in = 1;
    bad.sign_in = null;
    try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &bad, null, null));
    for ([_]usize{ 64, 256, 1 }) |ri| {
        bad = base;
        bad.rot_in = ri;
        try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &bad, null, null));
    }
    for ([_]usize{ 64, 1 }) |ro| {
        bad = base;
        bad.rot_out = ro;
        try t.expectError(error.FitqShape, v2r.validateRecordV2(idx, &bad, null, null));
    }

    // Mismatched payloads, missing/FP16 s_row, missing/bad sign_in, and missing out_signs refused.
    bad = base;
    bad.parts.streams = pay_fq4[0 .. pay_fq4.len - 4];
    try t.expectError(error.FitqMissingPart, v2r.validateRecordV2(idx, &bad, null, null));
    bad = valid_p8;
    bad.parts.u8 = p8_pay[0 .. p8_pay.len - 1];
    try t.expectError(error.FitqMissingPart, v2r.validateRecordV2(idx, &bad, null, null));
    for ([_][]const u8{ srow[0 .. 128 * 2], &.{} }) |sr| {
        bad = base;
        bad.parts.s_row = sr;
        try t.expectError(error.FitqMissingPart, v2r.validateRecordV2(idx, &bad, null, null));
    }
    for ([_]?[]const u8{ null, "s.missing", "s.256" }) |si| {
        bad = base;
        bad.sign_in = si;
        try t.expectError(error.FitqMissingPart, v2r.validateRecordV2(idx, &bad, null, null));
    }
    bad = base;
    bad.parts.out_signs = &.{};
    try t.expectError(error.FitqMissingPart, v2r.validateRecordV2(idx, &bad, null, null));
}

test "Qwen4 Metal FITQ2: measureSizing handles mixed-code MoE, fused vs unfused scratch, and Budget checks" {
    const io = t.io;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try fixture.moeConfig(a, 4, 2);
    defer c.deinit();
    c.layers = 1;
    c.hidden = 128;
    c.intermediate = 128;
    c.ple_count = 0;
    c.ple = @splat(false);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const expert_codes = [_]?fq.Code2{ .fq2, .fq3p5, .fq4, null };
    var sizes: [2]v2r.Sizing = undefined;

    for ([_]bool{ false, true }, 0..) |unfused, vi| {
        var b: SynthV2 = .{ .a = a };
        try b.addSigns("s.moe", 128, 128, 101);
        try b.addSigns("s.alt", 128, 128, 202);
        try b.addMatrix("lm_head.weight", .fq4, 128, 128, 128, 1, "s.moe", 303);
        try b.addMatrix("mtp.layers.0.linear.weight", .fq2, 128, 128, 1, 1, null, 304);
        for (expert_codes, 0..) |cd, eid| {
            const p_g = if (eid % 2 == 0) "gate_proj" else "gate";
            const p_u = if (eid % 2 == 0) "up_proj" else "up";
            const p_d = if (eid % 2 == 0) "down_proj" else "down";
            const u_si: ?[]const u8 = if (unfused and eid == 3) "s.alt" else "s.moe";
            try b.addMatrix(try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.{s}.weight", .{ eid, p_g }), cd, 128, 128, 128, 1, "s.moe", @intCast(400 + eid * 11));
            try b.addMatrix(try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.{s}.weight", .{ eid, p_u }), cd, 128, 128, 128, 1, u_si, @intCast(500 + eid * 11));
            try b.addMatrix(try std.fmt.allocPrint(a, "model.layers.0.mlp.experts.{d}.{s}.weight", .{ eid, p_d }), cd, 128, 128, 128, 1, "s.moe", @intCast(600 + eid * 11));
        }
        const dir = try b.writeSub(io, tmp, root, if (unfused) "unfused" else "fused", "qwen4_moe");
        const ck = try core.checkpoint.fitq_model.open(t.allocator, io, dir);
        var rd: reader_mod.Reader = .{ .a = t.allocator, .checkpoint = ck, .header = .empty, .namespace = .causal, .stats = .{} };
        defer rd.close();
        sizes[vi] = try v2r.measureSizing(t.allocator, &rd, &c, 4);
        try t.expectEqual(@as(usize, 1), sizes[vi].dense_count);
        for ([_]usize{ sizes[vi].total, sizes[vi].dense_buf, sizes[vi].dense_descs, sizes[vi].scratch_bytes, sizes[vi].acts_off, sizes[vi].down_off, sizes[vi].gate_off, sizes[vi].up_off }) |v|
            try t.expectEqual(@as(usize, 0), v % v2r.align_b);
        try t.expectEqual(unfused, sizes[vi].any_unfused);
    }

    const acts_b = try v2r.alignUp(4 * c.top_k * c.intermediate * @sizeOf(u16));
    try t.expectEqual(sizes[0].scratch_bytes + 2 * acts_b, sizes[1].scratch_bytes);
    try t.expectEqual(sizes[0].scratch_bytes, @as(usize, @intCast(try v2r.scratchBytes(&c, sizes[0].max_k, 4, false))));
    try t.expectEqual(sizes[1].scratch_bytes, @as(usize, @intCast(try v2r.scratchBytes(&c, sizes[1].max_k, 4, true))));

    // Sorted index records with both aliases present refuse as ambiguous.
    const dup_short: fq.Record = .{ .name = "model.layers.0.mlp.experts.0.gate.weight", .kind = .plain8, .layer = 0, .role = "core", .rank = 2, .shape = .{ 16, 16, 1, 1, 1 } };
    const dup_full: fq.Record = .{ .name = "model.layers.0.mlp.experts.0.gate_proj.weight", .kind = .plain8, .layer = 0, .role = "core", .rank = 2, .shape = .{ 16, 16, 1, 1, 1 } };
    try t.expectError(error.FitqAmbiguousExpert, v2r.findExpert(.{ .records = &.{ dup_short, dup_full } }, "model.", 0, 0, "gate_proj", "gate"));

    // Checked-u64 budget() and Budget.admit() pass within limits and refuse breaches and overflow.
    const bud = try v2r.budget(sizes[0], 4096, 16384, 8192, 4096);
    const want_w = @as(u64, sizes[0].total - sizes[0].scratch_bytes) + 4096;
    const want_tot = want_w + 16384 + @as(u64, sizes[0].scratch_bytes) + 8192 + 4096;
    try t.expectEqual(want_w, bud.weights);
    try t.expectEqual(@as(u64, sizes[0].scratch_bytes), bud.activations);
    try t.expectEqual(want_tot, try bud.total());
    try t.expectEqual(want_tot, try bud.admit(want_tot, want_tot));
    try t.expectError(error.ResidencyBudget, bud.admit(want_tot - 1, want_tot));
    try t.expectError(error.ResidencyBudget, bud.admit(want_tot, want_tot - 1));
    try t.expectError(error.ResidencyBudget, bud.admit(0, want_tot));
    try t.expectError(error.ResidencyBudget, bud.admit(want_tot, 0));

    var bad_sz = sizes[0];
    bad_sz.total = bad_sz.scratch_bytes - 1;
    try t.expectError(error.Overflow, v2r.budget(bad_sz, 0, 0, 0, 0));
    try t.expectError(error.Overflow, v2r.budget(sizes[0], std.math.maxInt(u64), 0, 0, 0));
    const ovf: v2r.Budget = .{ .weights = std.math.maxInt(u64) - 10, .kv = 20 };
    try t.expectError(error.Overflow, ovf.total());
    try t.expectError(error.Overflow, ovf.admit(std.math.maxInt(u64), std.math.maxInt(u64)));
}

test "Qwen4 Metal FITQ2: 35B-A3B 3.0 bpw mixed unified-memory budget admits 24 GiB and refuses 16 GiB" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tfq-ultra-config.json"), &p);
    defer c.deinit();

    const with_ple = try v2r.estimateProfile(&c, .{});
    try t.expect(with_ple.ple_table_bytes > 0);
    try t.expectEqual(@as(usize, 40), with_ple.moe_layers);
    try t.expect(with_ple.dense_count > 300);
    try t.expectEqual(with_ple.total_weights + with_ple.ple_table_bytes, try with_ple.withPleTables());

    // Mixed 3.0 bpw MoE profile (average 3.0 bpw across experts with FP32 row scales and 64B descriptors).
    c.ple_count = 0;
    c.ple = @splat(false);
    const est = try v2r.estimateProfile(&c, .{ .dense_code = null, .head_code = null, .moe_gu_codes = &.{ .fq2p5, .fq3, .fq3, .fq3p5 }, .moe_down_codes = &.{ .fq2, .fq3, .fq3p5, .fq3p5 }, .rot_in = 128, .rot_out = 1, .moe_gu_rot_in = 512, .moe_gu_rot_out = 1, .moe_down_rot_in = 512, .moe_down_rot_out = 1, .embed_plain8 = true });
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 0), est.ple_table_bytes);
    try t.expect(est.coded_weights > std.math.maxInt(u32));
    try t.expect(est.total_weights > 13 * gib and est.total_weights < 16 * gib);
    const act_fused = try v2r.scratchBytes(&c, est.max_k, 16, false);
    const act_unfused = try v2r.scratchBytes(&c, est.max_k, 16, true);
    try t.expectEqual(@as(u64, 0), act_fused % v2r.align_b);
    try t.expect(act_unfused > act_fused);
    const bud = est.budget(gib, act_fused, gib / 4, gib);
    const used = try bud.admit(24 * gib, 22 * gib);
    try t.expectEqual(est.total_weights + gib + act_fused + gib / 4 + gib, used);
    try t.expectError(error.ResidencyBudget, bud.admit(16 * gib, 16 * gib));
    try t.expectError(error.ResidencyBudget, bud.admit(24 * gib, 16 * gib));
    try t.expectError(error.ResidencyBudget, bud.admit(16 * gib, 24 * gib));
    try t.expectError(error.UnsupportedFitqCode, v2r.estimateProfile(&c, .{ .moe_gu_codes = &.{} }));
    try t.expectError(error.FitqShape, v2r.estimateProfile(&c, .{ .rot_in = 64 }));
    try t.expectError(error.FitqShape, v2r.estimateProfile(&c, .{ .moe_gu_rot_in = 1024 }));
    try t.expectError(error.BadDispatch, v2r.scratchBytes(&c, est.max_k, 0, false));
}
