//! FITQ plain8 vision tower tensors (.q + .s_row in f32/f16, including pos_embed) through the real reader.
const std = @import("std");
const core = @import("core");
const weights = @import("qwen_cuda_weights.zig");
const fixture = @import("qwen_cuda_weights_fixture.zig");
const diagnostics = @import("qwen_weights_diagnostics");
const convert = core.quant.convert;

const config: fixture.Config = .{ .hidden = 32, .intermediate = 16, .depth = 1, .out_hidden = 4 };
const Spec = struct { suffix: []const u8, shape: []const usize, fitq: bool = false };
const tower = [_]Spec{
    .{ .suffix = "patch_embed.proj.weight", .shape = &.{ 32, 3, 2, 16, 16 } },
    .{ .suffix = "patch_embed.proj.bias", .shape = &.{32} },
    .{ .suffix = "pos_embed.weight", .shape = &.{ 2304, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.norm1.weight", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm1.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.attn.qkv.weight", .shape = &.{ 96, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.attn.qkv.bias", .shape = &.{96} },
    .{ .suffix = "blocks.0.attn.proj.weight", .shape = &.{ 32, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.attn.proj.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm2.weight", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm2.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.mlp.linear_fc1.weight", .shape = &.{ 16, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.mlp.linear_fc1.bias", .shape = &.{16} },
    .{ .suffix = "blocks.0.mlp.linear_fc2.weight", .shape = &.{ 32, 16 }, .fitq = true },
    .{ .suffix = "blocks.0.mlp.linear_fc2.bias", .shape = &.{32} },
    .{ .suffix = "merger.norm.weight", .shape = &.{32} },
    .{ .suffix = "merger.norm.bias", .shape = &.{32} },
    .{ .suffix = "merger.linear_fc1.weight", .shape = &.{ 128, 128 }, .fitq = true },
    .{ .suffix = "merger.linear_fc1.bias", .shape = &.{128} },
    .{ .suffix = "merger.linear_fc2.weight", .shape = &.{ 4, 128 }, .fitq = true },
    .{ .suffix = "merger.linear_fc2.bias", .shape = &.{4} },
};

const Options = struct {
    f16_scales: bool = false,
    missing_scale: ?usize = null,
    bad_code_dtype: ?usize = null,
    bad_scale_shape: ?usize = null,
    bad_scale_dtype: ?usize = null,
    bad_scale_at: ?usize = null,
    bad_scale_bits: u32 = 0,
    extra_companion: ?usize = null,
};

const Built = struct { header: std.ArrayList(u8) = .empty, data: std.ArrayList(u8) = .empty, expected: std.ArrayList([]u16) = .empty };

fn add(a: std.mem.Allocator, built: *Built, name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !void {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (shape, 0..) |d, i| try text.print(a, "{s}{d}", .{ if (i == 0) "" else ",", d });
    try built.header.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ if (built.header.items.len == 0) "" else ",", name, dtype, text.items, built.data.items.len, built.data.items.len + bytes.len });
    try built.data.appendSlice(a, bytes);
}

fn deinit(a: std.mem.Allocator, built: *Built) void {
    built.header.deinit(a);
    built.data.deinit(a);
    for (built.expected.items) |e| a.free(e);
    built.expected.deinit(a);
}

fn count(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

fn write(a: std.mem.Allocator, tmp: std.testing.TmpDir, o: Options) !Built {
    var built: Built = .{};
    errdefer deinit(a, &built);
    for (tower, 0..) |t, id| {
        var buf: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.visual.{s}", .{t.suffix});
        const n = count(t.shape);
        const expected = try a.alloc(u16, n);
        errdefer a.free(expected);
        if (!t.fitq) {
            const raw = try a.alloc(u16, n);
            defer a.free(raw);
            for (raw, 0..) |*v, i| v.* = fixture.value(id, i);
            @memcpy(expected, raw);
            try add(a, &built, name, "BF16", t.shape, std.mem.sliceAsBytes(raw));
            try built.expected.append(a, expected);
            continue;
        }
        const rows = t.shape[0];
        const k = t.shape[1];
        var rng = std.Random.DefaultPrng.init(id * 97 + 7);
        const codes = try a.alloc(u8, rows * k);
        defer a.free(codes);
        for (codes) |*c| c.* = rng.random().int(u8);
        if (o.bad_scale_at == id) codes[0] = 0;

        var qbuf: [112]u8 = undefined;
        var sbuf: [112]u8 = undefined;
        const q_name = try std.fmt.bufPrint(&qbuf, "{s}.q", .{name});
        const s_name = try std.fmt.bufPrint(&sbuf, "{s}.s_row", .{name});
        if (o.bad_code_dtype == id) {
            const wide = try a.alloc(u16, rows * k);
            defer a.free(wide);
            @memset(wide, 0);
            try add(a, &built, q_name, "U16", t.shape, std.mem.sliceAsBytes(wide));
        } else {
            try add(a, &built, q_name, "U8", t.shape, codes);
        }

        const scale_rows = if (o.bad_scale_shape == id) rows + 1 else rows;
        if (o.missing_scale != id) {
            if (o.bad_scale_dtype == id) {
                const bad = try a.alloc(u16, scale_rows);
                defer a.free(bad);
                @memset(bad, 0x3f80);
                try add(a, &built, s_name, "BF16", &.{scale_rows}, std.mem.sliceAsBytes(bad));
            } else if (o.f16_scales) {
                const scales = try a.alloc(u16, scale_rows);
                defer a.free(scales);
                for (0..scale_rows) |r| {
                    const f: f16 = @floatCast(0.015625 * @as(f32, @floatFromInt((r % 15) + 1)));
                    scales[r] = if (o.bad_scale_at == id and r == 0) @truncate(o.bad_scale_bits) else @bitCast(f);
                    if (r < rows) {
                        const sf: f32 = @floatCast(f);
                        for (0..k) |j| expected[r * k + j] = convert.bf16((@as(f32, @floatFromInt(codes[r * k + j])) - 128.0) * sf);
                    }
                }
                try add(a, &built, s_name, "F16", &.{scale_rows}, std.mem.sliceAsBytes(scales));
            } else {
                const scales = try a.alloc(u32, scale_rows);
                defer a.free(scales);
                for (0..scale_rows) |r| {
                    const sf: f32 = 0.0078125 * @as(f32, @floatFromInt((r % 19) + 1));
                    scales[r] = if (o.bad_scale_at == id and r == 0) o.bad_scale_bits else @bitCast(sf);
                    if (r < rows) {
                        for (0..k) |j| expected[r * k + j] = convert.bf16((@as(f32, @floatFromInt(codes[r * k + j])) - 128.0) * sf);
                    }
                }

                try add(a, &built, s_name, "F32", &.{scale_rows}, std.mem.sliceAsBytes(scales));
            }
        }
        if (o.extra_companion == id) {
            var ebuf: [112]u8 = undefined;
            const e_name = try std.fmt.bufPrint(&ebuf, "{s}.rot", .{name});
            const extra = [_]u8{ 1, 2, 3, 4 };
            try add(a, &built, e_name, "U8", &.{4}, &extra);
        }
        try built.expected.append(a, expected);
    }
    try built.header.insert(a, 0, '{');
    try built.header.append(a, '}');
    var image: std.ArrayList(u8) = .empty;
    defer image.deinit(a);
    var size: [8]u8 = undefined;
    std.mem.writeInt(u64, &size, built.header.items.len, .little);
    try image.appendSlice(a, &size);
    try image.appendSlice(a, built.header.items);
    try image.appendSlice(a, built.data.items);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = image.items });
    return built;
}

fn run(a: std.mem.Allocator, dir: []const u8, fail_at: ?usize) !fixture.Sink {
    var sink: fixture.Sink = .{ .a = a, .fail_at = fail_at };
    errdefer sink.deinit();
    try weights.load(a, std.testing.io, dir, config, &sink);
    return sink;
}

fn checkLoaded(o: Options) !void {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var built = try write(std.testing.allocator, tmp, o);
    defer deinit(std.testing.allocator, &built);
    var buf: [96]u8 = undefined;
    var sink = try run(std.testing.allocator, try fixture.directory(tmp, &buf), null);
    defer sink.deinit();
    try std.testing.expectEqual(tower.len, sink.copies.items.len);
    for (sink.copies.items, built.expected.items) |got, want| {
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), got);
    }
}

test "Qwen tower weights: FITQ plain8 pos_embed and linears decode identically for f32 and f16 scales" {
    try checkLoaded(.{ .f16_scales = false });
    try checkLoaded(.{ .f16_scales = true });
}

test "Qwen tower weights: malformed FITQ plain8 tensors and extra companions fail closed" {
    const cases = [_]struct { o: Options, err: anyerror, logs: usize }{
        .{ .o = .{ .missing_scale = 2 }, .err = error.MissingTensor, .logs = 1 },
        .{ .o = .{ .bad_code_dtype = 5 }, .err = error.UnexpectedTensor, .logs = 1 },
        .{ .o = .{ .bad_scale_shape = 5 }, .err = error.UnexpectedTensor, .logs = 1 },
        .{ .o = .{ .bad_scale_dtype = 5 }, .err = error.UnexpectedTensor, .logs = 1 },
        .{ .o = .{ .extra_companion = 5 }, .err = error.UnusedVisionTensors, .logs = 1 },
    };
    for (cases) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var built = try write(std.testing.allocator, tmp, case.o);
        defer deinit(std.testing.allocator, &built);
        var buf: [96]u8 = undefined;
        try std.testing.expectError(case.err, run(std.testing.allocator, try fixture.directory(tmp, &buf), null));
        try diagnostics.expect(case.logs);
    }
}

test "Qwen tower weights: FITQ plain8 allocation failures release decoded buffers" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var built = try write(std.testing.allocator, tmp, .{});
    defer deinit(std.testing.allocator, &built);
    var buf: [96]u8 = undefined;
    const dir = try fixture.directory(tmp, &buf);
    var n: usize = 0;
    while (true) : (n += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = n, .resize_fail_index = 0 });
        if (run(failing.allocator(), dir, null)) |ok| {
            var sink = ok;
            sink.deinit();
        } else |err| if (err != error.OutOfMemory or !failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}

test "Qwen tower weights: non-finite and overflowing FITQ plain8 scales fail closed before upload" {
    const f32_nan: u32 = @bitCast(std.math.nan(f32));
    const f32_inf: u32 = @bitCast(std.math.inf(f32));
    const f32_mul_ovf: u32 = @bitCast(@as(f32, 1.0e37));
    const f32_bf16_ovf: u32 = @bitCast(@as(f32, 2.654e36));
    const cases = [_]Options{
        .{ .bad_scale_at = 2, .bad_scale_bits = f32_nan }, // pos_embed.weight f32 NaN
        .{ .bad_scale_at = 2, .bad_scale_bits = f32_inf }, // pos_embed.weight f32 Inf
        .{ .bad_scale_at = 2, .bad_scale_bits = f32_mul_ovf }, // pos_embed.weight f32 overflow
        .{ .bad_scale_at = 2, .bad_scale_bits = f32_bf16_ovf }, // pos_embed.weight bf16 rounding overflow
        .{ .f16_scales = true, .bad_scale_at = 2, .bad_scale_bits = 0x7e00 }, // pos_embed.weight f16 NaN
        .{ .f16_scales = true, .bad_scale_at = 2, .bad_scale_bits = 0xfc00 }, // pos_embed.weight f16 -Inf
        .{ .bad_scale_at = 5, .bad_scale_bits = f32_nan }, // blocks.0.attn.qkv.weight f32 NaN
        .{ .bad_scale_at = 5, .bad_scale_bits = f32_bf16_ovf }, // blocks.0.attn.qkv.weight bf16 rounding overflow
        .{ .f16_scales = true, .bad_scale_at = 5, .bad_scale_bits = 0x7c00 }, // blocks.0.attn.qkv.weight f16 +Inf
    };
    for (cases) |opt| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var built = try write(std.testing.allocator, tmp, opt);
        defer deinit(std.testing.allocator, &built);
        var buf: [96]u8 = undefined;
        try std.testing.expectError(error.UnexpectedTensor, run(std.testing.allocator, try fixture.directory(tmp, &buf), null));
        try diagnostics.expect(1);
    }
}

const ManifestMode = enum { valid, rot_in, rot_out, packed_qkv };
const v2_config: fixture.Config = .{ .hidden = 32, .intermediate = 16, .depth = 1, .out_hidden = 16 };
const v2_tower = [_]Spec{
    .{ .suffix = "patch_embed.proj.weight", .shape = &.{ 32, 3, 2, 16, 16 } },
    .{ .suffix = "patch_embed.proj.bias", .shape = &.{32} },
    .{ .suffix = "pos_embed.weight", .shape = &.{ 2304, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.norm1.weight", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm1.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.attn.qkv.weight", .shape = &.{ 96, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.attn.qkv.bias", .shape = &.{96} },
    .{ .suffix = "blocks.0.attn.proj.weight", .shape = &.{ 32, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.attn.proj.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm2.weight", .shape = &.{32} },
    .{ .suffix = "blocks.0.norm2.bias", .shape = &.{32} },
    .{ .suffix = "blocks.0.mlp.linear_fc1.weight", .shape = &.{ 16, 32 }, .fitq = true },
    .{ .suffix = "blocks.0.mlp.linear_fc1.bias", .shape = &.{16} },
    .{ .suffix = "blocks.0.mlp.linear_fc2.weight", .shape = &.{ 32, 16 }, .fitq = true },
    .{ .suffix = "blocks.0.mlp.linear_fc2.bias", .shape = &.{32} },
    .{ .suffix = "merger.norm.weight", .shape = &.{32} },
    .{ .suffix = "merger.norm.bias", .shape = &.{32} },
    .{ .suffix = "merger.linear_fc1.weight", .shape = &.{ 128, 128 }, .fitq = true },
    .{ .suffix = "merger.linear_fc1.bias", .shape = &.{128} },
    .{ .suffix = "merger.linear_fc2.weight", .shape = &.{ 16, 128 }, .fitq = true },
    .{ .suffix = "merger.linear_fc2.bias", .shape = &.{16} },
};

fn shaHex(bytes: []const u8) [64]u8 {
    return shaHexSlices(&.{bytes});
}

fn shaHexSlices(slices: []const []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (slices) |sl| h.update(sl);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

const ManifestOpts = struct {
    mode: ManifestMode = .valid,
    shard_file: []const u8 = "model.safetensors",
    competing_model_safetensors: bool = false,
    prepend_decoy_shard: bool = false,
    tamper_shard_byte: bool = false,
    tamper_tensor_sha: bool = false,
    seed_salt: u64 = 0,
};

fn packShard(a: std.mem.Allocator, built: *Built) !struct { bytes: []u8, pad_total: usize, sha: [64]u8 } {
    try built.header.insert(a, 0, '{');
    try built.header.append(a, '}');
    const pad_total = std.mem.alignForward(usize, 8 + built.header.items.len, 256);
    const shard = try a.alloc(u8, pad_total + built.data.items.len);
    std.mem.writeInt(u64, shard[0..8], pad_total - 8, .little);
    @memcpy(shard[8..][0..built.header.items.len], built.header.items);
    @memset(shard[8 + built.header.items.len .. pad_total], ' ');
    @memcpy(shard[pad_total..], built.data.items);
    return .{ .bytes = shard, .pad_total = pad_total, .sha = shaHex(shard) };
}

fn writeManifestFixture(a: std.mem.Allocator, tmp: std.testing.TmpDir, opt: ManifestOpts) !Built {
    const mode = opt.mode;
    const vision_shard: usize = if (opt.prepend_decoy_shard) 1 else 0;
    const EntryRec = struct { name: []const u8, sha: [64]u8, meta_json: []const u8, logical_json: []const u8 };
    var built: Built = .{};
    errdefer deinit(a, &built);
    var recs: std.ArrayList(EntryRec) = .empty;
    defer {
        for (recs.items) |r| {
            a.free(r.name);
            a.free(r.meta_json);
            a.free(r.logical_json);
        }
        recs.deinit(a);
    }

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\",\"tile_order\":\"input_major\",\"version\":\"2.0\"}}" });
    if (mode == .rot_in) {
        var s_in: [4]u8 = undefined;
        std.mem.writeInt(u32, &s_in, 0xA5A5_5A5A, .little);
        try add(a, &built, "L0.sign_k32.bits", "U32", &.{1}, &s_in);
        try recs.append(a, .{
            .name = try a.dupe(u8, "L0.sign_k32"),
            .sha = shaHex(&s_in),
            .meta_json = try std.fmt.allocPrint(a, "{{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":32,\"parts\":{{\"bits\":\"L0.sign_k32.bits\"}},\"role\":\"signs\",\"shape\":[32],\"shard\":{d}}}", .{vision_shard}),
            .logical_json = try a.dupe(u8, "{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":32,\"role\":\"signs\",\"shape\":[32]}"),
        });
    }

    for (v2_tower, 0..) |t, id| {
        const name = try std.fmt.allocPrint(a, "model.visual.{s}", .{t.suffix});
        errdefer a.free(name);
        const n = count(t.shape);
        const expected = try a.alloc(u16, n);
        errdefer a.free(expected);
        var shape_txt: std.ArrayList(u8) = .empty;
        defer shape_txt.deinit(a);
        for (t.shape, 0..) |d, di| try shape_txt.print(a, "{s}{d}", .{ if (di == 0) "" else ",", d });

        if (!t.fitq) {
            const raw = try a.alloc(u16, n);
            defer a.free(raw);
            for (raw, 0..) |*v, i| v.* = fixture.value(id, i);
            @memcpy(expected, raw);
            try add(a, &built, name, "BF16", t.shape, std.mem.sliceAsBytes(raw));
            try built.expected.append(a, expected);
            try recs.append(a, .{
                .name = name,
                .sha = shaHex(std.mem.sliceAsBytes(raw)),
                .meta_json = try std.fmt.allocPrint(a, "{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"{s}\"}},\"role\":\"vision\",\"shape\":[{s}],\"shard\":{d}}}", .{ name, shape_txt.items, vision_shard }),
                .logical_json = try std.fmt.allocPrint(a, "{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"vision\",\"shape\":[{s}]}}", .{shape_txt.items}),
            });
            continue;
        }

        const rows = t.shape[0];
        const k = t.shape[1];
        const scales = try a.alloc(u32, rows);
        defer a.free(scales);
        for (0..rows) |r| scales[r] = @bitCast(0.0078125 * @as(f32, @floatFromInt((r % 19) + 1)));

        var sbuf: [112]u8 = undefined;
        const s_name = try std.fmt.bufPrint(&sbuf, "{s}.s_row", .{name});
        if (mode == .packed_qkv and id == 5) {
            var stbuf: [112]u8 = undefined;
            const st_name = try std.fmt.bufPrint(&stbuf, "{s}.streams", .{name});
            const spec = core.fitq.v2.Code.fq4.spec();
            const stream_words = (k / 16) * (rows / 16) * spec.W;
            const streams = try a.alloc(u32, stream_words);
            defer a.free(streams);
            @memset(streams, 0);
            try add(a, &built, st_name, "U32", &.{ k / 16, rows / 16, spec.W }, std.mem.sliceAsBytes(streams));
            try add(a, &built, s_name, "F32", &.{rows}, std.mem.sliceAsBytes(scales));
            try built.expected.append(a, expected);
            try recs.append(a, .{
                .name = name,
                .sha = shaHexSlices(&.{ std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(streams) }),
                .meta_json = try std.fmt.allocPrint(a, "{{\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"fq4\",\"effort\":\"default\",\"kS\":8,\"kind\":\"packed\",\"layer\":-1,\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"vision\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{s}],\"shard\":{d},\"sign_in\":null,\"tile_order\":\"input_major\",\"unit\":0.12019883841276169}}", .{ s_name, st_name, shape_txt.items, vision_shard }),
                .logical_json = try std.fmt.allocPrint(a, "{{\"L\":32,\"V\":4,\"centre\":28.5,\"code\":\"fq4\",\"effort\":\"default\",\"kS\":8,\"kind\":\"packed\",\"layer\":-1,\"role\":\"vision\",\"rot_in\":1,\"rot_out\":1,\"shape\":[{s}],\"sign_in\":null,\"tile_order\":\"input_major\",\"unit\":\"3df62acf\"}}", .{shape_txt.items}),
            });
            continue;
        }

        var rng = std.Random.DefaultPrng.init(id * 97 + 7 + opt.seed_salt);
        const codes = try a.alloc(u8, rows * k);
        defer a.free(codes);
        for (codes) |*c| c.* = rng.random().int(u8);
        for (0..rows) |r| {
            const sf: f32 = @bitCast(scales[r]);
            for (0..k) |j| expected[r * k + j] = convert.bf16((@as(f32, @floatFromInt(codes[r * k + j])) - 128.0) * sf);
        }
        var qbuf: [112]u8 = undefined;
        const q_name = try std.fmt.bufPrint(&qbuf, "{s}.q", .{name});
        try add(a, &built, q_name, "U8", t.shape, codes);
        try add(a, &built, s_name, "F32", &.{rows}, std.mem.sliceAsBytes(scales));
        try built.expected.append(a, expected);

        const is_rot_in = mode == .rot_in and id == 5;
        const is_rot_out = mode == .rot_out and id == 5;
        if (is_rot_out) {
            var obuf: [112]u8 = undefined;
            const o_name = try std.fmt.bufPrint(&obuf, "{s}.out_signs", .{name});
            const words = (rows + 31) / 32;
            const os = try a.alloc(u32, words);
            defer a.free(os);
            @memset(os, 0x5555_5555);
            try add(a, &built, o_name, "U32", &.{words}, std.mem.sliceAsBytes(os));
            try recs.append(a, .{
                .name = name,
                .sha = shaHexSlices(&.{ std.mem.sliceAsBytes(os), std.mem.sliceAsBytes(scales), codes }),
                .meta_json = try std.fmt.allocPrint(a, "{{\"kind\":\"plain8\",\"layer\":-1,\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"vision\",\"rot_in\":1,\"rot_out\":16,\"shape\":[{s}],\"shard\":{d},\"sign_in\":null}}", .{ o_name, s_name, q_name, shape_txt.items, vision_shard }),
                .logical_json = try std.fmt.allocPrint(a, "{{\"kind\":\"plain8\",\"layer\":-1,\"role\":\"vision\",\"rot_in\":1,\"rot_out\":16,\"shape\":[{s}],\"sign_in\":null}}", .{shape_txt.items}),
            });
        } else {
            const ri: usize = if (is_rot_in) 16 else 1;
            const si: []const u8 = if (is_rot_in) "\"L0.sign_k32\"" else "null";
            try recs.append(a, .{
                .name = name,
                .sha = shaHexSlices(&.{ std.mem.sliceAsBytes(scales), codes }),
                .meta_json = try std.fmt.allocPrint(a, "{{\"kind\":\"plain8\",\"layer\":-1,\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"vision\",\"rot_in\":{d},\"rot_out\":1,\"shape\":[{s}],\"shard\":{d},\"sign_in\":{s}}}", .{ s_name, q_name, ri, shape_txt.items, vision_shard, si }),
                .logical_json = try std.fmt.allocPrint(a, "{{\"kind\":\"plain8\",\"layer\":-1,\"role\":\"vision\",\"rot_in\":{d},\"rot_out\":1,\"shape\":[{s}],\"sign_in\":{s}}}", .{ ri, shape_txt.items, si }),
            });
        }
    }

    const Cmp = struct {
        fn less(_: void, lhs: EntryRec, rhs: EntryRec) bool {
            return std.mem.order(u8, lhs.name, rhs.name) == .lt;
        }
    };
    std.mem.sort(EntryRec, recs.items, {}, Cmp.less);

    const packed_v = try packShard(a, &built);
    defer a.free(packed_v.bytes);
    const disk_v = try a.dupe(u8, packed_v.bytes);
    defer a.free(disk_v);
    if (opt.tamper_shard_byte) disk_v[disk_v.len - 1] ^= 1;
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = opt.shard_file, .data = disk_v });

    var shards_json: std.ArrayList(u8) = .empty;
    defer shards_json.deinit(a);
    try shards_json.append(a, '[');
    if (opt.prepend_decoy_shard or opt.competing_model_safetensors) {
        var decoy: Built = .{};
        defer deinit(a, &decoy);
        for (v2_tower, 0..) |t, id| {
            var nbuf: [96]u8 = undefined;
            const dname = try std.fmt.bufPrint(&nbuf, "model.visual.{s}", .{t.suffix});
            if (!t.fitq) {
                const raw = try a.alloc(u16, count(t.shape));
                defer a.free(raw);
                @memset(raw, 0x3f5e);
                try add(a, &decoy, dname, "BF16", t.shape, std.mem.sliceAsBytes(raw));
            } else {
                const rows = t.shape[0];
                const k = t.shape[1];
                const dc = try a.alloc(u8, rows * k);
                defer a.free(dc);
                @memset(dc, 255);
                const ds = try a.alloc(u32, rows);
                defer a.free(ds);
                @memset(ds, @bitCast(@as(f32, 0.0068359375)));
                var qb: [112]u8 = undefined;
                var sb: [112]u8 = undefined;
                try add(a, &decoy, try std.fmt.bufPrint(&qb, "{s}.q", .{dname}), "U8", t.shape, dc);
                try add(a, &decoy, try std.fmt.bufPrint(&sb, "{s}.s_row", .{dname}), "F32", &.{rows}, std.mem.sliceAsBytes(ds));
            }
            _ = id;
        }
        const packed_d = try packShard(a, &decoy);
        defer a.free(packed_d.bytes);
        if (opt.competing_model_safetensors) {
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = packed_d.bytes });
        }
        if (opt.prepend_decoy_shard) {
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "decoy.safetensors", .data = packed_d.bytes });
            try shards_json.print(a, "{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"decoy.safetensors\",\"group\":\"other\",\"sha256\":\"{s}\"}},", .{ packed_d.bytes.len, packed_d.pad_total, packed_d.sha });
        }
    }
    try shards_json.print(a, "{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"vision\",\"sha256\":\"{s}\"}}]", .{ packed_v.bytes.len, packed_v.pad_total, opt.shard_file, packed_v.sha });

    const z64 = "0000000000000000000000000000000000000000000000000000000000000000";
    var tsha: std.ArrayList(u8) = .empty;
    defer tsha.deinit(a);
    var tensors: std.ArrayList(u8) = .empty;
    defer tensors.deinit(a);
    var logical_t: std.ArrayList(u8) = .empty;
    defer logical_t.deinit(a);
    try tsha.append(a, '{');
    try tensors.append(a, '{');
    try logical_t.append(a, '{');
    for (recs.items, 0..) |rec, i| {
        const sep: []const u8 = if (i == 0) "" else ",";
        var rsha = rec.sha;
        if (opt.tamper_tensor_sha and i == 0) rsha[0] = if (rsha[0] == 'a') 'b' else 'a';
        try tsha.print(a, "{s}\"{s}\":\"{s}\"", .{ sep, rec.name, rsha });
        try tensors.print(a, "{s}\"{s}\":{s}", .{ sep, rec.name, rec.meta_json });
        try logical_t.print(a, "{s}\"{s}\":{s}", .{ sep, rec.name, rec.logical_json });
    }
    try tsha.append(a, '}');
    try tensors.append(a, '}');
    try logical_t.append(a, '}');

    const logical = try std.fmt.allocPrint(a, "{{\"tensor_sha256\":{s},\"tensors\":{s}}}", .{ tsha.items, logical_t.items });
    defer a.free(logical);
    const whex = shaHex(logical);
    const unsigned = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":{s},\"signature\":\"{s}\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ shards_json.items, z64, tsha.items, whex, tensors.items },
    );
    defer a.free(unsigned);
    const sig = shaHex(unsigned);
    const needle = "\"signature\":\"" ++ z64 ++ "\"";
    const at = std.mem.indexOf(u8, unsigned, needle) orelse return error.TestUnexpectedResult;
    @memcpy(unsigned[at + "\"signature\":\"".len ..][0..64], &sig);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = core.fitq.v2.manifest_filename, .data = unsigned });
    return built;
}

test "Qwen tower weights: FITQ 2.0 manifest resolves declared shards and validates plain8 records" {
    const a = std.testing.allocator;
    const good_cases = [_]ManifestOpts{
        .{ .shard_file = "model.safetensors" },
        .{ .shard_file = "vision.safetensors", .seed_salt = 11 },
        .{ .shard_file = "vision.safetensors", .competing_model_safetensors = true, .seed_salt = 23 },
        .{ .shard_file = "vision.safetensors", .competing_model_safetensors = true, .prepend_decoy_shard = true, .seed_salt = 37 },
    };
    for (good_cases, 0..) |opt, ci| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var built = try writeManifestFixture(a, tmp, opt);
        defer deinit(a, &built);
        var buf: [96]u8 = undefined;
        const dir = try fixture.directory(tmp, &buf);
        var sink: fixture.Sink = .{ .a = a };
        defer sink.deinit();
        try weights.load(a, std.testing.io, dir, v2_config, &sink);
        try std.testing.expectEqual(v2_tower.len, sink.copies.items.len);
        for (sink.copies.items, built.expected.items) |got, want| {
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), got);
        }
        if (ci == 2) { // Allocation failure cleanup with nonconventional manifest shard open.
            var n: usize = 0;
            while (true) : (n += 1) {
                var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = n, .resize_fail_index = 0 });
                var fsink: fixture.Sink = .{ .a = failing.allocator() };
                if (weights.load(failing.allocator(), std.testing.io, dir, v2_config, &fsink)) {
                    fsink.deinit();
                } else |err| {
                    fsink.deinit();
                    if (err != error.OutOfMemory or !failing.has_induced_failure) return err;
                }
                try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
                if (!failing.has_induced_failure) break;
            }
        }
    }
    for ([_]ManifestMode{ .rot_in, .rot_out, .packed_qkv }) |bad_mode| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var built = try writeManifestFixture(a, tmp, .{ .mode = bad_mode, .shard_file = "vision.safetensors" });
        defer deinit(a, &built);
        var buf: [96]u8 = undefined;
        var sink: fixture.Sink = .{ .a = a };
        defer sink.deinit();
        try std.testing.expectError(error.UnexpectedTensor, weights.load(a, std.testing.io, try fixture.directory(tmp, &buf), v2_config, &sink));
        try diagnostics.expect(1);
    }
    const tamper_cases = [_]struct { opt: ManifestOpts, err: anyerror }{
        .{ .opt = .{ .shard_file = "vision.safetensors", .tamper_shard_byte = true }, .err = error.ShardHashMismatch },
        .{ .opt = .{ .shard_file = "vision.safetensors", .tamper_tensor_sha = true }, .err = error.TensorHashMismatch },
    };
    for (tamper_cases) |tc| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var built = try writeManifestFixture(a, tmp, tc.opt);
        defer deinit(a, &built);
        var buf: [96]u8 = undefined;
        var sink: fixture.Sink = .{ .a = a };
        defer sink.deinit();
        try std.testing.expectError(tc.err, weights.load(a, std.testing.io, try fixture.directory(tmp, &buf), v2_config, &sink));
        try std.testing.expectEqual(@as(usize, 0), sink.copies.items.len);
        try diagnostics.expect(1);
    }
}
