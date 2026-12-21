//! GLM pack-quantized host contracts, with independent checkpoint headers and BF16 reference values.
const std = @import("std");
const pq = @import("pack_quantized.zig");
const core = @import("core");
const fixture = @import("pack_quantized_fixture.zig");
const t = std.testing;
const a = t.allocator;
const bf = core.bf16_round;

const quant =
    \\"quantization_config": {"quant_method":"compressed-tensors", "format":"pack-quantized",
    \\"quantization_status":"compressed", "ignore":["lm_head","model.embed_tokens","model.layers.*.mlp.gate",
    \\"re:.*\\.self_attn\\.indexer\\..*"], "config_groups":{"g":{"targets":["Linear"],
    \\"weights":{"num_bits":4,"group_size":32,"type":"int","strategy":"group","symmetric":true}}}}
;

fn config(experts: u32, symmetric: bool) ![]u8 {
    const base = try pq.geometry.dsaConfig(a, 2, 1, experts, 8192);
    defer a.free(base);
    const start = std.mem.indexOf(u8, base, "\"quantization_config\"").?;
    const with = try std.fmt.allocPrint(a, "{s}{s}}}", .{ base[0..start], quant });
    if (symmetric) return with;
    defer a.free(with);
    return std.mem.replaceOwned(u8, a, with, "\"symmetric\":true", "\"symmetric\":false");
}

fn admitted(experts: u32, symmetric: bool) !pq.Admission {
    const json = try config(experts, symmetric);
    defer a.free(json);
    var why: pq.Why = .{};
    return (try pq.admit(a, json, &why)).?;
}

test "GLM pack-quantized: standard and pruned expert counts, symmetric and asymmetric headers, exact budgets" {
    for ([_]u32{ 256, 168, 17 }) |experts| inline for (.{ true, false }) |sym| {
        var c = try admitted(experts, sym);
        defer c.deinit();
        try t.expectEqual(experts, c.shape.experts);
        var f = try fixture.Fixture.init(&c);
        defer f.deinit();
        var why: pq.Why = .{};
        const v = try pq.verify(&c, &f, &why);
        try t.expectEqual(f.expected, v.checkpoint.total());
        try t.expect(v.layers[0].dense > 0 and v.layers[0].experts == 0);
        const per_expert: usize = 3 * (2048 * 6144 / 2 + 2048 * 6144 / 32 * 2 +
            (if (sym) @as(usize, 0) else 2048 * 6144 / 8 / 32 * 4));
        try t.expectEqual(per_expert * experts, v.layers[1].experts);
        try t.expectEqual(3 * 16 * @as(usize, experts) + 8 * 16, v.layers[1].metadata);
        try t.expectEqual(@as(usize, experts) * 4, v.layers[1].auxiliary);
        try t.expect(v.layers[2].total() > v.layers[1].total());
        const sum = v.global.total() + v.layers[0].total() + v.layers[1].total() + v.layers[2].total();
        try t.expectEqual(sum, v.checkpoint.total());
    };
}

test "GLM pack-quantized: other methods return null, invalid schemes and unsupported patterns name refusals" {
    var why: pq.Why = .{};
    for ([_][]const u8{
        "{}",                                                    "{\"quantization_config\":{\"quant_method\":\"fp8\"}}",
        "{\"quantization_config\":{\"quant_method\":\"exl3\"}}",
    }) |json|
        try t.expectEqual(@as(?pq.Admission, null), try pq.admit(a, json, &why));
    const good = try config(168, true);
    defer a.free(good);
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "\"group_size\":32", "\"group_size\":64", "g64" },
        .{ "\"num_bits\":4", "\"num_bits\":8", "int8" },
        .{ "\"num_bits\":4", "\"num_bits\":3", "num_bits" },
        .{ "\"group_size\":32", "\"group_size\":0", "group_size" },
        .{ "\"lm_head\"", "\"re:(head|norm)\"", "unsupported pattern" },
    };
    for (cases) |v| {
        const bad = try std.mem.replaceOwned(u8, a, good, v[0], v[1]);
        defer a.free(bad);
        try t.expectError(error.UnsupportedQuantization, pq.admit(a, bad, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), v[2]) != null);
    }
}

test "GLM pack-quantized: missing expert tensors and dtype rank shape payload corruption fail by name" {
    var c = try admitted(168, false);
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var why: pq.Why = .{};
    for ([_][]const u8{ "weight_packed", "weight_scale", "weight_zero_point", "weight_shape" }) |part| {
        const name = try std.fmt.allocPrint(a, "model.layers.1.mlp.experts.167.down_proj.{s}", .{part});
        defer a.free(name);
        f.missing = name;
        const result = pq.verify(&c, &f, &why);
        if (result) |_| return error.AcceptedMissingExpert else |err| {
            try t.expect(err == error.MissingTensor or err == error.UnexpectedTensor);
        }
        try t.expect(std.mem.indexOf(u8, why.text(), name) != null);
        f.missing = null;
        f.corrupt = name;
        inline for (.{ .dtype, .rank, .shape, .payload }) |fault| {
            f.fault = fault;
            try t.expectError(error.UnexpectedTensor, pq.verify(&c, &f, &why));
            try t.expect(std.mem.indexOf(u8, why.text(), name) != null);
        }
        if (std.mem.eql(u8, part, "weight_shape")) {
            f.fault = .shape_value;
            try t.expectError(error.UnexpectedTensor, pq.verify(&c, &f, &why));
        }
        f.corrupt = null;
    }
}

test "GLM pack-quantized: ignored BF16 modules require weight and refuse every packed storage field" {
    var c = try admitted(168, true);
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var why: pq.Why = .{};
    for ([_][]const u8{ "lm_head", "model.layers.1.mlp.gate", "model.layers.0.self_attn.indexer.wq_b" }) |name| {
        try t.expect(c.quant.ignored(name));
        const weight = try std.fmt.allocPrint(a, "{s}.weight", .{name});
        defer a.free(weight);
        f.missing = weight;
        try t.expectError(error.MissingTensor, pq.verify(&c, &f, &why));
        f.missing = null;
        f.corrupt = weight;
        f.fault = .dtype;
        try t.expectError(error.UnexpectedTensor, pq.verify(&c, &f, &why));
        f.corrupt = null;
        for ([_][]const u8{
            "weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx",
        }) |p| {
            const extra = try std.fmt.allocPrint(a, "{s}.{s}", .{ name, p });
            defer a.free(extra);
            f.extra = extra;
            try t.expectError(error.UnexpectedTensor, pq.verify(&c, &f, &why));
            try t.expect(std.mem.indexOf(u8, why.text(), extra) != null);
            f.extra = null;
        }
    }
}

test "GLM pack-quantized: symmetric zero points and conflicting dense weights are refused" {
    var c = try admitted(256, true);
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var why: pq.Why = .{};
    for ([_][]const u8{ "weight_zero_point", "weight", "weight_g_idx" }) |p| {
        const extra = try std.fmt.allocPrint(a, "model.layers.0.self_attn.q_a_proj.{s}", .{p});
        defer a.free(extra);
        f.extra = extra;
        try t.expectError(error.UnexpectedTensor, pq.verify(&c, &f, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), extra) != null);
        f.extra = null;
    }
}

const Decode = struct {
    codes: [16 * 96 / 2]u8 = @splat(0),
    scales: [16 * 3 * 2]u8 = @splat(0),
    zeros: [16 / 8 * 3 * 4]u8 = @splat(0),
    shape: [16]u8 = @splat(0),
    sym: bool,

    const scales_bits = [_]u16{ 0x3f81, 0x3b55, 0xbc01, 0x0011, 0x8000, 0x3f00 };
    fn init(sym: bool) Decode {
        var d: Decode = .{ .sym = sym };
        for (0..16) |j| for (0..96) |i| {
            const code: u8 = @intCast((j * 7 + i * 3 + 5) % 16);
            d.codes[(j * 96 + i) / 2] |= code << @intCast((i % 2) * 4);
        };
        for (0..48) |g| std.mem.writeInt(u16, d.scales[g * 2 ..][0..2], scales_bits[g % scales_bits.len], .little);
        for (0..16) |j| for (0..3) |g| {
            const z: u8 = @intCast((j * 5 + g * 3 + 2) % 16);
            d.zeros[(j / 8 * 3 + g) * 4 + j % 8 / 2] |= z << @intCast(j % 2 * 4);
        };
        std.mem.writeInt(u64, d.shape[0..8], 16, .little);
        std.mem.writeInt(u64, d.shape[8..16], 96, .little);
        return d;
    }

    pub fn has(d: *const Decode, name: []const u8) bool {
        if (std.mem.eql(u8, name, "m.weight_zero_point")) return !d.sym;
        for ([_][]const u8{ "m.weight_packed", "m.weight_scale", "m.weight_shape" }) |s|
            if (std.mem.eql(u8, s, name)) return true;
        return false;
    }

    pub fn get(d: *Decode, name: []const u8) !core.checkpoint.Tensor {
        var out: core.checkpoint.Tensor = .{
            .dtype = .i32,
            .rank = 2,
            .shape = .{ 16, 12, 1, 1, 1 },
            .bytes = &d.codes,
        };
        if (std.mem.eql(u8, name, "m.weight_scale")) {
            out.dtype = .bf16;
            out.shape[1] = 3;
            out.bytes = &d.scales;
        } else if (std.mem.eql(u8, name, "m.weight_zero_point")) {
            out.shape[0] = 2;
            out.shape[1] = 3;
            out.bytes = &d.zeros;
        } else if (std.mem.eql(u8, name, "m.weight_shape")) {
            out.dtype = .i64;
            out.rank = 1;
            out.shape[0] = 2;
            out.bytes = &d.shape;
        }
        return out;
    }
};

test "GLM pack-quantized: exact independent BF16 bits and single-bit scale zero-point shape controls" {
    inline for (.{ true, false }) |sym| {
        var c = try admitted(168, sym);
        defer c.deinit();
        var d = Decode.init(sym);
        var why: pq.Why = .{};
        var expected: [16 * 96]u16 = undefined;
        for (0..16) |j| for (0..96) |i| {
            const q: i32 = @as(i32, @intCast((j * 7 + i * 3 + 5) % 16)) - 8;
            const z: i32 = if (sym) 0 else @as(i32, @intCast((j * 5 + i / 32 * 3 + 2) % 16)) - 8;
            const scale: f64 = bf.value(Decode.scales_bits[(j * 3 + i / 32) % 6]);
            expected[j * 96 + i] = bf.bits(@floatCast(bf.bf16(@as(f64, @floatFromInt(q - z)) * scale)));
        };
        const w = try pq.read(&c, &d, "m", 16, 96, &why);
        var actual: [16 * 96]u16 = undefined;
        try w.expand(&actual);
        try t.expectEqualSlices(u16, &expected, &actual);
        try pq.reference(w, "m", &expected, &why);
        d.codes[0] ^= 1;
        try t.expectError(error.ReferenceMismatch, pq.reference(w, "m", &expected, &why));
        d.codes[0] ^= 1;
        d.scales[1] ^= 1;
        try t.expectError(error.ReferenceMismatch, pq.reference(w, "m", &expected, &why));
        d.scales[1] ^= 1;
        if (!sym) {
            d.zeros[0] ^= 1;
            try t.expectError(error.ReferenceMismatch, pq.reference(w, "m", &expected, &why));
            d.zeros[0] ^= 1;
        }
        d.shape[0] ^= 1;
        try t.expectError(error.UnexpectedTensor, pq.read(&c, &d, "m", 16, 96, &why));
    }
}

test "GLM pack-quantized: absent group coverage, empty overflowing and partial-group matrices fail closed" {
    var c = try admitted(168, false);
    defer c.deinit();
    var d = Decode.init(false);
    var why: pq.Why = .{};
    for ([_][2]usize{ .{ 0, 96 }, .{ 16, 0 }, .{ std.math.maxInt(usize), 96 } }) |shape|
        try t.expectError(error.UnsupportedQuantization, pq.read(&c, &d, "m", shape[0], shape[1], &why));
    try t.expectError(error.UnexpectedTensor, pq.read(&c, &d, "m", 15, 96, &why));
    try t.expectError(error.UnexpectedTensor, pq.read(&c, &d, "m", 16, 95, &why));
    c.quant.groups = &.{};
    try t.expectError(error.UnsupportedQuantization, pq.read(&c, &d, "m", 16, 96, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "no quantization group") != null);
}

test "GLM pack-quantized: ignored BF16 decode preserves every bit and supports reference mismatch checks" {
    const Mock = struct {
        bytes: [8]u8 = .{ 0, 128, 129, 63, 1, 0, 128, 191 },
        pub fn has(_: *@This(), name: []const u8) bool {
            return std.mem.eql(u8, name, "lm_head.weight");
        }
        pub fn get(m: *@This(), _: []const u8) !core.checkpoint.Tensor {
            return .{ .dtype = .bf16, .rank = 2, .shape = .{ 2, 2, 1, 1, 1 }, .bytes = &m.bytes };
        }
    };
    var c = try admitted(168, true);
    defer c.deinit();
    var mock: Mock = .{};
    var why: pq.Why = .{};
    const w = try pq.read(&c, &mock, "lm_head", 2, 2, &why);
    const expected = [_]u16{ 0x8000, 0x3f81, 0x0001, 0xbf80 };
    var actual: [4]u16 = undefined;
    try w.expand(&actual);
    try t.expectEqualSlices(u16, &expected, &actual);
    try pq.reference(w, "lm_head", &expected, &why);
    mock.bytes[0] ^= 1;
    try t.expectError(error.ReferenceMismatch, pq.reference(w, "lm_head", &expected, &why));
    try t.expectError(error.BadLength, w.expand(actual[0..3]));
}

fn smallAdmission() !pq.Admission {
    var c = try admitted(168, false);
    // Scaled geometry keeps the real file fixture small; config admission above still uses the model's widths.
    c.shape.hidden = 32;
    c.shape.layers = 1;
    c.shape.mtp = 0;
    c.shape.vocab = 128;
    c.shape.dense_layers = 0;
    c.shape.experts = 8;
    c.shape.moe_inter = 32;
    c.shape.shared_inter = 32;
    c.shape.q_lora = 32;
    c.shape.kv_lora = 32;
    c.shape.rope = 0;
    c.shape.nope = 32;
    c.shape.v_dim = 32;
    c.shape.mla_heads = 1;
    c.shape.i_heads = 8;
    c.shape.i_dim = 32;
    return c;
}

test "GLM pack-quantized: real checkpoint inventory rejects surplus and duplicate tensors with fresh accounting" {
    var c = try smallAdmission();
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try f.image() });
    var buf: [160]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{dir.sub_path});
    var ck = try core.Checkpoint.openModel(a, t.io, path);
    defer ck.close();
    var why: pq.Why = .{};
    const v = try pq.verifyCheckpoint(&c, &ck, &why);
    try t.expectEqual(f.expected, v.checkpoint.total());
    try t.expectEqual(@as(usize, 0), ck.used.count());
    {
        var duplicate = try core.Checkpoint.openModel(a, t.io, path);
        defer duplicate.close();
        try duplicate.add(path, "model.safetensors");
        try t.expectError(error.UnexpectedTensor, pq.verifyCheckpoint(&c, &duplicate, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), "duplicate checkpoint tensor") != null);
    }
    // Existing used markers must not hide a surplus tensor on a second verification.
    const header = "{\"extra\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    var image: [8 + header.len + 2]u8 = @splat(0);
    std.mem.writeInt(u64, image[0..8], header.len, .little);
    @memcpy(image[8..][0..header.len], header);
    try dir.dir.writeFile(t.io, .{ .sub_path = "extra.safetensors", .data = &image });
    try ck.add(path, "extra.safetensors");
    _ = try ck.get("extra");
    try t.expectError(error.UnexpectedTensor, pq.verifyCheckpoint(&c, &ck, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "extra") != null);
}

test "GLM pack-quantized: prefix-filtered real checkpoints refuse hidden surplus and duplicate shards" {
    var c = try smallAdmission();
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try f.image() });
    const header = "{\"extra\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
    var image: [8 + header.len + 2]u8 = @splat(0);
    std.mem.writeInt(u64, image[0..8], header.len, .little);
    @memcpy(image[8..][0..header.len], header);
    try dir.dir.writeFile(t.io, .{ .sub_path = "model-extra.safetensors", .data = &image });
    var buf: [160]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{dir.sub_path});
    var why: pq.Why = .{};
    var whole = try core.Checkpoint.openModel(a, t.io, path);
    defer whole.close();
    try t.expectError(error.UnexpectedTensor, pq.verifyCheckpoint(&c, &whole, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "extra") != null);
    for (0..2) |copy| {
        // A second hidden shard duplicates the surplus tensor without adding any indexed names.
        if (copy == 1) try dir.dir.writeFile(t.io, .{ .sub_path = "model-extra-copy.safetensors", .data = &image });
        var filtered = try core.Checkpoint.openModelPrefixes(a, t.io, path, &.{ "model.", "lm_head." });
        defer filtered.close();
        try t.expectEqual(@as(usize, 0), filtered.scope.len);
        try t.expectEqual(2 + copy, filtered.files.items.len);
        try t.expect(filtered.has("model.embed_tokens.weight"));
        try t.expect(!filtered.has("extra"));
        try t.expectError(error.UnsupportedQuantization, pq.verifyCheckpoint(&c, &filtered, &why));
        try t.expect(std.mem.indexOf(u8, why.text(), "prefix-filtered") != null);
    }
}

test "GLM pack-quantized: snapshots preserve prefix filtering and unfiltered inventory acceptance" {
    var c = try smallAdmission();
    defer c.deinit();
    var f = try fixture.Fixture.init(&c);
    defer f.deinit();
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try f.image() });
    for ([_][]const []const u8{ &.{}, &.{ "model.", "lm_head." } }) |prefixes| {
        var ck: core.Checkpoint = .{ .gpa = a, .io = t.io };
        defer ck.close();
        try ck.files.ensureUnusedCapacity(a, 1);
        const file = try dir.dir.openFile(t.io, "model.safetensors", .{});
        ck.files.appendAssumeCapacity(try core.safetensors.File.openHandleSnapshot(
            a,
            t.io,
            file,
            "model.safetensors",
            prefixes,
        ));
        var why: pq.Why = .{};
        if (prefixes.len == 0) {
            const v = try pq.verifyCheckpoint(&c, &ck, &why);
            try t.expectEqual(f.expected, v.checkpoint.total());
        } else {
            try t.expectError(error.UnsupportedQuantization, pq.verifyCheckpoint(&c, &ck, &why));
            try t.expect(std.mem.indexOf(u8, why.text(), "prefix-filtered") != null);
        }
    }
}
