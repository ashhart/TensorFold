//! Exercise the same split-MLA host assembler used before device upload.
const std = @import("std");
const st = @import("safetensors.zig");
const cfg = @import("config.zig");
const mla = @import("weights_mla.zig");
const assemble = mla.assembleMlaKvBFromMlx;
const refusal = error.InvalidCheckpoint;

const names = [_][]const u8{
    "layers.0.self_attn.embed_q.weight",
    "layers.0.self_attn.embed_q.scales",
    "layers.0.self_attn.embed_q.biases",
    "layers.0.self_attn.unembed_out.weight",
    "layers.0.self_attn.unembed_out.scales",
    "layers.0.self_attn.unembed_out.biases",
};

const Fixture = struct {
    data: [6][512]u8 = @splat(@splat(0)),
    tensors: [6]st.Tensor = undefined,
    affine: bool,

    fn init(affine: bool, dtype: st.DType) Fixture {
        return .{ .affine = affine, .tensors = @splat(.{ .bytes = &.{}, .dtype = dtype }) };
    }

    fn prepare(self: *Fixture) void {
        for (&self.tensors, 0..) |*t, i| {
            const weight = i % 3 == 0;
            const width: usize = if (t.dtype == .f32) 4 else 2;
            t.bytes = self.data[i][0..if (weight) (if (self.affine) 64 else 128 * width) else 16 * width];
            t.shape = if (weight) .{ 2, 8, 8, 0, 0, 0 } else .{ 2, 8, 1, 0, 0, 0 };
            t.rank = 3;
            if (weight and self.affine) t.dtype = .u32;
        }
    }

    fn run(self: *Fixture) ![256]u16 {
        const a = std.testing.allocator;
        var checkpoint: st.Checkpoint = .{ .a = a };
        defer checkpoint.tensors.deinit(a);
        for (names, self.tensors, 0..) |name, tensor, i| {
            if (self.affine or i % 3 == 0) try checkpoint.tensors.put(a, name, tensor);
        }
        const config = std.mem.zeroInit(cfg.ModelConfig, .{
            .num_heads = 2,
            .kv_lora_rank = 8,
            .qk_nope_head_dim = 8,
            .v_head_dim = 8,
        });
        var dst: [256]u16 = @splat(0xDEAD);
        try assemble(&checkpoint, "", 0, config, &dst);
        return dst;
    }
};

test "MLA honest affine and dense scalar layouts retain assembled bytes" {
    for ([_]st.DType{ .bf16, .f16, .f32 }) |dtype| {
        for ([_]bool{ false, true }) |affine| {
            var fixture = Fixture.init(affine, dtype);
            fixture.prepare();
            for (0..6) |i| {
                if ((affine and i % 3 != 2) or (!affine and i % 3 != 0)) continue;
                const width: usize = if (dtype == .f32) 4 else 2;
                var at: usize = 0;
                while (at < fixture.tensors[i].bytes.len) : (at += width) {
                    if (dtype == .f32) {
                        std.mem.writeInt(u32, fixture.data[i][at..][0..4], 0x3F800000, .little);
                    } else {
                        std.mem.writeInt(u16, fixture.data[i][at..][0..2], if (dtype == .bf16) 0x3F80 else 0x3C00, .little);
                    }
                }
            }
            try std.testing.expectEqual(@as([256]u16, @splat(0x3F80)), try fixture.run());
        }
    }
}

test "MLA refuses byte-short scale despite honest declared shape" {
    for ([_]usize{ 1, 4 }) |i| {
        var fixture = Fixture.init(true, .bf16);
        fixture.prepare();
        fixture.tensors[i].bytes = fixture.data[i][0..2];
        try std.testing.expectError(refusal, fixture.run());
    }
}

test "MLA refuses byte-short bias despite honest declared shape" {
    for ([_]usize{ 2, 5 }) |i| {
        var fixture = Fixture.init(true, .bf16);
        fixture.prepare();
        fixture.tensors[i].bytes = fixture.data[i][0..2];
        try std.testing.expectError(refusal, fixture.run());
    }
}

test "MLA refuses byte-short dense weight despite honest declared shape" {
    for ([_]usize{ 0, 3 }) |i| {
        var fixture = Fixture.init(false, .bf16);
        fixture.prepare();
        fixture.tensors[i].bytes = fixture.data[i][0..2];
        try std.testing.expectError(refusal, fixture.run());
    }
}

test "MLA refuses partial scalar payloads in either split projection" {
    for ([_]st.DType{ .bf16, .f16, .f32 }) |dtype| {
        for ([_]bool{ false, true }) |affine| {
            for (0..6) |i| {
                if ((affine and i % 3 == 0) or (!affine and i % 3 != 0)) continue;
                var fixture = Fixture.init(affine, dtype);
                fixture.prepare();
                fixture.tensors[i].bytes = fixture.data[i][0 .. fixture.tensors[i].bytes.len - 1];
                try std.testing.expectError(refusal, fixture.run());
            }
        }
    }
}

test "MLA refuses unsupported scalar dtype before either split reader" {
    for ([_]bool{ false, true }) |affine| {
        for (0..6) |i| {
            if ((affine and i % 3 == 0) or (!affine and i % 3 != 0)) continue;
            var fixture = Fixture.init(affine, .bf16);
            fixture.prepare();
            fixture.tensors[i].dtype = .other;
            try std.testing.expectError(refusal, fixture.run());
        }
    }
}

test "MLA refuses a partial packed word in either split projection" {
    for ([_]usize{ 0, 3 }) |i| {
        var fixture = Fixture.init(true, .bf16);
        fixture.prepare();
        fixture.tensors[i].bytes = fixture.data[i][0..63];
        try std.testing.expectError(refusal, fixture.run());
    }
}

const published_revisions = [_][]const u8{
    "mlx-community/GLM-4.7-Flash-4bit@1454cffb1a21737e162f508e5bc70be9def89276",
    "mlx-community/GLM-4.7-Flash-8bit@b3a202c6df57f7297fb351486938952352dcd25a",
};
const published_names = [_][]const u8{
    "model.layers.1.self_attn.embed_q.weight",
    "model.layers.1.self_attn.embed_q.scales",
    "model.layers.1.self_attn.embed_q.biases",
    "model.layers.1.self_attn.unembed_out.weight",
    "model.layers.1.self_attn.unembed_out.scales",
    "model.layers.1.self_attn.unembed_out.biases",
};

fn fixtureInt(object: std.json.Value, key: []const u8) usize {
    return @intCast(object.object.get(key).?.integer);
}

fn publishedAssembly(record: std.json.Value, short_index: ?usize) !void {
    const a = std.testing.allocator;
    const metadata = record.object.get("config").?;
    const quant = metadata.object.get("quantization").?;
    const bits = fixtureInt(quant, "bits");
    const gs = fixtureInt(quant, "group_size");
    try std.testing.expect(bits == 4 or bits == 8);
    try std.testing.expectEqual(@as(usize, 64), gs);
    const config = std.mem.zeroInit(cfg.ModelConfig, .{
        .num_heads = fixtureInt(metadata, "num_attention_heads"),
        .kv_lora_rank = fixtureInt(metadata, "kv_lora_rank"),
        .qk_nope_head_dim = fixtureInt(metadata, "qk_nope_head_dim"),
        .v_head_dim = fixtureInt(metadata, "v_head_dim"),
    });
    var checkpoint: st.Checkpoint = .{ .a = a };
    defer checkpoint.tensors.deinit(a);
    var payloads: [6][]u8 = @splat(&.{});
    defer for (payloads) |payload| a.free(payload);
    const headers = record.object.get("layer1_tensors").?.object;
    for (published_names, 0..) |name, i| {
        const header = headers.get(name).?;
        const dtype = header.object.get("dtype").?.string;
        const is_packed = i % 3 == 0;
        try std.testing.expectEqualStrings(if (is_packed) "U32" else "BF16", dtype);
        const dims = header.object.get("shape").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), dims.len);
        var shape: [6]usize = @splat(0);
        var count: usize = 1;
        for (dims, 0..) |dim, j| {
            shape[j] = @intCast(dim.integer);
            count *= shape[j];
        }
        const bytes = fixtureInt(header, "bytes");
        try std.testing.expectEqual(count * @as(usize, if (is_packed) 4 else 2), bytes);
        const k = if (i < 3) config.qk_nope_head_dim else config.kv_lora_rank;
        try std.testing.expectEqual(if (is_packed) k * bits / 32 else k / gs, shape[2]);
        payloads[i] = try a.alloc(u8, bytes);
        @memset(payloads[i], 0);
        var at: usize = 0;
        if (is_packed) {
            const codes: u32 = if (bits == 4) 0x11111111 else 0x01010101;
            while (at < bytes) : (at += 4) std.mem.writeInt(u32, payloads[i][at..][0..4], codes, .little);
        } else {
            while (at < bytes) : (at += 2) std.mem.writeInt(u16, payloads[i][at..][0..2], 0x3F80, .little);
        }
        const length = bytes - @intFromBool(short_index != null and short_index.? == i);
        try checkpoint.tensors.put(a, name, .{ .bytes = payloads[i][0..length], .dtype = if (is_packed) .u32 else .bf16, .shape = shape, .rank = 3 });
    }
    const rows = config.num_heads * (config.qk_nope_head_dim + config.v_head_dim);
    const dst = try a.alloc(u16, rows * config.kv_lora_rank);
    defer a.free(dst);
    @memset(dst, 0xDEAD);
    if (short_index != null) {
        try std.testing.expectError(refusal, assemble(&checkpoint, "model.", 1, config, dst.ptr));
    } else {
        try assemble(&checkpoint, "model.", 1, config, dst.ptr);
        for (dst) |value| try std.testing.expectEqual(@as(u16, 0x4000), value);
    }
}

test "MLA published GLM4.7 Flash 4bit and 8bit headers accept exact payload capacities" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mla_published_fixture").json, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.value.object.count());
    for (published_revisions) |revision| try publishedAssembly(parsed.value.object.get(revision).?, null);
}

test "MLA published headers refuse one byte short in every weight scale and bias projection" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, @import("mla_published_fixture").json, .{});
    defer parsed.deinit();
    for (published_revisions) |revision| {
        for (0..published_names.len) |i| try publishedAssembly(parsed.value.object.get(revision).?, i);
    }
}
