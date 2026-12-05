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
