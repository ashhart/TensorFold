const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The Flash Next MTP head's device bytes beyond the main model's.
        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const round_rows = @import("cuda_mtp.zig").NS(S).round_rows;

        const dims = wt.dims;

        /// The split best's scratch: each warp's best and id bits, a counter a row.
        pub const split_bytes: usize = round_rows * 32 * 8 + round_rows * 32 * 4 + round_rows * 4;

        /// A shared projection's stored form: the affine pair, a whole BF16 tensor, or MXFP8 codes with their scales.
        pub const Format = enum { affine, bf16, mxfp8 };
        /// The head's routed experts as stored: NVFP4, block FP8, or fused BF16.
        pub const Routed = enum { nvfp4, fp8, bf16 };

        /// The head's shared expert on the device: width and each projection's form.
        pub const Shared = struct {
            width: usize,
            gate: Format = .affine,
            up: Format = .affine,
            down: Format = .affine,
        };

        /// Device bytes a shared projection of `n` rows by `k` takes in `form`.
        fn sharedBytes(n: usize, k: usize, form: Format) usize {
            const count = n * k;
            return switch (form) {
                .affine => count / 2 * 5 / 4,
                .bf16 => 2 * count,
                .mxfp8 => count + count / 32,
            };
        }

        /// Device bytes the head's weights take beyond the main model's.
        pub fn headBytes(format: Routed, shared: Shared) usize {
            const weights = 3 * wt.moe_w * dims;
            const routed = switch (format) {
                .nvfp4 => weights / 2 * 5 / 4,
                .fp8 => weights + 3 * (wt.moe_w / 128) * (dims / 128) * 4,
                .bf16 => weights * 2,
            };
            const gate_up = sharedBytes(shared.width, dims, shared.gate) + sharedBytes(shared.width, dims, shared.up);
            const experts = wt.experts_n * routed + gate_up + sharedBytes(dims, shared.width, shared.down);
            const attn = (wt.proj_n + dims) * dims / 2 * 5 / 4;
            const draft = 79_591 * dims / 2 * 5 / 4;
            return experts + attn + draft + 2 * dims * dims / 2 * 5 / 4 + @import("cuda_draw_batch.zig").NS(S).bytes + @import("cuda_draft_draw.zig").NS(S).scoreBytes(79_591) + split_bytes;
        }

        test "the head's bytes: NVFP4 experts as before, FP8 routed experts a byte a weight and their f32 block scales" {
            const before = (wt.experts_n + 1) * 3 * wt.moe_w * dims / 2 * 5 / 4 + (wt.proj_n + dims) * dims / 2 * 5 / 4 + 79_591 * dims / 2 * 5 / 4 + 2 * dims * dims / 2 * 5 / 4;
            try std.testing.expectEqual(@as(usize, 24_832), split_bytes);
            try std.testing.expectEqual(before + @import("cuda_draw_batch.zig").NS(S).bytes + @import("cuda_draft_draw.zig").NS(S).scoreBytes(79_591) + split_bytes, headBytes(.nvfp4, .{ .width = wt.moe_w }));
            // Each FP8 projection has one float scale per 128 x 128 block.
            try std.testing.expectEqual(wt.experts_n * 3 * (wt.moe_w * dims * 3 / 8 + (wt.moe_w / 128) * (dims / 128) * 4), headBytes(.fp8, .{ .width = wt.moe_w }) - headBytes(.nvfp4, .{ .width = wt.moe_w }));
            // fused BF16 routed experts: two bytes a weight against NVFP4's 5/8
            try std.testing.expectEqual(wt.experts_n * 3 * wt.moe_w * dims * 11 / 8, headBytes(.bf16, .{ .width = wt.moe_w }) - headBytes(.nvfp4, .{ .width = wt.moe_w }));
        }

        test "a 1280-wide shared expert adds its three projections" {
            // gate, up and down at 5/8 of a byte a weight over the extra rows a 1280-wide expert adds
            const added = 3 * (1280 - wt.moe_w) * dims / 2 * 5 / 4;
            try std.testing.expectEqual(sharedBytes(1280 - wt.moe_w, dims, .affine) * 3, added);
            try std.testing.expectEqual(added, headBytes(.nvfp4, .{ .width = 1280 }) - headBytes(.nvfp4, .{ .width = wt.moe_w }));
            try std.testing.expectEqual(added, headBytes(.fp8, .{ .width = 1280 }) - headBytes(.fp8, .{ .width = wt.moe_w }));
            // the routed experts' format moves the head by the same bytes at either shared width
            try std.testing.expectEqual(headBytes(.fp8, .{ .width = wt.moe_w }) - headBytes(.nvfp4, .{ .width = wt.moe_w }), headBytes(.fp8, .{ .width = 1280 }) - headBytes(.nvfp4, .{ .width = 1280 }));
        }

        test "the shared expert's bytes follow the form it is stored in: affine, BF16 and MXFP8 at both widths" {
            const bf16: Shared = .{ .width = 1280, .gate = .bf16, .up = .bf16, .down = .bf16 };
            const mxfp8: Shared = .{ .width = 1280, .gate = .mxfp8, .up = .mxfp8, .down = .mxfp8 };
            // Compare with a head that reserves no shared expert rows.
            try std.testing.expectEqual(@as(usize, 3 * dims * 1280 * 5 / 8), headBytes(.nvfp4, .{ .width = 1280 }) - headBytes(.nvfp4, .{ .width = 0 }));
            try std.testing.expectEqual(@as(usize, 3 * dims * 1280 * 2), headBytes(.nvfp4, bf16) - headBytes(.nvfp4, .{ .width = 0 }));
            try std.testing.expectEqual(@as(usize, 3 * dims * 1280 * 33 / 32), headBytes(.nvfp4, mxfp8) - headBytes(.nvfp4, .{ .width = 0 }));
            // The added rows use the corresponding bytes per weight.
            const affine_added = headBytes(.nvfp4, .{ .width = 1280 }) - headBytes(.nvfp4, .{ .width = wt.moe_w });
            const bf16_added = headBytes(.nvfp4, bf16) - headBytes(.nvfp4, .{ .width = wt.moe_w, .gate = .bf16, .up = .bf16, .down = .bf16 });
            const mxfp8_added = headBytes(.nvfp4, mxfp8) - headBytes(.nvfp4, .{ .width = wt.moe_w, .gate = .mxfp8, .up = .mxfp8, .down = .mxfp8 });
            const added = 3 * dims * (1280 - wt.moe_w);
            try std.testing.expectEqual(@as(usize, added * 2), bf16_added);
            try std.testing.expectEqual(@as(usize, added * 33 / 32), mxfp8_added);
            try std.testing.expectEqual(@as(usize, added * 11 / 8), bf16_added - affine_added);
            try std.testing.expectEqual(@as(usize, added * 13 / 32), mxfp8_added - affine_added);
            // one projection at another form is priced on its own
            const bf16_down: Shared = .{ .width = 1280, .gate = .mxfp8, .up = .mxfp8, .down = .bf16 };
            try std.testing.expectEqual(sharedBytes(dims, 1280, .bf16) - sharedBytes(dims, 1280, .mxfp8), headBytes(.nvfp4, bf16_down) - headBytes(.nvfp4, mxfp8));
        }
    };
}
