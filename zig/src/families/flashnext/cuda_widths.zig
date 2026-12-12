//! The routing width (experts a token takes) and the shared expert's width, chosen on load from config.json.
const std = @import("std");
const flashnext_geom = @import("cuda_shape.zig");

/// One shape set's routing and shared widths, so a second set (Qwen4-35B-A3B) is one more comptime instantiation.
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        /// One supported shape: the routed experts a token takes and the shared expert's intermediate width.
        pub const Widths = struct {
            top_k: usize,
            shared: usize,

            /// A row's slots in the expert outputs and their weights: the routed experts, then the shared expert.
            pub fn slots(w: Widths) usize {
                return w.top_k + 1;
            }

            pub fn isDefault(w: Widths) bool {
                return w.top_k == default.top_k and w.shared == default.shared;
            }
        };

        /// The shape the selected set holds: top-10 routing and a 640-wide shared expert.
        pub const default: Widths = .{ .top_k = S.top_k, .shared = S.shared };

        /// Every shape the CUDA path serves: the default, and top-5 routing with a 1280-wide shared expert.
        pub const supported = [_]Widths{ default, .{ .top_k = 5, .shared = 2 * S.moe_w } };

        /// A selection's result: the supported shape, or the name of the config field that has no supported value.
        pub const Selected = union(enum) { widths: Widths, field: []const u8 };

        /// config.json's Living Weights pocket: the neurons a taught folder adds to each shared expert's rows.
        pub const learned_key = "tensorfold_learned_neurons";
        /// The pocket counts a taught shared expert takes: whole 32-neuron groups, 128 at most.
        pub fn learnedOk(learned: i64) bool {
            return learned >= 0 and learned <= 128 and @mod(learned, 32) == 0;
        }

        /// The supported shape of `num_experts_per_tok` and `shared_expert_intermediate_size`.
        pub fn select(top_k: ?i64, shared: ?i64, learned: i64) Selected {
            // a pocket outside the rule is refused before the sum, which then cannot overflow
            if (!learnedOk(learned)) return .{ .field = learned_key };
            for (supported) |w| {
                if (top_k != @as(i64, @intCast(w.top_k))) continue;
                if (shared != @as(i64, @intCast(w.shared)) + learned) return .{ .field = "shared_expert_intermediate_size" };
                return .{ .widths = w };
            }
            return .{ .field = "num_experts_per_tok" };
        }

        /// Whether a shared expert of `rows` rows has a supported width (its gate_proj's rows).
        pub fn sharedSupported(rows: usize) bool {
            for (supported) |w| if (w.shared == rows) return true;
            return false;
        }

        /// The MTP layer's widths: the main layers' top-k, and its shared rows.
        pub fn mtp(main: Widths, shared_rows: usize) ?Widths {
            if (shared_rows != main.shared and shared_rows != S.moe_w) return null;
            return .{ .top_k = main.top_k, .shared = shared_rows };
        }

        /// Whether a captured kernel set can serve the shape: its `_topk_rows` is built for the default only.
        pub fn capturedServes(w: Widths) bool {
            return w.isDefault();
        }

        test "the default shape and the top-5 variant map to their compiled widths" {
            try std.testing.expectEqual(@as(usize, if (flashnext_geom.isQwen4Moe(S)) 9 else 11), default.slots());
            try std.testing.expectEqual(Selected{ .widths = default }, select(default.top_k, default.shared, 0));
            const five = select(5, default.shared * 2, 0).widths;
            try std.testing.expectEqual(Widths{ .top_k = 5, .shared = default.shared * 2 }, five);
            try std.testing.expectEqual(@as(usize, 6), five.slots());
            try std.testing.expect(!five.isDefault());
            try std.testing.expectEqual(Selected{ .widths = default }, select(default.top_k, default.shared + 64, 64));
        }

        test "a width outside the supported list is refused by its field's name" {
            const Case = struct { top_k: ?i64, shared: ?i64, field: []const u8 };
            for ([_]Case{
                .{ .top_k = 7, .shared = default.shared, .field = "num_experts_per_tok" },
                .{ .top_k = null, .shared = default.shared, .field = "num_experts_per_tok" },
                .{ .top_k = 5, .shared = default.shared, .field = "shared_expert_intermediate_size" },
                .{ .top_k = default.top_k, .shared = default.shared * 2, .field = "shared_expert_intermediate_size" },
                .{ .top_k = 5, .shared = null, .field = "shared_expert_intermediate_size" },
            }) |c| try std.testing.expectEqualStrings(c.field, select(c.top_k, c.shared, 0).field);
            try std.testing.expect(sharedSupported(default.shared) and sharedSupported(default.shared * 2));
            try std.testing.expect(!sharedSupported(default.shared + 32) and !sharedSupported(default.shared * 3));
        }

        test "a learned count outside the pocket's rule is refused by its field, never summed with a width" {
            try std.testing.expect(learnedOk(0) and learnedOk(32) and learnedOk(128));
            try std.testing.expect(!learnedOk(-32) and !learnedOk(40) and !learnedOk(160));
            for ([_]i64{ std.math.maxInt(i64), std.math.minInt(i64), 129, 40 }) |learned| {
                try std.testing.expect(!learnedOk(learned));
                try std.testing.expectEqualStrings(learned_key, select(10, 640, learned).field);
                try std.testing.expectEqualStrings(learned_key, select(5, 1280, learned).field);
            }
            // a count inside the rule still selects the taught width it describes
            try std.testing.expectEqual(default, select(default.top_k, default.shared + 64, 64).widths);
        }

        test "the MTP layer routes at the main layers' top-k with its own shared width, and another width is refused" {
            const five: Widths = .{ .top_k = 5, .shared = default.shared * 2 };
            try std.testing.expectEqual(Widths{ .top_k = 5, .shared = default.shared }, mtp(five, default.shared).?);
            try std.testing.expectEqual(five, mtp(five, five.shared).?);
            try std.testing.expectEqual(default, mtp(default, default.shared).?);
            try std.testing.expectEqual(@as(?Widths, null), mtp(five, default.shared + 32));
            try std.testing.expectEqual(@as(?Widths, null), mtp(default, five.shared));
        }

        test "a captured kernel set serves the default shape only" {
            try std.testing.expect(capturedServes(default));
            try std.testing.expect(!capturedServes(supported[1]));
        }

        test "the scratch is sized by the shape: a wider shared expert's three buffers, fewer slots' pairs" {
            const Scratch = @import("cuda_batch_state.zig").NS(S).Scratch;
            const cap = 64;
            const base = Scratch.bytes(cap, .{ .slots = default.slots(), .shared = default.shared });
            try std.testing.expectEqual(Scratch.bytes(cap, .{}), base);
            try std.testing.expectEqual(base + cap * default.shared * 2 * 3, Scratch.bytes(cap, .{ .slots = default.slots(), .shared = default.shared * 2 }));
            try std.testing.expect(Scratch.bytes(cap, .{ .slots = supported[1].slots(), .shared = default.shared }) < base);
        }

        test "the MTP head takes the widths the engine read, so config.json has one reader of the shape" {
            const head = @embedFile("cuda_mtp.zig");
            try std.testing.expect(std.mem.indexOf(u8, head, "main: engine_widths.Widths") != null);
            try std.testing.expect(std.mem.indexOf(u8, head, "widths.mtp(main, moe.shared_width)") != null);
            try std.testing.expect(std.mem.indexOf(u8, head, "widthsIn") == null);
            try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_lanes_load.zig"), "Head.init(gpa, io, driver, &own.stream, dir, e.widths)") != null);
            try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_mtp_check.zig"), "Head.init(gpa, io, driver, stream, model_dir, e.widths)") != null);
            // the standalone engine's reader asks the same selection, so its pocket rule holds there too
            try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_config.zig"), "switch (widthsOf(textOf(parsed.value.object)))") != null);
            try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_prompt.zig"), "widthsIn(gpa, io, e.model_dir)") != null);
        }
    };
}
