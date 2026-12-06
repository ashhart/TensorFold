const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The checkpoint's config.json against what the CUDA path is built for.

        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const widths = @import("cuda_widths.zig").NS(S);
        const h = @import("cuda_config_helpers.zig");
        const rope_mod = @import("cuda_config_rope.zig").NS(S);

        /// One config field and the value the kernels and buffers assume.
        const Want = struct { name: []const u8, value: i64 };

        /// The text config's shapes the CUDA path's constants hold.
        const shapes = [_]Want{
            .{ .name = "hidden_size", .value = wt.dims },
            .{ .name = "num_hidden_layers", .value = wt.layers_n },
            .{ .name = "full_attention_interval", .value = 4 },
            .{ .name = "vocab_size", .value = wt.vocab },
            .{ .name = "num_attention_heads", .value = wt.q_heads },
            .{ .name = "num_key_value_heads", .value = wt.kv_heads },
            .{ .name = "head_dim", .value = wt.head_dim },
            .{ .name = "num_experts", .value = wt.experts_n },
            .{ .name = "moe_intermediate_size", .value = wt.moe_w },
            .{ .name = "hc_count", .value = wt.streams },
            .{ .name = "hc_lowrank", .value = wt.low },
            .{ .name = "linear_num_key_heads", .value = gdn.nk },
            .{ .name = "linear_num_value_heads", .value = gdn.nv },
            .{ .name = "linear_key_head_dim", .value = gdn.dk },
            .{ .name = "linear_value_head_dim", .value = gdn.dv },
            .{ .name = "linear_conv_kernel_dim", .value = gdn.taps },
            .{ .name = "indexer_n_heads", .value = wt.index_heads },
            .{ .name = "indexer_head_dim", .value = wt.index_dim },
            .{ .name = "indexer_compress_ratio", .value = wt.index_ratio },
            .{ .name = "mtp_num_hidden_layers", .value = 1 },
        };

        /// RoPE's base: Scratch.inv's 10,000,000 (the Python engine's default when the config names none).
        pub const rope_theta: f64 = rope_mod.rope_theta;
        /// The rotated share of a head: 64 of 256 features, `wt.half` pairs.
        pub const partial_rotary: f64 = rope_mod.partial_rotary;

        /// Settings the kernels fix, absent meaning the value they assume: a whole number, a float, a word or a flag.
        const Fixed = h.Fixed;

        /// The text config's semantic settings the evaluation hard-codes.
        const fixed = [_]Fixed{
            .{ .name = "output_gate_type", .value = .{ .word = "sigmoid" } },
            .{ .name = "hidden_act", .value = .{ .word = "silu" } },
            .{ .name = "attention_bias", .value = .{ .flag = false } },
            .{ .name = "attn_output_gate", .value = .{ .flag = true } },
            .{ .name = "norm_topk_prob", .value = .{ .flag = true } },
            .{ .name = "mamba_ssm_dtype", .value = .{ .word = "float32" } },
            .{ .name = "tie_word_embeddings", .value = .{ .flag = false } },
            .{ .name = "mtp_use_dedicated_embeddings", .value = .{ .flag = false } },
            .{ .name = "indexer_budget", .value = .{ .int = wt.index_top * wt.index_ratio } },
            .{ .name = "indexer_kv_heads", .value = .{ .int = 1 } },
            .{ .name = "ple_embed_dim", .value = .{ .int = wt.dims } },
            .{ .name = "ple_conv_kernel_size", .value = .{ .int = 4 } },
            .{ .name = "ngram_size", .value = .{ .int = 3 } },
        };

        const int = h.int;
        const float = h.float;
        const object = h.object;
        /// A value present and not null.
        const given = h.given;
        const holds = h.holds;

        /// The first config value that differs from what the CUDA path serves, or null when every one matches.
        pub fn mismatch(text: std.json.ObjectMap, quant: ?std.json.ObjectMap) ?[]const u8 {
            const q = quant orelse return "quantization";
            if (int(q, "bits") != 4) return "quantization.bits";
            if (int(q, "group_size") != 32) return "quantization.group_size";
            if (q.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return "quantization.mode";
            if (geometry(text)) |field| return field;
            // the MLX path's experts and captured kernels route top-10 with a 640-wide shared expert only
            return if (widthsOf(text).widths.isDefault()) null else "num_experts_per_tok";
        }

        /// The routing and shared widths `text` names: a supported shape, or the field whose value has none.
        pub fn widthsOf(text: std.json.ObjectMap) widths.Selected {
            return widths.select(int(text, "num_experts_per_tok"), int(text, "shared_expert_intermediate_size"), int(text, learned_key) orelse 0);
        }

        fn geometry(text: std.json.ObjectMap) ?[]const u8 {
            // a folder Living Weights taught widens the shared expert by its pocket
            const learned = int(text, learned_key) orelse 0;
            if (!widths.learnedOk(learned)) return learned_key;
            for (shapes) |w| if (int(text, w.name) != w.value) return w.name;
            switch (widthsOf(text)) {
                .field => |field| return field,
                .widths => {},
            }
            return semantics(text);
        }

        pub const Mode = enum { affine, modelopt, tfq3, fp8 };

        fn tfq3Mismatch(text: std.json.ObjectMap, quant: ?std.json.ObjectMap) ?[]const u8 {
            if (quant) |q| {
                const bits = int(q, "bits") orelse return "quantization.bits";
                if (bits != 4 and bits != 8) return "quantization.bits";
                if (int(q, "group_size") != 32) return "quantization.group_size";
                if (q.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return "quantization.mode";
            }
            return geometry(text);
        }

        fn projection(q: std.json.ObjectMap, name: []const u8, algo: []const u8, group: i64) bool {
            const p = object(q, name) orelse return false;
            return holds(p.get("quant_algo") orelse return false, .{ .word = algo }) and int(p, "group_size") == group;
        }

        fn modeloptMismatch(text: std.json.ObjectMap, quant: std.json.ObjectMap) ?[]const u8 {
            if (!holds(quant.get("quant_method") orelse return "quantization_config.quant_method", .{ .word = "modelopt" })) return "quantization_config.quant_method";
            if (!holds(quant.get("quant_algo") orelse return "quantization_config.quant_algo", .{ .word = "MIXED_PRECISION" })) return "quantization_config.quant_algo";
            if (given(quant, "kv_cache_quant_algo") != null) return "quantization_config.kv_cache_quant_algo";
            if (geometry(text)) |field| return field;
            const entries = object(quant, "quantized_layers") orelse return "quantization_config.quantized_layers";
            var buf: [256]u8 = undefined;
            for (0..wt.layers_n) |layer| {
                const routed = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.mlp.experts", .{layer}) catch unreachable;
                if (!projection(entries, routed, "NVFP4", 16)) return "quantization_config.routed_experts";
                const p = object(entries, routed).?;
                if (given(p, "weight_scale_encoding")) |encoding| if (!holds(encoding, .{ .word = "csf" })) return "quantization_config.weight_scale_encoding";
                // each projection MXFP8/32 (FP4-Local) or unlisted (BF16, NVFP4); stitched one or other
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| {
                    if (declared(entries, layer, "mlp.shared_expert", &.{part}) == null) return "quantization_config.shared_expert";
                }
                const linear = wt.linearLayer(layer);
                const prefix = if (linear) "linear_attn" else "self_attn";
                const stitched: []const []const u8 = if (linear) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj" };
                if (declared(entries, layer, prefix, stitched) == null) return "quantization_config.attention_projection";
                if (declared(entries, layer, prefix, &.{if (linear) "out_proj" else "o_proj"}) == null) return "quantization_config.attention_projection";
            }
            return null;
        }

        /// FP8 is the official Qwen4-35B-A3B export; Flash Next's are modelopt/affine/tfq3.
        pub fn fp8Admitted() bool {
            return flashnext_geom.admitsFp8(S);
        }

        pub fn isFp8(qc: ?std.json.ObjectMap) bool {
            const q = qc orelse return false;
            const m = q.get("quant_method") orelse return false;
            return holds(m, .{ .word = "fp8" });
        }

        /// The FP8 checkpoint: block FP8 E4M3, 128x128 weight_scale_inv, dynamic activations.
        pub fn fp8Mismatch(text: std.json.ObjectMap, quant: std.json.ObjectMap) ?[]const u8 {
            if (!holds(quant.get("quant_method") orelse return "quantization_config.quant_method", .{ .word = "fp8" })) return "quantization_config.quant_method";
            if (given(quant, "kv_cache_quant_algo") != null) return "quantization_config.kv_cache_quant_algo";
            const bs = given(quant, "weight_block_size") orelse return "quantization_config.weight_block_size";
            if (bs != .array or bs.array.items.len != 2 or !holds(bs.array.items[0], .{ .int = 128 }) or !holds(bs.array.items[1], .{ .int = 128 })) return "quantization_config.weight_block_size";
            return geometry(text);
        }

        /// One loaded projection's parts: all MXFP8/32, or none listed (BF16); null when mixed or another format.
        fn declared(entries: std.json.ObjectMap, layer: usize, prefix: []const u8, parts: []const []const u8) ?enum { mxfp8, bf16 } {
            var listed: usize = 0;
            var buf: [256]u8 = undefined;
            for (parts) |part| {
                const name = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.{s}.{s}", .{ layer, prefix, part }) catch unreachable;
                if (entries.get(name) == null) continue;
                if (!projection(entries, name, "MXFP8", 32)) return null;
                listed += 1;
            }
            return if (listed == 0) .bf16 else if (listed == parts.len) .mxfp8 else null;
        }

        /// The neurons a Living Weights pocket adds to each shared expert.
        const learned_key = widths.learned_key;

        /// The first semantic setting the kernels would ignore.
        pub fn semantics(text: std.json.ObjectMap) ?[]const u8 {
            const eps = float(given(text, "rms_norm_eps") orelse return "rms_norm_eps") orelse return "rms_norm_eps";
            if (@as(f32, @floatCast(eps)) != wt.eps) return "rms_norm_eps"; // the kernels take eps as fp32
            for (fixed) |f| if (given(text, f.name)) |v| if (!holds(v, f.value)) return f.name;
            if (rope(text)) |field| return field;
            if (given(text, "layer_types")) |v| {
                if (v != .array or v.array.items.len != wt.layers_n) return "layer_types";
                for (v.array.items, 0..) |kind, i| {
                    const want = if (wt.linearLayer(i)) "linear_attention" else "full_attention";
                    if (!holds(kind, .{ .word = want })) return "layer_types";
                }
            }
            const ple = given(text, "ple_layer_ids") orelse return "ple_layer_ids";
            if (ple != .array or ple.array.items.len != 1 or !holds(ple.array.items[0], .{ .int = wt.ple_layer + 1 })) return "ple_layer_ids";
            if (object(text, "mtp")) |m| {
                if (given(m, "rope_theta")) |v| if (float(v) != rope_theta) return "mtp.rope_theta";
                if (given(m, "num_hidden_layers")) |v| if (!holds(v, .{ .int = 1 })) return "mtp.num_hidden_layers";
                if (given(m, "layer_types")) |v| {
                    if (v != .array or v.array.items.len != 1 or !holds(v.array.items[0], .{ .word = "full_attention" })) return "mtp.layer_types";
                }
            }
            return null;
        }

        const rope = rope_mod.rope;

        /// Reads `dir`/config.json; error.UnsupportedCheckpoint names the field in a log line when one differs.
        pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
            _ = try read(gpa, io, dir);
        }

        pub fn mode(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Mode {
            return (try read(gpa, io, dir)).mode;
        }

        /// What a checked config.json selects: the quantization's mode and the routing and shared widths.
        pub const Checked = struct { mode: Mode, widths: widths.Widths };

        pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checked {
            const parsed = try parse(gpa, io, dir);
            defer parsed.deinit();
            const root = parsed.value.object;
            const text = textOf(root);
            const quant = if (root.get("quantization")) |v| (if (v == .object) v.object else null) else null;
            const is_tfq3 = @import("cuda_tfq3.zig").NS(S).isTfq3(gpa, io, dir);
            const qc = object(root, "quantization_config");
            const selected: Mode = if (is_tfq3) .tfq3 else if (quant != null) .affine else if (fp8Admitted() and isFp8(qc)) .fp8 else .modelopt;
            var field = switch (selected) {
                .tfq3 => tfq3Mismatch(text, quant),
                .affine => mismatch(text, quant),
                .modelopt => if (qc) |q| modeloptMismatch(text, q) else "quantization",
                .fp8 => if (qc) |q| fp8Mismatch(text, q) else "quantization",
            };
            if (field == null) if (given(root, "tie_word_embeddings")) |v| if (!holds(v, .{ .flag = false })) {
                field = "tie_word_embeddings";
            };
            if (field == null) return .{ .mode = selected, .widths = widthsOf(text).widths };
            std.log.err("flashnext: config.json's {s} differs from the supported Flash Next CUDA layout", .{field.?});
            return error.UnsupportedCheckpoint;
        }

        /// The routing and shared widths `dir`/config.json selects; else refused by name.
        pub fn widthsIn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !widths.Widths {
            const parsed = try parse(gpa, io, dir);
            defer parsed.deinit();
            switch (widthsOf(textOf(parsed.value.object))) {
                .widths => |w| return w,
                .field => |field| {
                    std.log.err("flashnext: config.json's {s} differs from the supported Flash Next CUDA layout", .{field});
                    return error.UnsupportedCheckpoint;
                },
            }
        }

        fn parse(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.Parsed(std.json.Value) {
            const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
            defer gpa.free(path);
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
            defer gpa.free(bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
            if (parsed.value != .object) {
                parsed.deinit();
                return error.UnsupportedCheckpoint;
            }
            return parsed;
        }

        fn textOf(root: std.json.ObjectMap) std.json.ObjectMap {
            return if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
        }

        /// The served config's text fields, as the checked-in checkpoint has them.
        fn served(gpa: std.mem.Allocator, text: *std.json.ObjectMap, rope_params: *std.json.ObjectMap, mtp: *std.json.ObjectMap, kinds: *std.json.Array, ple: *std.json.Array) !void {
            for (shapes) |w| try text.put(gpa, w.name, .{ .integer = w.value });
            try text.put(gpa, "num_experts_per_tok", .{ .integer = @intCast(widths.default.top_k) });
            try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = @intCast(widths.default.shared) });
            try text.put(gpa, "rms_norm_eps", .{ .float = 1e-06 });
            try text.put(gpa, "output_gate_type", .{ .string = "sigmoid" });
            try text.put(gpa, "hidden_act", .{ .string = "silu" });
            try text.put(gpa, "attention_bias", .{ .bool = false });
            try text.put(gpa, "partial_rotary_factor", .{ .float = 0.25 });
            try text.put(gpa, "indexer_budget", .{ .integer = 2048 });
            try text.put(gpa, "ple_conv_kernel_size", .{ .integer = 4 });
            try text.put(gpa, "ngram_size", .{ .integer = 3 });
            for (0..wt.layers_n) |i| try kinds.append(.{ .string = if (wt.linearLayer(i)) "linear_attention" else "full_attention" });
            try text.put(gpa, "layer_types", .{ .array = kinds.* });
            try ple.append(.{ .integer = 2 });
            try text.put(gpa, "ple_layer_ids", .{ .array = ple.* });
            try rope_params.put(gpa, "rope_theta", .{ .integer = 10_000_000 });
            try rope_params.put(gpa, "partial_rotary_factor", .{ .float = 0.25 });
            try rope_params.put(gpa, "type", .{ .string = "default" });
            try text.put(gpa, "rope_parameters", .{ .object = rope_params.* });
            try mtp.put(gpa, "rope_theta", .{ .integer = 10_000_000 });
            try text.put(gpa, "mtp", .{ .object = mtp.* });
        }

        test "the served shapes pass and a 6-bit checkpoint or another width is named" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(gpa);
            var ple: std.json.Array = .init(gpa);
            try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(gpa, "bits", .{ .integer = 4 });
            try quant.put(gpa, "group_size", .{ .integer = 32 });
            try std.testing.expectEqual(@as(?[]const u8, null), mismatch(text, quant));
            try quant.put(gpa, "bits", .{ .integer = 6 });
            try std.testing.expectEqualStrings("quantization.bits", mismatch(text, quant).?);
            try quant.put(gpa, "bits", .{ .integer = 4 });
            try text.put(gpa, "hidden_size", .{ .integer = 4096 });
            try std.testing.expectEqualStrings("hidden_size", mismatch(text, quant).?);
            try std.testing.expectEqualStrings("quantization", mismatch(text, null).?);
        }

        test "a top-5 config with a 1280-wide shared expert selects that shape, and the MLX path refuses it by name" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(gpa);
            var ple: std.json.Array = .init(gpa);
            try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
            try std.testing.expectEqual(widths.default, widthsOf(text).widths);
            try text.put(gpa, "num_experts_per_tok", .{ .integer = 5 });
            try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = 1280 });
            try std.testing.expectEqual(@as(?[]const u8, null), geometry(text));
            try std.testing.expectEqual(widths.Widths{ .top_k = 5, .shared = 1280 }, widthsOf(text).widths);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(gpa, "bits", .{ .integer = 4 });
            try quant.put(gpa, "group_size", .{ .integer = 32 });
            try std.testing.expectEqualStrings("num_experts_per_tok", mismatch(text, quant).?);
            try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = 640 });
            try std.testing.expectEqualStrings("shared_expert_intermediate_size", geometry(text).?);
            try text.put(gpa, "num_experts_per_tok", .{ .integer = 8 });
            try std.testing.expectEqualStrings("num_experts_per_tok", geometry(text).?);
        }

        test "a taught folder's wider shared expert passes with its pocket's count, and not without it" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(gpa);
            var ple: std.json.Array = .init(gpa);
            try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(gpa, "bits", .{ .integer = 4 });
            try quant.put(gpa, "group_size", .{ .integer = 32 });
            try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = wt.moe_w + 64 });
            try std.testing.expectEqualStrings("shared_expert_intermediate_size", mismatch(text, quant).?);
            try text.put(gpa, learned_key, .{ .integer = 64 });
            try std.testing.expectEqual(@as(?[]const u8, null), mismatch(text, quant));
            try text.put(gpa, learned_key, .{ .integer = 40 });
            try std.testing.expectEqualStrings(learned_key, mismatch(text, quant).?);
        }

        test "the standalone width read takes a taught pocket count and its selection refuses the signed maximum" {
            const io = std.testing.io;
            const gpa = std.testing.allocator;
            // a folder taught 64 neurons: 704 shared rows, read from config.json as the standalone engine reads it
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const taught =
                \\{"text_config": {"num_experts_per_tok": 10, "shared_expert_intermediate_size": 704, "tensorfold_learned_neurons": 64}}
            ;
            try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = taught });
            const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
            defer gpa.free(dir);
            try std.testing.expectEqual(widths.default, try widthsIn(gpa, io, dir));
            // the same fields with the signed maximum: the selection names the field
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa,
                \\{"num_experts_per_tok": 10, "shared_expert_intermediate_size": 640, "tensorfold_learned_neurons": 9223372036854775807}
            , .{});
            defer parsed.deinit();
            try std.testing.expectEqualStrings(learned_key, widthsOf(parsed.value.object).field);
        }

        test "a changed epsilon, RoPE, gate, activation or layer role is refused by name" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            const Change = struct { field: []const u8, value: std.json.Value, refused: []const u8 };
            const changes = [_]Change{
                .{ .field = "rms_norm_eps", .value = .{ .float = 1e-5 }, .refused = "rms_norm_eps" },
                .{ .field = "output_gate_type", .value = .{ .string = "silu" }, .refused = "output_gate_type" },
                .{ .field = "hidden_act", .value = .{ .string = "gelu" }, .refused = "hidden_act" },
                .{ .field = "attention_bias", .value = .{ .bool = true }, .refused = "attention_bias" },
                .{ .field = "attn_output_gate", .value = .{ .bool = false }, .refused = "attn_output_gate" },
                .{ .field = "norm_topk_prob", .value = .{ .bool = false }, .refused = "norm_topk_prob" },
                .{ .field = "rope_scaling", .value = .{ .string = "yarn" }, .refused = "rope_scaling" },
                .{ .field = "indexer_budget", .value = .{ .integer = 4096 }, .refused = "indexer_budget" },
                .{ .field = "ngram_size", .value = .{ .integer = 4 }, .refused = "ngram_size" },
                .{ .field = "ple_layer_ids", .value = .{ .array = .init(gpa) }, .refused = "ple_layer_ids" },
                .{ .field = "layer_types", .value = .{ .array = .init(gpa) }, .refused = "layer_types" },
            };
            for (changes) |c| {
                var text: std.json.ObjectMap = .empty;
                var rope_params: std.json.ObjectMap = .empty;
                var mtp: std.json.ObjectMap = .empty;
                var kinds: std.json.Array = .init(gpa);
                var ple: std.json.Array = .init(gpa);
                try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
                try std.testing.expectEqual(@as(?[]const u8, null), semantics(text));
                try text.put(gpa, c.field, c.value);
                try std.testing.expectEqualStrings(c.refused, semantics(text) orelse "accepted");
            }
        }

        test "each layer's label is exactly the role the kernels run: a sliding or misspelt one is refused" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            const full = 3; // the first full-attention layer
            try std.testing.expect(!wt.linearLayer(full) and wt.linearLayer(0));
            const Case = struct { layer: usize, label: []const u8 };
            const cases = [_]Case{
                .{ .layer = full, .label = "sliding_attention" },
                .{ .layer = full, .label = "attention" },
                .{ .layer = full, .label = "Full_Attention" },
                .{ .layer = wt.layers_n - 1, .label = "sliding_attention" },
                .{ .layer = 0, .label = "full_attention" },
                .{ .layer = 0, .label = "sliding_attention" },
            };
            for (cases) |c| {
                var text: std.json.ObjectMap = .empty;
                var rope_params: std.json.ObjectMap = .empty;
                var mtp: std.json.ObjectMap = .empty;
                var kinds: std.json.Array = .init(gpa);
                var ple: std.json.Array = .init(gpa);
                try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
                try std.testing.expectEqual(@as(?[]const u8, null), semantics(text));
                kinds.items[c.layer] = .{ .string = c.label };
                try text.put(gpa, "layer_types", .{ .array = kinds });
                try std.testing.expectEqualStrings("layer_types", semantics(text) orelse "accepted");
            }
        }

        test "RoPE's base and type inside rope_parameters, and the MTP layer's base, are checked too" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            const Case = struct { in_mtp: bool, field: []const u8, value: std.json.Value, refused: []const u8 };
            const cases = [_]Case{
                .{ .in_mtp = false, .field = "rope_theta", .value = .{ .integer = 1_000_000 }, .refused = "rope_theta" },
                .{ .in_mtp = false, .field = "partial_rotary_factor", .value = .{ .float = 0.5 }, .refused = "partial_rotary_factor" },
                .{ .in_mtp = false, .field = "type", .value = .{ .string = "yarn" }, .refused = "rope_parameters.rope_type" },
                .{ .in_mtp = false, .field = "factor", .value = .{ .float = 4 }, .refused = "rope_parameters.factor" },
                .{ .in_mtp = true, .field = "rope_theta", .value = .{ .integer = 5_000_000 }, .refused = "mtp.rope_theta" },
                .{ .in_mtp = true, .field = "layer_types", .value = .{ .array = .init(gpa) }, .refused = "mtp.layer_types" },
            };
            for (cases) |c| {
                var text: std.json.ObjectMap = .empty;
                var rope_params: std.json.ObjectMap = .empty;
                var mtp: std.json.ObjectMap = .empty;
                var kinds: std.json.Array = .init(gpa);
                var ple: std.json.Array = .init(gpa);
                try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
                if (c.in_mtp) {
                    try mtp.put(gpa, c.field, c.value);
                    try text.put(gpa, "mtp", .{ .object = mtp });
                } else {
                    try rope_params.put(gpa, c.field, c.value);
                    try text.put(gpa, "rope_parameters", .{ .object = rope_params });
                }
                try std.testing.expectEqualStrings(c.refused, semantics(text) orelse "accepted");
            }
        }

        test "mixed precision requires every routed, shared and attention declaration and refuses altered formats" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(a);
            var ple: std.json.Array = .init(a);
            try served(a, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(a, "quant_method", .{ .string = "modelopt" });
            try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
            var entries: std.json.ObjectMap = .empty;
            for (0..wt.layers_n) |layer| {
                const routed = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer});
                var nv: std.json.ObjectMap = .empty;
                try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
                try nv.put(a, "group_size", .{ .integer = 16 });
                try nv.put(a, "weight_scale_encoding", .{ .string = "csf" });
                try entries.put(a, routed, .{ .object = nv });
                const prefix = if (wt.linearLayer(layer)) "linear_attn" else "self_attn";
                const parts: []const []const u8 = if (wt.linearLayer(layer)) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj" };
                for (parts) |part| try addMxfp8(a, &entries, layer, prefix, part);
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| try addMxfp8(a, &entries, layer, "mlp.shared_expert", part);
            }
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(modeloptMismatch(text, quant) == null);
            const cases = [_]struct { name: []const u8, field: []const u8, value: std.json.Value, refused: []const u8 }{
                .{ .name = "model.language_model.layers.47.mlp.experts", .field = "group_size", .value = .{ .integer = 32 }, .refused = "quantization_config.routed_experts" },
                .{ .name = "model.language_model.layers.0.mlp.experts", .field = "weight_scale_encoding", .value = .{ .string = "other" }, .refused = "quantization_config.weight_scale_encoding" },
                .{ .name = "model.language_model.layers.17.mlp.shared_expert.down_proj", .field = "quant_algo", .value = .{ .string = "NVFP4" }, .refused = "quantization_config.shared_expert" },
                .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b", .field = "group_size", .value = .{ .integer = 16 }, .refused = "quantization_config.attention_projection" },
                .{ .name = "model.language_model.layers.47.self_attn.indexer.index_qk_proj", .field = "quant_algo", .value = .{ .string = "FP8" }, .refused = "quantization_config.attention_projection" },
            };
            for (cases) |c| {
                const entry = entries.getPtr(c.name).?;
                const original = entry.object.get(c.field).?;
                try entry.object.put(a, c.field, c.value);
                try std.testing.expectEqualStrings(c.refused, modeloptMismatch(text, quant) orelse "accepted");
                try entry.object.put(a, c.field, original);
            }
            try quant.put(a, "kv_cache_quant_algo", .{ .string = "FP8" });
            try std.testing.expectEqualStrings("quantization_config.kv_cache_quant_algo", modeloptMismatch(text, quant).?);
            try quant.put(a, "kv_cache_quant_algo", .null);
            try std.testing.expect(modeloptMismatch(text, quant) == null);
            // a projection loaded alone may be BF16 (unlisted); a stitched group may not mix MXFP8 and BF16 parts
            _ = entries.swapRemove("model.language_model.layers.47.self_attn.o_proj");
            _ = entries.swapRemove("model.language_model.layers.3.mlp.shared_expert.up_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(modeloptMismatch(text, quant) == null);
            _ = entries.swapRemove("model.language_model.layers.47.self_attn.k_proj");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", modeloptMismatch(text, quant).?);
            try addMxfp8(a, &entries, 47, "self_attn", "k_proj");
            _ = entries.swapRemove("model.language_model.layers.0.linear_attn.in_proj_a");
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.attention_projection", modeloptMismatch(text, quant).?);
        }

        test "NVIDIA's NVFP4 layout passes: routed experts NVFP4 with plain scales, every other projection BF16 (unlisted)" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var text: std.json.ObjectMap = .empty;
            var rope_params: std.json.ObjectMap = .empty;
            var mtp: std.json.ObjectMap = .empty;
            var kinds: std.json.Array = .init(a);
            var ple: std.json.Array = .init(a);
            try served(a, &text, &rope_params, &mtp, &kinds, &ple);
            var quant: std.json.ObjectMap = .empty;
            try quant.put(a, "quant_method", .{ .string = "modelopt" });
            try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
            var entries: std.json.ObjectMap = .empty;
            for (0..wt.layers_n) |layer| {
                var nv: std.json.ObjectMap = .empty;
                try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
                try nv.put(a, "group_size", .{ .integer = 16 });
                try entries.put(a, try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer}), .{ .object = nv });
            }
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expect(modeloptMismatch(text, quant) == null);
            // one shared projection declared in another format is still refused
            var nv: std.json.ObjectMap = .empty;
            try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
            try nv.put(a, "group_size", .{ .integer = 16 });
            try entries.put(a, "model.language_model.layers.5.mlp.shared_expert.gate_proj", .{ .object = nv });
            try quant.put(a, "quantized_layers", .{ .object = entries });
            try std.testing.expectEqualStrings("quantization_config.shared_expert", modeloptMismatch(text, quant).?);
        }

        fn addMxfp8(a: std.mem.Allocator, entries: *std.json.ObjectMap, layer: usize, prefix: []const u8, part: []const u8) !void {
            var p: std.json.ObjectMap = .empty;
            try p.put(a, "quant_algo", .{ .string = "MXFP8" });
            try p.put(a, "group_size", .{ .integer = 32 });
            const name = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.{s}.{s}", .{ layer, prefix, part });
            try entries.put(a, name, .{ .object = p });
        }

        test "fp8 is admitted only with the qwen4_moe set, and a wrong block shape is refused" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const gpa = arena.allocator();
            try std.testing.expect(!fp8Admitted()); // flashnext: no fp8 export
            try std.testing.expect(flashnext_geom.admitsFp8(flashnext_geom.qwen4_moe));
            try std.testing.expect(!isFp8(null));
            var qc: std.json.ObjectMap = .empty;
            try std.testing.expect(!isFp8(qc));
            try qc.put(gpa, "quant_method", .{ .string = "fp8" });
            try std.testing.expect(isFp8(qc));
            // a missing weight_block_size is refused before any geometry read
            try std.testing.expectEqualStrings("quantization_config.weight_block_size", fp8Mismatch(.empty, qc).?);
        }

        test {
            _ = @import("cuda_widths.zig").NS(S);
        }
    };
}
