const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The GPTQ config check against the whole tensor index: the loaders' hand-off and the composed census.
        const std = @import("std");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const cfg = @import("cuda_config.zig").NS(S);
        const int4_experts = @import("cuda_int4_experts.zig").NS(S);
        const blockfp8 = @import("cuda_blockfp8_load.zig");
        const heads_cut = @import("heads_cut.zig").NS(S);
        const fx = @import("cuda_config_gptq_fixture.zig").NS(S);
        const Fixture = fx.Fixture;
        const gptq = fx.gptq;
        const rules = fx.rules;
        const testing = fx.testing;

        // ---- 7 and 8: the hand-off to the tensor loaders, and the composed census ----

        const lm = "model.language_model.";

        const Dtype = enum { i32, f16, f32, e4m3, bf16, other };

        /// The checkpoint's tensor index as published, generated from its structure: name to dtype (224,454 names).
        const Census = struct {
            a: std.mem.Allocator,
            map: std.StringHashMapUnmanaged(Dtype) = .empty,

            pub fn has(self: *const Census, name: []const u8) bool {
                return self.map.contains(name);
            }

            fn add(self: *Census, dtype: Dtype, comptime fmt: []const u8, args: anytype) !void {
                const name = try std.fmt.allocPrint(self.a, fmt, args);
                errdefer self.a.free(name);
                const slot = try self.map.getOrPut(self.a, name);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = dtype;
            }

            /// `{base}.weight` and `.weight_scale_inv`: a block-FP8 projection.
            fn fp8(self: *Census, comptime fmt: []const u8, args: anytype) !void {
                try self.add(.e4m3, fmt ++ ".weight", args);
                try self.add(.f32, fmt ++ ".weight_scale_inv", args);
            }

            fn bf16(self: *Census, comptime fmt: []const u8, args: anytype) !void {
                try self.add(.bf16, fmt ++ ".weight", args);
            }

            fn int4(self: *Census, comptime fmt: []const u8, args: anytype) !void {
                try self.add(.i32, fmt ++ ".qweight", args);
                try self.add(.i32, fmt ++ ".qzeros", args);
                try self.add(.f16, fmt ++ ".scales", args);
            }

            /// The hyper-connection tensors of a layer-like prefix `{fmt}.{attn,mlp}_hyper_connection.*`.
            fn hyper(self: *Census, prefix: []const u8) !void {
                for ([_][]const u8{ "attn", "mlp" }) |which| for ([_][]const u8{ "block_inject_weight", "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |t| {
                    try self.bf16("{s}.{s}_hyper_connection.{s}", .{ prefix, which, t });
                };
            }

            fn mixer(self: *Census, prefix: []const u8) !void {
                for ([_][]const u8{ "hc_norm", "input_mix_weight_down", "input_mix_weight_up" }) |t| try self.bf16("{s}.hyper_connection_mixer.{s}", .{ prefix, t });
            }

            fn build(a: std.mem.Allocator) !Census {
                var c: Census = .{ .a = a };
                errdefer c.deinit();
                for (0..wt.layers_n) |l| {
                    for (0..wt.experts_n) |e| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| {
                        try c.int4(lm ++ "layers.{d}.mlp.experts.{d}.{s}", .{ l, e, m });
                    };
                    try c.bf16(lm ++ "layers.{d}.mlp.gate", .{l});
                    try c.bf16(lm ++ "layers.{d}.mlp.shared_expert_gate", .{l});
                    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| try c.fp8(lm ++ "layers.{d}.mlp.shared_expert.{s}", .{ l, m });
                    var pb: [96]u8 = undefined;
                    try c.hyper(try std.fmt.bufPrint(&pb, lm ++ "layers.{d}", .{l}));
                    if (wt.linearLayer(l)) {
                        for ([_][]const u8{ "in_proj_qkv", "in_proj_z", "out_proj" }) |m| try c.fp8(lm ++ "layers.{d}.linear_attn.{s}", .{ l, m });
                        for ([_][]const u8{ "in_proj_a", "in_proj_b", "conv1d", "norm" }) |m| try c.bf16(lm ++ "layers.{d}.linear_attn.{s}", .{ l, m });
                        for ([_][]const u8{ "A_log", "dt_bias" }) |m| try c.add(.other, lm ++ "layers.{d}.linear_attn.{s}", .{ l, m });
                    } else {
                        for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj" }) |m| try c.fp8(lm ++ "layers.{d}.self_attn.{s}", .{ l, m });
                        for ([_][]const u8{ "q_norm", "k_norm" }) |m| try c.bf16(lm ++ "layers.{d}.self_attn.{s}", .{ l, m });
                        for ([_][]const u8{ "index_qk_proj", "k_layernorm", "q_layernorm" }) |m| try c.bf16(lm ++ "layers.{d}.self_attn.indexer.{s}", .{ l, m });
                    }
                    if (l == 1) {
                        for ([_][]const u8{ "conv1d", "key_proj", "norm_conv", "norm_key", "norm_query", "value_proj" }) |m| try c.bf16(lm ++ "layers.{d}.ple.{s}", .{ l, m });
                        for ([_][]const u8{ "layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes" }) |m| try c.add(.other, lm ++ "layers.{d}.ple.ple_embedding.{s}", .{ l, m });
                    }
                }
                try c.bf16(lm ++ "embed_tokens", .{});
                try c.mixer("model.language_model");
                try c.int4("lm_head", .{});
                // the MTP layer: BF16 routed experts, no scale beside any projection
                for (0..wt.experts_n) |e| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| try c.bf16("mtp.layers.0.mlp.experts.{d}.{s}", .{ e, m });
                try c.bf16("mtp.layers.0.mlp.gate", .{});
                try c.bf16("mtp.layers.0.mlp.shared_expert_gate", .{});
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| try c.bf16("mtp.layers.0.mlp.shared_expert.{s}", .{m});
                try c.hyper("mtp.layers.0");
                for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm" }) |m| try c.bf16("mtp.layers.0.self_attn.{s}", .{m});
                for ([_][]const u8{ "index_qk_proj", "k_layernorm", "q_layernorm" }) |m| try c.bf16("mtp.layers.0.self_attn.indexer.{s}", .{m});
                for ([_][]const u8{ "fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden" }) |m| try c.bf16("mtp.{s}", .{m});
                try c.mixer("mtp");
                // the visual tower
                for (0..27) |b| for ([_][]const u8{ "attn.proj", "attn.qkv", "mlp.linear_fc1", "mlp.linear_fc2", "norm1", "norm2" }) |m| {
                    try c.add(.bf16, "model.visual.blocks.{d}.{s}.weight", .{ b, m });
                    try c.add(.bf16, "model.visual.blocks.{d}.{s}.bias", .{ b, m });
                };
                for ([_][]const u8{ "linear_fc1", "linear_fc2", "norm" }) |m| {
                    try c.add(.bf16, "model.visual.merger.{s}.weight", .{m});
                    try c.add(.bf16, "model.visual.merger.{s}.bias", .{m});
                }
                try c.add(.bf16, "model.visual.patch_embed.proj.weight", .{});
                try c.add(.bf16, "model.visual.patch_embed.proj.bias", .{});
                try c.add(.bf16, "model.visual.pos_embed.weight", .{});
                return c;
            }

            fn deinit(self: *Census) void {
                var it = self.map.keyIterator();
                while (it.next()) |k| self.a.free(k.*);
                self.map.deinit(self.a);
            }

            /// The folder's `model.safetensors.index.json` over the census, one name left out when `skip` is given.
            fn index(self: *const Census, skip: ?[]const u8) ![]u8 {
                var out: std.Io.Writer.Allocating = .init(self.a);
                errdefer out.deinit();
                const w = &out.writer;
                try w.writeAll("{\"weight_map\": {");
                var first = true;
                var it = self.map.keyIterator();
                while (it.next()) |k| {
                    if (skip) |s| if (std.mem.eql(u8, s, k.*)) continue;
                    if (!first) try w.writeAll(", ");
                    first = false;
                    try w.print("\"{s}\": \"m.safetensors\"", .{k.*});
                }
                try w.writeAll("}}");
                return out.toOwnedSlice();
            }

            fn count(self: *const Census, prefix: []const u8) usize {
                var n: usize = 0;
                var it = self.map.keyIterator();
                while (it.next()) |k| n += @intFromBool(std.mem.startsWith(u8, k.*, prefix));
                return n;
            }

            fn countSuffix(self: *const Census, suffix: []const u8) usize {
                var n: usize = 0;
                var it = self.map.keyIterator();
                while (it.next()) |k| n += @intFromBool(std.mem.endsWith(u8, k.*, suffix));
                return n;
            }
        };

        /// A store over the census's index in a temp folder: nothing but `model.safetensors.index.json`, no shard.
        fn storeOver(census: *const Census, skip: ?[]const u8, tmp: *testing.TmpDir) !wt.Store {
            const io = testing.io;
            const gpa = testing.allocator;
            const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
            defer gpa.free(dir);
            const text = try census.index(skip);
            defer gpa.free(text);
            try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = text });
            return wt.Store.open(gpa, io, dir);
        }

        /// A store of named tensors for the block-FP8 loader's host read: `tensor`, and the index-only `has`.
        const OneTensor = struct {
            name: []const u8,
            dtype: core.safetensors.DType,
            shape: [2]usize,
            bytes: []const u8,

            pub fn has(self: *const OneTensor, name: []const u8) bool {
                return std.mem.eql(u8, name, self.name);
            }

            pub fn tensor(self: *OneTensor, name: []const u8) !core.safetensors.Tensor {
                if (!self.has(name)) return error.MissingTensor;
                return .{ .dtype = self.dtype, .rank = 2, .shape = .{ self.shape[0], self.shape[1], 1, 1, 1 }, .bytes = self.bytes };
            }
        };

        test "Qwen3.8 Flash Next INT4-AutoRound: the census index has the published totals" {
            var census = try Census.build(testing.allocator);
            defer census.deinit();
            try testing.expectEqual(@as(usize, 224_454), census.map.count());
            try testing.expectEqual(@as(usize, 222_553), census.count(lm));
            try testing.expectEqual(@as(usize, 1_565), census.count("mtp."));
            try testing.expectEqual(@as(usize, 333), census.count("model.visual."));
            try testing.expectEqual(@as(usize, 3), census.count("lm_head."));
        }

        test "Qwen3.8 Flash Next INT4-AutoRound: admission is by config alone; the loaders refuse a missing qweight or scale by tensor name" {
            const gpa = testing.allocator;
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{});
            // admission's own result is the same before and after, whatever index is built: it never reads one
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());

            var census = try Census.build(gpa);
            defer census.deinit();
            var buf: [128]u8 = undefined;

            // (a) the census: int4 detection sees every layer's experts, not the MTP layer's; block-FP8 sees 300
            {
                var tmp = testing.tmpDir(.{});
                defer tmp.cleanup();
                var store = try storeOver(&census, null, &tmp);
                defer store.deinit();
                for (0..wt.layers_n) |l| try testing.expect(int4_experts.present(&store, try std.fmt.bufPrint(&buf, lm ++ "layers.{d}.mlp", .{l})));
                try testing.expect(!int4_experts.present(&store, "mtp.layers.0.mlp"));
                var blocks: usize = 0;
                var it = census.map.keyIterator();
                while (it.next()) |k| if (std.mem.endsWith(u8, k.*, ".weight")) {
                    const module = k.*[0 .. k.len - ".weight".len];
                    const is_block = blockfp8.isBlock(&store, module);
                    try testing.expectEqual(census.map.get(k.*).? == .e4m3, is_block);
                    blocks += @intFromBool(is_block);
                };
                try testing.expectEqual(@as(usize, 300), blocks);
            }

            // (b) layer 17's first expert lacks its gate qweight: detection says so there; the loader refuses by name
            {
                const gone = lm ++ "layers.17.mlp.experts.0.gate_proj.qweight";
                var tmp = testing.tmpDir(.{});
                defer tmp.cleanup();
                var store = try storeOver(&census, gone, &tmp);
                defer store.deinit();
                for (0..wt.layers_n) |l| {
                    try testing.expectEqual(l != 17, int4_experts.present(&store, try std.fmt.bufPrint(&buf, lm ++ "layers.{d}.mlp", .{l})));
                }
                var why: core.modelopt.Why = .{};
                try testing.expectError(error.MissingTensor, int4_experts.planesWhy(&store, lm ++ "layers.17.mlp.experts.0.gate_proj", 640, 2560, &why));
                try testing.expect(std.mem.indexOf(u8, why.text(), gone) != null);
                try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            }

            // (c) one block-FP8 pair loses its scale: detection drops that projection; the loader names the e4m3 weight
            {
                const module = lm ++ "layers.0.linear_attn.in_proj_qkv";
                var tmp = testing.tmpDir(.{});
                defer tmp.cleanup();
                var store = try storeOver(&census, module ++ ".weight_scale_inv", &tmp);
                defer store.deinit();
                try testing.expect(!blockfp8.isBlock(&store, module));
                try testing.expect(blockfp8.isBlock(&store, lm ++ "layers.0.linear_attn.in_proj_z"));
                const codes = std.mem.zeroes([128 * 128]u8);
                var lone: OneTensor = .{ .name = module ++ ".weight", .dtype = .f8_e4m3, .shape = .{ 128, 128 }, .bytes = &codes };
                var why: core.modelopt.Why = .{};
                try testing.expectError(error.UnsupportedQuantization, blockfp8.read(gpa, &lone, module, &.{""}, 128, 128, &why));
                try testing.expect(std.mem.indexOf(u8, why.text(), module ++ ".weight") != null);
                try testing.expect(std.mem.indexOf(u8, why.text(), "mixed format") != null);
                try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            }
            // a world-2 serve takes the ModelOpt gate and meets the loaders' own refusals; the family gate checks mode
            try testing.expectEqual(cfg.Mode.modelopt, try judgeMode(&f));
        }

        fn judgeMode(f: *Fixture) !cfg.Mode {
            var v: cfg.Verdict = .{ .mode = .tfq3 };
            try cfg.judge(testing.allocator, f.root, false, &v);
            try testing.expectEqual(@as(?[]const u8, null), v.name());
            return v.mode;
        }

        test "Qwen3.8 Flash Next INT4-AutoRound: the rules partition the main model's modules into int4, block-FP8 and BF16" {
            const gpa = testing.allocator;
            var f: Fixture = undefined;
            try f.init(true);
            defer f.deinit();
            try f.quant(.{});
            // composed: the family admits the published config; the same rules classify every census module
            try testing.expectEqual(@as(?[]const u8, null), try f.judged());
            var why: core.modelopt.Why = .{};
            var rules_cfg = (try gptq.config(gpa, f.root, &why)).?;
            defer rules_cfg.deinit();

            var census = try Census.build(gpa);
            defer census.deinit();
            try testing.expectEqual(@as(usize, 224_454), census.map.count());
            try testing.expectEqual(@as(usize, 222_553), census.count(lm));
            try testing.expectEqual(@as(usize, 1_565), census.count("mtp."));
            try testing.expectEqual(@as(usize, 333), census.count("model.visual."));
            try testing.expectEqual(@as(usize, 3), census.count("lm_head."));

            // the int4 triples: the 73,728 routed-expert modules and the head, each three tensors, and no g_idx
            try testing.expectEqual(@as(usize, 73_729), census.countSuffix(".qweight"));
            try testing.expectEqual(@as(usize, 73_729), census.countSuffix(".qzeros"));
            try testing.expectEqual(@as(usize, 73_729), census.countSuffix(".scales"));
            try testing.expectEqual(@as(usize, 0), census.countSuffix(".g_idx"));
            // the block-FP8 pairs: 300 scales, 300 e4m3 weights
            try testing.expectEqual(@as(usize, 300), census.countSuffix(".weight_scale_inv"));
            var e4m3: usize = 0;
            var bf16_weights: usize = 0;
            var int4_modules: usize = 0;
            var fp8_modules: usize = 0;
            var bf16_modules: usize = 0;
            var main_modules: usize = 0;
            var fam_linear: usize = 0;
            var fam_attn: usize = 0;
            var fam_shared: usize = 0;
            var tails: usize = 0;
            var buf: [256]u8 = undefined;
            var it = census.map.iterator();
            while (it.next()) |kv| {
                const name = kv.key_ptr.*;
                if (!std.mem.startsWith(u8, name, lm) and !std.mem.startsWith(u8, name, "lm_head.")) continue;
                const module = if (std.mem.endsWith(u8, name, ".qweight"))
                    name[0 .. name.len - ".qweight".len]
                else if (std.mem.endsWith(u8, name, ".weight"))
                    name[0 .. name.len - ".weight".len]
                else
                    continue;
                main_modules += 1;
                const by_rule = rules_cfg.quantized(module);
                const has_triple = census.has(try std.fmt.bufPrint(&buf, "{s}.qweight", .{module})) and
                    census.has(try std.fmt.bufPrint(&buf, "{s}.qzeros", .{module})) and
                    census.has(try std.fmt.bufPrint(&buf, "{s}.scales", .{module}));
                const has_weight = census.has(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
                const has_scale = census.has(try std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{module}));
                // the rules and tensors agree on every module: quantized has the triple, no weight; skipped the reverse
                if (by_rule) {
                    try testing.expect(has_triple and !has_weight and !has_scale);
                    int4_modules += 1;
                } else {
                    try testing.expect(has_weight and !has_triple and !census.has(try std.fmt.bufPrint(&buf, "{s}.qweight", .{module})));
                    if (has_scale) {
                        try testing.expectEqual(Dtype.e4m3, census.map.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module})).?);
                        fp8_modules += 1;
                        if (std.mem.indexOf(u8, module, ".linear_attn.") != null) fam_linear += 1;
                        if (std.mem.indexOf(u8, module, ".self_attn.") != null) fam_attn += 1;
                        if (std.mem.indexOf(u8, module, ".mlp.shared_expert.") != null) fam_shared += 1;
                    } else {
                        try testing.expectEqual(Dtype.bf16, census.map.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module})).?);
                        bf16_modules += 1;
                        if (std.mem.endsWith(u8, module, ".in_proj_a") or std.mem.endsWith(u8, module, ".in_proj_b") or std.mem.endsWith(u8, module, ".index_qk_proj")) tails += 1;
                    }
                }
                if (kv.value_ptr.* == .e4m3) e4m3 += 1;
                if (kv.value_ptr.* == .bf16) bf16_weights += 1;
            }
            try testing.expectEqual(@as(usize, 300), e4m3);
            // 300 block-FP8 projections: 108 linear-attention, 48 attention, 144 shared-expert; 84 BF16 tails beside
            try testing.expectEqual(@as(usize, 300), fp8_modules);
            try testing.expectEqual(@as(usize, 108), fam_linear);
            try testing.expectEqual(@as(usize, 48), fam_attn);
            try testing.expectEqual(@as(usize, 144), fam_shared);
            try testing.expectEqual(@as(usize, 84), tails);
            try testing.expectEqual(@as(usize, 73_729), int4_modules);
            // the three sets are disjoint and cover every module: int4 ones are the qweight tensors, the rest weights
            try testing.expectEqual(census.countSuffix(".qweight") + census.countSuffix(".weight"), main_modules + outsideWeights(&census));
            try testing.expectEqual(main_modules, int4_modules + fp8_modules + bf16_modules);

            // the 240 resident projections, grouped as the loader stitches them, each counted at a block-FP8 part
            var store_tmp = testing.tmpDir(.{});
            defer store_tmp.cleanup();
            var store = try storeOver(&census, null, &store_tmp);
            defer store.deinit();
            var resident: usize = 0;
            for (0..wt.layers_n) |l| {
                const linear = wt.linearLayer(l);
                var pbuf: [128]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&pbuf, lm ++ "layers.{d}.{s}", .{ l, if (linear) "linear_attn" else "self_attn" });
                const stitched: []const []const u8 = if (linear) &heads_cut.delta_parts else &heads_cut.attention_parts;
                resident += @intFromBool(blockfp8.anyBlock(&store, prefix, stitched));
                resident += @intFromBool(blockfp8.isBlock(&store, try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, if (linear) "out_proj" else "o_proj" })));
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |m| {
                    resident += @intFromBool(blockfp8.isBlock(&store, try std.fmt.bufPrint(&buf, lm ++ "layers.{d}.mlp.shared_expert.{s}", .{ l, m })));
                }
            }
            try testing.expectEqual(@as(usize, 240), resident);

            // the two detections name disjoint tensors, neither empty: qweight triples vs weight/scale_inv pairs
            var int4_named: usize = 0;
            var fp8_named: usize = 0;
            var names = census.map.keyIterator();
            while (names.next()) |k| {
                const name = k.*;
                if (!std.mem.startsWith(u8, name, lm) and !std.mem.startsWith(u8, name, "lm_head.")) continue;
                if (std.mem.endsWith(u8, name, ".qweight")) {
                    const module = name[0 .. name.len - ".qweight".len];
                    try testing.expect(!blockfp8.isBlock(&store, module));
                    int4_named += 1;
                } else if (std.mem.endsWith(u8, name, ".weight") and blockfp8.isBlock(&store, name[0 .. name.len - ".weight".len])) {
                    fp8_named += 1;
                }
            }
            try testing.expectEqual(@as(usize, 73_729), int4_named);
            try testing.expectEqual(@as(usize, 300), fp8_named);
            // the MTP layer is outside the rules: its tensors are BF16 weights, none a scale or a triple
            var mtp_it = census.map.iterator();
            while (mtp_it.next()) |kv| if (std.mem.startsWith(u8, kv.key_ptr.*, "mtp.")) {
                try testing.expect(kv.value_ptr.* == .bf16);
                try testing.expect(std.mem.endsWith(u8, kv.key_ptr.*, ".weight"));
            };
        }

        fn outsideWeights(census: *const Census) usize {
            var n: usize = 0;
            var it = census.map.iterator();
            while (it.next()) |kv| {
                const name = kv.key_ptr.*;
                const outside = std.mem.startsWith(u8, name, "mtp.") or std.mem.startsWith(u8, name, "model.visual.");
                if (outside and std.mem.endsWith(u8, name, ".weight")) n += 1;
            }
            return n;
        }
    };
}
