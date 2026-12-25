const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Whether each of two ranks keeps half of the BF16 dense projections.
        const std = @import("std");
        const cuda = @import("cuda");
        const safetensors = @import("core").safetensors;
        const Tensor = safetensors.Tensor;
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const Axis = @import("cuda_projection_load.zig").NS(S).Axis;
        const Cut = @import("cuda_modelopt_experts.zig").NS(S).Cut;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const heads_cut = @import("heads_cut.zig").NS(S);
        const Entry = safetensors.Entry;
        const environment = @import("sys").environment;

        comptime {
            // DeltaNet's out_proj and attention's o_proj take the same input width, so one cut serves both
            std.debug.assert(gdn.value_dim == wt.out_k);
        }

        /// The tensors the split is decided from: layer 0's out and shared down projections.
        const deciders = [_][]const u8{
            "language_model.model.layers.0.linear_attn.out_proj.weight",
            "language_model.model.layers.0.mlp.shared_expert.down_proj.weight",
        };

        /// TF_FLASHNEXT_SPLIT_DENSE: unset, blank or 1 splits, 0 keeps every dense projection whole.
        pub fn setting(value: ?[]const u8) !bool {
            return environment.value(bool, "TF_FLASHNEXT_SPLIT_DENSE", value, true);
        }

        pub fn enabled() !bool {
            return environment.read(bool, "TF_FLASHNEXT_SPLIT_DENSE", true);
        }

        /// At two ranks (or four on Volta) with the setting on, BF16/FP8/FP4 deciders split.
        pub fn appliesOn(store: anytype, world: usize, on_volta: bool) !bool {
            if ((world != 2 and !(world == 4 and on_volta)) or !try enabled()) return false;
            for (deciders) |name| if (!store.has(name)) return false;
            for (deciders) |name| {
                const dt = (try store.tensor(name)).dtype;
                if (dt != .bf16 and dt != .f8_e4m3 and dt != .u8) return false;
            }
            return true;
        }

        pub fn applies(store: anytype, world: usize) !bool {
            return appliesOn(store, world, (cuda.kernels.built_sm orelse 0) == 70);
        }

        /// The heads a rank computes of every model layer: half/quarter under the split, else full.
        pub fn headsOn(store: anytype, world: usize, on_volta: bool) !Heads {
            return if (try appliesOn(store, world, on_volta)) try Heads.split(world) else .full;
        }

        pub fn heads(store: anytype, world: usize) !Heads {
            return headsOn(store, world, (cuda.kernels.built_sm orelse 0) == 70);
        }

        pub fn appliesDirOn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, on_volta: bool) !bool {
            if (world != 2 and !(world == 4 and on_volta)) return false;
            var store = try wt.Store.open(gpa, io, dir);
            defer store.deinit();
            return appliesOn(&store, world, on_volta);
        }

        pub fn appliesDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize) !bool {
            return appliesDirOn(gpa, io, dir, world, (cuda.kernels.built_sm orelse 0) == 70);
        }

        /// How the split cuts a checkpoint projection by its name; null: kept whole on every rank.
        pub fn axisOf(name: []const u8) ?Axis {
            for ([_][]const u8{ ".linear_attn.out_proj.weight", ".self_attn.o_proj.weight", ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.down_proj.weight" }) |suffix| {
                if (std.mem.endsWith(u8, name, suffix)) return .rows;
            }
            return null;
        }

        /// Device bytes of one rank's cut of a BF16 [n, k] projection, its rows padded as packBf16 pads them.
        pub fn residentBytes(n: usize, k: usize, axis: Axis, world: usize) !u64 {
            return residentBytesFor(.bf16, n, k, axis, world);
        }

        /// Device bytes of one rank's cut of a BF16, MXFP8 or NVFP4 projection, including scales and 128-row padding.
        pub fn residentBytesFor(dtype: safetensors.DType, n: usize, dim1: usize, axis: Axis, world: usize) !u64 {
            const k = if (dtype == .u8) try std.math.mul(usize, dim1, 2) else dim1;
            const part = (try Cut.init(if (axis == .rows) n else k, world, 0)).width();
            const rows = if (axis == .rows) part else n;
            const cols = if (axis == .rows) k else part;
            return switch (dtype) {
                .bf16 => try std.math.mul(u64, try std.math.mul(u64, cuda.nvfp4.padded(rows), cols), 2),
                .f8_e4m3 => blk: {
                    const codes = try std.math.mul(u64, cuda.mxfp8.padded(rows), cols);
                    break :blk try std.math.add(u64, codes, codes / 32);
                },
                .u8 => blk: {
                    const codes = try std.math.mul(u64, cuda.nvfp4.padded(rows), cols / 2);
                    break :blk try std.math.add(u64, codes, codes / 8);
                },
                else => error.UnsupportedQuantization,
            };
        }

        /// One rank's device bytes of a tensor the head split cuts; null: none.
        pub fn headBytes(name: []const u8, e: Entry, world: usize) !?u64 {
            const h = try Heads.split(world);
            const bytes: u64 = e.end - e.begin;
            inline for (.{ .{ ".linear_attn", heads_cut.delta_parts }, .{ ".self_attn", heads_cut.attention_parts } }) |class| {
                inline for (class[1], 0..) |part, i| if (std.mem.endsWith(u8, name, class[0] ++ part ++ ".weight")) {
                    if (e.rank != 2 or (e.dtype != .bf16 and e.dtype != .f8_e4m3 and e.dtype != .u8)) return null;
                    const s = if (comptime std.mem.eql(u8, class[0], ".linear_attn")) try heads_cut.delta(h, 0) else try heads_cut.attention(h, 0);
                    const dim1: u64 = e.dim(1);
                    return switch (e.dtype) {
                        .bf16 => (s.ranges[i].rows() + if (i == 0) cuda.nvfp4.padded(s.n) - s.n else 0) * dim1 * 2,
                        .f8_e4m3 => blk: {
                            const pad: u64 = if (i == 0) cuda.mxfp8.padded(s.n) - s.n else 0;
                            const codes = (s.ranges[i].rows() + pad) * dim1;
                            break :blk codes + codes / 32;
                        },
                        .u8 => blk: {
                            // Per-part padding covers both equal-scale and distinct weight_scale_2 packing.
                            const codes = cuda.nvfp4.padded(s.ranges[i].rows()) * dim1;
                            break :blk codes + codes / 8;
                        },
                        else => unreachable,
                    };
                };
            }
            if (std.mem.endsWith(u8, name, ".linear_attn.conv1d.weight")) {
                if (e.rank == 0 or e.dim(0) != Heads.full.convDim() or bytes % e.dim(0) != 0) return error.UnexpectedTensor;
                return bytes / e.dim(0) * h.convDim();
            }
            for ([_][]const u8{ ".linear_attn.A_log", ".linear_attn.dt_bias" }) |suffix| if (std.mem.endsWith(u8, name, suffix)) {
                if (e.rank != 1 or e.dim(0) != Heads.full.nv or bytes % e.dim(0) != 0) return error.UnexpectedTensor;
                return bytes / e.dim(0) * h.nv;
            };
            return null;
        }

        /// A checkpoint of two tensors, each of one dtype: what `applies` reads.
        const Fake = struct {
            dtypes: [2]safetensors.DType,
            present: bool = true,

            pub fn has(f: *const Fake, name: []const u8) bool {
                _ = name;
                return f.present;
            }

            pub fn tensor(f: *const Fake, name: []const u8) !Tensor {
                const i: usize = if (std.mem.eql(u8, name, deciders[0])) 0 else 1;
                return .{ .dtype = f.dtypes[i], .rank = 2, .shape = .{ 2560, 64, 1, 1, 1 }, .bytes = &.{} };
            }
        };

        test "the dense split setting is on unless 0 and refuses any other value" {
            try std.testing.expect(try setting(null));
            try std.testing.expect(try setting("1"));
            try std.testing.expect(!try setting("0"));
            // an empty or whitespace-only value is unset, so it keeps the default on, as every other setting here does
            try std.testing.expect(try setting(""));
            try std.testing.expect(try setting(" \t"));
            try std.testing.expectError(error.InvalidEnvironment, setting("2"));
            try std.testing.expectError(error.InvalidEnvironment, setting("on"));
        }

        test "the dense split applies at two ranks to BF16, MXFP8 and NVFP4 layers, and world 1 never reads the setting" {
            const env = @import("sys").env;
            defer _ = env.unsetenv("TF_FLASHNEXT_SPLIT_DENSE");
            _ = env.unsetenv("TF_FLASHNEXT_SPLIT_DENSE");
            const bf16: Fake = .{ .dtypes = .{ .bf16, .bf16 } };
            try std.testing.expect(try applies(&bf16, 2));
            try std.testing.expect(!try applies(&bf16, 1));
            try std.testing.expect(try applies(&Fake{ .dtypes = .{ .f8_e4m3, .f8_e4m3 } }, 2));
            try std.testing.expect(try applies(&Fake{ .dtypes = .{ .u8, .u8 } }, 2));
            try std.testing.expect(try applies(&Fake{ .dtypes = .{ .bf16, .f8_e4m3 } }, 2));
            try std.testing.expect(!try applies(&Fake{ .dtypes = .{ .u32, .u32 } }, 2));
            try std.testing.expect(!try applies(&Fake{ .dtypes = .{ .bf16, .u32 } }, 2));
            try std.testing.expect(!try applies(&Fake{ .dtypes = .{ .u32, .bf16 } }, 2));
            try std.testing.expect(!try applies(&Fake{ .dtypes = .{ .bf16, .bf16 }, .present = false }, 2));
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", "0", 1);
            try std.testing.expect(!try applies(&bf16, 2));
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", "1", 1);
            try std.testing.expect(try applies(&bf16, 2));
            // the production reader takes the same blank-as-unset rule, so the split stays on
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", "", 1);
            try std.testing.expect(try applies(&bf16, 2));
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", " \t", 1);
            try std.testing.expect(try applies(&bf16, 2));
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", "on", 1);
            try std.testing.expectError(error.InvalidEnvironment, applies(&bf16, 2));
            try std.testing.expect(!try applies(&bf16, 1));
            try std.testing.expect(!try appliesDir(std.testing.allocator, std.testing.io, "/nonexistent", 1));
        }

        test "every model layer's heads: whole at one rank (the MTP head's too), half each at two under the split, whole without it" {
            const env = @import("sys").env;
            defer _ = env.unsetenv("TF_FLASHNEXT_SPLIT_DENSE");
            _ = env.unsetenv("TF_FLASHNEXT_SPLIT_DENSE");
            const bf16: Fake = .{ .dtypes = .{ .bf16, .bf16 } };
            // the MTP head's layer loads at world 1, so its heads are the whole layer's
            try std.testing.expect((try heads(&bf16, 1)).eql(.full));
            try std.testing.expect((try heads(&bf16, 2)).eql(.half));
            try std.testing.expect((try headsOn(&bf16, 4, false)).eql(.full));
            try std.testing.expect((try headsOn(&bf16, 4, true)).eql(.quarter));
            try std.testing.expect((try heads(&Fake{ .dtypes = .{ .f8_e4m3, .f8_e4m3 } }, 2)).eql(.half));
            try std.testing.expect((try heads(&Fake{ .dtypes = .{ .u8, .u8 } }, 2)).eql(.half));
            try std.testing.expect((try headsOn(&Fake{ .dtypes = .{ .u8, .u8 } }, 4, false)).eql(.full));
            try std.testing.expect((try headsOn(&Fake{ .dtypes = .{ .u8, .u8 } }, 4, true)).eql(.quarter));
            try std.testing.expect((try heads(&Fake{ .dtypes = .{ .u32, .u32 } }, 2)).eql(.full));
            _ = env.setenv("TF_FLASHNEXT_SPLIT_DENSE", "0", 1);
            try std.testing.expect((try heads(&bf16, 2)).eql(.full));
            try std.testing.expect((try headsOn(&bf16, 4, true)).eql(.full));
            try std.testing.expect((try heads(&bf16, 1)).eql(.full));
        }

        test "the head split's per-rank bytes: stitched parts as packed once, half the conv channels, half the gate values" {
            const k = 2560;
            const bf = struct {
                fn entry(n: usize, cols: usize) Entry {
                    return .{ .dtype = .bf16, .rank = 2, .shape = .{ n, cols, 1, 1, 1 }, .begin = 0, .end = n * cols * 2 };
                }
            };
            const root = "model.language_model.layers.0.linear_attn";
            // 5,120 + 3,072 + 24 + 24 = 8,240 rows, padded once to 8,320: the 80 pad rows go with in_proj_qkv's 5,120
            try std.testing.expectEqual(@as(?u64, (5120 + 80) * k * 2), try headBytes(root ++ ".in_proj_qkv.weight", bf.entry(10240, k), 2));
            try std.testing.expectEqual(@as(?u64, 3072 * k * 2), try headBytes(root ++ ".in_proj_z.weight", bf.entry(6144, k), 2));
            try std.testing.expectEqual(@as(?u64, 24 * k * 2), try headBytes(root ++ ".in_proj_b.weight", bf.entry(48, k), 2));
            try std.testing.expectEqual(@as(?u64, 24 * k * 2), try headBytes(root ++ ".in_proj_a.weight", bf.entry(48, k), 2));
            const attn = "model.language_model.layers.3.self_attn";
            // 6,144 + 256 + 256 + 640 = 7,296 rows, a multiple of 128: no pad
            try std.testing.expectEqual(@as(?u64, 6144 * k * 2), try headBytes(attn ++ ".q_proj.weight", bf.entry(12288, k), 2));
            try std.testing.expectEqual(@as(?u64, 256 * k * 2), try headBytes(attn ++ ".k_proj.weight", bf.entry(512, k), 2));
            try std.testing.expectEqual(@as(?u64, 256 * k * 2), try headBytes(attn ++ ".v_proj.weight", bf.entry(512, k), 2));
            try std.testing.expectEqual(@as(?u64, 640 * k * 2), try headBytes(attn ++ ".indexer.index_qk_proj.weight", bf.entry(640, k), 2));
            const conv: Entry = .{ .dtype = .bf16, .rank = 3, .shape = .{ 10240, 1, 4, 1, 1 }, .begin = 0, .end = 10240 * 4 * 2 };
            try std.testing.expectEqual(@as(?u64, 5120 * 4 * 2), try headBytes(root ++ ".conv1d.weight", conv, 2));
            const gates: Entry = .{ .dtype = .f32, .rank = 1, .shape = .{ 48, 1, 1, 1, 1 }, .begin = 0, .end = 48 * 4 };
            try std.testing.expectEqual(@as(?u64, 24 * 4), try headBytes(root ++ ".A_log", gates, 2));
            try std.testing.expectEqual(@as(?u64, 24 * 4), try headBytes(root ++ ".dt_bias", gates, 2));
            // at one rank every share is the whole tensor
            try std.testing.expectEqual(@as(?u64, 10240 * 4 * 2), try headBytes(root ++ ".conv1d.weight", conv, 1));
            try std.testing.expectEqual(@as(?u64, 48 * 4), try headBytes(root ++ ".A_log", gates, 1));
            // whole on both ranks, or affine: not the head split's to price
            for ([_][]const u8{ root ++ ".norm.weight", attn ++ ".q_norm.weight", attn ++ ".indexer.k_layernorm.weight", attn ++ ".o_proj.weight", root ++ ".out_proj.weight" }) |name|
                try std.testing.expectEqual(@as(?u64, null), try headBytes(name, bf.entry(256, k), 2));
            const fp8: Entry = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 10240, k, 1, 1, 1 }, .begin = 0, .end = 10240 * k };
            try std.testing.expectEqual(@as(?u64, (5120 + 80) * k * 33 / 32), try headBytes(root ++ ".in_proj_qkv.weight", fp8, 2));
            const fp4: Entry = .{ .dtype = .u8, .rank = 2, .shape = .{ 10240, k / 2, 1, 1, 1 }, .begin = 0, .end = 10240 * (k / 2) };
            try std.testing.expectEqual(@as(?u64, 5120 * (k / 2) * 9 / 8), try headBytes(root ++ ".in_proj_qkv.weight", fp4, 2));
            const fp4_b: Entry = .{ .dtype = .u8, .rank = 2, .shape = .{ 48, k / 2, 1, 1, 1 }, .begin = 0, .end = 48 * (k / 2) };
            try std.testing.expectEqual(@as(?u64, 128 * (k / 2) * 9 / 8), try headBytes(root ++ ".in_proj_b.weight", fp4_b, 2));
            var affine = bf.entry(10240, k / 8);
            affine.dtype = .u32;
            try std.testing.expectEqual(@as(?u64, null), try headBytes(root ++ ".in_proj_qkv.weight", affine, 2));
            try std.testing.expectError(error.UnexpectedTensor, headBytes(root ++ ".conv1d.weight", bf.entry(64, 4), 2));
            try std.testing.expectError(error.UnevenHeadSplit, headBytes(root ++ ".A_log", gates, 3));
        }

        test "the split cuts output rows for mixer and shared projections" {
            try std.testing.expectEqual(Axis.rows, axisOf("model.language_model.layers.0.linear_attn.out_proj.weight").?);
            try std.testing.expectEqual(Axis.rows, axisOf("model.language_model.layers.3.self_attn.o_proj.weight").?);
            try std.testing.expectEqual(@as(?Axis, null), axisOf("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
            try std.testing.expectEqual(@as(?Axis, null), axisOf("model.language_model.layers.0.linear_attn.out_proj.weight_scale"));
            try std.testing.expectEqual(@as(?Axis, null), axisOf("model.language_model.layers.0.mlp.gate.weight"));
            try std.testing.expectEqual(@as(u64, 1280 * 6144 * 2), try residentBytes(2560, 6144, .rows, 2));
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |name| {
                var buf: [160]u8 = undefined;
                try std.testing.expectEqual(Axis.rows, axisOf(try std.fmt.bufPrint(&buf, "model.language_model.layers.0.mlp.shared_expert.{s}.weight", .{name})).?);
            }
            try std.testing.expectEqual(@as(u64, 384 * 2560 * 2), try residentBytes(640, 2560, .rows, 2));
            try std.testing.expectEqual(@as(u64, 2560 * 320 * 2), try residentBytes(2560, 640, .cols, 2));
            try std.testing.expectEqual(@as(u64, 2560 * 6144 * 2), try residentBytes(2560, 6144, .cols, 1));
            try std.testing.expectError(error.UnevenExpertSplit, residentBytes(640, 2560, .rows, 3));
            try std.testing.expectError(error.UnevenExpertSplit, residentBytes(2560, 6144, .cols, 0));
        }
    };
}
