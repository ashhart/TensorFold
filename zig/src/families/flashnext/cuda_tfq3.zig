pub const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Flash Next TFQ3 (3/4/5-bit 2D-FWHT) CUDA loader: layer_00..47.tffpw + mtp_00.tffpw + MLX 8b/32 & 3b/32 PLE.
        const Self = @This();
        const std = @import("std");
        const cuda = @import("cuda");
        const core = @import("core");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const embed = @import("cuda_embed.zig");
        const projection = @import("cuda_projection.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);

        const bf16Of = core.bf16_round.bits;

        /// Dequantized BF16 bytes keep the u16 allocation's alignment.
        pub const Bf16Bytes = []align(@alignOf(u16)) u8;

        fn bf16f(b: []const u8, i: usize) f32 {
            return @bitCast(@as(u32, std.mem.readInt(u16, b[2 * i ..][0..2], .little)) << 16);
        }

        /// Returns true if `dir` is a Flash Next TFQ3/TFQ4/TFQ5 checkpoint.
        pub fn isTfq3(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            if (cuda.tfq5.hasMoeLayer(gpa, io, dir, 0)) return true;
            const has_tbl = cuda.tfq3_format.hasTables(gpa, io, dir) or cuda.tfq3_format.hasTfq4Tables(gpa, io, dir);
            return has_tbl and cuda.tfq3_format.hasRecords(gpa, io, dir, "layer_00.tffpw", cuda.tfq3_format.magic_tfpw);
        }

        pub fn expectedLayer(root: []const u8) !?u32 {
            const prefix = "language_model.model.layers.";
            if (std.mem.startsWith(u8, root, "language_model.mtp.layers.")) return null;
            if (!std.mem.startsWith(u8, root, prefix)) return error.UnexpectedTensor;
            return try std.fmt.parseInt(u32, root[prefix.len..], 10);
        }

        /// Resolves the `.tffp5` or `.tffpw` shard for decoder or MTP layer `root`, or null if absent.
        pub fn layerFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, root: []const u8) ?[]u8 {
            var name_buf: [40]u8 = undefined;
            if (cuda.tfq5.hasTables(gpa, io, dir)) {
                const f5: ?[]const u8 = if (std.mem.startsWith(u8, root, "language_model.model.layers.")) blk: {
                    const idx = std.fmt.parseInt(u32, root["language_model.model.layers.".len..], 10) catch break :blk null;
                    break :blk std.fmt.bufPrint(&name_buf, "moe_L{d:0>2}.tffp5", .{idx}) catch null;
                } else if (std.mem.startsWith(u8, root, "language_model.mtp.layers.")) blk: {
                    const idx = std.fmt.parseInt(u32, root["language_model.mtp.layers.".len..], 10) catch break :blk null;
                    break :blk std.fmt.bufPrint(&name_buf, "moe_mtp_{d:0>2}.tffp5", .{idx}) catch null;
                } else null;
                if (f5) |fname| if (cuda.tfq3_format.hasFile(gpa, io, dir, fname)) {
                    return std.fs.path.join(gpa, &.{ dir, fname }) catch null;
                };
            }
            if (!cuda.tfq3_format.hasTables(gpa, io, dir) and !cuda.tfq3_format.hasTfq4Tables(gpa, io, dir)) return null;
            const fname: []const u8 = if (std.mem.startsWith(u8, root, "language_model.model.layers.")) blk: {
                const idx = std.fmt.parseInt(u32, root["language_model.model.layers.".len..], 10) catch return null;
                break :blk std.fmt.bufPrint(&name_buf, "layer_{d:0>2}.tffpw", .{idx}) catch return null;
            } else if (std.mem.startsWith(u8, root, "language_model.mtp.layers.")) blk: {
                const idx = std.fmt.parseInt(u32, root["language_model.mtp.layers.".len..], 10) catch return null;
                break :blk std.fmt.bufPrint(&name_buf, "mtp_{d:0>2}.tffpw", .{idx}) catch return null;
            } else return null;
            if (!cuda.tfq3_format.hasFile(gpa, io, dir, fname)) return null;
            return std.fs.path.join(gpa, &.{ dir, fname }) catch null;
        }

        /// Dequantizes one MLX 3-bit group-32 row (`3` u32 words per 32 elements) to BF16.
        pub fn dequantRow3(weight: []const u8, scales: []const u8, biases: []const u8, dims: usize, row: usize, out: []u16) !void {
            if (dims == 0 or dims % 32 != 0 or out.len != dims) return error.UnexpectedTensor;
            const groups = dims / 32;
            const wbytes = groups * 12;
            const gbytes = groups * 2;
            const woff = row * wbytes;
            const soff = row * gbytes;
            if (woff + wbytes > weight.len or soff + gbytes > scales.len or soff + gbytes > biases.len) return error.UnexpectedTensor;
            for (0..groups) |g| {
                const sc = bf16f(scales[soff..], g);
                const bi = bf16f(biases[soff..], g);
                const gw = weight[woff + g * 12 ..][0..12];
                for (0..32) |j| {
                    const bit = j * 3;
                    const wi = bit >> 5;
                    const sh: u5 = @intCast(bit & 31);
                    var v = std.mem.readInt(u32, gw[wi * 4 ..][0..4], .little) >> sh;
                    if (sh > 29) v |= std.mem.readInt(u32, gw[(wi + 1) * 4 ..][0..4], .little) << @intCast(32 - @as(u6, sh));
                    const q: f32 = @floatFromInt(v & 7);
                    out[g * 32 + j] = bf16Of(q * sc + bi);
                }
            }
        }

        /// Dequantizes one MLX 8-bit group-32 row (`8` u32 words per 32 elements) to BF16.
        pub fn dequantRow8(weight: []const u8, scales: []const u8, biases: []const u8, dims: usize, row: usize, out: []u16) !void {
            if (dims == 0 or dims % 32 != 0 or out.len != dims) return error.UnexpectedTensor;
            const groups = dims / 32;
            const wbytes = dims;
            const gbytes = groups * 2;
            const woff = row * wbytes;
            const soff = row * gbytes;
            if (woff + wbytes > weight.len or soff + gbytes > scales.len or soff + gbytes > biases.len) return error.UnexpectedTensor;
            for (0..groups) |g| {
                const sc = bf16f(scales[soff..], g);
                const bi = bf16f(biases[soff..], g);
                const gw = weight[woff + g * 32 ..][0..32];
                for (0..32) |j| {
                    const q: f32 = @floatFromInt(gw[j]);
                    out[g * 32 + j] = bf16Of(q * sc + bi);
                }
            }
        }

        /// Dispatches MLX 3/4/8-bit group-32 PLE row dequantization.
        pub fn dequantPleRow(bits: u8, weight: []const u8, scales: []const u8, biases: []const u8, dh: usize, row: usize, out: []u16) !void {
            return switch (bits) {
                3 => dequantRow3(weight, scales, biases, dh, row, out),
                4 => embed.dequant(weight, scales, biases, dh, row, out),
                8 => Self.dequantRow8(weight, scales, biases, dh, row, out),
                else => error.UnsupportedQuantization,
            };
        }

        /// Dequantizes a 2D MLX 8-bit group-32 projection `[n, k]` into contiguous BF16 bytes.
        pub fn dequantMatrix8(gpa: std.mem.Allocator, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !Bf16Bytes {
            var buf: [512]u8 = undefined;
            const planes = try wt.join3(gpa, store, &buf, prefix, "");
            defer gpa.free(planes.w);
            defer gpa.free(planes.s);
            defer gpa.free(planes.b);
            return dequantPlanes(gpa, planes.w, planes.s, planes.b, n, k);
        }

        /// `n` rows of `k` MLX 8-bit group-32 codes from their three planes.
        pub fn dequantPlanes(gpa: std.mem.Allocator, w: []const u8, s: []const u8, b: []const u8, n: usize, k: usize) !Bf16Bytes {
            if (w.len != n * k or s.len != n * (k / 32) * 2 or b.len != n * (k / 32) * 2) return error.UnexpectedTensor;
            const out = try gpa.alloc(u16, n * k);
            errdefer gpa.free(out);
            for (0..n) |r| try Self.dequantRow8(w, s, b, k, r, out[r * k ..][0..k]);
            return std.mem.sliceAsBytes(out);
        }

        /// Loads one MLX 8-bit group-32 projection `[n, k]` natively into affine8 group-32 device tiles.
        pub fn loadMlx8Dense(gpa: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, n: usize, k: usize) !wt.Q4 {
            var buf: [512]u8 = undefined;
            const planes = try wt.join3(gpa, store, &buf, prefix, "");
            defer gpa.free(planes.w);
            defer gpa.free(planes.s);
            defer gpa.free(planes.b);
            return (try projection.Affine8Packer.ensure(&store.affine_pack, d)).pack(planes.w, planes.s, planes.b, n, k);
        }

        /// Loads stitched MLX 8-bit group-32 projections `[n, k]` natively into one affine8 group-32 device weight.
        pub fn loadMlx8StitchedDense(gpa: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !wt.Q4 {
            const planes = try wt.stitch(gpa, store, prefix, names);
            defer gpa.free(planes.w);
            defer gpa.free(planes.s);
            defer gpa.free(planes.b);
            return (try projection.Affine8Packer.ensure(&store.affine_pack, d)).pack(planes.w, planes.s, planes.b, n, k);
        }

        /// Loads a hyper-connection block whose weights are MLX 8-bit/32 natively into affine8 group-32 device weights.
        pub fn loadMlx8Hc(gpa: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, inject: bool) !wt.HcW {
            var buf: [240]u8 = undefined;
            const n = wt.low + if (inject) wt.streams else @as(usize, 0);
            const down = try wt.join3(gpa, store, &buf, prefix, ".input_mix_weight_down");
            defer gpa.free(down.w);
            defer gpa.free(down.s);
            defer gpa.free(down.b);
            var dq = if (inject) blk: {
                const inj = try wt.join3(gpa, store, &buf, prefix, ".block_inject_weight");
                defer gpa.free(inj.w);
                defer gpa.free(inj.s);
                defer gpa.free(inj.b);
                const words = try wt.cat(gpa, &.{ down.w, inj.w });
                defer gpa.free(words);
                const scales = try wt.cat(gpa, &.{ down.s, inj.s });
                defer gpa.free(scales);
                const biases = try wt.cat(gpa, &.{ down.b, inj.b });
                defer gpa.free(biases);
                break :blk try (try projection.Affine8Packer.ensure(&store.affine_pack, d)).pack(words, scales, biases, n, wt.wide);
            } else try (try projection.Affine8Packer.ensure(&store.affine_pack, d)).pack(down.w, down.s, down.b, n, wt.wide);
            errdefer dq.free();
            var uq = try loadMlx8Dense(gpa, d, store, try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_up", .{prefix}), wt.wide, wt.low);
            errdefer uq.free();
            const gamma = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix})));
            defer gpa.free(gamma);
            if (gamma.len != wt.wide) return error.UnexpectedTensor;
            const scale = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(gamma));
            return .{ .scale = scale, .down = dq, .up = uq, .n_down = n, .has_inj = @intFromBool(inject) };
        }

        /// Loads an MLX 8-bit/32 `embed_tokens` table as a dense BF16 device table.
        pub fn uploadEmbedMlx8(gpa: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store) !embed.Table {
            const bytes = try dequantMatrix8(gpa, store, "language_model.model.embed_tokens", wt.vocab, wt.dims);
            defer gpa.free(bytes);
            return embed.Table.uploadDense(d, .{ .dtype = .bf16, .rank = 2, .shape = .{ wt.vocab, wt.dims, 1, 1, 1 }, .bytes = bytes });
        }

        /// Dequantizes selected proposal vocabulary rows (`ids`) from an MLX 8-bit/32 `lm_head` to BF16 bytes.
        pub fn draftRows8(gpa: std.mem.Allocator, store: *wt.Store, ids: []const u32) !Bf16Bytes {
            var buf: [120]u8 = undefined;
            const head = try wt.join3(gpa, store, &buf, "language_model.lm_head", "");
            defer gpa.free(head.w);
            defer gpa.free(head.s);
            defer gpa.free(head.b);
            if (head.w.len != wt.vocab * wt.dims or head.s.len != wt.vocab * (wt.dims / 32) * 2) return error.UnexpectedTensor;
            const out = try gpa.alloc(u16, ids.len * wt.dims);
            errdefer gpa.free(out);
            for (ids, 0..) |id, i| {
                if (id >= wt.vocab) return error.UnexpectedTensor;
                try Self.dequantRow8(head.w, head.s, head.b, wt.dims, id, out[i * wt.dims ..][0..wt.dims]);
            }
            return std.mem.sliceAsBytes(out);
        }

        /// Loads one projection into a native qmmf weight for `shared_expert`.
        fn loadNativeShared(gpa: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, key: []const u8, n: usize, k: usize) !wt.Q4 {
            var buf: [512]u8 = undefined;
            const t = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.weight", .{key}));
            if (t.dtype == .u32 and t.rank == 2 and t.dim(1) == k / 8) {
                const planes = try wt.join3(gpa, store, &buf, key, "");
                defer gpa.free(planes.w);
                defer gpa.free(planes.s);
                defer gpa.free(planes.b);
                const out = try gpa.alloc(u16, n * k);
                defer gpa.free(out);
                for (0..n) |r| try embed.dequant(planes.w, planes.s, planes.b, k, r, out[r * k ..][0..k]);
                return projection.dense(gpa, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(out) });
            }
            const q = try @import("cuda_projection_load.zig").NS(S).load(gpa, d, store, key, n, k);
            if (!q.isNative()) return error.UnsupportedQuantization;
            return q;
        }

        /// Gate/up/down `(n, k)` shapes and the width carried into `mixed.Owned`.
        pub const SharedGeometry = struct {
            width: usize,
            projections: [3][2]usize,
        };

        /// The shared gate tensor's rows select the supported geometry independently of the routed width.
        pub fn sharedGeometry(gate_rows: usize) !Self.SharedGeometry {
            if (!@import("cuda_widths.zig").NS(S).sharedSupported(gate_rows)) return error.UnexpectedTensor;
            return .{
                .width = gate_rows,
                .projections = .{ .{ gate_rows, wt.dims }, .{ gate_rows, wt.dims }, .{ wt.dims, gate_rows } },
            };
        }

        /// Loads a TFQ3/TFQ4 hybrid `.tffpw` routed-expert layer and its native shared expert into `mixed.Owned`.
        pub fn loadMixed(gpa: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, mlp_root: []const u8, tffpw_path: []const u8, expected_layer: ?u32) !mixed.Owned {
            return loadMixedRank(gpa, d, store, mlp_root, tffpw_path, expected_layer, 1, 0, false);
        }

        /// Loads one TP rank's routed expert slice `[first, first+count)` from `.tffpw` plus the rank's shared expert.
        pub fn loadMixedRank(
            gpa: std.mem.Allocator,
            d: *cuda.Driver,
            store: *wt.Store,
            mlp_root: []const u8,
            tffpw_path: []const u8,
            expected_layer: ?u32,
            world: usize,
            rank: usize,
            split_shared: bool,
        ) !mixed.Owned {
            const tp = cuda.tfq3_format.tfq_tp;
            const routed = @import("cuda_modelopt_experts.zig").NS(S);
            const projections = @import("cuda_projection_load.zig").NS(S);
            const range = try tp.computeExpertRange(wt.experts_n, @intCast(world), @intCast(rank));
            const is_tfq5 = std.mem.endsWith(u8, tffpw_path, ".tffp5");
            var tables: ?cuda.DeviceBuffer = null;
            var tables4: ?cuda.tfq4.UploadedTables = null;
            var moe_layer: ?cuda.tfq3.OwnedMoeLayer = null;
            var tables5: ?cuda.tfq5.UploadedTables = null;
            var moe_layer5: ?cuda.tfq5.OwnedMoeLayer = null;
            errdefer {
                if (moe_layer5) |*m| m.deinit();
                if (tables5) |*t| t.deinit();
                if (moe_layer) |*m| m.deinit();
                if (tables4) |*t4| t4.free();
                if (tables) |*t| t.free();
            }
            if (is_tfq5) {
                tables5 = try cuda.tfq5.uploadTables(gpa, store.io, d, store.dir);
                moe_layer5 = try cuda.tfq5.moe_rt.uploadMoePathSlice(gpa, store.io, d, tables5.?, tffpw_path, wt.experts_n, wt.dims, wt.moe_w, world, rank);
            } else {
                if (cuda.tfq3_format.hasTables(gpa, store.io, store.dir)) {
                    tables = try cuda.tfq3.uploadTables(gpa, store.io, d, store.dir);
                }
                tables4 = try cuda.tfq4.uploadTablesOptional(gpa, store.io, d, store.dir);
                if (tables == null and tables4 == null) return error.MissingTfq3Tables;
                const t3_ptr: u64 = if (tables) |t| t.ptr else 0;
                const t4_ptr: u64 = if (tables4) |t4| t4.lutPtr() else 0;
                const t4_kind: u32 = if (tables4) |t4| t4.table_kind else 0;
                moe_layer = try cuda.tfq3_tp.uploadTfpwLayerExpertSlice(gpa, store.io, d, tffpw_path, t3_ptr, t4_ptr, t4_kind, wt.experts_n, wt.dims, wt.moe_w, expected_layer, @intCast(world), @intCast(rank));
            }
            var shared: [3]wt.Q4 = @splat(wt.Q4.empty(d));
            errdefer for (&shared) |*p| p.free();
            var buf: [256]u8 = undefined;
            const gate_key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{mlp_root});
            const geometry = try Self.sharedGeometry((try store.tensor(gate_key)).dim(0));
            if (rank == 0 or split_shared) {
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, geometry.projections, 0..) |name, shape, i| {
                    const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.{s}", .{ mlp_root, name });
                    shared[i] = if (split_shared)
                        try projections.loadCut(gpa, d, store, key, shape[0], shape[1], try routed.Cut.init(shape[0], world, rank), .rows)
                    else
                        try loadNativeShared(gpa, d, store, key, shape[0], shape[1]);
                    if (!shared[i].isNative()) return error.UnsupportedQuantization;
                }
            }
            const zero: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
            return .{
                .experts = .{ .up = zero, .down = zero, .up_scale = zero, .down_scale = zero, .width = wt.moe_w, .dims = wt.dims, .count = range.count, .first = range.start },
                .tfq3 = moe_layer,
                .tfq3_tables = tables,
                .tfq4_tables = tables4,
                .tfq5 = moe_layer5,
                .tfq5_tables = tables5,
                .shared = shared,
                .rank = rank,
                .shared_width = geometry.width,
                .world = world,
                .split_shared = split_shared,
            };
        }

        /// Resident GPU byte estimate for a Flash Next TFQ3 checkpoint (layers + native 8-bit non-MoE + optional MTP).
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, drafts: bool) !u64 {
            return deviceWeightBytesRank(gpa, io, dir, 1, 0, drafts);
        }

        /// Non-MoE resident floor: 7 GiB for native MLX 8-bit group-32 shards, 12 GiB conservative floor otherwise.
        fn nonMoeFloorBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
            const p = try std.fs.path.join(gpa, &.{ dir, "nonmoe_q8_00.safetensors" });
            defer gpa.free(p);
            if (std.Io.Dir.cwd().openFile(io, p, .{})) |f| {
                f.close(io);
                return 7 << 30;
            } else |_| return 12 << 30;
        }

        /// Per-rank resident GPU byte estimate for a Flash Next TFQ3 checkpoint at `--tp world`.
        pub fn deviceWeightBytesRank(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            if (world == 0 or rank >= world) return error.BadRank;
            var total: u64 = try nonMoeFloorBytes(gpa, io, dir);
            var name_buf: [32]u8 = undefined;
            const is_tfq5 = cuda.tfq5.hasMoeLayer(gpa, io, dir, 0);
            for (0..wt.layers_n) |i| {
                const fname = if (is_tfq5) try std.fmt.bufPrint(&name_buf, "moe_L{d:0>2}.tffp5", .{i}) else try std.fmt.bufPrint(&name_buf, "layer_{d:0>2}.tffpw", .{i});
                const p = try std.fs.path.join(gpa, &.{ dir, fname });
                defer gpa.free(p);
                const f = std.Io.Dir.cwd().openFile(io, p, .{}) catch continue;
                defer f.close(io);
                total += (try f.length(io) + world - 1) / world;
            }
            if (drafts and rank == 0) {
                const p = try std.fs.path.join(gpa, &.{ dir, if (is_tfq5) "moe_mtp_00.tffp5" else "mtp_00.tffpw" });
                defer gpa.free(p);
                if (std.Io.Dir.cwd().openFile(io, p, .{})) |f| {
                    defer f.close(io);
                    total += try f.length(io);
                } else |_| {}
                total += 1 << 30;
            }
            return total;
        }

        test "MLX 3-bit and 8-bit group-32 dequantization matches exact affine values" {
            // 3-bit: pack codes 0,1,2,3,4,5,6,7 repeated 4 times into 3 u32 words (12 bytes)
            var w3: [12]u8 = @splat(0);
            for (0..32) |j| {
                const code: u32 = @intCast(j & 7);
                const bit = j * 3;
                const wi = bit >> 5;
                const sh: u5 = @intCast(bit & 31);
                var lo = std.mem.readInt(u32, w3[wi * 4 ..][0..4], .little);
                lo |= code << sh;
                std.mem.writeInt(u32, w3[wi * 4 ..][0..4], lo, .little);
                if (sh > 29) {
                    var hi = std.mem.readInt(u32, w3[(wi + 1) * 4 ..][0..4], .little);
                    hi |= code >> @intCast(32 - @as(u6, sh));
                    std.mem.writeInt(u32, w3[(wi + 1) * 4 ..][0..4], hi, .little);
                }
            }
            var sc: [2]u8 = undefined;
            var bi: [2]u8 = undefined;
            std.mem.writeInt(u16, &sc, bf16Of(2.0), .little);
            std.mem.writeInt(u16, &bi, bf16Of(-3.0), .little);
            var out3: [32]u16 = undefined;
            try dequantRow3(&w3, &sc, &bi, 32, 0, &out3);
            for (0..32) |j| try std.testing.expectEqual(bf16Of(@as(f32, @floatFromInt(j & 7)) * 2.0 - 3.0), out3[j]);

            // 8-bit: codes 0..31 directly in 32 bytes
            var w8: [32]u8 = undefined;
            for (&w8, 0..) |*b, j| b.* = @intCast(j);
            var out8: [32]u16 = undefined;
            try Self.dequantRow8(&w8, &sc, &bi, 32, 0, &out8);
            for (0..32) |j| try std.testing.expectEqual(bf16Of(@as(f32, @floatFromInt(j)) * 2.0 - 3.0), out8[j]);
        }

        test "TFQ3 matrix bytes keep their u16 alignment, so every caller's free matches the alloc (#5459)" {
            const a = std.testing.allocator;
            var w: [64]u8 = undefined; // two rows of 32 codes
            for (&w, 0..) |*b, j| b.* = @intCast(j & 31);
            var scales: [4]u8 = undefined; // two rows, one group of 32 each
            var biases: [4]u8 = undefined;
            for ([_]usize{ 0, 2 }) |at| {
                std.mem.writeInt(u16, scales[at..][0..2], bf16Of(2.0), .little);
                std.mem.writeInt(u16, biases[at..][0..2], bf16Of(-3.0), .little);
            }
            const out = try dequantPlanes(a, &w, &scales, &biases, 2, 32);
            defer a.free(out); // the caller's free, as cuda_prompt's embed and lm_head uploads do: a plain []u8 aborts serve
            try std.testing.expectEqual(@as(usize, 2 * 32 * 2), out.len);
            const words = std.mem.bytesAsSlice(u16, out);
            try std.testing.expectEqual(bf16Of(-3.0), words[0]);
            try std.testing.expectEqual(bf16Of(31 * 2.0 - 3.0), words[31]);
            try std.testing.expectEqual(bf16Of(-3.0), words[32]); // the second row dequantizes on its own
            try std.testing.expectEqual(bf16Of(31 * 2.0 - 3.0), words[63]);
        }

        test "FlashNext CUDA TFQ3 TP=2 splits routed expert bytes evenly and assigns MTP to rank 0" {
            const a = std.testing.allocator;
            const io = std.testing.io;
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
            defer a.free(dir);
            const layer_data = try a.alloc(u8, 4096);
            defer a.free(layer_data);
            @memset(layer_data, 0);
            try tmp.dir.writeFile(io, .{ .sub_path = "layer_00.tffpw", .data = layer_data });
            try tmp.dir.writeFile(io, .{ .sub_path = "mtp_00.tffpw", .data = layer_data[0..2048] });

            const b1 = try deviceWeightBytesRank(a, io, dir, 1, 0, true);
            const r0 = try deviceWeightBytesRank(a, io, dir, 2, 0, true);
            const r1 = try deviceWeightBytesRank(a, io, dir, 2, 1, true);
            try std.testing.expectEqual(@as(u64, (12 << 30) + 4096 + 2048 + (1 << 30)), b1);
            try std.testing.expectEqual(@as(u64, (12 << 30) + 2048 + 2048 + (1 << 30)), r0);
            try std.testing.expectEqual(@as(u64, (12 << 30) + 2048), r1);
            try tmp.dir.writeFile(io, .{ .sub_path = "nonmoe_q8_00.safetensors", .data = "" });
            try std.testing.expectEqual(@as(u64, (7 << 30) + 4096 + 2048 + (1 << 30)), try deviceWeightBytesRank(a, io, dir, 1, 0, true));
            try std.testing.expectError(error.BadRank, deviceWeightBytesRank(a, io, dir, 2, 2, false));
        }
    };
}

pub const SharedGeometry = NS(flashnext_geom.flashnext).SharedGeometry;
pub const sharedGeometry = NS(flashnext_geom.flashnext).sharedGeometry;
pub const dequantRow8 = NS(flashnext_geom.flashnext).dequantRow8;
