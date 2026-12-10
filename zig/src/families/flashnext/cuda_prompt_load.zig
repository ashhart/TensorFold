const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // One resident copy of every decoder layer. The prompt forward reads these, it does not reload them.

        const std = @import("std");
        const cuda = @import("cuda");
        const embed = @import("cuda_embed.zig");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);
        const projections = @import("cuda_projection_load.zig").NS(S);
        const dense_split = @import("cuda_dense_split.zig").NS(S);
        const Cut = @import("cuda_modelopt_experts.zig").NS(S).Cut;
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const scale_idx = @import("cuda_scale_index.zig");
        const heads_cut = @import("heads_cut.zig").NS(S);
        const exl3_load = @import("exl3/pack/cuda_exl3_load.zig").NS(S);

        const layers_n = wt.layers_n;
        const dims = wt.dims;
        const wide = wt.wide;
        const experts_n = wt.experts_n;
        const moe_w = wt.moe_w;
        const head_dim = wt.head_dim;
        const index_dim = wt.index_dim;
        const proj_n = wt.proj_n;
        const out_k = wt.out_k;
        const ple_layer = wt.ple_layer;
        const block_bytes = wt.block_bytes;
        const cint = wt.cint;
        const Store = wt.Store;
        const Face = wt.Face;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;
        const linearLayer = wt.linearLayer;
        const asF32 = wt.asF32;
        const join3 = wt.join3;
        const loadHc = wt.loadHc;

        const OwnedFace = struct {
            face: Face,
            w: []u8,
            s: []u8,
            b: []u8,

            fn free(self: *OwnedFace, gpa: std.mem.Allocator) void {
                gpa.free(self.w);
                gpa.free(self.s);
                gpa.free(self.b);
            }
        };

        pub fn faceOf(store: *Store, buf: []u8, prefix: []const u8, name: []const u8, routed: bool, n: usize, k: usize) !Face {
            const w = try store.hold(try std.fmt.bufPrint(buf, "{s}{s}.weight", .{ prefix, name }));
            const sc = try store.hold(try std.fmt.bufPrint(buf, "{s}{s}.scales", .{ prefix, name }));
            const b = try store.hold(try std.fmt.bufPrint(buf, "{s}{s}.biases", .{ prefix, name }));
            const k8 = k / 8;
            const kg = k / 32;
            if (routed) {
                if (!w.is(.u32, &.{ experts_n, n, k8 }) or !sc.is(.bf16, &.{ experts_n, n, kg }) or !b.is(.bf16, &.{ experts_n, n, kg })) return error.UnexpectedTensor;
            } else if (!w.is(.u32, &.{ n, k8 }) or !sc.is(.bf16, &.{ n, kg }) or !b.is(.bf16, &.{ n, kg })) return error.UnexpectedTensor;
            return .{ .w = w.bytes, .s = sc.bytes, .b = b.bytes, .n = n, .k = k, .routed = routed };
        }

        pub const Layer = struct {
            attn_hc: HcW,
            mlp_hc: HcW,
            proj: Q4,
            out: Q4,
            router: cuda.DeviceBuffer,
            linear: bool,
            cw: cuda.DeviceBuffer,
            a_log: cuda.DeviceBuffer,
            dt: cuda.DeviceBuffer,
            norm: cuda.DeviceBuffer,
            q_scale: cuda.DeviceBuffer,
            k_scale: cuda.DeviceBuffer,
            i_scale: cuda.DeviceBuffer,
            /// The indexer's k_layernorm (fp32), the pooled keys' RMSNorm scale.
            ik_scale: cuda.DeviceBuffer,
            key: Q4,
            val: Q4,
            nk: cuda.DeviceBuffer,
            nq: cuda.DeviceBuffer,
            nc: cuda.DeviceBuffer,
            ple_cw: cuda.DeviceBuffer,
            /// Packed gate and up for every routed expert plus the shared expert at index 512.
            experts_up: cuda.DeviceBuffer,
            experts_down: cuda.DeviceBuffer,
            experts_up_table: cuda.DeviceBuffer,
            experts_down_table: cuda.DeviceBuffer,
            native_experts: ?mixed.Owned = null,
            /// The input columns of `out` this rank keeps under the dense split (null: the whole projection).
            dense_cut: ?Cut = null,
            /// The heads this rank computes of the layer: the whole layer unless the head split cuts it.
            heads: Heads = .full,
            /// EXL3 routed experts with the shared one as id 512 (cuda_exl3_load.zig).
            exl3: ?*exl3_load.Experts = null,

            pub fn free(self: *Layer, gpa: std.mem.Allocator) void {
                _ = gpa;
                if (self.exl3) |x| x.destroy();
                self.attn_hc.free();
                self.mlp_hc.free();
                self.proj.free();
                self.out.free();
                self.router.free();
                self.cw.free();
                self.a_log.free();
                self.dt.free();
                self.norm.free();
                self.q_scale.free();
                self.k_scale.free();
                self.i_scale.free();
                self.ik_scale.free();
                self.key.free();
                self.val.free();
                self.nk.free();
                self.nq.free();
                self.nc.free();
                self.ple_cw.free();
                if (self.native_experts) |*e| e.free();
                self.experts_up.free();
                self.experts_down.free();
                self.experts_up_table.free();
                self.experts_down_table.free();
            }
        };

        fn deadBuf(d: *cuda.Driver) cuda.DeviceBuffer {
            return .{ .d = d, .ptr = 0, .len = 0 };
        }

        fn blankFace() OwnedFace {
            return .{ .face = .{ .w = &.{}, .s = &.{}, .b = &.{}, .n = 0, .k = 0, .routed = false }, .w = &.{}, .s = &.{}, .b = &.{} };
        }

        /// Copy one expert tensor out of the checkpoint so the shard can be closed.
        fn keepFace(gpa: std.mem.Allocator, store: *Store, buf: []u8, prefix: []const u8, name: []const u8, routed: bool, n: usize, k: usize) !OwnedFace {
            const view = try faceOf(store, buf, prefix, name, routed, n, k);
            const w = try gpa.dupe(u8, view.w);
            errdefer gpa.free(w);
            const s = try gpa.dupe(u8, view.s);
            errdefer gpa.free(s);
            const b = try gpa.dupe(u8, view.b);
            return .{ .face = .{ .w = w, .s = s, .b = b, .n = n, .k = k, .routed = routed }, .w = w, .s = s, .b = b };
        }

        fn packDevice(driver: *cuda.Driver, stream: *cuda.Stream, pack_fn: cuda.Function, words: []const u8, scales: []const u8, biases: []const u8, e: usize, n: usize, k: usize) !cuda.DeviceBuffer {
            const kg = k / 32;
            const nb = n / 32;
            var w_b = try cuda.DeviceBuffer.fromHost(driver, words);
            defer w_b.free();
            var s_b = try cuda.DeviceBuffer.fromHost(driver, scales);
            defer s_b.free();
            var b_b = try cuda.DeviceBuffer.fromHost(driver, biases);
            defer b_b.free();
            var out_b = try cuda.DeviceBuffer.alloc(driver, e * nb * kg * block_bytes);
            errdefer out_b.free();
            var a: cuda.Args = .{};
            a.add(w_b.ptr);
            a.add(s_b.ptr);
            a.add(b_b.ptr);
            a.add(out_b.ptr);
            a.add(cint(n));
            a.add(cint(k / 8));
            a.add(cint(kg));
            a.add(cint(nb));
            a.add(cint(1)); // one table, the 0th (pair tables interleave two)
            a.add(cint(0));
            try cuda.launch.launch(pack_fn, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(nb), .z = @intCast(e) }, .block = .{ .x = 160 } }, stream.*, &a);
            try stream.synchronize();
            return out_b;
        }

        /// Routed experts, then the shared expert as index `experts_n`, in the kernel's packed layout.
        fn packAll(driver: *cuda.Driver, stream: *cuda.Stream, pack_fn: cuda.Function, routed: OwnedFace, shared: OwnedFace) !cuda.DeviceBuffer {
            const n = routed.face.n;
            const k = routed.face.k;
            var bulk = try packDevice(driver, stream, pack_fn, routed.w, routed.s, routed.b, experts_n, n, k);
            defer bulk.free();
            var one = try packDevice(driver, stream, pack_fn, shared.w, shared.s, shared.b, 1, n, k);
            defer one.free();
            if (bulk.len != experts_n * one.len) return error.UnexpectedTensor;
            var out = try cuda.DeviceBuffer.alloc(driver, bulk.len + one.len);
            errdefer out.free();
            try out.copyFrom(0, bulk.ptr, bulk.len, stream.handle);
            try out.copyFrom(bulk.len, one.ptr, one.len, stream.handle);
            try stream.synchronize();
            return out;
        }

        fn stackHalves(gpa: std.mem.Allocator, gate: []const u8, up: []const u8) ![]u8 {
            if (gate.len != up.len or gate.len % block_bytes != 0) return error.UnexpectedTensor;
            const nblk = gate.len / block_bytes;
            const out = try gpa.alloc(u8, gate.len + up.len);
            for (0..nblk) |b| {
                @memcpy(out[b * 2 * block_bytes ..][0..block_bytes], gate[b * block_bytes ..][0..block_bytes]);
                @memcpy(out[b * 2 * block_bytes + block_bytes ..][0..block_bytes], up[b * block_bytes ..][0..block_bytes]);
            }
            return out;
        }

        /// Gate and up blocks side by side, which is the SwiGLU weight the expert kernel reads.
        fn stackUp(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, gate: cuda.DeviceBuffer, up: cuda.DeviceBuffer) !cuda.DeviceBuffer {
            const graw = try gpa.alloc(u8, gate.len);
            defer gpa.free(graw);
            const uraw = try gpa.alloc(u8, up.len);
            defer gpa.free(uraw);
            try stream.synchronize();
            try gate.download(0, graw);
            try up.download(0, uraw);
            const stacked = try stackHalves(gpa, graw, uraw);
            defer gpa.free(stacked);
            return cuda.DeviceBuffer.fromHost(driver, stacked);
        }

        /// A layer's Living Weights pocket from its widened shared expert.
        pub const Pocket = struct { gate: []f32, up: []f32, down: []f32, n: usize = 0 };

        /// Neurons a pocket holds at most (fn_back's max_pocket).
        pub const max_pocket = 128;

        fn code(words: []const u8, i: usize) u32 {
            const w = std.mem.readInt(u32, words[(i / 8) * 4 ..][0..4], .little);
            return (w >> @intCast(4 * (i % 8))) & 0xf;
        }

        fn half(bytes: []const u8, i: usize) f32 {
            return wt.promote(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
        }

        /// A shared expert's input projection: first moe_w rows kept.
        fn keepWide(gpa: std.mem.Allocator, store: *Store, buf: []u8, prefix: []const u8, name: []const u8, width: usize, k: usize, out: ?[]f32) !OwnedFace {
            if (width == moe_w) return keepFace(gpa, store, buf, prefix, name, false, moe_w, k);
            const view = try faceOf(store, buf, prefix, name, false, width, k);
            const k8 = k / 8;
            const kg = k / 32;
            const w = try gpa.dupe(u8, view.w[0 .. moe_w * k8 * 4]);
            errdefer gpa.free(w);
            const s = try gpa.dupe(u8, view.s[0 .. moe_w * kg * 2]);
            errdefer gpa.free(s);
            const b = try gpa.dupe(u8, view.b[0 .. moe_w * kg * 2]);
            if (out) |o| for (moe_w..width) |r| for (0..k) |c| {
                const g = r * kg + c / 32;
                o[(r - moe_w) * k + c] = half(view.s, g) * @as(f32, @floatFromInt(code(view.w, r * k + c))) + half(view.b, g);
            };
            return .{ .face = .{ .w = w, .s = s, .b = b, .n = moe_w, .k = k, .routed = false }, .w = w, .s = s, .b = b };
        }

        /// Its output projection: each row's first moe_w columns kept.
        fn keepDown(gpa: std.mem.Allocator, store: *Store, buf: []u8, prefix: []const u8, name: []const u8, width: usize, out: ?[]f32) !OwnedFace {
            if (width == moe_w) return keepFace(gpa, store, buf, prefix, name, false, dims, moe_w);
            const view = try faceOf(store, buf, prefix, name, false, dims, width);
            const w8 = width / 8;
            const wg = width / 32;
            const w = try gpa.alloc(u8, dims * (moe_w / 8) * 4);
            errdefer gpa.free(w);
            const s = try gpa.alloc(u8, dims * (moe_w / 32) * 2);
            errdefer gpa.free(s);
            const b = try gpa.alloc(u8, dims * (moe_w / 32) * 2);
            for (0..dims) |o| {
                @memcpy(w[o * (moe_w / 8) * 4 ..][0 .. (moe_w / 8) * 4], view.w[o * w8 * 4 ..][0 .. (moe_w / 8) * 4]);
                @memcpy(s[o * (moe_w / 32) * 2 ..][0 .. (moe_w / 32) * 2], view.s[o * wg * 2 ..][0 .. (moe_w / 32) * 2]);
                @memcpy(b[o * (moe_w / 32) * 2 ..][0 .. (moe_w / 32) * 2], view.b[o * wg * 2 ..][0 .. (moe_w / 32) * 2]);
                if (out) |x| for (moe_w..width) |c| {
                    const g = o * wg + c / 32;
                    x[(c - moe_w) * dims + o] = half(view.s, g) * @as(f32, @floatFromInt(code(view.w, o * width + c))) + half(view.b, g);
                };
            }
            return .{ .face = .{ .w = w, .s = s, .b = b, .n = dims, .k = moe_w, .routed = false }, .w = w, .s = s, .b = b };
        }

        pub fn loadLayer(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, store: *Store, pack_fn: cuda.Function, layer: usize) !Layer {
            return loadLayerRank(gpa, driver, stream, store, pack_fn, null, layer, 1, 0, null);
        }

        pub fn loadLayerRank(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, store: *Store, pack_fn: cuda.Function, pack_idx_fn: ?cuda.Function, layer: usize, world: usize, rank: usize, pocket: ?*Pocket) !Layer {
            var buf: [80]u8 = undefined;
            const base = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}", .{layer});
            return loadLayerAtRank(gpa, driver, stream, store, pack_fn, pack_idx_fn, base, linearLayer(layer), layer == ple_layer, world, rank, pocket);
        }

        /// The decoder layer under `base` (the MTP head's layer).
        pub fn loadLayerAt(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, store: *Store, pack_fn: cuda.Function, pack_idx_fn: ?cuda.Function, base: []const u8, linear: bool, with_ple: bool) !Layer {
            return loadLayerAtRank(gpa, driver, stream, store, pack_fn, pack_idx_fn, base, linear, with_ple, 1, 0, null);
        }

        fn loadLayerAtRank(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, store: *Store, pack_fn: cuda.Function, pack_idx_fn: ?cuda.Function, base: []const u8, linear: bool, with_ple: bool, world: usize, rank: usize, pocket: ?*Pocket) !Layer {
            // decided before any view is held: deciding maps layer 0's shard
            const heads = try dense_split.heads(store, world);
            const cut: ?Cut = if (!heads.eql(.full)) try Cut.init(dims, world, rank) else null;
            // the rank's place among the heads' holders: 0 when one rank holds them all
            const at: usize = if (cut != null) rank else 0;
            var buf: [200]u8 = undefined;
            var base_buf: [80]u8 = undefined;
            @memcpy(base_buf[0..base.len], base);
            const root = base_buf[0..base.len];
            var attn_hc = try loadHc(gpa, driver, store, try std.fmt.bufPrint(&buf, "{s}.attn_hyper_connection", .{root}), true);
            errdefer attn_hc.free();
            var mlp_hc = try loadHc(gpa, driver, store, try std.fmt.bufPrint(&buf, "{s}.mlp_hyper_connection", .{root}), true);
            errdefer mlp_hc.free();
            const mlp = try std.fmt.bufPrint(&buf, "{s}.mlp", .{root});
            var mlp_buf: [96]u8 = undefined;
            @memcpy(mlp_buf[0..mlp.len], mlp);
            const mlp_root = mlp_buf[0..mlp.len];
            const gate = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.gate.weight", .{mlp_root}));
            if (!gate.is(.bf16, &.{ experts_n, dims })) return error.UnexpectedTensor;
            const gate_copy = try gpa.alloc(u8, gate.bytes.len);
            defer gpa.free(gate_copy);
            @memcpy(gate_copy, gate.bytes);
            const router = try gpa.alloc(u16, (experts_n + 1) * dims);
            defer gpa.free(router);
            @memcpy(std.mem.sliceAsBytes(router[0 .. experts_n * dims]), gate_copy);
            const sg_tensor = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.shared_expert_gate.weight", .{mlp_root}));
            if (sg_tensor.dtype == .bf16) {
                if (!sg_tensor.is(.bf16, &.{ 1, dims }) or sg_tensor.bytes.len != dims * 2) return error.UnexpectedTensor;
                @memcpy(std.mem.sliceAsBytes(router[experts_n * dims ..]), sg_tensor.bytes);
            } else {
                const sg = try join3(gpa, store, &buf, mlp_root, ".shared_expert_gate");
                defer gpa.free(sg.w);
                defer gpa.free(sg.s);
                defer gpa.free(sg.b);
                if (sg.w.len == dims) try @import("cuda_tfq3.zig").NS(S).dequantRow8(sg.w, sg.s, sg.b, dims, 0, router[experts_n * dims ..][0..dims]) else try embed.dequant(sg.w, sg.s, sg.b, dims, 0, router[experts_n * dims ..][0..dims]);
            }
            var router_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(router));
            errdefer router_b.free();

            var proj_q = Q4.empty(driver);
            var out_q = Q4.empty(driver);
            errdefer proj_q.free();
            errdefer out_q.free();
            var cw_b = deadBuf(driver);
            var a_b = deadBuf(driver);
            var dt_b = deadBuf(driver);
            var nw_b = deadBuf(driver);
            var qs_b = deadBuf(driver);
            var ks_b = deadBuf(driver);
            var is_b = deadBuf(driver);
            var iks_b = deadBuf(driver);
            var key_q = Q4.empty(driver);
            var val_q = Q4.empty(driver);
            errdefer key_q.free();
            errdefer val_q.free();
            var nk_b = deadBuf(driver);
            var nq_b = deadBuf(driver);
            var nc_b = deadBuf(driver);
            var pcw_b = deadBuf(driver);
            errdefer cw_b.free();
            errdefer a_b.free();
            errdefer dt_b.free();
            errdefer nw_b.free();
            errdefer qs_b.free();
            errdefer ks_b.free();
            errdefer is_b.free();
            errdefer iks_b.free();
            errdefer nk_b.free();
            errdefer nq_b.free();
            errdefer nc_b.free();
            errdefer pcw_b.free();
            if (linear) {
                const pre = try std.fmt.bufPrint(&buf, "{s}.linear_attn", .{root});
                var pre_buf: [120]u8 = undefined;
                @memcpy(pre_buf[0..pre.len], pre);
                const lp = pre_buf[0..pre.len];
                if (cut != null) {
                    const st = try heads_cut.delta(heads, at);
                    proj_q = try projections.loadStitchedCut(gpa, driver, store, lp, &heads_cut.delta_parts, &st.ranges, st.n, dims, st.sk);
                } else proj_q = try projections.loadStitched(gpa, driver, store, lp, &heads_cut.delta_parts, gdn.proj_width, dims);
                const out_name = try std.fmt.bufPrint(&buf, "{s}.out_proj", .{lp});
                out_q = if (cut) |c| try projections.loadCut(gpa, driver, store, out_name, dims, gdn.value_dim, c, .rows) else try projections.load(gpa, driver, store, out_name, dims, gdn.value_dim);
                const conv = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.conv1d.weight", .{lp}));
                if ((store.full_pack and conv.dtype != .bf16) or conv.bytes.len != gdn.conv_dim * gdn.taps * 2) return error.UnexpectedTensor;
                if (cut != null) {
                    const kept = try heads_cut.convRows(gpa, conv, heads, at);
                    defer gpa.free(kept);
                    cw_b = try cuda.DeviceBuffer.fromHost(driver, kept);
                } else cw_b = try cuda.DeviceBuffer.fromHost(driver, conv.bytes);
                const a_log = try asF32(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.A_log", .{lp})));
                defer gpa.free(a_log);
                const dt = try asF32(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.dt_bias", .{lp})));
                defer gpa.free(dt);
                if (a_log.len != gdn.nv or dt.len != gdn.nv) return error.UnexpectedTensor;
                a_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(try heads_cut.valueSlice(a_log, heads, at)));
                dt_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(try heads_cut.valueSlice(dt, heads, at)));
                const norm = try store.copyOf(try std.fmt.bufPrint(&buf, "{s}.norm.weight", .{lp}));
                defer gpa.free(norm);
                nw_b = try cuda.DeviceBuffer.fromHost(driver, norm);
            } else {
                const pre = try std.fmt.bufPrint(&buf, "{s}.self_attn", .{root});
                var pre_buf: [120]u8 = undefined;
                @memcpy(pre_buf[0..pre.len], pre);
                const ap = pre_buf[0..pre.len];
                if (cut != null) {
                    const st = try heads_cut.attention(heads, at);
                    proj_q = try projections.loadStitchedCut(gpa, driver, store, ap, &heads_cut.attention_parts, &st.ranges, st.n, dims, st.sk);
                } else proj_q = try projections.loadStitched(gpa, driver, store, ap, &heads_cut.attention_parts, proj_n, dims);
                const out_name = try std.fmt.bufPrint(&buf, "{s}.o_proj", .{ap});
                out_q = if (cut) |c| try projections.loadCut(gpa, driver, store, out_name, dims, out_k, c, .rows) else try projections.load(gpa, driver, store, out_name, dims, out_k);
                const qn = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.q_norm.weight", .{ap})));
                defer gpa.free(qn);
                const kn = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.k_norm.weight", .{ap})));
                defer gpa.free(kn);
                const iqn = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.q_layernorm.weight", .{ap})));
                defer gpa.free(iqn);
                const ikn = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.k_layernorm.weight", .{ap})));
                defer gpa.free(ikn);
                if (qn.len != head_dim or kn.len != head_dim or iqn.len != index_dim or ikn.len != index_dim) return error.UnexpectedTensor;
                qs_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(qn));
                ks_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(kn));
                is_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(iqn));
                iks_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(ikn));
            }
            if (with_ple) {
                const pre = try std.fmt.bufPrint(&buf, "{s}.ple", .{root});
                var pre_buf: [96]u8 = undefined;
                @memcpy(pre_buf[0..pre.len], pre);
                const pp = pre_buf[0..pre.len];
                key_q = try projections.load(gpa, driver, store, try std.fmt.bufPrint(&buf, "{s}.key_proj", .{pp}), wide, dims);
                val_q = try projections.load(gpa, driver, store, try std.fmt.bufPrint(&buf, "{s}.value_proj", .{pp}), dims, dims);
                if (store.full_pack) try exl3_load.pleRows(gpa, driver, store, &key_q, &val_q);
                const nk = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.norm_key.weight", .{pp})));
                defer gpa.free(nk);
                const nq = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.norm_query.weight", .{pp})));
                defer gpa.free(nq);
                const nc = try store.normScale(gpa, try store.tensor(try std.fmt.bufPrint(&buf, "{s}.norm_conv.weight", .{pp})));
                defer gpa.free(nc);
                if (nk.len != wide or nq.len != wide or nc.len != wide) return error.UnexpectedTensor;
                nk_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(nk));
                nq_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(nq));
                nc_b = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(nc));
                const conv = try store.tensor(try std.fmt.bufPrint(&buf, "{s}.conv1d.weight", .{pp}));
                if ((store.full_pack and conv.dtype != .bf16) or conv.bytes.len != wide * 4 * 2) return error.UnexpectedTensor;
                pcw_b = try cuda.DeviceBuffer.fromHost(driver, conv.bytes);
            }

            var native_experts: ?mixed.Owned = null;
            errdefer if (native_experts) |*e| e.free();
            var experts_up = deadBuf(driver);
            errdefer experts_up.free();
            var experts_down = deadBuf(driver);
            errdefer experts_down.free();
            var experts_up_table = deadBuf(driver);
            errdefer experts_up_table.free();
            var experts_down_table = deadBuf(driver);
            errdefer experts_down_table.free();
            const fused_bf16 = flashnext_geom.isQwen4Moe(S) and store.has(try std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{mlp_root}));
            var exl3_experts: ?*exl3_load.Experts = null;
            errdefer if (exl3_experts) |x| x.destroy();
            if (store.full_pack and exl3_load.hasExperts(store, mlp_root)) {
                exl3_experts = try exl3_load.experts(gpa, driver, store, mlp_root, world, rank);
            } else if (@import("cuda_tfq3.zig").NS(S).layerFile(gpa, store.io, store.dir, root)) |tffpw_path| {
                defer gpa.free(tffpw_path);
                native_experts = try @import("cuda_tfq3.zig").NS(S).loadMixedRank(gpa, driver, store, mlp_root, tffpw_path, try @import("cuda_tfq3.zig").NS(S).expectedLayer(root), world, rank, cut != null);
            } else if (store.has(try std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.trellis", .{mlp_root}))) {
                native_experts = try @import("cuda_exl3.zig").NS(S).loadMixedRank(gpa, driver, store, mlp_root, world, rank, cut != null);
            } else if (fused_bf16 or store.has(try std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.weight", .{mlp_root}))) {
                native_experts = try mixed.load(gpa, driver, stream.*, store, mlp_root, world, rank, cut != null, fused_bf16);
            } else {
                if (world != 1 or rank != 0) return error.UnsupportedQuantization;
                const legacy = legacy_block: {
                    var shared: [3]OwnedFace = .{ blankFace(), blankFace(), blankFace() };
                    errdefer for (&shared) |*f| f.free(gpa);
                    // a folder Living Weights taught holds a wider shared expert (its 640 neurons, then the pocket's)
                    const width = (try store.hold(try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{mlp_root}))).dim(0);
                    if (width < moe_w or (width - moe_w) % 32 != 0 or width - moe_w > max_pocket) return error.UnexpectedTensor;
                    if (pocket) |pk| pk.n = width - moe_w;
                    shared[0] = try keepWide(gpa, store, &buf, mlp_root, ".shared_expert.gate_proj", width, dims, if (pocket) |pk| pk.gate else null);
                    shared[1] = try keepWide(gpa, store, &buf, mlp_root, ".shared_expert.up_proj", width, dims, if (pocket) |pk| pk.up else null);
                    shared[2] = try keepDown(gpa, store, &buf, mlp_root, ".shared_expert.down_proj", width, if (pocket) |pk| pk.down else null);
                    var routed: [3]OwnedFace = .{ blankFace(), blankFace(), blankFace() };
                    errdefer for (&routed) |*f| f.free(gpa);
                    routed[0] = try keepFace(gpa, store, &buf, mlp_root, ".switch_mlp.gate_proj", true, moe_w, dims);
                    routed[1] = try keepFace(gpa, store, &buf, mlp_root, ".switch_mlp.up_proj", true, moe_w, dims);
                    routed[2] = try keepFace(gpa, store, &buf, mlp_root, ".switch_mlp.down_proj", true, dims, moe_w);
                    var up_w = deadBuf(driver);
                    errdefer up_w.free();
                    var up_t = deadBuf(driver);
                    errdefer up_t.free();
                    if (pack_idx_fn) |pidx| {
                        const rg: scale_idx.Face = .{ .w = routed[0].w, .s = routed[0].s, .b = routed[0].b, .n = moe_w, .k = dims };
                        const sg: scale_idx.Face = .{ .w = shared[0].w, .s = shared[0].s, .b = shared[0].b, .n = moe_w, .k = dims };
                        const ru: scale_idx.Face = .{ .w = routed[1].w, .s = routed[1].s, .b = routed[1].b, .n = moe_w, .k = dims };
                        const su: scale_idx.Face = .{ .w = shared[1].w, .s = shared[1].s, .b = shared[1].b, .n = moe_w, .k = dims };
                        if (try scale_idx.packUp(gpa, driver, stream, pidx, experts_n, rg, sg, ru, su)) |p| {
                            up_w = p.weights;
                            up_t = p.table;
                        }
                    }
                    if (up_w.len == 0) {
                        var gate_p = try packAll(driver, stream, pack_fn, routed[0], shared[0]);
                        errdefer gate_p.free();
                        var up_p = try packAll(driver, stream, pack_fn, routed[1], shared[1]);
                        errdefer up_p.free();
                        up_w = try stackUp(gpa, driver, stream, gate_p, up_p);
                        gate_p.free();
                        up_p.free();
                    }
                    var down_w = deadBuf(driver);
                    errdefer down_w.free();
                    var down_t = deadBuf(driver);
                    errdefer down_t.free();
                    if (pack_idx_fn) |pidx| {
                        const rd: scale_idx.Face = .{ .w = routed[2].w, .s = routed[2].s, .b = routed[2].b, .n = dims, .k = moe_w };
                        const sd: scale_idx.Face = .{ .w = shared[2].w, .s = shared[2].s, .b = shared[2].b, .n = dims, .k = moe_w };
                        if (try scale_idx.packDown(gpa, driver, stream, pidx, experts_n, rd, sd)) |p| {
                            down_w = p.weights;
                            down_t = p.table;
                        }
                    }
                    if (down_w.len == 0) down_w = try packAll(driver, stream, pack_fn, routed[2], shared[2]);
                    for (&shared) |*f| f.free(gpa);
                    for (&routed) |*f| f.free(gpa);
                    shared = .{ blankFace(), blankFace(), blankFace() };
                    routed = .{ blankFace(), blankFace(), blankFace() };
                    break :legacy_block .{ up_w, down_w, up_t, down_t };
                };
                experts_up = legacy[0];
                experts_down = legacy[1];
                experts_up_table = legacy[2];
                experts_down_table = legacy[3];
            }
            store.release();
            return .{
                .attn_hc = attn_hc,
                .mlp_hc = mlp_hc,
                .proj = proj_q,
                .out = out_q,
                .router = router_b,
                .linear = linear,
                .cw = cw_b,
                .a_log = a_b,
                .dt = dt_b,
                .norm = nw_b,
                .q_scale = qs_b,
                .k_scale = ks_b,
                .i_scale = is_b,
                .ik_scale = iks_b,
                .key = key_q,
                .val = val_q,
                .nk = nk_b,
                .nq = nq_b,
                .nc = nc_b,
                .ple_cw = pcw_b,
                .experts_up = experts_up,
                .experts_down = experts_down,
                .experts_up_table = experts_up_table,
                .experts_down_table = experts_down_table,
                .native_experts = native_experts,
                .dense_cut = cut,
                .heads = heads,
                .exl3 = exl3_experts,
            };
        }
    };
}
