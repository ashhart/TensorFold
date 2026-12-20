//! Flash Next EXL3 routed experts on CUDA: mul1/mcg/3inst trellis experts, BF16/MXFP8 backbone.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const mixed = @import("cuda_mixed_experts.zig").NS(S);
        const routed = @import("cuda_modelopt_experts.zig").NS(S);
        const projections = @import("cuda_projection_load.zig").NS(S);
        const dense_split = @import("cuda_dense_split.zig").NS(S);

        pub const Owned = mixed.Exl3;

        fn quantBlock(root: std.json.Value) ?std.json.ObjectMap {
            if (root != .object) return null;
            if (root.object.get("quantization_config")) |q| if (q == .object) return q.object;
            if (root.object.get("text_config")) |t| if (t == .object) if (t.object.get("quantization_config")) |q| if (q == .object) return q.object;
            return null;
        }

        /// Validates EXL3 `quantization_config` fields, returning the first failing field name or null.
        pub fn mismatch(quant: std.json.ObjectMap) ?[]const u8 {
            const qm = quant.get("quant_method") orelse return "quantization_config.quant_method";
            if (qm != .string or !std.mem.eql(u8, qm.string, "exl3")) return "quantization_config.quant_method";
            if (quant.get("codebook")) |cb| {
                if (cb != .null) {
                    if (cb != .string) return "quantization_config.codebook";
                    if (!std.mem.eql(u8, cb.string, "mul1") and !std.mem.eql(u8, cb.string, "mcg") and !std.mem.eql(u8, cb.string, "3inst")) {
                        return "quantization_config.codebook";
                    }
                }
            }
            return null;
        }

        /// Whether `config_json` declares EXL3 (`quant_method == "exl3"`).
        pub fn isExl3Json(gpa: std.mem.Allocator, config_json: []const u8) bool {
            const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
            defer parsed.deinit();
            const q = quantBlock(parsed.value) orelse return false;
            const m = q.get("quant_method") orelse return false;
            return m == .string and std.mem.eql(u8, m.string, "exl3");
        }

        /// Whether `dir/config.json` declares an EXL3 checkpoint.
        pub fn isExl3(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
            defer gpa.free(path);
            const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return false;
            defer gpa.free(text);
            return isExl3Json(gpa, text);
        }

        fn expandSigns(packed_bytes: []const u8, out_f16_bytes: []u8) !void {
            if (packed_bytes.len % 2 != 0 or out_f16_bytes.len != packed_bytes.len * 16) return error.BadScales;
            const words = packed_bytes.len / 2;
            for (0..words) |w| {
                const word = std.mem.readInt(u16, packed_bytes[w * 2 ..][0..2], .little);
                for (0..16) |bit| {
                    const val: u16 = if (((word >> @intCast(bit)) & 1) != 0) 0xbc00 else 0x3c00;
                    std.mem.writeInt(u16, out_f16_bytes[(w * 16 + bit) * 2 ..][0..2], val, .little);
                }
            }
        }

        fn detectCodebook(store: *wt.Store, prefix: []const u8) !cuda.exl3.Codebook {
            var buf: [512]u8 = undefined;
            var found: ?cuda.exl3.Codebook = null;
            for (core.exl3_load.markers) |m| {
                const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, m.name });
                if (!store.has(name)) continue;
                if (found != null) return error.UnsupportedQuantization;
                const t = try store.tensor(name);
                if (t.bytes.len != 4 or std.mem.readInt(u32, t.bytes[0..4], .little) != m.value) return error.UnsupportedQuantization;
                found = switch (m.codebook) {
                    .inst3 => .inst3,
                    .mcg => .mcg,
                    .mul1 => .mul1,
                };
            }
            return found orelse .inst3;
        }

        fn readScaleInto(store: *wt.Store, prefix: []const u8, n: usize, suh_name: []const u8, su_name: []const u8, dest: []u8) !void {
            var buf: [512]u8 = undefined;
            const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suh_name });
            if (store.has(full)) {
                const t = try store.tensor(full);
                if (!t.is(.f16, &.{n}) or t.bytes.len != dest.len) return error.UnexpectedTensor;
                @memcpy(dest, t.bytes);
                return;
            }
            const packed_name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, su_name });
            const t = try store.tensor(packed_name);
            if (!t.is(.i16, &.{n / 16})) return error.UnexpectedTensor;
            try expandSigns(t.bytes, dest);
        }

        fn parseHalves(t: core.safetensors.Tensor, k: usize, n: usize, cb: cuda.exl3.Codebook) !u32 {
            if (t.dtype != .i16 or t.rank != 3) return error.UnexpectedTensor;
            if (t.dim(0) != k / 16 or t.dim(1) != n / 16) return error.UnexpectedTensor;
            const last = t.dim(2);
            if (last % 8 != 0) return error.UnexpectedTensor;
            const k2 = last / 8;
            if (k2 < 2 or k2 > 16) return error.UnsupportedQuantization;
            if (k2 % 2 == 1 and cb != .mul1) return error.UnsupportedQuantization;
            return @intCast(k2);
        }

        fn sharedInput(suh_g: []const u8, suh_u: []const u8, row_bytes: usize) bool {
            if (row_bytes == 0 or suh_g.len != suh_u.len or suh_g.len % row_bytes != 0) return false;
            const first = suh_g[0..row_bytes];
            var off: usize = 0;
            while (off < suh_g.len) : (off += row_bytes) {
                if (!std.mem.eql(u8, suh_g[off..][0..row_bytes], first)) return false;
                if (!std.mem.eql(u8, suh_u[off..][0..row_bytes], first)) return false;
            }
            return true;
        }

        fn uniformK2(k2s: []const i32) u32 {
            if (k2s.len == 0) return 0;
            for (k2s[1..]) |v| if (v != k2s[0]) return 0;
            return @intCast(k2s[0]);
        }

        /// Loads one layer's EXL3 routed experts and BF16/MXFP8 shared expert for rank `rank` of `world`.
        pub fn loadMixedRank(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *wt.Store, mlp_prefix: []const u8, world: usize, rank: usize, split: bool) !mixed.Owned {
            const own = try routed.Experts.init(wt.experts_n, world, rank);
            const e_cnt = own.count;
            const d = wt.dims;
            const w = wt.moe_w;

            var uploader: cuda.exl3_upload.Uploader = .{
                .d = driver,
                .gpa = gpa,
                .max_buffers = 1024,
                .slab = 16 << 20,
            };
            errdefer uploader.deinit();

            const gt_ptrs = try gpa.alloc(u64, e_cnt);
            defer gpa.free(gt_ptrs);
            const ut_ptrs = try gpa.alloc(u64, e_cnt);
            defer gpa.free(ut_ptrs);
            const dt_ptrs = try gpa.alloc(u64, e_cnt);
            defer gpa.free(dt_ptrs);
            const gk2 = try gpa.alloc(i32, e_cnt);
            defer gpa.free(gk2);
            const uk2 = try gpa.alloc(i32, e_cnt);
            defer gpa.free(uk2);
            const dk2 = try gpa.alloc(i32, e_cnt);
            defer gpa.free(dk2);

            const suh_g = try gpa.alloc(u8, e_cnt * d * 2);
            defer gpa.free(suh_g);
            const suh_u = try gpa.alloc(u8, e_cnt * d * 2);
            defer gpa.free(suh_u);
            const svh_g = try gpa.alloc(u8, e_cnt * w * 2);
            defer gpa.free(svh_g);
            const svh_u = try gpa.alloc(u8, e_cnt * w * 2);
            defer gpa.free(svh_u);
            const suh_d = try gpa.alloc(u8, e_cnt * w * 2);
            defer gpa.free(suh_d);
            const svh_d = try gpa.alloc(u8, e_cnt * d * 2);
            defer gpa.free(svh_d);

            var layer_cb: ?cuda.exl3.Codebook = null;
            var pbuf: [512]u8 = undefined;
            var tbuf: [512]u8 = undefined;

            for (0..e_cnt) |i| {
                const exp_id = own.first + i;
                const specs = [_]struct {
                    proj: []const u8,
                    k: usize,
                    n: usize,
                    ptrs: []u64,
                    k2s: []i32,
                    suh: []u8,
                    svh: []u8,
                }{
                    .{ .proj = "gate_proj", .k = d, .n = w, .ptrs = gt_ptrs, .k2s = gk2, .suh = suh_g, .svh = svh_g },
                    .{ .proj = "up_proj", .k = d, .n = w, .ptrs = ut_ptrs, .k2s = uk2, .suh = suh_u, .svh = svh_u },
                    .{ .proj = "down_proj", .k = w, .n = d, .ptrs = dt_ptrs, .k2s = dk2, .suh = suh_d, .svh = svh_d },
                };
                for (specs) |sp| {
                    const p = try std.fmt.bufPrint(&pbuf, "{s}.experts.{d}.{s}", .{ mlp_prefix, exp_id, sp.proj });
                    const cb = try detectCodebook(store, p);
                    if (layer_cb) |prev| {
                        if (prev != cb) return error.UnsupportedQuantization;
                    } else layer_cb = cb;

                    const tr = try store.tensor(try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{p}));
                    const k2 = try parseHalves(tr, sp.k, sp.n, cb);
                    sp.k2s[i] = @intCast(k2);
                    sp.ptrs[i] = try uploader.dev(tr.bytes);

                    try readScaleInto(store, p, sp.k, "suh", "su", sp.suh[i * sp.k * 2 ..][0 .. sp.k * 2]);
                    try readScaleInto(store, p, sp.n, "svh", "sv", sp.svh[i * sp.n * 2 ..][0 .. sp.n * 2]);
                }
            }

            const cb = layer_cb orelse return error.MissingTensor;
            const ug = uniformK2(gk2);
            const uu = uniformK2(uk2);
            const ud = uniformK2(dk2);
            const u_gu: u32 = if (ug != 0 and ug == uu) ug else 0;
            const u_all: u32 = if (u_gu != 0 and u_gu == ud) u_gu else 0;

            // Exact allocs for ~3.8 MiB pointer/k2/scale tables avoids a mostly-empty trailing slab per layer.
            uploader.slab = 0;

            const ex_layer: cuda.exl3_experts.Layer = .{
                .gate = try uploader.dev(std.mem.sliceAsBytes(gt_ptrs)),
                .up = try uploader.dev(std.mem.sliceAsBytes(ut_ptrs)),
                .down = try uploader.dev(std.mem.sliceAsBytes(dt_ptrs)),
                .gate_k2 = try uploader.dev(std.mem.sliceAsBytes(gk2)),
                .up_k2 = try uploader.dev(std.mem.sliceAsBytes(uk2)),
                .down_k2 = try uploader.dev(std.mem.sliceAsBytes(dk2)),
                .suh_g = try uploader.dev(suh_g),
                .suh_u = try uploader.dev(suh_u),
                .svh_g = try uploader.dev(svh_g),
                .svh_u = try uploader.dev(svh_u),
                .suh_d = try uploader.dev(suh_d),
                .svh_d = try uploader.dev(svh_d),
                .experts = e_cnt,
                .dims = d,
                .width = w,
                .codebook = cb,
                .uniform_k2 = u_all,
                .uniform_k2_gu = u_gu,
                .uniform_k2_d = ud,
                .shared_input = sharedInput(suh_g, suh_u, d * 2),
                .gu_stride = 0,
                .limit = 0,
                .act_mode = 1, // standard FP32 SiLU/SwiGLU (matches Qwen4 BF16/NVFP4)
            };

            var shared: [3]wt.Q4 = @splat(wt.Q4.empty(driver));
            errdefer for (&shared) |*p| p.free();
            const gate_name = try std.fmt.bufPrint(&pbuf, "{s}.shared_expert.gate_proj.weight", .{mlp_prefix});
            const width = (try store.tensor(gate_name)).dim(0);
            if (!@import("cuda_widths.zig").NS(S).sharedSupported(width)) {
                std.log.err("flashnext: {s} has {d} rows; unsupported shared expert width", .{ gate_name, width });
                return error.UnexpectedTensor;
            }
            if (rank == 0 or split) {
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |name, i| {
                    const n = if (i == 2) d else width;
                    const k = if (i == 2) width else d;
                    const key = try std.fmt.bufPrint(&pbuf, "{s}.shared_expert.{s}", .{ mlp_prefix, name });
                    shared[i] = if (split)
                        try projections.loadCut(gpa, driver, store, key, n, k, try routed.Cut.init(n, world, rank), .rows)
                    else
                        try projections.load(gpa, driver, store, key, n, k);
                    if (shared[i].native == null) return error.UnsupportedQuantization;
                }
            }

            const empty_buf: cuda.DeviceBuffer = .{ .d = driver, .ptr = 0, .len = 0 };
            return .{
                .experts = .{
                    .up = empty_buf,
                    .down = empty_buf,
                    .up_scale = empty_buf,
                    .down_scale = empty_buf,
                    .width = w,
                    .dims = d,
                    .count = e_cnt,
                    .first = own.first,
                    .format = .exl3,
                },
                .exl3 = .{ .uploader = uploader, .layer = ex_layer },
                .shared = shared,
                .rank = rank,
                .world = world,
                .split_shared = split,
                .shared_width = width,
            };
        }

        /// Rank-local resident device bytes for an EXL3 routed-experts Flash Next checkpoint.
        pub fn deviceWeightBytesRank(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            if ((world != 1 and world != 2) or rank >= world) return error.BadRank;
            var store = try wt.Store.open(gpa, io, dir);
            defer store.deinit();
            const split = try dense_split.applies(&store, world);
            const wm = store.parsed.value.object.get("weight_map") orelse return error.MissingTensor;
            var files: std.StringHashMapUnmanaged(void) = .empty;
            defer files.deinit(gpa);
            var wi = wm.object.iterator();
            while (wi.next()) |item| try files.put(gpa, item.value_ptr.string, {});
            var total: u64 = 0;
            var fi = files.keyIterator();
            while (fi.next()) |name| {
                const path = try std.fs.path.join(gpa, &.{ dir, name.* });
                defer gpa.free(path);
                var file = try core.safetensors.File.open(gpa, io, path);
                defer file.close(io);
                var tensors = file.names.iterator();
                while (tensors.next()) |tensor| {
                    total = try std.math.add(u64, total, try tensorBytes(tensor.key_ptr.*, tensor.value_ptr.*, world, rank, split, drafts));
                }
            }
            return total;
        }

        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, drafts: bool) !u64 {
            return deviceWeightBytesRank(gpa, io, dir, 1, 0, drafts);
        }

        fn isMtp(name: []const u8) bool {
            return std.mem.startsWith(u8, name, "language_model.mtp.") or std.mem.startsWith(u8, name, "mtp.");
        }

        fn tensorBytes(name: []const u8, e: core.safetensors.Entry, world: usize, rank: usize, split: bool, drafts: bool) !u64 {
            if (isMtp(name)) {
                if (!drafts or rank != 0) return 0;
                return tensorBytesBody(name, e, 1, 0, false);
            }
            if (wt.hostOnly(name)) return 0;
            return tensorBytesBody(name, e, world, rank, split);
        }

        fn tensorBytesBody(name: []const u8, e: core.safetensors.Entry, world: usize, rank: usize, split: bool) !u64 {
            const bytes: u64 = e.end - e.begin;
            if (split) if (try dense_split.headBytes(name, e, world)) |cut| return cut;
            if (split and (e.dtype == .bf16 or e.dtype == .f8_e4m3 or e.dtype == .u8) and e.rank == 2)
                if (dense_split.axisOf(name)) |axis| return dense_split.residentBytesFor(e.dtype, e.dim(0), e.dim(1), axis, world);
            if (!split and rank != 0 and std.mem.indexOf(u8, name, ".mlp.shared_expert.") != null) return 0;
            if (std.mem.indexOf(u8, name, ".mlp.experts.") != null) {
                if (std.mem.endsWith(u8, name, ".mul1") or std.mem.endsWith(u8, name, ".mcg")) return 0;
                if (std.mem.endsWith(u8, name, ".su") or std.mem.endsWith(u8, name, ".sv")) {
                    return try std.math.mul(u64, bytes / world, 16);
                }
                return bytes / world;
            }
            if (std.mem.indexOf(u8, name, ".weight_scale") != null or std.mem.endsWith(u8, name, ".input_scale")) return 0;
            if (e.dtype == .f8_e4m3 and e.rank == 2 and std.mem.endsWith(u8, name, ".weight")) {
                const codes = try std.math.mul(u64, cuda.mxfp8.padded(e.dim(0)), e.dim(1));
                return try std.math.add(u64, codes, codes / 32);
            }
            if (e.dtype == .u8 and e.rank == 2 and std.mem.endsWith(u8, name, ".weight")) {
                const codes = try std.math.mul(u64, cuda.nvfp4.padded(e.dim(0)), e.dim(1));
                return try std.math.add(u64, codes, codes / 8);
            }
            if (e.dtype == .bf16 and e.rank == 2 and std.mem.endsWith(u8, name, ".weight")) {
                if (std.mem.indexOf(u8, name, ".mlp.gate.") != null or std.mem.indexOf(u8, name, ".shared_expert_gate.") != null) return bytes;
                return try std.math.mul(u64, try std.math.mul(u64, cuda.nvfp4.padded(e.dim(0)), e.dim(1)), 2);
            }
            if (e.dtype == .bf16 and centered(name)) return try std.math.mul(u64, bytes, 2);
            return bytes;
        }

        fn centered(name: []const u8) bool {
            for ([_][]const u8{ ".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |suffix| {
                if (std.mem.endsWith(u8, name, suffix)) return true;
            }
            return false;
        }

        test "isExl3Json detects top-level and text_config exl3 quantization_config" {
            const a = std.testing.allocator;
            try std.testing.expect(isExl3Json(a, "{\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4,\"codebook\":\"mul1\"}}"));
            try std.testing.expect(isExl3Json(a, "{\"text_config\":{\"quantization_config\":{\"quant_method\":\"exl3\"}}}"));
            try std.testing.expect(!isExl3Json(a, "{\"quantization_config\":{\"quant_method\":\"modelopt\"}}"));
            try std.testing.expect(!isExl3Json(a, "{}"));
        }

        test "expandSigns expands little-endian sign bits to fp16 +1/-1" {
            var out: [32]u8 = undefined;
            try expandSigns(&.{ 0x01, 0x80 }, &out);
            for (0..16) |i| {
                const got = std.mem.readInt(u16, out[i * 2 ..][0..2], .little);
                try std.testing.expectEqual(@as(u16, if (i == 0 or i == 15) 0xbc00 else 0x3c00), got);
            }
        }

        test "tensorBytes partitions EXL3 expert trellises across ranks and ignores codebook markers" {
            const tr: core.safetensors.Entry = .{ .dtype = .i16, .rank = 3, .shape = .{ 128, 32, 64, 1, 1 }, .begin = 0, .end = 128 * 32 * 64 * 2 };
            const mk: core.safetensors.Entry = .{ .dtype = .i32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .begin = 0, .end = 4 };
            try std.testing.expectEqual(@as(u64, 524288), try tensorBytes("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis", tr, 1, 0, false, false));
            try std.testing.expectEqual(@as(u64, 262144), try tensorBytes("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis", tr, 2, 0, false, false));
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes("model.language_model.layers.0.mlp.experts.0.gate_proj.mul1", mk, 1, 0, false, false));
        }

        test "tensorBytes counts split MXFP8 and BF16 shared experts on both TP ranks and respects drafts for MTP" {
            const fp8_shared: core.safetensors.Entry = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 640, 2560, 1, 1, 1 }, .begin = 0, .end = 640 * 2560 };
            const shared_name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight";
            // Split TP=2 cuts 640 -> 320 rows, padded to 384 with 1/32 block scales on both ranks.
            for (0..2) |rank| {
                try std.testing.expectEqual(@as(u64, 384 * 2560 * 33 / 32), try tensorBytes(shared_name, fp8_shared, 2, rank, true, false));
            }
            // Unsplit TP=2 keeps shared_expert whole on rank 0 and 0 on rank 1.
            try std.testing.expectEqual(@as(u64, 640 * 2560 * 33 / 32), try tensorBytes(shared_name, fp8_shared, 2, 0, false, false));
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes(shared_name, fp8_shared, 2, 1, false, false));
            // MTP weights count only on rank 0 when drafts=true; vision remains host-only.
            const mtp_fc: core.safetensors.Entry = .{ .dtype = .bf16, .rank = 2, .shape = .{ 2560, 2560, 1, 1, 1 }, .begin = 0, .end = 2560 * 2560 * 2 };
            const mtp_exp: core.safetensors.Entry = .{ .dtype = .bf16, .rank = 3, .shape = .{ 256, 1024, 2048, 1, 1 }, .begin = 0, .end = 256 * 1024 * 2048 * 2 };
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes("mtp.fc_embedding.weight", mtp_fc, 1, 0, false, false));
            try std.testing.expectEqual(@as(u64, 2560 * 2560 * 2), try tensorBytes("mtp.fc_embedding.weight", mtp_fc, 2, 0, true, true));
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes("mtp.fc_embedding.weight", mtp_fc, 2, 1, true, true));
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes("language_model.mtp.layers.0.mlp.experts.gate_up_proj", mtp_exp, 2, 0, true, false));
            try std.testing.expectEqual(@as(u64, 256 * 1024 * 2048 * 2), try tensorBytes("language_model.mtp.layers.0.mlp.experts.gate_up_proj", mtp_exp, 2, 0, true, true));
            try std.testing.expectEqual(@as(u64, 0), try tensorBytes("vision_tower.blocks.0.attn.qkv.weight", mtp_fc, 1, 0, false, true));
        }

        test "mismatch accepts mul1/mcg/3inst EXL3 configs and refuses unknown codebooks" {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            var q: std.json.ObjectMap = .empty;
            try std.testing.expectEqualStrings("quantization_config.quant_method", mismatch(q).?);
            try q.put(a, "quant_method", .{ .string = "exl3" });
            try std.testing.expect(mismatch(q) == null);
            for ([_][]const u8{ "mul1", "mcg", "3inst" }) |cb| {
                try q.put(a, "codebook", .{ .string = cb });
                try std.testing.expect(mismatch(q) == null);
            }
            try q.put(a, "codebook", .{ .string = "bad_cb" });
            try std.testing.expectEqualStrings("quantization_config.codebook", mismatch(q).?);
        }

        test "sharedInput requires every expert gate and up suh row to match expert zero" {
            try std.testing.expect(sharedInput(&.{ 1, 2, 1, 2 }, &.{ 1, 2, 1, 2 }, 2));
            try std.testing.expect(!sharedInput(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 4 }, 2));
            try std.testing.expect(!sharedInput(&.{ 1, 2, 1, 2 }, &.{ 1, 2, 3, 4 }, 2));
        }
    };
}
