//! CUDA FITQ weight sizing, GPU repacking, and dense/MoE buffer construction for Qwen4.
const std = @import("std");
const core = @import("core");
const fitq_file = core.fitq;
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const moe = @import("moe_quant.zig");
const Reader = @import("reader.zig").Reader;

pub fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

pub fn Loader(comptime C: type) type {
    const fq = C.fitq;
    const fmoe = fq.moe;
    const fdense = fq.dense;
    const Code = fq.Code;

    return struct {
        pub const Layer = struct {
            weights: C.DeviceBuffer,
            owned: fmoe.Owned,
            pub fn deinit(self: *Layer) void {
                self.owned.free();
                self.weights.free();
            }
        };

        pub const DenseLoaded = struct {
            dense_buf: C.DeviceBuffer,
            kit: fdense.Kit,
            pair_map: std.AutoHashMapUnmanaged(u64, u32),
            sk_nacc: ?C.DeviceBuffer,
            sk_cnt: ?C.DeviceBuffer,
        };

        pub fn pairKey(a_idx: u32, b_idx: u32) u64 {
            return (@as(u64, a_idx) << 32) | @as(u64, b_idx);
        }

        pub fn recordCode(r: *const fitq_file.Record) !Code {
            return switch (r.kind) {
                .@"packed" => switch (r.code orelse return error.UnsupportedFitqCode) {
                    .t2 => .t2,
                    .t2p5 => .t2p5,
                    .t3 => .t3,
                    .t3p5 => .t3p5,
                    .t4 => .t4,
                    .t5 => .t5,
                    .t6 => .t6,
                },
                .plain8 => .plain8,
                else => error.UnsupportedFitqKind,
            };
        }

        pub fn recordRawBytes(r: *const fitq_file.Record) ![]const u8 {
            return switch (r.kind) {
                .@"packed" => if (r.parts.streams.len > 0) r.parts.streams else error.FitqMissingPart,
                .plain8 => if (r.parts.u8.len > 0) r.parts.u8 else error.FitqMissingPart,
                else => error.UnsupportedFitqKind,
            };
        }

        pub fn recordUnit(r: *const fitq_file.Record) f64 {
            return if (r.kind == .plain8) 1.0 else r.unit;
        }

        pub fn recordGpuBytes(r: *const fitq_file.Record) !usize {
            const code = try recordCode(r);
            const n: u32 = @intCast(r.shape[0]);
            const k: u32 = @intCast(r.shape[1]);
            var total = alignUp(try fq.layout(code, n, k), 256);
            total = try std.math.add(usize, total, alignUp(2 * @as(usize, n), 16));
            if (r.rot_out > 1) {
                const os = ((@as(usize, n) + 31) / 32) * 4;
                total = try std.math.add(usize, total, alignUp(os, 16));
            }
            return total;
        }

        pub fn denseRecordGpuBytes(r: *const fitq_file.Record) !usize {
            var total = try recordGpuBytes(r);
            const code = try recordCode(r);
            if (code.hasVsum()) {
                const n: u32 = @intCast(r.shape[0]);
                total = try std.math.add(usize, total, alignUp(@as(usize, fq.host.rows128(n)) * 4, 16));
            }
            return total;
        }

        /// Conservative upper bound of all FITQ device allocations (dense weights, routed experts, runtime scratch).
        pub fn bytes(a: std.mem.Allocator, c: *const cfg.Config, r: *const Reader, rows: usize, p: *cfg.Problem) !usize {
            const file = if (r.fitq) |*f| f else return p.reject("model.fitq");
            var seen_signs: std.StringHashMapUnmanaged(void) = .empty;
            defer seen_signs.deinit(a);

            var total: usize = 0;
            var counter = struct {
                file: *const fitq_file.File,
                seen: *std.StringHashMapUnmanaged(void),
                a: std.mem.Allocator,
                total: usize = 0,
                pub fn take(self: *@This(), name: []const u8, w: schema.Want) !void {
                    if (w.role != .matrix) return;
                    var buf: [320]u8 = undefined;
                    const key = try std.fmt.bufPrint(&buf, "{s}.weight", .{name});
                    const rec = self.file.record(key) orelse return error.TensorNotFound;
                    if (rec.kind == .exact) return;
                    self.total = try std.math.add(usize, self.total, try denseRecordGpuBytes(rec));
                    if (rec.sign_in) |sn| {
                        if (!self.seen.contains(sn)) {
                            try self.seen.put(self.a, sn, {});
                            const sr = self.file.record(sn) orelse return error.TensorNotFound;
                            const bits = sr.parts.bits;
                            if (bits.len == 0) return error.FitqMissingPart;
                            self.total = try std.math.add(usize, self.total, alignUp(bits.len, 16));
                        }
                    }
                }
            }{ .file = file, .seen = &seen_signs, .a = a };
            try schema.walkLayout(c, r.namespace, .int8row, .safetensors, &counter, p);
            total = try std.math.add(usize, total, alignUp(counter.total, 256) + 256);

            if (c.experts > 0) {
                try moe.geometry(c);
                const pre = r.namespace.prefix();
                var buf: [256]u8 = undefined;
                for (0..c.layers) |l| {
                    var layer_bytes: usize = 0;
                    for (0..c.experts) |e| {
                        const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                        const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                        layer_bytes = try std.math.add(usize, layer_bytes, try recordGpuBytes(gu));
                        layer_bytes = try std.math.add(usize, layer_bytes, try recordGpuBytes(dn));
                        if (e == 0) {
                            if (gu.sign_in) |sn| {
                                const sr = file.record(sn) orelse return p.reject(sn);
                                layer_bytes = try std.math.add(usize, layer_bytes, alignUp(sr.parts.bits.len, 16));
                            }
                        }
                        if (dn.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            layer_bytes = try std.math.add(usize, layer_bytes, alignUp(sr.parts.bits.len, 16));
                        }
                    }
                    const meta_bytes = 2 * c.experts * @sizeOf(fmoe.W) + c.experts * ((c.intermediate + 31) / 32) * 4 + 2 * c.experts;
                    total = try std.math.add(usize, total, alignUp(layer_bytes, 256) + alignUp(meta_bytes, 256));
                }
                const pairs = rows * c.top_k;
                const y_bytes = pairs * c.hidden * 4;
                const moe_work_est = rows * c.hidden + pairs * (7 * c.intermediate + 2 * c.hidden + 24) + (24 << 20);
                total = try std.math.add(usize, total, y_bytes + moe_work_est);
            }
            const dense_kit_est = fq.host.accBytes(@intCast(c.vocab)) + (48 << 20);
            total = try std.math.add(usize, total, dense_kit_est);
            return total;
        }

        pub fn packMatrix(
            fq_k: *const fq.Kernels,
            stream: C.Stream,
            r: *const fitq_file.Record,
            dst_buf: *C.DeviceBuffer,
            dst_off: *usize,
            staging: *C.DeviceBuffer,
            stg_off: *usize,
        ) !fq.Matrix {
            const code = try recordCode(r);
            const n: u32 = @intCast(r.shape[0]);
            const k: u32 = @intCast(r.shape[1]);
            const raw = try recordRawBytes(r);
            const srow = r.parts.s_row;
            if (srow.len == 0) return error.FitqMissingPart;

            const w_bytes = try fq.layout(code, n, k);
            const w_off = alignUp(dst_off.*, 256);
            dst_off.* = w_off + w_bytes;

            const s_off = alignUp(dst_off.*, 16);
            dst_off.* = s_off + srow.len;

            var osign_ptr: u64 = 0;
            if (r.rot_out > 1) {
                const os = r.parts.out_signs;
                if (os.len == 0) return error.FitqMissingPart;
                const o_off = alignUp(dst_off.*, 16);
                dst_off.* = o_off + os.len;
                try dst_buf.upload(o_off, os);
                osign_ptr = try dst_buf.at(o_off);
            }
            try dst_buf.upload(s_off, srow);

            const stg_at = alignUp(stg_off.*, 16);
            if (stg_at + raw.len > staging.len) {
                try stream.synchronize();
                stg_off.* = 0;
            }
            const cur_stg = alignUp(stg_off.*, 16);
            if (cur_stg + raw.len > staging.len) return error.FitqStagingOverflow;
            try staging.upload(cur_stg, raw);
            stg_off.* = cur_stg + raw.len;

            const w_ptr = try dst_buf.at(w_off);
            try fq_k.repack(stream, code, try staging.at(cur_stg), n, k, w_ptr);

            return .{
                .code = code,
                .w = w_ptr,
                .n = n,
                .k = k,
                .srow = try dst_buf.at(s_off),
                .osign = osign_ptr,
                .rot_in = @intCast(r.rot_in),
                .rot_out = @intCast(r.rot_out),
                .unit = recordUnit(r),
                .vsum = 0,
            };
        }

        pub fn loadDense(
            a: std.mem.Allocator,
            d: *const C.Driver,
            stream: C.Stream,
            fq_k: *const fq.Kernels,
            file: *const fitq_file.File,
            dense_names: []const []const u8,
            rows: usize,
            staging: *C.DeviceBuffer,
            stg_off: *usize,
            p: *cfg.Problem,
        ) !DenseLoaded {
            var dense_total: usize = 0;
            var max_vsum_k: u32 = 0;
            var sign_offsets: std.StringHashMapUnmanaged(usize) = .empty;
            defer sign_offsets.deinit(a);

            for (dense_names) |name| {
                const rec = file.record(name) orelse return p.reject(name);
                dense_total = alignUp(dense_total, 256);
                dense_total = try std.math.add(usize, dense_total, try denseRecordGpuBytes(rec));
                if ((try recordCode(rec)).hasVsum()) {
                    max_vsum_k = @max(max_vsum_k, @as(u32, @intCast(rec.shape[1])));
                }
                if (rec.sign_in) |sn| {
                    if (!sign_offsets.contains(sn)) {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                        dense_total = alignUp(dense_total, 16);
                        try sign_offsets.put(a, sn, dense_total);
                        dense_total = try std.math.add(usize, dense_total, bits.len);
                    }
                }
            }

            var ones: ?C.DeviceBuffer = if (max_vsum_k > 0) blk: {
                var ob = try C.DeviceBuffer.alloc(d, @max(fq.rowPitch(max_vsum_k), 256));
                errdefer ob.free();
                try ob.fill8(1, stream.handle);
                break :blk ob;
            } else null;
            defer if (ones) |*ob| {
                _ = stream.synchronize() catch {};
                ob.free();
            };

            var dense_buf = try C.DeviceBuffer.alloc(d, @max(alignUp(dense_total, 256), 256));
            errdefer dense_buf.free();

            var sign_ptrs: std.StringHashMapUnmanaged(u64) = .empty;
            defer sign_ptrs.deinit(a);
            var name_to_idx: std.StringHashMapUnmanaged(u32) = .empty;
            defer name_to_idx.deinit(a);

            const mats = try a.alloc(fdense.Mat, dense_names.len);
            defer a.free(mats);
            var calls_list: std.ArrayList(fdense.Call) = .empty;
            defer calls_list.deinit(a);
            try calls_list.ensureTotalCapacity(a, dense_names.len + 64);
            var pair_map: std.AutoHashMapUnmanaged(u64, u32) = .empty;
            errdefer pair_map.deinit(a);

            var dense_off: usize = 0;
            for (dense_names, 0..) |name, i| {
                const rec = file.record(name) orelse return p.reject(name);
                var mat = try packMatrix(fq_k, stream, rec, &dense_buf, &dense_off, staging, stg_off);
                if (mat.code.hasVsum()) {
                    const v_off = alignUp(dense_off, 16);
                    const v_bytes = @as(usize, fq.host.rows128(mat.n)) * 4;
                    dense_off = v_off + v_bytes;
                    const v_ptr = try dense_buf.at(v_off);
                    try fdense.rowSumsInto(stream, fq_k, ones.?.ptr, mat, v_ptr);
                    mat.vsum = v_ptr;
                }
                var isign_ptr: u64 = 0;
                if (rec.sign_in) |sn| {
                    if (sign_ptrs.get(sn)) |ptr| {
                        isign_ptr = ptr;
                    } else {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                        const off = alignUp(dense_off, 16);
                        dense_off = off + bits.len;
                        try dense_buf.upload(off, bits);
                        isign_ptr = try dense_buf.at(off);
                        try sign_ptrs.put(a, sn, isign_ptr);
                    }
                }
                mats[i] = .{ .m = mat, .isign = isign_ptr };
                try name_to_idx.put(a, name, @intCast(i));
                try calls_list.append(a, try fdense.Call.of(mats[i], 16, mat.n));
            }
            try stream.synchronize();
            stg_off.* = 0;

            const pair_suffixes = [_][2][]const u8{
                .{ ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight" },
                .{ ".ple.key_proj.weight", ".ple.value_proj.weight" },
            };
            var pbuf: [320]u8 = undefined;
            for (dense_names, 0..) |name, i| {
                for (pair_suffixes) |ps| {
                    if (!std.mem.endsWith(u8, name, ps[0])) continue;
                    const stem = name[0 .. name.len - ps[0].len];
                    const partner = std.fmt.bufPrint(&pbuf, "{s}{s}", .{ stem, ps[1] }) catch continue;
                    const j = name_to_idx.get(partner) orelse continue;
                    const m0 = mats[i];
                    const m1 = mats[j];
                    if (m0.m.k != m1.m.k or m0.m.n % 4 != 0 or m1.m.n % 4 != 0) continue;
                    var pc: fdense.Call = .{};
                    const total_n = m0.m.n + m1.m.n;
                    try pc.add(m0, 16, total_n);
                    try pc.add(m1, 16 + @as(u64, m0.m.n) * 2, total_n);
                    const tbl_idx: u32 = @intCast(calls_list.items.len);
                    try calls_list.append(a, pc);
                    try pair_map.put(a, pairKey(@intCast(i), j), tbl_idx);
                }
            }

            var kit = try fdense.Kit.init(a, d, fq_k, @intCast(rows), calls_list.items);
            errdefer kit.deinit();

            var max_sk_blocks: u32 = 0;
            for (kit.tables.items) |t| {
                if (t.count == 1) {
                    const l = t.l[0];
                    if (l.blocks <= 2 * fq_k.sms) max_sk_blocks = @max(max_sk_blocks, l.blocks);
                }
            }
            var sk_nacc: ?C.DeviceBuffer = null;
            errdefer if (sk_nacc) |*b| b.free();
            var sk_cnt: ?C.DeviceBuffer = null;
            errdefer if (sk_cnt) |*b| b.free();
            if (max_sk_blocks > 0) {
                const max_n128: usize = @as(usize, max_sk_blocks) * 128;
                const nacc_bytes = alignUp(3 * 16 * max_n128 * 4, 256) + fq.host.seg_tab * 256;
                const cnt_bytes = alignUp(@as(usize, max_sk_blocks) * 4, 256) + fq.host.seg_tab * 256;
                var nb = try C.DeviceBuffer.alloc(d, nacc_bytes);
                errdefer nb.free();
                var cb = try C.DeviceBuffer.alloc(d, cnt_bytes);
                errdefer cb.free();
                try cb.fill8(0, null);
                sk_nacc = nb;
                sk_cnt = cb;
            }
            return .{ .dense_buf = dense_buf, .kit = kit, .pair_map = pair_map, .sk_nacc = sk_nacc, .sk_cnt = sk_cnt };
        }

        pub fn loadMoeLayers(
            a: std.mem.Allocator,
            d: *const C.Driver,
            stream: C.Stream,
            fq_k: *const fq.Kernels,
            c: *const cfg.Config,
            r: *const Reader,
            file: *const fitq_file.File,
            staging: *C.DeviceBuffer,
            stg_off: *usize,
            p: *cfg.Problem,
        ) ![]Layer {
            var layers = try a.alloc(Layer, c.layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer for (layers[0..loaded]) |*l| l.deinit();

            try moe.geometry(c);
            const pre = r.namespace.prefix();
            const gu_mats = try a.alloc(fq.Matrix, c.experts);
            defer a.free(gu_mats);
            const dn_mats = try a.alloc(fq.Matrix, c.experts);
            defer a.free(dn_mats);
            const gu_signs = try a.alloc(u64, c.experts);
            defer a.free(gu_signs);
            const dn_signs = try a.alloc(u64, c.experts);
            defer a.free(dn_signs);

            var buf: [256]u8 = undefined;
            for (0..c.layers) |l| {
                var layer_total: usize = 0;
                for (0..c.experts) |e| {
                    const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                    const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                    layer_total = alignUp(layer_total, 256);
                    layer_total = try std.math.add(usize, layer_total, try recordGpuBytes(gu));
                    layer_total = alignUp(layer_total, 256);
                    layer_total = try std.math.add(usize, layer_total, try recordGpuBytes(dn));
                    if (e == 0) {
                        if (gu.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            layer_total = alignUp(layer_total, 16) + sr.parts.bits.len;
                        }
                    }
                    if (dn.sign_in) |sn| {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        layer_total = alignUp(layer_total, 16) + sr.parts.bits.len;
                    }
                }

                var layer_buf = try C.DeviceBuffer.alloc(d, alignUp(layer_total, 256) + 256);
                errdefer layer_buf.free();
                var layer_off: usize = 0;
                var gu_shared_sign: u64 = 0;
                for (0..c.experts) |e| {
                    const gu = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.gate_up", .{ pre, l, e })) orelse return p.reject("gate_up");
                    const dn = file.record(try std.fmt.bufPrint(&buf, "{s}layers.{d}.mlp.experts.{d}.down", .{ pre, l, e })) orelse return p.reject("down");
                    gu_mats[e] = try packMatrix(fq_k, stream, gu, &layer_buf, &layer_off, staging, stg_off);
                    dn_mats[e] = try packMatrix(fq_k, stream, dn, &layer_buf, &layer_off, staging, stg_off);
                    if (e == 0) {
                        if (gu.sign_in) |sn| {
                            const sr = file.record(sn) orelse return p.reject(sn);
                            const bits = sr.parts.bits;
                            if (bits.len == 0) return p.reject(sn);
                            const off = alignUp(layer_off, 16);
                            layer_off = off + bits.len;
                            try layer_buf.upload(off, bits);
                            gu_shared_sign = try layer_buf.at(off);
                        }
                    }
                    gu_signs[e] = gu_shared_sign;
                    var dn_sign_ptr: u64 = 0;
                    if (dn.sign_in) |sn| {
                        const sr = file.record(sn) orelse return p.reject(sn);
                        const bits = sr.parts.bits;
                        if (bits.len == 0) return p.reject(sn);
                        const off = alignUp(layer_off, 16);
                        layer_off = off + bits.len;
                        try layer_buf.upload(off, bits);
                        dn_sign_ptr = try layer_buf.at(off);
                    }
                    dn_signs[e] = dn_sign_ptr;
                }
                try stream.synchronize();
                stg_off.* = 0;

                const owned = try fmoe.Owned.init(d, stream, a, gu_mats, gu_signs, dn_mats, dn_signs);
                layers[l] = .{ .weights = layer_buf, .owned = owned };
                loaded += 1;
            }
            return layers;
        }
    };
}
