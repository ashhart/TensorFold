//! Qwen4 CUDA FITQ 1.0 planner: record validation, dense/MoE dispatch descriptors, and residency planning.
const std = @import("std");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const cfg = @import("config.zig");
const contract = @import("cuda_fitq_contract.zig");
const storage = @import("cuda_fitq_storage.zig");
const budget_mod = @import("cuda_fitq_budget.zig");

pub const add64 = budget_mod.add64;
pub const mul64 = budget_mod.mul64;
pub const alignUp64 = budget_mod.alignUp64;
pub const DeviceProfile = budget_mod.DeviceProfile;
pub const ProducerRoute = budget_mod.ProducerRoute;
pub const PrefillRoute = budget_mod.PrefillRoute;
pub const BudgetOptions = budget_mod.BudgetOptions;
pub const ResidencyBudget = budget_mod.ResidencyBudget;

const base_addr: u64 = 0x10000;

fn checkScales(bytes: []const u8, is_f32: bool) !void {
    if (is_f32) {
        if (bytes.len % 4 != 0) return error.FitqMissingPart;
        var i: usize = 0;
        while (i < bytes.len) : (i += 4) {
            const bits = std.mem.readInt(u32, bytes[i..][0..4], .little);
            if (bits < 0x0080_0000 or bits >= 0x7F80_0000) return error.BadRowScale;
        }
        return;
    }
    if (bytes.len % 2 != 0) return error.FitqMissingPart;
    var i: usize = 0;
    while (i < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        if ((bits & 0x7C00) == 0x7C00 or (bits & 0x7FFF) == 0) return error.BadRowScale;
    }
}

fn checkSignPad(bits: []const u8, count: usize) !void {
    if (bits.len == 0 or count % 32 == 0) return;
    if (bits.len < 4) return error.FitqMissingPart;
    const tail = std.mem.readInt(u32, bits[bits.len - 4 ..][0..4], .little);
    if ((tail >> @intCast(count % 32)) != 0) return error.BadSignBits;
}

fn isHostLookup(name: []const u8) bool {
    if (std.mem.endsWith(u8, name, ".weight_scale")) return false;
    return std.mem.endsWith(u8, name, "embed_tokens.weight") or
        std.mem.indexOf(u8, name, ".ple.ple_embedding.ngram_embedding") != null;
}

fn recordPayloadBytes(r: *const contract.Record) !u64 {
    var total: u64 = 0;
    for ([_][]const u8{
        r.parts.streams,
        r.parts.s_row,
        r.parts.out_signs,
        r.parts.u8,
        r.parts.scale,
        r.parts.data,
        r.parts.bits,
    }) |part| {
        if (part.len > 0) total = try add64(total, @intCast(part.len));
    }
    return total;
}

/// CUDA FITQ 1.0 planner parameterized by the CUDA runtime module type `C`.
pub fn Planner(comptime C: type) type {
    const host = C.fitq.host;
    const dense = C.fitq.dense;
    const moe = C.fitq.moe;
    const est = budget_mod.Estimator(C);

    return struct {
        pub const ProfileSpec = est.ProfileSpec;
        pub const validateDevice = est.validateDevice;
        pub const selectPrefillRoute = est.selectPrefillRoute;
        pub const checkProducerSmem = est.checkProducerSmem;
        pub const checkProducerSmemOpts = est.checkProducerSmemOpts;
        pub const estimateProfile = est.estimateProfile;

        pub const DenseDescriptor = struct {
            name: []const u8,
            code: host.Code,
            layout: storage.MatrixLayout,
            matrix: host.Matrix,
            seg: host.Seg,
            isign_off: ?usize,
            narrow: bool,
            narrow_splits: u32,
            once_read_64: bool,
            prompt_once_bytes: usize,
            has_vsum: bool,
            producer: ProducerRoute,
            prefill_route: PrefillRoute,
        };

        pub const MoeLayerDescriptor = struct {
            layer: usize,
            experts: u32,
            width: u32,
            dims: u32,
            gu_codes: [moe.mix_max]host.Code,
            gu_groups: u8,
            dn_codes: [moe.mix_max]host.Code,
            dn_groups: u8,
            mixed: bool,
            split_gate_up: bool,
            gu_rot_in: u32,
            dn_rot_in: u32,
            layer_table_bytes: usize,
            decode_tile: usize,
            prefill_tile: usize,
            verify_upto: u32,
            tok16_eligible: bool,
            gu_producer: ProducerRoute,
            dn_producer: ProducerRoute,
        };

        pub const ModelPlan = struct {
            a: std.mem.Allocator,
            device: DeviceProfile,
            prefill_route: PrefillRoute,
            dense: []DenseDescriptor,
            moe_layers: []MoeLayerDescriptor,
            storage_plan: storage.Plan,
            budget: ResidencyBudget,

            pub fn deinit(self: *ModelPlan) void {
                self.a.free(self.dense);
                self.a.free(self.moe_layers);
                self.* = undefined;
            }
        };

        fn collectGroups(ms: []const host.Matrix, out: *[moe.mix_max]host.Code) !u8 {
            var n: u8 = 0;
            for (ms) |m| {
                if (std.mem.indexOfScalar(host.Code, out[0..n], m.code) == null) {
                    if (n == moe.mix_max) return error.FitqShape;
                    out[n] = m.code;
                    n += 1;
                }
            }
            return n;
        }

        fn meanPromptPairs(gu: []const host.Matrix, dn: []const host.Matrix, dims: u32, width: u32) u32 {
            var total: u64 = 0;
            for ([2][]const host.Matrix{ gu, dn }) |ms| for (ms) |m| {
                total += moe.promptPairs(m.code, dims, width) orelse return 0;
            };
            const count = gu.len + dn.len;
            return @intCast((total + count - 1) / count);
        }

        fn meanQuarterPairs(gu: []const host.Matrix, dn: []const host.Matrix, dims: u32, width: u32) [2]u32 {
            var total = [2]u64{ 0, 0 };
            for ([2][]const host.Matrix{ gu, dn }) |ms| for (ms) |m| {
                const q = moe.quarterPairs(m.code, dims, width) orelse return .{ 0, 0 };
                total[0] += q[0];
                total[1] += q[1];
            };
            const count = gu.len + dn.len;
            return .{ @intCast((total[0] + count - 1) / count), @intCast((total[1] + count - 1) / count) };
        }

        fn sidePlain8(codes: []const host.Code) bool {
            for (codes) |cd| if (cd == .plain8) return true;
            return false;
        }

        pub fn verifyRowsForCode(code: host.Code, dims: u32) u32 {
            if (dims >= 4096) return 128;
            return switch (code) {
                .t3, .t3p5, .t4, .t5, .fq3 => 448,
                .t2, .t2p5, .fq2, .fq2p5 => 512,
                .t6, .fq6, .fq5p5 => 256,
                .plain8 => 128,
            };
        }

        pub fn layerVerifyRows(gu: []const host.Matrix, dn: []const host.Matrix, dims: u32) u32 {
            var r: u32 = 512;
            for ([2][]const host.Matrix{ gu, dn }) |ms| for (ms) |m| {
                r = @min(r, verifyRowsForCode(m.code, dims));
            };
            return r;
        }

        pub fn tok16Eligible(rows: usize, top_k: usize, experts: u32, has_plain8: bool, gu_rot_in: u32, dn_rot_in: u32) bool {
            if (has_plain8 or experts == 0 or experts > 256) return false;
            if (rows < 2 or rows > 320) return false;
            if (gu_rot_in == 512 and dn_rot_in == 128 and rows <= 4) return false;
            return @as(u64, rows) * top_k <= @as(u64, experts) * 10;
        }

        pub fn validateRecord(index: fq.Index, r: *const contract.Record, n: usize, k: usize, dev: DeviceProfile) !ProducerRoute {
            return validateRecordOpts(index, r, n, k, dev, true);
        }

        fn validateRecordOpts(index: fq.Index, r: *const contract.Record, n: usize, k: usize, dev: DeviceProfile, allow_spread: bool) !ProducerRoute {
            try contract.matrix(index, r, n, k);
            if (r.kind == .@"packed") {
                if (!(r.unit > 0) or !std.math.isFinite(r.unit)) return error.BadUnit;
                if (@as(f64, @as(f32, @floatCast(r.unit))) != r.unit) return error.BadUnit;
            }
            try checkScales(r.parts.s_row, r.s_row_f32);
            if (r.rot_out == 1) {
                if (r.parts.out_signs.len != 0) return error.FitqShape;
            } else {
                try checkSignPad(r.parts.out_signs, n);
            }
            if (r.rot_in > 1) {
                var why: fq.Why = .{};
                const sr = (try index.lookup(r.sign_in.?, &why)) orelse return error.FitqMissingPart;
                try checkSignPad(sr.parts.bits, k);
            }
            return checkProducerSmemOpts(dev, @intCast(r.rot_in), @intCast(k), 1, allow_spread);
        }

        pub fn validateProjection(index: fq.Index, proj: contract.Projection, dev: DeviceProfile) !ProducerRoute {
            return validateProjectionOpts(index, proj, dev, true);
        }

        fn validateProjectionOpts(index: fq.Index, proj: contract.Projection, dev: DeviceProfile, allow_spread: bool) !ProducerRoute {
            const r0 = proj.first;
            const route = try validateRecordOpts(index, r0, r0.shape[0], r0.shape[1], dev, allow_spread);
            if (proj.second) |r1| {
                _ = try validateRecordOpts(index, r1, r1.shape[0], r1.shape[1], dev, allow_spread);
                if (r0.shape[0] != r1.shape[0] or r0.shape[1] != r1.shape[1]) return error.FitqIncompatibleGateUp;
                _ = try contract.fuse(index, r0, r1, r0.shape[0], r0.shape[1]);
            }
            return route;
        }

        fn makeMatrix(proj: contract.Projection, offsets: storage.MatrixLayout, dense_mat: bool) !host.Matrix {
            const r = proj.first;
            const cd = try storage.code(C, r);
            const n: u32 = @intCast(proj.n());
            const k: u32 = @intCast(r.shape[1]);
            return .{
                .code = cd,
                .w = try add64(base_addr, @intCast(offsets.weight)),
                .n = n,
                .k = k,
                .srow = try add64(base_addr, @intCast(offsets.scales)),
                .osign = if (offsets.output_signs) |o| try add64(base_addr, @intCast(o)) else 0,
                .rot_in = @intCast(r.rot_in),
                .rot_out = @intCast(r.rot_out),
                .unit = if (r.kind == .plain8) 1.0 else r.unit,
                .vsum = if (dense_mat and offsets.sums != null) try add64(base_addr, @intCast(offsets.sums.?)) else 0,
            };
        }

        /// Validate an opened Qwen4 FITQ inventory, build CUDA descriptors, and compute checked residency budgets.
        pub fn build(a: std.mem.Allocator, index: fq.Index, inv: contract.Inventory, c: *const cfg.Config, dev: DeviceProfile, opts: BudgetOptions) !ModelPlan {
            const prefill_route = try selectPrefillRoute(dev);
            var budget: ResidencyBudget = .{};
            const rows = try budget_mod.buildRuntimeState(c, opts, &budget);
            const sp = try storage.Plan.of(C, inv, index, c, rows, dev.sms);

            var sign_offs: std.StringHashMapUnmanaged(usize) = .empty;
            defer sign_offs.deinit(a);
            var at: usize = 0;
            for (index.records) |*r| {
                budget.mapped_file_bytes = try add64(budget.mapped_file_bytes, try recordPayloadBytes(r));
                if (r.kind == .signs) {
                    at = try storage.alignUp(at, 16);
                    try sign_offs.put(a, r.name, at);
                    at = try storage.add(at, r.parts.bits.len);
                } else if (isHostLookup(r.name)) {
                    const bf16_bytes = try mul64(try mul64(@intCast(r.shape[0]), @intCast(r.shape[1])), 2);
                    const table_bytes = if (r.kind == .exact) @as(u64, @intCast(r.parts.data.len)) else bf16_bytes;
                    budget.host_lookup_tables = try add64(budget.host_lookup_tables, table_bytes);
                } else if (r.kind == .exact) {
                    const elem_bytes: u64 = if (r.rank != 2) try mul64(@intCast(r.numel()), 4) else @intCast(r.parts.data.len);
                    budget.exact_device_weights = try add64(budget.exact_device_weights, elem_bytes);
                }
            }

            const dense_list = try a.alloc(DenseDescriptor, inv.dense.len);
            errdefer a.free(dense_list);
            const cap_rows = storage.cap(rows);
            var dense_once_max: usize = 0;
            for (inv.dense, dense_list) |proj, *desc| {
                const prod = try validateProjection(index, proj, dev);
                const offsets = try storage.MatrixLayout.of(C, proj, true, at);
                at = offsets.end;
                const mat = try makeMatrix(proj, offsets, true);
                const ldx = host.rowPitch(mat.k);
                var seg = [1]host.Seg{try host.segment(mat, .{ .xq = base_addr, .ldx = ldx, .amax = base_addr, .sum = base_addr }, .{ .y = base_addr, .ldo = host.rows128(mat.n), .acc = base_addr, .cnt = base_addr })};
                _ = host.plan(&seg, dev.sms, 0);
                const nb: u32 = @intCast(host.rows128(mat.n) / 128);
                const narrow = host.narrowFits(nb, 1, dev.sms) and host.narrowFrom(mat.code) != null;
                const nsplits = if (narrow) host.narrowSplits(@intCast(seg[0].kt), nb, dev.sms, mat.code) else 0;
                const once_b: usize = if (cap_rows >= 384 and mat.code != .plain8 and (dense.onceFits(nb, cap_rows, dev.sms) or dense.onceCompactFits(nb, cap_rows))) host.onceBytes(nb, mat.k) else 0;
                dense_once_max = @max(dense_once_max, once_b);
                const isign_off = if (proj.first.sign_in) |sn| sign_offs.get(sn) orelse return error.FitqMissingPart else null;
                desc.* = .{
                    .name = proj.first.name,
                    .code = mat.code,
                    .layout = offsets,
                    .matrix = mat,
                    .seg = seg[0],
                    .isign_off = isign_off,
                    .narrow = narrow,
                    .narrow_splits = nsplits,
                    .once_read_64 = host.decodesOnceRead(&seg, dev.sms),
                    .prompt_once_bytes = once_b,
                    .has_vsum = offsets.sums != null,
                    .producer = prod,
                    .prefill_route = prefill_route,
                };
            }

            const moe_list = try a.alloc(MoeLayerDescriptor, inv.layers.len);
            errdefer a.free(moe_list);
            const scratch_e = if (inv.layers.len > 0) c.experts else 0;
            const gu_ms = try a.alloc(host.Matrix, scratch_e);
            defer a.free(gu_ms);
            const dn_ms = try a.alloc(host.Matrix, scratch_e);
            defer a.free(dn_ms);
            const gu_sg = try a.alloc(u64, scratch_e);
            defer a.free(gu_sg);
            const dn_sg = try a.alloc(u64, scratch_e);
            defer a.free(dn_sg);

            for (inv.layers, moe_list, 0..) |layer_exp, *desc, li| {
                if (layer_exp.len != c.experts or layer_exp.len == 0) return error.FitqShape;
                var gu_prod: ProducerRoute = undefined;
                var dn_prod: ProducerRoute = undefined;
                for (layer_exp, 0..) |exp, id| {
                    const gp = try validateProjectionOpts(index, exp.gu, dev, false);
                    const dp = try validateProjectionOpts(index, exp.down, dev, false);
                    if (id == 0) {
                        gu_prod = gp;
                        dn_prod = dp;
                    }
                    const gu_off = try storage.MatrixLayout.of(C, exp.gu, false, at);
                    at = gu_off.end;
                    const dn_off = try storage.MatrixLayout.of(C, exp.down, false, at);
                    at = dn_off.end;
                    gu_ms[id] = try makeMatrix(exp.gu, gu_off, false);
                    dn_ms[id] = try makeMatrix(exp.down, dn_off, false);
                    gu_sg[id] = if (exp.gu.first.sign_in) |sn| try add64(base_addr, @intCast(sign_offs.get(sn) orelse return error.FitqMissingPart)) else 0;
                    dn_sg[id] = if (exp.down.first.sign_in) |sn| try add64(base_addr, @intCast(sign_offs.get(sn) orelse return error.FitqMissingPart)) else 0;
                }
                const gk = try moe.kindShape(gu_ms, gu_sg, true);
                const dk = try moe.kindShape(dn_ms, dn_sg, false);
                var gu_codes: [moe.mix_max]host.Code = @splat(.t2);
                var dn_codes: [moe.mix_max]host.Code = @splat(.t2);
                const ngu = try collectGroups(gu_ms, &gu_codes);
                const ndn = try collectGroups(dn_ms, &dn_codes);
                const mixed = ngu > 1 or ndn > 1;
                const pp = meanPromptPairs(gu_ms, dn_ms, dk.n, dk.k);
                const qp = meanQuarterPairs(gu_ms, dn_ms, dk.n, dk.k);
                const item_from: u32 = if (pp != 0) (if (dk.n < 4096) 7168 else if (dk.k >= 2048) moe.item_rows else 5120) else moe.item_rows;
                const verify_upto = layerVerifyRows(gu_ms, dn_ms, dk.n);
                const moe_layer: moe.Layer = .{
                    .experts = @intCast(layer_exp.len),
                    .gu = gk,
                    .dn = dk,
                    .width = dk.k,
                    .dims = dk.n,
                    .mix = if (mixed) .{ .gu = gu_codes, .ngu = ngu, .dn = dn_codes, .ndn = ndn, .gu_of = base_addr, .dn_of = base_addr + 64 } else null,
                    .prompt_pairs = pp,
                    .item_from = item_from,
                    .verify_upto = verify_upto,
                    .quarter_from = qp[0],
                    .quarter_upto = qp[1],
                };
                const pre_rows = @max(rows, 256);
                const dec_tile = moe.capTileForSmem(moe.tileFor(moe_layer, 1, c.top_k), dev.smem_optin);
                const pre_tile = moe.capTileForSmem(moe.tileFor(moe_layer, pre_rows, c.top_k), dev.smem_optin);
                const has_p8 = sidePlain8(gu_codes[0..ngu]) or sidePlain8(dn_codes[0..ndn]);
                desc.* = .{
                    .layer = li,
                    .experts = @intCast(layer_exp.len),
                    .width = dk.k,
                    .dims = dk.n,
                    .gu_codes = gu_codes,
                    .gu_groups = ngu,
                    .dn_codes = dn_codes,
                    .dn_groups = ndn,
                    .mixed = mixed,
                    .split_gate_up = layer_exp[0].gu.second != null,
                    .gu_rot_in = gk.rot_in,
                    .dn_rot_in = dk.rot_in,
                    .layer_table_bytes = try storage.layerBytes(C, layer_exp),
                    .decode_tile = dec_tile,
                    .prefill_tile = pre_tile,
                    .verify_upto = moe_layer.verify_upto,
                    .tok16_eligible = tok16Eligible(rows, c.top_k, @intCast(layer_exp.len), has_p8, gk.rot_in, dk.rot_in),
                    .gu_producer = gu_prod,
                    .dn_producer = dn_prod,
                };
            }

            if (try storage.alignUp(@max(at, 256), 256) != sp.buf) return error.FitqStoragePlanShort;
            budget.fitq_weights_buf = @intCast(sp.buf);
            budget.dense_work = @intCast(sp.dense_work);
            budget.dense_once = @intCast(dense_once_max);
            budget.moe_work = @intCast(sp.moe_work);
            budget.expert_out = @intCast(sp.expert_out);
            budget.moe_tables = @intCast(sp.tables);
            budget.router = @intCast(sp.router);
            budget.load_peak_extra = try add64(@intCast(sp.staging), @intCast(sp.ones));
            budget.host_staging_bytes = if (opts.host_staging) @intCast(sp.staging) else 0;
            try budget.finalize(dev.unified_memory);
            return .{
                .a = a,
                .device = dev,
                .prefill_route = prefill_route,
                .dense = dense_list,
                .moe_layers = moe_list,
                .storage_plan = sp,
                .budget = budget,
            };
        }
    };
}
