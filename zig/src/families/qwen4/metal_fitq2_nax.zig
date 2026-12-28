//! Metal 4 NAX accelerated FITQ 2.0 MoE and dense projections for Qwen4 (opt-in via metal4_kernels).
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");
const fused_router_mod = @import("metal_fused_router.zig");
const pk = @import("metal_fitq2_nax_pack.zig");

pub const nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/fitq2_nax_common.metal") ++
    @embedFile("../../../kernels/metal/qwen4/fitq2_nax_gemv.metal") ++
    @embedFile("../../../kernels/metal/qwen4/moe_fitq2_nax.metal") ++
    @embedFile("../../../kernels/metal/qwen4/moe_fitq2_nax_pre.metal") ++
    @embedFile("../../../kernels/metal/qwen4/dense_fitq2_nax.metal");

pub const NaxArgs = pk.NaxArgs;
pub const ExpertDesc = pk.ExpertDesc;
pub const DenseArgs = pk.DenseArgs;
pub const SharedGuArgs = pk.SharedGuArgs;
pub const extraBudgetBytes = pk.extraBudgetBytes;
pub const canUseNaxGeometry = pk.canUseNaxGeometry;

pub fn Engine(comptime M: type) type {
    return struct {
        const Self = @This();
        const Layer = pk.Layer(M);

        a: std.mem.Allocator,
        pipes: [pk.pipe_specs.len]M.Pipeline,
        route_fallback: ?M.Pipeline = null,
        fused_router: ?fused_router_mod.Pipes(M) = null,
        dense_slab: ?M.Buffer = null,
        dense_map: std.StringHashMapUnmanaged(pk.DenseEntry) = .empty,
        layers: []Layer = &.{},
        scratch: M.Buffer,
        cnt: M.Buffer,
        cnt_down_off: usize,
        cnt_shared_off: usize,
        cnt_dense_off: usize,
        dense_xrot_off: usize,
        dense_sums_off: usize,
        shared_sg_off: usize,
        shared_su_off: usize,
        shared_act_off: usize,
        max_rows: usize,
        max_dense_n: usize,

        const P = struct {
            const bucket = 0;
            const route_bucket = 1;
            const route_rot_gu_r1 = 2;
            const rot_gu_in = 3;
            const swiglu_rot_in = 4;
            const rot_out_combine = 5;
            const gu_swiglu_m1 = 6;
            const gu_swiglu_m1_low4 = 7;
            const gu_swiglu_m1_fq4 = 8;
            const down_comb_m1 = 9;
            const down_comb_m1_low4 = 10;
            const down_comb_m1_fq4 = 11;
            const gu_m8 = 12;
            const gu_m16 = 13;
            const down_m8 = 14;
            const down_m16 = 15;
            const gu_p32_fused = 16;
            const gu_p64_fused = 17;
            const gu_p64_fq4 = 18;
            const down_p32 = 19;
            const down_p64 = 20;
            const down_p64_fq4 = 21;
            const dense_rot_h16 = 22;
            const dense_m1_128 = 23;
            const dense_m1_128_fq6 = 24;
            const dense_m1_split = 25;
            const dense_m1_split_fq6 = 26;
            const dense_m1_epi = 27;
            const dense_m16 = 28;
            const dense_gu_swiglu_m1 = 29;
            const dense_gu_swiglu_m1_fq6 = 30;
            const dense_p64_prerot = 31;
            const dense_p64_fq6 = 32;
        };

        fn initPipe(device: M.Device, lib: M.Library, name: [:0]const u8, min_t: usize) !M.Pipeline {
            const p = try M.Pipeline.initOptional(device, lib, name, false);
            if (p.maxThreads() < min_t) {
                p.deinit();
                return error.NaxThreads;
            }
            return p;
        }

        pub fn load(a: std.mem.Allocator, r: *const Reader, g: anytype, rows: usize) ?Self {
            return loadInner(a, r, g, rows) catch null;
        }

        fn loadInner(a: std.mem.Allocator, r: *const Reader, g: anytype, rows: usize) !Self {
            const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4") and
                @hasDecl(M, "Device") and @hasDecl(M.Device, "tensorUnits") and
                @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional") and
                @hasDecl(M.Buffer, "gpuAddress");
            if (comptime !has_m4) return error.NaxUnsupported;
            if (!g.backend.metal4_kernels or !g.backend.device.tensorUnits()) return error.NaxUnsupported;
            const c = g.c;
            if (!canUseNaxGeometry(c)) return error.NaxUnsupported;
            const index = r.checkpoint.fitq orelse return error.MissingFitq;
            const device = g.backend.device;
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const lib = try M.Library.fromSourceNoLog(device, nax_source, M.CompileOptions.mlx());
            defer lib.deinit();

            var pipes: [pk.pipe_specs.len]M.Pipeline = undefined;
            var ready: usize = 0;
            errdefer for (pipes[0..ready]) |p| p.deinit();
            for (pk.pipe_specs, 0..) |sp, i| {
                pipes[i] = try initPipe(device, lib, sp[0], sp[1]);
                ready += 1;
            }
            var route_fallback: ?M.Pipeline = null;
            errdefer if (route_fallback) |rf| rf.deinit();
            if (c.experts > 0) {
                const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
                defer rlib.deinit();
                route_fallback = try M.Pipeline.init(device, rlib, "q4_route", false);
            }
            var fused_router: ?fused_router_mod.Pipes(M) = if (try fused_router_mod.requested()) try fused_router_mod.Pipes(M).load(device) else null;
            errdefer if (fused_router) |*fr| fr.deinit();

            var dense = try pk.buildDenseSlab(M, a, index, device);
            errdefer {
                dense.map.deinit(a);
                if (dense.slab) |db| db.deinit();
            }
            const layers = try pk.buildMoeLayers(M, a, r, g, index);
            errdefer {
                for (layers) |l| {
                    l.down.deinit();
                    l.up.deinit();
                    l.gate.deinit();
                    l.slab.deinit();
                }
                if (layers.len > 0) a.free(layers);
            }
            const mr = @max(rows, 1);
            const moe_sc = try pk.moeScratchBytes(c, mr);
            const de_sc = try pk.denseScratchBytes(dense.max_n, dense.max_k, mr);
            const main_sc = @max(moe_sc, de_sc);
            const sh_tail = pk.sharedTailBytes(c);
            const sc_opts = if (comptime @hasDecl(@TypeOf(g.backend.*), "privateScratchOptions")) g.backend.privateScratchOptions() else M.ResourceOptions.private;
            const scratch = try device.buffer(main_sc + sh_tail, sc_opts);
            errdefer scratch.deinit();

            const gu_cnt = if (c.experts > 0) pk.align16(c.top_k * (c.intermediate / 128) * 4) else 0;
            const dn_cnt = if (c.experts > 0) pk.align16((c.hidden / 128) * 4) else 0;
            const sh_cnt = if (c.experts > 0) pk.align16((c.intermediate / 128) * 4) else 0;
            const cnt_total = pk.counterBytes(c, dense.max_n);
            const zeros = try a.alloc(u8, cnt_total);
            defer a.free(zeros);
            @memset(zeros, 0);
            const cnt = try g.backend.upload(zeros);
            errdefer cnt.deinit();
            const sh_sg_len = if (c.experts > 0) pk.align16(c.intermediate * 4) else 0;
            return .{
                .a = a,
                .pipes = pipes,
                .route_fallback = route_fallback,
                .fused_router = fused_router,
                .dense_slab = dense.slab,
                .dense_map = dense.map,
                .layers = layers,
                .scratch = scratch,
                .cnt = cnt,
                .cnt_down_off = gu_cnt,
                .cnt_shared_off = gu_cnt + dn_cnt,
                .cnt_dense_off = gu_cnt + dn_cnt + sh_cnt,
                .dense_xrot_off = 0,
                .dense_sums_off = if (dense.max_n > 0) pk.align16(@max(mr, 16) * dense.max_k * 2) else 0,
                .shared_sg_off = main_sc,
                .shared_su_off = main_sc + sh_sg_len,
                .shared_act_off = main_sc + sh_sg_len * 2,
                .max_rows = mr,
                .max_dense_n = dense.max_n,
            };
        }

        pub fn deinit(s: *Self) void {
            s.cnt.deinit();
            s.scratch.deinit();
            for (s.layers) |l| {
                l.down.deinit();
                l.up.deinit();
                l.gate.deinit();
                l.slab.deinit();
            }
            if (s.layers.len > 0) s.a.free(s.layers);
            s.dense_map.deinit(s.a);
            if (s.dense_slab) |db| db.deinit();
            if (s.fused_router) |*fr| fr.deinit();
            if (s.route_fallback) |rf| rf.deinit();
            for (s.pipes) |p| p.deinit();
        }

        fn makeDenseArgs(base: u64, e: pk.DenseEntry, rows: u32, x_stride: u32, y_stride: u32, y_col_off: u32, ks: u32, prerot: bool) DenseArgs {
            return .{
                .payload = base + e.payload_off,
                .s_row = base + e.s_row_off,
                .sign_in = if (e.rot_in > 1) base + e.sign_in_off else 0,
                .sign_out = if (e.rot_out > 1) base + e.sign_out_off else 0,
                .tile_n_stride = e.tile_n_stride,
                .rows = rows,
                .n = e.n,
                .k = e.k,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .code = e.code,
                .words = e.words,
                .rot_in = e.rot_in,
                .rot_out = e.rot_out,
                .ks_flags = ks | (if (prerot) @as(u32, 0x10000) else 0),
                .unit = e.unit,
                .y_col_off = y_col_off,
            };
        }

        pub fn denseEntry(s: *const Self, name: []const u8) ?pk.DenseEntry {
            return s.dense_map.get(name);
        }

        pub fn encodeDenseRotH16(s: *const Self, enc: M.ComputeEncoder, name: []const u8, x: anytype, with_barrier: bool) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const dargs = makeDenseArgs(db.gpuAddress(), e, @intCast(x.rows), @intCast(x.width), e.n, 0, 1, false);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[P.dense_rot_h16]);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(s.scratch, s.dense_xrot_off, 1);
            enc.setBytes(std.mem.asBytes(&dargs), 2);
            enc.dispatchGroups(.{ .width = (e.k + 511) / 512, .height = x.rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDenseM1_128(s: *const Self, enc: M.ComputeEncoder, name: []const u8, x_buf: M.Buffer, x_off: usize, y_buf: M.Buffer, y_off: usize, y_stride: usize, y_col_off: usize, with_barrier: bool) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const dargs = makeDenseArgs(db.gpuAddress(), e, 1, e.k, @intCast(y_stride), @intCast(y_col_off), 1, true);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (e.code == 14) P.dense_m1_128_fq6 else P.dense_m1_128]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(y_buf, y_off, 1);
            enc.setBytes(std.mem.asBytes(&dargs), 2);
            enc.dispatchGroups(.{ .width = e.n / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDenseP64Prerot(s: *const Self, enc: M.ComputeEncoder, name: []const u8, rows: usize, y_buf: M.Buffer, y_off: usize, y_stride: usize, y_col_off: usize, with_barrier: bool) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const dargs = makeDenseArgs(db.gpuAddress(), e, @intCast(rows), e.k, @intCast(y_stride), @intCast(y_col_off), 1, true);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (e.code == 14) P.dense_p64_fq6 else P.dense_p64_prerot]);
            enc.setBuffer(s.scratch, s.dense_xrot_off, 0);
            enc.setBuffer(y_buf, y_off, 1);
            enc.setBytes(std.mem.asBytes(&dargs), 2);
            enc.dispatchGroups(.{ .width = e.n / 128, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDenseM16Prerot(s: *const Self, enc: M.ComputeEncoder, name: []const u8, rows: usize, y_buf: M.Buffer, y_off: usize, y_stride: usize, y_col_off: usize, with_barrier: bool) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const ks = pk.denseKs(e.n, e.k);
            const dargs = makeDenseArgs(db.gpuAddress(), e, @intCast(rows), e.k, @intCast(y_stride), @intCast(y_col_off), ks, true);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[P.dense_m16]);
            enc.setBuffer(s.scratch, s.dense_xrot_off, 0);
            enc.setBuffer(s.scratch, s.dense_sums_off, 1);
            enc.setBuffer(y_buf, y_off, 2);
            enc.setBuffer(s.cnt, s.cnt_dense_off, 3);
            enc.setBytes(std.mem.asBytes(&dargs), 4);
            enc.dispatchGroups(.{ .width = e.n / 32, .height = ks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn denseSplitBytes(e: pk.DenseEntry) usize {
            return pk.align16(@as(usize, pk.denseKs(e.n, e.k)) * @as(usize, e.n) * 4);
        }

        pub fn canInlineSplit(e: pk.DenseEntry) bool {
            return pk.canInlineSplit(e.n, e.k);
        }

        pub fn encodeDenseM1Split(s: *const Self, enc: M.ComputeEncoder, name: []const u8, x_buf: M.Buffer, x_off: usize, sums_off: usize, prerot: bool) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const ks = pk.denseKs(e.n, e.k);
            const dargs = makeDenseArgs(db.gpuAddress(), e, 1, e.k, e.n, 0, ks, prerot);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (e.code == 14) P.dense_m1_split_fq6 else P.dense_m1_split]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(s.scratch, sums_off, 1);
            enc.setBytes(std.mem.asBytes(&dargs), 2);
            enc.dispatchGroups(.{ .width = e.n / 32, .height = ks, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }

        pub fn encodeDenseM1Epi(s: *const Self, enc: M.ComputeEncoder, name: []const u8, sums_off: usize, y_buf: M.Buffer, y_off: usize, y_stride: usize, y_col_off: usize) void {
            const db = s.dense_slab.?;
            const e = s.dense_map.get(name).?;
            const ks = pk.denseKs(e.n, e.k);
            const dargs = makeDenseArgs(db.gpuAddress(), e, 1, e.k, @intCast(y_stride), @intCast(y_col_off), ks, true);
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[P.dense_m1_epi]);
            enc.setBuffer(s.scratch, sums_off, 0);
            enc.setBuffer(y_buf, y_off, 1);
            enc.setBytes(std.mem.asBytes(&dargs), 2);
            enc.dispatchGroups(.{ .width = e.n / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }

        /// Executes a single dense FITQ 2.0 projection via Metal 4 NAX; returns false to fall back to Metal 3.
        pub fn tryProject(s: *const Self, enc: M.ComputeEncoder, name: []const u8, x: anytype, y: anytype) bool {
            if (s.dense_slab == null) return false;
            const e = s.dense_map.get(name) orelse return false;
            if (x.rows == 0 or x.rows > s.max_rows or x.width != e.k or y.rows != x.rows or y.width != e.n) return false;
            if (x.rows == 1 and e.n < 16384 and pk.canInlineSplit(e.n, e.k)) {
                s.encodeDenseM1Split(enc, name, x.buffer, x.offset, s.dense_sums_off, false);
                enc.barrier();
                s.encodeDenseM1Epi(enc, name, s.dense_sums_off, y.buffer, y.offset, y.width, 0);
                enc.barrier();
                return true;
            }
            s.encodeDenseRotH16(enc, name, x, true);
            if (x.rows >= 17) {
                s.encodeDenseP64Prerot(enc, name, x.rows, y.buffer, y.offset, y.width, 0, true);
                return true;
            }
            if (x.rows == 1) {
                if (e.n >= 16384) {
                    s.encodeDenseM1_128(enc, name, s.scratch, s.dense_xrot_off, y.buffer, y.offset, y.width, 0, true);
                    return true;
                }
                s.encodeDenseM1Split(enc, name, s.scratch, s.dense_xrot_off, s.dense_sums_off, true);
                enc.barrier();
                s.encodeDenseM1Epi(enc, name, s.dense_sums_off, y.buffer, y.offset, y.width, 0);
                enc.barrier();
                return true;
            }
            s.encodeDenseM16Prerot(enc, name, x.rows, y.buffer, y.offset, y.width, 0, true);
            return true;
        }

        pub fn canSharedR1(s: *const Self, g_name: []const u8, u_name: []const u8, d_name: []const u8, inter: usize) bool {
            if (s.dense_slab == null) return false;
            const eg = s.dense_map.get(g_name) orelse return false;
            const eu = s.dense_map.get(u_name) orelse return false;
            const ed = s.dense_map.get(d_name) orelse return false;
            return eg.k <= 2048 and eg.k == eu.k and eg.n == eu.n and eg.n == inter and ed.k == inter and (eg.n % 128) == 0 and (ed.n % 128) == 0;
        }

        pub fn encodeSharedGuSwigluR1(s: *const Self, enc: M.ComputeEncoder, g_name: []const u8, u_name: []const u8, d_name: []const u8, x: anytype, with_barrier: bool) void {
            const db = s.dense_slab.?;
            const base = db.gpuAddress();
            const eg = s.dense_map.get(g_name).?;
            const eu = s.dense_map.get(u_name).?;
            const ed = s.dense_map.get(d_name).?;
            const sargs: SharedGuArgs = .{
                .g = makeDenseArgs(base, eg, 1, @intCast(x.width), eg.n, 0, 1, false),
                .u = makeDenseArgs(base, eu, 1, @intCast(x.width), eu.n, 0, 1, false),
                .down_sign_in = if (ed.rot_in > 1) base + ed.sign_in_off else 0,
                .down_rot_in = ed.rot_in,
            };
            enc.useResource(db, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (eg.code == 14 and eu.code == 14) P.dense_gu_swiglu_m1_fq6 else P.dense_gu_swiglu_m1]);
            inline for (.{ .{ x.buffer, x.offset }, .{ s.scratch, s.shared_sg_off }, .{ s.scratch, s.shared_su_off }, .{ s.scratch, s.shared_act_off }, .{ s.cnt, s.cnt_shared_off } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&sargs), 5);
            enc.dispatchGroups(.{ .width = eg.n / 32, .height = 1, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeSharedDownR1(s: *const Self, enc: M.ComputeEncoder, d_name: []const u8, shared_out: anytype, with_barrier: bool) void {
            s.encodeDenseM1_128(enc, d_name, s.scratch, s.shared_act_off, shared_out.buffer, shared_out.offset, shared_out.width, 0, with_barrier);
        }

        pub fn canForward(s: *const Self, layer: usize, rows: usize) bool {
            if (layer >= s.layers.len or rows == 0 or rows > s.max_rows) return false;
            const l = s.layers[layer];
            return l.fused_gu and l.rot_128;
        }

        pub fn canFusedRouter(s: *const Self, g: anytype, rows: usize, x_off: usize, rw_off: usize, srw_off: usize) bool {
            return s.fused_router != null and fused_router_mod.canHandle(rows, g.c.hidden, g.c.experts, g.c.top_k, true, x_off, rw_off, srw_off);
        }

        pub fn encodeFusedRouterTopk(s: *const Self, enc: M.ComputeEncoder, g: anytype, x: anytype, router_w: anytype, shared_router_w: anytype, picks: anytype, weights: anytype, shared_gate: anytype, with_barrier: bool) void {
            const p = fused_router_mod.plan(x.rows, g.c.hidden, g.c.experts, g.c.top_k, true, x.offset, 0, 0) catch unreachable;
            s.fused_router.?.encode(enc, p, x.buffer, x.offset, router_w.weight, 0, shared_router_w.weight, 0, picks.buffer, picks.offset, weights.buffer, weights.offset, shared_gate.buffer, shared_gate.offset, with_barrier);
        }

        pub fn canRouteBucket(g: anytype, rows: usize) bool {
            return rows > 1 and rows <= 64 and g.c.experts <= 256 and g.c.top_k > 0 and g.c.top_k <= 8 and rows * g.c.top_k <= 512 and g.c.experts >= g.c.top_k;
        }

        pub fn encodeRotGuIn(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, with_barrier: bool) void {
            const c = g.c;
            const l = s.layers[layer];
            const off = pk.scratchOffsets(x.rows * c.top_k, x.rows, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = @intCast(x.rows), .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = 1 };
            enc.useResource(l.slab, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[P.rot_gu_in]);
            inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ s.scratch, off.xrot } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 3);
            enc.dispatchGroups(.{ .width = (c.hidden + 511) / 512, .height = x.rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeBucket(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, picks: anytype, with_barrier: bool) void {
            const c = g.c;
            const off = pk.scratchOffsets(rows * c.top_k, rows, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = 1 };
            enc.setPipeline(s.pipes[P.bucket]);
            inline for (.{ .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.p2s } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 5);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRouteRotGuR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const c = g.c;
            const l = s.layers[layer];
            const off = pk.scratchOffsets(c.top_k, 1, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = 1, .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = 1 };
            enc.useResource(l.slab, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[P.route_rot_gu_r1]);
            inline for (.{ .{ logits.buffer, logits.offset }, .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.xrot } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 6);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeGuSwigluR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, picks: anytype, with_barrier: bool) void {
            const c = g.c;
            const l = s.layers[layer];
            const off = pk.scratchOffsets(c.top_k, 1, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = 1, .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = 0 };
            enc.useResource(l.slab, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (l.all_fq4) P.gu_swiglu_m1_fq4 else if (l.all_low4) P.gu_swiglu_m1_low4 else P.gu_swiglu_m1]);
            inline for (.{ .{ s.scratch, off.xrot }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.sg }, .{ s.scratch, off.su }, .{ s.scratch, off.act }, .{ s.cnt, 0 } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 9);
            enc.dispatchGroups(.{ .width = c.intermediate / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDownCombR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype, with_shared: bool) void {
            const c = g.c;
            const l = s.layers[layer];
            const off = pk.scratchOffsets(c.top_k, 1, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = 1, .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = @intFromBool(with_shared) };
            enc.useResource(l.slab, M.ResourceUsage.read);
            enc.setPipeline(s.pipes[if (l.all_fq4) P.down_comb_m1_fq4 else if (l.all_low4) P.down_comb_m1_low4 else P.down_comb_m1]);
            inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ shared.buffer, shared.offset }, .{ shared_gate.buffer, shared_gate.offset }, .{ s.scratch, off.sd }, .{ y.buffer, y.offset }, .{ s.cnt, s.cnt_down_off } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 9);
            enc.dispatchGroups(.{ .width = c.hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn encodeRouteAndBucket(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const c = g.c;
            const off = pk.scratchOffsets(rows * c.top_k, rows, c.hidden, c.intermediate);
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = 1 };
            if (canRouteBucket(g, rows)) {
                enc.setPipeline(s.pipes[P.route_bucket]);
                inline for (.{ .{ logits.buffer, logits.offset }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.p2s } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 7);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                if (with_barrier) enc.barrier();
                return;
            }
            const routing = @import("metal_experts.zig");
            const rargs: routing.Route = .{ .width = @intCast(c.experts), .top = @intCast(c.top_k), .rows = @intCast(rows), .logits = @intCast(rows * c.experts), .picks = @intCast(rows * c.top_k), .weights = @intCast(rows * c.top_k) };
            enc.setPipeline(s.route_fallback.?);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&rargs), 3);
            const rg = routing.dispatch.routeGrid(rows);
            const rt = routing.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = rg.width, .height = rg.height, .depth = rg.depth }, .{ .width = rt.width, .height = rt.height, .depth = rt.depth });
            enc.barrier();
            s.encodeBucket(enc, g, rows, picks, with_barrier);
        }

        pub fn encodeMultiMatmulsAndCombine(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype, with_shared: bool) void {
            const c = g.c;
            const rows = x.rows;
            const pairs = rows * c.top_k;
            const off = pk.scratchOffsets(pairs, rows, c.hidden, c.intermediate);
            const l = s.layers[layer];
            const sorted = rows >= 32;
            const bmax: usize = if (rows >= 1024) 64 else if (rows >= 32) 32 else if (rows > 8) 16 else 8;
            const max_b = @min(pairs, c.experts + pairs / bmax);
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .flags = (if (sorted) @as(u32, 2) else 0) | @intFromBool(with_shared) };
            enc.useResource(l.slab, M.ResourceUsage.read);
            if (sorted) {
                enc.setPipeline(s.pipes[if (rows >= 1024) (if (l.all_fq4) P.gu_p64_fq4 else P.gu_p64_fused) else P.gu_p32_fused]);
                inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 8);
                enc.dispatchGroups(.{ .width = (c.intermediate + 127) / 128, .height = max_b, .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                s.encodeRotGuIn(enc, g, layer, x, true);
                enc.setPipeline(s.pipes[if (rows <= 8) P.gu_m8 else P.gu_m16]);
                inline for (.{ .{ s.scratch, off.xrot }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 8);
                enc.dispatchGroups(.{ .width = c.intermediate / 32, .height = max_b, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.setPipeline(s.pipes[P.swiglu_rot_in]);
            inline for (.{ .{ s.scratch, off.sg }, .{ s.scratch, off.su }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.act } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 7);
            enc.setBuffer(s.scratch, off.bpairs, 8);
            enc.dispatchGroups(.{ .width = (c.intermediate + 511) / 512, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
            if (sorted) {
                enc.setPipeline(s.pipes[if (rows >= 1024) (if (l.all_fq4) P.down_p64_fq4 else P.down_p64) else P.down_p32]);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 5);
                enc.dispatchGroups(.{ .width = (c.hidden + 127) / 128, .height = max_b, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                enc.setPipeline(s.pipes[if (rows <= 8) P.down_m8 else P.down_m16]);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 6);
                enc.dispatchGroups(.{ .width = c.hidden / 32, .height = max_b, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.setPipeline(s.pipes[P.rot_out_combine]);
            inline for (.{ .{ s.scratch, off.sd }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ shared.buffer, shared.offset }, .{ shared_gate.buffer, shared_gate.offset }, .{ y.buffer, y.offset } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 7);
            enc.setBuffer(s.scratch, off.p2s, 8);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn forward(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            try moe_quant.shape(x, rows, c.hidden, arena.Kind.bf16);
            try moe_quant.shape(logits, rows, c.experts, arena.Kind.bf16);
            try moe_quant.shape(picks, rows, c.top_k, arena.Kind.i32);
            try moe_quant.shape(weights, rows, c.top_k, arena.Kind.bf16);
            if (rows == 1 and c.experts <= 256) {
                s.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, true);
                s.encodeGuSwigluR1(enc, g, layer, picks, true);
                s.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
                return;
            }
            s.encodeRouteAndBucket(enc, g, rows, logits, picks, weights, true);
            s.encodeMultiMatmulsAndCombine(enc, g, layer, x, shared_gate, shared, picks, weights, y, true);
        }
    };
}
