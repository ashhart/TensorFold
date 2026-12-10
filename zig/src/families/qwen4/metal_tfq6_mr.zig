//! Multi-row and single-row pre-quantized TFP6 MoE and fused BF16 router dispatch for Qwen4.
const std = @import("std");
const moe = @import("moe_quant.zig");
const binding = @import("metal_tfq6_layout.zig");
const route_contract = @import("metal_experts.zig");
const sources = @import("metal_tfq6_sources.zig");

pub const max_rows: usize = 16;
const top_u: usize = moe.top;
const max_units: usize = max_rows * (top_u + 1);
const tile_bytes: usize = 16;
const tile_half_off: usize = 128 * tile_bytes;
const tile_big_off: usize = 192 * tile_bytes;

pub const Blocks = extern struct {
    rows: u32,
    top: u32,
    experts: u32,
    shared: u32,
    hidden: u32,
    inter: u32,
    stage: u32 = 0,
    tiles: u32 = 0,
};

pub const FusedRouterP = extern struct {
    rows: u32,
    k: u32,
    width: u32,
    top: u32,
};

comptime {
    if (@sizeOf(Blocks) != 32 or @sizeOf(FusedRouterP) != 16)
        @compileError("Metal TFP6 MR launch ABI changed");
}

pub const WorkSizes = struct {
    act_q_sxs: usize,
    xsc: usize,
    dot: usize,
    indirect: usize,
    route_cnt: usize,
    pub fn total(self: WorkSizes) !usize {
        var bytes: usize = 0;
        for ([_]usize{ self.act_q_sxs, self.xsc, self.dot, self.indirect, self.route_cnt }) |n| bytes = try std.math.add(usize, bytes, n);
        return bytes;
    }
};
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
fn aligned(n: usize) !usize {
    return (try std.math.add(usize, n, 255)) & ~@as(usize, 255);
}
pub fn workSizes(rows: usize) !WorkSizes {
    if (rows == 0 or rows > max_rows) return error.Qwen4MrRows;
    const units = try mul(rows, top_u + 1);
    const q = try aligned(try mul(units, 1024));
    const scales = try aligned(try mul(units, 16));
    return .{ .act_q_sxs = @max(@as(usize, 32 << 10), try std.math.add(usize, q, scales)), .xsc = try aligned(try mul(units, 128)), .dot = try aligned(try mul(units, 65536)), .indirect = 64 * 128, .route_cnt = 64 * 64 };
}
pub const Workspace = struct { rows: usize, sizes: WorkSizes, bytes: usize };
pub fn workspace(rows: usize, hidden: usize, inter: usize, on: bool) !?Workspace {
    if (!on or hidden != 2048 or inter != 512 or moe.experts != 256 or moe.top != 8) return null;
    if (rows == 0 or rows > 128) return error.Qwen4MrRows;
    const fit = @min(rows, max_rows);
    const sizes = try workSizes(fit);
    return .{ .rows = fit, .sizes = sizes, .bytes = try sizes.total() };
}
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_TFQ6_MR", false);
}
pub fn actSxsOffset(rows: usize) usize {
    std.debug.assert(rows > 0 and rows <= max_rows);
    return std.mem.alignForward(usize, rows * (top_u + 1) * 512 * 2, 256);
}

pub fn supported(comptime M: type) bool {
    return @hasDecl(M, "ComputeEncoder") and @hasDecl(M.ComputeEncoder, "dispatchIndirect") and
        @hasDecl(M, "Pipeline") and @hasDecl(M.Pipeline, "initOptional") and
        @hasDecl(M, "Library") and @hasDecl(M.Library, "fromSourceNoLog") and
        @hasDecl(M, "CompileOptions") and @hasDecl(M.CompileOptions, "mlx") and
        @hasDecl(M, "types") and @hasDecl(M, "Buffer") and @hasDecl(M.Buffer, "contents");
}

pub fn Engine(comptime M: type) type {
    if (!supported(M)) {
        return struct {
            pub const FusedRouterWeights = struct {
                w_router: M.Buffer,
                w_router_off: usize,
                w_shared: M.Buffer,
                w_shared_off: usize,
            };
            pub fn load(_: anytype, _: usize, _: usize, _: usize, _: usize) ?@This() {
                return null;
            }
            pub fn deinit(_: *@This()) void {}
            pub fn handles(_: *const @This(), _: usize, _: usize, _: usize) bool {
                return false;
            }
            pub fn canFuseRouter(_: *const @This(), _: usize) bool {
                return false;
            }
            pub fn run(
                _: *const @This(),
                _: anytype,
                _: anytype,
                _: usize,
                _: usize,
                _: anytype,
                _: anytype,
                _: anytype,
                _: anytype,
                _: anytype,
                _: anytype,
                _: anytype,
                _: M.Buffer,
                _: M.Buffer,
                _: route_contract.Route,
                _: ?FusedRouterWeights,
            ) void {}
        };
    }

    const Layer = binding.Layer(M);
    return struct {
        const Self = @This();
        pub const FusedRouterWeights = struct {
            w_router: M.Buffer,
            w_router_off: usize,
            w_shared: M.Buffer,
            w_shared_off: usize,
        };
        const tfq6_names = [_][]const u8{
            "tfq6_m1_gu_k16_rb2",
            "tfq6_m1_down_preq_1024_w14",
            "tfq6_mr_gu_k16_rb2_nb1",
            "tfq6_mr_gu_k16_rb2_nb24",
            "tfq6_mr_gu_k16_rb2_nb58",
            "tfq6_mr_gu_reduce_preq_64",
            "tfq6_mr_down_preq_nb1_512",
            "tfq6_mr_down_preq_512",
            "tfq6_mr_down_preq_nb58",
        };
        const tfq6_threads = [tfq6_names.len]usize{ 256, 1024, 256, 256, 256, 64, 512, 512, 512 };
        const route_names = [_][]const u8{
            "q4_route_warp",
            "q4_route_bucket_wide_split",
            "q4_route_bucket_wide_split3",
        };
        const route_threads = [route_names.len]usize{ 32, 256, 512 };

        tfq6_pipes: [tfq6_names.len]M.Pipeline,
        route_pipes: [route_names.len]M.Pipeline,
        fused_m1: ?M.Pipeline,
        fused_split: ?M.Pipeline,
        fused_split3: ?M.Pipeline,
        act_q_sxs: M.Buffer,
        xsc: M.Buffer,
        dot: M.Buffer,
        indirect: M.Buffer,
        route_cnt: M.Buffer,
        rows: usize,

        pub fn load(g: anytype, rows: usize, hidden: usize, inter: usize, remaining: usize) ?Self {
            const plan = (workspace(rows, hidden, inter, true) catch return null) orelse return null;
            if (plan.bytes > remaining) return null;
            const fit_rows = plan.rows;
            const sizes = plan.sizes;
            var committed = false;
            const device = g.backend.device;
            const options = M.CompileOptions.mlx();
            const tfq6_lib = M.Library.fromSourceNoLog(device, sources.mr_source, options) catch
                (M.Library.fromSourceNoLog(device, sources.mr_source, .{ .language = M.types.languageVersion(3, 1) }) catch return null);
            defer tfq6_lib.deinit();
            var tfq6_pipes: [tfq6_names.len]M.Pipeline = undefined;
            var nt: usize = 0;
            defer if (!committed) for (tfq6_pipes[0..nt]) |p| p.deinit();
            for (tfq6_names, 0..) |name, i| {
                const p = M.Pipeline.initOptional(device, tfq6_lib, name, false) catch return null;
                if (p.maxThreads() < tfq6_threads[i] or p.simdWidth() != 32) {
                    p.deinit();
                    return null;
                }
                tfq6_pipes[i] = p;
                nt += 1;
            }

            const route_lib = M.Library.fromSourceNoLog(device, sources.route_mr_source, options) catch return null;
            defer route_lib.deinit();
            var route_pipes: [route_names.len]M.Pipeline = undefined;
            var nr: usize = 0;
            defer if (!committed) for (route_pipes[0..nr]) |p| p.deinit();
            for (route_names, 0..) |name, i| {
                const p = M.Pipeline.initOptional(device, route_lib, name, false) catch return null;
                if (p.maxThreads() < route_threads[i] or p.simdWidth() != 32) {
                    p.deinit();
                    return null;
                }
                route_pipes[i] = p;
                nr += 1;
            }

            const fused_m1 = loadOptPipe(device, route_lib, "q4_router_route_fused_32tg_bf16", 256);
            defer if (!committed) if (fused_m1) |p| p.deinit();
            const fused_split = loadOptPipe(device, route_lib, "q4_router_bucket_fused_split_bf16", 256);
            defer if (!committed) if (fused_split) |p| p.deinit();
            const fused_split3 = loadOptPipe(device, route_lib, "q4_router_bucket_fused_split3_m16_bf16", 256);
            defer if (!committed) if (fused_split3) |p| p.deinit();

            const act_q_sxs = g.backend.allocate(sizes.act_q_sxs) catch return null;
            defer if (!committed) act_q_sxs.deinit();
            const xsc = g.backend.allocate(sizes.xsc) catch return null;
            defer if (!committed) xsc.deinit();
            const dot = g.backend.allocate(sizes.dot) catch return null;
            defer if (!committed) dot.deinit();
            const indirect = g.backend.allocate(sizes.indirect) catch return null;
            defer if (!committed) indirect.deinit();
            const route_cnt = g.backend.allocate(sizes.route_cnt) catch return null;
            defer if (!committed) route_cnt.deinit();
            @memset(route_cnt.contents()[0..sizes.route_cnt], 0);
            @memset(indirect.contents()[0..sizes.indirect], 0);

            std.log.info("qwen4 tfq6_mr: active (rows=1..{d}, fused_router={})", .{ fit_rows, fused_split != null });
            committed = true;
            return .{
                .tfq6_pipes = tfq6_pipes,
                .route_pipes = route_pipes,
                .fused_m1 = fused_m1,
                .fused_split = fused_split,
                .fused_split3 = fused_split3,
                .act_q_sxs = act_q_sxs,
                .xsc = xsc,
                .dot = dot,
                .indirect = indirect,
                .route_cnt = route_cnt,
                .rows = fit_rows,
            };
        }

        fn loadOptPipe(device: M.Device, lib: M.Library, name: []const u8, min_threads: usize) ?M.Pipeline {
            const p = M.Pipeline.initOptional(device, lib, name, false) catch return null;
            if (p.maxThreads() < min_threads or p.simdWidth() != 32) {
                p.deinit();
                return null;
            }
            return p;
        }

        pub fn deinit(self: *Self) void {
            for (self.tfq6_pipes) |p| p.deinit();
            for (self.route_pipes) |p| p.deinit();
            if (self.fused_m1) |p| p.deinit();
            if (self.fused_split) |p| p.deinit();
            if (self.fused_split3) |p| p.deinit();
            self.route_cnt.deinit();
            self.indirect.deinit();
            self.dot.deinit();
            self.xsc.deinit();
            self.act_q_sxs.deinit();
        }

        pub fn handles(self: *const Self, rows: usize, hidden: usize, inter: usize) bool {
            return rows >= 1 and rows <= self.rows and hidden == 2048 and inter == 512;
        }

        pub fn canFuseRouter(self: *const Self, rows: usize) bool {
            if (rows == 0 or rows > self.rows) return false;
            if (rows == 1) return self.fused_m1 != null;
            if (rows <= 8) return self.fused_split != null;
            return self.fused_split3 != null;
        }

        fn bind(enc: M.ComputeEncoder, t: anytype, index: usize) void {
            enc.setBuffer(t.buffer, t.offset, index);
        }

        fn bindGu(enc: M.ComputeEncoder, layer: Layer, x: anytype, tiles: M.Buffer, tiles_off: usize, slots: M.Buffer, dot: M.Buffer, xsc: M.Buffer, p: *const Blocks) void {
            enc.setBuffer(layer.sidecar, layer.words_offset, 0);
            enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
            enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
            enc.setBuffer(layer.descs, layer.offset(.gate), 3);
            enc.setBuffer(layer.descs, layer.offset(.up), 4);
            bind(enc, x, 5);
            enc.setBuffer(tiles, tiles_off, 6);
            enc.setBuffer(slots, 0, 7);
            enc.setBuffer(dot, 0, 8);
            enc.setBuffer(xsc, 0, 9);
            enc.setBytes(std.mem.asBytes(p), 10);
        }

        fn bindDown(enc: M.ComputeEncoder, layer: Layer, act_q_sxs: M.Buffer, sxs_off: usize, tiles: M.Buffer, tiles_off: usize, slots: M.Buffer, expert_out: anytype, shared_out: anytype, p: *const Blocks) void {
            enc.setBuffer(layer.sidecar, layer.words_offset, 0);
            enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
            enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
            enc.setBuffer(layer.descs, layer.offset(.down), 3);
            enc.setBuffer(act_q_sxs, 0, 4);
            enc.setBuffer(act_q_sxs, sxs_off, 5);
            enc.setBuffer(tiles, tiles_off, 6);
            enc.setBuffer(slots, 0, 7);
            bind(enc, expert_out, 8);
            bind(enc, shared_out, 9);
            enc.setBytes(std.mem.asBytes(p), 10);
        }

        pub fn run(
            self: *const Self,
            enc: M.ComputeEncoder,
            layer: Layer,
            layer_idx: usize,
            rows: usize,
            x: anytype,
            logits: anytype,
            shared_gate: anytype,
            shared_out: anytype,
            picks: anytype,
            w: anytype,
            expert_out: anytype,
            tiles: M.Buffer,
            slots: M.Buffer,
            route: route_contract.Route,
            fused_rw: ?FusedRouterWeights,
        ) void {
            const units = rows * (top_u + 1);
            const sxs_off = actSxsOffset(rows);
            const p: Blocks = .{
                .rows = @intCast(rows),
                .top = moe.top,
                .experts = moe.experts,
                .shared = binding.shared_id,
                .hidden = 2048,
                .inter = 512,
                .stage = 0,
                .tiles = 0,
            };
            const cnt_off = (layer_idx % 64) * 64;
            const ind_off = (layer_idx % 64) * 128;

            if (rows == 1) {
                if (fused_rw) |rw| {
                    const fp: FusedRouterP = .{ .rows = 1, .k = 2048, .width = moe.experts, .top = moe.top };
                    enc.setPipeline(self.fused_m1.?);
                    bind(enc, x, 0);
                    enc.setBuffer(rw.w_router, rw.w_router_off, 1);
                    enc.setBuffer(rw.w_shared, rw.w_shared_off, 2);
                    bind(enc, logits, 3);
                    bind(enc, shared_gate, 4);
                    bind(enc, picks, 5);
                    bind(enc, w, 6);
                    enc.setBuffer(self.route_cnt, cnt_off, 7);
                    enc.setBytes(std.mem.asBytes(&fp), 8);
                    enc.dispatchGroups(.{ .width = 32, .height = 1 }, .{ .width = 256 });
                } else {
                    enc.setPipeline(self.route_pipes[0]);
                    inline for (.{ logits, picks, w }, 0..) |t, i| bind(enc, t, i);
                    enc.setBytes(std.mem.asBytes(&route), 3);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
                }
                enc.barrier();

                enc.setPipeline(self.tfq6_pipes[0]);
                enc.setBuffer(layer.sidecar, layer.words_offset, 0);
                enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
                enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
                enc.setBuffer(layer.descs, layer.offset(.gate), 3);
                enc.setBuffer(layer.descs, layer.offset(.up), 4);
                bind(enc, x, 5);
                bind(enc, picks, 6);
                enc.setBuffer(self.dot, 0, 7);
                enc.setBuffer(self.xsc, 0, 8);
                enc.setBytes(std.mem.asBytes(&p), 9);
                enc.dispatchGroups(.{ .width = 16, .height = 2, .depth = (moe.top + 1) * 2 }, .{ .width = 256 });
                enc.barrier();

                self.encodeReduce(enc, layer, picks, sxs_off, units, &p);

                enc.setPipeline(self.tfq6_pipes[1]);
                enc.setBuffer(layer.sidecar, layer.words_offset, 0);
                enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
                enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
                enc.setBuffer(layer.descs, layer.offset(.down), 3);
                enc.setBuffer(self.act_q_sxs, 0, 4);
                enc.setBuffer(self.act_q_sxs, sxs_off, 5);
                bind(enc, picks, 6);
                bind(enc, expert_out, 7);
                bind(enc, shared_out, 8);
                enc.setBytes(std.mem.asBytes(&p), 9);
                enc.dispatchGroups(.{ .width = 16, .height = moe.top + 1 }, .{ .width = 1024 });
                enc.barrier();
                return;
            }

            const use_split3 = (rows >= 9);
            if (fused_rw) |rw| {
                const fp: FusedRouterP = .{ .rows = @intCast(rows), .k = 2048, .width = moe.experts, .top = moe.top };
                enc.setPipeline(if (use_split3) self.fused_split3.? else self.fused_split.?);
                bind(enc, x, 0);
                enc.setBuffer(rw.w_router, rw.w_router_off, 1);
                enc.setBuffer(rw.w_shared, rw.w_shared_off, 2);
                bind(enc, logits, 3);
                bind(enc, shared_gate, 4);
                bind(enc, picks, 5);
                bind(enc, w, 6);
                enc.setBuffer(self.route_cnt, cnt_off, 7);
                enc.setBuffer(tiles, 0, 8);
                enc.setBuffer(slots, 0, 9);
                enc.setBytes(std.mem.asBytes(&fp), 10);
                enc.setBuffer(self.indirect, ind_off, 11);
                enc.dispatchGroups(.{ .width = moe.experts + 1, .height = 1 }, .{ .width = 256 });
            } else {
                enc.setPipeline(if (use_split3) self.route_pipes[2] else self.route_pipes[1]);
                inline for (.{ logits, picks, w }, 0..) |t, i| bind(enc, t, i);
                enc.setBuffer(tiles, 0, 3);
                enc.setBuffer(slots, 0, 4);
                enc.setBytes(std.mem.asBytes(&route), 5);
                enc.setBuffer(self.indirect, ind_off, 6);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = if (use_split3) @as(usize, 512) else @as(usize, 256) });
            }
            enc.barrier();

            // Stage 1: concurrent gate+up across nb==1, nb==2..4, and (for rows>=9) nb==5..8.
            enc.setPipeline(self.tfq6_pipes[2]);
            bindGu(enc, layer, x, tiles, 0, slots, self.dot, self.xsc, &p);
            enc.dispatchIndirect(self.indirect, ind_off + 0, .{ .width = 256 });

            enc.setPipeline(self.tfq6_pipes[3]);
            bindGu(enc, layer, x, tiles, tile_half_off, slots, self.dot, self.xsc, &p);
            enc.dispatchIndirect(self.indirect, ind_off + 16, .{ .width = 256 });

            if (use_split3) {
                enc.setPipeline(self.tfq6_pipes[4]);
                bindGu(enc, layer, x, tiles, tile_big_off, slots, self.dot, self.xsc, &p);
                enc.dispatchIndirect(self.indirect, ind_off + 32, .{ .width = 256 });
            }
            enc.barrier();

            // Stage 2: 64-thread K-split reduction, SiLU*up, and Down-projection pre-quantization.
            self.encodeReduce(enc, layer, picks, sxs_off, units, &p);

            // Stage 3: concurrent 512-thread pre-quantized Down across nb==1, nb==2..4, and nb==5..8.
            const dn_off1: usize = if (use_split3) ind_off + 48 else ind_off + 32;
            const dn_off2: usize = if (use_split3) ind_off + 64 else ind_off + 48;
            enc.setPipeline(self.tfq6_pipes[6]);
            bindDown(enc, layer, self.act_q_sxs, sxs_off, tiles, 0, slots, expert_out, shared_out, &p);
            enc.dispatchIndirect(self.indirect, dn_off1, .{ .width = 512 });

            enc.setPipeline(self.tfq6_pipes[7]);
            bindDown(enc, layer, self.act_q_sxs, sxs_off, tiles, tile_half_off, slots, expert_out, shared_out, &p);
            enc.dispatchIndirect(self.indirect, dn_off2, .{ .width = 512 });

            if (use_split3) {
                enc.setPipeline(self.tfq6_pipes[8]);
                bindDown(enc, layer, self.act_q_sxs, sxs_off, tiles, tile_big_off, slots, expert_out, shared_out, &p);
                enc.dispatchIndirect(self.indirect, ind_off + 80, .{ .width = 512 });
            }
            enc.barrier();
        }

        fn encodeReduce(self: *const Self, enc: M.ComputeEncoder, layer: Layer, picks: anytype, sxs_off: usize, units: usize, p: *const Blocks) void {
            enc.setPipeline(self.tfq6_pipes[5]);
            enc.setBuffer(layer.sidecar, layer.scales_offset, 0);
            enc.setBuffer(layer.sidecar, layer.vectors_offset, 1);
            enc.setBuffer(layer.descs, layer.offset(.gate), 2);
            enc.setBuffer(layer.descs, layer.offset(.up), 3);
            enc.setBuffer(layer.descs, layer.offset(.down), 4);
            bind(enc, picks, 5);
            enc.setBuffer(self.dot, 0, 6);
            enc.setBuffer(self.xsc, 0, 7);
            enc.setBuffer(self.act_q_sxs, 0, 8);
            enc.setBuffer(self.act_q_sxs, sxs_off, 9);
            enc.setBytes(std.mem.asBytes(p), 10);
            enc.dispatchGroups(.{ .width = 4, .height = units }, .{ .width = 64 });
            enc.barrier();
        }
    };
}

test "metal_tfq6_mr: scratch geometry and aligned pre-quantized activation offsets" {
    const s1 = try workSizes(1);
    try std.testing.expect(s1.act_q_sxs >= 32 * 1024);
    try std.testing.expectEqual(@as(usize, 9216), actSxsOffset(1));
    const s16 = try workSizes(16);
    try std.testing.expectEqual(@as(usize, 147456), actSxsOffset(16));
    try std.testing.expect(s16.act_q_sxs >= actSxsOffset(16) + max_units * 16);
    try std.testing.expectEqual(@as(usize, 8192), s16.indirect);
    try std.testing.expectEqual(@as(usize, 4096), s16.route_cnt);
    try std.testing.expect((try s16.total()) < 10 * 1024 * 1024);
}
