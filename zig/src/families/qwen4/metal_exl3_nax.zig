//! Metal EXL3 routed experts for Qwen4 MoE (5 fused dispatches/layer, compatible with native MTP drafting).
const std = @import("std");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");
const r1_mod = @import("metal_exl3_nax_r1.zig");
const fused_router_mod = @import("metal_fused_router.zig");
const st = @import("core").safetensors;
const Reader = @import("reader.zig").Reader;
const lru_mod = @import("metal_exl3_lru.zig");

pub const LruStats = lru_mod.LruStats;
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3.metal");
pub const nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3_nax.metal") ++
    @embedFile("../../../kernels/metal/qwen4/moe_exl3_nax_fused.metal");

const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
const ExpertDesc = lru_mod.ExpertDesc;
const align16 = lru_mod.align16;
const defaultCb = lru_mod.defaultCb;
const inspectProj = lru_mod.inspectProj;

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

/// True when `dir` is a Qwen4 MoE EXL3 checkpoint (`model_type == "qwen4_moe"` and `quant_method == "exl3"`).
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp") and !std.mem.eql(u8, tag, "qwen4_moe")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(text);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, text, &p) catch return false;
    defer c.deinit();
    return c.experts > 0 and c.quant.mode == .exl3;
}

/// Scratch bytes needed for EXL3 MoE intermediate rotations, FP32 dot sums, and NAX expert buckets at `rows`.
pub fn scratchBytes(c: *const cfg.Config, rows: usize) !usize {
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const gu_rot = try lru_mod.align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.hidden, 2)));
    const gu_sums = try lru_mod.align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.intermediate, 4)));
    const act_rot = try lru_mod.align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.intermediate, 2)));
    const dn_sums = try lru_mod.align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.hidden, 4)));
    const stage1 = try std.math.add(usize, try std.math.mul(usize, gu_rot, 2), try std.math.mul(usize, gu_sums, 2));
    const b_tiles = try lru_mod.align16Checked(try std.math.mul(usize, pairs, 16));
    const b_idx = try std.math.mul(usize, try lru_mod.align16Checked(try std.math.mul(usize, pairs, 4)), 2);
    const buckets = try std.math.add(usize, try std.math.add(usize, b_tiles, b_idx), 16);
    return try std.math.add(usize, try std.math.add(usize, try std.math.add(usize, act_rot, @max(stage1, dn_sums)), buckets), 256);
}

/// Validates and totals EXL3 expert weight, descriptor, and scratch bytes for admission.
pub fn bytes(reader: *const Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
    return bytesBudgeted(reader, c, rows, 0, p);
}

pub fn bytesBudgeted(reader: *const Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    const sc = try std.math.add(usize, try scratchBytes(c, rows), r1_mod.counterBytes(c));
    return lru_mod.bytesBudgeted(reader, c, sc, cache_bytes, p);
}

pub fn Experts(comptime M: type) type {
    const LruCache = lru_mod.Cache(M);
    return struct {
        const Self = @This();
        pub const Layer = struct { slab: ?M.Buffer, gate: M.Buffer, up: M.Buffer, down: M.Buffer, nax_cb: u8 };
        pub const NaxPipes = r1_mod.NaxPipes(M);
        a: std.mem.Allocator,
        route: M.Pipeline,
        rot_gu_in: M.Pipeline,
        route_rot_gu_r1: M.Pipeline,
        gu_matmul: M.Pipeline,
        swiglu_rot_in: M.Pipeline,
        down_matmul: M.Pipeline,
        rot_out_combine: M.Pipeline,
        nax: ?NaxPipes = null,
        fused_router: ?fused_router_mod.Pipes(M) = null,
        scratch: M.Buffer,
        r1_cnt: M.Buffer,
        max_rows: usize,
        layers: std.ArrayList(Layer) = .empty,
        lru: ?LruCache = null,

        pub fn isStreaming(s: *const Self) bool {
            return s.lru != null;
        }
        pub fn suspendCache(s: *Self, b: anytype) !void {
            if (s.lru) |*c| try c.suspendChunks(b);
        }
        pub fn resumeCache(s: *Self, device: M.Device, b: anytype) !void {
            if (s.lru) |*c| try c.resumeChunks(device, b);
        }
        pub fn stats(s: *const Self) LruStats {
            return if (s.lru) |*c| c.stats() else .{ .resident_all = true };
        }
        pub fn useWeightResources(s: *const Self, enc: M.ComputeEncoder, layer: usize) void {
            if (s.lru) |c| {
                for (c.chunks) |cb| if (cb) |buf| enc.useResource(buf, M.ResourceUsage.read);
            } else if (s.layers.items[layer].slab) |slab| {
                enc.useResource(slab, M.ResourceUsage.read);
            }
        }
        pub fn ensureActive(s: *Self, layer: usize, picks_buf: M.Buffer, picks_off: usize, pairs: usize, num_experts: usize) !void {
            const c = if (s.lru) |*v| v else return;
            const l = s.layers.items[layer];
            try c.ensureActive(layer, l.gate, l.up, l.down, picks_buf, picks_off, pairs, num_experts);
        }

        pub fn load(a: std.mem.Allocator, reader: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            return loadBudgeted(a, reader, g, rows, 0, p);
        }

        pub fn loadBudgeted(a: std.mem.Allocator, reader: *Reader, g: anytype, rows: usize, cache_bytes: u64, p: *cfg.Problem) !Self {
            try moe_quant.geometry(g.c);
            const device = g.backend.device;
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const elib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer elib.deinit();
            const route = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot_gu_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot_gu_in.deinit();
            const route_rot_gu_r1 = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_route_rot_gu_r1", false);
            errdefer route_rot_gu_r1.deinit();
            const gu_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_gu_matmul", false);
            errdefer gu_matmul.deinit();
            const swiglu_rot_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer swiglu_rot_in.deinit();
            const down_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_down_matmul", false);
            errdefer down_matmul.deinit();
            const rot_out_combine = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer rot_out_combine.deinit();
            if (route.maxThreads() < 32 or rot_gu_in.maxThreads() < 128 or swiglu_rot_in.maxThreads() < 128 or gu_matmul.simdWidth() != 32 or gu_matmul.maxThreads() < 256 or down_matmul.maxThreads() < 128 or rot_out_combine.maxThreads() < 256) return error.Qwen4RouteThreadLimit;
            const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4");
            const scratch_opts = if (comptime @hasDecl(@TypeOf(g.backend.*), "privateScratchOptions")) g.backend.privateScratchOptions() else M.ResourceOptions.private;
            const sc_bytes = try scratchBytes(g.c, rows);
            const scratch = try device.buffer(sc_bytes, scratch_opts);
            errdefer g.backend.release(scratch);
            const zeros = try a.alloc(u8, r1_mod.counterBytes(g.c));
            defer a.free(zeros);
            @memset(zeros, 0);
            const r1_cnt = try g.backend.upload(zeros);
            errdefer g.backend.release(r1_cnt);

            const int8_moe = if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) g.int8_prefill.wantsMoe() else false;
            const metal4 = if (has_m4) g.backend.metal4_kernels or int8_moe else false;
            var nax = NaxPipes.load(device, nax_source, metal4);
            errdefer if (nax) |*n| n.deinit();
            var out: Self = .{
                .a = a,
                .route = route,
                .rot_gu_in = rot_gu_in,
                .route_rot_gu_r1 = route_rot_gu_r1,
                .gu_matmul = gu_matmul,
                .swiglu_rot_in = swiglu_rot_in,
                .down_matmul = down_matmul,
                .rot_out_combine = rot_out_combine,
                .nax = nax,
                .fused_router = if (try fused_router_mod.requested()) try fused_router_mod.Pipes(M).load(device) else null,
                .scratch = scratch,
                .r1_cnt = r1_cnt,
                .max_rows = rows,
            };
            errdefer if (out.fused_router) |*fr| fr.deinit();
            errdefer out.dropLayers(g.backend);
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            const pre = reader.namespace.prefix();
            const layout = try lru_mod.measureLayout(reader, g.c, p);
            if (lru_mod.usesStreaming(layout.weight_bytes, cache_bytes)) {
                out.lru = try LruCache.init(a, reader, g, layout, cache_bytes, &out.layers, p);
                return out;
            }
            const dg = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(dg);
            const du = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(du);
            const dd = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(dd);
            const tmp_read: []u8 = if (reader.lazy) try a.alloc(u8, @max(layout.max_proj_bytes, 16)) else &.{};
            defer if (reader.lazy) a.free(tmp_read);

            for (0..g.c.layers) |l| {
                var slab_bytes: usize = 0;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    for ([_]struct { []const u8, usize, usize }{ .{ "gate_proj", g.c.hidden, g.c.intermediate }, .{ "up_proj", g.c.hidden, g.c.intermediate }, .{ "down_proj", g.c.intermediate, g.c.hidden } }) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], defaultCb(g.c), p);
                        slab_bytes += align16(info.trellis.end - info.trellis.begin) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
                    }
                }
                const host_slab = try a.alloc(u8, align16(slab_bytes));
                defer a.free(host_slab);
                @memset(host_slab, 0);
                var off: usize = 0;
                var nax_cb: u8 = 0;
                var nax_ok = g.c.experts <= 512;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    var tbuf: [256]u8 = undefined;
                    const targets = [_]struct { []const u8, usize, usize, *ExpertDesc }{
                        .{ "gate_proj", g.c.hidden, g.c.intermediate, &dg[e] },
                        .{ "up_proj", g.c.hidden, g.c.intermediate, &du[e] },
                        .{ "down_proj", g.c.intermediate, g.c.hidden, &dd[e] },
                    };
                    for (targets) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], defaultCb(g.c), p);
                        const tt_name = try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{s});
                        const tt_bytes: []const u8 = if (reader.lazy) blk_t: {
                            const loc = try reader.locate(tt_name);
                            try loc.readInto(0, tmp_read[0..loc.len]);
                            break :blk_t tmp_read[0..loc.len];
                        } else (try reader.get(tt_name)).bytes;
                        const toff = off;
                        const k_tiles: usize = spec[1] / 16;
                        const n_tiles: usize = spec[2] / 16;
                        const tile_b: usize = @intCast(info.tile_n_stride);
                        const pair_repack = (n_tiles & 1) == 0;
                        if (pair_repack) {
                            const pair_b = tile_b * 2;
                            const n_pairs = n_tiles / 2;
                            const src_ks = n_tiles * tile_b;
                            const dst_ns = k_tiles * pair_b;
                            for (0..n_pairs) |np| {
                                const dst_col = toff + np * dst_ns;
                                const src_col = np * pair_b;
                                for (0..k_tiles) |kt| {
                                    @memcpy(host_slab[dst_col + kt * pair_b ..][0..pair_b], tt_bytes[kt * src_ks + src_col ..][0..pair_b]);
                                }
                            }
                        } else {
                            @memcpy(host_slab[toff..][0..tt_bytes.len], tt_bytes);
                        }
                        off = align16(toff + tt_bytes.len);
                        const su_name = try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.su_name });
                        const uoff = off;
                        if (reader.lazy) {
                            const loc = try reader.locate(su_name);
                            try loc.readInto(0, host_slab[uoff..][0..loc.len]);
                            off = align16(uoff + loc.len);
                        } else {
                            const tu = try reader.get(su_name);
                            @memcpy(host_slab[uoff..][0..tu.bytes.len], tu.bytes);
                            off = align16(uoff + tu.bytes.len);
                        }
                        const sv_name = try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.sv_name });
                        const voff = off;
                        if (reader.lazy) {
                            const loc = try reader.locate(sv_name);
                            try loc.readInto(0, host_slab[voff..][0..loc.len]);
                            off = align16(voff + loc.len);
                        } else {
                            const tv = try reader.get(sv_name);
                            @memcpy(host_slab[voff..][0..tv.bytes.len], tv.bytes);
                            off = align16(voff + tv.bytes.len);
                        }
                        const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                            @intCast(info.codebook)
                        else if (pair_repack and info.halves == 16 and info.codebook == 2)
                            3
                        else if (pair_repack and info.halves == 5 and info.codebook == 2)
                            4
                        else
                            0;
                        if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;
                        spec[3].* = .{ .trellis = toff, .su = uoff, .sv = voff, .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride, .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride, .halves = info.halves, .codebook = info.codebook, .su_signs = info.su_signs, .sv_signs = info.sv_signs, .reserved = @intFromBool(pair_repack) };
                    }
                }
                const slab = try g.backend.upload(host_slab);
                errdefer g.backend.release(slab);
                const base = slab.gpuAddress();
                for (0..g.c.experts) |e| inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
                    d.trellis += base;
                    d.su += base;
                    d.sv += base;
                };
                const gb = try g.backend.upload(std.mem.sliceAsBytes(dg));
                errdefer g.backend.release(gb);
                const ub = try g.backend.upload(std.mem.sliceAsBytes(du));
                errdefer g.backend.release(ub);
                const db = try g.backend.upload(std.mem.sliceAsBytes(dd));
                out.layers.appendAssumeCapacity(.{ .slab = slab, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 });
            }
            return out;
        }

        fn dropLayers(s: *Self, b: anytype) void {
            for (s.layers.items) |l| {
                inline for (.{ l.down, l.up, l.gate }) |buf| b.release(buf);
                if (l.slab) |slab| b.release(slab);
            }
            s.layers.deinit(s.a);
            if (s.lru) |*c| {
                c.deinit(s.a, b);
                s.lru = null;
            }
        }
        pub fn deinit(s: *Self, b: anytype) void {
            s.dropLayers(b);
            b.release(s.r1_cnt);
            b.release(s.scratch);
            if (s.fused_router) |*fr| fr.deinit();
            if (s.nax) |*n| n.deinit();
            inline for (.{ s.rot_out_combine, s.down_matmul, s.swiglu_rot_in, s.gu_matmul, s.route_rot_gu_r1, s.rot_gu_in, s.route }) |pipe| pipe.deinit();
        }

        const Offsets = struct { act: usize, xrg: usize, xru: usize, sg: usize, su: usize, sd: usize, buckets: usize, bpairs: usize, p2s: usize, bcount: usize };

        fn scratchOffsets(pairs: usize, hidden: usize, inter: usize) Offsets {
            const act_bytes = align16(pairs * inter * 2);
            const xrg = act_bytes;
            const xru = xrg + align16(pairs * hidden * 2);
            const sg = xru + align16(pairs * hidden * 2);
            const su = sg + align16(pairs * inter * 4);
            const stage1 = align16(pairs * hidden * 2) * 2 + align16(pairs * inter * 4) * 2;
            const stage2 = align16(pairs * hidden * 4);
            const buckets = act_bytes + @max(stage1, stage2);
            const bpairs = buckets + align16(pairs * 16);
            const p2s = bpairs + align16(pairs * 4);
            return .{ .act = 0, .xrg = xrg, .xru = xru, .sg = sg, .su = su, .sd = act_bytes, .buckets = buckets, .bpairs = bpairs, .p2s = p2s, .bcount = p2s + align16(pairs * 4) };
        }

        fn usesSorted(s: *const Self, layer: usize, rows: usize) bool {
            return s.nax != null and s.layers.items[layer].nax_cb != 0 and rows >= 32;
        }
        pub fn canFusedRouter(s: *const Self, g: anytype, rows: usize, x_off: usize, rw_off: usize, srw_off: usize) bool {
            return s.fused_router != null and fused_router_mod.canHandle(rows, g.c.hidden, g.c.experts, g.c.top_k, true, x_off, rw_off, srw_off);
        }
        pub fn encodeFusedRouterTopk(s: *const Self, enc: M.ComputeEncoder, g: anytype, x: anytype, router_w: anytype, shared_router_w: anytype, picks: anytype, weights: anytype, shared_gate: anytype, with_barrier: bool) void {
            const p = fused_router_mod.plan(x.rows, g.c.hidden, g.c.experts, g.c.top_k, true, x.offset, 0, 0) catch unreachable;
            s.fused_router.?.encode(enc, p, x.buffer, x.offset, router_w.weight, 0, shared_router_w.weight, 0, picks.buffer, picks.offset, weights.buffer, weights.offset, shared_gate.buffer, shared_gate.offset, with_barrier);
        }
        fn usesInt8Moe(s: *const Self, g: anytype, layer: usize, rows: usize) bool {
            if (s.nax == null) return false;
            if (comptime !@hasField(@TypeOf(g.*), "int8_prefill")) return false;
            if (g.int8_prefill.exl3) |*k| return k.canMoe(rows, g.c.hidden, g.c.intermediate, s.layers.items[layer].nax_cb);
            return false;
        }
        pub fn canRouteBucket(s: *const Self, g: anytype, layer: usize, rows: usize) bool {
            return s.nax != null and s.layers.items[layer].nax_cb != 0 and rows > 1 and rows <= 64 and g.c.experts <= 256 and g.c.top_k > 0 and g.c.top_k <= 8 and rows * g.c.top_k <= 512 and g.c.experts >= g.c.top_k;
        }

        pub fn encodeRouteRotGuR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const pairs = g.c.top_k;
            const off = scratchOffsets(pairs, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            const args: Args = .{ .rows = 1, .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = 1 };
            s.useWeightResources(enc, layer);
            enc.setPipeline(s.route_rot_gu_r1);
            inline for (.{ .{ logits.buffer, logits.offset }, .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.xrg }, .{ s.scratch, off.xru } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 8);
            enc.dispatchGroups(.{ .width = g.c.hidden / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRouteBucket(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const off = scratchOffsets(rows * g.c.top_k, g.c.hidden, g.c.intermediate);
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .use_buckets = 1 };
            enc.setPipeline(s.nax.?.route_bucket);
            inline for (.{ .{ logits.buffer, logits.offset }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.p2s } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 7);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRotGuIn(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const pairs = x.rows * g.c.top_k;
            const off = scratchOffsets(pairs, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            s.useWeightResources(enc, layer);
            if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) if (s.usesInt8Moe(g, layer, x.rows)) {
                g.int8_prefill.exl3.?.encodeMoeRotGu(enc, x.buffer, x.offset, l.gate, l.up, picks.buffer, picks.offset, s.scratch, off.bpairs, off.xrg, off.xru, x.rows, g.c.hidden, g.c.experts, g.c.top_k, g.c.intermediate, with_barrier);
                return;
            };
            const sorted = s.usesSorted(layer, x.rows);
            const args: Args = .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = if (sorted) 3 else 1 };
            enc.setPipeline(s.rot_gu_in);
            inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.xrg }, .{ s.scratch, off.xru } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.setBuffer(s.scratch, off.bpairs, 7);
            enc.dispatchGroups(.{ .width = (g.c.hidden + 511) / 512, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRouteAndPreMatmul(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype) void {
            if (x.rows == 1 and g.c.experts <= 256) {
                s.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, true);
                return;
            }
            if (s.canRouteBucket(g, layer, x.rows)) {
                s.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, true);
                if (!s.canGuFused(g, layer, x.rows)) s.encodeRotGuIn(enc, g, layer, x, picks, true);
                return;
            }
            s.encodeRoute(enc, g, x.rows, logits, picks, weights, true);
            s.encodePreMatmul(enc, g, layer, x, picks, true);
        }

        pub fn encodeRoute(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = 1 };
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }
        pub fn canGuFused(s: *const Self, g: anytype, layer: usize, rows: usize) bool {
            return !s.usesInt8Moe(g, layer, rows) and rows >= 32 and s.nax != null and s.nax.?.gu_fused != null and s.layers.items[layer].nax_cb != 0;
        }
        pub fn encodePreMatmul(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const rows = x.rows;
            const off = scratchOffsets(rows * g.c.top_k, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            const fused = s.canGuFused(g, layer, rows);
            if (s.nax) |nax| if (l.nax_cb != 0 and rows > 1) {
                const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .use_buckets = 1 };
                enc.setPipeline(nax.bucket);
                inline for (.{ .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.p2s } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                if (rows >= 32 and !fused) enc.barrier();
            };
            if (!fused) s.encodeRotGuIn(enc, g, layer, x, picks, false);
            if (with_barrier) enc.barrier();
        }
        pub fn encodeGu(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const rows, const hidden, const inter = .{ x.rows, g.c.hidden, g.c.intermediate };
            const pairs = rows * g.c.top_k;
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) if (s.usesInt8Moe(g, layer, rows)) {
                s.useWeightResources(enc, layer);
                g.int8_prefill.exl3.?.encodeMoeGu(enc, l.nax_cb, l.gate, l.up, s.scratch, off.xrg, off.xru, off.buckets, off.bcount, off.sg, off.su, rows, hidden, g.c.experts, g.c.top_k, inter, with_barrier);
                return;
            };
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = 1 };
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(rows > 1) };
            if (s.nax != null and l.nax_cb != 0) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                if (mi >= 3) if (s.nax.?.gu_fused) |gf| {
                    s.useWeightResources(enc, layer);
                    enc.setPipeline(gf[@as(usize, l.nax_cb - 1)][mi - 3]);
                    inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                    enc.setBytes(std.mem.asBytes(&nargs), 8);
                    const bmax: usize = if (mi == 4) 64 else 32;
                    enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = @min(pairs, g.c.experts + pairs / bmax), .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
                    if (with_barrier) enc.barrier();
                    return;
                };
                enc.setPipeline(s.nax.?.gu[@as(usize, l.nax_cb - 1)][mi]);
                inline for (.{ .{ s.scratch, off.xrg }, .{ s.scratch, off.xru }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 10);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = @min(pairs, g.c.experts + pairs / bmax), .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(s.gu_matmul);
                inline for (.{ .{ s.scratch, off.xrg }, .{ s.scratch, off.xru }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&args), 7);
                enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            if (with_barrier) enc.barrier();
        }
        pub fn encodeSwigluRot(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, picks: anytype, with_barrier: bool) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) if (s.usesInt8Moe(g, layer, rows)) {
                g.int8_prefill.exl3.?.encodeMoeSwiglu(enc, l.gate, l.up, l.down, picks.buffer, picks.offset, s.scratch, off.sg, off.su, off.bpairs, off.act, rows, hidden, g.c.experts, g.c.top_k, inter, with_barrier);
                return;
            };
            const sorted = s.usesSorted(layer, rows);
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = if (sorted) 3 else 1 };
            enc.setPipeline(s.swiglu_rot_in);
            inline for (.{ .{ s.scratch, off.sg }, .{ s.scratch, off.su }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.act } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.setBuffer(s.scratch, off.bpairs, 8);
            const wg_w: usize = if (rows == 1) (inter + 127) / 128 else (inter + 511) / 512;
            enc.dispatchGroups(.{ .width = wg_w, .height = pairs, .depth = 1 }, .{ .width = if (rows == 1) 32 else 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDown(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, picks: anytype, with_barrier: bool) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            if (comptime @hasField(@TypeOf(g.*), "int8_prefill")) if (s.usesInt8Moe(g, layer, rows)) {
                s.useWeightResources(enc, layer);
                g.int8_prefill.exl3.?.encodeMoeDown(enc, l.nax_cb, l.down, s.scratch, off.act, off.buckets, off.bcount, off.sd, rows, hidden, g.c.experts, g.c.top_k, inter, with_barrier);
                return;
            };
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = 1 };
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(rows > 1) };
            if (s.nax != null and l.nax_cb != 0) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                enc.setPipeline(s.nax.?.down[@as(usize, l.nax_cb - 1)][mi]);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 7);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    const max_b = @min(pairs, g.c.experts + pairs / bmax);
                    enc.dispatchGroups(.{ .width = (hidden + 127) / 128, .height = max_b, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(s.down_matmul);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            if (with_barrier) enc.barrier();
        }

        pub fn encodeCombine(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) void {
            s.encodeCombineMode(enc, g, layer, rows, shared_gate, shared, picks, weights, y, true);
        }

        pub fn encodeCombineMode(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype, with_shared: bool) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            const sorted = s.usesSorted(layer, rows);
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = (if (sorted) @as(u32, 2) else 0) | @intFromBool(with_shared) };
            enc.setPipeline(s.rot_out_combine);
            inline for (.{ .{ s.scratch, off.sd }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ shared.buffer, shared.offset }, .{ shared_gate.buffer, shared_gate.offset }, .{ y.buffer, y.offset } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.setBuffer(s.scratch, off.p2s, 8);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn canFusedR1(s: *const Self, g: anytype, layer: usize, rows: usize) bool {
            const r1 = if (s.nax) |nax| nax.r1_fused orelse return false else return false;
            const cb = s.layers.items[layer].nax_cb;
            return rows == 1 and cb != 0 and cb <= r1.gu_swiglu.len and g.c.top_k > 0 and g.c.top_k <= 16 and g.c.hidden >= 128 and g.c.hidden % 128 == 0 and g.c.intermediate >= 128 and g.c.intermediate % 128 == 0;
        }
        pub fn encodeGuSwigluR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, picks: anytype, with_barrier: bool) void {
            const l = s.layers.items[layer];
            s.useWeightResources(enc, layer);
            r1_mod.encodeGuSwiglu(M, s.nax.?.r1_fused.?.gu_swiglu[@as(usize, l.nax_cb - 1)], enc, g.c, l, s.scratch, scratchOffsets(g.c.top_k, g.c.hidden, g.c.intermediate), s.r1_cnt, picks, with_barrier);
        }
        pub fn encodeDownCombR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype, with_shared: bool) void {
            const l = s.layers.items[layer];
            s.useWeightResources(enc, layer);
            r1_mod.encodeDownComb(M, s.nax.?.r1_fused.?.down_comb[@as(usize, l.nax_cb - 1)], enc, g.c, l, s.scratch, scratchOffsets(g.c.top_k, g.c.hidden, g.c.intermediate), s.r1_cnt, shared_gate, shared, picks, weights, y, with_shared);
        }
        pub fn encodeMatmulsAndCombine(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) void {
            if (s.canFusedR1(g, layer, x.rows)) {
                s.encodeGuSwigluR1(enc, g, layer, picks, true);
                s.encodeDownCombR1(enc, g, layer, shared_gate, shared, picks, weights, y, true);
                return;
            }
            s.encodeGu(enc, g, layer, x, picks, true);
            s.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
            s.encodeDown(enc, g, layer, x.rows, picks, true);
            s.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, _: anytype, _: anytype, y: anytype) !void {
            if (layer >= s.layers.items.len or x.rows == 0 or x.rows > s.max_rows) return error.Qwen4RouterShape;
            _ = try checked(x, x.rows, g.c.hidden, .bf16);
            _ = try checked(logits, x.rows, g.c.experts, .bf16);
            _ = try checked(picks, x.rows, g.c.top_k, .i32);
            _ = try checked(weights, x.rows, g.c.top_k, .bf16);
            if (s.isStreaming()) {
                const cmd = g.backend.commands orelse return error.Qwen4RoutedLayer;
                const enc0 = try cmd.encoder();
                const did_bucket = s.canRouteBucket(g, layer, x.rows);
                if (did_bucket) s.encodeRouteBucket(enc0, g, x.rows, logits, picks, weights, true) else s.encodeRoute(enc0, g, x.rows, logits, picks, weights, true);
                const route_cb = (cmd.active orelse return error.Qwen4RoutedLayer).retain();
                defer route_cb.release();
                try g.flush();
                try cmd.waitOnly(route_cb);
                try s.ensureActive(layer, picks.buffer, picks.offset, x.rows * g.c.top_k, g.c.experts);
                const enc2 = try cmd.encoder();
                s.useWeightResources(enc2, layer);
                if (did_bucket) {
                    if (!s.canGuFused(g, layer, x.rows)) s.encodeRotGuIn(enc2, g, layer, x, picks, true);
                } else s.encodePreMatmul(enc2, g, layer, x, picks, true);
                s.encodeMatmulsAndCombine(enc2, g, layer, x, shared_gate, shared, picks, weights, y);
                return;
            }
            const enc = try g.backend.commands.?.encoder();
            s.encodeRouteAndPreMatmul(enc, g, layer, x, logits, picks, weights);
            s.encodeMatmulsAndCombine(enc, g, layer, x, shared_gate, shared, picks, weights, y);
        }
    };
}
