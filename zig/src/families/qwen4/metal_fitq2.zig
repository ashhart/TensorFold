//! FITQ 2.0 Metal Qwen4 weight uploader, dense projections, and routed MoE execution.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const Reader = @import("reader.zig").Reader;
const routing = @import("metal_experts.zig");
const v2r = @import("metal_fitq2_reader.zig");
const nax_mod = @import("metal_fitq2_nax.zig");

pub const openReader = v2r.openReader;
pub const measureSizing = v2r.measureSizing;
pub const Sizing = v2r.Sizing;

const kernel_source = @embedFile("../../../kernels/metal/core/fitq2_kernels.metal");

pub fn Weights(comptime M: type) type {
    const plan = M.fitq2_plan;
    const NaxEngine = if (@hasDecl(M, "Pipeline")) nax_mod.Engine(M) else void;
    comptime {
        if (@sizeOf(plan.Desc) != v2r.desc_size) @compileError("fitq2_plan.Desc ABI size mismatch");
    }
    return struct {
        const Self = @This();
        const M3Pipes = struct {
            dequant: M.Pipeline,
            rot_in: M.Pipeline,
            dense: M.Pipeline,
            moe: M.Pipeline,
            moe_gu_swiglu: M.Pipeline,
            moe_mix: M.Pipeline,
            fn deinit(p: *M3Pipes) void {
                p.moe_mix.deinit();
                p.moe_gu_swiglu.deinit();
                p.moe.deinit();
                p.dense.deinit();
                p.rot_in.deinit();
                p.dequant.deinit();
            }
        };
        const DenseMeta = struct {
            desc_inline: plan.Desc,
            desc_prerot: plan.Desc,
            n: u32,
            k: u32,
            rot_in: u32,
            sign_in_off: u64,
        };
        const LayerInfo = struct {
            buf: M.Buffer,
            fused_gu: bool,
            gu_rot_in: u32,
            gu_rot_out: u32,
            gu_sign_in_off: u64,
            down_rot_out: u32,
        };

        a: std.mem.Allocator,
        nax: if (NaxEngine != void) ?NaxEngine else ?void = null,
        m3: ?M3Pipes = null,
        route_pipe: ?M.Pipeline = null,
        dense_buf: ?M.Buffer = null,
        dense_descs: ?M.Buffer = null,
        dense_names: std.StringHashMapUnmanaged(u32) = .empty,
        dense_meta: []DenseMeta = &.{},
        layers: []LayerInfo = &.{},
        scratch: ?M.Buffer = null,
        max_rows: usize,
        x_rot_off: usize = 0,
        x_rot_bytes: usize = 0,
        acts_off: usize = 0,
        down_off: usize = 0,
        gate_off: usize = 0,
        up_off: usize = 0,

        pub fn bytes(a: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize) !usize {
            const base = (try measureSizing(a, r, c, rows)).total;
            const extra = nax_mod.extraBudgetBytes(a, r, c, rows) catch 0;
            return try std.math.add(usize, base, extra);
        }

        fn putAligned(dst: []u8, pos: *usize, src: []const u8) !u64 {
            const off = try v2r.alignUp(pos.*);
            @memcpy(dst[off..][0..src.len], src);
            pos.* = off + src.len;
            return @intCast(off);
        }

        fn buildDesc(index: fq.Index, a: std.mem.Allocator, seen: *std.StringHashMapUnmanaged(u64), dst: []u8, pos: *usize, r: *const fq.Record, flags: u32) !plan.Desc {
            const payload_off = try putAligned(dst, pos, v2r.rawPayload(r));
            const s_row_off = try putAligned(dst, pos, r.parts.s_row);
            const sign_out_off: u64 = if (r.rot_out > 1) try putAligned(dst, pos, r.parts.out_signs) else 0;
            const sign_in_off: u64 = if (r.rot_in > 1) blk: {
                const sname = r.sign_in.?;
                if (seen.get(sname)) |existing| break :blk existing;
                const sr = index.find(sname) orelse return error.FitqMissingPart;
                const off = try putAligned(dst, pos, sr.parts.bits);
                try seen.put(a, sname, off);
                break :blk off;
            } else 0;
            const desc: plan.Desc = .{
                .payload_off = payload_off,
                .s_row_off = s_row_off,
                .sign_in_off = sign_in_off,
                .sign_out_off = sign_out_off,
                .n = @intCast(r.shape[0]),
                .k = @intCast(r.shape[1]),
                .code = try v2r.codeIndex(r),
                .rot_in = @intCast(r.rot_in),
                .rot_out = @intCast(r.rot_out),
                .unit = if (r.kind == .plain8) 1.0 else r.unit32(),
                .flags = flags,
                .pad = 0,
            };
            _ = try plan.validateDesc(desc, dst.len);
            return desc;
        }

        fn loadLayer(a: std.mem.Allocator, index: fq.Index, pre: []const u8, c: *const cfg.Config, device: M.Device, layer: usize, max_rows: usize) !LayerInfo {
            const e_cnt = c.experts;
            const desc_bytes = try std.math.mul(usize, try std.math.mul(usize, 3, e_cnt), v2r.desc_size);
            var size_signs: std.StringHashMapUnmanaged(void) = .empty;
            defer size_signs.deinit(a);
            var total_pos = try v2r.alignUp(desc_bytes);
            var gu_rot_in: usize = 0;
            var gu_rot_out: usize = 0;
            var gu_sign: ?[]const u8 = null;
            var fused = true;
            var down_rot_out: usize = 0;
            const recs = try a.alloc(*const fq.Record, 3 * e_cnt);
            defer a.free(recs);
            for (0..e_cnt) |id| {
                const g = try v2r.findExpert(index, pre, layer, id, "gate_proj", "gate");
                const u = try v2r.findExpert(index, pre, layer, id, "up_proj", "up");
                const d = try v2r.findExpert(index, pre, layer, id, "down_proj", "down");
                try v2r.validateRecordV2(index, g, c.intermediate, c.hidden);
                try v2r.validateRecordV2(index, u, c.intermediate, c.hidden);
                try v2r.validateRecordV2(index, d, c.hidden, c.intermediate);
                if (id == 0) {
                    gu_rot_in = g.rot_in;
                    gu_rot_out = g.rot_out;
                    gu_sign = g.sign_in;
                    down_rot_out = d.rot_out;
                }
                if (g.rot_in != gu_rot_in or u.rot_in != gu_rot_in or g.rot_out != gu_rot_out or u.rot_out != gu_rot_out or
                    !v2r.sameOptStr(g.sign_in, gu_sign) or !v2r.sameOptStr(u.sign_in, gu_sign))
                    fused = false;
                if (g.rot_out != gu_rot_out or u.rot_out != gu_rot_out or d.rot_out != down_rot_out) return error.MixedGeometry;
                recs[id] = g;
                recs[e_cnt + id] = u;
                recs[2 * e_cnt + id] = d;
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, g);
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, u);
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, d);
            }
            const buf_size = try v2r.alignUp(total_pos);
            const buf = try device.buffer(buf_size, M.ResourceOptions.shared);
            errdefer buf.deinit();
            const raw = buf.contents()[0..buf_size];
            @memset(raw, 0);
            const descs = buf.slice(plan.Desc, 3 * e_cnt);
            var seen: std.StringHashMapUnmanaged(u64) = .empty;
            defer seen.deinit(a);
            var pos = try v2r.alignUp(desc_bytes);
            const gu_flags: u32 = if (fused) plan.flag_input_rotated else 0;
            for (0..e_cnt) |id| {
                descs[id] = try buildDesc(index, a, &seen, raw, &pos, recs[id], gu_flags);
                descs[e_cnt + id] = try buildDesc(index, a, &seen, raw, &pos, recs[e_cnt + id], gu_flags);
                descs[2 * e_cnt + id] = try buildDesc(index, a, &seen, raw, &pos, recs[2 * e_cnt + id], plan.flag_slot_input);
            }
            const mr: u32 = @intCast(@max(max_rows, 1));
            const slots = try std.math.mul(u64, mr, c.top_k);
            const route_b = slots * @sizeOf(u32);
            const act_b = slots * c.intermediate * @sizeOf(u16);
            const dn_b = slots * c.hidden * @sizeOf(u16);
            if (fused) {
                const x_b = @as(u64, mr) * c.hidden * @sizeOf(f32);
                _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = 0, .desc_stride = 1, .up_desc_base = @intCast(e_cnt), .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) }, buf_size, x_b, act_b, route_b, null, true);
            } else {
                const x_b = @as(u64, mr) * c.hidden * @sizeOf(u16);
                inline for (.{ 0, e_cnt }) |base| {
                    _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = @intCast(base), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) }, buf_size, x_b, act_b, route_b, null, false);
                }
            }
            _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = @intCast(2 * e_cnt), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.intermediate), .y_stride = @intCast(c.hidden) }, buf_size, act_b, dn_b, route_b, null, false);
            return .{
                .buf = buf,
                .fused_gu = fused,
                .gu_rot_in = @intCast(gu_rot_in),
                .gu_rot_out = @intCast(gu_rot_out),
                .gu_sign_in_off = if (fused and gu_rot_in > 1) seen.get(gu_sign.?).? else 0,
                .down_rot_out = @intCast(down_rot_out),
            };
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, _: *cfg.Problem) !Self {
            const c = g.c;
            const device = g.backend.device;
            const index = r.checkpoint.fitq orelse return error.MissingFitq;
            const sz = try measureSizing(a, r, c, rows);
            if (comptime NaxEngine != void) {
                if (NaxEngine.load(a, r, g, rows)) |nax_val| {
                    var nax = nax_val;
                    var all_ok = nax.dense_map.count() == sz.dense_count;
                    for (nax.layers) |l| all_ok = all_ok and l.fused_gu and l.rot_128;
                    if (all_ok) {
                        std.log.info("qwen4 metal: FITQ 2.0 Metal 4 NAX active (dense={d}, layers={d}, max_rows={d})", .{ sz.dense_count, nax.layers.len, nax.max_rows });
                        return .{ .a = a, .nax = nax, .max_rows = @max(rows, 1) };
                    }
                    nax.deinit();
                }
            }
            const lib = try M.Library.fromSource(device, kernel_source, .{ .language = M.types.languageVersion(3, 2), .math_functions = .precise });
            defer lib.deinit();
            var pipes: [plan.entries.len]M.Pipeline = undefined;
            var p_ready: usize = 0;
            errdefer for (pipes[0..p_ready]) |pipe| pipe.deinit();
            for (plan.entries, 0..) |entry, i| {
                pipes[i] = try M.Pipeline.init(device, lib, entry.symbol, false);
                p_ready += 1;
                if (pipes[i].maxThreads() < plan.threads) return error.Qwen4RouteThreadLimit;
            }
            var route_pipe: ?M.Pipeline = null;
            errdefer if (route_pipe) |rp| rp.deinit();
            if (c.experts > 0) {
                const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
                defer rlib.deinit();
                const rp = try M.Pipeline.init(device, rlib, "q4_route", false);
                if (rp.maxThreads() < routing.dispatch.routeThreads().width) {
                    rp.deinit();
                    return error.Qwen4RouteThreadLimit;
                }
                route_pipe = rp;
            }
            const dense_buf = try device.buffer(sz.dense_buf, M.ResourceOptions.shared);
            errdefer dense_buf.deinit();
            @memset(dense_buf.contents()[0..sz.dense_buf], 0);
            const dense_descs = try device.buffer(sz.dense_descs, M.ResourceOptions.shared);
            errdefer dense_descs.deinit();
            @memset(dense_descs.contents()[0..sz.dense_descs], 0);
            const scratch = try g.backend.allocate(sz.scratch_bytes);
            errdefer scratch.deinit();

            var dense_names: std.StringHashMapUnmanaged(u32) = .empty;
            errdefer dense_names.deinit(a);
            const dense_meta = try a.alloc(DenseMeta, sz.dense_count);
            errdefer a.free(dense_meta);
            var seen_signs: std.StringHashMapUnmanaged(u64) = .empty;
            defer seen_signs.deinit(a);
            const desc_slice: []plan.Desc = if (sz.dense_count > 0) dense_descs.slice(plan.Desc, 2 * sz.dense_count) else &.{};
            const dense_raw = dense_buf.contents()[0..sz.dense_buf];
            var dense_pos: usize = 0;
            var di: u32 = 0;
            for (index.records) |*rec| {
                if (!v2r.isCoded(rec) or v2r.isExpertName(rec.name) or v2r.isUnreadName(rec.name)) continue;
                const d_in = try buildDesc(index, a, &seen_signs, dense_raw, &dense_pos, rec, 0);
                var d_pre = d_in;
                d_pre.flags = plan.flag_input_rotated;
                _ = try plan.validateDesc(d_pre, dense_raw.len);
                desc_slice[2 * di] = d_in;
                desc_slice[2 * di + 1] = d_pre;
                dense_meta[di] = .{ .desc_inline = d_in, .desc_prerot = d_pre, .n = d_in.n, .k = d_in.k, .rot_in = d_in.rot_in, .sign_in_off = d_in.sign_in_off };
                try dense_names.put(a, rec.name, di);
                di += 1;
            }
            const layers: []LayerInfo = if (c.experts > 0) try a.alloc(LayerInfo, c.layers) else &.{};
            errdefer if (layers.len > 0) a.free(layers);
            var l_ready: usize = 0;
            errdefer for (layers[0..l_ready]) |l| l.buf.deinit();
            for (layers, 0..) |*l, i| {
                l.* = try loadLayer(a, index, r.namespace.prefix(), c, device, i, @max(rows, 1));
                l_ready += 1;
            }
            return .{
                .a = a,
                .m3 = .{
                    .dequant = pipes[0],
                    .rot_in = pipes[1],
                    .dense = pipes[2],
                    .moe = pipes[3],
                    .moe_gu_swiglu = pipes[4],
                    .moe_mix = pipes[5],
                },
                .route_pipe = route_pipe,
                .dense_buf = dense_buf,
                .dense_descs = dense_descs,
                .dense_names = dense_names,
                .dense_meta = dense_meta,
                .layers = layers,
                .scratch = scratch,
                .max_rows = @max(rows, 1),
                .x_rot_off = sz.x_rot_off,
                .x_rot_bytes = sz.x_rot_bytes,
                .acts_off = sz.acts_off,
                .down_off = sz.down_off,
                .gate_off = sz.gate_off,
                .up_off = sz.up_off,
            };
        }

        pub fn deinit(s: *Self) void {
            if (comptime NaxEngine != void) if (s.nax) |*n| n.deinit();
            for (s.layers) |l| l.buf.deinit();
            if (s.layers.len > 0) s.a.free(s.layers);
            if (s.dense_meta.len > 0) s.a.free(s.dense_meta);
            s.dense_names.deinit(s.a);
            if (s.scratch) |sc| sc.deinit();
            if (s.dense_descs) |dd| dd.deinit();
            if (s.dense_buf) |db| db.deinit();
            if (s.route_pipe) |rp| rp.deinit();
            if (s.m3) |*p| p.deinit();
        }

        pub fn project(s: *Self, g: anytype, w: anytype, x: anytype, y: anytype) !void {
            const name = w.fitq_name orelse return error.MissingTensor;
            if (comptime NaxEngine != void) if (s.nax) |*nax| {
                const enc = try g.encoder();
                if (nax.tryProject(enc, name, x, y)) return;
            };
            const m3 = s.m3 orelse return error.MissingFitq;
            const dense_buf = s.dense_buf orelse return error.MissingFitq;
            const dense_descs = s.dense_descs orelse return error.MissingFitq;
            const scratch = s.scratch orelse return error.MissingFitq;
            const idx = s.dense_names.get(name) orelse return error.MissingTensor;
            const meta = s.dense_meta[idx];
            if (x.rows == 0 or x.width != meta.k or y.rows != x.rows or y.width != meta.n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            enc.useResource(dense_buf, M.ResourceUsage.read);
            enc.useResource(dense_descs, M.ResourceUsage.read);
            const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
            const use_prerot = meta.rot_in > 1 and x.rows >= 1 and x.rows <= s.max_rows;
            if (use_prerot) {
                const rc: plan.RotCall = .{ .tokens = @intCast(x.rows), .k = meta.k, .rot_in = meta.rot_in, .x_stride = @intCast(x.width) };
                const rdisp = try plan.validateRotDispatch(rc, try x.bytes(), dense_buf.length() - meta.sign_in_off, s.x_rot_bytes);
                enc.setPipeline(m3.rot_in);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(dense_buf, @intCast(meta.sign_in_off), 1);
                enc.setBuffer(scratch, s.x_rot_off, 2);
                enc.setBytes(std.mem.asBytes(&rdisp.call), 3);
                enc.dispatchGroups(.{ .width = rdisp.groups[0], .height = rdisp.groups[1], .depth = rdisp.groups[2] }, tg);
                enc.barrier();
                var call: plan.Call = .{ .tokens = @intCast(x.rows), .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = meta.k, .y_stride = @intCast(y.width) };
                const ddisp = try plan.validateDenseDispatch(&.{meta.desc_prerot}, call, dense_buf.length(), s.x_rot_bytes, try y.bytes());
                call.desc_base = 2 * idx + 1;
                enc.setPipeline(m3.dense);
                enc.setBuffer(dense_buf, 0, 0);
                enc.setBuffer(dense_descs, 0, 1);
                enc.setBuffer(scratch, s.x_rot_off, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setBytes(std.mem.asBytes(&call), 4);
                enc.dispatchGroups(.{ .width = ddisp.groups[0], .height = ddisp.groups[1], .depth = ddisp.groups[2] }, tg);
                enc.barrier();
                return;
            }
            var call: plan.Call = .{ .tokens = @intCast(x.rows), .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(x.width), .y_stride = @intCast(y.width) };
            const ddisp = try plan.validateDenseDispatch(&.{meta.desc_inline}, call, dense_buf.length(), try x.bytes(), try y.bytes());
            call.desc_base = 2 * idx;
            enc.setPipeline(m3.dense);
            enc.setBuffer(dense_buf, 0, 0);
            enc.setBuffer(dense_descs, 0, 1);
            enc.setBuffer(x.buffer, x.offset, 2);
            enc.setBuffer(y.buffer, y.offset, 3);
            enc.setBytes(std.mem.asBytes(&call), 4);
            enc.dispatchGroups(.{ .width = ddisp.groups[0], .height = ddisp.groups[1], .depth = ddisp.groups[2] }, tg);
            enc.barrier();
        }

        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, y: anytype) !void {
            _ = acts;
            if (comptime NaxEngine != void) if (s.nax) |*nax| if (nax.canForward(layer, x.rows)) {
                return nax.forward(try g.encoder(), g, layer, x, logits, shared_gate, shared, picks, weights, y);
            };
            const m3 = s.m3 orelse return error.MissingFitq;
            const scratch = s.scratch orelse return error.MissingFitq;
            const c = g.c;
            const rows = x.rows;
            if (layer >= s.layers.len or rows == 0 or rows > s.max_rows) return error.Qwen4RouterShape;
            const pairs = try std.math.mul(usize, rows, c.top_k);
            const route: routing.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(c.top_k),
                .rows = @intCast(rows),
                .logits = try routing.checked(logits, rows, c.experts, .bf16),
                .picks = try routing.checked(picks, rows, c.top_k, .i32),
                .weights = try routing.checked(weights, rows, c.top_k, .bf16),
            };
            _ = try routing.checked(x, rows, c.hidden, .bf16);
            _ = try routing.checked(shared, rows, c.hidden, .bf16);
            _ = try routing.checked(shared_gate, rows, 1, .bf16);
            _ = try routing.checked(y, rows, c.hidden, .bf16);
            const L = s.layers[layer];
            const enc = try g.encoder();
            enc.useResource(L.buf, M.ResourceUsage.read);
            enc.setPipeline(s.route_pipe.?);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const rg = routing.dispatch.routeGrid(rows);
            const rt = routing.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = rg.width, .height = rg.height, .depth = rg.depth }, .{ .width = rt.width, .height = rt.height, .depth = rt.depth });
            enc.barrier();

            const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
            if (L.fused_gu) {
                const rc: plan.RotCall = .{ .tokens = @intCast(rows), .k = @intCast(c.hidden), .rot_in = L.gu_rot_in, .x_stride = @intCast(c.hidden) };
                const rdisp = try plan.validateRotDispatch(rc, try x.bytes(), L.buf.length() - L.gu_sign_in_off, s.x_rot_bytes);
                enc.setPipeline(m3.rot_in);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(L.buf, @intCast(L.gu_sign_in_off), 1);
                enc.setBuffer(scratch, s.x_rot_off, 2);
                enc.setBytes(std.mem.asBytes(&rdisp.call), 3);
                enc.dispatchGroups(.{ .width = rdisp.groups[0], .height = rdisp.groups[1], .depth = rdisp.groups[2] }, tg);
                enc.barrier();
                const gu_call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = 0, .desc_stride = 1, .up_desc_base = @intCast(c.experts), .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) };
                enc.setPipeline(m3.moe_gu_swiglu);
                enc.setBuffer(L.buf, 0, 0);
                enc.setBuffer(L.buf, 0, 1);
                enc.setBuffer(scratch, s.x_rot_off, 2);
                enc.setBuffer(scratch, s.acts_off, 3);
                enc.setBuffer(picks.buffer, picks.offset, 4);
                enc.setBytes(std.mem.asBytes(&gu_call), 5);
                enc.dispatchGroups(.{ .width = c.intermediate / L.gu_rot_out, .height = rows, .depth = c.top_k }, tg);
                enc.barrier();
            } else {
                const plane_b = pairs * c.intermediate * @sizeOf(u16);
                const gu_grid = M.Size{ .width = c.intermediate / L.gu_rot_out, .height = rows, .depth = c.top_k };
                for ([_]struct { base: usize, off: usize }{ .{ .base = 0, .off = s.gate_off }, .{ .base = c.experts, .off = s.up_off } }) |p| {
                    const call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = @intCast(p.base), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) };
                    enc.setPipeline(m3.moe);
                    enc.setBuffer(L.buf, 0, 0);
                    enc.setBuffer(L.buf, 0, 1);
                    enc.setBuffer(x.buffer, x.offset, 2);
                    enc.setBuffer(scratch, p.off, 3);
                    enc.setBuffer(picks.buffer, picks.offset, 4);
                    enc.setBytes(std.mem.asBytes(&call), 5);
                    enc.dispatchGroups(gu_grid, tg);
                    enc.barrier();
                }
                const gate_t: @TypeOf(x) = .{ .buffer = scratch, .offset = s.gate_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                const up_t: @TypeOf(x) = .{ .buffer = scratch, .offset = s.up_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                const act_t: @TypeOf(x) = .{ .buffer = scratch, .offset = s.acts_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                var at: usize = 0;
                while (at < pairs) {
                    const cnt = @min(pairs - at, 128);
                    try g.swiglu(try gate_t.subRows(at, cnt), try up_t.subRows(at, cnt), try act_t.subRows(at, cnt));
                    at += cnt;
                }
                enc.barrier();
            }

            const dn_call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = @intCast(2 * c.experts), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.intermediate), .y_stride = @intCast(c.hidden) };
            enc.setPipeline(m3.moe);
            enc.setBuffer(L.buf, 0, 0);
            enc.setBuffer(L.buf, 0, 1);
            enc.setBuffer(scratch, s.acts_off, 2);
            enc.setBuffer(scratch, s.down_off, 3);
            enc.setBuffer(picks.buffer, picks.offset, 4);
            enc.setBytes(std.mem.asBytes(&dn_call), 5);
            enc.dispatchGroups(.{ .width = c.hidden / L.down_rot_out, .height = rows, .depth = c.top_k }, tg);
            enc.barrier();

            const mix_disp = try plan.validateMixDispatch(.{ .hidden = @intCast(c.hidden), .topk = @intCast(c.top_k), .tokens = @intCast(rows) }, @as(u64, pairs) * c.hidden * @sizeOf(u16), try weights.bytes(), try shared.bytes(), try shared_gate.bytes(), try y.bytes());
            enc.setPipeline(m3.moe_mix);
            enc.setBuffer(scratch, s.down_off, 0);
            enc.setBuffer(weights.buffer, weights.offset, 1);
            enc.setBuffer(shared.buffer, shared.offset, 2);
            enc.setBuffer(shared_gate.buffer, shared_gate.offset, 3);
            enc.setBuffer(y.buffer, y.offset, 4);
            enc.setBytes(std.mem.asBytes(&mix_disp.call), 5);
            enc.dispatchGroups(.{ .width = mix_disp.groups[0], .height = mix_disp.groups[1], .depth = mix_disp.groups[2] }, tg);
            enc.barrier();
        }
    };
}
