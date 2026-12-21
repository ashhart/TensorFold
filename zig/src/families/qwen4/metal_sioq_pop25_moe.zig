//! Zero-copy mmap SiOQ v0.9.3..v0.9.8 routed MoE loader and Metal kernels (POP25/HSQ4/HI6/PRQ-I8).
const std = @import("std");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const metal_experts = @import("metal_experts.zig");
const T = @import("metal_sioq_pop25_moe_types.zig");
const parse = @import("metal_sioq_pop25_moe_parse.zig");
const dispatch = @import("metal_sioq_pop25_moe_dispatch.zig");
const shaders = @import("metal_sioq_sources.zig");

pub const filename = T.filename;
pub const unified_shard0_filename = T.unified_shard0_filename;
pub const candidate_filenames = T.candidate_filenames;
pub const max_shards = T.max_shards;
pub const TensorView = T.TensorView;
pub const LayerViews = T.LayerViews;
pub const shardPath = T.shardPath;
pub const hasUnifiedMoe = T.hasUnifiedMoe;
pub const hasFile = T.hasFile;
pub const bytes = T.bytes;
pub const scratchBytes = T.scratchBytes;

pub fn Experts(comptime M: type) type {
    return struct {
        const Self = @This();
        const NaxMoe = struct {
            lib: M.Library,
            fwht_a8: M.Pipeline,
            gu_nax16: M.Pipeline,
            down_nax16: M.Pipeline,
            x_i8: M.Buffer,
            x_sc: M.Buffer,
            act_i8: M.Buffer,
            act_sc: M.Buffer,

            fn load(device: M.Device, metal4: bool, xrot_rows: usize, max_slots: usize, hidden: usize, inter: usize) ?@This() {
                if (comptime !@hasDecl(M.Device, "tensorUnits")) return null;
                if (!metal4 or !device.tensorUnits()) return null;
                const lib = M.Library.fromSourceNoLog(device, shaders.moe_nax_metal_source, M.CompileOptions.mlx()) catch return null;
                errdefer lib.deinit();
                const fwht_a8 = M.Pipeline.initOptional(device, lib, "q4_sioq_fwht_quant_a8", false) catch return null;
                errdefer fwht_a8.deinit();
                const gu_nax16 = M.Pipeline.initOptional(device, lib, "q4_sioq_moe_gu_nax16", false) catch return null;
                errdefer gu_nax16.deinit();
                const down_nax16 = M.Pipeline.initOptional(device, lib, "q4_sioq_moe_down_nax16", false) catch return null;
                errdefer down_nax16.deinit();
                const x_i8 = device.buffer(@max(@as(usize, 4096), xrot_rows * hidden), M.ResourceOptions.private) catch return null;
                errdefer x_i8.deinit();
                const x_sc = device.buffer(@max(@as(usize, 4096), xrot_rows * (hidden / 128) * 4), M.ResourceOptions.private) catch return null;
                errdefer x_sc.deinit();
                const act_i8 = device.buffer(@max(@as(usize, 4096), max_slots * inter), M.ResourceOptions.private) catch return null;
                errdefer act_i8.deinit();
                const act_sc = device.buffer(@max(@as(usize, 4096), max_slots * (inter / 128) * 4), M.ResourceOptions.private) catch return null;
                return .{ .lib = lib, .fwht_a8 = fwht_a8, .gu_nax16 = gu_nax16, .down_nax16 = down_nax16, .x_i8 = x_i8, .x_sc = x_sc, .act_i8 = act_i8, .act_sc = act_sc };
            }

            fn deinit(n: *@This()) void {
                n.act_sc.deinit();
                n.act_i8.deinit();
                n.x_sc.deinit();
                n.x_i8.deinit();
                n.down_nax16.deinit();
                n.gu_nax16.deinit();
                n.fwht_a8.deinit();
                n.lib.deinit();
            }
        };

        a: std.mem.Allocator,
        mappeds: []M.MappedFile,
        shard_bufs: []M.Buffer,
        is_unified: bool,
        signs_buf: M.Buffer,
        xrot: M.Buffer,
        bucket_order: M.Buffer,
        bucket_tiles: M.Buffer,
        bucket_total: M.Buffer,
        xrot_max_rows: usize,
        route: M.Pipeline,
        mix: M.Pipeline,
        mix_inv_fwht: M.Pipeline,
        fwht_x: M.Pipeline,
        bucket_pipe: M.Pipeline,
        moe_gu: M.Pipeline,
        moe_down: M.Pipeline,
        moe_gu_grouped: M.Pipeline,
        moe_down_grouped: M.Pipeline,
        hsq4_gu_coal: M.Pipeline,
        hsq4_gu_coal_32: M.Pipeline,
        hsq4_gu_coal_32_m1: M.Pipeline,
        hsq4_down_coal: M.Pipeline,
        hsq4_down_coal_m1: M.Pipeline,
        hi6_gu_coal: M.Pipeline,
        hi6_gu_coal_m1: M.Pipeline,
        hi6_fwht_act: M.Pipeline,
        hi6_down_coal: M.Pipeline,
        hi6_down_coal_m1: M.Pipeline,
        use_hsq4_coal: bool = true,
        use_hi6_coal: bool = true,
        hsq4_coal_min_rows: usize = 1,
        nax: ?NaxMoe = null,
        nax_min_rows: usize = 64,
        layers: []LayerViews,

        pub fn load(a: std.mem.Allocator, dir: []const u8, g: anytype, max_rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            try moe_quant.geometry(c);
            if ((c.hidden & 127) != 0 or (c.intermediate & 127) != 0) return p.reject("POP25 requires hidden/intermediate % 128 == 0");
            const device = g.backend.device;
            const io = std.Io.Threaded.global_single_threaded.io();
            const parsed = try parse.parseShards(M, a, io, dir, c, device, p);
            errdefer {
                parsed.signs_buf.deinit();
                for (parsed.shard_bufs) |b| b.deinit();
                a.free(parsed.shard_bufs);
                for (parsed.mappeds) |mf| mf.deinit();
                a.free(parsed.mappeds);
                a.free(parsed.layers);
            }

            const env = @import("sys").environment;
            const use_hsq4_coal = try env.read(bool, "TF_QWEN4_HSQ4_COAL", true);
            const use_hi6_coal = try env.read(bool, "TF_QWEN4_HI6_COAL", true);
            const hsq4_coal_min = try env.read(usize, "TF_QWEN4_HSQ4_COAL_MIN", 1);
            const default_nax_min: u32 = if (parsed.layers[0].gate.tier == T.tier_hsq4) 32 else 64;
            const nax_min: usize = try env.read(u32, "TF_QWEN4_SIOQ_NAX_MIN_ROWS", default_nax_min);

            const xrot_rows = @max(max_rows, 128);
            const xrot = try device.buffer(xrot_rows * c.hidden * 2, M.ResourceOptions.private);
            errdefer xrot.deinit();
            const max_slots = xrot_rows * c.top_k;
            const bucket_order = try device.buffer(max_slots * 4, M.ResourceOptions.private);
            errdefer bucket_order.deinit();
            const bucket_tiles = try device.buffer(max_slots * 16, M.ResourceOptions.private);
            errdefer bucket_tiles.deinit();
            const bucket_total = try device.buffer(16, M.ResourceOptions.private);
            errdefer bucket_total.deinit();

            const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer rlib.deinit();
            const route = try M.Pipeline.init(device, rlib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, rlib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < metal_experts.dispatch.routeThreads().width or mix.maxThreads() < metal_experts.dispatch.mixThreads().width)
                return error.Qwen4RouteThreadLimit;

            const plib = try M.Library.fromSource(device, shaders.moe_metal_source, .{ .math_mode = .safe, .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            defer plib.deinit();
            const fwht_x = try M.Pipeline.init(device, plib, "q4_pop25_fwht_x", false);
            errdefer fwht_x.deinit();
            const mix_inv_fwht = try M.Pipeline.init(device, plib, "q4_pop25_mix_inv_fwht", false);
            errdefer mix_inv_fwht.deinit();
            const bucket_pipe = try M.Pipeline.init(device, plib, "q4_pop25_bucket_experts", false);
            errdefer bucket_pipe.deinit();
            const moe_gu = try M.Pipeline.init(device, plib, "q4_pop25_moe_gu", false);
            errdefer moe_gu.deinit();
            const moe_down = try M.Pipeline.init(device, plib, "q4_pop25_moe_down", false);
            errdefer moe_down.deinit();
            const moe_gu_grouped = try M.Pipeline.init(device, plib, "q4_pop25_moe_gu_grouped", false);
            errdefer moe_gu_grouped.deinit();
            const moe_down_grouped = try M.Pipeline.init(device, plib, "q4_pop25_moe_down_grouped", false);
            errdefer moe_down_grouped.deinit();
            const hsq4_gu_coal = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal", false);
            errdefer hsq4_gu_coal.deinit();
            const hsq4_gu_coal_32 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal_32", false);
            errdefer hsq4_gu_coal_32.deinit();
            const hsq4_gu_coal_32_m1 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_gu_coal_32_m1", false);
            errdefer hsq4_gu_coal_32_m1.deinit();
            const hsq4_down_coal = try M.Pipeline.init(device, plib, "q4_hsq4_moe_down_coal", false);
            errdefer hsq4_down_coal.deinit();
            const hsq4_down_coal_m1 = try M.Pipeline.init(device, plib, "q4_hsq4_moe_down_coal_m1", false);
            errdefer hsq4_down_coal_m1.deinit();
            const hi6_gu_coal = try M.Pipeline.init(device, plib, "q4_hi6_moe_gu_coal", false);
            errdefer hi6_gu_coal.deinit();
            const hi6_gu_coal_m1 = try M.Pipeline.init(device, plib, "q4_hi6_moe_gu_coal_m1", false);
            errdefer hi6_gu_coal_m1.deinit();
            const hi6_fwht_act = try M.Pipeline.init(device, plib, "q4_hi6_fwht_act", false);
            errdefer hi6_fwht_act.deinit();
            const hi6_down_coal = try M.Pipeline.init(device, plib, "q4_hi6_moe_down_coal", false);
            errdefer hi6_down_coal.deinit();
            const hi6_down_coal_m1 = try M.Pipeline.init(device, plib, "q4_hi6_moe_down_coal_m1", false);
            errdefer hi6_down_coal_m1.deinit();

            const has_m4 = comptime @hasDecl(M, "Queue") and @hasDecl(M.Queue, "isMetal4");
            const metal4 = if (has_m4) g.backend.queue.isMetal4() else false;
            const nax = NaxMoe.load(device, metal4, xrot_rows, max_slots, c.hidden, c.intermediate);
            std.log.info("qwen4 sioq-moe ({s}, {d} shard(s), unified={s}): {d:.2} GiB (tier={d}, Metal4-NAX16={s}, hi6_coal={any}, min_rows={d})", .{
                parsed.chosen_name,
                parsed.shard_count,
                if (parsed.is_unified) "yes" else "no",
                @as(f64, @floatFromInt(parsed.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
                parsed.layers[0].gate.tier,
                if (nax != null) "ON" else "OFF",
                use_hi6_coal,
                nax_min,
            });
            return .{
                .a = a,
                .mappeds = parsed.mappeds,
                .shard_bufs = parsed.shard_bufs,
                .is_unified = parsed.is_unified,
                .signs_buf = parsed.signs_buf,
                .xrot = xrot,
                .bucket_order = bucket_order,
                .bucket_tiles = bucket_tiles,
                .bucket_total = bucket_total,
                .xrot_max_rows = xrot_rows,
                .route = route,
                .mix = mix,
                .mix_inv_fwht = mix_inv_fwht,
                .fwht_x = fwht_x,
                .bucket_pipe = bucket_pipe,
                .moe_gu = moe_gu,
                .moe_down = moe_down,
                .moe_gu_grouped = moe_gu_grouped,
                .moe_down_grouped = moe_down_grouped,
                .hsq4_gu_coal = hsq4_gu_coal,
                .hsq4_gu_coal_32 = hsq4_gu_coal_32,
                .hsq4_gu_coal_32_m1 = hsq4_gu_coal_32_m1,
                .hsq4_down_coal = hsq4_down_coal,
                .hsq4_down_coal_m1 = hsq4_down_coal_m1,
                .hi6_gu_coal = hi6_gu_coal,
                .hi6_gu_coal_m1 = hi6_gu_coal_m1,
                .hi6_fwht_act = hi6_fwht_act,
                .hi6_down_coal = hi6_down_coal,
                .hi6_down_coal_m1 = hi6_down_coal_m1,
                .use_hsq4_coal = use_hsq4_coal,
                .use_hi6_coal = use_hi6_coal,
                .hsq4_coal_min_rows = hsq4_coal_min,
                .nax = nax,
                .nax_min_rows = nax_min,
                .layers = parsed.layers,
            };
        }

        pub fn deinit(s: *Self) void {
            if (s.nax) |*n| n.deinit();
            s.hi6_down_coal_m1.deinit();
            s.hi6_down_coal.deinit();
            s.hi6_fwht_act.deinit();
            s.hi6_gu_coal_m1.deinit();
            s.hi6_gu_coal.deinit();
            s.hsq4_down_coal_m1.deinit();
            s.hsq4_down_coal.deinit();
            s.hsq4_gu_coal_32_m1.deinit();
            s.hsq4_gu_coal_32.deinit();
            s.hsq4_gu_coal.deinit();
            s.moe_down_grouped.deinit();
            s.moe_gu_grouped.deinit();
            s.moe_down.deinit();
            s.moe_gu.deinit();
            s.bucket_pipe.deinit();
            s.mix_inv_fwht.deinit();
            s.fwht_x.deinit();
            s.mix.deinit();
            s.route.deinit();
            s.bucket_total.deinit();
            s.bucket_tiles.deinit();
            s.bucket_order.deinit();
            s.xrot.deinit();
            s.signs_buf.deinit();
            for (s.shard_bufs) |b| b.deinit();
            s.a.free(s.shard_bufs);
            for (s.mappeds) |mf| mf.deinit();
            s.a.free(s.mappeds);
            s.a.free(s.layers);
            s.* = undefined;
        }

        pub fn forward(s: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            if (layer >= s.layers.len) return error.Qwen4RouterShape;
            if (rows == 0 or rows > s.xrot_max_rows) return error.Qwen4BatchRows;
            const slots = rows * c.top_k;
            _ = try T.checked(x, rows, c.hidden, .bf16);
            _ = try T.checked(acts, rows, try std.math.mul(usize, c.top_k, c.intermediate), .bf16);

            const route_args: metal_experts.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(c.top_k),
                .rows = @intCast(rows),
                .logits = try T.checked(logits, rows, c.experts, .bf16),
                .picks = try T.checked(picks, rows, c.top_k, .i32),
                .weights = try T.checked(weights, rows, c.top_k, .bf16),
            };
            const mix_args: metal_experts.Mix = .{
                .width = @intCast(c.hidden),
                .rows = @intCast(rows),
                .experts = try T.checked(expert_out, rows, try std.math.mul(usize, c.top_k, c.hidden), .bf16),
                .weights = route_args.weights,
                .shared = try T.checked(shared, rows, c.hidden, .bf16),
                .gate = try T.checked(shared_gate, rows, 1, .bf16),
                .out = try T.checked(y, rows, c.hidden, .bf16),
            };
            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route_args), 3);
            const r_grid = metal_experts.dispatch.routeGrid(rows);
            const r_tg = metal_experts.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = r_grid.width, .height = r_grid.height, .depth = r_grid.depth }, .{ .width = r_tg.width, .height = r_tg.height, .depth = r_tg.depth });
            enc.barrier();

            const lv = &s.layers[layer];
            const gate_rot = T.hasRotation(lv.gate);
            const up_rot = T.hasRotation(lv.up);
            const down_rot = T.hasRotation(lv.down);
            const amortize_down_fwht = (lv.down.tier == T.tier_trellis_i8 and down_rot and ((lv.down.tensor_flags & T.tflag_shared_moe_seed) != 0));
            const ga: T.GuArgs = .{
                .rows = @intCast(rows),
                .hidden = @intCast(c.hidden),
                .inter = @intCast(c.intermediate),
                .experts = @intCast(c.experts),
                .topk = @intCast(c.top_k),
                .rate_q4_gate = lv.gate.rate_q4,
                .rate_q4_up = lv.up.rate_q4,
                .state_bits = lv.gate.state_bits,
                .per_expert_data_gate = lv.gate.per_expert_data,
                .per_expert_data_up = lv.up.per_expert_data,
                .per_expert_scale_gate = @intCast(lv.gate.per_expert_scale),
                .per_expert_scale_up = @intCast(lv.up.per_expert_scale),
                .tier_gate = lv.gate.tier,
                .tier_up = lv.up.tier,
                .cb_gate = lv.gate.codebook,
                .cb_up = lv.up.codebook,
                .rot_l_gate = if (lv.gate.tier == T.tier_trellis_i8 and gate_rot) 1 else 0,
                .rot_l_up = if (lv.up.tier == T.tier_trellis_i8 and up_rot) 1 else 0,
                .rot_r_down = if (down_rot) 1 else 0,
                .state_bits_up = lv.up.state_bits,
                .scale_mode_gate = lv.gate.scale_mode,
                .scale_mode_up = lv.up.scale_mode,
                .sub_off_gate = lv.gate.sub_off,
                .sub_off_up = lv.up.sub_off,
                .per_exp_super_gate = lv.gate.per_exp_super,
                .per_exp_super_up = lv.up.per_exp_super,
                .per_exp_sub_gate = lv.gate.per_exp_sub,
                .per_exp_sub_up = lv.up.per_exp_sub,
                .row_off_gate = lv.gate.row_off,
                .row_off_up = lv.up.row_off,
            };
            const da: T.DownArgs = .{
                .rows = @intCast(rows),
                .hidden = @intCast(c.hidden),
                .inter = @intCast(c.intermediate),
                .experts = @intCast(c.experts),
                .topk = @intCast(c.top_k),
                .rate_q4 = lv.down.rate_q4,
                .state_bits = lv.down.state_bits,
                .tier = lv.down.tier,
                .per_expert_data = lv.down.per_expert_data,
                .per_expert_scale = @intCast(lv.down.per_expert_scale),
                .cb = lv.down.codebook,
                .rot_l = if (lv.down.tier == T.tier_trellis_i8 and down_rot and !amortize_down_fwht) 1 else 0,
                .scale_mode = lv.down.scale_mode,
                .sub_off = lv.down.sub_off,
                .per_exp_super = lv.down.per_exp_super,
                .per_exp_sub = lv.down.per_exp_sub,
            };
            if (s.nax != null and rows >= s.nax_min_rows and c.experts <= 512) {
                dispatch.encodeNax(s, enc, c, lv, x, picks, acts, expert_out, rows, slots, &ga, &da, gate_rot);
            } else {
                dispatch.encodeSimd(s, enc, c, lv, x, picks, acts, expert_out, rows, slots, &ga, &da, gate_rot, down_rot);
            }

            if (amortize_down_fwht) {
                const ma: T.MixInvFwhtArgs = .{ .rows = @intCast(rows), .hidden = @intCast(c.hidden), .topk = @intCast(c.top_k) };
                enc.setPipeline(s.mix_inv_fwht);
                enc.setBuffer(expert_out.buffer, expert_out.offset, 0);
                enc.setBuffer(weights.buffer, weights.offset, 1);
                enc.setBuffer(shared.buffer, shared.offset, 2);
                enc.setBuffer(shared_gate.buffer, shared_gate.offset, 3);
                enc.setBuffer(s.signs_buf, lv.signs_l_down_off, 4);
                enc.setBuffer(y.buffer, y.offset, 5);
                enc.setBytes(std.mem.asBytes(&ma), 6);
                enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(s.mix);
                inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
                enc.setBytes(std.mem.asBytes(&mix_args), 5);
                const m_grid = metal_experts.dispatch.mixGrid(x.width, rows);
                const m_tg = metal_experts.dispatch.mixThreads();
                enc.dispatchThreads(.{ .width = m_grid.width, .height = m_grid.height, .depth = m_grid.depth }, .{ .width = m_tg.width, .height = m_tg.height, .depth = m_tg.depth });
            }
            enc.barrier();
        }
    };
}
