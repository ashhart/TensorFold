//! Safetensors-backed Qwen4 BF16 routed experts for Metal (stacked and per-expert BF16 + Hessian calibration hook).
const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const moe_quant = @import("moe_quant.zig");
const metal_experts = @import("metal_experts.zig");
const reader_mod = @import("reader.zig");
const core = @import("core");
const st = core.safetensors;
const Moe = @import("moe_metal.zig");

pub const ExpertLayout = enum { stacked_bf16, stacked_bf16_weight, per_expert_bf16 };

fn same(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var nbytes: usize = dtype.size();
    for (dims) |d| nbytes = std.math.mul(usize, nbytes, d) catch return false;
    return e.end >= e.begin and e.end - e.begin == nbytes;
}

pub fn expertLayout(name: []const u8, map: st.Header) ?ExpertLayout {
    var b: [320]u8 = undefined;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj", .{name}) catch return null)) return .stacked_bf16;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj.weight", .{name}) catch return null)) return .stacked_bf16_weight;
    if (map.get(std.fmt.bufPrint(&b, "{s}.0.gate_proj.weight", .{name}) catch return null)) |e| {
        if (e.dtype == .bf16) return .per_expert_bf16;
    }
    return null;
}

fn layerPrefix(buf: *[320]u8, r: *const reader_mod.Reader, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts", .{ r.namespace.prefix(), layer });
}

pub fn matches(r: *const reader_mod.Reader, c: *const cfg.Config) bool {
    if (c.experts == 0 or c.layers == 0 or c.quant.mode == .exl3 or c.quant.mode == .fitq2) return false;
    var b: [320]u8 = undefined;
    const pre = layerPrefix(&b, r, 0) catch return false;
    return expertLayout(pre, r.header) != null;
}

pub fn bytes(r: *reader_mod.Reader, c: *const cfg.Config, p: *cfg.Problem) !usize {
    try moe_quant.geometry(c);
    var total: usize = 0;
    var lb: [320]u8 = undefined;
    var eb: [320]u8 = undefined;
    for (0..c.layers) |layer| {
        const pre = try layerPrefix(&lb, r, layer);
        const layout = expertLayout(pre, r.header) orelse return p.reject(pre);
        switch (layout) {
            .stacked_bf16, .stacked_bf16_weight => {
                const sfx: []const u8 = if (layout == .stacked_bf16) "" else ".weight";
                const gu_name = try std.fmt.bufPrint(&eb, "{s}.gate_up_proj{s}", .{ pre, sfx });
                const gu = r.header.get(gu_name) orelse return p.reject(gu_name);
                if (!same(gu, .bf16, &.{ c.experts, 2 * c.intermediate, c.hidden })) return p.reject(gu_name);
                const dn_name = try std.fmt.bufPrint(&eb, "{s}.down_proj{s}", .{ pre, sfx });
                const dn = r.header.get(dn_name) orelse return p.reject(dn_name);
                if (!same(dn, .bf16, &.{ c.experts, c.hidden, c.intermediate })) return p.reject(dn_name);
                total = try std.math.add(usize, total, (gu.end - gu.begin) + (dn.end - dn.begin));
            },
            .per_expert_bf16 => {
                const gu_row = try std.math.mul(usize, try std.math.mul(usize, c.intermediate, c.hidden), 2);
                const gu_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, gu_row));
                const dn_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, try std.math.mul(usize, c.hidden, c.intermediate), 2));
                total = try std.math.add(usize, total, try std.math.add(usize, gu_bytes, dn_bytes));
            },
        }
    }
    return total;
}

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

pub fn Experts(comptime M: type) type {
    const MoeK = Moe.Kernels(M);
    return struct {
        const Self = @This();
        const Layer = struct { gate_up: M.Buffer, down: M.Buffer };
        a: std.mem.Allocator,
        route: M.Pipeline,
        mix: M.Pipeline,
        moe_bf16: MoeK,
        layers: std.ArrayList(Layer) = .empty,

        pub fn load(a: std.mem.Allocator, r: *reader_mod.Reader, g: anytype, p: *cfg.Problem) !Self {
            const c = g.c;
            try moe_quant.geometry(c);
            const device = g.backend.device;
            const lib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < metal_experts.dispatch.routeThreads().width or mix.maxThreads() < metal_experts.dispatch.mixThreads().width) return error.Qwen4RouteThreadLimit;
            const moe_bf16 = try MoeK.load(device);
            var out: Self = .{ .a = a, .route = route, .mix = mix, .moe_bf16 = moe_bf16 };
            errdefer out.deinit(g.backend);
            try out.layers.ensureTotalCapacity(a, c.layers);
            var lb: [320]u8 = undefined;
            var eb: [320]u8 = undefined;
            for (0..c.layers) |layer| {
                const pre = try layerPrefix(&lb, r, layer);
                const layout = expertLayout(pre, r.header) orelse return p.reject(pre);
                switch (layout) {
                    .stacked_bf16, .stacked_bf16_weight => {
                        const sfx: []const u8 = if (layout == .stacked_bf16) "" else ".weight";
                        const gu_t = try r.get(try std.fmt.bufPrint(&eb, "{s}.gate_up_proj{s}", .{ pre, sfx }));
                        const dn_t = try r.get(try std.fmt.bufPrint(&eb, "{s}.down_proj{s}", .{ pre, sfx }));
                        const gu = try g.backend.upload(gu_t.bytes);
                        errdefer g.backend.release(gu);
                        const dn = try g.backend.upload(dn_t.bytes);
                        out.layers.appendAssumeCapacity(.{ .gate_up = gu, .down = dn });
                    },
                    .per_expert_bf16 => {
                        const gu_row = try std.math.mul(usize, try std.math.mul(usize, c.intermediate, c.hidden), 2);
                        const gu_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, gu_row));
                        const dn_row = try std.math.mul(usize, try std.math.mul(usize, c.hidden, c.intermediate), 2);
                        const dn_bytes = try std.math.mul(usize, c.experts, dn_row);
                        const gu_host = try a.alloc(u8, gu_bytes);
                        defer a.free(gu_host);
                        const dn_host = try a.alloc(u8, dn_bytes);
                        defer a.free(dn_host);
                        for (0..c.experts) |ei| {
                            const gt = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.gate_proj.weight", .{ pre, ei }));
                            const ut = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.up_proj.weight", .{ pre, ei }));
                            const dt = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.down_proj.weight", .{ pre, ei }));
                            @memcpy(gu_host[ei * 2 * gu_row ..][0..gu_row], gt.bytes);
                            @memcpy(gu_host[ei * 2 * gu_row + gu_row ..][0..gu_row], ut.bytes);
                            @memcpy(dn_host[ei * dn_row ..][0..dn_row], dt.bytes);
                        }
                        const gu = try g.backend.upload(gu_host);
                        errdefer g.backend.release(gu);
                        const dn = try g.backend.upload(dn_host);
                        out.layers.appendAssumeCapacity(.{ .gate_up = gu, .down = dn });
                    },
                }
            }
            return out;
        }

        pub fn deinit(s: *Self, b: anytype) void {
            for (s.layers.items) |l| {
                b.release(l.gate_up);
                b.release(l.down);
            }
            s.layers.deinit(s.a);
            s.moe_bf16.deinit();
            s.mix.deinit();
            s.route.deinit();
            s.* = undefined;
        }

        pub fn forward(s: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            const hidden = c.hidden;
            const top = c.top_k;
            const route: metal_experts.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(top),
                .rows = @intCast(rows),
                .logits = try checked(logits, rows, c.experts, .bf16),
                .picks = try checked(picks, rows, top, .i32),
                .weights = try checked(weights, rows, top, .bf16),
            };
            const mix: metal_experts.Mix = .{
                .width = @intCast(hidden),
                .rows = @intCast(rows),
                .experts = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16),
                .weights = try checked(weights, rows, top, .bf16),
                .shared = try checked(shared, rows, hidden, .bf16),
                .gate = try checked(shared_gate, rows, 1, .bf16),
                .out = try checked(y, rows, hidden, if (y.kind == .f32) .f32 else .bf16),
            };
            const args: Moe.Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(c.experts),
                .top_k = @intCast(top),
                .moe_inter = @intCast(c.intermediate),
                .has_shared = 1,
            };
            const st_exp = s.layers.items[layer];
            const enc = try g.backend.commands.?.encoder();
            const has_clef = @hasDecl(@TypeOf(g.*), "has_clef") and @TypeOf(g.*).has_clef;
            enc.setPipeline(if (has_clef and g.clef != null) g.clef.?.routePipeline() else s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const route_grid = metal_experts.dispatch.routeGrid(rows);
            const route_threads = metal_experts.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
            enc.barrier();
            s.moe_bf16.encodeBf16GateUpSwiglu(enc, args, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, .{ .buffer = st_exp.gate_up, .len = st_exp.gate_up.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() });
            s.moe_bf16.encodeBf16Down(enc, args, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() }, .{ .buffer = st_exp.down, .len = st_exp.down.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = expert_out.buffer, .offset = expert_out.offset, .len = try expert_out.bytes() });
            if (comptime @hasField(@TypeOf(g.*), "moe_calib")) if (g.moe_calib) |cb| {
                try cb.record(cb.ctx, g.backend, layer, x.buffer, x.offset, picks.buffer, picks.offset, acts.buffer, acts.offset, rows, rows * top);
            };
            const enc2 = try g.backend.commands.?.encoder();
            if (comptime has_clef) {
                if (g.clef) |*k| return k.experts(enc2, expert_out, weights, shared, shared_gate, y);
            }
            if (y.kind != .bf16) return error.Qwen4RouterShape;
            enc2.setPipeline(s.mix);
            inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc2.setBuffer(t.buffer, t.offset, i);
            enc2.setBytes(std.mem.asBytes(&mix), 5);
            enc2.dispatchThreads(.{ .width = x.width, .height = rows }, .{ .width = 128 });
            enc2.barrier();
        }

        pub fn forwardRoutedOnly(s: *const Self, g: anytype, layer: usize, x: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            if (layer >= s.layers.items.len or rows == 0) return error.Qwen4RouterShape;
            const hidden = c.hidden;
            const top = c.top_k;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(picks, rows, top, .i32);
            _ = try checked(weights, rows, top, .bf16);
            _ = try checked(acts, rows, try std.math.mul(usize, top, c.intermediate), .bf16);
            _ = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16);
            _ = try checked(y, rows, hidden, .bf16);
            const args: Moe.Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(top), .moe_inter = @intCast(c.intermediate), .has_shared = 0 };
            const st_exp = s.layers.items[layer];
            const enc = try g.backend.commands.?.encoder();
            s.moe_bf16.encodeBf16GateUpSwiglu(enc, args, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, .{ .buffer = st_exp.gate_up, .len = st_exp.gate_up.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() });
            s.moe_bf16.encodeBf16Down(enc, args, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() }, .{ .buffer = st_exp.down, .len = st_exp.down.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = expert_out.buffer, .offset = expert_out.offset, .len = try expert_out.bytes() });
            try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, hidden, top, expert_out, weights, y, false);
        }
    };
}
