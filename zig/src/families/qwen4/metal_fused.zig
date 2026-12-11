//! Decode fusions (qwen4/hc_fused.metal): fewer dispatches; each kernel repeats the maintained expressions, same bits.
const std = @import("std");
const sys = @import("sys");
const wo = @import("core").weight_only;

pub const DownInject = extern struct { streams: i32, down_groups: i32, inject: i32 };
pub const WbNorm = extern struct { writeback: i32, round_mid: i32, eps: f32 };
pub const RouterPair = extern struct { k: u32, experts: u32, rows: u32 };

/// TF_QWEN4_FUSED=0 (diagnostic): the unfused kernels.
pub fn enabled() bool {
    return (sys.environment.read(bool, "TF_QWEN4_FUSED", true) catch true);
}

/// TF_QWEN4_FUSED_Q4 (default 1).
pub fn fourEnabled() bool {
    return (sys.environment.read(bool, "TF_QWEN4_FUSED_Q4", true) catch true);
}

/// TF_QWEN4_SIDE (bits, default 0).
pub fn side(bit: u32) bool {
    const S = struct {
        var bits: ?u32 = null;
    };
    if (S.bits == null) S.bits = (sys.environment.read(u32, "TF_QWEN4_SIDE", 0) catch 0);
    return S.bits.? & bit != 0;
}

/// TF_QWEN4_HC_DEEP (bits, default 0): kernels with a shorter path per thread and the same values.
pub fn deep(bit: u32) bool {
    const S = struct {
        var bits: ?u32 = null;
    };
    if (S.bits == null) S.bits = (sys.environment.read(u32, "TF_QWEN4_HC_DEEP", 0) catch 0);
    return S.bits.? & bit != 0;
}

pub fn source(a: std.mem.Allocator, hidden: usize, streams: usize) ![]u8 {
    return sourceOf(a, hidden, streams, false);
}

/// `four`: the text with TF_HC_FOUR defined, whose projections read 4-bit (mlx4) codes.
pub fn sourceOf(a: std.mem.Allocator, hidden: usize, streams: usize, four: bool) ![]u8 {
    const wrapper = @embedFile("../../../kernels/metal/qwen4/hc_fused.metal");
    const first = "// TF_WEIGHT_ONLY_HEADER";
    const second = "// TF_HC_ACTIVATION_HEADER";
    if (std.mem.count(u8, wrapper, first) != 1 or std.mem.count(u8, wrapper, second) != 1) return error.Qwen4FusedSource;
    const body = try std.mem.replaceOwned(u8, a, wrapper, first, @embedFile("../../../kernels/metal/core/weight_only.h"));
    defer a.free(body);
    const inserted = try std.mem.replaceOwned(u8, a, body, second, @embedFile("../../../kernels/metal/core/hc_activation.h"));
    defer a.free(inserted);
    const geometry = try std.fmt.allocPrint(a, "{s}#define TF_QWEN4_HC_STREAMS {d}\n#define TF_QWEN4_HC_HIDDEN {d}\n", .{ if (four) "#define TF_HC_FOUR 1\n" else "", streams, hidden });
    defer a.free(geometry);
    return std.mem.concat(a, u8, &.{ geometry, inserted });
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        device: metal.Device,
        hidden: usize,
        streams: usize,
        down_inject: metal.Pipeline,
        wb_norm: metal.Pipeline,
        down_inject_deep: metal.Pipeline,
        /// Hidden a multiple of 1024 and 1024 threads a threadgroup, else null.
        wb_norm_wide: ?metal.Pipeline,
        router_pair: metal.Pipeline,
        /// Four streams only (one simdgroup's four columns are a dim's streams).
        up_mix: ?metal.Pipeline,
        gate_up_act: metal.Pipeline,
        /// The four kernels with projections over 4-bit codes (`loadFour`), else null.
        four: ?Four = null,

        pub const Four = struct {
            down_inject: metal.Pipeline,
            down_inject_deep: metal.Pipeline,
            up_mix: ?metal.Pipeline,
            gate_up_act: metal.Pipeline,
            fn deinit(f: *Four) void {
                f.gate_up_act.deinit();
                if (f.up_mix) |p| p.deinit();
                f.down_inject_deep.deinit();
                f.down_inject.deinit();
            }
        };

        /// The 4-bit kernels (TF_QWEN4_RESIDENT_Q4 with TF_QWEN4_FUSED_Q4), compiled from `sourceOf(four)`.
        pub fn loadFour(k: *Self, a: std.mem.Allocator) !void {
            if (k.four != null) return;
            const text = try sourceOf(a, k.hidden, k.streams, true);
            defer a.free(text);
            const lib = try metal.Library.fromSource(k.device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const down_inject = try metal.Pipeline.init(k.device, lib, "qwen4_hc_down_inject", false);
            errdefer down_inject.deinit();
            const down_inject_deep = try metal.Pipeline.init(k.device, lib, "qwen4_hc_down_inject_deep", false);
            errdefer down_inject_deep.deinit();
            const up_mix: ?metal.Pipeline = if (k.streams == 4) try metal.Pipeline.init(k.device, lib, "qwen4_hc_up_mix", false) else null;
            errdefer if (up_mix) |p| p.deinit();
            const gate_up_act = try metal.Pipeline.init(k.device, lib, "qwen4_gate_up_act", false);
            errdefer gate_up_act.deinit();
            for ([_]metal.Pipeline{ down_inject, down_inject_deep, gate_up_act }) |p| if (p.maxThreads() < 256 or p.simdWidth() != 32) return error.Qwen4FusedThreads;
            if (up_mix) |p| if (p.maxThreads() < 256 or p.simdWidth() != 32) return error.Qwen4FusedThreads;
            k.four = .{ .down_inject = down_inject, .down_inject_deep = down_inject_deep, .up_mix = up_mix, .gate_up_act = gate_up_act };
        }

        pub fn load(a: std.mem.Allocator, device: metal.Device, hidden: usize, streams: usize) !Self {
            if (hidden == 0 or hidden % 256 != 0 or streams == 0 or streams > 8) return error.Qwen4FusedGeometry;
            const text = try source(a, hidden, streams);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const down_inject = try metal.Pipeline.init(device, lib, "qwen4_hc_down_inject", false);
            errdefer down_inject.deinit();
            const wb_norm = try metal.Pipeline.init(device, lib, "qwen4_hc_wb_norm", false);
            errdefer wb_norm.deinit();
            const router_pair = try metal.Pipeline.init(device, lib, "qwen4_router_pair", false);
            errdefer router_pair.deinit();
            const down_inject_deep = try metal.Pipeline.init(device, lib, "qwen4_hc_down_inject_deep", false);
            errdefer down_inject_deep.deinit();
            var wb_norm_wide: ?metal.Pipeline = if (hidden % 1024 == 0) try metal.Pipeline.init(device, lib, "qwen4_hc_wb_norm_wide", false) else null;
            errdefer if (wb_norm_wide) |p| p.deinit();
            if (wb_norm_wide) |p| if (p.maxThreads() < 1024 or p.simdWidth() != 32) {
                p.deinit();
                wb_norm_wide = null;
            };
            for ([_]metal.Pipeline{ down_inject, wb_norm, down_inject_deep }) |p| if (p.maxThreads() < 256 or p.simdWidth() != 32) return error.Qwen4FusedThreads;
            const up_mix: ?metal.Pipeline = if (streams == 4) try metal.Pipeline.init(device, lib, "qwen4_hc_up_mix", false) else null;
            errdefer if (up_mix) |p| p.deinit();
            const gate_up_act = try metal.Pipeline.init(device, lib, "qwen4_gate_up_act", false);
            errdefer gate_up_act.deinit();
            if (up_mix) |p| if (p.maxThreads() < 256 or p.simdWidth() != 32) return error.Qwen4FusedThreads;
            if (gate_up_act.maxThreads() < 256 or gate_up_act.simdWidth() != 32) return error.Qwen4FusedThreads;
            if (router_pair.simdWidth() != 32) return error.Qwen4FusedThreads;
            return .{ .device = device, .hidden = hidden, .streams = streams, .down_inject = down_inject, .wb_norm = wb_norm, .down_inject_deep = down_inject_deep, .wb_norm_wide = wb_norm_wide, .router_pair = router_pair, .up_mix = up_mix, .gate_up_act = gate_up_act };
        }
        pub fn deinit(k: *Self) void {
            if (k.four) |*f| f.deinit();
            k.gate_up_act.deinit();
            if (k.up_mix) |p| p.deinit();
            k.router_pair.deinit();
            if (k.wb_norm_wide) |p| p.deinit();
            k.down_inject_deep.deinit();
            k.wb_norm.deinit();
            k.down_inject.deinit();
            k.* = undefined;
        }
        /// TfWeightOnly.reserved0 for a 4-bit kernel.
        fn lanesForm(p: wo.Params, views: []const View) c_int {
            if (p.format != .mlx4 or !@import("metal_tg32.zig").lanes() or @divTrunc(p.k, 64) < 8) return 0;
            for (views) |v| if (v.offset % 16 != 0) return 0;
            return 1;
        }
        fn fits(k: *const Self, v: View, bytes: usize) !void {
            if (v.buffer.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (v.offset > v.buffer.length() or bytes > v.buffer.length() - v.offset or bytes > v.len) return error.Qwen4FusedBuffer;
        }
        /// Whether `down` (mlx8, or mlx4 with `loadFour`) and `inject` (BF16, K a multiple of 64) fit the kernel.
        pub fn downInjectFits(k: *const Self, down: wo.Params, inject: ?wo.Params) bool {
            if (!k.coded(down)) return false;
            const i = inject orelse return true;
            return i.format == .bf16 and @rem(i.k, 64) == 0 and i.k == down.k and @divExact(i.k, 64) <= 256;
        }
        /// low = hc_activation(down . x) [rows, down.n]; with `inject`, inj = injection(inject . x) [rows, inject.n].
        pub fn encodeDownInject(k: *const Self, e: metal.ComputeEncoder, rows: usize, x: View, dw: View, ds: View, db: View, down: wo.Params, low: View, iw: ?View, inject: ?wo.Params, inj: ?View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (!k.downInjectFits(down, inject) or rows == 0 or rows > 128) return error.Qwen4FusedShape;
            if ((inject == null) != (iw == null) or (inject == null) != (inj == null)) return error.Qwen4FusedShape;
            const kd: usize = @intCast(down.k);
            const nd: usize = @intCast(down.n);
            try k.fits(x, rows * kd * 2);
            try k.fits(dw, nd * kd / @as(usize, if (down.format == .mlx4) 2 else 1));
            try k.fits(ds, nd * (kd / 64) * 2);
            try k.fits(db, nd * (kd / 64) * 2);
            try k.fits(low, rows * nd * 2);
            if (ds.offset % 2 != 0 or db.offset % 2 != 0 or x.offset % 2 != 0) return error.Qwen4FusedBuffer;
            var pd = down;
            pd.rows = @intCast(rows);
            pd.reserved0 = lanesForm(down, &.{ x, dw });
            var pi: wo.Params = pd;
            var ni: usize = 0;
            if (inject) |p| {
                ni = @intCast(p.n);
                try k.fits(iw.?, ni * kd * 2);
                try k.fits(inj.?, rows * ni * 2);
                if (iw.?.offset % 2 != 0) return error.Qwen4FusedBuffer;
                pi = p;
                pi.rows = @intCast(rows);
            }
            // Deep: 4 columns a threadgroup, their groups over its simdgroups (at most 256 groups).
            const split = deep(1) and kd / 64 <= 256;
            const down_groups = if (split) (nd + 3) / 4 else (nd + 31) / 32;
            const f: DownInject = .{ .streams = @intCast(k.streams), .down_groups = @intCast(down_groups), .inject = @intFromBool(inject != null) };
            const fk: ?Four = if (down.format == .mlx4) k.four.? else null;
            e.setPipeline(if (fk) |four| (if (split) four.down_inject_deep else four.down_inject) else if (split) k.down_inject_deep else k.down_inject);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(dw.buffer, dw.offset, 1);
            e.setBuffer(ds.buffer, ds.offset, 2);
            e.setBuffer(db.buffer, db.offset, 3);
            e.setBuffer(low.buffer, low.offset, 4);
            e.setBytes(std.mem.asBytes(&pd), 5);
            // Without an inject the inject bindings name the down ones (never read).
            const wiv = iw orelse dw;
            const injv = inj orelse low;
            e.setBuffer(wiv.buffer, wiv.offset, 6);
            e.setBuffer(injv.buffer, injv.offset, 7);
            e.setBytes(std.mem.asBytes(&pi), 8);
            e.setBytes(std.mem.asBytes(&f), 9);
            e.dispatchGroups(metal.Size.of(down_groups + ni, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }
        /// h [rows, streams * hidden] (in place).
        pub fn encodeWbNorm(k: *const Self, e: metal.ComputeEncoder, rows: usize, h: View, branch: ?View, injection: ?View, weight: View, sums: View, normed: View, eps: f32, round_mid: bool) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (rows == 0 or rows > 2048 or (branch == null) != (injection == null) or !std.math.isFinite(eps) or eps <= 0) return error.Qwen4FusedShape;
            const wide = k.hidden * k.streams;
            try k.fits(h, rows * wide * 2);
            try k.fits(weight, wide * 4);
            try k.fits(sums, rows * (k.hidden / 256) * k.streams * 4);
            try k.fits(normed, rows * wide * 2);
            if (branch) |b| try k.fits(b, rows * k.hidden * 2);
            if (injection) |i| try k.fits(i, rows * k.streams * 2);
            const f: WbNorm = .{ .writeback = @intFromBool(branch != null), .round_mid = @intFromBool(round_mid), .eps = eps };
            const wide_tg = if (rows >= 32 or deep(2)) k.wb_norm_wide else null;
            e.setPipeline(wide_tg orelse k.wb_norm);
            e.setBuffer(h.buffer, h.offset, 0);
            const bv = branch orelse h;
            const iv = injection orelse h;
            e.setBuffer(bv.buffer, bv.offset, 1);
            e.setBuffer(iv.buffer, iv.offset, 2);
            e.setBuffer(weight.buffer, weight.offset, 3);
            e.setBuffer(sums.buffer, sums.offset, 4);
            e.setBuffer(normed.buffer, normed.offset, 5);
            e.setBytes(std.mem.asBytes(&f), 6);
            e.dispatchGroups(metal.Size.of(1, rows, 1), metal.Size.of(if (wide_tg != null) 1024 else 256, 1, 1));
            e.barrier();
        }
        /// 8-bit codes, or 4-bit ones when `loadFour` has run; BF16 scale and bias per 64.
        fn coded(k: *const Self, p: wo.Params) bool {
            const format = p.format == .mlx8 or (p.format == .mlx4 and k.four != null);
            return format and p.group == 64 and p.scale_kind == .bf16 and @rem(p.k, 64) == 0;
        }
        /// Whether the up projection (mlx8, or mlx4 with `loadFour`) and the mix fit qwen4_hc_up_mix.
        pub fn upMixFits(k: *const Self, up: wo.Params) bool {
            const kernel = if (up.format == .mlx4) (if (k.four) |f| f.up_mix else null) else k.up_mix;
            return k.coded(up) and kernel != null and k.streams == 4 and @as(usize, @intCast(up.n)) == k.streams * k.hidden;
        }
        fn mlx8Views(k: *const Self, p: wo.Params, w: View, s: View, b: View) !void {
            const n: usize = @intCast(p.n);
            const kk: usize = @intCast(p.k);
            try k.fits(w, n * kk / @as(usize, if (p.format == .mlx4) 2 else 1));
            try k.fits(s, n * (kk / 64) * 2);
            try k.fits(b, n * (kk / 64) * 2);
            if (s.offset % 2 != 0 or b.offset % 2 != 0) return error.Qwen4FusedBuffer;
        }
        /// mixed [rows, hidden] = hc mix(up . low, normed [rows, streams * hidden]).
        pub fn encodeUpMix(k: *const Self, e: metal.ComputeEncoder, rows: usize, low: View, w: View, s: View, b: View, up: wo.Params, normed: View, mixed: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (!k.upMixFits(up) or rows == 0 or rows > 128) return error.Qwen4FusedShape;
            try k.mlx8Views(up, w, s, b);
            try k.fits(low, rows * @as(usize, @intCast(up.k)) * 2);
            try k.fits(normed, rows * k.streams * k.hidden * 2);
            try k.fits(mixed, rows * k.hidden * 2);
            var p = up;
            p.rows = @intCast(rows);
            p.reserved0 = lanesForm(up, &.{ low, w });
            e.setPipeline(if (up.format == .mlx4) k.four.?.up_mix.? else k.up_mix.?);
            e.setBuffer(low.buffer, low.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(b.buffer, b.offset, 3);
            e.setBuffer(normed.buffer, normed.offset, 4);
            e.setBuffer(mixed.buffer, mixed.offset, 5);
            e.setBytes(std.mem.asBytes(&p), 6);
            e.dispatchGroups(metal.Size.of(k.hidden / 8, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }
        /// Whether gate and up (mlx8, or mlx4 with `loadFour`; the same shape and format) fit qwen4_gate_up_act.
        pub fn gateUpFits(k: *const Self, gate: wo.Params, up: wo.Params) bool {
            return k.coded(gate) and k.coded(up) and gate.format == up.format and gate.n == up.n and gate.k == up.k;
        }
        /// act [rows, n] = bf16(silu(gate . x) * (up . x)).
        pub fn encodeGateUpAct(k: *const Self, e: metal.ComputeEncoder, rows: usize, x: View, gate: wo.Params, gw: View, gs: View, gb: View, up: wo.Params, uw: View, us: View, ub: View, act: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (!k.gateUpFits(gate, up) or rows == 0 or rows > 128) return error.Qwen4FusedShape;
            try k.mlx8Views(gate, gw, gs, gb);
            try k.mlx8Views(up, uw, us, ub);
            const n: usize = @intCast(gate.n);
            try k.fits(x, rows * @as(usize, @intCast(gate.k)) * 2);
            try k.fits(act, rows * n * 2);
            var p = gate;
            p.rows = @intCast(rows);
            p.reserved0 = lanesForm(gate, &.{ x, gw, uw });
            e.setPipeline(if (gate.format == .mlx4) k.four.?.gate_up_act else k.gate_up_act);
            for ([_]View{ x, gw, gs, gb, uw, us, ub, act }, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
            e.setBytes(std.mem.asBytes(&p), 8);
            e.dispatchGroups(metal.Size.of((n + 15) / 16, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }
        /// logits [2 rows, experts + 1] f32: rows 0 .. rows - 1 from (router, gate), the rest from (router2, gate2).
        pub fn encodeRouterPair(k: *const Self, e: metal.ComputeEncoder, rows: usize, width: usize, experts: usize, x: View, router: View, gate: View, router2: View, gate2: View, logits: View) !void {
            if (e.deviceId() != k.device.id) return error.Qwen4FusedContext;
            if (rows == 0 or width == 0 or experts == 0) return error.Qwen4FusedShape;
            try k.fits(x, rows * width * 2);
            for ([_]View{ router, router2 }) |r| try k.fits(r, experts * width * 2);
            for ([_]View{ gate, gate2 }) |g| try k.fits(g, width * 2);
            try k.fits(logits, 2 * rows * (experts + 1) * 4);
            e.setPipeline(k.router_pair);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(router.buffer, router.offset, 1);
            e.setBuffer(gate.buffer, gate.offset, 2);
            e.setBuffer(logits.buffer, logits.offset, 3);
            const a: RouterPair = .{ .k = @intCast(width), .experts = @intCast(experts), .rows = @intCast(rows) };
            e.setBytes(std.mem.asBytes(&a), 4);
            e.setBuffer(router2.buffer, router2.offset, 5);
            e.setBuffer(gate2.buffer, gate2.offset, 6);
            e.dispatchGroups(metal.Size.of(experts + 1, rows, 2), metal.Size.of(32, 1, 1));
        }
    };
}
