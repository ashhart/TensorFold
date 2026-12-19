//! Fail-closed Metal WSP readout_only admission, zero-overhead tap binding, and planted shader controls.
const std = @import("std");
const wsp = @import("lanes").wsp;
const wr = @import("wsp_readout.zig");
const wm = @import("wsp_metal.zig");

/// Target model family for opt-in Metal readout_only admission.
pub const Family = enum { inkling2_mini, qwen4_moe, other };

/// Execution backend kind checked during fail-closed WSP admission.
pub const Backend = enum { metal, cuda, vulkan, cpu, hip, xpu };

/// Target engine geometry validated before binding a readout_only probe tap.
pub const Geometry = struct {
    family: Family,
    backend: Backend,
    layers: u32,
    hidden: u32,
    max_rows: u32,
};

/// Admission request combining explicit readout_only intent and an optional readout plan.
pub const Request = struct {
    readout_only: bool = true,
    mode: wr.Mode = .dot,
    readout: ?wsp.Readout = null,
};

/// Reference Metal profile expected for an admitted family, or null when unsupported.
pub fn profileFor(family: Family) ?wm.Profile {
    return switch (family) {
        .inkling2_mini => wm.Profile.inkling2_mini,
        .qwen4_moe => wm.Profile.qwen4_moe,
        .other => null,
    };
}

/// Validated Metal readout_only session admission ready to bind against a caller-owned sink.
pub const Admission = struct {
    family: Family,
    profile: wm.Profile,
    max_rows: u32,
    plan: wr.Plan,
};

/// Fail-closed admission: null readout returns null with zero work; unsupported backends/families refuse.
pub fn admit(req: Request, geom: Geometry) !?Admission {
    const readout = req.readout orelse {
        if (!req.readout_only) return error.WspSteeringUnsupported;
        return null;
    };
    if (!req.readout_only) return error.WspSteeringUnsupported;
    if (geom.backend != .metal) return error.WspUnsupportedBackend;
    const prof = profileFor(geom.family) orelse return error.WspUnsupportedFamily;
    if (geom.layers != prof.layers or geom.hidden != prof.hidden) return error.WspGeometryMismatch;
    if (geom.max_rows == 0) return error.WspRowCount;
    const plan = try wr.Plan.init(.{
        .readout_only = true,
        .mode = req.mode,
        .readout = readout,
    }, geom.layers, geom.hidden);
    return .{
        .family = geom.family,
        .profile = prof,
        .max_rows = geom.max_rows,
        .plan = plan,
    };
}

/// Stack scratch cap for zero-heap-allocation tapping on decode/small-verify batches.
const inline_out_cap: usize = 512;

/// Session-scoped read-only Metal tap bound to an admitted plan and caller-owned bounded sink.
pub const BoundTap = struct {
    admission: Admission,
    sink: *wr.Sink,
    allocator: std.mem.Allocator,
    dispatches: u64 = 0,
    rows_tapped: u64 = 0,

    pub fn init(admission: Admission, sink: *wr.Sink, allocator: std.mem.Allocator) BoundTap {
        return .{ .admission = admission, .sink = sink, .allocator = allocator };
    }

    /// Read-only tap hook: null hook is a single-pointer no-op allocating nothing and touching no rows.
    pub inline fn tapBf16(
        hook: ?*BoundTap,
        layer: u32,
        first_token: u64,
        rows: []const u16,
        row_count: u32,
    ) !usize {
        const self = hook orelse return 0;
        return self.runBf16(layer, first_token, rows, row_count);
    }

    fn runBf16(self: *BoundTap, layer: u32, first_token: u64, rows: []const u16, row_count: u32) !usize {
        if (layer != self.admission.plan.layer) return 0;
        const dp = try wm.DispatchPlan.init(&self.admission.plan, row_count, self.admission.max_rows);
        var stack_buf: [inline_out_cap]f32 = undefined;
        const heap_buf: ?[]f32 = if (dp.out_elems > inline_out_cap) try self.allocator.alloc(f32, dp.out_elems) else null;
        defer if (heap_buf) |buf| self.allocator.free(buf);
        const out = if (heap_buf) |buf| buf else stack_buf[0..dp.out_elems];
        const ran = try wm.emulateBf16(&self.admission.plan, layer, rows, row_count, out, true);
        if (!ran) return 0;
        const n_probes = self.admission.plan.probes.len;
        for (0..row_count) |r| {
            for (0..n_probes) |pi| {
                self.sink.push(.{
                    .token = first_token + r,
                    .layer = layer,
                    .probe = @intCast(pi),
                    .mode = self.admission.plan.mode,
                    .value = out[r * n_probes + pi],
                });
            }
        }
        self.dispatches += 1;
        self.rows_tapped += row_count;
        return dp.out_elems;
    }
};

// A null tap hook carries no tag byte and compiles to one pointer compare on default serving paths.
comptime {
    std.debug.assert(@sizeOf(?*BoundTap) == @sizeOf(*BoundTap));
}

/// Planted single-anchor source mutations for zig/kernels/metal/core/wsp_readout.metal contract tests.
pub const Mutation = enum {
    none,
    drop_readout_guard_bf16,
    drop_readout_guard_f32,
    drop_const_rows_bf16,
    flip_dot_bias_sign,
    skip_simd_lane16,

    const Edit = struct { from: []const u8, to: []const u8 };

    pub fn label(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .drop_readout_guard_bf16 => "control: wsp_readout bf16 drops readout_only guard",
            .drop_readout_guard_f32 => "control: wsp_readout f32 drops readout_only guard",
            .drop_const_rows_bf16 => "control: wsp_readout bf16 drops const device rows qualifier",
            .flip_dot_bias_sign => "control: wsp_readout dot subtracts dot_sum from bias",
            .skip_simd_lane16 => "control: wsp_readout simd reduction skips lane-16 fold",
        };
    }

    fn edit(m: Mutation) Edit {
        return switch (m) {
            .none, .drop_readout_guard_bf16, .drop_readout_guard_f32 => unreachable,
            .drop_const_rows_bf16 => .{
                .from = "const device bfloat* rows [[buffer(0)]],",
                .to = "device bfloat* rows [[buffer(0)]],",
            },
            .flip_dot_bias_sign => .{
                .from = "if (mode == 0u) return bias + dot_sum;",
                .to = "if (mode == 0u) return bias - dot_sum;",
            },
            .skip_simd_lane16 => .{
                .from = "v += simd_shuffle_down(v, 16);",
                .to = "v += simd_shuffle_down(v, 8);",
            },
        };
    }
};

/// Apply one planted control edit to wsp_readout.metal; refuses missing or duplicate anchors.
pub fn applyControl(a: std.mem.Allocator, source: []const u8, m: Mutation) ![]u8 {
    if (m == .none) return a.dupe(u8, source);
    if (m == .drop_readout_guard_bf16 or m == .drop_readout_guard_f32) {
        const fn_sym = if (m == .drop_readout_guard_bf16) wm.symbols.bf16 else wm.symbols.f32_rows;
        const fn_at = std.mem.indexOf(u8, source, fn_sym) orelse return error.ControlEditMissing;
        const fn_end = if (m == .drop_readout_guard_bf16)
            (std.mem.indexOf(u8, source[fn_at..], wm.symbols.f32_rows) orelse source.len - fn_at) + fn_at
        else
            source.len;
        const needle = "if (!p.readout_only || gid.x >= p.probe_count || gid.y >= p.row_count) return;";
        if (std.mem.count(u8, source[fn_at..fn_end], needle) != 1) return error.ControlEditMissing;
        const rel = std.mem.indexOf(u8, source[fn_at..fn_end], needle).?;
        const at = fn_at + rel;
        const repl = "if (gid.x >= p.probe_count || gid.y >= p.row_count) return;";
        var out = try a.alloc(u8, source.len - needle.len + repl.len);
        @memcpy(out[0..at], source[0..at]);
        @memcpy(out[at..][0..repl.len], repl);
        @memcpy(out[at + repl.len ..], source[at + needle.len ..]);
        return out;
    }
    const e = m.edit();
    if (std.mem.count(u8, source, e.from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, source, e.from, e.to);
}

/// Static kernel-contract verification on wsp_readout.metal source without requiring a Metal compiler.
pub fn verifyShaderSource(source: []const u8) !void {
    if (std.mem.indexOf(u8, source, wm.symbols.bf16) == null) return error.WspShaderSymbolMissing;
    if (std.mem.indexOf(u8, source, wm.symbols.f32_rows) == null) return error.WspShaderSymbolMissing;
    if (std.mem.count(u8, source, "const device bfloat* rows [[buffer(0)]],") != 1) return error.WspMutableHiddenRows;
    if (std.mem.count(u8, source, "const device float* rows [[buffer(0)]],") != 1) return error.WspMutableHiddenRows;
    if (std.mem.count(u8, source, "if (!p.readout_only || gid.x >= p.probe_count || gid.y >= p.row_count) return;") != 2) {
        return error.WspReadoutGuardMissing;
    }
    if (std.mem.count(u8, source, "if (mode == 0u) return bias + dot_sum;") != 1) return error.WspFinalizeCorrupted;
    if (std.mem.count(u8, source, "v += simd_shuffle_down(v, 16);") != 1) return error.WspSimdReduceCorrupted;
    if (std.mem.count(u8, source, "i += 128u") != 2) return error.WspThreadgroupStrideCorrupted;
}

fn simdReduceControl(lanes: *[32]f32, skip_16: bool) f32 {
    if (skip_16) {
        for (0..32) |lane| if (lane + 8 < 32) {
            lanes[lane] += lanes[lane + 8];
        };
    } else {
        for (0..32) |lane| if (lane + 16 < 32) {
            lanes[lane] += lanes[lane + 16];
        };
    }
    var step: usize = 8;
    while (step > 0) : (step >>= 1) {
        for (0..32) |lane| {
            if (lane + step < 32) lanes[lane] += lanes[lane + step];
        }
    }
    return lanes[0];
}

/// Host oracle for planted runtime faults matching Mutation variants against clean emulateBf16.
pub fn emulateControlBf16(
    plan: *const wr.Plan,
    layer: u32,
    rows: []const u16,
    row_count: u32,
    out: []f32,
    readout_only: bool,
    m: Mutation,
) !bool {
    if (m == .none) return wm.emulateBf16(plan, layer, rows, row_count, out, readout_only);
    const ignore_guard = m == .drop_readout_guard_bf16;
    if (!ignore_guard and !readout_only) return false;
    if (layer != plan.layer) return false;
    const expected_in = std.math.mul(usize, row_count, plan.width) catch return error.WspProbeWidth;
    if (rows.len != expected_in) return error.WspProbeWidth;
    const expected_out = std.math.mul(usize, row_count, plan.probes.len) catch return error.WspOutput;
    if (out.len != expected_out) return error.WspOutput;
    for (rows) |v| {
        const f: f32 = @bitCast(@as(u32, v) << 16);
        if (!std.math.isFinite(f)) return error.WspNonFiniteRow;
    }
    const skip_16 = m == .skip_simd_lane16;
    const flip_sign = m == .flip_dot_bias_sign;
    for (0..row_count) |r| {
        const row = rows[r * plan.width ..][0..plan.width];
        for (plan.probes, 0..) |probe, pi| {
            var sg_dot: [4]f32 = @splat(0);
            var sg_x2: [4]f32 = @splat(0);
            for (0..4) |sg| {
                var lane_dot: [32]f32 = @splat(0);
                var lane_x2: [32]f32 = @splat(0);
                for (0..32) |lane| {
                    const tid = sg * 32 + lane;
                    var i: usize = tid;
                    var acc_d: f32 = 0;
                    var acc_x: f32 = 0;
                    while (i < plan.width) : (i += wm.threads_per_group) {
                        const xv: f32 = @bitCast(@as(u32, row[i]) << 16);
                        acc_d += xv * probe.weights[i];
                        if (plan.mode == .cosine) acc_x += xv * xv;
                    }
                    lane_dot[lane] = acc_d;
                    lane_x2[lane] = acc_x;
                }
                sg_dot[sg] = simdReduceControl(&lane_dot, skip_16);
                if (plan.mode == .cosine) sg_x2[sg] = simdReduceControl(&lane_x2, skip_16);
            }
            const total_dot = ((sg_dot[0] + sg_dot[1]) + sg_dot[2]) + sg_dot[3];
            const total_x2 = if (plan.mode == .cosine) (((sg_x2[0] + sg_x2[1]) + sg_x2[2]) + sg_x2[3]) else 0;
            const norm_f32: f32 = @floatCast(plan.norms[pi]);
            out[r * plan.probes.len + pi] = switch (plan.mode) {
                .dot => if (flip_sign) probe.bias - total_dot else probe.bias + total_dot,
                .projection => total_dot / norm_f32,
                .cosine => blk: {
                    const denom = norm_f32 * @sqrt(total_x2);
                    if (!(denom > 0)) return error.WspZeroRow;
                    break :blk std.math.clamp(total_dot / denom, -1.0, 1.0);
                },
            };
        }
    }
    return true;
}
