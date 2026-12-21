//! Five-gate Metal contract suite for NemoChonk committed fast GDP decode and decay_lower_bound clamping.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const bits = @import("metal_glm_bits.zig");
const rig_ = @import("rig.zig");
const nc_lib = @import("nemochonk_metallib");
const gdp_sources = @import("nemochonk_gdp_sources");

const c = contract.spec;
const g = contract.gates;

const dk: usize = 128;
const dv: usize = 64;
const nh: usize = 3;
const taps: usize = 4;
const head_ch: usize = dk + nh * dk + nh * dv;
const qkvg_per_head: usize = head_ch + dv + 1 + nh;
const eps: f32 = 1e-5;
const seg_commit: u32 = 1;

const GdpSeg = extern struct { first: u32, rows: u32, kept: u32, flags: u32, slot: u32 };
const GdpArgs = extern struct { log_rows: u32, eps: f32, h_num: u32, decay_lower_bound: f32 };
const GdpState = extern struct { S: u64, conv: u64, log_g: u64, log_k: u64, log_u: u64, log_x: u64 };
const GdpWeights = extern struct { conv_q: u64, conv_k: u64, conv_v: u64, A_log: u64, dt_bias: u64, o_norm: u64 };

// Served Flash 16x40 first (Gate 2), 5x40 (Gate 1), single-seg 2..16, multi-seg 12, and 24-head cases.
const served = [_]c.Shape{
    .{ .rows = 16, .n = 40, .k = dk },
    .{ .rows = 2, .n = 40, .k = dk },
    .{ .rows = 3, .n = 40, .k = dk },
    .{ .rows = 4, .n = 40, .k = dk },
    .{ .rows = 5, .n = 40, .k = dk },
    .{ .rows = 6, .n = 40, .k = dk },
    .{ .rows = 7, .n = 40, .k = dk },
    .{ .rows = 8, .n = 40, .k = dk },
    .{ .rows = 9, .n = 40, .k = dk },
    .{ .rows = 12, .n = 40, .k = dk },
    .{ .rows = 15, .n = 40, .k = dk },
    .{ .rows = 2, .n = 24, .k = dk },
    .{ .rows = 5, .n = 24, .k = dk },
    .{ .rows = 6, .n = 24, .k = dk },
    .{ .rows = 8, .n = 24, .k = dk },
    .{ .rows = 16, .n = 24, .k = dk },
};

const Slots = enum(u8) { qkvg, segs, conv_q, conv_k, conv_v, a_log, dt_bias, o_norm, state_s, state_conv, y, log_dummy };

fn uniform(rnd: std.Random, lo: f32, hi: f32) f32 {
    return lo + rnd.float(f32) * (hi - lo);
}

fn segCount(rows: usize) usize {
    return if (rows == 12) 2 else 1;
}

fn slotCount(rows: usize) usize {
    return segCount(rows);
}

fn isBounded(s: c.Shape) bool {
    return s.n == 40 or (s.n == 24 and s.rows == 6);
}

fn decayBound(s: c.Shape) f32 {
    return if (isBounded(s)) -20.0 else -1e30;
}

fn refAddr(r: rig_.Ref) u64 {
    return r.buf.gpuAddress() + r.off;
}

pub const Case = struct {
    control: bool,
    fast_pipe: mtl.Pipeline,
    ref_pipe: mtl.Pipeline,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, lib: mtl.Library, control: bool) !Case {
        const ref_pipe = try mtl.Pipeline.init(device, lib, "nc_gdp_dec", false);
        errdefer ref_pipe.deinit();
        if (!control) {
            return .{ .control = false, .fast_pipe = try mtl.Pipeline.init(device, lib, "nc_gdp_dec_fast", false), .ref_pipe = ref_pipe };
        }
        const raw = try gdp_sources.standalone(a);
        defer a.free(raw);
        const body = try bits.edited(
            a,
            raw,
            "void nc_gdp_dec_fast(",
            "nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound)",
            "neg_A * nc_softplus(float(qkvg_row[D_OFF + h]) + dt_b)",
        );
        defer a.free(body);
        return .{ .control = true, .fast_pipe = try bits.pipeline(device, body, "nc_gdp_dec_fast"), .ref_pipe = ref_pipe };
    }

    pub fn deinit(x: *Case) void {
        x.fast_pipe.deinit();
        x.ref_pipe.deinit();
    }

    pub fn name(control: bool) []const u8 {
        return if (control) "nemochonk gdp control: dec_fast drops decay_lower_bound" else "nemochonk gdp dec_fast nc_gdp_dec_fast";
    }

    pub fn spec(x: *const Case) c.Spec {
        return bits.spec(
            name(x.control),
            "nc_gdp_dec",
            "nc_gdp_dec's bytes in output y, updated state S, and updated conv window, NaN payloads included",
            &served,
            "nc_gdp_dec's sums in its order: 4-tap conv, householder simd dots, and o_norm",
        );
    }

    pub fn layout(_: *const Case, s: c.Shape) ?bits.Layout {
        if (s.rows < 1 or s.rows > 16 or s.k != dk) return null;
        if (s.n != 24 and s.n != 40) return null;
        const h = s.n;
        const slots = slotCount(s.rows);
        var l: bits.Layout = .{};
        _ = l.add(.input, s.rows * h * qkvg_per_head * 2, .bf16);
        _ = l.add(.input, segCount(s.rows) * @sizeOf(GdpSeg), .int);
        _ = l.add(.input, h * dk * taps * 2, .bf16);
        _ = l.add(.input, h * nh * dk * taps * 2, .bf16);
        _ = l.add(.input, h * nh * dv * taps * 2, .bf16);
        _ = l.add(.input, h * 2, .bf16);
        _ = l.add(.input, h * 2, .bf16);
        _ = l.add(.input, h * dv * 2, .bf16);
        _ = l.add(.inout, slots * h * dv * dk * 4, .f32);
        _ = l.add(.inout, slots * h * (taps - 1) * head_ch * 2, .bf16);
        _ = l.add(.output, s.rows * h * dv * 2, .bf16);
        _ = l.add(.scratch, 64, .int);
        return l;
    }

    pub fn fill(_: *const Case, s: c.Shape, f: g.Fill, seed: u64, data: [][]u8) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const h = s.n;
        const stride = h * qkvg_per_head;
        const qkvg = std.mem.bytesAsSlice(u16, data[@backingInt(Slots.qkvg)]);
        for (qkvg) |*v| v.* = bits.bf(uniform(rnd, -1.5, 1.5));
        for ([_]Slots{ .conv_q, .conv_k, .conv_v }) |slot| {
            for (std.mem.bytesAsSlice(u16, data[@backingInt(slot)])) |*v| v.* = bits.bf(uniform(rnd, -0.5, 0.5));
        }
        const a_log = std.mem.bytesAsSlice(u16, data[@backingInt(Slots.a_log)]);
        const dt_bias = std.mem.bytesAsSlice(u16, data[@backingInt(Slots.dt_bias)]);
        const o_norm = std.mem.bytesAsSlice(u16, data[@backingInt(Slots.o_norm)]);
        for (a_log) |*v| v.* = bits.bf(uniform(rnd, -0.5, 0.8));
        for (dt_bias) |*v| v.* = bits.bf(uniform(rnd, -0.8, 0.8));
        for (o_norm) |*v| v.* = bits.bf(uniform(rnd, 0.5, 1.5));
        const state_s = std.mem.bytesAsSlice(f32, data[@backingInt(Slots.state_s)]);
        for (state_s) |*v| v.* = uniform(rnd, -0.15, 0.15);
        for (std.mem.bytesAsSlice(u16, data[@backingInt(Slots.state_conv)])) |*v| v.* = bits.bf(uniform(rnd, -1.0, 1.0));
        const segs = std.mem.bytesAsSlice(GdpSeg, data[@backingInt(Slots.segs)]);
        if (s.rows == 12) {
            segs[0] = .{ .first = 0, .rows = 5, .kept = 0, .flags = seg_commit, .slot = 0 };
            segs[1] = .{ .first = 5, .rows = 7, .kept = 0, .flags = seg_commit, .slot = 1 };
        } else {
            segs[0] = .{ .first = 0, .rows = @intCast(s.rows), .kept = 0, .flags = seg_commit, .slot = 0 };
        }
        const d_off = h * (head_ch + dv);
        const b_off = d_off + h;
        const g_off = h * head_ch;
        if (isBounded(s)) {
            // Exercise decay_lower_bound=-20.0 on head 0, tail head 24 (when h=40), and last head h-1.
            const targets = [_]usize{ 0, if (h > 24) 24 else h / 2, h - 1 };
            for (targets) |hi| {
                a_log[hi] = bits.bf(0.75);
                dt_bias[hi] = bits.bf(0.5);
                for (0..s.rows) |r| {
                    qkvg[r * stride + d_off + hi] = bits.bf(20.0);
                    for (0..nh) |m| qkvg[r * stride + b_off + hi * nh + m] = bits.bf(-12.0);
                }
                for (0..slotCount(s.rows)) |sl| {
                    const base = (sl * h + hi) * (dv * dk);
                    for (state_s[base .. base + dv * dk]) |*v| v.* = uniform(rnd, -1e8, 1e8);
                }
            }
        }
        if (f == .stress or (f == .random and seed % 3 != 2)) return;
        // Plant non-finite Q/K/V/G/D/B, A_log, and dt_bias across heads 0, 24, and h-1.
        const mid_h: usize = if (h > 24) 24 else 12;
        const last_h: usize = h - 1;
        qkvg[5] = 0x7fc0; // Q NaN (head 0)
        qkvg[g_off + 3] = 0x7f80; // G +Inf (head 0)
        qkvg[d_off + mid_h] = 0x7fc0; // D NaN (tail head)
        qkvg[b_off + last_h * nh] = 0x7f80; // B +Inf (last head)
        a_log[1] = 0x7fc0; // A_log NaN
        dt_bias[mid_h - 1] = 0xff80; // dt_bias -Inf
        if (s.rows > 1) {
            qkvg[stride + h * dk + mid_h * nh * dk + 7] = 0xff80; // K -Inf (tail head)
            qkvg[stride + d_off + last_h] = 0x7f80; // D +Inf (last head)
        }
        if (s.rows > 2) {
            qkvg[2 * stride + h * (dk + nh * dk) + last_h * nh * dv + 9] = 0x7fc0; // V NaN (last head)
        }
    }

    pub fn encode(x: *const Case, e: mtl.ComputeEncoder, r: []const rig_.Ref, s: c.Shape, new: bool) void {
        const h: u32 = @intCast(s.n);
        const dummy = refAddr(r[@backingInt(Slots.log_dummy)]);
        const st = GdpState{
            .S = refAddr(r[@backingInt(Slots.state_s)]),
            .conv = refAddr(r[@backingInt(Slots.state_conv)]),
            .log_g = dummy,
            .log_k = dummy,
            .log_u = dummy,
            .log_x = dummy,
        };
        const w = GdpWeights{
            .conv_q = refAddr(r[@backingInt(Slots.conv_q)]),
            .conv_k = refAddr(r[@backingInt(Slots.conv_k)]),
            .conv_v = refAddr(r[@backingInt(Slots.conv_v)]),
            .A_log = refAddr(r[@backingInt(Slots.a_log)]),
            .dt_bias = refAddr(r[@backingInt(Slots.dt_bias)]),
            .o_norm = refAddr(r[@backingInt(Slots.o_norm)]),
        };
        const a = GdpArgs{ .log_rows = 0, .eps = eps, .h_num = h, .decay_lower_bound = decayBound(s) };
        for ([_]Slots{ .conv_q, .conv_k, .conv_v, .a_log, .dt_bias, .o_norm }) |slot| {
            e.useResource(r[@backingInt(slot)].buf, 1);
        }
        for ([_]Slots{ .state_s, .state_conv, .log_dummy }) |slot| {
            e.useResource(r[@backingInt(slot)].buf, 3);
        }
        e.setPipeline(if (new) x.fast_pipe else x.ref_pipe);
        e.setBuffer(r[@backingInt(Slots.qkvg)].buf, r[@backingInt(Slots.qkvg)].off, 0);
        e.setBuffer(r[@backingInt(Slots.y)].buf, r[@backingInt(Slots.y)].off, 1);
        e.setBuffer(r[@backingInt(Slots.segs)].buf, r[@backingInt(Slots.segs)].off, 2);
        e.setValue(st, 3);
        e.setValue(w, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(h, @intCast(segCount(s.rows)), 1), mtl.Size.of(512, 1, 1));
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*bits.Probe(Case)) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const base_len = kernels.items.len;
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        errdefer kernels.shrinkRetainingCapacity(base_len);
        var any = false;
        for ([_]bool{ false, true }) |control| {
            if (only) |text| if (std.mem.indexOf(u8, Case.name(control), text) == null) continue;
            any = true;
            break;
        }
        if (!any) return s;
        const lib = try mtl.Library.fromBytes(device, nc_lib.bytes);
        defer lib.deinit();
        for ([_]bool{ false, true }) |control| {
            if (only) |text| if (std.mem.indexOf(u8, Case.name(control), text) == null) continue;
            const p = try a.create(bits.Probe(Case));
            errdefer a.destroy(p);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .case = try Case.init(a, device, lib, control) };
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};

test "nemochonk gdp suite: a failed allocation at each step of create restores kernels" {
    if (nc_lib.bytes.len == 0) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const base = std.testing.allocator;
    var sentinel_ctx: u8 = 0x5a;
    const sentinel = g.Kernel{ .spec = undefined, .ctx = &sentinel_ctx, .vt = undefined };
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(base, .{});
        const a = failing.allocator();
        var kernels: std.ArrayList(g.Kernel) = .empty;
        var ok = false;
        {
            try kernels.ensureTotalCapacityPrecise(a, 2); // 1 sentinel + 1 slot -> growth on probe #2
            defer kernels.deinit(a);
            kernels.appendAssumeCapacity(sentinel);
            const pre_allocs = failing.allocations;
            failing.fail_index = pre_allocs + fail_index;
            failing.resize_fail_index = 0;
            const result = Suite.create(a, device, queue, &kernels, null);
            if (result) |s| {
                defer s.destroy();
                try std.testing.expectEqual(@as(usize, 3), kernels.items.len);
                try std.testing.expectEqual(@as(*anyopaque, &sentinel_ctx), kernels.items[0].ctx);
                ok = true;
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expect(failing.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 1), kernels.items.len);
                try std.testing.expectEqual(@as(*anyopaque, &sentinel_ctx), kernels.items[0].ctx);
            }
        }
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
        if (ok) break;
    }
    try std.testing.expect(fail_index >= 7);
}
