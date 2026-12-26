//! tf_hy4_clipped_swiglu under the contract: EXL3 expert pairs' gate and up rows through the checkpoint's SwiGLU.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const bank = @import("metal_hy4_experts_bank.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const function = "tf_hy4_clipped_swiglu";
const base = "metal hy4 affine_experts " ++ function;

pub const Fault = struct { label: []const u8, what: []const u8, gate: g.Gate, edit: fl.Edit };
pub const faults = [_]Fault{
    .{ .label = "glu-silu-unrounded", .what = "the SiLU's bf16 point dropped", .gate = .shapes, .edit = .{ .kernel = function, .from = "float(bfloat(precise::divide(gate, 1.0f + precise::exp(-gate))))", .to = "precise::divide(gate, 1.0f + precise::exp(-gate))" } },
    .{ .label = "glu-nan-clipped", .what = "a NaN gate clipped to the limit", .gate = .nonfinite, .edit = .{ .kernel = function, .from = "gate != gate ? gate : min(gate, limit)", .to = "min(gate, limit)" } },
};

pub const Act = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    limit: f32,
    fault: ?Fault,
    served: [3]c.Shape,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    gate: []u16 = &.{},
    up: []u16 = &.{},
    ins: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, t: h.hy.config.Text, fault: ?Fault) !Act {
        const text = try fl.edited(a, sources.hy4_flash_affine_experts, if (fault) |f| f.edit else null);
        defer a.free(text);
        const n = t.moe_intermediate_size;
        const picks = t.num_experts_per_tok;
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .pipe = try @import("metal_hy4_route.zig").compile(device, text, function),
            .limit = t.swiglu_limit,
            .fault = fault,
            // rows are expert pairs: DFly2's window, one token, and the most one launch takes
            .served = .{ .{ .rows = h.window_rows * picks, .n = n, .k = 1 }, .{ .rows = h.decode_rows * picks, .n = n, .k = 1 }, .{ .rows = 384, .n = n, .k = 1 } },
        };
    }

    pub fn deinit(t: *Act) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }

    fn free(t: *Act) void {
        t.a.free(t.gate);
        t.a.free(t.up);
        t.gate = &.{};
        t.up = &.{};
    }

    pub fn kernel(t: *Act) g.Kernel {
        t.name = fl.named(base, if (t.fault) |f| f.what else null, &t.label);
        return .{ .spec = .{
            .name = t.name,
            .accum = .none,
            .depth = fl.noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} },
            .served = &t.served,
        }, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(Act);

    pub fn prepare(t: *Act, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 384 or shape.n == 0 or shape.k != 1) return false;
        t.rig.reset();
        t.free();
        const total = shape.rows * shape.n;
        t.gate = try t.a.alloc(u16, total);
        t.up = try t.a.alloc(u16, total);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // past the limit either way, so both clips are used
        for (t.gate, t.up) |*x, *y| {
            x.* = c.toBf16((rng.float(f32) * 2 - 1) * 1.5 * t.limit);
            y.* = c.toBf16((rng.float(f32) * 2 - 1) * 1.5 * t.limit);
        }
        if (fill == .nonfinite and shape.rows >= 4 and shape.n > 12) {
            // each value in a gate and in an up, and both infinities at one place
            for (fl.planted, 0..) |v, r| {
                t.gate[r * shape.n + 3] = c.toBf16(v);
                t.up[r * shape.n + 7] = c.toBf16(v);
            }
            t.gate[3 * shape.n + 11] = c.toBf16(fl.planted[1]);
            t.up[3 * shape.n + 11] = c.toBf16(fl.planted[2]);
        }
        t.ins[0] = try t.rig.input(std.mem.sliceAsBytes(t.gate));
        t.ins[1] = try t.rig.input(std.mem.sliceAsBytes(t.up));
        t.out = try t.rig.output(total * 2);
        return true;
    }

    pub fn run(t: *Act) !void {
        const p = t.rig.begin();
        const e = p.e;
        // metal_exl3_experts.zig's encoder: a thread a value, groups of 256
        e.setPipeline(t.pipe);
        for (t.ins, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(t.out.buf, t.out.off, 2);
        e.setValue(t.limit, 3);
        e.dispatchThreads(mtl.Size.of(t.gate.len, 1, 1), mtl.Size.of(256, 1, 1));
        try t.rig.finish(p);
    }

    pub fn count(t: *Act) usize {
        return t.gate.len;
    }

    pub fn reference(t: *Act, want: []f64, mag: []f64) !void {
        for (want, mag, t.gate, t.up) |*w, *m, x, y| {
            w.* = bank.swiglu(c.fromBf16(x), c.fromBf16(y), t.limit);
            m.* = 0;
        }
    }

    pub fn intervals(t: *Act, low: []f64, high: []f64) !void {
        for (low, high, t.gate, t.up) |*l, *hi, x, y| {
            const r = bank.swigluRange(c.fromBf16(x), 0, c.fromBf16(y), 0, t.limit);
            l.* = r.lo;
            hi.* = r.hi;
        }
    }

    pub fn bounds(t: *Act, want: []const f64, _: []const f64, allow: []f64) !void {
        try fl.allowFrom(t.a, t, want, allow);
    }
};

pub fn collect(list: *fl.List(Act), a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), t: h.hy.config.Text, only: ?[]const u8) !void {
    if (!fl.wanted(only, base)) return;
    try list.add(a, kernels, try Act.init(a, device, queue, t, null));
    for (faults) |f| try list.add(a, kernels, try Act.init(a, device, queue, t, f));
}

/// Gate 5's text for this kernel's launches, or null for another's.
pub fn limitsText(a: std.mem.Allocator, name: []const u8) !?fl.Texts {
    if (!std.mem.endsWith(u8, name, " " ++ function)) return null;
    var edit: ?fl.Edit = null;
    for (faults) |f| if (std.mem.indexOf(u8, name, f.label) != null) {
        edit = f.edit;
    };
    const text = try fl.edited(a, sources.hy4_flash_affine_experts, edit);
    return .{ .here = text, .pre_m5 = text };
}
