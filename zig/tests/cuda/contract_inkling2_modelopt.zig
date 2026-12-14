//! Mini's packed NVFP4/MXFP8 expert pipeline on BF16 activations, with bit-exact and float64 references.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ink = @import("inkling2");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mo = ink.modelopt;
const experts = 8;
const slots = 8;

pub const CombineArgs = extern struct {
    experts: u64,
    pick: u64,
    weights: u64,
    out: u64,
    rows: i32,
    h: i32,
    slots: i32,
};

pub const TensorActArgs = extern struct {
    gateup: u64,
    out: u64,
    n: i32,
};

pub const Baseline = struct {
    mod: cuda.Module,
    tensor_mod: cuda.Module,
    pack: cuda.Function,
    project: cuda.Function,
    act: cuda.Function,
    combine: cuda.Function,
};

pub fn bf(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

pub fn e2m1(n: u8) f32 {
    const table = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = table[n & 7];
    return if ((n & 8) != 0) -v else v;
}

pub fn e4m3(n: u8) f32 {
    const e = (n >> 3) & 15;
    const m: f32 = @floatFromInt(n & 7);
    var v: f32 = undefined;
    if (e == 0) {
        v = m * 0x1p-9;
    } else if (e == 15 and n & 7 == 7) {
        v = std.math.nan(f32);
    } else {
        v = std.math.pow(f32, 2, @as(f32, @floatFromInt(e)) - 7) * (1 + m / 8);
    }
    return if ((n & 128) != 0) -v else v;
}

pub fn route(slot: usize) u32 {
    const ids = [8]u32{ 7, 7, 2, 5, 0, 6, 3, 4 };
    return ids[slot];
}

pub fn routeWeight(token: usize, slot: usize) f32 {
    _ = token;
    // Route order loses the unit between opposite large terms; expert order keeps it.
    return switch (slot) {
        0 => 0x1p24,
        1 => 1,
        2 => -0x1p24,
        else => 0,
    };
}

pub const test_amax: f32 = 1.0039; // bf16: 1
pub const test_den: f32 = 2696.001; // bf16: 2704

pub fn nvfp4Weight(code: u8, scale: u8) u16 {
    const factor = bf(test_amax) / bf(test_den);
    return c.toBf16(e2m1(code) * e4m3(scale) * factor);
}

pub fn ue8m0(n: u8) f32 {
    return std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, n) - 127)));
}

pub fn mxfp8Weight(code: u8, scale: u8) u16 {
    return c.toBf16(e4m3(code) * ue8m0(scale));
}

pub const Phase = enum { decode, prompt };
pub const Fault = enum { none, wrong_combine, wrong_plan, wrong_up, wrong_prompt_up, wrong_act };
pub fn rawSpec(format: mo.Format, phase: Phase, fault: Fault, tail: bool) c.Spec {
    const served = &[_]c.Shape{
        .{ .rows = 1, .n = 2304, .k = 1152 },
        .{ .rows = 2, .n = 2304, .k = 1152 },
        .{ .rows = 16, .n = 2304, .k = 1152 },
        .{ .rows = 31, .n = 2304, .k = 1152 },
        .{ .rows = 32, .n = 2304, .k = 1152 },
        .{ .rows = 129, .n = 2304, .k = 1152 },
        .{ .rows = 2048, .n = 2304, .k = 1152 },
    };
    const name = if (tail) (if (format == .nvfp4) "inkling2 Mini NVFP4 decode experts at K = 32, scales ending at their allocation" else "inkling2 Mini MXFP8 decode experts at K = 32, scales ending at their allocation") else switch (fault) {
        .none => if (format == .nvfp4)
            (if (phase == .decode) "inkling2 Mini NVFP4 decode w13/w2 tensor-core experts" else "inkling2 Mini NVFP4 prompt w13/w2 tensor-core experts")
        else
            (if (phase == .decode) "inkling2 Mini MXFP8 decode w13/w2 tensor-core experts" else "inkling2 Mini MXFP8 prompt w13/w2 tensor-core experts"),
        .wrong_combine => if (format == .nvfp4) "control: inkling2 Mini NVFP4 int32 route IDs reinterpreted as FP32 weights" else "control: inkling2 Mini MXFP8 int32 route IDs reinterpreted as FP32 weights",
        .wrong_plan => "control: inkling2 Mini MXFP8 plan routes to the next expert IDs",
        .wrong_up => "control: inkling2 Mini MXFP8 decode up projection clears the planted up-row code",
        .wrong_prompt_up => if (format == .nvfp4) "control: inkling2 Mini NVFP4 prompt up projection clears the planted up-row code" else "control: inkling2 Mini MXFP8 prompt up projection clears the planted up-row code",
        .wrong_act => "control: inkling2 Mini MXFP8 activation uses gate cap eight",
    };
    const shapes = if (tail) &[_]c.Shape{ .{ .rows = 1, .n = 32, .k = 32 }, .{ .rows = 16, .n = 32, .k = 32 } } else if (fault == .wrong_prompt_up or (fault == .none and phase == .prompt))
        served[4..]
    else if (fault == .none)
        served[0..4]
    else
        served[0..3];
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 4,
        .out = .bf16,
        .replaces = "host-dequantized BF16 tensor projections, softcapped SwiGLU, ascending FP32 routing",
        .nan = .{ .stated = "a non-finite BF16 input row propagates through its selected experts" },
        .tiles = .{ .{ .size = 16 }, .{ .size = 32 }, .{ .size = 32 } },
        .served = shapes,
        .sums = if (tail) .{ .f16 = 0, .bf16 = 0, .why = "K = 32 sums are too short to tell precisions apart; the Mini specs prove them" } else .{ .f16 = 30, .bf16 = 30 },
    };
}
fn depth(s: c.Shape) usize {
    return s.n + s.k + 2 * core.attention_range.mma_step + slots;
}
pub const ModelOpt = @import("contract_inkling2_modelopt_fixture.zig").ModelOpt;
