//! Binary64 host reference for the Metal safetensors routed experts: routing plan, NVFP4/FP8 dequant and forward.
const std = @import("std");
const sf = @import("safetensors_moe.zig");
const layout = @import("metal_sf_layout.zig");
const core = @import("core");
const st = core.safetensors;
const e2m1 = core.quant.nvfp4.e2m1;
const e4m3 = core.quant.fp8.e4m3;

pub const Error = error{ Qwen4RouterShape, Qwen4RouterExpert, Qwen4MetalExpertTensor, Qwen4MetalExpertValue };

/// One grouped item: an expert and at most `layout.group` consecutive members of its run.
pub const Item = extern struct { expert: u32, start: u32, len: u32 };

/// Caller-owned plan storage sized by `layout.planLayout`.
pub const Plan = struct {
    counts: []u32,
    offsets: []u32,
    members: []u32,
    items: []Item,
    n_items: usize = 0,
};

/// Group routed pairs by expert, stable in pair order; `ids` is rows x top. A refusal writes nothing.
pub fn buildPlan(ids: []const u32, rows: usize, top: usize, experts: usize, plan: *Plan) Error!void {
    const shape = layout.planLayout(rows, experts, top) catch return error.Qwen4RouterShape;
    if (ids.len != shape.pairs or plan.counts.len != experts or plan.offsets.len != experts + 1) return error.Qwen4RouterShape;
    if (plan.members.len != shape.pairs or plan.items.len != shape.item_cap) return error.Qwen4RouterShape;
    for (0..rows) |r| {
        const row = ids[r * top ..][0..top];
        for (row, 0..) |e, i| {
            if (e >= experts) return error.Qwen4RouterExpert;
            for (row[0..i]) |prior| if (prior == e) return error.Qwen4RouterExpert;
        }
    }
    @memset(plan.counts, 0);
    for (ids) |e| plan.counts[e] += 1;
    plan.offsets[0] = 0;
    for (plan.counts, 0..) |c, e| plan.offsets[e + 1] = plan.offsets[e] + c;
    const fill = plan.offsets[0..experts];
    for (ids, 0..) |e, p| {
        plan.members[fill[e]] = @intCast(p);
        fill[e] += 1;
    }
    for (0..experts) |e| fill[e] -= plan.counts[e];
    var n: usize = 0;
    for (plan.counts, 0..) |c, e| {
        var j: u32 = 0;
        while (j < c) : (j += layout.group) {
            plan.items[n] = .{ .expert = @intCast(e), .start = plan.offsets[e] + j, .len = @min(layout.group, c - j) };
            n += 1;
        }
    }
    plan.n_items = n;
}

/// One projection's stored bytes as a kernel reads them: codes, scale table and (NVFP4) the f32 global scale.
pub const Proj = struct {
    fmt: sf.Format,
    n: usize,
    k: usize,
    weight: []const u8,
    scale: []const u8,
    scale_dtype: st.DType = .f8_e4m3,
    global: f32 = 1,

    /// Refuse wrong byte counts, NaN codes or scales, and a global scale that is not finite and positive.
    pub fn check(p: Proj) Error!void {
        switch (p.fmt) {
            .nvfp4 => {
                if (p.k % 32 != 0 or p.weight.len != p.n * p.k / 2 or p.scale.len != p.n * p.k / 16) return error.Qwen4MetalExpertTensor;
                if (p.scale_dtype != .f8_e4m3) return error.Qwen4MetalExpertTensor;
                if (!std.math.isFinite(p.global) or p.global <= 0) return error.Qwen4MetalExpertValue;
                for (p.scale) |b| if (std.math.isNan(e4m3(b))) return error.Qwen4MetalExpertValue;
            },
            .fp8_block128 => {
                if (p.n % 128 != 0 or p.k % 128 != 0 or p.weight.len != p.n * p.k) return error.Qwen4MetalExpertTensor;
                const blocks = (p.n / 128) * (p.k / 128);
                if (p.scale_dtype != .f32 and p.scale_dtype != .bf16) return error.Qwen4MetalExpertTensor;
                if (p.scale.len != blocks * p.scale_dtype.size()) return error.Qwen4MetalExpertTensor;
                for (p.weight) |b| if (std.math.isNan(e4m3(b))) return error.Qwen4MetalExpertValue;
                for (0..blocks) |i| if (!std.math.isFinite(scaleAt(p, i))) return error.Qwen4MetalExpertValue;
            },
            else => return error.Qwen4MetalExpertTensor,
        }
    }

    fn scaleAt(p: Proj, i: usize) f64 {
        return switch (p.scale_dtype) {
            .f8_e4m3 => e4m3(p.scale[i]),
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, p.scale[4 * i ..][0..4], .little))),
            else => @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, p.scale[2 * i ..][0..2], .little)) << 16)),
        };
    }

    /// Weight (r, c) in binary64: NVFP4 code * E4M3 group scale * global, or FP8 code * its block's scale_inv.
    pub fn at(p: Proj, r: usize, c: usize) f64 {
        if (p.fmt == .nvfp4) {
            const byte = p.weight[r * (p.k / 2) + c / 2];
            const nib: u8 = if (c & 1 == 0) byte & 0xF else byte >> 4;
            return e2m1(nib) * scaleAt(p, r * (p.k / 16) + c / 16) * @as(f64, p.global);
        }
        return e4m3(p.weight[r * p.k + c]) * scaleAt(p, (r / 128) * (p.k / 128) + c / 128);
    }

    pub fn dequant(p: Proj, out: []f64) Error!void {
        try p.check();
        if (out.len != p.n * p.k) return error.Qwen4MetalExpertTensor;
        for (0..p.n) |r| for (0..p.k) |c| {
            out[r * p.k + c] = p.at(r, c);
        };
    }

    /// y[r] = sum over c ascending of w[r][c] * x[c], in binary64.
    pub fn matvec(p: Proj, x: []const f64, y: []f64) Error!void {
        if (x.len != p.k or y.len != p.n) return error.Qwen4MetalExpertTensor;
        for (y, 0..) |*out, r| {
            var acc: f64 = 0;
            for (x, 0..) |v, c| acc += p.at(r, c) * v;
            out.* = acc;
        }
    }
};

pub const Expert = struct { gate: Proj, up: Proj, down: Proj };

/// down(silu(gate x) * up x) in binary64; `h` holds 2 x intermediate scratch values.
pub fn expertForward(e: Expert, x: []const f64, h: []f64, y: []f64) Error!void {
    const inter = e.gate.n;
    if (e.up.n != inter or e.down.k != inter or e.gate.k != x.len or e.up.k != x.len or h.len != 2 * inter) return error.Qwen4MetalExpertTensor;
    try e.gate.matvec(x, h[0..inter]);
    try e.up.matvec(x, h[inter..]);
    for (h[0..inter], h[inter..]) |*g, u| g.* = g.* / (1 + @exp(-g.*)) * u;
    try e.down.matvec(h[0..inter], y);
}

pub fn checkExperts(experts: []const Expert) Error!void {
    for (experts) |e| {
        try e.gate.check();
        try e.up.check();
        try e.down.check();
    }
}

/// Run each plan item's pairs into `pair_out` [pairs][hidden], then sum each row's slots in slot order into `out`.
pub fn routedForward(
    plan: *const Plan,
    experts: []const Expert,
    top: usize,
    route: []const f64,
    x: []const f64,
    hidden: usize,
    scratch: []f64,
    pair_out: []f64,
    out: []f64,
) Error!void {
    const pairs = plan.members.len;
    if (top == 0 or pairs % top != 0 or route.len != pairs or experts.len != plan.counts.len) return error.Qwen4RouterShape;
    const rows = pairs / top;
    if (x.len != rows * hidden or out.len != rows * hidden or pair_out.len != pairs * hidden) return error.Qwen4RouterShape;
    try checkExperts(experts);
    for (plan.items[0..plan.n_items]) |it| {
        for (plan.members[it.start..][0..it.len]) |p| {
            const row = p / top;
            try expertForward(experts[it.expert], x[row * hidden ..][0..hidden], scratch, pair_out[p * hidden ..][0..hidden]);
        }
    }
    for (0..rows) |row| {
        const dst = out[row * hidden ..][0..hidden];
        @memset(dst, 0);
        for (0..top) |slot| {
            const p = row * top + slot;
            for (dst, pair_out[p * hidden ..][0..hidden]) |*o, v| o.* += route[p] * v;
        }
    }
}
