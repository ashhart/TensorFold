//! The qwen27 steering kernel on the GPU: the fused norm's steered row against the float64 reference.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const steer = contract.steer;

/// The kernel the family compiles for the steering launch.
const symbol = "custom_kernel_q27_norm_steer_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float_float_float";

/// The family's own norm kernel: the fused kernel's normalisation must agree with it.
const norm_symbol = "custom_kernel_q27_norm_xs_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float";

/// The width the family compiles the kernel at.
const width = steer.hidden;

/// The strength the launch carries.
const strength: f32 = 1.0;

/// The eps the norm reads.
const eps: f32 = 1e-6;

/// The rows the frame pads a call to, as the kernel's grid is sized.
fn padded(rows: usize) usize {
    return 16 * ((rows + 15) / 16);
}

/// The groups of a row that write their own partial, four threads to a group.
const xs_groups = steer.threads / 4;

/// A control's planted fault: a NaN dropped, a wrong normalisation, a contracted add, or an unguarded zero step.
const Variant = enum { production, nan, norm, contracted, unguarded };

/// Strengths whose products round, so the add's order shows: a power of two leaves every product exact.
const ordered_strengths = [_]f32{ 0.1, 0.3 };

/// One kernel this suite registers: the source it is built from and the gate its control breaks.
pub const Entry = struct {
    name: []const u8,
    variant: Variant,
    control: ?g.Gate,
};

/// Every kernel this suite registers: the launch the engine makes, and the control that breaks a gate.
pub const entries = [_]Entry{
    .{ .name = "qwen27 steer", .variant = .production, .control = null },
    .{ .name = "qwen27 steer nan control", .variant = .nan, .control = .nonfinite },
};

/// One line of the source replaced.
fn edit(a: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, text, from) orelse return error.UnknownSource;
    return std.mem.concat(a, u8, &.{ text[0..at], to, text[at + from.len ..] });
}

/// The family's source as production compiles it, with the fault a control plants.
fn source(a: std.mem.Allocator, variant: Variant) ![]u8 {
    const text = try tf.qwen27.quant_gpu.specializedSource(a, .{ .kind = .norm_steer, .k = width });
    defer a.free(text);
    return switch (variant) {
        .production => a.dupe(u8, text),
        .nan => edit(a, text, "const float v = step == 0.0f ? hv[i] : (hv[i] + step);", "const float v = isnan(hv[i]) ? 0.0f : (step == 0.0f ? hv[i] : (hv[i] + step));"),
        // The norm's own division, wrong: the row the model reads changes and the steered row does not.
        .norm => edit(a, text, "total / float(K)", "total"),
        .contracted => edit(a, text, "const float v = step == 0.0f ? hv[i] : (hv[i] + step);", "const float v = step == 0.0f ? hv[i] : fma(ALPHA, d, hv[i]);"),
        .unguarded => edit(a, text, "const float v = step == 0.0f ? hv[i] : (hv[i] + step);", "const float v = hv[i] + step;"),
    };
}

/// The plain norm's source as production compiles it, padded rows included: the launch dispatches them.
fn normSource(a: std.mem.Allocator) ![]u8 {
    return tf.qwen27.quant_gpu.specializedSource(a, .{ .kind = .norm, .k = width, .xs = true });
}

/// One kernel's device side: the rig's buffers, the reference beside them and the launch.
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    spec: c.Spec = undefined,
    s: ?steer.Steer = null,
    rows: usize = 0,
    groups: usize = 0,
    alpha: f32 = strength,
    h: rig_.Ref = undefined,
    residual: rig_.Ref = undefined,
    weight: rig_.Ref = undefined,
    epsilon: rig_.Ref = undefined,
    dims: rig_.Ref = undefined,
    dir: rig_.Ref = undefined,
    ho: rig_.Ref = undefined,
    xo: rig_.Ref = undefined,
    xs: rig_.Ref = undefined,

    const vt = g.hooks(Probe);

    pub fn deinit(p: *Probe) void {
        if (p.s) |s| s.deinit();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn kernel(p: *Probe, e: Entry) g.Kernel {
        var spec = steer.spec();
        spec.name = e.name;
        p.spec = spec;
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = e.control };
    }

    /// The buffers for a shape and a fill: the residual stream, the direction and the norm's own inputs.
    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        return p.load(shape, strength, fill, seed);
    }

    /// The buffers at `alpha`; a null fill is the rows where the add's order shows (Steer.fillOrdered).
    fn load(p: *Probe, shape: c.Shape, alpha: f32, fill: ?g.Fill, seed: u64) !bool {
        p.rig.reset();
        if (shape.n != width or shape.k != width or shape.rows == 0) return false;
        if (p.s) |s| s.deinit();
        p.s = null;
        var s = try steer.Steer.init(p.a, .{ .alpha = alpha, .rows = shape.rows, .hidden = width });
        errdefer s.deinit();
        if (fill) |f| s.fill(f, seed) else try s.fillOrdered(seed);
        p.alpha = alpha;
        p.rows = shape.rows;
        p.groups = padded(shape.rows);
        const zeros = try p.a.alloc(u16, shape.rows * width);
        defer p.a.free(zeros);
        @memset(zeros, 0);
        p.h = try p.rig.input(std.mem.sliceAsBytes(s.x));
        // The kernel adds the block's output to the residual: the residual is zero, so the row stands alone.
        p.residual = try p.rig.input(std.mem.sliceAsBytes(zeros));
        @memset(zeros, c.toBf16(1));
        p.weight = try p.rig.input(std.mem.sliceAsBytes(zeros));
        const eps_value: f32 = eps;
        p.epsilon = try p.rig.input(std.mem.asBytes(&eps_value));
        const dims = [2]i32{ @intCast(shape.rows), @intCast(p.groups) };
        p.dims = try p.rig.input(std.mem.asBytes(&dims));
        p.dir = try p.rig.input(std.mem.sliceAsBytes(s.dir));
        p.ho = try p.rig.output(shape.rows * width * 2);
        p.xo = try p.rig.scratch(shape.rows * width * 2);
        p.xs = try p.rig.scratch(xs_groups * p.groups * 4);
        p.s = s;
        return true;
    }

    /// The launch the engine makes: a threadgroup a row, the fused norm's threads.
    pub fn run(p: *Probe) !void {
        return p.runWith(p.pipe);
    }

    /// The same launch with a kernel of its own: the control's fault rides in the source it was built from.
    pub fn runWith(p: *Probe, pipe: mtl.Pipeline) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        e.setBuffer(p.h.buf, p.h.off, 0);
        e.setBuffer(p.residual.buf, p.residual.off, 1);
        e.setBuffer(p.weight.buf, p.weight.off, 2);
        e.setBuffer(p.epsilon.buf, p.epsilon.off, 3);
        e.setBuffer(p.dims.buf, p.dims.off, 4);
        e.setBuffer(p.ho.buf, p.ho.off, 5);
        e.setBuffer(p.xo.buf, p.xo.off, 6);
        e.setBuffer(p.xs.buf, p.xs.off, 7);
        e.setBuffer(p.dir.buf, p.dir.off, 8);
        e.setValue(p.alpha, 9);
        e.dispatchGroups(mtl.Size.of(1, p.groups, 1), mtl.Size.of(steer.threads, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.rows * width;
    }

    /// How many steered elements differ from the separately rounded add (the contract's kernelOut), bit for bit.
    fn unordered(p: *Probe) !usize {
        const want = try p.a.alloc(f64, p.rows * width);
        defer p.a.free(want);
        p.s.?.kernelOut(want);
        const got = p.rig.bytes(p.ho, p.rows * width * 2);
        var differ: usize = 0;
        for (want, 0..) |w, i| {
            if (std.mem.readInt(u16, got[i * 2 ..][0..2], .little) != c.toBf16(@floatCast(w))) differ += 1;
        }
        return differ;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.s.?.reference(want, mag);
    }

    pub fn bounds(p: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        _ = mag;
        p.s.?.bounds(want, allow);
    }

    /// The plain norm's normalised row: the row the fused kernel steered, normalised by the family's own kernel.
    fn plainRow(p: *Probe, pipe: mtl.Pipeline) ![]u8 {
        const plain_ho = try p.rig.scratch(p.rows * width * 2);
        const plain_xo = try p.rig.scratch(p.rows * width * 2);
        const plain_xs = try p.rig.scratch(xs_groups * p.groups * 4);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        e.setBuffer(p.ho.buf, p.ho.off, 0);
        e.setBuffer(p.residual.buf, p.residual.off, 1);
        e.setBuffer(p.weight.buf, p.weight.off, 2);
        e.setBuffer(p.epsilon.buf, p.epsilon.off, 3);
        e.setBuffer(p.dims.buf, p.dims.off, 4);
        e.setBuffer(plain_ho.buf, plain_ho.off, 5);
        e.setBuffer(plain_xo.buf, plain_xo.off, 6);
        e.setBuffer(plain_xs.buf, plain_xs.off, 7);
        e.dispatchGroups(mtl.Size.of(1, p.groups, 1), mtl.Size.of(steer.threads, 1, 1));
        try p.rig.finish(pass);
        return p.a.dupe(u8, p.rig.bytes(plain_xo, p.rows * width * 2));
    }

    /// The fused kernel's normalisation must be the plain norm kernel's normalisation of the row it steered.
    pub fn normalisedRowInvariant(p: *Probe, pipe: mtl.Pipeline) !void {
        if (p.rows == 0) return;
        const plain = try p.plainRow(pipe);
        defer p.a.free(plain);
        // The normalised row, element for element: the two kernels sum the same squares in the same order.
        const fused = p.rig.bytes(p.xo, p.rows * width * 2);
        for (0..p.rows * width) |i| {
            const a = c.fromBf16(std.mem.readInt(u16, fused[i * 2 ..][0..2], .little));
            const b = c.fromBf16(std.mem.readInt(u16, plain[i * 2 ..][0..2], .little));
            if (a == b) continue;
            if (std.math.isNan(a) and std.math.isNan(b)) continue;
            return error.FusedNormDiffersFromPlainNorm;
        }
    }

    /// The planted fault in the normalisation must show: the fused row must differ from the plain norm's row.
    pub fn normalisationFaultCaught(p: *Probe, plain_pipe: mtl.Pipeline, fault_pipe: mtl.Pipeline) !void {
        if (p.rows == 0) return;
        // The faulty kernel first, so the plain norm reads the row it steered and only the normalisation differs.
        try p.runWith(fault_pipe);
        const plain = try p.plainRow(plain_pipe);
        defer p.a.free(plain);
        const fused = p.rig.bytes(p.xo, p.rows * width * 2);
        for (0..p.rows * width) |i| {
            const a = c.fromBf16(std.mem.readInt(u16, fused[i * 2 ..][0..2], .little));
            const b = c.fromBf16(std.mem.readInt(u16, plain[i * 2 ..][0..2], .little));
            if (a == b) continue;
            if (std.math.isNan(a) and std.math.isNan(b)) continue;
            return;
        }
        return error.NormalisationFaultNotCaught;
    }
};

/// The suite's kernels: each variant's library, the probes and the kernels the gates run.
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    libs: [5]?mtl.Library = @splat(null),
    norm_lib: ?mtl.Library = null,
    norm_pipe: ?mtl.Pipeline = null,
    fault_lib: ?mtl.Library = null,
    fault_pipe: ?mtl.Pipeline = null,
    contracted_pipe: ?mtl.Pipeline = null,
    unguarded_pipe: ?mtl.Pipeline = null,

    /// The family's plain norm kernel, the one the fused kernel's normalisation must agree with.
    fn normPipeline(s: *Suite) !mtl.Pipeline {
        if (s.norm_pipe) |p| return p;
        const text = try normSource(s.a);
        defer s.a.free(text);
        const lib = try mtl.Library.fromSource(s.device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pipe = try mtl.Pipeline.init(s.device, lib, norm_symbol, false);
        s.norm_lib = lib;
        s.norm_pipe = pipe;
        return pipe;
    }

    /// The fused kernel with a fault in its normalisation: the check must catch it.
    fn faultPipeline(s: *Suite) !mtl.Pipeline {
        if (s.fault_pipe) |p| return p;
        const text = try source(s.a, .norm);
        defer s.a.free(text);
        const lib = try mtl.Library.fromSource(s.device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const pipe = try mtl.Pipeline.init(s.device, lib, symbol, false);
        s.fault_lib = lib;
        s.fault_pipe = pipe;
        return pipe;
    }

    /// Each probe at each served shape: the fused row's normalisation is the plain norm's, and the planted fault shows.
    fn normalisedRows(s: *Suite, seed: u64) !void {
        const pipe = try s.normPipeline();
        const fault = try s.faultPipeline();
        for (s.probes.items) |p| {
            // Its own launches: the gates free a kernel's buffers once they are done with it.
            defer p.rig.reset();
            for (p.spec.served, 0..) |shape, i| {
                if (!try p.prepare(shape, .random, seed +% i)) return error.RefusedServedShape;
                try p.run();
                try p.normalisedRowInvariant(pipe);
                try p.normalisationFaultCaught(pipe, fault);
            }
        }
        std.debug.print("PASS normalised: the fused kernel's row is the plain norm's row, element for element, and the planted fault shows\n", .{});
    }

    /// Where products round, every element is the separately rounded add; the contracted add differs in each one.
    fn orderedRows(s: *Suite, seed: u64) !void {
        const contracted = try s.library(.contracted);
        if (s.contracted_pipe == null) s.contracted_pipe = try mtl.Pipeline.init(s.device, contracted, symbol, false);
        var checked: usize = 0;
        for (s.probes.items) |p| {
            defer p.rig.reset();
            for (ordered_strengths) |alpha| for (p.spec.served, 0..) |shape, i| {
                if (!try p.load(shape, alpha, null, seed +% i)) return error.RefusedServedShape;
                try p.run();
                if (try p.unordered() != 0) return error.SteeredAddNotSeparatelyRounded;
                try p.runWith(s.contracted_pipe.?);
                if (try p.unordered() != p.rows * width) return error.ContractedAddNotCaught;
                checked += p.rows * width;
            };
        }
        std.debug.print("PASS ordered: {d} elements at alpha 0.1 and 0.3 are the separately rounded add, bit for bit;" ++
            " the contracted add differs in every one\n", .{checked});
    }

    /// Zero-direction and underflow zero-step rows keep `-0.0` bits; an unguarded add turns every element to `+0.0`.
    fn zeroStepRows(s: *Suite, seed: u64) !void {
        const unguarded = try s.library(.unguarded);
        if (s.unguarded_pipe == null) s.unguarded_pipe = try mtl.Pipeline.init(s.device, unguarded, symbol, false);
        const cases = [_]struct { alpha: f32, dir: f32 }{
            .{ .alpha = 1.0, .dir = 0.0 },
            .{ .alpha = 1e-25, .dir = 1e-25 },
        };
        var checked: usize = 0;
        for (s.probes.items) |p| {
            if (!std.mem.eql(u8, p.spec.name, "qwen27 steer")) continue;
            defer p.rig.reset();
            for (cases) |zc| for (p.spec.served, 0..) |shape, i| {
                if (!try p.load(shape, zc.alpha, .random, seed +% i)) return error.RefusedServedShape;
                const n = p.rows * width;
                const hb = p.rig.bytes(p.h, n * 2);
                const rb = p.rig.bytes(p.residual, n * 2);
                for (0..n) |j| {
                    std.mem.writeInt(u16, hb[j * 2 ..][0..2], 0x8000, .little);
                    std.mem.writeInt(u16, rb[j * 2 ..][0..2], 0x8000, .little);
                }
                const db = p.rig.bytes(p.dir, width * 4);
                for (0..width) |j| std.mem.writeInt(u32, db[j * 4 ..][0..4], @bitCast(zc.dir), .little);
                try p.run();
                const kept = p.rig.bytes(p.ho, n * 2);
                for (0..n) |j| if (std.mem.readInt(u16, kept[j * 2 ..][0..2], .little) != 0x8000) {
                    return error.ZeroStepLostNegativeZero;
                };
                try p.runWith(s.unguarded_pipe.?);
                const dropped = p.rig.bytes(p.ho, n * 2);
                for (0..n) |j| if (std.mem.readInt(u16, dropped[j * 2 ..][0..2], .little) != 0x0000) {
                    return error.UnguardedZeroStepNotCaught;
                };
                checked += n;
            };
        }
        std.debug.print("PASS zero-step: {d} elements across zero-direction and underflow preserve -0.0 bit for bit;" ++
            " the unguarded add drops the sign bit in every one\n", .{checked});
    }

    fn library(s: *Suite, variant: Variant) !mtl.Library {
        const at: usize = @backingInt(variant);
        if (s.libs[at]) |l| return l;
        const text = try source(s.a, variant);
        defer s.a.free(text);
        const lib = try mtl.Library.fromSource(s.device, text, mtl.CompileOptions.mlx());
        s.libs[at] = lib;
        return lib;
    }

    /// The entries `only` names, registered with the gates; with `gates`, the norm and add-order checks run here.
    pub fn collect(s: *Suite, only: ?[]const u8, gates: bool, seed: u64) !void {
        for (entries) |e| {
            if (only) |o| if (std.mem.indexOf(u8, e.name, o) == null) continue;
            try s.add(e);
        }
        if (gates and s.probes.items.len > 0) {
            try s.normalisedRows(seed);
            try s.orderedRows(seed);
            try s.zeroStepRows(seed);
        }
    }

    fn add(s: *Suite, e: Entry) !void {
        const lib = try s.library(e.variant);
        const pipe = try mtl.Pipeline.init(s.device, lib, symbol, false);
        errdefer pipe.deinit();
        try s.probes.ensureUnusedCapacity(s.a, 1);
        try s.kernels.ensureUnusedCapacity(s.a, 1);
        const p = try s.a.create(Probe);
        errdefer s.a.destroy(p);
        p.* = .{ .a = s.a, .rig = .{ .a = s.a, .device = s.device, .queue = s.queue }, .pipe = pipe };
        s.probes.appendAssumeCapacity(p);
        s.kernels.appendAssumeCapacity(p.kernel(e));
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        for (s.libs) |l| if (l) |lib| lib.deinit();
        if (s.norm_lib) |lib| lib.deinit();
        if (s.norm_pipe) |pipe| pipe.deinit();
        if (s.fault_lib) |lib| lib.deinit();
        if (s.fault_pipe) |pipe| pipe.deinit();
        if (s.contracted_pipe) |pipe| pipe.deinit();
        if (s.unguarded_pipe) |pipe| pipe.deinit();
    }
};
