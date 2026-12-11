// Norm/SwiGLU build with -DUSE_BF16; binary_vec is bf16 by default (no defines); runtime has no CPU fallback.
const std = @import("std");
const dispatch = @import("dispatch.zig");
const memory = @import("memory.zig");
const params = @import("stage1_params");
const tensor = @import("tensor.zig");
const Device = @import("device.zig").Device;
const subgroup = @import("subgroup.zig");
const norm_sg_optin = @import("norm_subgroup_optin.zig");
const Commands = @import("commands.zig").Commands;
const add_fix = @import("add_fix.zig");
const Buffer = memory.Buffer;
const Error = dispatch.Error;
const View = tensor.View;

// norm/SwiGLU: -DUSE_BF16; -DORACLE_QWEN35=Ash8c (build-time); -DPRESERVE_F32 needs shaderDenormPreserveFloat32.
pub const Shaders = struct {
    norm_bf16: []align(4) const u8,
    add_bf16: []align(4) const u8,
    add_preserve_bf16: []align(4) const u8,
    /// binary_vec.comp -DBF16_ADD_FIX, plain and preserve: the corrected add TF_VULKAN_BF16_ADD_FIX=1 selects.
    add_fix_bf16: []align(4) const u8,
    add_fix_preserve_bf16: []align(4) const u8,
    swiglu_bf16: []align(4) const u8,
    norm_f32: []align(4) const u8,
    norm_f32_in: []align(4) const u8,
    norm_bf16_in: []align(4) const u8,
    // The -DSUBGROUP_FOLD norm variants; null keeps the shared-memory tree.
    norm_bf16_sg: ?[]align(4) const u8 = null,
    norm_f32_sg: ?[]align(4) const u8 = null,
    norm_f32_in_sg: ?[]align(4) const u8 = null,
    norm_bf16_in_sg: ?[]align(4) const u8 = null,
    add_f32: []align(4) const u8,
    add_wide_bf16: []align(4) const u8,
    add_bf16_f32: []align(4) const u8,
    swiglu_f32: []align(4) const u8,
};

const dummy_bytes: u64 = 256;

/// fast_norm.comp's push block ends at `beta`: 17 words.
const norm_push_bytes: u32 = 68;
/// binary_vec.comp reads only the first nine words, the cast prefix.
const add_push_bytes: u32 = 36;
/// swiglu.comp has its own four-word block.
const SwigluParams = extern struct { count: u32 = 0, gate_offset: u32 = 0, up_offset: u32 = 0, materialize: u32 = 0 };
const swiglu_push_bytes: u32 = @sizeOf(SwigluParams);

comptime {
    if (norm_push_bytes != @offsetOf(params.Params, "beta") + 4) @compileError("fast_norm push block drifted from Params");
    if (add_push_bytes != params.cast_push_bytes) @compileError("binary_vec push block drifted from the cast prefix");
}

/// The bf16 add image for the flag and the device's DenormPreserve; absent or 0 is main's choice exactly.
pub fn addImage(shaders: Shaders, fix: bool, preserve: bool) []align(4) const u8 {
    return add_fix.image(.{ .main = shaders.add_bf16, .main_preserve = shaders.add_preserve_bf16, .fix = shaders.add_fix_bf16, .fix_preserve = shaders.add_fix_preserve_bf16 }, fix, preserve);
}

fn groups(count: u64, local: u32, max_x: u32) Error![3]u32 {
    const n = std.math.cast(u32, (count + local - 1) / local) orelse return error.TooLarge;
    return .{ @min(n, max_x), 1, 1 };
}

/// The rmsNorm kind combinations: gains stay bf16 in all four.
pub const NormVariant = enum { bf16, f32, f32_in, bf16_in };

/// (out, x, gamma) kinds -> norm pipeline, or Invalid; pure and host-tested.
pub fn normVariant(out: View, x: View, gamma: View) Error!NormVariant {
    if (gamma.kind != .bf16) return error.Invalid;
    if (x.kind == .bf16 and out.kind == .bf16) return .bf16;
    if (x.kind == .f32 and out.kind == .f32) return .f32;
    if (x.kind == .f32 and out.kind == .bf16) return .f32_in;
    if (x.kind == .bf16 and out.kind == .f32) return .bf16_in;
    return error.Invalid;
}

/// The residual add kind combinations: bf16 h+r, f32 h+r, and the two mixed transitions.
pub const AddVariant = enum { bf16, f32, wide_bf16, wide_f32 };

/// (out, a, b) kinds -> add pipeline, or Invalid; pure and host-tested.
pub fn addVariant(out: View, a: View, b: View) Error!AddVariant {
    if (out.elements != a.elements or a.elements != b.elements) return error.Invalid;
    if (a.kind == .bf16 and b.kind == .bf16 and out.kind == .bf16) return .bf16;
    if (a.kind == .f32 and b.kind == .f32 and out.kind == .f32) return .f32;
    if (a.kind == .f32 and b.kind == .bf16 and out.kind == .bf16) return .wide_bf16;
    if (a.kind == .bf16 and b.kind == .f32 and out.kind == .f32) return .wide_f32;
    return error.Invalid;
}

/// SwiGLU takes all-bf16 or all-f32 operands; mixed kinds refuse.
pub fn swigluVariant(out: View, gate: View, up: View) Error!tensor.Kind {
    if (out.elements != gate.elements or gate.elements != up.elements) return error.Invalid;
    if (out.kind != gate.kind or gate.kind != up.kind) return error.Invalid;
    if (out.kind != .bf16 and out.kind != .f32) return error.Invalid;
    return out.kind;
}

pub const NormMlp = struct {
    dev: *const Device,
    /// TF_VULKAN_BF16_ADD_FIX=1 at init: the bf16 add runs the corrected images, else main's.
    add_fix: bool,
    norm_bf16: dispatch.Pipeline,
    add_bf16: dispatch.Pipeline,
    swiglu_bf16: dispatch.Pipeline,
    norm_f32: dispatch.Pipeline,
    norm_f32_in: dispatch.Pipeline,
    norm_bf16_in: dispatch.Pipeline,
    add_f32: dispatch.Pipeline,
    add_wide_bf16: dispatch.Pipeline,
    add_wide_f32: dispatch.Pipeline,
    swiglu_f32: dispatch.Pipeline,
    // Dummy bindings cover unused fast_norm bias 2 and unmaterialized SwiGLU sigmoid/silu 3,4.
    dummy: Buffer,

    /// Builds the nine pipelines; the device must have storage16 and int16 for the bf16 paths.
    pub fn init(dev: *const Device, shaders: Shaders) Error!NormMlp {
        if (!dev.features.storage16 or !dev.features.int16) return error.MissingFeature;
        // A malformed TF_VULKAN_BF16_ADD_FIX is logged by name and refused before any device allocation.
        const fix = add_fix.fromProcess() catch return error.Invalid;
        // A malformed TF_VULKAN_NORM_SUBGROUP is refused the same way; unset or 0 keeps the tree norms.
        const sg_opt = norm_sg_optin.fromProcess() catch return error.Invalid;
        var m: NormMlp = .{
            .dev = dev,
            .add_fix = fix,
            .norm_bf16 = undefined,
            .add_bf16 = undefined,
            .swiglu_bf16 = undefined,
            .norm_f32 = undefined,
            .norm_f32_in = undefined,
            .norm_bf16_in = undefined,
            .add_f32 = undefined,
            .add_wide_bf16 = undefined,
            .add_wide_f32 = undefined,
            .swiglu_f32 = undefined,
            .dummy = try Buffer.init(dev, .device, dummy_bytes),
        };
        errdefer m.dummy.deinit();
        const sg = sg_opt and subgroup.shuffle32(dev.features, dev.v11, dev.v13);
        m.norm_bf16 = try dispatch.Pipeline.init(dev, if (sg) shaders.norm_bf16_sg orelse shaders.norm_bf16 else shaders.norm_bf16, .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer m.norm_bf16.deinit();
        m.add_bf16 = try dispatch.Pipeline.init(dev, addImage(shaders, fix, dev.v12.shaderDenormPreserveFloat32 != 0), .{ .bindings = 3, .push_bytes = add_push_bytes, .writes = 1 << 2 });
        errdefer m.add_bf16.deinit();
        m.swiglu_bf16 = try dispatch.Pipeline.init(dev, shaders.swiglu_bf16, .{ .bindings = 5, .push_bytes = swiglu_push_bytes, .writes = 1 << 2 });
        errdefer m.swiglu_bf16.deinit();
        m.norm_f32 = try dispatch.Pipeline.init(dev, if (sg) shaders.norm_f32_sg orelse shaders.norm_f32 else shaders.norm_f32, .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer m.norm_f32.deinit();
        m.norm_f32_in = try dispatch.Pipeline.init(dev, if (sg) shaders.norm_f32_in_sg orelse shaders.norm_f32_in else shaders.norm_f32_in, .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer m.norm_f32_in.deinit();
        m.norm_bf16_in = try dispatch.Pipeline.init(dev, if (sg) shaders.norm_bf16_in_sg orelse shaders.norm_bf16_in else shaders.norm_bf16_in, .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer m.norm_bf16_in.deinit();
        m.add_f32 = try dispatch.Pipeline.init(dev, shaders.add_f32, .{ .bindings = 3, .push_bytes = add_push_bytes, .writes = 1 << 2 });
        errdefer m.add_f32.deinit();
        m.add_wide_bf16 = try dispatch.Pipeline.init(dev, shaders.add_wide_bf16, .{ .bindings = 3, .push_bytes = add_push_bytes, .writes = 1 << 2 });
        errdefer m.add_wide_bf16.deinit();
        m.add_wide_f32 = try dispatch.Pipeline.init(dev, shaders.add_bf16_f32, .{ .bindings = 3, .push_bytes = add_push_bytes, .writes = 1 << 2 });
        errdefer m.add_wide_f32.deinit();
        m.swiglu_f32 = try dispatch.Pipeline.init(dev, shaders.swiglu_f32, .{ .bindings = 5, .push_bytes = swiglu_push_bytes, .writes = 1 << 2 });
        return m;
    }

    /// Destroys the pipelines and the dummy; call only after the last submission using them returned success.
    pub fn deinit(m: *NormMlp) void {
        m.norm_bf16.deinit();
        m.add_bf16.deinit();
        m.swiglu_bf16.deinit();
        m.norm_f32.deinit();
        m.norm_f32_in.deinit();
        m.norm_bf16_in.deinit();
        m.add_f32.deinit();
        m.add_wide_bf16.deinit();
        m.add_wide_f32.deinit();
        m.swiglu_f32.deinit();
        m.dummy.deinit();
    }

    fn dummyBinding(m: *const NormMlp) dispatch.Binding {
        return .{ .buffer = &m.dummy, .len = dummy_bytes };
    }

    fn normPipeline(m: *NormMlp, variant: NormVariant) *dispatch.Pipeline {
        return switch (variant) {
            .bf16 => &m.norm_bf16,
            .f32 => &m.norm_f32,
            .f32_in => &m.norm_f32_in,
            .bf16_in => &m.norm_bf16_in,
        };
    }

    /// RMSNorm of each row of x with gamma; the variant follows the bf16 or f32 views.
    pub fn rmsNorm(m: *NormMlp, cmds: *Commands, out: View, x: View, gamma: View, rows: u64, width: u64, eps: f32, timeout_ns: u64) Error!void {
        const variant = try normVariant(out, x, gamma);
        const plan = try normPlan(x.elements, out.elements, gamma.elements, rows, width, eps);
        // grid-stride row loop: a group count past the device limit still covers every row
        const g = try groups(plan.rows, 1, m.dev.properties.limits.maxComputeWorkGroupCount[0]);
        const pipe = m.normPipeline(variant);
        try pipe.bind(&.{ x.bind(), gamma.bind(), m.dummyBinding(), out.bind() });
        var p: params.Params = .{
            .count = plan.count,
            .lhs_size = plan.width, // not 1: the row-gamma read, per column
            .reduce_size = plan.width,
            .output_size = plan.rows,
        };
        p.alpha = eps;
        try pipe.run(cmds, std.mem.asBytes(&p)[0..norm_push_bytes], g, timeout_ns);
    }

    pub fn addPipeline(m: *NormMlp, variant: AddVariant) *dispatch.Pipeline {
        return switch (variant) {
            .bf16 => &m.add_bf16,
            .f32 => &m.add_f32,
            .wide_bf16 => &m.add_wide_bf16,
            .wide_f32 => &m.add_wide_f32,
        };
    }

    // Add is out-of-place; binary_vec loads 4 elements per run, so count must be %4==0 and views 16-byte aligned.
    pub fn add(m: *NormMlp, cmds: *Commands, out: View, a: View, b: View, timeout_ns: u64) Error!void {
        const variant = try addVariant(out, a, b);
        try vec4ViewsGuard(&.{ out, a, b });
        const pipe = m.addPipeline(variant);
        try pipe.bind(&.{ a.bind(), b.bind(), out.bind() });
        var p: params.Params = .{
            .count = try out.elemCount32(),
            .operation = 0, // add
            .lhs_size = try a.elemCount32(),
            .rhs_size = try b.elemCount32(),
        };
        try pipe.run(cmds, std.mem.asBytes(&p)[0..add_push_bytes], try groups(p.count, pipe.local[0], m.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }

    // SwiGLU is 4-wide, out-of-place; bindings 3/4 materialize=0; ORACLE_QWEN35 rounds once, MLX fused_chain 3 times.
    pub fn swiglu(m: *NormMlp, cmds: *Commands, out: View, gate: View, up: View, timeout_ns: u64) Error!void {
        const kind = try swigluVariant(out, gate, up);
        try vec4ViewsGuard(&.{ out, gate, up });
        const pipe = if (kind == .f32) &m.swiglu_f32 else &m.swiglu_bf16;
        try pipe.bind(&.{ gate.bind(), up.bind(), out.bind(), m.dummyBinding(), m.dummyBinding() });
        const p: SwigluParams = .{ .count = try out.elemCount32() };
        try pipe.run(cmds, std.mem.asBytes(&p), try groups(p.count, pipe.local[0], m.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }
};

fn cast32(v: u64) Error!u32 {
    return std.math.cast(u32, v) orelse error.TooLarge;
}

fn vec4Guard(elements: u64) Error!void {
    if (elements % 4 != 0) return error.Invalid;
}

/// Refuses ragged counts and non-16-byte-aligned views before 4-wide add or SwiGLU dispatch.
pub fn vec4ViewsGuard(views: []const View) Error!void {
    for (views) |v| {
        try vec4Guard(v.elements);
        if (v.byte_offset % 16 != 0) return error.Misaligned;
    }
}

/// The RMSNorm's derived geometry, or the named reason it cannot run; pure and host-tested.
pub const NormPlan = struct { rows: u32, width: u32, count: u32 };

pub fn normPlan(x_elements: u64, out_elements: u64, gamma_elements: u64, rows: u64, width: u64, eps: f32) Error!NormPlan {
    if (!std.math.isFinite(eps) or eps <= 0) return error.Invalid;
    if (rows == 0 or width == 0) return error.Invalid;
    const total = std.math.mul(u64, rows, width) catch return error.TooLarge;
    if (x_elements != total or out_elements != total) return error.Invalid;
    // A one-element bf16 gamma cannot pass View.init's word-padding rule, so no scalar form.
    if (gamma_elements != width) return error.Invalid;
    return .{
        .rows = try cast32(rows),
        .width = try cast32(width),
        .count = try cast32(total),
    };
}

const testing = std.testing;

fn fakeBuffer(len: u64) Buffer {
    return .{ .dev = undefined, .handle = null, .memory = null, .len = len, .kind = .device, .mapped = null, .coherent = false };
}

fn view(buf: *const Buffer, kind: tensor.Kind, offset: u64, elements: u64) View {
    return View.init(buf, kind, offset, elements) catch unreachable;
}

test "normVariant maps the four combinations and refuses mixed or foreign gains" {
    const buf = fakeBuffer(1 << 16);
    const bf = view(&buf, .bf16, 0, 64);
    const f3 = view(&buf, .f32, 256, 64);
    const gain = view(&buf, .bf16, 1024, 8);
    try testing.expectEqual(NormVariant.bf16, try normVariant(bf, bf, gain));
    try testing.expectEqual(NormVariant.f32, try normVariant(f3, f3, gain));
    try testing.expectEqual(NormVariant.f32_in, try normVariant(bf, f3, gain));
    try testing.expectEqual(NormVariant.bf16_in, try normVariant(f3, bf, gain));
    try testing.expectError(error.Invalid, normVariant(bf, bf, f3)); // a f32 gain is never accepted
    try testing.expectError(error.Invalid, normVariant(f3, view(&buf, .u16, 0, 64), gain));
}

test "addImage keeps main's add images with the flag off and takes the BF16_ADD_FIX pair only with it on" {
    const words = [4][1]u32{ .{1}, .{2}, .{3}, .{4} };
    var s: Shaders = undefined;
    s.add_bf16 = std.mem.sliceAsBytes(&words[0]);
    s.add_preserve_bf16 = std.mem.sliceAsBytes(&words[1]);
    s.add_fix_bf16 = std.mem.sliceAsBytes(&words[2]);
    s.add_fix_preserve_bf16 = std.mem.sliceAsBytes(&words[3]);
    try testing.expectEqual(s.add_bf16.ptr, addImage(s, false, false).ptr);
    try testing.expectEqual(s.add_preserve_bf16.ptr, addImage(s, false, true).ptr);
    try testing.expectEqual(s.add_fix_bf16.ptr, addImage(s, true, false).ptr);
    try testing.expectEqual(s.add_fix_preserve_bf16.ptr, addImage(s, true, true).ptr);
}

test "addVariant maps the four combinations and refuses mixed kinds" {
    const buf = fakeBuffer(1 << 16);
    const bf = view(&buf, .bf16, 0, 64);
    const f3 = view(&buf, .f32, 256, 64);
    try testing.expectEqual(AddVariant.bf16, try addVariant(bf, bf, bf));
    try testing.expectEqual(AddVariant.f32, try addVariant(f3, f3, f3));
    try testing.expectEqual(AddVariant.wide_bf16, try addVariant(bf, f3, bf));
    try testing.expectEqual(AddVariant.wide_f32, try addVariant(f3, bf, f3));
    try testing.expectError(error.Invalid, addVariant(f3, bf, bf)); // bf16 stream under an f32 output
    try testing.expectError(error.Invalid, addVariant(bf, bf, f3));
    try testing.expectError(error.Invalid, addVariant(bf, f3, f3));
    try testing.expectError(error.Invalid, addVariant(bf, bf, view(&buf, .bf16, 512, 32))); // torn shapes
}

test "swigluVariant takes all-bf16 or all-f32 and refuses the rest" {
    const buf = fakeBuffer(1 << 16);
    const bf = view(&buf, .bf16, 0, 64);
    const f3 = view(&buf, .f32, 256, 64);
    try testing.expectEqual(tensor.Kind.bf16, try swigluVariant(bf, bf, bf));
    try testing.expectEqual(tensor.Kind.f32, try swigluVariant(f3, f3, f3));
    try testing.expectError(error.Invalid, swigluVariant(f3, bf, bf));
    try testing.expectError(error.Invalid, swigluVariant(bf, f3, f3));
    try testing.expectError(error.Invalid, swigluVariant(bf, bf, f3));
    try testing.expectError(error.Invalid, swigluVariant(view(&buf, .u16, 0, 64), bf, bf));
}

test "normPlan derives the geometry and refuses torn rows, wrong gamma, bad eps and overflow" {
    const plan = try normPlan(4 * 8, 4 * 8, 8, 4, 8, 1e-6);
    try testing.expectEqual(@as(u32, 4), plan.rows);
    try testing.expectEqual(@as(u32, 8), plan.width);
    try testing.expectEqual(@as(u32, 32), plan.count);
    try testing.expectError(error.Invalid, normPlan(4 * 8, 4 * 8 + 1, 8, 4, 8, 1e-6));
    try testing.expectError(error.Invalid, normPlan(4 * 8, 4 * 8, 7, 4, 8, 1e-6));
    try testing.expectError(error.Invalid, normPlan(4 * 8, 4 * 8, 8, 4, 8, 0));
    try testing.expectError(error.Invalid, normPlan(4 * 8, 4 * 8, 8, 4, 8, std.math.inf(f32)));
    try testing.expectError(error.Invalid, normPlan(0, 0, 8, 0, 8, 1e-6));
    try testing.expectError(error.TooLarge, normPlan(1 << 32, 1 << 32, 1 << 32, 1, 1 << 32, 1e-6)); // width past u32
    try testing.expectError(error.TooLarge, normPlan(1 << 32, 1 << 32, 1 << 16, 1 << 16, 1 << 16, 1e-6)); // past u32
}

test "the four-wide gate refuses ragged element counts and non-16-byte-aligned views" {
    try testing.expectError(error.Invalid, vec4Guard(6));
    try vec4Guard(8);
    const buf = fakeBuffer(1024);
    const aligned = view(&buf, .bf16, 16, 8);
    try vec4ViewsGuard(&.{ aligned, view(&buf, .f32, 32, 8) });
    try testing.expectError(error.Misaligned, vec4ViewsGuard(&.{ aligned, view(&buf, .bf16, 4, 8) }));
    try testing.expectError(error.Misaligned, vec4ViewsGuard(&.{ aligned, view(&buf, .f32, 8, 8) }));
    try testing.expectError(error.Invalid, vec4ViewsGuard(&.{view(&buf, .bf16, 16, 6)}));
}
