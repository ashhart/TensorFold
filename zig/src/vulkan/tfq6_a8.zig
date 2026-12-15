//! Native Vulkan dispatch for uniform TFP6 A8 projections.
const std = @import("std");
const c = @import("vk");
const abi = @import("tfq6_abi.zig");
const dispatch = @import("dispatch.zig");
const prepare_sg = @import("tfq6_prepare_sg.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("memory.zig").Buffer;
const Commands = @import("commands.zig").Commands;

pub const Prepare = abi.Prepare;
pub const Project = abi.Project;
pub const Error = dispatch.Error || error{InvalidEnvironment};

pub const Kind = enum(u1) {
    bf16,
    f32,

    fn bytes(k: Kind) u8 {
        return if (k == .bf16) 2 else 4;
    }
};

/// An element slice starting at byte_offset. A binding's earlier aligned bytes are never interpreted.
pub const Region = struct {
    buffer: *const Buffer,
    byte_offset: u64 = 0,

    pub fn bind(r: Region, d: *const Device, elements: u32, elem: u8) Error!struct { binding: dispatch.Binding, element_offset: u32 } {
        if (r.buffer.dev != d or r.buffer.kind != .device) return error.BadBindings;
        const w = try abi.window(r.byte_offset, elements, elem, d.properties.limits.minStorageBufferOffsetAlignment);
        const b: dispatch.Binding = .{ .buffer = r.buffer, .offset = w.offset, .len = w.bytes };
        _ = try r.buffer.descriptor(b.offset, b.len);
        return .{ .binding = b, .element_offset = w.element_offset };
    }
};

pub const Shaders = @import("tfq6_images.zig").Shaders;

pub const PrepBuffers = struct { input: Region, su: ?Region, quant: Region, scales: Region };
pub const ProjectBuffers = struct {
    weights: Region,
    weight_scales: Region,
    sv: ?Region,
    quant: Region,
    quant_scales: Region,
    output: Region,
};

pub const Ops = struct {
    dev: *const Device,
    prep: [2]dispatch.Pipeline,
    products: [2]dispatch.Pipeline,
    dummy: Buffer,
    prep_path: prepare_sg.Path,

    pub fn init(d: *const Device, s: Shaders) Error!Ops {
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        const on = try prepare_sg.fromProcess();
        const prep_path = prepare_sg.choose(on, prepareCaps(d), s.prepare_bf16_sg != null and s.prepare_f32_sg != null);
        if (on and prep_path == .shared)
            std.log.warn("TF_VULKAN_TFQ6_PREPARE_SG=1: device or bundle lacks subgroup prepare; default tree runs", .{});
        var p: Ops = .{ .dev = d, .prep = undefined, .products = undefined, .dummy = try Buffer.init(d, .device, 4), .prep_path = prep_path };
        errdefer p.dummy.deinit();
        var n_prep: usize = 0;
        errdefer for (p.prep[0..n_prep]) |*a| a.deinit();
        const prep_codes = [_][]align(4) const u8{
            prepare_sg.select(s.prepare_bf16, s.prepare_bf16_sg, prep_path),
            prepare_sg.select(s.prepare_f32, s.prepare_f32_sg, prep_path),
        };
        for (&p.prep, prep_codes) |*pipe, code| {
            pipe.* = try pipeline(d, code, .{ .bindings = 4, .push_bytes = @sizeOf(Prepare), .writes = 0b1100 });
            n_prep += 1;
        }
        var n_proj: usize = 0;
        errdefer for (p.products[0..n_proj]) |*a| a.deinit();
        for (&p.products, [_][]align(4) const u8{ s.project_bf16, s.project_f32 }) |*pipe, code| {
            pipe.* = try pipeline(d, code, .{ .bindings = 6, .push_bytes = @sizeOf(Project), .writes = 1 << 5 });
            n_proj += 1;
        }
        return p;
    }

    fn prepareCaps(d: *const Device) prepare_sg.Caps {
        const ops = d.v11.subgroupSupportedOperations;
        return .{
            .compute = d.v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT != 0,
            .basic = ops & c.VK_SUBGROUP_FEATURE_BASIC_BIT != 0,
            .arithmetic = ops & c.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT != 0,
        };
    }

    fn pipeline(d: *const Device, code: []align(4) const u8, layout: dispatch.Layout) Error!dispatch.Pipeline {
        const local = try dispatch.localSize(code);
        if (local[0] != 128 or local[1] != 1 or local[2] != 1) return error.BadWorkgroup;
        return dispatch.Pipeline.init(d, code, layout);
    }

    /// The caller fences its command stream before destroying the operators.
    pub fn deinit(p: *Ops) void {
        for (&p.prep) |*pipe| pipe.deinit();
        for (&p.products) |*pipe| pipe.deinit();
        p.dummy.deinit();
    }

    pub fn prepare(p: *Ops, cmd: *Commands, shape: Prepare, b: PrepBuffers, src: Kind, timeout_ns: u64) Error!void {
        if (cmd.dev != p.dev) return error.BadBindings;
        const plan = try shape.plan();
        const has_su = shape.tensor_flags & 1 != 0;
        if (has_su != (b.su != null)) return error.BadBindings;
        const a = try b.input.bind(p.dev, plan.input, src.bytes());
        const su = try (b.su orelse Region{ .buffer = &p.dummy }).bind(p.dev, if (has_su) shape.cols else 2, 2);
        const q = try b.quant.bind(p.dev, plan.quant, 4);
        const sc = try b.scales.bind(p.dev, plan.scale, 4);
        var push = shape;
        push.input_offset = a.element_offset;
        push.su_offset = su.element_offset;
        push.quant_offset = q.element_offset;
        push.scale_offset = sc.element_offset;
        const pipe = &p.prep[@backingInt(src)];
        try pipe.bind(&.{ a.binding, su.binding, q.binding, sc.binding });
        try pipe.run(cmd, std.mem.asBytes(&push), plan.groups, timeout_ns);
    }

    pub fn project(p: *Ops, cmd: *Commands, shape: Project, b: ProjectBuffers, dst: Kind, timeout_ns: u64) Error!void {
        if (cmd.dev != p.dev) return error.BadBindings;
        const plan = try shape.plan();
        const has_sv = shape.tensor_flags & 2 != 0;
        if (has_sv != (b.sv != null)) return error.BadBindings;
        const w = try b.weights.bind(p.dev, plan.words, 4);
        const ws = try b.weight_scales.bind(p.dev, plan.weight_scales, 2);
        const sv = try (b.sv orelse Region{ .buffer = &p.dummy }).bind(p.dev, if (has_sv) shape.out_cols else 2, 2);
        const q = try b.quant.bind(p.dev, plan.quant, 4);
        const sc = try b.quant_scales.bind(p.dev, plan.quant_scales, 4);
        const y = try b.output.bind(p.dev, plan.output, dst.bytes());
        var push = shape;
        push.weight_offset = w.element_offset;
        push.weight_scale_offset = ws.element_offset;
        push.sv_offset = sv.element_offset;
        push.quant_offset = q.element_offset;
        push.quant_scale_offset = sc.element_offset;
        push.output_offset = y.element_offset;
        const pipe = &p.products[@backingInt(dst)];
        try pipe.bind(&.{ w.binding, ws.binding, sv.binding, q.binding, sc.binding, y.binding });
        try pipe.run(cmd, std.mem.asBytes(&push), plan.groups, timeout_ns);
    }
};
