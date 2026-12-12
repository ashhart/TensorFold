//! Qwen4's Metal projection at the Ultra shapes: today's scalar body and the wide body, every format and control.
const std = @import("std");
const metal = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const common = tf.weight_only_contract;
const api = tf.weight_only_wide.Adapter(tf.weight_only, metal);
/// Ultra decode shapes plus dispatch boundaries; lm_head's width is cut to the fixture's 20480 limit.
const ultra_served = blk: {
    const edges = [_]usize{ 4, 5, 8, 128 };
    var out: [tf.weight_only_wide.ultra.len + edges.len]contract.spec.Shape = undefined;
    for (tf.weight_only_wide.ultra, 0..) |s, i| out[i] = .{ .rows = 1, .n = @min(s[0], 20480), .k = s[1] };
    for (edges, tf.weight_only_wide.ultra.len..) |rows, i| out[i] = .{ .rows = rows, .n = 7, .k = 128 };
    const held = out;
    break :blk &held;
};
fn Backend(comptime body: tf.weight_only_wide.Body) type {
    return struct {
        const Self = @This();
        pub const name = "metal " ++ @tagName(body) ++ "-ultra";
        pub const Rig = rig_.Rig;
        pub const served = ultra_served;
        kernels: *api.Kernels,
        views: [5]api.View = undefined,
        pub fn bind(b: *Self, r: *Rig, f: common.Fixture) !void {
            for ([_][]const u8{ std.mem.sliceAsBytes(f.x), f.weight, f.scales, f.biases }, 0..) |bytes, i| {
                const ref = try r.input(bytes);
                b.views[i] = .{ .buffer = ref.buf, .offset = ref.off, .len = bytes.len };
            }
            const size = (try tf.weight_only.validate(f.p)).out;
            const ref = try r.output(size);
            b.views[4] = .{ .buffer = ref.buf, .offset = ref.off, .len = size };
        }
        pub fn launch(b: *Self, r: *Rig, p: tf.weight_only.Params, control: common.Control, repetition: c_int) !void {
            const pass = r.begin();
            b.kernels.testEncode(pass.e, body, p, b.views[0], b.views[1], b.views[2], b.views[3], b.views[4], @fromBackingInt(@backingInt(control)), repetition) catch |err| {
                try r.finish(pass);
                return err;
            };
            try r.finish(pass);
        }
    };
}
const Wide = common.Case(contract, Backend(.wide));
const Scalar = common.Case(contract, Backend(.scalar));
const per = common.variants.len * std.enums.values(common.Control).len;
pub fn text(a: std.mem.Allocator) ![]u8 {
    return api.source(a, sources.core_weight_only_body, sources.core_weight_only_wide_body, sources.core_weight_only_wide, true);
}
/// Owns both bodies' kernels and cases for the contract run.
pub const Set = struct {
    a: std.mem.Allocator,
    kernels: api.Kernels,
    wide: [per]Wide = undefined,
    scalar: [per]Scalar = undefined,
    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(contract.gates.Kernel), only: ?[]const u8) !*Set {
        const scalar_text = try api.scalarSource(a, sources.core_weight_only_body, sources.core_weight_only, true);
        defer a.free(scalar_text);
        const wide_text = try text(a);
        defer a.free(wide_text);
        const s = try a.create(Set);
        errdefer a.destroy(s);
        s.* = .{ .a = a, .kernels = try api.Kernels.load(device, scalar_text, wide_text, true) };
        var i: usize = 0;
        for (common.variants) |v| for (std.enums.values(common.Control)) |control| {
            s.wide[i] = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .kernels = &s.kernels }, .format = v.format, .group = v.group, .scale_kind = v.scale_kind, .control = control };
            s.scalar[i] = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .kernels = &s.kernels }, .format = v.format, .group = v.group, .scale_kind = v.scale_kind, .control = control };
            i += 1;
        };
        for (&s.scalar) |*case| try keep(a, case.kernel(), out, only);
        for (&s.wide) |*case| try keep(a, case.kernel(), out, only);
        return s;
    }
    fn keep(a: std.mem.Allocator, kernel: contract.gates.Kernel, out: *std.ArrayList(contract.gates.Kernel), only: ?[]const u8) !void {
        if (only) |needle| if (std.mem.indexOf(u8, kernel.spec.name, needle) == null) return;
        try out.append(a, kernel);
    }
    pub fn destroy(s: *Set) void {
        for (&s.wide) |*case| case.deinit();
        for (&s.scalar) |*case| case.deinit();
        s.kernels.deinit();
        s.a.destroy(s);
    }
};
