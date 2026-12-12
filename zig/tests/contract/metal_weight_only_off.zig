//! Actual default projection outputs against the frozen main constructor and Metal shader.
const std = @import("std");
const m = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const ct = @import("contract");
const rig = @import("rig.zig");
const common = tf.weight_only_contract;
const A = tf.weight_only_metal_adapter(tf.weight_only, m);
const Main = @import("../fixtures/weight_only_metal_main.zig").Adapter(tf.weight_only, m);

const Backend = struct {
    pub const name = "metal frozen-main off";
    pub const Rig = rig.Rig;
    current: *A.Kernels,
    main: *Main.Kernels,
    views: [5]A.View = undefined,
    baseline: Main.View = undefined,
    pub fn bind(b: *Backend, r: *Rig, f: common.Fixture) !void {
        for ([_][]const u8{ std.mem.sliceAsBytes(f.x), f.weight, f.scales, f.biases }, 0..) |bytes, i| {
            const ref = try r.input(bytes);
            b.views[i] = .{ .buffer = ref.buf, .offset = ref.off, .len = bytes.len };
        }
        const size = (try tf.weight_only.validate(f.p)).out;
        const out = try r.output(size);
        b.views[4] = .{ .buffer = out.buf, .offset = out.off, .len = size };
        const baseline = try r.scratch(size);
        b.baseline = .{ .buffer = baseline.buf, .offset = baseline.off, .len = size };
    }
    pub fn launch(b: *Backend, r: *Rig, p: tf.weight_only.Params, _: common.Control, _: c_int) !void {
        if (b.current.split != null or b.current.split_bad_groups != null or b.current.count != 1)
            return error.WeightOnlyOffConstructorChanged;
        const pass = r.begin();
        b.current.encode(pass.e, p, b.views[0], b.views[1], b.views[2], b.views[3], b.views[4]) catch |err| {
            try r.finish(pass);
            return err;
        };
        try r.finish(pass);
    }
};
const Case = common.Case(ct, Backend);
const vt = blk: {
    var table = ct.gates.hooks(Case);
    table.replaced = replaced;
    table.check = check;
    break :blk table;
};
fn replaced(raw: *anyopaque) ![]const u8 {
    const c: *Case = @ptrCast(@alignCast(raw));
    var input: [4]Main.View = undefined;
    for (&input, c.backend.views[0..4]) |*out, v| out.* = .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
    const pass = c.rig.begin();
    c.backend.main.encode(pass.e, c.fixture.p, input[0], input[1], input[2], input[3], c.backend.baseline) catch |err| {
        try c.rig.finish(pass);
        return err;
    };
    try c.rig.finish(pass);
    const v = c.backend.baseline;
    return v.buffer.contents()[v.offset..][0..v.len];
}
fn check(raw: *anyopaque, gate: ct.gates.Gate) !?[]const u8 {
    const c: *Case = @ptrCast(@alignCast(raw));
    const got = try c.a.dupe(u8, try c.rig.outputBytes());
    defer c.a.free(got);
    const want = try replaced(raw);
    if (got.len == 0 or got.len != want.len or got.len % 2 != 0) return "no complete frozen-main output words";
    if (!std.mem.eql(u8, got, want)) return "output bits differ from frozen main";
    if (gate == .nonfinite) {
        var planted: usize = 0;
        var i: usize = 0;
        while (i < want.len) : (i += 2) {
            const word = std.mem.readInt(u16, want[i..][0..2], .little);
            planted += @intFromBool(word & 0x7f80 == 0x7f80);
        }
        if (planted == 0 or planted == want.len / 2) return "missing mixed finite/nonfinite frozen-main outputs";
    }
    return null;
}

pub const Suite = struct {
    a: std.mem.Allocator,
    current: A.Kernels,
    main: Main.Kernels,
    cases: [common.variants.len]Case = undefined,
    pub fn create(a: std.mem.Allocator, device: m.Device, queue: m.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        const text = try A.source(a, sources.core_weight_only_body, sources.core_weight_only, false);
        defer a.free(text);
        var current = try A.Kernels.loadWithOptions(device, text, false, .{});
        errdefer current.deinit();
        const frozen = try Main.source(a, sources.core_weight_only_body, @embedFile("../fixtures/weight_only_main.metal"), false);
        defer a.free(frozen);
        var main = try Main.Kernels.loadWithOptions(device, frozen, false, .{});
        errdefer main.deinit();
        self.* = .{ .a = a, .current = current, .main = main };
        var made: usize = 0;
        errdefer for (self.cases[0..made]) |*case| case.deinit();
        for (common.variants, &self.cases) |v, *case| {
            case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .current = &self.current, .main = &self.main }, .format = v.format, .group = v.group, .scale_kind = v.scale_kind };
            made += 1;
            var kernel = case.kernel();
            kernel.spec.replaces = "frozen main Metal weight-only default";
            kernel.spec.nan = .{ .stated = "exact frozen-main bytes including NaN payloads, with mixed finite/nonfinite outputs" };
            kernel.vt = &vt;
            if (only) |needle| if (std.mem.indexOf(u8, kernel.spec.name, needle) == null) continue;
            try out.append(a, kernel);
        }
        return self;
    }
    pub fn destroy(self: *Suite) void {
        for (&self.cases) |*case| case.deinit();
        self.current.deinit();
        self.main.deinit();
        self.a.destroy(self);
    }
};
