//! Flash Next's opt-in ANE pack and merge on this GPU, dispatched slice by slice as replay_prompt's shared expert does.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const common = tf.flashnext_ane_contract;
const m = common.math;

const Backend = struct {
    pub const Rig = rig_.Rig;
    a: std.mem.Allocator,
    device: mtl.Device,
    pipe: ?mtl.Pipeline = null,
    act_pipe: ?mtl.Pipeline = null,
    in: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn deinit(b: *Backend) void {
        if (b.pipe) |p| p.deinit();
        if (b.act_pipe) |p| p.deinit();
    }

    /// The pack reads x and writes every slice's plane; the merge reads the planes and writes over ACT's prior bytes.
    pub fn bind(b: *Backend, r: *Rig, f: m.Fixture) !void {
        b.in = try r.input(std.mem.sliceAsBytes(if (f.variant.kind == .pack) f.x else f.planes));
        b.out = try r.output(f.count() * 2);
        if (f.variant.kind == .merge) @memcpy(r.bytes(b.out, f.count() * 2), std.mem.sliceAsBytes(f.act));
    }

    pub fn launch(b: *Backend, r: *Rig, f: m.Fixture, control: m.Control) !void {
        if (b.pipe == null) {
            const text = try m.source(b.a, sources.flashnext_ane, f.variant.kind, control);
            defer b.a.free(text);
            b.pipe = try rig_.pipeline(b.device, text, m.function(f.variant.kind));
        }
        const geo = f.variant.geometry;
        const bound: i32 = @intCast(f.rows);
        const pass = r.begin();
        const e = pass.e;
        for (0..f.used) |si| {
            const base: i32 = @intCast(si * m.width);
            e.setPipeline(b.pipe.?);
            if (f.variant.kind == .pack) {
                e.setBuffer(b.in.buf, b.in.off, 0);
                e.setBuffer(b.out.buf, b.out.off + si * geo.hidden * m.width * 2, 1);
                e.setValue(base, 2);
                e.setValue(bound, 3);
                e.setValue(@as(u32, @intCast(geo.hidden)), 4);
                e.dispatchThreads(mtl.Size.of(m.width, geo.hidden, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setBuffer(b.in.buf, b.in.off + si * 2 * geo.columns * m.width * 2, 0);
                e.setBuffer(b.out.buf, b.out.off, 1);
                e.setValue(@as(i32, @intCast(geo.columns)), 2);
                e.setValue(base, 3);
                e.setValue(bound, 4);
                e.setValue(@as(i32, @intCast(geo.shared)), 5);
                e.dispatchThreads(mtl.Size.of(geo.columns, m.width, 1), mtl.Size.of(64, 1, 1));
            }
        }
        try r.finish(pass);
    }

    /// The stock pf_act on scratch buffers (neither inputs nor outputs of the case), read back into `out`.
    pub fn act(b: *Backend, r: *Rig, gate: []const u16, up: []const u16, out: []u16) !void {
        if (b.act_pipe == null) {
            const text = try m.actSource(b.a, sources.flashnext_prompt);
            defer b.a.free(text);
            b.act_pipe = try rig_.pipeline(b.device, text, "pf_act");
        }
        const len = gate.len * 2;
        var refs: [3]rig_.Ref = undefined;
        for (&refs) |*ref| ref.* = try r.scratch(len);
        @memcpy(r.bytes(refs[0], len), std.mem.sliceAsBytes(gate));
        @memcpy(r.bytes(refs[1], len), std.mem.sliceAsBytes(up));
        const pass = r.begin();
        pass.e.setPipeline(b.act_pipe.?);
        for (refs, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, i);
        pass.e.dispatchThreads(mtl.Size.of(gate.len, 1, 1), mtl.Size.of(256, 1, 1));
        try r.finish(pass);
        @memcpy(std.mem.sliceAsBytes(out), r.bytes(refs[2], len));
    }
};

pub const Case = common.Case(contract, Backend);

/// Every geometry's pack, declared merge and identical-input merge, and their planted controls.
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(contract.gates.Kernel),
    cases: std.ArrayList(*Case) = .empty,

    pub fn deinit(s: *Suite) void {
        for (s.cases.items) |case| {
            case.deinit();
            s.a.destroy(case);
        }
        s.cases.deinit(s.a);
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (m.variants) |v| for (m.controlsOf(v)) |control| {
            var buf: [160]u8 = undefined;
            if (only) |needle| if (std.mem.indexOf(u8, m.label(&buf, v, control), needle) == null) continue;
            const case = try s.a.create(Case);
            case.* = .{ .a = s.a, .rig = .{ .a = s.a, .device = s.device, .queue = s.queue }, .backend = .{ .a = s.a, .device = s.device }, .variant = v, .control = control };
            s.cases.append(s.a, case) catch |err| {
                s.a.destroy(case);
                return err;
            };
            try s.kernels.append(s.a, case.kernel());
        };
    }
};
