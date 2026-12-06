//! Exact Metal row lookup and E-series activation specializations retain guarded offsets and host bit baselines.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const cases = tf.gemma4.exlr8_cases;
const rig_ = @import("rig.zig");
const Backend = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipes: *const [4]mtl.Pipeline,
    ids: rig_.Ref = undefined,
    p: rig_.Ref = undefined,
    t: rig_.Ref = undefined,
    norm: rig_.Ref = undefined,
    weights: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    pub fn prepare(b: *Backend, d: *cases.Data) !void {
        b.ids = try b.rig.input(std.mem.sliceAsBytes(d.ids));
        b.p = try b.rig.input(std.mem.sliceAsBytes(d.p));
        b.t = try b.rig.input(if (d.kind == .geglu) std.mem.sliceAsBytes(d.extra) else std.mem.sliceAsBytes(d.t));
        b.norm = try b.rig.input(std.mem.sliceAsBytes(d.norm));
        if (d.kind == .lookup) b.weights = try b.rig.input(d.bytes);
        b.out = try b.rig.output(d.expected.len * (if (d.kind == .lookup) @as(usize, 4) else 2));
    }
    fn bind(e: mtl.ComputeEncoder, r: rig_.Ref, i: usize) void {
        e.setBuffer(r.buf, r.off, i);
    }
    pub fn run(b: *Backend, d: *cases.Data, control: bool) !void {
        const pass = b.rig.begin();
        const e = pass.e;
        e.setPipeline(b.pipes[@backingInt(d.kind)]);
        switch (d.kind) {
            .lookup => {
                bind(e, b.ids, 0);
                bind(e, b.weights, 1);
                var job = d.job;
                if (control) job.pad0 ^= 256;
                e.setValue(job, 2);
                bind(e, b.out, 3);
                e.setValue(@as(u32, @intCast(d.rows)), 4);
                e.dispatchThreads(.{ .width = d.rows * d.cols }, .{ .width = 256 });
            },
            .embed => {
                bind(e, b.ids, 0);
                bind(e, b.p, 1);
                bind(e, b.p, 2);
                bind(e, b.p, 3);
                bind(e, b.out, 4);
                e.setValue(if (control) @as(f32, 1) else @import("bf16_round").round32(@sqrt(@as(f32, 2560))), 5);
                e.dispatchThreads(.{ .width = 1280, .height = d.rows }, .{ .width = 256 });
            },
            .inputs => {
                bind(e, b.p, 0);
                bind(e, b.t, 1);
                bind(e, b.norm, 2);
                bind(e, b.out, 3);
                e.setValue(@as(u32, 42), 4);
                e.setValue([4]f32{ cases.Data.projectionScale(), if (control) 0 else cases.Data.tokenScale(), cases.Data.mixScale(), 1e-6 }, 5);
                e.dispatchGroups(.{ .width = d.rows, .height = 42 }, .{ .width = 64 });
            },
            .geglu => {
                bind(e, b.p, 0);
                bind(e, b.t, 1);
                bind(e, b.out, 2);
                e.setValue(@as(u32, if (control) 0 else 41), 3);
                e.dispatchThreads(.{ .width = 256, .height = d.rows }, .{ .width = 256 });
            },
        }
        try b.rig.finish(pass);
    }
    pub fn baseline(b: *Backend, d: *cases.Data) ![]const u8 {
        _ = b;
        if (d.kind == .lookup) return std.mem.sliceAsBytes(d.expected);
        const words = try d.arena.allocator().alloc(u16, d.expected.len);
        for (words, d.expected) |*v, x| v.* = contract.spec.toBf16(x);
        return std.mem.sliceAsBytes(words);
    }
    pub fn reset(b: *Backend) void {
        b.rig.reset();
    }
    pub fn deinit(b: *Backend) void {
        b.rig.deinit();
    }
    pub fn outputBytes(b: *Backend) ![]const u8 {
        return b.rig.outputBytes();
    }
    pub fn inputBytes(b: *Backend) ![]const u8 {
        return b.rig.inputBytes();
    }
    pub fn intact(b: *Backend) !bool {
        return b.rig.intact();
    }
    pub fn overlap(b: *Backend) bool {
        return b.rig.overlap();
    }
};
const Context = cases.Context(contract, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    pipes: [4]mtl.Pipeline,
    contexts: [8]Context,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(contract.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.* = .{ .a = a, .pipes = undefined, .contexts = undefined };
        const lib = try mtl.Library.fromSource(device, @import("kernel_sources").gemma4_exlr8, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var made: usize = 0;
        errdefer for (s.pipes[0..made]) |pipe| pipe.deinit();
        s.pipes[0] = try mtl.Pipeline.init(device, lib, "tf_gemma4_exlr8_lookup", false);
        made = 1;
        const embed = try tf.gemma4.kernels.glueSource(a, tf.gemma4.config.e4b, false, false, 16);
        defer a.free(embed);
        const elib = try mtl.Library.fromSource(device, embed, mtl.CompileOptions.mlx());
        defer elib.deinit();
        s.pipes[1] = try mtl.Pipeline.init(device, elib, "gemma_embed", false);
        made = 2;
        s.pipes[2] = try mtl.Pipeline.init(device, lib, "tf_gemma4_ple_exlr8", false);
        made = 3;
        s.pipes[3] = try mtl.Pipeline.init(device, lib, "tf_gemma4_exlr8_geglu", false);
        made = 4;
        errdefer for (s.contexts[0..s.made]) |*c| {
            a.free(c.name);
            c.deinit();
        };
        for (std.enums.values(cases.Kind)) |kind| for ([_]bool{ false, true }) |control| {
            const name = try std.fmt.allocPrint(a, "metal Gemma EXLR8 {s} {s}", .{ @tagName(kind), if (control) "control" else "exact" });
            if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) {
                a.free(name);
                continue;
            };
            const c = &s.contexts[s.made];
            c.* = Context.init(.{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = &s.pipes }, kind, name, control);
            s.made += 1;
            try list.append(a, c.kernel());
        };
        return s;
    }
    pub fn destroy(s: *Suite) void {
        for (s.contexts[0..s.made]) |*c| {
            s.a.free(c.name);
            c.deinit();
        }
        for (s.pipes) |p| p.deinit();
        s.a.destroy(s);
    }
};
