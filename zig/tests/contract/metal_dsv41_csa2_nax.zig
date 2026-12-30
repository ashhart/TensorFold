//! DeepSeek V4.1 CSA2 Metal 4 NAX Split-K decode + fused act_quant merge under the contract (Gates 1-4, controls).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("dsv41_attn_ref.zig");

const c = contract.spec;
const g = contract.gates;
const attn = tf.dsv41_metal.attn;
const nax = tf.dsv41_metal.csa2_nax;
const fused = tf.dsv41_metal.fused;
const glue = tf.dsv41_metal.glue_tmp;
const D = nax.head_dim;
const base = "dsv41 attn nax ";

pub const Variant = struct { oq: bool = false, ctl: u8 = 0 };

fn sh(rows: usize, heads: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = heads * D, .k = k };
}

const split_served = [_]c.Shape{
    sh(1, 16, 512), sh(4, 16, 512), sh(1, 16, 0),  sh(2, 64, 512),
    sh(4, 64, 512), sh(3, 16, 5),   sh(8, 32, 37), sh(16, 16, 16),
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    _ = v;
    return .{
        .name = name,
        .accum = .f32,
        .depth = ref.depth,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, .{ .size = 16 * D, .step = 16 * D, .min = 16 * D }, .{ .size = 32, .step = 1, .min = 0 } },
        .served = &split_served,
        .nan = .{ .stated = "non-finite query or key values propagate to NaN through Split-K online softmax and merge, isolated per head" },
        .sums = .{ .f16 = 5, .bf16 = 20, .why = "16x32 NAX Q*K^T and P*V fragments plus Split-K merge accumulate in fp32 across all 512 dims" },
    };
}

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: nax.Pipelines,
    f: ?ref.Attn = null,
    b: nax.Bind = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        if (v.ctl == 0) {
            p.pipes = try nax.Pipelines.load(device);
        } else {
            const text = try std.fmt.allocPrint(a, "#define TF_CTL {d}\n{s}", .{ v.ctl, sources.dsv41.csa2_nax });
            defer a.free(text);
            p.pipes = try nax.Pipelines.loadSource(device, text);
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        if (p.f) |*f| f.deinit();
        p.f = null;
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            1 => .nonfinite,
            2 => .shapes,
            3 => .sums,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Proj);

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        if (shape.rows == 0 or shape.rows > nax.max_decode_rows or shape.n == 0 or shape.n % (16 * D) != 0) return false;
        const heads: u32 = @intCast(shape.n / D);
        if (heads > nax.max_heads) return false;
        nax.check(.{ .rows = @intCast(shape.rows), .heads = heads, .out = .bf16 }) catch return false;
        var f = ref.Attn.init(p.a, shape, .{ .layout = .decode }) catch return false;
        errdefer f.deinit();
        try f.fill(fill, seed);
        p.f = f;
        const r = &p.rig;
        p.b = .{
            .q = at(try r.input(std.mem.sliceAsBytes(f.q))),
            .w = at(try r.input(std.mem.sliceAsBytes(f.win))),
            .c = at(try r.input(std.mem.sliceAsBytes(f.comp))),
            .i = at(try r.input(std.mem.sliceAsBytes(f.idx))),
            .m = at(try r.input(std.mem.sliceAsBytes(f.meta))),
            .sk = at(try r.input(std.mem.sliceAsBytes(f.sink))),
            .cs = at(try r.input(std.mem.sliceAsBytes(f.cs))),
            .o = at(try r.output(f.outputs() * 2)),
        };
        return true;
    }

    fn at(r: rig_.Ref) nax.Ref {
        return .{ .buf = r.buf, .off = r.off };
    }

    pub fn run(p: *Proj) !void {
        const f = p.f.?;
        const pass = p.rig.begin();
        const cl: nax.Call = .{ .rows = @intCast(f.rows), .heads = @intCast(f.heads), .out = .bf16 };
        try nax.encodeDecode(&p.pipes, pass.e, p.b, cl, @intCast(f.ncomp));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.f.?.outputs();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.f.?.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.f.?.simulate(acc, order, out);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{}, .name = base ++ "split bf16" },
        .{ .v = .{ .ctl = 1 }, .name = base ++ "split control: NaN scores dropped" },
        .{ .v = .{ .ctl = 2 }, .name = base ++ "split control: last split dropped" },
        .{ .v = .{ .ctl = 3 }, .name = base ++ "split control: scores summed in fp16" },
        .{ .v = .{ .ctl = 4 }, .name = base ++ "split control: writes past its output" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue };
        if (!nax.available(device)) return s;
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, &kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }

    /// 0-ULP byte-equality of fused Split-K merge oq against standalone fused.actq across 1..16 rows.
    pub fn oqParity(s: *Suite, seed: u64, t: *g.Tally) !void {
        if (s.probes.items.len == 0) return;
        var np = try nax.Pipelines.load(s.device);
        defer np.deinit();
        var fp = try fused.Pipelines.load(s.device);
        defer fp.deinit();
        const heads: u32 = 64;
        const groups: u32 = 8;
        const kg: u32 = (heads / groups) * D;
        for ([_]u32{ 1, 2, 4, 8, 16 }) |rows| {
            var rig = rig_.Rig{ .a = s.a, .device = s.device, .queue = s.queue };
            defer rig.deinit();
            var f = try ref.Attn.init(s.a, sh(rows, heads, 128), .{ .layout = .decode });
            defer f.deinit();
            try f.fill(.random, seed + rows);
            const total = f.outputs();
            const o_ref = try rig.scratch(total * 2);
            const oq_ref = try rig.scratch(total * 2);
            const oq_got = try rig.scratch(total * 2);
            const b_ref: nax.Bind = .{
                .q = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.q))).buf },
                .w = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.win))).buf },
                .c = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.comp))).buf },
                .i = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.idx))).buf },
                .m = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.meta))).buf },
                .sk = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.sink))).buf },
                .cs = .{ .buf = (try rig.input(std.mem.sliceAsBytes(f.cs))).buf },
                .o = .{ .buf = o_ref.buf, .off = o_ref.off },
            };
            const cl: nax.Call = .{ .rows = rows, .heads = heads, .out = .bf16 };
            const pass = rig.begin();
            try nax.encodeDecode(&np, pass.e, b_ref, cl, 128);
            pass.e.barrier();
            try fused.actq(&fp, pass.e, .{ .buf = o_ref.buf, .off = o_ref.off }, .{ .buf = oq_ref.buf, .off = oq_ref.off }, glue.Strides{ .k = kg, .nb = rows, .na = groups, .sa = kg, .sb = heads * D, .ta = rows * kg, .tb = kg });
            pass.e.barrier();
            const did = try nax.encodeDecodeWithOq(&np, pass.e, b_ref, cl, 128, .{ .buf = oq_got.buf, .off = oq_got.off }, groups);
            try rig.finish(pass);
            if (!did or !std.mem.eql(u8, rig.bytes(oq_ref, total * 2), rig.bytes(oq_got, total * 2))) {
                t.failed += 1;
                std.debug.print("FAIL dsv41 csa2 nax fused oq R={d}: bytes differ from standalone actq\n", .{rows});
            }
        }
    }
};
