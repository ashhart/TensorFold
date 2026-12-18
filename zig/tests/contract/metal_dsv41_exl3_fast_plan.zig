//! Numerical runner registration for the integer EXL3 multi-row planner, including inactive output bytes.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const oracle = @import("exl3_fast_multi_ref.zig");
const c = contract.spec;
const g = contract.gates;
const fast = tf.exl3_fast;

const served = [_]c.Shape{
    .{ .rows = 8, .n = 128, .k = 8 },
    .{ .rows = 128, .n = 1536, .k = 1024 },
    .{ .rows = 127, .n = 2304, .k = 1025 },
    .{ .rows = 1, .n = 16, .k = 8 },
    .{ .rows = 13, .n = 48, .k = 8 },
};

fn depth(_: c.Shape) usize {
    return 0;
}

pub const Probe = struct {
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    name: []const u8,
    control: bool,
    all_invalid: bool,
    shape: c.Shape = undefined,
    routes: rig_.Ref = undefined,
    descs: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    want: oracle.Plan = undefined,

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .none,
                .depth = depth,
                .out = .raw,
                .nan = .{ .stated = "Integer route metadata only; invalid expert IDs are skipped and inactive bytes stay untouched" },
                .tiles = .{ .{ .size = 4 }, .{ .size = 32, .step = 16, .min = 16 }, .{} },
                .served = &served,
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.control) .shapes else null,
        };
    }

    const vt = g.hooks(Probe);

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }

    pub fn prepare(p: *Probe, s: c.Shape, _: g.Fill, _: u64) !bool {
        if (s.rows == 0 or s.rows > 128 or s.n % 16 != 0 or s.k < 8) return false;
        p.rig.reset();
        p.shape = s;
        const a = p.rig.a;
        const descs = try a.alloc(fast.ExpertDescriptor, s.k);
        defer a.free(descs);
        for (descs, 0..) |*d, i| {
            d.* = std.mem.zeroes(fast.ExpertDescriptor);
            d.trellis = 0x1000 + 2 * (i % 2);
            d.halves = ([_]u32{ 6, 5, 8, 4, 10, 6, 6, 3 })[i % 8];
            d.codebook = if (i % 8 == 5) 1 else if (i % 8 == 6) 0 else 2;
            d.tile_n_stride = @as(u64, d.halves) * 16;
            d.tile_k_stride = d.tile_n_stride * (s.n / 16);
            d.reserved = if (i % 8 == 7) @intCast(s.n - 16) else 0;
        }
        const routes = try a.alloc(u32, s.rows);
        defer a.free(routes);
        const pattern = [_]u32{ 0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 0, 5, 6, 7, 0xffffffff, 8 };
        for (routes, 0..) |*r, i| {
            r.* = if (p.all_invalid) @intCast(s.k + i) else pattern[i % pattern.len];
            if (!p.all_invalid and s.k > 1024 and r.* < 8) r.* += 1017;
        }
        p.want = oracle.plan(routes, descs, s.n);
        p.routes = try p.rig.input(std.mem.sliceAsBytes(routes));
        p.descs = try p.rig.input(std.mem.sliceAsBytes(descs));
        p.y = try p.rig.output(@sizeOf(oracle.Plan));
        return true;
    }

    pub fn run(p: *Probe) !void {
        var args = std.mem.zeroes(fast.FastArgs);
        args.rows = @intCast(p.shape.rows);
        args.n = @intCast(p.shape.n);
        args.experts = @intCast(p.shape.k);
        const pass = p.rig.begin();
        pass.e.setPipeline(p.pipe);
        pass.e.setBuffer(p.routes.buf, p.routes.off, 0);
        pass.e.setBuffer(p.descs.buf, p.descs.off, 1);
        pass.e.setBuffer(p.y.buf, p.y.off, 2);
        pass.e.setValue(args, 3);
        pass.e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
        try p.rig.finish(pass);
    }

    pub fn count(_: *Probe) usize {
        return @sizeOf(oracle.Plan);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        for (std.mem.asBytes(&p.want), want, mag) |b, *w, *m| {
            w.* = @floatFromInt(b);
            m.* = 0;
        }
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, std.mem.asBytes(&p.want), p.rig.bytes(p.y, @sizeOf(oracle.Plan))))
            null
        else
            "Planner differs from integer oracle in indirect arguments, offsets, row jobs or untouched bytes";
    }
};
