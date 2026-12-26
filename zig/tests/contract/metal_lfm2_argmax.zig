//! The greedy pick of every verify row (lfm2_argmax, LFM3's lfm3_argmax): the lowest id of the largest logit, a flag.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const controls = @import("metal_lfm2_controls.zig");
const cases = @import("metal_lfm2_argmax_cases.zig");

const vocab = cases.vocab;
pub const name = "metal lfm2 argmax";

/// The families whose verify rows take this pick: lfm2.metal's lfm2_argmax, and LFM3 ops.metal's lfm3_argmax.
pub const Family = enum { lfm2, lfm3 };

/// The probe's name, or its control's, in `family`; LFM3 runs the argmax controls alone.
pub fn familyName(family: Family, m: controls.Mutation) []const u8 {
    return switch (family) {
        .lfm2 => if (m == .none) name else m.name(),
        .lfm3 => switch (m) {
            .none => "metal LFM3 argmax",
            .argmax_last_tie => "control: metal LFM3 argmax, a tie goes to the highest id",
            .argmax_no_flag => "control: metal LFM3 argmax, a nonfinite logit is not flagged",
            .argmax_flush_subnormal => "control: metal LFM3 argmax, subnormal logits flush to zero",
            else => unreachable,
        },
    };
}

/// rows: a verify's head rows, one to a shared round's 32.
const shapes = [_]c.Shape{ .{ .rows = 1, .n = vocab, .k = 1 }, .{ .rows = 9, .n = vocab, .k = 1 }, .{ .rows = 32, .n = vocab, .k = 1 } };

fn none(_: c.Shape) usize {
    return 0;
}

pub fn spec() c.Spec {
    return .{ .name = name, .accum = .none, .depth = none, .out = .raw, .served = &shapes, .nan = .{ .stated = "a row with a NaN or an infinity is flagged nonfinite" }, .sums = .{ .f16 = 0, .bf16 = 0, .why = "picks compare values: no sums" } };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    mutation: controls.Mutation,
    family: Family = .lfm2,
    rows: usize = 0,
    x: []u16 = &.{},
    args: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mutation: controls.Mutation) !Probe {
        return initFor(a, device, queue, .lfm2, mutation);
    }

    pub fn initFor(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, family: Family, mutation: controls.Mutation) !Probe {
        const text = try controls.edited(a, mutation, if (family == .lfm2) sources.lfm2 else sources.lfm3);
        defer if (mutation != .none) a.free(text);
        const kernel_name = if (family == .lfm2) "lfm2_argmax" else "lfm3_argmax";
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try rig_.pipeline(device, text, kernel_name), .mutation = mutation, .family = family };
    }

    fn drop(p: *Probe) void {
        p.a.free(p.x);
        p.x = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
    }

    const vt = g.hooks(Probe);
    pub fn kernel(p: *Probe) g.Kernel {
        var s = spec();
        s.name = familyName(p.family, p.mutation);
        return .{ .ctx = p, .vt = &vt, .spec = s, .control = p.mutation.gate() };
    }

    pub fn prepare(p: *Probe, s: c.Shape, f: g.Fill, seed: u64) !bool {
        p.drop();
        if (s.n != vocab or s.k != 1 or s.rows == 0 or s.rows > 32) return false;
        p.rows = s.rows;
        p.x = try p.a.alloc(u16, s.rows * vocab);
        cases.fillRows(p.x, s.rows, seed, f);
        p.args[0] = try p.rig.input(std.mem.sliceAsBytes(p.x));
        const n: u32 = vocab;
        p.args[1] = try p.rig.input(std.mem.asBytes(&n));
        p.out = try p.rig.output(p.count());
        return true;
    }

    pub fn count(p: *Probe) usize {
        return p.rows * 8;
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.setBuffer(p.args[0].buf, p.args[0].off, 0);
        e.setBuffer(p.args[1].buf, p.args[1].off, 1);
        e.setBuffer(p.out.buf, p.out.off, 2);
        e.dispatchGroups(mtl.Size.of(p.rows, 1, 1), mtl.Size.of(1024, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0); // the picks check themselves (check)
        @memset(mag, 0);
    }

    /// Each row's pick against the exact BF16 order: the first id of the largest value, or the row flagged.
    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        return cases.checkRows(p.x, p.rows, p.rig.bytes(p.out, p.count()));
    }
};
