//! Shared 35B probe harness: pipeline build, control edits, launches, fills, registration.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const err = @import("metal_flashnext_35b_err.zig");
const c = contract.spec;
const g = contract.gates;

pub const Rig = rig_.Rig;
pub const Ref = rig_.Ref;
pub const Fill = g.Fill;
pub const nan16: u16 = 0x7fc0;
pub const inf16: u16 = 0x7f80;
pub const ninf16: u16 = 0xff80;

/// A planted control's one source edit: `from` (the first one after `within`, when that names a function) becomes `to`.
pub const Edit = struct { from: []const u8, to: []const u8, within: []const u8 = "" };

/// The library for `text` (edited when `edit` is given) and its pipeline `function`, as the engine compiles it.
pub fn pipeline(a: std.mem.Allocator, device: mtl.Device, text: []const u8, function: []const u8, edit: ?Edit) !mtl.Pipeline {
    const body = if (edit) |e| blk: {
        const from = if (e.within.len == 0) one: {
            if (std.mem.count(u8, text, e.from) != 1) return error.ControlEditMissing;
            break :one std.mem.indexOf(u8, text, e.from).?;
        } else scoped: {
            const start = std.mem.indexOf(u8, text, e.within) orelse return error.ControlEditMissing;
            break :scoped std.mem.indexOfPos(u8, text, start, e.from) orelse return error.ControlEditMissing;
        };
        break :blk try std.mem.concat(a, u8, &.{ text[0..from], e.to, text[from + e.from.len ..] });
    } else text;
    defer if (edit != null) a.free(body);
    return rig_.pipeline(device, body, function);
}

pub const Arg = union(enum) { buf: Ref, bytes: []const u8 };

/// One launch: buffers and constants bound in order, `grid` threads in groups of `tg`, waited for.
pub fn launch(rig: *Rig, pipe: mtl.Pipeline, args: []const Arg, grid: [3]usize, tg: [3]usize) !void {
    const pass = rig.begin();
    pass.e.setPipeline(pipe);
    for (args, 0..) |arg, i| switch (arg) {
        .buf => |r| pass.e.setBuffer(r.buf, r.off, i),
        .bytes => |b| pass.e.setBytes(b, i),
    };
    pass.e.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
    try rig.finish(pass);
}

pub fn buf(r: Ref) Arg {
    return .{ .buf = r };
}

pub fn val(x: anytype) Arg {
    return .{ .bytes = std.mem.asBytes(x) };
}

pub fn bytesOf(s: anytype) []const u8 {
    return std.mem.sliceAsBytes(s);
}

/// bf16 values uniform in [-scale, scale].
pub fn fillBf16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
}

pub fn fillF32(rng: std.Random, out: []f32, scale: f32) void {
    for (out) |*v| v.* = (rng.float(f32) * 2 - 1) * scale;
}

pub fn rngOf(seed: u64) std.Random.DefaultPrng {
    return std.Random.DefaultPrng.init(seed ^ 0x35b);
}

/// An output buffer of `len` bytes that the gates compare, or working memory the call needs but nobody reads.
pub fn outOrScratch(rig: *Rig, len: usize, selected: bool) !Ref {
    return if (selected) rig.output(len) else rig.scratch(len);
}

/// Output `i` of a bf16 or f32 buffer as float64.
pub fn f32At(s: []const f32, i: usize) err.E {
    return err.E.of(s[i]);
}

/// The suite: every probe type registers its kernel and its planted control, selected by `--only`.
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(Held) = .empty,

    const Held = struct { ptr: *anyopaque, drop: *const fn (std.mem.Allocator, *anyopaque) void };

    /// A probe's own `check` replaces the float64 comparison only where it declares `exact`: its outputs are integers.
    fn Table(comptime T: type) type {
        return struct {
            const vt = blk: {
                var v = g.hooks(T);
                if (!@hasDecl(T, "exact") or !T.exact) v.check = null;
                break :blk v;
            };
        };
    }

    /// Registers `T` across its `parts` (and planted control) using T's spec/init/gate hooks.
    pub fn add(s: *Suite, comptime T: type, only: ?[]const u8) !void {
        const Drop = struct {
            fn run(a: std.mem.Allocator, ptr: *anyopaque) void {
                const p: *T = @ptrCast(@alignCast(ptr));
                p.deinit();
                a.destroy(p);
            }
        };
        for (T.parts) |part| for ([_]bool{ false, true }) |control| {
            const spec = T.spec(part, control);
            if (only) |needle| if (std.mem.indexOf(u8, spec.name, needle) == null) continue;
            const p = try s.a.create(T);
            errdefer s.a.destroy(p);
            p.* = try T.init(s.a, s.device, s.queue, part, control);
            try s.probes.append(s.a, .{ .ptr = p, .drop = Drop.run });
            try s.kernels.append(s.a, .{ .spec = spec, .ctx = p, .vt = &Table(T).vt, .control = if (control) T.gate else null });
        };
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |h| h.drop(s.a, h.ptr);
        s.probes.deinit(s.a);
    }
};
