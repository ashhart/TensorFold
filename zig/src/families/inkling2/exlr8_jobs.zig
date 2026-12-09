//! Inkling 2 Mini's bound EXLR8 units as the core's projection jobs: one descriptor an expert, rows picked on the GPU.
const std = @import("std");
const ex = @import("core").exlr8;

pub const hidden = 2304;
pub const intermediate = 1152;
pub const units = intermediate / 128;
pub const blocks = hidden / 128;
pub const top = 8;
/// Rows a schedule takes: picks of 16 rows fill 128 slots.
pub const window = ex.job.max_rows;
pub const Job = ex.job.Job;
const Proj = ex.experts.Proj;

/// An expert's gate then up jobs (a unit's 128 outputs each), down jobs (a hidden block each), its suh and sv offsets.
pub const Descriptor = extern struct { gu: [2 * units]Job, down: [blocks]Job, suh: u32, sv: u32 };

/// A source of one physical layer's units: `half(e, proj, u)` and `signs()`, as the core's layer reader gives them.
pub const Bound = struct {
    layer: *const ex.experts.Layer,
    document: ex.manifest.Document,

    pub fn half(s: Bound, e: usize, p: Proj, u: usize) !ex.experts.Half {
        return switch (try s.layer.selected(s.document, e, p, u)) {
            .trellis => |h| h,
            .native => error.Inkling2Exlr8Native,
        };
    }

    pub fn signs(s: Bound) Signs {
        return .{ .in = s.layer.signs_in, .out = s.layer.signs_out };
    }
};

pub const Signs = struct { in: []const i8, out: []const i8 };

/// One layer's packed units (core exlr8_pack): bytes, fp16 scales, signs, tile-run bases and a descriptor an expert.
pub const Layer = struct {
    pack: ex.pack.Pack,
    descriptors: []Descriptor,
    /// signs.in at `sign` in pack.signs, signs.out at sign + hidden.
    sign: u32 = 0,

    pub fn init(a: std.mem.Allocator, s: anytype, experts: usize) !Layer {
        var out: Layer = .{ .pack = .init(a), .descriptors = try a.alloc(Descriptor, experts) };
        errdefer out.deinit(a);
        const signs = s.signs();
        if (signs.in.len != hidden or signs.out.len != hidden) return error.Inkling2Exlr8Shape;
        try out.pack.signs.appendSlice(a, signs.in);
        try out.pack.signs.appendSlice(a, signs.out);
        for (out.descriptors, 0..) |*d, e| d.* = try expert(&out.pack, s, e);
        return out;
    }

    pub fn deinit(l: *Layer, a: std.mem.Allocator) void {
        l.pack.deinit();
        a.free(l.descriptors);
        l.* = undefined;
    }
};

fn expert(p: *ex.pack.Pack, s: anytype, e: usize) !Descriptor {
    var d: Descriptor = undefined;
    var h: [3][units]ex.pack.Half = undefined;
    var tiles: [3][units]usize = undefined;
    for ([_]Proj{ .gate, .up, .down }, 0..) |proj, pi| for (0..units) |u| {
        const x = try s.half(e, proj, u);
        if (x.dims != hidden) return error.Inkling2Exlr8Shape;
        h[pi][u] = try p.half(x);
        tiles[pi][u] = (try x.spec()).tileBytes();
    };
    // gate/up: a unit's 128 outputs over the 18 hidden blocks, its block scales on the input side
    for (0..2) |pi| for (0..units) |u| {
        const x = h[pi][u];
        const base: u32 = @intCast(p.bases.items.len);
        for (0..blocks) |b| try p.bases.append(p.gpa, x.at + b * 64 * tiles[pi][u]);
        d.gu[pi * units + u] = .{ .k = x.k, .blocks = blocks, .base = base, .in_scale = x.block, .out_scale = x.chan, .y_col = @intCast(u * 128) };
    };
    // down: the slot rotation reads every unit's suh in one run; one combine applies the expert's block scales
    d.suh = @intCast(p.halves.items.len);
    for (h[2]) |x| {
        var chan: [128]f16 = undefined;
        @memcpy(&chan, p.halves.items[x.chan..][0..128]);
        try p.halves.appendSlice(p.gpa, &chan);
    }
    d.sv = h[2][0].block;
    const sv = std.mem.sliceAsBytes(p.halves.items[d.sv..][0..blocks]);
    for (h[2][1..]) |x| {
        if (x.k != h[2][0].k) return error.Inkling2Exlr8DownWidth;
        if (!std.mem.eql(u8, sv, std.mem.sliceAsBytes(p.halves.items[x.block..][0..blocks]))) return error.Inkling2Exlr8DownBlock;
    }
    for (0..blocks) |ob| {
        const base: u32 = @intCast(p.bases.items.len);
        for (0..units) |u| try p.bases.append(p.gpa, h[2][u].at + ob * 64 * tiles[2][u]);
        d.down[ob] = .{ .k = h[2][0].k, .blocks = units, .base = base, .raw = 1, .y_col = @intCast(ob * 128) };
    }
    return d;
}

/// exlr8_jobs.h's selection on the host: slot i of `picks` (row i / 8) gets its expert's jobs, members and offsets.
pub fn select(descriptors: []const Descriptor, picks: []const i32, gu: []Job, down: []Job, members: []u32, suh: []u32, sv: []u32) !void {
    const slots = picks.len;
    if (slots == 0 or slots > window * top or slots % top != 0) return error.Inkling2Exlr8Rows;
    if (gu.len != slots * 2 * units or down.len != slots * blocks or members.len != 2 * slots or suh.len != slots or sv.len != slots) return error.Inkling2Exlr8Rows;
    for (picks, 0..) |id, slot| {
        if (id < 0 or id >= descriptors.len) return error.Inkling2Exlr8Expert;
        const d = descriptors[@intCast(id)];
        members[slot] = @intCast((slot / top) << 16 | slot);
        members[slots + slot] = @intCast(slot << 16 | slot);
        suh[slot] = d.suh;
        sv[slot] = d.sv;
        for (d.gu, 0..) |template, i| {
            var j = template;
            j.members = @intCast(slot);
            j.count = 1;
            if (i >= units) j.y_col += @intCast(slots * intermediate); // up rows follow every slot's gate row
            gu[slot * 2 * units + i] = j;
        }
        for (d.down, 0..) |template, i| {
            var j = template;
            j.members = @intCast(slots + slot);
            j.count = 1;
            down[slot * blocks + i] = j;
        }
    }
}
