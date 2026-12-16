//! Map the 22 physical layers once, fuse adjacent projections and pack them as BF16 for qmmf.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const bf16 = @import("cuda_dense").bf16_weights;
const c = @import("core").nanbeige43;

const Part = bf16.Part;
const Weight = cuda.qmmf.Weight;
const Buffer = cuda.DeviceBuffer;

const Layer = struct { ln1: u64, ln2: u64, qkv: Weight, o: Weight, gate_up: Weight, down: Weight };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    buffers: bf16.Buffers = .{},
    layers: [c.physical_layers]Layer = undefined,
    embed: u64 = 0,
    norm: u64 = 0,
    head: Weight = undefined,

    pub fn deinit(w: *Weights) void {
        w.buffers.deinit(w.gpa);
    }
};

const inventory = @import("inventory.zig");
/// The largest projection, the one expanded part the host holds at a time.
const widest = c.intermediate * c.hidden;

/// A projection as the BF16 packer takes it: stored, or packed integers to expand on the host.
fn part(p: inventory.Projection) Part {
    return switch (p) {
        .stored => |t| .{ .stored = t },
        .packed_int => |h| .{ .expanded = h },
    };
}

/// The BF16 bytes the device holds once every projection is expanded.
fn deviceBytes(src: *const inventory.Source) u64 {
    var n: u64 = src.embed.bytes.len + src.norm.bytes.len + src.head.bytes.len;
    for (src.norms, src.layers) |norms, layer| {
        for (norms) |t| n += t.bytes.len;
        for (layer) |p| n += part(p).bytes();
    }
    return n;
}

pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    var storage = try c.readStorage(a, io, dir);
    defer storage.deinit();
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    const src = try inventory.Source.inspect(&ck, &storage);
    return deviceBytes(&src);
}

pub fn load(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    var storage = try c.readStorage(a, io, dir);
    defer storage.deinit();
    var ck = try core.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    const src = try inventory.Source.inspect(&ck, &storage);
    const host = try a.alloc(u16, if (storage == .pack_quantized) widest else 0);
    defer a.free(host);
    var packer = try cuda.modelopt.Packer.load(d);
    defer packer.unload();
    var stage = try Buffer.alloc(d, c.vocab * c.hidden * 2);
    defer stage.free();
    var w: Weights = .{ .gpa = a };
    errdefer w.deinit();
    const l: bf16.Loader = .{ .a = a, .buffers = &w.buffers, .pack = &packer, .stage = stage, .s = s };
    errdefer l.settle();
    w.embed = try l.raw(&.{src.embed});
    w.norm = try l.raw(&.{src.norm});
    w.head = try l.lane(&.{src.head}, c.hidden);
    for (&w.layers, &src.norms, &src.layers) |*out, n, stored| {
        var p: [inventory.projections.len]Part = undefined;
        for (&p, stored) |*x, y| x.* = part(y);
        out.* = .{
            .ln1 = try l.raw(&.{n[0]}),
            .ln2 = try l.raw(&.{n[1]}),
            .qkv = try l.parts(p[0..3], c.hidden, host),
            .o = try l.parts(p[3..4], c.q_width, host),
            .gate_up = try l.parts(p[4..6], c.hidden, host),
            .down = try l.parts(p[6..7], c.intermediate, host),
        };
    }
    return w;
}
