//! Gemma 4 and Step-5's FP32 head-major attention output packed into BF16 image rows.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const heads = 16;
const chunk = 256;
const prefix = "metal vision heads ";

pub const gemma_text = "#define G4V_OUT 2560\n" ++ sources.gemma4_vision;
pub const step_text = sources.step5_vision;

const entries = [_]struct { name: []const u8, symbol: []const u8, dim: usize, text: []const u8, control: bool = false }{
    .{ .name = prefix ++ "g4v_heads", .symbol = "g4v_heads", .dim = 72, .text = gemma_text },
    .{ .name = prefix ++ "s5v_heads", .symbol = "s5v_heads", .dim = 96, .text = step_text },
    .{ .name = prefix ++ "control offset g4v_heads", .symbol = "g4v_heads", .dim = 72, .text = gemma_text, .control = true },
};

/// The two original kernels' body, with the literals from the selected family.
fn original(comptime dim: usize) []const u8 {
    return std.fmt.comptimePrint(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\[[kernel]] void before(const device float* O [[buffer(0)]], device bfloat* out [[buffer(1)]],
        \\                        constant uint2& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {{
        \\  const uint rows = p.x, r0 = p.y, h = at.x / {d}, d = at.x % {d}, r = at.y;
        \\  if (at.x >= {d} || r >= rows) return;
        \\  out[ulong(r0 + r) * {d} + at.x] = bfloat(O[(ulong(h) * rows + r) * {d} + d]);
        \\}}
    , .{ dim, dim, heads * dim, heads * dim, dim });
}

fn noSums(_: c.Shape) usize {
    return 0;
}

fn shapes(comptime dim: usize) []const c.Shape {
    return &.{
        .{ .rows = 7, .n = heads, .k = dim },
        .{ .rows = 1, .n = heads, .k = dim },
        .{ .rows = chunk - 1, .n = heads, .k = dim },
        .{ .rows = chunk, .n = heads, .k = dim },
    };
}

const Probe = struct {
    rig: rig.Rig,
    current: mtl.Pipeline,
    before: mtl.Pipeline,
    shape: c.Shape = undefined,
    row_start: usize = undefined,
    input: rig.Ref = undefined,
    output: rig.Ref = undefined,
    baseline: rig.Ref = undefined,

    fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.before.deinit();
        p.current.deinit();
    }

    pub fn count(p: *Probe) usize {
        return (p.row_start + p.shape.rows + 2) * p.shape.n * p.shape.k;
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.shape = s;
        p.row_start = if (s.rows == 1 or s.rows == chunk) 0 else chunk;
        const x = try p.rig.a.alloc(f32, s.rows * s.n * s.k);
        defer p.rig.a.free(x);
        var prng = std.Random.DefaultPrng.init(seed);
        for (x) |*v| v.* = 4 * prng.random().float(f32) - 2;
        @memcpy(x[0..5], &[_]f32{ 0, -0.0, 0x1.01p0, 0x1.03p0, -0x1.01p0 });
        if (fill == .nonfinite) {
            x[5] = std.math.nan(f32);
            x[s.k] = std.math.inf(f32);
            x[x.len - 1] = -std.math.inf(f32);
        }
        p.input = try p.rig.input(std.mem.sliceAsBytes(x));
        p.output = try p.rig.output(p.count() * 2);
        p.baseline = try p.rig.scratch(p.count() * 2);
        @memset(p.rig.bytes(p.baseline, p.count() * 2), 0xff);
        return true;
    }

    fn launch(p: *Probe, pipe: mtl.Pipeline, dst: rig.Ref) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        e.setBuffer(p.input.buf, p.input.off, 0);
        e.setBuffer(dst.buf, dst.off, 1);
        e.setValue([2]u32{ @intCast(p.shape.rows), @intCast(p.row_start) }, 2);
        const extra: usize = if (p.shape.rows == 7) 1 else 0;
        e.dispatchThreads(mtl.Size.of(p.shape.n * p.shape.k + extra, p.shape.rows + extra, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn run(p: *Probe) !void {
        try p.launch(p.current, p.output);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        try p.launch(p.before, p.baseline);
        return p.rig.bytes(p.baseline, p.count() * 2);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const s = p.shape;
        const x = p.rig.bytes(p.input, s.rows * s.n * s.k * 4);
        @memset(want, std.math.nan(f64)); // Poisoned rows stay outside the chunk.
        @memset(mag, 0);
        for (0..s.n) |h| for (0..s.rows) |r| for (0..s.k) |d| {
            want[((p.row_start + r) * s.n + h) * s.k + d] = c.read(.f32, x, (h * s.rows + r) * s.k + d);
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [entries.len]Probe = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const suite = try a.create(Suite);
        suite.* = .{ .a = a };
        errdefer suite.destroy();
        inline for (entries) |entry| {
            if (only == null or std.mem.indexOf(u8, entry.name, only.?) != null) {
                const source = try tf.frags.source(device, a, entry.text);
                defer a.free(source);
                const compiled = if (entry.control) blk: {
                    const call = "tf_vis_pack_heads<G4V_DH, G4V_W>(O, out, p, at);";
                    if (std.mem.count(u8, source, call) != 1) return error.ControlEditMissing;
                    break :blk try std.mem.replaceOwned(u8, a, source, call, "tf_vis_pack_heads<G4V_DH, G4V_W>(O, out, uint2(p.x, 0), at);");
                } else source;
                defer if (entry.control) a.free(compiled);
                const current = try rig.pipeline(device, compiled, entry.symbol);
                const before = rig.pipeline(device, original(entry.dim), "before") catch |err| {
                    current.deinit();
                    return err;
                };
                const p = &suite.cases[suite.made];
                p.* = .{ .rig = .{ .a = a, .device = device, .queue = queue }, .current = current, .before = before };
                suite.made += 1;
                try kernels.append(a, .{
                    .ctx = p,
                    .vt = &vt,
                    .control = if (entry.control) .shapes else null,
                    .spec = .{
                        .name = entry.name,
                        .out = .bf16,
                        .accum = .none,
                        .depth = noSums,
                        .tiles = .{ .{ .size = chunk }, .{}, .{} },
                        .served = shapes(entry.dim),
                        .replaces = "the original per-family head packer",
                    },
                });
            }
        }
        return suite;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*p| p.deinit();
        s.a.destroy(s);
    }
};

const vt = g.hooks(Probe);
