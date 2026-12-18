//! Gemma 4, Step-5 and GLM-5.3-Flash's FP32 head-major attention output packed into BF16 image rows.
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
const glm_tile = 64;
const prefix = "metal vision heads ";

pub const gemma_text = "#define G4V_OUT 2560\n" ++ sources.gemma4_vision;
pub const step_text = sources.step5_vision;

const Entry = struct {
    name: []const u8,
    symbol: []const u8,
    dim: usize,
    text: []const u8,
    control: bool = false,
    checked: bool = true,
    bad_offset: bool = false,
};

const entries = [_]Entry{
    .{ .name = prefix ++ "g4v_heads", .symbol = "g4v_heads", .dim = 72, .text = gemma_text },
    .{ .name = prefix ++ "s5v_heads", .symbol = "s5v_heads", .dim = 96, .text = step_text },
    .{ .name = prefix ++ "glmv_heads", .symbol = "glmv_heads", .dim = 64, .text = sources.glm_vision, .checked = false },
    .{ .name = prefix ++ "control offset g4v_heads", .symbol = "g4v_heads", .dim = 72, .text = gemma_text, .control = true },
    .{ .name = prefix ++ "control offset glmv_heads", .symbol = "glmv_heads", .dim = 64, .text = sources.glm_vision, .control = true, .checked = false, .bad_offset = true },
};

/// The original kernels' body, with the literals from the selected family.
fn original(comptime dim: usize, comptime checked: bool) []const u8 {
    if (!checked) return
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\[[kernel]] void before(const device float* O [[buffer(0)]], device bfloat* out [[buffer(1)]],
    \\                        constant uint2& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    \\  const uint rows = p.x, r0 = p.y, h = at.x / 64, d = at.x % 64, r = at.y;
    \\  out[ulong(r0 + r) * 1024 + at.x] = bfloat(O[(ulong(h) * rows + r) * 64 + d]);
    \\}
    ;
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

fn shapes(comptime dim: usize, comptime checked: bool) []const c.Shape {
    if (!checked) return &.{
        .{ .rows = 7, .n = heads, .k = dim },
        .{ .rows = 1, .n = heads, .k = dim },
        .{ .rows = 4, .n = heads, .k = dim },
        .{ .rows = 63, .n = heads, .k = dim },
        .{ .rows = 64, .n = heads, .k = dim },
        .{ .rows = 65, .n = heads, .k = dim },
        .{ .rows = 255, .n = heads, .k = dim },
        .{ .rows = 256, .n = heads, .k = dim },
        .{ .rows = 257, .n = heads, .k = dim },
        .{ .rows = 1024, .n = heads, .k = dim },
        .{ .rows = 2048, .n = heads, .k = dim },
        .{ .rows = 4095, .n = heads, .k = dim },
        .{ .rows = 4096, .n = heads, .k = dim },
    };
    return &.{
        .{ .rows = 7, .n = heads, .k = dim },
        .{ .rows = 1, .n = heads, .k = dim },
        .{ .rows = chunk - 1, .n = heads, .k = dim },
        .{ .rows = chunk, .n = heads, .k = dim },
    };
}

fn rowStart(checked: bool, rows: usize) usize {
    if (checked) return if (rows == 1 or rows == chunk) 0 else chunk;
    return switch (rows) {
        1024 => 3072,
        2048 => 2048,
        7, 63, 65, 255, 257 => 256,
        else => 0,
    };
}

const Probe = struct {
    rig: rig.Rig,
    current: mtl.Pipeline,
    before: mtl.Pipeline,
    shape: c.Shape = undefined,
    row_start: usize = undefined,
    checked: bool = true,
    bad_offset: bool = false,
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
        p.row_start = rowStart(p.checked, s.rows);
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
        if (!p.checked) {
            const special = [_]struct { at: usize, bits: u32 }{
                .{ .at = 6, .bits = 0x00000001 },
                .{ .at = 7, .bits = 0x80000001 },
                .{ .at = 8, .bits = 0x7f800000 },
                .{ .at = 9, .bits = 0xff800000 },
                .{ .at = 10, .bits = 0x7fc00001 },
                .{ .at = 11, .bits = 0x7fc0abcd },
                .{ .at = 12, .bits = 0xffc00003 },
            };
            for (special) |sp| x[sp.at] = @bitCast(sp.bits);
        }
        p.input = try p.rig.input(std.mem.sliceAsBytes(x));
        p.output = try p.rig.output(p.count() * 2);
        p.baseline = try p.rig.scratch(p.count() * 2);
        @memset(p.rig.bytes(p.baseline, p.count() * 2), 0xff);
        return true;
    }

    fn launch(p: *Probe, pipe: mtl.Pipeline, dst: rig.Ref, bad_offset: bool) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        e.setBuffer(p.input.buf, p.input.off, 0);
        e.setBuffer(dst.buf, dst.off, 1);
        e.setValue([2]u32{ @intCast(p.shape.rows), if (bad_offset) 0 else @intCast(p.row_start) }, 2);
        const extra: usize = if (p.checked and p.shape.rows == 7) 1 else 0;
        e.dispatchThreads(mtl.Size.of(p.shape.n * p.shape.k + extra, p.shape.rows + extra, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn run(p: *Probe) !void {
        try p.launch(p.current, p.output, p.bad_offset);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        try p.launch(p.before, p.baseline, false);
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
                const source_edit = entry.control and !entry.bad_offset;
                const compiled = if (source_edit) blk: {
                    const call = "tf_vis_pack_heads<G4V_DH, G4V_W>(O, out, p, at);";
                    if (std.mem.count(u8, source, call) != 1) return error.ControlEditMissing;
                    break :blk try std.mem.replaceOwned(u8, a, source, call, "tf_vis_pack_heads<G4V_DH, G4V_W>(O, out, uint2(p.x, 0), at);");
                } else source;
                defer if (source_edit) a.free(compiled);
                const current = try rig.pipeline(device, compiled, entry.symbol);
                const before = rig.pipeline(device, original(entry.dim, entry.checked), "before") catch |err| {
                    current.deinit();
                    return err;
                };
                const p = &suite.cases[suite.made];
                p.* = .{
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .current = current,
                    .before = before,
                    .checked = entry.checked,
                    .bad_offset = entry.bad_offset,
                };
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
                        .tiles = if (entry.checked) .{ .{ .size = chunk }, .{}, .{} } else .{ .{ .size = glm_tile, .step = 1 }, .{}, .{} },
                        .served = shapes(entry.dim, entry.checked),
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
