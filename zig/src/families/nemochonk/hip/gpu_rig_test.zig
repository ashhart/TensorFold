//! NemoChonk's GPU test rig: a device with every kernel, float64 decodes of trellis matrices, error measures.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");

const fmt = core.exl3_format;
const gpa = std.testing.allocator;

/// One device with every kernel loaded, a stream and an arena: what a NemoChonk round runs on.
pub const Gpu = struct {
    r: hip.Runtime,
    ctx: hip.Context,
    stream: hip.Stream,
    l: hip.Launcher,
    arena: hip.Arena,

    pub fn open(arena_bytes: usize) !*Gpu {
        const g = try gpa.create(Gpu);
        errdefer gpa.destroy(g);
        g.r = try hip.Runtime.open();
        g.ctx = try hip.Context.init(&g.r, 0);
        g.stream = try hip.Stream.init(&g.r);
        g.l = try hip.Launcher.load(&g.r, .{}, hip.kernels.images);
        g.arena = try hip.Arena.init(&g.r, arena_bytes);
        return g;
    }

    pub fn close(g: *Gpu) void {
        g.arena.deinit();
        g.l.unload();
        g.stream.deinit();
        g.ctx.deinit();
        g.r.close();
        gpa.destroy(g);
    }

    pub fn ops(g: *Gpu) hip.ops.Ops {
        return .{ .l = &g.l, .bf16 = hip.Caps.of(hip.kernels.arch).?.act == .bf16, .stream = g.stream.handle, .arena = &g.arena };
    }

    pub fn upload(g: *Gpu, host: anytype) !hip.memory.DeviceBuffer {
        return hip.memory.DeviceBuffer.fromHost(&g.r, std.mem.sliceAsBytes(host));
    }

    pub fn download(g: *Gpu, comptime T: type, ptr: u64, n: usize) ![]T {
        const out = try gpa.alloc(T, n);
        errdefer gpa.free(out);
        const b: hip.memory.DeviceBuffer = .{ .r = &g.r, .ptr = @ptrFromInt(ptr), .len = n * @sizeOf(T) };
        try b.download(0, std.mem.sliceAsBytes(out));
        return out;
    }
};

pub fn checkpointDir() ?[]const u8 {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return null);
    return if (dir.len == 0) null else dir;
}

pub fn act(bits: u16, bf16: bool) f64 {
    if (bf16) return @as(f32, @bitCast(@as(u32, bits) << 16));
    return @as(f16, @bitCast(bits));
}

/// One trellis matrix [k, n] decoded in float64 by exl3_format, the host reference's weights.
pub const Dense = struct {
    w: []f64,
    k: usize,
    n: usize,

    pub fn of(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8) !Dense {
        var buf: [192]u8 = undefined;
        const tr = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{stem}));
        const k = tr.shape[0] * 16;
        const n = tr.shape[1] * 16;
        const words = try a.alloc(i16, tr.numel());
        @memcpy(std.mem.sliceAsBytes(words), tr.bytes);
        const suh = try a.alloc(f16, k);
        @memcpy(std.mem.sliceAsBytes(suh), (try ck.get(try std.fmt.bufPrint(&buf, "{s}.suh", .{stem}))).bytes);
        const svh = try a.alloc(f16, n);
        @memcpy(std.mem.sliceAsBytes(svh), (try ck.get(try std.fmt.bufPrint(&buf, "{s}.svh", .{stem}))).bytes);
        const w = try a.alloc(f64, k * n);
        const scratch = try a.alloc(f64, 2 * k * n);
        fmt.dequantize(.{ .halves = @intCast(tr.shape[2] / 8) }, .mul1, words, k / 16, n / 16, suh, svh, w, scratch);
        a.free(scratch);
        return .{ .w = w, .k = k, .n = n };
    }

    pub fn apply(m: Dense, a: std.mem.Allocator, x: []const f64) ![]f64 {
        const y = try a.alloc(f64, m.n);
        @memset(y, 0);
        for (x, 0..) |xv, i| for (y, m.w[i * m.n ..][0..m.n]) |*o, wv| {
            o.* += xv * wv;
        };
        return y;
    }
};

pub fn relu2(x: []f64, c: f64) void {
    for (x) |*v| {
        const t = @max(c * std.math.tanh(v.* / c), 0);
        v.* = t * t;
    }
}

pub fn rmsNorm(x: []f64, w: []const f32, eps: f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, w) |*v, g| v.* *= inv * g;
}

pub fn floats(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, name: []const u8) ![]f32 {
    const t = try core.quant.convert.float32(a, try ck.get(name));
    const v = try a.alloc(f32, t.bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(v), t.bytes);
    return v;
}

pub const Quality = struct { err: f64, cos: f64 };

pub fn rel(want: []const f64, got: []const f32) Quality {
    var e: f64 = 0;
    var nw: f64 = 0;
    var ng: f64 = 0;
    var dot: f64 = 0;
    for (want, got) |w, g| {
        e += (g - w) * (g - w);
        nw += w * w;
        ng += @as(f64, g) * g;
        dot += w * g;
    }
    return .{ .err = @sqrt(e / nw), .cos = dot / @sqrt(nw * ng) };
}
