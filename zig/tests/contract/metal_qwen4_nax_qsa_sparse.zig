//! Contract suite for Qwen4 Metal 4 QSA dense+sparse split (flash_nax + sparse_flash_nax row_off + bfloat4 stores).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;

const FlashArgs = extern struct { rows: u32, start: u32, heads: u32, kv: u32, proj_w: u32, round_mid: u32, scale: f32, pad0: u32 = 0 };
const SparseArgs = extern struct {
    rows: u32,
    heads: u32,
    kv: u32,
    proj_w: u32,
    ids_stride: u32,
    round_mid: u32,
    scale: f32,
    row_off: u32,
};

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const Mode = enum { production, bad_nan, bad_row_off };
const sparse_shapes = [_]spec.Shape{
    .{ .rows = 40, .n = 512, .k = 32 },
};

const QsaSparseCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    flash_pipe: mtl.Pipeline,
    sparse_pipe: mtl.Pipeline,
    mode: Mode,
    shape: spec.Shape = sparse_shapes[0],
    heads: usize = 2,
    kv: usize = 1,
    row_off: usize = 32,
    ids_stride: usize = 32,
    q_h: std.ArrayList(u16) = .empty,
    k_h: std.ArrayList(u16) = .empty,
    v_h: std.ArrayList(u16) = .empty,
    gp_h: std.ArrayList(u16) = .empty,
    ids_h: std.ArrayList(i32) = .empty,
    keys_h: std.ArrayList(i32) = .empty,
    sparse_h: std.ArrayList(i32) = .empty,
    q_r: rig.Ref = undefined,
    k_r: rig.Ref = undefined,
    v_r: rig.Ref = undefined,
    gp_r: rig.Ref = undefined,
    ids_r: rig.Ref = undefined,
    keys_r: rig.Ref = undefined,
    sparse_r: rig.Ref = undefined,
    o_r: rig.Ref = undefined,

    fn deinit(c: *QsaSparseCase) void {
        c.sparse_h.deinit(c.a);
        c.keys_h.deinit(c.a);
        c.ids_h.deinit(c.a);
        c.gp_h.deinit(c.a);
        c.v_h.deinit(c.a);
        c.k_h.deinit(c.a);
        c.q_h.deinit(c.a);
        c.rig.deinit();
        c.sparse_pipe.deinit();
        c.flash_pipe.deinit();
    }

    pub fn prepare(c: *QsaSparseCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        c.row_off = if (rows > 32) 32 else 0;
        const proj_w = c.heads * 512;
        c.q_h.clearRetainingCapacity();
        c.k_h.clearRetainingCapacity();
        c.v_h.clearRetainingCapacity();
        c.gp_h.clearRetainingCapacity();
        c.ids_h.clearRetainingCapacity();
        c.keys_h.clearRetainingCapacity();
        c.sparse_h.clearRetainingCapacity();
        try c.q_h.resize(c.a, rows * c.heads * 256);
        try c.k_h.resize(c.a, rows * c.kv * 256);
        try c.v_h.resize(c.a, rows * c.kv * 256);
        try c.gp_h.resize(c.a, rows * proj_w);
        try c.ids_h.resize(c.a, rows * c.ids_stride);
        try c.keys_h.resize(c.a, rows);
        try c.sparse_h.resize(c.a, rows);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.q_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.k_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.v_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.gp_h.items) |*x| x.* = spec.toBf16(rng.float(f32) * 2.0 - 1.0);
        for (0..rows) |r| {
            c.sparse_h.items[r] = if (r >= c.row_off) 1 else 0;
            const n_keys: usize = if (r >= c.row_off) @min(c.ids_stride, r + 1) else r + 1;
            c.keys_h.items[r] = @intCast(n_keys);
            for (0..c.ids_stride) |j| {
                c.ids_h.items[r * c.ids_stride + j] = @intCast((j + r) % (r + 1));
            }
        }
        if (fill == .nonfinite) {
            c.q_h.items[(c.row_off * c.heads) * 256] = spec.toBf16(std.math.nan(f32));
        }
        c.q_r = try c.rig.input(std.mem.sliceAsBytes(c.q_h.items));
        c.k_r = try c.rig.input(std.mem.sliceAsBytes(c.k_h.items));
        c.v_r = try c.rig.input(std.mem.sliceAsBytes(c.v_h.items));
        c.gp_r = try c.rig.input(std.mem.sliceAsBytes(c.gp_h.items));
        c.ids_r = try c.rig.input(std.mem.sliceAsBytes(c.ids_h.items));
        c.keys_r = try c.rig.input(std.mem.sliceAsBytes(c.keys_h.items));
        c.sparse_r = try c.rig.input(std.mem.sliceAsBytes(c.sparse_h.items));
        c.o_r = try c.rig.output(rows * c.heads * 256 * 2);
        return true;
    }

    pub fn run(c: *QsaSparseCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        if (c.row_off > 0) {
            const fa: FlashArgs = .{
                .rows = @intCast(c.row_off),
                .start = 0,
                .heads = @intCast(c.heads),
                .kv = @intCast(c.kv),
                .proj_w = @intCast(c.heads * 512),
                .round_mid = 1,
                .scale = 0.0625,
            };
            e.setPipeline(c.flash_pipe);
            e.setBuffer(c.q_r.buf, c.q_r.off, 0);
            e.setBuffer(c.k_r.buf, c.k_r.off, 1);
            e.setBuffer(c.v_r.buf, c.v_r.off, 2);
            e.setBuffer(c.gp_r.buf, c.gp_r.off, 3);
            e.setBuffer(c.o_r.buf, c.o_r.off, 4);
            e.setBytes(std.mem.asBytes(&fa), 5);
            e.dispatchGroups(.{ .width = c.heads, .height = (c.row_off + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }
        const sa: SparseArgs = .{
            .rows = @intCast(c.shape.rows),
            .heads = @intCast(c.heads),
            .kv = @intCast(c.kv),
            .proj_w = @intCast(c.heads * 512),
            .ids_stride = @intCast(c.ids_stride),
            .round_mid = 1,
            .scale = 0.0625,
            .row_off = @intCast(c.row_off),
        };
        e.setPipeline(c.sparse_pipe);
        e.setBuffer(c.q_r.buf, c.q_r.off, 0);
        e.setBuffer(c.k_r.buf, c.k_r.off, 1);
        e.setBuffer(c.v_r.buf, c.v_r.off, 2);
        e.setBuffer(c.gp_r.buf, c.gp_r.off, 3);
        e.setBuffer(c.ids_r.buf, c.ids_r.off, 4);
        e.setBuffer(c.keys_r.buf, c.keys_r.off, 5);
        e.setBuffer(c.sparse_r.buf, c.sparse_r.off, 6);
        e.setBuffer(c.o_r.buf, c.o_r.off, 7);
        e.setBytes(std.mem.asBytes(&sa), 8);
        e.dispatchGroups(.{ .width = c.kv, .height = c.shape.rows - c.row_off, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *QsaSparseCase) usize {
        return c.shape.rows * c.heads * 256;
    }

    pub fn reference(c: *QsaSparseCase, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const proj_w = c.heads * 512;
        const scores = try c.a.alloc(f64, rows);
        defer c.a.free(scores);
        for (0..rows) |r| {
            const is_sp = r >= c.row_off;
            const n_keys: usize = if (is_sp) @intCast(c.keys_h.items[r]) else r + 1;
            for (0..c.heads) |h| {
                const kvh = h / (c.heads / c.kv);
                var m: f64 = -std.math.inf(f64);
                var any_nan = false;
                for (0..n_keys) |j| {
                    const t: usize = if (is_sp) @intCast(c.ids_h.items[r * c.ids_stride + j]) else j;
                    var dot: f64 = 0;
                    for (0..256) |d| {
                        dot += @as(f64, spec.fromBf16(c.q_h.items[(r * c.heads + h) * 256 + d])) *
                            @as(f64, spec.fromBf16(c.k_h.items[(t * c.kv + kvh) * 256 + d]));
                    }
                    const sc = dot * 0.0625;
                    if (std.math.isNan(sc)) any_nan = true;
                    scores[j] = sc;
                    if (sc > m) m = sc;
                }
                var lsum: f64 = 0;
                for (0..n_keys) |j| {
                    scores[j] = if (any_nan) std.math.nan(f64) else @exp(scores[j] - m);
                    lsum += scores[j];
                }
                for (0..256) |d| {
                    var acc: f64 = 0;
                    var mg: f64 = 0;
                    for (0..n_keys) |j| {
                        const t: usize = if (is_sp) @intCast(c.ids_h.items[r * c.ids_stride + j]) else j;
                        const p = scores[j] / lsum;
                        const vv: f64 = spec.fromBf16(c.v_h.items[(t * c.kv + kvh) * 256 + d]);
                        acc += p * vv;
                        mg += @abs(p * vv);
                    }
                    const gval: f64 = spec.fromBf16(c.gp_h.items[r * proj_w + h * 512 + 256 + d]);
                    const sig = 1.0 / (1.0 + @exp(-gval));
                    const out = acc * sig;
                    const idx = (r * c.heads + h) * 256 + d;
                    want[idx] = out;
                    mag[idx] = @abs(out) + mg + 1.0;
                }
            }
        }
    }

    pub fn bounds(_: *QsaSparseCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (want, mag, allow) |w, m, *al| {
            al.* = @max(al.*, 0x1p-7 * m + 0x1p-6 * @abs(w) + 0x1p-12);
        }
    }

    fn kernel(c: *QsaSparseCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QsaSparseCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .mids = 4, .out = .bf16, .served = &sparse_shapes },
            .ctx = c,
            .vt = vt,
            .control = switch (c.mode) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_row_off => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [3]QsaSparseCase = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 qsa_sparse_flash_nax " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const base = family.metal_attention.flash_nax_source;
                const src = switch (mode) {
                    .production => try a.dupe(u8, base),
                    .bad_nan => blk: {
                        const needle = "return bfloat(res);";
                        if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                        break :blk try std.mem.replaceOwned(u8, a, base, needle, "return isnan(res) ? bfloat(0.0f) : bfloat(res);");
                    },
                    .bad_row_off => blk: {
                        const needle = "const uint r = a.row_off + tg.y;";
                        if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                        break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint r = tg.y;");
                    },
                };
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const fp = try mtl.Pipeline.init(device, lib, "qwen4_qsa_flash_nax", false);
                errdefer fp.deinit();
                const sp = try mtl.Pipeline.init(device, lib, "qwen4_qsa_sparse_flash_nax", false);
                const c = &s.cases[s.made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .flash_pipe = fp, .sparse_pipe = sp, .mode = mode };
                s.made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
