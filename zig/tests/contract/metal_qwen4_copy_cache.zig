//! Metal contract suite and planted controls for qwen4_qsa_cache_write_u16 and qwen4_copy_cols_u16.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const sentinel: u16 = 0xdead;

const CacheWriteArgs = extern struct {
    rows: u32,
    start: u32,
    kv: u32,
    proj_w: u32,
    index_dim: u32,
    v_off: u32,
    ik_off: u32,
    write_k: u32,
};

const CopyColsArgs = extern struct {
    src_stride: u64,
    dst_stride: u64,
    width: u32,
    rows: u32,
};

const CacheControl = enum { production, bad_shapes, bad_nan };
const CopyControl = enum { production, bad_shapes, bad_nan };

const CacheCfg = struct { shape: spec.Shape, start: usize, kv: usize, index_dim: usize, v_off: usize, ik_off: usize, write_k: bool };
const cache_cfgs = [_]CacheCfg{
    .{ .shape = .{ .rows = 6, .n = 2, .k = 1 }, .start = 3, .kv = 2, .index_dim = 128, .v_off = 512, .ik_off = 1024, .write_k = true },
    .{ .shape = .{ .rows = 4, .n = 2, .k = 0 }, .start = 5, .kv = 2, .index_dim = 128, .v_off = 512, .ik_off = 1024, .write_k = false },
    .{ .shape = .{ .rows = 2, .n = 4, .k = 1 }, .start = 0, .kv = 4, .index_dim = 320, .v_off = 256, .ik_off = 1280, .write_k = true },
};
const cache_served = [_]spec.Shape{ cache_cfgs[0].shape, cache_cfgs[1].shape, cache_cfgs[2].shape };

const CopyCfg = struct { shape: spec.Shape, col: usize };
const copy_cfgs = [_]CopyCfg{
    .{ .shape = .{ .rows = 6, .n = 32, .k = 16 }, .col = 8 },
    .{ .shape = .{ .rows = 5, .n = 19, .k = 11 }, .col = 3 },
    .{ .shape = .{ .rows = 4, .n = 32, .k = 16 }, .col = 1 },
};
const copy_served = [_]spec.Shape{ copy_cfgs[0].shape, copy_cfgs[1].shape, copy_cfgs[2].shape };

fn patchOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, src, needle) orelse return error.MissingControlAnchor;
    return std.mem.concat(a, u8, &.{ src[0..idx], repl, src[idx + needle.len ..] });
}

fn cacheSource(a: std.mem.Allocator, control: CacheControl) ![]u8 {
    const base = family.metal_attention.default_cache_write_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_shapes => patchOnce(a, base, "ulong(a.start + r)", "ulong(r)"),
        .bad_nan => blk: {
            const p1 = try patchOnce(a, base, "Kc[dst] = Kin[(ulong(r) * a.kv + h) * 256u + tid];", "{ ushort kv_raw = Kin[(ulong(r) * a.kv + h) * 256u + tid]; Kc[dst] = ((kv_raw & 0x7fffu) > 0x7f80u) ? 0u : kv_raw; }");
            defer a.free(p1);
            break :blk patchOnce(a, p1, "Vc[dst] = GP[ulong(r) * a.proj_w + a.v_off + h * 256u + tid];", "ushort vv_raw = GP[ulong(r) * a.proj_w + a.v_off + h * 256u + tid]; Vc[dst] = ((vv_raw & 0x7fffu) > 0x7f80u) ? 0u : vv_raw;");
        },
    };
}

fn copySource(a: std.mem.Allocator, control: CopyControl) ![]u8 {
    const base = family.metal_copy_cols.source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_shapes => patchOnce(a, base, "const ulong drow = ulong(tid.y) * a.dst_stride;", "const ulong drow = 0ul;"),
        .bad_nan => copyNanSource(a),
    };
}

fn copyNanSource(a: std.mem.Allocator) ![]u8 {
    const base = family.metal_copy_cols.source;
    const p1 = try patchOnce(a, base, "if (vec_ok) {", "if (false && vec_ok) {");
    defer a.free(p1);
    return patchOnce(a, p1, "dst[drow + tid.x] = src[srow + tid.x];", "ushort vv_raw = src[srow + tid.x]; dst[drow + tid.x] = ((vv_raw & 0x7fffu) > 0x7f80u) ? 0u : vv_raw;");
}

fn alignUp(n: usize, a: usize) usize {
    return (n + a - 1) & ~(a - 1);
}

fn fillRandomU16(rng: std.Random, buf: []u16) void {
    for (buf) |*v| v.* = rng.int(u16);
}

const CacheCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    control: CacheControl,
    cfg: CacheCfg = cache_cfgs[0],
    gp_h: []u16 = &.{},
    kin_h: []u16 = &.{},
    want_h: []u16 = &.{},
    gp_r: rig.Ref = undefined,
    kin_r: rig.Ref = undefined,
    out_r: rig.Ref = undefined,
    kc_off: usize = 0,
    vc_off: usize = 0,
    ic_off: usize = 0,
    proj_w: usize = 0,

    fn deinit(c: *CacheCase) void {
        c.a.free(c.gp_h);
        c.a.free(c.kin_h);
        c.a.free(c.want_h);
        c.rig.deinit();
        c.pipe.deinit();
    }

    fn label(control: CacheControl) []const u8 {
        return switch (control) {
            .production => "qwen4-native qsa-cache qwen4_qsa_cache_write_u16",
            .bad_shapes => "control: qwen4-native qsa-cache bad_shapes qwen4_qsa_cache_write_u16",
            .bad_nan => "control: qwen4-native qsa-cache bad_nan qwen4_qsa_cache_write_u16",
        };
    }

    pub fn prepare(c: *CacheCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        const cfg = for (cache_cfgs) |cand| {
            if (std.meta.eql(cand.shape, s)) break cand;
        } else return false;
        c.rig.reset();
        c.cfg = cfg;
        const rows = s.rows;
        c.proj_w = cfg.ik_off + cfg.index_dim + 32;
        const total_rows = cfg.start + rows + 1;
        const kv_elems = total_rows * cfg.kv * 256;
        const ic_elems = total_rows * cfg.index_dim;
        c.kc_off = 0;
        c.vc_off = alignUp(kv_elems * 2, 256);
        c.ic_off = alignUp(c.vc_off + kv_elems * 2, 256);
        const out_bytes = c.ic_off + ic_elems * 2;
        c.a.free(c.gp_h);
        c.a.free(c.kin_h);
        c.a.free(c.want_h);
        c.gp_h = try c.a.alloc(u16, rows * c.proj_w);
        c.kin_h = try c.a.alloc(u16, rows * cfg.kv * 256);
        c.want_h = try c.a.alloc(u16, out_bytes / 2);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillRandomU16(rng, c.gp_h);
        fillRandomU16(rng, c.kin_h);
        if (fill == .nonfinite) {
            c.gp_h[cfg.v_off] = 0x7fc1;
            c.gp_h[cfg.v_off + 1] = 0x7f80;
            c.gp_h[cfg.ik_off] = 0xff80;
            c.kin_h[0] = 0x7fc3;
            c.kin_h[1] = 0x7f81;
        }
        @memset(c.want_h, sentinel);
        for (0..rows) |r| {
            const dr = cfg.start + r;
            for (0..cfg.kv) |h| {
                const dst = (dr * cfg.kv + h) * 256;
                if (cfg.write_k) {
                    const src_k = (r * cfg.kv + h) * 256;
                    @memcpy(c.want_h[c.kc_off / 2 + dst ..][0..256], c.kin_h[src_k..][0..256]);
                }
                const src_v = r * c.proj_w + cfg.v_off + h * 256;
                @memcpy(c.want_h[c.vc_off / 2 + dst ..][0..256], c.gp_h[src_v..][0..256]);
            }
            const dst_ic = c.ic_off / 2 + dr * cfg.index_dim;
            const src_ic = r * c.proj_w + cfg.ik_off;
            @memcpy(c.want_h[dst_ic..][0..cfg.index_dim], c.gp_h[src_ic..][0..cfg.index_dim]);
        }
        c.gp_r = try c.rig.input(std.mem.sliceAsBytes(c.gp_h));
        c.kin_r = try c.rig.input(std.mem.sliceAsBytes(c.kin_h));
        c.out_r = try c.rig.output(out_bytes);
        @memset(std.mem.bytesAsSlice(u16, c.rig.bytes(c.out_r, out_bytes)), sentinel);
        return true;
    }

    pub fn run(c: *CacheCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const args: CacheWriteArgs = .{
            .rows = @intCast(c.cfg.shape.rows),
            .start = @intCast(c.cfg.start),
            .kv = @intCast(c.cfg.kv),
            .proj_w = @intCast(c.proj_w),
            .index_dim = @intCast(c.cfg.index_dim),
            .v_off = @intCast(c.cfg.v_off),
            .ik_off = @intCast(c.cfg.ik_off),
            .write_k = @intFromBool(c.cfg.write_k),
        };
        e.setPipeline(c.pipe);
        e.setBuffer(c.gp_r.buf, c.gp_r.off, 0);
        e.setBuffer(c.kin_r.buf, c.kin_r.off, 1);
        e.setBuffer(c.out_r.buf, c.out_r.off + c.kc_off, 2);
        e.setBuffer(c.out_r.buf, c.out_r.off + c.vc_off, 3);
        e.setBuffer(c.out_r.buf, c.out_r.off + c.ic_off, 4);
        e.setBytes(std.mem.asBytes(&args), 5);
        e.dispatchGroups(mtl.Size.of(c.cfg.kv + 1, c.cfg.shape.rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        try c.rig.finish(pass);
    }

    pub fn count(c: *CacheCase) usize {
        return c.want_h.len;
    }
    pub fn reference(_: *CacheCase, _: []f64, _: []f64) !void {}
    pub fn check(c: *CacheCase, _: g.Gate) !?[]const u8 {
        const got = try c.rig.outputBytes();
        const want = std.mem.sliceAsBytes(c.want_h);
        if (!std.mem.eql(u8, got, want)) return "qsa_cache_write_u16 output bytes differ from exact copy/sentinel reference";
        return null;
    }

    const vt = g.hooks(CacheCase);
    fn kernel(c: *CacheCase) g.Kernel {
        return .{
            .ctx = c,
            .vt = &vt,
            .control = switch (c.control) {
                .production => null,
                .bad_shapes => .shapes,
                .bad_nan => .nonfinite,
            },
            .spec = .{
                .name = label(c.control),
                .accum = .none,
                .depth = struct {
                    fn d(_: spec.Shape) usize {
                        return 1;
                    }
                }.d,
                .ops = 0,
                .mids = 0,
                .out = .bf16,
                .served = &cache_served,
                .sums = .{ .f16 = 0, .bf16 = 0, .why = "pure 16-bit copy without arithmetic" },
            },
        };
    }
};

const CopyCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    control: CopyControl,
    cfg: CopyCfg = copy_cfgs[0],
    src_h: []u16 = &.{},
    want_h: []u16 = &.{},
    src_r: rig.Ref = undefined,
    out_r: rig.Ref = undefined,

    fn deinit(c: *CopyCase) void {
        c.a.free(c.src_h);
        c.a.free(c.want_h);
        c.rig.deinit();
        c.pipe.deinit();
    }

    fn label(control: CopyControl) []const u8 {
        return switch (control) {
            .production => "qwen4-native copy-cols qwen4_copy_cols_u16",
            .bad_shapes => "control: qwen4-native copy-cols bad_shapes qwen4_copy_cols_u16",
            .bad_nan => "control: qwen4-native copy-cols bad_nan qwen4_copy_cols_u16",
        };
    }

    pub fn prepare(c: *CopyCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        const cfg = for (copy_cfgs) |cand| {
            if (std.meta.eql(cand.shape, s)) break cand;
        } else return false;
        c.rig.reset();
        c.cfg = cfg;
        const rows = s.rows;
        const out_w = s.n;
        const width = s.k;
        c.a.free(c.src_h);
        c.a.free(c.want_h);
        c.src_h = try c.a.alloc(u16, rows * width);
        c.want_h = try c.a.alloc(u16, rows * out_w);
        var prng = std.Random.DefaultPrng.init(seed);
        fillRandomU16(prng.random(), c.src_h);
        if (fill == .nonfinite) {
            c.src_h[0] = 0x7fc1;
            c.src_h[1] = 0x7f80;
            c.src_h[width] = 0xff80;
            c.src_h[width + 1] = 0x7f85;
        }
        @memset(c.want_h, sentinel);
        for (0..rows) |r| @memcpy(c.want_h[r * out_w + cfg.col ..][0..width], c.src_h[r * width ..][0..width]);
        c.src_r = try c.rig.input(std.mem.sliceAsBytes(c.src_h));
        c.out_r = try c.rig.output(c.want_h.len * 2);
        @memset(std.mem.bytesAsSlice(u16, c.rig.bytes(c.out_r, c.want_h.len * 2)), sentinel);
        return true;
    }

    pub fn run(c: *CopyCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const width = c.cfg.shape.k;
        const out_w = c.cfg.shape.n;
        const rows = c.cfg.shape.rows;
        const args: CopyColsArgs = .{ .src_stride = @intCast(width), .dst_stride = @intCast(out_w), .width = @intCast(width), .rows = @intCast(rows) };
        const dst_off = c.out_r.off + c.cfg.col * 2;
        const aligned_vec = (((width | out_w) & 7) == 0) and (((c.src_r.off | dst_off) & 15) == 0);
        const x_threads: usize = if (aligned_vec) (width >> 3) else width;
        e.setPipeline(c.pipe);
        e.setBuffer(c.src_r.buf, c.src_r.off, 0);
        e.setBuffer(c.out_r.buf, dst_off, 1);
        e.setBytes(std.mem.asBytes(&args), 2);
        e.dispatchThreads(mtl.Size.of(x_threads, rows, 1), mtl.Size.of(@min(x_threads, 256), 1, 1));
        e.barrier();
        try c.rig.finish(pass);
    }

    pub fn count(c: *CopyCase) usize {
        return c.want_h.len;
    }
    pub fn reference(_: *CopyCase, _: []f64, _: []f64) !void {}
    pub fn check(c: *CopyCase, _: g.Gate) !?[]const u8 {
        const got = try c.rig.outputBytes();
        const want = std.mem.sliceAsBytes(c.want_h);
        if (!std.mem.eql(u8, got, want)) return "copy_cols_u16 output bytes differ from exact copy/sentinel reference";
        return null;
    }

    const vt = g.hooks(CopyCase);
    fn kernel(c: *CopyCase) g.Kernel {
        return .{
            .ctx = c,
            .vt = &vt,
            .control = switch (c.control) {
                .production => null,
                .bad_shapes => .shapes,
                .bad_nan => .nonfinite,
            },
            .spec = .{
                .name = label(c.control),
                .accum = .none,
                .depth = struct {
                    fn d(_: spec.Shape) usize {
                        return 1;
                    }
                }.d,
                .ops = 0,
                .mids = 0,
                .out = .bf16,
                .served = &copy_served,
                .sums = .{ .f16 = 0, .bf16 = 0, .why = "pure 16-bit copy without arithmetic" },
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cache_cases: [3]CacheCase = undefined,
    cache_made: usize = 0,
    copy_cases: [3]CopyCase = undefined,
    copy_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (std.enums.values(CacheControl)) |control| {
            const name = CacheCase.label(control);
            if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) continue;
            const src = try cacheSource(a, control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, "qwen4_qsa_cache_write_u16", false);
            const case = &s.cache_cases[s.cache_made];
            case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .control = control };
            s.cache_made += 1;
            try out.append(a, case.kernel());
        }
        for (std.enums.values(CopyControl)) |control| {
            const name = CopyCase.label(control);
            if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) continue;
            const src = try copySource(a, control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, "qwen4_copy_cols_u16", false);
            const case = &s.copy_cases[s.copy_made];
            case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .control = control };
            s.copy_made += 1;
            try out.append(a, case.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.copy_cases[0..s.copy_made]) |*c| c.deinit();
        for (s.cache_cases[0..s.cache_made]) |*c| c.deinit();
        const a = s.a;
        a.destroy(s);
    }
};
