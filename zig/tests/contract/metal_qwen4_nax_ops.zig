//! Contract suite for Qwen4 Metal 4 QSA Flash NAX and GDN Fast/Chunk NAX + planted controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;

const FlashArgs = extern struct { rows: u32, start: u32, heads: u32, kv: u32, proj_w: u32, round_mid: u32, scale: f32, pad0: u32 = 0 };
const IdxArgs = extern struct { rows: u32, nb: u32, widest: u32, top: u32 };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const QsaControl = enum { production, bad_nan };
const qsa_flash_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 512, .k = 32 },
    .{ .rows = 40, .n = 512, .k = 40 },
};
const qsa_idx_shapes = [_]spec.Shape{
    .{ .rows = 16, .n = 64, .k = 128 },
    .{ .rows = 24, .n = 64, .k = 128 },
};

const QsaFlashCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    control: QsaControl,
    shape: spec.Shape = qsa_flash_shapes[0],
    heads: usize = 2,
    kv: usize = 1,
    q_h: std.ArrayList(u16) = .empty,
    k_h: std.ArrayList(u16) = .empty,
    v_h: std.ArrayList(u16) = .empty,
    gp_h: std.ArrayList(u16) = .empty,
    q_r: rig.Ref = undefined,
    k_r: rig.Ref = undefined,
    v_r: rig.Ref = undefined,
    gp_r: rig.Ref = undefined,
    o_r: rig.Ref = undefined,

    fn deinit(c: *QsaFlashCase) void {
        c.gp_h.deinit(c.a);
        c.v_h.deinit(c.a);
        c.k_h.deinit(c.a);
        c.q_h.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *QsaFlashCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const proj_w = c.heads * 512;
        c.q_h.clearRetainingCapacity();
        c.k_h.clearRetainingCapacity();
        c.v_h.clearRetainingCapacity();
        c.gp_h.clearRetainingCapacity();
        try c.q_h.resize(c.a, rows * c.heads * 256);
        try c.k_h.resize(c.a, rows * c.kv * 256);
        try c.v_h.resize(c.a, rows * c.kv * 256);
        try c.gp_h.resize(c.a, rows * proj_w);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.q_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.k_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.v_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.gp_h.items) |*x| x.* = spec.toBf16(rng.float(f32) * 2.0 - 1.0);
        if (fill == .nonfinite) {
            c.q_h.items[0] = spec.toBf16(std.math.nan(f32));
        }
        c.q_r = try c.rig.input(std.mem.sliceAsBytes(c.q_h.items));
        c.k_r = try c.rig.input(std.mem.sliceAsBytes(c.k_h.items));
        c.v_r = try c.rig.input(std.mem.sliceAsBytes(c.v_h.items));
        c.gp_r = try c.rig.input(std.mem.sliceAsBytes(c.gp_h.items));
        c.o_r = try c.rig.output(rows * c.heads * 256 * 2);
        return true;
    }

    pub fn run(c: *QsaFlashCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const fa: FlashArgs = .{
            .rows = @intCast(c.shape.rows),
            .start = 0,
            .heads = @intCast(c.heads),
            .kv = @intCast(c.kv),
            .proj_w = @intCast(c.heads * 512),
            .round_mid = 1,
            .scale = 0.0625,
        };
        e.setPipeline(c.pipe);
        e.setBuffer(c.q_r.buf, c.q_r.off, 0);
        e.setBuffer(c.k_r.buf, c.k_r.off, 1);
        e.setBuffer(c.v_r.buf, c.v_r.off, 2);
        e.setBuffer(c.gp_r.buf, c.gp_r.off, 3);
        e.setBuffer(c.o_r.buf, c.o_r.off, 4);
        e.setBytes(std.mem.asBytes(&fa), 5);
        e.dispatchGroups(.{ .width = c.heads, .height = (c.shape.rows + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *QsaFlashCase) usize {
        return c.shape.rows * c.heads * 256;
    }

    pub fn reference(c: *QsaFlashCase, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const proj_w = c.heads * 512;
        const scores = try c.a.alloc(f64, rows);
        defer c.a.free(scores);
        for (0..rows) |r| for (0..c.heads) |h| {
            const kvh = h / (c.heads / c.kv);
            var m: f64 = -std.math.inf(f64);
            var any_nan = false;
            for (0..r + 1) |t| {
                var dot: f64 = 0;
                for (0..256) |d| {
                    dot += @as(f64, spec.fromBf16(c.q_h.items[(r * c.heads + h) * 256 + d])) *
                        @as(f64, spec.fromBf16(c.k_h.items[(t * c.kv + kvh) * 256 + d]));
                }
                const sc = dot * 0.0625;
                if (std.math.isNan(sc)) any_nan = true;
                scores[t] = sc;
                if (sc > m) m = sc;
            }
            var lsum: f64 = 0;
            for (0..r + 1) |t| {
                scores[t] = if (any_nan) std.math.nan(f64) else @exp(scores[t] - m);
                lsum += scores[t];
            }
            for (0..256) |d| {
                var acc: f64 = 0;
                var mg: f64 = 0;
                for (0..r + 1) |t| {
                    const p = scores[t] / lsum;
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
        };
    }

    pub fn bounds(_: *QsaFlashCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        // qwen4_qsa_flash_nax rounds softmax P weights to bfloat in TG memory before NAX P@V.
        for (want, mag, allow) |w, m, *al| {
            al.* = @max(al.*, 0x1p-7 * m + 0x1p-6 * @abs(w) + 0x1p-12);
        }
    }

    fn kernel(c: *QsaFlashCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QsaFlashCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .mids = 4, .out = .bf16, .served = &qsa_flash_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.control == .bad_nan) .nonfinite else null,
        };
    }
};

const QsaIdxCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    shape: spec.Shape = qsa_idx_shapes[0],
    q_h: std.ArrayList(u16) = .empty,
    p_h: std.ArrayList(u16) = .empty,
    comp_h: std.ArrayList(i32) = .empty,
    q_r: rig.Ref = undefined,
    p_r: rig.Ref = undefined,
    comp_r: rig.Ref = undefined,
    sc_r: rig.Ref = undefined,

    fn deinit(c: *QsaIdxCase) void {
        c.comp_h.deinit(c.a);
        c.p_h.deinit(c.a);
        c.q_h.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *QsaIdxCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const nb = s.n;
        c.q_h.clearRetainingCapacity();
        c.p_h.clearRetainingCapacity();
        c.comp_h.clearRetainingCapacity();
        try c.q_h.resize(c.a, rows * 4 * 128);
        try c.p_h.resize(c.a, nb * 128);
        try c.comp_h.resize(c.a, rows);
        @memset(c.comp_h.items, @intCast(nb));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.q_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.p_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        if (fill == .nonfinite) {
            for (0..128) |d| c.p_h.items[d] = spec.toBf16(1.0);
            c.q_h.items[0] = spec.toBf16(std.math.inf(f32));
        }
        c.q_r = try c.rig.input(std.mem.sliceAsBytes(c.q_h.items));
        c.p_r = try c.rig.input(std.mem.sliceAsBytes(c.p_h.items));
        c.comp_r = try c.rig.input(std.mem.sliceAsBytes(c.comp_h.items));
        c.sc_r = try c.rig.output(rows * nb * 4);
        return true;
    }

    pub fn run(c: *QsaIdxCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const ia: IdxArgs = .{ .rows = @intCast(c.shape.rows), .nb = @intCast(c.shape.n), .widest = @intCast(c.shape.n), .top = 8 };
        e.setPipeline(c.pipe);
        e.setBuffer(c.q_r.buf, c.q_r.off, 0);
        e.setBuffer(c.p_r.buf, c.p_r.off, 1);
        e.setBuffer(c.comp_r.buf, c.comp_r.off, 2);
        e.setBuffer(c.sc_r.buf, c.sc_r.off, 3);
        e.setBytes(std.mem.asBytes(&ia), 4);
        e.dispatchGroups(.{ .width = (c.shape.n + 63) / 64, .height = (c.shape.rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *QsaIdxCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *QsaIdxCase, want: []f64, mag: []f64) !void {
        const inv = 1.0 / @sqrt(128.0);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |b| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..4) |h| {
                var dot: f64 = 0;
                for (0..128) |d| {
                    const qv: f64 = spec.fromBf16(c.q_h.items[(r * 4 + h) * 128 + d]);
                    const pv: f64 = spec.fromBf16(c.p_h.items[b * 128 + d]);
                    dot += qv * pv;
                    mg += @abs(qv * pv);
                }
                sum += if (std.math.isNan(dot)) dot else @max(dot, 0.0);
            }
            want[r * c.shape.n + b] = sum * inv;
            mag[r * c.shape.n + b] = mg * inv;
        };
    }

    pub fn bounds(_: *QsaIdxCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        const g128 = spec.gamma(128.0, spec.unit(.f32));
        for (want, mag, allow) |w, m, *al| {
            al.* = @max(al.*, g128 * m + 8.0 * spec.unit(.f32) * @abs(w) + 0x1p-24);
        }
    }

    fn kernel(c: *QsaIdxCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(QsaIdxCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 8, .out = .f32, .served = &qsa_idx_shapes },
            .ctx = c,
            .vt = vt,
        };
    }
};

const GdnMode = enum { fast_split, chunk_nax, chunk_nax_bad_shapes };
const gdn_fast_shapes = [_]spec.Shape{
    .{ .rows = 1, .n = 256, .k = 128 },
    .{ .rows = 8, .n = 256, .k = 128 },
    .{ .rows = 16, .n = 256, .k = 128 },
};
/// Main's GDN fast library before the 512-thread rows=1 split: the frozen byte oracle for that path.
const gdn_fast_main = @embedFile("baselines/qwen4_gdn_fast_main.metal.txt");
const gdn_chunk_shapes = [_]spec.Shape{
    .{ .rows = 64, .n = 256, .k = 128 },
};

const GdnNaxCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    mode: GdnMode,
    kernels: family.metal_gdn.Kernels(mtl),
    bad_recur: ?mtl.Pipeline = null,
    frozen: ?[2]mtl.Pipeline = null, // main's rows=1 split and norm gate, fast_split only
    shape: spec.Shape = gdn_fast_shapes[0],
    views: [10]family.metal_gdn.Kernels(mtl).View = undefined,
    arena: ?std.heap.ArenaAllocator = null,
    fixture: ?family.gdn_reference.Fixture = null,

    fn deinit(c: *GdnNaxCase) void {
        if (c.arena) |*ar| ar.deinit();
        if (c.bad_recur) |p| p.deinit();
        if (c.frozen) |f| for (f) |p| p.deinit();
        c.kernels.deinit();
        c.rig.deinit();
    }

    pub fn prepare(c: *GdnNaxCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        if (c.arena) |*ar| ar.deinit();
        c.arena = std.heap.ArenaAllocator.init(c.a);
        c.shape = s;
        const p: family.cuda_gdn.Params = .{ .rows = s.rows, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 };
        const sz = try family.cuda_gdn.sizes(p);
        const f = try family.gdn_reference.Fixture.make(c.arena.?.allocator(), p, .readout, @fromBackingInt(@intCast(@backingInt(fill))), seed);
        c.fixture = f;
        for ([_]usize{ 0, 1, 3, 2, 4, 5, 6 }, 0..) |from, i| {
            const bytes = f.inputs[from];
            const ref = try c.rig.input(bytes);
            c.views[i] = .{ .buffer = ref.buf, .offset = ref.off, .len = bytes.len };
        }
        const out_ref = try c.rig.output(sz.output);
        c.views[7] = .{ .buffer = out_ref.buf, .offset = out_ref.off, .len = sz.output };
        const cs_out = try c.rig.scratch(sz.conv_state);
        c.views[8] = .{ .buffer = cs_out.buf, .offset = cs_out.off, .len = sz.conv_state };
        const st_out = try c.rig.scratch(sz.state);
        c.views[9] = .{ .buffer = st_out.buf, .offset = st_out.off, .len = sz.state };
        return true;
    }

    pub fn run(c: *GdnNaxCase) !void {
        const pass = c.rig.begin();
        const p: family.cuda_gdn.Params = .{ .rows = c.shape.rows, .keys = 1, .values = 2, .eps = 1e-6, .gate = .silu, .row_stride = 0, .weight_flags = 3 };
        if (c.bad_recur) |br| {
            const saved = c.kernels.chunk_nax.?.recur;
            c.kernels.chunk_nax.?.recur = br;
            defer c.kernels.chunk_nax.?.recur = saved;
            try c.kernels.encodeLastOnly(pass.e, p, c.views, true);
        } else {
            try c.kernels.encodeLastOnly(pass.e, p, c.views, true);
        }
        try c.rig.finish(pass);
        if (c.frozen) |old| if (c.shape.rows == 1) try c.sameAsMain(old);
    }

    /// The rows=1 split's output, conv state and recurrent state equal main's 256-thread split byte for byte.
    fn sameAsMain(c: *GdnNaxCase, old: [2]mtl.Pipeline) !void {
        var main = c.views;
        for (7..10) |i| {
            const ref = try c.rig.scratch(c.views[i].len);
            main[i] = .{ .buffer = ref.buf, .offset = ref.off, .len = c.views[i].len };
        }
        try c.runMain(old, main);
        for (7..10) |i| if (!std.mem.eql(u8, viewBytes(c.views[i]), viewBytes(main[i]))) return error.Qwen4GdnR1NotMainBytes;
        const state = try c.rig.scratch(c.views[2].len); // planted control: private state, outside the input transcript
        @memcpy(c.rig.bytes(state, c.views[2].len), viewBytes(c.views[2]));
        c.rig.bytes(state, c.views[2].len)[3] ^= 0x40;
        main[2] = .{ .buffer = state.buf, .offset = state.off, .len = c.views[2].len };
        try c.runMain(old, main);
        if (std.mem.eql(u8, viewBytes(c.views[9]), viewBytes(main[9]))) return error.Qwen4GdnR1ControlBlind;
    }

    /// Main's rows=1 encoding: the split at 256 threads, then the norm gate, on the views encodeLastOnly binds.
    fn runMain(c: *GdnNaxCase, old: [2]mtl.Pipeline, v: [10]family.metal_gdn.Kernels(mtl).View) !void {
        const args: family.metal_gdn.FastArgs = .{ .nk = 1, .nv = 2, .rows = 1, .is_sigmoid = 0, .norm_round = 1, .conv_round = 0, .eps = 1e-6, .last_only = 1, .state_stride = 0 };
        const pass = c.rig.begin();
        pass.e.setPipeline(old[0]);
        for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9 }, 0..) |vi, bi| pass.e.setBuffer(v[vi].buffer, v[vi].offset, bi);
        pass.e.setBytes(std.mem.asBytes(&args), 9);
        pass.e.dispatchGroups(mtl.Size.of(2, 4, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(old[1]);
        pass.e.setBuffer(v[0].buffer, v[0].offset, 0);
        pass.e.setBuffer(v[6].buffer, v[6].offset, 1);
        pass.e.setBuffer(v[7].buffer, v[7].offset, 2);
        pass.e.setBytes(std.mem.asBytes(&args), 3);
        pass.e.dispatchGroups(mtl.Size.of(2, 1, 1), mtl.Size.of(32, 1, 1));
        try c.rig.finish(pass);
    }

    fn viewBytes(v: family.metal_gdn.Kernels(mtl).View) []const u8 {
        return v.buffer.contents()[v.offset..][0..v.len];
    }

    pub fn count(c: *GdnNaxCase) usize {
        return c.shape.rows * 2 * 128;
    }

    pub fn reference(c: *GdnNaxCase, want: []f64, mag: []f64) !void {
        const f = c.fixture.?;
        @memcpy(want, f.want);
        for (want, mag) |w, *m| m.* = @abs(w) + 1.0;
    }

    pub fn bounds(c: *GdnNaxCase, want: []const f64, _: []const f64, allow: []f64) !void {
        const f = c.fixture.?;
        const extra: f64 = if (c.mode == .fast_split) 0.0 else 2.5e-4;
        for (want, f.error_bound, allow) |w, eb, *al| {
            al.* = @max(al.*, eb + 0x1p-7 * @abs(w) + extra);
        }
    }

    fn kernel(c: *GdnNaxCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(GdnNaxCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthK,
                .ops = 64,
                .mids = 16,
                .out = .bf16,
                .served = if (c.mode == .fast_split) &gdn_fast_shapes else &gdn_chunk_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .chunk_nax_bad_shapes) .shapes else null,
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    qsa_flash: [2]QsaFlashCase = undefined,
    qsa_flash_made: usize = 0,
    qsa_idx: ?QsaIdxCase = null,
    gdn: [3]GdnNaxCase = undefined,
    gdn_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        inline for (std.enums.values(QsaControl)) |ctrl| {
            const label = "metal Qwen4 qsa_flash_nax " ++ @tagName(ctrl);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const base = family.metal_attention.flash_nax_source;
                const src = if (ctrl == .production) try a.dupe(u8, base) else blk: {
                    const needle = "return bfloat(res);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "return isnan(res) ? bfloat(0.0f) : bfloat(res);");
                };
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const pipe = try mtl.Pipeline.init(device, lib, "qwen4_qsa_flash_nax", false);
                const c = &s.qsa_flash[s.qsa_flash_made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .control = ctrl };
                s.qsa_flash_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        const idx_label = "metal Qwen4 qsa_idx_scores_nax production";
        if (only == null or std.mem.indexOf(u8, idx_label, only.?) != null) {
            const lib = try mtl.Library.fromSource(device, family.metal_attention.flash_nax_source, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, "qwen4_qsa_idx_scores_nax", false);
            s.qsa_idx = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe };
            try out.append(a, s.qsa_idx.?.kernel(idx_label));
        }
        inline for (std.enums.values(GdnMode)) |mode| {
            const label = "metal Qwen4 gdn_nax " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const text = try family.metal_gdn.source(a, 1, 2, .silu);
                defer a.free(text);
                var k = try family.metal_gdn.Kernels(mtl).loadMetal4(device, text, 1, 2, .silu, true, false);
                errdefer k.deinit();
                var bad: ?mtl.Pipeline = null;
                var frozen: ?[2]mtl.Pipeline = null;
                if (mode == .fast_split) { // a tensor-unit Metal 4 device takes the 512-thread rows=1 split
                    const r1 = k.fast_r1 orelse return error.Qwen4GdnR1Missing;
                    if (r1.maxThreads() < 512 or k.fast_norm == null) return error.Qwen4GdnR1Missing;
                    const flib = try mtl.Library.fromSource(device, gdn_fast_main, mtl.CompileOptions.mlx());
                    defer flib.deinit();
                    const old_r1 = try mtl.Pipeline.init(device, flib, "qwen4_gdn_step_r1_split", false);
                    errdefer old_r1.deinit();
                    frozen = .{ old_r1, try mtl.Pipeline.init(device, flib, "qwen4_gdn_norm_gate", false) };
                }
                if (mode == .chunk_nax_bad_shapes) {
                    const base = family.metal_gdn.chunk_nax_source;
                    const needle = "op.run(left, right, o_acc);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    const mutated = try std.mem.replaceOwned(u8, a, base, needle, "// planted control: drop intra-chunk M@Unet");
                    defer a.free(mutated);
                    const mlib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
                    defer mlib.deinit();
                    bad = try mtl.Pipeline.init(device, mlib, "qwen4_gdn_chunk_recur_nax", false);
                }
                const c = &s.gdn[s.gdn_made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .mode = mode, .kernels = k, .bad_recur = bad, .frozen = frozen };
                s.gdn_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.gdn[0..s.gdn_made]) |*c| c.deinit();
        if (s.qsa_idx) |*c| c.deinit();
        for (s.qsa_flash[0..s.qsa_flash_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
