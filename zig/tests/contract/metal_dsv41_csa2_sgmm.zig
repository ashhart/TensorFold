//! DeepSeek V4.1 CSA2 Metal 3.2 simdgroup_matrix attention under the contract (Gates 1-4, controls, multi-slot).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("dsv41_attn_ref.zig");

const c = contract.spec;
const g = contract.gates;
const attn = tf.dsv41_metal.attn;
const sgmm = tf.dsv41_metal.csa2_sgmm;
const segs_ = tf.dsv41_metal.segs;
const D = sgmm.head_dim;
const base = "dsv41_attn_sgmm ";

pub const Variant = struct { out: sgmm.Out = .f32, layout: ref.Layout = .decode, split: bool = false, ctl: u8 = 0 };

fn sh(rows: usize, heads: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = heads * D, .k = k };
}

const decode_served = [_]c.Shape{
    sh(8, 8, 16),   sh(4, 8, 512), sh(1, 8, 512), sh(2, 8, 0),
    sh(4, 64, 512), sh(16, 8, 37), sh(3, 2, 5),   sh(5, 9, 131),
};
const split_served = [_]c.Shape{
    sh(1, 8, 512),  sh(4, 8, 512), sh(1, 8, 0),   sh(2, 64, 512),
    sh(4, 64, 512), sh(3, 2, 5),   sh(5, 9, 131), sh(8, 8, 16),
};
const prompt_served = [_]c.Shape{
    sh(8, 8, 16),  sh(4, 8, 512),  sh(16, 8, 64), sh(17, 2, 0),
    sh(3, 8, 512), sh(32, 8, 128), sh(1, 2, 5),
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = ref.depth,
        .out = if (v.out == .f32) .f32 else .bf16,
        .tiles = .{ .{ .size = 16 }, .{ .size = 8 * D, .step = D, .min = D }, .{ .size = 16, .step = 1, .min = 0 } },
        .served = if (v.layout == .prompt) &prompt_served else if (v.split) &split_served else &decode_served,
        .nan = .{ .stated = "non-finite query or key values propagate to NaN through online softmax and FP32 value accumulation, isolated per head" },
        .sums = .{ .f16 = 5, .bf16 = 20, .why = "Q*K^T and P*V accumulate in fp32 simdgroup_float8x8 registers across all 512 dims and all keys" },
    };
}

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: sgmm.Pipelines,
    f: ?ref.Attn = null,
    b: sgmm.Bind = undefined,
    parts: ?sgmm.Ref = null,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        if (v.ctl == 0) {
            p.pipes = try sgmm.Pipelines.load(device);
        } else {
            const text = try std.fmt.allocPrint(a, "#define TF_CTL {d}\n{s}", .{ v.ctl, sources.dsv41.csa2_sgmm });
            defer a.free(text);
            p.pipes = try sgmm.Pipelines.loadSource(device, text);
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Proj) void {
        if (p.f) |*f| f.deinit();
        p.f = null;
        p.parts = null;
        p.rig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            1 => .nonfinite,
            2 => .shapes,
            3 => .sums,
            4 => .repeat,
            else => null,
        };
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(Proj);

    fn call(p: *const Proj) sgmm.Call {
        const f = p.f.?;
        return .{ .rows = @intCast(f.rows), .heads = @intCast(f.heads), .out = p.v.out };
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        if (shape.rows == 0 or shape.n == 0 or shape.n % D != 0) return false;
        sgmm.check(.{ .rows = @intCast(shape.rows), .heads = @intCast(shape.n / D), .out = p.v.out }) catch return false;
        var f = ref.Attn.init(p.a, shape, .{ .layout = p.v.layout }) catch return false;
        errdefer f.deinit();
        try f.fill(fill, seed);
        p.f = f;
        try p.upload(&f);
        return true;
    }

    pub fn upload(p: *Proj, f: *const ref.Attn) !void {
        const r = &p.rig;
        const es = c.size(spec(p.v, p.name).out);
        p.b = .{
            .q = at(try r.input(std.mem.sliceAsBytes(f.q))),
            .w = at(try r.input(std.mem.sliceAsBytes(f.win))),
            .c = at(try r.input(std.mem.sliceAsBytes(f.comp))),
            .i = at(try r.input(std.mem.sliceAsBytes(f.idx))),
            .m = at(try r.input(std.mem.sliceAsBytes(f.meta))),
            .sk = at(try r.input(std.mem.sliceAsBytes(f.sink))),
            .cs = at(try r.input(std.mem.sliceAsBytes(f.cs))),
            .o = at(try r.output(f.outputs() * es)),
        };
        p.parts = if (p.v.split) at(try r.scratch(sgmm.partBytesFor(@intCast(f.rows), @intCast(f.heads)))) else null;
    }

    fn at(r: rig_.Ref) sgmm.Ref {
        return .{ .buf = r.buf, .off = r.off };
    }

    pub fn encode(p: *Proj, e: mtl.ComputeEncoder, row: usize, n: usize) !void {
        const f = p.f.?;
        var b = p.b;
        const es = c.size(spec(p.v, p.name).out);
        b.q.off += row * f.heads * D * 2;
        b.i.off += row * sgmm.max_selected * 4;
        b.m.off += row * @sizeOf(attn.Meta);
        b.o.off += row * f.heads * D * es;
        var cl = p.call();
        cl.rows = @intCast(n);
        if (p.v.split) return sgmm.encodeSplit(&p.pipes, e, b, p.parts.?, cl);
        return sgmm.encodeSingle(&p.pipes, e, b, cl);
    }

    pub fn run(p: *Proj) !void {
        const pass = p.rig.begin();
        try p.encode(pass.e, 0, p.f.?.rows);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.f.?.outputs();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.f.?.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.f.?.simulate(acc, order, out);
    }
};

fn form(split: bool) []const u8 {
    return if (split) "Split-K" else "single pass";
}

const Launch = enum { dispatched, single, split };

/// Rows `row .. row + n` of `all` in one f32 launch of the given form.
fn launchRows(pipes: *const sgmm.Pipelines, e: mtl.ComputeEncoder, all: sgmm.Bind, parts: sgmm.Ref, heads: u32, row: usize, n: u32, how: Launch, keys: u32) !void {
    var b = all;
    b.q.off += row * heads * D * 2;
    b.i.off += row * sgmm.max_selected * 4;
    b.m.off += row * @sizeOf(attn.Meta);
    b.o.off += row * heads * D * 4;
    const cl: sgmm.Call = .{ .rows = n, .heads = heads, .out = .f32 };
    e.barrier();
    return switch (how) {
        .dispatched => sgmm.encodeDecode(pipes, e, b, parts, cl, keys),
        .single => sgmm.encodeSingle(pipes, e, b, cl),
        .split => sgmm.encodeSplit(pipes, e, b, parts, cl),
    };
}

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Proj) = .empty,
    only: ?[]const u8,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{}, .name = base ++ "decode f32" },
        .{ .v = .{ .out = .bf16 }, .name = base ++ "decode bf16" },
        .{ .v = .{ .split = true }, .name = base ++ "split f32" },
        .{ .v = .{ .out = .bf16, .split = true }, .name = base ++ "split bf16" },
        .{ .v = .{ .layout = .prompt }, .name = base ++ "prompt f32" },
        .{ .v = .{ .layout = .prompt, .out = .bf16 }, .name = base ++ "prompt bf16" },
        .{ .v = .{ .ctl = 1 }, .name = base ++ "control: NaN scores dropped" },
        .{ .v = .{ .ctl = 2 }, .name = base ++ "control: the last key dropped" },
        .{ .v = .{ .ctl = 3 }, .name = base ++ "control: scores summed in fp16" },
        .{ .v = .{ .ctl = 4 }, .name = base ++ "control: writes past its output" },
        .{ .v = .{ .split = true, .ctl = 1 }, .name = base ++ "split control: NaN scores dropped" },
        .{ .v = .{ .split = true, .ctl = 2 }, .name = base ++ "split control: the last key dropped" },
        .{ .v = .{ .split = true, .ctl = 3 }, .name = base ++ "split control: scores summed in fp16" },
        .{ .v = .{ .split = true, .ctl = 4 }, .name = base ++ "split control: writes past its output" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue, .only = only };
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try @import("contract").register(a, &s.probes, &kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }

    /// Multi-slot _segs parity against per-slot SGMM (single-pass & Split-K) plus TF_CTL=6 control.
    pub fn segsParity(s: *Suite, seed: u64, t: *g.Tally) !void {
        if (s.probes.items.len == 0) return;
        var clean = try sgmm.Pipelines.load(s.device);
        defer clean.deinit();
        const ctl_src = try std.fmt.allocPrint(s.a, "#define TF_CTL 6\n{s}", .{sources.dsv41.csa2_sgmm});
        defer s.a.free(ctl_src);
        var ctl6 = try sgmm.Pipelines.loadSource(s.device, ctl_src);
        defer ctl6.deinit();

        const heads: u32 = 16;
        const rows_per = [3]u32{ 2, 1, 3 };
        const total_rows: u32 = 6;
        var rig = rig_.Rig{ .a = s.a, .device = s.device, .queue = s.queue };
        defer rig.deinit();

        var fs: [3]ref.Attn = undefined;
        var made: usize = 0;
        errdefer for (fs[0..made]) |*f| f.deinit();
        for (rows_per, 0..) |nr, i| {
            fs[i] = try ref.Attn.init(s.a, sh(nr, heads, if (i == 1) 0 else 192), .{ .layout = .decode, .comp_rows = 512 });
            made += 1;
            try fs[i].fill(.random, seed + 100 + i);
        }
        defer for (&fs) |*f| f.deinit();

        const q_all = try s.a.alloc(u16, total_rows * heads * D);
        defer s.a.free(q_all);
        const i_all = try s.a.alloc(i32, total_rows * sgmm.max_selected);
        defer s.a.free(i_all);
        const m_all = try s.a.alloc(attn.Meta, total_rows);
        defer s.a.free(m_all);
        var rs_all: [total_rows]i32 = undefined;
        var r0: usize = 0;
        for (fs, 0..) |f, slot| {
            @memcpy(q_all[r0 * heads * D ..][0 .. f.rows * heads * D], f.q);
            @memcpy(i_all[r0 * sgmm.max_selected ..][0 .. f.rows * sgmm.max_selected], f.idx);
            @memcpy(m_all[r0..][0..f.rows], f.meta);
            for (0..f.rows) |k| rs_all[r0 + k] = @intCast(slot);
            r0 += f.rows;
        }

        const q_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(q_all)));
        const i_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(i_all)));
        const m_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(m_all)));
        const sk_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(fs[0].sink)));
        var cs_sl = fs[0].cs;
        for (fs[1..]) |f| if (f.cs.len > cs_sl.len) {
            cs_sl = f.cs;
        };
        const cs_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(cs_sl)));
        var w_refs: [3]sgmm.Ref = undefined;
        var c_refs: [3]sgmm.Ref = undefined;
        var tab: [3]segs_.Seg = undefined;
        var base_row: u32 = 0;
        for (fs, 0..) |f, slot| {
            w_refs[slot] = Proj.at(try rig.input(std.mem.sliceAsBytes(f.win)));
            c_refs[slot] = Proj.at(try rig.input(std.mem.sliceAsBytes(f.comp)));
            tab[slot] = .{
                .window = w_refs[slot].buf.gpuAddress() + w_refs[slot].off,
                .comp = c_refs[slot].buf.gpuAddress() + c_refs[slot].off,
                .base = base_row,
                .rows = @intCast(f.rows),
            };
            base_row += @intCast(f.rows);
        }
        const tab_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(&tab)));
        const rs_ref = Proj.at(try rig.input(std.mem.sliceAsBytes(&rs_all)));
        const out_bytes = total_rows * heads * D * 2;
        const out_ref = try rig.output(out_bytes);
        const out_got = try rig.output(out_bytes);
        const parts_ref = Proj.at(try rig.scratch(sgmm.partBytesFor(total_rows, heads)));

        for ([_]bool{ false, true }) |split| {
            // Per-slot reference
            {
                const pass = rig.begin();
                var off_r: usize = 0;
                for (fs, 0..) |f, slot| {
                    var b: sgmm.Bind = .{ .q = q_ref, .w = w_refs[slot], .c = c_refs[slot], .i = i_ref, .m = m_ref, .sk = sk_ref, .cs = cs_ref, .o = Proj.at(out_ref) };
                    b.q.off += off_r * heads * D * 2;
                    b.i.off += off_r * sgmm.max_selected * 4;
                    b.m.off += off_r * @sizeOf(attn.Meta);
                    b.o.off += off_r * heads * D * 2;
                    const cl: sgmm.Call = .{ .rows = @intCast(f.rows), .heads = heads, .out = .bf16 };
                    if (split) {
                        if (slot > 0) pass.e.barrier();
                        try sgmm.encodeSplit(&clean, pass.e, b, parts_ref, cl);
                    } else {
                        try sgmm.encodeSingle(&clean, pass.e, b, cl);
                    }
                    off_r += f.rows;
                }
                try rig.finish(pass);
            }
            // Multi-slot merged launch
            {
                const b: sgmm.Bind = .{ .q = q_ref, .w = w_refs[0], .c = c_refs[0], .i = i_ref, .m = m_ref, .sk = sk_ref, .cs = cs_ref, .o = Proj.at(out_got) };
                const cl: sgmm.Call = .{ .rows = total_rows, .heads = heads, .out = .bf16 };
                const pass = rig.begin();
                if (split) {
                    try sgmm.encodeSplitSegs(&clean, pass.e, b, parts_ref, tab_ref, rs_ref, cl);
                } else {
                    try sgmm.encodeSingleSegs(&clean, pass.e, b, tab_ref, rs_ref, cl);
                }
                try rig.finish(pass);
            }
            const ok = std.mem.eql(u8, rig.bytes(out_ref, out_bytes), rig.bytes(out_got, out_bytes));
            if (!ok) t.failed += 1;
            std.debug.print("{s} {s}segs ({s}): 3 slots ({d} rows x {d} heads) byte-equal to per-slot SGMM\n", .{ if (ok) "PASS" else "FAIL", base, form(split), total_rows, heads });

            // Control 6 (reads slot 0 state for every row): must differ
            t.controls += 1;
            {
                const b: sgmm.Bind = .{ .q = q_ref, .w = w_refs[0], .c = c_refs[0], .i = i_ref, .m = m_ref, .sk = sk_ref, .cs = cs_ref, .o = Proj.at(out_got) };
                const cl: sgmm.Call = .{ .rows = total_rows, .heads = heads, .out = .bf16 };
                const pass = rig.begin();
                if (split) {
                    try sgmm.encodeSplitSegs(&ctl6, pass.e, b, parts_ref, tab_ref, rs_ref, cl);
                } else {
                    try sgmm.encodeSingleSegs(&ctl6, pass.e, b, tab_ref, rs_ref, cl);
                }
                try rig.finish(pass);
            }
            if (!std.mem.eql(u8, rig.bytes(out_ref, out_bytes), rig.bytes(out_got, out_bytes))) {
                t.caught += 1;
                std.debug.print("CONTROL {s}segs ({s}): red at slot isolation, as planted\n", .{ base, form(split) });
            } else {
                t.missed += 1;
                std.debug.print("CONTROL MISSED {s}segs ({s}): did not go red\n", .{ base, form(split) });
            }
        }
    }

    /// A launch's rows against each row launched alone, both launch forms, byte for byte; control 7 must differ.
    pub fn rowsParity(s: *Suite, seed: u64, t: *g.Tally) !void {
        if (s.probes.items.len == 0) return;
        var clean = try sgmm.Pipelines.load(s.device);
        defer clean.deinit();
        const ctl_src = try std.fmt.allocPrint(s.a, "#define TF_CTL 7\n{s}", .{sources.dsv41.csa2_sgmm});
        defer s.a.free(ctl_src);
        var ctl7 = try sgmm.Pipelines.loadSource(s.device, ctl_src);
        defer ctl7.deinit();

        const heads: u32 = 12;
        const R: u32 = 16;
        const pool: u32 = 1024;
        const last: usize = 4000 + R;
        var rig = rig_.Rig{ .a = s.a, .device = s.device, .queue = s.queue };
        defer rig.deinit();
        var prng = std.Random.DefaultPrng.init(seed + 700);
        const rng = prng.random();
        const cells = try s.a.alloc(u16, (R * heads + R * sgmm.window + pool) * D);
        defer s.a.free(cells);
        for (cells) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        const cs = try s.a.alloc(f32, last * 64);
        defer s.a.free(cs);
        for (cs, 0..) |*v, i| {
            const ang = @as(f64, @floatFromInt(i / 64)) * std.math.pow(f64, 10000, -@as(f64, @floatFromInt(i % 32)) / 32);
            v.* = @floatCast(if (i % 64 < 32) @cos(ang) else @sin(ang));
        }
        var sink: [heads]f32 = undefined;
        for (&sink) |*v| v.* = rng.float(f32) * 2 - 1;
        var meta: [R]attn.Meta = @splat(.{ .pos = 0, .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = 0 });
        const idx = try s.a.alloc(i32, R * sgmm.max_selected);
        defer s.a.free(idx);
        @memset(idx, -1);

        const out_bytes = R * heads * D * 4;
        const m_ref = try rig.input(std.mem.sliceAsBytes(&meta));
        const i_ref = try rig.input(std.mem.sliceAsBytes(idx));
        const want = try rig.output(out_bytes);
        const got = try rig.output(out_bytes);
        const b: sgmm.Bind = .{
            .q = Proj.at(try rig.input(std.mem.sliceAsBytes(cells[0 .. R * heads * D]))),
            .w = Proj.at(try rig.input(std.mem.sliceAsBytes(cells[R * heads * D ..][0 .. R * sgmm.window * D]))),
            .c = Proj.at(try rig.input(std.mem.sliceAsBytes(cells[(R * heads + R * sgmm.window) * D ..]))),
            .i = Proj.at(i_ref),
            .m = Proj.at(m_ref),
            .sk = Proj.at(try rig.input(std.mem.sliceAsBytes(&sink))),
            .cs = Proj.at(try rig.input(std.mem.sliceAsBytes(cs))),
            .o = Proj.at(want),
        };
        var gb = b;
        gb.o = Proj.at(got);
        const parts = Proj.at(try rig.scratch(sgmm.partBytesFor(R, heads)));

        // Sliding-window layers, release ratios 1 and 2 as served (512 slots, unseen ones -1), and a bare count.
        const kinds = [_]struct { ratio: u32, padded: bool = true }{ .{ .ratio = 0, .padded = false }, .{ .ratio = 1 }, .{ .ratio = 2 }, .{ .ratio = 2, .padded = false } };
        var cases: usize = 0;
        var bad: usize = 0;
        var red: usize = 0;
        for (kinds, 0..) |kind, ki| for ([_]u32{ 84, 100, 126, 127, 128, 500, 4000 }) |p0| for ([_]u32{ 1, 2, 3, 4, 5, 8, 16 }) |k| {
            var keys: [R]u32 = undefined;
            for (meta[0..k], 0..) |*m, r| {
                const pos: u32 = p0 + @as(u32, @intCast(r));
                keys[r] = if (kind.ratio == 0) 0 else (pos + 1) / kind.ratio;
                const seen = @min(keys[r], sgmm.max_selected);
                m.* = .{ .pos = @intCast(pos), .wofs = @intCast(r * sgmm.window), .wbase = -1, .cofs = 0, .ncomp = @intCast(if (kind.padded) sgmm.max_selected else seen) };
                for (idx[r * sgmm.max_selected ..][0..sgmm.max_selected], 0..) |*v, i| v.* = if (i < seen) @intCast(rng.uintLessThan(u32, pool)) else -1;
            }
            @memcpy(rig.bytes(m_ref, @sizeOf(@TypeOf(meta))), std.mem.sliceAsBytes(&meta));
            @memcpy(rig.bytes(i_ref, idx.len * 4), std.mem.sliceAsBytes(idx));
            const len = k * heads * D * 4;
            const planted = ki == 1 and p0 == 500 and k >= 5;
            for ([_]Launch{ .single, .split, .dispatched }) |how| {
                if (how == .dispatched and !planted) continue;
                const pipes = if (how == .dispatched) &ctl7 else &clean;
                @memset(rig.bytes(want, out_bytes), 0xff);
                @memset(rig.bytes(got, out_bytes), 0xff);
                const pass = rig.begin();
                for (0..k) |r| try launchRows(pipes, pass.e, b, parts, heads, r, 1, .dispatched, keys[r]);
                try launchRows(pipes, pass.e, gb, parts, heads, 0, k, if (how == .dispatched) .single else how, 0);
                try rig.finish(pass);
                const same = std.mem.eql(u8, rig.bytes(want, len), rig.bytes(got, len));
                if (how == .dispatched) {
                    t.controls += 1;
                    if (same) t.missed += 1 else t.caught += 1;
                    red += @intFromBool(!same);
                    continue;
                }
                cases += 1;
                if (same) continue;
                bad += 1;
                std.debug.print("FAIL {s}rows: {d} rows from {d}, ratio {d}{s}, {s} differ from each row alone\n", .{ base, k, p0, kind.ratio, if (kind.padded) " padded" else "", @tagName(how) });
            }
        };
        if (bad > 0) t.failed += 1;
        std.debug.print("{s} {s}rows: {d} launches of 1-16 rows byte-equal to each row alone, {d} differ\n", .{ if (bad == 0) "PASS" else "FAIL", base, cases, bad });
        std.debug.print("CONTROL {s}rows (segments from the launch's row count): {d} of 3 red as planted\n", .{ base, red });
    }

    pub fn timing(s: *Suite, io: std.Io) !void {
        for ([_]struct { rows: usize, split: bool = false, layout: ref.Layout = .decode }{
            .{ .rows = 1, .split = true }, .{ .rows = 1 },                     .{ .rows = 4, .split = true },
            .{ .rows = 8, .split = true }, .{ .rows = 8 },                     .{ .rows = 16 },
            .{ .rows = 32 },               .{ .rows = 64, .layout = .prompt },
        }) |case| {
            var p = try Proj.init(s.a, s.device, s.queue, .{ .out = .bf16, .layout = case.layout, .split = case.split }, "timing");
            defer p.deinit();
            var f = try ref.Attn.init(s.a, sh(case.rows, 64, 512), .{ .layout = case.layout, .comp_rows = 65536, .timing = true });
            errdefer f.deinit();
            try f.fill(.random, 7);
            p.f = f;
            try p.upload(&f);
            var best: f64 = std.math.inf(f64);
            for (0..7) |_| {
                const t0 = std.Io.Clock.awake.now(io);
                const pass = p.rig.begin();
                for (0..16) |_| try p.encode(pass.e, 0, case.rows);
                try p.rig.finish(pass);
                const ns: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
                best = @min(best, ns / 16.0);
            }
            const us = best / 1000.0;
            std.debug.print("TIME {s}{s} ({s}): {d} rows, 64 heads, 512 selected, window 128: {d:.1} us/launch, {d:.2} us/row\n", .{
                base, @tagName(case.layout), form(case.split), case.rows, us, us / @as(f64, @floatFromInt(case.rows)),
            });
        }
    }
};
