//! TFQ6 pipelines and dispatch for Ling: dense matrices (rotate, then decode) and the routed experts.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const nk = @import("native_kernels.zig");
const native = @import("native_tfq6.zig");

const Ref = nk.Ref;
const bind = nk.bind;

/// Tfq6Params in tfq6/tfq6.metal.
const DenseArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32 = 0,
    add_res: u32 = 0,
    n_experts: u32 = 1,
    row_off: u32 = 0,
    k_off: u32 = 0,
    pad0: u32 = 0,
};

/// Tfq6MoeArgs in deepseek_v41/tfq6_common.metal.
const MoeArgs = extern struct { hidden: u32, inter: u32, topk: u32, pairs: u32, ks_gu: u32 = 1, ks_dn: u32 = 1, limit: f32, pad0: u32 = 0 };
const PlanArgs = extern struct { pairs: u32, experts: u32, most: u32 };
const SumArgs = extern struct { hidden: u32, topk: u32, has_shared: u32, rows: u32 };

/// Gate/up and down come in four forms: one row, exactly two, two or three, and any number of rows an expert.
const Counts = enum { one, two, three, many };

/// Rates the container allows, in half bits; a fixed-rate decoder is looked up for each.
const rates = 13;

pub const Pipes = struct {
    rotate: mtl.Pipeline,
    /// [0] decodes any rate; [n] is the library's fixed-rate form for rate_x2 == n, where it has one.
    decode_one: [rates]?mtl.Pipeline,
    decode_rows: [rates]?mtl.Pipeline,
    /// The same choice for small steps: a tile's blocks split between simdgroups, finished by `split_out`.
    decode_split: [rates]?mtl.Pipeline,
    split_out: mtl.Pipeline,
    plan: mtl.Pipeline,
    prep: mtl.Pipeline,
    gate_up: [4]mtl.Pipeline,
    swiglu: mtl.Pipeline,
    down: [4]mtl.Pipeline,
    down_out: mtl.Pipeline,
    window_gate_up: mtl.Pipeline,
    window_down: mtl.Pipeline,
    window_dense: mtl.Pipeline,
    window_split: mtl.Pipeline,
    sum: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var p: Pipes = undefined;
        // every pipeline built so far, released if a later one fails
        var built: [3 * rates + 19]mtl.Pipeline = undefined;
        var n: usize = 0;
        errdefer for (built[0..n]) |x| x.deinit();
        const dense = try mtl.Library.fromSource(device, sources.tfq6_dense, mtl.CompileOptions.mlx());
        defer dense.deinit();
        p.rotate = keep(&built, &n, try mtl.Pipeline.init(device, dense, "tfq6_fwht128_x_a16_bf16", false));
        p.split_out = keep(&built, &n, try mtl.Pipeline.init(device, dense, "tf_ling_tfq6_split_out_a16_bf16", false));
        inline for (.{ "decode_one", "decode_rows", "decode_split" }, .{ "tfq6_decode_m1_a16_bf16", "tf_ling_tfq6_rows_a16_bf16", "tf_ling_tfq6_split_a16" }) |field, name| {
            const set = &@field(p, field);
            set.* = @splat(null);
            set[0] = keep(&built, &n, try mtl.Pipeline.init(device, dense, name, false));
            for (1..rates) |r| {
                // most rates have no fixed form: the lookup keeps its message instead of logging an error
                var buf: [48]u8 = undefined;
                var said: [256]u8 = undefined;
                var said_len: usize = 0;
                const fixed = mtl.Pipeline.initWithLog(device, dense, try std.fmt.bufPrint(&buf, name ++ "_r{d}", .{r}), false, &said, &said_len) catch continue;
                set[r] = keep(&built, &n, fixed);
            }
        }
        const moe = try mtl.Library.fromSource(device, sources.tfq6_moe, mtl.CompileOptions.mlx());
        defer moe.deinit();
        inline for (.{ "plan", "prep", "swiglu", "down_out", "window_gate_up", "window_down", "window_dense", "window_split", "sum" }, .{ "tf_ling_tfq6_plan", "tfq6_dsv41_prep_x", "tf_ling_tfq6_swiglu", "tfq6_dsv41_down_reduce_out", "tf_ling_tfq6_window_gate_up", "tf_ling_tfq6_window_down", "tf_ling_tfq6_window_dense", "tf_ling_tfq6_window_split", "tf_ling_tfq6_sum" }) |field, name| {
            @field(p, field) = keep(&built, &n, try mtl.Pipeline.init(device, moe, name, false));
        }
        const suffixes = [4][]const u8{ "m1", "m2", "m23", "mu" };
        for (suffixes, 0..) |form, i| {
            var buf: [48]u8 = undefined;
            p.gate_up[i] = keep(&built, &n, try mtl.Pipeline.init(device, moe, try std.fmt.bufPrint(&buf, "tfq6_dsv41_gu_8sg_ks8_{s}", .{form}), false));
            p.down[i] = keep(&built, &n, try mtl.Pipeline.init(device, moe, try std.fmt.bufPrint(&buf, "tfq6_dsv41_down_tr8_ks6_{s}", .{form}), false));
        }
        return p;
    }

    fn keep(built: []mtl.Pipeline, n: *usize, x: mtl.Pipeline) mtl.Pipeline {
        built[n.*] = x;
        n.* += 1;
        return x;
    }

    pub fn deinit(p: *Pipes) void {
        for (&p.gate_up) |*x| x.deinit();
        for (&p.down) |*x| x.deinit();
        for (p.decode_one, p.decode_rows, p.decode_split) |one, many, split_form| {
            if (one) |x| x.deinit();
            if (many) |x| x.deinit();
            if (split_form) |x| x.deinit();
        }
        inline for (.{ "rotate", "split_out", "plan", "prep", "swiglu", "down_out", "window_gate_up", "window_down", "window_dense", "window_split", "sum" }) |f| @field(p, f).deinit();
    }

    fn args(m: *const native.Matrix, rows: u32, ldx: u32, ldo: u32) DenseArgs {
        const at = m.at;
        return .{
            .rows = rows,
            .n = at.r,
            .k = at.c,
            .orig_n = at.orig_r,
            .orig_k = at.orig_c,
            .ldx = ldx,
            .ldo = ldo,
            .rate_x2 = at.rate_x2,
            .has_su = @intFromBool(at.su != null),
            .has_sv = @intFromBool(at.sv != null),
        };
    }

    /// A 6-bit product small enough for ling/tfq6_window_dense.metal, which gives the other decoders' bits.
    fn windowed(m: *const native.Matrix, rows: u32) bool {
        return m.at.rate_x2 == 12 and rows <= 8;
    }

    /// The decoder for `rate_x2`: the fixed-rate form when the library has one, else the any-rate one.
    pub fn decoder(set: *const [rates]?mtl.Pipeline, rate_x2: u32) mtl.Pipeline {
        return (if (rate_x2 < rates) set[rate_x2] else null) orelse set[0].?;
    }

    /// `m`'s input rotation: BF16 rows `x` to FP32 rows of its padded columns in `rot`.
    pub fn rotateInput(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, x: Ref, rot: Ref, rows: u32, ldx: u32) void {
        e.setPipeline(p.rotate);
        bind(e, .{ x, Ref{ .buf = m.buf, .off = m.at.su orelse 0 }, rot });
        e.setValue(args(m, rows, ldx, 0), 3);
        e.dispatchGroups(mtl.Size.of(m.at.c / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// The product of `m` and the rotated rows, written `ldo` BF16 values apart.
    pub fn decode(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, rot: Ref, out: Ref, rows: u32, ldo: u32) void {
        const lean = windowed(m, rows);
        e.setPipeline(if (lean) p.window_dense else decoder(if (rows == 1) &p.decode_one else &p.decode_rows, m.at.rate_x2));
        const at = struct {
            fn f(b: mtl.Buffer, off: usize) Ref {
                return .{ .buf = b, .off = off };
            }
        }.f;
        // the per-row-block tables are read only for mixed rates, which the loader refuses
        bind(e, .{ at(m.buf, m.at.words), at(m.buf, m.at.scales), rot, out, at(m.buf, m.at.sv orelse 0), at(m.buf, 0), at(m.buf, 0) });
        e.setValue(args(m, rows, m.at.c, ldo), 7);
        // several rows: four simdgroups take two 16-row tiles each, so a loaded input serves both
        e.dispatchGroups(mtl.Size.of(m.at.r / 128, (rows + 7) / 8, 1), mtl.Size.of(if (lean or rows > 1) 128 else 256, 1, 1));
    }

    /// `decode` for a small step: more threads a tile, the same sums, left as FP32 rows in `sums` for `splitOut`.
    pub fn split(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, rot: Ref, sums: Ref, rows: u32) void {
        if (windowed(m, rows)) {
            e.setPipeline(p.window_split);
            bind(e, .{ Ref{ .buf = m.buf, .off = m.at.words }, Ref{ .buf = m.buf, .off = m.at.scales }, rot, sums });
            e.setValue(args(m, rows, m.at.c, m.at.r), 7);
            e.dispatchGroups(mtl.Size.of(m.at.r / 32, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        e.setPipeline(decoder(&p.decode_split, m.at.rate_x2));
        const most = @min(8, 32768 / m.at.c); // rows whose block sums fit the threadgroup memory
        const launches = (rows + most - 1) / most;
        const each = (rows + launches - 1) / launches;
        var r: u32 = 0;
        while (r < rows) : (r += each) {
            const n = @min(each, rows - r);
            bind(e, .{ Ref{ .buf = m.buf, .off = m.at.words }, Ref{ .buf = m.buf, .off = m.at.scales }, rot.at(@as(usize, r) * m.at.c * 4), sums.at(@as(usize, r) * m.at.r * 4) });
            e.setValue(args(m, n, m.at.c, m.at.r), 7);
            e.setThreadgroupMemory(@as(usize, n) * m.at.c, 0);
            e.dispatchGroups(mtl.Size.of(m.at.r / 16, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }

    /// The second half of `split`, after a barrier: BF16 rows from the sums.
    pub fn splitOut(p: *const Pipes, e: mtl.ComputeEncoder, m: *const native.Matrix, sums: Ref, out: Ref, rows: u32, ldo: u32) void {
        e.setPipeline(p.split_out);
        bind(e, .{ sums, out, Ref{ .buf = m.buf, .off = m.at.sv orelse 0 } });
        e.setValue(args(m, rows, m.at.c, ldo), 3);
        e.dispatchGroups(mtl.Size.of(m.at.r / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }
};

/// The routed experts' working memory inside one buffer.
pub const Scratch = struct {
    slots: Ref,
    nslots: Ref,
    pairs: Ref,
    where: Ref,
    x_gate: Ref,
    x_up: Ref,
    gate_up: Ref,
    act: Ref,
    down: Ref,
    out: Ref,

    pub fn bytes(rows: usize, topk: usize, hidden: usize, inter: usize) usize {
        return native.ExpertScratch.of(rows, topk, hidden, inter).bytes;
    }

    pub fn of(buf: mtl.Buffer, rows: usize, topk: usize, hidden: usize, inter: usize) Scratch {
        var s: Scratch = undefined;
        inline for (comptime std.meta.fieldNames(Scratch), native.ExpertScratch.of(rows, topk, hidden, inter).at) |f, at| {
            @field(s, f) = .{ .buf = buf, .off = at };
        }
        return s;
    }
};

pub const Call = struct { rows: u32, hidden: u32, inter: u32, experts: u32, topk: u32, limit: f32, shared: bool };

fn forms(rows: u32) []const Counts {
    return switch (rows) {
        1 => &.{.one},
        2 => &.{ .two, .one },
        3 => &.{ .three, .one },
        else => &.{ .many, .one },
    };
}

/// Pairs a slot may hold so that `forms(rows)` decodes it: a row of NaN logits picks expert 0 more than once.
fn mostPairs(rows: u32, pairs: u32) u32 {
    return if (rows <= 3) rows else pairs;
}

test "Ling TFQ6 experts: a round's forms take every slot size its plan can write, each once" {
    for (1..9) |rows| for (1..mostPairs(@intCast(rows), @intCast(rows * 8)) + 1) |count| {
        var taken: u32 = 0;
        for (forms(@intCast(rows))) |form| taken += @intFromBool(switch (form) {
            .one => count == 1,
            .two => count == 2,
            .three => count == 2 or count == 3,
            .many => count >= 2,
        });
        try std.testing.expectEqual(@as(u32, 1), taken);
    };
}

/// Every routed expert of one layer, with `beside` in its first five steps; it ends without a barrier.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, w: *const native.Experts, x: Ref, picks: Ref, weights: Ref, shared: Ref, beside: anytype, out: Ref, s: Scratch, c: Call) void {
    const n = c.rows * c.topk;
    const most = mostPairs(c.rows, n);
    const slots = if (most < n) n else @min(n, c.experts);
    const a = MoeArgs{ .hidden = c.hidden, .inter = c.inter, .topk = c.topk, .pairs = n, .limit = c.limit };
    const words = Ref{ .buf = w.buf, .off = w.weights };
    const scales = Ref{ .buf = w.buf, .off = w.scales };
    const signs = Ref{ .buf = w.buf, .off = w.signs };
    const desc = Ref{ .buf = w.desc };

    if (beside) |*b| b.step(e, 0);
    e.setPipeline(p.plan);
    bind(e, .{ picks, s.slots, s.nslots, s.pairs, s.where });
    e.setValue(PlanArgs{ .pairs = n, .experts = c.experts, .most = most }, 5);
    for ([_]usize{ 4, 4, 32 }, 0..) |each, i| e.setThreadgroupMemory(std.mem.alignForward(usize, c.experts * each, 16), i);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    if (beside) |*b| b.step(e, 1);
    e.setPipeline(p.prep);
    bind(e, .{ x, s.slots, s.nslots, s.pairs, desc, signs, s.x_gate, s.x_up });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(c.hidden / 128, slots, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    if (beside) |*b| b.step(e, 2);
    if (w.window) {
        e.setPipeline(p.window_gate_up);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.x_gate, s.x_up, s.gate_up });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(c.inter / 32, 1, 2 * slots), mtl.Size.of(256, 1, 1));
    } else for (forms(c.rows)) |form| {
        e.setPipeline(p.gate_up[@backingInt(form)]);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.x_gate, s.x_up, s.gate_up });
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(c.inter / 16, 1, 2 * slots), mtl.Size.of(256, 1, 1));
    }
    e.barrier();

    if (beside) |*b| b.step(e, 3);
    e.setPipeline(p.swiglu);
    bind(e, .{ s.gate_up, s.pairs, picks, desc, signs, s.act });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(c.inter / 128, n, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    if (beside) |*b| b.step(e, 4);
    if (w.window) {
        e.setPipeline(p.window_down);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.act, s.down });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(c.hidden / 32, 1, slots), mtl.Size.of(160, 1, 1));
    } else for (forms(c.rows)) |form| {
        e.setPipeline(p.down[@backingInt(form)]);
        bind(e, .{ words, scales, desc, s.slots, s.nslots, s.act, s.down });
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(c.hidden / 16, 1, slots), mtl.Size.of(192, 1, 1));
    }
    e.barrier();

    e.setPipeline(p.down_out);
    bind(e, .{ s.down, s.pairs, picks, desc, signs, s.out });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of(c.hidden / 128, n, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    e.setPipeline(p.sum);
    bind(e, .{ s.out, s.where, weights, shared, out });
    e.setValue(SumArgs{ .hidden = c.hidden, .topk = c.topk, .has_shared = @intFromBool(c.shared), .rows = c.rows }, 5);
    e.dispatchThreads(mtl.Size.of(c.hidden, c.rows, 1), mtl.Size.of(256, 1, 1));
}
