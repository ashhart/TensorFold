//! Five-gate Metal contract suite for Muse Glimmer 1.5 GPU grammar mask and argmax kernels (2 kernels + 2 controls).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const grammar = tf.lanes.grammar;

const sample_base = "muse_glimmer exl3 sample ";

const mask_rule = "masked tokens become -inf, allowed tokens preserve exact bits including NaN/inf, padding tail untouched";
const argmax_rule = "returns lowest index of max non-NaN logit; returns 0 whenever no allowed logit is > -inf (all-NaN, all--inf, or mixed NaN/-inf)";
const no_sums_why = "bit-exact discrete selection or mask mutation verified directly against exact host reference";

const Kind = enum { grammar_mask, argmax };
const Control = enum { none, drop_mask, invert_argmax };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = sample_base ++ "mg_tree_grammar_mask_f32", .kind = .grammar_mask },
    .{ .name = sample_base ++ "mg_tree_argmax_f32", .kind = .argmax },
    .{ .name = sample_base ++ "control: grammar_mask drop mask", .kind = .grammar_mask, .ctl = .drop_mask },
    .{ .name = sample_base ++ "control: argmax invert compare", .kind = .argmax, .ctl = .invert_argmax },
};

const TreeGrammarMaskArgs = extern struct {
    vocab: u32,
    stride: u32,
    words: u32,
    rows: u32,
};

const end_id: u32 = 0xFFFF_FFFF;

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn fnName(k: Kind) [:0]const u8 {
    return switch (k) {
        .grammar_mask => "mg_tree_grammar_mask_f32",
        .argmax => "mg_tree_argmax_f32",
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const src = sources.muse_glimmer_tree_sample;
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fnName(v.kind), false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_mask => "if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;",
        .invert_argmax => "if (v > bv || (v == bv && i < bi)) {",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_mask => "if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = row[t];",
        .invert_argmax => "if (v < bv || (v == bv && i < bi)) {",
        .none => unreachable,
    };
    if (std.mem.count(u8, src, needle) != 1) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fnName(v.kind), false);
}

fn refArgmax(values: []const f32) u32 {
    var bv: f32 = -std.math.inf(f32);
    var bi: u32 = end_id;
    for (values, 0..) |v, i| {
        const idx: u32 = @intCast(i);
        if (v > bv or (v == bv and idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    return if (bi == end_id or bv == -std.math.inf(f32)) 0 else bi;
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    stride: usize = 0,
    words: usize = 0,
    logits: []f32 = &.{},
    masks: []u32 = &.{},
    in_buf: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    served_buf: [3]c.Shape = undefined,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        const pipe = try compilePipe(a, device, v);
        errdefer pipe.deinit();
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = pipe,
        };
        p.served_buf = switch (v.kind) {
            .grammar_mask => .{
                .{ .rows = 1, .n = 1, .k = 4096 },
                .{ .rows = 4, .n = 1, .k = 4224 },
                .{ .rows = 8, .n = 1, .k = 8192 },
            },
            .argmax => .{
                .{ .rows = 1, .n = 1, .k = 4096 },
                .{ .rows = 4, .n = 1, .k = 4096 },
                .{ .rows = 8, .n = 1, .k = 202048 },
            },
        };
        return p;
    }

    pub fn deinit(p: *Probe) void {
        p.a.free(p.logits);
        p.a.free(p.masks);
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 8 or s.n != 1 or s.k == 0 or s.k > 262144) return false;
        p.a.free(p.logits);
        p.a.free(p.masks);
        p.logits = &.{};
        p.masks = &.{};
        p.rig.reset();
        p.shape = s;
        p.stride = if (s.rows == 1 and s.k == 4096) s.k else s.k + 64;
        p.words = (s.k + 31) / 32;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        p.logits = try p.a.alloc(f32, s.rows * p.stride);
        for (0..s.rows) |r| {
            const row = p.logits[r * p.stride ..][0..p.stride];
            for (0..s.k) |i| {
                const peak = (r % 4 == 2) and i < @min(s.k, 2000);
                row[i] = if (fill == .stress)
                    (if ((i & 1) == 0) 6.0 else -50.0)
                else if (peak)
                    0.0
                else
                    -3.0 * rng.float(f32);
            }
            if (r == 2 and s.k >= 2) {
                row[0] = -0.0;
                row[1] = 0.0;
            }
            for (s.k..p.stride) |i| row[i] = 1e9;
        }
        if (fill == .nonfinite) {
            const k = s.k;
            p.logits[k / 3] = std.math.nan(f32);
            if (p.v.kind == .grammar_mask and k > 2) p.logits[1] = std.math.nan(f32);
            if (s.rows >= 2) {
                p.logits[1 * p.stride + k / 2] = std.math.inf(f32);
                if (p.v.kind == .argmax and k / 2 + 7 < k) p.logits[1 * p.stride + k / 2 + 7] = std.math.inf(f32);
            }
            if (s.rows >= 3) {
                if (p.v.kind == .argmax) {
                    @memset(p.logits[2 * p.stride ..][0..k], -std.math.inf(f32));
                } else {
                    p.logits[2 * p.stride + (k - 1)] = -std.math.inf(f32);
                }
            }
            if (s.rows >= 4) {
                @memset(p.logits[3 * p.stride ..][0..k], std.math.nan(f32));
            }
            if (s.rows >= 5) {
                @memset(p.logits[4 * p.stride ..][0..k], std.math.nan(f32));
                if (p.v.kind == .argmax and k >= 2) {
                    p.logits[4 * p.stride + 1] = -std.math.inf(f32);
                }
            }
        }

        if (p.v.kind == .grammar_mask) {
            p.masks = try p.a.alloc(u32, s.rows * p.words);
            for (0..s.rows) |r| {
                const mrow = p.masks[r * p.words ..][0..p.words];
                if (r == 0) {
                    for (mrow, 0..) |*w, wi| w.* = if ((wi & 1) == 0) 0x5555_5555 else 0xAAAA_AAAA;
                } else if (r == 1) {
                    @memset(mrow, std.math.maxInt(u32));
                } else if (r == 2) {
                    @memset(mrow, 0);
                } else if (r == 4 and fill == .nonfinite) {
                    @memset(mrow, std.math.maxInt(u32));
                    if (mrow.len > 0) mrow[0] &= ~@as(u32, 1 << 1);
                } else {
                    for (mrow) |*w| w.* = rng.int(u32);
                }
            }
            p.in_buf = try p.rig.input(std.mem.sliceAsBytes(p.masks));
            p.out = try p.rig.output(s.rows * p.stride * 4);
            return true;
        }

        p.in_buf = try p.rig.input(std.mem.sliceAsBytes(p.logits));
        p.out = try p.rig.output(s.rows * 4);
        return true;
    }

    pub fn count(p: *Probe) usize {
        return switch (p.v.kind) {
            .grammar_mask => p.shape.rows * p.stride * 4,
            .argmax => p.shape.rows * 4,
        };
    }

    pub fn run(p: *Probe) !void {
        if (p.v.kind == .grammar_mask) {
            @memcpy(p.rig.bytes(p.out, p.logits.len * 4), std.mem.sliceAsBytes(p.logits));
            const pass = p.rig.begin();
            const e = pass.e;
            e.setPipeline(p.pipe);
            e.setBuffer(p.out.buf, p.out.off, 0);
            e.setBuffer(p.in_buf.buf, p.in_buf.off, 1);
            e.setValue(TreeGrammarMaskArgs{
                .vocab = @intCast(p.shape.k),
                .stride = @intCast(p.stride),
                .words = @intCast(p.words),
                .rows = @intCast(p.shape.rows),
            }, 2);
            const gx = (p.words + 255) / 256;
            e.dispatchGroups(mtl.Size.of(gx, p.shape.rows, 1), mtl.Size.of(256, 1, 1));
            try p.rig.finish(pass);
            return;
        }
        const dims = [2]u32{ @intCast(p.shape.k), @intCast(p.stride) };
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.setBuffer(p.in_buf.buf, p.in_buf.off, 0);
        e.setBuffer(p.out.buf, p.out.off, 1);
        e.setValue(dims, 2);
        e.dispatchGroups(mtl.Size.of(p.shape.rows, 1, 1), mtl.Size.of(1024, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const k = p.shape.k;
        switch (p.v.kind) {
            .grammar_mask => {
                const got = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, p.logits.len * 4));
                const neg_inf_bits: u32 = @bitCast(-std.math.inf(f32));
                for (0..p.shape.rows) |r| {
                    const mrow = p.masks[r * p.words ..][0..p.words];
                    for (0..p.stride) |col| {
                        const idx = r * p.stride + col;
                        const orig_bits: u32 = @bitCast(p.logits[idx]);
                        const want_bits: u32 = if (col < k and !grammar.allows(mrow, col)) neg_inf_bits else orig_bits;
                        if (got[idx] != want_bits) {
                            return try std.fmt.bufPrint(&p.msg, "row {d} col {d}: 0x{x} vs 0x{x}", .{ r, col, got[idx], want_bits });
                        }
                    }
                }
                return null;
            },
            .argmax => {
                const got = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, p.shape.rows * 4));
                for (0..p.shape.rows) |r| {
                    const want = refArgmax(p.logits[r * p.stride ..][0..k]);
                    if (got[r] != want) return try std.fmt.bufPrint(&p.msg, "row {d}: got {d} vs {d}", .{ r, got[r], want });
                }
                return null;
            },
        }
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const tg: usize = switch (p.v.kind) {
            .grammar_mask => 256,
            .argmax => 1024,
        };
        const rule_txt = switch (p.v.kind) {
            .grammar_mask => mask_rule,
            .argmax => argmax_rule,
        };
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .none,
                .depth = noDepth,
                .ops = 0,
                .out = .raw,
                .nan = .{ .stated = rule_txt },
                .tiles = .{ .{}, .{}, .{ .size = tg, .step = 1, .min = 1 } },
                .served = &p.served_buf,
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = true, .why = no_sums_why },
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    const vt = g.hooks(Probe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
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
};
