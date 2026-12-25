//! Five-gate Metal contract suite for Muse Glimmer 1.5 GPU grammar mask and sampler kernels (5 kernels + 5 controls).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const full = tf.lanes.gpu_full;
const gpu_rule = tf.lanes.gpu_rule;
const grammar = tf.lanes.grammar;
const Sampling = tf.lanes.Sampling;

const sample_base = "muse_glimmer exl3 sample ";
const topk_base = "muse_glimmer exl3 topk ";

const mask_rule = "masked tokens become -inf, allowed tokens preserve exact bits including NaN/inf, padding tail untouched";
const argmax_rule = "returns lowest index of max non-NaN logit; returns 0 on all-NaN or all--inf rows";
const full_rule = "each row draw equals lanes.gpu_full.sample on stride-aware f32 logits including NaN/inf and all-NaN rows";
const slice_rule = "each slice yields sorted top-k (key, id) matching lanes.gpu_rule.topCands with MG_S_END padding";
const race_rule = "two-stage top-k draw equals lanes.gpu_full.sample for 1<=top_k<=64 including NaN/inf and all-NaN rows";
const no_sums_why = "bit-exact discrete selection or mask mutation verified directly against exact host reference";

const Kind = enum { grammar_mask, argmax, sample_full, topk_slices, topk_race };
const Control = enum { none, drop_mask, invert_argmax, invert_race, negate_key, drop_top_cand };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = sample_base ++ "mg_tree_grammar_mask_f32", .kind = .grammar_mask },
    .{ .name = sample_base ++ "mg_tree_argmax_f32", .kind = .argmax },
    .{ .name = sample_base ++ "mg_tree_sample_full_f32", .kind = .sample_full },
    .{ .name = topk_base ++ "mg_tree_topk_slices_f32", .kind = .topk_slices },
    .{ .name = topk_base ++ "mg_tree_topk_race_f32", .kind = .topk_race },
    .{ .name = sample_base ++ "control: grammar_mask drop mask", .kind = .grammar_mask, .ctl = .drop_mask },
    .{ .name = sample_base ++ "control: argmax invert compare", .kind = .argmax, .ctl = .invert_argmax },
    .{ .name = sample_base ++ "control: sample_full invert race", .kind = .sample_full, .ctl = .invert_race },
    .{ .name = topk_base ++ "control: topk_slices negate key", .kind = .topk_slices, .ctl = .negate_key },
    .{ .name = topk_base ++ "control: topk_race drop top cand", .kind = .topk_race, .ctl = .drop_top_cand },
};

const TreeGrammarMaskArgs = extern struct {
    vocab: u32,
    stride: u32,
    words: u32,
    rows: u32,
};

const full_settings = [_]Sampling{
    .{ .seed = 21, .temperature = 1.0, .top_k = 0, .top_p = 0.9 },
    .{ .seed = 18508, .temperature = 1.0, .top_k = 0, .top_p = 0.9 },
    .{ .seed = 18508, .temperature = 1.0, .top_k = 0, .top_p = 0.9999995 },
    .{ .seed = 24, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.01 },
    .{ .seed = 22, .temperature = 1.0, .top_k = 2000, .top_p = 0.5 },
};

const topk_settings = [_]Sampling{
    .{ .seed = 31, .temperature = 1.0, .top_k = 1, .top_p = 1.0 },
    .{ .seed = 18508, .temperature = 1.0, .top_k = 20, .top_p = 0.9 },
    .{ .seed = 18508, .temperature = 1.0, .top_k = 40, .top_p = 0.9999995 },
    .{ .seed = 34, .temperature = 1.0, .top_k = 64, .top_p = 1.0, .min_p = 0.01 },
};

const position: u32 = 40000;
const boundary_pos: u32 = 42;
const slices: usize = 32;
const slice_threads: usize = 512;
const kmax: usize = 64;
const end_key: u32 = 0;
const end_id: u32 = 0xFFFF_FFFF;

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn fnName(k: Kind) [:0]const u8 {
    return switch (k) {
        .grammar_mask => "mg_tree_grammar_mask_f32",
        .argmax => "mg_tree_argmax_f32",
        .sample_full => "mg_tree_sample_full_f32",
        .topk_slices => "mg_tree_topk_slices_f32",
        .topk_race => "mg_tree_topk_race_f32",
    };
}

fn sourceOf(k: Kind) []const u8 {
    return switch (k) {
        .grammar_mask, .argmax, .sample_full => sources.muse_glimmer_tree_sample,
        .topk_slices, .topk_race => sources.muse_glimmer_tree_topk,
    };
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const src = sourceOf(v.kind);
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fnName(v.kind), false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_mask => "if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;",
        .invert_argmax => "if (v > bv || (v == bv && i < bi)) {",
        .invert_race => "return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));",
        .negate_key => "keys[q] = i < e ? mg_s_key(raw[q] * inv_t) : MG_S_END.key;",
        .drop_top_cand => "ci[n] = hi;",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_mask => "if (t < a.vocab && ((allowed >> b) & 1u) == 0u) row[t] = row[t];",
        .invert_argmax => "if (v < bv || (v == bv && i < bi)) {",
        .invert_race => "return s < bs || (s == bs && (k > bk || (k == bk && i < bi)));",
        .negate_key => "keys[q] = i < e ? mg_s_key(-raw[q] * inv_t) : MG_S_END.key;",
        .drop_top_cand => "ci[n] = (hi + 1u) % V;",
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
    return if (bi == end_id) 0 else bi;
}

fn rowPos(r: usize, s: Sampling) u32 {
    return if (s.seed == 18508) boundary_pos else position + @as(u32, @intCast(r));
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    slices_pipe: ?mtl.Pipeline = null,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    stride: usize = 0,
    words: usize = 0,
    logits: []f32 = &.{},
    masks: []u32 = &.{},
    in_bufs: [5]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    out2: rig_.Ref = undefined,
    scratch_ci: rig_.Ref = undefined,
    served_buf: [3]c.Shape = undefined,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        const pipe = try compilePipe(a, device, v);
        errdefer pipe.deinit();
        var sp: ?mtl.Pipeline = null;
        if (v.kind == .topk_race) {
            const slib = try mtl.Library.fromSource(device, sources.muse_glimmer_tree_topk, mtl.CompileOptions.mlx());
            defer slib.deinit();
            sp = try mtl.Pipeline.init(device, slib, "mg_tree_topk_slices_f32", false);
        }
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = pipe,
            .slices_pipe = sp,
        };
        p.served_buf = switch (v.kind) {
            .grammar_mask => .{
                .{ .rows = 1, .n = 1, .k = 4096 },
                .{ .rows = 4, .n = 1, .k = 4224 },
                .{ .rows = 8, .n = 1, .k = 8192 },
            },
            .argmax, .sample_full, .topk_slices, .topk_race => .{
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
        if (p.slices_pipe) |sp| sp.deinit();
        p.pipe.deinit();
    }

    fn settingsFor(k: Kind) []const Sampling {
        return switch (k) {
            .topk_slices, .topk_race => &topk_settings,
            else => &full_settings,
        };
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 8 or s.n != 1 or s.k == 0 or s.k > 262144) return false;
        if ((p.v.kind == .topk_slices or p.v.kind == .topk_race) and s.k < 64) return false;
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
        if (fill != .nonfinite and fill != .stress and s.rows >= 4 and s.k >= 4096 and
            (p.v.kind == .sample_full or p.v.kind == .topk_slices or p.v.kind == .topk_race))
        {
            const r1 = p.logits[1 * p.stride ..][0..s.k];
            @memset(r1, -50.0);
            r1[3122] = 0.0;
            r1[1035] = -3.7;
            @memset(r1[1040..1058], -3.7);
            const r2 = p.logits[2 * p.stride ..][0..s.k];
            @memset(r2, -50.0);
            r2[9] = 0.0;
            r2[1035] = -16.7;
            @memset(r2[1056..1088], -16.7);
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
                } else {
                    for (mrow) |*w| w.* = rng.int(u32);
                }
            }
            p.in_bufs[0] = try p.rig.input(std.mem.sliceAsBytes(p.masks));
            p.out = try p.rig.output(s.rows * p.stride * 4);
            return true;
        }

        if (p.v.kind == .argmax) {
            p.in_bufs[0] = try p.rig.input(std.mem.sliceAsBytes(p.logits));
            p.out = try p.rig.output(s.rows * 4);
            return true;
        }

        const list = settingsFor(p.v.kind);
        var launch: gpu_rule.Launch(8) = .{};
        for (0..s.rows) |r| {
            const samp = list[r % list.len];
            launch.put(samp, rowPos(r, samp));
        }
        const padded = launch.padded();
        p.in_bufs[0] = try p.rig.input(std.mem.sliceAsBytes(p.logits));
        p.in_bufs[1] = try p.rig.input(std.mem.sliceAsBytes(launch.seeds[0 .. 2 * padded]));
        p.in_bufs[2] = try p.rig.input(std.mem.sliceAsBytes(launch.positions[0..padded]));
        p.in_bufs[3] = try p.rig.input(std.mem.sliceAsBytes(launch.cfgs[0 .. 4 * padded]));
        p.in_bufs[4] = try p.rig.input(std.mem.sliceAsBytes(launch.caps[0..padded]));
        const slice_bytes = s.rows * slices * kmax * 4;
        if (p.v.kind == .topk_slices) {
            p.out = try p.rig.output(slice_bytes);
            p.out2 = try p.rig.output(slice_bytes);
        } else {
            p.out = try p.rig.output(s.rows * 4);
            if (p.v.kind == .topk_race) {
                p.out2 = try p.rig.scratch(slice_bytes);
                p.scratch_ci = try p.rig.scratch(slice_bytes);
            }
        }
        return true;
    }

    pub fn count(p: *Probe) usize {
        return switch (p.v.kind) {
            .grammar_mask => p.shape.rows * p.stride * 4,
            .topk_slices => p.shape.rows * slices * kmax * 4,
            .argmax, .sample_full, .topk_race => p.shape.rows * 4,
        };
    }

    pub fn run(p: *Probe) !void {
        const dims = [2]u32{ @intCast(p.shape.k), @intCast(p.stride) };
        if (p.v.kind == .grammar_mask) {
            @memcpy(p.rig.bytes(p.out, p.logits.len * 4), std.mem.sliceAsBytes(p.logits));
            const pass = p.rig.begin();
            const e = pass.e;
            e.setPipeline(p.pipe);
            e.setBuffer(p.out.buf, p.out.off, 0);
            e.setBuffer(p.in_bufs[0].buf, p.in_bufs[0].off, 1);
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
        const pass = p.rig.begin();
        const e = pass.e;
        switch (p.v.kind) {
            .grammar_mask => unreachable,
            .argmax => {
                e.setPipeline(p.pipe);
                e.setBuffer(p.in_bufs[0].buf, p.in_bufs[0].off, 0);
                e.setBuffer(p.out.buf, p.out.off, 1);
                e.setValue(dims, 2);
                e.dispatchGroups(mtl.Size.of(p.shape.rows, 1, 1), mtl.Size.of(1024, 1, 1));
            },
            .sample_full => {
                e.setPipeline(p.pipe);
                for (p.in_bufs, 0..) |ref, slot| e.setBuffer(ref.buf, ref.off, slot);
                e.setBuffer(p.out.buf, p.out.off, 5);
                e.setValue(dims, 6);
                e.dispatchGroups(mtl.Size.of(p.shape.rows, 1, 1), mtl.Size.of(1024, 1, 1));
            },
            .topk_slices => {
                e.setPipeline(p.pipe);
                e.setBuffer(p.in_bufs[0].buf, p.in_bufs[0].off, 0);
                e.setBuffer(p.in_bufs[3].buf, p.in_bufs[3].off, 1);
                e.setBuffer(p.in_bufs[4].buf, p.in_bufs[4].off, 2);
                e.setValue(dims, 3);
                e.setBuffer(p.out.buf, p.out.off, 4);
                e.setBuffer(p.out2.buf, p.out2.off, 5);
                e.dispatchGroups(mtl.Size.of(slices, p.shape.rows, 1), mtl.Size.of(slice_threads, 1, 1));
            },
            .topk_race => {
                e.setPipeline(p.slices_pipe.?);
                e.setBuffer(p.in_bufs[0].buf, p.in_bufs[0].off, 0);
                e.setBuffer(p.in_bufs[3].buf, p.in_bufs[3].off, 1);
                e.setBuffer(p.in_bufs[4].buf, p.in_bufs[4].off, 2);
                e.setValue(dims, 3);
                e.setBuffer(p.out2.buf, p.out2.off, 4);
                e.setBuffer(p.scratch_ci.buf, p.scratch_ci.off, 5);
                e.dispatchGroups(mtl.Size.of(slices, p.shape.rows, 1), mtl.Size.of(slice_threads, 1, 1));
                e.setPipeline(p.pipe);
                for (p.in_bufs, 0..) |ref, slot| e.setBuffer(ref.buf, ref.off, slot);
                e.setBuffer(p.out.buf, p.out.off, 5);
                e.setValue(dims, 6);
                e.setBuffer(p.out2.buf, p.out2.off, 7);
                e.setBuffer(p.scratch_ci.buf, p.scratch_ci.off, 8);
                e.dispatchGroups(mtl.Size.of(p.shape.rows, 1, 1), mtl.Size.of(1024, 1, 1));
            },
        }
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
            .topk_slices => {
                const got_k = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, p.shape.rows * slices * kmax * 4));
                const got_i = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out2, p.shape.rows * slices * kmax * 4));
                const span = (k + slices - 1) / slices;
                var host: [kmax]gpu_rule.Cand = undefined;
                for (0..p.shape.rows) |r| {
                    const s = topk_settings[r % topk_settings.len];
                    const inv_t = gpu_rule.rule(s).inv_t;
                    const row = p.logits[r * p.stride ..][0..k];
                    for (0..slices) |sg| {
                        const b = @min(sg * span, k);
                        const e = @min(b + span, k);
                        const base = (r * slices + sg) * kmax;
                        const take = @min(@as(usize, s.top_k), e - b);
                        if (take > 0) _ = gpu_rule.topCands(row[b..e], inv_t, host[0..take]);
                        for (0..take) |j| {
                            const wk = gpu_rule.key(host[j].v);
                            const wi: u32 = @intCast(b + host[j].i);
                            if (got_k[base + j] != wk or got_i[base + j] != wi)
                                return try std.fmt.bufPrint(&p.msg, "row {d} slice {d} rank {d}: ({x},{d}) vs ({x},{d})", .{ r, sg, j, got_k[base + j], got_i[base + j], wk, wi });
                        }
                        for (take..s.top_k) |j| {
                            if (got_k[base + j] != end_key or got_i[base + j] != end_id)
                                return try std.fmt.bufPrint(&p.msg, "row {d} slice {d} pad {d}: ({x},{d}) vs end", .{ r, sg, j, got_k[base + j], got_i[base + j] });
                        }
                    }
                }
                return null;
            },
            .sample_full, .topk_race => {
                const list = settingsFor(p.v.kind);
                const got = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, p.shape.rows * 4));
                for (0..p.shape.rows) |r| {
                    const s = list[r % list.len];
                    const row = p.logits[r * p.stride ..][0..k];
                    const want = try full.sample(p.a, row, s, rowPos(r, s), null);
                    if (got[r] != want) return try std.fmt.bufPrint(&p.msg, "row {d}: drew {d} vs host {d}", .{ r, got[r], want });
                }
                return null;
            },
        }
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const tg: usize = switch (p.v.kind) {
            .grammar_mask => 256,
            .topk_slices => slice_threads,
            .argmax, .sample_full, .topk_race => 1024,
        };
        const rule_txt = switch (p.v.kind) {
            .grammar_mask => mask_rule,
            .argmax => argmax_rule,
            .sample_full => full_rule,
            .topk_slices => slice_rule,
            .topk_race => race_rule,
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
