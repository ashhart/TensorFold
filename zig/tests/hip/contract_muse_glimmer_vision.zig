//! Muse Glimmer 1.5's HIP image-tower launches (muse_glimmer/vision.hip) through gates 1-4 against FP64 formulas.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const vision = @import("muse_glimmer_hip_vision");
const kit = @import("contract_kit.zig");
const ref = @import("contract_muse_glimmer_vision_ref.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const plan = vision.vision_plan;

const Kind = enum { patch_proj, pos_add, layer_norm, qkv_rope, residual, bias_gelu, gelu, merge, rms, mxfp8, nvfp4, attention_windows, attention_whole };
/// Planted controls: production launches given one wrong argument, each red at gate 3.
const Control = enum { attention_scale, nvfp4_scale2, pos_add_taps };
pub const Profile = enum { full, smoke };
const kinds = std.enums.values(Kind);
const controls = std.enums.values(Control);

const eps: f32 = 1e-5; // VisionConfig's layer_norm_eps and perception_norm_eps
const table_rows = 96;

fn controlKind(k: Control) Kind {
    return switch (k) {
        .attention_scale => .attention_windows,
        .nvfp4_scale2 => .nvfp4,
        .pos_add_taps => .pos_add,
    };
}

fn served(k: Kind, p: Profile) []const c.Shape {
    const smoke = p == .smoke;
    return switch (k) {
        .patch_proj => if (smoke) &.{.{ .rows = 5, .n = 32, .k = 128 }} else &.{ .{ .rows = 129, .n = 1536, .k = 1176 }, .{ .rows = 5, .n = 33, .k = 77 } },
        .pos_add => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 4 }} else &.{ .{ .rows = 777, .n = 1536, .k = 4 }, .{ .rows = 3, .n = 100, .k = 4 } },
        .layer_norm => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 100 }} else &.{ .{ .rows = 257, .n = 1536, .k = 1536 }, .{ .rows = 3, .n = 2048, .k = 2048 }, .{ .rows = 5, .n = 100, .k = 100 } },
        .qkv_rope => if (smoke) &.{.{ .rows = 5, .n = 2, .k = 96 }} else &.{ .{ .rows = 513, .n = 16, .k = 96 }, .{ .rows = 3, .n = 1, .k = 96 } },
        .residual => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 100 }} else &.{ .{ .rows = 257, .n = 1536, .k = 1536 }, .{ .rows = 3, .n = 1000, .k = 1000 } },
        .bias_gelu => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 100 }} else &.{ .{ .rows = 129, .n = 8960, .k = 8960 }, .{ .rows = 3, .n = 1000, .k = 1000 } },
        .gelu => if (smoke) &.{.{ .rows = 5, .n = 77, .k = 77 }} else &.{ .{ .rows = 1024, .n = 4096, .k = 4096 }, .{ .rows = 3, .n = 77, .k = 77 } },
        .merge => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 100 }} else &.{ .{ .rows = 300, .n = 1536, .k = 1536 }, .{ .rows = 1, .n = 100, .k = 100 } },
        .rms => if (smoke) &.{.{ .rows = 5, .n = 100, .k = 100 }} else &.{ .{ .rows = 129, .n = 6656, .k = 6656 }, .{ .rows = 3, .n = 1000, .k = 1000 } },
        .mxfp8 => if (smoke) &.{.{ .rows = 5, .n = 96, .k = 96 }} else &.{ .{ .rows = 4608, .n = 1536, .k = 1536 }, .{ .rows = 1536, .n = 8960, .k = 8960 }, .{ .rows = 3, .n = 96, .k = 96 } },
        .nvfp4 => if (smoke) &.{.{ .rows = 5, .n = 48, .k = 48 }} else &.{ .{ .rows = 8960, .n = 1536, .k = 1536 }, .{ .rows = 3, .n = 48, .k = 48 } },
        .attention_windows => if (smoke) &.{.{ .rows = 40, .n = 2, .k = 96 }} else &.{ .{ .rows = 1300, .n = 16, .k = 96 }, .{ .rows = 40, .n = 2, .k = 96 } },
        .attention_whole => if (smoke) &.{.{ .rows = 65, .n = 2, .k = 96 }} else &.{ .{ .rows = 777, .n = 16, .k = 96 }, .{ .rows = 1, .n = 16, .k = 96 } },
    };
}

fn depth(s: c.Shape) usize {
    return s.k + 32;
}

fn spec(k: Kind, p: Profile) c.Spec {
    const names = comptime blk: {
        var ns: [kinds.len][]const u8 = undefined;
        for (kinds, 0..) |v, i| ns[i] = "muse_glimmer_vision " ++ switch (v) {
            .attention_windows => "tf_mgv_attention96 windows",
            .attention_whole => "tf_mgv_attention96 whole image",
            else => "tf_mgv_" ++ @tagName(v),
        };
        break :blk ns;
    };
    return .{
        .name = names[@backingInt(k)],
        .accum = switch (k) {
            .patch_proj, .pos_add, .layer_norm, .rms, .attention_windows, .attention_whole => .f32,
            else => .none,
        },
        .depth = depth,
        .out = switch (k) {
            .patch_proj => .f32,
            else => .bf16,
        },
        .nan = if (k == .mxfp8 or k == .nvfp4) .{ .stated = "NaN codes and NaN scales decode to NaN (the device's is 0x7fc0); every finite code gives vision_plan's host bf16 bits" } else .propagate,
        .served = served(k, p),
        .sums = switch (k) {
            .patch_proj, .pos_add, .layer_norm, .attention_windows, .attention_whole => .{ .f16 = 100, .bf16 = 100, .exact = false },
            .rms => .{ .f16 = 100, .bf16 = 0, .exact = false, .why = "non-negative squares in pairwise bf16 stay within bf16 output rounding; fp16 overflows" },
            else => .{},
        },
    };
}

pub const Bundle = struct {
    a: std.mem.Allocator,
    ops: vision.Kernels,
    cases: [kinds.len + controls.len]Case,
    pub fn deinit(b: *Bundle) void {
        for (&b.cases) |*x| x.deinit();
        b.ops.unload();
        b.a.destroy(b);
    }
};

/// The `muse_glimmer_vision` contract entry (contract_families.zig): every case at `profile`'s shapes, gates 1-4.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: @import("contract_entry.zig").Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const bundle = try create(a, &r, s, &kernels, if (profile == .smoke) .smoke else .full);
    defer bundle.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6d67, &t);
    return t;
}

pub fn create(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, list: *std.ArrayList(g.Kernel), profile: Profile) !*Bundle {
    const b = try a.create(Bundle);
    errdefer a.destroy(b);
    b.a = a;
    b.ops = try vision.Kernels.load(r);
    errdefer b.ops.unload();
    for (b.cases[0..kinds.len], kinds) |*x, k| x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .arena = .init(a), .ops = &b.ops, .kind = k, .profile = profile };
    for (b.cases[kinds.len..], controls) |*x, k| x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .arena = .init(a), .ops = &b.ops, .kind = controlKind(k), .profile = profile, .control = k };
    errdefer for (&b.cases) |*x| x.deinit();
    const before = list.items.len;
    errdefer list.shrinkRetainingCapacity(before);
    for (&b.cases) |*x| {
        var registration = spec(x.kind, profile);
        if (x.control) |k| registration.name = switch (k) {
            .attention_scale => "muse_glimmer_vision control: attention96 at head dim 64's scale 1/8",
            .nvfp4_scale2 => "muse_glimmer_vision control: nvfp4 with scale_2 raised by 2^-8",
            .pos_add_taps => "muse_glimmer_vision control: pos_add with its tap weights one place off",
        };
        const decoder = x.kind == .mxfp8 or x.kind == .nvfp4;
        try list.append(a, .{ .spec = registration, .ctx = x, .vt = if (decoder) &Case.exact_vt else &Case.vt, .control = if (x.control != null) .shapes else null });
    }
    return b;
}

pub const Case = struct {
    rig: Rig,
    arena: std.heap.ArenaAllocator,
    ops: *const vision.Kernels,
    kind: Kind,
    profile: Profile,
    control: ?Control = null,
    shape: c.Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    bias: []f64 = &.{},
    aux: []f64 = &.{},
    aux2: []f64 = &.{},
    idx: []i32 = &.{},
    src: []u32 = &.{},
    spans: []u32 = &.{},
    longest: usize = 0,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    scale2: f32 = 1,
    inp: [4]u64 = @splat(0),
    out: u64 = 0,
    initial: []u8 = &.{},
    allow: []f64 = &.{},

    const exact_vt = g.hooks(Case);
    const vt = blk: {
        var h = g.hooks(Case);
        h.check = null;
        break :blk h;
    };

    pub fn deinit(t: *Case) void {
        t.rig.deinit();
        t.arena.deinit();
    }

    /// `n` values uniform in [lo, hi), exact in bf16 or fp32.
    fn values(t: *Case, rng: std.Random, n: usize, lo: f64, hi: f64, bf: bool) ![]f64 {
        const v = try t.arena.allocator().alloc(f64, n);
        for (v) |*x| x.* = kit.round(if (bf) .bf16 else .f32, lo + rng.float(f64) * (hi - lo));
        return v;
    }

    fn bytes(t: *Case, v: []const f64, bf: bool) ![]u8 {
        const b = try t.arena.allocator().alloc(u8, v.len * @as(usize, if (bf) 2 else 4));
        for (v, 0..) |x, i| kit.put(if (bf) .bf16 else .f32, b, i, x);
        return b;
    }

    fn upload(t: *Case, v: []const f64, bf: bool) !u64 {
        return t.rig.input(try t.bytes(v, bf));
    }

    /// NaN, +Inf and -Inf at the first element of the first three `stride`-long runs.
    fn plant(v: []f64, stride: usize) void {
        const special = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
        for (special, 0..) |x, i| if (i * stride < v.len) {
            v[i * stride] = x;
        };
    }

    fn refuses(k: Kind, s: c.Shape) bool {
        if (s.rows == 0 or s.n == 0 or s.rows > 16384) return true;
        return switch (k) {
            .patch_proj => s.k == 0 or (s.n + 7) / 8 > 65535,
            .layer_norm => s.n > vision.Kernels.norm_most,
            .qkv_rope => s.k % 2 != 0 or s.n > 64,
            .mxfp8 => s.n % 32 != 0,
            .nvfp4 => s.n % 16 != 0,
            .attention_windows, .attention_whole => s.k != vision.Kernels.head_dim or s.n > 64,
            else => false,
        };
    }

    pub fn prepare(t: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (refuses(t.kind, s)) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        t.shape = s;
        t.inp = @splat(0);
        t.initial = &.{};
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = t.arena.allocator();
        const n = s.rows * s.n;
        const odd = fill == .nonfinite;
        switch (t.kind) {
            .patch_proj => {
                if (fill == .stress) try t.prepareStressHost(s) else {
                    t.x = try t.values(rng, s.rows * s.k, -2, 2, false);
                    if (odd) plant(t.x, s.k);
                    t.w = try t.values(rng, s.n * s.k, -1, 1, true);
                }
                t.inp[0] = try t.upload(t.x, false);
                t.inp[1] = try t.upload(t.w, true);
            },
            .pos_add => {
                if (fill == .stress) try t.prepareStressHost(s) else {
                    t.x = try t.values(rng, n, -2, 2, false);
                    if (odd) plant(t.x, s.n);
                    t.aux = try t.values(rng, table_rows * s.n, -1, 1, true);
                    t.idx = try a.alloc(i32, s.rows * 4);
                    for (t.idx) |*i| i.* = rng.intRangeLessThan(i32, 0, table_rows);
                    t.w = try t.values(rng, s.rows * 4, 0, 1, false);
                }
                t.inp[0] = try t.upload(t.x, false);
                t.inp[1] = try t.upload(t.aux, true);
                t.inp[2] = try t.rig.input(std.mem.sliceAsBytes(t.idx));
                t.inp[3] = try t.upload(t.w, false);
            },
            .layer_norm, .rms => {
                if (fill == .stress) try t.prepareStressHost(s) else {
                    t.x = try t.values(rng, n, -3, 3, true);
                    for (t.x, 0..) |*v, i| v.* = kit.round(.bf16, v.* + @as(f64, @floatFromInt(i / s.n % 5)) * 0.375);
                    if (odd) plant(t.x, s.n);
                    t.w = try t.values(rng, s.n, 0.5, 1.5, true);
                    t.bias = try t.values(rng, s.n, -0.5, 0.5, true);
                }
                t.inp[0] = try t.upload(t.x, true);
                t.inp[1] = try t.upload(t.w, true);
                t.inp[2] = try t.upload(t.bias, true);
            },
            .qkv_rope => {
                const width = 3 * s.n * s.k;
                t.x = try t.values(rng, s.rows * width, -3, 3, true);
                if (odd) plant(t.x, width + 1);
                t.initial = try t.bytes(t.x, true);
                t.bias = try t.values(rng, width, -0.5, 0.5, true);
                const half = s.k / 2;
                t.aux = try a.alloc(f64, s.rows * half);
                t.aux2 = try a.alloc(f64, s.rows * half);
                for (t.aux, t.aux2) |*cv, *sv| {
                    const angle = (rng.float(f64) * 2 - 1) * 40;
                    cv.* = kit.round(.f32, @cos(angle));
                    sv.* = kit.round(.f32, @sin(angle));
                }
                t.inp[0] = try t.upload(t.bias, true);
                t.inp[1] = try t.upload(t.aux, false);
                t.inp[2] = try t.upload(t.aux2, false);
            },
            .residual => {
                t.x = try t.values(rng, n, -6, 6, true);
                if (odd) plant(t.x, s.n);
                t.bias = try t.values(rng, s.n, -0.5, 0.5, true);
                t.aux = try t.values(rng, n, -8, 8, true);
                t.inp[0] = try t.upload(t.x, true);
                t.inp[1] = try t.upload(t.bias, true);
                t.initial = try t.bytes(t.aux, true);
            },
            .bias_gelu, .gelu => {
                t.x = try t.values(rng, n, -6, 6, true);
                if (odd) plant(t.x, s.n);
                t.initial = try t.bytes(t.x, true);
                if (t.kind == .bias_gelu) {
                    t.bias = try t.values(rng, s.n, -0.5, 0.5, true);
                    t.inp[0] = try t.upload(t.bias, true);
                }
            },
            .merge => {
                t.x = try t.values(rng, 4 * n, -4, 4, true);
                if (odd) plant(t.x, s.n);
                t.src = try a.alloc(u32, 4 * s.rows);
                for (t.src, 0..) |*v, i| v.* = @intCast(i);
                rng.shuffle(u32, t.src);
                t.inp[0] = try t.upload(t.x, true);
                t.inp[1] = try t.rig.input(std.mem.sliceAsBytes(t.src));
            },
            .mxfp8, .nvfp4 => try t.prepareCodes(rng, s, odd),
            .attention_windows, .attention_whole => try t.prepareAttention(rng, s, fill),
        }
        t.out = try t.rig.output(t.count() * c.size(spec(t.kind, t.profile).out));
        return true;
    }

    fn prepareStressHost(t: *Case, s: c.Shape) !void {
        const a = t.arena.allocator();
        t.shape = s;
        switch (t.kind) {
            .patch_proj => {
                t.x = try a.alloc(f64, s.rows * s.k);
                t.w = try a.alloc(f64, s.n * s.k);
                ref.fillPatchProjStress(t.x, t.w, s.k, s.n);
            },
            .pos_add => {
                t.x = try a.alloc(f64, s.rows * s.n);
                t.aux = try a.alloc(f64, table_rows * s.n);
                t.idx = try a.alloc(i32, s.rows * 4);
                t.w = try a.alloc(f64, s.rows * 4);
                ref.fillPosAddStress(t.x, t.aux, t.idx, t.w, s.rows, s.n);
            },
            .layer_norm, .rms => {
                t.x = try a.alloc(f64, s.rows * s.n);
                t.w = try a.alloc(f64, s.n);
                t.bias = try a.alloc(f64, s.n);
                @memset(t.w, 1);
                @memset(t.bias, 0);
                if (t.kind == .rms) @memset(t.x, 128) else ref.fillLayerNormStress(t.x, s.rows, s.n);
            },
            .attention_windows, .attention_whole => {
                t.x = try a.alloc(f64, s.rows * 3 * s.n * 96);
                ref.fillAttentionStress(t.x, s.rows, s.n);
                try t.setSpans(s.rows);
            },
            else => unreachable,
        }
    }

    fn setSpans(t: *Case, rows: usize) !void {
        const tbl = try t.arena.allocator().alloc(u32, 2 * rows);
        const ws: usize = if (t.kind == .attention_whole) blk: {
            tbl[0] = 0;
            tbl[1] = @intCast(rows);
            break :blk 1;
        } else ref.windowSpans(rows, tbl);
        t.spans = tbl[0 .. 2 * ws];
        t.longest = 0;
        for (0..ws) |z| t.longest = @max(t.longest, t.spans[2 * z + 1]);
    }

    fn prepareCodes(t: *Case, rng: std.Random, s: c.Shape, odd: bool) !void {
        const a = t.arena.allocator();
        const mx = t.kind == .mxfp8;
        const n = s.rows * s.n;
        t.codes = try a.alloc(u8, if (mx) n else n / 2);
        rng.bytes(t.codes);
        t.scales = try a.alloc(u8, n / @as(usize, if (mx) 32 else 16));
        rng.bytes(t.scales);
        // most e8m0 scales near 2^0, every tenth anywhere: overflow, subnormal products and NaN scales stay covered
        if (mx) for (t.scales) |*v| if (rng.uintLessThan(u8, 10) != 0) {
            v.* = rng.intRangeAtMost(u8, 110, 140);
        };
        t.scale2 = @floatCast(0x1p-6 * (1 + rng.float(f64)));
        if (odd) {
            t.codes[0] = 0x7f;
            t.codes[1] = 0xff;
            if (t.scales.len > 1) t.scales[t.scales.len - 1] = if (mx) 0xff else 0x7f;
        }
        t.inp[0] = try t.rig.input(t.codes);
        t.inp[1] = try t.rig.input(t.scales);
    }

    fn prepareAttention(t: *Case, rng: std.Random, s: c.Shape, fill: g.Fill) !void {
        if (fill == .stress) try t.prepareStressHost(s) else {
            const a = t.arena.allocator();
            const heads = s.n;
            const stride = 3 * heads * 96;
            t.x = try a.alloc(f64, s.rows * stride);
            for (t.x, 0..) |*v, i| {
                const range: f64 = if (i % stride < 2 * heads * 96) 2.5 else 1;
                v.* = ref.b16((rng.float(f64) * 2 - 1) * range);
            }
            try t.setSpans(s.rows);
            if (fill == .nonfinite) {
                const v0 = 2 * heads * 96;
                t.x[0] = std.math.nan(f64); // row 0's query, head 0
                if (t.kind == .attention_windows) {
                    t.x[stride + heads * 96] = std.math.nan(f64); // a key of span 1, head 0
                    t.x[3 * stride + v0 + 5] = std.math.inf(f64); // span 2's values, head 0
                    t.x[4 * stride + v0 + 7] = -std.math.inf(f64);
                    // early -Inf key beside finite later keys (full 64-key tile on span 3 when rows >= 169)
                    if (heads >= 2 and s.rows >= 40) {
                        for (3..40) |r| t.x[r * stride + 96] = 1.0;
                        t.x[3 * stride + (heads + 1) * 96] = -std.math.inf(f64);
                    }
                    if (heads >= 2 and s.rows >= 169) {
                        for (40..169) |r| t.x[r * stride + 96] = 1.0;
                        for (40..104) |r| t.x[r * stride + (heads + 1) * 96] = -std.math.inf(f64);
                    }
                } else {
                    const kh = @min(@as(usize, 2), heads - 1);
                    t.x[(heads + kh) * 96] = std.math.nan(f64); // row 0's key, head kh (in K even at smoke heads=2)
                    t.x[2 * stride + v0 + 96 + 5] = std.math.inf(f64); // head 1's values
                    t.x[3 * stride + v0 + 96 + 7] = -std.math.inf(f64);
                    // tile 0 (64 keys) scores -Inf while tile 1 is finite on head 0 rows 1..
                    if (s.rows >= 65) {
                        for (1..s.rows) |r| t.x[r * stride] = 1.0;
                        for (0..64) |r| t.x[r * stride + heads * 96] = -std.math.inf(f64);
                    }
                }
            }
        }
        t.inp[0] = try t.upload(t.x, true);
        t.inp[1] = try t.rig.input(std.mem.sliceAsBytes(t.spans));
    }

    pub fn count(t: *Case) usize {
        const s = t.shape;
        return switch (t.kind) {
            .qkv_rope => s.rows * 3 * s.n * s.k,
            .merge => s.rows * 4 * s.n,
            .attention_windows, .attention_whole => s.rows * s.n * 96,
            else => s.rows * s.n,
        };
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, 96));

    /// The scale the launch takes: the tower's, or head dim 64's under the planted control.
    fn launchScale(t: *const Case) f32 {
        return if (t.control == .attention_scale) 0.125 else scale;
    }

    fn linear(t: *const Case) vision.Linear {
        const s2 = if (t.control == .nvfp4_scale2) t.scale2 * (1 + 0x1p-8) else t.scale2;
        return .{ .kind = if (t.kind == .mxfp8) .mxfp8 else .nvfp4, .data = t.inp[0], .scales = t.inp[1], .scale2 = s2, .rows = t.shape.rows, .cols = t.shape.n };
    }

    pub fn run(t: *Case) !void {
        const s = t.shape;
        const p = t.inp;
        const k = t.ops;
        const st = t.rig.s;
        if (t.initial.len > 0) try t.rig.put(t.out, t.initial);
        switch (t.kind) {
            .patch_proj => try k.patchProj(st, p[0], p[1], t.out, s.rows, s.k, s.n),
            .pos_add => try k.posAdd(st, p[0], p[1], p[2], if (t.control == .pos_add_taps) p[3] + 4 else p[3], t.out, s.rows, s.n),
            .layer_norm => try k.layerNorm(st, p[0], p[1], p[2], t.out, s.rows, s.n, eps),
            .qkv_rope => try k.qkvRope(st, t.out, p[0], p[1], p[2], s.rows, s.n, s.k),
            .residual => try k.residual(st, t.out, p[0], p[1], s.rows, s.n),
            .bias_gelu => try k.biasGelu(st, t.out, p[0], s.rows, s.n),
            .gelu => try k.gelu(st, t.out, s.rows * s.n),
            .merge => try k.merge(st, p[0], p[1], t.out, s.rows, s.n),
            .rms => try k.rms(st, p[0], t.out, s.rows, s.n, eps),
            .mxfp8, .nvfp4 => try k.decode(st, t.linear(), t.out),
            .attention_windows, .attention_whole => try k.attention(st, p[0], p[1], t.spans.len / 2, t.longest, t.out, s.n, t.launchScale()),
        }
        try st.synchronize();
    }

    pub fn reference(t: *Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        t.allow = try t.arena.allocator().alloc(f64, want.len);
        try t.evaluate(want, t.allow, .exact);
    }

    pub fn bounds(t: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        _ = .{ want, mag };
        @memcpy(allow, t.allow);
    }

    pub fn simulate(t: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        try t.evaluate(out, null, .{ .acc = acc, .order = order });
    }

    fn evaluate(t: *Case, want: []f64, allow: ?[]f64, sum: ref.Sum) !void {
        const s = t.shape;
        const a = t.arena.allocator();
        switch (t.kind) {
            .patch_proj => ref.patchProj(t.x, t.w, s.rows, s.k, s.n, want, allow, sum, try a.alloc(f64, s.k)),
            .pos_add => ref.posAdd(t.x, t.aux, t.idx, t.w, s.n, want, allow, sum),
            .layer_norm => ref.layerNorm(t.x, t.w, t.bias, s.n, eps, .bf16, want, allow, sum, try a.alloc(f64, s.n)),
            .qkv_rope => ref.qkvRope(t.x, t.bias, t.aux, t.aux2, s.n, s.k, want, allow),
            .residual => ref.residual(t.aux, t.x, t.bias, s.n, want, allow),
            .bias_gelu => ref.biasGelu(t.x, t.bias, s.n, want, allow),
            .gelu => ref.gelu(t.x, want, allow),
            .merge => ref.merge(t.x, t.src, s.n, want),
            .rms => ref.rms(t.x, s.n, eps, want, allow, sum, try a.alloc(f64, s.n)),
            .mxfp8, .nvfp4 => for (try t.hostDecode(), want) |h, *w| {
                w.* = c.fromBf16(h);
            },
            .attention_windows, .attention_whole => ref.attention(t.x, t.spans, s.n, scale, want, allow, sum, try a.alloc(f64, ref.attentionScratch(t.longest))),
        }
        if (allow) |l| if (t.kind == .merge or t.kind == .mxfp8 or t.kind == .nvfp4) @memset(l, 0);
    }

    /// vision_plan's host decode of the prepared codes, at the launch's scale_2.
    fn hostDecode(t: *Case) ![]u16 {
        const out = try t.arena.allocator().alloc(u16, t.shape.rows * t.shape.n);
        if (t.kind == .mxfp8) try plan.mxfp8(out, t.codes, t.scales, t.shape.rows, t.shape.n) else try plan.nvfp4(out, t.codes, t.scales, t.scale2, t.shape.rows, t.shape.n);
        return out;
    }

    /// The decoders' own check: the device's bf16 words equal the host decoder's, NaN matching NaN.
    pub fn check(t: *Case, at: c.Gate) !?[]const u8 {
        const raw = try t.rig.outputBytes();
        const words = try t.arena.allocator().alloc(u16, raw.len / 2);
        @memcpy(std.mem.sliceAsBytes(words), raw);
        const want = try t.hostDecode();
        if (ref.firstMismatch(words, want)) |i| return try std.fmt.allocPrint(t.arena.allocator(), "element {d} is 0x{x:0>4} where vision_plan decodes 0x{x:0>4}", .{ i, words[i], want[i] });
        if (at == .nonfinite) {
            var nan: usize = 0;
            for (want) |w| nan += @intFromBool(std.math.isNan(c.fromBf16(w)));
            if (nan == 0 or nan == want.len) return "the planted codes give no NaN beside finite outputs: no proof";
        }
        return null;
    }
};

test "MG vision contract: the guards refuse a bad shape before any launch" {
    const k: vision.Kernels = undefined;
    const s: hip.Stream = undefined;
    try std.testing.expectError(error.VisionShape, k.layerNorm(s, 0, 0, 0, 0, 1, vision.Kernels.norm_most + 1, eps));
    try std.testing.expectError(error.VisionShape, k.qkvRope(s, 0, 0, 0, 0, 1, 1, 95));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .mxfp8, .data = 0, .rows = 1, .cols = 48 }, 0));
    try std.testing.expectError(error.VisionShape, k.decode(s, .{ .kind = .nvfp4, .data = 0, .rows = 1, .cols = 24 }, 0));
    try std.testing.expectError(error.VisionShape, k.attention(s, 0, 0, 1, 1, 0, 0, 1));
    try k.attention(s, 0, 0, 0, 1, 0, 1, 1); // no spans: no launch
}

test "MG vision contract: every served shape is admitted and each case registers once" {
    _ = &create;
    _ = &Case.run;
    for ([_]Profile{ .full, .smoke }) |p| for (kinds) |k| {
        const s = spec(k, p);
        try std.testing.expect(s.served.len > 0);
        for (s.served) |shape| try std.testing.expect(!Case.refuses(k, shape));
    };
    try std.testing.expect(Case.refuses(.attention_whole, .{ .rows = 4, .n = 2, .k = 64 }));
    try std.testing.expect(Case.refuses(.mxfp8, .{ .rows = 4, .n = 48, .k = 48 }));
}

test "MG vision contract: the decoders' check is vision_plan's bits, a raised scale_2 is not" {
    var codes: [32]u8 = undefined;
    for (&codes, 0..) |*b, i| b.* = @intCast(i * 7 + 3);
    var scales = [_]u8{ 0x38, 0x41, 0x30, 0x52 };
    var a: [64]u16 = undefined;
    var b: [64]u16 = undefined;
    try plan.nvfp4(&a, &codes, &scales, 0x1p-6, 1, 64);
    try plan.nvfp4(&b, &codes, &scales, 0x1p-6 * (1 + 0x1p-8), 1, 64);
    try std.testing.expectEqual(@as(?usize, null), ref.firstMismatch(&a, &a));
    try std.testing.expect(ref.firstMismatch(&a, &b) != null);
}

test "MG vision contract: Gate 4 stress fixtures separate fp32 from fp16/bf16 in all three orders" {
    const a = std.testing.allocator;
    for ([_]Profile{ .full, .smoke }) |p| for ([_]Kind{ .patch_proj, .pos_add, .layer_norm, .rms, .attention_windows, .attention_whole }) |k| {
        const sp = spec(k, p);
        var shape = sp.served[0];
        for (sp.served) |x| if (x.k > shape.k) {
            shape = x;
        };
        shape.rows = @min(shape.rows, 4);
        var cs: Case = .{ .rig = .{ .a = a, .r = undefined, .s = undefined }, .arena = .init(a), .ops = undefined, .kind = k, .profile = p };
        defer cs.arena.deinit();
        try cs.prepareStressHost(shape);
        const ca = cs.arena.allocator();
        const want = try ca.alloc(f64, cs.count());
        const mag = try ca.alloc(f64, cs.count());
        const got = try ca.alloc(f64, cs.count());
        try cs.reference(want, mag);
        for ([_]g.Order{ .sequential, .pairwise, .strided }) |o| {
            try cs.simulate(.f32, o, got);
            for (got, want, cs.allow) |gv, wv, av| try std.testing.expect(@abs(gv - wv) <= av);
            for ([_]struct { c.Accum, f64 }{ .{ .f16, sp.sums.f16 }, .{ .bf16, sp.sums.bf16 } }) |pair| {
                if (pair[1] == 0) continue;
                try cs.simulate(pair[0], o, got);
                var worst: f64 = 0;
                for (got, want, cs.allow) |gv, wv, av| worst = @max(worst, if (gv == wv) 0 else if (std.math.isFinite(gv)) @abs(gv - wv) / av else std.math.inf(f64));
                try std.testing.expect(worst >= pair[1]);
            }
        }
    };
}

test {
    _ = ref;
}
