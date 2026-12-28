//! Ling's sparse MLA attention (tf_ling_mla_sparse_attend) against main's kernel before it: the same bytes.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const controls = @import("metal_ling_sparse_controls.zig");

const c = contract.spec;
const g = contract.gates;
const Mutation = controls.Mutation;

/// Main's kernel: four heads a threadgroup, a block of four keys at a time.
const main_text = @embedFile("baselines/ling_mla_sparse_main.metal.txt");
const LAT = 512;
const KEY = 576;
const QD = 192;
const RATIO = 4;
const BUDGET = 512;
const inf = std.math.inf(f32);
const nan = std.math.nan(f32);

const Row = extern struct { slot: u32, pos: u32 };
/// LingCsaArgs in ling/csa_indexer.metal.
const Args = extern struct {
    mla_cache: u64,
    idx_k_cache: u64 = 0,
    idx_raw_k: u64 = 0,
    idx_raw_g: u64 = 0,
    idx_raw_cs: u64 = 0,
    slot_keys: u32,
    max_blocks: u32 = 0,
    rows: u32,
    ratio: u32 = RATIO,
    budget: u32 = BUDGET,
    idx_heads: u32 = 0,
    idx_dim: u32 = 0,
    heads: u32,
    q_stride: u32,
    max_scored_blocks: u32 = 0,
    k_norm_layernorm: u32 = 0,
    weighted_pooling: u32 = 0,
    k_norm_eps: f32 = 0,
    mla_scale: f32,
};
comptime {
    if (@sizeOf(Args) != 96) @compileError("LingCsaArgs launch ABI changed");
}

fn none(_: c.Shape) usize {
    return 0;
}

/// rows, n, k: rows, 512 outputs a head, and the first row's keys; each later row sees one key less.
const spec: c.Spec = .{
    .name = controls.launch,
    .accum = .none,
    .depth = none,
    .out = .f32,
    .replaces = "main's four-head tf_ling_mla_sparse_attend",
    .nan = .{ .stated = "NaN where main's kernel gives NaN, and its bytes everywhere else" },
    .tiles = .{ .{}, .{ .size = 8 * LAT, .step = LAT, .min = LAT }, .{ .size = 2 * RATIO } },
    .served = &.{
        .{ .rows = 8, .n = 64 * LAT, .k = 2303 },
        .{ .rows = 1, .n = 64 * LAT, .k = 2048 },
        .{ .rows = 5, .n = 64 * LAT, .k = 2052 },
        .{ .rows = 2, .n = 64 * LAT, .k = 9001 },
    },
    .sums = .{ .f16 = 0, .bf16 = 0, .why = "held to main's bytes" },
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    mutation: Mutation,
    pipe: mtl.Pipeline,
    main: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    in: [5]rig_.Ref = undefined,
    cache: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    base: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mutation: Mutation) !Probe {
        const text = try controls.apply(a, @import("ling_metal").csa_indexer, mutation);
        defer a.free(text);
        const pipe = try rig_.pipeline(device, text, controls.function);
        errdefer pipe.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .mutation = mutation,
            .pipe = pipe,
            .main = try rig_.pipeline(device, main_text, controls.function),
        };
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.pipe.deinit();
        p.main.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        var s = spec;
        s.name = p.mutation.name();
        return .{ .spec = s, .ctx = p, .vt = &vt, .control = p.mutation.gate() };
    }

    fn fill16(rng: std.Random, out: []u16, most: f32) void {
        for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * most);
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k == 0 or s.n == 0 or s.n % LAT != 0) return false;
        p.rig.reset();
        p.shape = s;
        var arena: std.heap.ArenaAllocator = .init(p.a);
        defer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const heads = s.n / LAT;
        const q = try a.alloc(u16, s.rows * heads * QD);
        fill16(rng, q, 3);
        const qlat = try a.alloc(f32, s.rows * s.n);
        for (qlat) |*v| v.* = rng.float(f32) * 2 - 1;
        // slots of k keys, then as native_state.zig's mlaKeys the rest of the last block, which no sum may take
        const pad = (0 -% s.k) % RATIO;
        const cache = try a.alloc(u16, (s.rows * s.k + pad) * KEY);
        fill16(rng, cache, 3);
        @memset(cache[s.rows * s.k * KEY ..], c.toBf16(nan));
        const rows = try a.alloc(Row, s.rows);
        const top = try a.alloc(u32, s.rows * BUDGET);
        @memset(top, 0xffff_ffff);
        const counts = try a.alloc(u32, s.rows);
        for (rows, counts, 0..) |*r, *n, t| {
            r.* = .{ .slot = @intCast(s.rows - 1 - t), .pos = @intCast(s.k - 1 -| t) };
            n.* = pick(rng, (r.pos + 1) / RATIO, t, top[t * BUDGET ..][0..BUDGET]);
        }
        if (fill == .nonfinite) plant(q, qlat, cache, rows, s);
        p.in = .{
            try p.rig.input(std.mem.sliceAsBytes(q)),
            try p.rig.input(std.mem.sliceAsBytes(qlat)),
            try p.rig.input(std.mem.sliceAsBytes(rows)),
            try p.rig.input(std.mem.sliceAsBytes(top)),
            try p.rig.input(std.mem.sliceAsBytes(counts)),
        };
        p.cache = try p.rig.input(std.mem.sliceAsBytes(cache));
        p.out = try p.rig.output(p.count() * 4);
        p.base = try p.rig.scratch(p.count() * 4);
        return true;
    }

    /// A row's picked blocks, ascending with the first and last: past the budget, and in every other row below it.
    fn pick(rng: std.Random, complete: usize, row: usize, out: []u32) u32 {
        if (complete <= BUDGET and row % 2 == 0) return 0;
        const want = if (complete > BUDGET) BUDGET else complete - @min(complete, row / 2);
        var n: usize = 0;
        for (0..complete) |b| if (n < want and rng.uintLessThan(usize, complete - b) < want - n) {
            out[n] = @intCast(b);
            n += 1;
        };
        if (n > 0) out[n - 1] = @intCast(complete - 1);
        if (n > 1) out[0] = 0;
        return @intCast(n);
    }

    /// Bad scores in four rows' own slots: three at the last key a row sees, one at its first. The others stay finite.
    fn plant(q: []u16, qlat: []f32, cache: []u16, rows: []const Row, s: c.Shape) void {
        const heads = s.n / LAT;
        for (rows[0..@min(4, rows.len)], 0..) |r, t| {
            const first = @as(usize, r.slot) * s.k;
            switch (t) {
                0 => cache[(first + r.pos) * KEY] = c.toBf16(inf), // +inf or -inf by the sign of a head's query
                1 => cache[(first + r.pos) * KEY] = c.toBf16(3e38), // finite, but the scores overflow
                2 => q[(t * heads + 1) * QD + 128] = c.toBf16(nan), // one head's query
                else => cache[first * KEY] = c.toBf16(3e38), // -inf before any finite score
            }
            if (t % 2 == 1) for (0..heads) |h| {
                qlat[(t * heads + h) * LAT] = if (t == 1 and h % 2 == 0) 2 else -2;
            };
        }
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }

    fn launch(p: *Probe, pipe: mtl.Pipeline, group: usize, out: rig_.Ref) !void {
        const heads = p.shape.n / LAT;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(pipe);
        for (p.in, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setBuffer(out.buf, out.off, 5);
        e.setValue(Args{
            .mla_cache = p.cache.buf.gpuAddress() + p.cache.off,
            .slot_keys = @intCast(p.shape.k),
            .rows = @intCast(p.shape.rows),
            .heads = @intCast(heads),
            .q_stride = @intCast(heads * QD),
            .mla_scale = 1.0 / @sqrt(192.0),
        }, 6);
        e.useResource(p.cache.buf, mtl.ResourceUsage.read);
        e.dispatchGroups(mtl.Size.of((heads + group - 1) / group, p.shape.rows, 1), mtl.Size.of(32 * group, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn run(p: *Probe) !void {
        try p.launch(p.pipe, 8, p.out);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        try p.launch(p.main, 4, p.base);
        return p.rig.bytes(p.base, p.count() * 4);
    }

    pub fn reference(_: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0); // the outputs are compared with main's kernel's
        @memset(mag, 0);
    }

    /// Gate 1's stated rule, on rows with an infinite key, a NaN and finite keys whose scores overflow.
    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const len = p.count() * 4;
        const want = std.mem.bytesAsSlice(u32, try p.replaced());
        const got = std.mem.bytesAsSlice(u32, p.rig.bytes(p.out, len));
        const n = p.shape.n;
        var bad: [5]usize = @splat(0);
        for (want, got, 0..) |w, x, i| {
            const wf: f32 = @bitCast(w);
            const xf: f32 = @bitCast(x);
            if (std.math.isNan(wf)) {
                if (!std.math.isNan(xf)) return "a finite value where main's kernel gives NaN";
                bad[@min(i / n, 4)] += 1;
            } else if (w != x) return "bytes differ from main's kernel's where it gives no NaN";
        }
        for (bad[0..4]) |b| if (b == 0) return "a planted row gives no NaN: no proof";
        if (bad[1] == n) return "every head of the overflow row gives NaN: no -inf score among them";
        return if (bad[4] != 0) "a row without planted values gives NaN" else null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for (std.enums.values(Mutation)) |m| {
            if (only) |needle| if (std.mem.indexOf(u8, m.name(), needle) == null) continue;
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.* = try Probe.init(s.a, s.device, s.queue, m);
            errdefer p.deinit();
            try contract.register(s.a, &s.probes, &kernels, p, p.kernel());
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
