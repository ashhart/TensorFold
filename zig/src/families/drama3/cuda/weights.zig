//! Drama 3's checkpoint on the device: bf16 projections, FP8 experts repacked or NVFP4 as stored, a cut lm_head.
const std = @import("std");
const staging = @import("stager.zig");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("../config.zig");
const shards = @import("../shards.zig");
const quant = @import("../metal/quant_format.zig");
const weight_names = @import("../weight_names.zig");

const Shards = shards.Shards;
const fp8 = core.quant.fp8;

pub const Gdn = weight_names.Gdn;
pub const Attn = weight_names.Attn;
pub const TowerLayer = weight_names.TowerLayer;

pub const dense_fp8 = @import("dense_fp8.zig");
pub const DenseFp8Mode = dense_fp8.DenseFp8Mode;
pub const encodeE4m3 = dense_fp8.encodeE4m3;
pub const denseFp8FromEnv = dense_fp8.denseFp8FromEnv;

pub const Layer = struct {
    full: bool,
    in_norm: u64,
    post_norm: u64,
    gdn: Gdn = undefined,
    attn: Attn = undefined,
    moe_in: u64, // [1288, 2048]
    shared_down: u64, // [2048, 512]
    experts: cuda.experts.Layer,
    slots: u64, // int32 [256]: an original expert id's held slot, -1 if not held; 0 when every expert is held
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DeviceBuffer),
    embed: u64, // [vocab, 2048]
    cb_emb: u64, // [10 * 4096, 2048]
    final_norm: u64,
    cand_head: u64, // [4097, 2048]
    cand_ids: u64, // int32 [4097]
    n_cand: usize,
    layers: [cfg.layers]Layer,
    tower: [cfg.tower_layers]TowerLayer,
    heads: [cfg.codebooks - 1]u64, // [4096, 2048]
    nvfp4_layers: usize, // layers whose routed experts are NVFP4 (the engine loads their kernels)
    compact_layers: usize, // layers whose router masks to held experts (a pruned checkpoint)
    dense_fp8: DenseFp8Mode,
    dense_fp8_projs: usize,
    scale_map: std.AutoHashMapUnmanaged(u64, u64),
    bytes: usize,

    pub fn scaleOf(w: *const Weights, ptr: u64) u64 {
        return w.scale_map.get(ptr) orelse 0;
    }

    pub fn deinit(w: *Weights) void {
        for (w.bufs.items) |*b| b.free();
        w.bufs.deinit(w.gpa);
        w.scale_map.deinit(w.gpa);
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    sh: *const Shards,
    w: *Weights,
    stager: *staging.Stager,
    threads: usize = 16,
    quantize_fp8: bool = false,
    scratch: dense_fp8.Scratch = .{},

    fn deinitScratch(l: *Loader) void {
        l.scratch.deinit(l.gpa);
    }

    fn ensureQuantScratch(l: *Loader, elems: usize) !void {
        try l.scratch.ensureQuant(l.gpa, elems);
    }

    fn ensureBfScratch(l: *Loader, bytes: usize) !void {
        try l.scratch.ensureBf(l.gpa, bytes);
    }

    fn uploadQuantized(l: *Loader, bf16_bytes: []const u8, n: usize, k: usize) !u64 {
        const elems = n * k;
        try l.ensureQuantScratch(elems);
        const q = l.scratch.q[0..elems];
        const s = l.scratch.s[0 .. elems / 128];
        try dense_fp8.quantizeBf16RowsFp8(bf16_bytes, n, k, q, s, l.threads);
        const qb = try l.alloc(q.len);
        try qb.upload(0, q);
        const sb = try l.alloc(s.len * @sizeOf(f32));
        try sb.upload(0, std.mem.sliceAsBytes(s));
        try l.w.scale_map.put(l.gpa, qb.ptr, sb.ptr);
        l.w.dense_fp8_projs += 1;
        return qb.ptr;
    }

    fn alloc(l: *Loader, bytes: usize) !cuda.DeviceBuffer {
        var b = try cuda.DeviceBuffer.alloc(l.d, bytes);
        errdefer b.free();
        try l.w.bufs.append(l.gpa, b);
        l.w.bytes += bytes;
        return b;
    }

    fn expect(t: core.safetensors.Tensor, dtype: core.safetensors.DType, shape: []const usize, name: []const u8) !void {
        if (!t.is(dtype, shape)) {
            std.log.err("drama3: {s} is {s} {any}, expected {s} {any}", .{ name, @tagName(t.dtype), t.shape[0..t.rank], @tagName(dtype), shape });
            return error.BadTensor;
        }
    }

    /// One bf16 tensor on the device (or group-128 FP8 when enabled for 2D linears).
    pub fn one(l: *Loader, name: []const u8, shape: []const usize) !u64 {
        const t = try l.sh.get(name);
        try expect(t, .bf16, shape, name);
        if (l.quantize_fp8 and shape.len == 2 and shape[1] % 128 == 0 and !std.mem.endsWith(u8, name, "embedding.weight")) {
            const ptr = try l.uploadQuantized(t.bytes, shape[0], shape[1]);
            l.sh.release(name);
            return ptr;
        }
        const b = try l.alloc(t.bytes.len);
        try l.stager.put(b.ptr, t.bytes);
        l.sh.release(name);
        return b.ptr;
    }

    /// bf16 [rows_i, K] tensors stacked by rows into one [rows_total, K] matrix (or group-128 FP8 when enabled).
    pub fn stack(l: *Loader, parts: []const []const u8, rows: []const usize, k: usize, total_rows: usize) !u64 {
        if (l.quantize_fp8 and k % 128 == 0 and !std.mem.endsWith(u8, parts[0], "shared_expert.gate_proj.weight")) {
            const total_bytes = total_rows * k * 2;
            try l.ensureBfScratch(total_bytes);
            const buf = l.scratch.bf[0..total_bytes];
            @memset(buf, 0);
            var at: usize = 0;
            for (parts, rows) |name, r| {
                const t = try l.sh.get(name);
                try expect(t, .bf16, &.{ r, k }, name);
                @memcpy(buf[at * k * 2 ..][0 .. r * k * 2], t.bytes);
                l.sh.release(name);
                at += r;
            }
            return l.uploadQuantized(buf, total_rows, k);
        }
        const b = try l.alloc(total_rows * k * 2);
        try l.stager.zero(b.ptr, b.len);
        var at: usize = 0;
        for (parts, rows) |name, r| {
            const t = try l.sh.get(name);
            try expect(t, .bf16, &.{ r, k }, name);
            try l.stager.put(b.ptr + at * k * 2, t.bytes);
            l.sh.release(name);
            at += r;
        }
        return b.ptr;
    }

    fn upload(l: *Loader, comptime T: type, data: []const T) !u64 {
        const b = try l.alloc(data.len * @sizeOf(T));
        try b.upload(0, std.mem.sliceAsBytes(data));
        return b.ptr;
    }

    /// A layer's held NVFP4 experts on the device as stored (packed, never widened), with its slot table if compact.
    fn nvfp4Experts(l: *Loader, li: usize, held: *const quant.Held, threads: usize) !void {
        const ids = held.ids[li][0..held.counts[li]];
        var stage = try stageNvfp4(l.gpa, l.sh, li, ids, threads);
        defer stage.deinit(l.gpa);
        const L = &l.w.layers[li];
        L.experts = .{ .format = .nvfp4, .up = try l.upload(u32, stage.up), .down = try l.upload(u32, stage.down), .up_scale = try l.upload(f32, stage.up_scale), .down_scale = try l.upload(f32, stage.down_scale), .width = cfg.expert_width, .dims = cfg.hidden, .experts = ids.len };
        L.slots = if (compactSlots(held, li)) |slots| try l.upload(i32, &slots) else 0;
        if (L.slots != 0) l.w.compact_layers += 1;
    }
};

/// A pruned layer's router slot table; null when every expert is held and the original router serves it.
pub fn compactSlots(held: *const quant.Held, li: usize) ?[cfg.experts]i32 {
    return if (held.counts[li] == cfg.experts) null else held.slots(li);
}

/// NVFP4 when a layer's first held gate is packed bytes; a compact map over FP8 experts is refused.
pub fn nvfp4Layer(sh: *const Shards, li: usize, held: *const quant.Held) !bool {
    var nb: [160]u8 = undefined;
    const t = try sh.get(weight_names.expert(&nb, li, held.ids[li][0], "gate_proj", ""));
    if (t.dtype == .u8) return true;
    return if (held.counts[li] == cfg.experts) false else error.CompactFp8Experts;
}

/// One layer's held NVFP4 experts in slot order as nvfp4_experts.cu reads them; slot i is the map's i-th id.
pub const Nvfp4Stage = struct {
    up: []u32, // [held][512/32][2048/32][gate, up][144]
    down: []u32, // [held][2048/32][512/32][1][144]
    up_scale: []f32, // [held][gate, up] global scales
    down_scale: []f32, // [held]

    fn init(gpa: std.mem.Allocator, held: usize) !Nvfp4Stage {
        const E = cuda.experts.Nvfp4Experts;
        const up = try gpa.alloc(u32, E.bytes(held, cfg.expert_width, cfg.hidden, 2) / 4);
        errdefer gpa.free(up);
        const down = try gpa.alloc(u32, E.bytes(held, cfg.hidden, cfg.expert_width, 1) / 4);
        errdefer gpa.free(down);
        const up_scale = try gpa.alloc(f32, held * 2);
        errdefer gpa.free(up_scale);
        return .{ .up = up, .down = down, .up_scale = up_scale, .down_scale = try gpa.alloc(f32, held) };
    }

    pub fn deinit(s: *Nvfp4Stage, gpa: std.mem.Allocator) void {
        gpa.free(s.up);
        gpa.free(s.down);
        gpa.free(s.up_scale);
        gpa.free(s.down_scale);
    }
};

/// Packs a layer's held NVFP4 experts (`ids`: the map's ascending original ids) on `threads` workers.
pub fn stageNvfp4(gpa: std.mem.Allocator, sh: *const Shards, li: usize, ids: []const u8, threads: usize) !Nvfp4Stage {
    var out = try Nvfp4Stage.init(gpa, ids.len);
    errdefer out.deinit(gpa);
    const n = @max(1, @min(threads, 64, ids.len));
    const jobs = try gpa.alloc(Nvfp4Job, n);
    defer gpa.free(jobs);
    const workers = try gpa.alloc(std.Thread, n);
    defer gpa.free(workers);
    var spawned: usize = 0;
    defer for (workers[0..spawned]) |t| t.join();
    for (jobs, workers, 0..) |*j, *t, i| {
        j.* = .{ .sh = sh, .layer = li, .ids = ids, .first = i, .stride = n, .out = &out };
        t.* = try std.Thread.spawn(.{}, Nvfp4Job.run, .{j});
        spawned += 1;
    }
    for (workers[0..spawned]) |t| t.join();
    spawned = 0;
    for (jobs) |j| if (j.err) |e| return e;
    return out;
}

const Nvfp4Job = struct {
    sh: *const Shards,
    layer: usize,
    ids: []const u8,
    first: usize,
    stride: usize,
    out: *const Nvfp4Stage,
    err: ?anyerror = null,

    const projections = weight_names.projections;
    const Part = struct { codes: []const u8, scales: []const u8, global: f32 };

    fn run(j: *Nvfp4Job) void {
        j.work() catch |e| {
            j.err = e;
        };
    }

    fn work(j: *Nvfp4Job) !void {
        const E = cuda.experts.Nvfp4Experts;
        const n = cfg.expert_width;
        const k = cfg.hidden;
        const per_up = E.bytes(1, n, k, 2) / 4;
        const per_down = E.bytes(1, k, n, 1) / 4;
        var slot = j.first;
        while (slot < j.ids.len) : (slot += j.stride) {
            const e = j.ids[slot];
            const g = try j.part(e, 0, n, k);
            const u = try j.part(e, 1, n, k);
            const d = try j.part(e, 2, k, n);
            E.packGateUp(j.out.up[slot * per_up ..][0..per_up], .{ g.codes, g.scales }, .{ u.codes, u.scales }, n, k);
            E.packOne(j.out.down[slot * per_down ..][0..per_down], d.codes, d.scales, k, n);
            j.out.up_scale[2 * slot] = g.global;
            j.out.up_scale[2 * slot + 1] = u.global;
            j.out.down_scale[slot] = d.global;
            var nb: [160]u8 = undefined;
            for (projections) |p| for ([_][]const u8{ "", "_scale", "_scale_2" }) |suffix|
                j.sh.release(weight_names.expert(&nb, j.layer, e, p, suffix));
        }
    }

    /// Projection `p` of expert `e` ([rows, cols] as stored), checked by the Metal loader's quant_format.nvfp4.
    fn part(j: *const Nvfp4Job, e: u8, p: usize, rows: usize, cols: usize) !Part {
        var nb: [3][160]u8 = undefined;
        const w = try j.sh.get(weight_names.expert(&nb[0], j.layer, e, projections[p], ""));
        const s = try j.sh.get(weight_names.expert(&nb[1], j.layer, e, projections[p], "_scale"));
        const g = try j.sh.get(weight_names.expert(&nb[2], j.layer, e, projections[p], "_scale_2"));
        try quant.nvfp4(w, s, g, rows, cols);
        return .{ .codes = w.bytes, .scales = s.bytes, .global = @bitCast(std.mem.readInt(u32, g.bytes[0..4], .little)) };
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, f, args) catch unreachable;
}

/// An expert projection's e4m3 codes by the shared block-FP8 reader; a refused one stays Drama's BadExpert.
fn codes(sh: *const Shards, module: []const u8, n: usize, k: usize, why: ?*core.modelopt.Why) ![]const u8 {
    const t = fp8.weight(sh, module, n, k, why) catch |e| return if (e == error.UnexpectedTensor) error.BadExpert else e;
    return t.bytes;
}

/// Its f32 weight_scale_inv blocks copied into `out` bit for bit; a refused one stays Drama's BadExpertScale.
fn scalesInto(sh: *const Shards, module: []const u8, n: usize, k: usize, out: []f32, why: ?*core.modelopt.Why) !void {
    const t = fp8.scales(sh, module, n, k, .f32, why) catch |e| return if (e == error.UnexpectedTensor) error.BadExpertScale else e;
    fp8.widen(t, out, false) catch return error.BadExpertScale;
}

const PackJob = struct {
    sh: *const Shards,
    layer: usize,
    first: usize,
    stride: usize,
    up: []u32, // [E][512*2048*2/4]
    down: []u32, // [E][2048*512/4]
    up_scale: []f32, // [E][2][4][16]
    down_scale: []f32, // [E][16][4]
    err: ?anyerror = null,

    fn run(j: *PackJob) void {
        j.work() catch |e| {
            j.err = e;
        };
    }

    fn work(j: *PackJob) !void {
        const gpa = std.heap.c_allocator;
        const n = cfg.expert_width;
        const k = cfg.hidden;
        var e = j.first;
        while (e < cfg.experts) : (e += j.stride) {
            var mb: [3][160]u8 = undefined;
            var mods: [3][]const u8 = undefined;
            for (&mods, &mb, weight_names.projections) |*m, *b, p| m.* = weight_names.expertModule(b, j.layer, e, p);
            const g = try codes(j.sh, mods[0], n, k, null);
            const u = try codes(j.sh, mods[1], n, k, null);
            const dn = try codes(j.sh, mods[2], k, n, null);
            const per_up = n * k * 2 / 4;
            try cuda.experts.Fp8Experts.packGateUp(gpa, j.up[e * per_up ..][0..per_up], g, u, n, k);
            const per_down = k * n / 4;
            cuda.experts.Fp8Experts.packOne(j.down[e * per_down ..][0..per_down], dn, k, n);
            const per_us = 2 * (n / 128) * (k / 128);
            const us = j.up_scale[e * per_us ..][0..per_us];
            try scalesInto(j.sh, mods[0], n, k, us[0 .. per_us / 2], null);
            try scalesInto(j.sh, mods[1], n, k, us[per_us / 2 ..], null);
            const per_ds = (k / 128) * (n / 128);
            try scalesInto(j.sh, mods[2], k, n, j.down_scale[e * per_ds ..][0..per_ds], null);
            for (weight_names.projections) |p| {
                var nb2: [160]u8 = undefined;
                j.sh.release(weight_names.expert(&nb2, j.layer, e, p, ""));
            }
        }
    }
};

pub const LoadOptions = struct { threads: usize = 16, log: bool = true };

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: cfg.Config, opt: LoadOptions) !*Weights {
    var sh = try Shards.open(gpa, io, dir);
    defer sh.close(io);
    // a malformed, unordered or mismatched expert map fails here, before any device memory
    const held = try quant.heldMetadata(sh.metadata);
    try quant.checkStored(&held, sh.map);
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();
    var stager = staging.Stager.init(gpa, d, stream);
    defer stager.deinit();
    for (sh.files) |*file| try stager.addFile(file.path, file.map.memory);
    const w = try gpa.create(Weights);
    errdefer gpa.destroy(w);
    w.* = undefined;
    w.gpa = gpa;
    w.bufs = .empty;
    w.bytes = 0;
    const dense_mode = try denseFp8FromEnv();
    w.nvfp4_layers = 0;
    w.compact_layers = 0;
    w.dense_fp8 = dense_mode;
    w.dense_fp8_projs = 0;
    w.scale_map = .empty;
    errdefer w.deinit();
    errdefer stream.synchronize() catch {};
    var l: Loader = .{ .gpa = gpa, .d = d, .sh = &sh, .w = w, .stager = &stager, .threads = opt.threads };
    defer l.deinitScratch();
    const H = cfg.hidden;

    const t0 = try weight_names.top(&l);
    w.embed = t0.embed;
    w.cb_emb = t0.cb_emb;
    w.final_norm = t0.final_norm;
    // lm_head's candidate rows: eos, then the semantic band (sorted ids, as the sampler's candidate list)
    {
        const t = try sh.get(weight_names.lm_head);
        try Loader.expect(t, .bf16, &.{ cfg.vocab, H }, weight_names.lm_head);
        const ids = try shards.candidateIds(gpa, c);
        defer gpa.free(ids);
        const n = ids.len;
        w.n_cand = n;
        const rows = try gpa.alloc(u8, n * H * 2);
        defer gpa.free(rows);
        for (ids, 0..) |id, r| @memcpy(rows[r * H * 2 ..][0 .. H * 2], t.bytes[@as(usize, @intCast(id)) * H * 2 ..][0 .. H * 2]);
        const hb = try l.alloc(rows.len);
        try hb.upload(0, rows);
        w.cand_head = hb.ptr;
        const ib = try l.alloc(n * 4);
        try ib.upload(0, std.mem.sliceAsBytes(ids));
        w.cand_ids = ib.ptr;
        sh.release(weight_names.lm_head);
    }

    // routed experts: host staging for one layer, packed by `threads` workers
    const n_up = cfg.experts * cfg.expert_width * H * 2 / 4;
    const n_down = cfg.experts * H * cfg.expert_width / 4;
    const n_us = cfg.experts * 2 * (cfg.expert_width / 128) * (H / 128);
    const n_ds = cfg.experts * (H / 128) * (cfg.expert_width / 128);
    const up_h = try gpa.alloc(u32, n_up);
    defer gpa.free(up_h);
    const down_h = try gpa.alloc(u32, n_down);
    defer gpa.free(down_h);
    const us_h = try gpa.alloc(f32, n_us);
    defer gpa.free(us_h);
    const ds_h = try gpa.alloc(f32, n_ds);
    defer gpa.free(ds_h);
    const nthreads = @max(1, @min(opt.threads, 64));
    const jobs = try gpa.alloc(PackJob, nthreads);
    defer gpa.free(jobs);
    const threads = try gpa.alloc(std.Thread, nthreads);
    defer gpa.free(threads);

    for (0..cfg.layers) |li| {
        const L = &w.layers[li];
        L.full = c.full_attention[li];
        l.quantize_fp8 = (dense_mode == .all);
        weight_names.setDense(L, try weight_names.dense(&l, li, L.full));
        l.quantize_fp8 = false;
        L.slots = 0;
        if (try nvfp4Layer(&sh, li, &held)) {
            try l.nvfp4Experts(li, &held, opt.threads);
            w.nvfp4_layers += 1;
            continue;
        }
        // experts
        for (jobs, 0..) |*j, ti| j.* = .{ .sh = &sh, .layer = li, .first = ti, .stride = nthreads, .up = up_h, .down = down_h, .up_scale = us_h, .down_scale = ds_h };
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |t| t.join();
        for (jobs, 0..) |*j, ti| {
            threads[ti] = try std.Thread.spawn(.{}, PackJob.run, .{j});
            spawned += 1;
        }
        for (threads[0..spawned]) |t| t.join();
        spawned = 0;
        for (jobs) |j| if (j.err) |e| return e;
        const ub = try l.alloc(n_up * 4);
        try ub.upload(0, std.mem.sliceAsBytes(up_h));
        const db = try l.alloc(n_down * 4);
        try db.upload(0, std.mem.sliceAsBytes(down_h));
        const usb = try l.alloc(n_us * 4);
        try usb.upload(0, std.mem.sliceAsBytes(us_h));
        const dsb = try l.alloc(n_ds * 4);
        try dsb.upload(0, std.mem.sliceAsBytes(ds_h));
        L.experts = .{ .format = .fp8g, .up = ub.ptr, .down = db.ptr, .up_scale = usb.ptr, .down_scale = dsb.ptr, .width = cfg.expert_width, .dims = H, .experts = cfg.experts };
        if (opt.log and (li % 8 == 7 or li == cfg.layers - 1)) std.log.info("drama3: backbone layer {d} loaded ({d:.1} GB on the device)", .{ li, @as(f64, @floatFromInt(w.bytes)) / 1e9 });
    }

    // the tower: 4 shared layers, then 9 residual ones; 9 codebook heads
    l.quantize_fp8 = (dense_mode != .off);
    for (0..cfg.tower_layers) |ti| w.tower[ti] = try weight_names.tower(&l, ti);
    l.quantize_fp8 = false;
    for (0..cfg.codebooks - 1) |hi| w.heads[hi] = try weight_names.head(&l, hi);
    try stager.finish();
    if (opt.log) {
        std.log.info("drama3: weights on the device: {d:.2} GB (dense_fp8={s}, projs={d})", .{ @as(f64, @floatFromInt(w.bytes)) / 1e9, @tagName(dense_mode), w.dense_fp8_projs });
        std.log.info("drama3: routed experts held {d} of {d}; routed experts NVFP4 in {d} of {d} layers; compact routers in {d} of {d} layers", .{ held.total(), cfg.layers * cfg.experts, w.nvfp4_layers, cfg.layers, w.compact_layers, cfg.layers });
    }
    return w;
}

test "drama experts: block-FP8 experts pack through the shared reader, f32 scales bit for bit, Drama's refusals kept" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const n = cfg.expert_width;
    const k = cfg.hidden;
    const sb = (n / 128) * (k / 128);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var prng = std.Random.DefaultPrng.init(0xd3a3);
    const pre = "model.language_model.layers.0.mlp.experts.1.";
    const projs = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };
    var codes_: [3][]u8 = undefined;
    var inv: [3][sb]u32 = undefined;
    var entries: [6]core.checkpoint_fixture.Entry = undefined;
    var names: [6][96]u8 = undefined;
    for (0..3) |p| {
        codes_[p] = try a.alloc(u8, n * k);
        prng.random().bytes(codes_[p]);
        prng.random().bytes(std.mem.sliceAsBytes(&inv[p]));
        const shape: []const usize = if (p == 2) &.{ k, n } else &.{ n, k };
        const blocks: []const usize = if (p == 2) &.{ k / 128, n / 128 } else &.{ n / 128, k / 128 };
        entries[2 * p] = .{ .name = fmt(&names[2 * p], pre ++ "{s}.weight", .{projs[p]}), .dtype = "F8_E4M3", .shape = shape, .bytes = codes_[p] };
        entries[2 * p + 1] = .{ .name = fmt(&names[2 * p + 1], pre ++ "{s}.weight_scale_inv", .{projs[p]}), .dtype = "F32", .shape = blocks, .bytes = std.mem.sliceAsBytes(&inv[p]) };
    }
    defer for (codes_) |c| a.free(c);
    inv[1][5] = 0x7f800123; // a NaN with a payload: Drama copies scales as stored, no finiteness rule
    try core.checkpoint_fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"weight_map\":{");
    for (entries, 0..) |e, i| try index.print(a, "{s}\"{s}\":\"model.safetensors\"", .{ if (i > 0) "," else "", e.name });
    try index.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    const cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(cwd);
    const dir = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer a.free(dir);
    var sh = try Shards.open(a, io, dir);
    defer sh.close(io);
    const per_up = n * k * 2 / 4;
    const per_down = k * n / 4;
    const up = try a.alloc(u32, 2 * per_up);
    defer a.free(up);
    const down = try a.alloc(u32, 2 * per_down);
    defer a.free(down);
    var up_scale: [2 * 2 * sb]f32 = undefined;
    var down_scale: [2 * sb]f32 = undefined;
    var job: PackJob = .{ .sh = &sh, .layer = 0, .first = 1, .stride = cfg.experts, .up = up, .down = down, .up_scale = &up_scale, .down_scale = &down_scale };
    try job.work();
    const want_up = try a.alloc(u32, per_up);
    defer a.free(want_up);
    try cuda.experts.Fp8Experts.packGateUp(a, want_up, codes_[0], codes_[1], n, k);
    try std.testing.expectEqualSlices(u32, want_up, up[per_up..]);
    const want_down = try a.alloc(u32, per_down);
    defer a.free(want_down);
    cuda.experts.Fp8Experts.packOne(want_down, codes_[2], k, n);
    try std.testing.expectEqualSlices(u32, want_down, down[per_down..]);
    try std.testing.expectEqualSlices(u32, &(inv[0] ++ inv[1]), @ptrCast(up_scale[2 * sb ..]));
    try std.testing.expectEqualSlices(u32, &inv[2], @ptrCast(down_scale[sb..]));
    // a weight or scale of the wrong shape keeps Drama's own error, the reason named by tensor
    var why: core.modelopt.Why = .{};
    try std.testing.expectError(error.BadExpert, codes(&sh, pre ++ "down_proj", n, k, &why));
    try std.testing.expectEqualStrings(pre ++ "down_proj.weight: f8_e4m3 { 2048, 512 }, expected f8_e4m3 { 512, 2048 }", why.text());
    try std.testing.expectError(error.BadExpertScale, scalesInto(&sh, pre ++ "down_proj", n, k, down_scale[0..sb], &why));
    try std.testing.expectEqualStrings(pre ++ "down_proj.weight_scale_inv: f32 { 16, 4 }, expected f32 { 4, 16 }", why.text());
}

test {
    _ = dense_fp8;
}
