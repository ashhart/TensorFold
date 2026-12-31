//! Muse Glimmer 1.5's ModelOpt NVFP4 text checkpoint on one HIP device: lossless W4A16 WMMA records, f32 norms.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");

const Proj = ops.Proj;
const wmma = hip.nvfp4_wmma;
const bfr = core.bf16_round;
const Checkpoint = core.checkpoint.Checkpoint;
const Span = Checkpoint.Span;
const ReadJob = Checkpoint.ReadJob;

const read_threads: usize = 8;

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1 + w
    post_attn_norm: u64,
    pre_ffn_norm: u64,
    post_ffn_norm: u64,
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: usize = 0,
    /// The embedding stays as stored: the gather reads one row's codes and scales.
    embed: ops.Table = undefined,
    head: Proj = undefined,
    /// f32 [hidden] = norm.weight: plain final RMSNorm; output_multiplier applies after FP32 lm_head.
    final_norm: u64 = 0,
    /// f32 [64]: RoPE inverse frequencies of the sliding layers, as transformers computes them.
    inv: u64 = 0,
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn upload(w: *Weights, r: *const hip.Runtime, bytes: []const u8) !u64 {
        try w.buffers.ensureUnusedCapacity(w.gpa, 1);
        const b = try hip.DeviceBuffer.fromHost(r, bytes);
        return w.keepAssumeCapacity(b);
    }

    fn keepAssumeCapacity(w: *Weights, b: hip.DeviceBuffer) u64 {
        w.buffers.appendAssumeCapacity(b);
        w.bytes += b.len;
        return b.base();
    }
};

const Staging = struct {
    hosts: [2]hip.HostStage,
    done: [2]hip.Event,

    fn init(gpa: std.mem.Allocator, r: *const hip.Runtime, slot_bytes: usize) !Staging {
        var h0 = try hip.HostStage.alloc(gpa, r, slot_bytes);
        errdefer h0.deinit(gpa);
        var h1 = try hip.HostStage.alloc(gpa, r, slot_bytes);
        errdefer h1.deinit(gpa);
        var d0 = try hip.Event.init(r, false);
        errdefer d0.deinit();
        const d1 = try hip.Event.init(r, false);
        return .{ .hosts = .{ h0, h1 }, .done = .{ d0, d1 } };
    }

    fn deinit(s: *Staging, gpa: std.mem.Allocator, stream: hip.Stream) void {
        stream.synchronize() catch {};
        s.done[1].deinit();
        s.done[0].deinit();
        s.hosts[1].deinit(gpa);
        s.hosts[0].deinit(gpa);
    }
};

/// RoPE inverse frequencies 1 / theta^(2i / 128) in f32, as transformers' default rope computes them.
pub fn inverseFrequencies(theta: f64) [ops.head_dim / 2]f32 {
    var out: [ops.head_dim / 2]f32 = undefined;
    const base: f32 = @floatCast(theta);
    for (&out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(ops.head_dim));
        v.* = 1.0 / std.math.pow(f32, base, e);
    }
    return out;
}

const ProjSpan = struct { codes: Span, scales: Span, global: Span, n: usize, k: usize };

const LayerPlan = struct { norms: [4]Span, projs: [8]ProjSpan };

const LayerSlotLayout = struct {
    norm_bf16_off: [4]usize,
    norm_f32_off: usize,
    codes_off: [8]usize,
    scales_off: [8]usize,
    global_off: [8]usize,
    total_bytes: usize,
    max_proj_stage_bytes: usize,

    fn compute() LayerSlotLayout {
        const a = std.mem.alignForward;
        var out: LayerSlotLayout = undefined;
        var off: usize = 0;
        for (0..4) |j| {
            out.norm_bf16_off[j] = off;
            off = a(usize, off + c.hidden * 2, 256);
        }
        out.norm_f32_off = off;
        off = a(usize, off + 4 * c.hidden * 4, 256);
        const shapes = [8][2]usize{
            .{ c.q_width, c.hidden },
            .{ c.kv_width, c.hidden },
            .{ c.kv_width, c.hidden },
            .{ c.q_width, c.hidden },
            .{ c.hidden, c.q_width },
            .{ c.intermediate, c.hidden },
            .{ c.intermediate, c.hidden },
            .{ c.hidden, c.intermediate },
        };
        var max_stage: usize = 0;
        for (shapes, 0..) |sh, j| {
            const c_len = sh[0] * (sh[1] / 2);
            const s_len = sh[0] * (sh[1] / 16);
            out.codes_off[j] = off;
            off = a(usize, off + c_len, 256);
            out.scales_off[j] = off;
            off = a(usize, off + s_len, 256);
            out.global_off[j] = off;
            off = a(usize, off + 4, 256);
            const stage_need = a(usize, c_len, 256) + s_len;
            max_stage = @max(max_stage, stage_need);
        }
        out.total_bytes = off;
        out.max_proj_stage_bytes = max_stage;
        return out;
    }
};

fn expectProj(ck: *Checkpoint, name: []const u8, n: usize, k: usize) !ProjSpan {
    if (!wmma.fits(n, k)) return error.UnexpectedMuseGlimmerShape;
    var buf: [192]u8 = undefined;
    const codes = try ck.expectSpan(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ n, k / 2 });
    const scales = try ck.expectSpan(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ n, k / 16 });
    const gname = try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name});
    const gmeta = ck.meta(gname) orelse return error.MissingTensor;
    if (gmeta.dtype != .f32 or gmeta.len != 4) return error.UnexpectedMuseGlimmerTensor;
    const global = try ck.expectSpan(gname, .f32, gmeta.shape[0..gmeta.rank]);
    return .{ .codes = codes, .scales = scales, .global = global, .n = n, .k = k };
}

fn readScalar(ck: *const Checkpoint, sp: Span) !f32 {
    var raw: [4]u8 = undefined;
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = &raw }}, 1);
    const v: f32 = @bitCast(std.mem.readInt(u32, &raw, .little));
    if (!std.math.isFinite(v) or v <= 0) return error.UnexpectedMuseGlimmerTensor;
    return v;
}

fn checkNoE4m3Nan(bytes: []const u8) !void {
    const V = 32;
    const mask: @Vector(V, u8) = @splat(0x7f);
    var i: usize = 0;
    while (i + V <= bytes.len) : (i += V) {
        const v: @Vector(V, u8) = bytes[i..][0..V].*;
        if (@reduce(.Or, (v & mask) == mask)) return error.UnexpectedMuseGlimmerTensor;
    }
    while (i < bytes.len) : (i += 1) {
        if ((bytes[i] & 0x7f) == 0x7f) return error.UnexpectedMuseGlimmerTensor;
    }
}

/// Streams `sp` from disk into `dev_dst` using double-buffered host staging with multi-threaded pread.
fn streamSpanToDevice(
    r: *const hip.Runtime,
    stream: hip.Stream,
    ck: *const Checkpoint,
    sp: Span,
    dev_dst: u64,
    hosts: *[2]hip.HostStage,
    done: *[2]hip.Event,
    busy: *[2]bool,
    check_e4m3_nan: bool,
) !void {
    const chunk_cap = hosts[0].bytes.len;
    var off: usize = 0;
    var slot: usize = 0;
    while (off < sp.len) : (slot ^= 1) {
        const n = @min(chunk_cap, sp.len - off);
        if (busy[slot]) {
            try done[slot].synchronize();
            busy[slot] = false;
        }
        try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + off, .dest = hosts[slot].bytes[0..n] }}, read_threads);
        if (check_e4m3_nan) try checkNoE4m3Nan(hosts[slot].bytes[0..n]);
        try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_dst + off), hosts[slot].bytes.ptr, n, stream.handle));
        try done[slot].record(stream);
        busy[slot] = true;
        off += n;
    }
}

fn readLayerInto(ck: *const Checkpoint, plan: *const LayerPlan, layout: LayerSlotLayout, dst: []u8) !void {
    var jobs: [4 + 8 * 3]ReadJob = undefined;
    var n: usize = 0;
    for (plan.norms, 0..) |sp, j| {
        jobs[n] = .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[layout.norm_bf16_off[j]..][0..sp.len] };
        n += 1;
    }
    for (plan.projs, 0..) |p, j| {
        jobs[n] = .{ .file_idx = p.codes.file_idx, .offset = p.codes.offset, .dest = dst[layout.codes_off[j]..][0..p.codes.len] };
        n += 1;
        jobs[n] = .{ .file_idx = p.scales.file_idx, .offset = p.scales.offset, .dest = dst[layout.scales_off[j]..][0..p.scales.len] };
        n += 1;
        jobs[n] = .{ .file_idx = p.global.file_idx, .offset = p.global.offset, .dest = dst[layout.global_off[j]..][0..4] };
        n += 1;
    }
    try ck.readParallel(jobs[0..n], read_threads);
}

const BgRead = struct {
    ck: *const Checkpoint,
    plan: *const LayerPlan,
    layout: LayerSlotLayout,
    dst: []u8,
    err: ?anyerror = null,

    fn run(self: *BgRead) void {
        readLayerInto(self.ck, self.plan, self.layout, self.dst) catch |e| {
            self.err = e;
        };
    }
};

fn enqueueLayerNorms(w: *Weights, r: *const hip.Runtime, stream: hip.Stream, src: [*]const u8) !u64 {
    try w.buffers.ensureUnusedCapacity(w.gpa, 1);
    var norm_buf = try hip.DeviceBuffer.alloc(r, 4 * c.hidden * @sizeOf(f32));
    errdefer norm_buf.free();
    try hip.runtime.check(r.api.hipMemcpyHtoDAsync(norm_buf.ptr, src, 4 * c.hidden * @sizeOf(f32), stream.handle));
    return w.keepAssumeCapacity(norm_buf);
}

fn enqueueProj(
    w: *Weights,
    r: *const hip.Runtime,
    stream: hip.Stream,
    kernels: *const wmma.Kernels,
    dev_stage: u64,
    host_codes: [*]const u8,
    host_scales: [*]const u8,
    host_global: *const [4]u8,
    p: ProjSpan,
) !Proj {
    const global: f32 = @bitCast(std.mem.readInt(u32, host_global, .little));
    if (!std.math.isFinite(global) or global <= 0) return error.UnexpectedMuseGlimmerTensor;
    const scales_dev_off = std.mem.alignForward(usize, p.codes.len, 256);
    const dev_codes = dev_stage;
    const dev_scales = dev_stage + scales_dev_off;
    try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_codes), host_codes, p.codes.len, stream.handle));
    try hip.runtime.check(r.api.hipMemcpyHtoDAsync(@ptrFromInt(dev_scales), host_scales, p.scales.len, stream.handle));
    try w.buffers.ensureUnusedCapacity(w.gpa, 1);
    var pack = try hip.DeviceBuffer.alloc(r, wmma.packBytes(p.n, p.k));
    errdefer pack.free();
    try kernels.pack(r, dev_codes, dev_scales, pack.base(), p.n, p.k, stream.handle);
    return .{ .pack = w.keepAssumeCapacity(pack), .global = global, .n = p.n, .k = p.k };
}

/// The NVFP4 text decoder and head; a BF16 checkpoint is refused (this family serves the ModelOpt one on HIP).
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    r: *const hip.Runtime,
    dir: []const u8,
    kernels: *const wmma.Kernels,
    stream: hip.Stream,
) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    if (cfg.scheme != .nvfp4) return error.MuseGlimmerHipNeedsNvfp4;
    var w: Weights = .{ .gpa = gpa, .config = cfg };
    errdefer w.deinit();
    // Reserve every permanent device buffer slot up front so ownership transfers into `w.buffers` cannot fail.
    try w.buffers.ensureTotalCapacity(gpa, 2 + 1 + 2 + c.layers * 9);

    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    // Prefix-filtered lazy open skips vision-only shard headers and mmap overhead during text cold start.
    var ck = try Checkpoint.openModelLazyPrefixes(gpa, io, dir, &.{ pre, "lm_head." });
    defer ck.close();

    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;

    const embed_sp = try expectProj(&ck, try std.fmt.bufPrint(&b1, "{s}embed_tokens", .{pre}), c.vocab, c.hidden);
    const head_sp = try expectProj(&ck, "lm_head", c.vocab, c.hidden);
    const final_norm_sp = try ck.expectSpan(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), .bf16, &.{c.hidden});

    const plans = try gpa.alloc(LayerPlan, c.layers);
    defer gpa.free(plans);
    for (plans, 0..) |*pl, i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        const n = struct {
            fn at(buf: []u8, p: []const u8, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "{s}{s}", .{ p, s });
            }
        }.at;
        pl.* = .{
            .norms = .{
                try ck.expectSpan(try n(&b2, lp, "input_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "post_attention_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "pre_feedforward_layernorm.weight"), .bf16, &.{c.hidden}),
                try ck.expectSpan(try n(&b2, lp, "post_feedforward_layernorm.weight"), .bf16, &.{c.hidden}),
            },
            .projs = .{
                try expectProj(&ck, try n(&b2, lp, "self_attn.q_proj"), c.q_width, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "self_attn.k_proj"), c.kv_width, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "self_attn.v_proj"), c.kv_width, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "self_attn.gate_proj"), c.q_width, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "self_attn.o_proj"), c.hidden, c.q_width),
                try expectProj(&ck, try n(&b2, lp, "mlp.gate_proj"), c.intermediate, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "mlp.up_proj"), c.intermediate, c.hidden),
                try expectProj(&ck, try n(&b2, lp, "mlp.down_proj"), c.hidden, c.intermediate),
            },
        };
    }

    const layout = LayerSlotLayout.compute();
    var staging = try Staging.init(gpa, r, layout.total_bytes);
    defer staging.deinit(gpa, stream);
    if (!staging.hosts[0].isPinned() or !staging.hosts[1].isPinned()) {
        std.log.info("muse_glimmer hip: pinned staging unavailable, falling back to pageable host buffer ({d} MiB)", .{layout.total_bytes >> 20});
    }
    var busy: [2]bool = .{ false, false };

    // Embedding: stream codes & scales directly into permanent device buffers (validate E4M3 scales for drafter Taps).
    {
        var emb_c = try hip.DeviceBuffer.alloc(r, embed_sp.codes.len);
        errdefer emb_c.free();
        var emb_s = try hip.DeviceBuffer.alloc(r, embed_sp.scales.len);
        errdefer emb_s.free();
        errdefer stream.synchronize() catch {};
        try streamSpanToDevice(r, stream, &ck, embed_sp.codes, emb_c.base(), &staging.hosts, &staging.done, &busy, false);
        try streamSpanToDevice(r, stream, &ck, embed_sp.scales, emb_s.base(), &staging.hosts, &staging.done, &busy, true);
        const emb_g = try readScalar(&ck, embed_sp.global);
        w.embed = .{ .codes = w.keepAssumeCapacity(emb_c), .scales = w.keepAssumeCapacity(emb_s), .global = emb_g, .k = c.hidden };
    }

    // lm_head: stream into temporary device buffers, pack WMMA records, sync & release temporaries before layer stage.
    {
        var hc = try hip.DeviceBuffer.alloc(r, head_sp.codes.len);
        defer hc.free();
        var hs = try hip.DeviceBuffer.alloc(r, head_sp.scales.len);
        defer hs.free();
        var pack: ?hip.DeviceBuffer = null;
        errdefer if (pack) |*p| p.free();
        errdefer stream.synchronize() catch {};
        try streamSpanToDevice(r, stream, &ck, head_sp.codes, hc.base(), &staging.hosts, &staging.done, &busy, false);
        try streamSpanToDevice(r, stream, &ck, head_sp.scales, hs.base(), &staging.hosts, &staging.done, &busy, false);
        const hg = try readScalar(&ck, head_sp.global);
        pack = try hip.DeviceBuffer.alloc(r, wmma.packBytes(c.vocab, c.hidden));
        try kernels.pack(r, hc.base(), hs.base(), pack.?.base(), c.vocab, c.hidden, stream.handle);
        try stream.synchronize();
        busy = .{ false, false };
        w.head = .{ .pack = w.keepAssumeCapacity(pack.?), .global = hg, .n = c.vocab, .k = c.hidden };
        pack = null;
    }

    // Final norm + RoPE inverse frequencies.
    {
        var raw_fn: [c.hidden * 2]u8 = undefined;
        try ck.readParallel(&.{.{ .file_idx = final_norm_sp.file_idx, .offset = final_norm_sp.offset, .dest = &raw_fn }}, 1);
        var out_fn: [c.hidden]f32 = undefined;
        for (&out_fn, 0..) |*o, j| o.* = bfr.value(std.mem.readInt(u16, raw_fn[2 * j ..][0..2], .little));
        w.final_norm = try w.upload(r, std.mem.sliceAsBytes(&out_fn));
        const inv = inverseFrequencies(cfg.rope_theta);
        w.inv = try w.upload(r, std.mem.sliceAsBytes(&inv));
    }

    // Reusable single-projection device staging buffer for all 52 layers.
    var dev_stage = try hip.DeviceBuffer.alloc(r, layout.max_proj_stage_bytes);
    defer {
        stream.synchronize() catch {};
        dev_stage.free();
    }

    w.layers = try gpa.alloc(Layer, c.layers);
    try readLayerInto(&ck, &plans[0], layout, staging.hosts[0].bytes);

    for (w.layers, 0..) |*l, i| {
        const cur: usize = i & 1;
        const nxt: usize = 1 - cur;
        var bg: BgRead = undefined;
        var bg_thread: ?std.Thread = null;
        errdefer if (bg_thread) |th| th.join();

        if (i + 1 < c.layers) {
            if (busy[nxt]) {
                try staging.done[nxt].synchronize();
                busy[nxt] = false;
            }
            bg = .{ .ck = &ck, .plan = &plans[i + 1], .layout = layout, .dst = staging.hosts[nxt].bytes };
            bg_thread = std.Thread.spawn(.{}, BgRead.run, .{&bg}) catch null;
            if (bg_thread == null) try readLayerInto(&ck, &plans[i + 1], layout, staging.hosts[nxt].bytes);
        }

        const hb = staging.hosts[cur].bytes;
        const norms_f32: [*]f32 = @ptrCast(@alignCast(hb.ptr + layout.norm_f32_off));
        for (0..4) |nj| {
            const raw = hb[layout.norm_bf16_off[nj]..][0 .. c.hidden * 2];
            const dst_f32 = norms_f32[nj * c.hidden ..][0..c.hidden];
            for (dst_f32, 0..) |*o, k| o.* = 1.0 + bfr.value(std.mem.readInt(u16, raw[2 * k ..][0..2], .little));
        }
        const norm_base = try enqueueLayerNorms(&w, r, stream, hb.ptr + layout.norm_f32_off);
        const norm_stride = c.hidden * @sizeOf(f32);

        const pl = &plans[i];
        var projs: [8]Proj = undefined;
        for (pl.projs, 0..) |p, pj| {
            projs[pj] = try enqueueProj(
                &w,
                r,
                stream,
                kernels,
                dev_stage.base(),
                hb.ptr + layout.codes_off[pj],
                hb.ptr + layout.scales_off[pj],
                hb[layout.global_off[pj]..][0..4],
                p,
            );
        }
        try staging.done[cur].record(stream);
        busy[cur] = true;
        l.* = .{
            .sliding = !c.isFull(i),
            .input_norm = norm_base,
            .post_attn_norm = norm_base + norm_stride,
            .pre_ffn_norm = norm_base + 2 * norm_stride,
            .post_ffn_norm = norm_base + 3 * norm_stride,
            .q = projs[0],
            .k = projs[1],
            .v = projs[2],
            .gate = projs[3],
            .o = projs[4],
            .mlp_gate = projs[5],
            .mlp_up = projs[6],
            .mlp_down = projs[7],
        };

        if (bg_thread) |th| {
            th.join();
            bg_thread = null;
            if (bg.err) |e| return e;
        }
    }

    try stream.synchronize();
    return w;
}

test "muse_glimmer hip: rope inverse frequencies start at one and fall to theta^(-126/128)" {
    const inv = inverseFrequencies(500000.0);
    try std.testing.expectEqual(@as(f32, 1), inv[0]);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(std.math.pow(f64, 500000.0, -126.0 / 128.0))), inv[63], 1e-5);
}

test "muse_glimmer hip weights: staging and layer enqueue errors free every event and buffer exactly once" {
    const State = struct {
        ev_n: usize = 0,
        ev_free: usize = 0,
        ev_live: [8]bool = @splat(false),
        fail_ev: usize = 0,
        host_n: usize = 0,
        host_free: usize = 0,
        host_live: [8]bool = @splat(false),
        dev_n: usize = 0,
        dev_free: usize = 0,
        dev_live: [8]bool = @splat(false),
        syncs: usize = 0,
        synced_first: bool = false,
        fail_launch: bool = false,
        dup: bool = false,
    };
    const M = struct {
        var s: State = .{};
        fn take(n: *usize, live: []bool, stride: usize) usize {
            n.* += 1;
            live[n.*] = true;
            return n.* * stride;
        }
        fn give(ptr: ?*anyopaque, live: []bool, freed: *usize, stride: usize) hip.abi.Result {
            const id = @intFromPtr(ptr) / stride;
            if (id == 0 or id >= live.len or !live[id]) {
                s.dup = true;
                return 1;
            }
            live[id] = false;
            freed.* += 1;
            return 0;
        }
        fn evCreate(out: *hip.abi.Event, _: c_uint) callconv(.c) hip.abi.Result {
            if (s.fail_ev != 0 and s.ev_n + 1 == s.fail_ev) return 1;
            out.* = @ptrFromInt(take(&s.ev_n, &s.ev_live, 64));
            return 0;
        }
        fn evDestroy(ev: hip.abi.Event) callconv(.c) hip.abi.Result {
            if (s.ev_free == 0) s.synced_first = s.syncs > 0;
            return give(ev, &s.ev_live, &s.ev_free, 64);
        }
        fn hostMalloc(out: *hip.abi.DevicePtr, _: usize, _: c_uint) callconv(.c) hip.abi.Result {
            out.* = @ptrFromInt(take(&s.host_n, &s.host_live, 4096));
            return 0;
        }
        fn hostFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            return give(ptr, &s.host_live, &s.host_free, 4096);
        }
        fn devMalloc(out: *hip.abi.DevicePtr, _: usize) callconv(.c) hip.abi.Result {
            out.* = @ptrFromInt(take(&s.dev_n, &s.dev_live, 4096));
            return 0;
        }
        fn devFree(ptr: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            return give(ptr, &s.dev_live, &s.dev_free, 4096);
        }
        fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            s.syncs += 1;
            return 0;
        }
        fn h2d(_: hip.abi.DevicePtr, _: [*]const u8, _: usize, _: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return 0;
        }
        fn launch(_: hip.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: hip.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) hip.abi.Result {
            return if (s.fail_launch) 1 else 0;
        }
    };

    const a = std.testing.allocator;
    var r: hip.Runtime = undefined;
    r.api.hipEventCreateWithFlags = M.evCreate;
    r.api.hipEventDestroy = M.evDestroy;
    r.api.hipHostMalloc = M.hostMalloc;
    r.api.hipHostFree = M.hostFree;
    r.api.hipMalloc = M.devMalloc;
    r.api.hipFree = M.devFree;
    r.api.hipStreamSynchronize = M.sync;
    r.api.hipMemcpyHtoDAsync = M.h2d;
    r.api.hipModuleLaunchKernel = M.launch;
    const stream: hip.Stream = .{ .r = &r, .handle = null };

    M.s = .{ .fail_ev = 2 };
    try std.testing.expectError(error.HipFailed, Staging.init(a, &r, 256));
    try std.testing.expect(!M.s.dup and M.s.ev_free == 1 and M.s.host_free == 2);

    M.s = .{};
    var st = try Staging.init(a, &r, 256);
    st.deinit(a, stream);
    try std.testing.expect(!M.s.dup and M.s.synced_first and M.s.ev_free == 2 and M.s.host_free == 2);

    M.s = .{ .fail_launch = true };
    var w: Weights = .{ .gpa = a, .config = undefined };
    errdefer w.deinit();
    var kernels: wmma.Kernels = undefined;
    kernels.pack_fn = .{ .r = &r, .handle = @ptrFromInt(0x100) };
    const one = std.mem.toBytes(@as(f32, 1.0));
    var dummy: [64]u8 = @splat(0);
    _ = try enqueueLayerNorms(&w, &r, stream, &dummy);
    const sp = Span{ .file_idx = 0, .offset = 0, .len = 64 * 256 / 2, .dtype = .u8, .rank = 2, .shape = .{ 64, 128, 0, 0, 0 } };
    const sc = Span{ .file_idx = 0, .offset = 0, .len = 64 * 256 / 16, .dtype = .f8_e4m3, .rank = 2, .shape = .{ 64, 16, 0, 0, 0 } };
    const gl = Span{ .file_idx = 0, .offset = 0, .len = 4, .dtype = .f32, .rank = 0, .shape = @splat(0) };
    try std.testing.expectError(error.HipFailed, enqueueProj(&w, &r, stream, &kernels, 0x10000, &dummy, &dummy, &one, .{ .codes = sp, .scales = sc, .global = gl, .n = 64, .k = 256 }));
    w.deinit();
    try std.testing.expect(!M.s.dup and M.s.dev_n == 2 and M.s.dev_free == 2);
}
