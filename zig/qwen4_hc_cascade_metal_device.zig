//! Live Apple Silicon Metal GPU parity harness for HC-Cascade v4.0 against strict-FP32 host reference.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const cascade_cfg = F.hc_cascade_config;
const cascade_w = F.hc_cascade_weights;
const ref = F.hc_cascade_reference;
const MetalCascade = F.metal_hc_cascade.Kernels(M);

const Diff = struct { max_abs: f32 = 0, exact_mismatch: usize = 0 };

fn diffBf16(a_words: []const u16, b_words: []const u16) Diff {
    var d: Diff = .{};
    for (a_words, b_words) |x, y| {
        if (x != y) d.exact_mismatch += 1;
        const delta = @abs(ref.bf16ToF32(x) - ref.bf16ToF32(y));
        if (delta > d.max_abs) d.max_abs = delta;
    }
    return d;
}

fn diffF32(a_vals: []const f32, b_vals: []const f32) f32 {
    var m: f32 = 0;
    for (a_vals, b_vals) |x, y| {
        const delta = @abs(x - y);
        if (delta > m) m = delta;
    }
    return m;
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (dst) |*w| {
        const f: f32 = (@as(f32, @floatFromInt(rng.random().intRangeAtMost(i32, -1000, 1000))) / 1000.0) * scale;
        w.* = ref.f32ToBf16(f);
    }
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (dst) |*w| {
        w.* = (@as(f32, @floatFromInt(rng.random().intRangeAtMost(i32, -1000, 1000))) / 1000.0) * scale;
    }
}

fn makeSyntheticRaw(a: std.mem.Allocator, adp: cascade_cfg.Adapter, zero_identity: bool) !cascade_w.RawWeights {
    const s = adp.streamDim();
    const d = adp.hidden_size;
    const e = adp.num_experts;
    const nl = adp.hop2_target_lanes_len;
    const refiners = try a.alloc(cascade_w.RouterRefineRaw, adp.routerRefineCount());
    for (refiners, 0..) |*r, i| {
        r.down_proj = try a.alloc(f32, adp.router_refine_rank * s);
        r.up_proj = try a.alloc(f32, e * adp.router_refine_rank);
        fillF32(r.down_proj, 100 + i, 0.05);
        if (zero_identity) @memset(r.up_proj, 0.0) else fillF32(r.up_proj, 200 + i, 0.15);
    }
    const hop2s = try a.alloc(cascade_w.Hop2Raw, adp.hop2Count());
    for (hop2s, 0..) |*h, i| {
        h.u_gate_w = try a.alloc(f32, s);
        h.u_gate_b = try a.alloc(f32, 1);
        h.query_down = try a.alloc(f32, adp.hop2_query_rank * s);
        h.query_up = try a.alloc(f32, d * adp.hop2_query_rank);
        h.router_delta_down = try a.alloc(f32, adp.hop2_router_rank * d);
        h.router_delta_up = try a.alloc(f32, e * adp.hop2_router_rank);
        h.g_hop2 = try a.alloc(f32, nl * d);
        h.out_down = try a.alloc(f32, adp.hop2_out_rank * d);
        h.out_up = try a.alloc(f32, nl * d * adp.hop2_out_rank);
        fillF32(h.u_gate_w, 300 + i, 0.05);
        h.u_gate_b[0] = if (zero_identity) -2.5 else 0.25;
        fillF32(h.query_down, 400 + i, 0.04);
        if (zero_identity) @memset(h.query_up, 0.0) else fillF32(h.query_up, 500 + i, 0.08);
        fillF32(h.router_delta_down, 600 + i, 0.05);
        if (zero_identity) @memset(h.router_delta_up, 0.0) else fillF32(h.router_delta_up, 700 + i, 0.12);
        @memset(h.g_hop2, 0.55);
        fillF32(h.out_down, 800 + i, 0.06);
        if (zero_identity) @memset(h.out_up, 0.0) else fillF32(h.out_up, 900 + i, 0.15);
    }
    return .{ .a = a, .adapter = adp, .precision = .fp32, .digest = @splat(0), .refiners = refiners, .hop2s = hop2s };
}

fn upload(device: M.Device, bytes: []const u8) !M.Buffer {
    const buf = try device.buffer(@max(bytes.len, 16), M.ResourceOptions.shared);
    @memcpy(buf.contents()[0..bytes.len], bytes);
    return buf;
}

fn viewOf(buf: M.Buffer, len: usize) MetalCascade.View {
    return .{ .buffer = buf, .offset = 0, .len = len };
}

const CaseOutputs = struct {
    refined_logits: []u16,
    u_t: []f32,
    q_hop2: []u16,
    picks: []i32,
    weights: []u16,
    routed_mix: []u16,
    h_out: []u16,

    fn alloc(a: std.mem.Allocator, adp: cascade_cfg.Adapter, rows: usize) !CaseOutputs {
        return .{
            .refined_logits = try a.alloc(u16, rows * adp.num_experts),
            .u_t = try a.alloc(f32, rows),
            .q_hop2 = try a.alloc(u16, rows * adp.hidden_size),
            .picks = try a.alloc(i32, rows * adp.top_k),
            .weights = try a.alloc(u16, rows * adp.top_k),
            .routed_mix = try a.alloc(u16, rows * adp.hidden_size),
            .h_out = try a.alloc(u16, rows * adp.streamDim()),
        };
    }

    fn deinit(self: *CaseOutputs, a: std.mem.Allocator) void {
        a.free(self.refined_logits);
        a.free(self.u_t);
        a.free(self.q_hop2);
        a.free(self.picks);
        a.free(self.weights);
        a.free(self.routed_mix);
        a.free(self.h_out);
    }
};

fn runHostAndMetal(
    a: std.mem.Allocator,
    device: M.Device,
    queue: M.Queue,
    kernels: *const MetalCascade,
    raw: *const cascade_w.RawWeights,
    slab_buf: M.Buffer,
    layout: cascade_w.SlabLayout,
    refine_idx: usize,
    hop2_idx: usize,
    rows: usize,
    phase_mask: []const u32,
    hc_norm: []const u16,
    hop1_base_logits: []const u16,
    h_post1: []const u16,
    hop2_base_logits: []const u16,
    hop2_expert_slots: []const u16,
    hop2_exp_out_override: ?[]const u16,
    host_out: *CaseOutputs,
    gpu_out: *CaseOutputs,
) !void {
    const adp = raw.adapter;
    const s = adp.streamDim();
    const d = adp.hidden_size;
    const e = adp.num_experts;
    const k_top = adp.top_k;
    const rrw = raw.refiners[refine_idx];
    const h2w = raw.hop2s[hop2_idx];

    const rrp: ref.RouterRefineParams = .{ .stream_dim = s, .num_experts = e, .rank = adp.router_refine_rank, .max_logit_delta = adp.router_max_logit_delta };
    try ref.routerRefine(a, rrp, .{ .down_proj = rrw.down_proj, .up_proj = rrw.up_proj }, rows, hc_norm, hop1_base_logits, phase_mask, host_out.refined_logits);

    const h2p: ref.Hop2Params = .{
        .hc_count = adp.hc_count,
        .hidden_size = d,
        .num_experts = e,
        .top_k = k_top,
        .query_rank = adp.hop2_query_rank,
        .router_rank = adp.hop2_router_rank,
        .out_rank = adp.hop2_out_rank,
        .max_logit_delta = adp.router_max_logit_delta,
        .eps = adp.rms_eps,
        .target_lanes = adp.targetLanes(),
    };
    const hw: ref.Hop2Weights = .{
        .u_gate_w = h2w.u_gate_w,
        .u_gate_b = h2w.u_gate_b,
        .query_down = h2w.query_down,
        .query_up = h2w.query_up,
        .router_delta_down = h2w.router_delta_down,
        .router_delta_up = h2w.router_delta_up,
        .g_hop2 = h2w.g_hop2,
        .out_down = h2w.out_down,
        .out_up = h2w.out_up,
    };
    try ref.hop2QueryAndGate(a, h2p, hw, rows, h_post1, phase_mask, host_out.u_t, host_out.q_hop2);
    try ref.hop2Route(a, h2p, hw, rows, host_out.q_hop2, hop2_base_logits, host_out.picks, host_out.weights);
    try ref.routedMixBf16(rows, k_top, d, hop2_expert_slots, host_out.weights, host_out.routed_mix);
    const exp_in = hop2_exp_out_override orelse host_out.routed_mix;
    try ref.hop2Inject(a, h2p, hw, rows, h_post1, exp_in, host_out.u_t, phase_mask, host_out.h_out);

    // Execute every Metal kernel on live GPU.
    const max_rank = @max(@max(adp.router_refine_rank, adp.hop2_query_rank), @max(adp.hop2_router_rank, adp.hop2_out_rank));
    const b_mask = try upload(device, std.mem.sliceAsBytes(phase_mask));
    defer b_mask.deinit();
    const b_hc_norm = try upload(device, std.mem.sliceAsBytes(hc_norm));
    defer b_hc_norm.deinit();
    const b_h1_base = try upload(device, std.mem.sliceAsBytes(hop1_base_logits));
    defer b_h1_base.deinit();
    const b_h1_out = try device.buffer(rows * e * 2, M.ResourceOptions.shared);
    defer b_h1_out.deinit();
    const b_h_post1 = try upload(device, std.mem.sliceAsBytes(h_post1));
    defer b_h_post1.deinit();
    const b_h2_base = try upload(device, std.mem.sliceAsBytes(hop2_base_logits));
    defer b_h2_base.deinit();
    const b_slots = try upload(device, std.mem.sliceAsBytes(hop2_expert_slots));
    defer b_slots.deinit();
    const b_exp_ov = if (hop2_exp_out_override) |ov| try upload(device, std.mem.sliceAsBytes(ov)) else null;
    defer if (b_exp_ov) |b| b.deinit();
    const b_h_unit = try device.buffer(rows * s * 4, M.ResourceOptions.shared);
    defer b_h_unit.deinit();
    const b_u_t = try device.buffer(rows * 4, M.ResourceOptions.shared);
    defer b_u_t.deinit();
    const b_mid = try device.buffer(rows * max_rank * 4, M.ResourceOptions.shared);
    defer b_mid.deinit();
    const b_q_hop2 = try device.buffer(rows * d * 2, M.ResourceOptions.shared);
    defer b_q_hop2.deinit();
    const b_picks = try device.buffer(rows * k_top * 4, M.ResourceOptions.shared);
    defer b_picks.deinit();
    const b_wts = try device.buffer(rows * k_top * 2, M.ResourceOptions.shared);
    defer b_wts.deinit();
    const b_mix = try device.buffer(rows * d * 2, M.ResourceOptions.shared);
    defer b_mix.deinit();
    const b_exp_unit = try device.buffer(rows * d * 4, M.ResourceOptions.shared);
    defer b_exp_unit.deinit();

    const pool = M.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try kernels.encodeRouterRefine(enc, adp, rows, slab_buf, layout, refine_idx, viewOf(b_hc_norm, rows * s * 2), viewOf(b_h1_base, rows * e * 2), viewOf(b_mask, rows * 4), viewOf(b_mid, rows * adp.router_refine_rank * 4), viewOf(b_h1_out, rows * e * 2));
    try kernels.encodeHop2Query(enc, adp, rows, slab_buf, layout, hop2_idx, viewOf(b_h_post1, rows * s * 2), viewOf(b_mask, rows * 4), viewOf(b_h_unit, rows * s * 4), viewOf(b_u_t, rows * 4), viewOf(b_mid, rows * adp.hop2_query_rank * 4), viewOf(b_q_hop2, rows * d * 2));
    try kernels.encodeHop2Route(enc, adp, rows, slab_buf, layout, hop2_idx, viewOf(b_q_hop2, rows * d * 2), viewOf(b_h2_base, rows * e * 2), viewOf(b_mid, rows * adp.hop2_router_rank * 4), viewOf(b_picks, rows * k_top * 4), viewOf(b_wts, rows * k_top * 2));
    try kernels.encodeRoutedMix(enc, rows, d, k_top, viewOf(b_slots, rows * k_top * d * 2), viewOf(b_wts, rows * k_top * 2), viewOf(b_mix, rows * d * 2), false);
    const b_inj_exp = b_exp_ov orelse b_mix;
    try kernels.encodeHop2Inject(enc, adp, rows, slab_buf, layout, hop2_idx, viewOf(b_inj_exp, rows * d * 2), viewOf(b_u_t, rows * 4), viewOf(b_mask, rows * 4), viewOf(b_exp_unit, rows * d * 4), viewOf(b_mid, rows * adp.hop2_out_rank * 4), viewOf(b_h_post1, rows * s * 2));
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.MetalCommandBufferFailed;

    @memcpy(std.mem.sliceAsBytes(gpu_out.refined_logits), b_h1_out.contents()[0 .. rows * e * 2]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.u_t), b_u_t.contents()[0 .. rows * 4]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.q_hop2), b_q_hop2.contents()[0 .. rows * d * 2]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.picks), b_picks.contents()[0 .. rows * k_top * 4]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.weights), b_wts.contents()[0 .. rows * k_top * 2]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.routed_mix), b_mix.contents()[0 .. rows * d * 2]);
    @memcpy(std.mem.sliceAsBytes(gpu_out.h_out), b_h_post1.contents()[0 .. rows * s * 2]);
}

fn checkCase(
    a: std.mem.Allocator,
    device: M.Device,
    queue: M.Queue,
    kernels: *const MetalCascade,
    raw: *const cascade_w.RawWeights,
    slab_buf: M.Buffer,
    layout: cascade_w.SlabLayout,
    label: []const u8,
    refine_idx: usize,
    hop2_idx: usize,
    rows: usize,
    phase_mask: []const u32,
    zero_identity: bool,
) !void {
    const adp = raw.adapter;
    const s = adp.streamDim();
    const d = adp.hidden_size;
    const e = adp.num_experts;
    const k_top = adp.top_k;
    const hc_norm = try a.alloc(u16, rows * s);
    defer a.free(hc_norm);
    const h1_base = try a.alloc(u16, rows * e);
    defer a.free(h1_base);
    const h_post1 = try a.alloc(u16, rows * s);
    defer a.free(h_post1);
    const h2_base = try a.alloc(u16, rows * e);
    defer a.free(h2_base);
    const exp_slots = try a.alloc(u16, rows * k_top * d);
    defer a.free(exp_slots);
    fillBf16(hc_norm, 11 + rows, 1.5);
    fillBf16(h1_base, 22 + rows, 3.0);
    fillBf16(h_post1, 33 + rows, 1.5);
    fillBf16(h2_base, 44 + rows, 3.0);
    fillBf16(exp_slots, 55 + rows, 1.2);
    // Plant -0.0 on inactive rows to prove exact bit preservation.
    for (0..rows) |r| if (phase_mask[r] == 0) {
        h1_base[r * e] = 0x8000;
        h_post1[r * s + 2 * d] = 0x8000;
    };

    var host_out = try CaseOutputs.alloc(a, adp, rows);
    defer host_out.deinit(a);
    var gpu_out = try CaseOutputs.alloc(a, adp, rows);
    defer gpu_out.deinit(a);
    try runHostAndMetal(a, device, queue, kernels, raw, slab_buf, layout, refine_idx, hop2_idx, rows, phase_mask, hc_norm, h1_base, h_post1, h2_base, exp_slots, null, &host_out, &gpu_out);

    const rr_d = diffBf16(host_out.refined_logits, gpu_out.refined_logits);
    const u_d = diffF32(host_out.u_t, gpu_out.u_t);
    const q_d = diffBf16(host_out.q_hop2, gpu_out.q_hop2);
    const w_d = diffBf16(host_out.weights, gpu_out.weights);
    const m_d = diffBf16(host_out.routed_mix, gpu_out.routed_mix);
    const h_d = diffBf16(host_out.h_out, gpu_out.h_out);
    var pick_mismatch: usize = 0;
    for (host_out.picks, gpu_out.picks) |x, y| if (x != y) {
        pick_mismatch += 1;
    };

    // Verify bitwise preservation on inactive rows and non-target lanes (0, 1).
    for (0..rows) |r| {
        if (phase_mask[r] == 0) {
            if (!std.mem.eql(u16, h1_base[r * e ..][0..e], gpu_out.refined_logits[r * e ..][0..e])) return error.InactiveRouterBitMismatch;
            if (!std.mem.eql(u16, h_post1[r * s ..][0..s], gpu_out.h_out[r * s ..][0..s])) return error.InactiveHop2BitMismatch;
            if (gpu_out.u_t[r] != 0.0) return error.InactiveGateNonZero;
        }
        if (!std.mem.eql(u16, h_post1[r * s ..][0 .. 2 * d], gpu_out.h_out[r * s ..][0 .. 2 * d])) return error.NonTargetLaneMutated;
    }
    if (zero_identity) {
        if (!std.mem.eql(u16, h_post1, gpu_out.h_out)) return error.Step0IdentityMismatch;
        for (0..rows * e) |i| if (ref.bf16ToF32(h1_base[i]) != ref.bf16ToF32(gpu_out.refined_logits[i])) return error.Step0RouterMismatch;
    }

    std.debug.print("PASS {s} (M={d}): rr={e:.2} u={e:.2} q={e:.2} picks_diff={d} w={e:.2} mix={e:.2} h_out={e:.2}\n", .{
        label, rows, rr_d.max_abs, u_d, q_d.max_abs, pick_mismatch, w_d.max_abs, m_d.max_abs, h_d.max_abs,
    });
    if (rr_d.max_abs > 0.05 or u_d > 1e-4 or q_d.max_abs > 0.05 or w_d.max_abs > 0.02 or m_d.max_abs > 0.05 or h_d.max_abs > 0.05) {
        return error.MetalParityToleranceExceeded;
    }
}

fn runParityIo(
    a: std.mem.Allocator,
    io: std.Io,
    device: M.Device,
    queue: M.Queue,
    kernels: *const MetalCascade,
    raw: *const cascade_w.RawWeights,
    slab_buf: M.Buffer,
    layout: cascade_w.SlabLayout,
    in_path: []const u8,
    out_path: []const u8,
) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, in_path, a, .limited(256 << 20));
    defer a.free(bytes);
    if (bytes.len < 32) return error.BadParityInput;
    const hdr = std.mem.bytesAsSlice(u32, bytes[0..32]);
    const rows: usize = hdr[0];
    const refine_idx: usize = hdr[1];
    const hop2_idx: usize = hdr[2];
    const adp = raw.adapter;
    const s = adp.streamDim();
    const d = adp.hidden_size;
    const e = adp.num_experts;
    const k_top = adp.top_k;
    if (hdr[4] != adp.hc_count or hdr[5] != d or hdr[6] != e or hdr[7] != k_top) return error.BadParityGeometry;

    var off: usize = 32;
    const readSlice = struct {
        fn u32s(src: []const u8, cursor: *usize, n: usize) ![]const u32 {
            const nb = n * 4;
            if (cursor.* + nb > src.len) return error.BadParityInput;
            const out: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, src[cursor.*..][0..nb]));
            cursor.* += nb;
            return out;
        }
        fn u16s(src: []const u8, cursor: *usize, n: usize) ![]const u16 {
            const nb = n * 2;
            if (cursor.* + nb > src.len) return error.BadParityInput;
            const out: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, src[cursor.*..][0..nb]));
            cursor.* += nb;
            return out;
        }
    };
    const phase_mask = try readSlice.u32s(bytes, &off, rows);
    const hc_norm = try readSlice.u16s(bytes, &off, rows * s);
    const h1_base = try readSlice.u16s(bytes, &off, rows * e);
    const h_post1 = try readSlice.u16s(bytes, &off, rows * s);
    const h2_base = try readSlice.u16s(bytes, &off, rows * e);
    const exp_slots = try readSlice.u16s(bytes, &off, rows * k_top * d);
    const exp_out_ov = try readSlice.u16s(bytes, &off, rows * d);

    var host_out = try CaseOutputs.alloc(a, adp, rows);
    defer host_out.deinit(a);
    var gpu_out = try CaseOutputs.alloc(a, adp, rows);
    defer gpu_out.deinit(a);
    try runHostAndMetal(a, device, queue, kernels, raw, slab_buf, layout, refine_idx, hop2_idx, rows, phase_mask, hc_norm, h1_base, h_post1, h2_base, exp_slots, exp_out_ov, &host_out, &gpu_out);

    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    for ([_]CaseOutputs{ host_out, gpu_out }) |o| {
        try w.writer.writeAll(std.mem.sliceAsBytes(o.refined_logits));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.u_t));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.q_hop2));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.picks));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.weights));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.routed_mix));
        try w.writer.writeAll(std.mem.sliceAsBytes(o.h_out));
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = w.written() });
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var sidecar_path: ?[]const u8 = null;
    var config_path: ?[]const u8 = null;
    var parity_in: ?[]const u8 = null;
    var parity_out: ?[]const u8 = null;

    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.skip();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--sidecar")) {
            sidecar_path = args.next() orelse return error.MissingSidecarArg;
        } else if (std.mem.eql(u8, arg, "--config")) {
            config_path = args.next() orelse return error.MissingConfigArg;
        } else if (std.mem.eql(u8, arg, "--parity-io")) {
            parity_in = args.next() orelse return error.MissingParityArg;
            parity_out = args.next() orelse return error.MissingParityArg;
        }
    }

    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try MetalCascade.load(device);
    defer kernels.deinit();

    if (sidecar_path) |sp| {
        const adp: cascade_cfg.Adapter = if (config_path) |cp| blk: {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cp, a, .limited(1 << 20));
            defer a.free(bytes);
            break :blk try cascade_cfg.parseSidecar(a, bytes);
        } else .{};
        var raw = try cascade_w.loadRaw(a, io, sp, adp);
        defer raw.deinit();
        const folded = try cascade_w.fold(a, &raw);
        defer a.free(folded.slab);
        const slab_buf = try upload(device, folded.slab);
        defer slab_buf.deinit();

        if (parity_in != null and parity_out != null) {
            try runParityIo(a, io, device, queue, &kernels, &raw, slab_buf, folded.layout, parity_in.?, parity_out.?);
            return;
        }
        std.debug.print("Loaded real HC-Cascade v4.0 sidecar ({s}, {d} bytes)\n", .{ @tagName(raw.precision), folded.layout.bytes });
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, "real-L12-active", 0, 0, 1, &.{1}, false);
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, "real-L19-mixed", 7, 7, 4, &.{ 1, 0, 1, 0 }, false);
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, "real-L27-mixed", 15, 15, 5, &.{ 0, 1, 1, 0, 1 }, false);
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, "real-L39-rr", 27, 15, 2, &.{ 1, 0 }, false);
        return;
    }

    // CI synthetic parity suite (no external weights required): zero-identity + active/mixed cases.
    const synth_adp: cascade_cfg.Adapter = .{
        .num_hidden_layers = 40,
        .hidden_size = 256,
        .hc_count = 4,
        .num_experts = 256,
        .top_k = 8,
        .router_refine_rank = 16,
        .hop2_query_rank = 32,
        .hop2_router_rank = 16,
        .hop2_out_rank = 16,
    };
    for ([_]bool{ true, false }) |zero_id| {
        var raw = try makeSyntheticRaw(a, synth_adp, zero_id);
        defer raw.deinit();
        const folded = try cascade_w.fold(a, &raw);
        defer a.free(folded.slab);
        const slab_buf = try upload(device, folded.slab);
        defer slab_buf.deinit();
        const tag: []const u8 = if (zero_id) "step0-identity" else "synthetic-active";
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, tag, 0, 0, 1, &.{1}, zero_id);
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, tag, 7, 7, 4, &.{ 1, 0, 1, 0 }, zero_id);
        var m17: [17]u32 = undefined;
        for (&m17, 0..) |*v, i| v.* = @intCast(i & 1);
        try checkCase(a, device, queue, &kernels, &raw, slab_buf, folded.layout, tag, 27, 15, 17, &m17, zero_id);
    }
}
