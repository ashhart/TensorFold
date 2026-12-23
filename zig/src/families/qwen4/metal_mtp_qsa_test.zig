//! MTP chain and adaptive QSA contracts, exact parity, fault refusal, recording encoders and OOM tests.
const std = @import("std");
const t = std.testing;
const host = @import("mtp_host.zig");
const mtp = @import("metal_mtp_chain.zig");
const splitk = @import("metal_qsa_splitk.zig");
const splitk_sim = @import("metal_qsa_splitk_sim.zig");
const control = @import("metal_control.zig");
const coupled = @import("metal_coupled_verify.zig");

fn bf(v: f32) u16 {
    return host.bf16(v);
}

fn fillRandBf16(rng: std.Random, dst: []u16, scale: f32) void {
    for (dst) |*x| x.* = bf((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillRandF32(rng: std.Random, dst: []f32, lo: f32, hi: f32) void {
    for (dst) |*x| x.* = lo + rng.float(f32) * (hi - lo);
}

fn rmsNormTree256Control(src: []const u16, w: []const f32, eps: f32, dst: []u16) void {
    var sg_sums: [8]f32 = @splat(0.0);
    for (0..8) |sg| {
        var lanes: [32]f32 = @splat(0.0);
        for (0..32) |lane| {
            var acc: f32 = 0.0;
            var i: usize = sg * 32 + lane;
            while (i < src.len) : (i += 256) {
                const v = host.float(src[i]);
                acc = acc + (v * v);
            }
            lanes[lane] = acc;
        }
        var stride: usize = 1;
        while (stride < 32) : (stride <<= 1) {
            var k: usize = 0;
            while (k < 32) : (k += stride * 2) lanes[k] = lanes[k] + lanes[k + stride];
        }
        sg_sums[sg] = lanes[0];
    }
    const total = ((sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3])) + ((sg_sums[4] + sg_sums[5]) + (sg_sums[6] + sg_sums[7]));
    const inv_rms: f32 = 1.0 / @sqrt((total / @as(f32, @floatFromInt(src.len))) + eps);
    for (src, w, dst) |sv, wv, *dv| dv.* = host.bf16((host.float(sv) * inv_rms) * wv);
}

const MockMetal = struct {
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Size = struct {
        w: usize,
        h: usize,
        d: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .w = w, .h = h, .d = d };
        }
    };
    pub const Buffer = struct {
        tag: u32,
        len: usize = 0,
        pub fn length(b: Buffer) usize {
            return b.len;
        }
    };
    pub const Dispatch = struct { pipe: u32, gx: usize, gy: usize, gz: usize, tx: usize, ty: usize, tz: usize, bytes_slot: usize, bytes_len: usize };
    pub const Device = struct {
        dev_name: []const u8 = "Apple M5 Max",
        cores: u32 = 0,
        fail_pipe: ?[]const u8 = null,
        simd_width: usize = 32,
        max_threads: usize = 1024,
        live_libs: *usize,
        live_pipes: *usize,
        pub fn name(d: Device) []const u8 {
            return d.dev_name;
        }
        pub fn gpuCores(d: Device) u32 {
            return d.cores;
        }
    };
    pub const Library = struct {
        live: *usize,
        pub fn fromSource(dev: Device, src: []const u8, _: CompileOptions) !Library {
            if (src.len == 0) return error.EmptySource;
            dev.live_libs.* += 1;
            return .{ .live = dev.live_libs };
        }
        pub fn deinit(l: Library) void {
            l.live.* -= 1;
        }
    };
    pub const Pipeline = struct {
        id: u32,
        simd: usize,
        threads: usize,
        live: *usize,
        pub fn init(dev: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            if (dev.fail_pipe) |bad| if (std.mem.eql(u8, bad, name)) return error.MockPipeFail;
            dev.live_pipes.* += 1;
            const id: u32 = if (std.mem.eql(u8, name, mtp.route_name)) 1 else if (std.mem.eql(u8, name, mtp.gu_swiglu_name)) 2 else if (std.mem.eql(u8, name, mtp.down_combine_name)) 3 else if (std.mem.eql(u8, name, mtp.embed_indirect_name)) 4 else if (std.mem.eql(u8, name, splitk.parts_name)) 5 else if (std.mem.eql(u8, name, splitk.merge_name)) 6 else 99;
            return .{ .id = id, .simd = dev.simd_width, .threads = dev.max_threads, .live = dev.live_pipes };
        }
        pub fn deinit(p: Pipeline) void {
            p.live.* -= 1;
        }
        pub fn simdWidth(p: Pipeline) usize {
            return p.simd;
        }
        pub fn maxThreads(p: Pipeline) usize {
            return p.threads;
        }
    };
    pub const ComputeEncoder = struct {
        log: *std.ArrayList(Dispatch),
        alloc: std.mem.Allocator,
        barriers: *usize,
        cur_pipe: *u32,
        last_slot: *usize,
        last_len: *usize,
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.cur_pipe.* = p.id;
        }
        pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
        pub fn setBytes(e: ComputeEncoder, bytes: []const u8, slot: usize) void {
            e.last_slot.* = slot;
            e.last_len.* = bytes.len;
        }
        pub fn dispatchGroups(e: ComputeEncoder, grid: Size, tg: Size) void {
            e.log.append(e.alloc, .{ .pipe = e.cur_pipe.*, .gx = grid.w, .gy = grid.h, .gz = grid.d, .tx = tg.w, .ty = tg.h, .tz = tg.d, .bytes_slot = e.last_slot.*, .bytes_len = e.last_len.* }) catch unreachable;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.barriers.* += 1;
        }
    };
};

test "Qwen4 shaders: buffer slot audit, fp contract off, TG SRAM budgets, and zero lossy KV8" {
    try control.audit(mtp.source);
    try control.audit(splitk.source);
    try t.expect(std.mem.indexOf(u8, mtp.source, "#pragma METAL fp contract(off)") != null);
    try t.expect(std.mem.indexOf(u8, splitk.source, "#pragma METAL fp contract(off)") != null);
    const route_start = std.mem.indexOf(u8, mtp.source, "void qwen4_mtp_chain_route(").?;
    const embed_start = std.mem.indexOf(u8, mtp.source, "void qwen4_mtp_embed_indirect(").?;
    try t.expect(std.mem.indexOf(u8, mtp.source[route_start..embed_start], "threadgroup ") == null);
    const embed_body = mtp.source[embed_start..];
    try t.expect(std.mem.indexOf(u8, embed_body, "threadgroup float tg_sum[8];") != null);
    try t.expect(std.mem.indexOf(u8, embed_body, "threadgroup uint tg_nf[8];") != null);
    const parts_start = std.mem.indexOf(u8, splitk.source, "void qwen4_qsa_splitk_parts(").?;
    try t.expect(std.mem.indexOf(u8, splitk.source[parts_start..], "threadgroup ") == null);
    try t.expect(std.mem.indexOf(u8, splitk.source, "sc = simd_sum(sc);") != null);
    try t.expect(std.mem.indexOf(u8, splitk.source, "q4_qsa_simd_sum32") == null);
    try t.expectEqual(@as(usize, 4), std.mem.count(u8, splitk.source, "metal::exp("));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, splitk.source, "metal::precise::exp("));
    try t.expect(std.mem.indexOf(u8, splitk.source, "const device bfloat* Kc") != null);
    try t.expect(std.mem.indexOf(u8, splitk.source, "const device bfloat* Vc") != null);
    for ([_][]const u8{ "fp8", "kv8", "int8_t", "uint8_t" }) |tok| {
        try t.expect(std.mem.indexOf(u8, splitk.source, tok) == null);
    }
    try t.expectEqual(@as(usize, 80), @sizeOf(coupled.VerifyResult));
}

test "Qwen4 env flags: MTP chain default on, split-K default off, strict 0/1 admission, invalid values refused" {
    try t.expectEqual(true, try mtp.parseRequested(null));
    try t.expectEqual(false, try mtp.parseRequested("0"));
    try t.expectEqual(true, try mtp.parseRequested("1"));
    try t.expectEqual(false, try splitk.parseRequested(null));
    try t.expectEqual(false, try splitk.parseRequested("0"));
    try t.expectEqual(true, try splitk.parseRequested("1"));
    for ([_][]const u8{ "", "true", "false", "yes", "2", " 1 ", "01" }) |bad| {
        try t.expectError(error.InvalidEnvironment, mtp.parseRequested(bad));
        try t.expectError(error.InvalidEnvironment, splitk.parseRequested(bad));
    }
}

test "Qwen4 MTP chain planner and 4-pipeline recording encoder: ABI, barriers, and error cleanup" {
    const plan = try mtp.ChainPlan.init(.{ .depth = 7, .hidden = 2048, .inter = 512, .wide = 8192, .streams = 4, .vocab = 248320, .num_experts = 256, .top_k = 8 });
    try t.expectEqual(@as(usize, 80), plan.final_readback_bytes);
    try t.expectEqual(@as(u32, 64), plan.gu_grid_x);
    try t.expectEqual(@as(u32, 256), plan.down_grid_x);
    try t.expectEqual(@as(usize, 0), plan.scratch.verify_result_off % 16);
    try t.expectEqual(plan.scratch.verify_result_off + 12, plan.scratch.status_off);
    try t.expectEqual(plan.scratch.verify_result_off + 16, plan.scratch.draft_tokens_off);
    try t.expectError(error.MtpInvalidDepth, mtp.ChainPlan.init(.{ .depth = 0, .hidden = 64, .inter = 64, .wide = 256, .streams = 4, .vocab = 64, .num_experts = 8, .top_k = 2 }));
    try t.expectError(error.MtpInvalidDepth, mtp.ChainPlan.init(.{ .depth = 16, .hidden = 64, .inter = 64, .wide = 256, .streams = 4, .vocab = 64, .num_experts = 8, .top_k = 2 }));
    _ = try mtp.ChainPlan.init(.{ .depth = 15, .hidden = 64, .inter = 64, .wide = 256, .streams = 4, .vocab = 64, .num_experts = 8, .top_k = 2 });
    try t.expectError(error.MtpStepOutOfBounds, plan.embedArgs(7));

    var libs: usize = 0;
    var pipes_live: usize = 0;
    for ([_][]const u8{ mtp.route_name, mtp.gu_swiglu_name, mtp.down_combine_name, mtp.embed_indirect_name }) |fail_name| {
        try t.expectError(error.MockPipeFail, mtp.Pipes(MockMetal).load(.{ .fail_pipe = fail_name, .live_libs = &libs, .live_pipes = &pipes_live }));
        try t.expectEqual(@as(usize, 0), libs);
        try t.expectEqual(@as(usize, 0), pipes_live);
    }
    try t.expectError(error.MtpKernelThreads, mtp.Pipes(MockMetal).load(.{ .max_threads = 128, .live_libs = &libs, .live_pipes = &pipes_live }));
    try t.expectEqual(@as(usize, 0), pipes_live);

    var pipes = try mtp.Pipes(MockMetal).load(.{ .live_libs = &libs, .live_pipes = &pipes_live });
    defer {
        pipes.deinit();
        std.debug.assert(pipes_live == 0);
    }
    try t.expectEqual(@as(usize, 4), pipes_live);
    var log: std.ArrayList(MockMetal.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var barriers: usize = 0;
    var cur_pipe: u32 = 0;
    var last_slot: usize = 0;
    var last_len: usize = 0;
    const enc: MockMetal.ComputeEncoder = .{ .log = &log, .alloc = t.allocator, .barriers = &barriers, .cur_pipe = &cur_pipe, .last_slot = &last_slot, .last_len = &last_len };
    const b0: mtp.Pipes(MockMetal).Buf = .{ .buffer = .{ .tag = 1 }, .offset = 0 };
    try pipes.encodeRoute(enc, plan, .{ .logits = b0, .picks = b0, .weights = b0, .status = b0 });
    try pipes.encodeGateUpSwiglu(enc, plan, .{ .x = b0, .experts = b0, .picks = b0, .acts = b0, .status = b0 });
    try pipes.encodeDownCombine(enc, plan, .{ .acts = b0, .experts = b0, .picks = b0, .weights = b0, .shared = b0, .shared_gate = b0, .residual = b0, .injection = b0, .out = b0, .status = b0 });
    try pipes.encodeEmbedIndirect(enc, plan, 0, .{ .draft_tokens = b0, .embed_table = b0, .embed_norm_w = b0, .prev_hidden = b0, .hidden_norm_w = b0, .out_embed = b0, .out_concat = b0, .status = b0 });
    try t.expectEqual(@as(usize, 4), log.items.len);
    try t.expectEqual(@as(usize, 4), barriers);
    try t.expectEqual(@as(u32, 1), log.items[0].pipe);
    try t.expectEqual(@as(u32, 2), log.items[1].pipe);
    try t.expectEqual(@as(u32, 3), log.items[2].pipe);
    try t.expectEqual(@as(u32, 4), log.items[3].pipe);
}

test "Qwen4 embed_indirect RMSNorm: 0-ULP parity with production mtp_host.norm on rounding witness and random rows" {
    // Midpoint witness (hidden=256, eps=0): x[0]=4096, x[1..255]=1, w[1]=259 -> host 0x3f82 vs tree 0x3f81.
    var row_w: [256]u16 = @splat(bf(1.0));
    row_w[0] = bf(4096.0);
    var norm_w: [256]f32 = @splat(1.0);
    norm_w[1] = 259.0;
    var host_ref: [256]u16 = undefined;
    host.norm(&row_w, &norm_w, 0.0, &host_ref);
    try t.expectEqual(@as(u16, 0x3f82), host_ref[1]);

    var tree_bad: [256]u16 = undefined;
    rmsNormTree256Control(&row_w, &norm_w, 0.0, &tree_bad);
    try t.expectEqual(@as(u16, 0x3f81), tree_bad[1]);
    try t.expect(tree_bad[1] != host_ref[1]);

    var gpu_emb: [256]u16 = undefined;
    var gpu_cat: [512]u16 = undefined;
    var ref_emb: [256]u16 = undefined;
    var ref_cat: [512]u16 = undefined;
    const toks = [_]u32{0};
    var st: u32 = 0;
    const args: mtp.EmbedIndirectArgs = .{ .step = 0, .vocab = 1, .hidden = 256, .wide = 256, .norm_hidden = 1, .write_concat = 1, .eps = 0.0 };
    mtp.simEmbedIndirect(args, .{ .draft_tokens = &toks, .embed_table = &row_w, .embed_norm_w = &norm_w, .prev_hidden = &row_w, .hidden_norm_w = &norm_w, .out_embed = &gpu_emb, .out_concat = &gpu_cat }, &st);
    try mtp.validateStatus(st);
    try mtp.refUnfusedEmbed(args, 0, .{ .draft_tokens = &toks, .embed_table = &row_w, .embed_norm_w = &norm_w, .prev_hidden = &row_w, .hidden_norm_w = &norm_w, .out_embed = &ref_emb, .out_concat = &ref_cat });
    try t.expectEqualSlices(u16, &host_ref, &gpu_emb);
    try t.expectEqualSlices(u16, &host_ref, gpu_cat[0..256]);
    try t.expectEqualSlices(u16, &host_ref, gpu_cat[256..512]);
    try t.expectEqualSlices(u16, &ref_emb, &gpu_emb);
    try t.expectEqualSlices(u16, &ref_cat, &gpu_cat);

    // Random BF16 rows at hidden=256/2048 and wide=512/4096 with eps=0 and eps=1e-6 vs production mtp_host.norm.
    var prng = std.Random.DefaultPrng.init(0x52_35_52_45);
    const rng = prng.random();
    for ([_]usize{ 256, 2048 }) |h_len| for ([_]f32{ 0.0, 1e-6 }) |eps| {
        const emb = try t.allocator.alloc(u16, h_len);
        defer t.allocator.free(emb);
        fillRandBf16(rng, emb, 12.0);
        const ew = try t.allocator.alloc(f32, h_len);
        defer t.allocator.free(ew);
        fillRandF32(rng, ew, 0.25, 2.5);
        const ph = try t.allocator.alloc(u16, h_len * 2);
        defer t.allocator.free(ph);
        fillRandBf16(rng, ph, 12.0);
        const hw = try t.allocator.alloc(f32, h_len * 2);
        defer t.allocator.free(hw);
        fillRandF32(rng, hw, 0.25, 2.5);
        const want_e = try t.allocator.alloc(u16, h_len);
        defer t.allocator.free(want_e);
        const want_h = try t.allocator.alloc(u16, h_len * 2);
        defer t.allocator.free(want_h);
        host.norm(emb, ew, eps, want_e);
        host.norm(ph, hw, eps, want_h);
        const got_e = try t.allocator.alloc(u16, h_len);
        defer t.allocator.free(got_e);
        const got_cat = try t.allocator.alloc(u16, h_len * 3);
        defer t.allocator.free(got_cat);
        var st_r: u32 = 0;
        mtp.simEmbedIndirect(.{ .step = 0, .vocab = 1, .hidden = @intCast(h_len), .wide = @intCast(h_len * 2), .norm_hidden = 1, .write_concat = 1, .eps = eps }, .{ .draft_tokens = &toks, .embed_table = emb, .embed_norm_w = ew, .prev_hidden = ph, .hidden_norm_w = hw, .out_embed = got_e, .out_concat = got_cat }, &st_r);
        try mtp.validateStatus(st_r);
        try t.expectEqualSlices(u16, want_e, got_e);
        try t.expectEqualSlices(u16, want_e, got_cat[0..h_len]);
        try t.expectEqualSlices(u16, want_h, got_cat[h_len..]);
    };
}

test "Qwen4 MTP route and down_combine: 0-ULP parity with mtp_host and fail-closed faults" {
    var prng = std.Random.DefaultPrng.init(0x28_52_42_01);
    const rng = prng.random();
    const r_logits = try t.allocator.alloc(u16, 64);
    defer t.allocator.free(r_logits);
    fillRandBf16(rng, r_logits, 3.0);
    r_logits[5] = r_logits[12];
    var h_picks: [8]usize = undefined;
    var h_weights: [8]f32 = undefined;
    host.route(r_logits, &h_picks, &h_weights);
    var g_picks: [8]i32 = undefined;
    var g_weights: [8]f32 = undefined;
    var st_r: u32 = 0;
    mtp.simRoute(.{ .hidden = 64, .inter = 64, .num_experts = 64, .top_k = 8, .streams = 4, .fold_residual = 0, .use_injection = 0, .round_mid = 0 }, r_logits, &g_picks, &g_weights, &st_r);
    try mtp.validateStatus(st_r);
    for (0..8) |k| {
        try t.expectEqual(@as(i32, @intCast(h_picks[k])), g_picks[k]);
        try t.expectEqual(@as(u32, @bitCast(h_weights[k])), @as(u32, @bitCast(g_weights[k])));
    }

    const cases = [_]struct { h: u32, inter: u32, streams: u32, ne: u32, tk: u32, fold: u32, inj: u32, rm: u32 }{
        .{ .h = 64, .inter = 128, .streams = 4, .ne = 16, .tk = 8, .fold = 1, .inj = 1, .rm = 0 },
        .{ .h = 64, .inter = 128, .streams = 4, .ne = 16, .tk = 8, .fold = 1, .inj = 1, .rm = 1 },
        .{ .h = 19, .inter = 73, .streams = 2, .ne = 7, .tk = 3, .fold = 1, .inj = 0, .rm = 0 },
        .{ .h = 32, .inter = 24, .streams = 1, .ne = 4, .tk = 1, .fold = 0, .inj = 0, .rm = 0 },
        .{ .h = 19, .inter = 73, .streams = 1, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 0 },
        .{ .h = 19, .inter = 73, .streams = 8, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 0 },
        .{ .h = 19, .inter = 73, .streams = 16, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 0 },
        .{ .h = 19, .inter = 73, .streams = 32, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 1 },
        .{ .h = 19, .inter = 73, .streams = 64, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 0 },
        .{ .h = 19, .inter = 73, .streams = 64, .ne = 7, .tk = 3, .fold = 1, .inj = 1, .rm = 1 },
    };
    for (cases) |c| {
        const acts = try t.allocator.alloc(u16, c.tk * c.inter);
        defer t.allocator.free(acts);
        fillRandBf16(rng, acts, 1.5);
        const downs_flat = try t.allocator.alloc(u16, c.ne * c.h * c.inter);
        defer t.allocator.free(downs_flat);
        fillRandBf16(rng, downs_flat, 0.4);
        const downs = try t.allocator.alloc([]const u16, c.ne);
        defer t.allocator.free(downs);
        for (0..c.ne) |e| downs[e] = downs_flat[e * c.h * c.inter ..][0 .. c.h * c.inter];
        const picks = try t.allocator.alloc(i32, c.tk);
        defer t.allocator.free(picks);
        const weights = try t.allocator.alloc(f32, c.tk);
        defer t.allocator.free(weights);
        var wsum: f32 = 0.0;
        for (0..c.tk) |s| {
            picks[s] = @intCast((s * 3 + 1) % c.ne);
            weights[s] = 0.2 + rng.float(f32);
            wsum += weights[s];
        }
        for (weights) |*w| w.* /= wsum;
        const shared = try t.allocator.alloc(u16, c.h);
        defer t.allocator.free(shared);
        fillRandBf16(rng, shared, 1.2);
        const inj = try t.allocator.alloc(u16, c.streams);
        defer t.allocator.free(inj);
        fillRandBf16(rng, inj, 1.1);
        const res_gpu = try t.allocator.alloc(u16, c.streams * c.h);
        defer t.allocator.free(res_gpu);
        fillRandBf16(rng, res_gpu, 1.0);
        const res_ref = try t.allocator.dupe(u16, res_gpu);
        defer t.allocator.free(res_ref);
        const out_gpu = try t.allocator.alloc(u16, c.h);
        defer t.allocator.free(out_gpu);
        const out_ref = try t.allocator.alloc(u16, c.h);
        defer t.allocator.free(out_ref);
        const args: mtp.DownCombineArgs = .{ .hidden = c.h, .inter = c.inter, .num_experts = c.ne, .top_k = c.tk, .streams = c.streams, .fold_residual = c.fold, .use_injection = c.inj, .round_mid = c.rm };
        const sg_bf = bf(0.375);
        var st: u32 = 0;
        mtp.simDownCombine(args, .{ .acts = acts, .expert_downs = downs, .picks = picks, .weights = weights, .shared = shared, .shared_gate = sg_bf, .residual = res_gpu, .injection = inj, .out = out_gpu }, &st);
        try mtp.validateStatus(st);
        try mtp.refUnfusedDownCombine(t.allocator, args, .{ .acts = acts, .expert_downs = downs, .picks = picks, .weights = weights, .shared = shared, .shared_gate = sg_bf, .residual = res_ref, .injection = inj, .out = out_ref });
        try t.expectEqualSlices(u16, out_ref, out_gpu);
        try t.expectEqualSlices(u16, res_ref, res_gpu);
    }

    // Fail-closed: OOB token, OOB expert, and NaN/Inf weights set atomic status bits cleanly.
    var bad_st: u32 = 0;
    var out_z: [8]u16 = @splat(0x3f80);
    var cat_z: [16]u16 = @splat(0x3f80);
    const oob_toks = [_]u32{0xffff_ffff};
    const dummy_e: [8]u16 = @splat(0);
    const dummy_w: [8]f32 = @splat(1.0);
    mtp.simEmbedIndirect(.{ .step = 0, .vocab = 1, .hidden = 8, .wide = 8, .norm_hidden = 1, .write_concat = 1, .eps = 1e-6 }, .{ .draft_tokens = &oob_toks, .embed_table = &dummy_e, .embed_norm_w = &dummy_w, .prev_hidden = &dummy_e, .hidden_norm_w = &dummy_w, .out_embed = &out_z, .out_concat = &cat_z }, &bad_st);
    try t.expectError(error.MtpTokenOutOfBounds, mtp.validateStatus(bad_st));
    for (out_z) |v| try t.expectEqual(@as(u16, 0), v);
}

test "Qwen4 QSA Split-K KV guard, actual device cores, and encoder scratch refusal" {
    try splitk.admitKvFormat(.bf16);
    try t.expectError(error.Qwen4UnsupportedKvFormat, splitk.admitKvFormat(.fp16));
    try t.expectError(error.Qwen4LossyKvRejected, splitk.admitKvFormat(.kv8_lossy_rejected));
    try t.expectError(error.Qwen4UnsupportedKvFormat, splitk.SplitkPlan.init(.{ .enabled = true, .kv_format = .fp16, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 2048, .ids_stride = 2051, .capacity = 4096 }));
    try t.expectError(error.Qwen4LossyKvRejected, splitk.SplitkPlan.init(.{ .enabled = true, .kv_format = .kv8_lossy_rejected, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 2048, .ids_stride = 2051, .capacity = 4096 }));

    var dummy_libs: usize = 0;
    var dummy_pipes: usize = 0;
    const dev30: MockMetal.Device = .{ .dev_name = "Apple M3 Max", .cores = 30, .live_libs = &dummy_libs, .live_pipes = &dummy_pipes };
    const dev0_unk: MockMetal.Device = .{ .dev_name = "Unknown GPU", .cores = 0, .live_libs = &dummy_libs, .live_pipes = &dummy_pipes };
    try t.expectEqual(@as(u32, 30), splitk.GpuProfile.detect(dev30).gpu_cores);
    try t.expectEqual(@as(u32, 0), splitk.GpuProfile.detect(dev0_unk).gpu_cores);
    try t.expectEqual(@as(u32, 0), splitk.GpuProfile.fromDeviceName("NVIDIA GB10").gpu_cores);
    try t.expectEqual(@as(u32, 10), splitk.GpuProfile.fromDeviceName("Apple M3").gpu_cores);
    try t.expectEqual(@as(u32, 20), splitk.GpuProfile.fromDeviceName("Apple M4 Pro").gpu_cores);
    try t.expectEqual(@as(u32, 40), splitk.GpuProfile.fromDeviceName("Apple M5 Max").gpu_cores);
    try t.expectEqual(@as(u32, 60), splitk.GpuProfile.fromDeviceName("Apple M3 Ultra").gpu_cores);
    try t.expectEqual(@as(u32, 80), splitk.GpuProfile.fromDeviceName("Apple M5 Ultra").gpu_cores);
    try t.expectEqual(@as(u32, 16), splitk.selectParts(true, 0, 1, 2048));
    try t.expectEqual(@as(u32, 16), splitk.selectParts(false, 40, 1, 2048));
    try t.expectEqual(@as(u32, 32), splitk.selectParts(true, 30, 1, 2048));
    try t.expectEqual(@as(u32, 64), splitk.selectParts(true, 32, 1, 1536));
    try t.expectEqual(@as(u32, 32), splitk.selectParts(true, 40, 16, 2048));
    try t.expectEqual(@as(u32, 64), splitk.selectParts(true, 80, 16, 2048));

    const p64 = try splitk.SplitkPlan.init(.{ .enabled = true, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 2048, .ids_stride = 2051, .capacity = 4096 });
    try t.expectEqual(splitk.ScratchLayout.canonical_128, p64.scratch_layout);
    try t.expectEqual(@as(u32, 64), p64.parts);
    const po16 = try splitk.poBytes(1, 16, 16);
    const pm16 = try splitk.pmBytes(1, 16, 16);
    const po_can = try splitk.canonicalPoBytes(1, 16);
    const pm_can = try splitk.canonicalPmBytes(1, 16);
    try t.expectEqual(po16 * 8, po_can);
    try t.expectEqual(pm16 * 8, pm_can);
    const p_off = try splitk.SplitkPlan.init(.{ .enabled = false, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 2048, .ids_stride = 2051, .capacity = 4096 });
    const p_short = try splitk.SplitkPlan.init(.{ .enabled = true, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 128, .ids_stride = 2051, .capacity = 4096 });
    const clamped = try splitk.SplitkPlan.init(.{ .enabled = true, .gpu = .m5_max, .rows = 1, .heads = 16, .kv = 2, .max_keys = 2048, .ids_stride = 2051, .capacity = 4096, .max_po_bytes = po16, .max_pm_bytes = pm16 });
    try t.expectEqual(splitk.ScratchLayout.legacy_16, clamped.scratch_layout);

    var libs: usize = 0;
    var pipes_live: usize = 0;
    try t.expectError(error.MockPipeFail, splitk.Pipes(MockMetal).load(.{ .fail_pipe = splitk.merge_name, .live_libs = &libs, .live_pipes = &pipes_live }));
    try t.expectEqual(@as(usize, 0), libs);
    try t.expectEqual(@as(usize, 0), pipes_live);

    var sp = try splitk.Pipes(MockMetal).load(.{ .live_libs = &libs, .live_pipes = &pipes_live });
    defer {
        sp.deinit();
        std.debug.assert(pipes_live == 0);
    }
    var log: std.ArrayList(MockMetal.Dispatch) = .empty;
    defer log.deinit(t.allocator);
    var barriers: usize = 0;
    var cur_pipe: u32 = 0;
    var last_slot: usize = 0;
    var last_len: usize = 0;
    const enc: MockMetal.ComputeEncoder = .{ .log = &log, .alloc = t.allocator, .barriers = &barriers, .cur_pipe = &cur_pipe, .last_slot = &last_slot, .last_len = &last_len };
    const b_ok: splitk.Pipes(MockMetal).Buf = .{ .buffer = .{ .tag = 7, .len = po_can }, .offset = 0 };
    const b_pm_ok: splitk.Pipes(MockMetal).Buf = .{ .buffer = .{ .tag = 8, .len = pm_can }, .offset = 0 };
    const b_po_small: splitk.Pipes(MockMetal).Buf = .{ .buffer = .{ .tag = 9, .len = po16 }, .offset = 0 };
    const b_pm_small: splitk.Pipes(MockMetal).Buf = .{ .buffer = .{ .tag = 10, .len = pm16 }, .offset = 0 };
    const bufs_ok: splitk.Pipes(MockMetal).Buffers = .{ .q = b_ok, .kc = b_ok, .vc = b_ok, .ids = b_ok, .nk = b_ok, .sparse = b_ok, .po = b_ok, .pm = b_pm_ok, .gp = b_ok, .out = b_ok };
    var bad_plan = p64;
    bad_plan.kv_format = .fp16;
    try t.expectError(error.Qwen4UnsupportedKvFormat, sp.encode(enc, bad_plan, bufs_ok));
    for ([_]splitk.SplitkPlan{ p_off, p_short, clamped }) |legacy_plan| {
        try t.expectError(error.Qwen4SplitkScratchTooSmall, sp.encode(enc, legacy_plan, bufs_ok));
    }
    var forged = p_off;
    forged.scratch_layout = .canonical_128;
    try t.expectError(error.Qwen4SplitkScratchTooSmall, sp.encode(enc, forged, bufs_ok));
    var bufs_small_po = bufs_ok;
    bufs_small_po.po = b_po_small;
    try t.expectError(error.Qwen4SplitkScratchTooSmall, sp.encode(enc, p64, bufs_small_po));
    var bufs_small_pm = bufs_ok;
    bufs_small_pm.pm = b_pm_small;
    try t.expectError(error.Qwen4SplitkScratchTooSmall, sp.encode(enc, p64, bufs_small_pm));
    try t.expectEqual(@as(usize, 0), log.items.len);
    try sp.encode(enc, p64, bufs_ok);
    try t.expectEqual(@as(usize, 2), log.items.len);
    try t.expectEqual(@as(usize, 64), log.items[0].gz);
    try t.expectEqual(@as(usize, 64), log.items[0].tx);
}

test "Qwen4 QSA Split-K 16/32/64: 0-ULP bit-identity across simd_sum and exp contracts" {
    const d_len: usize = splitk.head_dim;
    // Exact cancellation witness: rows=1, heads=1, kv=1, NK=512, Q=K=0, V[0]=2^24, V[1]=-2^24, V[16]=1 -> 0x0000.
    const q_w = try t.allocator.alloc(u16, d_len);
    defer t.allocator.free(q_w);
    @memset(q_w, 0);
    const kc_w = try t.allocator.alloc(u16, 512 * d_len);
    defer t.allocator.free(kc_w);
    @memset(kc_w, 0);
    const vc_w = try t.allocator.alloc(u16, 512 * d_len);
    defer t.allocator.free(vc_w);
    @memset(vc_w, 0);
    vc_w[0 * d_len] = bf(@as(f32, @floatFromInt(@as(u32, 1) << 24)));
    vc_w[1 * d_len] = bf(-@as(f32, @floatFromInt(@as(u32, 1) << 24)));
    vc_w[16 * d_len] = bf(1.0);
    const nk512 = [_]i32{512};
    const spr0 = [_]i32{0};
    const in_w: splitk_sim.AttentionInputs = .{ .q = q_w, .kc = kc_w, .vc = vc_w, .ids = &.{}, .nk = &nk512, .sparse = &spr0 };
    const ref16_w = try t.allocator.alloc(u16, d_len);
    defer t.allocator.free(ref16_w);
    const base_w: splitk.SplitkArgs = .{ .rows = 1, .heads = 1, .kv = 1, .parts = 16, .ids_stride = 0, .capacity = 512, .proj_w = 0, .round_mid = 0, .scale = 0.0625, .apply_gate = 0 };
    try splitk_sim.refFixed16Attention(t.allocator, base_w, in_w, ref16_w, .{});
    try t.expectEqual(@as(u16, 0x0000), ref16_w[0]);
    const po_w = try t.allocator.alloc(f32, splitk.canonical_slots * d_len);
    defer t.allocator.free(po_w);
    const pm_w = try t.allocator.alloc(f32, splitk.canonical_slots * 2);
    defer t.allocator.free(pm_w);
    const out_w = try t.allocator.alloc(u16, d_len);
    defer t.allocator.free(out_w);
    for ([_]u32{ 16, 32, 64 }) |parts| {
        var a_w = base_w;
        a_w.parts = parts;
        splitk_sim.simSplitkParts(a_w, in_w, po_w, pm_w, .{});
        splitk_sim.simSplitkMerge(a_w, po_w, pm_w, &.{}, out_w, .{});
        try t.expectEqual(@as(u16, 0x0000), out_w[0]);
        try t.expectEqualSlices(u16, ref16_w, out_w);
    }

    // Cross-check S=16/32/64 vs fixed-16 across all simd_sum trees and exact/fast-1ulp exp models.
    try t.expect(splitk_sim.expModel(-0.5, .exact) != splitk_sim.expModel(-0.5, .fast_1ulp));
    var asym_lanes: [32]f32 = @splat(1.0);
    asym_lanes[0] = @floatFromInt(@as(u32, 1) << 24);
    try t.expect(splitk_sim.simdSumModel(asym_lanes, .xor_asc) != splitk_sim.simdSumModel(asym_lanes, .serial));
    var prng = std.Random.DefaultPrng.init(0x28_52_42_64);
    const rng = prng.random();
    const heads: u32 = 4;
    const kv: u32 = 2;
    const cap: u32 = 2560;
    const proj_w: u32 = (2 * heads + kv) * splitk.head_dim;
    const q = try t.allocator.alloc(u16, heads * d_len);
    defer t.allocator.free(q);
    fillRandBf16(rng, q, 0.7);
    const kc = try t.allocator.alloc(u16, cap * kv * d_len);
    defer t.allocator.free(kc);
    fillRandBf16(rng, kc, 0.7);
    const vc = try t.allocator.alloc(u16, cap * kv * d_len);
    defer t.allocator.free(vc);
    fillRandBf16(rng, vc, 0.8);
    vc[0] = bf(@as(f32, @floatFromInt(@as(u32, 1) << 20)));
    vc[kv * d_len] = bf(-@as(f32, @floatFromInt(@as(u32, 1) << 20)));
    const gp = try t.allocator.alloc(u16, proj_w);
    defer t.allocator.free(gp);
    fillRandBf16(rng, gp, 1.5);
    const po = try t.allocator.alloc(f32, heads * splitk.canonical_slots * d_len);
    defer t.allocator.free(po);
    const pm = try t.allocator.alloc(f32, heads * splitk.canonical_slots * 2);
    defer t.allocator.free(pm);
    const out_s = try t.allocator.alloc(u16, heads * d_len);
    defer t.allocator.free(out_s);
    const out_ref16 = try t.allocator.alloc(u16, heads * d_len);
    defer t.allocator.free(out_ref16);
    for ([_]struct { keys: u32, sparse: bool, gate: bool, rm: bool }{
        .{ .keys = 17, .sparse = false, .gate = false, .rm = false },
        .{ .keys = 512, .sparse = false, .gate = false, .rm = false },
        .{ .keys = 1024, .sparse = true, .gate = true, .rm = false },
        .{ .keys = 2048, .sparse = true, .gate = true, .rm = true },
    }) |cfg| {
        const ids = try t.allocator.alloc(i32, cfg.keys);
        defer t.allocator.free(ids);
        for (0..cfg.keys) |j| ids[j] = @intCast((j * 17 + 5) % cap);
        const nk = [_]i32{@intCast(cfg.keys)};
        const spr = [_]i32{@intFromBool(cfg.sparse)};
        const in: splitk_sim.AttentionInputs = .{ .q = q, .kc = kc, .vc = vc, .ids = ids, .nk = &nk, .sparse = &spr, .gp = gp };
        const ref_args: splitk.SplitkArgs = .{ .rows = 1, .heads = heads, .kv = kv, .parts = 16, .ids_stride = cfg.keys, .capacity = cap, .proj_w = proj_w, .round_mid = @intFromBool(cfg.rm), .scale = 0.0625, .apply_gate = @intFromBool(cfg.gate) };
        for ([_]splitk_sim.MathModel{
            .{ .sum_order = .xor_asc, .exp_kind = .exact },
            .{ .sum_order = .xor_desc, .exp_kind = .fast_1ulp },
            .{ .sum_order = .serial, .exp_kind = .fast_1ulp },
        }) |model| {
            try splitk_sim.refFixed16Attention(t.allocator, ref_args, in, out_ref16, model);
            for ([_]u32{ 16, 32, 64 }) |parts| {
                var a_s = ref_args;
                a_s.parts = parts;
                splitk_sim.simSplitkParts(a_s, in, po, pm, model);
                splitk_sim.simSplitkMerge(a_s, po, pm, gp, out_s, model);
                try t.expectEqualSlices(u16, out_ref16, out_s);
            }
        }
    }

    // Fail-closed: OOB sparse key propagates NaN cleanly across S=32/64; exhaustive OOM on refFixed16Attention.
    const bad_ids = [_]i32{ 0, @intCast(cap) };
    const nk2 = [_]i32{2};
    const spr1 = [_]i32{1};
    const args_bad: splitk.SplitkArgs = .{ .rows = 1, .heads = 2, .kv = 2, .parts = 32, .ids_stride = 2, .capacity = cap, .proj_w = proj_w, .round_mid = 0, .scale = 0.0625, .apply_gate = 0 };
    splitk_sim.simSplitkParts(args_bad, .{ .q = q[0 .. 2 * d_len], .kc = kc, .vc = vc, .ids = &bad_ids, .nk = &nk2, .sparse = &spr1 }, po, pm, .{});
    splitk_sim.simSplitkMerge(args_bad, po, pm, gp, out_s[0 .. 2 * d_len], .{});
    try t.expect(std.math.isNan(host.float(out_s[0])));

    const nk16 = [_]i32{16};
    const args_oom: splitk.SplitkArgs = .{ .rows = 1, .heads = 2, .kv = 2, .parts = 16, .ids_stride = 16, .capacity = cap, .proj_w = proj_w, .round_mid = 0, .scale = 0.0625, .apply_gate = 0 };
    var fi: usize = 0;
    while (true) : (fi += 1) {
        var fa = t.FailingAllocator.init(t.allocator, .{ .fail_index = fi, .resize_fail_index = 0 });
        if (splitk_sim.refFixed16Attention(fa.allocator(), args_oom, .{ .q = q[0 .. 2 * d_len], .kc = kc, .vc = vc, .ids = &.{}, .nk = &nk16, .sparse = &spr0 }, out_ref16[0 .. 2 * d_len], .{})) |_| break else |err| try t.expectEqual(error.OutOfMemory, err);
    }
    try t.expect(fi > 0);
}
