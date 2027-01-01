//! Exact FITQ 2.0 Metal 3.2/4.0 GPU contract: 0-ULP, 0B seam, 5/5 controls.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const exact = tf.fitq2_exact_nax_metal;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const ref = @import("metal_fitq2_exact_nax_ref.zig");

const opt_m32 = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };
const opt_m40 = M.CompileOptions{ .language = M.types.languageVersion(4, 0), .math_functions = .precise };
const randNext = ref.randNext;
const cpuOracleRow = ref.cpuOracleRow;
const equalBits = ref.equalBits;

fn bindBufs(e: anytype, bufs: []const R.Ref) void {
    for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, @intCast(i));
}

fn runAll16CodesAndAdv(a: std.mem.Allocator, device: M.Device, queue: M.Queue, has_nax: bool, n: u32) !void {
    var seed: u32 = 0x51C0DE17;
    const p_enc = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_encode_rows", opt_m32);
    defer p_enc.deinit();
    const p_red = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_reduce_sk", opt_m32);
    defer p_red.deinit();
    const p_fb = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_kulisch_fb", opt_m32);
    defer p_fb.deinit();
    const p_d5 = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_dec_fq5", opt_m32);
    defer p_d5.deinit();
    const p_d6 = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_dec_fq6", opt_m32);
    defer p_d6.deinit();
    const p_dg = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_dec_gen", opt_m32);
    defer p_dg.deinit();

    const m: u32 = 8;
    const k: u32 = 128;
    const x = try a.alloc(f32, m * k);
    defer a.free(x);
    for (0..k) |kk| {
        x[0 * k + kk] = @floatFromInt(@as(i32, @intCast(randNext(&seed) % 200)) - 100);
        x[1 * k + kk] = @as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 4096)) - 2048)) * 0.0625;
        x[2 * k + kk] = 0.0;
        x[3 * k + kk] = @bitCast(@as(u32, 0x00000001));
        x[4 * k + kk] = 1e-40;
        x[5 * k + kk] = if (kk == 0) 1e6 else if (kk == 1) 1e-6 else if (kk == 2) -1e6 else 0.0;
        x[6 * k + kk] = if (kk == 0) std.math.inf(f32) else if (kk == 1) -std.math.inf(f32) else 1.0;
        x[7 * k + kk] = if (kk == 0) std.math.nan(f32) else 1.0;
    }
    const s = try a.alloc(f32, n);
    defer a.free(s);
    for (s) |*v| v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 2000)) - 1000)) * 0.001) + 0.137;
    if (n != 64) {
        s[0] = std.math.inf(f32);
        s[1] = std.math.nan(f32);
    }
    const want = try a.alloc(f32, m * n);
    defer a.free(want);

    for (0..16) |ci| {
        const code: u32 = @intCast(ci);
        const wb = try exact.weightBytes(n, k, code);
        const pad_w = try a.alloc(u8, wb + 16);
        defer a.free(pad_w);
        for (pad_w) |*b| b.* = @truncate(randNext(&seed));
        const off: usize = if (code == 12 or code == 14) 0 else ((ci & 3) * 4);
        const w_slice = pad_w[off .. off + wb];
        for (0..m) |ri| try cpuOracleRow(a, x[ri * k .. (ri + 1) * k], w_slice, s, n, k, code, want[ri * n .. (ri + 1) * n]);

        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(x));
        const bw = try r.input(w_slice);
        const bs = try r.input(std.mem.sliceAsBytes(s));
        const bxs = try r.output(@as(usize, m) * k * 4);
        const bxi = try r.output(@as(usize, m) * k * 4);
        const bxlo = try r.output(@as(usize, m) * k * 2);
        const bxhi = try r.output(@as(usize, m) * k * 2);
        const bmeta = try r.output(@as(usize, m) * @sizeOf(exact.RowMeta));
        const by = try r.output(@as(usize, m) * n * 4);
        const bp = try r.output(@as(usize, m) * n * 4 * 8);
        const args = exact.ExactArgs{ .m = m, .n = n, .k = k, .code = code, .slices = 4, .split_k = 4, .top_k = 1, .flags = 0 };
        const dec_p = switch (code) {
            12 => p_d5,
            14 => p_d6,
            else => p_dg,
        };
        const pass = r.begin();
        pass.e.setPipeline(p_enc);
        bindBufs(pass.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        pass.e.setValue(args, 6);
        pass.e.dispatchGroups(M.Size.of((m + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(dec_p);
        bindBufs(pass.e, &.{ bw, bs, bxi, bxlo, bxhi, bmeta, by, bp });
        pass.e.setValue(args, 8);
        pass.e.dispatchGroups(M.Size.of((n + 31) / 32, args.split_k, 1), M.Size.of(32, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(p_red);
        bindBufs(pass.e, &.{ bp, bs, bmeta, by });
        pass.e.setValue(args, 4);
        pass.e.dispatchThreads(M.Size.of(m * n, 1, 1), M.Size.of(128, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(p_fb);
        bindBufs(pass.e, &.{ bx, bw, bs, bmeta, by });
        pass.e.setValue(args, 5);
        pass.e.dispatchThreads(M.Size.of(n, m, 1), M.Size.of(64, 1, 1));
        try r.finish(pass);
        if (!try r.intact()) return error.GuardCorrupt;
        const got_dec: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by, m * n * 4)));
        try equalBits(got_dec, want, "decode-vs-cpu-oracle");

        const by_fb = try r.output(@as(usize, m) * n * 4);
        var args_fb = args;
        args_fb.flags = 2;
        const pass_fb = r.begin();
        pass_fb.e.setPipeline(p_fb);
        bindBufs(pass_fb.e, &.{ bx, bw, bs, bmeta, by_fb });
        pass_fb.e.setValue(args_fb, 5);
        pass_fb.e.dispatchThreads(M.Size.of(n, m, 1), M.Size.of(64, 1, 1));
        try r.finish(pass_fb);
        if (!try r.intact()) return error.GuardCorrupt;
        const got_fb: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by_fb, m * n * 4)));
        try equalBits(got_fb, want, "kulisch-vs-cpu-oracle");

        if (has_nax) {
            const sym = exact.pickDenseNaxKernel(code, 4);
            const p_nax = try R.pipelineWith(device, sources.core_fitq2_exact_nax, sym, opt_m40);
            defer p_nax.deinit();
            const bm: usize = if (code == 12 or code == 14) 128 else 64;
            const nsg: usize = if (bm == 128) 8 else 4;
            const by_n = try r.output(@as(usize, m) * n * 4);
            const pass2 = r.begin();
            pass2.e.setPipeline(p_nax);
            bindBufs(pass2.e, &.{ bxs, bw, bs, bmeta, by_n });
            pass2.e.setValue(args, 5);
            pass2.e.dispatchGroups(M.Size.of((n + 63) / 64, (m + bm - 1) / bm, 1), M.Size.of(nsg * 32, 1, 1));
            pass2.e.barrier();
            pass2.e.setPipeline(p_fb);
            bindBufs(pass2.e, &.{ bx, bw, bs, bmeta, by_n });
            pass2.e.setValue(args, 5);
            pass2.e.dispatchThreads(M.Size.of(n, m, 1), M.Size.of(64, 1, 1));
            try r.finish(pass2);
            const got_nax: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by_n, m * n * 4)));
            try equalBits(got_nax, want, "nax-vs-cpu-oracle");
            try equalBits(got_nax, got_dec, "nax-vs-decode-0B");
        }
    }
    std.debug.print("PASS FITQ2 EXACT NAX all 16 codes + adversarial + misaligned: 0-ULP vs CPU Kulisch oracle\n", .{});
}

fn runRowParity(a: std.mem.Allocator, device: M.Device, queue: M.Queue) !void {
    const p_enc = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_encode_rows", opt_m32);
    defer p_enc.deinit();
    const p_d5 = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_dec_fq5", opt_m32);
    defer p_d5.deinit();
    const p_n5 = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_nax_fq5_s3_8sg", opt_m40);
    defer p_n5.deinit();
    const n: u32 = 64;
    const k: u32 = 256;
    const max_m: u32 = 2048;
    const wb = try exact.weightBytes(n, k, 12);
    const w = try a.alloc(u8, wb);
    defer a.free(w);
    const s = try a.alloc(f32, n);
    defer a.free(s);
    const x = try a.alloc(f32, max_m * k);
    defer a.free(x);
    var seed: u32 = 0xDEADBEEF;
    for (w) |*b| b.* = @truncate(randNext(&seed));
    for (s) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 1000)) - 500)) * 0.001 + 0.05;
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 2048)) - 1024)) * 0.125;

    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const bx = try r.input(std.mem.sliceAsBytes(x));
    const bw = try r.input(w);
    const bs = try r.input(std.mem.sliceAsBytes(s));
    const bxs = try r.output(@as(usize, max_m) * k * 3);
    const bxi = try r.output(@as(usize, max_m) * k * 4);
    const bxlo = try r.output(@as(usize, max_m) * k * 2);
    const bxhi = try r.output(@as(usize, max_m) * k * 2);
    const bmeta = try r.output(@as(usize, max_m) * @sizeOf(exact.RowMeta));
    const by_d = try r.output(@as(usize, max_m) * n * 4);
    const by_n = try r.output(@as(usize, max_m) * n * 4);
    const bp = try r.output(@as(usize, max_m) * n * 8);

    const enc_a = exact.ExactArgs{ .m = max_m, .n = n, .k = k, .code = 12, .slices = 3, .split_k = 1, .top_k = 1, .flags = 0 };
    const p1 = r.begin();
    p1.e.setPipeline(p_enc);
    bindBufs(p1.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
    p1.e.setValue(enc_a, 6);
    p1.e.dispatchGroups(M.Size.of((max_m + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
    p1.e.barrier();
    p1.e.setPipeline(p_d5);
    bindBufs(p1.e, &.{ bw, bs, bxi, bxlo, bxhi, bmeta, by_d, bp });
    p1.e.setValue(enc_a, 8);
    p1.e.dispatchGroups(M.Size.of((n + 31) / 32, 1, 1), M.Size.of(32, 1, 1));
    try r.finish(p1);
    const ref_dec = try a.dupe(u8, r.bytes(by_d, max_m * n * 4));
    defer a.free(ref_dec);

    const rows_list = [_]u32{ 1, 2, 4, 8, 32, 64, 65, 256, 512, 1024, 2048 };
    for (rows_list) |mr| {
        const na = exact.ExactArgs{ .m = mr, .n = n, .k = k, .code = 12, .slices = 3, .split_k = 1, .top_k = 1, .flags = 0 };
        const p2 = r.begin();
        p2.e.setPipeline(p_enc);
        bindBufs(p2.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        p2.e.setValue(na, 6);
        p2.e.dispatchGroups(M.Size.of((mr + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
        p2.e.barrier();
        p2.e.setPipeline(p_n5);
        bindBufs(p2.e, &.{ bxs, bw, bs, bmeta, by_n });
        p2.e.setValue(na, 5);
        p2.e.dispatchGroups(M.Size.of((n + 63) / 64, (mr + 127) / 128, 1), M.Size.of(256, 1, 1));
        try r.finish(p2);
        if (!std.mem.eql(u8, ref_dec[0 .. @as(usize, mr) * n * 4], r.bytes(by_n, @as(usize, mr) * n * 4))) {
            std.debug.print("FAIL row parity M={d}\n", .{mr});
            return error.ParityMismatch;
        }
    }
    std.debug.print("PASS FITQ2 EXACT NAX 0-byte seam parity rows=1,2,4,8,32,64,65,256,512,1024,2048\n", .{});
}

fn runMoeParity(a: std.mem.Allocator, device: M.Device, queue: M.Queue, has_nax: bool, n: u32) !void {
    const p_enc = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_encode_rows", opt_m32);
    defer p_enc.deinit();
    const p_md = try R.pipelineWith(device, sources.core_fitq2_exact_nax_moe, "tf_fq2_exact_moe_dec_fq3p5", opt_m32);
    defer p_md.deinit();
    const p_mr = try R.pipelineWith(device, sources.core_fitq2_exact_nax_moe, "tf_fq2_exact_moe_reduce_sk", opt_m32);
    defer p_mr.deinit();
    const e_cnt: u32 = 4;
    const top_k: u32 = 4;
    const k: u32 = 128;
    const eb = try exact.moeExpertBytes(n, k);
    const w = try a.alloc(u8, e_cnt * eb);
    defer a.free(w);
    const s = try a.alloc(f32, e_cnt * n);
    defer a.free(s);
    const x = try a.alloc(f32, top_k * k);
    defer a.free(x);
    const tids = [_]u32{ 3, 1, 0, 2 };
    const boff = [_]u32{ 0, 1, 2, 3 };
    const bcnt = [_]u32{ 1, 1, 1, 1 };
    const beid = [_]u32{ 3, 1, 0, 2 };
    const rids = [_]u32{ 0, 1, 2, 3 };
    var seed: u32 = 0xCAFEBABE;
    for (w) |*b| b.* = @truncate(randNext(&seed));
    for (s) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 1000)) - 500)) * 0.001 + 0.07;
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(randNext(&seed) % 2048)) - 1024)) * 0.125;
    if (n != 64) {
        @memset(x[0..@as(usize, k)], 0);
        const s0 = @as(usize, tids[0]) * n;
        s[s0] = std.math.inf(f32);
        s[s0 + 1] = std.math.nan(f32);
    }
    const want = try a.alloc(f32, top_k * n);
    defer a.free(want);
    for (0..top_k) |slot| {
        const eid = tids[slot];
        try cpuOracleRow(a, x[slot * k .. (slot + 1) * k], w[eid * eb .. (eid + 1) * eb], s[eid * n .. (eid + 1) * n], n, k, 9, want[slot * n .. (slot + 1) * n]);
    }
    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const bx = try r.input(std.mem.sliceAsBytes(x));
    const bw = try r.input(w);
    const bs = try r.input(std.mem.sliceAsBytes(s));
    const bt = try r.input(std.mem.sliceAsBytes(&tids));
    const bxs = try r.output(@as(usize, top_k) * k * 3);
    const bxi = try r.output(@as(usize, top_k) * k * 4);
    const bxlo = try r.output(@as(usize, top_k) * k * 2);
    const bxhi = try r.output(@as(usize, top_k) * k * 2);
    const bmeta = try r.output(@as(usize, top_k) * @sizeOf(exact.RowMeta));
    const by = try r.output(@as(usize, top_k) * n * 4);
    const bp = try r.output(@as(usize, top_k) * 8 * n * 8);
    const ea = exact.ExactArgs{ .m = top_k, .n = n, .k = k, .code = 9, .slices = 3, .split_k = 1, .top_k = top_k, .flags = 0 };
    const ma = exact.MoeExactArgs{ .m = top_k, .n = n, .k = k, .top_k = top_k, .num_experts = e_cnt, .slices = 3, .split_k = 8, .flags = 0 };
    const p1 = r.begin();
    p1.e.setPipeline(p_enc);
    bindBufs(p1.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
    p1.e.setValue(ea, 6);
    p1.e.dispatchGroups(M.Size.of((top_k + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
    p1.e.barrier();
    p1.e.setPipeline(p_md);
    bindBufs(p1.e, &.{ bw, bs, bt, bxi, bxlo, bxhi, bmeta, by, bp });
    p1.e.setValue(ma, 9);
    p1.e.dispatchGroups(M.Size.of((n + 63) / 64, ma.split_k, top_k), M.Size.of(64, 1, 1));
    p1.e.barrier();
    p1.e.setPipeline(p_mr);
    bindBufs(p1.e, &.{ bp, bs, bt, bmeta, by });
    p1.e.setValue(ma, 5);
    p1.e.dispatchThreads(M.Size.of(top_k * n, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(p1);
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by, top_k * n * 4)));
    try equalBits(got, want, "moe-decode-vs-cpu-oracle");
    if (has_nax) {
        const p_mn = try R.pipelineWith(device, sources.core_fitq2_exact_nax_moe, "tf_fq2_nax_moe_32x64_s3", opt_m40);
        defer p_mn.deinit();
        const bbo = try r.input(std.mem.sliceAsBytes(&boff));
        const bbc = try r.input(std.mem.sliceAsBytes(&bcnt));
        const bbe = try r.input(std.mem.sliceAsBytes(&beid));
        const bbr = try r.input(std.mem.sliceAsBytes(&rids));
        const by_n = try r.output(@as(usize, top_k) * n * 4);
        const p2 = r.begin();
        p2.e.setPipeline(p_mn);
        bindBufs(p2.e, &.{ bxs, bw, bs, bbo, bbc, bbe, bbr, bmeta, by_n });
        p2.e.setValue(ma, 9);
        p2.e.dispatchGroups(M.Size.of((n + 63) / 64, 1, 4), M.Size.of(128, 1, 1));
        try r.finish(p2);
        const got_n: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by_n, top_k * n * 4)));
        try equalBits(got_n, want, "moe-nax-vs-cpu-oracle");
    }
    std.debug.print("PASS FITQ2 EXACT NAX MOE fq3p5 decode sk=8 vs NAX vs CPU oracle (0B)\n", .{});
}

fn runControls(a: std.mem.Allocator, device: M.Device, queue: M.Queue) !void {
    var caught: usize = 0;
    const x = try a.alloc(f32, 128);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const s = try a.alloc(f32, 64);
    defer a.free(s);
    for (s) |*v| v.* = 0.25;
    const wb = try exact.weightBytes(64, 128, 12);
    const w = try a.alloc(u8, wb);
    defer a.free(w);
    @memset(w, 0x5A);
    const a0 = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 3, .split_k = 1, .top_k = 1, .flags = 0 };
    const a1 = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 3, .split_k = 1, .top_k = 1, .flags = 1 };

    const p_enc = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_encode_rows", opt_m32);
    defer p_enc.deinit();
    const p_ok = try R.pipelineWith(device, sources.core_fitq2_exact_nax, "tf_fq2_exact_dec_fq5", opt_m32);
    defer p_ok.deinit();

    // 1. BAD_REPEAT
    {
        const bad_src = try std.mem.concat(a, u8, &.{ "#define TF_FQ2_EXACT_CTL_BAD_REPEAT 1\n", sources.core_fitq2_exact_nax });
        defer a.free(bad_src);
        const p_bad = try R.pipelineWith(device, bad_src, "tf_fq2_exact_dec_fq5", opt_m32);
        defer p_bad.deinit();
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(x));
        const bw = try r.input(w);
        const bs = try r.input(std.mem.sliceAsBytes(s));
        const bxs = try r.output(128 * 3);
        const bxi = try r.output(128 * 4);
        const bxlo = try r.output(128 * 2);
        const bxhi = try r.output(128 * 2);
        const bmeta = try r.output(@sizeOf(exact.RowMeta));
        const by0 = try r.output(64 * 4);
        const by1 = try r.output(64 * 4);
        const bp = try r.output(64 * 8);
        const p = r.begin();
        p.e.setPipeline(p_enc);
        bindBufs(p.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        p.e.setValue(a0, 6);
        p.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
        p.e.barrier();
        p.e.setPipeline(p_bad);
        bindBufs(p.e, &.{ bw, bs, bxi, bxlo, bxhi, bmeta, by0, bp });
        p.e.setValue(a0, 8);
        p.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(32, 1, 1));
        p.e.barrier();
        p.e.setBuffer(by1.buf, by1.off, 6);
        p.e.setValue(a1, 8);
        p.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(32, 1, 1));
        try r.finish(p);
        if (!std.mem.eql(u8, r.bytes(by0, 64 * 4), r.bytes(by1, 64 * 4))) caught += 1;
    }

    // 2. MUTATE_IN
    {
        const bad_src = try std.mem.concat(a, u8, &.{ "#define TF_FQ2_EXACT_CTL_MUTATE_IN 1\n", sources.core_fitq2_exact_nax });
        defer a.free(bad_src);
        const p_bad = try R.pipelineWith(device, bad_src, "tf_fq2_exact_encode_rows", opt_m32);
        defer p_bad.deinit();
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(x));
        const before = try a.dupe(u8, try r.inputBytes());
        defer a.free(before);
        const bxs = try r.output(128 * 3);
        const bxi = try r.output(128 * 4);
        const bxlo = try r.output(128 * 2);
        const bxhi = try r.output(128 * 2);
        const bmeta = try r.output(@sizeOf(exact.RowMeta));
        const p = r.begin();
        p.e.setPipeline(p_bad);
        bindBufs(p.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        p.e.setValue(a0, 6);
        p.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
        try r.finish(p);
        if (!std.mem.eql(u8, before, try r.inputBytes())) caught += 1;
    }

    // 3. ALIAS guard via encodeDenseDecode with real Metal buffers + zero-call encoder
    {
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(x));
        const Mock = struct {
            calls: usize = 0,
            pub fn setPipeline(self: *@This(), _: anytype) void {
                self.calls += 1;
            }
            pub fn setBuffer(self: *@This(), _: anytype, _: usize, _: usize) void {
                self.calls += 1;
            }
            pub fn setBytes(self: *@This(), _: []const u8, _: usize) void {
                self.calls += 1;
            }
            pub fn memoryBarrierBuffers(self: *@This()) void {
                self.calls += 1;
            }
            pub fn dispatchThreadgroups(self: *@This(), _: anytype, _: anytype) void {
                self.calls += 1;
            }
            pub fn dispatchThreads(self: *@This(), _: anytype, _: anytype) void {
                self.calls += 1;
            }
        };
        var mock = Mock{};
        const h = bx.buf.id;
        const err = exact.encodeDenseDecode(&mock, p_ok, p_ok, h, h, h, h, h, h, h, h, a0);
        if (err == exact.Error.AliasedBuffer and mock.calls == 0) caught += 1;
    }

    // 4. FLUSH_NF
    {
        const bad_src = try std.mem.concat(a, u8, &.{ "#define TF_FQ2_EXACT_CTL_FLUSH_NF 1\n", sources.core_fitq2_exact_nax });
        defer a.free(bad_src);
        const p_bad = try R.pipelineWith(device, bad_src, "tf_fq2_exact_kulisch_fb", opt_m32);
        defer p_bad.deinit();
        const xnf = try a.dupe(f32, x);
        defer a.free(xnf);
        xnf[0] = std.math.inf(f32);
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(xnf));
        const bw = try r.input(w);
        const bs = try r.input(std.mem.sliceAsBytes(s));
        const bxs = try r.output(128 * 3);
        const bxi = try r.output(128 * 4);
        const bxlo = try r.output(128 * 2);
        const bxhi = try r.output(128 * 2);
        const bmeta = try r.output(@sizeOf(exact.RowMeta));
        const by = try r.output(64 * 4);
        const p = r.begin();
        p.e.setPipeline(p_enc);
        bindBufs(p.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        p.e.setValue(a0, 6);
        p.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
        p.e.barrier();
        p.e.setPipeline(p_bad);
        bindBufs(p.e, &.{ bx, bw, bs, bmeta, by });
        p.e.setValue(a0, 5);
        p.e.dispatchThreads(M.Size.of(64, 1, 1), M.Size.of(64, 1, 1));
        try r.finish(p);
        const out: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(by, 64 * 4)));
        if (out[0] == 0.0) caught += 1;
    }

    // 5. BAD_ACC
    {
        const bad_src = try std.mem.concat(a, u8, &.{ "#define TF_FQ2_EXACT_CTL_BAD_ACC 1\n", sources.core_fitq2_exact_nax });
        defer a.free(bad_src);
        const p_bad = try R.pipelineWith(device, bad_src, "tf_fq2_exact_dec_fq5", opt_m32);
        defer p_bad.deinit();
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const bx = try r.input(std.mem.sliceAsBytes(x));
        const bw = try r.input(w);
        const bs = try r.input(std.mem.sliceAsBytes(s));
        const bxs = try r.output(128 * 3);
        const bxi = try r.output(128 * 4);
        const bxlo = try r.output(128 * 2);
        const bxhi = try r.output(128 * 2);
        const bmeta = try r.output(@sizeOf(exact.RowMeta));
        const by_ok = try r.output(64 * 4);
        const by_bad = try r.output(64 * 4);
        const bp = try r.output(64 * 8);
        const p = r.begin();
        p.e.setPipeline(p_enc);
        bindBufs(p.e, &.{ bx, bxs, bxi, bxlo, bxhi, bmeta });
        p.e.setValue(a0, 6);
        p.e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(128, 1, 1));
        p.e.barrier();
        p.e.setPipeline(p_ok);
        bindBufs(p.e, &.{ bw, bs, bxi, bxlo, bxhi, bmeta, by_ok, bp });
        p.e.setValue(a0, 8);
        p.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(32, 1, 1));
        p.e.barrier();
        p.e.setPipeline(p_bad);
        p.e.setBuffer(by_bad.buf, by_bad.off, 6);
        p.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(32, 1, 1));
        try r.finish(p);
        if (!std.mem.eql(u8, r.bytes(by_ok, 64 * 4), r.bytes(by_bad, 64 * 4))) caught += 1;
    }

    if (caught != 5) return error.ControlMissed;
    std.debug.print("PASS FITQ2 EXACT NAX controls: {d}/5 red as planted\n", .{caught});
}

pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |name| {
        if (!std.mem.eql(u8, name, "fitq2_exact_nax") and !std.mem.eql(u8, name, "fitq2") and
            !std.mem.startsWith(u8, name, "Metal FITQ2 EXACT") and !std.mem.startsWith(u8, name, "Metal FITQ2 NAX")) return;
    }
    const has_nax = device.tensorUnits();
    try ref.selfCheckSubSh128();
    try ref.selfCheckZeroNonFinite();
    try runAll16CodesAndAdv(a, device, queue, has_nax, 64);
    try runAll16CodesAndAdv(a, device, queue, has_nax, 80);
    if (has_nax) try runRowParity(a, device, queue);
    try runMoeParity(a, device, queue, has_nax, 64);
    try runMoeParity(a, device, queue, has_nax, 80);
    try runControls(a, device, queue);
}
