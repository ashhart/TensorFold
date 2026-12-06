//! CUDA TFQ3 grouped FP16 MMA MoE: accuracy vs scalar reference and byte-identical row/batch invariance.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const data = @import("tfq3_test_data.zig");
const fmt = cuda.tfq3_format;
const tf = cuda.tfq3;
const mma_mod = cuda.tfq3.moe_mma;

const dims: u32 = 2560;
const inter: u32 = 640;
const experts: u32 = 512;
const top_k: u32 = 10;
const slots: u32 = 11;
const skip_id: i32 = 512;
const unique_experts: usize = 6;

pub fn run(gpu: check.Gpu, kernels: *tf.Kernels, stream: cuda.Stream, tables: u64) !void {
    const a = gpu.gpa;
    try kernels.reserve(1024 * dims, 0, 1024 * top_k * inter);
    var exp_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer exp_mod.unload();
    const router = try cuda.grouped.Router.resolve(exp_mod);
    const mma = try mma_mod.Kernels.resolve(kernels.mod_moe);

    var unique_w_off: [unique_experts][3]u64 = undefined;
    var unique_s_off: [unique_experts][3]u32 = undefined;
    var wc: u64 = 0;
    var sc: u32 = 0;
    for (0..unique_experts) |u| {
        const bits: u32 = @intCast((u % 3) + 3);
        const gu_w = fmt.tensorWords(inter, dims, bits);
        const dn_w = fmt.tensorWords(dims, inter, bits);
        const gu_s: u32 = @intCast(fmt.tensorScales(inter, dims));
        const dn_s: u32 = @intCast(fmt.tensorScales(dims, inter));
        unique_w_off[u] = .{ wc, wc + gu_w, wc + 2 * gu_w };
        unique_s_off[u] = .{ sc, sc + gu_s, sc + 2 * gu_s };
        wc += 2 * gu_w + dn_w;
        sc += 2 * gu_s + dn_s;
    }

    var metas: [experts]fmt.TfpwExpertMeta = undefined;
    for (&metas, 0..) |*m, eid| {
        const u = eid % unique_experts;
        m.* = std.mem.zeroes(fmt.TfpwExpertMeta);
        m.b_bits = @intCast((u % 3) + 3);
        m.gate_word_off = unique_w_off[u][0];
        m.up_word_off = unique_w_off[u][1];
        m.down_word_off = unique_w_off[u][2];
        m.gate_sc_off = unique_s_off[u][0];
        m.up_sc_off = unique_s_off[u][1];
        m.down_sc_off = unique_s_off[u][2];
    }

    const words = try data.words(a, @intCast(wc));
    defer a.free(words);
    const scales = try data.scales(a, sc);
    defer a.free(scales);

    const max_m: usize = 1024;
    const x_host = try a.alloc(u16, max_m * dims);
    defer a.free(x_host);
    for (x_host, 0..) |*v, i| {
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + i / dims) % 37)) - 18)) / 64.0;
        v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
    }

    const picks = try a.alloc(i32, max_m * slots);
    defer a.free(picks);
    for (0..max_m) |row| {
        for (0..top_k) |s| {
            // Concentrate first 64 experts so BM=32 and BM=64 fill full & partial tiles cleanly.
            picks[row * slots + s] = @intCast(((row * 7 + s * 19 + (row / 3) * 13) % 64) + ((row / 64) % 8) * 64);
        }
        picks[row * slots + top_k] = skip_id;
    }

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(words));
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(scales));
    defer ds.free();
    var dm = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&metas));
    defer dm.free();
    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(x_host));
    defer dx.free();
    var dp = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(picks));
    defer dp.free();

    const max_pairs = max_m * slots;
    const max_e: usize = experts + 1;
    const nblk = (max_pairs + cuda.grouped.small - 1) / cuda.grouped.small;
    const max_items = cuda.grouped.maxItems(max_pairs, max_e, 16);
    var d_members = try cuda.DeviceBuffer.alloc(gpu.d, max_pairs * 4);
    defer d_members.free();
    var d_items = try cuda.DeviceBuffer.alloc(gpu.d, max_items * 3 * 4);
    defer d_items.free();
    var d_counts = try cuda.DeviceBuffer.alloc(gpu.d, 8);
    defer d_counts.free();
    var d_rank = try cuda.DeviceBuffer.alloc(gpu.d, max_pairs * 4);
    defer d_rank.free();
    var d_hist = try cuda.DeviceBuffer.alloc(gpu.d, nblk * max_e * 4);
    defer d_hist.free();
    var d_act = try cuda.DeviceBuffer.alloc(gpu.d, max_pairs * inter * 2);
    defer d_act.free();
    const plan: cuda.grouped.Plan = .{ .members = d_members.ptr, .items = d_items.ptr, .counts = d_counts.ptr, .rank = d_rank.ptr, .hist = d_hist.ptr };
    const layer: tf.MoeLayer = .{ .weights = dw.ptr, .scales = ds.ptr, .metas = dm.ptr, .tables = tables, .experts = experts, .dims = dims, .inter = inter };

    const row_bytes_f32: usize = slots * dims * 4;
    var d_ref = try cuda.DeviceBuffer.alloc(gpu.d, max_m * row_bytes_f32);
    defer d_ref.free();
    var d_mma16 = try cuda.DeviceBuffer.alloc(gpu.d, max_m * row_bytes_f32);
    defer d_mma16.free();
    var d_mma32 = try cuda.DeviceBuffer.alloc(gpu.d, max_m * row_bytes_f32);
    defer d_mma32.free();
    var d_mma64 = try cuda.DeviceBuffer.alloc(gpu.d, max_m * row_bytes_f32);
    defer d_mma64.free();

    // 1. Accuracy & tile parity across M = 1, 16, 32, 63, 64, 65, 256, 1024 (FP32 output).
    const test_ms = [_]usize{ 1, 16, 32, 63, 64, 65, 256, 1024 };
    var worst_abs: f64 = 0;
    var worst_cos: f64 = 1.0;
    for (test_ms) |m| {
        const bytes = m * row_bytes_f32;
        try d_ref.fill8(0x5a, stream.handle);
        try d_mma16.fill8(0x5a, stream.handle);
        try d_mma32.fill8(0x5a, stream.handle);
        try d_mma64.fill8(0x5a, stream.handle);
        try kernels.moe(stream, layer, dx.ptr, dims, dp.ptr, slots, d_ref.ptr, slots, m, top_k, 0.0, 1, true);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma16.ptr, slots, m, max_e, skip_id, .m16, 0.0, 1, true);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma32.ptr, slots, m, max_e, skip_id, .m32, 0.0, 1, true);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma64.ptr, slots, m, max_e, skip_id, .m64, 0.0, 1, true);
        try stream.synchronize();

        const ref_b = try a.alloc(u8, bytes);
        defer a.free(ref_b);
        const m16_b = try a.alloc(u8, bytes);
        defer a.free(m16_b);
        const m32_b = try a.alloc(u8, bytes);
        defer a.free(m32_b);
        const m64_b = try a.alloc(u8, bytes);
        defer a.free(m64_b);
        try d_ref.download(0, ref_b);
        try d_mma16.download(0, m16_b);
        try d_mma32.download(0, m32_b);
        try d_mma64.download(0, m64_b);

        // BM=16, BM=32, and BM=64 must be byte-identical (including untouched skip slot 10 sentinel bytes).
        try check.sameBytes("TFQ3 MoE MMA BM=16 vs BM=64", m16_b, m64_b);
        try check.sameBytes("TFQ3 MoE MMA BM=32 vs BM=64", m32_b, m64_b);

        const ref_f: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_b));
        const got_f: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, m64_b));
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (0..m) |row| {
            // Verify skip slot 10 stayed 0x5a untouched.
            const skip_off = (row * slots + top_k) * dims * 4;
            for (m64_b[skip_off..][0 .. dims * 4]) |byte| {
                try check.expect(byte == 0x5a, "TFQ3 MoE MMA overwrote skip slot at M={d} row={d}", .{ m, row });
            }
            for (0..top_k * dims) |j| {
                const idx = row * slots * dims + j;
                const rv: f64 = ref_f[idx];
                const gv: f64 = got_f[idx];
                const diff = @abs(rv - gv);
                if (diff > worst_abs) worst_abs = diff;
                dot += rv * gv;
                na += rv * rv;
                nb += gv * gv;
            }
        }
        const cos = dot / @sqrt(na * nb);
        if (cos < worst_cos) worst_cos = cos;
        try check.expect(cos >= 0.99999, "TFQ3 MoE MMA M={d} cos={d:.7} worst_abs={d:.6}", .{ m, cos, worst_abs });
    }

    // 2. BF16 output + clamped SwiGLU (act_mode=0, lim=7.0) + 5 byte-identical repeats on M=65.
    {
        const m: usize = 65;
        const bytes_bf16 = m * slots * dims * 2;
        const bytes_f32 = m * slots * dims * 4;
        try d_mma16.fill8(0x5a, stream.handle);
        try d_mma32.fill8(0x5a, stream.handle);
        try d_mma64.fill8(0x5a, stream.handle);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma16.ptr, slots, m, max_e, skip_id, .m16, 7.0, 0, false);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma32.ptr, slots, m, max_e, skip_id, .m32, 7.0, 0, false);
        try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma64.ptr, slots, m, max_e, skip_id, .m64, 7.0, 0, false);
        try stream.synchronize();
        const m16_b = try a.alloc(u8, bytes_bf16);
        defer a.free(m16_b);
        const m32_b = try a.alloc(u8, bytes_bf16);
        defer a.free(m32_b);
        const m64_b = try a.alloc(u8, bytes_bf16);
        defer a.free(m64_b);
        try d_mma16.download(0, m16_b);
        try d_mma32.download(0, m32_b);
        try d_mma64.download(0, m64_b);
        try check.sameBytes("TFQ3 MoE MMA BF16 clamped BM=16 vs BM=64", m16_b, m64_b);
        try check.sameBytes("TFQ3 MoE MMA BF16 clamped BM=32 vs BM=64", m32_b, m64_b);

        const rep0 = try a.alloc(u8, bytes_f32);
        defer a.free(rep0);
        const rep = try a.alloc(u8, bytes_f32);
        defer a.free(rep);
        for (0..5) |r| {
            try d_mma64.fill8(0x5a, stream.handle);
            try mma.run(kernels, router, stream, layer, dx.ptr, dims, dp.ptr, slots, plan, d_act.ptr, d_mma64.ptr, slots, m, max_e, skip_id, .m64, 0.0, 1, true);
            try stream.synchronize();
            try d_mma64.download(0, if (r == 0) rep0 else rep);
            if (r > 0) try check.sameBytes("TFQ3 MoE MMA 5x repeat", rep, rep0);
        }
    }

    // 3. Row-order / batch-invariance: M=1 solo vs shuffled 256-row batch must be byte-identical.
    {
        const n_inv: usize = 256;
        var d_solo = try cuda.DeviceBuffer.alloc(gpu.d, n_inv * row_bytes_f32);
        defer d_solo.free();
        try d_solo.fill8(0x5a, stream.handle);
        for (0..n_inv) |row| {
            try mma.run(kernels, router, stream, layer, dx.ptr + row * dims * 2, dims, dp.ptr + row * slots * 4, slots, plan, d_act.ptr, d_solo.ptr + row * row_bytes_f32, slots, 1, max_e, skip_id, .m64, 0.0, 1, true);
        }
        try stream.synchronize();
        const solo_b = try check.download(gpu, d_solo);
        defer a.free(solo_b);

        const shuf_x = try a.alloc(u16, n_inv * dims);
        defer a.free(shuf_x);
        const shuf_p = try a.alloc(i32, n_inv * slots);
        defer a.free(shuf_p);
        var perm: [n_inv]usize = undefined;
        for (0..n_inv) |i| {
            const src = (i * 73 + 19) % n_inv;
            perm[i] = src;
            @memcpy(shuf_x[i * dims ..][0..dims], x_host[src * dims ..][0..dims]);
            @memcpy(shuf_p[i * slots ..][0..slots], picks[src * slots ..][0..slots]);
        }
        var d_sx = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(shuf_x));
        defer d_sx.free();
        var d_sp = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(shuf_p));
        defer d_sp.free();

        for ([_]mma_mod.Tile{ .m16, .m32, .m64 }) |tile| {
            try d_mma64.fill8(0x5a, stream.handle);
            try mma.run(kernels, router, stream, layer, d_sx.ptr, dims, d_sp.ptr, slots, plan, d_act.ptr, d_mma64.ptr, slots, n_inv, max_e, skip_id, tile, 0.0, 1, true);
            try stream.synchronize();
            const got_b = try a.alloc(u8, n_inv * row_bytes_f32);
            defer a.free(got_b);
            try d_mma64.download(0, got_b);
            for (0..n_inv) |i| {
                const src = perm[i];
                try check.sameBytes("TFQ3 MoE MMA solo vs shuffled-256", got_b[i * row_bytes_f32 ..][0..row_bytes_f32], solo_b[src * row_bytes_f32 ..][0..row_bytes_f32]);
            }
        }
    }

    check.pass("TFQ3 MoE MMA: Flash Next 2560/640 3/4/5b mixed (M=1..1024), min_cos={d:.7}, max_abs={d:.6}, BM32==BM64 & solo==shuffled-256 byte-identical", .{ worst_cos, worst_abs });
}
