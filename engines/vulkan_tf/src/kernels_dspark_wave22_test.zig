const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_dspark.zig");
const common = @import("kernels_dspark_common.zig");
const RANK = common.RANK;
const RNN_WIDTH = common.RNN_WIDTH;
const RECURRENT_GROUPS = common.RECURRENT_GROUPS;
const buildDsparkRecurrentStep = owner.buildDsparkRecurrentStep;
const validateWithKhronosSpirvVal = owner.validateWithKhronosSpirvVal;

const validate_mod = @import("kernels_dspark_validate_test.zig");
const validateDeepModule = validate_mod.validateDeepModule;
const findSpirvValPath = validate_mod.findSpirvValPath;

test "wave22 16-wg wave32 recurrent step spirv contract and cpu parity" {
    const a = std.testing.allocator;
    const words = try buildDsparkRecurrentStep(a);
    defer a.free(words);

    try validateDeepModule(a, words, .{ 32, 8, 1 }, 9);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    var lds_bytes: u64 = 0;
    var total_barriers: u32 = 0;
    var loop_barriers: u32 = 0;
    var loop_merge_lbl: u32 = 0;
    var in_loop = false;
    var shuffle_xor_count: u32 = 0;
    var shuffle_xor_mask16: u32 = 0;
    var has_cap_gnu = false;
    var has_cap_shuffle = false;
    var has_const_16 = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.capability => {
                if (wc == 2) {
                    if (inst[1] == spv.Cap.group_non_uniform) has_cap_gnu = true;
                    if (inst[1] == spv.Cap.group_non_uniform_shuffle) has_cap_shuffle = true;
                }
            },
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                    if (inst[3] == RECURRENT_GROUPS) has_const_16 = true;
                }
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    lds_bytes += type_size[ptr_pointee[inst[1]]];
                }
            },
            spv.Op.loop_merge => {
                if (wc >= 3) {
                    loop_merge_lbl = inst[1];
                    in_loop = true;
                }
            },
            spv.Op.label => {
                if (in_loop and inst[1] == loop_merge_lbl) in_loop = false;
            },
            spv.Op.control_barrier => {
                total_barriers += 1;
                if (in_loop) loop_barriers += 1;
            },
            spv.Op.group_non_uniform_shuffle_xor => {
                shuffle_xor_count += 1;
                if (wc >= 6 and const_u32[inst[5]] == 16) shuffle_xor_mask16 += 1;
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expectEqual(@as(u64, 3584), lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), total_barriers);
    try std.testing.expectEqual(@as(u32, 0), loop_barriers);
    try std.testing.expectEqual(@as(u32, 3), shuffle_xor_count);
    try std.testing.expectEqual(@as(u32, 3), shuffle_xor_mask16);
    try std.testing.expect(has_cap_gnu);
    try std.testing.expect(has_cap_shuffle);
    try std.testing.expect(has_const_16);

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "recurrent_step_w22", words);
    }

    // Full 16-WG CPU simulation vs exact F32 reference across normal, extreme clamp, and early-exit cases.
    const sim = struct {
        fn safeTanh(x: f32) f32 {
            return std.math.tanh(std.math.clamp(x, @as(f32, -15.0), @as(f32, 15.0)));
        }
        fn sigmoid(x: f32) f32 {
            return 1.0 / (1.0 + @exp(-x));
        }
        fn f16ToF32(bits: u16) f32 {
            return @floatCast(@as(f16, @bitCast(bits)));
        }
        fn f32ToF16(v: f32) u16 {
            return @bitCast(@as(f16, @floatCast(v)));
        }

        fn runKernel16Wg(
            state: *const [RANK]f32,
            kappa: *const [RNN_WIDTH]f32,
            rnn_rec_f16: []const u16,
            markov_w1_f16: []const u16,
            held: []const u32,
            reach: [2]f32,
            step: u32,
            next_state: *[RANK]f32,
            lambda_out: *[RANK]f32,
            ch_writes: *[RANK]u32,
            kd_visits: []u32,
        ) void {
            if (step > 0 and reach[0] < reach[1]) return;
            const tok = held[step];
            for (0..RECURRENT_GROUPS) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                var sh_sm: [RANK * 2]f32 = undefined;
                var sh_red: [8 * 3 * 16]f32 = @splat(0.0);

                for (0..8) |ly_u| {
                    for (0..32) |lx_u| {
                        const tid = ly_u * 32 + lx_u;
                        sh_sm[tid] = state[tid];
                        sh_sm[RANK + tid] = f16ToF32(markov_w1_f16[@as(usize, tok) * RANK + tid]);
                    }
                }

                var partial: [8][32][3]f32 = undefined;
                for (0..8) |ly_u| {
                    for (0..32) |lx_u| {
                        const lane_c = lx_u & 15;
                        const half_d = lx_u >> 4;
                        const i = @as(usize, wg_x) * 16 + lane_c;
                        const w16 = ly_u * 2 + half_d;
                        const d_start = w16 * 32;
                        const d_end = d_start + 32;
                        var vv = [3]f32{ 0.0, 0.0, 0.0 };
                        var d = d_start;
                        while (d < d_end) : (d += 2) {
                            kd_visits[i * (RANK * 2) + d] += 1;
                            kd_visits[i * (RANK * 2) + d + 1] += 1;
                            const sv0 = sh_sm[d];
                            const sv1 = sh_sm[d + 1];
                            const row0 = d * RNN_WIDTH + i;
                            const row1 = (d + 1) * RNN_WIDTH + i;
                            inline for (0..3) |p| {
                                const w0 = f16ToF32(rnn_rec_f16[row0 + p * RANK]);
                                const w1 = f16ToF32(rnn_rec_f16[row1 + p * RANK]);
                                vv[p] = @mulAdd(f32, sv1, w1, @mulAdd(f32, sv0, w0, vv[p]));
                            }
                        }
                        partial[ly_u][lx_u] = vv;
                    }
                }

                for (0..8) |ly_u| {
                    for (0..16) |lx_u| {
                        inline for (0..3) |p| {
                            const v_fold = partial[ly_u][lx_u][p] + partial[ly_u][lx_u ^ 16][p];
                            sh_red[ly_u * 48 + p * 16 + lx_u] = v_fold;
                        }
                    }
                }

                for (0..16) |lx_u| {
                    const i = @as(usize, wg_x) * 16 + lx_u;
                    var sums: [3]f32 = undefined;
                    inline for (0..3) |p| {
                        var acc = sh_red[p * 16 + lx_u];
                        inline for (1..8) |w| {
                            acc += sh_red[w * 48 + p * 16 + lx_u];
                        }
                        sums[p] = acc + kappa[p * RANK + i];
                    }
                    const gamma = sigmoid(sums[0]);
                    const cand = safeTanh(sums[1]);
                    const keep = 1.0 - gamma;
                    next_state[i] = @mulAdd(f32, gamma, sh_sm[i], keep * cand);
                    lambda_out[i] = safeTanh(sums[2]);
                    ch_writes[i] += 1;
                }
            }
        }

        fn runRefF32(
            state: *const [RANK]f32,
            kappa: *const [RNN_WIDTH]f32,
            rnn_rec_f16: []const u16,
            markov_w1_f16: []const u16,
            tok: u32,
            next_state: *[RANK]f32,
            lambda_out: *[RANK]f32,
        ) void {
            var sm: [RANK * 2]f32 = undefined;
            for (0..RANK) |d| {
                sm[d] = state[d];
                sm[RANK + d] = f16ToF32(markov_w1_f16[@as(usize, tok) * RANK + d]);
            }
            for (0..RANK) |i| {
                var v = [3]f64{ 0.0, 0.0, 0.0 };
                for (0..RANK * 2) |d| {
                    const sv: f64 = @floatCast(sm[d]);
                    inline for (0..3) |p| {
                        const w: f64 = @floatCast(f16ToF32(rnn_rec_f16[d * RNN_WIDTH + p * RANK + i]));
                        v[p] += sv * w;
                    }
                }
                const v0: f32 = @floatCast(v[0] + @as(f64, kappa[i]));
                const v1: f32 = @floatCast(v[1] + @as(f64, kappa[RANK + i]));
                const v2: f32 = @floatCast(v[2] + @as(f64, kappa[RANK * 2 + i]));
                const gamma = sigmoid(v0);
                const cand = safeTanh(v1);
                next_state[i] = @mulAdd(f32, gamma, state[i], (1.0 - gamma) * cand);
                lambda_out[i] = safeTanh(v2);
            }
        }
    };

    const rnn_rec_f16 = try a.alloc(u16, (RANK * 2) * RNN_WIDTH);
    defer a.free(rnn_rec_f16);
    const num_toks: usize = 4;
    const markov_w1_f16 = try a.alloc(u16, num_toks * RANK);
    defer a.free(markov_w1_f16);
    const kd_visits = try a.alloc(u32, RANK * (RANK * 2));
    defer a.free(kd_visits);

    for (0..rnn_rec_f16.len) |idx| {
        const h: u32 = (@as(u32, @intCast(idx)) *% 2654435761 +% 1013904223) >> 16;
        const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 0.25;
        rnn_rec_f16[idx] = sim.f32ToF16(val);
    }
    for (0..markov_w1_f16.len) |idx| {
        const h: u32 = (@as(u32, @intCast(idx)) *% 747796405 +% 2891336453) >> 16;
        const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 1.2;
        markov_w1_f16[idx] = sim.f32ToF16(val);
    }

    const held = [_]u32{ 2, 0, 3, 1 };
    const cases = [_]struct { step: u32, kappa_scale: f32, state_scale: f32 }{
        .{ .step = 0, .kappa_scale = 0.8, .state_scale = 0.9 },
        .{ .step = 2, .kappa_scale = 18.0, .state_scale = 1.5 },
    };

    for (cases) |tc| {
        var state: [RANK]f32 = undefined;
        for (0..RANK) |i| {
            const h: u32 = ((@as(u32, @intCast(i)) + tc.step * 97) *% 1664525 +% 1013904223) >> 16;
            state[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * tc.state_scale;
        }
        var kappa: [RNN_WIDTH]f32 = undefined;
        for (0..RNN_WIDTH) |i| {
            const h: u32 = ((@as(u32, @intCast(i)) + tc.step * 53) *% 2246822519 +% 3266489917) >> 16;
            kappa[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * tc.kappa_scale;
        }

        var got_next: [RANK]f32 = @splat(0.0);
        var got_lam: [RANK]f32 = @splat(0.0);
        var ref_next: [RANK]f32 = @splat(0.0);
        var ref_lam: [RANK]f32 = @splat(0.0);
        var ch_writes: [RANK]u32 = @splat(0);
        @memset(kd_visits, 0);

        sim.runKernel16Wg(&state, &kappa, rnn_rec_f16, markov_w1_f16, &held, .{ 0.85, 0.05 }, tc.step, &got_next, &got_lam, &ch_writes, kd_visits);
        sim.runRefF32(&state, &kappa, rnn_rec_f16, markov_w1_f16, held[tc.step], &ref_next, &ref_lam);

        for (ch_writes) |cw| try std.testing.expectEqual(@as(u32, 1), cw);
        for (kd_visits) |kv| try std.testing.expectEqual(@as(u32, 1), kv);

        var max_err: f32 = 0.0;
        for (0..RANK) |i| {
            max_err = @max(max_err, @abs(got_next[i] - ref_next[i]));
            max_err = @max(max_err, @abs(got_lam[i] - ref_lam[i]));
        }
        try std.testing.expect(max_err < 1e-5);
    }

    // Verify dynamic early exit (step > 0 and reach[0] < reach[1]) skips all 16 WGs cleanly.
    var skip_next: [RANK]f32 = @splat(-7.5);
    var skip_lam: [RANK]f32 = @splat(9.25);
    var skip_writes: [RANK]u32 = @splat(0);
    const zero_state: [RANK]f32 = @splat(0.0);
    const zero_kappa: [RNN_WIDTH]f32 = @splat(0.0);
    @memset(kd_visits, 0);
    sim.runKernel16Wg(&zero_state, &zero_kappa, rnn_rec_f16, markov_w1_f16, &held, .{ 0.04, 0.05 }, 1, &skip_next, &skip_lam, &skip_writes, kd_visits);
    for (skip_writes) |cw| try std.testing.expectEqual(@as(u32, 0), cw);
    for (kd_visits) |kv| try std.testing.expectEqual(@as(u32, 0), kv);
    for (0..RANK) |i| {
        try std.testing.expectEqual(@as(f32, -7.5), skip_next[i]);
        try std.testing.expectEqual(@as(f32, 9.25), skip_lam[i]);
    }
}
