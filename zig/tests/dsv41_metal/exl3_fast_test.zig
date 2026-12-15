//! End-to-end DeepSeek-V4.1 EXL3 fast MoE + fused epilogues + gate_fast parity against the exact TwoSum layer.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");

const testing = std.testing;
extern "c" fn setenv(key: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(key: [*:0]const u8) c_int;

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn maxRelBf16(got: []const u16, want: []const u16) f32 {
    var mag: f32 = 1.0;
    for (want) |u| mag = @max(mag, @abs(bf16ToF32(u)));
    var worst: f32 = 0.0;
    for (got, want) |gu, wu| worst = @max(worst, @abs(bf16ToF32(gu) - bf16ToF32(wu)) / mag);
    return worst;
}

fn maxRelF32(got: []const f32, want: []const f32) f32 {
    var mag: f32 = 1.0;
    for (want) |w| mag = @max(mag, @abs(w));
    var worst: f32 = 0.0;
    for (got, want) |g, w| worst = @max(worst, @abs(g - w) / mag);
    return worst;
}

test "dsv41 metal exl3 fast: full layer (gate_fast + moe16/moe128 + fused epilogues) matches exact TwoSum layer" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 53);
    defer r.deinit();

    var p_w8 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = false });
    defer p_w8.deinit();
    var p_128 = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true, .exl3_moe128 = true });
    defer p_128.deinit();
    try testing.expect(!p_w8.x3.?.fast.?.prefer_moe128);
    try testing.expect(p_128.x3.?.fast.?.prefer_moe128);

    const p0: u32 = 1101;
    const w = &r.layers[1];
    const H = r.c.hidden;
    const E = r.c.experts;

    for ([_]u32{ 1, 5, 16 }) |rows| {
        fixture.fillInput(r, rows, 31 + rows);
        const x_in = try a.dupe(u16, r.io[0].slice(u16, rows * 4 * H));
        defer a.free(x_in);
        const pre_in = try a.dupe(f32, r.io[2].slice(f32, rows * 4));
        defer a.free(pre_in);
        try r.s.writeRows(&r.c, p0, rows);

        // 1. Exact TwoSum reference layer
        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            const ctx = r.ctx(&r.slot, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const ref_out = try a.dupe(u16, r.io[1].slice(u16, rows * 4 * H));
        defer a.free(ref_out);
        const ref_logits = try a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E]);
        defer a.free(ref_logits);

        // 2. Fast path with BOTH 16-col W=8 and 128-col moe128
        for ([_]struct { name: []const u8, p: *const pkg.pipelines.Pipelines }{
            .{ .name = "16-col W=8", .p = &p_w8 },
            .{ .name = "128-col moe128", .p = &p_128 },
        }) |mode| {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), x_in);
            @memcpy(r.io[2].slice(f32, rows * 4), pre_in);
            var ctx = r.ctx(&r.slot, p0, rows);
            ctx.p = mode.p;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();

            const got_out = r.io[1].slice(u16, rows * 4 * H);
            const got_logits = @as([*]const f32, @ptrCast(@alignCast(r.s.buf.contents() + r.s.logits.off)))[0 .. rows * E];
            const err_logits = maxRelF32(got_logits, ref_logits);
            const err_out = maxRelBf16(got_out, ref_out);
            std.debug.print("PASS dsv41 metal exl3 fast layer (rows={d}, {s}): gate_fast rel={e:.2}, stream rel={e:.2}\n", .{ rows, mode.name, err_logits, err_out });
            try testing.expect(err_logits < 1e-2);
            try testing.expect(err_out < if (rows >= 16) @as(f32, 5e-2) else @as(f32, 2e-2));
        }
    }
}

test "dsv41 metal exl3 fast: NAX m8 & p32 routed MoE (mul1_6, mul1_7, mul1_8) matches exact reference" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 59);
    defer r.deinit();

    var p_fast = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer p_fast.deinit();
    const x3p = &p_fast.x3.?;
    const fp = &x3p.fast.?;
    const nm = &x3p.nax_moe.?;

    const H: u32 = 256;
    const W: u32 = 256;
    const E: u32 = 4;
    const K: u32 = 2;

    for ([_]struct { halves: u16, book: pkg.weights_exl3.Book, kind: pkg.exl3_lane.x3_nax_moe.MoeKind }{
        .{ .halves = 4, .book = .mul1, .kind = .mul1_4 },
        .{ .halves = 4, .book = .mcg, .kind = .mcg_4 },
        .{ .halves = 5, .book = .mul1, .kind = .mul1_5 },
        .{ .halves = 5, .book = .mcg, .kind = .mcg_5 },
        .{ .halves = 6, .book = .mul1, .kind = .mul1_6 },
        .{ .halves = 6, .book = .mcg, .kind = .mcg_6 },
        .{ .halves = 7, .book = .mul1, .kind = .mul1_7 },
        .{ .halves = 7, .book = .mcg, .kind = .mcg_7 },
        .{ .halves = 8, .book = .mul1, .kind = .mul1_8 },
        .{ .halves = 8, .book = .mcg, .kind = .mcg_8 },
    }) |cfg| {
        const trellis_b = (H / 16) * (W / 16) * @as(usize, cfg.halves) * 16;
        const mat_stride = std.mem.alignForward(usize, trellis_b + (H + W) * 2, 256);
        const arena = try r.device.buffer(3 * E * mat_stride, mtl.ResourceOptions.shared);
        defer arena.deinit();
        const tbl = try r.device.buffer(3 * E * @sizeOf(pkg.weights_exl3.Descriptor), mtl.ResourceOptions.shared);
        defer tbl.deinit();

        var prng = std.Random.DefaultPrng.init(@as(u64, 0x5eed00) + cfg.halves);
        const rng = prng.random();
        const raw = arena.slice(u8, 3 * E * mat_stride);
        const descs = tbl.slice(pkg.weights_exl3.Descriptor, 3 * E);
        const inv_sqrt = @as(f16, @floatCast(1.0 / @sqrt(@as(f32, @floatFromInt(H)))));

        for (0..3 * E) |idx| {
            const off = idx * mat_stride;
            rng.bytes(raw[off .. off + trellis_b]);
            const su_off = off + trellis_b;
            const sv_off = su_off + H * 2;
            const su = @as([*]f16, @ptrCast(@alignCast(raw.ptr + su_off)))[0..H];
            const sv = @as([*]f16, @ptrCast(@alignCast(raw.ptr + sv_off)))[0..W];
            for (su) |*s| s.* = if (rng.boolean()) @as(f16, 1.0) else @as(f16, -1.0);
            for (sv) |*s| s.* = if (rng.boolean()) inv_sqrt else -inv_sqrt;
            const addr = arena.gpuAddress();
            const tile_n = @as(u64, cfg.halves) * 16;
            const tile_k = (W / 16) * tile_n;
            descs[idx] = .{
                .trellis = addr + off,
                .suh = addr + su_off,
                .svh = addr + sv_off,
                .bias = 0,
                .tile_k_stride = tile_k,
                .tile_n_stride = tile_n,
                .halves = cfg.halves,
                .codebook = @intCast(@backingInt(cfg.book)),
                .suh_signs = 0,
                .svh_signs = 0,
                .has_bias = 0,
            };
        }

        const one = E * @sizeOf(pkg.weights_exl3.Descriptor);
        const tables: pkg.experts_exl3.Tables = .{
            .gate = .{ .buf = tbl, .off = 0 },
            .up = .{ .buf = tbl, .off = one },
            .down = .{ .buf = tbl, .off = 2 * one },
            .count = E,
        };

        for ([_]u32{ 4, 12, 40 }) |rows| {
            const slots = rows * K;
            const in_buf = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer in_buf.deinit();
            const picks_buf = try r.device.buffer(slots * 4, mtl.ResourceOptions.shared);
            defer picks_buf.deinit();
            const wts_buf = try r.device.buffer(slots * 4, mtl.ResourceOptions.shared);
            defer wts_buf.deinit();
            const sh_buf = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer sh_buf.deinit();
            const out_nax = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer out_nax.deinit();
            const out_ref = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer out_ref.deinit();
            const scr_sz = try pkg.exl3_lane.naxMoeScratchBytes(H, W, slots);
            const scr_buf = try r.device.buffer(@max(scr_sz, try pkg.exl3_lane.scratchBytes(&r.c)), mtl.ResourceOptions.shared);
            defer scr_buf.deinit();

            for (in_buf.slice(u16, rows * H)) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) - 0.5)) >> 16);
            for (sh_buf.slice(u16, rows * H)) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) - 0.5)) >> 16);
            const picks = picks_buf.slice(u32, slots);
            const wts = wts_buf.slice(f32, slots);
            for (0..rows) |row| {
                for (0..K) |ki| {
                    picks[row * K + ki] = @intCast((row + ki) % E);
                    wts[row * K + ki] = 0.25 + 0.1 * @as(f32, @floatFromInt(ki));
                }
            }

            {
                const pass = fixture.Pass.begin(r.queue);
                pass.e.useResource(arena, mtl.ResourceUsage.read);
                try pkg.exl3_lane.expertsNax(fp, nm, cfg.kind, pass.e, .{ .buf = in_buf }, tables, .{ .buf = picks_buf }, .{ .buf = wts_buf }, .{ .buf = sh_buf }, .{ .buf = out_nax }, .{ .buf = scr_buf }, rows, H, W, K, r.c.swiglu_limit, true);
                try pass.finish();
            }

            {
                const cap = pkg.exl3_lane.fastMaxRows(K);
                var t: u32 = 0;
                while (t < rows) : (t += cap) {
                    const n = @min(cap, rows - t);
                    const pass = fixture.Pass.begin(r.queue);
                    pass.e.useResource(arena, mtl.ResourceUsage.read);
                    try pkg.exl3_lane.expertsFast(fp, pass.e, .{ .buf = in_buf, .off = t * H * 2 }, tables, .{ .buf = picks_buf, .off = t * K * 4 }, .{ .buf = wts_buf, .off = t * K * 4 }, .{ .buf = sh_buf, .off = t * H * 2 }, .{ .buf = out_ref, .off = t * H * 2 }, .{ .buf = scr_buf }, n, H, W, K, r.c.swiglu_limit, true);
                    try pass.finish();
                }
            }

            const err = maxRelBf16(out_nax.slice(u16, rows * H), out_ref.slice(u16, rows * H));
            std.debug.print("PASS dsv41 metal exl3 fast NAX MoE ({s}, rows={d}): rel={e:.2}\n", .{ @tagName(cfg.kind), rows, err });
            try testing.expect(err < 1e-2);
        }

        if (cfg.kind == .mcg_4 or cfg.kind == .mcg_5) {
            const rows: u32 = 600;
            const slots = rows * K;
            const in_buf = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer in_buf.deinit();
            const picks_buf = try r.device.buffer(slots * 4, mtl.ResourceOptions.shared);
            defer picks_buf.deinit();
            const wts_buf = try r.device.buffer(slots * 4, mtl.ResourceOptions.shared);
            defer wts_buf.deinit();
            const sh_buf = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer sh_buf.deinit();
            const eout_buf = try r.device.buffer(slots * H * 2, mtl.ResourceOptions.shared);
            defer eout_buf.deinit();
            const out_chk = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer out_chk.deinit();
            const out_ref = try r.device.buffer(rows * H * 2, mtl.ResourceOptions.shared);
            defer out_ref.deinit();
            const scr_sz = try pkg.exl3_lane.naxMoeChunkedScratchBytes(H, W, slots);
            const scr_buf = try r.device.buffer(@max(scr_sz, try pkg.exl3_lane.naxMoeScratchBytes(H, W, 512 * K)), mtl.ResourceOptions.shared);
            defer scr_buf.deinit();

            for (in_buf.slice(u16, rows * H)) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) - 0.5)) >> 16);
            for (sh_buf.slice(u16, rows * H)) |*v| v.* = @truncate(@as(u32, @bitCast(rng.float(f32) - 0.5)) >> 16);
            const picks = picks_buf.slice(u32, slots);
            const wts = wts_buf.slice(f32, slots);
            for (0..rows) |row| {
                for (0..K) |ki| {
                    picks[row * K + ki] = @intCast((row * 3 + ki) % E);
                    wts[row * K + ki] = 0.2 + 0.1 * @as(f32, @floatFromInt(ki));
                }
            }
            try testing.expect(pkg.exl3_lane.canNaxExpertsChunked(tables, H, W, K, rows, scr_buf.length(), eout_buf.length()));
            {
                const pass = fixture.Pass.begin(r.queue);
                pass.e.useResource(arena, mtl.ResourceUsage.read);
                try pkg.exl3_lane.expertsNaxChunked(fp, nm, cfg.kind, pass.e, .{ .buf = in_buf }, tables, .{ .buf = picks_buf }, .{ .buf = wts_buf }, .{ .buf = sh_buf }, .{ .buf = eout_buf }, .{ .buf = out_chk }, .{ .buf = scr_buf }, rows, H, W, K, r.c.swiglu_limit, true);
                try pass.finish();
            }
            {
                var t: u32 = 0;
                while (t < rows) : (t += 512) {
                    const n = @min(@as(u32, 512), rows - t);
                    const pass = fixture.Pass.begin(r.queue);
                    pass.e.useResource(arena, mtl.ResourceUsage.read);
                    try pkg.exl3_lane.expertsNax(fp, nm, cfg.kind, pass.e, .{ .buf = in_buf, .off = t * H * 2 }, tables, .{ .buf = picks_buf, .off = t * K * 4 }, .{ .buf = wts_buf, .off = t * K * 4 }, .{ .buf = sh_buf, .off = t * H * 2 }, .{ .buf = out_ref, .off = t * H * 2 }, .{ .buf = scr_buf }, n, H, W, K, r.c.swiglu_limit, true);
                    try pass.finish();
                }
            }
            const err = maxRelBf16(out_chk.slice(u16, rows * H), out_ref.slice(u16, rows * H));
            std.debug.print("PASS dsv41 metal exl3 fast NAX MoE chunked ({s}, rows={d}): rel={e:.2}\n", .{ @tagName(cfg.kind), rows, err });
            try testing.expect(err < 2e-3);
        }
    }
}

test "dsv41 metal exl3 fast: overlapped NAX + M=1 W=8 full layer matches exact TwoSum" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 67);
    defer r.deinit();

    var p_nax = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer p_nax.deinit();

    // Repack layer 1's dense EXL3 matrices so tryProjWave and tryOverlappedMoeNax both activate.
    const w = &r.layers[1];
    const m = &w.x3.?.m;
    var mats: std.ArrayList(pkg.exl3_lane.Matrix) = .empty;
    defer mats.deinit(a);
    try mats.appendSlice(a, &.{ m.wq_a, m.wkv, m.wq_b, m.wo_b, m.shared[0], m.shared[1], m.shared[2] });
    for (m.wo_a) |o| if (o) |x| try mats.append(a, x);
    if (m.comp_wkv) |x| try mats.append(a, x);
    if (m.comp_wgate) |x| try mats.append(a, x);
    if (m.ix_wk) |x| try mats.append(a, x);
    if (m.ix_wq_b) |x| try mats.append(a, x);
    try p_nax.x3.?.prepareNaxMatrices(a, testing.io, r.device, r.queue, mats.items);

    const p0: u32 = 1101;
    const H = r.c.hidden;
    for ([_]u32{ 1, 2, 5, 16, 32, 64 }) |rows| {
        fixture.fillInput(r, rows, 41 + rows);
        const x_in = try a.dupe(u16, r.io[0].slice(u16, rows * 4 * H));
        defer a.free(x_in);
        const pre_in = try a.dupe(f32, r.io[2].slice(f32, rows * 4));
        defer a.free(pre_in);
        try r.s.writeRows(&r.c, p0, rows);

        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            const ctx = r.ctx(&r.slot, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const ref_out = try a.dupe(u16, r.io[1].slice(u16, rows * 4 * H));
        defer a.free(ref_out);

        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), x_in);
            @memcpy(r.io[2].slice(f32, rows * 4), pre_in);
            var ctx = r.ctx(&r.slot, p0, rows);
            ctx.p = &p_nax;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const err = maxRelBf16(r.io[1].slice(u16, rows * 4 * H), ref_out);
        std.debug.print("PASS dsv41 metal exl3 fast overlapped NAX layer (rows={d}): stream rel={e:.2}\n", .{ rows, err });
        try testing.expect(err < if (rows >= 32) @as(f32, 5e-2) else @as(f32, 2e-2));
    }
}

test "dsv41 metal exl3 fast: wide H=2560 fused wob_out_postnorm + normq_rot_in matches exact TwoSum" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    c.hidden = 2560;
    const r = try fixture.Rig.initWith(a, testing.io, c, 2048, 71);
    defer r.deinit();

    var p_nax = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer p_nax.deinit();

    const w = &r.layers[1];
    const m = &w.x3.?.m;
    var mats: std.ArrayList(pkg.exl3_lane.Matrix) = .empty;
    defer mats.deinit(a);
    try mats.appendSlice(a, &.{ m.wq_a, m.wkv, m.wq_b, m.wo_b, m.shared[0], m.shared[1], m.shared[2] });
    for (m.wo_a) |o| if (o) |x| try mats.append(a, x);
    if (m.comp_wkv) |x| try mats.append(a, x);
    if (m.comp_wgate) |x| try mats.append(a, x);
    if (m.ix_wk) |x| try mats.append(a, x);
    if (m.ix_wq_b) |x| try mats.append(a, x);
    try p_nax.x3.?.prepareNaxMatrices(a, testing.io, r.device, r.queue, mats.items);

    const p0: u32 = 1101;
    const H = r.c.hidden;
    for ([_]u32{ 1, 5 }) |rows| {
        fixture.fillInput(r, rows, 83 + rows);
        const x_in = try a.dupe(u16, r.io[0].slice(u16, rows * 4 * H));
        defer a.free(x_in);
        const pre_in = try a.dupe(f32, r.io[2].slice(f32, rows * 4));
        defer a.free(pre_in);
        try r.s.writeRows(&r.c, p0, rows);

        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            const ctx = r.ctx(&r.slot, p0, rows);
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const ref_out = try a.dupe(u16, r.io[1].slice(u16, rows * 4 * H));
        defer a.free(ref_out);

        {
            fixture.fillPast(&r.c, &r.slot, p0, 7);
            @memcpy(r.io[0].slice(u16, rows * 4 * H), x_in);
            @memcpy(r.io[2].slice(f32, rows * 4), pre_in);
            var ctx = r.ctx(&r.slot, p0, rows);
            ctx.p = &p_nax;
            const pass = fixture.Pass.begin(r.queue);
            try pkg.layer.encode(&ctx, pass.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
            try pass.finish();
        }
        const err = maxRelBf16(r.io[1].slice(u16, rows * 4 * H), ref_out);
        std.debug.print("PASS dsv41 metal exl3 fast wide H=2560 fused postnorm (rows={d}): stream rel={e:.2}\n", .{ rows, err });
        try testing.expect(err < 2e-2);
    }
}

test "dsv41 metal exl3 fast: prompt_layer deq+NAX prefill (rows=600) matches exact TwoSum" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const rows: u32 = 600;
    const limit: u32 = 2048;
    const p0: u32 = 1024;
    const r = try fixture.Rig.initWith(a, testing.io, c, limit, 73);
    defer r.deinit();

    var p_nax = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer p_nax.deinit();

    const w = &r.layers[1];
    const m = &w.x3.?.m;
    var mats: std.ArrayList(pkg.exl3_lane.Matrix) = .empty;
    defer mats.deinit(a);
    try mats.appendSlice(a, &.{ m.wq_a, m.wkv, m.wq_b, m.wo_b, m.shared[0], m.shared[1], m.shared[2] });
    for (m.wo_a) |o| if (o) |x| try mats.append(a, x);
    if (m.comp_wkv) |x| try mats.append(a, x);
    if (m.comp_wgate) |x| try mats.append(a, x);
    if (m.ix_wk) |x| try mats.append(a, x);
    if (m.ix_wq_b) |x| try mats.append(a, x);
    try p_nax.x3.?.prepareNaxMatrices(a, testing.io, r.device, r.queue, mats.items);

    var s = try pkg.prompt_scratch.Scratch.init(r.device, &r.c, rows, 64, limit);
    defer s.deinit();
    try s.writeRows(&r.c, p0, rows, limit);
    const H = r.c.hidden;
    var io_bufs: [4]mtl.Buffer = undefined;
    const sizes = [4]usize{ rows * 8 * H, rows * 8 * H, rows * 16, rows * 16 };
    for (&io_bufs, sizes) |*b, n| b.* = try r.device.buffer(n, mtl.ResourceOptions.shared);
    defer for (&io_bufs) |*b| b.deinit();

    var rng = std.Random.DefaultPrng.init(0xD541_DE01);
    for (io_bufs[0].slice(u16, rows * 4 * H)) |*v| {
        const f: f32 = (rng.random().float(f32) - 0.5) * 2.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    for (io_bufs[2].slice(f32, rows * 4)) |*v| v.* = 0.25;
    const x_in = try a.dupe(u16, io_bufs[0].slice(u16, rows * 4 * H));
    defer a.free(x_in);
    const pre_in = try a.dupe(f32, io_bufs[2].slice(f32, rows * 4));
    defer a.free(pre_in);
    const io_ref: pkg.prompt_layer.Io = .{
        .x = .{ .buf = io_bufs[0] },
        .pre = .{ .buf = io_bufs[2] },
        .x_out = .{ .buf = io_bufs[1] },
        .pre_out = .{ .buf = io_bufs[3] },
    };

    // Direct per-kernel parity checks against exact TwoSum (isolated from discrete router/top-k tie flips).
    const test_x = try r.device.buffer(rows * 2048 * 2, mtl.ResourceOptions.shared);
    defer test_x.deinit();
    const out_a = try r.device.buffer(rows * 2048 * 4, mtl.ResourceOptions.shared);
    defer out_a.deinit();
    const out_b = try r.device.buffer(rows * 2048 * 4, mtl.ResourceOptions.shared);
    defer out_b.deinit();
    for (test_x.slice(u16, rows * 2048)) |*v| {
        const f: f32 = (rng.random().float(f32) - 0.5) * 2.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const np = &p_nax.x3.?.nax.?;
    for ([_]struct { name: []const u8, mat: pkg.exl3_lane.Matrix, f32o: bool }{
        .{ .name = "wq_a", .mat = m.wq_a, .f32o = false },
        .{ .name = "wkv", .mat = m.wkv, .f32o = false },
        .{ .name = "wq_b", .mat = m.wq_b, .f32o = false },
        .{ .name = "wo_b", .mat = m.wo_b, .f32o = false },
        .{ .name = "comp_wkv_f32", .mat = m.comp_wkv.?, .f32o = true },
    }) |tc| {
        const kind = pkg.exl3_lane.x3_nax.FastKind.from(tc.mat.codebook, tc.mat.width.halves) orelse continue;
        {
            const pass = fixture.Pass.begin(r.queue);
            try pkg.exl3_lane.proj(&r.p.x3.?, pass.e, tc.mat, .{ .buf = test_x }, .{ .buf = out_a }, rows, tc.f32o, s.x3);
            try pass.finish();
        }
        {
            const pass = fixture.Pass.begin(r.queue);
            try np.encodeDeqProj(pass.e, tc.mat, kind, .{ .buffer = test_x }, .{ .buffer = out_b }, .{ .buffer = s.x3.buf, .offset = s.x3.off }, rows, tc.f32o);
            try pass.finish();
        }
        const n_el = rows * tc.mat.n;
        const rel = if (tc.f32o) maxRelF32(out_b.slice(f32, n_el), out_a.slice(f32, n_el)) else maxRelBf16(out_b.slice(u16, n_el), out_a.slice(u16, n_el));
        std.debug.print("PASS dsv41 metal deq+NAX {s} ({s}, rows={d}): rel={e:.2}\n", .{ tc.name, @tagName(kind), rows, rel });
        try testing.expect(rel < 2e-2);
    }

    // Direct test on ALL FastKinds (mul1 & mcg, halves 6,7,8,10,12,16) + proj_rope + woa_actq + gateUp!
    const all_deq = [_]struct { book: pkg.exl3_fixture.Book, halves: u16 }{
        .{ .book = .mul1, .halves = 6 }, .{ .book = .mcg, .halves = 6 },
        .{ .book = .mul1, .halves = 7 }, .{ .book = .mul1, .halves = 8 },
        .{ .book = .mcg, .halves = 8 },  .{ .book = .mul1, .halves = 10 },
        .{ .book = .mcg, .halves = 10 }, .{ .book = .mul1, .halves = 12 },
        .{ .book = .mcg, .halves = 12 }, .{ .book = .mul1, .halves = 16 },
        .{ .book = .mcg, .halves = 16 },
    };
    for (all_deq) |dk| {
        const g_k: usize = 256;
        const g_n: usize = 256;
        const tr_bytes = (g_k / 16) * (g_n / 16) * 16 * @as(usize, dk.halves);
        const tr_b = try r.device.buffer(tr_bytes, mtl.ResourceOptions.shared);
        defer tr_b.deinit();
        const su_b = try r.device.buffer(g_k * 2, mtl.ResourceOptions.shared);
        defer su_b.deinit();
        const sv_b = try r.device.buffer(g_n * 2, mtl.ResourceOptions.shared);
        defer sv_b.deinit();
        pkg.exl3_fixture.draw(.words, g_k, tr_b.contents()[0..tr_bytes], rng.random());
        pkg.exl3_fixture.draw(.su, g_k, su_b.contents()[0 .. g_k * 2], rng.random());
        pkg.exl3_fixture.draw(.sv, g_k, sv_b.contents()[0 .. g_n * 2], rng.random());
        const mat: pkg.exl3_lane.Matrix = .{
            .trellis = .{ .buffer = tr_b },
            .suh = .{ .buffer = su_b },
            .svh = .{ .buffer = sv_b },
            .k = g_k,
            .n = g_n,
            .width = .{ .halves = dk.halves },
            .codebook = dk.book,
        };
        const kind = pkg.exl3_lane.x3_nax.FastKind.from(dk.book, dk.halves).?;
        {
            const pass = fixture.Pass.begin(r.queue);
            try pkg.exl3_lane.proj(&r.p.x3.?, pass.e, mat, .{ .buf = test_x }, .{ .buf = out_a }, rows, false, s.x3);
            try pass.finish();
        }
        {
            const pass = fixture.Pass.begin(r.queue);
            try np.encodeDeqProj(pass.e, mat, kind, .{ .buffer = test_x }, .{ .buffer = out_b }, .{ .buffer = s.x3.buf, .offset = s.x3.off }, rows, false);
            try pass.finish();
        }
        const rel = maxRelBf16(out_b.slice(u16, rows * g_n), out_a.slice(u16, rows * g_n));
        std.debug.print("PASS dsv41 metal deq+NAX kind={s} (rows={d}): rel={e:.2}\n", .{ @tagName(kind), rows, rel });
        try testing.expect(rel < 2e-2);
    }

    // Direct parity check of bf_gemm_rope, tryOutputDeqNax, tryGateUpDeqNax, and hc_mix_sgmm!
    {
        const mat_r = m.wq_b; // mul1_8 in fixture
        const pass1 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.proj(&r.p.x3.?, pass1.e, mat_r, .{ .buf = test_x }, .{ .buf = out_a }, rows, false, s.x3);
        try pkg.pipelines.glue.rope(&r.p.glue, pass1.e, .{ .buf = out_a }, .{ .buf = out_a }, s.metaAt(s.rec.pos), .{ .buf = r.tables.of(.compressed) }, rows, r.c.heads, r.c.head_dim, @intCast(r.tables.positions));
        try pass1.finish();
        const pass2 = fixture.Pass.begin(r.queue);
        const ran = try pkg.exl3_lane.tryProjRopeNax(&p_nax.x3.?.fast.?, np, &p_nax.x3.?.nax_map, pass2.e, mat_r, .{ .buf = test_x }, .{ .buf = out_b }, s.metaAt(s.rec.pos), .{ .buf = r.tables.of(.compressed) }, rows, r.c.head_dim, @intCast(r.tables.positions), s.x3);
        try testing.expect(ran);
        try pass2.finish();
        const rel = maxRelBf16(out_b.slice(u16, rows * mat_r.n), out_a.slice(u16, rows * mat_r.n));
        std.debug.print("PASS dsv41 metal deq+NAX proj_rope (rows={d}): rel={e:.2}\n", .{ rows, rel });
        try testing.expect(rel < 2e-2);
    }
    {
        const pass1 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.gateUp(&r.p.x3.?, pass1.e, m.shared[0], m.shared[2], .{ .buf = test_x }, .{ .buf = out_a }, .{ .buf = out_b }, rows, r.c.swiglu_limit, s.x3);
        try pass1.finish();
        const ref_gu = try a.dupe(u16, out_b.slice(u16, rows * m.shared[0].n));
        defer a.free(ref_gu);
        const pass2 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.gateUp(&p_nax.x3.?, pass2.e, m.shared[0], m.shared[2], .{ .buf = test_x }, .{ .buf = out_a }, .{ .buf = out_b }, rows, r.c.swiglu_limit, s.x3);
        try pass2.finish();
        const rel = maxRelBf16(out_b.slice(u16, rows * m.shared[0].n), ref_gu);
        std.debug.print("PASS dsv41 metal deq+NAX gateUp (rows={d}): rel={e:.2}\n", .{ rows, rel });
        try testing.expect(rel < 2e-2);
    }
    // Check prompt_layer stages up to .out (attention output, before discrete MoE router top-k flip)!
    const w0 = &r.layers[0];
    {
        fixture.fillPast(&r.c, &r.slot, p0, 11);
        const px: pkg.prompt_layer.Px = .{ .c = &r.c, .p = &r.p, .s = &s, .slot = &r.slot, .tables = &r.tables, .a = p0, .b = p0 + rows, .stop = .out };
        const pass = fixture.Pass.begin(r.queue);
        pkg.prompt_layer.encode(&px, pass.e, w0, io_ref, .{ .k = p0, .o = p0 }) catch |e| if (e != error.Stopped) return e;
        try pass.finish();
    }
    const ref_aout = try a.dupe(u16, s.buf.slice(u16, s.aout.off / 2 + rows * H)[s.aout.off / 2 ..]);
    defer a.free(ref_aout);
    const ref_q = try a.dupe(u16, s.buf.slice(u16, s.qrope.off / 2 + rows * r.c.heads * r.c.head_dim)[s.qrope.off / 2 ..]);
    defer a.free(ref_q);
    {
        fixture.fillPast(&r.c, &r.slot, p0, 11);
        @memcpy(io_bufs[0].slice(u16, rows * 4 * H), x_in);
        @memcpy(io_bufs[2].slice(f32, rows * 4), pre_in);
        const px: pkg.prompt_layer.Px = .{ .c = &r.c, .p = &p_nax, .s = &s, .slot = &r.slot, .tables = &r.tables, .a = p0, .b = p0 + rows, .stop = .out };
        const pass = fixture.Pass.begin(r.queue);
        pkg.prompt_layer.encode(&px, pass.e, w0, io_ref, .{ .k = p0, .o = p0 }) catch |e| if (e != error.Stopped) return e;
        try pass.finish();
    }
    const got_aout = s.buf.slice(u16, s.aout.off / 2 + rows * H)[s.aout.off / 2 ..];
    const got_q = s.buf.slice(u16, s.qrope.off / 2 + rows * r.c.heads * r.c.head_dim)[s.qrope.off / 2 ..];
    const err_q = maxRelBf16(got_q, ref_q);
    const err_out = maxRelBf16(got_aout, ref_aout);
    std.debug.print("PASS dsv41 metal exl3 fast prompt_layer deq+NAX (rows={d}): q rel={e:.2}, aout rel={e:.2}\n", .{ rows, err_q, err_out });
    try testing.expect(err_q < 2e-2);
    try testing.expect(err_out < 2e-2);
}

fn resetSlot(r: *fixture.Rig, to: *const pkg.kv.Slot, from: *const pkg.kv.Slot) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = r.queue.commandBuffer();
    to.copyFrom(cb, from);
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
}

fn slotStateDiff(x: *const pkg.kv.Slot, y: *const pkg.kv.Slot) usize {
    var n: usize = 0;
    for (x.regions, y.regions) |p, q| {
        const pairs = [_][2]?mtl.Buffer{ .{ p.window, q.window }, .{ p.pool, q.pool }, .{ p.keys, q.keys }, .{ p.carry, q.carry } };
        for (pairs) |pr| if (pr[0]) |bx| {
            const len = bx.length();
            for (bx.contents()[0..len], pr[1].?.contents()[0..len]) |s, t| n += @intFromBool(s != t);
        };
    }
    return n;
}

fn runForwardChunks(a: std.mem.Allocator, f: *ff.Fwd, p_use: *const pkg.pipelines.Pipelines, slot: *const pkg.kv.Slot, hist: []const u32, p0: u32, chunk: usize) !struct { logits: []f32, taps: []u16 } {
    const look = 4;
    const r = f.r;
    const c = &r.c;
    const n = hist.len - look;
    const V: usize = c.vocab;
    const TH = c.dspark_targets.len * c.hidden;
    const logits = try a.alloc(f32, n * V);
    errdefer a.free(logits);
    const taps = try a.alloc(u16, n * TH);
    errdefer a.free(taps);
    var at: usize = 0;
    while (at < n) : (at += chunk) {
        const k = @min(chunk, n - at);
        try pkg.forward.prepare(&f.b, c, hist[look + at ..][0..k], ff.lookbackAt(hist, look + at, look), f.lookup());
        const p: u32 = p0 + @as(u32, @intCast(at));
        try r.s.writeRows(c, p, @intCast(k));
        const x: pkg.ctx.Ctx = .{ .c = c, .p = p_use, .s = &r.s, .slot = slot, .tables = &r.tables, .p0 = p, .rows = @intCast(k) };
        const pass = fixture.Pass.begin(r.queue);
        try pkg.forward.encode(&x, pass.e, f.model(), &f.b);
        try pass.finish();
        @memcpy(logits[at * V ..][0 .. k * V], f.b.logitsOf(c, k));
        @memcpy(taps[at * TH ..][0 .. k * TH], slot.taps.?.slice(u16, k * TH));
    }
    return .{ .logits = logits, .taps = taps };
}

test "dsv41 metal exl3 fast: NAX + CSA2 SGMM 1..16 rows equal one row at a time (short & long context)" {
    const a = testing.allocator;
    defer _ = unsetenv("TF_DSV41_CSA2_SGMM");
    _ = setenv("TF_DSV41_CSA2_SGMM", "1", 1);

    const limit: u32 = 1536;
    // Test both production MCG (4bpw experts / 6bpw dense) and MUL1 (3bpw experts / 6bpw dense) NAX checkpoints.
    for ([_]struct { label: []const u8, seed: u64, u: fixture.Exl3Uniform }{
        .{ .label = "mcg4/dense6", .seed = 89, .u = .{ .dense_halves = 12, .dense_book = .mcg, .expert_halves = 8, .expert_book = .mcg } },
        .{ .label = "mul1_3/dense6", .seed = 97, .u = .{ .dense_halves = 12, .dense_book = .mul1, .expert_halves = 6, .expert_book = .mul1 } },
    }) |prof| {
        var c = fixture.forwardConfig();
        c.format = .exl3;
        const f = try ff.Fwd.initWithExl3(a, testing.io, c, limit, prof.seed, .copy, prof.u);
        defer f.deinit();

        var p_nax = try pkg.pipelines.Pipelines.loadWith(a, f.r.device, &f.r.c, .{ .exl3_fast = true });
        defer p_nax.deinit();
        try testing.expect(p_nax.attn.sgmm_pipes != null);
        try testing.expect(p_nax.x3.?.fast != null);
        if (p_nax.x3.?.nax == null) return; // Metal 4 NAX unavailable on pre-M5 GPUs

        // Repack every dense matrix (matching boot.zig, including ix_wk, comp_wkv, comp_wgate, engram_wkv, head_x3).
        var mats: std.ArrayList(pkg.exl3_lane.Matrix) = .empty;
        defer mats.deinit(a);
        for (f.r.layers) |l| {
            const x = l.x3 orelse continue;
            try testing.expect(x.expert_kind != null);
            const d = x.m;
            try mats.appendSlice(a, &.{ d.wq_a, d.wkv, d.wq_b, d.wo_b, d.shared[0], d.shared[1], d.shared[2] });
            for (d.wo_a) |o| if (o) |mat| try mats.append(a, mat);
            if (d.comp_wkv) |mat| try mats.append(a, mat);
            if (d.comp_wgate) |mat| try mats.append(a, mat);
            if (d.ix_wk) |mat| try mats.append(a, mat);
            if (d.ix_wq_b) |mat| try mats.append(a, mat);
            if (d.engram_wkv) |mat| try mats.append(a, mat);
        }
        if (f.r.top.?.head_x3) |mat| try mats.append(a, mat);
        try p_nax.x3.?.prepareNaxMatrices(a, testing.io, f.r.device, f.r.queue, mats.items);
        try testing.expectEqual(mats.items.len, p_nax.x3.?.nax_map.count());

        var pristine = try pkg.kv.Slot.init(a, f.r.device, &f.r.c, limit);
        defer pristine.deinit();
        var one = try pkg.kv.Slot.init(a, f.r.device, &f.r.c, limit);
        defer one.deinit();
        var many = try pkg.kv.Slot.init(a, f.r.device, &f.r.c, limit);
        defer many.deinit();

        // p0=300 exercises compressed KV Split-K under short context; p0=1101 exercises ix_wk + topk512 (>512 keys).
        for ([_]struct { p0: u32, rows: []const usize }{
            .{ .p0 = 300, .rows = &.{ 2, 4, 8, 9, 12, 16 } },
            .{ .p0 = 1101, .rows = &.{ 2, 4, 8, 9, 16 } },
        }) |tc| {
            fixture.fillPast(&f.r.c, &pristine, tc.p0, 91 + tc.p0);
            for (tc.rows) |rows| {
                try resetSlot(f.r, &one, &pristine);
                try resetSlot(f.r, &many, &pristine);
                const hist = try ff.ids(a, &f.r.c, 4 + rows, 300 + tc.p0 + rows);
                defer a.free(hist);
                const o1 = try runForwardChunks(a, f, &p_nax, &one, hist, tc.p0, 1);
                defer a.free(o1.logits);
                defer a.free(o1.taps);
                const on = try runForwardChunks(a, f, &p_nax, &many, hist, tc.p0, rows);
                defer a.free(on.logits);
                defer a.free(on.taps);
                var bad: usize = 0;
                for (o1.logits, on.logits) |s, t| bad += @intFromBool(@as(u32, @bitCast(s)) != @as(u32, @bitCast(t)));
                var tb: usize = 0;
                for (o1.taps, on.taps) |s, t| tb += @intFromBool(s != t);
                const st = slotStateDiff(&one, &many);
                std.debug.print("{s} dsv41 metal exl3 fast NAX+SGMM {s} (p0={d}, {d} rows vs 1): {d} logits, {d} taps, {d} state bytes differ\n", .{
                    if (bad + tb + st == 0) "PASS" else "FAIL", prof.label, tc.p0, rows, bad, tb, st,
                });
                try testing.expectEqual(@as(usize, 0), bad + tb + st);
            }
        }
    }
}
