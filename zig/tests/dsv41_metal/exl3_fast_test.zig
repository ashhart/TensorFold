//! End-to-end DeepSeek-V4.1 EXL3 fast MoE + fused epilogues + gate_fast parity against the exact TwoSum layer.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;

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

        if (cfg.kind == .mcg_5) {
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
            std.debug.print("PASS dsv41 metal exl3 fast NAX MoE chunked (mcg_5, rows={d}): rel={e:.2}\n", .{ rows, err });
            try testing.expect(err == 0.0);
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
