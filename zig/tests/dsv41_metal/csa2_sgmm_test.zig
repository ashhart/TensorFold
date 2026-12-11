//! GPU differential parity & speed benchmark: pure Metal 3.2 csa2_sgmm vs scalar csa2_attn + end-to-end forward parity.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fx = @import("fixture.zig");
const fx_fwd = @import("fixture_fwd.zig");

const attn = pkg.pipelines.attn;
const sgmm = pkg.csa2_sgmm;
const segs_ = pkg.segs;
const D = sgmm.head_dim;

extern "c" fn setenv(key: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(key: [*:0]const u8) c_int;

fn bf16FromF32(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

fn f32FromBf16(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn fillBf16(buf: mtl.Buffer, count: usize, seed: u64, scale: f32) void {
    var s: u64 = seed | 1;
    for (buf.slice(u16, count)) |*v| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const f = (@as(f32, @floatFromInt(@as(i32, @intCast(s & 255)) - 128)) / 128.0) * scale;
        v.* = bf16FromF32(f);
    }
}

fn fillRope(buf: mtl.Buffer, positions: usize) void {
    const sl = buf.slice(f32, positions * 64);
    for (sl, 0..) |*v, i| {
        const p: f64 = @floatFromInt(i / 64);
        const k: f64 = @floatFromInt(i % 32);
        const ang = p * std.math.pow(f64, 10000.0, -k / 32.0);
        v.* = @floatCast(if (i % 64 < 32) @cos(ang) else @sin(ang));
    }
}

test "dsv41 csa2_sgmm matches scalar csa2_attn across ring, linear, SWA, compressed, Split-K & benchmarks" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var ap = try attn.Pipelines.load(device);
    defer ap.deinit();
    var sp = try sgmm.Pipelines.load(device);
    defer sp.deinit();

    const max_rows: u32 = 32;
    const comp_rows: u32 = 4096;
    const max_heads: u32 = 64;
    const max_pos: u32 = 4200;

    const q_buf = try device.buffer(@as(usize, max_rows) * max_heads * D * 2, mtl.ResourceOptions.shared);
    defer q_buf.deinit();
    fillBf16(q_buf, @as(usize, max_rows) * max_heads * D, 0x11112222, 1.5);

    const w_buf = try device.buffer(@as(usize, max_rows) * 128 * D * 2, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    fillBf16(w_buf, @as(usize, max_rows) * 128 * D, 0x33334444, 1.2);

    const c_buf = try device.buffer(@as(usize, comp_rows) * D * 2, mtl.ResourceOptions.shared);
    defer c_buf.deinit();
    fillBf16(c_buf, @as(usize, comp_rows) * D, 0x55556666, 1.1);

    const i_buf = try device.buffer(@as(usize, max_rows) * 512 * 4, mtl.ResourceOptions.shared);
    defer i_buf.deinit();
    var ps: u64 = 0x9999aaaa;
    for (0..max_rows) |r| {
        for (0..512) |k| {
            ps ^= ps << 13;
            ps ^= ps >> 7;
            ps ^= ps << 17;
            i_buf.slice(i32, @as(usize, max_rows) * 512)[r * 512 + k] = if (k % 17 == 16) -1 else @intCast(ps % comp_rows);
        }
    }

    const m_buf = try device.buffer(@as(usize, max_rows) * @sizeOf(attn.Meta), mtl.ResourceOptions.shared);
    defer m_buf.deinit();

    const sk_buf = try device.buffer(@as(usize, max_heads) * 4, mtl.ResourceOptions.shared);
    defer sk_buf.deinit();
    for (sk_buf.slice(f32, max_heads), 0..) |*v, i| v.* = -1.5 + @as(f32, @floatFromInt(i % 7)) * 0.4;

    const cs_buf = try device.buffer(@as(usize, max_pos) * 64 * 4, mtl.ResourceOptions.shared);
    defer cs_buf.deinit();
    fillRope(cs_buf, max_pos);

    const parts_buf = try device.buffer(sgmm.partBytesFor(max_rows, max_heads, sgmm.max_splits), mtl.ResourceOptions.shared);
    defer parts_buf.deinit();

    const out_ref = try device.buffer(@as(usize, max_rows) * max_heads * D * 2, mtl.ResourceOptions.shared);
    defer out_ref.deinit();
    const out_got = try device.buffer(@as(usize, max_rows) * max_heads * D * 2, mtl.ResourceOptions.shared);
    defer out_got.deinit();

    const Case = struct { name: []const u8, rows: u32, heads: u32, pos: i32, ncomp: i32, linear: bool, rope: i32, splits: u32, wlo: i32 = 0 };
    const cases = [_]Case{
        .{ .name = "pos=0 r=1 h=64 swa sp=1", .rows = 1, .heads = 64, .pos = 0, .ncomp = 0, .linear = false, .rope = 0, .splits = 1 },
        .{ .name = "pos=0 r=1 h=64 swa sp=8", .rows = 1, .heads = 64, .pos = 0, .ncomp = 0, .linear = false, .rope = 0, .splits = 8 },
        .{ .name = "pos=5 r=4 h=2 tail sp=4", .rows = 4, .heads = 2, .pos = 5, .ncomp = 19, .linear = false, .rope = 3, .splits = 4 },
        .{ .name = "pos=127 r=1 h=64 k=128 sp=1", .rows = 1, .heads = 64, .pos = 127, .ncomp = 128, .linear = false, .rope = 0, .splits = 1 },
        .{ .name = "pos=4096 r=1 h=64 k=512 sp=8", .rows = 1, .heads = 64, .pos = 4096, .ncomp = 512, .linear = false, .rope = 0, .splits = 8 },
        .{ .name = "pos=4096 r=4 h=64 k=512 sp=4", .rows = 4, .heads = 64, .pos = 4096, .ncomp = 512, .linear = false, .rope = 0, .splits = 4 },
        .{ .name = "pos=4096 r=5 h=64 k=512 sp=2", .rows = 5, .heads = 64, .pos = 4096, .ncomp = 512, .linear = false, .rope = 0, .splits = 2 },
        .{ .name = "pos=4096 r=16 h=64 k=512 sp=1", .rows = 16, .heads = 64, .pos = 4096, .ncomp = 512, .linear = false, .rope = 0, .splits = 1 },
        .{ .name = "prompt r=32 h=64 k=512 lin", .rows = 32, .heads = 64, .pos = 300, .ncomp = 512, .linear = true, .rope = 0, .splits = 1 },
        .{ .name = "wlo=260 r=4 h=64 k=512 sp=4", .rows = 4, .heads = 64, .pos = 300, .ncomp = 512, .linear = false, .rope = 0, .splits = 4, .wlo = 260 },
        .{ .name = "wlo=260 r=8 h=64 swa lin", .rows = 8, .heads = 64, .pos = 300, .ncomp = 0, .linear = true, .rope = 0, .splits = 1, .wlo = 260 },
    };

    for (cases) |c| {
        const meta = m_buf.slice(attn.Meta, c.rows);
        const wbase: i32 = if (c.linear) @max(@max(0, c.pos - 127), c.wlo) else -1;
        for (meta, 0..) |*m, r| {
            m.* = .{
                .pos = c.pos + @as(i32, @intCast(r)),
                .wofs = if (c.linear) 0 else @intCast(r * 128),
                .wbase = wbase,
                .cofs = 0,
                .ncomp = c.ncomp,
                .rope = if (c.linear) 0 else c.rope,
                .wlo = c.wlo,
            };
        }
        const ab: attn.Bind = .{
            .q = .{ .buf = q_buf },
            .w = .{ .buf = w_buf },
            .c = .{ .buf = c_buf },
            .i = .{ .buf = i_buf },
            .m = .{ .buf = m_buf },
            .sk = .{ .buf = sk_buf },
            .cs = .{ .buf = cs_buf },
            .o = .{ .buf = out_ref },
        };
        const ac: attn.Call = .{ .rows = c.rows, .heads = c.heads, .out = .bf16 };
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            if (c.linear) {
                try attn.encodePrompt(&ap, e, ab, ac);
            } else {
                try attn.encodeDecode(&ap, e, ab, ac);
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.ScalarFail;
        }
        var sb = attn.sgmmBind(ab);
        sb.o = .{ .buf = out_got };
        const sc = attn.sgmmCall(ac);
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            if (c.splits > 1) {
                try sgmm.encodeSplit(&sp, e, sb, .{ .buf = parts_buf }, sc, c.splits);
            } else {
                try sgmm.encodeSingle(&sp, e, sb, sc);
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.SgmmFail;
        }
        const elems = @as(usize, c.rows) * c.heads * D;
        var max_diff: f32 = 0.0;
        var mag: f32 = 1e-4;
        for (out_ref.slice(u16, elems), out_got.slice(u16, elems)) |rv, gv| {
            const rf = f32FromBf16(rv);
            const gf = f32FromBf16(gv);
            mag = @max(mag, @abs(rf));
            max_diff = @max(max_diff, @abs(rf - gf));
        }
        const rel = max_diff / mag;
        if (rel > 0.01) {
            std.debug.print("FAIL {s}: max_diff={e} mag={e} rel={e}\n", .{ c.name, max_diff, mag, rel });
            return error.Csa2SgmmMismatch;
        }
        std.debug.print("PASS {s:<30} max_rel={e:.2}\n", .{ c.name, rel });
    }

    // Live GPU latency benchmark: scalar csa2_attn vs Metal 3.2 csa2_sgmm on real 64-head shapes.
    std.debug.print("\n=== DeepSeek-V4.1 CSA2 Attention Benchmark (64 heads, 128 window + 512 selected) ===\n", .{});
    const bench = [_]struct { name: []const u8, rows: u32, linear: bool, splits: u32 }{
        .{ .name = "Decode r=1 (sp=8)", .rows = 1, .linear = false, .splits = 8 },
        .{ .name = "Decode r=4 (sp=8)", .rows = 4, .linear = false, .splits = 8 },
        .{ .name = "Decode r=5 (sp=4)", .rows = 5, .linear = false, .splits = 4 },
        .{ .name = "Decode r=16 (sp=1)", .rows = 16, .linear = false, .splits = 1 },
        .{ .name = "Prompt r=32 (sp=1)", .rows = 32, .linear = true, .splits = 1 },
    };
    for (bench) |bc| {
        const meta = m_buf.slice(attn.Meta, bc.rows);
        const wbase: i32 = if (bc.linear) 173 else -1;
        for (meta, 0..) |*m, r| {
            m.* = .{ .pos = 300 + @as(i32, @intCast(r)), .wofs = if (bc.linear) 0 else @intCast(r * 128), .wbase = wbase, .cofs = 0, .ncomp = 512 };
        }
        const ab: attn.Bind = .{
            .q = .{ .buf = q_buf },
            .w = .{ .buf = w_buf },
            .c = .{ .buf = c_buf },
            .i = .{ .buf = i_buf },
            .m = .{ .buf = m_buf },
            .sk = .{ .buf = sk_buf },
            .cs = .{ .buf = cs_buf },
            .o = .{ .buf = out_ref },
        };
        const ac: attn.Call = .{ .rows = bc.rows, .heads = 64, .out = .bf16 };
        var t_sc: f64 = 1e9;
        for (0..7) |it| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            if (bc.linear) try attn.encodePrompt(&ap, e, ab, ac) else try attn.encodeDecode(&ap, e, ab, ac);
            e.end();
            cb.commit();
            cb.wait();
            if (it >= 2) t_sc = @min(t_sc, cb.gpuSeconds());
        }
        var sb = attn.sgmmBind(ab);
        sb.o = .{ .buf = out_got };
        const sc = attn.sgmmCall(ac);
        var t_sg: f64 = 1e9;
        for (0..7) |it| {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            if (bc.splits > 1) {
                try sgmm.encodeSplit(&sp, e, sb, .{ .buf = parts_buf }, sc, bc.splits);
            } else {
                try sgmm.encodeSingle(&sp, e, sb, sc);
            }
            e.end();
            cb.commit();
            cb.wait();
            if (it >= 2) t_sg = @min(t_sg, cb.gpuSeconds());
        }
        std.debug.print("{s:<22} scalar={d:>7.3} ms  sgmm={d:>7.3} ms  speedup={d:>5.2}x\n", .{
            bc.name, t_sc * 1e3, t_sg * 1e3, t_sc / t_sg,
        });
    }
}

test "dsv41 metal forward parity: TF_DSV41_CSA2_SGMM=1 matches default scalar CSA2" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    defer _ = unsetenv("TF_DSV41_CSA2_SGMM");

    _ = setenv("TF_DSV41_CSA2_SGMM", "0", 1);
    const ref_f = try fx_fwd.Fwd.init(a, io, 512, 42);
    defer ref_f.deinit();
    try std.testing.expect(ref_f.r.p.attn.sgmm_pipes == null);

    _ = setenv("TF_DSV41_CSA2_SGMM", "1", 1);
    const sg_f = try fx_fwd.Fwd.init(a, io, 512, 42);
    defer sg_f.deinit();
    try std.testing.expect(sg_f.r.p.attn.sgmm_pipes != null);

    var ref_slot = try pkg.kv.Slot.init(a, ref_f.r.device, &ref_f.r.c, 512);
    defer ref_slot.deinit();
    var sg_slot = try pkg.kv.Slot.init(a, sg_f.r.device, &sg_f.r.c, 512);
    defer sg_slot.deinit();

    // Seed 300 past positions so both window and compressed KV pool (Split-K) are active.
    const p0: u32 = 300;
    fx.fillPast(&ref_f.r.c, &ref_slot, p0, 777);
    fx.fillPast(&sg_f.r.c, &sg_slot, p0, 777);

    const ids = [_]u32{ 3, 17, 42, 9 };
    try pkg.forward.prepare(&ref_f.b, &ref_f.r.c, &ids, &.{}, ref_f.lookup());
    try ref_f.r.s.writeRows(&ref_f.r.c, p0, ids.len);
    const rx = ref_f.r.ctx(&ref_slot, p0, ids.len);
    try pkg.forward.run(&rx, ref_f.r.queue, ref_f.model(), &ref_f.b);

    try pkg.forward.prepare(&sg_f.b, &sg_f.r.c, &ids, &.{}, sg_f.lookup());
    try sg_f.r.s.writeRows(&sg_f.r.c, p0, ids.len);
    const sx = sg_f.r.ctx(&sg_slot, p0, ids.len);
    try pkg.forward.run(&sx, sg_f.r.queue, sg_f.model(), &sg_f.b);

    const ref_logits = ref_f.b.logitsOf(&ref_f.r.c, ids.len);
    const sg_logits = sg_f.b.logitsOf(&sg_f.r.c, ids.len);
    var max_diff: f32 = 0.0;
    var mag: f32 = 1e-4;
    for (ref_logits, sg_logits) |rv, gv| {
        mag = @max(mag, @abs(rv));
        max_diff = @max(max_diff, @abs(rv - gv));
    }
    const rel = max_diff / mag;
    std.debug.print("PASS dsv41 forward TF_DSV41_CSA2_SGMM=1 vs scalar (p0={d}, {d} rows): max_diff={e:.2} rel={e:.2}\n", .{ p0, ids.len, max_diff, rel });
    try std.testing.expect(rel < 0.02);
}
