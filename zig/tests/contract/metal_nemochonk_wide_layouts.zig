//! Extra layout, Flash tail perturbation, single-readout, and generic-kernel parity checks for NemoChonk wide kernels.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const wide = @import("metal_nemochonk_wide.zig");

const c = contract.spec;
const Proj = wide.Proj;

const WideArgs = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
    max_forget: f32,
    has_extra: u32 = 0,
    has_read2: u32 = 0,
};

pub fn run(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, p: *Proj, seed: u64) !usize {
    var bad: usize = 0;
    bad += try checkFp32Aux(p, seed);
    bad += try checkFlashTailPerturbation(a, p, seed);
    bad += try checkSingleReadout(a, p, seed);
    bad += try checkGenericParity(a, device, queue, lib, p, seed);
    return bad;
}

fn checkFp32Aux(p: *Proj, seed: u64) !usize {
    var bad: usize = 0;
    for ([_]usize{ 1, 2 }) |rows| for ([_]usize{ 5632, 8192 }) |d| {
        if (!try p.prepare(.{ .rows = rows, .n = 1, .k = d }, .random, seed + rows * 17 + d)) return 1;
        try p.run();
        if (!try p.rig.intact()) return 1;
        const n = rows * d;
        const b1 = p.rig.bytes(p.out1_ref, n * 2);
        const f1 = p.rig.bytes(p.aux1_ref, n * 4);
        const b2 = p.rig.bytes(p.out2_ref, n * 2);
        const f2 = p.rig.bytes(p.aux2_ref, n * 4);
        for (0..n) |i| {
            const e1: u32 = @bitCast(c.fromBf16(std.mem.readInt(u16, b1[2 * i ..][0..2], .little)));
            const g1 = std.mem.readInt(u32, f1[4 * i ..][0..4], .little);
            const e2: u32 = @bitCast(c.fromBf16(std.mem.readInt(u16, b2[2 * i ..][0..2], .little)));
            const g2 = std.mem.readInt(u32, f2[4 * i ..][0..4], .little);
            if (e1 != g1 or e2 != g2) {
                bad += 1;
                break;
            }
        }
    };
    return bad;
}

fn checkFlashTailPerturbation(a: std.mem.Allocator, p: *Proj, seed: u64) !usize {
    const rows: usize = 3;
    const d: usize = 5632;
    if (!try p.prepare(.{ .rows = rows, .n = 1, .k = d }, .random, seed + 101)) return 1;
    try p.run();
    const base_out = try a.dupe(u8, try p.rig.outputBytes());
    defer a.free(base_out);

    // Perturb only channels 4096..5631 (vectors d8=512..703) so head channels stay identical.
    for (0..rows) |r| {
        for (4096..d) |col| {
            const sign: f32 = if ((col & 1) == 0) 2.5 else -2.25;
            for (0..3) |si| p.streams_h[(r * 3 + si) * d + col] = c.toBf16(sign * @as(f32, @floatFromInt(si + 1)));
        }
    }
    @memcpy(p.rig.bytes(p.streams_in, rows * 3 * d * 2), std.mem.sliceAsBytes(p.streams_h));
    try p.run();
    const pert_out = try p.rig.outputBytes();
    if (std.mem.eql(u8, base_out, pert_out)) return 1;
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(want, mag);
    const s = wide.spec(p.kind, p.name);
    for (want, mag, 0..) |w, m, i| {
        const got = c.read(.bf16, pert_out, i);
        const allow = c.bound(s, p.shape, w, m);
        if (@abs(got - w) > allow) return 1;
    }
    return 0;
}

fn checkSingleReadout(a: std.mem.Allocator, p: *Proj, seed: u64) !usize {
    const rows: usize = 6;
    const d: usize = 5632;
    if (!try p.prepare(.{ .rows = rows, .n = 1, .k = d }, .random, seed + 202)) return 1;
    p.args.flags = wide.wideAuxFlags(rows, false, false, true, false);
    try p.run();
    if (!try p.rig.intact()) return 1;
    const n = p.count();
    const want = try a.alloc(f64, n);
    defer a.free(want);
    const mag = try a.alloc(f64, n);
    defer a.free(mag);
    try p.reference(want, mag);
    const s = wide.spec(p.kind, p.name);
    const rd = rows * d;
    var off: usize = 0;
    if (p.kind == .write_read) {
        const sb = p.rig.bytes(p.streams_out, 3 * rd * 2);
        for (0..3 * rd) |i| if (@abs(c.read(.bf16, sb, i) - want[i]) > c.bound(s, p.shape, want[i], mag[i])) return 1;
        off += 3 * rd;
    }
    const o1 = p.rig.bytes(p.out1_ref, rd * 2);
    for (0..rd) |i| if (@abs(c.read(.bf16, o1, i) - want[off + i]) > c.bound(s, p.shape, want[off + i], mag[off + i])) return 1;
    const wv1 = p.rig.bytes(p.aux1_ref, rd * 2);
    for (0..rd) |i| if (@abs(c.read(.bf16, wv1, i) - want[off + rd + i]) > c.bound(s, p.shape, want[off + rd + i], mag[off + rd + i])) return 1;
    return 0;
}

fn checkGenericParity(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, p: *Proj, seed: u64) !usize {
    const pre_pipe = try mtl.Pipeline.init(device, lib, "nc_wide_precompute_scales", false);
    defer pre_pipe.deinit();
    const gen_sym = switch (p.kind) {
        .read_norm => "nc_wide_read_norm",
        .write_read => "nc_wide_write_read",
    };
    const gen_pipe = try mtl.Pipeline.init(device, lib, gen_sym, false);
    defer gen_pipe.deinit();

    var bad: usize = 0;
    for ([_]usize{ 3072, 4096, 5632, 8192 }) |d| {
        const rows: usize = 4;
        if (!try p.prepare(.{ .rows = rows, .n = 1, .k = d }, .random, seed + d + 303)) return 1;
        var rig = rig_.Rig{ .a = a, .device = device, .queue = queue };
        defer rig.deinit();
        const wl = [_]u16{ c.toBf16(-0.4), c.toBf16(0.25), c.toBf16(0.8) };
        const rl = [_]u16{ c.toBf16(0.5), c.toBf16(-0.7), c.toBf16(0.1) };
        const r1 = [_]u16{ c.toBf16(0.6), c.toBf16(-0.2), c.toBf16(0.35) };
        const r2 = [_]u16{ c.toBf16(-0.5), c.toBf16(0.45), c.toBf16(-0.15) };
        const wl_b = try rig.input(std.mem.sliceAsBytes(&wl));
        const rl_b = try rig.input(std.mem.sliceAsBytes(&rl));
        const r1_b = try rig.input(std.mem.sliceAsBytes(&r1));
        const r2_b = try rig.input(std.mem.sliceAsBytes(&r2));
        const sc_b = try rig.output(12 * 4);
        const wa = WideArgs{ .D = @intCast(d), .rows = rows, .eps = 1e-6, .max_forget = 0.1, .has_extra = @intFromBool(p.kind == .write_read), .has_read2 = 1 };
        const p0 = rig.begin();
        p0.e.setPipeline(pre_pipe);
        p0.e.setBuffer(wl_b.buf, wl_b.off, 0);
        p0.e.setBuffer(rl_b.buf, rl_b.off, 1);
        p0.e.setBuffer(r1_b.buf, r1_b.off, 2);
        p0.e.setBuffer(r2_b.buf, r2_b.off, 3);
        p0.e.setBuffer(sc_b.buf, sc_b.off, 4);
        p0.e.setValue(wa, 5);
        p0.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
        try rig.finish(p0);
        const sc_bytes = rig.bytes(sc_b, 12 * 4);
        for (0..3) |i| {
            p.args.ww[i] = @bitCast(std.mem.readInt(u32, sc_bytes[4 * i ..][0..4], .little));
            p.args.rt[i] = @bitCast(std.mem.readInt(u32, sc_bytes[4 * (3 + i) ..][0..4], .little));
            p.args.f1[i] = @bitCast(std.mem.readInt(u32, sc_bytes[4 * (6 + i) ..][0..4], .little));
            p.args.f2[i] = @bitCast(std.mem.readInt(u32, sc_bytes[4 * (9 + i) ..][0..4], .little));
        }
        try p.run();
        const gen_st = if (p.kind == .write_read) try rig.output(rows * 3 * d * 2) else p.streams_in;
        if (p.kind == .write_read) @memcpy(rig.bytes(gen_st, rows * 3 * d * 2), std.mem.sliceAsBytes(p.streams_h));
        const gen_o1 = try rig.output(rows * d * 2);
        const gen_o2 = try rig.output(rows * d * 2);
        const p1 = rig.begin();
        p1.e.setPipeline(gen_pipe);
        if (p.kind == .read_norm) {
            p1.e.setBuffer(p.streams_in.buf, p.streams_in.off, 0);
            p1.e.setBuffer(r1_b.buf, r1_b.off, 1);
            p1.e.setBuffer(p.nw1_ref.buf, p.nw1_ref.off, 2);
            p1.e.setBuffer(gen_o1.buf, gen_o1.off, 3);
            p1.e.setBuffer(r2_b.buf, r2_b.off, 4);
            p1.e.setBuffer(p.nw2_ref.buf, p.nw2_ref.off, 5);
            p1.e.setBuffer(gen_o2.buf, gen_o2.off, 6);
            p1.e.setValue(wa, 7);
        } else {
            p1.e.setBuffer(gen_st.buf, gen_st.off, 0);
            p1.e.setBuffer(p.update_ref.buf, p.update_ref.off, 1);
            p1.e.setBuffer(p.extra_ref.buf, p.extra_ref.off, 2);
            p1.e.setBuffer(wl_b.buf, wl_b.off, 3);
            p1.e.setBuffer(rl_b.buf, rl_b.off, 4);
            p1.e.setBuffer(r1_b.buf, r1_b.off, 5);
            p1.e.setBuffer(p.nw1_ref.buf, p.nw1_ref.off, 6);
            p1.e.setBuffer(gen_o1.buf, gen_o1.off, 7);
            p1.e.setBuffer(r2_b.buf, r2_b.off, 8);
            p1.e.setBuffer(p.nw2_ref.buf, p.nw2_ref.off, 9);
            p1.e.setBuffer(gen_o2.buf, gen_o2.off, 10);
            p1.e.setValue(wa, 11);
        }
        p1.e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        try rig.finish(p1);
        const rd2 = rows * d * 2;
        if (!std.mem.eql(u8, p.rig.bytes(p.out1_ref, rd2), rig.bytes(gen_o1, rd2)) or
            !std.mem.eql(u8, p.rig.bytes(p.out2_ref, rd2), rig.bytes(gen_o2, rd2)))
        {
            bad += 1;
        }
        if (p.kind == .write_read and !std.mem.eql(u8, p.rig.bytes(p.streams_out, 3 * rd2), rig.bytes(gen_st, 3 * rd2))) {
            bad += 1;
        }
    }
    return bad;
}
