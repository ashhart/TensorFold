//! Production encodeDecode/encodeDecodeSegs regressions for extreme e8m0 scales, overflow/cancel, and topk512 edges.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const testing = std.testing;
const ix = pkg.pipelines.index;
const Seg = pkg.segs.Seg;

const qrow_bytes = 2048;
const qsrow_bytes = 128;
const wrow_bytes = 64;
const guard_bytes = 256;
const guard_byte: u8 = 0xa5;
const nan_val: f32 = std.math.nan(f32);
const pos_inf: f32 = std.math.inf(f32);
const neg_inf: f32 = -std.math.inf(f32);
const neg_zero: f32 = @bitCast(@as(u32, 0x80000000));

fn bytesAt(buf: mtl.Buffer, off: usize, n: usize) []u8 {
    return buf.contents()[off..][0..n];
}

fn f32sAt(buf: mtl.Buffer, off: usize, n: usize) []f32 {
    return @as([*]f32, @ptrCast(@alignCast(buf.contents() + off)))[0..n];
}

fn i32sAt(buf: mtl.Buffer, off: usize, n: usize) []i32 {
    return @as([*]i32, @ptrCast(@alignCast(buf.contents() + off)))[0..n];
}

fn topkSingle(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, scores: mtl.Buffer, s_off: usize, vis: mtl.Buffer, out: mtl.Buffer, o_off: usize, rows: u32, width: u32) void {
    e.setPipeline(pipe);
    e.setValue([1]u32{width}, 0);
    e.setBuffer(scores, s_off, 1);
    e.setBuffer(vis, 0, 2);
    e.setBuffer(out, o_off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

fn expectGuard(buf: mtl.Buffer, off: usize, n: usize) !void {
    for (bytesAt(buf, off, n)) |b| try testing.expectEqual(guard_byte, b);
}

const Offs = struct {
    q: usize = 0,
    qs: usize = 0,
    w: usize = 0,
    ik: usize = 0,
    cm: usize = 0,
    s: usize = 0,
};

const ParityCase = struct {
    q: mtl.Buffer,
    qs: mtl.Buffer,
    w: mtl.Buffer,
    ik: mtl.Buffer,
    cm: mtl.Buffer,
    call: ix.Call,
    offs: Offs = .{},
    /// Output score bytes of the batched production encodeDecode call (rows * keys * 4).
    batched_out: []u8,

    fn checkAllPaths(self: *const ParityCase, a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, pipes: *const ix.Pipelines) !void {
        const rows: usize = self.call.rows;
        const keys: usize = self.call.keys;
        const s_bytes = rows * keys * 4;
        const seg_stride: u32 = self.call.keys + 13;
        const seg_bytes = rows * @as(usize, seg_stride) * 4;
        const cm_len = @max(@as(usize, 16), rows * self.call.mask_stride);
        const q_snap = try a.dupe(u8, bytesAt(self.q, self.offs.q, rows * qrow_bytes));
        defer a.free(q_snap);
        const qs_snap = try a.dupe(u8, bytesAt(self.qs, self.offs.qs, rows * qsrow_bytes));
        defer a.free(qs_snap);
        const w_snap = try a.dupe(u8, bytesAt(self.w, self.offs.w, rows * self.call.w_stride * 2));
        defer a.free(w_snap);
        const ik_snap = try a.dupe(u8, bytesAt(self.ik, self.offs.ik, keys * self.call.ik_stride));
        defer a.free(ik_snap);
        const cm_snap = try a.dupe(u8, bytesAt(self.cm, self.offs.cm, cm_len));
        defer a.free(cm_snap);

        const s_batch = try device.buffer(self.offs.s + s_bytes + guard_bytes, mtl.ResourceOptions.shared);
        defer s_batch.deinit();
        const s_one = try device.buffer(self.offs.s + s_bytes + guard_bytes, mtl.ResourceOptions.shared);
        defer s_one.deinit();
        const s_ch32 = try device.buffer(self.offs.s + s_bytes + guard_bytes, mtl.ResourceOptions.shared);
        defer s_ch32.deinit();
        const s_segs = try device.buffer(seg_bytes + guard_bytes, mtl.ResourceOptions.shared);
        defer s_segs.deinit();
        for ([_]mtl.Buffer{ s_batch, s_one, s_ch32 }) |b| @memset(bytesAt(b, 0, self.offs.s + s_bytes + guard_bytes), guard_byte);
        @memset(bytesAt(s_segs, 0, seg_bytes + guard_bytes), guard_byte);

        // Split rows across 2 slots (1 row in slot 0, remaining rows in slot 1) to exercise ragged encodeDecodeSegs.
        const seg_buf = try device.buffer(2 * @sizeOf(Seg), mtl.ResourceOptions.shared);
        defer seg_buf.deinit();
        const slot_buf = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer slot_buf.deinit();
        @memset(bytesAt(seg_buf, 0, 2 * @sizeOf(Seg)), 0);
        const segs = @as([*]Seg, @ptrCast(@alignCast(seg_buf.contents())))[0..2];
        segs[0] = .{ .ikeys = self.ik.gpuAddress() + self.offs.ik, .base = 0, .rows = 1, .nkeys = self.call.keys, .start = self.call.start };
        segs[1] = .{ .ikeys = self.ik.gpuAddress() + self.offs.ik, .base = 1, .rows = self.call.rows - 1, .nkeys = self.call.keys, .start = self.call.start + 1 };
        const slots = i32sAt(slot_buf, 0, rows);
        slots[0] = 0;
        for (1..rows) |r| slots[r] = 1;

        const q_ref: ix.Ref = .{ .buf = self.q, .off = self.offs.q };
        const qs_ref: ix.Ref = .{ .buf = self.qs, .off = self.offs.qs };
        const w_ref: ix.Ref = .{ .buf = self.w, .off = self.offs.w };
        const ik_ref: ix.Ref = .{ .buf = self.ik, .off = self.offs.ik };
        const cm_ref: ix.Ref = .{ .buf = self.cm, .off = self.offs.cm };

        const pass = fixture.Pass.begin(queue);
        try ix.encodeDecode(pipes, pass.e, q_ref, qs_ref, w_ref, ik_ref, .{ .buf = s_batch, .off = self.offs.s }, cm_ref, self.call);
        pass.e.barrier();
        for (0..rows) |r| {
            var one_call = self.call;
            one_call.rows = 1;
            one_call.start = self.call.start + @as(u32, @intCast(r));
            const cm_r: ix.Ref = .{ .buf = self.cm, .off = self.offs.cm + r * self.call.mask_stride };
            try ix.encodeDecode(
                pipes,
                pass.e,
                .{ .buf = self.q, .off = self.offs.q + r * qrow_bytes },
                .{ .buf = self.qs, .off = self.offs.qs + r * qsrow_bytes },
                .{ .buf = self.w, .off = self.offs.w + r * self.call.w_stride * 2 },
                ik_ref,
                .{ .buf = s_one, .off = self.offs.s + r * keys * 4 },
                cm_r,
                one_call,
            );
        }
        pass.e.barrier();
        var ch32_call = self.call;
        ch32_call.chunk = 32;
        try ix.encodeDecode(pipes, pass.e, q_ref, qs_ref, w_ref, ik_ref, .{ .buf = s_ch32, .off = self.offs.s }, cm_ref, ch32_call);
        pass.e.barrier();
        pass.e.useResource(self.ik, mtl.ResourceUsage.read);
        try ix.encodeDecodeSegs(pipes, pass.e, q_ref, qs_ref, w_ref, .{ .buf = s_segs, .off = 0 }, cm_ref, .{ .buf = seg_buf, .off = 0 }, .{ .buf = slot_buf, .off = 0 }, seg_stride, self.call);
        try fixture.Pass.finish(pass);

        const b_batch = bytesAt(s_batch, self.offs.s, s_bytes);
        const b_one = bytesAt(s_one, self.offs.s, s_bytes);
        const b_ch32 = bytesAt(s_ch32, self.offs.s, s_bytes);
        try testing.expectEqualSlices(u8, b_one, b_batch);
        try testing.expectEqualSlices(u8, b_ch32, b_batch);
        for (0..rows) |r| {
            const seg_row = bytesAt(s_segs, r * @as(usize, seg_stride) * 4, keys * 4);
            try testing.expectEqualSlices(u8, seg_row, b_batch[r * keys * 4 ..][0 .. keys * 4]);
            try expectGuard(s_segs, r * @as(usize, seg_stride) * 4 + keys * 4, (@as(usize, seg_stride) - keys) * 4);
        }
        for ([_]mtl.Buffer{ s_batch, s_one, s_ch32 }) |b| {
            if (self.offs.s > 0) try expectGuard(b, 0, self.offs.s);
            try expectGuard(b, self.offs.s + s_bytes, guard_bytes);
        }
        try expectGuard(s_segs, seg_bytes, guard_bytes);
        try testing.expectEqualSlices(u8, q_snap, bytesAt(self.q, self.offs.q, rows * qrow_bytes));
        try testing.expectEqualSlices(u8, qs_snap, bytesAt(self.qs, self.offs.qs, rows * qsrow_bytes));
        try testing.expectEqualSlices(u8, w_snap, bytesAt(self.w, self.offs.w, rows * self.call.w_stride * 2));
        try testing.expectEqualSlices(u8, ik_snap, bytesAt(self.ik, self.offs.ik, keys * self.call.ik_stride));
        try testing.expectEqualSlices(u8, cm_snap, bytesAt(self.cm, self.offs.cm, cm_len));
        @memcpy(self.batched_out, b_batch);
    }
};

test "dsv41 metal index longctx: scale-249 overflow cancellation matches across encodeDecode paths and topk512" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    const ref_pipe = try ix.loadTopk512(device);
    defer ref_pipe.deinit();

    const rows: u32 = 2;
    const keys: u32 = 16384;
    const ik_stride: u32 = 68;
    const q = try device.buffer(rows * qrow_bytes, mtl.ResourceOptions.shared);
    defer q.deinit();
    const qs = try device.buffer(rows * qsrow_bytes, mtl.ResourceOptions.shared);
    defer qs.deinit();
    const w = try device.buffer(rows * wrow_bytes, mtl.ResourceOptions.shared);
    defer w.deinit();
    const ik = try device.buffer(@as(usize, keys) * ik_stride, mtl.ResourceOptions.shared);
    defer ik.deinit();
    const cm = try device.buffer(64, mtl.ResourceOptions.shared);
    defer cm.deinit();

    @memset(bytesAt(q, 0, rows * qrow_bytes), 0);
    @memset(bytesAt(qs, 0, rows * qsrow_bytes), 127);
    for (0..rows) |r| {
        // Head 0, group 0: 32 query codes = 6 (+4.0), packed two per byte as 0x66, scale byte 249 (2^122).
        @memset(bytesAt(q, r * qrow_bytes, 16), 0x66);
        bytesAt(qs, r * qsrow_bytes, qsrow_bytes)[0] = 249;
        const wb = bytesAt(w, r * wrow_bytes, wrow_bytes);
        for (0..32) |h| std.mem.writeInt(u16, wb[2 * h ..][0..2], 0x3f80, .little);
    }
    const ikb = bytesAt(ik, 0, @as(usize, keys) * ik_stride);
    @memset(ikb, 0);
    for (0..keys) |k| {
        const base = k * ik_stride;
        @memset(ikb[base + 64 ..][0..4], 127);
        if (k == 0) {
            // Key 0: first 16 values +4 (0x66), next 16 values -4 (0xee) -> scalar +inf, unguarded MMA 0.
            @memset(ikb[base..][0..8], 0x66);
            @memset(ikb[base + 8 ..][0..8], 0xee);
        } else {
            // Competing keys 1..16383: single +4 value -> exact finite 2^120.
            ikb[base] = 0x06;
        }
    }

    const batched = try a.alloc(u8, rows * keys * 4);
    defer a.free(batched);
    const pcase: ParityCase = .{
        .q = q,
        .qs = qs,
        .w = w,
        .ik = ik,
        .cm = cm,
        .call = .{ .rows = rows, .keys = keys, .start = keys, .ratio = 1, .chunk = 0, .ik_stride = ik_stride },
        .batched_out = batched,
    };
    try pcase.checkAllPaths(a, device, queue, &pipes);

    // Verify exact scalar values: key 0 is +inf (0x7f800000), keys 1..16383 are 2^120 (0x7b800000).
    const svals = std.mem.bytesAsSlice(u32, batched);
    for (0..rows) |r| {
        try testing.expectEqual(@as(u32, 0x7f800000), svals[r * keys]);
        try testing.expectEqual(@as(u32, 0x7b800000), svals[r * keys + 1]);
        try testing.expectEqual(@as(u32, 0x7b800000), svals[r * keys + keys - 1]);
    }

    // Feed batched scores into both tf_topk512 and parallel topk512: key 0 must stay selected ([0..511]).
    const scores = try device.buffer(rows * keys * 4, mtl.ResourceOptions.shared);
    defer scores.deinit();
    @memcpy(bytesAt(scores, 0, rows * keys * 4), batched);
    const vis = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer vis.deinit();
    for (i32sAt(vis, 0, rows)) |*v| v.* = @intCast(keys);
    const ref_sel = try device.buffer(rows * 512 * 4, mtl.ResourceOptions.shared);
    defer ref_sel.deinit();
    const par_sel = try device.buffer(rows * 512 * 4, mtl.ResourceOptions.shared);
    defer par_sel.deinit();
    const scratch_bytes: usize = keys / 2;
    const stage = try device.buffer(rows * @as(usize, ix.topkParts(keys, scratch_bytes)) * 512 * 4, mtl.ResourceOptions.shared);
    defer stage.deinit();

    const pass = fixture.Pass.begin(queue);
    topkSingle(ref_pipe, pass.e, scores, 0, vis, ref_sel, 0, rows, keys);
    pass.e.barrier();
    ix.encodeTopk512Parallel(&pipes, ref_pipe, pass.e, .{ .buf = scores, .off = 0 }, .{ .buf = vis, .off = 0 }, .{ .buf = par_sel, .off = 0 }, .{ .buf = stage, .off = 0 }, rows, keys, scratch_bytes);
    try fixture.Pass.finish(pass);

    try testing.expectEqualSlices(i32, i32sAt(ref_sel, 0, rows * 512), i32sAt(par_sel, 0, rows * 512));
    for (0..rows) |r| {
        const row_sel = i32sAt(par_sel, r * 512 * 4, 512);
        for (0..512) |i| try testing.expectEqual(@as(i32, @intCast(i)), row_sel[i]);
    }
    std.debug.print("PASS dsv41 metal index longctx: scale-249 overflow cancellation (+inf kept, top-512 == 0..511) byte-equal across all 4 production paths\n", .{});
}

test "dsv41 metal index longctx: extreme e8m0 scales, -0, masks, odd stride, offsets via production encodeDecode" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();

    // Case A: 8 rows x 16384 keys mixing extreme (0..2, 244..255) and normal (3..243) rows inside one 8-row tile.
    {
        const rows: u32 = 8;
        const keys: u32 = 16384;
        const ik_stride: u32 = 68;
        const q = try device.buffer(rows * qrow_bytes, mtl.ResourceOptions.shared);
        defer q.deinit();
        const qs = try device.buffer(rows * qsrow_bytes, mtl.ResourceOptions.shared);
        defer qs.deinit();
        const w = try device.buffer(rows * wrow_bytes, mtl.ResourceOptions.shared);
        defer w.deinit();
        const ik = try device.buffer(@as(usize, keys) * ik_stride, mtl.ResourceOptions.shared);
        defer ik.deinit();
        const cm = try device.buffer(64, mtl.ResourceOptions.shared);
        defer cm.deinit();
        var prng = std.Random.DefaultPrng.init(0x7a319c01);
        const rng = prng.random();
        rng.bytes(bytesAt(q, 0, rows * qrow_bytes));
        const qsb = bytesAt(qs, 0, rows * qsrow_bytes);
        for (qsb, 0..) |*b, i| b.* = @intCast(3 + (i % 241));
        const wb = bytesAt(w, 0, rows * wrow_bytes);
        const wvals = [_]u16{ 0x3f80, 0xbf80, 0x0000, 0x8000, 0x7f80, 0xff80, 0x3f00, 0x4000 };
        for (0..rows * 32) |i| std.mem.writeInt(u16, wb[2 * i ..][0..2], wvals[i % wvals.len], .little);
        // Row 0: subnormals 0, 1, 2 and boundary 3 plus signed -0 nibbles (0x88) in head 1.
        @memcpy(qsb[0..4], &[_]u8{ 0, 1, 2, 3 });
        @memset(bytesAt(q, 64, 64), 0x88);
        // Row 1: upper boundaries 243, 244, 245, 250 with adversarial +6/+4 query codes.
        @memcpy(qsb[qsrow_bytes..][0..4], &[_]u8{ 243, 244, 245, 250 });
        @memset(bytesAt(q, qrow_bytes, 64), 0x77);
        // Row 2: 253 ((+inf)*0 -> NaN), 254, 255 (NaN scale), 249 (cancellation overflow).
        @memcpy(qsb[2 * qsrow_bytes ..][0..4], &[_]u8{ 253, 254, 255, 249 });
        @memset(bytesAt(q, 2 * qrow_bytes, 64), 0x66);
        const ikb = bytesAt(ik, 0, @as(usize, keys) * ik_stride);
        rng.bytes(ikb);
        const kscales = [_]u8{ 0, 1, 2, 3, 127, 243, 244, 254, 255 };
        for (0..keys) |k| {
            const base = k * ik_stride;
            if (k == 0) {
                @memset(ikb[base..][0..64], 0x00);
            } else if (k == 1) {
                @memset(ikb[base..][0..64], 0x88);
            } else if (k == 2) {
                @memset(ikb[base..][0..8], 0x66);
                @memset(ikb[base + 8 ..][0..8], 0xee);
                @memset(ikb[base + 16 ..][0..8], 0x77);
                @memset(ikb[base + 24 ..][0..8], 0xff);
                @memset(ikb[base + 32 ..][0..8], 0x77);
                @memset(ikb[base + 40 ..][0..8], 0xff);
                @memset(ikb[base + 48 ..][0..8], 0x66);
                @memset(ikb[base + 56 ..][0..8], 0xee);
            }
            for (0..4) |g| ikb[base + 64 + g] = kscales[(k + g) % kscales.len];
        }
        const out = try a.alloc(u8, rows * keys * 4);
        defer a.free(out);
        const pcase: ParityCase = .{
            .q = q,
            .qs = qs,
            .w = w,
            .ik = ik,
            .cm = cm,
            .call = .{ .rows = rows, .keys = keys, .start = keys, .ratio = 1, .chunk = 0, .ik_stride = ik_stride },
            .batched_out = out,
        };
        try pcase.checkAllPaths(a, device, queue, &pipes);
    }

    // Case B: non-multiple rows=3, non-multiple keys=16391, odd ik_stride=69, candidate mask, causal ratio=2, offsets.
    {
        const rows: u32 = 3;
        const keys: u32 = 16391;
        const ik_stride: u32 = 69;
        const mask_stride: u32 = std.mem.alignForward(u32, (keys + 7) / 8, 4) + 4;
        const offs: Offs = .{ .q = 2048, .qs = 128, .w = 64, .ik = 256, .cm = 256, .s = 256 };
        const q = try device.buffer(offs.q + rows * qrow_bytes, mtl.ResourceOptions.shared);
        defer q.deinit();
        const qs = try device.buffer(offs.qs + rows * qsrow_bytes, mtl.ResourceOptions.shared);
        defer qs.deinit();
        const w = try device.buffer(offs.w + rows * wrow_bytes, mtl.ResourceOptions.shared);
        defer w.deinit();
        const ik = try device.buffer(offs.ik + @as(usize, keys) * ik_stride, mtl.ResourceOptions.shared);
        defer ik.deinit();
        const cm = try device.buffer(offs.cm + rows * mask_stride, mtl.ResourceOptions.shared);
        defer cm.deinit();
        var prng = std.Random.DefaultPrng.init(0x7a319c02);
        const rng = prng.random();
        rng.bytes(bytesAt(q, 0, offs.q + rows * qrow_bytes));
        const qsb = bytesAt(qs, offs.qs, rows * qsrow_bytes);
        for (qsb, 0..) |*b, i| b.* = @intCast(120 + (i % 15));
        @memcpy(qsb[0..4], &[_]u8{ 0, 2, 244, 249 });
        @memcpy(qsb[qsrow_bytes..][0..4], &[_]u8{ 1, 243, 250, 255 });
        const wb = bytesAt(w, offs.w, rows * wrow_bytes);
        for (0..rows * 32) |i| std.mem.writeInt(u16, wb[2 * i ..][0..2], if (i % 5 == 0) 0xbf80 else 0x3f80, .little);
        const ikb = bytesAt(ik, offs.ik, @as(usize, keys) * ik_stride);
        rng.bytes(ikb);
        for (0..keys) |k| for (0..4) |g| {
            ikb[k * ik_stride + 64 + g] = if (k == 5 and g == 0) 255 else @intCast(124 + ((k + g) % 6));
        };
        const cmb = bytesAt(cm, offs.cm, rows * mask_stride);
        @memset(cmb, 0xff);
        const blocks = (keys + 7) / 8;
        // Row 0 empty mask, row 1 all live, row 2 sparse mask.
        @memset(cmb[0..blocks], 0);
        @memset(cmb[mask_stride..][0..blocks], 1);
        for (0..blocks) |b| cmb[2 * mask_stride + b] = @intFromBool((b % 7) == 0);
        const out = try a.alloc(u8, rows * keys * 4);
        defer a.free(out);
        const pcase: ParityCase = .{
            .q = q,
            .qs = qs,
            .w = w,
            .ik = ik,
            .cm = cm,
            .call = .{ .rows = rows, .keys = keys, .start = keys * 2 - 4, .ratio = 2, .chunk = 0, .ik_stride = ik_stride, .mask_stride = mask_stride },
            .offs = offs,
            .batched_out = out,
        };
        try pcase.checkAllPaths(a, device, queue, &pipes);
    }
    std.debug.print("PASS dsv41 metal index longctx: extreme e8m0 (0..2, 243..255), -0, masks, odd stride, offsets byte-equal across all 4 paths\n", .{});
}

test "dsv41 metal index longctx: parallel topk512 edge visibilities, non-pow2 widths, all-NaN/Inf, guards" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try ix.Pipelines.load(device);
    defer pipes.deinit();
    const ref_pipe = try ix.loadTopk512(device);
    defer ref_pipe.deinit();

    const cases = [_]struct { width: u32, scratch: usize }{
        .{ .width = 511, .scratch = 1 << 20 },
        .{ .width = 512, .scratch = 1 << 20 },
        .{ .width = 513, .scratch = 1 << 20 },
        .{ .width = 16383, .scratch = 1 << 20 },
        .{ .width = 16385, .scratch = 4 * 512 * 4 },
        .{ .width = 40961, .scratch = 5 * 512 * 4 },
        .{ .width = 49153, .scratch = 6 * 512 * 4 },
        .{ .width = 57345, .scratch = 7 * 512 * 4 },
    };
    const rows: usize = 12;
    for (cases) |cs| {
        const w: usize = cs.width;
        const scores = try device.buffer(rows * w * 4 + guard_bytes, mtl.ResourceOptions.shared);
        defer scores.deinit();
        const vis = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
        defer vis.deinit();
        const ref_out = try device.buffer(rows * 512 * 4 + guard_bytes, mtl.ResourceOptions.shared);
        defer ref_out.deinit();
        const par_out = try device.buffer(rows * 512 * 4 + guard_bytes, mtl.ResourceOptions.shared);
        defer par_out.deinit();
        const parts: usize = ix.topkParts(cs.width, cs.scratch);
        const stage = try device.buffer(rows * parts * 512 * 4 + guard_bytes, mtl.ResourceOptions.shared);
        defer stage.deinit();

        @memset(bytesAt(scores, rows * w * 4, guard_bytes), guard_byte);
        @memset(bytesAt(ref_out, 0, rows * 512 * 4 + guard_bytes), guard_byte);
        @memset(bytesAt(par_out, 0, rows * 512 * 4 + guard_bytes), guard_byte);
        @memset(bytesAt(stage, 0, rows * parts * 512 * 4 + guard_bytes), guard_byte);

        const s = f32sAt(scores, 0, rows * w);
        const v = i32sAt(vis, 0, rows);
        const vis_table = [rows]i32{ -1, 0, 1, 511, 512, 513, @intCast(w), @intCast(w + 7), @intCast(w), @intCast(w), @intCast(w), @intCast(w) };
        for (0..rows) |r| {
            v[r] = vis_table[r];
            const row = s[r * w ..][0..w];
            switch (r) {
                0...5 => {
                    for (row, 0..) |*x, i| x.* = if (i % 3 == 0) 1.5 else if (i % 5 == 0) nan_val else -0.5;
                },
                6 => @memset(row, nan_val),
                7 => @memset(row, neg_inf),
                8 => @memset(row, pos_inf),
                9 => @memset(row, 1.25),
                10 => {
                    // Fewer than 512 positive scores so -0.0 and +0.0 directly compete at the top-512 cutoff.
                    @memset(row, -1.0);
                    for (0..@min(w, 200)) |i| row[i] = 2.0;
                    for (0..w) |i| if (i >= 200 and (i % 17) == 0) {
                        row[i] = if ((i / 17) % 2 == 0) neg_zero else 0.0;
                    };
                },
                11 => {
                    // Fewer than 512 finite scores so NaN ranks as -inf at the cutoff and selects lowest indices.
                    @memset(row, nan_val);
                    for (0..@min(w, 200)) |i| row[w - 1 - i] = 3.0;
                },
                else => unreachable,
            }
        }
        const s_snap = try a.dupe(u8, bytesAt(scores, 0, rows * w * 4));
        defer a.free(s_snap);

        const pass = fixture.Pass.begin(queue);
        topkSingle(ref_pipe, pass.e, scores, 0, vis, ref_out, 0, @intCast(rows), cs.width);
        pass.e.barrier();
        ix.encodeTopk512Parallel(&pipes, ref_pipe, pass.e, .{ .buf = scores, .off = 0 }, .{ .buf = vis, .off = 0 }, .{ .buf = par_out, .off = 0 }, .{ .buf = stage, .off = 0 }, @intCast(rows), cs.width, cs.scratch);
        try fixture.Pass.finish(pass);

        try testing.expectEqualSlices(i32, i32sAt(ref_out, 0, rows * 512), i32sAt(par_out, 0, rows * 512));
        try testing.expectEqualSlices(u8, s_snap, bytesAt(scores, 0, rows * w * 4));
        try expectGuard(scores, rows * w * 4, guard_bytes);
        try expectGuard(ref_out, rows * 512 * 4, guard_bytes);
        try expectGuard(par_out, rows * 512 * 4, guard_bytes);
        try expectGuard(stage, rows * parts * 512 * 4, guard_bytes);
        for (0..rows) |r| {
            const keep: usize = @min(@as(usize, 512), if (v[r] <= 0) 0 else @min(w, @as(usize, @intCast(v[r]))));
            const out_r = i32sAt(par_out, r * 512 * 4, 512);
            for (0..keep) |i| {
                try testing.expect(out_r[i] >= 0 and out_r[i] < @as(i32, @intCast(w)));
                if (i > 0) try testing.expect(out_r[i] > out_r[i - 1]);
            }
            for (keep..512) |i| try testing.expectEqual(@as(i32, -1), out_r[i]);
        }
    }
    std.debug.print("PASS dsv41 metal index longctx: topk512 parallel edge visibilities/non-pow2/all-NaN/Inf/guards exact across {d} widths\n", .{cases.len});
}
