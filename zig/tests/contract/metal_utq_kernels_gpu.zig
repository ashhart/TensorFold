//! Live Apple Silicon GPU checks of the UTQ dense, int8_gs64 and routed kernels against exact CPU FP32 references.

const std = @import("std");
const mtl = @import("metal");
const utq = @import("core").utq;
const um = @import("utq_metal");

const Dense = um.dense.DenseFor(mtl);
const Moe = um.moe.MoeFor(mtl);
const Ref = Dense.Ref;
const Code = um.dense.Code;
const round = utq.oracle.bf16Round;

pub const Gpu = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    lut: mtl.Buffer,

    pub fn open() !Gpu {
        const device = mtl.Device.init() catch |err| switch (err) {
            error.NoDevice => return error.SkipZigTest,
            else => return err,
        };
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const lut = try device.buffer(utq.luts.blob_bytes, mtl.ResourceOptions.shared);
        @memcpy(lut.contents()[0..utq.luts.blob_bytes], utq.luts.canonical_blob);
        return .{ .device = device, .queue = queue, .lut = lut };
    }

    pub fn close(g: Gpu) void {
        g.lut.deinit();
        g.queue.deinit();
        g.device.deinit();
    }

    pub fn buffer(g: Gpu, bytes: usize) !mtl.Buffer {
        const b = try g.device.buffer(bytes, mtl.ResourceOptions.shared);
        @memset(b.contents()[0..bytes], 0xA5);
        return b;
    }

    pub fn start(g: Gpu) struct { mtl.CommandBuffer, mtl.ComputeEncoder } {
        const cb = g.queue.commandBuffer();
        return .{ cb, cb.compute(.serial) };
    }

    pub fn finish(cb: mtl.CommandBuffer, enc: mtl.ComputeEncoder) !void {
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.MetalCommandFailed;
    }
};

pub fn bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(round(v))) >> 16);
}

pub fn value(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn fillRows(r: std.Random, out: []u16) void {
    for (out) |*v| v.* = bits(r.floatNorm(f32) * 1.7);
}

/// The kernels' order: 16 contiguous chunks of eight-column blocks, folded by chunk mod 4, then joined pairwise.
fn chunked(w: []const f32, x: []const f32) f32 {
    const per = (w.len / 8 + 15) / 16 * 8;
    var t: [4]f32 = @splat(0);
    for (0..16) |c| {
        var acc: f32 = 0;
        for (@min(c * per, w.len)..@min((c + 1) * per, w.len)) |k| acc = @mulAdd(f32, w[k], x[k], acc);
        t[c & 3] += acc;
    }
    return (t[0] + t[1]) + (t[2] + t[3]);
}

/// A random packed trellis matrix, or a `stack` of them sharing one sign vector.
pub const Packed = struct {
    words: mtl.Buffer,
    scales: mtl.Buffer,
    signs: mtl.Buffer,
    n_rt: usize,
    n_cb: usize,
    eff_n: usize,
    eff_k: usize,
    code: Code,

    pub fn init(g: Gpu, r: std.Random, stack: usize, eff_n: usize, eff_k: usize, code: Code) !Packed {
        const n_rt = (eff_n + 31) / 32;
        const n_cb = (eff_k + 127) / 128 * 16;
        const words = stack * n_rt * n_cb * utq.format.tileWords(code.bpw_x2);
        const p: Packed = .{
            .words = try g.buffer(words * 4),
            .scales = try g.buffer(stack * n_rt * 32 * 4),
            .signs = try g.buffer(n_cb),
            .n_rt = n_rt,
            .n_cb = n_cb,
            .eff_n = eff_n,
            .eff_k = eff_k,
            .code = code,
        };
        r.bytes(p.words.contents()[0 .. words * 4]);
        for (p.scales.slice(f32, stack * n_rt * 32)) |*s| s.* = 0.01 + r.float(f32) * 0.09;
        r.bytes(p.signs.contents()[0..n_cb]);
        return p;
    }

    pub fn deinit(p: Packed) void {
        p.words.deinit();
        p.scales.deinit();
        p.signs.deinit();
    }

    pub fn matrix(p: Packed) Dense.Matrix {
        return .{ .words = .{ .buf = p.words }, .scales = .{ .buf = p.scales }, .signs = .{ .buf = p.signs }, .code = p.code, .n_rt = p.n_rt, .n_cb = p.n_cb, .eff_n = p.eff_n, .eff_k = p.eff_k };
    }

    pub fn experts(p: Packed) Moe.Experts {
        return .{ .words = .{ .buf = p.words }, .scales = .{ .buf = p.scales }, .signs = .{ .buf = p.signs }, .code = p.code };
    }

    /// The conformance oracle's rotation and chunked FP32 projection of one row through expert `e`.
    fn reference(p: Packed, a: std.mem.Allocator, e: usize, x: []const u16, y: []f32) !void {
        const k_pad = p.n_cb * 8;
        const xf = try a.alloc(f32, p.eff_k);
        defer a.free(xf);
        for (xf, x) |*o, b| o.* = value(b);
        const rot = try a.alloc(f32, k_pad);
        defer a.free(rot);
        try utq.oracle.rotateInputBf16(xf, p.signs.contents()[0 .. k_pad / 8], p.eff_k, k_pad, rot);
        const nw = utq.format.tileWords(p.code.bpw_x2);
        const base = e * p.n_rt * p.n_cb * nw;
        const words = p.words.slice(u32, base + p.n_rt * p.n_cb * nw)[base..];
        const scales = p.scales.slice(f32, (e + 1) * p.n_rt * 32)[e * p.n_rt * 32 ..];
        const lut = utq.luts.slice(p.code.cb);
        const w = try a.alloc(f32, k_pad);
        defer a.free(w);
        for (y, 0..) |*o, n| {
            for (0..p.n_cb) |cb| {
                const tile = words[(n / 32 * p.n_cb + cb) * nw ..][0..nw];
                const states = utq.format.unpackTileLaneStates(tile, p.code.bpw_x2, @intCast(n % 32));
                for (0..8) |c| w[cb * 8 + c] = @as(f32, @floatFromInt(lut[utq.format.hashIndex(states[c], p.code.cb)])) / 128.0;
            }
            o.* = chunked(w, rot) * scales[n];
        }
    }
};

fn expectBits(got: []const u16, want: []const u16, what: []const u8) !void {
    var wrong: usize = 0;
    for (got, want) |a, b| wrong += @intFromBool(a != b);
    if (wrong != 0) {
        for (got, want, 0..) |a, b, i| if (a != b) {
            std.debug.print("{s}: {d} of {d} values differ (first @{d}: got=0x{x:0>4} want=0x{x:0>4})\n", .{ what, wrong, got.len, i, a, b });
            break;
        };
        return error.UtqKernelMismatch;
    }
}

test "utq metal kernels gpu: dense, auxiliary and expert edges preserve every BF16 bit" {
    try @import("metal_utq_edges_gpu.zig").run(@This());
}

test "utq metal kernels gpu: every rate and codebook projects narrow and wide rows to the oracle's bits" {
    const a = std.testing.allocator;
    const g = try Gpu.open();
    defer g.close();
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const r = prng.random();
    var codes: std.ArrayList(Code) = .empty;
    defer codes.deinit(a);
    for (3..13) |x2| for ([_]utq.CodebookId{ .gauss128_i8, .gauss512_i8, .gauss1024_i8 }) |cb| {
        if (utq.luts.validRateCodebook(@intCast(x2), cb)) try codes.append(a, .{ .bpw_x2 = @intCast(x2), .cb = cb });
    };
    try std.testing.expect(codes.items.len >= 10);
    var pipes = try Dense.load(a, g.device, codes.items);
    defer pipes.deinit();
    const rows = 37;
    for (codes.items) |code| for ([_][2]usize{ .{ 77, 300 }, .{ 32, 512 } }) |nk| {
        const p = try Packed.init(g, r, 1, nk[0], nk[1], code);
        defer p.deinit();
        const x = try g.buffer(rows * nk[1] * 2);
        defer x.deinit();
        fillRows(r, x.slice(u16, rows * nk[1]));
        const want = try a.alloc(u16, rows * nk[0]);
        defer a.free(want);
        const yf = try a.alloc(f32, nk[0]);
        defer a.free(yf);
        for (0..rows) |i| {
            try p.reference(a, 0, x.slice(u16, rows * nk[1])[i * nk[1] ..][0..nk[1]], yf);
            for (want[i * nk[0] ..][0..nk[0]], yf) |*o, v| o.* = bits(v);
        }
        const rot = try g.buffer(try um.dense.rotBytes(p.n_cb * 8, rows));
        defer rot.deinit();
        for (std.enums.values(um.dense.Shape)) |shape| {
            const y = try g.buffer(rows * nk[0] * 2);
            defer y.deinit();
            pipes.shape = shape;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb, const enc = g.start();
            try pipes.encode(enc, p.matrix(), .{ .buf = g.lut }, .{ .buf = x }, .{ .buf = y }, rows, nk[0], .{ .buf = rot });
            try Gpu.finish(cb, enc);
            try expectBits(y.slice(u16, rows * nk[0]), want, @tagName(shape));
        }
    };
}

test "utq metal kernels gpu: int8_gs64 and BF16 matrices project narrow and wide rows to the reference's bits" {
    const a = std.testing.allocator;
    const g = try Gpu.open();
    defer g.close();
    var prng = std.Random.DefaultPrng.init(0xa0c5);
    const r = prng.random();
    var pipes = try Dense.load(a, g.device, &.{});
    defer pipes.deinit();
    const Case = struct { um.dense.AuxKind, usize, usize, usize };
    for ([_]Case{ .{ .int8_gs64, 4, 1024, 35 }, .{ .int8_gs64, 50, 256, 22 }, .{ .int8_gs64, 256, 64, 35 }, .{ .int8_gs64, 33, 704, 3 }, .{ .bf16, 1, 2048, 35 }, .{ .bf16, 70, 200, 22 } }) |case| {
        const kind, const n, const k, const rows = case;
        const w = try g.buffer(n * k * 2);
        defer w.deinit();
        r.bytes(w.contents()[0 .. n * k]);
        // The format's levels span -127..127.
        for (w.contents()[0 .. n * k]) |*b| if (b.* == 0x80) {
            b.* = 0x81;
        };
        const groups = if (kind == .int8_gs64) n * (k / 64) else 0;
        const s = try g.buffer(groups * 2 + 2);
        defer s.deinit();
        for (s.slice(f16, groups)) |*v| v.* = @floatCast(0.001 + r.float(f32) * 0.02);
        const x = try g.buffer(rows * k * 2);
        defer x.deinit();
        fillRows(r, x.slice(u16, rows * k));
        const want = try a.alloc(u16, rows * n);
        defer a.free(want);
        const wf = try a.alloc(f32, n * k);
        defer a.free(wf);
        for (0..groups) |q| try utq.auxiliary.decodeGroup(.int8_gs64, w.contents()[q * 64 ..][0..64], s.contents()[q * 2 ..][0..2], wf[q * 64 ..][0..64]);
        if (kind == .bf16) {
            fillRows(r, w.slice(u16, n * k));
            for (wf, w.slice(u16, n * k)) |*o, b| o.* = value(b);
        }
        const xf = try a.alloc(f32, k);
        defer a.free(xf);
        for (0..rows) |i| {
            for (xf, x.slice(u16, rows * k)[i * k ..][0..k]) |*o, b| o.* = value(b);
            for (0..n) |o| want[i * n + o] = bits(chunked(wf[o * k ..][0..k], xf));
        }
        for (std.enums.values(um.dense.Shape)) |shape| {
            const y = try g.buffer(rows * n * 2);
            defer y.deinit();
            pipes.shape = shape;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb, const enc = g.start();
            pipes.encodeAux(enc, kind, .{ .buf = w }, .{ .buf = s }, .{ .buf = x }, .{ .buf = y }, try um.dense.makeAuxArgs(kind, n, k, rows, n));
            try Gpu.finish(cb, enc);
            try expectBits(y.slice(u16, rows * n), want, @tagName(shape));
        }
    }
}

test "utq metal kernels gpu: routed experts match the reference per pair, narrow and wide, with mixed codes" {
    const a = std.testing.allocator;
    const g = try Gpu.open();
    defer g.close();
    var prng = std.Random.DefaultPrng.init(0x70e);
    const r = prng.random();
    const shape: um.moe.Shape = .{ .experts = 5, .top_k = 2, .hidden = 256, .inter = 128 };
    const rows = 90;
    const pairs = rows * shape.top_k;
    const mixes = [_][3]Code{
        .{ .{ .bpw_x2 = 6, .cb = .gauss128_i8 }, .{ .bpw_x2 = 6, .cb = .gauss128_i8 }, .{ .bpw_x2 = 5, .cb = .gauss128_i8 } },
        .{ .{ .bpw_x2 = 4, .cb = .gauss128_i8 }, .{ .bpw_x2 = 10, .cb = .gauss1024_i8 }, .{ .bpw_x2 = 12, .cb = .gauss1024_i8 } },
    };
    for (mixes) |mix| {
        const gate = try Packed.init(g, r, shape.experts, shape.inter, shape.hidden, mix[0]);
        defer gate.deinit();
        var up = try Packed.init(g, r, shape.experts, shape.inter, shape.hidden, mix[1]);
        defer up.deinit();
        @memcpy(up.signs.contents()[0..up.n_cb], gate.signs.contents()[0..gate.n_cb]);
        const down = try Packed.init(g, r, shape.experts, shape.hidden, shape.inter, mix[2]);
        defer down.deinit();
        const x = try g.buffer(rows * shape.hidden * 2);
        defer x.deinit();
        fillRows(r, x.slice(u16, rows * shape.hidden));
        const picks = try g.buffer(pairs * 4);
        defer picks.deinit();
        // Expert 0 takes most pairs so one expert spans several chunks; expert 4 stays unpicked.
        for (picks.slice(u32, pairs)) |*p| p.* = if (r.boolean()) 0 else r.uintLessThan(u32, 4);
        const want_act = try a.alloc(u16, pairs * shape.inter);
        defer a.free(want_act);
        const want = try a.alloc(u16, pairs * shape.hidden);
        defer a.free(want);
        var gf: [128]f32 = undefined;
        var uf: [128]f32 = undefined;
        var df: [256]f32 = undefined;
        for (0..pairs) |p| {
            const e = picks.slice(u32, pairs)[p];
            const row = x.slice(u16, rows * shape.hidden)[p / shape.top_k * shape.hidden ..][0..shape.hidden];
            try gate.reference(a, e, row, &gf);
            try up.reference(a, e, row, &uf);
            const act = want_act[p * shape.inter ..][0..shape.inter];
            for (act, gf, uf) |*o, gv, uv| {
                const gr = round(gv);
                o.* = bits(round(gr / (1.0 + @exp(-gr))) * round(uv));
            }
            try down.reference(a, e, act, &df);
            for (want[p * shape.hidden ..][0..shape.hidden], df) |*o, v| o.* = bits(v);
        }
        const layer: Moe.Layer = .{ .gate = gate.experts(), .up = up.experts(), .down = down.experts() };
        var pipes = try Moe.load(a, g.device);
        defer pipes.deinit();
        try pipes.prepare(g.device, layer);
        const scratch = try g.buffer((try um.moe.Scratch.init(shape, rows)).total);
        defer scratch.deinit();
        // Uniform descriptors (matching metal_utq_weights.writeMeta) must be 0-ULP bit-identical to uniform kernels.
        const synthMeta = struct {
            fn build(gpu: Gpu, m: Packed, count: usize) !mtl.Buffer {
                const buf = try gpu.buffer(count * @sizeOf(um.moe.ExpertDesc));
                const dst: [*]um.moe.ExpertDesc = @ptrCast(@alignCast(buf.contents()));
                const stride: u64 = @as(u64, m.n_rt) * m.n_cb * utq.format.tileWords(m.code.bpw_x2);
                for (0..count) |e| dst[e] = um.moe.ExpertDesc.of(@as(u64, e) * stride, m.code);
                return buf;
            }
        }.build;
        const gm = try synthMeta(g, gate, shape.experts);
        defer gm.deinit();
        const um_b = try synthMeta(g, up, shape.experts);
        defer um_b.deinit();
        const dm = try synthMeta(g, down, shape.experts);
        defer dm.deinit();
        const pe_unif: Moe.Layer = .{
            .gate = .{ .words = .{ .buf = gate.words }, .scales = .{ .buf = gate.scales }, .signs = .{ .buf = gate.signs }, .code = gate.code, .meta = .{ .buf = gm } },
            .up = .{ .words = .{ .buf = up.words }, .scales = .{ .buf = up.scales }, .signs = .{ .buf = up.signs }, .code = up.code, .meta = .{ .buf = um_b } },
            .down = .{ .words = .{ .buf = down.words }, .scales = .{ .buf = down.scales }, .signs = .{ .buf = down.signs }, .code = down.code, .meta = .{ .buf = dm } },
        };
        try pipes.prepare(g.device, pe_unif);
        for ([_]usize{ 0, rows }) |narrow_max| {
            const acts = try g.buffer(pairs * shape.inter * 2);
            defer acts.deinit();
            const out = try g.buffer(pairs * shape.hidden * 2);
            defer out.deinit();
            const pe_acts = try g.buffer(pairs * shape.inter * 2);
            defer pe_acts.deinit();
            const pe_out = try g.buffer(pairs * shape.hidden * 2);
            defer pe_out.deinit();
            pipes.narrow_max = narrow_max;
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb, const enc = g.start();
                try pipes.encode(enc, layer, shape, .{ .x = .{ .buf = x }, .picks = .{ .buf = picks }, .acts = .{ .buf = acts }, .out = .{ .buf = out }, .lut = .{ .buf = g.lut }, .scratch = .{ .buf = scratch } }, rows);
                try Gpu.finish(cb, enc);
            }
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb, const enc = g.start();
                try pipes.encode(enc, pe_unif, shape, .{ .x = .{ .buf = x }, .picks = .{ .buf = picks }, .acts = .{ .buf = pe_acts }, .out = .{ .buf = pe_out }, .lut = .{ .buf = g.lut }, .scratch = .{ .buf = scratch } }, rows);
                try Gpu.finish(cb, enc);
            }
            try expectBits(acts.slice(u16, pairs * shape.inter), want_act, if (narrow_max == 0) "wide gate/up" else "narrow gate/up");
            try expectBits(out.slice(u16, pairs * shape.hidden), want, if (narrow_max == 0) "wide down" else "narrow down");
            try expectBits(pe_acts.slice(u16, pairs * shape.inter), acts.slice(u16, pairs * shape.inter), if (narrow_max == 0) "wide pe-uniform vs uniform gate/up" else "narrow pe-uniform vs uniform gate/up");
            try expectBits(pe_out.slice(u16, pairs * shape.hidden), out.slice(u16, pairs * shape.hidden), if (narrow_max == 0) "wide pe-uniform vs uniform down" else "narrow pe-uniform vs uniform down");
        }
    }
}

fn swigluMidpointOk(got: u16, gv: f32, uv: f32) bool {
    const gr = round(gv);
    const ur = round(uv);
    const ev = @exp(-@abs(gr));
    const ev_bits: u32 = @bitCast(ev);
    // Metal 32-bit exp is accurate to <= 3 FP32 ULPs; accept only BF16 outcomes reachable within +/- 3 ULPs of exp.
    for ([_]i32{ -3, -2, -1, 0, 1, 2, 3 }) |delta| {
        const adj = @as(i64, ev_bits) + delta;
        if (adj < 0 or adj > std.math.maxInt(u32)) continue;
        const e: f32 = @bitCast(@as(u32, @intCast(adj)));
        const silu = round((if (gr < 0) gr * e else gr) / (1.0 + e));
        if (bits(silu * ur) == got) return true;
    }
    return false;
}

test "utq metal kernels gpu: per-expert routed rates K=2..5 mixed codebooks match the oracle per pair, narrow and wide" {
    const a = std.testing.allocator;
    const g = try Gpu.open();
    defer g.close();
    var prng = std.Random.DefaultPrng.init(0x9e37);
    const r = prng.random();
    const rows = 70;
    // Mixed cb0/cb1/cb2 tables with shared pairs at distinct offsets and an unrouted expert.
    const gu_all = [7]Code{
        .{ .bpw_x2 = 3, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 8, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 9, .cb = .gauss512_i8 },
        .{ .bpw_x2 = 6, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 10, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 8, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 3, .cb = .gauss128_i8 },
    };
    const dn_all = [7]Code{
        .{ .bpw_x2 = 5, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 9, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 8, .cb = .gauss512_i8 },
        .{ .bpw_x2 = 10, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 3, .cb = .gauss128_i8 },
        .{ .bpw_x2 = 9, .cb = .gauss1024_i8 },
        .{ .bpw_x2 = 5, .cb = .gauss128_i8 },
    };
    const Ragged = struct {
        words: mtl.Buffer,
        scales: mtl.Buffer,
        signs: mtl.Buffer,
        meta: mtl.Buffer,
        codes: []const Code,
        word_offs: [7]u64,
        n_rt: usize,
        n_cb: usize,
        eff_n: usize,
        eff_k: usize,

        fn init(gpu: Gpu, rnd: std.Random, eff_n: usize, eff_k: usize, codes: []const Code) !@This() {
            const k_cnt = codes.len;
            const n_rt = (eff_n + 31) / 32;
            const n_cb = (eff_k + 127) / 128 * 16;
            var offs: [7]u64 = @splat(0);
            var total_words: usize = 0;
            for (codes, 0..) |c, e| {
                offs[e] = total_words;
                total_words += n_rt * n_cb * utq.format.tileWords(c.bpw_x2);
            }
            const res: @This() = .{
                .words = try gpu.buffer(total_words * 4),
                .scales = try gpu.buffer(k_cnt * n_rt * 32 * 4),
                .signs = try gpu.buffer(n_cb),
                .meta = try gpu.buffer(k_cnt * @sizeOf(um.moe.ExpertDesc)),
                .codes = codes,
                .word_offs = offs,
                .n_rt = n_rt,
                .n_cb = n_cb,
                .eff_n = eff_n,
                .eff_k = eff_k,
            };
            rnd.bytes(res.words.contents()[0 .. total_words * 4]);
            for (res.scales.slice(f32, k_cnt * n_rt * 32)) |*s| s.* = 0.01 + rnd.float(f32) * 0.09;
            rnd.bytes(res.signs.contents()[0..n_cb]);
            const md: [*]um.moe.ExpertDesc = @ptrCast(@alignCast(res.meta.contents()));
            for (codes, 0..) |c, e| md[e] = um.moe.ExpertDesc.of(offs[e], c);
            return res;
        }

        fn deinit(self: @This()) void {
            self.meta.deinit();
            self.signs.deinit();
            self.scales.deinit();
            self.words.deinit();
        }

        fn experts(self: @This()) Moe.Experts {
            return .{ .words = .{ .buf = self.words }, .scales = .{ .buf = self.scales }, .signs = .{ .buf = self.signs }, .code = self.codes[0], .meta = .{ .buf = self.meta } };
        }

        fn reference(self: @This(), alloc: std.mem.Allocator, e: usize, x: []const u16, y: []f32) !void {
            const k_pad = self.n_cb * 8;
            const xf = try alloc.alloc(f32, self.eff_k);
            defer alloc.free(xf);
            for (xf, x) |*o, b| o.* = value(b);
            const rot = try alloc.alloc(f32, k_pad);
            defer alloc.free(rot);
            try utq.oracle.rotateInputBf16(xf, self.signs.contents()[0 .. k_pad / 8], self.eff_k, k_pad, rot);
            const c = self.codes[e];
            const nw = utq.format.tileWords(c.bpw_x2);
            const base: usize = @intCast(self.word_offs[e]);
            const words = self.words.slice(u32, base + self.n_rt * self.n_cb * nw)[base..];
            const scales = self.scales.slice(f32, (e + 1) * self.n_rt * 32)[e * self.n_rt * 32 ..];
            const lut = utq.luts.slice(c.cb);
            const w = try alloc.alloc(f32, k_pad);
            defer alloc.free(w);
            for (y, 0..) |*o, n| {
                for (0..self.n_cb) |cb| {
                    const tile = words[(n / 32 * self.n_cb + cb) * nw ..][0..nw];
                    const states = utq.format.unpackTileLaneStates(tile, c.bpw_x2, @intCast(n % 32));
                    for (0..8) |col| w[cb * 8 + col] = @as(f32, @floatFromInt(lut[utq.format.hashIndex(states[col], c.cb)])) / 128.0;
                }
                o.* = chunked(w, rot) * scales[n];
            }
        }
    };

    var pipes = try Moe.load(a, g.device);
    defer pipes.deinit();
    for ([_]usize{ 2, 3, 4, 5 }) |k_cnt| {
        const experts = k_cnt + 2; // includes shared-pair experts at distinct offsets + 1 unrouted expert
        const shape: um.moe.Shape = .{ .experts = experts, .top_k = 2, .hidden = 256, .inter = 128 };
        const pairs = rows * shape.top_k;
        var gu_codes: [7]Code = undefined;
        var dn_codes: [7]Code = undefined;
        for (0..k_cnt) |i| {
            gu_codes[i] = gu_all[i];
            dn_codes[i] = dn_all[i];
        }
        gu_codes[k_cnt] = gu_all[1];
        dn_codes[k_cnt] = dn_all[1];
        gu_codes[k_cnt + 1] = gu_all[0];
        dn_codes[k_cnt + 1] = dn_all[0];
        const gate = try Ragged.init(g, r, shape.inter, shape.hidden, gu_codes[0..experts]);
        defer gate.deinit();
        var up = try Ragged.init(g, r, shape.inter, shape.hidden, gu_codes[0..experts]);
        defer up.deinit();
        @memcpy(up.signs.contents()[0..up.n_cb], gate.signs.contents()[0..gate.n_cb]);
        const down = try Ragged.init(g, r, shape.hidden, shape.inter, dn_codes[0..experts]);
        defer down.deinit();
        const x = try g.buffer(rows * shape.hidden * 2);
        defer x.deinit();
        fillRows(r, x.slice(u16, rows * shape.hidden));
        const picks = try g.buffer(pairs * 4);
        defer picks.deinit();
        for (picks.slice(u32, pairs), 0..) |*p, idx| p.* = if (idx <= k_cnt) @intCast(k_cnt - idx) else r.uintLessThan(u32, @intCast(k_cnt + 1));
        const want_act = try a.alloc(u16, pairs * shape.inter);
        defer a.free(want_act);
        const want_gf = try a.alloc(f32, pairs * shape.inter);
        defer a.free(want_gf);
        const want_uf = try a.alloc(f32, pairs * shape.inter);
        defer a.free(want_uf);
        const want = try a.alloc(u16, pairs * shape.hidden);
        defer a.free(want);
        var df: [256]f32 = undefined;
        for (0..pairs) |p| {
            const e = picks.slice(u32, pairs)[p];
            const row = x.slice(u16, rows * shape.hidden)[p / shape.top_k * shape.hidden ..][0..shape.hidden];
            const gf = want_gf[p * shape.inter ..][0..shape.inter];
            const uf = want_uf[p * shape.inter ..][0..shape.inter];
            try gate.reference(a, e, row, gf);
            try up.reference(a, e, row, uf);
            for (want_act[p * shape.inter ..][0..shape.inter], gf, uf) |*o, gv, uv| {
                const gr = round(gv);
                const ev = @exp(-@abs(gr));
                o.* = bits(round((if (gr < 0) gr * ev else gr) / (1.0 + ev)) * round(uv));
            }
        }
        const layer: Moe.Layer = .{ .gate = gate.experts(), .up = up.experts(), .down = down.experts() };
        try pipes.prepare(g.device, layer);
        const scratch = try g.buffer((try um.moe.Scratch.init(shape, rows)).total);
        defer scratch.deinit();
        const wide_acts = try g.buffer(pairs * shape.inter * 2);
        defer wide_acts.deinit();
        const wide_out = try g.buffer(pairs * shape.hidden * 2);
        defer wide_out.deinit();
        const narrow_acts = try g.buffer(pairs * shape.inter * 2);
        defer narrow_acts.deinit();
        const narrow_out = try g.buffer(pairs * shape.hidden * 2);
        defer narrow_out.deinit();
        for ([_]struct { nm: usize, acts: mtl.Buffer, out: mtl.Buffer }{ .{ .nm = 0, .acts = wide_acts, .out = wide_out }, .{ .nm = rows, .acts = narrow_acts, .out = narrow_out } }) |run_cfg| {
            pipes.narrow_max = run_cfg.nm;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb, const enc = g.start();
            try pipes.encode(enc, layer, shape, .{ .x = .{ .buf = x }, .picks = .{ .buf = picks }, .acts = .{ .buf = run_cfg.acts }, .out = .{ .buf = run_cfg.out }, .lut = .{ .buf = g.lut }, .scratch = .{ .buf = scratch } }, rows);
            try Gpu.finish(cb, enc);
        }
        try expectBits(narrow_acts.slice(u16, pairs * shape.inter), wide_acts.slice(u16, pairs * shape.inter), "narrow vs wide pe gate/up");
        try expectBits(narrow_out.slice(u16, pairs * shape.hidden), wide_out.slice(u16, pairs * shape.hidden), "narrow vs wide pe down");
        var exp_ties: usize = 0;
        for (wide_acts.slice(u16, pairs * shape.inter), want_act, want_gf, want_uf) |ga, wa, gv, uv| {
            if (ga != wa) {
                try std.testing.expect(swigluMidpointOk(ga, gv, uv));
                exp_ties += 1;
            }
        }
        try std.testing.expect(exp_ties <= 8);
        for (0..pairs) |p| {
            const e = picks.slice(u32, pairs)[p];
            try down.reference(a, e, wide_acts.slice(u16, pairs * shape.inter)[p * shape.inter ..][0..shape.inter], &df);
            for (want[p * shape.hidden ..][0..shape.hidden], df) |*o, v| o.* = bits(v);
        }
        try expectBits(wide_out.slice(u16, pairs * shape.hidden), want, "wide pe down vs oracle");
    }
}
