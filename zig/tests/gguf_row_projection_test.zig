//! GGUF row projection on Metal: all ten plain formats against raw GGUF bytes, batch/stride bits and refusals.
const std = @import("std");
const mtl = @import("metal");
const gout = @import("gguf_row_projection");
const row = @import("row_projection");
const gguf = gout;
const gguf_ref = gout.ref;

const opts = mtl.ResourceOptions.shared;
const RefKind = @TypeOf(gguf_ref.kinds[0]);

fn toBf(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn fromBf(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn next(seed: *u64) u8 {
    seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
    return @truncate(seed.* >> 37);
}

fn refKind(kind: gguf.TensorKind) RefKind {
    return @fromBackingInt(@intCast(@backingInt(kind)));
}

fn upload(device: mtl.Device, data: []const u8) !mtl.Buffer {
    const b = try device.buffer(data.len, opts);
    @memcpy(b.contents()[0..data.len], data);
    return b;
}

fn dispatchGout(queue: mtl.Queue, pipes: *const gout.Pipelines, w: gout.Weights, x: mtl.Buffer, x_off: usize, out: mtl.Buffer, out_off: usize, rows: usize, stride: ?usize) !void {
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    const call = if (stride) |s| try gout.callStrided(pipes, w, rows, s) else try gout.call(pipes, w, rows);
    gout.encode(e, call, w, x, x_off, out, out_off);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |m| {
        std.debug.print("GPU failed: {s}\n", .{m});
        return error.GpuFailed;
    }
}

fn dispatchRow(queue: mtl.Queue, pipes: *const row.Pipelines, w: row.Weights, x: mtl.Buffer, out: mtl.Buffer, rows: usize) !void {
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    const call = try row.call(pipes, w, rows, false);
    e.setPipeline(call.pipeline);
    e.setBuffer(x, 0, 0);
    e.setBuffer(w.w, w.w_off, 1);
    e.setBuffer(w.scales, w.s_off, 2);
    e.setBuffer(w.biases, w.b_off, 3);
    e.setValue(call.dims, 4);
    e.setBuffer(out, 0, 5);
    e.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |m| {
        std.debug.print("GPU failed: {s}\n", .{m});
        return error.GpuFailed;
    }
}

fn synthRaw(a: std.mem.Allocator, kind: gguf.TensorKind, n: usize, k: usize, seed: u64) ![]u8 {
    const geom = gguf_ref.geometry(refKind(kind));
    const row_bytes = k / geom.values * geom.bytes;
    const out = try a.alloc(u8, n * row_bytes);
    for (0..n) |col| {
        var s = seed +% 0x9e3779b97f4a7c15 *% (col + 1);
        const bytes = out[col * row_bytes ..][0..row_bytes];
        for (bytes) |*v| v.* = next(&s);
        var at: usize = 0;
        while (at < row_bytes) : (at += geom.bytes) {
            for (geom.halves) |half_at| {
                var bits: u16 = (@as(u16, next(&s)) << 8) | next(&s);
                if ((bits & 0x7c00) == 0x7c00) bits &= ~@as(u16, 0x0400);
                std.mem.writeInt(u16, bytes[at + half_at ..][0..2], bits, .little);
            }
        }
    }
    return out;
}

fn synthX(a: std.mem.Allocator, rows: usize, k: usize, seed: u64) ![]u16 {
    const out = try a.alloc(u16, rows * k);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (out) |*v| v.* = toBf(rng.float(f32) * 4 - 2);
    return out;
}

fn synthCodes(a: std.mem.Allocator, n: usize, k: usize, bits: u8, seed: u64) ![]u8 {
    const out = try a.alloc(u8, n * k);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const top: u32 = @as(u32, 1) << @intCast(bits);
    for (out) |*v| v.* = @intCast(rng.uintLessThan(u32, top));
    return out;
}

fn packCodes(codes: []const u8, bits: u8, words: []u32) void {
    @memset(words, 0);
    for (codes, 0..) |q, i| for (0..bits) |bit| if ((q >> @intCast(bit)) & 1 != 0) {
        const at = i * bits + bit;
        words[at / 32] |= @as(u32, 1) << @intCast(at % 32);
    };
}

fn rowDepth(k: usize) usize {
    return 16 + 3 * ((k + 511) / 512) + 8;
}

fn bound(k: usize, want: f64, mag: f64) f64 {
    const d: f64 = @floatFromInt(rowDepth(k));
    const u = 0x1p-24;
    const gam = d * u / (1 - d * u);
    const work = gam * mag;
    return work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
}

/// Raw GGUF bytes of column `col` against one bf16 row: FP64 output and the magnitude of the kernel's terms.
fn reference(raw: []const u8, kind: gguf.TensorKind, k: usize, x: []const u16, r: usize, col: usize) ![2]f64 {
    const rk = refKind(kind);
    const geom = gguf_ref.geometry(rk);
    const row_bytes = k / geom.values * geom.bytes;
    const cols = raw[col * row_bytes ..][0..row_bytes];
    var want: f64 = 0;
    var mag: f64 = 0;
    var at: usize = 0;
    while (at < k) : (at += geom.group) {
        const block = at / geom.values;
        const block_bytes = cols[block * geom.bytes ..][0..geom.bytes];
        const gi = (at / geom.group) % (geom.values / geom.group);
        const coeff = try gguf_ref.coefficients(rk, block_bytes, gi);
        var qa: f64 = 0;
        var xa: f64 = 0;
        for (0..geom.group) |j| {
            const i = at + j;
            const xv: f64 = fromBf(x[r * k + i]);
            const val = try gguf_ref.value(rk, block_bytes, i % geom.values);
            const q: f64 = @floatFromInt(gguf_ref.code(rk, block_bytes, i % geom.values));
            want += xv * val;
            qa += @abs(q * xv);
            xa += @abs(xv);
        }
        mag += @abs(coeff.s) * qa + @abs(coeff.b) * xa;
    }
    return .{ want, mag };
}

test "GGUF row projection: all ten plain formats match raw FP64, batch and strides are bit-exact" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try gout.Pipelines.load(device);
    defer pipes.deinit();
    const n: usize = 16;
    var checked: usize = 0;
    for (gguf_ref.kinds) |rk| {
        const kind: gguf.TensorKind = @fromBackingInt(@intCast(@backingInt(rk)));
        const geom = gguf_ref.geometry(rk);
        for ([_]usize{ 256, 768 }) |k| {
            const raw = try synthRaw(a, kind, n, k, 0x1000 + k + @backingInt(kind));
            defer a.free(raw);
            var rep = try gguf.affine.repack(a, kind, raw);
            defer rep.deinit();
            const x = try synthX(a, 5, k, 0x2000 + k + @backingInt(kind));
            defer a.free(x);
            const wbuf = try upload(device, std.mem.sliceAsBytes(rep.words));
            defer wbuf.deinit();
            const sbuf = try upload(device, std.mem.sliceAsBytes(rep.scales));
            defer sbuf.deinit();
            const bbuf = try upload(device, std.mem.sliceAsBytes(rep.biases));
            defer bbuf.deinit();
            const xbuf = try upload(device, std.mem.sliceAsBytes(x));
            defer xbuf.deinit();
            const obuf = try device.buffer(5 * n * 2, opts);
            defer obuf.deinit();
            const ld = n + 16;
            const strbuf = try device.buffer(5 * ld * 2, opts);
            defer strbuf.deinit();
            const w = gout.Weights{ .w = wbuf, .scales = sbuf, .biases = bbuf, .n = n, .k = k, .group = geom.group, .bits = geom.bits };
            try dispatchGout(queue, &pipes, w, xbuf, 0, obuf, 0, 5, null);
            const got5 = try a.dupe(u16, obuf.slice(u16, 5 * n));
            defer a.free(got5);
            for (0..5) |r| for (0..n) |col| {
                const ref = try reference(raw, kind, k, x, r, col);
                const got: f64 = fromBf(got5[r * n + col]);
                const allow = bound(k, ref[0], ref[1]);
                if (!(@abs(got - ref[0]) <= allow)) {
                    std.debug.print("{t} k {d} r {d} col {d}: got {e} want {e} allow {e}\n", .{ kind, k, r, col, got, ref[0], allow });
                    return error.ReferenceMismatch;
                }
                checked += 1;
            };
            var single: [5 * 16]u16 = undefined;
            for (0..5) |r| {
                try dispatchGout(queue, &pipes, w, xbuf, r * k * 2, obuf, 0, 1, null);
                @memcpy(single[r * n ..][0..n], obuf.slice(u16, n));
            }
            for ([_]usize{ 2, 3, 5 }) |rows| {
                try dispatchGout(queue, &pipes, w, xbuf, 0, obuf, 0, rows, null);
                const got = obuf.slice(u16, rows * n);
                for (0..rows) |r| try std.testing.expectEqualSlices(u16, single[r * n ..][0..n], got[r * n ..][0..n]);
            }
            for ([_]usize{ 1, 2, 3, 5 }) |rows| {
                try dispatchGout(queue, &pipes, w, xbuf, 0, obuf, 0, rows, null);
                const dense = obuf.slice(u16, rows * n);
                @memset(strbuf.slice(u16, rows * ld), 0xbeef);
                try dispatchGout(queue, &pipes, w, xbuf, 0, strbuf, 0, rows, ld);
                const strided = strbuf.slice(u16, rows * ld);
                for (0..rows) |r| {
                    try std.testing.expectEqualSlices(u16, dense[r * n ..][0..n], strided[r * ld ..][0..n]);
                    for (n..ld) |col| try std.testing.expectEqual(@as(u16, 0xbeef), strided[r * ld + col]);
                }
            }
        }
    }
    std.debug.print("PASS GGUF row projection: {d} outputs across ten formats\n", .{checked});
}

test "GGUF row projection: FP32 metadata witness, BF16-narrowed row_projection leaves the bound" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var gp = try gout.Pipelines.load(device);
    defer gp.deinit();
    var rp = try row.Pipelines.load(device);
    defer rp.deinit();
    const n: usize = 8;
    const k: usize = 256;
    const Witness = struct { kind: gguf.TensorKind, bytes: []const u8, x: [3]u16 };
    var q4k: [144]u8 = @splat(0);
    std.mem.writeInt(u16, q4k[0..2], 0x3c01, .little);
    std.mem.writeInt(u16, q4k[2..4], 0x3c01, .little);
    q4k[4] = 63;
    q4k[8] = 63;
    var q8: [34]u8 = undefined;
    std.mem.writeInt(u16, q8[0..2], 0x7bff, .little);
    @memset(q8[2..], 0xff);
    const cases = [_]Witness{
        .{ .kind = .q4_k, .bytes = &q4k, .x = .{ 0xbc80, 0xb99e, 0 } },
        .{ .kind = .q8_0, .bytes = &q8, .x = .{ 0xb77c, 0xb4a2, 0x315c } },
    };
    for (cases) |item| {
        const block = item.kind.block();
        try std.testing.expectEqual(block.bytes, item.bytes.len);
        if (k % block.values != 0) return error.InvalidBlockShape;
        const blocks_per_row = k / block.values;
        const raw = try a.alloc(u8, n * blocks_per_row * item.bytes.len);
        defer a.free(raw);
        for (0..n) |col| for (0..blocks_per_row) |b| {
            const at = (col * blocks_per_row + b) * item.bytes.len;
            @memcpy(raw[at..][0..item.bytes.len], item.bytes);
        };
        var rep = try gguf.affine.repack(a, item.kind, raw);
        defer rep.deinit();
        const fmt = try gout.formatForKind(item.kind, k);
        try std.testing.expectEqual(n * k, rep.shape.elements);
        try std.testing.expectEqual(n * (k / fmt.group), rep.shape.groups);
        try std.testing.expectEqual(n * k * fmt.bits / 32, rep.shape.words);
        try std.testing.expectEqual(fmt.bits, rep.shape.format.bits);
        try std.testing.expectEqual(fmt.group, rep.shape.format.group);
        try std.testing.expectEqual(n * k * fmt.bits / 32, rep.words.len);
        try std.testing.expectEqual(n * (k / fmt.group), rep.scales.len);
        try std.testing.expectEqual(n * (k / fmt.group), rep.biases.len);
        const x = try a.alloc(u16, k);
        defer a.free(x);
        @memset(x, 0);
        x[0] = item.x[0];
        x[1] = item.x[1];
        x[2] = item.x[2];
        const groups = rep.scales.len;
        const sf = try a.alloc(u16, groups);
        defer a.free(sf);
        const bf = try a.alloc(u16, groups);
        defer a.free(bf);
        for (0..groups) |i| {
            sf[i] = toBf(rep.scales[i]);
            bf[i] = toBf(rep.biases[i]);
        }
        const wbuf = try upload(device, std.mem.sliceAsBytes(rep.words));
        defer wbuf.deinit();
        const sbuf = try upload(device, std.mem.sliceAsBytes(rep.scales));
        defer sbuf.deinit();
        const bbuf = try upload(device, std.mem.sliceAsBytes(rep.biases));
        defer bbuf.deinit();
        const xbuf = try upload(device, std.mem.sliceAsBytes(x));
        defer xbuf.deinit();
        const go = try device.buffer(n * 2, opts);
        defer go.deinit();
        const ro = try device.buffer(n * 2, opts);
        defer ro.deinit();
        const gw = gout.Weights{ .w = wbuf, .scales = sbuf, .biases = bbuf, .n = n, .k = k, .group = fmt.group, .bits = fmt.bits };
        try dispatchGout(queue, &gp, gw, xbuf, 0, go, 0, 1, null);
        // Narrow BF16 metadata in the existing row projection: same words, scales and biases rounded to BF16.
        const sbf = try upload(device, std.mem.sliceAsBytes(sf));
        defer sbf.deinit();
        const bbf = try upload(device, std.mem.sliceAsBytes(bf));
        defer bbf.deinit();
        const rnw = row.Weights{ .w = wbuf, .scales = sbf, .biases = bbf, .n = n, .k = k, .group = fmt.group, .bits = fmt.bits };
        try dispatchRow(queue, &rp, rnw, xbuf, ro, 1);
        for (0..n) |col| {
            const ref = try reference(raw, item.kind, k, x, 0, col);
            const allow = bound(k, ref[0], ref[1]);
            const got_g: f64 = fromBf(go.slice(u16, n)[col]);
            if (!(@abs(got_g - ref[0]) <= allow)) {
                std.debug.print("{t} fp32 col {d} got {e} want {e} allow {e}\n", .{ item.kind, col, got_g, ref[0], allow });
                return error.WitnessOutOfBound;
            }
            const got_r: f64 = fromBf(ro.slice(u16, n)[col]);
            if (!(@abs(got_r - ref[0]) > allow)) {
                std.debug.print("{t} narrowed row col {d} got {e} want {e} allow {e}\n", .{ item.kind, col, got_r, ref[0], allow });
                return error.WitnessDidNotFail;
            }
        }
    }
}

test "GGUF row projection matches row_projection bit for bit on BF16 metadata" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var gp = try gout.Pipelines.load(device);
    defer gp.deinit();
    var rp = try row.Pipelines.load(device);
    defer rp.deinit();
    const n: usize = 64;
    const k: usize = 256;
    const rows: usize = 3;
    for (gout.bit_widths) |bits| for ([_]usize{ 16, 32 }) |group| {
        const x = try synthX(a, rows, k, 0x51 + bits * 7 + group);
        defer a.free(x);
        const codes = try synthCodes(a, n, k, bits, 0x71 + bits * 11 + group);
        defer a.free(codes);
        const words = try a.alloc(u32, n * k * bits / 32);
        defer a.free(words);
        packCodes(codes, bits, words);
        const kg = k / group;
        const sf = try a.alloc(f32, n * kg);
        defer a.free(sf);
        const bf = try a.alloc(f32, n * kg);
        defer a.free(bf);
        const sb = try a.alloc(u16, n * kg);
        defer a.free(sb);
        const bb = try a.alloc(u16, n * kg);
        defer a.free(bb);
        var prng = std.Random.DefaultPrng.init(0x91 + bits * 13 + group);
        const rng = prng.random();
        for (0..n * kg) |i| {
            sb[i] = toBf(rng.float(f32) * 0.02 + 0.001);
            bb[i] = toBf((rng.float(f32) - 0.66) * 0.15);
            sf[i] = fromBf(sb[i]);
            bf[i] = fromBf(bb[i]);
        }
        const wbuf = try upload(device, std.mem.sliceAsBytes(words));
        defer wbuf.deinit();
        const sbuf = try upload(device, std.mem.sliceAsBytes(sb));
        defer sbuf.deinit();
        const bbuf = try upload(device, std.mem.sliceAsBytes(bb));
        defer bbuf.deinit();
        const sf_buf = try upload(device, std.mem.sliceAsBytes(sf));
        defer sf_buf.deinit();
        const bf_buf = try upload(device, std.mem.sliceAsBytes(bf));
        defer bf_buf.deinit();
        const xbuf = try upload(device, std.mem.sliceAsBytes(x));
        defer xbuf.deinit();
        const go = try device.buffer(rows * n * 2, opts);
        defer go.deinit();
        const ro = try device.buffer(rows * n * 2, opts);
        defer ro.deinit();
        const gw = gout.Weights{ .w = wbuf, .scales = sf_buf, .biases = bf_buf, .n = n, .k = k, .group = group, .bits = bits };
        try dispatchGout(queue, &gp, gw, xbuf, 0, go, 0, rows, null);
        const rw = row.Weights{ .w = wbuf, .scales = sbuf, .biases = bbuf, .n = n, .k = k, .group = group, .bits = bits };
        try dispatchRow(queue, &rp, rw, xbuf, ro, rows);
        try std.testing.expectEqualSlices(u16, ro.slice(u16, rows * n), go.slice(u16, rows * n));
    };
}
