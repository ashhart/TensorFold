const std = @import("std");
const shards = @import("tensorfold").inkling2_metal_host.tfq6_shards;
const fmt = shards.format;
const contract = @import("contract");
const ct = contract.spec;

fn fwht32(x: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step *= 2) {
        var block: usize = 0;
        while (block < 128) : (block += step * 2) for (0..step) |j| {
            const a = x[block + j];
            const b = x[block + j + step];
            x[block + j] = a + b;
            x[block + j + step] = a - b;
        };
    }
    for (x) |*v| v.* *= @as(f32, 0.08838834764831845);
}
fn nearest(x: f32) i8 {
    const f = @floor(x);
    const fraction = x - f;
    const integer: i32 = @intFromFloat(f);
    const quantized = integer + @as(i32, @intFromBool(fraction > 0.5 or (fraction == 0.5 and integer & 1 != 0)));
    return @intCast(std.math.clamp(quantized, -127, 127));
}
pub fn projection(shard: fmt.Tfp6Shard, meta: *align(1) const fmt.Tfp6TensorMeta, x: []const f32, out: []f64, magnitude: []f64) !void {
    return projectionIn(shard, meta, x, out, magnitude, null, .sequential);
}
pub fn projectionIn(shard: fmt.Tfp6Shard, meta: *align(1) const fmt.Tfp6TensorMeta, x: []const f32, out: []f64, magnitude: []f64, accum: ?ct.Accum, order: contract.rows.Order) !void {
    if (x.len != meta.c or out.len != meta.r or magnitude.len != out.len) return error.InvalidTfq6Geometry;
    const rate = try fmt.rateSpec(meta.rate_x2);
    const words = shard.tensorWords(meta);
    const scales = shard.tensorScales(meta);
    const su = shard.tensorSu(meta);
    const sv = shard.tensorSv(meta);
    const blocks = meta.c / 128;
    if (blocks > 18) return error.InvalidTfq6Geometry;
    for (0..meta.r / 128) |br| {
        var sum: [128]f64 = @splat(0);
        var mag: [128]f64 = @splat(0);
        var terms: [128][18]f64 = @splat(@splat(0));
        for (0..blocks) |bc| {
            var rotated: [128]f32 = undefined;
            for (&rotated, 0..) |*v, j| v.* = x[bc * 128 + j] * if (su) |vector| @as(f32, @as(f16, @bitCast(vector[bc * 128 + j]))) else 1;
            fwht32(&rotated);
            var amax: f32 = 0;
            for (rotated) |v| amax = @max(amax, @abs(v));
            const xscale: f32 = if (amax > 0) amax / 127 else 0;
            const inverse: f32 = if (amax > 0) 1 / xscale else 0;
            var quant: [128]i8 = undefined;
            for (&quant, rotated) |*q, value| q.* = nearest(value * inverse);
            const wscale: f32 = @as(f32, @as(f16, @bitCast(scales[br * blocks + bc]))) * rate.unitF32();
            const scale: f32 = wscale * xscale;
            var tile: [256]i8 = undefined;
            for (0..8) |col_tile| for (0..8) |row_tile| {
                const offset = (br * blocks + bc) * rate.block128Words() + (col_tile * 8 + row_tile) * rate.w_tot;
                try fmt.decodeTileI8(words[offset..][0..rate.w_tot], meta.rate_x2, &tile, null);
                for (0..16) |row| {
                    var dot: i32 = 0;
                    for (0..16) |col| dot += @as(i32, tile[row * 16 + col]) * quant[col_tile * 16 + col];
                    const term = @as(f64, @floatFromInt(dot)) * scale;
                    sum[row_tile * 16 + row] += term;
                    terms[row_tile * 16 + row][bc] += term;
                    mag[row_tile * 16 + row] += @abs(term);
                }
            };
        }
        if (accum) |acc| {
            for (&sum, &terms) |*value, *values| value.* = contract.rows.sumIn(acc, order, values[0..blocks]);
            fwhtIn(&sum, acc);
        } else fmt.fwht128(&sum);
        var total: f64 = 0;
        for (mag) |value| total += value / @sqrt(@as(f64, 128));
        for (0..128) |row| {
            const at = br * 128 + row;
            const vector: f64 = if (sv) |values| @as(f16, @bitCast(values[at])) else 1;
            out[at] = if (accum) |acc| rounded(acc, sum[row] * vector) else sum[row] * vector;
            magnitude[at] = total * @abs(vector);
        }
    }
}
fn cap(x: f64, limit: f64) f64 {
    return limit * std.math.tanh(x / limit);
}
pub fn activation(gate: f64, up: f64) f64 {
    const g = ct.fromBf16(ct.toBf16(@floatCast(gate)));
    const u = ct.fromBf16(ct.toBf16(@floatCast(up)));
    const exponential = @exp(-@as(f64, g));
    const sigmoid = if (exponential > std.math.floatMax(f32)) 0 else 1 / (1 + exponential);
    return cap(g, 4) * sigmoid * cap(u, 25);
}
pub fn allowance(gate: f64, up: f64, gate_mag: f64, up_mag: f64, blocks: usize) f64 {
    const gamma = ct.gamma(@floatFromInt(blocks + 16), 0x1p-24);
    const ge = gamma * gate_mag;
    const ue = gamma * up_mag;
    const g = ct.fromBf16(ct.toBf16(@floatCast(gate)));
    const u = ct.fromBf16(ct.toBf16(@floatCast(up)));
    var dg: f64 = 0;
    var du: f64 = 0;
    for ([_]f64{ -1, 1 }) |sign| {
        dg = @max(dg, @abs(@as(f64, ct.fromBf16(ct.toBf16(@floatCast(gate + sign * ge)))) - g));
        du = @max(du, @abs(@as(f64, ct.fromBf16(ct.toBf16(@floatCast(up + sign * ue)))) - u));
    }
    const value = @abs(activation(gate, up));
    // The softcap-sigmoid derivative is bounded by 2; the product permits 50|dg| + 4|du|.
    const work = 50 * dg + 4 * du + 20 * 0x1p-24 * value;
    return work + 0x1p-8 * (value + work) + 0x1p-133;
}

fn rounded(acc: ct.Accum, x: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(x)),
        .f16 => @as(f16, @floatCast(x)),
        .bf16 => ct.fromBf16(ct.toBf16(@floatCast(x))),
        .none => x,
    };
}
fn fwhtIn(x: *[128]f64, acc: ct.Accum) void {
    var step: usize = 1;
    while (step < 128) : (step *= 2) {
        var block: usize = 0;
        while (block < 128) : (block += step * 2) for (0..step) |j| {
            const a = x[block + j];
            const b = x[block + j + step];
            x[block + j] = rounded(acc, a + b);
            x[block + j + step] = rounded(acc, a - b);
        };
    }
    for (x) |*value| value.* = rounded(acc, value.* * @as(f64, @as(f32, 0.08838834764831845)));
}
