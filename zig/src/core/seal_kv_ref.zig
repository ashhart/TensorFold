// Unwired host reference: shared scalar/trellis records, explicit budgets and transactional publication.
const std = @import("std");
const trellis = @import("seal_kv_trellis.zig");
const table = @import("seal_kv_table.zig");
pub const Budget = table.Budget;
pub const fitTable = table.fit;
pub const Config = struct { bits: u8, window: u8, dim: usize };
pub const Geometry = struct { states: usize, entries: usize, code_bytes: usize, stride: usize, values: usize, bytes: usize };
pub const Requirements = struct { scratch_bytes: usize, work: u64 };

pub fn geometry(c: Config, tokens: usize) !Geometry {
    if ((c.bits != 2 and c.bits != 4) or c.window < c.bits or c.window > 10 or c.dim == 0 or c.dim > 4096 or tokens == 0 or tokens > 4096) return error.BadConfig;
    const stream = try std.math.mul(usize, c.dim, c.bits);
    const code_bytes = try std.math.add(usize, stream, 7) / 8;
    const stride = try std.math.add(usize, 2, code_bytes);
    return .{
        .states = @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(c.window - c.bits)),
        .entries = @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(c.window)),
        .code_bytes = code_bytes,
        .stride = stride,
        .values = try std.math.mul(usize, tokens, c.dim),
        .bytes = try std.math.add(usize, try std.math.mul(usize, 4, c.dim), try std.math.mul(usize, tokens, stride)),
    };
}

// Common layout: dim little-endian F32 means, then each token's BF16 scale and ceil(bits*dim/8) code bytes.
pub fn blockBytes(c: Config, tokens: usize) !usize {
    return (try geometry(c, tokens)).bytes;
}

pub fn requirements(c: Config, tokens: usize, joint: bool) !Requirements {
    const g = try geometry(c, tokens);
    const states = if (joint) g.states else 1;
    const trace = try std.math.mul(usize, try std.math.mul(usize, c.dim, states), 2);
    const cost = try std.math.mul(usize, states, 16);
    const residual = try std.math.mul(usize, c.dim, 8);
    const scratch = try std.math.add(usize, g.bytes, try std.math.add(usize, residual, try std.math.add(usize, cost, trace)));
    const alphabet = @as(u64, 1) << @as(u6, @intCast(c.bits));
    const transitions = try std.math.mul(u64, try std.math.mul(u64, states, states), alphabet);
    const work = try std.math.mul(u64, g.values, try std.math.add(u64, transitions, 8));
    return .{ .scratch_bytes = scratch, .work = work };
}

fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

fn validateBook(c: Config, g: Geometry, book: []const f32, joint: bool) !void {
    const count = if (joint) g.entries else @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(c.bits));
    if (book.len != count) return error.BadLength;
    for (book) |x| if (!std.math.isFinite(x)) return error.NonFinite;
}

fn getF32(src: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, src[0..4], .little));
}

fn putF32(dst: []u8, value: f32) void {
    std.mem.writeInt(u32, dst[0..4], @bitCast(value), .little);
}

pub fn meanAt(c: Config, record: []const u8, channel: usize) !f32 {
    if (channel >= c.dim or record.len < try std.math.mul(usize, c.dim, 4)) return error.BadLength;
    const value = getF32(record[channel * 4 ..]);
    if (!std.math.isFinite(value)) return error.BadRecord;
    return value;
}

fn bf16(value: f64) !u16 {
    if (!std.math.isFinite(value) or value < 0 or value > std.math.floatMax(f32)) return error.NonFinite;
    const v: f32 = @floatCast(value);
    const u: u32 = @bitCast(v);
    const rounded = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    if (rounded >= 0x7f80) return error.NonFinite;
    return if (rounded == 0 and value != 0) 1 else @intCast(rounded);
}

fn scaleAt(src: []const u8) !f64 {
    const bits = std.mem.readInt(u16, src[0..2], .little);
    if ((bits & 0x8000) != 0 or (bits & 0x7f80) == 0x7f80) return error.BadRecord;
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

fn decoded(c: Config, book: []const f32, record: []const u8, g: Geometry, token: usize, channel: usize, joint: bool) !f32 {
    const row = record[c.dim * 4 + token * g.stride ..][0..g.stride];
    const width = if (joint) c.window else c.bits;
    const code = trellis.windowAt(row[2..], c.dim * c.bits, (channel + 1) * c.bits - 1, width);
    const value = @as(f64, try meanAt(c, record, channel)) + (try scaleAt(row)) * @as(f64, book[code]);
    if (!std.math.isFinite(value) or @abs(value) > std.math.floatMax(f32)) return error.NonFinite;
    return @floatCast(value);
}

fn checkRecord(c: Config, book: []const f32, record: []const u8, g: Geometry, tokens: usize, joint: bool) !void {
    for (0..tokens) |t| {
        const row = record[c.dim * 4 + t * g.stride ..][0..g.stride];
        const used = c.dim * c.bits % 8;
        if (used != 0 and (row[g.stride - 1] >> @as(u3, @intCast(used))) != 0) return error.BadRecord;
        for (0..c.dim) |j| _ = try decoded(c, book, record, g, t, j, joint);
    }
}

fn seal(a: std.mem.Allocator, c: Config, book: []const f32, input: []const f32, tokens: usize, budget: Budget, out: []u8, joint: bool) !void {
    const g = try geometry(c, tokens);
    try validateBook(c, g, book, joint);
    if (input.len != g.values or out.len != g.bytes) return error.BadLength;
    if (overlap(std.mem.sliceAsBytes(input), out) or overlap(std.mem.sliceAsBytes(book), out)) return error.Aliasing;
    const needed = try requirements(c, tokens, joint);
    try table.admit(needed.scratch_bytes, needed.work, budget);
    for (input) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    const staged = try a.alloc(u8, g.bytes);
    defer a.free(staged);
    const residual = try a.alloc(f64, c.dim);
    defer a.free(residual);
    const states = if (joint) g.states else 1;
    const costs = try a.alloc(f64, 2 * states);
    defer a.free(costs);
    const pred = try a.alloc(u16, c.dim * states);
    defer a.free(pred);
    @memset(staged, 0);
    for (0..c.dim) |j| {
        var sum: f64 = 0;
        for (0..tokens) |t| sum += input[t * c.dim + j];
        putF32(staged[j * 4 ..], @floatCast(sum / @as(f64, @floatFromInt(tokens))));
    }
    for (0..tokens) |t| {
        var squares: f64 = 0;
        for (residual, 0..) |*x, j| {
            x.* = @as(f64, input[t * c.dim + j]) - getF32(staged[j * 4 ..]);
            squares += x.* * x.*;
        }
        const scale_bits = try bf16(@sqrt(squares / @as(f64, @floatFromInt(c.dim))));
        const row = staged[c.dim * 4 + t * g.stride ..][0..g.stride];
        std.mem.writeInt(u16, row[0..2], scale_bits, .little);
        const scale = try scaleAt(row);
        for (residual) |*x| x.* = if (scale == 0) 0 else x.* / scale;
        if (joint) {
            trellis.search(c.bits, c.window, residual, book, costs, pred, row[2..]);
        } else {
            for (residual, 0..) |x, j| {
                var best: usize = 0;
                var distance = std.math.inf(f64);
                for (book, 0..) |value, code| {
                    const delta = x - value;
                    if (delta * delta < distance) {
                        distance = delta * delta;
                        best = code;
                    }
                }
                trellis.put(row[2..], j * c.bits, c.bits, best);
            }
        }
    }
    try checkRecord(c, book, staged, g, tokens, joint);
    @memcpy(out, staged);
}

fn unseal(c: Config, book: []const f32, record: []const u8, tokens: usize, out: []f32, joint: bool) !void {
    const g = try geometry(c, tokens);
    try validateBook(c, g, book, joint);
    if (record.len != g.bytes or out.len != g.values) return error.BadLength;
    if (overlap(record, std.mem.sliceAsBytes(out)) or overlap(std.mem.sliceAsBytes(book), std.mem.sliceAsBytes(out))) return error.Aliasing;
    try checkRecord(c, book, record, g, tokens, joint);
    for (0..tokens) |t| for (0..c.dim) |j| {
        out[t * c.dim + j] = try decoded(c, book, record, g, t, j, joint);
    };
}

pub fn sealBlockTrellis(a: std.mem.Allocator, c: Config, book: []const f32, input: []const f32, tokens: usize, budget: Budget, out: []u8) !void {
    try seal(a, c, book, input, tokens, budget, out, true);
}
pub fn unsealBlockTrellis(c: Config, book: []const f32, record: []const u8, tokens: usize, out: []f32) !void {
    try unseal(c, book, record, tokens, out, true);
}
pub fn sealBlockScalar(a: std.mem.Allocator, c: Config, book: []const f32, input: []const f32, tokens: usize, budget: Budget, out: []u8) !void {
    try seal(a, c, book, input, tokens, budget, out, false);
}
pub fn unsealBlockScalar(c: Config, book: []const f32, record: []const u8, tokens: usize, out: []f32) !void {
    try unseal(c, book, record, tokens, out, false);
}
