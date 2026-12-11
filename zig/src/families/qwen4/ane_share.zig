//! The prompt pass's Neural Engine MLP share: raw gate/up [0,C) on ANE; the GPU keeps the rest, fp32 products and down.
const std = @import("std");
const cfg = @import("config.zig");
const st = @import("core").safetensors;

/// One fp16 plane covers a whole prompt pass: a chunk never exceeds the plane's 128 rows.
pub const width = 128;
pub const slices = 1;

/// The fp16 weights a share holds: every layer's first `columns` gate and up rows.
pub fn weightBytes(c: *const cfg.Config, columns: u32) u64 {
    return 2 * (2 * @as(u64, columns) * c.hidden) * c.layers;
}

/// Known persistent payload: program weights and both fp16 surfaces for the slice.
pub fn admissionBytes(c: *const cfg.Config, columns: u32) !u64 {
    const surfaces = try std.math.mul(u64, @as(u64, c.hidden) + 2 * @as(u64, columns), width * slices * 2);
    return std.math.add(u64, weightBytes(c, columns), surfaces);
}

/// An absent private build/runtime peak price refuses admission rather than silently pricing it at zero.
pub fn totalBytes(c: *const cfg.Config, columns: u32, overhead: ?u64) !u64 {
    if (columns == 0 or columns >= c.intermediate) return error.BadAneShare;
    return std.math.add(u64, try admissionBytes(c, columns), overhead orelse return error.MissingAneOverhead);
}

/// The Metal-only half: per-layer gate/up programs from the checkpoint's stored codes.
pub fn Worker(comptime M: type) type {
    const ane = M.ane;
    const share_mod = M.ane_share;
    const Reader = @import("reader.zig").Reader;
    return struct {
        /// Every layer's program from the stored rows, then the worker that runs them.
        pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, reader: *Reader, c: *const cfg.Config, columns: u32) !*share_mod.Share {
            if (columns == 0 or columns >= c.intermediate) return error.BadAneShare;
            var ctx: Ctx = .{ .a = a, .reader = reader, .c = c, .prefix = reader.namespace.prefix(), .columns = columns, .p = .{} };
            const shape: share_mod.Shape = .{ .input = @intCast(c.hidden), .output = 2 * columns, .layers = @intCast(c.layers), .weights = 2 * @as(u64, columns) * c.hidden };
            return share_mod.Share.init(a, device, queue, &ctx, layer, shape, columns, slices, false);
        }

        const Ctx = struct {
            a: std.mem.Allocator,
            reader: *Reader,
            c: *const cfg.Config,
            prefix: []const u8,
            columns: u32,
            p: cfg.Problem,
        };

        /// One layer's program: dequant the gate and up rows the share owns, then compile the projection slice.
        fn layer(ctx_any: *anyopaque, thread: usize, layer_index: usize) !ane.Program {
            _ = thread;
            const ctx: *Ctx = @ptrCast(@alignCast(ctx_any));
            const cols = ctx.columns;
            const h = ctx.c.hidden;
            const weights = try ane.Blob.init(ctx.a, &.{2 * cols * h});
            defer weights.deinit(ctx.a);
            const mil = try ane.gateUpSlice(ctx.a, h, cols, width, weights.offsets[0]);
            defer ctx.a.free(mil);
            const w1 = weights.values(0, 2 * cols * h);
            var rows = Rows{ .a = ctx.a };
            defer rows.deinit();
            try dequant(&rows, ctx, layer_index, "gate_proj", cols, h, w1[0 .. cols * h]);
            try dequant(&rows, ctx, layer_index, "up_proj", cols, h, w1[cols * h ..]);
            return ane.Program.init(mil, weights.bytes);
        }

        /// A build thread's aligned copies of the tensor ranges dequant reads.
        const Rows = struct {
            a: std.mem.Allocator,
            parts: [3][]align(16) u8 = .{ &.{}, &.{}, &.{} },

            fn read(r: *Rows, i: usize, bytes: []const u8, n: usize) ![]align(16) const u8 {
                if (r.parts[i].len < n) {
                    if (r.parts[i].len > 0) r.a.free(r.parts[i]);
                    r.parts[i] = try r.a.alignedAlloc(u8, .@"16", n);
                }
                const out = r.parts[i][0..n];
                @memcpy(out, bytes[0..n]);
                return out;
            }

            fn deinit(r: *Rows) void {
                for (r.parts) |p| if (p.len > 0) r.a.free(p);
            }
        };

        /// The first `n_out` output rows of a [I][K] projection, as fp16.
        fn dequant(r: *Rows, ctx: *Ctx, layer_index: usize, proj: []const u8, n_out: usize, k: usize, out: []f16) !void {
            var b: [4][320]u8 = undefined;
            const base = try std.fmt.bufPrint(&b[0], "{s}layers.{d}.mlp.{s}", .{ ctx.prefix, layer_index, proj });
            const recipe = try ctx.c.quant.of(base, &ctx.p);
            const wt = try ctx.reader.get(try std.fmt.bufPrint(&b[1], "{s}.weight", .{base}));
            switch (recipe.format) {
                .bf16 => {
                    if (!wt.is(.bf16, &.{ ctx.c.intermediate, k })) return error.BadAneShare;
                    const src = std.mem.bytesAsSlice(u16, try r.read(0, wt.bytes, n_out * k * 2));
                    for (0..n_out) |i| for (0..k) |j| {
                        out[i * k + j] = @floatCast(@as(f32, @bitCast(@as(u32, src[i * k + j]) << 16)));
                    };
                },
                .mlx4, .mlx8 => {
                    const bits: usize = if (recipe.format == .mlx4) 4 else 8;
                    const g: usize = recipe.group;
                    if (g == 0 or k % g != 0 or (g * bits) % 32 != 0 or !wt.is(.u32, &.{ ctx.c.intermediate, k * bits / 32 })) return error.BadAneShare;
                    const tables = k / g;
                    const st_t = try ctx.reader.get(try std.fmt.bufPrint(&b[2], "{s}.scales", .{base}));
                    const bt = try ctx.reader.get(try std.fmt.bufPrint(&b[3], "{s}.biases", .{base}));
                    const elem = st_t.dtype.size();
                    if (elem != bt.dtype.size() or !st_t.is(st_t.dtype, &.{ ctx.c.intermediate, tables }) or !bt.is(bt.dtype, &.{ ctx.c.intermediate, tables })) return error.BadAneShare;
                    const words = std.mem.bytesAsSlice(u32, try r.read(0, wt.bytes, n_out * (k * bits / 8)));
                    const scales = try r.read(1, st_t.bytes, n_out * tables * elem);
                    const biases = try r.read(2, bt.bytes, n_out * tables * elem);
                    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
                    for (0..n_out) |i| for (0..tables) |t| {
                        const scale = at(scales, st_t.dtype, i * tables + t);
                        const bias = at(biases, bt.dtype, i * tables + t);
                        for (0..g) |j| {
                            const e = t * g + j;
                            const code = (words[i * (k * bits / 32) + e * bits / 32] >> @intCast((e * bits) % 32)) & mask;
                            out[i * k + e] = @floatCast(@as(f64, @floatFromInt(code)) * scale + bias);
                        }
                    };
                },
                else => return error.BadAneShare,
            }
        }

        fn at(bytes: []const u8, dtype: st.DType, i: usize) f64 {
            return switch (dtype) {
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)))),
                .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16))),
                .f32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little)))),
                else => 0,
            };
        }
    };
}
