//! CUDA lexical gates and convolution publish verified prefixes or one final prompt tail.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
const Control = @import("ple_control_source.zig").Control;

pub fn sizes(c: *const cfg.Config, rows: usize, tail_stride: usize, final_only: bool) ![12]usize {
    return sizesMode(c, rows, tail_stride, final_only, false);
}

fn sizesMode(c: *const cfg.Config, rows: usize, tail_stride: usize, final_only: bool, last_only: bool) ![12]usize {
    const limit: usize = if (final_only or last_only) @import("cuda_prompt_state.zig").max_rows else 128;
    if (rows == 0 or rows > limit or c.hidden == 0 or c.streams == 0 or c.ple_conv < 2 or c.ngram < 2 or
        !std.math.isFinite(c.eps) or c.eps <= 0) return error.Qwen4PleGeometry;
    const wide = try std.math.mul(usize, c.hidden, c.streams);
    const tail_rows = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
    const max = std.math.maxInt(c_int);
    if (wide > 65535 * 512 or wide > max / rows or tail_rows > max - rows) return error.Qwen4PleGeometry;
    const tail = try std.math.mul(usize, tail_rows, wide * 2);
    if ((!last_only and tail_stride < tail) or tail_stride % 16 != 0) return error.Qwen4PleGeometry;
    const kept = if (final_only or last_only) tail else try std.math.add(usize, try std.math.mul(usize, rows - 1, tail_stride), tail);
    const data = rows * wide * 2;
    const scratch = if (final_only) 0 else try std.math.add(usize, tail, data);
    return .{ rows * (wide + c.hidden) * 2, data, wide * 4, wide * 4, wide * 4, data, data, rows * c.streams * 4, try std.math.mul(usize, c.ple_conv, wide * 4), tail, scratch, kept };
}

fn savePrompt(b: anytype, v: anytype, tail: usize, data: usize) !void {
    const fresh = @min(tail, data);
    const old = tail - fresh;
    if (old != 0) try b.copy(v[11].buffer.*, v[11].offset, v[9].buffer.*, v[9].offset + fresh, old);
    try b.copy(v[11].buffer.*, v[11].offset + old, v[6].buffer.*, v[6].offset + data - fresh, fresh);
}

pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const names = [_][:0]const u8{ "qwen4_ple_gate", "qwen4_ple_conv" };
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        module: cuda.Module,
        f: [2]cuda.Function,
        c: *const cfg.Config,
        controls: ?[8]cuda.Function = null,
        fused: ?cuda.Function = null,
        fused_controls: ?[4]cuda.Function = null,
        pub fn enableFused(k: *Self) !void {
            const f = try k.module.function("qwen4_ple_conv_fused");
            if (try f.attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
            k.fused = f;
        }
        pub fn load(d: *const cuda.Driver, image: []const u8, c: *const cfg.Config) !Self {
            return loadControls(d, image, c, false);
        }
        pub fn loadControls(d: *const cuda.Driver, image: []const u8, c: *const cfg.Config, controls: bool) !Self {
            var m = try cuda.Module.load(d, image);
            errdefer m.unload();
            var functions: [2]cuda.Function = undefined;
            for (names, 0..) |name, i| {
                functions[i] = try m.function(name);
                if (try functions[i].attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
            }
            var out: Self = .{ .module = m, .f = functions, .c = c };
            if (controls) {
                var all: [8]cuda.Function = undefined;
                for (@import("ple_control_source.zig").names, 0..) |name, i| {
                    all[i] = try m.function(name);
                    if (try all[i].attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
                }
                out.controls = all;
                try out.enableFused();
                var variants: [4]cuda.Function = undefined;
                for (@import("ple_control_source.zig").fused_names, &variants) |name, *f| {
                    f.* = try m.function(name);
                    if (try f.attribute(.max_threads_per_block) < 512) return error.Qwen4PleThreads;
                }
                out.fused_controls = variants;
            }
            return out;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.module.d) return error.Qwen4PleContext;
            try s.synchronize();
            k.module.unload();
            k.* = undefined;
        }
        pub fn encode(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize) !void {
            return k.encodeMode(b, rows, v, tail_stride, .production, 0, false, false, false);
        }
        pub fn encodeLastOnly(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, last_only: bool) !void {
            return k.encodeMode(b, rows, v, tail_stride, .production, 0, false, last_only, false);
        }
        pub fn encodePrompt(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize) !void {
            return k.encodeMode(b, rows, v, tail_stride, .production, 0, true, false, false);
        }
        pub fn testEncode(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, control: Control, repeat: u32) !void {
            return k.encodeMode(b, rows, v, tail_stride, control, repeat, false, false, false);
        }
        pub fn encodeFused(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, last_only: bool) !void {
            return k.encodeMode(b, rows, v, tail_stride, .production, 0, false, last_only, true);
        }
        pub fn testEncodeFused(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, control: Control, repeat: u32, last_only: bool) !void {
            return k.encodeMode(b, rows, v, tail_stride, control, repeat, false, last_only, true);
        }
        fn encodeMode(k: *const Self, b: anytype, rows: usize, v: [12]View, tail_stride: usize, control: Control, repeat: u32, final_only: bool, last_only: bool, fused: bool) !void {
            const c = k.c;
            var needs = try sizesMode(c, rows, tail_stride, final_only, last_only);
            const wide = c.wide();
            const functions = if (control == .production) k.f else (k.controls orelse return error.Qwen4PleControls)[(@backingInt(control) - 1) * 2 ..][0..2].*;
            const tail = needs[9];
            if (fused and ((!last_only and (tail_stride < tail or tail_stride / 2 > std.math.maxInt(c_int))) or (last_only and tail_stride != 0))) return error.Qwen4PleGeometry;
            const conv = if (!fused) functions[1] else if (control == .production)
                k.fused orelse return error.Qwen4PleFusedUnavailable
            else
                (k.fused_controls orelse return error.Qwen4PleControls)[@backingInt(control) - 1];
            if (fused) needs[10] = 0;
            if (b.stream.d != k.module.d) return error.Qwen4PleContext;
            var pointers: [12]u64 = undefined;
            var ranges: [12]wo.Range = undefined;
            for (v, needs, 0..) |view, n, i| {
                if (n == 0) continue;
                if (view.buffer.d != k.module.d) return error.Qwen4PleContext;
                if (view.offset > view.buffer.len or view.len > view.buffer.len - view.offset or view.len < n) return error.Qwen4PleBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.ptr), view.offset);
                if (address == 0 or address % @as(usize, if ((i >= 2 and i <= 4) or i == 7 or i == 8) 4 else 2) != 0) return error.Qwen4PleAlignment;
                _ = try std.math.add(usize, address, view.len);
                pointers[i] = address;
                ranges[i] = .{ .address = address, .len = view.len };
            }
            for ([_]usize{ 1, 5, 6, 7, 10, 11 }) |i| for (0..12) |j| {
                if (i == j or needs[i] == 0 or needs[j] == 0) continue;
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4PleAlias;
            };
            var a: cuda.Args = .{};
            for ([_]u64{ pointers[0], pointers[0] + wide * 2, pointers[1], pointers[2], pointers[3], pointers[5], pointers[7] }) |ptr| a.add(ptr);
            a.add(c.eps);
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(@as(c_int, @intCast(c.streams)));
            if (control != .production) a.add(repeat);
            try cuda.launch.launch(functions[0], .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, b.stream, &a);
            a = .{};
            for ([_]u64{ pointers[5], pointers[7], pointers[4], pointers[9], pointers[8], pointers[1], pointers[1], pointers[6] }) |ptr| a.add(ptr);
            if (fused) a.add(pointers[11]);
            a.add(c.eps);
            for ([_]usize{ c.hidden, c.streams, c.ple_conv, c.ngram }) |n| a.add(@as(c_int, @intCast(n)));
            if (fused) a.add(@as(c_int, @intCast(tail_stride / 2)));
            if (control != .production) a.add(repeat);
            try cuda.launch.launch(conv, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((wide + 511) / 512) }, .block = .{ .x = 512 } }, b.stream, &a);
            if (fused) return;
            if (final_only) return savePrompt(b, v, tail, needs[6]);
            try b.copy(v[10].buffer.*, v[10].offset, v[9].buffer.*, v[9].offset, tail);
            try b.copy(v[10].buffer.*, v[10].offset + tail, v[6].buffer.*, v[6].offset, rows * wide * 2);
            if (last_only) {
                try b.copy(v[11].buffer.*, v[11].offset, v[10].buffer.*, v[10].offset + rows * wide * 2, tail);
            } else {
                for (0..rows) |r| try b.copy(v[11].buffer.*, v[11].offset + r * tail_stride, v[10].buffer.*, v[10].offset + (r + 1) * wide * 2, tail);
            }
        }
    };
}
