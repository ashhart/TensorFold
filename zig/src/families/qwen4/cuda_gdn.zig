//! Qwen4 uses Flash Next's maintained 128-wide recurrence with runtime heads, exact weight reads and explicit gating.
const std = @import("std");
const wo = @import("core").weight_only;
pub const Gate = enum(c_int) { silu, sigmoid };
pub const Control = @import("gdn_control_source.zig").Control;
pub const Params = struct { rows: usize, keys: usize, values: usize, eps: f32, gate: Gate = .silu, weight_flags: u4 = 3, row_stride: usize = 0, state_stride: ?usize = null, final_only: bool = false };
/// Widened storage retains checkpoint dtypes at the convolution and norm rounding nodes.
pub fn weightFlags(conv_bf16: bool, norm_bf16: bool) u4 {
    return @as(u4, if (norm_bf16) 3 else 7) | @as(u4, if (conv_bf16) 8 else 0);
}
pub const Sizes = struct { projection: usize, conv_state: usize, snapshots: usize, conv_weight: usize, state: usize, scalar: usize, norm: usize, output: usize, sums: usize };
pub fn sizes(p: Params) !Sizes {
    if (p.rows == 0 or p.rows > @import("cuda_prompt_state.zig").max_rows or p.keys == 0 or p.values == 0 or p.keys > p.values or p.values % p.keys != 0 or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4GdnShape;
    if (p.weight_flags & 4 != 0 and p.weight_flags & 2 == 0) return error.Qwen4GdnShape;
    const channels = try std.math.add(usize, try std.math.mul(usize, p.keys, 256), try std.math.mul(usize, p.values, 128));
    const width = try std.math.add(usize, channels, try std.math.mul(usize, p.values, 130));
    if (channels > std.math.maxInt(c_int) / 4 or width > std.math.maxInt(c_int)) return error.Qwen4GdnShape;
    const state = try std.math.mul(usize, p.values, 128 * 128 * 4);
    const conv = try std.math.mul(usize, channels, 6);
    if (p.row_stride != 0 and (p.row_stride < conv or p.row_stride % 16 != 0)) return error.Qwen4GdnShape;
    const state_stride = try recurrenceStride(p, state);
    if (state_stride != 0 and (state_stride < state or state_stride % 16 != 0)) return error.Qwen4GdnShape;
    return .{
        .projection = try std.math.mul(usize, try std.math.mul(usize, p.rows, width), 2),
        .conv_state = try std.math.mul(usize, channels, 6),
        .conv_weight = try std.math.mul(usize, channels, if (p.weight_flags & 1 != 0) @as(usize, 16) else 8),
        .state = try std.math.mul(usize, p.values, 128 * 128 * 4),
        .snapshots = try extent(p, state),
        .scalar = try std.math.mul(usize, p.values, 4),
        .norm = if (p.weight_flags & 2 != 0) 512 else 256,
        .output = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 256),
        .sums = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 16),
    };
}
pub fn extent(p: Params, bytes: usize) !usize {
    if (p.rows == 0) return error.Qwen4GdnShape;
    if (p.final_only) return bytes;
    return std.math.add(usize, try std.math.mul(usize, p.rows - 1, try recurrenceStride(p, bytes)), bytes);
}
pub fn recurrenceStride(p: Params, bytes: usize) !usize {
    if (p.state_stride) |stride| return stride;
    return if (p.row_stride == 0) bytes else p.row_stride;
}
pub fn convExtent(p: Params, bytes: usize) !usize {
    if (p.rows == 0) return error.Qwen4GdnShape;
    if (p.final_only) return bytes;
    return std.math.add(usize, try std.math.mul(usize, p.rows - 1, if (p.row_stride == 0) bytes else p.row_stride), bytes);
}
/// Copy the last three raw rows of [prior, projection] for each requested prefix.
pub fn saveConv(backend: anytype, p: Params, dest: anytype, projection: anytype, prior: anytype) !void {
    return saveConvMode(backend, p, dest, projection, prior, false);
}
/// Save every row's convolution tail, or only the final row's tail when `last_only` is set.
pub fn saveConvMode(backend: anytype, p: Params, dest: anytype, projection: anytype, prior: anytype, last_only: bool) !void {
    const z = try sizes(p);
    const width = z.conv_state / 3;
    const input_stride = z.projection / p.rows;
    const stride = if (p.row_stride == 0) z.conv_state else p.row_stride;
    if (last_only) {
        if (dest.len < z.conv_state or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
        const r = p.rows - 1;
        for (0..3) |tap| {
            const at = r + tap + 1;
            if (at < 3) try backend.copy(dest.buffer, dest.offset + tap * width, prior.buffer, prior.offset + at * width, width) else try backend.copy(dest.buffer, dest.offset + tap * width, projection.buffer, projection.offset + (at - 3) * input_stride, width);
        }
        return;
    }
    if (dest.len < try convExtent(p, z.conv_state) or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
    inline for (.{ dest, projection, prior }) |v| {
        _ = std.math.add(usize, v.offset, v.len) catch return error.Qwen4GdnBuffer;
    }
    const kept = if (p.final_only) 1 else p.rows;
    for (0..kept) |r| for (0..3) |tap| {
        const at = p.rows - kept + r + tap + 1;
        if (at < 3) try backend.copy(dest.buffer, dest.offset + r * stride + tap * width, prior.buffer, prior.offset + at * width, width) else try backend.copy(dest.buffer, dest.offset + r * stride + tap * width, projection.buffer, projection.offset + (at - 3) * input_stride, width);
    };
}
/// Multi-row conv tail save via fn_copy_cols; rows <= 2 keep saveConv.
pub fn saveConvCols(comptime C: type, copy_cols: ?C.Function, backend: anytype, p: Params, dest: anytype, projection: anytype, prior: anytype) !void {
    const f = copy_cols orelse return saveConv(backend, p, dest, projection, prior);
    if (p.final_only or p.rows <= 2) return saveConv(backend, p, dest, projection, prior);
    const z = try sizes(p);
    const width = z.conv_state / 3;
    const input_stride = z.projection / p.rows;
    const stride = if (p.row_stride == 0) z.conv_state else p.row_stride;
    if (dest.len < try convExtent(p, z.conv_state) or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
    for (0..3) |tap| {
        const prior_rows = 2 - tap;
        for (0..prior_rows) |r| {
            const at = r + tap + 1;
            try backend.copy(dest.buffer, dest.offset + r * stride + tap * width, prior.buffer, prior.offset + at * width, width);
        }
        const count = p.rows - prior_rows;
        var a: C.Args = .{};
        a.add(try projection.buffer.at(projection.offset));
        a.add(@as(c_longlong, @intCast(input_stride / 2)));
        a.add(try dest.buffer.at(dest.offset + prior_rows * stride + tap * width));
        a.add(@as(c_longlong, @intCast(stride / 2)));
        a.add(@as(c_int, @intCast(width / 2)));
        try C.launch.launch(f, .{ .grid = .{ .x = @as(u32, @intCast((width / 2 + 255) / 256)), .y = @as(u32, @intCast(count)) }, .block = .{ .x = @as(u32, 256) } }, backend.stream, &a);
    }
}
pub const SavePlan = struct { stride: u64, input_stride: u64, width: u32 };
/// Vector strides are in uint4 words. The kernel writes three taps per frame with 32-bit intra-frame indices.
pub fn savePlan(p: Params, z: Sizes, d: wo.Range, x: wo.Range, c: wo.Range) ?SavePlan {
    if (p.final_only) return null;
    const width = z.conv_state / 3;
    const input_stride = z.projection / p.rows;
    const stride = if (p.row_stride == 0) z.conv_state else p.row_stride;
    if ((d.address | x.address | c.address | width | input_stride | stride) & 15 != 0) return null;
    if (z.conv_state / 16 > std.math.maxInt(u32) or overlaps(d, c) or overlaps(d, x)) return null;
    return .{ .stride = @intCast(stride / 16), .input_stride = @intCast(input_stride / 16), .width = @intCast(width / 16) };
}
pub fn overlaps(a: wo.Range, b: wo.Range) bool {
    if (a.len == 0 or b.len == 0) return false;
    return if (a.address <= b.address) b.address - a.address < a.len else a.address - b.address < b.len;
}
pub fn validate(p: Params, ranges: [10]wo.Range) !void {
    return validateMode(p, ranges, false);
}
pub fn validateMode(p: Params, ranges: [10]wo.Range, last_only: bool) !void {
    const s = try sizes(p);
    const bytes = [_]usize{ s.projection, s.conv_state, s.conv_weight, s.state, s.scalar, s.scalar, s.norm, s.output, s.sums, if (last_only) s.state else s.snapshots };
    for (ranges, bytes, 0..) |range, need, i| {
        if (range.address == 0 or range.len < need) return error.Qwen4GdnBuffer;
        _ = std.math.add(usize, range.address, range.len) catch return error.Qwen4GdnBuffer;
        const align_to: usize = if (i == 0 or i == 1 or i == 7 or (i == 2 and p.weight_flags & 1 == 0) or (i == 6 and p.weight_flags & 2 == 0)) 2 else 4;
        if (range.address % align_to != 0) return error.Qwen4GdnAlignment;
    }
    for (7..10) |i| for (0..i) |j| {
        // The recurrence may consume and publish exactly the same state allocation after all input cells are loaded.
        if (!p.final_only and p.rows == 1 and i == 9 and j == 3 and ranges[i].address == ranges[j].address and ranges[i].len == ranges[j].len) continue;
        if (overlaps(ranges[i], ranges[j])) return error.Qwen4GdnAlias;
    };
}
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        module: cuda.Module,
        function: cuda.Function,
        final_only: bool = false,
        m1: ?M1 = null,
        wide: ?Wide = null,
        controls: ?[4]cuda.Function = null,
        const Wide = @import("cuda_gdn_wide.zig").Kernels(cuda);
        const M1 = struct { step: cuda.Function, step_save: ?cuda.Function = null, norm: cuda.Function };
        pub fn load(driver: *const cuda.Driver, image: []const u8) !Self {
            return loadControls(driver, image, false);
        }
        pub fn loadControls(driver: *const cuda.Driver, image: []const u8, controls: bool) !Self {
            return open(driver, image, controls, false);
        }
        pub fn loadPrompt(driver: *const cuda.Driver, image: []const u8) !Self {
            return open(driver, image, false, true);
        }
        fn open(driver: *const cuda.Driver, image: []const u8, controls: bool, final_only: bool) !Self {
            var module = try cuda.Module.load(driver, image);
            errdefer module.unload();
            const function = if (final_only) try module.function("qwen4_gdn_prompt") else try module.function("qwen4_gdn_chain");
            if (try function.attribute(.max_threads_per_block) < 1024) return error.Qwen4GdnThreads;
            var out: Self = .{ .module = module, .function = function, .final_only = final_only };
            if (!final_only) {
                if (comptime @hasDecl(cuda.Function, "attribute")) {
                    const ms: ?cuda.Function = if (comptime @hasDecl(cuda.Module, "optionalFunction")) (module.optionalFunction("qwen4_gdn_m1_step") catch null) else (module.function("qwen4_gdn_m1_step") catch null);
                    const mss: ?cuda.Function = if (comptime @hasDecl(cuda.Module, "optionalFunction")) (module.optionalFunction("qwen4_gdn_m1_step_save") catch null) else (module.function("qwen4_gdn_m1_step_save") catch null);
                    const mn: ?cuda.Function = if (comptime @hasDecl(cuda.Module, "optionalFunction")) (module.optionalFunction("qwen4_gdn_m1_norm") catch null) else (module.function("qwen4_gdn_m1_norm") catch null);
                    if (ms != null and mn != null) {
                        if ((ms.?.attribute(.max_threads_per_block) catch 0) >= 128 and (mn.?.attribute(.max_threads_per_block) catch 0) >= 128) {
                            const ss = if (mss != null and (mss.?.attribute(.max_threads_per_block) catch 0) >= 128) mss else null;
                            out.m1 = .{ .step = ms.?, .step_save = ss, .norm = mn.? };
                        }
                    }
                    out.wide = Wide.load(&module);
                }
            }
            if (controls) {
                var fns: [4]cuda.Function = undefined;
                for (&fns, @import("gdn_control_source.zig").cuda_names) |*f, name| {
                    f.* = try module.function(name);
                    if (try f.attribute(.max_threads_per_block) < 1024) return error.Qwen4GdnThreads;
                }
                out.controls = fns;
            }
            return out;
        }
        pub fn close(self: *Self, stream: cuda.Stream) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            try stream.synchronize();
            self.module.unload();
            self.* = undefined;
        }
        pub fn encode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range) !void {
            return self.testEncodeMode(stream, p, ranges, .production, 0, false);
        }
        pub fn encodeLastOnly(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, last_only: bool) !void {
            if (self.final_only != p.final_only) return error.Qwen4GdnMode;
            if (!p.final_only and p.rows == 1 and self.m1 != null and (ranges[3].address & 15) == 0 and (ranges[9].address & 15) == 0) {
                return self.encodeM1(stream, p, ranges, false);
            }
            return self.testEncodeMode(stream, p, ranges, .production, 0, last_only);
        }
        /// As encodeLastOnly; `strip` is scratch for the wide final-state prompt, without which the chain runs.
        pub fn encodeStrip(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, last_only: bool, strip: ?wo.Range) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (self.final_only != p.final_only) return error.Qwen4GdnMode;
            if (!p.final_only and last_only and strip != null) if (self.wide) |wide| if (try wide.encode(stream, p, ranges, strip.?)) return;
            return self.encodeLastOnly(stream, p, ranges, last_only);
        }
        /// Fused M=1 recurrence + non-overlapping conv-tail save (returns true iff conv tail was already saved).
        pub fn encodeM1Save(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, conv_dest: wo.Range) !bool {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (self.final_only or p.final_only) return error.Qwen4GdnMode;
            const m1 = self.m1 orelse return false;
            const sf = m1.step_save orelse return false;
            if (p.rows != 1 or (ranges[3].address & 15) != 0 or (ranges[9].address & 15) != 0) return false;
            const z = try sizes(p);
            if (conv_dest.len < z.conv_state or p.values * 128 < z.conv_state / 48) return false;
            if (savePlan(p, z, conv_dest, ranges[0], ranges[1]) == null) return false;
            try validateMode(p, ranges, false);
            var sa: cuda.Args = .{};
            inline for (.{ 0, 1, 2, 3, 4, 5, 7, 9 }) |idx| sa.add(@as(u64, @intCast(ranges[idx].address)));
            sa.add(@as(u64, @intCast(conv_dest.address)));
            inline for (.{ @as(c_int, @intCast(p.keys)), @as(c_int, @intCast(p.values)), @as(c_int, p.weight_flags) }) |v| sa.add(v);
            try cuda.launch.launch(sf, .{ .grid = .{ .x = @intCast(p.values), .y = 8 }, .block = .{ .x = 128 } }, stream, &sa);
            var na: cuda.Args = .{};
            inline for (.{ 0, 6 }) |idx| na.add(@as(u64, @intCast(ranges[idx].address)));
            na.add(p.eps);
            inline for (.{ 7, 8 }) |idx| na.add(@as(u64, @intCast(ranges[idx].address)));
            inline for (.{ @as(c_int, @intCast(p.keys)), @as(c_int, @intCast(p.values)), @as(c_int, @backingInt(p.gate)), @as(c_int, p.weight_flags) }) |v| na.add(v);
            try cuda.launch.launch(m1.norm, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 128 } }, stream, &na);
            return true;
        }
        pub fn encodeM1(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, drop_block: bool) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (self.final_only or p.final_only) return error.Qwen4GdnMode;
            if (p.rows != 1) return error.Qwen4GdnShape;
            const m1 = self.m1 orelse return error.Qwen4GdnControls;
            try validateMode(p, ranges, false);
            if ((ranges[3].address & 15) != 0 or (ranges[9].address & 15) != 0) return error.Qwen4GdnAlignment;
            var sa: cuda.Args = .{};
            inline for (.{ 0, 1, 2, 3, 4, 5, 7, 9 }) |idx| sa.add(@as(u64, @intCast(ranges[idx].address)));
            inline for (.{ @as(c_int, @intCast(p.keys)), @as(c_int, @intCast(p.values)), @as(c_int, p.weight_flags) }) |v| sa.add(v);
            try cuda.launch.launch(m1.step, .{ .grid = .{ .x = @intCast(p.values), .y = if (drop_block) 7 else 8 }, .block = .{ .x = 128 } }, stream, &sa);
            var na: cuda.Args = .{};
            inline for (.{ 0, 6 }) |idx| na.add(@as(u64, @intCast(ranges[idx].address)));
            na.add(p.eps);
            inline for (.{ 7, 8 }) |idx| na.add(@as(u64, @intCast(ranges[idx].address)));
            inline for (.{ @as(c_int, @intCast(p.keys)), @as(c_int, @intCast(p.values)), @as(c_int, @backingInt(p.gate)), @as(c_int, p.weight_flags) }) |v| na.add(v);
            try cuda.launch.launch(m1.norm, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 128 } }, stream, &na);
        }
        pub fn testEncode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, control: Control, repeat: u32) !void {
            return self.testEncodeMode(stream, p, ranges, control, repeat, false);
        }
        pub fn testEncodeLastOnly(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range) !void {
            return self.testEncodeMode(stream, p, ranges, .production, 0, true);
        }
        fn testEncodeMode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, control: Control, repeat: u32, last_only: bool) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (self.final_only != p.final_only) return error.Qwen4GdnMode;
            if (repeat > std.math.maxInt(c_int)) return error.Qwen4GdnShape;
            const function = if (control == .production) self.function else (self.controls orelse return error.Qwen4GdnControls)[@backingInt(control) - 1];
            try validateMode(p, ranges, last_only);
            var args: cuda.Args = .{};
            for (ranges[0..7]) |range| args.add(@as(u64, @intCast(range.address)));
            args.add(p.eps);
            args.add(@as(c_int, @intCast(p.rows)));
            for (ranges[7..]) |range| args.add(@as(u64, @intCast(range.address)));
            args.add(@as(c_int, @intCast(p.keys)));
            args.add(@as(c_int, @intCast(p.values)));
            args.add(@as(c_int, @backingInt(p.gate)));
            args.add(@as(c_int, p.weight_flags));
            if (!p.final_only) {
                const stride_f32: u64 = if (last_only) 0 else @intCast(try recurrenceStride(p, (try sizes(p)).state) / 4);
                args.add(stride_f32);
            }
            if (control != .production) args.add(@as(c_int, @intCast(repeat)));
            try cuda.launch.launch(function, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 1024 } }, stream, &args);
        }
    };
}
