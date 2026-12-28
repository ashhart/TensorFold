//! Qwen4 uses Flash Next's maintained 128-wide recurrence with runtime heads, exact weight reads and explicit gating.
const std = @import("std");
const wo = @import("core").weight_only;
pub const Gate = enum(c_int) { silu, sigmoid };
pub const Control = @import("gdn_control_source.zig").Control;
pub const Params = struct { rows: usize, keys: usize, values: usize, eps: f32, gate: Gate = .silu, weight_flags: u4 = 3, row_stride: usize = 0, final_only: bool = false };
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
    if (p.row_stride != 0 and (p.row_stride < @max(state, conv) or p.row_stride % 16 != 0)) return error.Qwen4GdnShape;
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
    if (dest.len < try extent(p, z.conv_state) or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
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
    if (dest.len < try extent(p, z.conv_state) or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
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
/// Fall back to saveConvCols/queued copies for older images, unaligned spans or overlapping state.
pub fn saveConvFast(comptime C: type, g: anytype, p: Params, dest: anytype, projection: anytype, prior: anytype) !void {
    const f = g.gdn_save orelse return saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
    const z = try sizes(p);
    const bytes = try extent(p, z.conv_state);
    if (dest.len < bytes or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
    const d = try g.range(dest.buffer, dest.offset, bytes);
    const x = try g.range(projection.buffer, projection.offset, z.projection);
    const c = try g.range(prior.buffer, prior.offset, z.conv_state);
    const plan = savePlan(p, z, d, x, c) orelse return saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
    var args: C.Args = .{};
    args.add(@as(u64, @intCast(d.address)));
    args.add(@as(u64, @intCast(x.address)));
    args.add(@as(u64, @intCast(c.address)));
    args.add(plan.stride);
    args.add(plan.input_stride);
    args.add(plan.width);
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = 1024 } }, g.backend.stream, &args);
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
fn overlaps(a: wo.Range, b: wo.Range) bool {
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
pub const WyScratch = struct { main: u64, main_len: usize, aux: u64, aux_len: usize };
pub const WyLayout = struct { kn: usize, vu: usize, w: usize, ys: usize, main_bytes: usize, g: usize, aux_bytes: usize };
pub const wy_recur_smem: u32 = 3 * 32 * 132 * 4 + 2 * 32 * 36 * 4 + 32 * 4;

/// Byte offsets inside the WY GDN scratch buffers for `p`; fails closed on overflow or bad shape.
pub fn wyLayout(p: Params) !WyLayout {
    _ = try sizes(p);
    const qn = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.keys), 128 * 4);
    const vu = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 128 * 4);
    const kn_off = qn;
    const vu_off = try std.math.add(usize, kn_off, qn);
    const w_off = try std.math.add(usize, vu_off, vu);
    const ys_off = try std.math.add(usize, w_off, vu);
    const main_bytes = try std.math.add(usize, ys_off, vu);
    const gb = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 8);
    const g = try std.math.mul(usize, try std.math.mul(usize, p.rows, p.values), 4);
    return .{ .kn = kn_off, .vu = vu_off, .w = w_off, .ys = ys_off, .main_bytes = main_bytes, .g = gb, .aux_bytes = try std.math.add(usize, gb, g) };
}

pub fn wyScratchFits(p: Params, sc: WyScratch) bool {
    const lay = wyLayout(p) catch return false;
    if (sc.main == 0 or sc.aux == 0 or sc.main % 16 != 0 or sc.aux % 16 != 0) return false;
    return sc.main_len >= lay.main_bytes and sc.aux_len >= lay.aux_bytes;
}

pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        const WyFns = struct { front: cuda.Function, prep: cuda.Function, recur: cuda.Function, back: cuda.Function };
        const M1Fns = struct { step: cuda.Function, norm: cuda.Function };
        module: cuda.Module,
        function: cuda.Function,
        final_only: bool = false,
        wy: ?WyFns = null,
        m1: ?M1Fns = null,
        controls: ?[4]cuda.Function = null,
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
                    const mn: ?cuda.Function = if (comptime @hasDecl(cuda.Module, "optionalFunction")) (module.optionalFunction("qwen4_gdn_m1_norm") catch null) else (module.function("qwen4_gdn_m1_norm") catch null);
                    if (ms != null and mn != null) {
                        if ((ms.?.attribute(.max_threads_per_block) catch 0) >= 128 and (mn.?.attribute(.max_threads_per_block) catch 0) >= 128) {
                            out.m1 = .{ .step = ms.?, .norm = mn.? };
                        }
                    }
                }
                if (loadWy(&module)) |wy| out.wy = wy;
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
        fn loadWy(module: *const cuda.Module) ?WyFns {
            if (comptime !@hasDecl(cuda.Module, "optionalFunction")) return null;
            const front = (module.optionalFunction("qwen4_gdn_wy_front") catch null) orelse return null;
            const prep = (module.optionalFunction("qwen4_gdn_wy_prep") catch null) orelse return null;
            const recur = (module.optionalFunction("qwen4_gdn_wy_recur") catch null) orelse return null;
            const back = (module.optionalFunction("qwen4_gdn_wy_back") catch null) orelse return null;
            return .{ .front = front, .prep = prep, .recur = recur, .back = back };
        }
        fn loadM1(module: *const cuda.Module) ?M1Fns {
            const step = module.function("qwen4_gdn_m1_step") catch return null;
            const norm = module.function("qwen4_gdn_m1_norm") catch return null;
            return .{ .step = step, .norm = norm };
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
        /// Use chunkwise WY TF32 prefill (rows >= 32) or 256-block M=1 decode (rows == 1); else fall back.
        pub fn encodeMode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, last_only: bool, wy_scratch: ?WyScratch) !void {
            if (self.final_only != p.final_only) return error.Qwen4GdnMode;
            if (!p.final_only and p.rows == 1 and self.m1 != null and (ranges[3].address & 15) == 0 and (ranges[9].address & 15) == 0) {
                return self.encodeM1(stream, p, ranges, false);
            }
            if (!p.final_only and last_only and p.rows >= 32 and self.wy != null) if (wy_scratch) |sc| {
                if (wyScratchFits(p, sc)) return self.encodeWy(stream, p, ranges, sc);
            };
            return self.testEncodeMode(stream, p, ranges, .production, 0, last_only);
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
            inline for (.{ ranges[0].address, ranges[6].address }) |addr| na.add(@as(u64, @intCast(addr)));
            na.add(p.eps);
            inline for (.{ ranges[7].address, ranges[8].address }) |addr| na.add(@as(u64, @intCast(addr)));
            na.add(@as(c_int, @intCast(p.keys)));
            na.add(@as(c_int, @intCast(p.values)));
            na.add(@as(c_int, @backingInt(p.gate)));
            na.add(@as(c_int, p.weight_flags));
            try cuda.launch.launch(m1.norm, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 128 } }, stream, &na);
        }
        pub fn encodeWy(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, sc: WyScratch) !void {
            if (stream.d != self.module.d) return error.Qwen4GdnContext;
            if (self.final_only or p.final_only) return error.Qwen4GdnMode;
            const wy = self.wy orelse return error.Qwen4GdnControls;
            if (comptime @hasDecl(cuda.Function, "allowDynamicShared")) try wy.recur.allowDynamicShared(wy_recur_smem);
            try validateMode(p, ranges, true);
            const lay = try wyLayout(p);
            if (!wyScratchFits(p, sc)) return error.Qwen4GdnBuffer;
            const qn = sc.main;
            const kn = sc.main + lay.kn;
            const vu = sc.main + lay.vu;
            const w_buf = sc.main + lay.w;
            const ys = sc.main + lay.ys;
            const gb = sc.aux;
            const g_buf = sc.aux + lay.g;
            const rows_i: c_int = @intCast(p.rows);
            const nk_i: c_int = @intCast(p.keys);
            const nv_i: c_int = @intCast(p.values);
            const wf_i: c_int = p.weight_flags;
            var fa: cuda.Args = .{};
            inline for (.{ ranges[0].address, ranges[1].address, ranges[2].address, ranges[4].address, ranges[5].address }) |addr| fa.add(@as(u64, @intCast(addr)));
            inline for (.{ rows_i, nk_i, nv_i, wf_i }) |v| fa.add(v);
            inline for (.{ qn, kn, vu, gb }) |addr| fa.add(addr);
            try cuda.launch.launch(wy.front, .{ .grid = .{ .x = @intCast((2 * p.keys + p.values + 3) / 4), .y = @intCast(p.rows) }, .block = .{ .x = 128 } }, stream, &fa);
            var pa: cuda.Args = .{};
            inline for (.{ kn, vu, gb }) |addr| pa.add(addr);
            inline for (.{ rows_i, nk_i, nv_i }) |v| pa.add(v);
            inline for (.{ w_buf, g_buf }) |addr| pa.add(addr);
            try cuda.launch.launch(wy.prep, .{ .grid = .{ .x = @intCast((p.rows + 31) / 32), .y = @intCast(p.values) }, .block = .{ .x = 256 } }, stream, &pa);
            var ra: cuda.Args = .{};
            inline for (.{ qn, kn, w_buf, vu, g_buf, @as(u64, @intCast(ranges[3].address)), @as(u64, @intCast(ranges[9].address)) }) |addr| ra.add(addr);
            inline for (.{ rows_i, nk_i, nv_i }) |v| ra.add(v);
            ra.add(ys);
            try cuda.launch.launch(wy.recur, .{ .grid = .{ .x = @intCast(p.values), .y = 4 }, .block = .{ .x = 256 }, .shared = wy_recur_smem }, stream, &ra);
            var ba: cuda.Args = .{};
            inline for (.{ ys, @as(u64, @intCast(ranges[0].address)), @as(u64, @intCast(ranges[6].address)) }) |addr| ba.add(addr);
            ba.add(p.eps);
            inline for (.{ rows_i, nk_i, nv_i, @as(c_int, @backingInt(p.gate)), wf_i }) |v| ba.add(v);
            inline for (.{ @as(u64, @intCast(ranges[7].address)), @as(u64, @intCast(ranges[8].address)) }) |addr| ba.add(addr);
            try cuda.launch.launch(wy.back, .{ .grid = .{ .x = @intCast(p.values), .y = @intCast(p.rows) }, .block = .{ .x = 128 } }, stream, &ba);
        }
        pub fn testEncode(self: *Self, stream: cuda.Stream, p: Params, ranges: [10]wo.Range, control: Control, repeat: u32) !void {
            return self.testEncodeMode(stream, p, ranges, control, repeat, false);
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
                const stride_f32: u64 = if (last_only) 0 else @intCast((if (p.row_stride == 0) (try sizes(p)).state else p.row_stride) / 4);
                args.add(stride_f32);
            }
            if (control != .production) args.add(@as(c_int, @intCast(repeat)));
            try cuda.launch.launch(function, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 1024 } }, stream, &args);
        }
    };
}
