//! Flash Next's maintained Metal recurrence with model-specific heads, F32 weight views and per-row kept states.
const std = @import("std");
const gdn = @import("cuda_gdn.zig");
const wo = @import("core").weight_only;
pub const Control = @import("gdn_control_source.zig").Control;
pub fn source(a: std.mem.Allocator, keys: usize, values: usize, gate: gdn.Gate) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, keys, values, gate);
}
pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, keys: usize, values: usize, gate: gdn.Gate) ![]u8 {
    return sources.hybrid.Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), keys, values, gate == .sigmoid);
}
pub const fast_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/gdn_fast.metal") ++
    @embedFile("../../../kernels/metal/qwen4/gdn_batch.metal");
pub const BatchSlot = extern struct { cs: u64, s: u64, cso: u64, so: u64, row0: u32, rows: u32 };
pub const chunk_nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/gdn_chunk_nax.metal") ++
    @embedFile("../../../kernels/metal/qwen4/gdn_chunk_nax_recur.metal");
const ChunkNaxArgs = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    nc: u32,
    is_sigmoid: u32,
    norm_round: u32,
    conv_round: u32,
    eps: f32,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_lg: u64,
    off_beta: u64,
    off_gend: u64,
};
pub const FastArgs = extern struct {
    nk: u32,
    nv: u32,
    rows: u32,
    is_sigmoid: u32,
    norm_round: u32,
    conv_round: u32,
    eps: f32,
    last_only: u32 = 0,
    state_stride: u64,
};
pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        const ChunkNax = struct {
            qkv: metal.Pipeline,
            wy: metal.Pipeline,
            recur: metal.Pipeline,
            scratch: metal.Buffer,
            max_r: usize,
            fn load(device: metal.Device, values: usize, metal4: bool) ?ChunkNax {
                if (comptime !@hasDecl(metal.Device, "tensorUnits") or !@hasDecl(metal.Device, "buffer") or !@hasDecl(metal.Library, "fromSourceNoLog") or !@hasDecl(metal.Pipeline, "initOptional")) return null;
                if (!metal4 or !device.tensorUnits()) return null;
                const lib = metal.Library.fromSourceNoLog(device, chunk_nax_source, metal.CompileOptions.mlx()) catch return null;
                defer lib.deinit();
                const qkv = metal.Pipeline.initOptional(device, lib, "qwen4_gdn_chunk_qkv", false) catch return null;
                errdefer qkv.deinit();
                const wy = metal.Pipeline.initOptional(device, lib, "qwen4_gdn_chunk_wy", false) catch return null;
                errdefer wy.deinit();
                const recur = metal.Pipeline.initOptional(device, lib, "qwen4_gdn_chunk_recur_nax", false) catch return null;
                errdefer recur.deinit();
                if (qkv.maxThreads() < 128 or wy.maxThreads() < 128 or recur.maxThreads() < 128) return null;
                const max_rows_candidates = if (comptime @import("builtin").os.tag == .ios)
                    [_]usize{ 256, 128 }
                else
                    [_]usize{ 8192, 4096, 2048 };
                for (max_rows_candidates) |max_r| {
                    const max_nc: usize = max_r / 64;
                    const mat_b = values * max_r * 128 * 2;
                    const m_b = values * max_nc * 64 * 64 * 2;
                    const vec_b = values * max_r * 4;
                    const gend_b = values * max_nc * 4;
                    const total = mat_b * 6 + m_b + vec_b * 2 + gend_b + 256;
                    if (device.buffer(total, metal.ResourceOptions.private_untracked)) |scratch| {
                        return .{ .qkv = qkv, .wy = wy, .recur = recur, .scratch = scratch, .max_r = max_r };
                    } else |_| {}
                }
                return null;
            }
            pub fn deinit(cn: *ChunkNax) void {
                if (comptime @hasDecl(metal.Buffer, "deinit")) cn.scratch.deinit();
                cn.recur.deinit();
                cn.wy.deinit();
                cn.qkv.deinit();
            }
        };
        device: metal.Device,
        pipe: metal.Pipeline,
        fast_r1: ?metal.Pipeline = null,
        fast_step: ?metal.Pipeline = null,
        fast_norm: ?metal.Pipeline = null,
        fast_norm_b4: ?metal.Pipeline = null,
        fast_batch_r1: ?metal.Pipeline = null,
        fast_batch_step: ?metal.Pipeline = null,
        fast_small_rows: bool = false,
        chunk_nax: ?ChunkNax = null,
        keys: usize,
        values: usize,
        gate: gdn.Gate,
        control: Control = .production,
        pub fn load(device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate) !Self {
            return loadInner(std.heap.page_allocator, device, text, keys, values, gate, .production, false);
        }
        pub fn loadMetal4(device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate, metal4: bool) !Self {
            return loadInner(std.heap.page_allocator, device, text, keys, values, gate, .production, metal4);
        }
        pub fn loadControl(a: std.mem.Allocator, device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate, control: Control) !Self {
            return loadInner(a, device, text, keys, values, gate, control, false);
        }
        fn loadInner(a: std.mem.Allocator, device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate, control: Control, metal4: bool) !Self {
            _ = try gdn.sizes(.{ .rows = 1, .keys = keys, .values = values, .eps = 1e-6 });
            if (values > std.math.maxInt(i32) / (16 * 514)) return error.Qwen4GdnShape;
            const controlled = try @import("gdn_control_source.zig").metal(a, text, control);
            defer a.free(controlled);
            const lib = try metal.Library.fromSource(device, controlled, metal.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try metal.Pipeline.init(device, lib, "qwen4_gdn_chain", false);
            errdefer pipe.deinit();
            if (pipe.maxThreads() < 1024 or pipe.simdWidth() != 32) return error.Qwen4GdnThreads;
            var fast_r1: ?metal.Pipeline = null;
            var fast_step: ?metal.Pipeline = null;
            var fast_norm: ?metal.Pipeline = null;
            var fast_norm_b4: ?metal.Pipeline = null;
            var fast_batch_r1: ?metal.Pipeline = null;
            var fast_batch_step: ?metal.Pipeline = null;
            errdefer {
                if (fast_batch_step) |p| p.deinit();
                if (fast_batch_r1) |p| p.deinit();
                if (fast_norm_b4) |p| p.deinit();
                if (fast_norm) |p| p.deinit();
                if (fast_step) |p| p.deinit();
                if (fast_r1) |p| p.deinit();
            }
            const fast_small_rows = if (comptime @hasDecl(metal.Device, "tensorUnits")) metal4 and device.tensorUnits() else false;
            if (control == .production) if (comptime @hasDecl(metal.Device, "tensorUnits")) {
                if (metal.Library.fromSource(device, fast_source, metal.CompileOptions.mlx())) |flib| {
                    defer flib.deinit();
                    if (metal.Pipeline.init(device, flib, "qwen4_gdn_step_split", false)) |fs| {
                        errdefer fs.deinit();
                        if (metal.Pipeline.init(device, flib, "qwen4_gdn_norm_gate", false)) |fn_p| {
                            errdefer fn_p.deinit();
                            if (metal.Pipeline.init(device, flib, "qwen4_gdn_norm_gate_b4", false)) |fn_b4| {
                                if (fs.maxThreads() >= 256 and fn_p.maxThreads() >= 32 and fn_b4.maxThreads() >= 128) {
                                    fast_step = fs;
                                    fast_norm = fn_p;
                                    fast_norm_b4 = fn_b4;
                                    if (fast_small_rows) {
                                        if (metal.Pipeline.init(device, flib, "qwen4_gdn_step_r1_split", false)) |fr1| {
                                            if (fr1.maxThreads() >= 512) fast_r1 = fr1 else fr1.deinit();
                                        } else |_| {}
                                        if (metal.Pipeline.init(device, flib, "qwen4_gdn_step_batch", false)) |p| {
                                            if (p.maxThreads() >= 256) fast_batch_step = p else p.deinit();
                                        } else |_| {}
                                    }
                                    if (metal.Pipeline.init(device, flib, "qwen4_gdn_batch_r1_split", false)) |p| {
                                        if (p.maxThreads() >= 512) fast_batch_r1 = p else p.deinit();
                                    } else |_| {}
                                } else {
                                    fn_b4.deinit();
                                    fn_p.deinit();
                                    fs.deinit();
                                }
                            } else |_| {
                                fn_p.deinit();
                                fs.deinit();
                            }
                        } else |_| fs.deinit();
                    } else |_| {}
                } else |_| {}
            };
            const chunk_nax = if (control == .production) ChunkNax.load(device, values, metal4) else null;
            return .{ .device = device, .pipe = pipe, .fast_r1 = fast_r1, .fast_step = fast_step, .fast_norm = fast_norm, .fast_norm_b4 = fast_norm_b4, .fast_batch_r1 = fast_batch_r1, .fast_batch_step = fast_batch_step, .fast_small_rows = fast_small_rows, .chunk_nax = chunk_nax, .keys = keys, .values = values, .gate = gate, .control = control };
        }
        pub fn supportsLastOnly(self: *const Self) bool {
            return self.fast_step != null and self.fast_norm != null;
        }
        /// The owner drains its queue before releasing a recurrence used by queued work.
        pub fn deinit(self: *Self) void {
            if (self.chunk_nax) |*cn| cn.deinit();
            if (self.fast_batch_step) |p| p.deinit();
            if (self.fast_batch_r1) |p| p.deinit();
            if (self.fast_norm_b4) |p| p.deinit();
            if (self.fast_norm) |p| p.deinit();
            if (self.fast_step) |p| p.deinit();
            if (self.fast_r1) |p| p.deinit();
            self.pipe.deinit();
            self.* = undefined;
        }
        /// Batched multi-stream GDN recurrence + RMSNorm/gate in 2 dispatches (2..64 streams, 0-ULP exact).
        pub fn encodeBatch(
            self: *const Self,
            encoder: metal.ComputeEncoder,
            p: gdn.Params,
            views: [6]View,
            slots: []const BatchSlot,
            res_ids: anytype,
            all_single: bool,
        ) !bool {
            if (comptime !(@hasDecl(metal.ComputeEncoder, "useResources") and @hasField(metal.Buffer, "id"))) return false;
            if (self.control != .production or slots.len < 2 or slots.len > 64 or p.rows == 0) return false;
            if (p.weight_flags & 3 != 3 or p.keys != self.keys or p.values != self.values or p.gate != self.gate) return false;
            if (encoder.deviceId() != self.device.id) return false;
            const pipe = (if (all_single) self.fast_batch_r1 else self.fast_batch_step) orelse return false;
            const fn_p = self.fast_norm orelse return false;
            const args: FastArgs = .{
                .nk = @intCast(self.keys),
                .nv = @intCast(self.values),
                .rows = @intCast(p.rows),
                .is_sigmoid = @intFromBool(self.gate == .sigmoid),
                .norm_round = if (p.weight_flags & 4 == 0) 1 else 0,
                .conv_round = @intFromBool(p.weight_flags & 8 != 0),
                .eps = p.eps,
                .last_only = 0,
                .state_stride = @intCast(p.row_stride),
            };
            if (res_ids.len != 0) encoder.useResources(res_ids, metal.ResourceUsage.read | metal.ResourceUsage.write);
            encoder.setPipeline(pipe);
            for ([_]usize{ 0, 1, 2, 3, 5 }, 0..) |vi, bi| encoder.setBuffer(views[vi].buffer, views[vi].offset, bi);
            encoder.setBytes(std.mem.sliceAsBytes(slots), 5);
            encoder.setBytes(std.mem.asBytes(&args), 6);
            const thr: usize = if (all_single) 512 else 256;
            encoder.dispatchGroups(metal.Size.of(self.values, 4, slots.len), metal.Size.of(thr, 1, 1));
            encoder.barrier();
            if (self.fast_norm_b4) |fn_b4| {
                encoder.setPipeline(fn_b4);
                encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                encoder.setBuffer(views[4].buffer, views[4].offset, 1);
                encoder.setBuffer(views[5].buffer, views[5].offset, 2);
                encoder.setBytes(std.mem.asBytes(&args), 3);
                encoder.dispatchGroups(metal.Size.of(self.values, (p.rows + 3) / 4, 1), metal.Size.of(128, 1, 1));
            } else {
                encoder.setPipeline(fn_p);
                encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                encoder.setBuffer(views[4].buffer, views[4].offset, 1);
                encoder.setBuffer(views[5].buffer, views[5].offset, 2);
                encoder.setBytes(std.mem.asBytes(&args), 3);
                encoder.dispatchGroups(metal.Size.of(self.values, p.rows, 1), metal.Size.of(32, 1, 1));
            }
            encoder.barrier();
            return true;
        }
        pub fn encode(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View) !void {
            return self.encodeMode(encoder, p, views, 0, false);
        }
        pub fn encodeLastOnly(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View, last_only: bool) !void {
            return self.encodeMode(encoder, p, views, 0, last_only);
        }
        pub fn testEncode(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View, repeat: u32) !void {
            return self.encodeMode(encoder, p, views, repeat, false);
        }
        fn encodeMode(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View, repeat: u32, last_only: bool) !void {
            const max_rows: usize = if (last_only and self.control == .production) 8192 else 16;
            if (p.rows > max_rows or p.weight_flags & 3 != 3 or p.keys != self.keys or p.values != self.values or p.gate != self.gate) return error.Qwen4GdnShape;
            const sizes = try gdn.sizes(p);
            if (encoder.deviceId() != self.device.id) return error.Qwen4GdnContext;
            const conv_out_need = if (last_only) sizes.conv_state else try gdn.extent(p, sizes.conv_state);
            const state_out_need = if (last_only) sizes.state else sizes.snapshots;
            const needs = [_]usize{ sizes.projection, sizes.conv_state, sizes.state, sizes.conv_weight, sizes.scalar, sizes.scalar, sizes.norm, sizes.output, conv_out_need, state_out_need };
            var ranges: [10]wo.Range = undefined;
            for (views, needs, 0..) |view, need, i| {
                if (view.buffer.deviceId() != self.device.id) return error.Qwen4GdnContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < need) return error.Qwen4GdnBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                const alignment: usize = if (i == 2 or i == 9) 16 else if (i == 0 or i == 1 or i == 7 or i == 8) 2 else 4;
                if (address == 0 or address % alignment != 0) return error.Qwen4GdnAlignment;
                _ = try std.math.add(usize, address, view.len);
                ranges[i] = .{ .address = address, .len = view.len };
            }
            for (7..10) |i| for (0..i) |j| {
                const x = ranges[i];
                const y = ranges[j];
                if (i == 9 and j == 8 and p.row_stride != 0) {
                    // Conv and recurrent outputs share complete frames, but their actual per-row writes are disjoint.
                    for (0..p.rows) |sr| for (0..p.rows) |cr| {
                        const sa = x.address + sr * p.row_stride;
                        const ca = y.address + cr * p.row_stride;
                        if (if (sa <= ca) ca - sa < sizes.state else sa - ca < sizes.conv_state) return error.Qwen4GdnAlias;
                    };
                    continue;
                }
                const overlap = if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len;
                if (overlap) return error.Qwen4GdnAlias;
            };
            if (self.control == .production and p.rows == 1) if (self.fast_r1) |fr1| if (self.fast_norm) |fn_p| {
                const args: FastArgs = .{
                    .nk = @intCast(self.keys),
                    .nv = @intCast(self.values),
                    .rows = 1,
                    .is_sigmoid = @intFromBool(self.gate == .sigmoid),
                    .norm_round = if (p.weight_flags & 4 == 0) 1 else 0,
                    .conv_round = @intFromBool(p.weight_flags & 8 != 0),
                    .eps = p.eps,
                    .last_only = @intFromBool(last_only),
                    .state_stride = @intCast(p.row_stride),
                };
                encoder.setPipeline(fr1);
                for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9 }, 0..) |vi, bi| {
                    encoder.setBuffer(views[vi].buffer, views[vi].offset, bi);
                }
                encoder.setBytes(std.mem.asBytes(&args), 9);
                encoder.dispatchGroups(metal.Size.of(p.values, 4, 1), metal.Size.of(512, 1, 1));
                encoder.barrier();
                encoder.setPipeline(fn_p);
                encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                encoder.setBuffer(views[6].buffer, views[6].offset, 1);
                encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                encoder.setBytes(std.mem.asBytes(&args), 3);
                encoder.dispatchGroups(metal.Size.of(p.values, 1, 1), metal.Size.of(32, 1, 1));
                encoder.barrier();
                return;
            };
            if (self.control == .production and last_only and p.rows >= 32) if (self.chunk_nax) |cn| if (p.rows <= cn.max_r) if (self.fast_norm) |fn_p| {
                const nc: usize = (p.rows + 63) / 64;
                const r_pad: usize = nc * 64;
                const mat_b: u64 = @intCast(self.values * r_pad * 128 * 2);
                const m_b: u64 = @intCast(self.values * nc * 64 * 64 * 2);
                const vec_b: u64 = @intCast(self.values * r_pad * 4);
                const cargs: ChunkNaxArgs = .{
                    .nk = @intCast(self.keys),
                    .nv = @intCast(self.values),
                    .rows = @intCast(p.rows),
                    .nc = @intCast(nc),
                    .is_sigmoid = @intFromBool(self.gate == .sigmoid),
                    .norm_round = if (p.weight_flags & 4 == 0) 1 else 0,
                    .conv_round = @intFromBool(p.weight_flags & 8 != 0),
                    .eps = p.eps,
                    .off_q = 0,
                    .off_k = mat_b,
                    .off_v = mat_b * 2,
                    .off_w = mat_b * 3,
                    .off_u = mat_b * 4,
                    .off_kdt = mat_b * 5,
                    .off_m = mat_b * 6,
                    .off_lg = mat_b * 6 + m_b,
                    .off_beta = mat_b * 6 + m_b + vec_b,
                    .off_gend = mat_b * 6 + m_b + vec_b * 2,
                };
                encoder.setPipeline(cn.qkv);
                for ([_]usize{ 0, 1, 3, 4, 5, 8 }, 0..) |vi, bi| encoder.setBuffer(views[vi].buffer, views[vi].offset, bi);
                encoder.setBuffer(cn.scratch, 0, 6);
                encoder.setBytes(std.mem.asBytes(&cargs), 7);
                encoder.dispatchGroups(metal.Size.of(self.values, r_pad / 8, 1), metal.Size.of(128, 1, 1));
                encoder.barrier();

                encoder.setPipeline(cn.wy);
                encoder.setBuffer(cn.scratch, 0, 0);
                encoder.setBytes(std.mem.asBytes(&cargs), 1);
                encoder.dispatchGroups(metal.Size.of(self.values, nc, 1), metal.Size.of(128, 1, 1));
                encoder.barrier();

                encoder.setPipeline(cn.recur);
                encoder.setBuffer(views[2].buffer, views[2].offset, 0);
                encoder.setBuffer(cn.scratch, 0, 1);
                encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                encoder.setBuffer(views[9].buffer, views[9].offset, 3);
                encoder.setBytes(std.mem.asBytes(&cargs), 4);
                encoder.dispatchGroups(metal.Size.of(4, self.values, 1), metal.Size.of(128, 1, 1));
                encoder.barrier();

                const args: FastArgs = .{
                    .nk = @intCast(self.keys),
                    .nv = @intCast(self.values),
                    .rows = @intCast(p.rows),
                    .is_sigmoid = @intFromBool(self.gate == .sigmoid),
                    .norm_round = if (p.weight_flags & 4 == 0) 1 else 0,
                    .conv_round = @intFromBool(p.weight_flags & 8 != 0),
                    .eps = p.eps,
                    .last_only = 1,
                    .state_stride = @intCast(p.row_stride),
                };
                if (self.fast_norm_b4) |fn_b4| {
                    encoder.setPipeline(fn_b4);
                    encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                    encoder.setBuffer(views[6].buffer, views[6].offset, 1);
                    encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                    encoder.setBytes(std.mem.asBytes(&args), 3);
                    encoder.dispatchGroups(metal.Size.of(p.values, (p.rows + 3) / 4, 1), metal.Size.of(128, 1, 1));
                } else {
                    encoder.setPipeline(fn_p);
                    encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                    encoder.setBuffer(views[6].buffer, views[6].offset, 1);
                    encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                    encoder.setBytes(std.mem.asBytes(&args), 3);
                    encoder.dispatchGroups(metal.Size.of(p.values, p.rows, 1), metal.Size.of(32, 1, 1));
                }
                encoder.barrier();
                return;
            };
            if (self.control == .production and p.rows > 1 and p.rows <= max_rows and (self.fast_small_rows or last_only)) if (self.fast_step) |fs| if (self.fast_norm) |fn_p| {
                const args: FastArgs = .{
                    .nk = @intCast(self.keys),
                    .nv = @intCast(self.values),
                    .rows = @intCast(p.rows),
                    .is_sigmoid = @intFromBool(self.gate == .sigmoid),
                    .norm_round = if (p.weight_flags & 4 == 0) 1 else 0,
                    .conv_round = @intFromBool(p.weight_flags & 8 != 0),
                    .eps = p.eps,
                    .last_only = @intFromBool(last_only),
                    .state_stride = @intCast(p.row_stride),
                };
                encoder.setPipeline(fs);
                for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9 }, 0..) |vi, bi| {
                    encoder.setBuffer(views[vi].buffer, views[vi].offset, bi);
                }
                encoder.setBytes(std.mem.asBytes(&args), 9);
                encoder.dispatchGroups(metal.Size.of(p.values, 4, 1), metal.Size.of(256, 1, 1));
                encoder.barrier();
                if (self.fast_norm_b4) |fn_b4| {
                    encoder.setPipeline(fn_b4);
                    encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                    encoder.setBuffer(views[6].buffer, views[6].offset, 1);
                    encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                    encoder.setBytes(std.mem.asBytes(&args), 3);
                    encoder.dispatchGroups(metal.Size.of(p.values, (p.rows + 3) / 4, 1), metal.Size.of(128, 1, 1));
                } else {
                    encoder.setPipeline(fn_p);
                    encoder.setBuffer(views[0].buffer, views[0].offset, 0);
                    encoder.setBuffer(views[6].buffer, views[6].offset, 1);
                    encoder.setBuffer(views[7].buffer, views[7].offset, 2);
                    encoder.setBytes(std.mem.asBytes(&args), 3);
                    encoder.dispatchGroups(metal.Size.of(p.values, p.rows, 1), metal.Size.of(32, 1, 1));
                }
                encoder.barrier();
                return;
            };
            if (last_only and p.rows > 1) return error.Qwen4GdnShape;
            encoder.setPipeline(self.pipe);
            if (self.control == .repeat) @import("metal_control.zig").bind(encoder, repeat);
            for (views[0..7], 0..) |view, i| encoder.setBuffer(view.buffer, view.offset, i);
            encoder.setBytes(std.mem.asBytes(&p.eps), 7);
            const rows: c_int = @intCast(p.rows);
            encoder.setBytes(std.mem.asBytes(&rows), 8);
            for (views[7..], 9..) |view, i| encoder.setBuffer(view.buffer, view.offset, i);
            const head_offset: c_int = 0;
            encoder.setBytes(std.mem.asBytes(&head_offset), 12);
            const stride: u64 = @intCast(p.row_stride);
            encoder.setBytes(std.mem.asBytes(&stride), 14);
            const norm_round: u32 = if (p.weight_flags & 4 == 0) 1 else 0;
            encoder.setBytes(std.mem.asBytes(&norm_round), 15);
            const conv_round: u32 = @intFromBool(p.weight_flags & 8 != 0);
            encoder.setBytes(std.mem.asBytes(&conv_round), 16);
            encoder.dispatchGroups(metal.Size.of(p.values, 1, 1), metal.Size.of(1024, 1, 1));
            encoder.barrier();
        }
    };
}
