//! Opt-in deferred DeltaNet verify: rows record k, v and gates, then one dispatch replays the kept rows of every layer.
const std = @import("std");
const gdn = @import("cuda_gdn.zig");
const env = @import("sys").environment;
const FastArgs = @import("metal_gdn.zig").FastArgs;

/// Strict 0 or 1, default 0; 1 is refused at load until the Qwen4 Metal verify encodes through these kernels.
pub const env_name = "TF_QWEN4_GDN_DEFER";
pub const max_rows = 16;
pub const max_layers = 32;
/// gdn_fast_replay.metal's record: per row, k [NK][128] bf16, v [NV][128] bf16 and {1/|k|, g, beta, 0} [NV] f32.
pub const row_bytes = 16384;
pub const v_offset = 4096;
pub const gate_offset = 12288;
pub const layer_bytes = max_rows * row_bytes;
pub const record_bytes = max_layers * layer_bytes;
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/gdn_fast.metal") ++
    @embedFile("../../../kernels/metal/qwen4/gdn_fast_replay.metal");

/// gdn_fast_replay.metal's Qwen4GdnReplayArgs: byte offsets of two frames and each recorded layer's recurrent range.
pub const Args = extern struct {
    src: u64,
    dst: u64,
    layer_off: [max_layers]u32,
    layers: u32,
    rows: u32,
    nk: u32,
    nv: u32,
};

/// Fails closed by name on 1 and on any value but unset or 0, while nothing encodes the deferred verify.
pub fn unwired(raw: ?[]const u8) error{ InvalidEnvironment, Qwen4GdnDeferUnwired }!void {
    if (try env.value(bool, env_name, raw, false)) return error.Qwen4GdnDeferUnwired;
}

pub fn refuseUnwired() !void {
    unwired(env.rawText(env_name)) catch |err| {
        std.log.err("{s}: {t}; unset it or set 0 until Qwen4 Metal verify is wired to the deferred DeltaNet replay", .{ env_name, err });
        return err;
    };
}

/// Most heads a record row holds: k and v take 256 bytes a head (128 bf16), gates 16 bytes a value head.
pub const max_keys = v_offset / 256;
pub const max_values = @min((gate_offset - v_offset) / 256, (row_bytes - gate_offset) / 16);

/// Heads whose k, v and gates fit one record row at 128 dims a head, with whole value heads a key head.
pub fn fits(keys: usize, values: usize) bool {
    if (keys == 0 or values == 0 or values % keys != 0) return false;
    return keys <= max_keys and values <= max_values;
}

/// A DeltaNet layer's record index: its place among the layout's layers that keep a recurrent state.
pub fn ordinal(layout: anytype, layer: usize) ?usize {
    if (layer >= layout.count or layout.layers[layer].recurrent.bytes == 0) return null;
    var n: usize = 0;
    for (layout.layers[0..layer]) |l| n += @intFromBool(l.recurrent.bytes != 0);
    return if (n < max_layers) n else null;
}

/// The replay of `rows` kept rows from frame slot `src` into slot `dst` over every DeltaNet layer, in layer order.
pub fn args(layout: anytype, src: usize, dst: usize, rows: usize, keys: usize, values: usize) !Args {
    if (rows == 0 or rows > max_rows or !fits(keys, values)) return error.Qwen4GdnShape;
    var out: Args = .{
        .src = try frameOffset(layout, src),
        .dst = try frameOffset(layout, dst),
        .layer_off = @splat(0),
        .layers = 0,
        .rows = @intCast(rows),
        .nk = @intCast(keys),
        .nv = @intCast(values),
    };
    for (layout.layers[0..layout.count]) |l| if (l.recurrent.bytes != 0) {
        if (out.layers == max_layers) return error.Qwen4GdnShape;
        out.layer_off[out.layers] = std.math.cast(u32, l.recurrent.offset) orelse return error.Qwen4GdnShape;
        out.layers += 1;
    };
    if (out.layers == 0) return error.Qwen4GdnShape;
    return out;
}

fn frameOffset(layout: anytype, slot: usize) !u64 {
    return std.math.cast(u64, try std.math.add(usize, layout.kv_bytes, try std.math.mul(usize, slot, layout.state_bytes))) orelse error.Qwen4GdnShape;
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = @import("metal_gdn.zig").Kernels(metal).View;
        device: metal.Device,
        verify: metal.Pipeline,
        norm: metal.Pipeline,
        replay: metal.Pipeline,
        record: metal.Buffer,
        keys: usize,
        values: usize,
        gate: gdn.Gate,

        /// Null where the record cannot hold these heads, or the library, a pipeline or the record cannot be made.
        pub fn load(device: metal.Device, keys: usize, values: usize, gate: gdn.Gate) ?Self {
            if (!fits(keys, values)) return null;
            const lib = metal.Library.fromSource(device, source, metal.CompileOptions.mlx()) catch return null;
            defer lib.deinit();
            const verify = metal.Pipeline.init(device, lib, "qwen4_gdn_step_split_deferred", false) catch return null;
            const norm = metal.Pipeline.init(device, lib, "qwen4_gdn_norm_gate", false) catch {
                verify.deinit();
                return null;
            };
            const replay = metal.Pipeline.init(device, lib, "qwen4_gdn_replay_rows", false) catch {
                norm.deinit();
                verify.deinit();
                return null;
            };
            const threads = verify.maxThreads() >= 256 and norm.maxThreads() >= 32 and replay.maxThreads() >= 256;
            const record = if (threads and verify.simdWidth() == 32 and replay.simdWidth() == 32) device.buffer(record_bytes, metal.ResourceOptions.private) catch null else null;
            return .{ .device = device, .verify = verify, .norm = norm, .replay = replay, .record = record orelse {
                replay.deinit();
                norm.deinit();
                verify.deinit();
                return null;
            }, .keys = keys, .values = values, .gate = gate };
        }

        /// The owner drains its queue before releasing kernels and a record used by queued work.
        pub fn deinit(self: *Self) void {
            if (comptime @hasDecl(metal.Buffer, "deinit")) self.record.deinit();
            self.replay.deinit();
            self.norm.deinit();
            self.verify.deinit();
            self.* = undefined;
        }

        /// metal_gdn.zig's split step for 1-16 rows: same outputs and conv taps; layer `layer`'s rows go to the record.
        pub fn encodeVerify(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View, layer: usize) !void {
            if (p.rows == 0 or p.rows > max_rows or layer >= max_layers) return error.Qwen4GdnShape;
            if (p.weight_flags & 3 != 3 or p.keys != self.keys or p.values != self.values or p.gate != self.gate) return error.Qwen4GdnShape;
            if (encoder.deviceId() != self.device.id) return error.Qwen4GdnContext;
            const sizes = try gdn.sizes(p);
            const needs = [_]usize{ sizes.projection, sizes.conv_state, sizes.state, sizes.conv_weight, sizes.scalar, sizes.scalar, sizes.norm, sizes.output, try gdn.extent(p, sizes.conv_state) };
            var ranges: [9][2]usize = undefined;
            for (views[0..9], needs, 0..) |view, need, i| {
                if (view.buffer.deviceId() != self.device.id) return error.Qwen4GdnContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < need) return error.Qwen4GdnBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                const alignment: usize = if (i == 2) 16 else if (i == 0 or i == 1 or i == 7 or i == 8) 2 else 4;
                if (address == 0 or address % alignment != 0) return error.Qwen4GdnAlignment;
                ranges[i] = .{ address, try std.math.add(usize, address, view.len) };
            }
            for (7..9) |i| for (0..i) |j| {
                if (ranges[i][0] < ranges[j][1] and ranges[j][0] < ranges[i][1]) return error.Qwen4GdnAlias;
            };
            const fast: FastArgs = .{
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
            encoder.setPipeline(self.verify);
            for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8 }, 0..) |vi, bi| encoder.setBuffer(views[vi].buffer, views[vi].offset, bi);
            encoder.setBuffer(self.record, layer * layer_bytes, 8);
            encoder.setBytes(std.mem.asBytes(&fast), 9);
            encoder.dispatchGroups(metal.Size.of(p.values, 4, 1), metal.Size.of(256, 1, 1));
            encoder.barrier();
            encoder.setPipeline(self.norm);
            encoder.setBuffer(views[0].buffer, views[0].offset, 0);
            encoder.setBuffer(views[6].buffer, views[6].offset, 1);
            encoder.setBuffer(views[7].buffer, views[7].offset, 2);
            encoder.setBytes(std.mem.asBytes(&fast), 3);
            encoder.dispatchGroups(metal.Size.of(p.values, p.rows, 1), metal.Size.of(32, 1, 1));
            encoder.barrier();
        }

        /// Replays the kept rows of every recorded layer into `frames`, the stream's state buffer, as `a` places them.
        pub fn encodeReplay(self: *Self, encoder: metal.ComputeEncoder, frames: metal.Buffer, a: Args) !void {
            if (a.layers == 0 or a.layers > max_layers or a.rows == 0 or a.rows > max_rows or a.nk != self.keys or a.nv != self.values) return error.Qwen4GdnShape;
            if (encoder.deviceId() != self.device.id or frames.deviceId() != self.device.id) return error.Qwen4GdnContext;
            const frame = self.values * 128 * 128 * 4;
            for (a.layer_off[0..a.layers]) |off| {
                if (off % 16 != 0) return error.Qwen4GdnAlignment;
                for ([_]u64{ a.src, a.dst }) |base| {
                    const end = try std.math.add(usize, try std.math.add(usize, @intCast(base), off), frame);
                    if (base % 16 != 0) return error.Qwen4GdnAlignment;
                    if (end > frames.length()) return error.Qwen4GdnBuffer;
                }
            }
            encoder.setPipeline(self.replay);
            encoder.setBuffer(frames, 0, 0);
            encoder.setBuffer(self.record, 0, 1);
            encoder.setBytes(std.mem.asBytes(&a), 2);
            encoder.dispatchGroups(metal.Size.of(self.values, 4, a.layers), metal.Size.of(256, 1, 1));
            encoder.barrier();
        }
    };
}
