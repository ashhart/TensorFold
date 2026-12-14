//! One bounded GPU schedule for both backends; no expert bytes or picks return to the host during inference.
const std = @import("std");
const ex = @import("core").exlr8;
const pack = @import("exlr8_pack.zig");
const source = @import("exlr8_experts.zig");
const arena = @import("arena.zig");
pub const H = pack.hidden;
pub const I = pack.intermediate;
pub const T = pack.top;
const W = pack.window;
const N = W * T;
pub const sizes = [_]usize{ W * H * 4, N * I * 4, N * I * 4, N * H * 4, N * 8 * @sizeOf(pack.Job), N * 16 * @sizeOf(pack.Job), N * 8, N * 4, N * 4, N * 4 };
pub fn Experts(comptime B: type, comptime K: type) type {
    return struct {
        const Self = @This();
        const Tensor = arena.Arena(B).Tensor;
        pub const Layer = struct { weights: B.Buffer, halves: B.Buffer, signs: B.Buffer, bases: B.Buffer, descriptors: B.Buffer, sign: u32 };
        a: std.mem.Allocator,
        b: *B,
        k: K,
        layers: std.ArrayList(Layer) = .empty,
        scratch: [sizes.len]B.Buffer = undefined,
        made: usize = 0,
        pub fn load(a: std.mem.Allocator, g: anytype, s: *const source.Source) !Self {
            var out: Self = .{ .a = a, .b = g.backend, .k = try K.init(a, g) };
            errdefer out.deinit();
            try out.layers.ensureTotalCapacity(a, 40);
            var uploaded: usize = 0;
            for (0..40) |l| {
                var p = try pack.Layer.init(a, s, l);
                defer p.deinit(a);
                const w = try out.b.upload(p.pack.bytes.items);
                errdefer out.b.release(w);
                const h = try out.b.upload(std.mem.sliceAsBytes(p.pack.halves.items));
                errdefer out.b.release(h);
                const signs = try out.b.upload(std.mem.sliceAsBytes(p.pack.signs.items));
                errdefer out.b.release(signs);
                const bases = try out.b.upload(std.mem.sliceAsBytes(p.pack.bases.items));
                errdefer out.b.release(bases);
                const d = try out.b.upload(std.mem.sliceAsBytes(p.descriptors));
                out.layers.appendAssumeCapacity(.{ .weights = w, .halves = h, .signs = signs, .bases = bases, .descriptors = d, .sign = p.signs });
                uploaded += p.bytes();
            }
            uploaded = try std.math.add(usize, uploaded, try openScratch(out.b, &out.scratch, &out.made));
            if (uploaded > s.bytes) return error.Qwen4Exlr8Budget;
            return out;
        }
        pub fn deinit(s: *Self) void {
            for (s.layers.items) |l| inline for (.{ l.weights, l.halves, l.signs, l.bases, l.descriptors }) |b| s.b.release(b);
            s.layers.deinit(s.a);
            for (s.scratch[0..s.made]) |b| s.b.release(b);
            s.k.deinit();
        }
        fn tensor(s: *Self, index: usize, offset: usize, rows: usize, width: usize, kind: arena.Kind) Tensor {
            return .{ .buffer = s.scratch[index], .offset = offset, .rows = rows, .width = width, .kind = kind, .allocation_bytes = rows * width * kind.bytes() };
        }
        fn flat(t: Tensor, rows: usize, width: usize) !Tensor {
            if (t.rows * t.width != rows * width) return error.Qwen4RouterShape;
            var out = t;
            out.rows = rows;
            out.width = width;
            return out;
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (layer >= s.layers.items.len or x.rows == 0 or x.rows > 128) return error.Qwen4RouterShape;
            const l = s.layers.items[layer];
            var start: usize = 0;
            while (start < x.rows) : (start += @min(W, x.rows - start)) {
                const rows: usize = @min(W, x.rows - start);
                const slots = rows * T;
                const input = try x.subRows(start, rows);
                const ids = try picks.subRows(start, rows);
                const w = try weights.subRows(start, rows);
                const gate = try shared_gate.subRows(start, rows);
                const residual = try shared.subRows(start, rows);
                const out = try y.subRows(start, rows);
                const act = try acts.subRows(start, rows);
                const experts = try expert_out.subRows(start, rows);
                try s.k.route(g, try logits.subRows(start, rows), ids, w, rows);
                try s.k.jobs(g, l, s.scratch, ids, slots);
                try s.k.rotate(g, input, l, s.tensor(0, 0, rows, H, .f32), .{ .rows = @intCast(rows), .x_stride = H, .r_stride = H, .sign = l.sign }, 16, 1, null);
                // Each indirect job has one member; its output row is one of rows*8 selected expert slots.
                try s.k.project(g, l, s.scratch, s.tensor(0, 0, rows, H, .f32), s.tensor(1, 0, slots, I, .bf16), false, false, slots * 8, H, I);
                try g.swiglu(s.tensor(1, 0, slots, I, .bf16), s.tensor(1, slots * I * 2, slots, I, .bf16), try flat(act, slots, I));
                try s.k.rotate(g, act, l, s.tensor(2, 0, rows, T * I, .f32), .{ .rows = @intCast(rows), .x_stride = T * I, .r_stride = T * I, .slot_cols = I, .scales = 1, .row_slots = T }, 4, T, s.scratch[7]);
                try s.k.project(g, l, s.scratch, s.tensor(2, 0, slots, I, .f32), s.tensor(3, 0, slots, H, .f32), true, true, slots * 16, I, H);
                try s.k.combine(g, l, s.scratch, try flat(experts, slots, H), .{ .rows = @intCast(slots), .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = l.sign + H, .per_row = 1 });
                try s.k.mix(g, experts, w, residual, gate, out, rows);
            }
        }

        pub fn forwardRoutedOnly(s: *Self, g: anytype, layer: usize, x: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (layer >= s.layers.items.len or x.rows == 0 or x.rows > 128) return error.Qwen4RouterShape;
            const l = s.layers.items[layer];
            var start: usize = 0;
            while (start < x.rows) : (start += @min(W, x.rows - start)) {
                const rows: usize = @min(W, x.rows - start);
                const slots = rows * T;
                const input = try x.subRows(start, rows);
                const ids = try picks.subRows(start, rows);
                const w = try weights.subRows(start, rows);
                const out = try y.subRows(start, rows);
                const act = try acts.subRows(start, rows);
                const experts = try expert_out.subRows(start, rows);
                try s.k.jobs(g, l, s.scratch, ids, slots);
                try s.k.rotate(g, input, l, s.tensor(0, 0, rows, H, .f32), .{ .rows = @intCast(rows), .x_stride = H, .r_stride = H, .sign = l.sign }, 16, 1, null);
                try s.k.project(g, l, s.scratch, s.tensor(0, 0, rows, H, .f32), s.tensor(1, 0, slots, I, .bf16), false, false, slots * 8, H, I);
                try g.swiglu(s.tensor(1, 0, slots, I, .bf16), s.tensor(1, slots * I * 2, slots, I, .bf16), try flat(act, slots, I));
                try s.k.rotate(g, act, l, s.tensor(2, 0, rows, T * I, .f32), .{ .rows = @intCast(rows), .x_stride = T * I, .r_stride = T * I, .slot_cols = I, .scales = 1, .row_slots = T }, 4, T, s.scratch[7]);
                try s.k.project(g, l, s.scratch, s.tensor(2, 0, slots, I, .f32), s.tensor(3, 0, slots, H, .f32), true, true, slots * 16, I, H);
                try s.k.combine(g, l, s.scratch, try flat(experts, slots, H), .{ .rows = @intCast(slots), .slots = 1, .z_stride = H, .y_stride = H, .z_slot = H, .sign = l.sign + H, .per_row = 1 });
                try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, H, T, experts, w, out, false);
            }
        }
    };
}

/// Cold load leaves no pending writes: immutable constants use the backend's completed upload path.
pub fn openScratch(b: anytype, buffers: anytype, made: *usize) !usize {
    const ones: [N]f32 = @splat(1);
    var bytes: usize = 0;
    for (sizes, 0..) |n, j| {
        buffers[j] = if (j == 9) try b.upload(std.mem.asBytes(&ones)) else try b.allocate(n);
        made.* += 1;
        bytes = try std.math.add(usize, bytes, n);
    }
    return bytes;
}
