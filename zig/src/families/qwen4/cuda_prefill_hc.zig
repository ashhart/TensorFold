//! Slice only row-independent CUDA work. Each view borrows its original device buffer through encode.
const std = @import("std");
const core = @import("core");
const arena = @import("arena.zig");

pub fn Adapter(comptime C: type) type {
    const H = @import("cuda_hc.zig").Kernels(C).View;
    const A = core.hc_activation_cuda_adapter(core.hc_activation, C).View;
    const P = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C).View;
    const Tensor = arena.Arena(struct {
        pub const Buffer = C.DeviceBuffer;
    }).Tensor;
    return struct {
        const Rows = struct {
            first: usize = 0,
            count: usize = 0,
            total: usize,

            fn init(g: anytype, n: usize) !Rows {
                if (n == 0 or n > 8192 or (n > 128 and !g.last_state_only)) return error.Qwen4HcShape;
                return .{ .total = n };
            }

            fn next(r: *Rows) bool {
                r.first += r.count;
                r.count = @min(128, r.total - r.first);
                return r.count != 0;
            }

            fn view(r: Rows, comptime V: type, t: anytype) !V {
                const part = try t.subRows(r.first, r.count);
                return .{ .buffer = &t.buffer, .offset = part.offset, .len = try part.bytes() };
            }

            // A tile-local alias check alone would miss output overlapping the next tile's input.
            fn disjoint(r: Rows, out: anytype, inputs: anytype, allow_first: bool) !void {
                if (r.total <= 128) return;
                const start = try std.math.add(u64, out.buffer.ptr, out.offset);
                const end = try std.math.add(u64, start, try out.bytes());
                inline for (inputs, 0..) |src, i| {
                    const at = try std.math.add(u64, src.buffer.ptr, src.offset);
                    const limit = try std.math.add(u64, at, try src.bytes());
                    if (start < limit and at < end and !(allow_first and i == 0 and start == at and end == limit))
                        return error.Qwen4HcAlias;
                }
            }

            fn check(r: Rows, t: anytype, width: usize, kind: arena.Kind) !void {
                if (t.rows != r.total or t.width != width or t.kind != kind or width == 0 or width > std.math.maxInt(c_int))
                    return error.Qwen4HcShape;
                const bytes = try t.bytes();
                if (t.offset > t.buffer.len or bytes > t.buffer.len - t.offset or
                    (t.allocation_bytes != 0 and bytes > t.allocation_bytes)) return error.Qwen4HcBuffer;
            }
        };

        pub fn branchNorm(g: anytype, f: C.Function, h: anytype, branch: @TypeOf(h), inj: @TypeOf(h), n: anytype, out: @TypeOf(h), eps: f32) !void {
            if (!g.last_state_only or g.c.hidden != 2048 or g.c.streams != 4 or
                !std.math.isFinite(eps) or eps <= 0) return error.Qwen4HcShape;
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            var r = try Rows.init(g, h.rows);
            r.count = h.rows;
            try r.check(h, 8192, .bf16);
            try r.check(branch, 2048, .bf16);
            try r.check(inj, 4, .bf16);
            try r.check(out, 8192, .bf16);
            const views = [_]H{
                try r.view(H, &h),                         try r.view(H, &branch), try r.view(H, &inj),
                .{ .buffer = &n.buffer, .len = 8192 * 4 }, try r.view(H, &out),
            };
            var ptrs: [5]u64 = undefined;
            var args: C.Args = .{};
            for (views, 0..) |v, i| {
                if (v.buffer.d != g.backend.stream.d) return error.Qwen4HcContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset) return error.Qwen4HcBuffer;
                const ptr = try std.math.add(u64, v.buffer.ptr, v.offset);
                if (ptr == 0 or ptr % @as(u64, if (i == 3) 4 else 2) != 0) return error.Qwen4HcAlignment;
                const end = try std.math.add(u64, ptr, v.len);
                for (0..i) |j| {
                    if (j != 0 and i != 4) continue;
                    if (ptr < ptrs[j] + views[j].len and ptrs[j] < end) return error.Qwen4HcAlias;
                }
                ptrs[i] = ptr;
                args.add(ptr);
            }
            args.add(eps);
            args.add(@as(c_int, @backingInt(g.rounding)));
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(h.rows), .y = 4 }, .block = .{ .x = 256 } }, g.backend.stream, &args);
        }

        pub fn hcNorm(g: anytype, n: anytype, x: anytype, sums: @TypeOf(x), y: @TypeOf(x), eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            var r = try Rows.init(g, x.rows);
            try r.check(x, g.c.wide(), .bf16);
            try r.check(sums, x.width / 256, .f32);
            try r.check(y, x.width, .bf16);
            try r.disjoint(sums, .{x}, false);
            try r.disjoint(y, .{ x, sums }, false);
            const weight: H = .{ .buffer = &n.buffer, .len = n.buffer.len };
            while (r.next()) {
                const call: @import("hc_layout.zig").Call = .{ .rows = r.count, .eps = eps };
                const input = try r.view(H, &x);
                const partials = try r.view(H, &sums);
                try g.hc.?.encode(g.backend.stream, .sum, call, &.{ input, partials });
                try g.hc.?.encode(g.backend.stream, .norm, call, &.{ input, partials, weight, try r.view(H, &y) });
            }
        }

        pub fn hcActivation(g: anytype, x: anytype, y: @TypeOf(x), streams: usize, injection: bool) !void {
            var r = try Rows.init(g, x.rows);
            if (streams != g.c.streams) return error.Qwen4HcShape;
            try r.check(x, if (injection) streams else x.width, .bf16);
            try r.check(y, x.width, .bf16);
            try r.disjoint(y, .{x}, true);
            while (r.next()) {
                const p: core.hc_activation.Params = .{ .rows = @intCast(r.count), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) };
                try g.activation.?.encode(g.backend.stream, p, try r.view(A, &x), try r.view(A, &y));
            }
        }

        pub fn hcMix(g: anytype, up: anytype, x: @TypeOf(up), y: @TypeOf(up), sums: @TypeOf(up)) !void {
            var r = try Rows.init(g, x.rows);
            try r.check(up, g.c.wide(), .bf16);
            try r.check(x, up.width, .bf16);
            try r.check(y, g.c.hidden, .bf16);
            try r.check(sums, g.c.hidden / 32, .f32);
            try r.disjoint(y, .{ up, x }, false);
            try r.disjoint(sums, .{ up, x, y }, false);
            while (r.next()) try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = r.count }, &.{
                try r.view(H, &up), try r.view(H, &x), try r.view(H, &y), try r.view(H, &sums),
            });
        }

        pub fn writeback(g: anytype, x: anytype, branch: @TypeOf(x), injection: @TypeOf(x), y: @TypeOf(x)) !void {
            var r = try Rows.init(g, x.rows);
            try r.check(x, g.c.wide(), .bf16);
            try r.check(branch, g.c.hidden, .bf16);
            try r.check(injection, g.c.streams, .bf16);
            try r.check(y, x.width, .bf16);
            try r.disjoint(y, .{ x, branch, injection }, true);
            while (r.next()) {
                const p: core.hc_pointwise.Params = .{ .rows = @intCast(r.count), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
                try g.pointwise.?.encode(g.backend.stream, p, .{ try r.view(P, &x), try r.view(P, &branch), try r.view(P, &injection), try r.view(P, &y) });
            }
        }

        pub fn swiglu(g: anytype, gate: anytype, up: @TypeOf(gate), y: @TypeOf(gate)) !void {
            var r = try Rows.init(g, gate.rows);
            try r.check(gate, gate.width, .bf16);
            try r.check(up, gate.width, .bf16);
            try r.check(y, gate.width, .bf16);
            try r.disjoint(y, .{ gate, up }, false);
            while (r.next()) try g.hc.?.encode(g.backend.stream, .act, .{ .rows = r.count, .width = gate.width }, &.{
                try r.view(H, &gate), try r.view(H, &up), try r.view(H, &y),
            });
        }

        pub fn outputGate(g: anytype, attention: anytype, x: anytype, qn: *const C.DeviceBuffer, y: @TypeOf(x)) !void {
            var r = try Rows.init(g, x.rows);
            try r.check(y, g.c.heads * 256, .bf16);
            try r.check(x, x.width, .bf16);
            const input: Tensor = .{ .buffer = attention.buffer.*, .offset = attention.offset, .rows = x.rows, .width = y.width, .kind = .bf16, .allocation_bytes = attention.len };
            if (attention.len < try input.bytes()) return error.Qwen4HcBuffer;
            try r.check(input, y.width, .bf16);
            try r.disjoint(y, .{ input, x }, true);
            const weight: P = .{ .buffer = qn, .len = qn.len };
            while (r.next()) {
                const p: core.hc_pointwise.Params = .{ .rows = @intCast(r.count), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
                try g.pointwise.?.encode(g.backend.stream, p, .{ try r.view(P, &input), try r.view(P, &x), weight, try r.view(P, &y) });
            }
        }
    };
}
