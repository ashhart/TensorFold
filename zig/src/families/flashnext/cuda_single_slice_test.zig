const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! A native lane at sk > 1 writes one reduced fp32 slice and clears nothing; its readers add +0.0f to it in a register.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const batch = @import("cuda_batch.zig").NS(S);
        const train = @import("cuda_batch_train.zig").NS(S);
        const moe_native = @import("cuda_moe_native.zig").NS(S);
        const tiles = @import("cuda_tiles.zig").NS(S);

        const dims = wt.dims;
        const cap = 8;
        const qmmf_id = 0x100;
        const reduce_id = 0x200;
        const legacy_id = 0x300;
        const sum_id = 0x400;
        const base: u64 = 0x1000_0000;
        const poison: u32 = 0xffc0_dead;

        /// Device memory as f32 bits from `base`: lane tiles write values from a running count, memsets write bytes.
        const Emu = struct {
            var mem: []u32 = &.{};
            var writes: u32 = 0;
            var memsets: usize = 0;
            var sum_sk: usize = 99;

            fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
                return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
            }

            /// -0, +0, a NaN with a payload and both infinities among finite values of either sign.
            fn value(call: u32, i: usize) u32 {
                return switch (i % 61) {
                    0 => 0x8000_0000,
                    1 => 0,
                    2 => 0x7fc0_1234,
                    3 => 0x7f80_0000,
                    4 => 0xff80_0000,
                    else => blk: {
                        const h = std.hash.Wyhash.hash(call, std.mem.asBytes(&i));
                        break :blk @as(u32, @truncate(h & 0x807f_ffff)) | (@as(u32, 100 + @as(u32, @truncate(h >> 40)) % 50) << 23);
                    },
                };
            }

            fn fill(ptr: u64, count: usize) void {
                writes += 1;
                const at: usize = @intCast((ptr - base) / 4);
                for (mem[at..][0..count], 0..) |*v, i| v.* = value(writes, i);
            }

            fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
                switch (@intFromPtr(f)) {
                    sum_id => sum_sk = @intCast(arg(c_int, args, 4)),
                    reduce_id => fill(arg(u64, args, 1), @intCast(arg(i64, args, 2))),
                    legacy_id => {
                        const m: usize = @intCast(arg(c_int, args, 7));
                        const n: usize = @intCast(arg(c_int, args, 8));
                        for (0..@as(usize, @intCast(arg(c_int, args, 10)))) |j| fill(arg(u64, args, 6) + j * m * n * 4, m * n);
                    },
                    // a qmmf tile writes y [m, n] itself, or its partials elsewhere when a reduce follows
                    else => if (arg(u64, args, 5) == 0) fill(arg(u64, args, 4), @as(usize, @intCast(arg(i32, args, 6))) * @as(usize, @intCast(arg(i32, args, 7)))),
                }
                return 0;
            }

            fn memset(ptr: u64, v: u8, count: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                @memset(std.mem.sliceAsBytes(mem)[@intCast(ptr - base)..][0..count], v);
                memsets += 1;
                return 0;
            }
        };

        const Rig = struct {
            d: cuda.Driver,
            k: parts.Kernels,
            s: parts.Scratch,
            native: wt.Q4,
            legacy: wt.Q4,

            fn init(r: *Rig, mem: []u32) void {
                r.d = undefined;
                r.d.api.cuLaunchKernel = Emu.launch;
                r.d.api.cuMemsetD8Async = Emu.memset;
                const f = struct {
                    fn of(d: *const cuda.Driver, id: usize) cuda.Function {
                        return .{ .d = d, .handle = @ptrFromInt(id) };
                    }
                }.of;
                r.k = undefined;
                r.k.lane = f(&r.d, legacy_id);
                r.k.sum = f(&r.d, sum_id);
                @memset(std.mem.asBytes(&r.k.native_lane), 0); // zeroed: no optional tile path (half tiles), only these handles
                r.k.native_lane.fns = @splat(@splat(f(&r.d, qmmf_id)));
                r.k.native_lane.f32_fns = @splat(@splat(f(&r.d, qmmf_id)));
                r.k.native_lane.reduce = @splat(f(&r.d, reduce_id));
                r.k.native_lane.clusters = false;
                r.k.native_lane.prompt = null; // no BF16 prompt tile: the lane's handles alone
                r.s = undefined;
                r.s.cap = cap;
                r.s.part = base;
                r.s.native_part = base + mem.len * 4;
                const z: cuda.DeviceBuffer = .{ .d = &r.d, .ptr = 0, .len = 0 };
                r.native = .{ .w = z, .s = z, .b = z, .n = dims, .k = 2048, .native = cuda.modelopt.bf16Weight(0x2000, dims, 2048) };
                r.legacy = .{ .w = z, .s = z, .b = z, .n = dims, .k = 2048 };
                Emu.mem = mem;
                Emu.writes = 0;
                Emu.memsets = 0;
            }

            fn pass(r: *Rig) batch.Pass(void) {
                return .{ .gpa = std.testing.allocator, .io = undefined, .stream = .{ .d = &r.d, .handle = null }, .tri = {}, .k = &r.k, .s = &r.s, .m = undefined, .seq = undefined, .hooks = undefined };
            }

            /// fn_hc_writeback_slices' branch sum: slice 0, +0.0f when tiles.reduced, then each further slice in fp32.
            fn writeback(r: *Rig, stride: usize, count: usize, n: usize, out: *std.ArrayList(u32)) !void {
                _ = r;
                var zero: f32 = 0.0;
                std.mem.doNotOptimizeAway(&zero);
                for (0..n * dims) |i| {
                    var acc: f32 = @bitCast(Emu.mem[i]);
                    if (count == tiles.reduced) acc += zero;
                    for (1..@max(count, 1)) |j| acc += @as(f32, @bitCast(Emu.mem[j * stride + i]));
                    try out.append(std.testing.allocator, @bitCast(acc));
                }
            }
        };

        test "single slice: a native lane at sk > 1 writes one slice, clears nothing, and its +0 read gives the old zero slice's bits" {
            const a = std.testing.allocator;
            const mem = try a.alloc(u32, wt.out_sk * cap * dims);
            defer a.free(mem);
            @memset(mem, poison);
            var r: Rig = undefined;
            r.init(mem);
            var p = r.pass();
            const n = 5;
            const res = try p.lane(0x10, 0x20, r.native, 0, r.s.part, n, wt.out_sk);
            try std.testing.expectEqual(tiles.reduced, res);
            try std.testing.expectEqual(@as(usize, 0), Emu.memsets);
            try std.testing.expectEqual(@as(u32, 1), Emu.writes);
            var new: std.ArrayList(u32) = .empty;
            defer new.deinit(a);
            try r.writeback(n * dims, res, n, &new);
            // the old path: a memset zero slice beside it, two slices summed
            @memset(std.mem.sliceAsBytes(Emu.mem)[n * dims * 4 ..][0 .. n * dims * 4], 0);
            var old: std.ArrayList(u32) = .empty;
            defer old.deinit(a);
            try r.writeback(n * dims, 2, n, &old);
            try std.testing.expectEqualSlices(u32, old.items, new.items);
            var minus_zero = false;
            for (Emu.mem[0 .. n * dims]) |v| minus_zero = minus_zero or v == 0x8000_0000;
            try std.testing.expect(minus_zero); // the emulated values include -0, so the identity is not vacuous
        }

        test "single slice: the lane tile below 64 rows still writes and reports every slice, and clears nothing" {
            const a = std.testing.allocator;
            const mem = try a.alloc(u32, wt.out_sk * cap * dims);
            defer a.free(mem);
            @memset(mem, poison);
            var r: Rig = undefined;
            r.init(mem);
            var p = r.pass();
            const n = 5;
            const res = try p.lane(0x10, 0x20, r.legacy, 0, r.s.part, n, wt.out_sk);
            try std.testing.expectEqual(@as(usize, wt.out_sk), res);
            try std.testing.expectEqual(@as(usize, 0), Emu.memsets);
            try std.testing.expectEqual(@as(u32, wt.out_sk), Emu.writes);
        }

        test "single slice: x + 0.0f over -0, +0, NaN payloads, infinities, denormals and normals is the old slice-plus-zero, bit for bit" {
            const a = std.testing.allocator;
            const cases = [_]u32{ 0x8000_0000, 0, 0x7fc0_1234, 0xffc0_0001, 0x7f80_0000, 0xff80_0000, 0x3f80_0000, 0xbf80_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x7f7f_ffff };
            const mem = try a.alloc(u32, wt.out_sk * cap * dims);
            defer a.free(mem);
            @memset(mem, 0);
            for (cases, 0..) |bits, i| mem[i] = bits;
            var r: Rig = undefined;
            r.init(mem);
            var old: std.ArrayList(u32) = .empty;
            defer old.deinit(a);
            var new: std.ArrayList(u32) = .empty;
            defer new.deinit(a);
            try r.writeback(cap * dims, 2, 1, &old);
            try r.writeback(cap * dims, tiles.reduced, 1, &new);
            try std.testing.expectEqualSlices(u32, old.items, new.items);
            try std.testing.expectEqual(@as(u32, 0), new.items[0]); // -0 + 0.0f is +0, as upstream's zero slice made it
        }

        /// A Tri that records the slice count a write-back was given.
        const Spy = struct {
            var world: usize = 99;

            pub fn hcWriteback(_: Spy, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, count: anytype) !void {
                world = count;
            }
        };

        test "single slice: a training span reads the slices the out projection left: reduced 0, folded 1, the lane tile its sk" {
            const a = std.testing.allocator;
            const mem = try a.alloc(u32, wt.out_sk * cap * dims);
            defer a.free(mem);
            var r: Rig = undefined;
            r.init(mem);
            r.s.h = base;
            r.s.pss = base;
            r.s.inj = base;
            r.s.dummy = base;
            var p: batch.Pass(Spy) = .{ .gpa = a, .io = undefined, .stream = .{ .d = &r.d, .handle = null }, .tri = .{}, .k = &r.k, .s = &r.s, .m = undefined, .seq = undefined, .hooks = undefined };
            const keep: batch.LayerKeep = .{ .mix_branch = base };
            const span: batch.Span = .{ .at = 0, .rows = 2 };
            // what each out projection reports is what both consumers must be handed, never the constant out_sk
            const native = try p.lane(0x10, 0x20, r.native, 0, r.s.part, 5, wt.out_sk);
            const legacy = try p.lane(0x10, 0x20, r.legacy, 0, r.s.part, 5, wt.out_sk);
            try std.testing.expectEqual(tiles.reduced, native);
            for ([_]usize{ native, 1, legacy }) |slices| {
                p.out_slices = slices;
                Spy.world = 99;
                Emu.sum_sk = 99;
                try train.writebackSpan(Spy, &p, &r.s, span, keep);
                try std.testing.expectEqual(slices, Spy.world);
                try std.testing.expectEqual(slices, Emu.sum_sk);
            }
        }

        /// A Tri whose write-back is a captured Triton set's (or ours): only ours reads a reduced slice with the +0.
        const Captured = struct {
            pub fn writebackOwned(_: Captured) bool {
                return false;
            }
        };

        const Owned = struct {
            pub fn writebackOwned(_: Owned) bool {
                return true;
            }
        };

        test "single slice: a captured write-back keeps the memset zero slice and two slices; ours takes the reduced one" {
            const a = std.testing.allocator;
            const mem = try a.alloc(u32, wt.out_sk * cap * dims);
            defer a.free(mem);
            var r: Rig = undefined;
            r.init(mem);
            @memset(mem, poison);
            var cap_pass: batch.Pass(Captured) = .{ .gpa = a, .io = undefined, .stream = .{ .d = &r.d, .handle = null }, .tri = .{}, .k = &r.k, .s = &r.s, .m = undefined, .seq = undefined, .hooks = undefined };
            const n = 5;
            const old = try cap_pass.lane(0x10, 0x20, r.native, 0, r.s.part, n, wt.out_sk);
            try std.testing.expectEqual(@as(usize, 2), old);
            try std.testing.expectEqual(@as(usize, 1), Emu.memsets);
            // the zero slice is really zero, so the two-slice sum is x + 0.0f
            for (mem[n * dims ..][0 .. n * dims]) |v| try std.testing.expectEqual(@as(u32, 0), v);
            Emu.memsets = 0;
            var own_pass: batch.Pass(Owned) = .{ .gpa = a, .io = undefined, .stream = .{ .d = &r.d, .handle = null }, .tri = .{}, .k = &r.k, .s = &r.s, .m = undefined, .seq = undefined, .hooks = undefined };
            try std.testing.expectEqual(tiles.reduced, try own_pass.lane(0x10, 0x20, r.native, 0, r.s.part, n, wt.out_sk));
            try std.testing.expectEqual(@as(usize, 0), Emu.memsets);
        }

        test "single slice: only another rank clears the MoE output" {
            try std.testing.expect(!moe_native.clearsY(1, 0));
            try std.testing.expect(moe_native.clearsY(2, 0) and moe_native.clearsY(2, 1));
        }
    };
}
