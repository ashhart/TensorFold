const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! CUDA ABI failure injection through the production pocket device hooks.
        const std = @import("std");
        const cuda = @import("cuda");
        const abi = cuda.abi;
        const pk = @import("cuda_pocket.zig").NS(S);
        const dims = @import("cuda_prompt_wt.zig").NS(S).dims;
        const t = std.testing;
        const size = dims * 4;
        var memory: [16][size]u8 align(16) = undefined;
        var live: [16]bool = @splat(false);
        var copies: usize = 0;
        var fail_copy: usize = 0;
        var fail_sync = false;
        var fail_read = false;
        fn alloc(out: *u64, n: usize) callconv(.c) abi.Result {
            std.debug.assert(n <= size);
            for (&live, 0..) |*on, i| if (!on.*) {
                on.* = true;
                out.* = @intFromPtr(&memory[i]);
                return 0;
            };
            return 2;
        }
        fn free(ptr: u64) callconv(.c) abi.Result {
            for (&live, 0..) |*on, i| if (@intFromPtr(&memory[i]) == ptr) {
                std.debug.assert(on.*);
                on.* = false;
                return 0;
            };
            unreachable;
        }
        fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) abi.Result {
            var ptr: u64 = 0;
            const result = alloc(&ptr, n);
            out.* = @ptrFromInt(ptr);
            return result;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            return free(@intFromPtr(ptr.?));
        }
        fn copy(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) abi.Result {
            copies += 1;
            if (copies == fail_copy) return abi.error_not_ready;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn asyncCopy(dst: u64, src: ?*const anyopaque, n: usize, _: abi.Stream) callconv(.c) abi.Result {
            return copy(dst, src, n);
        }
        fn read(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) abi.Result {
            if (fail_read) return abi.error_not_ready;
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            return if (fail_sync) abi.error_not_ready else 0;
        }
        fn contextDevice(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return 0;
        }
        fn deviceAttribute(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return 0;
        }
        fn driver() cuda.Driver {
            var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
            d.api.cuCtxGetDevice = contextDevice;
            d.api.cuDeviceGetAttribute = deviceAttribute;
            d.api.cuMemAlloc_v2 = alloc;
            d.api.cuMemFree_v2 = free;
            d.api.cuMemHostAlloc = hostAlloc;
            d.api.cuMemFreeHost = hostFree;
            d.api.cuMemcpyHtoD_v2 = copy;
            d.api.cuMemcpyHtoDAsync_v2 = asyncCopy;
            d.api.cuMemcpyDtoH_v2 = read;
            d.api.cuStreamSynchronize = sync;
            return d;
        }
        test "Learning persistence: every failed pocket copy or wait leaves the entire live pocket unchanged" {
            for ([_]bool{ false, true }) |existing| for (0..4) |failure| {
                live = @splat(false);
                copies = 0;
                fail_copy = 0;
                fail_sync = false;
                var d = driver();
                var s: cuda.Stream = .{ .d = &d, .handle = null };
                var p: pk.Pockets = .{ .k = .{ .q4 = undefined, .attn = undefined, .fn_mod = undefined, .fns = undefined } };
                const old: [dims]f32 = @splat(0.125);
                const proposed: [dims]f32 = @splat(7);
                if (existing) try p.set(&d, &s, 3, &old, &old, &old, 1);
                copies = 0;
                fail_copy = failure;
                fail_sync = failure == 0;
                try t.expectError(error.NotReady, p.set(&d, &s, 3, &proposed, &proposed, &proposed, 1));
                fail_copy = 0;
                fail_sync = false;
                if (existing) {
                    var g: [dims]f32 = undefined;
                    var u: [dims]f32 = undefined;
                    var v: [dims]f32 = undefined;
                    const got = p.read(&s, 3, &g, &u, &v);
                    const used = if (@typeInfo(@TypeOf(got)) == .error_union) try got else got;
                    try t.expectEqual(@as(usize, 1), used);
                    try t.expectEqualSlices(f32, &old, &g);
                    try t.expectEqualSlices(f32, &old, &u);
                    try t.expectEqualSlices(f32, &old, &v);
                } else try t.expect(p.layers[3] == null);
                p.k = null;
                p.deinit();
                try t.expect(std.mem.allEqual(bool, &live, false));
            };
        }
        test "Learning persistence: a nonempty pocket read failure is an error, never zero neurons" {
            live = @splat(false);
            copies = 0;
            fail_sync = false;
            fail_read = false;
            var d = driver();
            var s: cuda.Stream = .{ .d = &d, .handle = null };
            var p: pk.Pockets = .{ .k = .{ .q4 = undefined, .attn = undefined, .fn_mod = undefined, .fns = undefined } };
            const old: [dims]f32 = @splat(0.125);
            try p.set(&d, &s, 3, &old, &old, &old, 1);
            defer {
                p.k = null;
                p.deinit();
            }
            var g: [dims]f32 = undefined;
            var u: [dims]f32 = undefined;
            var v: [dims]f32 = undefined;
            fail_read = true;
            const got = p.read(&s, 3, &g, &u, &v);
            if (@typeInfo(@TypeOf(got)) == .error_union) try t.expectError(error.NotReady, got) else try t.expect(false);
            fail_read = false;
        }
        var launches: usize = 0;
        var scale_seen: ?u64 = null;
        /// cuLaunchKernel recorded: first launch of pocket pass is tf_fn_pocket_in, row scales 11th arg.
        fn launch(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            launches += 1;
            if (scale_seen == null) scale_seen = @as(*const u64, @ptrCast(@alignCast(params.?[10].?))).*;
            return 0;
        }
        /// One served pocket pass (Engine.model pocket add at layer 3, 2 rows): first launch row scales.
        fn servedScale(e: *@import("cuda_prompt.zig").NS(S).Engine) !u64 {
            scale_seen = null;
            const add = e.model().pocket.?;
            try add.add(add.ctx, 3, 0x1000, 0x2000, 0x3000, 0x4000, 2);
            return scale_seen.?;
        }
        test "Living Weights serving: an engine's first pocket pass hands its kernels no row scales a round did not make" {
            live = @splat(false);
            copies = 0;
            fail_copy = 0;
            fail_sync = false;
            fail_read = false;
            launches = 0;
            var d = driver();
            d.api.cuLaunchKernel = launch;
            var s: cuda.Stream = .{ .d = &d, .handle = null };
            // the engine's bytes as gpa.create leaves them in a safe build: no declared default written
            const e = try t.allocator.create(@import("cuda_prompt.zig").NS(S).Engine);
            defer t.allocator.destroy(e);
            @memset(std.mem.asBytes(e), 0xaa);
            e.stream = &s;
            e.n_layers = 0;
            e.collective = null;
            e.head_int4 = null;
            e.table.dense = false;
            e.widths = @import("cuda_widths.zig").NS(S).default;
            e.batch_s = .{ .cap = 2, .pocket_act = 0x5000 };
            e.pockets = .{ .k = .{ .q4 = undefined, .attn = undefined, .fn_mod = undefined, .fns = @splat(.{ .d = &d, .handle = null }) } };
            defer {
                e.pockets.k = null;
                e.pockets.deinit();
            }
            const rows: [dims]f32 = @splat(0.5);
            try e.pockets.set(&d, &s, 3, &rows, &rows, &rows, 1);
            // first served pass after lesson first round: taught_rows as initRank left it, no round scales
            try t.expectEqual(@as(u64, 0), try servedScale(e));
            try t.expectEqual(@as(usize, 2), launches); // the pocket's in and out
            // a round of taught and untaught streams: its own scales reach the kernels, and once it ends none do
            e.taught_rows = try e.pockets.rowScales(&d, &s, &.{ 1, 0 });
            const made = e.taught_rows;
            try t.expectEqual(made, try servedScale(e));
            e.taught_rows = 0;
            try t.expectEqual(@as(u64, 0), try servedScale(e));
            // a later round's scales replace them: the freed address is never handed on
            _ = try e.pockets.rowScales(&d, &s, &.{ 0, 1 });
            e.taught_rows = made;
            try t.expectEqual(@as(u64, 0), try servedScale(e));
        }

        test {
            _ = @import("cuda_slide.zig");
        }
    };
}
