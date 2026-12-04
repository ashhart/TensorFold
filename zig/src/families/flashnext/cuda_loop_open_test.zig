const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter open under host alloc failure: fake driver checks each device buffer is freed once.
        const std = @import("std");
        const cuda = @import("cuda");
        const la = @import("loop_adapter.zig");
        const st = @import("cuda_loop_state.zig");
        const loop = @import("cuda_loop.zig").NS(S);

        /// Fake driver handing out distinct addresses; counts each address free and module unload.
        const Rec = struct {
            const base: u64 = 0x1000_0000;
            const step: u64 = 0x1000;
            var made: usize = 0;
            var frees: [256]u8 = @splat(0);
            var stray: usize = 0;
            var unloads: usize = 0;

            fn reset() void {
                made = 0;
                frees = @splat(0);
                stray = 0;
                unloads = 0;
            }
            fn alloc(out: *u64, _: usize) callconv(.c) c_int {
                if (made == frees.len) return 2;
                out.* = base + made * step;
                made += 1;
                return 0;
            }
            fn free(p: u64) callconv(.c) c_int {
                if (p < base or (p - base) % step != 0 or (p - base) / step >= made) {
                    stray += 1;
                    return 0;
                }
                frees[(p - base) / step] += 1;
                return 0;
            }
            fn copy(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
                return 0;
            }
            fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
                return 0;
            }
            fn unload(_: cuda.abi.Module) callconv(.c) c_int {
                unloads += 1;
                return 0;
            }
            fn driver() cuda.Driver {
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemcpyHtoD_v2 = copy;
                d.api.cuStreamSynchronize = sync;
                d.api.cuModuleUnload = unload;
                return d;
            }
            /// Every address handed out freed exactly once, nothing else freed, the module unloaded once.
            fn balanced() !void {
                for (frees[0..made], 0..) |n, i| if (n != 1) {
                    std.debug.print("device buffer {d} of {d} freed {d} times\n", .{ i, made, n });
                    return error.TestUnexpectedResult;
                };
                try std.testing.expectEqual(@as(usize, 0), stray);
                try std.testing.expectEqual(@as(usize, 1), unloads);
            }
        };

        fn put(file: *la.File, name: []const u8, shape: []const usize) !void {
            const a = file.arena.allocator();
            var n: usize = 1;
            for (shape) |s| n *= s;
            const data = try a.alloc(f32, n);
            @memset(data, 1);
            var t: la.Tensor = .{ .rank = @intCast(shape.len), .data = data };
            @memcpy(t.shape[0..shape.len], shape);
            try file.map.put(a, try a.dupe(u8, name), t);
        }

        /// Two core steps one wide, a LoRA on the first: three passes give two entries and four mixers of per-pass gates.
        fn overlay(a: std.mem.Allocator) !la.File {
            var file: la.File = .{ .arena = .init(a) };
            errdefer file.deinit();
            inline for (.{ "norm_s.weight", "norm_a.weight", "g_state_base", "g_mix_base" }) |name|
                try put(&file, "workspace_entry." ++ name, &.{1});
            try put(&file, "workspace_entry.entry_a", &.{ 1, 2 });
            try put(&file, "workspace_entry.entry_b", &.{ 1, 1 });
            inline for (.{ "0", "1" }) |i| {
                inline for (.{ "norm.weight", "gamma", "delta_kappa" }) |name|
                    try put(&file, "core_steps." ++ i ++ ".mixer." ++ name, &.{1});
                try put(&file, "core_steps." ++ i ++ ".mixer.mix_a", &.{ 1, 1 });
                try put(&file, "core_steps." ++ i ++ ".mixer.mix_b", &.{ 1, 1 });
            }
            try put(&file, "core_steps.0.layer.mlp.gate.lora_a", &.{ 1, 1 });
            try put(&file, "core_steps.0.layer.mlp.gate.lora_b", &.{ 1, 1 });
            return file;
        }

        test "loop open: a failed host allocation at any point, including both per-pass list boundaries, frees each device buffer once" {
            const geo: la.Geometry = .{ .layers = 3, .hidden = 1, .streams = 1 };
            const cfg: la.Config = .{ .core_start = 0, .core_end = 2, .coda_lora_layers = 0, .lora_alpha = 1 };
            const passes = 3;
            var file = try overlay(std.testing.allocator);
            defer file.deinit();
            var f = try la.fold(std.testing.allocator, &file, cfg, geo, passes);
            defer f.deinit();
            const d = Rec.driver();
            const fns: st.Fns = undefined;
            // device buffers made before each list's reservation: two LoRAs (a and b each), the four entry tensors
            const before_entries = 2 * 2 + 4;
            // then two entries' gs and gm; the mixers' list is reserved before their shared tensors and gates
            const before_mixers = before_entries + 2 * 2;
            var at_entries = false;
            var at_mixers = false;
            var i: usize = 0;
            while (true) : (i += 1) {
                Rec.reset();
                var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = i });
                var width: ?usize = null;
                const mod: cuda.Module = .{ .d = &d, .handle = null };
                if (loop.build(fa.allocator(), &d, mod, fns, cfg, geo, passes, &f, &width)) |l| {
                    try std.testing.expect(fa.has_induced_failure == false);
                    try std.testing.expectEqual(passes - 1, l.entries.len);
                    try std.testing.expectEqual((passes - 1) * cfg.coreLen(), l.mixers.len);
                    try std.testing.expectEqual(before_mixers + 3 * cfg.coreLen() + 2 * l.mixers.len, Rec.made);
                    l.deinit();
                    try Rec.balanced();
                    break;
                } else |err| {
                    try std.testing.expectEqual(error.OutOfMemory, err);
                    try Rec.balanced();
                    at_entries = at_entries or Rec.made == before_entries;
                    at_mixers = at_mixers or Rec.made == before_mixers;
                }
            }
            try std.testing.expect(at_entries and at_mixers);
        }
    };
}
