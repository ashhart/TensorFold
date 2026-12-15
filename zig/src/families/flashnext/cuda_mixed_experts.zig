const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Whole routed experts per rank and a shared expert with optional exact output-column partitioning.
        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const routed = @import("cuda_modelopt_experts.zig").NS(S);
        const projections = @import("cuda_projection_load.zig").NS(S);
        const int4_experts = @import("cuda_int4_experts.zig").NS(S);

        pub const Exl3 = struct {
            uploader: cuda.exl3_upload.Uploader,
            layer: cuda.exl3_experts.Layer,

            pub fn deinit(self: *Exl3) void {
                self.uploader.deinit();
                self.* = undefined;
            }
        };

        pub const Owned = struct {
            experts: routed.Owned,
            tfq3: ?cuda.tfq3.OwnedMoeLayer = null,
            tfq3_tables: ?cuda.DeviceBuffer = null,
            tfq4_tables: ?cuda.tfq4.UploadedTables = null,
            tfq5: ?cuda.tfq5.OwnedMoeLayer = null,
            tfq5_tables: ?cuda.tfq5.UploadedTables = null,
            exl3: ?Exl3 = null,
            /// GPTQ group-128 int4 routed experts (cuda_int4_experts.zig); `experts` then carries only the geometry.
            int4: ?int4_experts.Layer = null,
            shared: [3]wt.Q4,
            rank: usize,
            world: usize,
            split_shared: bool = false,
            /// The shared expert's intermediate width: its gate_proj's rows.
            shared_width: usize = wt.moe_w,

            pub fn free(self: *Owned) void {
                if (self.int4) |*l| l.free();
                if (self.exl3) |*e| e.deinit();
                if (self.tfq5) |*t| t.deinit();
                if (self.tfq5_tables) |*t| t.deinit();
                if (self.tfq3) |*t| t.deinit();
                if (self.tfq4_tables) |*b| b.free();
                if (self.tfq3_tables) |*b| b.free();
                self.experts.free();
                for (&self.shared) |*p| p.free();
            }
        };

        pub fn load(a: std.mem.Allocator, d: *cuda.Driver, stream: cuda.Stream, store: *wt.Store, prefix: []const u8, world: usize, rank: usize, split: bool, bf16: bool) !Owned {
            var int4_layer: ?int4_experts.Layer = null;
            errdefer if (int4_layer) |*l| l.free();
            var e = if (!bf16 and int4_experts.present(store, prefix)) blk: {
                // the int4 caller serves one GPU: say so here rather than letting a call fall back without a word
                if (world != 1) {
                    std.log.err("flashnext: GPTQ int4 routed experts serve at --tp 1 only; --tp {d} is refused ({s})", .{ world, prefix });
                    return error.UnsupportedQuantization;
                }
                int4_layer = try int4_experts.load(a, d, store, prefix, wt.moe_w, wt.dims, wt.experts_n);
                const zero: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
                // geometry only: null buffers, default .nvfp4 format; an int4 layer never launches from `view()`
                break :blk routed.Owned{ .up = zero, .down = zero, .up_scale = zero, .down_scale = zero, .width = wt.moe_w, .dims = wt.dims, .count = wt.experts_n, .first = 0 };
            } else if (bf16) try routed.loadBf16(d, stream, store, prefix, world, rank) else try routed.load(a, d, store, prefix, world, rank);
            errdefer e.free();
            var shared: [3]wt.Q4 = @splat(wt.Q4.empty(d));
            errdefer for (&shared) |*p| p.free();
            var buf: [256]u8 = undefined;
            const gate = try std.fmt.bufPrint(&buf, "{s}.shared_expert.gate_proj.weight", .{prefix});
            const width = (try store.tensor(gate)).dim(0);
            if (!@import("cuda_widths.zig").NS(S).sharedSupported(width)) {
                std.log.err("flashnext: {s} has {d} rows; the supported shared expert widths are 640 and 1280", .{ gate, width });
                return error.UnexpectedTensor;
            }
            // The shared branch participates exactly once in the sum across ranks.
            if (rank == 0 or split) {
                for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |name, i| {
                    const n = if (i == 2) wt.dims else width;
                    const k = if (i == 2) width else wt.dims;
                    const key = try std.fmt.bufPrint(&buf, "{s}.shared_expert.{s}", .{ prefix, name });
                    shared[i] = if (split) try projections.loadCut(a, d, store, key, n, k, try routed.Cut.init(n, world, rank), .rows) else try projections.load(a, d, store, key, n, k);
                    if (shared[i].native == null) return error.UnsupportedQuantization;
                }
            }
            return .{ .experts = e, .int4 = int4_layer, .shared = shared, .rank = rank, .world = world, .split_shared = split, .shared_width = width };
        }
    };
}
