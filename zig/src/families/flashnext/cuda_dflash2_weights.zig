const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // Validated BF16 model.safetensors upload for Flash Next's external DFlash2 drafter.
        const std = @import("std");
        const core = @import("core");
        const cuda = @import("cuda");
        const cfg = @import("cuda_dflash2_config.zig");
        const projection = @import("cuda_projection.zig").NS(S);

        pub const tensor_count: usize = 6 + 15 * cfg.layers_n; // 81
        const Projection = projection.Projection;

        pub const Conv = struct {
            base: u64 = 0,
            proj: Projection = undefined,

            fn free(c: *Conv) void {
                c.proj.free();
            }
        };

        pub const Layer = struct {
            in_norm: u64 = 0,
            post_norm: u64 = 0,
            q_norm: u64 = 0,
            k_norm: u64 = 0,
            q_proj: Projection = undefined,
            k_proj: Projection = undefined,
            v_proj: Projection = undefined,
            o_proj: Projection = undefined,
            gate_proj: Projection = undefined,
            up_proj: Projection = undefined,
            down_proj: Projection = undefined,
            attn_conv: Conv = .{},
            mlp_conv: Conv = .{},

            fn free(l: *Layer) void {
                l.q_proj.free();
                l.k_proj.free();
                l.v_proj.free();
                l.o_proj.free();
                l.gate_proj.free();
                l.up_proj.free();
                l.down_proj.free();
                l.attn_conv.free();
                l.mlp_conv.free();
            }
        };

        pub const Weights = struct {
            arena: cuda.DeviceBuffer,
            used: usize = 0,
            fc: Projection = undefined,
            hidden_norm: u64 = 0,
            norm: u64 = 0,
            hidden_proj: Projection = undefined,
            pred_cb: u64 = 0,
            succ_cb: u64 = 0,
            layers: [cfg.layers_n]Layer = undefined,
            layers_loaded: usize = 0,
            fc_loaded: bool = false,
            hp_loaded: bool = false,

            pub fn deinit(w: *Weights) void {
                for (w.layers[0..w.layers_loaded]) |*l| l.free();
                if (w.hp_loaded) w.hidden_proj.free();
                if (w.fc_loaded) w.fc.free();
                w.arena.free();
                w.* = undefined;
            }

            fn alloc(w: *Weights, len: usize) !u64 {
                const at = std.mem.alignForward(usize, w.used, 256);
                const end = try std.math.add(usize, at, len);
                if (end > w.arena.len) return error.DFlash2WeightsOverflow;
                w.used = end;
                return w.arena.ptr + at;
            }

            fn putRaw(w: *Weights, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dims: []const usize) !u64 {
                var name: [256]u8 = undefined;
                const text = try std.fmt.bufPrint(&name, fmt, args);
                const bytes = (try ck.expect(text, .bf16, dims)).bytes;
                const ptr = try w.alloc(bytes.len);
                try w.arena.upload(ptr - w.arena.ptr, bytes);
                return ptr;
            }

            fn putLinear(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Projection {
                var name: [256]u8 = undefined;
                const text = try std.fmt.bufPrint(&name, fmt, args);
                const t = try ck.expect(text, .bf16, &.{ n, k });
                return projection.dense(gpa, d, t);
            }

            /// Raw arena bytes needed for norms, conv base kernels, and selector codebooks (each 256-byte aligned).
            pub fn rawArenaBytes() usize {
                const a = std.mem.alignForward;
                var total: usize = 0;
                // hidden_norm, norm, pred_cb, succ_cb
                total += a(usize, cfg.hidden * 2, 256);
                total += a(usize, cfg.hidden * 2, 256);
                total += a(usize, cfg.vocab * cfg.rank * 2, 256);
                total += a(usize, cfg.vocab * cfg.rank * 2, 256);
                // per layer: in_norm, post_norm, q_norm, k_norm, attn_conv.base, mlp_conv.base
                const per_layer = 2 * a(usize, cfg.hidden * 2, 256) +
                    2 * a(usize, cfg.head_dim * 2, 256) +
                    2 * a(usize, 2 * 2 * cfg.hidden * 2, 256);
                return total + cfg.layers_n * per_layer;
            }

            /// Total device bytes for all 81 tensors of a Flash Next DFlash2 checkpoint.
            pub fn deviceBytes() u64 {
                var linear_bytes: u64 = 0;
                const add = struct {
                    fn f(acc: *u64, n: usize, k: usize) void {
                        acc.* += @as(u64, cuda.nvfp4.padded(n)) * k * 2;
                    }
                }.f;
                add(&linear_bytes, cfg.hidden, cfg.taps_n * cfg.hidden); // fc
                add(&linear_bytes, cfg.rank, cfg.hidden); // hidden_proj
                for (0..cfg.layers_n) |_| {
                    add(&linear_bytes, cfg.query_width, cfg.hidden); // q_proj
                    add(&linear_bytes, cfg.kv_width, cfg.hidden); // k_proj
                    add(&linear_bytes, cfg.kv_width, cfg.hidden); // v_proj
                    add(&linear_bytes, cfg.hidden, cfg.query_width); // o_proj
                    add(&linear_bytes, cfg.intermediate, cfg.hidden); // gate_proj
                    add(&linear_bytes, cfg.intermediate, cfg.hidden); // up_proj
                    add(&linear_bytes, cfg.hidden, cfg.intermediate); // down_proj
                    add(&linear_bytes, cfg.dyn_width, cfg.hidden); // attn_conv.proj
                    add(&linear_bytes, cfg.dyn_width, cfg.hidden); // mlp_conv.proj
                }
                return rawArenaBytes() + linear_bytes;
            }

            pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint) !Weights {
                var w: Weights = .{ .arena = try cuda.DeviceBuffer.alloc(d, rawArenaBytes()) };
                errdefer w.deinit();
                w.fc = try putLinear(gpa, d, ck, "fc.weight", .{}, cfg.hidden, cfg.taps_n * cfg.hidden);
                w.fc_loaded = true;
                w.hidden_norm = try w.putRaw(ck, "hidden_norm.weight", .{}, &.{cfg.hidden});
                w.norm = try w.putRaw(ck, "norm.weight", .{}, &.{cfg.hidden});
                w.hidden_proj = try putLinear(gpa, d, ck, "candidate_selector.hidden_projection.weight", .{}, cfg.rank, cfg.hidden);
                w.hp_loaded = true;
                w.pred_cb = try w.putRaw(ck, "candidate_selector.predecessor_codebook", .{}, &.{ cfg.vocab, cfg.rank });
                w.succ_cb = try w.putRaw(ck, "candidate_selector.successor_codebook", .{}, &.{ cfg.vocab, cfg.rank });
                for (0..cfg.layers_n) |i| {
                    var l: Layer = .{
                        .in_norm = try w.putRaw(ck, "layers.{d}.input_layernorm.weight", .{i}, &.{cfg.hidden}),
                        .post_norm = try w.putRaw(ck, "layers.{d}.post_attention_layernorm.weight", .{i}, &.{cfg.hidden}),
                        .q_norm = try w.putRaw(ck, "layers.{d}.self_attn.q_norm.weight", .{i}, &.{cfg.head_dim}),
                        .k_norm = try w.putRaw(ck, "layers.{d}.self_attn.k_norm.weight", .{i}, &.{cfg.head_dim}),
                        .q_proj = Projection.empty(d),
                        .k_proj = Projection.empty(d),
                        .v_proj = Projection.empty(d),
                        .o_proj = Projection.empty(d),
                        .gate_proj = Projection.empty(d),
                        .up_proj = Projection.empty(d),
                        .down_proj = Projection.empty(d),
                        .attn_conv = .{ .base = try w.putRaw(ck, "layers.{d}.attention_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden }), .proj = Projection.empty(d) },
                        .mlp_conv = .{ .base = try w.putRaw(ck, "layers.{d}.mlp_conv.base_kernel", .{i}, &.{ 2, 2, cfg.hidden }), .proj = Projection.empty(d) },
                    };
                    errdefer l.free();
                    l.q_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.q_proj.weight", .{i}, cfg.query_width, cfg.hidden);
                    l.k_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.k_proj.weight", .{i}, cfg.kv_width, cfg.hidden);
                    l.v_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.v_proj.weight", .{i}, cfg.kv_width, cfg.hidden);
                    l.o_proj = try putLinear(gpa, d, ck, "layers.{d}.self_attn.o_proj.weight", .{i}, cfg.hidden, cfg.query_width);
                    l.gate_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.gate_proj.weight", .{i}, cfg.intermediate, cfg.hidden);
                    l.up_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.up_proj.weight", .{i}, cfg.intermediate, cfg.hidden);
                    l.down_proj = try putLinear(gpa, d, ck, "layers.{d}.mlp.down_proj.weight", .{i}, cfg.hidden, cfg.intermediate);
                    l.attn_conv.proj = try putLinear(gpa, d, ck, "layers.{d}.attention_conv.kernel_projection.weight", .{i}, cfg.dyn_width, cfg.hidden);
                    l.mlp_conv.proj = try putLinear(gpa, d, ck, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}, cfg.dyn_width, cfg.hidden);
                    w.layers[i] = l;
                    w.layers_loaded = i + 1;
                }
                if (ck.unused() != 0) return error.UnexpectedCheckpointTensors;
                return w;
            }
        };

        test "Flash Next DFlash2 weight accounting matches the 754 MiB Cyber-Frost-35B-DFlash2 checkpoint" {
            const bytes = Weights.deviceBytes();
            // 395,158,784 BF16 parameters = 790,317,568 bytes (+ tiny 256-byte alignment padding)
            try std.testing.expect(bytes >= 790_317_568);
            try std.testing.expect(bytes < 791_000_000);
        }
    };
}
