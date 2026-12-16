//! Synthetic Metal environment fixture for DFlash 2 snapshot parity tests.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const model_file = @import("model.zig");
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const state = @import("dflash2_state.zig");
const dflash2 = @import("dflash2.zig");

const gpa = std.testing.allocator;

pub const SyntheticEnv = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    model: model_file.Model,
    drafter: dflash2.Drafter,
    vocab_buf: mtl.Buffer,
    cb_buf: mtl.Buffer,
    layer_buf: mtl.Buffer,
    taps_buf: mtl.Buffer,

    fn makeTensor(buf: mtl.Buffer, off: usize, dims: []const usize) ck.Tensor {
        var count: usize = 1;
        var shape: @TypeOf(@as(ck.Tensor, undefined).shape) = @splat(1);
        for (dims, 0..) |d, i| {
            shape[i] = d;
            count *= d;
        }
        return .{ .buffer = buf, .offset = off, .bytes = count * 2, .dtype = .bf16, .shape = shape, .rank = dims.len };
    }

    fn nextLinear(key: *usize, t: ck.Tensor) w.Linear {
        const k_id = key.*;
        key.* += 1;
        return .{ .n = t.shape[0], .k = t.shape[1], .key = k_id, .bf16 = t };
    }

    fn bf16FromF32(v: f32) u16 {
        const bits: u32 = @bitCast(v);
        return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
    }

    pub fn init(tap_rows: usize) !SyntheticEnv {
        const device = mtl.Device.init() catch return error.SkipZigTest;
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();

        const lib = try mtl.Library.fromSource(device, sources.spark25_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var dense: [6]mtl.Pipeline = undefined;
        var made_dense: usize = 0;
        errdefer for (dense[0..made_dense]) |p| p.deinit();
        for ([_]u32{ 1, 2, 4, 8, 16, 32 }, 0..) |rows, i| {
            var buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrintSentinel(&buf, "sp_matvec_{d}", .{rows}, 0);
            dense[i] = try mtl.Pipeline.init(device, lib, name, false);
            made_dense += 1;
        }

        const seed_bytes: usize = 4 << 20;
        const seed_buf = try device.buffer(seed_bytes, mtl.ResourceOptions.shared);
        defer seed_buf.deinit();
        var prng = std.Random.DefaultPrng.init(20261124);
        const rng = prng.random();
        for (seed_buf.slice(u16, seed_bytes / 2)) |*dst| {
            dst.* = bf16FromF32((rng.float(f32) - 0.5) * 0.08);
        }

        const vocab_bytes = w.padded_vocab * w.hidden * 2;
        const cb_bytes = w.padded_vocab * w.rank * 2;
        const layer_bytes = 128 << 20;
        const vocab_buf = try device.buffer(vocab_bytes, mtl.ResourceOptions.private);
        errdefer vocab_buf.deinit();
        const cb_buf = try device.buffer(cb_bytes, mtl.ResourceOptions.private);
        errdefer cb_buf.deinit();
        const layer_buf = try device.buffer(layer_bytes, mtl.ResourceOptions.private);
        errdefer layer_buf.deinit();

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.blit();
            for ([_]struct { dst: mtl.Buffer, total: usize }{
                .{ .dst = vocab_buf, .total = vocab_bytes },
                .{ .dst = cb_buf, .total = cb_bytes },
                .{ .dst = layer_buf, .total = layer_bytes },
            }) |target| {
                var off: usize = 0;
                var phase: usize = 0;
                while (off < target.total) {
                    const src_off = (phase * 65536) % (seed_bytes / 2);
                    const n = @min(seed_bytes - src_off, target.total - off);
                    e.copy(seed_buf, src_off, target.dst, off, n);
                    off += n;
                    phase += 1;
                }
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailed;
        }

        const taps_bytes = tap_rows * w.taps_n * w.hidden * 2;
        const taps_buf = try device.buffer(taps_bytes, mtl.ResourceOptions.shared);
        errdefer taps_buf.deinit();
        for (taps_buf.slice(u16, taps_bytes / 2)) |*dst| {
            dst.* = bf16FromF32((rng.float(f32) - 0.5) * 0.25);
        }

        var env: SyntheticEnv = .{
            .device = device,
            .queue = queue,
            .model = undefined,
            .drafter = undefined,
            .vocab_buf = vocab_buf,
            .cb_buf = cb_buf,
            .layer_buf = layer_buf,
            .taps_buf = taps_buf,
        };
        env.model = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .config = .{
                .text = .{
                    .hidden = 2304,
                    .layers = 24,
                    .vocab = 201024,
                    .unpadded_vocab = 200058,
                    .local = .{ .q = 24, .kv = 8, .dim = 128 },
                    .global = .{ .q = 24, .kv = 8, .dim = 128 },
                    .window = 1024,
                    .d_rel = 16,
                    .rel_extent = 1024,
                    .log_floor = 8192,
                    .log_alpha = 0.1,
                    .eps = 1e-6,
                    .qk_clip = 22.627416997969522,
                    .rel_clip = 8,
                    .block = 6,
                    .experts = 128,
                    .topk = 8,
                    .expert_inter = 1152,
                    .route_scale = 8,
                    .gate_cap = 4,
                    .up_cap = 25,
                    .logit_cap = 30,
                    .max_context = 1048576,
                    .loop = .{ .core_start = 6, .core_end = 18, .passes = 3, .gate_rank = 64 },
                },
                .vision = undefined,
                .mtp = null,
                .eos = 200055,
                .image_token = 200054,
            },
            .checkpoint = ck.Checkpoint.init(gpa),
            .weights = undefined,
            .weight_plan = undefined,
            .attention = undefined,
            .relbias_min = 0,
            .glue = undefined,
            .experts = undefined,
            .loop = undefined,
            .tree = undefined,
            .dense = dense,
            .matvec_outputs = .one,
            .dense_multi = undefined,
            .norm = dense[0],
            .dense_mma = null,
            .dense_tiled = null,
            .runtime = undefined,
            .sample = undefined,
        };
        env.model.weights.embed = .{ .bf16 = makeTensor(vocab_buf, 0, &.{ w.padded_vocab, w.hidden }) };
        env.model.weights.embed_norm = makeTensor(layer_buf, 0, &.{w.hidden});
        env.model.weights.unembed = .{ .bf16 = makeTensor(vocab_buf, 0, &.{ w.padded_vocab, w.hidden }) };

        var precision: [24]layer_plan.Precision = @splat(.nvfp4);
        for (precision[4..]) |*p| p.* = .mxfp8;
        env.model.weight_plan = try layer_plan.build(&env.model.config.text, &precision);

        var off: usize = 40 << 20;
        const allocTensor = struct {
            fn next(buf: mtl.Buffer, cursor: *usize, dims: []const usize) ck.Tensor {
                const t = makeTensor(buf, cursor.*, dims);
                cursor.* = std.mem.alignForward(usize, cursor.* + t.bytes, 256);
                return t;
            }
        }.next;
        var key: usize = 0;
        var layers: [w.layers_n]w.Layer = undefined;
        for (&layers, 0..) |*l, i| {
            const base_off = i * 4096;
            l.* = .{
                .in_norm = makeTensor(layer_buf, base_off, &.{w.hidden}),
                .post_norm = makeTensor(layer_buf, base_off + 256, &.{w.hidden}),
                .q_norm = makeTensor(layer_buf, base_off + 512, &.{w.head_dim}),
                .k_norm = makeTensor(layer_buf, base_off + 768, &.{w.head_dim}),
                .q_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 1024, &.{ w.query_width, w.hidden })),
                .k_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 2048, &.{ w.kv_width, w.hidden })),
                .v_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 4096, &.{ w.kv_width, w.hidden })),
                .o_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 8192, &.{ w.hidden, w.query_width })),
                .gate_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 16384, &.{ w.intermediate, w.hidden })),
                .up_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 32768, &.{ w.intermediate, w.hidden })),
                .down_proj = nextLinear(&key, makeTensor(layer_buf, base_off + 65536, &.{ w.hidden, w.intermediate })),
                .attn_conv = .{
                    .base = makeTensor(layer_buf, base_off + 131072, &.{ 2, 2, w.hidden }),
                    .proj = nextLinear(&key, makeTensor(layer_buf, base_off + 196608, &.{ w.dyn_width, w.hidden })),
                },
                .mlp_conv = .{
                    .base = makeTensor(layer_buf, base_off + 262144, &.{ 2, 2, w.hidden }),
                    .proj = nextLinear(&key, makeTensor(layer_buf, base_off + 327680, &.{ w.dyn_width, w.hidden })),
                },
            };
        }
        const weights: w.Weights = .{
            .fc = nextLinear(&key, allocTensor(layer_buf, &off, &.{ w.hidden, w.taps_n * w.hidden })),
            .hidden_norm = allocTensor(layer_buf, &off, &.{w.hidden}),
            .norm = allocTensor(layer_buf, &off, &.{w.hidden}),
            .hidden_proj = nextLinear(&key, allocTensor(layer_buf, &off, &.{ w.rank, w.hidden })),
            .pred_cb = makeTensor(cb_buf, 0, &.{ w.padded_vocab, w.rank }),
            .succ_cb = makeTensor(cb_buf, 0, &.{ w.padded_vocab, w.rank }),
            .layers = layers,
        };

        const pipes = try k.Pipelines.load(device);
        errdefer {
            var owned = pipes;
            owned.deinit();
        }
        const scratch = try state.Scratch.init(device, 4);
        env.drafter = .{
            .max_batch = 4,
            .gpa = gpa,
            .target = &env.model,
            .loaded = .{ .checkpoint = ck.Checkpoint.init(gpa), .config = .{}, .weights = weights },
            .pipelines = pipes,
            .scratch = scratch,
        };
        return env;
    }

    pub fn deinit(env: *SyntheticEnv) void {
        env.drafter.settle() catch {};
        var it = env.drafter.contexts.valueIterator();
        while (it.next()) |lane| lane.deinit();
        env.drafter.contexts.deinit(gpa);
        env.drafter.scratch.deinit();
        env.drafter.pipelines.deinit();
        env.drafter.loaded.deinit();
        env.model.checkpoint.deinit();
        for (env.model.dense) |p| p.deinit();
        env.taps_buf.deinit();
        env.layer_buf.deinit();
        env.cb_buf.deinit();
        env.vocab_buf.deinit();
        env.queue.deinit();
        env.device.deinit();
    }
};
