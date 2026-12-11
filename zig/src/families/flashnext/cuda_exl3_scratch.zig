const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // Full-pack EXL3 scratch allocation; the classic layout remains in cuda_batch_state.zig.
        const std = @import("std");
        const cuda = @import("cuda");
        const gdn = @import("cuda_gdn.zig").NS(S);
        const ple = @import("cuda_ple.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const tk = @import("cuda_tile_kernels.zig");
        const load = @import("cuda_prompt_load.zig").NS(S);
        const shared = @import("cuda_batch_side.zig").NS(S);
        const layers_n = wt.layers_n;
        const linear_n = wt.linear_n;
        const dims = wt.dims;
        const streams = wt.streams;
        const wide = wt.wide;
        const low = wt.low;
        const eps = wt.eps;
        const vocab = wt.vocab;
        const experts_n = wt.experts_n;
        const slots = wt.slots;
        const moe_w = wt.moe_w;
        const tile = wt.tile;
        const q_heads = wt.q_heads;
        const kv_heads = wt.kv_heads;
        const head_dim = wt.head_dim;
        const index_heads = wt.index_heads;
        const index_dim = wt.index_dim;
        const half = wt.half;
        const proj_n = wt.proj_n;
        const out_k = wt.out_k;
        const nch = wt.nch;
        const ple_layer = wt.ple_layer;
        const ple_tail_n = wt.ple_tail_n;
        const state_n = wt.state_n;
        const hc_sk = wt.hc_sk;
        const out_sk = wt.out_sk;
        const Q4 = wt.Q4;
        const HcW = wt.HcW;
        const Layer = load.Layer;

        /// Normed-stream partial sums a row: D / 256 blocks of each stream.
        pub const pss_n = (dims / 256) * streams;
        /// The widest projection row: the DeltaNet's q|k|v|z|b|a (attention's q|k|v|indexer is 13952).
        pub const proj_row = @max(gdn.proj_width, proj_n);
        /// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
        pub const att_rows: usize = 256;
        /// Neurons a pocket's activations take a row (fn_back's max_pocket).
        pub const pocket_stride: usize = 128;
        /// Prompt rows one fused attention launch takes (their selections staged att_rows at a time).
        pub const fused_rows: usize = 1024;
        /// Lanes one attention launch takes at once (fn_lanes MAX); table: [lane][4] cache addresses, ints, row lanes.
        pub const attn_lanes: usize = 32;
        pub const lanes_ptrs: usize = (wt.layers_n / 4) * attn_lanes * 4 * 8;
        pub const lanes_bytes: usize = lanes_ptrs + (4 * attn_lanes + att_rows) * 4;
        /// Rows a pass holds at most unless asked for more.
        pub const default_chunk: usize = 3072;
        /// The most rows TF_FLASHNEXT_CHUNK may ask for (the largest measured pass; its scratch is about 13 GiB more).
        pub const max_chunk: usize = 16384;
        const ratio = wt.index_ratio;
        const top = wt.index_top;
        const idw = wt.index_idw;
        pub const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
        pub const qmm_smem: u32 = 9472;
        /// fn_gdn_chain_tpr's staged rows: 2 x 16 steps of q, k, v (128 fp32 each) and g, beta.
        pub const chain_tpr_smem: u32 = 2 * 16 * (3 * 128 * 4 + 16);
        /// fn_gdn_fused's shared memory: two chain stages, two readout batches, conv rows and 16 norm scales.
        pub const gdn_fused_smem: u32 = chain_tpr_smem + 2 * 16 * 128 * 4 + 16 * 2 * 128 * 4 + 16 * 4;
        /// fn_gdn_fused's block: 256 chain threads and 128 producer threads.
        pub const gdn_fused_threads: u32 = 384;
        /// Pairs an expert item takes: the core rows kernel's tile.
        const rows_tile: usize = cuda.experts.RowsExperts.tile;
        const plan_small: usize = cuda.grouped.small;

        fn cint(v: usize) c_int {
            return @intCast(v);
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        const sizes = @import("cuda_scratch_sizes.zig").NS(S);
        const Sizes = sizes.Sizes;
        const Scratch = @import("cuda_batch_state.zig").NS(S).Scratch;
        const hcPartRows = struct {
            fn rows(cap: usize) usize {
                return sizes.hcPartRows(cap, 0);
            }
        }.rows;
        const partRowsFor = sizes.partRowsFor;
        const hostAt = Scratch.hostAt;
        /// The buffers in the order `allocationSizes` lists their sizes.
        pub const order = [_][]const u8{
            "ids",        "pos",        "h",       "pss",       "norm",        "rinv",       "dn",          "hc_part",     "hc_up",       "native_part", "act",
            "xs_act",     "inj",        "mixed",   "xsm",       "proj",        "rank_input", "rank_gather", "rank_output", "rank_result", "part",        "gout",
            "gxs",        "ys",         "gq",      "gk",        "gv",          "ggb",        "q",           "iq",          "po",          "pm",          "pl",
            "qids",       "qnk",        "qspr",    "ao",        "gated",       "gxs_attn",   "router_l",    "picks",       "picks_ep",    "wts",         "members",
            "items",      "counts",     "rank",    "hist",      "shared_gate", "shared_up",  "shared_act",  "shared_out",  "moe_act",     "y",           "branch",
            "moe_f32",    "pocket_act", "ple_emb", "ple_xs",    "ple_keys",    "ple_vals",   "ple_part",    "ple_gated",   "ple_pss",     "ple_nrow",    "logits",
            "head_local", "inv",        "dummy",   "lanes_tab",
        };

        pub fn allocationSizes(cap: usize, z: Sizes) [70]?usize {
            const format = z.format;
            const pairs = cap * slots;
            const nblk = cdiv(pairs, plan_small);
            const items = cdiv(pairs, tile) + experts_n + 1;
            return .{
                cap * 4,
                (cap + 1) * 16,
                cap * wide * 2,
                cap * pss_n * 4,
                cap * wide * 2,
                cap * streams * 4,
                cap * (low + 4) * 2,
                hcPartRows(cap) * (low + 4) * 4,
                cap * wide * 2,
                if (z.lane_reduce) 8 * cap * dims * 4 else null,
                cap * low * 2,
                cap * (low / 32) * 4,
                cap * streams * 2,
                cap * dims * 2,
                cap * (dims / 32) * 4,
                cap * proj_row * 2,
                if (format == .classic) cap * out_k * 2 else null,
                if (format == .classic) cap * out_k * 2 else null,
                if (format == .classic) cap * dims * 2 else null,
                if (format == .classic) cap * dims * 4 else null,
                partRowsFor(z, cap) * dims * 4,
                cap * gdn.value_dim * 2,
                cap * (gdn.value_dim / 32) * 4,
                cap * gdn.value_dim * 4,
                cap * gdn.nk * gdn.dk * 4,
                cap * gdn.nk * gdn.dk * 4,
                cap * gdn.value_dim * 4,
                cap * gdn.nv * 2 * 4,
                cap * q_heads * head_dim * 2,
                cap * index_heads * index_dim * 2,
                att_rows * nch * q_heads * head_dim * 4,
                att_rows * nch * q_heads * 4,
                att_rows * nch * q_heads * 4,
                fused_rows * idw * 4,
                fused_rows * 4,
                fused_rows * 4,
                cap * out_k * 2,
                cap * out_k * 2,
                cap * (out_k / 32) * 4,
                cap * (experts_n + 1) * 4,
                pairs * 4,
                pairs * 4,
                pairs * 4,
                if (format == .classic) pairs * 4 else null,
                if (format == .classic) items * 3 * 4 else null,
                if (format == .classic) 8 else null,
                if (format == .classic) pairs * 4 else null,
                if (format == .classic) nblk * (experts_n + 1) * 4 else null,
                if (format == .classic) cap * moe_w * 2 else null,
                if (format == .classic) cap * moe_w * 2 else null,
                if (format == .classic) cap * moe_w * 2 else null,
                if (format == .classic) cap * dims * 4 else null,
                if (format == .classic) pairs * moe_w * 2 else null,
                (pairs + slots) * dims * 4, // y: a spare row, the exchange's odd-row pad
                cap * dims * 2,
                (cap + 1) * dims * 4,
                cap * pocket_stride * 4,
                cap * dims * 2,
                cap * (dims / 32) * 4,
                cap * wide * 2,
                cap * dims * 2,
                4 * cap * dims * 4,
                cap * wide * 2,
                cap * streams * 4,
                cap * wide * 2,
                vocab * 2,
                z.head_rows * vocab,
                half * 4,
                4096,
                lanes_bytes,
            };
        }

        pub fn bytes(cap: usize, z: Sizes) usize {
            var total: usize = 0;
            for (allocationSizes(cap, z)) |optional| if (optional) |len| {
                total += @max(len, 256);
            };
            return total;
        }

        pub fn alloc(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, cap: usize, z: Sizes) !Scratch {
            var s: Scratch = .{ .cap = cap, .format = z.format, .head_rows = z.head_rows, .hc_part_bytes = hcPartRows(cap) * (low + 4) * 4 };
            errdefer {
                cuda.completion.drain(d, stream, "Flash Next scratch work did not drain before rollback");
                s.free(gpa);
            }
            const lens = allocationSizes(cap, z);
            // a row of a decode round or a block of att_rows rows takes `pos`'s 16 bytes
            var inv: [half]f32 = undefined;
            for (&inv, 0..) |*o, i| o.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / @as(f64, half)));
            inline for (order, 0..) |name, i| {
                @field(s, name) = if (lens[i]) |len| try s.add(gpa, d, len) else 0;
                if (lens[i] != null) {
                    const last = &s.bufs.items[s.bufs.items.len - 1];
                    // part's second cap-stride slice stays zeros (native lanes write only first); dummy is all zeros
                    if (comptime std.mem.eql(u8, name, "part")) {
                        try last.fill8(0, stream.handle);
                        s.part_zero = true;
                    }
                    if (comptime std.mem.eql(u8, name, "inv")) try last.uploadAsync(0, std.mem.sliceAsBytes(&inv), stream.handle);
                    if (comptime std.mem.eql(u8, name, "dummy")) try last.fill8(0, stream.handle);
                }
            }
            try stream.synchronize();
            s.host = try cuda.HostBuffer.alloc(d, hostAt(cap)[5]);
            s.staging = .{ .q = .{ .stream = stream, .event = try cuda.Event.init(d, false) } };
            // EXL3 runs its shared expert itself.
            if (z.format == .classic and shared.on()) s.side = try shared.Side.init(d);
            return s;
        }
    };
}
