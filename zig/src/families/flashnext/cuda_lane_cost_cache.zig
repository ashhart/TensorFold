const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Lane cache identity: chip and driver, checkpoint loaded weight forms, shapes and timing modes.
        const std = @import("std");
        const cuda = @import("cuda");
        const lanes = @import("lanes");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const graph = @import("cuda_window_graph.zig").NS(S);
        const batch_lanes = @import("cuda_batch_lanes.zig").NS(S);
        const kernels = @import("cuda_batch_kernels.zig").NS(S);
        const batch_side = @import("cuda_batch_side.zig").NS(S);
        const gdn_lanes = @import("cuda_batch_gdn_lanes.zig").NS(S);
        const cuda_config = @import("cuda_config.zig").NS(S);
        const cache = lanes.cost_cache;

        /// Everything a window time follows besides the build: chip, loaded weight forms, shapes and modes.
        pub const Identity = struct {
            sm: u32 = 0,
            driver: i32 = 0,
            chunk: usize = 0,
            window: usize = 0,
            rows: usize = 0,
            round_rows: usize = 0,
            avail: usize = 0,
            top_k: usize = 0,
            shared: usize = 0,
            layers: usize = 0,
            format: u8 = 0,
            loaded: u64 = 0,
            projections: u64 = 0,
            tfq: u64 = 0,
            head_fingerprint: [32]u8 = @splat(0),
            forms: u64 = 0,
            side: bool = false,
            gdn_lanes: bool = false,
            draw_batch: bool = false,
            half_below: usize = 0,
            warps: usize = 0,
            expert_tile: u8 = 0,
            mixed: u32 = 0,
            draft_ids: usize = 0,
            draft_native: bool = false,
            draft_n: usize = 0,
            draft_k: usize = 0,
            window_graph: bool = false,
            pocket_mask: u64 = 0,
            captured: bool = false,
            fuse_split: usize = 0,
            attn_lanes: bool = false,
            head: bool = false,
            shared_on: bool = false,
        };

        /// The identity's words; null when they do not fit the caller's buffer (the cache is skipped, not truncated).
        pub fn keyShape(id: Identity, buf: []u8) ?[]const u8 {
            const fingerprint = std.fmt.bytesToHex(id.head_fingerprint, .lower);
            const head = std.fmt.bufPrint(buf, "sm{d} cuda{d} chunk{d} window{d} rows{d} round{d} avail{d} top{d} shared{d} layers{d} fmt{d} loaded{x} proj{x} tfq{x} headfp{s} forms{x} side{d} gdnlanes{d} drawbatch{d} half{d} warps{d} tile{d} mixed{x}", .{
                id.sm,                       id.driver,     id.chunk,         id.window,      id.rows,               id.round_rows,
                id.avail,                    id.top_k,      id.shared,        id.layers,      id.format,             id.loaded,
                id.projections,              id.tfq,        fingerprint[0..], id.forms,       @intFromBool(id.side), @intFromBool(id.gdn_lanes),
                @intFromBool(id.draw_batch), id.half_below, id.warps,         id.expert_tile, id.mixed,
            }) catch return null;
            const tail = std.fmt.bufPrint(buf[head.len..], " ids{d} native{d} draft{d}/{d} graph{d} pocket{d} captured{d} fuse{d} attnlanes{d} head{d} shared{d}", .{
                id.draft_ids, @intFromBool(id.draft_native), id.draft_n, id.draft_k, @intFromBool(id.window_graph), id.pocket_mask, @intFromBool(id.captured), id.fuse_split, @intFromBool(id.attn_lanes), @intFromBool(id.head), @intFromBool(id.shared_on),
            }) catch return null;
            return buf[0 .. head.len + tail.len];
        }

        /// Loaded weight forms one bit each: projections, routed experts, TFQ3/4/5, shared experts, MTP head.
        pub const Loaded = struct {
            engine_native_proj: bool = false,
            engine_native_experts: bool = false,
            engine_fp8g: bool = false,
            engine_tfq3: bool = false,
            engine_tfq3_tables: bool = false,
            engine_tfq4_tables: bool = false,
            engine_tfq5: bool = false,
            engine_tfq5_tables: bool = false,
            engine_split_shared: bool = false,
            engine_native_shared: bool = false,
            head_q_native: bool = false,
            head_native_experts: bool = false,
            head_fp8g: bool = false,
            head_mixed_tables: bool = false,
            head_native_shared: bool = false,
            head_draft_native: bool = false,
            head_fc_native: bool = false,
            head_layer_native_proj: bool = false,

            pub fn bits(f: Loaded) u64 {
                var v: u64 = 0;
                v |= @as(u64, @intFromBool(f.engine_native_proj)) << 0;
                v |= @as(u64, @intFromBool(f.engine_native_experts)) << 1;
                v |= @as(u64, @intFromBool(f.engine_fp8g)) << 2;
                v |= @as(u64, @intFromBool(f.engine_tfq3)) << 3;
                v |= @as(u64, @intFromBool(f.engine_tfq3_tables)) << 4;
                v |= @as(u64, @intFromBool(f.engine_tfq4_tables)) << 5;
                v |= @as(u64, @intFromBool(f.engine_tfq5)) << 6;
                v |= @as(u64, @intFromBool(f.engine_tfq5_tables)) << 7;
                v |= @as(u64, @intFromBool(f.engine_split_shared)) << 8;
                v |= @as(u64, @intFromBool(f.engine_native_shared)) << 9;
                v |= @as(u64, @intFromBool(f.head_q_native)) << 10;
                v |= @as(u64, @intFromBool(f.head_native_experts)) << 11;
                v |= @as(u64, @intFromBool(f.head_fp8g)) << 12;
                v |= @as(u64, @intFromBool(f.head_mixed_tables)) << 13;
                v |= @as(u64, @intFromBool(f.head_native_shared)) << 14;
                v |= @as(u64, @intFromBool(f.head_draft_native)) << 15;
                v |= @as(u64, @intFromBool(f.head_fc_native)) << 16;
                v |= @as(u64, @intFromBool(f.head_layer_native_proj)) << 17;
                return v;
            }
        };

        /// Packed projection modes by group: a bit per qmmf.Mode present, and the draft head code (7: absent).
        pub const Projections = struct {
            engine_dense: u8 = 0,
            engine_shared: u8 = 0,
            engine_head: u8 = 0,
            head_dense: u8 = 0,
            head_shared: u8 = 0,
            head_fc: u8 = 0,
            head_draft: u8 = 7,

            pub fn bits(p: Projections) u64 {
                return @as(u64, p.engine_dense) | @as(u64, p.engine_shared) << 8 | @as(u64, p.engine_head) << 16 | @as(u64, p.head_dense) << 24 | @as(u64, p.head_shared) << 32 | @as(u64, p.head_fc) << 40 | @as(u64, p.head_draft) << 48;
            }
        };

        /// A projection's mode as one bit of its group's mask (0: no native weight, an affine projection).
        pub fn modeBit(w: ?cuda.qmmf.Weight) u8 {
            const v = w orelse return 0;
            return @as(u8, 1) << @backingInt(v.mode);
        }

        /// One projection's mode code, or 7 when the head carries no native projection.
        pub fn modeCode(w: ?cuda.qmmf.Weight) u8 {
            const v = w orelse return 7;
            return @backingInt(v.mode);
        }

        /// Loaded TFQ3/TFQ4/TFQ5 byte sizes, table kinds and expert counts, folded so bitrates cannot collide.
        pub const TfqDigest = struct {
            v: u64 = 0xcbf29ce484222325,

            pub fn add(d: *TfqDigest, tag: u64, a: u64, b: u64, c: u64) void {
                d.mix(tag);
                d.mix(a);
                d.mix(b);
                d.mix(c);
            }

            fn mix(d: *TfqDigest, x: u64) void {
                d.v = (d.v ^ x) *% 0x100000001b3;
            }

            pub fn value(d: TfqDigest) u64 {
                return d.v;
            }
        };

        /// The loaded projections and experts, read from the engine's own weights and the MTP head's.
        pub fn loadedForms(e: *const prompt.Engine, h: *const mtp.Head) struct { loaded: Loaded, projections: Projections, tfq: u64 } {
            var f: Loaded = .{ .head_q_native = e.head_q.native != null };
            var p: Projections = .{ .engine_head = modeBit(e.head_q.native) };
            var d: TfqDigest = .{};
            for (e.layers[0..e.n_layers]) |*l| scanLayer(&f, &p, &d, l, false);
            scanLayer(&f, &p, &d, &h.layer, true);
            f.head_draft_native = h.draft.native != null;
            f.head_fc_native = h.fc_e.native != null or h.fc_h.native != null;
            p.head_fc = modeBit(h.fc_e.native) | modeBit(h.fc_h.native);
            p.head_draft = modeCode(h.draft.native);
            return .{ .loaded = f, .projections = p, .tfq = d.value() };
        }

        /// One layer's masks: engine layers fill the engine groups, the MTP head's its own.
        fn scanLayer(f: *Loaded, p: *Projections, d: *TfqDigest, l: *const @import("cuda_prompt_load.zig").NS(S).Layer, head: bool) void {
            const dense = modeBit(l.proj.native) | modeBit(l.out.native) | modeBit(l.key.native) | modeBit(l.val.native);
            if (head) {
                p.head_dense |= dense;
                if (dense != 0) f.head_layer_native_proj = true;
            } else {
                p.engine_dense |= dense;
                if (dense != 0) f.engine_native_proj = true;
            }
            const ne = l.native_experts orelse return;
            var shared: u8 = 0;
            for (ne.shared) |q| shared |= modeBit(q.native);
            if (head) {
                f.head_native_experts = true;
                if (ne.experts.format == .fp8g) f.head_fp8g = true;
                if (ne.tfq3 != null or ne.tfq4_tables != null or ne.tfq5 != null or ne.tfq5_tables != null or ne.tfq3_tables != null) f.head_mixed_tables = true;
                p.head_shared |= shared;
                if (shared != 0) f.head_native_shared = true;
            } else {
                f.engine_native_experts = true;
                if (ne.experts.format == .fp8g) f.engine_fp8g = true;
                if (ne.tfq3 != null) f.engine_tfq3 = true;
                if (ne.tfq3_tables != null) f.engine_tfq3_tables = true;
                if (ne.tfq4_tables != null) f.engine_tfq4_tables = true;
                if (ne.tfq5 != null) f.engine_tfq5 = true;
                if (ne.tfq5_tables != null) f.engine_tfq5_tables = true;
                f.engine_split_shared = f.engine_split_shared or ne.split_shared;
                p.engine_shared |= shared;
                if (shared != 0) f.engine_native_shared = true;
            }
            if (ne.tfq3) |t| d.add(1, t.w_buf.len, t.s_buf.len, t.m_buf.len);
            if (ne.tfq3_tables) |t| d.add(2, t.len, 0, 0);
            if (ne.tfq4_tables) |t| d.add(3, t.table_kind, t.k_codes, t.buf.len);
            if (ne.tfq5) |t| d.add(4, t.bytes, 0, 0);
            if (ne.tfq5_tables) |t| d.add(5, t.buf.len, 0, 0);
            d.add(6, ne.experts.count, ne.experts.width, ne.experts.dims);
        }

        /// The active prompt-pass forms packed one field each: the pass and the served bits follow every switch.
        pub fn formsBits(f: kernels.Forms) u64 {
            var v: u64 = 0;
            v |= @intFromBool(f.gdn_fused);
            v |= @as(u64, @intFromBool(f.gdn_chain_tpr)) << 1;
            v |= @as(u64, @intFromBool(f.hc_fuse)) << 2;
            v |= @as(u64, @intFromBool(f.in_pass)) << 3;
            v |= @as(u64, f.readout_rows & 0xffff) << 4;
            v |= @as(u64, f.fact_rows & 0xffff) << 20;
            v |= @as(u64, @intFromBool(f.readout_fused)) << 36;
            v |= @as(u64, @intFromBool(f.gdn_vsplit)) << 37;
            v |= @as(u64, @intFromBool(f.gdn_fast_wy)) << 38;
            return v;
        }

        /// Identity of this load; `captured` names a packed kernel set standing in for owned glue, `mixed` bits.
        pub fn identityOf(e: *const prompt.Engine, h: *const mtp.Head, mode: cuda_config.Mode, rows_cap: usize, avail: usize, shared_on: bool, captured: bool, mixed: u32) Identity {
            const forms = loadedForms(e, h);
            return .{
                .chunk = e.chunk,
                .window = mtp.window(),
                .rows = rows_cap,
                .round_rows = mtp.round_rows,
                .avail = avail,
                .top_k = e.widths.top_k,
                .shared = e.widths.shared,
                .layers = e.n_layers,
                .format = @backingInt(mode),
                .loaded = forms.loaded.bits(),
                .projections = forms.projections.bits(),
                .tfq = forms.tfq,
                .head_fingerprint = h.artifact.fingerprint,
                .forms = formsBits(e.batch_k.forms),
                .side = batch_side.on(),
                .gdn_lanes = gdn_lanes.on(),
                .draw_batch = h.draw_batch.on,
                .half_below = e.batch_k.native_lane.half_below,
                .warps = e.batch_k.nvfp4.warps,
                .expert_tile = if (e.batch_k.expert_tile) |t| 1 + @backingInt(t.selection) else 0,
                .mixed = mixed,
                .draft_ids = h.ids.len,
                .draft_native = h.draft.native != null,
                .draft_n = h.draft.n,
                .draft_k = h.draft.k,
                .window_graph = graph.enabled(),
                .pocket_mask = e.pockets.mask(),
                .captured = captured,
                .fuse_split = e.batch_k.native_lane.fuse_split_n,
                .attn_lanes = batch_lanes.attnLanesOn(),
                .head = true,
                .shared_on = shared_on,
            };
        }

        /// The cache key this load's tables stand under: the build seed, the chip's name and the identity's words.
        pub fn keyFor(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, e: *prompt.Engine, h: *mtp.Head, mode: cuda_config.Mode, rows_cap: usize, avail: usize, shared_on: bool, captured: bool, mixed: u32) ?[32]u8 {
            var name: [256]u8 = undefined;
            const gpu = ctx.name(&name) catch "gpu";
            var id = identityOf(e, h, mode, rows_cap, avail, shared_on, captured, mixed);
            id.sm = ctx.capability() catch 0;
            id.driver = ctx.d.version() catch 0;
            var shape_buf: [768]u8 = undefined;
            const shape = keyShape(id, &shape_buf) orelse {
                std.log.warn("flashnext: lane cost identity exceeds its buffer; skipping the lane cost cache", .{});
                return null;
            };
            const seed = cache.keySeed(gpa, io, false) catch return null;
            return seed.key(&[_][]const u8{ "flashnext-cuda-lanes", gpu, shape });
        }

        test "identity words: every checkpoint form, projection mode, bitrate, shape and timing switch changes the key" {
            const base: Identity = .{ .sm = 121, .driver = 13000, .chunk = 8192, .window = 48, .rows = 64, .round_rows = 64, .avail = 8192, .top_k = 10, .shared = 640, .layers = 48, .format = 1, .loaded = 0b1010_0000_0000_0000_0001, .projections = 0x1234_5678_9abc, .tfq = 0xdead_beef, .head_fingerprint = @splat(7), .forms = 0x1234, .side = true, .gdn_lanes = true, .draw_batch = true, .half_below = 16, .warps = 4, .expert_tile = 2, .mixed = 0b101, .draft_ids = 32, .draft_native = true, .draft_n = 1024, .draft_k = 2560, .window_graph = true, .pocket_mask = 3, .captured = true, .fuse_split = 2560, .attn_lanes = true, .head = true, .shared_on = true };
            var base_buf: [768]u8 = undefined;
            const before = keyShape(base, &base_buf).?;
            try std.testing.expect(before.len < 700); // the formatted words keep headroom in the 768-byte buffer
            for (0..31) |which| {
                var id = base;
                switch (which) {
                    0 => id.format = 0,
                    1 => id.loaded ^= 1 << 3,
                    2 => id.loaded ^= 1 << 12,
                    3 => id.projections ^= 1 << 8, // an engine shared expert's MXFP8 form
                    4 => id.projections ^= 1 << 48, // the draft head's own mode code
                    5 => id.tfq ^= 1 << 7, // another TFQ byte size/table kind
                    6 => id.head_fingerprint[31] ^= 1,
                    7 => id.forms ^= 1 << 1,
                    8 => id.forms ^= 1 << 20,
                    9 => id.side = false,
                    10 => id.gdn_lanes = false,
                    11 => id.draw_batch = false,
                    12 => id.half_below = 32,
                    13 => id.warps = 8,
                    14 => id.expert_tile = 3,
                    15 => id.mixed ^= 1,
                    16 => id.draft_native = false,
                    17 => id.draft_ids = 31,
                    18 => id.draft_n = 1023,
                    19 => id.top_k = 5,
                    20 => id.shared = 1280,
                    21 => id.layers = 49,
                    22 => id.driver = 12000,
                    23 => id.window_graph = false,
                    24 => id.pocket_mask = 0,
                    25 => id.captured = false,
                    26 => id.fuse_split = 0,
                    27 => id.attn_lanes = false,
                    28 => id.rows = 48,
                    29 => id.avail = 4096,
                    30 => id.chunk = 4096,
                    else => unreachable,
                }
                var changed_buf: [768]u8 = undefined;
                try std.testing.expect(!std.mem.eql(u8, before, keyShape(id, &changed_buf).?));
            }
            var small: [16]u8 = undefined;
            try std.testing.expect(keyShape(base, &small) == null); // an oversized identity skips the cache, never truncates
        }

        test "loaded forms: each variant owns its bit, and the forms pack keeps every switch apart" {
            var seen: u64 = 0;
            for (0..18) |which| {
                var f: Loaded = .{};
                switch (which) {
                    0 => f.engine_native_proj = true,
                    1 => f.engine_native_experts = true,
                    2 => f.engine_fp8g = true,
                    3 => f.engine_tfq3 = true,
                    4 => f.engine_tfq3_tables = true,
                    5 => f.engine_tfq4_tables = true,
                    6 => f.engine_tfq5 = true,
                    7 => f.engine_tfq5_tables = true,
                    8 => f.engine_split_shared = true,
                    9 => f.engine_native_shared = true,
                    10 => f.head_q_native = true,
                    11 => f.head_native_experts = true,
                    12 => f.head_fp8g = true,
                    13 => f.head_mixed_tables = true,
                    14 => f.head_native_shared = true,
                    15 => f.head_draft_native = true,
                    16 => f.head_fc_native = true,
                    17 => f.head_layer_native_proj = true,
                    else => unreachable,
                }
                const bit = @as(u64, 1) << @intCast(which);
                try std.testing.expectEqual(bit, f.bits());
                try std.testing.expectEqual(@as(u64, 0), seen & bit);
                seen |= bit;
            }
            try std.testing.expectEqual(@as(u64, 0x3ffff), seen);
            const base: kernels.Forms = .{};
            const other = kernels.Forms{ .gdn_fused = false, .readout_rows = 128, .fact_rows = 32, .readout_fused = false };
            try std.testing.expect(formsBits(base) != formsBits(other));
            try std.testing.expect(formsBits(base) != formsBits(kernels.Forms{ .gdn_fast_wy = true }));
            const big = formsBits(kernels.Forms{ .readout_rows = std.math.maxInt(usize) });
            try std.testing.expect(big != formsBits(kernels.Forms{ .readout_rows = 64 }));
            try std.testing.expectEqual(@as(u64, 0xffff), (big >> 4) & 0xffff); // the field's 16 bits hold "never"
        }

        test "projections: each group and mode owns its bits, so MXFP8 and BF16 can never share a key" {
            try std.testing.expectEqual(@as(u8, 0), modeBit(null));
            try std.testing.expectEqual(@as(u8, 1 << 2), modeBit(.{ .mode = .mxfp8, .codes = 0, .scales = 0, .n = 1, .k = 64, .npad = 1 }));
            try std.testing.expectEqual(@as(u8, 1 << 4), modeBit(.{ .mode = .bf16, .codes = 0, .scales = 0, .n = 1, .k = 64, .npad = 1 }));
            try std.testing.expectEqual(@as(u8, 7), modeCode(null));
            try std.testing.expectEqual(@as(u8, 4), modeCode(.{ .mode = .bf16, .codes = 0, .scales = 0, .n = 1, .k = 64, .npad = 1 }));
            const a: Projections = .{};
            const b: Projections = .{ .engine_shared = 1 << 2, .head_draft = 4 };
            try std.testing.expect(a.bits() != b.bits());
            try std.testing.expectEqual(@as(u64, 7) << 48, a.bits()); // the absent draft is 7, not zero
            for (0..7) |i| {
                var one: Projections = .{};
                var two: Projections = .{};
                switch (i) {
                    0 => {
                        one.engine_dense = 1;
                        two.engine_dense = 2;
                    },
                    1 => {
                        one.engine_shared = 1;
                        two.engine_shared = 2;
                    },
                    2 => {
                        one.engine_head = 1;
                        two.engine_head = 2;
                    },
                    3 => {
                        one.head_dense = 1;
                        two.head_dense = 2;
                    },
                    4 => {
                        one.head_shared = 1;
                        two.head_shared = 2;
                    },
                    5 => {
                        one.head_fc = 1;
                        two.head_fc = 2;
                    },
                    6 => {
                        one.head_draft = 1;
                        two.head_draft = 2;
                    },
                    else => unreachable,
                }
                try std.testing.expect(one.bits() != two.bits());
            }
        }

        test "tfq digest: a byte size, table kind, expert count or tag change is never the same table" {
            var base: TfqDigest = .{};
            base.add(1, 100, 200, 300);
            base.add(6, 8, 640, 2560);
            const kept = base.value();
            for (0..5) |which| {
                var other: TfqDigest = .{};
                switch (which) {
                    0 => other.add(2, 100, 200, 300),
                    1 => other.add(1, 101, 200, 300),
                    2 => other.add(1, 100, 201, 300),
                    3 => other.add(1, 100, 200, 301),
                    4 => other.add(1, 100, 200, 300),
                    else => unreachable,
                }
                try std.testing.expect(kept != other.value());
            }
            var same: TfqDigest = .{};
            same.add(1, 100, 200, 300);
            try std.testing.expect(kept != same.value()); // the expert-count entry matters too
        }
    };
}
