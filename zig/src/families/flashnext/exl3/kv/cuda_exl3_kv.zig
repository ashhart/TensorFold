const flashnext_geom = @import("../../cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // KV memory of an EXL3 pack's streams: bytes by piece, the scratch format, where kept states live.

        const std = @import("std");
        const wt = @import("../../cuda_prompt_wt.zig").NS(S);
        const gdn = @import("../../cuda_gdn.zig").NS(S);
        const environment = @import("sys").environment;

        const head_dim = wt.head_dim;
        const kv_heads = wt.kv_heads;
        const index_row: usize = wt.index_dim * 2;

        /// One token's K and V in one attention layer, bf16.
        pub fn kvRowBytes() usize {
            return 2 * kv_heads * head_dim * 2;
        }

        /// Bytes a sequence of `cap` tokens holds, by piece.
        pub const SeqBytes = struct {
            gdn: u64,
            kv: u64,
            ikc: u64,
            pooled: u64,
            tail: u64,

            pub fn device(s: SeqBytes) u64 {
                return s.gdn + s.kv + s.ikc + s.pooled + s.tail;
            }
        };

        pub fn pooledBytes(cap: usize) u64 {
            return (cap + wt.index_ratio - 1) / wt.index_ratio * index_row;
        }

        /// cuda_prompt.zig seqBytes split by piece (a host test checks that the pieces sum to upstream's number).
        pub fn seqBytes(cap: usize) SeqBytes {
            const attn: u64 = wt.attn_n;
            return .{
                .gdn = wt.linear_n * ((gdn.taps - 1) * gdn.conv_dim * 2 + wt.state_n * 4),
                .kv = attn * cap * kvRowBytes(),
                .ikc = attn * cap * index_row,
                .pooled = attn * pooledBytes(cap),
                .tail = wt.ple_tail_n * wt.wide * 2,
            };
        }

        pub const gib: f64 = 1024.0 * 1024.0 * 1024.0;

        /// Widest logits pass the server runs (a decode round of 32 streams, an MTP window): `head_local`'s rows.
        pub const head_local_serve_rows: usize = 64;

        /// A full-vocabulary rank still stages every batched MTP lane's BF16 scores in the shared head buffer.
        pub fn headLocalRows(full_vocab: bool) usize {
            return if (full_vocab) 2 * @import("../../cuda_mtp_ops.zig").NS(S).max_lanes else head_local_serve_rows;
        }
        /// The pass's chunk for an EXL3 checkpoint unless TF_FLASHNEXT_CHUNK says.
        pub const exl3_chunk: usize = 1024;

        /// One prompt cut whatever else decodes: busy and solo passes take identical rows.
        pub fn cut(e: anytype, chunk_set: bool) void {
            e.chunk = if (chunk_set) e.busy_chunk else exl3_chunk;
            e.busy_chunk = e.chunk;
        }

        /// TF_FLASHNEXT_CHUNK_SOLO would cut a lone stream's prompt apart from a batched one's.
        pub fn refuseSolo(exl3: bool, solo_set: bool) !void {
            if (exl3 and solo_set) return error.Exl3ChunkSoloUnsupported;
        }

        /// The scratch format (classic MoE buffers stay unless the draft head is EXL3) and whether the decoder is EXL3.
        pub fn scratchKind(decoder_exl3: bool, draft_exl3: bool) struct { format: @import("../../cuda_batch_state.zig").NS(S).ScratchFormat, lanes: bool } {
            return .{ .format = if (decoder_exl3 and draft_exl3) .exl3 else .classic, .lanes = decoder_exl3 };
        }

        /// The server's load hook (cuda_lanes_load.zig, right after the engine loads, before any scratch or sequence).
        pub fn setup(e: anytype, exl3: bool) !void {
            if (!exl3) return;
            if (e.batch_s != null) return error.ScratchAlreadyReserved;
            const decoder_exl3 = e.n_layers != 0 and for (e.layers[0..e.n_layers]) |layer| {
                if (layer.exl3 == null) break false;
            } else true;
            const draft_exl3 = @import("../pack/cuda_exl3_load.zig").NS(S).hasExperts(&e.store, "language_model.mtp.layers.0.mlp");
            const kind = scratchKind(decoder_exl3, draft_exl3);
            e.scratch_format = kind.format;
            e.exl3_lanes = kind.lanes;
            cut(e, (try environment.read(?usize, "TF_FLASHNEXT_CHUNK", null)) != null);
            e.head_local_rows = headLocalRows(e.head_q.n == wt.vocab);
        }

        test "exl3: full-vocabulary scratch admits every shared MTP score row" {
            const state = @import("../../cuda_batch_state.zig").NS(S);
            const lanes = @import("../../cuda_mtp_ops.zig").NS(S).max_lanes;
            const empty = state.Scratch.bytes(exl3_chunk, .{ .format = .exl3, .head_rows = 0 });
            const full = state.Scratch.bytes(exl3_chunk, .{ .format = .exl3, .head_rows = headLocalRows(true) });
            try std.testing.expect(full - empty + 256 >= lanes * wt.vocab * 2);
        }

        /// One log line: a stream's device bytes at the window by piece.
        pub fn logStream(e: anytype, window: usize, stream_bytes: usize) !void {
            const b = seqBytes(window);
            std.log.info("flashnext: a stream at a {d}-token window holds {d:.3} GiB on the device (K/V {d:.3} bf16, indexer keys {d:.3}, pooled {d:.3}, DeltaNet {d:.3}, draft and the rest {d:.3}); chunk {d} rows, scratch {d:.3} GiB", .{
                window,
                @as(f64, @floatFromInt(stream_bytes)) / gib,
                @as(f64, @floatFromInt(b.kv)) / gib,
                @as(f64, @floatFromInt(b.ikc)) / gib,
                @as(f64, @floatFromInt(b.pooled)) / gib,
                @as(f64, @floatFromInt(b.gdn)) / gib,
                @as(f64, @floatFromInt(stream_bytes -| b.device())) / gib,
                e.chunk,
                @as(f64, @floatFromInt(@import("../../cuda_batch_state.zig").NS(S).Scratch.bytes(e.chunk, e.scratchSizes(e.chunk)))) / gib,
            });
        }

        /// If kept prompt states go to pinned host memory: TF_FLASHNEXT_SNAP_HOST decides, full-pack path only.
        pub fn snapHost(context: usize, exl3: bool) !bool {
            const on = exl3 and try environment.read(bool, "TF_FLASHNEXT_SNAP_HOST", context > 32768);
            @import("../../cuda_snap.zig").NS(S).on_host = on;
            return on;
        }

        /// cuda_lanes.zig rankRoom: ranks agree how many STREAMS fit.
        pub fn rankRoom(r: anytype, local: u64, stream_bytes: usize) !u64 {
            if (stream_bytes == 0) return r.room(local);
            const sb: u64 = stream_bytes;
            const q = (local / sb) << 16 | ((local % sb) << 16) / sb;
            const m = try r.room(q);
            return (m >> 16) * sb + ((m & 0xffff) * sb >> 16);
        }

        test "exl3: TF_FLASHNEXT_SNAP_HOST moves kept states to the host only on the selected full-pack path" {
            if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
            const t = std.testing;
            const cuda = @import("cuda");
            const env = @import("sys").env;
            const snap = @import("../../cuda_snap.zig").NS(S);
            const Fake = struct {
                var device: usize = 0;
                var host: usize = 0;
                var mem: [256]u8 align(16) = undefined;
                fn alloc(p: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
                    device += 1;
                    p.* = 0x1000;
                    return 0;
                }
                fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
                    return 0;
                }
                fn hostAlloc(p: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
                    host += 1;
                    p.* = &mem;
                    return 0;
                }
                fn mapped(p: *cuda.abi.DevicePtr, _: ?*anyopaque, _: c_uint) callconv(.c) cuda.abi.Result {
                    p.* = 0x2000;
                    return 0;
                }
                fn freeHost(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
                    return 0;
                }
            };
            var d: cuda.Driver = undefined;
            d.api.cuMemAlloc_v2 = Fake.alloc;
            d.api.cuMemFree_v2 = Fake.free;
            d.api.cuMemHostAlloc = Fake.hostAlloc;
            d.api.cuMemHostGetDevicePointer_v2 = Fake.mapped;
            d.api.cuMemFreeHost = Fake.freeHost;
            const names = [_][:0]const u8{ "TF_FLASHNEXT_EXL3_FULL_PACK", "TF_FLASHNEXT_SNAP_HOST" };
            var saved: [2]?[:0]u8 = .{ null, null };
            for (names, &saved) |n, *s| s.* = if (std.c.getenv(n)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
            const was = snap.on_host;
            defer {
                for (names, saved) |n, s| if (s) |v| {
                    _ = env.setenv(n, v, 1);
                    t.allocator.free(v);
                } else {
                    _ = env.unsetenv(n);
                };
                snap.on_host = was;
            }
            const full_pack = !@import("../../cuda_shape.zig").isQwen4Moe(S);
            for ([_]?[:0]const u8{ null, "0", "1" }) |selector| for ([_]?[:0]const u8{ null, "0", "1" }) |setting| {
                for (names, [_]?[:0]const u8{ selector, setting }) |n, v| _ = if (v) |x| env.setenv(n, x, 1) else env.unsetenv(n);
                const selected = @import("../pack/cuda_exl3_config.zig").NS(S).fullPack();
                try t.expectEqual(full_pack and selector != null and selector.?[0] == '1', selected);
                // a later setting must reset a host placement an earlier open left behind
                snap.on_host = true;
                const on = try snapHost(40000, selected);
                const want = selected and (setting == null or setting.?[0] == '1');
                try t.expectEqual(want, on);
                try t.expectEqual(want, snap.on_host);
                Fake.device = 0;
                Fake.host = 0;
                const st = try snap.blank(t.allocator, &d, 300, false);
                defer {
                    if (st.host) |*h| h.free() else st.buf.free();
                    t.allocator.destroy(st);
                }
                try t.expectEqual(@as(usize, @intFromBool(!want)), Fake.device);
                try t.expectEqual(@as(usize, @intFromBool(want)), Fake.host);
                try t.expectEqual(want, st.host != null);
                try t.expectEqual(want, st.buf.borrowed);
                try t.expectEqual(@as(u64, if (want) 0x2000 else 0x1000), st.buf.ptr);
            };
        }
    };
}
