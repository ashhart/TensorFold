//! Qwen 4 (CUDA and Metal) MHSP atomic snapshot builder with lazy materialize and GPU HydratedCache.
const std = @import("std");
const core = @import("core");
const mk = core.mongrelkv;
const cfg = @import("config.zig");

pub const Handle = struct {
    saved: *anyopaque,
    at: u32,
};

pub const default_hydrated_cache_bytes: u64 = 256 * 1024 * 1024;
pub const default_hydrated_cache_entries: usize = 16;

fn dummyIsQsa(_: u32) bool {
    return false;
}

pub fn Stage(comptime E: type, comptime A: type) type {
    const B = E.Storage;
    const Snap = A.Snap;
    return struct {
        pub const Cache = mk.HydratedCache(*Snap);

        fn Dropper(comptime HooksPtr: type) type {
            return struct {
                fn drop(hooks: HooksPtr, snap: *Snap) void {
                    hooks.dropOwned(@ptrCast(snap));
                }
            };
        }

        /// Build or reuse a Qwen 4 snapshot from a validated MHSP page; caller frees via dropSnap.
        pub fn stageAndBuild(
            gpa: std.mem.Allocator,
            e: *E,
            key: [32]u8,
            cache: ?*Cache,
            hooks: anytype,
            page: *const mk.StagedPage,
        ) anyerror!Handle {
            if (page.format != .mhsp) return error.UnsupportedArchitecture;
            if (!e.healthy()) return error.Qwen4EngineFailed;
            if (e.o.loops != null) return error.UnsupportedArchitecture;
            if (@hasField(E, "hc_cascade") and e.hc_cascade != null) return error.UnsupportedArchitecture;

            const hkey = mk.HydratedKey.fromStaged(page, 0, page.n_tokens);
            if (cache) |hc| {
                if (hc.acquire(hkey)) |hit| {
                    return .{ .saved = hit.value, .at = hit.at };
                }
            }

            var diag: mk.Diag = .{};
            var materialized: ?mk.StagedPage = null;
            defer if (materialized) |*mp| mp.deinit(gpa);
            const eff_page: *const mk.StagedPage = if (page.metadata_only) blk: {
                materialized = try mk.materializeStagedPage(gpa, page, &diag);
                break :blk &materialized.?;
            } else page;

            const c = &e.c;
            if (c.layers == 0 or c.layers > cfg.max_layers) return error.GeometryMismatch;
            if (c.ple_count > 1) return error.UnsupportedArchitecture;

            var qsa_buf: [cfg.max_layers]bool = undefined;
            var n_qsa: u32 = 0;
            var n_gdn: u32 = 0;
            var ple_index: u32 = 0;
            var found_ple = false;
            for (0..c.layers) |li| {
                const is_qsa = c.kinds[li] == .indexed_attention;
                qsa_buf[li] = is_qsa;
                if (is_qsa) n_qsa += 1 else n_gdn += 1;
                if (c.ple[li]) {
                    ple_index = @intCast(li);
                    found_ple = true;
                }
            }

            const spec: mk.Qwen4Spec = .{
                .hidden = @intCast(c.hidden),
                .layers = @intCast(c.layers),
                .n_qsa = n_qsa,
                .n_gdn = n_gdn,
                .kv_heads = @intCast(c.kv_heads),
                .head_dim = @intCast(c.head_dim),
                .index_dim = @intCast(c.index_dim),
                .index_ratio = @intCast(c.index_ratio),
                .streams = @intCast(c.streams),
                .key_heads = @intCast(c.key_heads),
                .value_heads = @intCast(c.value_heads),
                .key_dim = @intCast(c.key_dim),
                .value_dim = @intCast(c.value_dim),
                .conv = @intCast(c.conv),
                .ple_conv = @intCast(c.ple_conv),
                .ngram = @intCast(c.ngram),
                .ple_index = ple_index,
                .vocab = @intCast(c.vocab),
                .context = @intCast(e.o.capacity),
                .is_qsa_fn = dummyIsQsa,
                .is_qsa_slice = qsa_buf[0..c.layers],
            };

            const n_pos_u32 = try mk.validateQwen4Mhsp(gpa, eff_page, spec, &diag);
            const n_pos: usize = n_pos_u32;
            if (n_pos == 0 or n_pos >= e.o.capacity) return error.GeometryMismatch;

            const tok_hist = eff_page.payload.mhsp.tok_hist;
            if (found_ple and tok_hist.len != n_pos) return error.GeometryMismatch;

            var ref_state = e.slots[0].state;
            ref_state.pos = n_pos;
            const layout = ref_state.layout;
            if (layout.count != c.layers) return error.GeometryMismatch;
            const total_bytes = try Snap.deviceBytes(&ref_state);
            const vocab_bytes = try std.math.mul(usize, c.vocab, 2);
            const payload_bytes = total_bytes - vocab_bytes;
            const charged = try Snap.charge(&ref_state);

            const host = try gpa.alignedAlloc(u8, .@"16", total_bytes);
            defer gpa.free(host);
            @memset(host[0..layout.state_bytes], 0);
            @memset(host[payload_bytes..total_bytes], 0);

            var gdn_targets: [cfg.max_layers]mk.Qwen4GdnTarget = undefined;
            var gdn_n: usize = 0;
            var ple_target: []u16 = &.{};

            const conv_width = @as(usize, c.key_heads) * c.key_dim * 2 + @as(usize, c.value_heads) * c.value_dim;
            const expected_conv_bytes = @as(usize, c.conv - 1) * conv_width * 2;
            const expected_rec_bytes = @as(usize, c.value_heads) * c.value_dim * c.key_dim * 4;
            const expected_ple_bytes = @as(usize, c.ple_conv - 1) * c.ngram * c.streams * c.hidden * 2;

            for (0..layout.count) |li| {
                const layer = layout.layers[li];
                if (c.kinds[li] == .linear_attention) {
                    if (layer.conv.bytes != expected_conv_bytes or layer.recurrent.bytes != expected_rec_bytes) {
                        return error.GeometryMismatch;
                    }
                    if (layer.conv.offset + layer.conv.bytes > layout.state_bytes or
                        layer.recurrent.offset + layer.recurrent.bytes > layout.state_bytes)
                    {
                        return error.GeometryMismatch;
                    }
                    if ((layer.conv.offset & 1) != 0 or (layer.recurrent.offset & 3) != 0) return error.GeometryMismatch;
                    gdn_targets[gdn_n] = .{
                        .layer_id = @intCast(li),
                        .conv_bf16 = @alignCast(std.mem.bytesAsSlice(u16, host[layer.conv.offset..][0..layer.conv.bytes])),
                        .recurrent_f32 = @alignCast(std.mem.bytesAsSlice(f32, host[layer.recurrent.offset..][0..layer.recurrent.bytes])),
                    };
                    gdn_n += 1;
                }
                if (c.ple[li]) {
                    if (layer.ple.bytes != expected_ple_bytes or layer.ple.offset + layer.ple.bytes > layout.state_bytes or (layer.ple.offset & 1) != 0) {
                        return error.GeometryMismatch;
                    }
                    ple_target = @alignCast(std.mem.bytesAsSlice(u16, host[layer.ple.offset..][0..layer.ple.bytes]));
                }
            }

            var qsa_targets: [cfg.max_layers]mk.Qwen4QsaTarget = undefined;
            var qsa_n: usize = 0;
            var cursor: usize = layout.state_bytes;
            const kv_bytes = n_pos * c.kv_heads * c.head_dim * 2;
            const idx_bytes = n_pos * c.index_dim * 2;
            const pool_bytes = (n_pos / c.index_ratio) * c.index_dim * 2;
            for (0..layout.count) |li| {
                const layer = layout.layers[li];
                if (layer.key.bytes == 0) continue;
                if (cursor + kv_bytes + kv_bytes + idx_bytes + pool_bytes > payload_bytes or (cursor & 1) != 0) {
                    return error.GeometryMismatch;
                }
                const kb: []u16 = @alignCast(std.mem.bytesAsSlice(u16, host[cursor..][0..kv_bytes]));
                cursor += kv_bytes;
                const vb: []u16 = @alignCast(std.mem.bytesAsSlice(u16, host[cursor..][0..kv_bytes]));
                cursor += kv_bytes;
                const ib: []u16 = @alignCast(std.mem.bytesAsSlice(u16, host[cursor..][0..idx_bytes]));
                cursor += idx_bytes;
                const pb: []u16 = if (pool_bytes > 0) @alignCast(std.mem.bytesAsSlice(u16, host[cursor..][0..pool_bytes])) else &.{};
                cursor += pool_bytes;
                qsa_targets[qsa_n] = .{
                    .layer_id = @intCast(li),
                    .key_bf16 = kb,
                    .value_bf16 = vb,
                    .index_bf16 = ib,
                    .pooled_bf16 = pb,
                };
                qsa_n += 1;
            }
            if (cursor != payload_bytes) return error.GeometryMismatch;
            if (gdn_n != n_gdn or qsa_n != n_qsa) return error.GeometryMismatch;

            try mk.stageQwen4MhspInto(gpa, eff_page, spec, .{
                .gdn = gdn_targets[0..gdn_n],
                .qsa = qsa_targets[0..qsa_n],
                .ple_bf16 = ple_target,
            }, &diag);

            const tokens = try gpa.alloc(u32, n_pos);
            errdefer gpa.free(tokens);
            if (tok_hist.len == n_pos) {
                for (tok_hist, 0..) |t, i| tokens[i] = @intCast(t);
            } else {
                @memset(tokens, 0);
                const take = @min(n_pos, tok_hist.len);
                for (0..take) |i| tokens[n_pos - take + i] = @intCast(tok_hist[tok_hist.len - take + i]);
            }

            const buffer: B.Buffer = try e.backend.upload(host);
            errdefer e.backend.release(buffer);

            const snap = try gpa.create(Snap);
            snap.* = .{
                .a = gpa,
                .backend = e.backend,
                .c = c,
                .key = key,
                .buffer = buffer,
                .tokens = tokens,
                .at = n_pos,
                .bytes = total_bytes,
                .payload_bytes = payload_bytes,
                .charged = charged,
                .ready = true,
                .last_valid = false,
            };
            if (cache) |hc| {
                _ = hc.insertAndAcquire(hkey, snap, n_pos_u32, total_bytes, hooks, Dropper(@TypeOf(hooks)).drop) catch false;
            }
            return .{ .saved = snap, .at = n_pos_u32 };
        }

        pub fn dropSnap(cache: ?*Cache, hooks: anytype, saved: *anyopaque) void {
            const snap: *Snap = @ptrCast(@alignCast(saved));
            if (cache) |hc| {
                if (hc.release(snap, hooks, Dropper(@TypeOf(hooks)).drop)) return;
            }
            hooks.dropOwned(saved);
        }
    };
}
