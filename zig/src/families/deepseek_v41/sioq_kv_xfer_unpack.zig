//! CUDA unpacker for cross-backend SIQKV002 KV transfer blobs.
const std = @import("std");
const Config = @import("config.zig").Config;
const g = @import("handoff/geometry.zig");
const hc = @import("handoff/codec.zig");
const fp4 = @import("handoff/fp4.zig");
const xfer = @import("sioq_kv_xfer.zig");
const Header = xfer.Header;
const Error = xfer.Error;
const Flag = xfer.Flag;
const header_bytes = xfer.header_bytes;
const metal_index_key_bytes = xfer.metal_index_key_bytes;
const cuda_ring_rows = xfer.cuda_ring_rows;
const cuda_page_tokens = xfer.cuda_page_tokens;
const ratio2SourceCount = xfer.ratio2SourceCount;
const validateBlob = xfer.validateBlob;
const encodeCudaRecord = xfer.encodeCudaRecord;
const encodeCudaIndex = xfer.encodeCudaIndex;
const metalIndexToCudaFp8 = xfer.metalIndexToCudaFp8;

/// Unpacked CUDA-ready buffers for one rank (ready for direct upload to `DevicePool` + `Sessions.Snap`).
pub const CudaUnpacked = struct {
    header: Header,
    tokens: []u32,
    /// Per backbone layer: CUDA SWA ring values `[cuda_ring_rows * 576]` and scales `[cuda_ring_rows * 8]`.
    swa_v: [][]u8,
    swa_s: [][]u8,
    /// Per ratio-2 KV source (`L2, L8, L14`): CUDA carry `[2][512] f32` (4096 B).
    carries: [][]u8,
    /// Per family (`2 * num_sources`: `comp.0, ixk.0, comp.1, ixk.1, ...`), contiguous page bytes for THIS rank's
    family_pages: [][]u8,
    /// Logical page indices corresponding to each page stored in `family_pages[fam]`.
    family_logical: [][]u32,

    pub fn deinit(u: *CudaUnpacked, gpa: std.mem.Allocator) void {
        gpa.free(u.tokens);
        for (u.swa_v) |b| gpa.free(b);
        gpa.free(u.swa_v);
        for (u.swa_s) |b| gpa.free(b);
        gpa.free(u.swa_s);
        for (u.carries) |b| gpa.free(b);
        gpa.free(u.carries);
        for (u.family_pages) |b| gpa.free(b);
        gpa.free(u.family_pages);
        for (u.family_logical) |b| gpa.free(b);
        gpa.free(u.family_logical);
        u.* = undefined;
    }
};

/// Unpacks a `SIQKV002` blob directly into CUDA ring buffers, carries, and page-aligned `comp` / `index_k` pages.
pub fn unpackToCuda(
    gpa: std.mem.Allocator,
    c: *const Config,
    raw: []const u8,
    expected_adapter_tag: u64,
    world: u32,
    rank: u32,
    split: bool,
) Error!CudaUnpacked {
    const hdr = try validateBlob(c, raw, expected_adapter_tag);
    if (world == 0 or rank >= world) return error.BadShape;
    const payload = raw[header_bytes..];
    var off: usize = 0;

    const n: usize = hdr.token_count;
    const tokens = try gpa.alloc(u32, n);
    errdefer gpa.free(tokens);
    for (tokens) |*tok| {
        const v = std.mem.readInt(u32, payload[off..][0..4], .little);
        if (v >= c.vocab) return error.BadToken;
        tok.* = v;
        off += 4;
    }

    const swa_v = try gpa.alloc([]u8, c.layers);
    var made_sv: usize = 0;
    errdefer {
        for (swa_v[0..made_sv]) |b| gpa.free(b);
        gpa.free(swa_v);
    }
    const swa_s = try gpa.alloc([]u8, c.layers);
    var made_ss: usize = 0;
    errdefer {
        for (swa_s[0..made_ss]) |b| gpa.free(b);
        gpa.free(swa_s);
    }

    const win_rows: u32 = hdr.window_rows;
    const pos_start: u32 = hdr.token_count - win_rows;
    const swa_is_fp8 = (hdr.flags & Flag.swa_fp8) != 0;
    var tmp_rec: [g.cuda_record_bytes]u8 = undefined;
    var tmp_bf16: [512]u16 = undefined;

    for (0..c.layers) |l| {
        const vb = try gpa.alloc(u8, @as(usize, cuda_ring_rows) * g.cuda_values_bytes);
        @memset(vb, 0);
        swa_v[l] = vb;
        made_sv = l + 1;
        const sb = try gpa.alloc(u8, @as(usize, cuda_ring_rows) * g.cuda_scale_bytes);
        @memset(sb, 0);
        swa_s[l] = sb;
        made_ss = l + 1;

        for (0..win_rows) |i| {
            const pos = pos_start + @as(u32, @intCast(i));
            const ring_row: usize = pos % cuda_ring_rows;
            if (swa_is_fp8) {
                const rec = payload[off..][0..g.cuda_record_bytes];
                @memcpy(vb[ring_row * g.cuda_values_bytes ..][0..g.cuda_values_bytes], rec[0..g.cuda_values_bytes]);
                @memcpy(sb[ring_row * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes], rec[g.cuda_values_bytes..][0..g.cuda_scale_bytes]);
                off += g.cuda_record_bytes;
            } else {
                tmp_bf16 = hc.loadRow(512, payload[off..][0..1024]);
                encodeCudaRecord(&tmp_bf16, &tmp_rec);
                @memcpy(vb[ring_row * g.cuda_values_bytes ..][0..g.cuda_values_bytes], tmp_rec[0..g.cuda_values_bytes]);
                @memcpy(sb[ring_row * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes], tmp_rec[g.cuda_values_bytes..][0..g.cuda_scale_bytes]);
                off += 1024;
            }
        }
    }

    const n_carries = ratio2SourceCount(c);
    const carry_bytes: usize = 2 * @as(usize, c.head_dim) * 4;
    const carries = try gpa.alloc([]u8, n_carries);
    var made_c: usize = 0;
    errdefer {
        for (carries[0..made_c]) |b| gpa.free(b);
        gpa.free(carries);
    }
    for (0..n_carries) |ci| {
        const cb = try gpa.alloc(u8, carry_bytes);
        if ((hdr.flags & Flag.has_carries) != 0) {
            @memcpy(cb, payload[off..][0..carry_bytes]);
            off += carry_bytes;
        } else {
            @memset(cb, 0);
        }
        carries[ci] = cb;
        made_c = ci + 1;
    }

    const nfams: usize = c.kv_sources.len * 2;
    const family_pages = try gpa.alloc([]u8, nfams);
    var made_fp: usize = 0;
    errdefer {
        for (family_pages[0..made_fp]) |b| gpa.free(b);
        gpa.free(family_pages);
    }
    const family_logical = try gpa.alloc([]u32, nfams);
    var made_fl: usize = 0;
    errdefer {
        for (family_logical[0..made_fl]) |b| gpa.free(b);
        gpa.free(family_logical);
    }

    const npages: u32 = (hdr.token_count + cuda_page_tokens - 1) / cuda_page_tokens;
    const comp_is_fp8 = (hdr.flags & Flag.comp_fp8) != 0;

    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const ratio = c.compressRatio(src_layer);
        const total_rows: usize = hdr.token_count / ratio;
        const page_rows: usize = cuda_page_tokens / ratio;
        const comp_fam = 2 * si;
        const ixk_fam = 2 * si + 1;

        // 4a. Compressed KV family (`comp.L`, sharded when `split and world > 1`)
        const comp_sharded = split and world > 1;
        var owned_comp: usize = 0;
        for (0..npages) |pg| {
            if (!comp_sharded or (pg % world) == rank) owned_comp += 1;
        }
        const comp_page_bytes = page_rows * g.cuda_record_bytes;
        const comp_buf = try gpa.alloc(u8, owned_comp * comp_page_bytes);
        @memset(comp_buf, 0);
        family_pages[comp_fam] = comp_buf;
        made_fp = comp_fam + 1;
        const comp_log = try gpa.alloc(u32, owned_comp);
        family_logical[comp_fam] = comp_log;
        made_fl = comp_fam + 1;

        var dst_pg: usize = 0;
        for (0..npages) |pg| {
            const r0 = pg * page_rows;
            const r_end = @min(r0 + page_rows, total_rows);
            const row_count = if (r_end > r0) r_end - r0 else 0;
            const in_row_bytes: usize = if (comp_is_fp8) g.cuda_record_bytes else 1024;
            if (!comp_sharded or (pg % world) == rank) {
                comp_log[dst_pg] = @intCast(pg);
                const page_slice = comp_buf[dst_pg * comp_page_bytes ..][0..comp_page_bytes];
                if (comp_is_fp8) {
                    const copy_b = row_count * g.cuda_record_bytes;
                    @memcpy(page_slice[0..copy_b], payload[off..][0..copy_b]);
                } else {
                    for (0..row_count) |rr| {
                        tmp_bf16 = hc.loadRow(512, payload[off + rr * 1024 ..][0..1024]);
                        encodeCudaRecord(&tmp_bf16, page_slice[rr * g.cuda_record_bytes ..][0..g.cuda_record_bytes]);
                    }
                }
                dst_pg += 1;
            }
            off += row_count * in_row_bytes;
        }

        // 4b. Index key family (`index_k.L`, replicated across all ranks in CUDA `kv/layout.zig`)
        const ixk_page_bytes = page_rows * g.cuda_index_fp8_bytes;
        const ixk_buf = try gpa.alloc(u8, @as(usize, npages) * ixk_page_bytes);
        @memset(ixk_buf, 0);
        family_pages[ixk_fam] = ixk_buf;
        made_fp = ixk_fam + 1;
        const ixk_log = try gpa.alloc(u32, npages);
        family_logical[ixk_fam] = ixk_log;
        made_fl = ixk_fam + 1;

        for (0..npages) |pg| {
            ixk_log[pg] = @intCast(pg);
            const r0 = pg * page_rows;
            const r_end = @min(r0 + page_rows, total_rows);
            const row_count = if (r_end > r0) r_end - r0 else 0;
            const page_slice = ixk_buf[pg * ixk_page_bytes ..][0..ixk_page_bytes];
            for (0..row_count) |rr| {
                const mrow = payload[off + rr * metal_index_key_bytes ..][0..metal_index_key_bytes];
                metalIndexToCudaFp8(mrow, page_slice[rr * g.cuda_index_fp8_bytes ..][0..g.cuda_index_fp8_bytes]);
            }
            off += row_count * metal_index_key_bytes;
        }
    }

    std.debug.assert(off == payload.len);
    return .{
        .header = hdr,
        .tokens = tokens,
        .swa_v = swa_v,
        .swa_s = swa_s,
        .carries = carries,
        .family_pages = family_pages,
        .family_logical = family_logical,
    };
}
