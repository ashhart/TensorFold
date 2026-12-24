//! PLE helpers for pure-SiOQ Qwen4 packs: external --ple-dir lookup and MXFP8 row decoding.
const std = @import("std");
const st = @import("core").safetensors;
const cfg = @import("config.zig");

pub const ple_table_marker = ".ple.ple_embedding.ngram_embedding.";
pub const missing_ple_msg =
    "pure-SiOQ pack excludes PLE ngram_embedding shards; pass --ple-dir <dir> (or set TF_QWEN4_PLE_DIR) pointing to a checkpoint or SIOQPLE1 directory";

pub fn resolvePleDir(explicit: ?[]const u8) !?[]const u8 {
    if (explicit) |d| {
        if (d.len > 0) return d;
    }
    const env_mod = @import("sys").environment;
    const env = try env_mod.path("TF_QWEN4_PLE_DIR", env_mod.rawText("TF_QWEN4_PLE_DIR"));
    if (env) |s| {
        if (s.len > 0) return s;
    }
    return null;
}

pub fn isInt64MetaName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".layer_multipliers") or
        std.mem.endsWith(u8, name, ".ngram_heads_vocab_sizes") or
        std.mem.endsWith(u8, name, ".ngram_heads_offsets") or
        std.mem.endsWith(u8, name, ".head_vocab_sizes") or
        std.mem.endsWith(u8, name, ".head_offsets");
}

pub fn isMxfp8Ple(store: anytype, name: []const u8) bool {
    if (!std.mem.endsWith(u8, name, ".ngram_embedding")) return false;
    var buf: [256]u8 = undefined;
    const s0 = std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name}) catch return false;
    const e = store.entries.get(s0) orelse return false;
    return e.tier == 3 and e.scale_mode == 2 and e.scale_bytes > 0;
}

pub fn mxfp8PleRowBytes(store: anytype, name: []const u8, id: usize, len: usize, n_parts: usize) !?[]const u8 {
    var buf: [256]u8 = undefined;
    const s0_name = try std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name});
    const e0 = store.entries.get(s0_name) orelse return null;
    if (e0.tier != 3 or e0.scale_mode != 2 or e0.rank != 2 or e0.shape[1] != len) return null;
    const rows_per_shard = e0.shape[0];
    if (rows_per_shard == 0) return null;
    const shard_id = id / rows_per_shard;
    if (shard_id >= n_parts) return error.Qwen4LookupShape;
    const sn = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard_id });
    const e = store.entries.get(sn) orelse return error.Qwen4MoeTableShardShape;
    const start = (id % rows_per_shard) * len;
    if (start + len > e.data_bytes) return error.Qwen4LookupShape;
    return store.shards[e.shard_idx].slice()[e.data_off + start ..][0..len];
}

pub fn lookupMxfp8Ple(store: anytype, name: []const u8, id: usize, out: []u16, n_parts: usize) !bool {
    if (!std.mem.endsWith(u8, name, ".ngram_embedding")) return false;
    var buf: [256]u8 = undefined;
    const s0_name = try std.fmt.bufPrint(&buf, "{s}.shard_0.weight", .{name});
    const e0 = store.entries.get(s0_name) orelse return false;
    if (e0.tier != 3 or e0.scale_mode != 2) return false;
    if (e0.rank != 2 or e0.shape[0] == 0 or e0.shape[1] != out.len or (out.len & 31) != 0)
        return error.Qwen4MoeTableShardShape;
    const rows_per_shard = e0.shape[0];
    const shard_id = id / rows_per_shard;
    if (shard_id >= n_parts) return error.Qwen4LookupShape;
    const local_row = id % rows_per_shard;
    const sn = try std.fmt.bufPrint(&buf, "{s}.shard_{d}.weight", .{ name, shard_id });
    const e = store.entries.get(sn) orelse return error.Qwen4MoeTableShardShape;
    const g_per_row = out.len / 32;
    const d_start = local_row * out.len;
    const s_start = local_row * g_per_row;
    if (d_start + out.len > e.data_bytes or s_start + g_per_row > e.scale_bytes)
        return error.Qwen4LookupShape;
    const raw = store.shards[e.shard_idx].slice();
    const row_d = raw[e.data_off + d_start ..][0..out.len];
    const row_s = raw[e.scale_off + s_start ..][0..g_per_row];
    const quant_mod = @import("core").quant;
    const fp8_mod = quant_mod.fp8;
    const conv_mod = quant_mod.convert;
    for (0..g_per_row) |g| {
        const ue = row_s[g];
        const sb: u32 = if (ue == 0xFF) 0x7FC00000 else if (ue == 0x00) 0x00400000 else (@as(u32, ue) << 23);
        const sc: f32 = @bitCast(sb);
        for (0..32) |j| {
            const idx = g * 32 + j;
            out[idx] = conv_mod.bf16(@as(f32, @floatCast(fp8_mod.e4m3(row_d[idx]))) * sc);
        }
    }
    return true;
}

pub fn loadExternalPle(
    a: std.mem.Allocator,
    io: std.Io,
    store: anytype,
    ple_dir_opt: ?[]const u8,
    header: *st.Header,
    p: *cfg.Problem,
) !void {
    const checkpoint = @import("core").checkpoint;
    const ple_dir = (resolvePleDir(ple_dir_opt) catch return p.reject("TF_QWEN4_PLE_DIR")) orelse return p.reject(missing_ple_msg);
    var ple_ck = try checkpoint.Checkpoint.openModel(a, io, ple_dir);
    errdefer ple_ck.close();

    var found_ple: usize = 0;
    for (ple_ck.files.items) |file| {
        var it = file.names.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.indexOf(u8, name, ple_table_marker) == null) continue;
            if (store.entries.contains(name)) continue;
            const key = try a.dupe(u8, name);
            try store.owned_keys.append(a, key);
            const ev = kv.value_ptr.*;
            try store.entries.put(a, key, .{
                .shard_idx = 0,
                .tier = 0,
                .dtype = ev.dtype,
                .rank = ev.rank,
                .shape = ev.shape,
                .data_off = ev.begin,
                .data_bytes = ev.end - ev.begin,
                .quantized = false,
                .external_ple = true,
            });
            if ((try header.getOrPut(a, key)).found_existing) return p.reject(name);
            header.getPtr(key).?.* = ev;
            found_ple += 1;
        }
    }
    if (found_ple == 0) return p.reject(missing_ple_msg);
    store.ple_checkpoint = ple_ck;
}
