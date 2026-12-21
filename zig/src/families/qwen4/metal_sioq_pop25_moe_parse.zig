//! Shard mapping, descriptor validation, and SplitMix64 sign setup for Qwen4 Metal SiOQ MoE.
const std = @import("std");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const T = @import("metal_sioq_pop25_moe_types.zig");

pub fn parseShards(comptime M: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, device: M.Device, p: *cfg.Problem) !struct {
    chosen_name: []const u8,
    is_unified: bool,
    shard_count: u32,
    total_bytes: u64,
    mappeds: []M.MappedFile,
    shard_bufs: []M.Buffer,
    signs_buf: M.Buffer,
    layers: []T.LayerViews,
} {
    const is_unified = T.hasUnifiedMoe(a, io, dir);
    var chosen_name: []const u8 = if (is_unified) T.unified_shard0_filename else T.filename;
    var shard_count: u32 = 1;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (is_unified) {
        const p0 = T.shardPath(&path_buf, dir, 0) catch return p.reject(T.unified_shard0_filename);
        const h0 = T.readMoeHeader(io, p0, 0) catch return p.reject(T.unified_shard0_filename);
        shard_count = h0.shard_count;
    } else {
        var found = false;
        for (T.candidate_filenames) |cand| {
            const path = try std.fs.path.join(a, &.{ dir, cand });
            defer a.free(path);
            _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch continue;
            chosen_name = cand;
            found = true;
            break;
        }
        if (!found) return moe_quant.fileError(p, T.filename, error.FileNotFound);
    }

    const mappeds = try a.alloc(M.MappedFile, shard_count);
    var mapped_count: usize = 0;
    errdefer {
        for (mappeds[0..mapped_count]) |mf| mf.deinit();
        a.free(mappeds);
    }

    var tensor_count: u32 = 0;
    var table_off: u64 = 0;
    var total_bytes: u64 = 0;
    for (0..shard_count) |si| {
        const sp = if (is_unified)
            T.shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(chosen_name)
        else
            std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, chosen_name }) catch return p.reject(chosen_name);
        const zpath = try a.allocSentinel(u8, sp.len, 0);
        defer a.free(zpath);
        @memcpy(zpath, sp);
        const mf = M.MappedFile.open(zpath) catch return moe_quant.fileError(p, chosen_name, error.FileNotFound);
        mappeds[si] = mf;
        mapped_count += 1;
        if (mf.size < T.header_size) return p.reject(chosen_name);
        const raw = mf.bytes[0..mf.size];
        if (!std.mem.eql(u8, raw[0..8], T.magic_bytes)) return p.reject(chosen_name);
        const ver_major = T.readU16(raw, 8);
        const ver_minor = T.readU16(raw, 10);
        if (ver_major < 7 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or T.readU32(raw, 12) != T.header_size) return p.reject(chosen_name);
        if ((T.readU16(raw, 182) & ~T.abi_flags_known_mask) != 0) return p.reject(chosen_name);
        if (T.readU32(raw, 20) != @as(u32, @intCast(si)) or T.readU32(raw, 24) != shard_count) return p.reject(chosen_name);
        if (T.headerCrc32c(raw[0..T.header_size]) != T.readU32(raw, 68)) return p.reject(chosen_name);
        if (T.readU64(raw, 48) + T.readU64(raw, 56) > mf.size) return p.reject(chosen_name);
        if (si == 0) {
            tensor_count = T.readU32(raw, 28);
            table_off = T.readU64(raw, 40);
            const table_bytes = std.math.mul(u64, tensor_count, T.desc_size) catch return p.reject(chosen_name);
            if (table_off + table_bytes > mf.size) return p.reject(chosen_name);
        }
        _ = mf.touchResident(.{});
        total_bytes += mf.bytes.len;
    }

    const raw0 = mappeds[0].bytes[0..mappeds[0].size];
    const layers = try a.alloc(T.LayerViews, c.layers);
    errdefer a.free(layers);
    const seen = try a.alloc([3]bool, c.layers);
    defer a.free(seen);
    @memset(seen, .{ false, false, false });

    for (0..tensor_count) |i| {
        const desc = raw0[@intCast(table_off + i * T.desc_size)..][0..T.desc_size];
        const name = T.descName(desc);
        if (is_unified and std.mem.startsWith(u8, name, "mtp.")) continue;
        const pos = std.mem.indexOf(u8, name, "layers.") orelse continue;
        const rest = name[pos + "layers.".len ..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
        const l_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
        if (l_idx >= c.layers) continue;
        const suffix = rest[dot + 1 ..];
        const is_stacked_gu = std.mem.eql(u8, suffix, "mlp.experts.gate_up_proj");
        const is_stacked_dn = std.mem.eql(u8, suffix, "mlp.experts.down_proj");
        const is_split_g = std.mem.eql(u8, suffix, "mlp.experts.w_gate");
        const is_split_u = std.mem.eql(u8, suffix, "mlp.experts.w_up");
        const is_split_d = std.mem.eql(u8, suffix, "mlp.experts.w_down");
        if (!is_stacked_gu and !is_stacked_dn and !is_split_g and !is_split_u and !is_split_d) continue;

        const shard_idx = T.readU32(desc, 128);
        const tier = T.readU32(desc, 132);
        const rotation = T.readU32(desc, 140);
        const scale_mode = T.readU32(desc, 144);
        const codebook = T.readU32(desc, 148);
        const rate_q4 = T.readU16(desc, 152);
        const state_bits = T.readU16(desc, 154);
        const rows_u32 = T.readU32(desc, 156);
        const cols_u32 = T.readU32(desc, 160);
        const data_off = T.readU64(desc, 172);
        const data_bytes = T.readU64(desc, 180);
        const scale_off = T.readU64(desc, 188);
        const scale_bytes = T.readU64(desc, 196);
        if (shard_idx >= shard_count or T.readU32(desc, 164) != c.experts) return p.reject(name);
        const sraw = mappeds[shard_idx].bytes[0..mappeds[shard_idx].size];
        const is_trellis = (tier == T.tier_trellis_i8);
        const is_prq = (tier == T.tier_prq_i8);
        const is_hsq4 = (tier == T.tier_hsq4);
        const is_hi6 = (tier == T.tier_hi6);
        if (!is_trellis and !is_prq and !is_hsq4 and !is_hi6) return p.reject(name);
        if (rotation != T.rotation_h128 and rotation != T.rotation_none) return p.reject(name);
        if (is_trellis) {
            if ((scale_mode != T.scale_tile128_fp16 and scale_mode != T.scale_trellis_row_u4_g128) or
                (codebook != T.codebook_pop25 and codebook != T.codebook_cpt_i8) or
                (state_bits != 12 and state_bits != 16)) return p.reject(name);
        } else if (is_hsq4) {
            if (scale_mode != T.scale_hsq4_row_u2_g8 and scale_mode != T.scale_hsq4_row_u4_g16) return p.reject(name);
        } else if (is_hi6) {
            if (scale_mode != T.scale_hi_g128_f16) return p.reject(name);
        } else if (scale_mode != T.scale_hi_row_f16) return p.reject(name);

        if (data_off + data_bytes > sraw.len or scale_off + scale_bytes > sraw.len or (data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(name);
        const is_down = is_split_d or is_stacked_dn;
        const want_r: usize = if (is_down) c.hidden else if (is_stacked_gu) 2 * c.intermediate else c.intermediate;
        const want_c: usize = if (is_down) c.intermediate else c.hidden;
        const is_stacked_layout = (rows_u32 == want_r * c.experts);
        if ((rows_u32 != want_r and !is_stacked_layout) or cols_u32 != want_c or (is_stacked_gu and is_trellis)) return p.reject(name);

        const per_e_data = if (is_prq) want_r * (want_c / 8) * 2 else if (is_hsq4) want_r * (want_c / 2) else if (is_hi6) want_r * ((want_c / 4) * 3) else (want_r / 32) * (want_c / 128) * (@as(usize, rate_q4) * 128);
        const sub_row_bytes: usize = if (is_hsq4) want_c / 32 else if (scale_mode == T.scale_trellis_row_u4_g128) (((want_c / 128) + 1) / 2) else 0;
        const per_e_scale = if (is_prq) want_r * 2 else if (is_hi6) want_r * (want_c / 128) * 2 else if (is_hsq4 or scale_mode == T.scale_trellis_row_u4_g128) want_r * 2 + want_r * sub_row_bytes else (want_r / 128) * (want_c / 128) * 2;
        if (data_bytes != per_e_data * c.experts or scale_bytes != per_e_scale * c.experts) return p.reject(name);

        const has_split_sub = is_hsq4 or (is_trellis and scale_mode == T.scale_trellis_row_u4_g128);
        const tv_base: T.TensorView = .{
            .data_off = @intCast(data_off),
            .scale_off = @intCast(scale_off),
            .per_expert_data = per_e_data,
            .per_expert_scale = per_e_scale,
            .tier = tier,
            .scale_mode = scale_mode,
            .codebook = codebook,
            .rotation = rotation,
            .tensor_flags = desc[240],
            .rate_q4 = if (is_hsq4) 17 else if (is_hi6) 24 else if (is_prq and rate_q4 == 0) 8 else rate_q4,
            .state_bits = state_bits,
            .rot_seed_left = T.readU64(desc, 220),
            .rot_seed_right = T.readU64(desc, 228),
            .shard_idx = shard_idx,
            .sub_off = if (!has_split_sub) 0 else if (is_stacked_layout) @as(u64, rows_u32) * 2 else @as(u64, want_r) * 2,
            .per_exp_super = if (has_split_sub and is_stacked_layout) @intCast(want_r * 2) else @intCast(per_e_scale),
            .per_exp_sub = if (!has_split_sub) 0 else if (is_stacked_layout) @intCast(want_r * sub_row_bytes) else @intCast(per_e_scale),
        };
        if (is_stacked_gu) {
            layers[l_idx].gate = tv_base;
            var tv_up = tv_base;
            tv_up.row_off = @intCast(c.intermediate);
            layers[l_idx].up = tv_up;
            seen[l_idx][0] = true;
            seen[l_idx][1] = true;
        } else if (is_split_g) {
            layers[l_idx].gate = tv_base;
            seen[l_idx][0] = true;
        } else if (is_split_u) {
            layers[l_idx].up = tv_base;
            seen[l_idx][1] = true;
        } else {
            layers[l_idx].down = tv_base;
            seen[l_idx][2] = true;
        }
    }

    const per_layer_floats = c.hidden * 2 + c.intermediate * 3;
    const signs_buf = try device.buffer(c.layers * per_layer_floats * @sizeOf(f32), M.ResourceOptions.shared);
    errdefer signs_buf.deinit();
    const signs_ptr: [*]f32 = @ptrCast(@alignCast(signs_buf.contents()));
    for (0..c.layers) |li| {
        if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return p.reject(chosen_name);
        const gate_rot = T.hasRotation(layers[li].gate);
        const up_rot = T.hasRotation(layers[li].up);
        const down_rot = T.hasRotation(layers[li].down);
        if (gate_rot != up_rot or (gate_rot and layers[li].gate.rot_seed_right != layers[li].up.rot_seed_right)) return p.reject(chosen_name);
        var f_off = li * per_layer_floats;
        layers[li].signs_r_in_off = f_off * 4;
        if (gate_rot) T.fillSigns(layers[li].gate.rot_seed_right, signs_ptr[f_off..][0..c.hidden]) else @memset(signs_ptr[f_off..][0..c.hidden], 1.0);
        f_off += c.hidden;
        layers[li].signs_l_gate_off = f_off * 4;
        if (layers[li].gate.tier == T.tier_trellis_i8 and gate_rot) T.fillSigns(layers[li].gate.rot_seed_left, signs_ptr[f_off..][0..c.intermediate]) else @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
        f_off += c.intermediate;
        layers[li].signs_l_up_off = f_off * 4;
        if (layers[li].up.tier == T.tier_trellis_i8 and up_rot) T.fillSigns(layers[li].up.rot_seed_left, signs_ptr[f_off..][0..c.intermediate]) else @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
        f_off += c.intermediate;
        layers[li].signs_r_down_off = f_off * 4;
        if (down_rot) T.fillSigns(layers[li].down.rot_seed_right, signs_ptr[f_off..][0..c.intermediate]) else @memset(signs_ptr[f_off..][0..c.intermediate], 1.0);
        f_off += c.intermediate;
        layers[li].signs_l_down_off = f_off * 4;
        if (layers[li].down.tier == T.tier_trellis_i8 and down_rot) T.fillSigns(layers[li].down.rot_seed_left, signs_ptr[f_off..][0..c.hidden]) else @memset(signs_ptr[f_off..][0..c.hidden], 1.0);
    }

    const shard_bufs = try a.alloc(M.Buffer, shard_count);
    var buf_count: usize = 0;
    errdefer {
        for (shard_bufs[0..buf_count]) |b| b.deinit();
        a.free(shard_bufs);
    }
    for (0..shard_count) |si| {
        shard_bufs[si] = try device.bufferNoCopy(mappeds[si].bytes.ptr, mappeds[si].bytes.len, M.ResourceOptions.shared);
        buf_count += 1;
    }
    return .{
        .chosen_name = chosen_name,
        .is_unified = is_unified,
        .shard_count = shard_count,
        .total_bytes = total_bytes,
        .mappeds = mappeds,
        .shard_bufs = shard_bufs,
        .signs_buf = signs_buf,
        .layers = layers,
    };
}
