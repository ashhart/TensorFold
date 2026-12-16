//! tfq3_convert: convertModelTfq3 in their own module.
const owner_mod = @import("tfq3_convert.zig");
const EncMatParams = owner_mod.EncMatParams;
const EncStreamParams = owner_mod.EncStreamParams;
const EncodeTask = owner_mod.EncodeTask;
const ResidualOut = owner_mod.ResidualOut;
const Tfq3ConvertOptions = owner_mod.Tfq3ConvertOptions;
const Tfq3ConvertStats = owner_mod.Tfq3ConvertStats;
const buildGrid = owner_mod.buildGrid;
const close = owner_mod.close;
const copyFileIfExists = owner_mod.copyFileIfExists;
const dtypeName = owner_mod.dtypeName;
const f32ToBf16 = owner_mod.f32ToBf16;
const isZeroCenteredQwenNorm = owner_mod.isZeroCenteredQwenNorm;
const layerPrefixOf = owner_mod.layerPrefixOf;
const loadOrGenerateTables = owner_mod.loadOrGenerateTables;
const makeDirP = owner_mod.makeDirP;
const mtl = owner_mod.mtl;
const nowMs = owner_mod.nowMs;
const pickBits = owner_mod.pickBits;
const readElemF32 = owner_mod.readElemF32;
const shaders = owner_mod.shaders;
const shouldTfq3Quantize = owner_mod.shouldTfq3Quantize;
const st = owner_mod.st;
const std = owner_mod.std;
const taskOrderKey = owner_mod.taskOrderKey;
const tfq3 = owner_mod.tfq3;
const writeFileBytes = owner_mod.writeFileBytes;
const writeSafetensors = owner_mod.writeSafetensors;
const writeTfpnShard = owner_mod.writeTfpnShard;
/// Refuse widths with no TFQ encoder: `head_bits` 0 means auto, every other width must be 3, 4 or 5.
pub fn checkBits(opts: Tfq3ConvertOptions) error{UnsupportedQuantConfig}!void {
    if (opts.bits < 3 or opts.bits > 5) return error.UnsupportedQuantConfig;
    if (opts.head_bits != 0 and (opts.head_bits < 3 or opts.head_bits > 5)) return error.UnsupportedQuantConfig;
}

pub fn convertModelTfq3(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, opts: Tfq3ConvertOptions) !Tfq3ConvertStats {
    try checkBits(opts);
    const t0 = nowMs();
    try makeDirP(a, dst_dir);

    var ckpt = try st.Checkpoint.openDir(a, src_dir);
    defer ckpt.close();

    // Detect raw HF Qwen3.5/3.8 zero-centered norms & conv1d layout
    var shift_qwen_norms = false;
    {
        var it = ckpt.tensors.iterator();
        while (it.next()) |e| {
            if (std.mem.indexOf(u8, e.key_ptr.*, "conv1d.weight") != null and e.value_ptr.*.rank == 3 and e.value_ptr.*.shape[2] != 1) {
                shift_qwen_norms = true;
                break;
            }
        }
    }

    // Generate or load universal 16 KiB PWV3 codebook + nearest-neighbor grids
    const tbl = try loadOrGenerateTables(a, dst_dir);
    const grid3 = try buildGrid(a, &tbl.lut3, 64, 2, 16, 8);
    defer a.free(grid3);
    const grid4 = try buildGrid(a, &tbl.lut4, 256, 2, 16, 10);
    defer a.free(grid4);
    const grid5 = try buildGrid(a, &tbl.lut5, 1024, 0, 32, 12);
    defer a.free(grid5);

    // Collect sorted keys -> split into TFQ3 encode tasks + BF16 residual tensors
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(a);
    {
        var it = ckpt.tensors.keyIterator();
        while (it.next()) |kp| try keys.append(a, kp.*);
    }
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);

    var tasks: std.ArrayList(EncodeTask) = .empty;
    defer {
        for (tasks.items) |tk| a.free(tk.canon_name);
        tasks.deinit(a);
    }
    var residuals: std.ArrayList(ResidualOut) = .empty;
    defer {
        for (residuals.items) |r| {
            a.free(r.name);
            a.free(r.data);
        }
        residuals.deinit(a);
    }

    var stats = Tfq3ConvertStats{};
    for (keys.items) |raw_key| {
        if (std.mem.startsWith(u8, raw_key, "model.visual.") or
            std.mem.startsWith(u8, raw_key, "vision_tower.") or
            std.mem.indexOf(u8, raw_key, "mtp.") != null)
        {
            continue;
        }
        const t = ckpt.tensors.get(raw_key).?;
        stats.bytes_in += t.bytes.len;

        try collectTensor(a, raw_key, t, opts, shift_qwen_norms, &tasks, &residuals);
    }

    // Sort tasks so (gate_proj, up_proj) and (k_proj, v_proj) are ALWAYS adjacent for pair-fusion!
    std.mem.sort(EncodeTask, tasks.items, {}, struct {
        fn lt(_: void, lhs: EncodeTask, rhs: EncodeTask) bool {
            const lp = layerPrefixOf(lhs.canon_name);
            const rp = layerPrefixOf(rhs.canon_name);
            const ord = std.mem.order(u8, lp, rp);
            if (ord != .eq) return ord == .lt;
            const lk = taskOrderKey(lhs.canon_name);
            const rk = taskOrderKey(rhs.canon_name);
            if (lk != rk) return lk < rk;
            return std.mem.order(u8, lhs.canon_name, rhs.canon_name) == .lt;
        }
    }.lt);

    // Initialize Metal GPU encoder context
    var ctx = try mtl.Context.init(256);
    defer ctx.deinit();
    const lib = try ctx.compileSource(shaders.tfq3_encode, .fast);
    defer lib.deinit();

    const pso_row = try ctx.makePipeline(lib, "tfq3_raw_row_fwht");
    defer pso_row.deinit();
    const pso_col = try ctx.makePipeline(lib, "tfq3_col_fwht_and_ss");
    defer pso_col.deinit();
    const pso_pack = try ctx.makePipeline(lib, "tfq3_finalize_scales_pack");
    defer pso_pack.deinit();
    const pso_enc3 = try ctx.makePipeline(lib, "tfq3_beam_encode_3b");
    defer pso_enc3.deinit();
    const pso_enc4 = try ctx.makePipeline(lib, "tfq3_beam_encode_4b");
    defer pso_enc4.deinit();
    const pso_enc5 = try ctx.makePipeline(lib, "tfq3_beam_encode_5b");
    defer pso_enc5.deinit();
    const pso_snr = try ctx.makePipeline(lib, "tfq3_verify_snr");
    defer pso_snr.deinit();

    // Upload tables & nearest-neighbor grids
    const b_lut3 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.lut3)));
    defer b_lut3.deinit();
    @memcpy(b_lut3.ptr[0..@sizeOf(@TypeOf(tbl.lut3))], std.mem.asBytes(&tbl.lut3));
    const b_lut4 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.lut4)));
    defer b_lut4.deinit();
    @memcpy(b_lut4.ptr[0..@sizeOf(@TypeOf(tbl.lut4))], std.mem.asBytes(&tbl.lut4));
    const b_lut5 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.lut5)));
    defer b_lut5.deinit();
    @memcpy(b_lut5.ptr[0..@sizeOf(@TypeOf(tbl.lut5))], std.mem.asBytes(&tbl.lut5));

    const b_c64_3 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.c64_3)));
    defer b_c64_3.deinit();
    @memcpy(b_c64_3.ptr[0..@sizeOf(@TypeOf(tbl.c64_3))], std.mem.asBytes(&tbl.c64_3));
    const b_c64_4 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.c64_4)));
    defer b_c64_4.deinit();
    @memcpy(b_c64_4.ptr[0..@sizeOf(@TypeOf(tbl.c64_4))], std.mem.asBytes(&tbl.c64_4));
    const b_c64_5 = try ctx.allocBuffer(@sizeOf(@TypeOf(tbl.c64_5)));
    defer b_c64_5.deinit();
    @memcpy(b_c64_5.ptr[0..@sizeOf(@TypeOf(tbl.c64_5))], std.mem.asBytes(&tbl.c64_5));

    const b_grid3 = try ctx.allocBuffer(grid3.len * 2);
    defer b_grid3.deinit();
    @memcpy(b_grid3.ptr[0 .. grid3.len * 2], std.mem.sliceAsBytes(grid3));
    const b_grid4 = try ctx.allocBuffer(grid4.len * 2);
    defer b_grid4.deinit();
    @memcpy(b_grid4.ptr[0 .. grid4.len * 2], std.mem.sliceAsBytes(grid4));
    const b_grid5 = try ctx.allocBuffer(grid5.len * 2);
    defer b_grid5.deinit();
    @memcpy(b_grid5.ptr[0 .. grid5.len * 2], std.mem.sliceAsBytes(grid5));

    // Size reusable GPU scratch buffers dynamically from the largest task chunk (max 8192 rows/chunk!)
    var max_elems: usize = 128 * 128;
    var max_raw_bytes: usize = max_elems * 4;
    var max_blks: usize = 64;
    for (tasks.items) |tk| {
        const sr: usize = @min(tk.t.shape[0], 8192);
        const c = tk.t.shape[1];
        const elems = sr * c;
        if (elems > max_elems) max_elems = elems;
        const elem_b: usize = if (tk.t.dtype == .f32) 4 else 2;
        if (elems * elem_b > max_raw_bytes) max_raw_bytes = elems * elem_b;
        const nb = (sr / 128) * (c / 128);
        if (nb > max_blks) max_blks = nb;
    }

    const hist_slots: usize = 524288; // 512K pair-slots * 256 * 4B = 512 MiB
    const b_in = try ctx.allocBuffer(max_raw_bytes);
    defer b_in.deinit();
    const b_tmp = try ctx.allocBuffer(max_elems * 4);
    defer b_tmp.deinit();
    const b_rot = try ctx.allocBuffer(max_elems * 4);
    defer b_rot.deinit();
    const b_ss = try ctx.allocBuffer(@max(max_blks, 64) * 4);
    defer b_ss.deinit();
    const b_str = try ctx.allocBuffer(max_elems * 4);
    defer b_str.deinit();
    const b_hist = try ctx.allocBuffer(hist_slots * 256 * 4);
    defer b_hist.deinit();
    const b_pack = try ctx.allocBuffer(max_elems); // max 5 bits -> 5/8 byte/elem < 1 byte/elem!
    defer b_pack.deinit();
    const b_sc = try ctx.allocBuffer(@max(max_blks, 64) * 2);
    defer b_sc.deinit();
    const b_se = try ctx.allocBuffer(8);
    defer b_se.deinit();
    ctx.commitResidency();

    // Encode all tasks into <= 3.4 GiB TFPN shards
    const max_shard_bytes: usize = 3400 * 1024 * 1024;
    var cur_metas: std.ArrayList(tfq3.TfpnTensorMeta) = .empty;
    defer cur_metas.deinit(a);
    var cur_scales: std.ArrayList(u16) = .empty;
    defer cur_scales.deinit(a);
    var cur_words: std.ArrayList(u32) = .empty;
    defer cur_words.deinit(a);

    var snr_sum: f64 = 0;
    var snr_cnt: usize = 0;
    stats.bytes_out = tfq3.tables_bytes;

    for (tasks.items, 0..) |tk, ti| {
        const R: u32 = @intCast(tk.t.shape[0]);
        const C: u32 = @intCast(tk.t.shape[1]);
        const bits = tk.bits;
        const sc_cnt: usize = @as(usize, R / 128) * @as(usize, C / 128);
        const wd_cnt: usize = @as(usize, R / 16) * @as(usize, C / 128) * @as(usize, bits * 2) * 32;

        // Flush shard if adding this tensor exceeds 3.4 GiB (avoid splitting gate_proj/up_proj or k_proj/v_proj pairs!)
        const is_second_of_pair = std.mem.endsWith(u8, tk.canon_name, ".up_proj") or std.mem.endsWith(u8, tk.canon_name, ".v_proj");
        if (cur_metas.items.len > 0 and !is_second_of_pair and
            (cur_words.items.len + wd_cnt) * 4 + (cur_scales.items.len + sc_cnt) * 2 > max_shard_bytes)
        {
            stats.shards_written += 1;
            const sname = try std.fmt.allocPrint(a, "model_tfq3-{d:0>5}.tffpw", .{stats.shards_written});
            defer a.free(sname);
            const spath = try std.fs.path.join(a, &.{ dst_dir, sname });
            defer a.free(spath);
            stats.bytes_out += try writeTfpnShard(a, spath, cur_metas.items, cur_scales.items, cur_words.items);
            cur_metas.clearRetainingCapacity();
            cur_scales.clearRetainingCapacity();
            cur_words.clearRetainingCapacity();
        }

        const sc_off_base: u32 = @intCast(cur_scales.items.len);
        const wd_off_base: u64 = @intCast(cur_words.items.len);
        try cur_scales.resize(a, cur_scales.items.len + sc_cnt);
        try cur_words.resize(a, cur_words.items.len + wd_cnt);

        const src_dtype: u32 = switch (tk.t.dtype) {
            .bf16 => 0,
            .f16 => 1,
            .f32 => 2,
            else => 0,
        };
        const elem_bytes: usize = if (src_dtype == 2) 4 else 2;
        const pso_enc = if (bits == 3) pso_enc3 else if (bits == 4) pso_enc4 else pso_enc5;
        const b_lut = if (bits == 3) b_lut3 else if (bits == 4) b_lut4 else b_lut5;
        const b_c64 = if (bits == 3) b_c64_3 else if (bits == 4) b_c64_4 else b_c64_5;
        const b_grid = if (bits == 3) b_grid3 else if (bits == 4) b_grid4 else b_grid5;

        const chunk_r: u32 = if (R > 8192) 8192 else R;
        var tot_sig: f64 = 0;
        var tot_err: f64 = 0;
        var r0: u32 = 0;
        while (r0 < R) : (r0 += chunk_r) {
            const sr: u32 = @min(chunk_r, R - r0);
            const raw_off = @as(usize, r0) * C * elem_bytes;
            const raw_len = @as(usize, sr) * C * elem_bytes;
            @memcpy(b_in.ptr[0..raw_len], tk.t.bytes[raw_off..][0..raw_len]);
            const n_blks: usize = (sr / 128) * (C / 128);
            @memset(b_ss.ptr[0 .. n_blks * 4], 0);
            @memset(b_se.ptr[0..8], 0);

            const mp = EncMatParams{ .R = sr, .C = C, .b_bits = bits, .shrink = 1.0, .r_off = r0, .src_dtype = src_dtype };
            const total_streams: u32 = (sr / 16) * 32;
            const n_pairs: usize = C / 4;
            const batch_sz: u32 = @intCast(@max(@as(usize, 1), hist_slots / n_pairs));

            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();

            enc.setPipeline(pso_row);
            enc.setBuffer(b_in, 0, 0);
            enc.setBuffer(b_tmp, 0, 1);
            enc.setValue(mp, 2);
            enc.dispatchGroups(.{ .width = C / 128, .height = sr, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(pso_col);
            enc.setBuffer(b_tmp, 0, 0);
            enc.setBuffer(b_rot, 0, 1);
            enc.setBuffer(b_ss, 0, 2);
            enc.setValue(mp, 3);
            enc.dispatchGroups(.{ .width = C, .height = sr / 128, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(pso_pack);
            enc.setBuffer(b_rot, 0, 0);
            enc.setBuffer(b_ss, 0, 1);
            enc.setBuffer(b_sc, 0, 2);
            enc.setBuffer(b_str, 0, 3);
            enc.setValue(mp, 4);
            enc.dispatchGroups(.{ .width = sr / 16, .height = C / 128, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(pso_enc);
            var s_off: u32 = 0;
            while (s_off < total_streams) : (s_off += batch_sz) {
                const cnt: u32 = @min(batch_sz, total_streams - s_off);
                const ep = EncStreamParams{ .R = sr, .C = C, .b_bits = bits, .stream_off = s_off, .n_streams = cnt };
                enc.setBuffer(b_str, 0, 0);
                enc.setBuffer(b_lut, 0, 1);
                enc.setBuffer(b_c64, 0, 2);
                enc.setBuffer(b_grid, 0, 3);
                enc.setBuffer(b_hist, 0, 4);
                enc.setBuffer(b_pack, 0, 5);
                enc.setValue(ep, 6);
                enc.dispatchGroups(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }

            enc.setPipeline(pso_snr);
            enc.setBuffer(b_pack, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_lut, 0, 2);
            enc.setBuffer(b_c64, 0, 3);
            enc.setBuffer(b_rot, 0, 4);
            enc.setBuffer(b_se, 0, 5);
            enc.setValue(mp, 6);
            enc.dispatchGroups(.{ .width = sr / 16, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            const se = b_se.slice(f32, 2);
            tot_sig += se[0];
            tot_err += se[1];

            const sc_off_chunk = (r0 / 128) * (C / 128);
            const wd_off_chunk = @as(usize, r0 / 16) * (C / 128) * (bits * 2) * 32;
            const wd_cnt_chunk = @as(usize, sr / 16) * (C / 128) * (bits * 2) * 32;
            @memcpy(cur_scales.items[sc_off_base + sc_off_chunk ..][0..n_blks], b_sc.slice(u16, n_blks));
            @memcpy(cur_words.items[@as(usize, @intCast(wd_off_base)) + wd_off_chunk ..][0..wd_cnt_chunk], b_pack.slice(u32, wd_cnt_chunk));
        }

        const snr_db: f32 = if (tot_err > 1e-18) @floatCast(10.0 * @log10(tot_sig / tot_err)) else 99.0;
        snr_sum += snr_db;
        snr_cnt += 1;

        var meta = std.mem.zeroes(tfq3.TfpnTensorMeta);
        const copy_len = @min(tk.canon_name.len, meta.name.len - 1);
        @memcpy(meta.name[0..copy_len], tk.canon_name[0..copy_len]);
        meta.R = R;
        meta.C = C;
        meta.b_bits = bits;
        meta.sc_off = sc_off_base;
        meta.word_off = wd_off_base;
        meta.word_count = @intCast(wd_cnt);
        meta.snr_db = snr_db;
        try cur_metas.append(a, meta);
        stats.tensors_tfq3 += 1;
        _ = ti;
    }

    if (cur_metas.items.len > 0) {
        stats.shards_written += 1;
        const sname = if (stats.shards_written == 1)
            try a.dupe(u8, "model_tfq3.tffpw")
        else
            try std.fmt.allocPrint(a, "model_tfq3-{d:0>5}.tffpw", .{stats.shards_written});
        defer a.free(sname);
        const spath = try std.fs.path.join(a, &.{ dst_dir, sname });
        defer a.free(spath);
        stats.bytes_out += try writeTfpnShard(a, spath, cur_metas.items, cur_scales.items, cur_words.items);
    }

    // Write BF16 residual tensors to model.safetensors
    stats.tensors_residual = residuals.items.len;
    if (residuals.items.len > 0) {
        const res_path = try std.fs.path.join(a, &.{ dst_dir, "model.safetensors" });
        defer a.free(res_path);
        try writeSafetensors(a, res_path, residuals.items);
        for (residuals.items) |r| stats.bytes_out += r.data.len;
    }

    // Write config.json with TFQ3 metadata
    {
        const src_cfg_path = try std.fs.path.join(a, &.{ src_dir, "config.json" });
        defer a.free(src_cfg_path);
        const cfg_raw = try st.mapFile(a, src_cfg_path);
        defer st.unmapFile(cfg_raw);
        const dst_cfg_path = try std.fs.path.join(a, &.{ dst_dir, "config.json" });
        defer a.free(dst_cfg_path);

        if (std.mem.indexOf(u8, cfg_raw, "\"quantization\"") == null) {
            if (std.mem.lastIndexOfScalar(u8, cfg_raw, '}')) |close_pos| {
                var new_cfg: std.ArrayList(u8) = .empty;
                defer new_cfg.deinit(a);
                try new_cfg.appendSlice(a, std.mem.trimEnd(u8, cfg_raw[0..close_pos], " \t\r\n"));
                const q_block = try std.fmt.allocPrint(a, ",\n  \"quantization\": {{\n    \"mode\": \"tfq3\",\n    \"bits\": {d}\n  }}\n}}\n", .{opts.bits});
                defer a.free(q_block);
                try new_cfg.appendSlice(a, q_block);
                try writeFileBytes(a, dst_cfg_path, new_cfg.items);
            } else {
                try writeFileBytes(a, dst_cfg_path, cfg_raw);
            }
        } else {
            try writeFileBytes(a, dst_cfg_path, cfg_raw);
        }
    }

    const aux_files = [_][]const u8{
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    };
    for (aux_files) |f| try copyFileIfExists(a, src_dir, dst_dir, f);

    stats.mean_snr_db = if (snr_cnt > 0) snr_sum / @as(f64, @floatFromInt(snr_cnt)) else 0.0;
    stats.elapsed_ms = nowMs() - t0;
    return stats;
}

fn collectTensor(
    a: std.mem.Allocator,
    raw_key: []const u8,
    t: st.Tensor,
    opts: Tfq3ConvertOptions,
    shift_qwen_norms: bool,
    tasks: *std.ArrayList(EncodeTask),
    residuals: *std.ArrayList(ResidualOut),
) !void {
    const norm_key = if (std.mem.startsWith(u8, raw_key, "model.language_model."))
        try std.fmt.allocPrint(a, "language_model.model.{s}", .{raw_key["model.language_model.".len..]})
    else
        try a.dupe(u8, raw_key);
    var keep_name = false;
    defer if (!keep_name) a.free(norm_key);
    if (shouldTfq3Quantize(norm_key, t, opts.quantize_head)) {
        const canon = tfq3.canonicalModule(norm_key);
        const canon_owned = try a.dupe(u8, canon);
        errdefer a.free(canon_owned);
        try tasks.append(a, .{ .raw_key = raw_key, .canon_name = canon_owned, .t = t, .bits = pickBits(canon_owned, opts) });
    } else {
        var shape = t.shape;
        if (std.mem.indexOf(u8, norm_key, "conv1d.weight") != null and t.rank == 3 and t.shape[2] != 1) {
            shape[1] = t.shape[2];
            shape[2] = t.shape[1];
        }
        if (shift_qwen_norms and isZeroCenteredQwenNorm(norm_key) and t.rank == 1) {
            const n = t.elemCount();
            const buf = try a.alloc(u8, n * 2);
            errdefer a.free(buf);
            const dst = @as([*]u16, @ptrCast(@alignCast(buf.ptr)))[0..n];
            for (0..n) |i| dst[i] = f32ToBf16(readElemF32(t, i) + 1.0);
            try residuals.append(a, .{ .name = norm_key, .dtype_str = "BF16", .shape = shape, .rank = t.rank, .data = buf });
        } else {
            const buf = try a.dupe(u8, t.bytes);
            errdefer a.free(buf);
            try residuals.append(a, .{ .name = norm_key, .dtype_str = dtypeName(t.dtype), .shape = shape, .rank = t.rank, .data = buf });
        }
        keep_name = true;
    }
}

fn collectOomCase(a: std.mem.Allocator, which: u8) !void {
    var tasks: std.ArrayList(EncodeTask) = .empty;
    defer {
        for (tasks.items) |tk| a.free(tk.canon_name);
        tasks.deinit(a);
    }
    var residuals: std.ArrayList(ResidualOut) = .empty;
    defer {
        for (residuals.items) |r| {
            a.free(r.name);
            a.free(r.data);
        }
        residuals.deinit(a);
    }
    const values: [128 * 128]u16 = @splat(0x3f80);
    const tensor_values: []const u16 = if (which == 0) values[0..] else values[0..4];
    const t = st.Tensor{
        .bytes = std.mem.sliceAsBytes(tensor_values),
        .dtype = .bf16,
        .shape = if (which == 0) .{ 128, 128, 0, 0, 0, 0 } else .{ 4, 0, 0, 0, 0, 0 },
        .rank = if (which == 0) 2 else 1,
    };
    const name = if (which == 0) "model.layers.0.self_attn.q_proj.weight" else "model.layers.0.input_layernorm.weight";
    const opts: Tfq3ConvertOptions = .{ .bits = 4, .profile = "", .head_bits = 0, .quantize_head = true };
    try collectTensor(a, name, t, opts, which == 2, &tasks, &residuals);
    if (which == 0) {
        try std.testing.expectEqual(@as(usize, 1), tasks.items.len);
        try std.testing.expectEqualStrings(name, tasks.items[0].raw_key);
        try std.testing.expectEqual(@as(usize, 0), residuals.items.len);
    } else {
        try std.testing.expectEqual(@as(usize, 1), residuals.items.len);
        try std.testing.expectEqualStrings(name, residuals.items[0].name);
        if (which == 1) {
            try std.testing.expectEqualSlices(u8, t.bytes, residuals.items[0].data);
        } else {
            const want = [_]u16{ 0x4000, 0x4000, 0x4000, 0x4000 };
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), residuals.items[0].data);
        }
    }
}

test "collected tensor ownership survives every allocation refusal" {
    for ([_]u8{ 0, 1, 2 }) |which| {
        try std.testing.checkAllAllocationFailures(std.testing.allocator, collectOomCase, .{which});
    }
}

test "TFQ convert bits: a head width with no encoder refuses before any work" {
    for ([_]usize{ 1, 2, 6, 8, 1 << 32 }) |hb| {
        try std.testing.expectError(error.UnsupportedQuantConfig, checkBits(.{ .bits = 4, .head_bits = hb }));
    }
    for ([_]usize{ 0, 3, 4, 5 }) |hb| try checkBits(.{ .bits = 3, .head_bits = hb });
    try std.testing.expectError(error.UnsupportedQuantConfig, checkBits(.{ .bits = 6, .head_bits = 4 }));
    try std.testing.expectEqual(@as(u32, 5), pickBits("lm_head", .{ .bits = 3, .head_bits = 5 }));
}
