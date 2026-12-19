//! Day-0 checkpoint loading helpers: dtype conversion, MoE packing, RoPE tables, shard discovery.
const std = @import("std");
const mtl = @import("metal");
const st = @import("../safetensors.zig");
const admit = @import("day0_admit.zig");
const ty = @import("day0_model_types.zig");
const Allocator = std.mem.Allocator;

pub fn wantsF32(canon: []const u8) bool {
    return std.mem.endsWith(u8, canon, ".linear_attn.A_log") or std.mem.endsWith(u8, canon, ".linear_attn.dt_bias");
}

pub fn convertedBytes(canon: []const u8, e: st.Entry) usize {
    if (e.dtype == .u32) return e.end - e.begin;
    const elem_size = e.dtype.size();
    const numel = (e.end - e.begin) / elem_size;
    return numel * (if (wantsF32(canon)) @as(usize, 4) else @as(usize, 2));
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
    const round: u32 = 0x7FFF + ((u >> 16) & 1);
    return @truncate((u +% round) >> 16);
}

fn bf16ToF32(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

pub fn copyTensorData(dst: []u8, src: []const u8, src_dtype: st.DType, keep_f32: bool) void {
    if (src_dtype == .u32 or (src_dtype == .bf16 and !keep_f32) or (src_dtype == .f32 and keep_f32)) {
        @memcpy(dst, src);
        return;
    }
    if (keep_f32) {
        const count = dst.len / 4;
        if (src_dtype == .bf16) {
            for (0..count) |i| {
                const v = bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
                std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(v), .little);
            }
        } else if (src_dtype == .f16) {
            for (0..count) |i| {
                const h: f16 = @bitCast(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
                const v: f32 = @floatCast(h);
                std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(v), .little);
            }
        }
        return;
    }
    // Convert F16 or F32 -> BF16.
    const count = dst.len / 2;
    if (src_dtype == .f16) {
        for (0..count) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
            std.mem.writeInt(u16, dst[i * 2 ..][0..2], f32ToBf16(@floatCast(h)), .little);
        }
    } else if (src_dtype == .f32) {
        for (0..count) |i| {
            const f: f32 = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
            std.mem.writeInt(u16, dst[i * 2 ..][0..2], f32ToBf16(f), .little);
        }
    }
}

pub fn parsePerExpert(canon: []const u8) ?ty.PerExpertKey {
    if (!std.mem.startsWith(u8, canon, "layers.")) return null;
    const after_l = canon["layers.".len..];
    const dot1 = std.mem.indexOfScalar(u8, after_l, '.') orelse return null;
    const li = std.fmt.parseInt(usize, after_l[0..dot1], 10) catch return null;
    const rest = after_l[dot1 + 1 ..];
    const tail = if (std.mem.startsWith(u8, rest, "mlp.experts."))
        rest["mlp.experts.".len..]
    else if (std.mem.startsWith(u8, rest, "block_sparse_moe.experts."))
        rest["block_sparse_moe.experts.".len..]
    else
        return null;
    const dot2 = std.mem.indexOfScalar(u8, tail, '.') orelse return null;
    const ei = std.fmt.parseInt(usize, tail[0..dot2], 10) catch return null;
    const proj_part = tail[dot2 + 1 ..];
    const dot3 = std.mem.lastIndexOfScalar(u8, proj_part, '.') orelse return null;
    const proj = proj_part[0..dot3];
    const pstr = proj_part[dot3 + 1 ..];
    const kind: ty.ExpertKind = if (std.mem.eql(u8, proj, "gate_proj") or std.mem.eql(u8, proj, "w1"))
        .gate
    else if (std.mem.eql(u8, proj, "up_proj") or std.mem.eql(u8, proj, "w3"))
        .up
    else if (std.mem.eql(u8, proj, "down_proj") or std.mem.eql(u8, proj, "w2"))
        .down
    else
        return null;
    const part: ty.ExpertPart = if (std.mem.eql(u8, pstr, "weight"))
        .weight
    else if (std.mem.eql(u8, pstr, "scales"))
        .scales
    else if (std.mem.eql(u8, pstr, "biases"))
        .biases
    else
        return null;
    return .{ .layer = li, .expert = ei, .kind = kind, .part = part };
}

pub fn finalizeExpertSlot(slot: *const ty.ExpertSlotPack, experts: u32) !ty.LinearWeight {
    const wb = slot.w_buf orelse return error.MissingDay0Weight;
    if (slot.seen_w != experts) return error.MissingDay0Weight;
    if (!slot.is_quant) return .{ .bf16 = .{ .buf = wb, .off = 0 } };
    const sb = slot.s_buf orelse return error.MissingDay0Weight;
    const bb = slot.b_buf orelse return error.MissingDay0Weight;
    return .{ .quant = .{
        .w = .{ .buf = wb, .off = 0 },
        .scales = .{ .buf = sb, .off = 0 },
        .biases = .{ .buf = bb, .off = 0 },
        .bits = slot.bits,
        .group = slot.group,
    } };
}

pub fn sliceLinearRows(w: ty.LinearWeight, k_dim: u32, start_row: usize) ty.LinearWeight {
    return switch (w) {
        .bf16 => |ref| .{ .bf16 = .{ .buf = ref.buf, .off = ref.off + start_row * k_dim * 2 } },
        .quant => |q| blk: {
            const nw = (@as(usize, k_dim) * q.bits) / 32;
            const ng = @as(usize, k_dim) / q.group;
            break :blk .{ .quant = .{
                .w = .{ .buf = q.w.buf, .off = q.w.off + start_row * nw * 4 },
                .scales = .{ .buf = q.scales.buf, .off = q.scales.off + start_row * ng * 2 },
                .biases = .{ .buf = q.biases.buf, .off = q.biases.off + start_row * ng * 2 },
                .bits = q.bits,
                .group = q.group,
            } };
        },
    };
}

pub fn knownStandardNormModel(mtype: []const u8) bool {
    const names = [_][]const u8{ "llama", "mistral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "mixtral", "granite", "granitemoe", "phi3", "phi", "olmo2", "smollm3", "deepseek_v2", "deepseek_v3" };
    for (names) |n| if (std.mem.eql(u8, mtype, n)) return true;
    return false;
}

pub fn sampleLayerNormMean(layers: []const ty.LayerWeights, final_norm: ty.Ref, hidden: u32) f64 {
    var total_sum: f64 = 0.0;
    var total_n: f64 = 0.0;
    const idxs = [_]usize{ 0, layers.len / 2 };
    for (idxs) |li| {
        if (li >= layers.len) continue;
        const refs_to_check = [_]?ty.Ref{ layers[li].in_norm, layers[li].post_norm };
        for (refs_to_check) |opt_ref| {
            const r = opt_ref orelse continue;
            const raw = r.buf.contents()[r.off..];
            for (0..hidden) |i| total_sum += bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            total_n += @floatFromInt(hidden);
        }
    }
    if (total_n == 0.0) {
        const raw = final_norm.buf.contents()[final_norm.off..];
        for (0..hidden) |i| total_sum += bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        total_n = @floatFromInt(hidden);
    }
    return total_sum / total_n;
}

pub fn detectZeroCenteredNorm(layers: []const ty.LayerWeights, final_norm: ty.Ref, hidden: u32) bool {
    const sample_ref = if (layers.len > 1) layers[layers.len / 2].post_norm else final_norm;
    const raw = sample_ref.buf.contents()[sample_ref.off..];
    var sum: f64 = 0.0;
    var sum2: f64 = 0.0;
    const n: f64 = @floatFromInt(hidden);
    for (0..hidden) |i| {
        const v: f64 = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        sum += v;
        sum2 += v * v;
    }
    const mean = sum / n;
    const variance = @max(0.0, sum2 / n - mean * mean);
    return @abs(mean) < 0.35 and @sqrt(variance) < 0.5;
}

pub const RopeBuffers = struct {
    main: mtl.Buffer,
    local: ?mtl.Buffer,
    mscale: f32,
};

pub fn buildRopeBuffers(device: mtl.Device, ac: admit.Config, cfg: ty.Day0Config) !RopeBuffers {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const half_rot: usize = @max(1, cfg.rot_dim / 2);
    const bytes = @max(64, half_rot * 4);
    const main_buf = try device.buffer(bytes, opts);
    errdefer main_buf.deinit();
    const out = main_buf.slice(f32, half_rot);

    const theta: f64 = ac.rope_theta;
    const dim_f: f64 = @floatFromInt(cfg.rot_dim);
    const r = ac.rope;
    var mscale: f32 = 1.0;

    switch (r.kind) {
        .default => {
            for (0..half_rot) |d| {
                const df: f64 = @floatFromInt(d);
                out[d] = @floatCast(1.0 / std.math.pow(f64, theta, (2.0 * df) / dim_f));
            }
        },
        .linear => {
            const f: f64 = r.factor;
            for (0..half_rot) |d| {
                const df: f64 = @floatFromInt(d);
                out[d] = @floatCast(1.0 / (f * std.math.pow(f64, theta, (2.0 * df) / dim_f)));
            }
        },
        .llama3 => {
            const factor: f64 = r.factor;
            const lo_wl: f64 = @as(f64, r.orig_max_pos) / @as(f64, r.low_freq);
            const hi_wl: f64 = @as(f64, r.orig_max_pos) / @as(f64, r.high_freq);
            for (0..half_rot) |d| {
                const df: f64 = @floatFromInt(d);
                var inv = 1.0 / std.math.pow(f64, theta, (2.0 * df) / dim_f);
                const wl = (2.0 * std.math.pi) / inv;
                if (wl > lo_wl) {
                    inv /= factor;
                } else if (wl > hi_wl) {
                    const sm = (@as(f64, r.orig_max_pos) / wl - r.low_freq) / (r.high_freq - r.low_freq);
                    inv = (1.0 - sm) * (inv / factor) + sm * inv;
                }
                out[d] = @floatCast(inv);
            }
        },
        .yarn => {
            const factor: f64 = r.factor;
            const orig: f64 = r.orig_max_pos;
            const dimOf = struct {
                fn f(rot: f64, b: f64, max_pos: f64, d_dim: f64) f64 {
                    return d_dim * @log(max_pos / (rot * 2.0 * std.math.pi)) / (2.0 * @log(b));
                }
            }.f;
            const low = @max(@floor(dimOf(r.beta_fast, theta, orig, dim_f)), 0.0);
            var high = @min(@ceil(dimOf(r.beta_slow, theta, orig, dim_f)), dim_f - 1.0);
            if (low == high) high += 0.001;
            for (0..half_rot) |d| {
                const df: f64 = @floatFromInt(d);
                const pos_freq: f32 = @floatCast(std.math.pow(f64, theta, @as(f64, @as(f32, @floatCast(2.0 * df / dim_f)))));
                const extra: f32 = 1.0 / pos_freq;
                const inter: f32 = 1.0 / (@as(f32, @floatCast(factor)) * pos_freq);
                const ef: f32 = 1.0 - @as(f32, @floatCast(std.math.clamp((df - low) / (high - low), 0.0, 1.0)));
                out[d] = inter * (1.0 - ef) + extra * ef;
            }
            if (r.attention_factor > 0.0) {
                mscale = r.attention_factor;
            } else if (factor > 1.0) {
                const m1 = 0.1 * @as(f64, r.mscale) * @log(factor) + 1.0;
                const m2 = if (r.mscale_all_dim > 0.0) (0.1 * @as(f64, r.mscale_all_dim) * @log(factor) + 1.0) else 1.0;
                mscale = @floatCast(m1 / m2);
            }
        },
        .longrope => {
            const use_long = @as(f32, @floatFromInt(ac.max_pos)) > r.orig_max_pos;
            const factors = (if (use_long) r.long_factor else r.short_factor) orelse r.long_factor orelse r.short_factor.?;
            for (0..half_rot) |d| {
                const df: f64 = @floatFromInt(d);
                const base = 1.0 / std.math.pow(f64, theta, (2.0 * df) / dim_f);
                out[d] = @floatCast(base / @as(f64, factors[d]));
            }
            const scale_ratio = @as(f64, @floatFromInt(ac.max_pos)) / @as(f64, r.orig_max_pos);
            if (scale_ratio > 1.0) {
                mscale = @floatCast(@sqrt(1.0 + @log(scale_ratio) / @log(@as(f64, r.orig_max_pos))));
            }
        },
    }

    var local_buf: ?mtl.Buffer = null;
    if (r.local_rope_theta > 0.0) {
        const lb = try device.buffer(bytes, opts);
        errdefer lb.deinit();
        const lout = lb.slice(f32, half_rot);
        const ltheta: f64 = r.local_rope_theta;
        for (0..half_rot) |d| {
            const df: f64 = @floatFromInt(d);
            lout[d] = @floatCast(1.0 / std.math.pow(f64, ltheta, (2.0 * df) / dim_f));
        }
        local_buf = lb;
    }

    return .{ .main = main_buf, .local = local_buf, .mscale = mscale };
}

pub fn resolveLinear(refs: *const std.StringHashMapUnmanaged(ty.TensorInfo), base: []const u8, k_dim: u32, def_bits: u8, def_group: u16) ?ty.LinearWeight {
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    var b3: [192]u8 = undefined;
    const w_key = std.fmt.bufPrint(&b1, "{s}.weight", .{base}) catch return null;
    const w_info = refs.get(w_key) orelse return null;
    if (w_info.dtype == .bf16) return .{ .bf16 = w_info.ref };
    const s_key = std.fmt.bufPrint(&b2, "{s}.scales", .{base}) catch return null;
    const bi_key = std.fmt.bufPrint(&b3, "{s}.biases", .{base}) catch return null;
    const s_info = refs.get(s_key) orelse return null;
    const bi_info = refs.get(bi_key) orelse return null;
    const w_cols = if (w_info.rank >= 2) w_info.shape[w_info.rank - 1] else 0;
    const s_cols = if (s_info.rank >= 2) s_info.shape[s_info.rank - 1] else 0;
    const bits: u8 = if (k_dim > 0 and w_cols > 0) @intCast((w_cols * 32) / k_dim) else def_bits;
    const grp: u16 = if (k_dim > 0 and s_cols > 0) @intCast(k_dim / s_cols) else def_group;
    return .{ .quant = .{ .w = w_info.ref, .scales = s_info.ref, .biases = bi_info.ref, .bits = bits, .group = grp } };
}

pub fn getLayerLinear(refs: *const std.StringHashMapUnmanaged(ty.TensorInfo), buf: *[160]u8, i: usize, suffix: []const u8, k_dim: u32, bits: u8, group: u16) ?ty.LinearWeight {
    const base = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ i, suffix }) catch return null;
    return resolveLinear(refs, base, k_dim, bits, group);
}

pub fn getInfo(refs: *const std.StringHashMapUnmanaged(ty.TensorInfo), buf: *[160]u8, i: usize, suffix: []const u8) ?ty.TensorInfo {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ i, suffix }) catch return null;
    return refs.get(key);
}

pub fn getRef(refs: *const std.StringHashMapUnmanaged(ty.TensorInfo), buf: *[160]u8, i: usize, suffix: []const u8) ?ty.Ref {
    return if (getInfo(refs, buf, i, suffix)) |ti| ti.ref else null;
}

pub fn makeBankStrides(gw: ty.LinearWeight, uw: ty.LinearWeight, dw: ty.LinearWeight, hidden: u32, inter: u32) ty.MoeBank {
    const g_ws: u64 = switch (gw) {
        .bf16 => @as(u64, inter) * hidden,
        .quant => |q| @as(u64, inter) * ((@as(u64, hidden) * q.bits) / 32),
    };
    const g_sbs: u64 = switch (gw) {
        .bf16 => 0,
        .quant => |q| @as(u64, inter) * (hidden / q.group),
    };
    const d_ws: u64 = switch (dw) {
        .bf16 => @as(u64, hidden) * inter,
        .quant => |q| @as(u64, hidden) * ((@as(u64, inter) * q.bits) / 32),
    };
    const d_sbs: u64 = switch (dw) {
        .bf16 => 0,
        .quant => |q| @as(u64, hidden) * (inter / q.group),
    };
    return .{ .gate = gw, .up = uw, .down = dw, .gate_w_stride = g_ws, .gate_sb_stride = g_sbs, .down_w_stride = d_ws, .down_sb_stride = d_sbs };
}

fn sortPaths(paths: [][]u8) void {
    std.mem.sort([]u8, paths, {}, struct {
        fn less(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.less);
}

pub fn collectShards(gpa: Allocator, io: std.Io, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |p| gpa.free(p);
        out.deinit(gpa);
    }
    const idx_path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{dir});
    defer gpa.free(idx_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(16 * 1024 * 1024))) |raw| {
        defer gpa.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        const wm = try st.index.weightMap(parsed.value);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(gpa);
        for (wm.values()) |e| {
            const fname = e.string;
            if (seen.contains(fname)) continue;
            try seen.put(gpa, fname, {});
            try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, fname }));
        }
        const slice = try out.toOwnedSlice(gpa);
        sortPaths(slice);
        return slice;
    } else |err| if (err != error.FileNotFound) return err;

    const single = try std.fmt.allocPrint(gpa, "{s}/model.safetensors", .{dir});
    if (std.Io.Dir.cwd().openFile(io, single, .{})) |f| {
        f.close(io);
        try out.append(gpa, single);
        return out.toOwnedSlice(gpa);
    } else |_| gpa.free(single);

    // Fallback: auto-glob all *.safetensors in directory, sorted alphabetically.
    if (std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true })) |d_val| {
        var d = d_val;
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, entry.name }));
        }
    } else |_| {}

    const slice = try out.toOwnedSlice(gpa);
    sortPaths(slice);
    return slice;
}

test "day0 collectShards refuses shard path traversal and malformed index" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const bad = [_][]const u8{
        "{\"weight_map\":{\"w\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"w\":\"/etc/passwd\"}}",
        "[]",
        "{\"weight_map\":{\"w\":7}}",
    };
    for (bad) |idx| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        try std.testing.expectError(error.BadIndex, collectShards(a, io, dir));
    }
}
