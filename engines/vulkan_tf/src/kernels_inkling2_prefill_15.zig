//! Part 15 of 34 of kernels_inkling2_prefill.zig: checkSsaDominance to spirvValSupportsCoopMatKhr.
const spv = @import("spv.zig");
const buildInk2GemmWmma64x64F16Nt = @import("kernels_inkling2_prefill_10.zig").buildInk2GemmWmma64x64F16Nt;
const std = @import("kernels_inkling2_prefill_01.zig").std;

pub fn checkSsaDominance(c: anytype) !void {
    const words = c.words;
    const bound = c.bound;
    const type_kind = c.type_kind;
    const type_size = c.type_size;
    const type_bits = c.type_bits;
    const type_elem = c.type_elem;
    const type_vec_len = c.type_vec_len;
    const ptr_pointee = c.ptr_pointee;
    const ptr_sc = c.ptr_sc;
    const const_u32 = c.const_u32;
    const global_def = c.global_def;
    const id_type = c.id_type;
    const stats = c.stats;
    const pos = c.pos;
    const blk_starts = c.blk_starts;
    const blk_ends = c.blk_ends;
    const num_blks = c.num_blks;
    const visited = c.visited;
    const dom_words = c.dom_words;
    const dom = c.dom;
    const def_blk = c.def_blk;
    const def_pos = c.def_pos;
    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos.* = blk_starts.*.items[bi];
        const end_p = blk_ends.*.items[bi];
        while (pos.* < end_p) {
            const hdr = words[pos.*];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos.* .. pos.* + wc];

            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.branch, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.ret, spv.Op.variable => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                    const pty = id_type[inst[1]];
                    if (type_kind[pty] == .ptr_ty) {
                        const pe = ptr_pointee[pty];
                        if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                            if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                stats.*.wg_v4u32_store_count += 1;
                            } else if (type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                                stats.*.wg_f16_store_count += 1;
                            }
                        } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                            if (type_kind[pe] == .int_ty and type_bits[pe] == 32) {
                                stats.*.psb_u32_store_count += 1;
                            } else if (wc >= 5 and (inst[3] & 0x2) != 0) {
                                if (inst[4] == 16 and type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .float_ty and type_bits[type_elem[pe]] == 32) {
                                    stats.*.psb_v4f32_align16_stores += 1;
                                } else if (inst[4] == 8 and type_kind[pe] == .vec_ty and type_vec_len[pe] == 2 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                    stats.*.psb_v2u32_align8_stores += 1;
                                } else if (inst[4] == 2 and type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                                    stats.*.psb_f16_align2_stores += 1;
                                }
                            }
                        }
                    }
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                    const pty = id_type[inst[3]];
                    const rt = inst[1];
                    if (type_kind[pty] == .ptr_ty) {
                        if (ptr_sc[pty] == spv.StorageClass.workgroup) {
                            if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                                stats.*.wg_v4u32_load_count += 1;
                            }
                        } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer and wc >= 6 and (inst[4] & 0x2) != 0 and inst[5] == 16) {
                            if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                                stats.*.psb_v4f32_align16_loads += 1;
                            }
                        }
                    }
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = wc;
                },
                spv.Op.coop_mat_load_khr => {
                    first_op = 3;
                    last_op = @min(wc, 6);
                    const pty = id_type[inst[3]];
                    if (type_kind[pty] != .ptr_ty) return error.InvalidCoopMatLoadPtr;
                    const sc = ptr_sc[pty];
                    if (sc != spv.StorageClass.workgroup and sc != spv.StorageClass.storage_buffer and sc != spv.StorageClass.physical_storage_buffer) {
                        return error.InvalidCoopMatLoadStorageClass;
                    }
                    const pe = ptr_pointee[pty];
                    if (type_kind[pe] != .float_ty and type_kind[pe] != .int_ty and type_kind[pe] != .vec_ty) {
                        return error.InvalidCoopMatLoadPointee;
                    }
                    if (wc >= 6) {
                        const stride_val = const_u32[inst[5]];
                        if (stride_val > 0) {
                            const stride_bytes = @as(u64, stride_val) * type_size[pe];
                            if (stride_bytes < 32) return error.InvalidCoopMatLoadStride;
                            if (type_kind[pe] == .vec_ty and (stride_bytes & 15) != 0) return error.UnalignedCoopMatLoadStride;
                        }
                    }
                },
                spv.Op.coop_mat_store_khr => {
                    first_op = 1;
                    last_op = @min(wc, 5);
                    if (wc >= 5) {
                        const pty = id_type[inst[1]];
                        const pe = ptr_pointee[pty];
                        if (type_kind[pty] == .ptr_ty and ptr_sc[pty] == spv.StorageClass.workgroup and const_u32[inst[4]] == 4) {
                            if (type_kind[pe] == .vec_ty and type_vec_len[pe] == 4 and type_kind[type_elem[pe]] == .int_ty and type_bits[type_elem[pe]] == 32) {
                                stats.*.coop_store_v4_stride4 += 1;
                            }
                        }
                    }
                },
                spv.Op.coop_mat_mul_add_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                else => {
                    if (wc > 3) {
                        first_op = 3;
                        last_op = wc;
                    }
                },
            }

            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.IdOutOfBound;
                if (global_def[oid]) continue;
                const dblk = def_blk[oid];
                if (dblk < 0) return error.UndefinedOperand;
                const db: usize = @intCast(dblk);
                if (db == bi) {
                    if (def_pos[oid] >= pos.*) return error.UseBeforeDefInBlock;
                } else {
                    const is_dom = (dom[bi * dom_words + db / 64] & (@as(u64, 1) << @intCast(db & 63))) != 0;
                    if (!is_dom) return error.NonDominatingUse;
                }
            }
            pos.* += wc;
        }
    }
}

pub const c_io = struct {
    const FILE = anyopaque;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
    extern "c" fn fclose(stream: *FILE) c_int;
    extern "c" fn remove(path: [*:0]const u8) c_int;
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
    extern "c" fn system(command: [*:0]const u8) c_int;
};

pub fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
        "/opt/homebrew/share/android-commandlinetools/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

pub fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_prefill_{s}.spv", .{name}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }

    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;

    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}

pub fn spirvValSupportsCoopMatKhr(a: std.mem.Allocator, tool: []const u8) !bool {
    const words = try buildInk2GemmWmma64x64F16Nt(a);
    defer a.free(words);
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_prefill_probe_cm.spv", .{}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }
    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;
    const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env vulkan1.3 --scalar-block-layout {s} >/dev/null 2>&1", .{ tool, spv_path }, 0);
    defer a.free(cmd);
    return c_io.system(cmd.ptr) == 0;
}
