//! Zero-copy SiOQ v0.9.3..v0.9.8 Metal dense linear engine (HI8/HI6/HI6_LUT64/HI4/HSQ4/SLAB_TRELLIS_I8).
const std = @import("std");
const cfg = @import("config.zig");
const idx_mod = @import("metal_sioq_hi_index.zig");
const aux_mod = @import("metal_sioq_hi_aux.zig");
const shaders = @import("metal_sioq_sources.zig");

pub const filename = idx_mod.filename;
pub const unified_shard0_filename = idx_mod.unified_shard0_filename;
pub const max_shards = idx_mod.max_shards;
pub const Entry = idx_mod.Entry;
pub const Index = idx_mod.Index;
pub const metal_source = shaders.hi_metal_source;
pub const v098_decode_metal_source = shaders.hi_v098_decode_metal_source;
pub const rotWideWidth = idx_mod.rotWideWidth;
pub const fillSplitMixSignsF32 = idx_mod.fillSplitMixSignsF32;
pub const isSupportedHiDesc = idx_mod.isSupportedHiDesc;
pub const shardPath = idx_mod.shardPath;
pub const hasUnifiedContainer = idx_mod.hasUnifiedContainer;
pub const discoverContainer = idx_mod.discoverContainer;
pub const hasContainer = idx_mod.hasContainer;
pub const tagMatrices = idx_mod.tagMatrices;

pub fn DenseHi(comptime M: type) type {
    const NaxDense = aux_mod.NaxDense(M);
    const V098Decode = aux_mod.V098Decode(M);
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        mappeds: []M.MappedFile,
        shard_bufs: []M.Buffer,
        is_unified: bool,
        signs_buf: M.Buffer,
        x_rot_buf: M.Buffer,
        x_rot_cap_elems: usize,
        entries: []Entry,
        lib: M.Library,
        rot_pipe: M.Pipeline,
        lin_pipe: M.Pipeline,
        nax: ?NaxDense = null,
        v098: ?V098Decode = null,
        nax_min_rows: u32 = 16,

        pub fn load(a: std.mem.Allocator, dir: []const u8, device: M.Device, max_rows: usize, max_k: usize, p: *cfg.Problem) !Self {
            const disc = discoverContainer(a, std.Io.Threaded.global_single_threaded.io(), dir) orelse return p.reject(filename);
            const tag_name = if (disc.is_unified) unified_shard0_filename else filename;
            const mappeds = try a.alloc(M.MappedFile, disc.shard_count);
            var mapped_count: usize = 0;
            errdefer {
                for (mappeds[0..mapped_count]) |mf| mf.deinit();
                a.free(mappeds);
            }

            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            var ver_major: u16 = 0;
            var ver_minor: u16 = 0;
            var tensor_count: u32 = 0;
            var table_off: u64 = 0;
            for (0..disc.shard_count) |si| {
                const sp = if (disc.is_unified)
                    shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(tag_name)
                else
                    std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename }) catch return p.reject(tag_name);
                const zpath = try a.allocSentinel(u8, sp.len, 0);
                defer a.free(zpath);
                @memcpy(zpath, sp);
                const mf = M.MappedFile.open(zpath) catch return p.reject(tag_name);
                mappeds[si] = mf;
                mapped_count += 1;
                if (mf.size < idx_mod.header_size) return p.reject(tag_name);
                const raw = mf.bytes[0..mf.size];
                if (!std.mem.eql(u8, raw[0..8], idx_mod.magic_bytes)) return p.reject(tag_name);
                const vmaj = idx_mod.readU16(raw, 8);
                const vmin = idx_mod.readU16(raw, 10);
                if (vmaj < 8 or vmaj > 9 or (vmaj == 9 and vmin > 8) or idx_mod.readU32(raw, 12) != idx_mod.header_size) return p.reject(tag_name);
                if (idx_mod.readU32(raw, 20) != @as(u32, @intCast(si)) or idx_mod.readU32(raw, 24) != disc.shard_count) return p.reject(tag_name);
                if (idx_mod.headerCrc32c(raw[0..idx_mod.header_size]) != idx_mod.readU32(raw, 68)) return p.reject(tag_name);
                if (si == 0) {
                    ver_major = vmaj;
                    ver_minor = vmin;
                    tensor_count = idx_mod.readU32(raw, 28);
                    table_off = idx_mod.readU64(raw, 40);
                    const table_bytes = std.math.mul(u64, tensor_count, idx_mod.desc_size) catch return p.reject(tag_name);
                    if (table_off + table_bytes > mf.size) return p.reject(tag_name);
                }
                _ = mf.touchResident(.{});
            }

            const raw0 = mappeds[0].bytes[0..mappeds[0].size];
            var list: std.ArrayList(Entry) = .empty;
            defer list.deinit(a);
            var sign_floats: usize = 128;
            var observed_max_k: usize = max_k;
            var observed_max_n: usize = 128;
            var needs_v098 = false;

            for (0..tensor_count) |i| {
                const desc = raw0[@intCast(table_off + i * idx_mod.desc_size)..][0..idx_mod.desc_size];
                const name = idx_mod.descName(desc);
                if (disc.is_unified and (idx_mod.isMoeBankName(name) or std.mem.startsWith(u8, name, "mtp."))) continue;
                const shard_idx = idx_mod.readU32(desc, 128);
                const tier = idx_mod.readU32(desc, 132);
                const act_mode = idx_mod.readU32(desc, 136);
                const rotation = idx_mod.readU32(desc, 140);
                const scale_mode = idx_mod.readU32(desc, 144);
                const state_bits = idx_mod.readU16(desc, 154);
                const rows = idx_mod.readU32(desc, 156);
                const cols = idx_mod.readU32(desc, 160);
                const data_off = idx_mod.readU64(desc, 172);
                const data_bytes = idx_mod.readU64(desc, 180);
                const scale_off = idx_mod.readU64(desc, 188);
                const scale_bytes = idx_mod.readU64(desc, 196);
                const aux_off = idx_mod.readU64(desc, 204);
                const aux_bytes = idx_mod.readU64(desc, 212);
                const seed_l = idx_mod.readU64(desc, 220);
                const seed_r = idx_mod.readU64(desc, 228);
                if (shard_idx >= disc.shard_count) return p.reject(name);
                if (!isSupportedHiDesc(ver_major, ver_minor, tier, scale_mode, rotation, cols)) continue;

                const sraw = mappeds[shard_idx].bytes[0..mappeds[shard_idx].size];
                if (data_off + data_bytes > sraw.len or scale_off + scale_bytes > sraw.len) return p.reject(name);
                if ((data_off & 15) != 0 or (scale_off & 15) != 0) return p.reject(name);
                if (tier == idx_mod.tier_hsq4) {
                    if (data_bytes < @as(u64, rows) * @as(u64, cols >> 1) or scale_bytes < @as(u64, rows) * 2 + @as(u64, rows) * @as(u64, cols >> 5)) return p.reject(name);
                    if (scale_mode == idx_mod.scale_hsq4_row_u4_g16) needs_v098 = true;
                }
                if (tier == idx_mod.tier_hi6 and scale_mode == idx_mod.scale_hi6_lut64_g128) {
                    if (data_bytes != @as(u64, rows) * @as(u64, cols >> 2) * 3 or scale_bytes != 64 + @as(u64, rows) * @as(u64, cols >> 7) * 2) return p.reject(name);
                    const sc_slice = sraw[@intCast(scale_off)..@intCast(scale_off + scale_bytes)];
                    for (sc_slice[0..64]) |b| if (b == 0x80) return p.reject(name);
                    if (!idx_mod.fp16BufFinite(sc_slice[64..])) return p.reject(name);
                    needs_v098 = true;
                }
                if (tier == idx_mod.tier_slab_trellis_i8) {
                    if (!idx_mod.validateSlabTrellisDesc(sraw, rows, cols, scale_mode, state_bits, data_bytes, scale_off, scale_bytes, aux_off, aux_bytes)) return p.reject(name);
                    needs_v098 = true;
                }
                var ent: Entry = .{
                    .data_off = @intCast(data_off),
                    .scale_off = @intCast(scale_off),
                    .rows = rows,
                    .cols = cols,
                    .tier = tier,
                    .scale_mode = scale_mode,
                    .rotation = rotation,
                    .rot_seed_right = seed_r,
                    .rot_seed_left = seed_l,
                    .shard_idx = shard_idx,
                    .aux_off = @intCast(aux_off),
                    .aux_bytes = @intCast(aux_bytes),
                    .state_bits = state_bits,
                    .tensor_flags = desc[240],
                    .act_mode = act_mode,
                };
                if (rotation != idx_mod.rot_none and seed_r != 0) {
                    ent.sign_off = sign_floats * @sizeOf(f32);
                    sign_floats += cols;
                }
                if (tier == idx_mod.tier_slab_trellis_i8 and rotation == idx_mod.rot_h128 and seed_l != 0) {
                    ent.sign_l_off = sign_floats * @sizeOf(f32);
                    sign_floats += rows;
                }
                observed_max_k = @max(observed_max_k, cols);
                observed_max_n = @max(observed_max_n, rows);
                try list.append(a, ent);
            }

            const entries = try list.toOwnedSlice(a);
            errdefer a.free(entries);
            const shard_bufs = try a.alloc(M.Buffer, disc.shard_count);
            var buf_count: usize = 0;
            errdefer {
                for (shard_bufs[0..buf_count]) |b| b.deinit();
                a.free(shard_bufs);
            }
            for (0..disc.shard_count) |si| {
                shard_bufs[si] = try device.bufferNoCopy(mappeds[si].bytes.ptr, mappeds[si].bytes.len, M.ResourceOptions.shared);
                buf_count += 1;
            }
            const signs_buf = try device.buffer(sign_floats * @sizeOf(f32), M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const signs_slice = signs_buf.slice(f32, sign_floats);
            @memset(signs_slice[0..128], 1.0);
            for (entries) |ent| {
                if (ent.rotation != idx_mod.rot_none and ent.rot_seed_right != 0) fillSplitMixSignsF32(ent.rot_seed_right, signs_slice[ent.sign_off / @sizeOf(f32) ..][0..ent.cols]);
                if (ent.tier == idx_mod.tier_slab_trellis_i8 and ent.rotation == idx_mod.rot_h128 and ent.rot_seed_left != 0) fillSplitMixSignsF32(ent.rot_seed_left, signs_slice[ent.sign_l_off / @sizeOf(f32) ..][0..ent.rows]);
            }

            const x_rot_elems = @max(@as(usize, 1), max_rows) * @max(@as(usize, 128), observed_max_k);
            const x_rot_buf = try device.buffer(x_rot_elems * @sizeOf(f32), M.ResourceOptions.private);
            errdefer x_rot_buf.deinit();
            const lib = try M.Library.fromSource(device, metal_source, .{ .math_mode = .safe, .language = M.CompileOptions.mlx().language, .math_functions = .precise });
            errdefer lib.deinit();
            const rot_pipe = try M.Pipeline.init(device, lib, "q4_hi_rot_x", false);
            errdefer rot_pipe.deinit();
            const lin_pipe = try M.Pipeline.init(device, lib, "q4_hi_linear_bf16", false);
            errdefer lin_pipe.deinit();
            const v098: ?V098Decode = if (needs_v098) try V098Decode.load(device, observed_max_k, observed_max_n) else null;
            errdefer if (v098) |*v| @constCast(v).deinit();
            const nax = NaxDense.load(device, x_rot_elems, max_rows);
            const nax_min = try @import("sys").environment.read(u32, "TF_QWEN4_SIOQ_NAX_MIN_ROWS", 16);
            return .{
                .a = a,
                .mappeds = mappeds,
                .shard_bufs = shard_bufs,
                .is_unified = disc.is_unified,
                .signs_buf = signs_buf,
                .x_rot_buf = x_rot_buf,
                .x_rot_cap_elems = x_rot_elems,
                .entries = entries,
                .lib = lib,
                .rot_pipe = rot_pipe,
                .lin_pipe = lin_pipe,
                .nax = nax,
                .v098 = v098,
                .nax_min_rows = nax_min,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.nax) |*n| n.deinit();
            if (self.v098) |*v| v.deinit();
            self.lin_pipe.deinit();
            self.rot_pipe.deinit();
            self.lib.deinit();
            self.x_rot_buf.deinit();
            self.signs_buf.deinit();
            for (self.shard_bufs) |b| b.deinit();
            self.a.free(self.shard_bufs);
            for (self.mappeds) |mf| mf.deinit();
            self.a.free(self.mappeds);
            self.a.free(self.entries);
            self.* = undefined;
        }

        pub fn canShareInput(self: *const Self, idx0: usize, idx1: usize) bool {
            if (idx0 >= self.entries.len or idx1 >= self.entries.len) return false;
            const e0 = self.entries[idx0];
            const e1 = self.entries[idx1];
            return e0.cols == e1.cols and e0.rotation == e1.rotation and e0.rot_seed_right == e1.rot_seed_right;
        }

        pub fn supportsNax(ent: Entry) bool {
            return ent.tier == idx_mod.tier_hi8 or ent.tier == idx_mod.tier_hi6 or ent.tier == idx_mod.tier_hsq4;
        }

        pub fn canUseV098Decode(self: *const Self, ent: Entry, rows: u32) bool {
            if (self.v098 == null or rows == 0 or rows > 8) return false;
            return (ent.tier == idx_mod.tier_hi6 and ent.scale_mode == idx_mod.scale_hi6_lut64_g128) or
                (ent.tier == idx_mod.tier_hsq4 and ent.scale_mode == idx_mod.scale_hsq4_row_u4_g16) or
                (ent.tier == idx_mod.tier_slab_trellis_i8);
        }

        fn encodeQuantI8(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, row_off: u32, cnt: u32, blk128: bool) !void {
            const v = self.v098.?;
            const rw: u32 = switch (ent.rotation) {
                idx_mod.rot_none => 1,
                idx_mod.rot_h128 => 128,
                idx_mod.rot_hwide => rotWideWidth(ent.cols),
                else => return error.Qwen4RoutedLayer,
            };
            const qa: idx_mod.V098QuantArgs = .{
                .M = cnt,
                .K = ent.cols,
                .rot_width = rw,
                .flags = (if (ent.rotation != idx_mod.rot_none and ent.rot_seed_right != 0) @as(u32, 1) else 0) | (if (blk128) @as(u32, 2) else 0),
            };
            enc.setPipeline(v.bf16_fwht_i8);
            enc.setBuffer(x.buffer, x.offset + @as(usize, row_off) * @as(usize, ent.cols) * 2, 0);
            enc.setBuffer(self.signs_buf, ent.sign_off, 1);
            enc.setBuffer(v.act_i8_buf, 0, 2);
            enc.setBuffer(v.act_sc_buf, 0, 3);
            enc.setBytes(std.mem.asBytes(&qa), 4);
            enc.dispatchGroups(.{ .width = cnt, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }

        fn encodeV098DecodeChunk(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, row_off: u32, cnt: u32, y: anytype, ldy: u32, col_off: u32) !void {
            const v = self.v098.?;
            const sbuf = self.shard_bufs[ent.shard_idx];
            const blk128 = (ent.tier == idx_mod.tier_hi6 and ent.scale_mode == idx_mod.scale_hi6_lut64_g128) or
                (ent.tier == idx_mod.tier_slab_trellis_i8 and ent.act_mode == 3);
            try self.encodeQuantI8(enc, ent, x, row_off, cnt, blk128);
            if (ent.tier == idx_mod.tier_slab_trellis_i8) {
                const sa: idx_mod.V098SlabDecodeArgs = .{
                    .M = cnt,
                    .N = ent.rows,
                    .K = ent.cols,
                    .state_bits = ent.state_bits,
                    .scale_mode = ent.scale_mode,
                    .act_mode = if (blk128) 1 else 0,
                    .flags = if ((ent.tensor_flags & idx_mod.tflag_row_contig_ring) != 0) 1 else 0,
                };
                enc.setPipeline(v.slab_dec);
                enc.setBuffer(v.act_i8_buf, 0, 0);
                enc.setBuffer(v.act_sc_buf, 0, 1);
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(sbuf, ent.aux_off, 4);
                enc.setBuffer(v.out_f32_buf, 0, 5);
                enc.setBytes(std.mem.asBytes(&sa), 6);
                enc.dispatchGroups(.{ .width = ent.rows / 32, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                const ga: idx_mod.V098GemmArgs = .{ .M = cnt, .N = ent.rows, .K = ent.cols };
                enc.setPipeline(if (ent.tier == idx_mod.tier_hi6) v.hi6_lut64_dec else v.hsq4_g16_dec);
                enc.setBuffer(v.act_i8_buf, 0, 0);
                enc.setBuffer(v.act_sc_buf, 0, 1);
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(v.out_f32_buf, 0, 4);
                enc.setBytes(std.mem.asBytes(&ga), 5);
                enc.dispatchGroups(.{ .width = (ent.rows + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.barrier();
            const ca: idx_mod.V098CastArgs = .{ .M = cnt, .N = ent.rows, .ldy = ldy, .col_off = col_off, .row_off = row_off };
            if (ent.tier == idx_mod.tier_slab_trellis_i8 and ent.rotation == idx_mod.rot_h128 and ent.rot_seed_left != 0) {
                enc.setPipeline(v.left_unrot_bf16);
                enc.setBuffer(v.out_f32_buf, 0, 0);
                enc.setBuffer(self.signs_buf, ent.sign_l_off, 1);
                enc.setBuffer(y.buffer, y.offset, 2);
                enc.setBytes(std.mem.asBytes(&ca), 3);
                enc.dispatchGroups(.{ .width = ent.rows / 128, .height = cnt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(v.f32_to_bf16);
                enc.setBuffer(v.out_f32_buf, 0, 0);
                enc.setBuffer(y.buffer, y.offset, 1);
                enc.setBytes(std.mem.asBytes(&ca), 2);
                enc.dispatchThreads(.{ .width = ent.rows, .height = cnt, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            }
            enc.barrier();
        }

        pub fn encodeRotate(self: *const Self, enc: M.ComputeEncoder, ent: Entry, x: anytype, use_nax: bool) !void {
            const rows: u32 = @intCast(x.rows);
            const rw: u32 = switch (ent.rotation) {
                idx_mod.rot_none => 1,
                idx_mod.rot_h128 => 128,
                idx_mod.rot_hwide => rotWideWidth(ent.cols),
                else => return error.Qwen4RoutedLayer,
            };
            const ra: idx_mod.RotArgs = .{ .rows = rows, .cols = ent.cols, .rot_width = rw, .has_signs = if (ent.rotation != idx_mod.rot_none and ent.rot_seed_right != 0) 1 else 0 };
            if (use_nax) {
                const nax = self.nax.?;
                enc.setPipeline(nax.rot_a8);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(self.signs_buf, ent.sign_off, 1);
                enc.setBuffer(nax.a_i8_buf, 0, 2);
                enc.setBuffer(nax.a_sc_buf, 0, 3);
                enc.setBytes(std.mem.asBytes(&ra), 4);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                const blocks_x: usize = if (rw <= 1) 1 else @as(usize, ent.cols / rw);
                enc.setPipeline(self.rot_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(self.signs_buf, ent.sign_off, 1);
                enc.setBuffer(self.x_rot_buf, 0, 2);
                enc.setBytes(std.mem.asBytes(&ra), 3);
                enc.dispatchGroups(.{ .width = blocks_x, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            enc.barrier();
        }

        pub fn encodeLinear(self: *const Self, enc: M.ComputeEncoder, ent: Entry, rows: u32, y: anytype, ldy: u32, col_off: u32, use_nax: bool) void {
            const sbuf = self.shard_bufs[ent.shard_idx];
            const la: idx_mod.LinearArgs = .{ .rows = rows, .n = ent.rows, .k = ent.cols, .tier = ent.tier, .scale_mode = ent.scale_mode, .ldy = ldy, .col_off = col_off };
            if (use_nax) {
                const nax = self.nax.?;
                const pipe = switch (ent.tier) {
                    idx_mod.tier_hi8 => nax.hi8,
                    idx_mod.tier_hi6 => nax.hi6,
                    idx_mod.tier_hsq4 => nax.hsq4,
                    else => unreachable,
                };
                const tile_m: u32 = if (ent.tier == idx_mod.tier_hsq4) 64 else 32;
                enc.setPipeline(pipe);
                enc.setBuffer(nax.a_i8_buf, 0, 0);
                enc.setBuffer(nax.a_sc_buf, 0, 1);
                enc.setBuffer(sbuf, ent.data_off, 2);
                enc.setBuffer(sbuf, ent.scale_off, 3);
                enc.setBuffer(y.buffer, y.offset, 4);
                enc.setBytes(std.mem.asBytes(&la), 5);
                enc.dispatchGroups(.{ .width = (ent.rows + 63) / 64, .height = (rows + tile_m - 1) / tile_m, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(self.lin_pipe);
                enc.setBuffer(self.x_rot_buf, 0, 0);
                enc.setBuffer(sbuf, ent.data_off, 1);
                enc.setBuffer(sbuf, ent.scale_off, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setBytes(std.mem.asBytes(&la), 4);
                enc.dispatchGroups(.{ .width = (ent.rows + 3) / 4, .height = (rows + 7) / 8, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        }

        pub fn project(self: *const Self, enc: M.ComputeEncoder, entry_index: usize, x: anytype, y: anytype) !void {
            if (entry_index >= self.entries.len) return error.Qwen4RoutedLayer;
            const ent = self.entries[entry_index];
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != ent.cols or @as(u32, @intCast(y.width)) != ent.rows) return error.Qwen4ProjectionShape;
            if (ent.tier == idx_mod.tier_slab_trellis_i8) {
                if (self.v098 == null) return error.Qwen4RoutedLayer;
                var r0: u32 = 0;
                while (r0 < rows) {
                    const cnt = @min(@as(u32, 8), rows - r0);
                    try self.encodeV098DecodeChunk(enc, ent, x, r0, cnt, y, ent.rows, 0);
                    r0 += cnt;
                }
                return;
            }
            if (self.canUseV098Decode(ent, rows)) return self.encodeV098DecodeChunk(enc, ent, x, 0, rows, y, ent.rows, 0);
            if (@as(usize, rows) * @as(usize, ent.cols) > self.x_rot_cap_elems) return error.Qwen4ProjectionShape;
            const use_nax = self.nax != null and rows >= self.nax_min_rows and supportsNax(ent);
            try self.encodeRotate(enc, ent, x, use_nax);
            self.encodeLinear(enc, ent, rows, y, ent.rows, 0, use_nax);
            enc.barrier();
        }

        /// Shared-input pair projection (e.g. gate+up): rotates X once and dispatches both projections.
        pub fn projectPair(self: *const Self, enc: M.ComputeEncoder, idx0: usize, idx1: usize, x: anytype, y0: anytype, y1: anytype) !bool {
            if (!self.canShareInput(idx0, idx1)) return false;
            const e0 = self.entries[idx0];
            const e1 = self.entries[idx1];
            if (e0.tier == idx_mod.tier_slab_trellis_i8 or e1.tier == idx_mod.tier_slab_trellis_i8) return false;
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != e0.cols or @as(u32, @intCast(y0.width)) != e0.rows or @as(u32, @intCast(y1.width)) != e1.rows) return false;
            if (@as(usize, rows) * @as(usize, e0.cols) > self.x_rot_cap_elems) return false;
            const use_nax = self.nax != null and rows >= self.nax_min_rows and supportsNax(e0) and supportsNax(e1);
            try self.encodeRotate(enc, e0, x, use_nax);
            self.encodeLinear(enc, e0, rows, y0, e0.rows, 0, use_nax);
            self.encodeLinear(enc, e1, rows, y1, e1.rows, 0, use_nax);
            enc.barrier();
            return true;
        }

        /// Shared-input packed projection (e.g. q/k/v): rotates X once, writes sibling columns into out.
        pub fn projectPacked(self: *const Self, enc: M.ComputeEncoder, ids: []const usize, x: anytype, out: anytype) !bool {
            if (ids.len == 0) return false;
            const e0 = if (ids[0] < self.entries.len) self.entries[ids[0]] else return false;
            const rows: u32 = @intCast(x.rows);
            if (rows == 0 or @as(u32, @intCast(x.width)) != e0.cols) return false;
            if (@as(usize, rows) * @as(usize, e0.cols) > self.x_rot_cap_elems) return false;
            var total_n: u32 = 0;
            var all_nax = self.nax != null and rows >= self.nax_min_rows;
            for (ids) |id| {
                if (id >= self.entries.len) return false;
                const e = self.entries[id];
                if (e.cols != e0.cols or e.tier == idx_mod.tier_slab_trellis_i8) return false;
                total_n += e.rows;
                if (!supportsNax(e)) all_nax = false;
            }
            if (out.rows != x.rows or @as(u32, @intCast(out.width)) != total_n) return false;
            var last_id: ?usize = null;
            var col_off: u32 = 0;
            for (ids) |id| {
                const e = self.entries[id];
                if (last_id == null or !self.canShareInput(last_id.?, id)) {
                    if (last_id != null) enc.barrier();
                    try self.encodeRotate(enc, e, x, all_nax);
                    last_id = id;
                }
                self.encodeLinear(enc, e, rows, out, total_n, col_off, all_nax);
                col_off += e.rows;
            }
            enc.barrier();
            return true;
        }
    };
}
