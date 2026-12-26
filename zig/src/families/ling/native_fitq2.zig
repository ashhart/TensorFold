//! FITQ 2.0 (fq2p5 + plain8) manifest binding and zero-copy mmap MoE expert loader for Ling-3.3.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const st = @import("safetensors");
const config = @import("config.zig");
const types = @import("native_kernels_types.zig");

const Ref = types.Ref;

extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;

pub const max_slabs: usize = 8;
const max_manifest_bytes: usize = 256 << 20;

pub const MoeJob = extern struct {
    pair_offset: u32 = 0,
    count: u32 = 0,
    slabs_g_u_d: u32 = 0,
    codes_g_u_d: u32 = 0,
    unit_g: f32 = 0.0,
    unit_u: f32 = 0.0,
    unit_d: f32 = 0.0,
    rot_in_out: u32 = 0,
    gate_w_off: u64 = 0,
    gate_s_off: u64 = 0,
    gate_os_off: u64 = 0,
    up_w_off: u64 = 0,
    up_s_off: u64 = 0,
    up_os_off: u64 = 0,
    down_w_off: u64 = 0,
    down_s_off: u64 = 0,
    down_os_off: u64 = 0,
};

comptime {
    if (@sizeOf(MoeJob) != 104) @compileError("ling.native_fitq2.MoeJob size must be 104 bytes");
}

pub const LayerExperts = struct {
    bufs: [max_slabs]?mtl.Buffer = @splat(null),
    slab_count: u8 = 0,
    jobs_buf: mtl.Buffer,
    gu_sign_in: ?Ref = null,
    down_sign_in: ?Ref = null,
    rot_in: u16 = 128,
    gu_code_mask: u16 = 0,
    dn_code_mask: u16 = 0,

    pub fn guPureC7(self: LayerExperts) bool {
        return self.gu_code_mask == (@as(u16, 1) << 7);
    }

    pub fn dnPureC7(self: LayerExperts) bool {
        return self.dn_code_mask == (@as(u16, 1) << 7);
    }
};

pub const TensorLoc = struct {
    file_idx: u16,
    file_offset: u64,
    byte_len: u64,
};

const ShardFile = struct {
    path: [:0]const u8,
    size: u64 = 0,
    map: ?mtl.MappedFile = null,
    buf: ?mtl.Buffer = null,
};

const ManifestRec = struct {
    kind: enum(u8) { exact, @"packed", plain8, signs },
    code: u8 = 0,
    rot_in: u16 = 1,
    rot_out: u16 = 1,
    unit: f32 = 1.0,
    sign_in_name: ?[]const u8 = null,
    payload_st: []const u8 = "",
    s_row_st: []const u8 = "",
    out_signs_st: []const u8 = "",
    bits_st: []const u8 = "",
};

/// Admitted FITQ 2.0 codes for Ling-3.3 routed MoE: fq2p5 (code 7) and plain8 (code 15).
pub fn parseCodeName(name: []const u8) ?u8 {
    if (std.mem.eql(u8, name, "fq2p5")) return 7;
    if (std.mem.eql(u8, name, "plain8")) return 15;
    return null;
}

/// Exact payload byte size for supported FITQ 2.0 codes (fq2p5 2.5 bpw trellis or plain8 u8 [n, k]).
pub fn expectedPayloadBytes(code: u8, n: u32, k: u32) ?u64 {
    if (n == 0 or k == 0 or (n % 128) != 0 or (k % 128) != 0) return null;
    if (code == 15) return @as(u64, n) * k;
    if (code == 7) return (@as(u64, k) / 16) * (@as(u64, n) / 16) * 20 * 4;
    return null;
}

/// Overflow-checked tensor extent check against its backing safetensors shard size.
pub fn validTensorSpan(loc: TensorLoc, file_size: u64, want_bytes: u64) bool {
    if (loc.byte_len != want_bytes) return false;
    const end = std.math.add(u64, loc.file_offset, loc.byte_len) catch return false;
    return end <= file_size;
}

fn validRotIn(r: u16, k: u32) bool {
    return (r == 1 or r == 128 or r == 256 or r == 512) and (k % r) == 0;
}

fn validRotOut(r: u16) bool {
    return r == 1 or r == 128;
}

fn preadExactFd(fd: c_int, start_off: u64, dst: []u8) !void {
    if (builtin.os.tag == .windows) return error.UnsupportedOs;
    var done: usize = 0;
    while (done < dst.len) {
        const off = std.math.cast(i64, start_off + done) orelse return error.OutOfBounds;
        const n = pread(fd, dst.ptr + done, dst.len - done, off);
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        done += @intCast(n);
    }
}

fn raiseNofileLimit() void {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    var lim: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &lim) != 0) return;
    const want: @TypeOf(lim.cur) = @min(lim.max, 4096);
    if (lim.cur < want) {
        lim.cur = want;
        _ = std.c.setrlimit(.NOFILE, &lim);
    }
}

/// Zero-copy mmap store over FITQ 2.0 manifest and safetensors shards.
pub const Store = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayListUnmanaged(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(TensorLoc) = .empty,
    recs: std.StringHashMapUnmanaged(ManifestRec) = .empty,

    /// Open FITQ 2.0 store if `fitq_manifest.json` exists in `dir`; returns null otherwise.
    pub fn openIfPresent(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?*Store {
        const path = try std.fs.path.join(gpa, &.{ dir, "fitq_manifest.json" });
        defer gpa.free(path);
        const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_manifest_bytes)) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
        defer gpa.free(raw);

        raiseNofileLimit();
        const self = try gpa.create(Store);
        self.* = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer self.deinit();
        const a = self.arena.allocator();

        const raw_copy = try a.dupe(u8, raw);
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw_copy, .{}) catch return error.BadFitqManifest;
        if (parsed != .object) return error.BadFitqManifest;
        const fmt = parsed.object.get("format") orelse return error.BadFitqManifest;
        const ver = parsed.object.get("version") orelse return error.BadFitqManifest;
        if (fmt != .string or !std.mem.eql(u8, fmt.string, "FITQ") or ver != .integer or ver.integer != 2)
            return error.BadFitqManifest;

        const tensors = parsed.object.get("tensors") orelse return error.BadFitqManifest;
        if (tensors != .object) return error.BadFitqManifest;
        try self.recs.ensureTotalCapacity(a, @intCast(tensors.object.count()));

        for (tensors.object.keys(), tensors.object.values()) |tname, val| {
            if (val != .object) return error.BadFitqManifest;
            const obj = val.object;
            const kv = obj.get("kind") orelse return error.BadFitqManifest;
            if (kv != .string) return error.BadFitqManifest;
            const parts = obj.get("parts") orelse return error.BadFitqManifest;
            if (parts != .object) return error.BadFitqManifest;
            const po = parts.object;

            var rec: ManifestRec = .{ .kind = .exact };
            if (std.mem.eql(u8, kv.string, "exact")) {
                rec.kind = .exact;
            } else if (std.mem.eql(u8, kv.string, "signs")) {
                rec.kind = .signs;
                rec.bits_st = if (po.get("bits")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
            } else if (std.mem.eql(u8, kv.string, "packed") or std.mem.eql(u8, kv.string, "plain8")) {
                const is_p8 = std.mem.eql(u8, kv.string, "plain8");
                rec.kind = if (is_p8) .plain8 else .@"packed";
                if (is_p8) {
                    rec.code = 15;
                    rec.unit = 1.0;
                    rec.payload_st = if (po.get("u8")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                } else {
                    const cn = obj.get("code") orelse return error.BadFitqManifest;
                    if (cn != .string) return error.BadFitqManifest;
                    rec.code = parseCodeName(cn.string) orelse return error.UnsupportedFitqCode;
                    const uv = obj.get("unit") orelse return error.BadFitqManifest;
                    rec.unit = switch (uv) {
                        .float => |f| @floatCast(f),
                        .integer => |i| @floatFromInt(i),
                        else => return error.BadFitqManifest,
                    };
                    if (!std.math.isFinite(rec.unit) or rec.unit <= 0.0) return error.BadFitqManifest;
                    rec.payload_st = if (po.get("streams")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                }
                rec.s_row_st = if (po.get("s_row")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                if (po.get("out_signs")) |v| if (v == .string) {
                    rec.out_signs_st = v.string;
                };
                if (obj.get("rot_in")) |v| {
                    if (v != .integer or v.integer <= 0 or v.integer > 512) return error.BadFitqManifest;
                    rec.rot_in = @intCast(v.integer);
                }
                if (obj.get("rot_out")) |v| {
                    if (v != .integer or v.integer <= 0 or v.integer > 512) return error.BadFitqManifest;
                    rec.rot_out = @intCast(v.integer);
                }
                if (obj.get("sign_in")) |v| if (v == .string) {
                    rec.sign_in_name = v.string;
                };
            } else return error.BadFitqManifest;

            self.recs.putAssumeCapacity(tname, rec);
        }

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20))) |idx_bytes| {
            const idx_p = try std.json.parseFromSliceLeaky(std.json.Value, a, idx_bytes, .{});
            const wm = try st.index.weightMap(idx_p);
            var seen = std.StringHashMapUnmanaged(void).empty;
            for (wm.values()) |val| {
                const gop = try seen.getOrPut(a, val.string);
                if (!gop.found_existing) {
                    const full = try std.fs.path.joinZ(a, &.{ dir, val.string });
                    try self.addShard(a, full);
                }
            }
        } else |_| {
            const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            try self.addShard(a, single);
        }
        return self;
    }

    fn addShard(self: *Store, a: std.mem.Allocator, path: [:0]const u8) !void {
        if (builtin.os.tag == .windows) return error.UnsupportedOs;
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenShardFailed;
        defer _ = std.c.close(fd);

        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0) return error.StatFailed;
        const file_size: u64 = std.math.cast(u64, st_buf.size) orelse return error.BadSafetensors;
        if (file_size < 8) return error.BadSafetensors;

        var len_buf: [8]u8 = undefined;
        try preadExactFd(fd, 0, &len_buf);
        const hlen = try st.headerSize(std.mem.readInt(u64, &len_buf, .little), file_size);
        const hdr_bytes = try self.gpa.alloc(u8, hlen);
        defer self.gpa.free(hdr_bytes);
        try preadExactFd(fd, 8, hdr_bytes);

        const data_off: u64 = 8 + @as(u64, hlen);
        const data_len: usize = std.math.cast(usize, file_size - data_off) orelse return error.BadSafetensors;
        var header = try st.parseHeader(a, hdr_bytes, data_len);
        defer header.deinit(a);

        const fidx: u16 = std.math.cast(u16, self.files.items.len) orelse return error.TooManyShards;
        try self.files.append(a, .{ .path = path, .size = file_size });

        for (header.keys(), header.values()) |name, entry| {
            if (std.mem.startsWith(u8, name, "__fitq")) continue;
            const gop = try self.where.getOrPut(a, name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = .{
                .file_idx = fidx,
                .file_offset = data_off + @as(u64, entry.begin),
                .byte_len = @as(u64, entry.end - entry.begin),
            };
        }
    }

    fn ensureMapped(self: *Store, device: mtl.Device, file_idx: u16) !mtl.Buffer {
        if (file_idx >= self.files.items.len) return error.BadShardIndex;
        const f = &self.files.items[file_idx];
        if (f.buf) |b| return b;
        const map = try mtl.MappedFile.open(f.path.ptr);
        errdefer map.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, opts);
        f.map = map;
        f.buf = buf;
        return buf;
    }

    fn checkLoc(self: *const Store, name: []const u8, want_bytes: u64) !TensorLoc {
        const loc = self.where.get(name) orelse return error.MissingTensor;
        if (loc.file_idx >= self.files.items.len) return error.BadShardIndex;
        if (!validTensorSpan(loc, self.files.items[loc.file_idx].size, want_bytes)) return error.BadFitqTensorBounds;
        return loc;
    }

    fn lookupSignBits(self: *Store, device: mtl.Device, sign_name: []const u8, dim: u32) !Ref {
        const srec = self.recs.get(sign_name) orelse return error.MissingTensor;
        if (srec.kind != .signs) return error.BadFitqManifest;
        const want_bytes: u64 = (@as(u64, dim) + 31) / 32 * 4;
        const loc = try self.checkLoc(srec.bits_st, want_bytes);
        const buf = try self.ensureMapped(device, loc.file_idx);
        return .{ .buf = buf, .off = @intCast(loc.file_offset) };
    }

    fn findOrAddSlab(ids: *[max_slabs]u16, count: *usize, fidx: u16) !u8 {
        for (0..count.*) |i| if (ids[i] == fidx) return @intCast(i);
        if (count.* >= max_slabs) return error.TooManyLayerShards;
        const idx: u8 = @intCast(count.*);
        ids[count.*] = fidx;
        count.* += 1;
        return idx;
    }

    pub fn hasRoutedLayer(self: *const Store, layer: usize) bool {
        var nb: [192]u8 = undefined;
        const probe = std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.0.gate_proj.weight", .{layer}) catch return false;
        const rec = self.recs.get(probe) orelse return false;
        return rec.kind == .@"packed" or rec.kind == .plain8;
    }

    pub fn loadLayer(self: *Store, owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, c: *const config.Config, layer: usize) !LayerExperts {
        if (c.experts == 0 or c.experts > 512 or (c.hidden % 128) != 0 or (c.moe_inter % 128) != 0) return error.UnsupportedFitqExperts;
        const jobs_host = try gpa.alloc(MoeJob, c.experts);
        defer gpa.free(jobs_host);

        var shard_ids: [max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        var gu_sign_in: ?Ref = null;
        var down_sign_in: ?Ref = null;
        var gu_sign_name: ?[]const u8 = null;
        var dn_sign_name: ?[]const u8 = null;
        var layer_rot_in: u16 = 128;
        var gu_code_mask: u16 = 0;
        var dn_code_mask: u16 = 0;
        var nb: [224]u8 = undefined;

        for (0..c.experts) |e| {
            const gn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ layer, e });
            const grec = self.recs.get(gn) orelse return error.MissingTensor;
            const un = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ layer, e });
            const urec = self.recs.get(un) orelse return error.MissingTensor;
            const dn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ layer, e });
            const drec = self.recs.get(dn) orelse return error.MissingTensor;

            if ((grec.kind != .@"packed" and grec.kind != .plain8) or (urec.kind != .@"packed" and urec.kind != .plain8) or (drec.kind != .@"packed" and drec.kind != .plain8))
                return error.BadFitqManifest;
            if (!validRotIn(grec.rot_in, c.hidden) or urec.rot_in != grec.rot_in) return error.BadFitqManifest;
            if (!validRotOut(grec.rot_out) or urec.rot_out != grec.rot_out or drec.rot_out != grec.rot_out) return error.BadFitqManifest;
            if (drec.rot_in != 1 and drec.rot_in != 128) return error.BadFitqManifest;

            if (e == 0) {
                layer_rot_in = grec.rot_in;
                if (grec.rot_in > 1) {
                    gu_sign_name = grec.sign_in_name orelse return error.BadFitqManifest;
                    gu_sign_in = try self.lookupSignBits(device, gu_sign_name.?, c.hidden);
                }
                if (drec.rot_in > 1) {
                    dn_sign_name = drec.sign_in_name orelse return error.BadFitqManifest;
                    down_sign_in = try self.lookupSignBits(device, dn_sign_name.?, c.moe_inter);
                }
            } else {
                if (grec.rot_in != layer_rot_in) return error.BadFitqManifest;
                if (gu_sign_name) |want| {
                    if (!std.mem.eql(u8, grec.sign_in_name orelse "", want) or !std.mem.eql(u8, urec.sign_in_name orelse "", want)) return error.BadFitqManifest;
                }
                if (drec.rot_in > 1) {
                    const dsn = drec.sign_in_name orelse return error.BadFitqManifest;
                    if (dn_sign_name) |want| {
                        if (!std.mem.eql(u8, dsn, want)) return error.BadFitqManifest;
                    } else {
                        dn_sign_name = dsn;
                        down_sign_in = try self.lookupSignBits(device, dsn, c.moe_inter);
                    }
                }
            }

            const gw_want = expectedPayloadBytes(grec.code, c.moe_inter, c.hidden) orelse return error.UnsupportedFitqCode;
            const uw_want = expectedPayloadBytes(urec.code, c.moe_inter, c.hidden) orelse return error.UnsupportedFitqCode;
            const dw_want = expectedPayloadBytes(drec.code, c.hidden, c.moe_inter) orelse return error.UnsupportedFitqCode;
            const gu_s_want: u64 = @as(u64, c.moe_inter) * 4;
            const dn_s_want: u64 = @as(u64, c.hidden) * 4;
            const gu_os_want: u64 = (@as(u64, c.moe_inter) + 31) / 32 * 4;
            const dn_os_want: u64 = (@as(u64, c.hidden) + 31) / 32 * 4;

            const gw = try self.checkLoc(grec.payload_st, gw_want);
            const gs = try self.checkLoc(grec.s_row_st, gu_s_want);
            const gos = if (grec.rot_out > 1) try self.checkLoc(grec.out_signs_st, gu_os_want) else gw;
            const uw = try self.checkLoc(urec.payload_st, uw_want);
            const us = try self.checkLoc(urec.s_row_st, gu_s_want);
            const uos = if (urec.rot_out > 1) try self.checkLoc(urec.out_signs_st, gu_os_want) else uw;
            const dw = try self.checkLoc(drec.payload_st, dw_want);
            const ds = try self.checkLoc(drec.s_row_st, dn_s_want);
            const dos = if (drec.rot_out > 1) try self.checkLoc(drec.out_signs_st, dn_os_want) else dw;

            if (gw.file_idx != gs.file_idx or gw.file_idx != gos.file_idx) return error.CrossShardFitqRecord;
            if (uw.file_idx != us.file_idx or uw.file_idx != uos.file_idx) return error.CrossShardFitqRecord;
            if (dw.file_idx != ds.file_idx or dw.file_idx != dos.file_idx) return error.CrossShardFitqRecord;

            const sg = try findOrAddSlab(&shard_ids, &n_shards, gw.file_idx);
            const su = try findOrAddSlab(&shard_ids, &n_shards, uw.file_idx);
            const sd = try findOrAddSlab(&shard_ids, &n_shards, dw.file_idx);
            gu_code_mask |= @as(u16, 1) << @intCast(grec.code);
            gu_code_mask |= @as(u16, 1) << @intCast(urec.code);
            dn_code_mask |= @as(u16, 1) << @intCast(drec.code);

            jobs_host[e] = .{
                .slabs_g_u_d = @as(u32, sg) | (@as(u32, su) << 8) | (@as(u32, sd) << 16),
                .codes_g_u_d = @as(u32, grec.code) | (@as(u32, urec.code) << 8) | (@as(u32, drec.code) << 16),
                .unit_g = grec.unit,
                .unit_u = urec.unit,
                .unit_d = drec.unit,
                .rot_in_out = @as(u32, drec.rot_in) | (@as(u32, grec.rot_out) << 16),
                .gate_w_off = gw.file_offset,
                .gate_s_off = gs.file_offset,
                .gate_os_off = gos.file_offset,
                .up_w_off = uw.file_offset,
                .up_s_off = us.file_offset,
                .up_os_off = uos.file_offset,
                .down_w_off = dw.file_offset,
                .down_s_off = ds.file_offset,
                .down_os_off = dos.file_offset,
            };
        }

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const jbytes = @as(usize, c.experts) * @sizeOf(MoeJob);
        const jb = try device.buffer(@max(jbytes, 16), opts);
        errdefer jb.deinit();
        @memcpy(jb.contents()[0..jbytes], std.mem.sliceAsBytes(jobs_host));
        try owned.append(gpa, jb);

        var le: LayerExperts = .{
            .slab_count = @intCast(n_shards),
            .jobs_buf = jb,
            .gu_sign_in = gu_sign_in,
            .down_sign_in = down_sign_in,
            .rot_in = layer_rot_in,
            .gu_code_mask = gu_code_mask,
            .dn_code_mask = dn_code_mask,
        };
        for (0..n_shards) |i| le.bufs[i] = try self.ensureMapped(device, shard_ids[i]);
        return le;
    }

    pub fn buffers(self: *const Store, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        for (self.files.items) |f| if (f.buf) |b| try out.append(gpa, b);
    }

    pub fn deinit(self: *Store) void {
        for (self.files.items) |*f| {
            if (f.buf) |b| b.deinit();
            if (f.map) |m| m.deinit();
        }
        const gpa = self.gpa;
        self.arena.deinit();
        gpa.destroy(self);
    }
};

test "FITQ2 code admission, payload geometry, overflow-checked bounds, and pure-c7 masks" {
    const t = std.testing;
    try t.expectEqual(@as(?u8, 7), parseCodeName("fq2p5"));
    try t.expectEqual(@as(?u8, 15), parseCodeName("plain8"));
    try t.expectEqual(@as(?u8, null), parseCodeName("fq4"));
    try t.expectEqual(@as(?u8, null), parseCodeName("fq3"));
    try t.expectEqual(@as(?u8, null), parseCodeName(""));

    try t.expectEqual(@as(?u64, 256 * 80 * 80), expectedPayloadBytes(7, 1280, 4096));
    try t.expectEqual(@as(?u64, 1280 * 4096), expectedPayloadBytes(15, 1280, 4096));
    try t.expectEqual(@as(?u64, null), expectedPayloadBytes(8, 1280, 4096));
    try t.expectEqual(@as(?u64, null), expectedPayloadBytes(7, 1200, 4096));
    try t.expectEqual(@as(?u64, null), expectedPayloadBytes(15, 0, 4096));

    try t.expect(validTensorSpan(.{ .file_idx = 0, .file_offset = 64, .byte_len = 512 }, 576, 512));
    try t.expect(!validTensorSpan(.{ .file_idx = 0, .file_offset = 64, .byte_len = 512 }, 575, 512));
    try t.expect(!validTensorSpan(.{ .file_idx = 0, .file_offset = 64, .byte_len = 500 }, 1024, 512));
    try t.expect(!validTensorSpan(.{ .file_idx = 0, .file_offset = std.math.maxInt(u64) - 8, .byte_len = 16 }, std.math.maxInt(u64), 16));

    const pure = LayerExperts{ .jobs_buf = undefined, .gu_code_mask = @as(u16, 1) << 7, .dn_code_mask = @as(u16, 1) << 7 };
    try t.expect(pure.guPureC7() and pure.dnPureC7());
    const mixed = LayerExperts{ .jobs_buf = undefined, .gu_code_mask = (@as(u16, 1) << 7) | (@as(u16, 1) << 15), .dn_code_mask = @as(u16, 1) << 7 };
    try t.expect(!mixed.guPureC7() and mixed.dnPureC7());
}
