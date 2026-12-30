//! FITQ 2.0 (fq2p5 + plain8) verified manifest store and zero-copy mmap MoE expert loader for Ling-3.3.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const fitq = @import("safetensors").fitq;
const fitq2 = fitq.v2;
const config = @import("config.zig");
const types = @import("native_kernels_types.zig");

const Ref = types.Ref;

pub const max_slabs: usize = 8;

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

pub const ExpertSigns = struct {
    layer_rot_in: ?u16 = null,
    gu_sign: ?[]const u8 = null,
    dn_sign: ?[]const u8 = null,
};

/// Admitted FITQ 2.0 codes for Ling-3.3 routed MoE: fq2p5 (code 7) and plain8 (code 15).
pub fn parseCodeName(name: []const u8) ?u8 {
    if (std.mem.eql(u8, name, "fq2p5")) return 7;
    if (std.mem.eql(u8, name, "plain8")) return 15;
    return null;
}

/// Map a verified FITQ 2.0 record to its Ling Metal MoE kernel code id (7 = fq2p5, 15 = plain8).
pub fn recordCode(r: *const fitq.Record) ?u8 {
    return switch (r.kind) {
        .plain8 => 15,
        .@"packed" => if (r.code2) |c| if (c == .fq2p5) 7 else null else null,
        else => null,
    };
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

/// Validate per-expert rotation and sign_in consistency across gate, up, and down (including expert 0).
pub fn validateExpertSigns(
    state: *ExpertSigns,
    g_rot_in: u16,
    g_rot_out: u16,
    g_sign_in: ?[]const u8,
    u_rot_in: u16,
    u_rot_out: u16,
    u_sign_in: ?[]const u8,
    d_rot_in: u16,
    d_rot_out: u16,
    d_sign_in: ?[]const u8,
    hidden: u32,
) error{BadFitqManifest}!struct { new_gu_sign: ?[]const u8, new_dn_sign: ?[]const u8 } {
    if (!validRotIn(g_rot_in, hidden) or u_rot_in != g_rot_in) return error.BadFitqManifest;
    if (!validRotOut(g_rot_out) or u_rot_out != g_rot_out or d_rot_out != g_rot_out) return error.BadFitqManifest;
    if (d_rot_in != 1 and d_rot_in != 128) return error.BadFitqManifest;

    if (state.layer_rot_in) |want| {
        if (g_rot_in != want) return error.BadFitqManifest;
    } else {
        state.layer_rot_in = g_rot_in;
    }

    var new_gu_sign: ?[]const u8 = null;
    if (g_rot_in > 1) {
        const gsn = g_sign_in orelse return error.BadFitqManifest;
        const usn = u_sign_in orelse return error.BadFitqManifest;
        if (!std.mem.eql(u8, gsn, usn)) return error.BadFitqManifest;
        if (state.gu_sign) |want| {
            if (!std.mem.eql(u8, gsn, want)) return error.BadFitqManifest;
        } else {
            state.gu_sign = gsn;
            new_gu_sign = gsn;
        }
    } else if (g_sign_in != null or u_sign_in != null) {
        return error.BadFitqManifest;
    }

    var new_dn_sign: ?[]const u8 = null;
    if (d_rot_in > 1) {
        const dsn = d_sign_in orelse return error.BadFitqManifest;
        if (state.dn_sign) |want| {
            if (!std.mem.eql(u8, dsn, want)) return error.BadFitqManifest;
        } else {
            state.dn_sign = dsn;
            new_dn_sign = dsn;
        }
    } else if (d_sign_in != null) {
        return error.BadFitqManifest;
    }
    return .{ .new_gu_sign = new_gu_sign, .new_dn_sign = new_dn_sign };
}

fn raiseNofileLimit() void {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    var lim: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &lim) != 0) return;
    const prev = lim.cur;
    const want: @TypeOf(lim.cur) = @min(lim.max, 4096);
    if (prev < want) {
        lim.cur = want;
        if (std.c.setrlimit(.NOFILE, &lim) == 0) {
            std.log.info("ling fitq2: raised RLIMIT_NOFILE soft limit {d} -> {d}", .{ prev, lim.cur });
        } else {
            std.log.warn("ling fitq2: failed to raise RLIMIT_NOFILE soft limit from {d} to {d}", .{ prev, want });
        }
    }
}

/// Verified FITQ 2.0 store backed by `core/fitq2.zig` and zero-copy Metal shard buffers.
pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    container: fitq2.Container,
    bufs: []?mtl.Buffer,
    fallback_maps: []?mtl.MappedFile,
    last_shard: usize = 0,

    /// Open and cryptographically verify `fitq_manifest.json` + shards if present; returns null otherwise.
    pub fn openIfPresent(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?*Store {
        if (!try fitq2.isDir(io, dir)) return null;
        raiseNofileLimit();

        var why: fitq.Why = .{};
        var container = fitq2.open(gpa, io, dir, .{ .why = &why, .check_config = true, .verify_payload = true }) catch |err| {
            if (why.text().len > 0) std.log.warn("ling fitq2: {s}/{s}: {s}", .{ dir, fitq2.manifest_filename, why.text() });
            return err;
        };
        errdefer container.close(io);

        const n_files = container.files.len;
        const bufs = try gpa.alloc(?mtl.Buffer, n_files);
        errdefer gpa.free(bufs);
        @memset(bufs, null);
        const fallback_maps = try gpa.alloc(?mtl.MappedFile, n_files);
        errdefer gpa.free(fallback_maps);
        @memset(fallback_maps, null);

        const self = try gpa.create(Store);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .container = container,
            .bufs = bufs,
            .fallback_maps = fallback_maps,
        };
        return self;
    }

    fn locateSlice(self: *Store, slice: []const u8, want_bytes: u64) !TensorLoc {
        if (slice.len != want_bytes) return error.BadFitqTensorBounds;
        const addr = @intFromPtr(slice.ptr);
        const files = self.container.files;
        if (self.last_shard < files.len) {
            if (matchShard(files[self.last_shard].map.memory, self.last_shard, addr, want_bytes)) |loc| return loc;
        }
        for (files, 0..) |*f, si| {
            if (si == self.last_shard) continue;
            if (matchShard(f.map.memory, si, addr, want_bytes)) |loc| {
                self.last_shard = si;
                return loc;
            }
        }
        return error.BadFitqTensorBounds;
    }

    fn matchShard(mem: []const u8, si: usize, addr: usize, want_bytes: u64) ?TensorLoc {
        const base = @intFromPtr(mem.ptr);
        const end = base + mem.len;
        if (addr < base or addr > end or want_bytes > end - addr) return null;
        const loc: TensorLoc = .{
            .file_idx = std.math.cast(u16, si) orelse return null,
            .file_offset = @intCast(addr - base),
            .byte_len = want_bytes,
        };
        return if (validTensorSpan(loc, mem.len, want_bytes)) loc else null;
    }

    /// Page-rounded `bufferNoCopy` span over a verified shard mapping, or null if it cannot be reused directly.
    pub fn verifiedNoCopySpan(mem: []const u8, has_mmap: bool, page: usize) ?usize {
        if (mem.len == 0 or page == 0 or !std.math.isPowerOfTwo(page) or (@intFromPtr(mem.ptr) % page) != 0) return null;
        if ((mem.len % page) == 0) return mem.len;
        if (!has_mmap) return null;
        return (std.math.add(usize, mem.len, page - 1) catch return null) & ~(page - 1);
    }

    fn ensureMapped(self: *Store, device: mtl.Device, file_idx: u16) !mtl.Buffer {
        if (file_idx >= self.container.files.len) return error.BadShardIndex;
        if (self.bufs[file_idx]) |b| return b;
        const f = &self.container.files[file_idx];
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const page = std.heap.pageSize();
        const mem = f.map.memory;
        const has_mmap = f.snapshot == null and f.map.section != null;
        if (verifiedNoCopySpan(mem, has_mmap, page)) |span| {
            if (device.bufferNoCopy(@constCast(mem.ptr), span, opts)) |buf| {
                self.bufs[file_idx] = buf;
                return buf;
            } else |_| {}
        }
        const map = try mtl.MappedFile.open(f.path.ptr);
        errdefer map.deinit();
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, opts);
        self.fallback_maps[file_idx] = map;
        self.bufs[file_idx] = buf;
        return buf;
    }

    fn lookupSignBits(self: *Store, device: mtl.Device, sign_name: []const u8, dim: u32) !Ref {
        const srec = self.container.record(sign_name) orelse return error.MissingTensor;
        if (srec.kind != .signs or srec.n != dim) return error.BadFitqManifest;
        const want_bytes: u64 = (@as(u64, dim) + 31) / 32 * 4;
        const loc = try self.locateSlice(srec.parts.bits, want_bytes);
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
        const rec = self.container.record(probe) orelse return false;
        return rec.kind == .@"packed" or rec.kind == .plain8;
    }

    fn payloadOf(r: *const fitq.Record) []const u8 {
        return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
    }

    fn unitOf(r: *const fitq.Record) error{BadFitqManifest}!f32 {
        if (r.kind == .plain8) return 1.0;
        const u = r.unit32();
        if (!std.math.isFinite(u) or u <= 0.0) return error.BadFitqManifest;
        return u;
    }

    fn checkMatrixShape(r: *const fitq.Record, n: u32, k: u32) error{BadFitqManifest}!void {
        if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.BadFitqManifest;
    }

    pub fn loadLayer(self: *Store, owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, c: *const config.Config, layer: usize) !LayerExperts {
        if (c.experts == 0 or c.experts > 512 or (c.hidden % 128) != 0 or (c.moe_inter % 128) != 0) return error.UnsupportedFitqExperts;
        const jobs_host = try gpa.alloc(MoeJob, c.experts);
        defer gpa.free(jobs_host);

        var shard_ids: [max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        var gu_sign_in: ?Ref = null;
        var down_sign_in: ?Ref = null;
        var signs: ExpertSigns = .{};
        var gu_code_mask: u16 = 0;
        var dn_code_mask: u16 = 0;
        var nb: [224]u8 = undefined;
        const idx = self.container.index();

        for (0..c.experts) |e| {
            const gn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ layer, e });
            const grec = (try idx.lookup(gn, null)) orelse return error.MissingTensor;
            const un = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ layer, e });
            const urec = (try idx.lookup(un, null)) orelse return error.MissingTensor;
            const dn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ layer, e });
            const drec = (try idx.lookup(dn, null)) orelse return error.MissingTensor;

            try checkMatrixShape(grec, c.moe_inter, c.hidden);
            try checkMatrixShape(urec, c.moe_inter, c.hidden);
            try checkMatrixShape(drec, c.hidden, c.moe_inter);

            const gcode = recordCode(grec) orelse return error.UnsupportedFitqCode;
            const ucode = recordCode(urec) orelse return error.UnsupportedFitqCode;
            const dcode = recordCode(drec) orelse return error.UnsupportedFitqCode;
            const gunit = try unitOf(grec);
            const uunit = try unitOf(urec);
            const dunit = try unitOf(drec);

            const g_ri = std.math.cast(u16, grec.rot_in) orelse return error.BadFitqManifest;
            const g_ro = std.math.cast(u16, grec.rot_out) orelse return error.BadFitqManifest;
            const u_ri = std.math.cast(u16, urec.rot_in) orelse return error.BadFitqManifest;
            const u_ro = std.math.cast(u16, urec.rot_out) orelse return error.BadFitqManifest;
            const d_ri = std.math.cast(u16, drec.rot_in) orelse return error.BadFitqManifest;
            const d_ro = std.math.cast(u16, drec.rot_out) orelse return error.BadFitqManifest;

            const new_s = try validateExpertSigns(&signs, g_ri, g_ro, grec.sign_in, u_ri, u_ro, urec.sign_in, d_ri, d_ro, drec.sign_in, c.hidden);
            if (new_s.new_gu_sign) |gsn| gu_sign_in = try self.lookupSignBits(device, gsn, c.hidden);
            if (new_s.new_dn_sign) |dsn| down_sign_in = try self.lookupSignBits(device, dsn, c.moe_inter);

            const gw_want = expectedPayloadBytes(gcode, c.moe_inter, c.hidden) orelse return error.UnsupportedFitqCode;
            const uw_want = expectedPayloadBytes(ucode, c.moe_inter, c.hidden) orelse return error.UnsupportedFitqCode;
            const dw_want = expectedPayloadBytes(dcode, c.hidden, c.moe_inter) orelse return error.UnsupportedFitqCode;
            const gu_s_want: u64 = @as(u64, c.moe_inter) * 4;
            const dn_s_want: u64 = @as(u64, c.hidden) * 4;
            const gu_os_want: u64 = (@as(u64, c.moe_inter) + 31) / 32 * 4;
            const dn_os_want: u64 = (@as(u64, c.hidden) + 31) / 32 * 4;

            const gw = try self.locateSlice(payloadOf(grec), gw_want);
            const gs = try self.locateSlice(grec.parts.s_row, gu_s_want);
            const gos = if (g_ro > 1) try self.locateSlice(grec.parts.out_signs, gu_os_want) else gw;
            const uw = try self.locateSlice(payloadOf(urec), uw_want);
            const us = try self.locateSlice(urec.parts.s_row, gu_s_want);
            const uos = if (u_ro > 1) try self.locateSlice(urec.parts.out_signs, gu_os_want) else uw;
            const dw = try self.locateSlice(payloadOf(drec), dw_want);
            const ds = try self.locateSlice(drec.parts.s_row, dn_s_want);
            const dos = if (d_ro > 1) try self.locateSlice(drec.parts.out_signs, dn_os_want) else dw;

            if (gw.file_idx != gs.file_idx or gw.file_idx != gos.file_idx) return error.CrossShardFitqRecord;
            if (uw.file_idx != us.file_idx or uw.file_idx != uos.file_idx) return error.CrossShardFitqRecord;
            if (dw.file_idx != ds.file_idx or dw.file_idx != dos.file_idx) return error.CrossShardFitqRecord;

            const sg = try findOrAddSlab(&shard_ids, &n_shards, gw.file_idx);
            const su = try findOrAddSlab(&shard_ids, &n_shards, uw.file_idx);
            const sd = try findOrAddSlab(&shard_ids, &n_shards, dw.file_idx);
            gu_code_mask |= @as(u16, 1) << @intCast(gcode);
            gu_code_mask |= @as(u16, 1) << @intCast(ucode);
            dn_code_mask |= @as(u16, 1) << @intCast(dcode);

            jobs_host[e] = .{
                .slabs_g_u_d = @as(u32, sg) | (@as(u32, su) << 8) | (@as(u32, sd) << 16),
                .codes_g_u_d = @as(u32, gcode) | (@as(u32, ucode) << 8) | (@as(u32, dcode) << 16),
                .unit_g = gunit,
                .unit_u = uunit,
                .unit_d = dunit,
                .rot_in_out = @as(u32, d_ri) | (@as(u32, g_ro) << 16),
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

        var bufs: [max_slabs]?mtl.Buffer = @splat(null);
        for (0..n_shards) |i| bufs[i] = try self.ensureMapped(device, shard_ids[i]);
        const jbytes = @as(usize, c.experts) * @sizeOf(MoeJob);
        const jb = try device.buffer(@max(jbytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer jb.deinit();
        @memcpy(jb.contents()[0..jbytes], std.mem.sliceAsBytes(jobs_host));
        try owned.append(gpa, jb);
        return .{
            .bufs = bufs,
            .slab_count = @intCast(n_shards),
            .jobs_buf = jb,
            .gu_sign_in = gu_sign_in,
            .down_sign_in = down_sign_in,
            .rot_in = signs.layer_rot_in orelse 128,
            .gu_code_mask = gu_code_mask,
            .dn_code_mask = dn_code_mask,
        };
    }

    pub fn buffers(self: *const Store, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        for (self.bufs) |mb| if (mb) |b| try out.append(gpa, b);
    }

    pub fn deinit(self: *Store) void {
        for (self.bufs) |mb| if (mb) |b| b.deinit();
        for (self.fallback_maps) |mm| if (mm) |m| m.deinit();
        self.container.close(self.io);
        const gpa = self.gpa;
        gpa.free(self.bufs);
        gpa.free(self.fallback_maps);
        gpa.destroy(self);
    }
};

fn copyGoldenFixture(io: std.Io, gpa: std.mem.Allocator, dst: std.Io.Dir) !void {
    const src_dir = "zig/tests/fixtures/fitq2_golden/mixed16";
    for ([_][]const u8{ "config.json", "fitq_manifest.json", "model.safetensors" }) |name| {
        const src_path = try std.fs.path.join(gpa, &.{ src_dir, name });
        defer gpa.free(src_path);
        const data = try std.Io.Dir.cwd().readFileAlloc(io, src_path, gpa, .limited(1 << 20));
        defer gpa.free(data);
        try dst.writeFile(io, .{ .sub_path = name, .data = data });
    }
}

test "FITQ2 code admission, payload geometry, overflow-checked bounds, expert 0 signs, and pure-c7 masks" {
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

    // Expert 0 up_proj sign_in must match gate_proj sign_in, and rot_in=1 refuses stray sign_in.
    var bad0: ExpertSigns = .{};
    try t.expectError(error.BadFitqManifest, validateExpertSigns(&bad0, 128, 128, "s_gu_a", 128, 128, "s_gu_b", 128, 128, "s_dn", 4096));
    var miss0: ExpertSigns = .{};
    try t.expectError(error.BadFitqManifest, validateExpertSigns(&miss0, 128, 128, "s_gu_a", 128, 128, null, 128, 128, "s_dn", 4096));
    var ok_s: ExpertSigns = .{};
    const r0 = try validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_gu", 128, 128, "s_dn", 4096);
    try t.expectEqualStrings("s_gu", r0.new_gu_sign.?);
    try t.expectEqualStrings("s_dn", r0.new_dn_sign.?);
    const r1 = try validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_gu", 128, 128, "s_dn", 4096);
    try t.expect(r1.new_gu_sign == null and r1.new_dn_sign == null);
    try t.expectError(error.BadFitqManifest, validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_other", 128, 128, "s_dn", 4096));

    const pure = LayerExperts{ .jobs_buf = undefined, .gu_code_mask = @as(u16, 1) << 7, .dn_code_mask = @as(u16, 1) << 7 };
    try t.expect(pure.guPureC7() and pure.dnPureC7());
    const mixed = LayerExperts{ .jobs_buf = undefined, .gu_code_mask = (@as(u16, 1) << 7) | (@as(u16, 1) << 15), .dn_code_mask = @as(u16, 1) << 7 };
    try t.expect(!mixed.guPureC7() and mixed.dnPureC7());
}

test "FITQ2 Store verifies signed manifest, shard sha256, tile_order, and quantization_config.manifest" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;

    // Empty dir returns null; valid signed golden fixture opens cleanly via core/fitq2.zig.
    var empty = t.tmpDir(.{});
    defer empty.cleanup();
    const empty_dir = try empty.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(empty_dir);
    try t.expect((try Store.openIfPresent(gpa, io, empty_dir)) == null);

    const store = (try Store.openIfPresent(gpa, io, "zig/tests/fixtures/fitq2_golden/mixed16")) orelse return error.TestUnexpectedResult;
    defer store.deinit();
    try t.expect(store.container.files.len == 1);
    try t.expect(store.container.records().len > 0);

    // Tampered manifest signature is refused.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const raw = try tmp.dir.readFileAlloc(io, "fitq_manifest.json", gpa, .limited(1 << 20));
        defer gpa.free(raw);
        const at = std.mem.indexOf(u8, raw, "\"signature\":\"") orelse return error.TestUnexpectedResult;
        const p = at + "\"signature\":\"".len;
        raw[p] = if (raw[p] == 'a') 'b' else 'a';
        try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = raw });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.SignatureMismatch, Store.openIfPresent(gpa, io, d));
    }
    // Tampered shard payload byte is refused via shard sha256 verification.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const raw = try tmp.dir.readFileAlloc(io, "model.safetensors", gpa, .limited(1 << 20));
        defer gpa.free(raw);
        raw[raw.len - 1] ^= 0x01;
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.ShardHashMismatch, Store.openIfPresent(gpa, io, d));
    }
    // Missing quantization_config.manifest or non-fitq config.json is refused.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"fitq2_golden\",\"quantization_config\":{\"quant_method\":\"fp8\"}}" });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.BadQuantConfig, Store.openIfPresent(gpa, io, d));
    }
    // Non-input_major tile_order is refused.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const raw = try tmp.dir.readFileAlloc(io, "fitq_manifest.json", gpa, .limited(1 << 20));
        defer gpa.free(raw);
        const at = std.mem.lastIndexOf(u8, raw, "\"tile_order\":\"input_major\"") orelse return error.TestUnexpectedResult;
        const p = at + "\"tile_order\":\"".len;
        raw[p] = 'o';
        try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = raw });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.BadTileOrder, Store.openIfPresent(gpa, io, d));
    }
}

test "FITQ2 ensureMapped reuses non-page-multiple verified mmap without a second mapping" {
    const t = std.testing;
    const page: usize = 16384;
    const aligned: [*]const u8 = @ptrFromInt(page * 4);
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0..0], true, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(@as([*]const u8, @ptrFromInt(page * 4 + 8))[0..page], true, page));
    try t.expectEqual(@as(?usize, page), Store.verifiedNoCopySpan(aligned[0..page], false, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0 .. page + 77], false, page));
    try t.expectEqual(@as(?usize, page * 2), Store.verifiedNoCopySpan(aligned[0 .. page + 77], true, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0 .. std.math.maxInt(usize) - 7], true, page));
    if (comptime builtin.os.tag != .macos) return;
    const device = mtl.Device.init() catch return;
    defer device.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const total = std.heap.pageSize() + 77;
    const raw = try t.allocator.alloc(u8, total);
    defer t.allocator.free(raw);
    @memset(raw, 0x5A);
    std.mem.writeInt(u64, raw[0..8], 2, .little);
    @memcpy(raw[8..10], "{}");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "odd.safetensors", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(t.io, "odd.safetensors", t.allocator);
    defer t.allocator.free(path);
    const StFile = std.meta.Elem(@TypeOf(@as(fitq2.Container, undefined).files));
    var files = [_]StFile{try StFile.open(t.allocator, t.io, path)};
    defer files[0].close(t.io);
    var bufs = [_]?mtl.Buffer{null};
    var fallbacks = [_]?mtl.MappedFile{null};
    var store: Store = .{ .gpa = t.allocator, .io = t.io, .container = .{ .gpa = t.allocator, .files = &files, .head = undefined }, .bufs = &bufs, .fallback_maps = &fallbacks };
    const buf = try store.ensureMapped(device, 0);
    defer buf.deinit();
    try t.expect(fallbacks[0] == null and @intFromPtr(files[0].map.memory.ptr) == @intFromPtr(buf.contents()));
    try t.expectEqual(std.mem.alignForward(usize, total, std.heap.pageSize()), buf.length());
}
