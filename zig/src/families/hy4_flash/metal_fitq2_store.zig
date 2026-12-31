//! Hy4-flash verified FITQ 2.0 container store and zero-copy Metal shard layout for routed experts.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const core = @import("core");
const st = core.safetensors;
const fitq = core.fitq;
const fitq2 = fitq.v2;

pub const max_slabs: usize = 8;
pub const max_experts: u32 = 512;

pub const Ref = struct { buffer: mtl.Buffer, offset: usize = 0 };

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
    if (@sizeOf(MoeJob) != 104) @compileError("hy4_flash.metal_fitq2_experts.MoeJob size must be 104 bytes");
}

pub const Weights = struct {
    bufs: [max_slabs]?mtl.Buffer = @splat(null),
    slab_count: u8 = 0,
    jobs_buf: mtl.Buffer,
    gu_sign_in: ?Ref = null,
    down_sign_in: ?Ref = null,
    rot_in_gu: u16 = 128,
    rot_in_dn: u16 = 128,
    rot_out: u16 = 128,
    experts: u32 = 0,
    width: u32 = 0,
    inner: u32 = 0,
    gu_code_mask: u16 = 0,
    dn_code_mask: u16 = 0,

    pub fn guPureCode(self: Weights, code: u4) bool {
        return self.gu_code_mask == (@as(u16, 1) << code);
    }

    pub fn dnPureCode(self: Weights, code: u4) bool {
        return self.dn_code_mask == (@as(u16, 1) << code);
    }
};

pub const TensorLoc = struct {
    file_idx: u16,
    file_offset: u64,
    byte_len: u64,
};

pub const ExpertSigns = struct {
    rot_in_gu: ?u16 = null,
    rot_in_dn: ?u16 = null,
    rot_out: ?u16 = null,
    gu_sign: ?[]const u8 = null,
    dn_sign: ?[]const u8 = null,
};

const fq2_words = [15]u32{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };

/// Map a verified FITQ 2.0 record to its Hy4 Metal MoE kernel code id (0..14 = fq0p5..fq6, 15 = plain8).
pub fn recordCode(r: *const fitq.Record) ?u8 {
    return switch (r.kind) {
        .plain8 => 15,
        .@"packed" => if (r.code2) |c| @backingInt(c) else null,
        else => null,
    };
}

/// Exact payload byte size for supported FITQ 2.0 codes (fq0p5..fq6 trellis or plain8 u8 [n, k]).
pub fn expectedPayloadBytes(code: u8, n: usize, k: usize) !u64 {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.BadHy4Fitq2Shape;
    if (code == 15) return std.math.mul(u64, @intCast(n), @intCast(k));
    if (code >= 15) return error.UnknownFitqCode;
    const tiles = try std.math.mul(u64, @intCast(k / 16), @intCast(n / 16));
    return std.math.mul(u64, tiles, @as(u64, fq2_words[code]) * 4);
}

/// Overflow-checked tensor extent and 4-byte alignment check against its backing safetensors shard size.
pub fn validTensorSpan(loc: TensorLoc, file_size: u64, want_bytes: u64) bool {
    if (loc.byte_len != want_bytes or (loc.file_offset % 4) != 0) return false;
    const end = std.math.add(u64, loc.file_offset, loc.byte_len) catch return false;
    return end <= file_size;
}

fn validRotInGu(r: u16, width: u32) bool {
    return (r == 1 or r == 128 or r == 256 or r == 512) and (width % r) == 0;
}

fn validRot128(r: u16) bool {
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
    width: u32,
) error{ BadFitqManifest, BadHy4Fitq2Shape }!struct { new_gu_sign: ?[]const u8, new_dn_sign: ?[]const u8 } {
    if (!validRotInGu(g_rot_in, width) or u_rot_in != g_rot_in) return error.BadHy4Fitq2Shape;
    if (!validRot128(g_rot_out) or u_rot_out != g_rot_out or d_rot_out != g_rot_out) return error.BadHy4Fitq2Shape;
    if (!validRot128(d_rot_in)) return error.BadHy4Fitq2Shape;

    if (state.rot_in_gu) |want| {
        if (g_rot_in != want or d_rot_in != state.rot_in_dn.? or g_rot_out != state.rot_out.?)
            return error.BadHy4Fitq2Shape;
    } else {
        state.rot_in_gu = g_rot_in;
        state.rot_in_dn = d_rot_in;
        state.rot_out = g_rot_out;
    }

    var new_gu_sign: ?[]const u8 = null;
    if (g_rot_in > 1) {
        const gsn = g_sign_in orelse return error.BadFitqManifest;
        const usn = u_sign_in orelse return error.BadFitqManifest;
        if (!std.mem.eql(u8, gsn, usn)) return error.BadHy4Fitq2Shape;
        if (state.gu_sign) |want| {
            if (!std.mem.eql(u8, gsn, want)) return error.BadHy4Fitq2Shape;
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
            if (!std.mem.eql(u8, dsn, want)) return error.BadHy4Fitq2Shape;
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
    const want: @TypeOf(lim.cur) = @min(lim.max, 4096);
    if (lim.cur < want) {
        lim.cur = want;
        _ = std.c.setrlimit(.NOFILE, &lim);
    }
}

/// Refuse any `model.safetensors.index.json` that names a shard outside verified `meta.shards`.
fn checkIndexShards(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, shards: []const fitq2.ShardMeta) !void {
    const idx_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
    defer gpa.free(idx_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer gpa.free(bytes);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes, .{}) catch return error.UnverifiedShard;
    const wm = st.index.weightMap(parsed) catch return error.UnverifiedShard;
    for (wm.values()) |val| {
        if (val != .string) return error.UnverifiedShard;
        var verified = false;
        for (shards) |sh| {
            if (std.mem.eql(u8, sh.file, val.string)) {
                verified = true;
                break;
            }
        }
        if (!verified) return error.UnverifiedShard;
    }
}

/// Verified FITQ 2.0 store backed by `core/fitq2.zig` and zero-copy Metal shard buffers.
pub const Store = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    container: fitq2.Container,
    bufs: []?mtl.Buffer,
    last_shard: usize = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Store {
        raiseNofileLimit();
        var why: fitq.Why = .{};
        var container = fitq2.open(gpa, io, dir, .{ .why = &why, .check_config = true, .verify_payload = true }) catch |err| {
            if (!builtin.is_test and why.text().len > 0) std.log.warn("hy4 fitq2: {s}/{s}: {s}", .{ dir, fitq2.manifest_filename, why.text() });
            return err;
        };
        errdefer container.close(io);

        try checkIndexShards(gpa, io, dir, container.head.shards);

        const bufs = try gpa.alloc(?mtl.Buffer, container.files.len);
        errdefer gpa.free(bufs);
        @memset(bufs, null);

        const self = try gpa.create(Store);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .container = container,
            .bufs = bufs,
        };
        return self;
    }

    pub fn locateSlice(self: *Store, slice: []const u8, want_bytes: u64) !TensorLoc {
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

    pub fn ensureMapped(self: *Store, device: mtl.Device, file_idx: u16) !mtl.Buffer {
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
        // Bind to verified in-memory shard bytes without re-opening any path (zero TOCTOU).
        const buf = try device.buffer(@max(mem.len, 16), opts);
        @memcpy(buf.contents()[0..mem.len], mem);
        self.bufs[file_idx] = buf;
        return buf;
    }

    fn lookupSignBits(self: *Store, device: mtl.Device, sign_name: []const u8, dim: u32) !Ref {
        const srec = self.container.record(sign_name) orelse return error.MissingTensor;
        if (srec.kind != .signs or srec.n != dim) return error.BadFitqManifest;
        const want_bytes: u64 = ((@as(u64, dim) + 31) / 32) * 4;
        const loc = try self.locateSlice(srec.parts.bits, want_bytes);
        const buf = try self.ensureMapped(device, loc.file_idx);
        return .{ .buffer = buf, .offset = @intCast(loc.file_offset) };
    }

    fn findOrAddSlab(ids: *[max_slabs]u16, count: *usize, fidx: u16) !u8 {
        for (0..count.*) |i| if (ids[i] == fidx) return @intCast(i);
        if (count.* >= max_slabs) return error.TooManyLayerShards;
        const idx: u8 = @intCast(count.*);
        ids[count.*] = fidx;
        count.* += 1;
        return idx;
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

    fn checkMatrixShape(r: *const fitq.Record, n: u32, k: u32) error{BadHy4Fitq2Shape}!void {
        if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.BadHy4Fitq2Shape;
    }

    pub fn loadLayer(
        self: *Store,
        owner: anytype,
        gpa: std.mem.Allocator,
        device: mtl.Device,
        layer: u32,
        experts: u32,
        width: u32,
        inner: u32,
    ) !Weights {
        if (experts == 0 or experts > max_experts or width == 0 or inner == 0 or width % 128 != 0 or inner % 128 != 0)
            return error.BadHy4Fitq2Shape;
        const jobs_host = try gpa.alloc(MoeJob, experts);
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

        for (0..experts) |e| {
            const gn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ layer, e });
            const grec = (try idx.lookup(gn, null)) orelse return error.MissingTensor;
            const un = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ layer, e });
            const urec = (try idx.lookup(un, null)) orelse return error.MissingTensor;
            const dn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ layer, e });
            const drec = (try idx.lookup(dn, null)) orelse return error.MissingTensor;

            try checkMatrixShape(grec, inner, width);
            try checkMatrixShape(urec, inner, width);
            try checkMatrixShape(drec, width, inner);

            const gcode = recordCode(grec) orelse return error.UnknownFitqCode;
            const ucode = recordCode(urec) orelse return error.UnknownFitqCode;
            const dcode = recordCode(drec) orelse return error.UnknownFitqCode;
            const gunit = try unitOf(grec);
            const uunit = try unitOf(urec);
            const dunit = try unitOf(drec);

            const g_ri = std.math.cast(u16, grec.rot_in) orelse return error.BadFitqManifest;
            const g_ro = std.math.cast(u16, grec.rot_out) orelse return error.BadFitqManifest;
            const u_ri = std.math.cast(u16, urec.rot_in) orelse return error.BadFitqManifest;
            const u_ro = std.math.cast(u16, urec.rot_out) orelse return error.BadFitqManifest;
            const d_ri = std.math.cast(u16, drec.rot_in) orelse return error.BadFitqManifest;
            const d_ro = std.math.cast(u16, drec.rot_out) orelse return error.BadFitqManifest;

            const new_s = try validateExpertSigns(&signs, g_ri, g_ro, grec.sign_in, u_ri, u_ro, urec.sign_in, d_ri, d_ro, drec.sign_in, width);
            if (new_s.new_gu_sign) |gsn| gu_sign_in = try self.lookupSignBits(device, gsn, width);
            if (new_s.new_dn_sign) |dsn| down_sign_in = try self.lookupSignBits(device, dsn, inner);

            const gw_want = try expectedPayloadBytes(gcode, inner, width);
            const uw_want = try expectedPayloadBytes(ucode, inner, width);
            const dw_want = try expectedPayloadBytes(dcode, width, inner);
            const gu_s_want: u64 = @as(u64, inner) * 4;
            const dn_s_want: u64 = @as(u64, width) * 4;
            const gu_os_want: u64 = ((@as(u64, inner) + 31) / 32) * 4;
            const dn_os_want: u64 = ((@as(u64, width) + 31) / 32) * 4;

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

        const jbytes = @as(usize, experts) * @sizeOf(MoeJob);
        const jb = try owner.alloc(@max(jbytes, 16));
        @memcpy(jb.contents()[0..jbytes], std.mem.sliceAsBytes(jobs_host));

        var out: Weights = .{
            .slab_count = @intCast(n_shards),
            .jobs_buf = jb,
            .gu_sign_in = gu_sign_in,
            .down_sign_in = down_sign_in,
            .rot_in_gu = signs.rot_in_gu orelse 128,
            .rot_in_dn = signs.rot_in_dn orelse 128,
            .rot_out = signs.rot_out orelse 128,
            .experts = experts,
            .width = width,
            .inner = inner,
            .gu_code_mask = gu_code_mask,
            .dn_code_mask = dn_code_mask,
        };
        for (0..n_shards) |i| out.bufs[i] = try self.ensureMapped(device, shard_ids[i]);
        return out;
    }

    pub fn deinit(self: *Store) void {
        for (self.bufs) |mb| if (mb) |b| b.deinit();
        self.container.close(self.io);
        const gpa = self.gpa;
        gpa.free(self.bufs);
        gpa.destroy(self);
    }
};
