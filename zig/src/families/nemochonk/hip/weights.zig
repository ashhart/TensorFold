//! Synchronous loading of the native consolidated checkpoint. Audit every tensor before asking HIP for memory.
const std = @import("std");
const hip = @import("hip");
const bf = @import("core").bf16_round;
const c = @import("config.zig");
const abi = @import("abi.zig");
const inv = @import("inventory.zig");
const shards = @import("shards.zig");
const A = std.mem.Allocator;
const Io = std.Io;
const Shards = shards.Shards;
const Table = [c.experts]abi.ExpertPtrs;
pub const stage_bytes = 64 << 20;
pub const slab_bytes = 512 << 20;

/// Registered mode is opt-in. It keeps whole read-only files resident on UMA, including unused bytes in those files.
pub const Mode = enum { staged, registered };
pub const Budget = struct {
    device: u64,
    registered: u64,
    stage: u64,

    pub fn peak(b: Budget) u64 {
        return b.device + b.registered + b.stage;
    }
};

const Audit = struct {
    s: *const Shards,
    roles: []?inv.Role,

    pub fn tensor(a: *Audit, key: []const u8, dtype: shards.DType, shape: []const u32, role: inv.Role) !u64 {
        const i = a.s.tensors.getIndex(key) orelse return error.MissingTensor;
        if (a.roles[i] != null) return error.DuplicateTensor;
        try a.s.tensors.values()[i].expect(dtype, shape);
        a.roles[i] = role;
        return 0;
    }

    pub fn factors(_: *Audit, _: []const u8, _: inv.Factor) ![3]f32 {
        return @splat(0);
    }

    pub fn table(_: *Audit, _: u32, _: *const Table) !u64 {
        return 0;
    }

    fn finish(a: Audit) !void {
        for (a.roles) |role| if (role == null) return error.UnexpectedTensor;
    }
};

pub const Job = struct {
    index: usize, // index into Shards.tensors, independent of file order
    shard: u32,
    offset: u64,
    bytes: usize,
    slab: usize = 0,
    dest: usize = 0,

    fn before(_: void, a: Job, b: Job) bool {
        return if (a.shard == b.shard) a.offset < b.offset else a.shard < b.shard;
    }
};

pub const Transfers = struct {
    jobs: []const Job,
    sizes: []const usize, // staged slab sizes; the two large vocab matrices each get their own slab
    payload: u64,
    staged_bytes: u64,
    mapped_bytes: u64,
    table_bytes: usize,

    fn plan(
        arena: A,
        tensors: []const shards.TensorLoc,
        roles: []const ?inv.Role,
        files: []const shards.File,
        mtp: bool,
    ) !Transfers {
        var list: std.ArrayList(Job) = .empty;
        try list.ensureTotalCapacity(arena, tensors.len);
        var payload: u64 = 0;
        for (tensors, roles, 0..) |t, role, i| {
            if (role != .target and !(mtp and role == .mtp)) continue;
            if (t.shard >= files.len or t.bytes == 0) return error.BadShardRange;
            const size = files[t.shard].size;
            if (t.offset > size or t.bytes > size - t.offset) return error.BadShardRange;
            list.appendAssumeCapacity(.{ .index = i, .shard = t.shard, .offset = t.offset, .bytes = t.bytes });
            payload = try std.math.add(u64, payload, t.bytes);
        }
        std.mem.sort(Job, list.items, {}, Job.before);
        var sizes: std.ArrayList(usize) = .empty;
        var mapped: u64 = 0;
        var last: ?u32 = null;
        for (list.items) |*j| {
            if (last != j.shard) {
                last = j.shard;
                mapped = try std.math.add(u64, mapped, files[j.shard].size);
            }
            const prev = sizes.getLastOrNull() orelse 0;
            const aligned = std.mem.alignForward(usize, @min(prev, slab_bytes), 256);
            if (prev == 0 or j.bytes > slab_bytes - aligned) {
                try sizes.append(arena, j.bytes);
            } else {
                j.dest = aligned;
                sizes.items[sizes.items.len - 1] = aligned + j.bytes;
            }
            j.slab = sizes.items.len - 1;
        }
        var staged: u64 = 0;
        for (sizes.items) |n| staged = try std.math.add(u64, staged, n);
        const tables = c.moe_count + @as(usize, @intFromBool(mtp));
        return .{
            .jobs = list.items,
            .sizes = sizes.items,
            .payload = payload,
            .staged_bytes = staged,
            .mapped_bytes = mapped,
            .table_bytes = tables * @sizeOf(Table),
        };
    }

    pub fn budget(t: Transfers, mode: Mode) Budget {
        return switch (mode) {
            .staged => .{ .device = t.table_bytes + t.staged_bytes, .registered = 0, .stage = stage_bytes },
            .registered => .{ .device = t.table_bytes, .registered = t.mapped_bytes, .stage = 0 },
        };
    }
};

/// Owns the index, open file descriptors and transfer lists. No HIP call is made by open or deinit.
pub const Plan = struct {
    cfg: c.Config,
    shards: Shards,
    transfers: Transfers,
    use_mtp: bool,

    pub fn open(a: A, io: Io, dir: []const u8, use_mtp: bool) !Plan {
        const cfg = try c.loadFromDir(a, io, dir);
        if (use_mtp and cfg.mtp == null) return error.MissingNemochonkMtp;
        var s = try Shards.open(a, io, dir);
        errdefer s.deinit();
        return fromShards(cfg, &s, use_mtp);
    }

    fn fromShards(cfg: c.Config, s: *Shards, mtp: bool) !Plan {
        const arena = s.arena.allocator();
        const roles = try arena.alloc(?inv.Role, s.tensors.count());
        @memset(roles, null);
        var audit: Audit = .{ .s = s, .roles = roles };
        _ = try inv.bind(&cfg, &audit);
        try audit.finish();
        const t = try Transfers.plan(arena, s.tensors.values(), roles, s.files.items, mtp);
        return .{ .cfg = cfg, .shards = s.*, .transfers = t, .use_mtp = mtp };
    }

    pub fn deinit(p: *Plan) void {
        p.shards.deinit();
        p.* = undefined;
    }

    /// The caller selects the HIP context. A completed load has no references to the plan's host metadata.
    pub fn load(p: *const Plan, a: A, r: *const hip.Runtime, mode: Mode) !Weights {
        // Never map an already shortened file. A registered checkpoint must remain immutable until release.
        for (p.shards.files.items) |f| if (try f.handle.length(p.shards.io) != f.size) return error.BadSafetensors;
        const addresses = try a.alloc(u64, p.shards.tensors.count());
        defer a.free(addresses);
        @memset(addresses, 0);
        var owner = try Weights.init(a, r, p, mode);
        errdefer owner.deinit();
        try owner.transfer(p, addresses);
        var src: Bind = .{ .plan = p, .addresses = addresses, .tables = owner.tables };
        var cfg = p.cfg;
        cfg.vision = null;
        if (!p.use_mtp) cfg.mtp = null;
        owner.model = try inv.bind(&cfg, &src);
        return owner;
    }
};

fn factorsFor(raw: [6]u8, which: inv.Factor, max_forget: f32) [3]f32 {
    var out: [3]f32 = undefined;
    for (&out, 0..) |*x, i| {
        const v = bf.value(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        x.* = bf.round32(switch (which) {
            .read => 1.0 / (1.0 + @exp(-v)),
            .write => 2.0 / (1.0 + @exp(-v)),
            .retention => 1.0 - max_forget / (1.0 + @exp(v)),
        });
    }
    return out;
}

// Raw consolidated payloads can start two bytes into a vector. Publish only aligned device addresses.
fn checkExpert(x: abi.ExpertPtrs) !void {
    inline for (@typeInfo(abi.ExpertPtrs).@"struct".field_names) |name| {
        const addr = @field(x, name);
        if (addr == 0 or addr % 16 != 0) return error.MisalignedTensor;
    }
}

const Bind = struct {
    plan: *const Plan,
    addresses: []const u64,
    tables: hip.DeviceBuffer,

    pub fn tensor(b: *Bind, key: []const u8, _: shards.DType, _: []const u32, role: inv.Role) !u64 {
        if (role == .training) return 0;
        const i = b.plan.shards.tensors.getIndex(key) orelse return error.MissingTensor;
        if (b.addresses[i] == 0) return error.UnboundTensor;
        return b.addresses[i];
    }

    pub fn factors(b: *Bind, key: []const u8, which: inv.Factor) ![3]f32 {
        const s = &b.plan.shards;
        var raw: [6]u8 = undefined;
        try s.read(try s.get(key, .bf16, &.{3}), 0, &raw);
        return factorsFor(raw, which, b.plan.cfg.max_forget);
    }

    pub fn table(b: *Bind, i: u32, entries: *const Table) !u64 {
        for (entries) |entry| try checkExpert(entry);
        const at = @as(usize, i) * @sizeOf(Table);
        try b.tables.upload(at, std.mem.asBytes(entries));
        return b.tables.address(at);
    }
};

const Mapping = struct {
    map: Io.File.MemoryMap,
    reg: ?hip.RegisteredHost = null,

    fn address(m: Mapping, j: Job) !u64 {
        const bytes = m.map.memory;
        if (j.offset > bytes.len or j.bytes > bytes.len - j.offset) return error.BadShardRange;
        return m.reg.?.deviceAddress(bytes[j.offset..][0..j.bytes]) orelse error.BadShardRange;
    }
};

/// Bounded, synchronous read and upload. The same stage is reused even for a tensor larger than the window.
fn upload(buf: hip.DeviceBuffer, dest: usize, file: shards.File, io: Io, off: u64, n: usize, stage: []u8) !void {
    if (stage.len == 0 or off > file.size or n > file.size - off or dest > buf.len or n > buf.len - dest)
        return error.BadShardRange;
    var at: usize = 0;
    while (at < n) {
        const part = stage[0..@min(stage.len, n - at)];
        try file.read(io, off + at, part);
        try buf.upload(dest + at, part);
        at += part.len;
    }
}

pub const Weights = struct {
    a: A,
    io: Io,
    mode: Mode,
    model: inv.Model = undefined,
    tables: hip.DeviceBuffer,
    slabs: []hip.DeviceBuffer = &.{},
    allocated: usize = 0,
    maps: []?Mapping = &.{},
    stage_pinned: bool = false,

    fn init(a: A, r: *const hip.Runtime, p: *const Plan, mode: Mode) !Weights {
        var w: Weights = .{
            .a = a,
            .io = p.shards.io,
            .mode = mode,
            .tables = try hip.DeviceBuffer.alloc(r, p.transfers.table_bytes),
        };
        errdefer w.deinit();
        switch (mode) {
            .staged => {
                w.slabs = try a.alloc(hip.DeviceBuffer, p.transfers.sizes.len);
                for (p.transfers.sizes) |size| {
                    w.slabs[w.allocated] = try hip.DeviceBuffer.alloc(r, size);
                    w.allocated += 1;
                }
            },
            .registered => {
                w.maps = try a.alloc(?Mapping, p.shards.files.items.len);
                @memset(w.maps, null);
            },
        }
        return w;
    }

    fn transfer(w: *Weights, p: *const Plan, addresses: []u64) !void {
        const r = w.tables.r;
        const files = p.shards.files.items;
        const jobs = p.transfers.jobs;
        if (w.mode == .registered) {
            for (jobs) |j| {
                const m = &w.maps[j.shard];
                if (m.* == null) {
                    const f = files[j.shard];
                    m.* = .{
                        .map = try f.handle.createMemoryMap(w.io, .{
                            .len = std.math.cast(usize, f.size) orelse return error.BadShardRange,
                            .protection = .{ .read = true, .write = false },
                            .undefined_contents = true, // do not read a whole shard into a non-mapped fallback
                            .populate = false,
                        }),
                    };
                    if (m.*.?.map.section == null) return error.FileMappingUnavailable;
                    try m.*.?.map.read(w.io);
                    m.*.?.reg = try hip.RegisteredHost.register(r, m.*.?.map.memory, true);
                    try hip.mapped_host.probeRegistered(m.*.?.reg.?);
                }
                const addr = try m.*.?.address(j);
                if (addr % p.shards.tensors.values()[j.index].dtype.size() != 0) return error.MisalignedTensor;
                addresses[j.index] = addr;
            }
            return;
        }

        // HostStage prefers pinned memory and otherwise provides a bounded 64-byte aligned pageable buffer.
        var stage = try hip.HostStage.alloc(w.a, r, stage_bytes);
        defer stage.deinit(w.a);
        w.stage_pinned = stage.isPinned();
        var i: usize = 0;
        while (i < jobs.len) {
            const j = jobs[i];
            const buf = w.slabs[j.slab];
            var n: usize = 0;
            // Group adjacent packed weights and scales. Never include a file gap or device padding in a copy.
            while (i < jobs.len) : (i += 1) {
                const next = jobs[i];
                if (next.shard != j.shard or next.slab != j.slab or next.offset != j.offset + n or
                    next.dest != j.dest + n) break;
                addresses[next.index] = try buf.address(next.dest);
                if (addresses[next.index] % 16 != 0) return error.MisalignedTensor;
                n += next.bytes;
            }
            try upload(buf, j.dest, files[j.shard], w.io, j.offset, n, stage.bytes);
        }
    }

    /// Call after all consuming streams finish. A failed unregister leaves the file mapped for a checked retry.
    pub fn deinitChecked(w: *Weights) !void {
        var failure: ?hip.Error = null;
        for (w.maps) |*entry| {
            if (entry.*) |*m| {
                if (m.reg) |*r| r.freeChecked() catch |err| {
                    failure = err;
                    continue;
                };
                m.map.destroy(w.io);
                entry.* = null;
            }
        }
        for (w.slabs[0..w.allocated]) |*b| b.freeChecked() catch |err| {
            failure = err;
        };
        w.tables.freeChecked() catch |err| {
            failure = err;
        };
        if (failure) |err| return err;
        w.a.free(w.slabs);
        w.a.free(w.maps);
        w.* = undefined;
    }

    pub fn deinit(w: *Weights) void {
        w.deinitChecked() catch |err| std.log.err("NemoChonk weight release failed: {s}", .{@errorName(err)});
    }
};

test "audit refuses absent, duplicate, unexpected and mistyped tensors before device allocation" {
    const a = std.testing.allocator;
    var s: Shards = .{ .io = std.testing.io, .arena = .init(a) };
    defer s.deinit();
    try s.tensors.put(s.arena.allocator(), "a", .{ .shard = 0, .offset = 80, .rank = 1, .bytes = 1 });
    var roles: [1]?inv.Role = .{null};
    var audit: Audit = .{ .s = &s, .roles = &roles };
    try std.testing.expectError(error.MissingTensor, audit.tensor("none", .u8, &.{1}, .target));
    try std.testing.expectError(error.TensorShape, audit.tensor("a", .bf16, &.{1}, .target));
    try std.testing.expectError(error.UnexpectedTensor, audit.finish());
    _ = try audit.tensor("a", .u8, &.{1}, .target);
    try std.testing.expectError(error.DuplicateTensor, audit.tensor("a", .u8, &.{1}, .target));
    try audit.finish();
    const cfg = try c.testConfig();
    try std.testing.expectError(error.MissingTensor, Plan.fromShards(cfg, &s, false));
}

test "load plans sort large offsets, skip sidecars, size registered files and split staged slabs" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const tensors = [_]shards.TensorLoc{
        .{ .shard = 1, .offset = 1 << 35, .bytes = 6 },
        .{ .shard = 0, .offset = 128, .bytes = 1536 << 20 },
        .{ .shard = 1, .offset = 384, .bytes = 128 },
        .{ .shard = 0, .offset = 24, .bytes = 16 },
        .{ .shard = 2, .offset = 24, .bytes = 200 },
        .{ .shard = 1, .offset = 256, .bytes = 128 },
    };
    const roles = [_]?inv.Role{ .target, .target, .mtp, .training, .vision, .target };
    const files = [_]shards.File{
        .{ .size = 2 << 30, .handle = undefined },
        .{ .size = 1 << 36, .handle = undefined },
        .{ .size = 224, .handle = undefined },
    };
    for ([_]bool{ false, true }) |mtp| {
        const p = try Transfers.plan(arena.allocator(), &tensors, &roles, &files, mtp);
        const extra: usize = @intFromBool(mtp);
        try std.testing.expectEqual(3 + extra, p.jobs.len);
        try std.testing.expectEqual(1, p.jobs[0].index);
        try std.testing.expectEqual(5, p.jobs[1].index);
        try std.testing.expectEqual(1 << 35, p.jobs[p.jobs.len - 1].offset);
        try std.testing.expectEqualSlices(usize, &.{ 1536 << 20, 256 * (1 + extra) + 6 }, p.sizes);
        const mapped = p.budget(.registered);
        const staged = p.budget(.staged);
        try std.testing.expectEqual((28 + extra) * 16384, mapped.device);
        try std.testing.expectEqual((2 << 30) + (1 << 36), mapped.registered);
        try std.testing.expectEqual(0, mapped.stage);
        try std.testing.expectEqual(64 << 20, staged.stage);
        try std.testing.expectEqual(0, staged.registered);
        try std.testing.expectEqual(mapped.device + p.sizes[0] + p.sizes[1], staged.device);
        try std.testing.expectEqual((1536 << 20) + (1 + extra) * 128 + 6, p.payload);
    }
}

test "wide residual read, write and retention round to BF16 after the sigmoid" {
    const data = [_]u8{ 0, 0, 0x80, 0x3f, 0x80, 0xbf }; // 0, 1, -1
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.73046875, 0.26953125 }, &factorsFor(data, .read, 0.1));
    try std.testing.expectEqualSlices(f32, &.{ 1, 1.4609375, 0.5390625 }, &factorsFor(data, .write, 0.1));
    try std.testing.expectEqualSlices(f32, &.{ 0.94921875, 0.97265625, 0.92578125 }, &factorsFor(data, .retention, 0.1));
}

test "staged and registered reads preserve native bytes and release all allocations on binding failure" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = "abcdefghijklmnopqrstuvwxyz";
    try tmp.dir.writeFile(io, .{ .sub_path = "fixture", .data = data });
    var s: Shards = .{ .io = io, .arena = .init(a) };
    defer s.deinit();
    const a2 = s.arena.allocator();
    try s.files.ensureTotalCapacity(a2, 1);
    s.files.appendAssumeCapacity(.{ .handle = try tmp.dir.openFile(io, "fixture", .{}), .size = data.len });
    try s.tensors.put(a2, "a", .{ .shard = 0, .offset = 6, .bytes = 20 });
    const transfers = try Transfers.plan(a2, s.tensors.values(), &.{.target}, s.files.items, false);
    var r = @import("mock.zig").runtime();
    const p: Plan = .{ .cfg = try c.testConfig(), .shards = s, .transfers = transfers, .use_mtp = false };
    const usage = hip.memory.usage(false);
    for ([_]Mode{ .staged, .registered }) |mode| {
        {
            var owner = try Weights.init(a, &r, &p, mode);
            defer owner.deinit();
            var addresses: [1]u64 = undefined;
            try owner.transfer(&p, &addresses);
            const ptr: [*]const u8 = @ptrFromInt(addresses[0]);
            try std.testing.expectEqualSlices(u8, data[6..], ptr[0..20]);
            if (mode == .staged) {
                try std.testing.expect(owner.stage_pinned);
                try std.testing.expectEqual(0, addresses[0] % 16);
                var small: [3]u8 = undefined;
                const f = s.files.items[0];
                const slab = owner.slabs[0];
                try upload(slab, 2, f, io, 0, 13, &small);
                try std.testing.expectEqualSlices(u8, data[0..13], ptr[2..15]);
                try std.testing.expectError(error.BadShardRange, upload(slab, 0, f, io, 22, 6, &small));
            }
        }
        try std.testing.expectError(error.MissingTensor, p.load(a, &r, mode));
        try std.testing.expectEqual(usage.host, hip.memory.usage(false).host);
        try std.testing.expectEqual(usage.device, hip.memory.usage(false).device);
    }
    const Fail = struct {
        fn pin(_: *hip.abi.DevicePtr, _: usize, _: c_uint) callconv(.c) c_int {
            return 2;
        }
        fn unregister(_: hip.abi.DevicePtr) callconv(.c) c_int {
            return 1;
        }
        fn alias(_: *hip.abi.DevicePtr, _: hip.abi.DevicePtr, _: c_uint) callconv(.c) c_int {
            return 1;
        }
    };
    var addresses: [1]u64 = undefined;
    r.api.hipHostMalloc = Fail.pin;
    {
        var fallback = try Weights.init(a, &r, &p, .staged);
        defer fallback.deinit();
        try fallback.transfer(&p, &addresses);
        try std.testing.expect(!fallback.stage_pinned);
        const ptr: [*]const u8 = @ptrFromInt(addresses[0]);
        try std.testing.expectEqualSlices(u8, data[6..], ptr[0..20]);
    }
    var mapped = try Weights.init(a, &r, &p, .registered);
    try mapped.transfer(&p, &addresses);
    r.api.hipHostUnregister = Fail.unregister;
    try std.testing.expectError(error.HipFailed, mapped.deinitChecked());
    try std.testing.expectEqual(usage.host + data.len, hip.usage(false).host);
    try std.testing.expectEqualSlices(u8, data, mapped.maps[0].?.map.memory);
    r = @import("mock.zig").runtime();
    try mapped.deinitChecked();
    r.api.hipHostGetDevicePointer = Fail.alias;
    try std.testing.expectError(error.HipFailed, p.load(a, &r, .registered));
    try std.testing.expectEqual(usage.host, hip.usage(false).host);
    try std.testing.expectEqual(usage.device, hip.usage(false).device);
    r = @import("mock.zig").runtime();
    try tmp.dir.writeFile(io, .{ .sub_path = "fixture", .data = data[0..25] });
    for ([_]Mode{ .staged, .registered }) |mode|
        try std.testing.expectError(error.BadSafetensors, p.load(a, &r, mode));
}

test "a mapped shard offset cannot leak into an aligned expert pointer table" {
    const entry: abi.ExpertPtrs = .{ .w1p = 0x100000010, .w1s = 0x200000010, .w2p = 0x300000010, .w2s = 0x400000010 };
    try checkExpert(entry);
    inline for (@typeInfo(abi.ExpertPtrs).@"struct".field_names) |field| {
        var changed = entry;
        @field(changed, field) += 2;
        try std.testing.expectError(error.MisalignedTensor, checkExpert(changed));
    }
}
