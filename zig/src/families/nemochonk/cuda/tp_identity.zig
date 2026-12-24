//! Cross-rank TP identity digest covering checkpoint bytes, build, precision, and execution settings.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const shards_mod = @import("shards.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const st = core.safetensors;
const digest_cache = core.digest_cache;

const c_advise = struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
    const dontneed: c_int = 4;
};

pub const ExecIdentity = struct {
    release: []const u8,
    kernel_digest: [32]u8,
    precision: []const u8 = "exact-bf16-lbf11-mxfp4",
    world: u32,
    capacity: u32,
    streams: u32,
    use_mtp: bool,
    use_shortlist: bool,
    use_graphs: bool,
    use_tp_graphs: bool,
    adaptive_topk: bool,
    ix_mma_long_ctx: bool = false,
    use_dflash2: bool,
    roce_wanted: bool,
    roce_kb: u64,
};

fn hashBytes(h: *Sha256, bytes: []const u8) void {
    h.update(std.mem.asBytes(&@as(u64, bytes.len)));
    h.update(bytes);
}

fn hashU32(h: *Sha256, v: u32) void {
    h.update(std.mem.asBytes(&v));
}

fn hashU64(h: *Sha256, v: u64) void {
    h.update(std.mem.asBytes(&v));
}

fn hashBool(h: *Sha256, v: bool) void {
    h.update(&.{@intFromBool(v)});
}

fn lessThan(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

const ShardHasher = struct {
    io: std.Io,

    pub fn read(self: ShardHasher, file: std.Io.File, size: u64) !digest_cache.Value {
        const buf = try std.heap.page_allocator.alloc(u8, 4 * 1024 * 1024);
        defer std.heap.page_allocator.free(buf);
        var h = Sha256.init(.{});
        var pos: u64 = 0;
        while (pos < size) {
            const take: usize = @intCast(@min(size - pos, buf.len));
            if (try file.readPositionalAll(self.io, buf[0..take], pos) != take) return error.ShardReadFailed;
            h.update(buf[0..take]);
            if (builtin.os.tag == .linux) _ = c_advise.posix_fadvise(file.handle, @intCast(pos), @intCast(take), c_advise.dontneed);
            pos += take;
        }
        return .{ .sha256 = h.finalResult() };
    }
};

fn readShardHeader(a: std.mem.Allocator, io: std.Io, path: []const u8) !struct { size: u64, header: []u8 } {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = try file.length(io);
    if (size < 8) return error.BadSafetensors;
    var len_bytes: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_bytes, 0) != 8) return error.BadSafetensors;
    const hdr_len = try st.headerSize(std.mem.readInt(u64, &len_bytes, .little), size);
    const hdr = try a.alloc(u8, hdr_len);
    if (try file.readPositionalAll(io, hdr, 8) != hdr_len) return error.BadSafetensors;
    return .{ .size = size, .header = hdr };
}

fn hashOptionalFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, h: *Sha256) !void {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const bytes: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    hashBytes(h, name);
    if (bytes) |b| {
        hashBool(h, true);
        hashBytes(h, b);
    } else {
        hashBool(h, false);
    }
}

/// Compute the 32-byte identity exchanged via `cuda.tp_watch.ready` before any paired collectives run.
pub fn compute(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, exec: ExecIdentity) ![32]u8 {
    const root = try digest_cache.environmentRoot(gpa);
    defer if (root) |p| gpa.free(p);
    return computeWithCache(gpa, io, dir, exec, root);
}

pub fn computeWithCache(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, exec: ExecIdentity, cache_root: ?[]const u8) ![32]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var h = Sha256.init(.{});
    h.update("TensorFold-nemochonk-cuda-tp-v1");
    hashBytes(&h, exec.release);
    h.update(&exec.kernel_digest);
    hashBytes(&h, exec.precision);
    hashU32(&h, exec.world);
    hashU32(&h, exec.capacity);
    hashU32(&h, exec.streams);
    hashBool(&h, exec.use_mtp);
    hashBool(&h, exec.use_shortlist);
    hashBool(&h, exec.use_graphs);
    hashBool(&h, exec.use_tp_graphs);
    hashBool(&h, exec.adaptive_topk);
    hashBool(&h, exec.ix_mma_long_ctx);
    hashBool(&h, exec.use_dflash2);
    hashBool(&h, exec.roce_wanted);
    hashU64(&h, exec.roce_kb);

    const params_path = try std.fs.path.join(a, &.{ dir, "params.json" });
    const params_text = try std.Io.Dir.cwd().readFileAlloc(io, params_path, a, .limited(16 << 20));
    hashBytes(&h, params_text);

    for ([_][]const u8{ "tekken.json", "tokenizer.json", "tokenizer_config.json" }) |tok_name| {
        try hashOptionalFile(a, io, dir, tok_name, &h);
    }

    var index_name: []const u8 = "consolidated.safetensors.index.json";
    const index_text = blk: {
        const p1 = try std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" });
        break :blk std.Io.Dir.cwd().readFileAlloc(io, p1, a, .limited(st.index.max_bytes)) catch |err| switch (err) {
            error.FileNotFound => {
                index_name = "model.safetensors.index.json";
                const p2 = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
                break :blk try std.Io.Dir.cwd().readFileAlloc(io, p2, a, .limited(st.index.max_bytes));
            },
            else => return err,
        };
    };
    hashBytes(&h, index_name);
    hashBytes(&h, index_text);

    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index_text, .{});
    const map = try st.index.weightMap(parsed);

    var shard_names: std.ArrayList([]const u8) = .empty;
    var seen = std.StringHashMapUnmanaged(void){};
    for (map.keys(), map.values()) |tensor_name, val| {
        if (!shards_mod.isTextTensor(tensor_name)) continue;
        const fname = val.string;
        const gop = try seen.getOrPut(a, fname);
        if (!gop.found_existing) try shard_names.append(a, fname);
    }
    std.mem.sort([]const u8, shard_names.items, {}, lessThan);
    hashU64(&h, shard_names.items.len);

    const cache = digest_cache.Cache{ .root = cache_root };
    for (shard_names.items) |fname| {
        const full = try std.fs.path.join(a, &.{ dir, fname });
        const meta = try readShardHeader(a, io, full);
        const item = try cache.get(gpa, io, full, false, ShardHasher{ .io = io });
        hashBytes(&h, fname);
        hashU64(&h, meta.size);
        hashBytes(&h, meta.header);
        h.update(&item.value.sha256);
    }
    return h.finalResult();
}

/// Compare local and peer 32-byte TP identity digests before starting paired collectives.
pub fn verifyAgreement(mine: [32]u8, peer: [32]u8) !void {
    if (!std.mem.eql(u8, &mine, &peer)) return error.CheckpointBytesDiffer;
}

fn writeTestSafetensors(dir: std.Io.Dir, io: std.Io, name: []const u8, payload: []const u8) !void {
    const hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    var buf: [256]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memcpy(buf[8 + hdr.len .. 8 + hdr.len + payload.len], payload);
    try dir.writeFile(io, .{ .sub_path = name, .data = buf[0 .. 8 + hdr.len + payload.len] });
}

fn writeFixtureDir(dir: std.Io.Dir, io: std.Io, params: []const u8, payload: []const u8, tekken: ?[]const u8) !void {
    try dir.writeFile(io, .{ .sub_path = "params.json", .data = params });
    try dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"shard-00001.safetensors\"}}" });
    try writeTestSafetensors(dir, io, "shard-00001.safetensors", payload);
    if (tekken) |tk| try dir.writeFile(io, .{ .sub_path = "tekken.json", .data = tk });
}

fn defaultExec() ExecIdentity {
    return .{
        .release = "1.4.0-test",
        .kernel_digest = @splat(0x5a),
        .precision = "exact-bf16-lbf11-mxfp4",
        .world = 2,
        .capacity = 16384,
        .streams = 1,
        .use_mtp = true,
        .use_shortlist = true,
        .use_graphs = true,
        .use_tp_graphs = true,
        .adaptive_topk = false,
        .use_dflash2 = false,
        .roce_wanted = true,
        .roce_kb = 4096,
    };
}

test "tp_identity: identical checkpoints in distinct folders match and are non-zero" {
    const t = std.testing;
    var tmp_a = t.tmpDir(.{});
    defer tmp_a.cleanup();
    var tmp_b = t.tmpDir(.{});
    defer tmp_b.cleanup();
    const params = "{\"dim\":3072}";
    const payload = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    try writeFixtureDir(tmp_a.dir, t.io, params, &payload, "{\"vocab\":1}");
    try writeFixtureDir(tmp_b.dir, t.io, params, &payload, "{\"vocab\":1}");
    const dir_a = try tmp_a.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir_a);
    const dir_b = try tmp_b.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir_b);

    const exec = defaultExec();
    const da = try computeWithCache(t.allocator, t.io, dir_a, exec, null);
    const db = try computeWithCache(t.allocator, t.io, dir_b, exec, null);
    const zeros: [32]u8 = @splat(0);
    try t.expect(!std.mem.eql(u8, &da, &zeros));
    try verifyAgreement(da, db);
}

test "tp_identity: same-shaped checkpoint with changed shard bytes, params, or tokenizer is rejected" {
    const t = std.testing;
    var tmp_a = t.tmpDir(.{});
    defer tmp_a.cleanup();
    var tmp_b = t.tmpDir(.{});
    defer tmp_b.cleanup();
    const params = "{\"dim\":3072}";
    const payload_a = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    const payload_b = [_]u8{ 0x11, 0x22, 0x33, 0x45 };
    try writeFixtureDir(tmp_a.dir, t.io, params, &payload_a, "{\"vocab\":1}");
    try writeFixtureDir(tmp_b.dir, t.io, params, &payload_b, "{\"vocab\":1}");
    const dir_a = try tmp_a.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir_a);
    const dir_b = try tmp_b.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir_b);

    const exec = defaultExec();
    const da = try computeWithCache(t.allocator, t.io, dir_a, exec, null);
    const db = try computeWithCache(t.allocator, t.io, dir_b, exec, null);
    try t.expectError(error.CheckpointBytesDiffer, verifyAgreement(da, db));

    try writeFixtureDir(tmp_b.dir, t.io, "{\"dim\":4096}", &payload_a, "{\"vocab\":1}");
    const d_params = try computeWithCache(t.allocator, t.io, dir_b, exec, null);
    try t.expectError(error.CheckpointBytesDiffer, verifyAgreement(da, d_params));

    try writeFixtureDir(tmp_b.dir, t.io, params, &payload_a, "{\"vocab\":2}");
    const d_tok = try computeWithCache(t.allocator, t.io, dir_b, exec, null);
    try t.expectError(error.CheckpointBytesDiffer, verifyAgreement(da, d_tok));
}

test "tp_identity: mismatched build, precision, or execution settings are rejected" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const payload = [_]u8{ 0x01, 0x02, 0x03, 0x04 };
    try writeFixtureDir(tmp.dir, t.io, "{\"dim\":3072}", &payload, null);
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    const base_exec = defaultExec();
    const base = try computeWithCache(t.allocator, t.io, dir, base_exec, null);

    var variants = [_]ExecIdentity{
        base_exec, base_exec, base_exec, base_exec, base_exec, base_exec, base_exec,
        base_exec, base_exec, base_exec, base_exec, base_exec, base_exec,
    };
    variants[0].release = "1.4.1-other";
    variants[1].kernel_digest[0] ^= 0xff;
    variants[2].precision = "fp8";
    variants[3].capacity = 32768;
    variants[4].streams = 2;
    variants[5].use_mtp = false;
    variants[6].use_shortlist = false;
    variants[7].use_graphs = false;
    variants[8].use_tp_graphs = false;
    variants[9].adaptive_topk = true;
    variants[10].roce_wanted = false;
    variants[11].roce_kb = 512;
    variants[12].ix_mma_long_ctx = true;

    for (variants) |v| {
        const other = try computeWithCache(t.allocator, t.io, dir, v, null);
        try t.expectError(error.CheckpointBytesDiffer, verifyAgreement(base, other));
    }
}
