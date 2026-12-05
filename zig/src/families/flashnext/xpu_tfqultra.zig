//! Qwen4 Ultra experts retain the on-disk words and calibrations. Each rank owns
//! whole routed experts and the small shared expert, including its output transform.
const std = @import("std");
const core = @import("core");
const format = core.tfq6_format;
const layout = core.tfq6_moe_layout;
const ze = @import("ze");
const Dev = @import("xpu_store.zig").Dev;
const Allocator = std.mem.Allocator;

const Meta = *align(1) const format.Tfp6TensorMeta;
const Descriptor = extern struct {
    weights: u32,
    scales: u32,
    su: u32,
    sv: u32,
    tile_words: u32,
    coarse_bits: u32,
    fine_bits: u32,
    coarse_mul: u32,
    fine_mul: u32,
    bias: u32,
    unit: f32,
};

pub const Weights = struct { data: *anyopaque, table: *anyopaque };
pub const Kernels = struct { prepare: ze.H, project: ze.H, sum: ze.H, shared: ze.H, dense: ze.H, hc_down: ze.H, hc_upmix: ze.H };
pub const Scratch = struct {
    codes: *anyopaque,
    scales: *anyopaque,
    gate: *anyopaque,
    activation: *anyopaque,
    down: *anyopaque,

    pub fn init(d: *Dev, rows: usize) !Scratch {
        const slots = rows * 9;
        return .{
            .codes = try d.allocBuf(slots * 2048),
            .scales = try d.allocBuf(slots * 16 * 4),
            .gate = try d.allocBuf(slots * 512 * 4),
            .activation = try d.allocBuf(slots * 512 * 2),
            .down = try d.allocBuf(slots * 2048 * 2),
        };
    }
};

fn appendSection(data: *std.ArrayList(u8), a: Allocator, bytes: []const u8) !u32 {
    const start = std.math.cast(u32, data.items.len) orelse return error.Tfq6LayerTooLarge;
    try data.appendSlice(a, bytes);
    return start;
}

fn appendProjection(a: Allocator, data: *std.ArrayList(u8), shard: format.Tfp6Shard, m: Meta) !Descriptor {
    if (m.isMixed() or !m.hasA8() or !m.hasSu() or !m.hasSv() or m.rate_x2 < 7 or
        m.rate_x2 > 12 or m.origC() != m.c or m.origR() != m.r) return error.UnsupportedTfqUltraProjection;
    const spec = try format.rateSpec(m.rate_x2);
    return .{
        .weights = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorWords(m))),
        .scales = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorScales(m))),
        .su = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorSu(m).?)),
        .sv = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorSv(m).?)),
        .tile_words = spec.w_tot,
        .coarse_bits = spec.k_sc,
        .fine_bits = spec.f_bits,
        .coarse_mul = spec.a_mul,
        .fine_mul = spec.b_mul,
        .bias = spec.bias_byte,
        .unit = spec.unitF32(),
    };
}

const MappedLayer = struct {
    map: std.Io.File.MemoryMap,
    parsed: layout.Layer,

    fn open(a: Allocator, io: std.Io, dir: []const u8, layer: usize) !MappedLayer {
        if (layer >= ultra_sidecars.len) return error.InvalidTfq6Geometry;
        var name: [32]u8 = undefined;
        const path = try std.fs.path.join(a, &.{ dir, try std.fmt.bufPrint(&name, "moe_L{d:0>2}.tffp6", .{layer}) });
        defer a.free(path);
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        if (stat.kind != .file or stat.size == 0 or stat.size > 1 << 30) return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = @intCast(stat.size), .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        // The published packs share config.json. Pin sidecar content, independent of its directory name.
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(map.memory, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, ultra_sidecars[layer])) return error.UnsupportedQwen4TfqPack;
        const parsed = try layout.read(a, map.memory, .{ .experts = 256, .hidden = 2048, .intermediate = 512, .shared_intermediate = 512 });
        return .{ .map = map, .parsed = parsed };
    }

    fn close(m: *MappedLayer, a: Allocator, io: std.Io) void {
        m.parsed.deinit(a);
        m.map.destroy(io);
    }
};

pub fn checkCheckpoint(a: Allocator, io: std.Io, dir: []const u8) !void {
    for (0..ultra_sidecars.len) |i| {
        var layer = try MappedLayer.open(a, io, dir, i);
        layer.close(a, io);
    }
}

pub fn load(a: Allocator, io: std.Io, dir: []const u8, layer: usize, devs: []Dev, out: []Weights) !void {
    var layer_map = try MappedLayer.open(a, io, dir, layer);
    defer layer_map.close(a, io);
    const parsed = layer_map.parsed;
    const local = parsed.routed.len / devs.len;
    const shared = parsed.shared orelse return error.MissingTfq6ExpertProjection;
    for (devs, out, 0..) |*d, *dest, rank| {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(a);
        try data.ensureTotalCapacity(a, layer_map.map.memory.len / devs.len + (2 << 20));
        const table = try a.alloc([3]Descriptor, local + 1);
        defer a.free(table);
        for (table, 0..) |*row, i| {
            const expert = if (i == local) shared else parsed.routed[rank * local + i];
            for (row, [3]Meta{ expert.gate, expert.up, expert.down }) |*desc, m| desc.* = try appendProjection(a, &data, parsed.shard, m);
        }
        dest.* = .{ .data = try d.upload(data.items), .table = try d.upload(std.mem.sliceAsBytes(table)) };
    }
}

pub fn forward(d: *Dev, weights: Weights, s: Scratch, picks: *anyopaque, probabilities: *anyopaque, x: *anyopaque, out: *anyopaque, rows: u32, first: i32, count: i32) !void {
    const k = d.tfq.?;
    for (0..3) |i| {
        const role: u32 = @intCast(i);
        const input = if (role == 2) s.activation else x;
        try d.launch(k.prepare, .{ .x = if (role == 2) 4 else 16, .y = rows * 9 }, .{ weights.data, weights.table, picks, input, s.codes, s.scales, first, count, role });
        try d.launch(k.project, .{ .x = if (role == 2) 16 else 4, .y = rows * 9 }, .{ weights.data, weights.table, picks, s.codes, s.scales, s.gate, s.activation, s.down, first, count, role });
    }
    try d.launch(k.sum, .{ .x = 16, .y = rows }, .{ s.down, probabilities, out });
}

// Hugging Face LFS SHA-256 at 76b5c11840f0abd833ff81c7cdd431837a848249.
const ultra_sidecars = [_][]const u8{
    "988d429070d15299adf5d654e67134ec65d74734c2f620a3a0b504a04783e479",
    "0b61564c8eba95a0554baff55637625bec1b8d1d3315a2bbcec504fbd6967326",
    "41530622d6b703ee94c9f0bf3fe5c4e5efa85d7cdb7d00fbee34cf0a120e12e3",
    "562ead0d295a3e7fb939f850fa906e44baf600f46e8a70f9c882e325eccb0f48",
    "b992557fa22fb07cc4e0e9a479685c0f96434b0b5ed09291355c63f42e5512bd",
    "f7d5974757ab4a9aded3418c49121cf4b492775a5ea0d6aa590592150d6926f5",
    "4fba6862ae38465dc4672cffb49b452f0c23658d78d7aa966a65cb145fa62321",
    "bd60745dc2a9daff28736bd080025304ee1df61d39ed21ec18b73af33ea597e0",
    "14d5a7947f8234a05c7f86d9eccfea8decfabefe260df8e941bf14cdab77d3a9",
    "3cf51ecc6ac71eb3334495e8e3e841f2118d06b6a6ab5316df4a8b36d78aa4df",
    "5192da6a570a272e7cce8e44d5f0fd44a654f2b4897b22d12513097cf3b1ae33",
    "6e258e4114b4333ed3b134fb1572e06e2b070a2dc3e284af219723fd20f52e5f",
    "9ccc7e61147c6ccc717d34b03c2a88e223437861c6d9e9d65b76f72102b6ac4b",
    "0b71a8481a15e5ea6d2a62e133436bae336ea03aca8a553f89516c423a9654a8",
    "d9c94c2f685783e304a26c1a29ffcdff310eaaa1c3173c9ad8e32dde065d3cf6",
    "12e2b8352d58737faa6a8e1d9cc6481dfd32d47e1d361817daac595618a3d3db",
    "c53064a29615245f2f95a4128cca858922e94f76f620164afacc12b37a9ebd04",
    "9e2b4e14f7d8d7f33fbbeac58ece20423a50b3f38575e07b997d36ec0fab3869",
    "88b3dfc557b4815cee5b1da000ac292d18e3de7e41576e56ae9d51125d71e3b5",
    "31cb17cbfdb3fe2e1a99e6b20d5c352317b35c1695027a0c4dfd5a0c75cf8227",
    "ad39780ee2a60611fc2beb4b91d573d7fb0eab716fbef26717e1232310d772ae",
    "f1688855f684a9bde65e197a03ee9a01af16127225400e715e5c487d9a2d0bb0",
    "92c086dc3add04985e85766bd3fccf65898b49541c4e69feb3350ca8813aa88c",
    "f2279fb763fe0cd3b83a047ac30391c73b5ece716856afd814c413729dce5196",
    "c301927cdc4a997a0709efaa5ab4e2d1a56379691360c523b28cbe8c46920e71",
    "70d316f409bbfb9bf7e3ed6334dad5bbfb45eee3b6000b209b58fe104e2eb6e9",
    "61f1bf092557531bbf0f7a43ea4210c40797f8a9062aee0e09a181334c64957d",
    "1072222df522730d3987dda4c8ebac6f07ea06dd21d0fd7e57d0af0de092fa2d",
    "7c64c6a6e6e8023cb6294e5c0bc007a57bd2af60b9ad7fef14a75831ff712f95",
    "72a4d9eaf5c133fce75a593d29ef208f0e00b657e764e41841a5f17d3a1b07c7",
    "59f002617f818049b412ed5cbfceacf65508a15e96366f020fabd24e37aa1759",
    "9dfcbcdf8d6162fc69a794339a1258e825f3a29ee1e131c29e1b14f31869bea1",
    "da8ccb9401a809270bdb1fea649c1e0f66a342374fce44e4159fdb6a6bd3bf79",
    "083601a0fcd3273f7fd340d7e32828dbe97aa26fabadbc969532004b2b5c8a80",
    "2a671291d84649902a38a2d616eaac48cb2a0473a49e7c05c7c99b9d87cbd300",
    "0fb950c2b736474d0334c5b41a5bd73559a5568cbb737abd0a83360b83c4f947",
    "dab71d1597464edad575095c8931b52c4943401c2f09094a3750ebf40d913a3d",
    "aff6fcf59e1ca3dd54a0b6f0591ecdb4869cbafd29ef66cc54dd471cab5364ee",
    "25429a005787a1288be9298f008fd237edd53669d9d348b9d1f159e3d8b0ade3",
    "a9e9e40cc8667b0a5de7044d56c2cbf9286adcc87949e77949c3353c1975b2c0",
};
