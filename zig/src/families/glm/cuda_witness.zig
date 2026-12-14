//! The execution witness's GLM-5.3-Flash path on CUDA: EXL3 4-bit experts, every rank on rank 0's host, no drafting.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const exl3 = @import("cuda_exl3.zig");
const ranks = @import("cuda_ranks.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// One rank's facts beside the files rank 0 reads: its host's boot, its folder, its kernels and its GPU.
pub const Peer = extern struct {
    boot: [32]u8 = @splat(0), // sha256 of the boot id; zero: unread, so no witness
    dir: [32]u8 = @splat(0), // sha256 of the checkpoint folder's real path; zero: unresolved, so no witness
    kernels: [32]u8 = @splat(0), // sha256 of a captured set's real path; zero: the binary's own kernels
    device: [32]u8 = @splat(0), // sha256 of the GPU's name
    capability: u64 = 0,
    driver: u64 = 0,
    sms: u64 = 0,
};

/// The paths, one a world size the EXL3 checkpoint's 128-column cuts divide.
const paths = .{
    .{ 2, "glm5_3-flash/cuda/tp2/exl3-4bpw/text" },
    .{ 4, "glm5_3-flash/cuda/tp4/exl3-4bpw/text" },
    .{ 8, "glm5_3-flash/cuda/tp8/exl3-4bpw/text" },
};

/// Before the load: the flag on rank 0 of 2 or more; the engine's drafting is checked after it (feature_excluded).
pub fn wanted(o: anytype) bool {
    return o.execution_witness and o.rank == 0 and o.tp > 1 and o.vision == null and o.drafter == null and o.glp == null and
        !o.slide and o.record == null and o.learn == null and !o.recall and (o.mtp_drafts orelse 0) == 0;
}

/// After the load: the path GLM-5.3-Flash's whole backbone takes at `world` ranks with no MTP head or drafter loaded.
pub fn pathOf(c: config.Config, bits: ?u32, world: usize, drafting: bool) ?[]const u8 {
    if (drafting or c.dsa or c.run != c.layers or c.layers != 45 or c.hidden != 4096 or c.experts != 288 or c.vocab != 154880) return null;
    if (!c.exl3 or bits != 4) return null;
    inline for (paths) |p| if (world == p[0]) return p[1];
    return null;
}

/// config.json's EXL3 width when every routed expert takes it (whole `bits`, no `avg_bits`, codebook mcg); else null.
pub fn uniformBits(gpa: std.mem.Allocator, config_json: []const u8) ?u32 {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return null;
    defer parsed.deinit();
    const q = exl3.block(parsed.value) orelse return null;
    if (q.get("avg_bits") != null) return null;
    const book = q.get("codebook") orelse return null;
    if (book != .string or !std.mem.eql(u8, book.string, "mcg")) return null;
    const bits = q.get("bits") orelse return null;
    return if (bits == .integer and bits.integer > 0 and bits.integer <= 8) @intCast(bits.integer) else null;
}

/// After the load: every routed expert's gate, up and down at 4 bits (8 half-bits), as the loader read their trellises.
pub fn fourBitExperts(layers: anytype) bool {
    for (layers) |l| switch (l.ffn) {
        .moe => |m| if (m.exl3) |x| (if (x.uniform_gu != 8 or x.uniform_d != 8) return false) else return false,
        else => {},
    };
    return true;
}

/// This rank's facts; a part it cannot read stays zero, and a zero boot or folder gives no witness.
pub fn mine(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8) Peer {
    var arena: std.heap.ArenaAllocator = .init(gpa); // the boot id and real paths live only until they are hashed
    defer arena.deinit();
    const a = arena.allocator();
    var p: Peer = .{};
    if (bootId(a, io)) |id| {
        const t = std.mem.trim(u8, id, " \r\n\t");
        if (t.len > 0) Sha256.hash(t, &p.boot, .{});
    }
    if (std.Io.Dir.cwd().realPathFileAlloc(io, dir, a)) |real| Sha256.hash(real, &p.dir, .{}) else |_| p.dir = @splat(0);
    if (kernels) |k| if (std.Io.Dir.cwd().realPathFileAlloc(io, k, a)) |real| Sha256.hash(real, &p.kernels, .{}) else |_| {
        p.boot = @splat(0); // a captured set this rank cannot name: no witness
    };
    var name_buf: [256]u8 = undefined;
    Sha256.hash(ctx.name(&name_buf) catch "GPU", &p.device, .{});
    p.capability = ctx.capability() catch 0;
    p.driver = @intCast(ctx.d.version() catch 0);
    p.sms = @intCast(ctx.attribute(.multiprocessor_count) catch 0);
    return p;
}

/// The boot id streamed to its end: /proc reports a size of 0, so a read by size returns nothing.
fn bootId(a: std.mem.Allocator, io: std.Io) ?[]const u8 {
    const f = std.Io.Dir.cwd().openFile(io, "/proc/sys/kernel/random/boot_id", .{}) catch return null;
    defer f.close(io);
    var buf: [256]u8 = undefined;
    var r = f.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(256)) catch null;
}

/// The ranks' facts as one digest, in rank order, when each names rank 0's boot, folder and kernels; null otherwise.
pub fn agree(peers: []const Peer) ?[32]u8 {
    if (peers.len == 0) return null;
    const first = peers[0];
    const zero: [32]u8 = @splat(0);
    if (std.mem.eql(u8, &first.boot, &zero) or std.mem.eql(u8, &first.dir, &zero)) return null;
    for (peers) |p| {
        if (!std.mem.eql(u8, &p.boot, &first.boot) or !std.mem.eql(u8, &p.dir, &first.dir)) return null;
        if (!std.mem.eql(u8, &p.kernels, &first.kernels)) return null;
    }
    var h = Sha256.init(.{});
    h.update(std.mem.sliceAsBytes(peers));
    return h.finalResult();
}

/// Every rank's facts at rank 0, one all-gather at load on every rank alike (its witness flag is rank 0's alone).
pub fn gather(gpa: std.mem.Allocator, mine_: Peer, d: *const cuda.Driver, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, stream: cuda.Stream, rank: usize, world: usize) !?[32]u8 {
    const all = try gpa.alloc(Peer, world);
    defer gpa.free(all);
    try ranks.gather(Peer, d, lib, comm, stream, rank, mine_, all);
    return if (rank == 0) agree(all) else null;
}

/// The facts `components` binds as the family's: the ranks' digest's words, the world and the expert width.
pub fn facts(peers: [32]u8, world: usize, bits: u32) [6]u64 {
    var out: [6]u64 = undefined;
    for (0..4) |i| out[i] = std.mem.readInt(u64, peers[i * 8 ..][0..8], .little);
    out[4] = world;
    out[5] = bits;
    return out;
}

test {
    _ = @import("cuda_witness_test.zig");
}
