//! Real Looped adapter residency: validated file identity, owned device payload and stable tensor pointers.
const std = @import("std");
const cuda = @import("cuda");
const file = @import("looped_file.zig");
const folded_pairs = @import("looped_pairs.zig");

pub const Runtime = struct {
    validated: file.Owned,
    gpa: std.mem.Allocator,
    raw: cuda.DeviceBuffer,
    folded: ?cuda.DeviceBuffer,
    pairs: []folded_pairs.Pair,
    kernels: cuda.flashnext_looped.Kernels,
    loop_id: u64,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, requested: usize) !Runtime {
        var validated = try file.load(gpa, io, dir, requested);
        errdefer validated.deinit();
        const weights_path = try std.fs.path.join(gpa, &.{ dir, "ckpt_final.safetensors" });
        defer gpa.free(weights_path);
        var input = try std.Io.Dir.cwd().openFile(io, weights_path, .{});
        defer input.close(io);
        const payload = validated.metadata.file_size - validated.metadata.data;
        const bytes = try gpa.alloc(u8, payload);
        defer gpa.free(bytes);
        var at: usize = 0;
        while (at < bytes.len) {
            const n = try input.readPositionalAll(io, bytes[at..], validated.metadata.data + at);
            if (n == 0) return error.BadSafetensors;
            at += n;
        }
        if (try input.length(io) != validated.metadata.file_size) return error.BadSafetensors;
        var raw = try cuda.DeviceBuffer.fromHost(d, bytes);
        errdefer raw.free();
        var kernels = try cuda.flashnext_looped.Kernels.load(d);
        errdefer kernels.unload();
        var plan = try folded_pairs.build(gpa, &validated, bytes);
        errdefer plan.deinit(gpa);
        var folded: ?cuda.DeviceBuffer = null;
        if (plan.words.len > 0) folded = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(plan.words));
        errdefer if (folded) |*b| b.free();
        const owned_pairs = plan.pairs;
        gpa.free(plan.words);
        plan.words = &.{};
        plan.pairs = &.{};
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        hash.update(validated.adapter.sha256);
        var loops: [8]u8 = undefined;
        std.mem.writeInt(u64, &loops, validated.loops, .little);
        hash.update(&loops);
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return .{ .validated = validated, .gpa = gpa, .raw = raw, .folded = folded, .pairs = owned_pairs, .kernels = kernels, .loop_id = std.mem.readInt(u64, digest[0..8], .little) };
    }

    pub fn deinit(r: *Runtime) void {
        r.kernels.unload();
        if (r.folded) |*b| b.free();
        if (r.pairs.len > 0) r.gpa.free(r.pairs);
        r.raw.free();
        r.validated.deinit();
        r.* = undefined;
    }

    /// Device address of one validated F32 tensor; the payload's offsets stay valid for the runtime's lifetime.
    pub fn tensor(r: *const Runtime, name: []const u8) !u64 {
        const e = r.validated.metadata.names.get(name) orelse return error.MissingAdapterTensor;
        if (e.begin > e.end or e.end > r.raw.len) return error.BadSafetensors;
        return r.raw.ptr + e.begin;
    }

    pub fn admissionBytes(r: *const Runtime) usize {
        return r.raw.len + if (r.folded) |b| b.len else 0;
    }

    pub fn pair(r: *const Runtime, layer: usize, pass: usize, name: []const u8) ?folded_pairs.Pair {
        for (r.pairs) |p| if (p.layer == layer and p.pass == pass and std.mem.eql(u8, p.name, name)) return p;
        return null;
    }

    pub fn pairAddress(r: *const Runtime, p: folded_pairs.Pair, second: bool) !u64 {
        const b = r.folded orelse return error.MissingAdapterTensor;
        const at = if (second) p.b_at else p.a_at;
        const count = if (second) @as(usize, p.output) * p.rank else @as(usize, p.input) * p.rank;
        if (at + count > b.len / 2) return error.BadSafetensors;
        return b.ptr + at * 2;
    }
};
