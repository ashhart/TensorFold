//! Real Looped adapter residency: validated file identity, owned device payload and stable tensor pointers.
const std = @import("std");
const cuda = @import("cuda");
const file = @import("looped_file.zig");

pub const Runtime = struct {
    validated: file.Owned,
    raw: cuda.DeviceBuffer,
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
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        hash.update(validated.adapter.sha256);
        var loops: [8]u8 = undefined;
        std.mem.writeInt(u64, &loops, validated.loops, .little);
        hash.update(&loops);
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return .{ .validated = validated, .raw = raw, .kernels = kernels, .loop_id = std.mem.readInt(u64, digest[0..8], .little) };
    }

    pub fn deinit(r: *Runtime) void {
        r.kernels.unload();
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
        return r.raw.len;
    }
};
