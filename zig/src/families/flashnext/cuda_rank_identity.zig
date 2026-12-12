const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Rank group identity: checkpoint, config, index, binary and execution settings agreed across all ranks.
        const std = @import("std");

        pub const Identity = extern struct {
            config: [32]u8,
            index: [32]u8,
            program: [32]u8,
            checkpoint: [32]u8,
            context: u64,
            chunk: u64,
            decode_graph: u64 = 0,
            mtp: u64 = 0,
            head_sharded: u64 = 0,
            image_tokens: u64 = 0,
            max_images: u64 = 0,
            dense_split: u64 = 0,
        };

        pub fn fileHash(io: std.Io, path: []const u8) ![32]u8 {
            return @import("sys").file_identity.hash(io, path, std.math.maxInt(u64));
        }

        /// The checkpoint's bytes as every rank sees them: the pinned digest.
        pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize) !Identity {
            return identityFor(a, io, dir, context, chunk, 2);
        }

        pub fn identityFor(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize, world: usize) !Identity {
            var checkpoint: [32]u8 = undefined;
            const env = @import("sys").environment;
            const digest = try env.path("TENSORFOLD_CHECKPOINT_SHA256", (env.Process{}).get("TENSORFOLD_CHECKPOINT_SHA256"));
            if (digest) |given| {
                if (given.len != 64) return error.NoCheckpointIdentity;
                _ = std.fmt.hexToBytes(&checkpoint, given) catch return error.NoCheckpointIdentity;
            } else checkpoint = try @import("core").checkpoint_identity.fullIdentity(a, io, dir);
            const config = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(config);
            const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
            defer a.free(index);
            const program = try std.process.executablePathAlloc(io, a);
            defer a.free(program);
            return .{ .config = try fileHash(io, config), .index = try fileHash(io, index), .program = try fileHash(io, program), .checkpoint = checkpoint, .context = context, .chunk = chunk, .decode_graph = @intFromBool(@import("cuda_round_graph.zig").NS(S).enabled()), .head_sharded = @intFromBool(try @import("cuda_head.zig").enabled()), .dense_split = @intFromBool(try @import("cuda_dense_split.zig").NS(S).appliesDir(a, io, dir, world)) };
        }

        /// How long a rank waits for its peer: a minute, or 30 while hashing.
        pub fn linkWait() u64 {
            const env = @import("sys").environment;
            return if ((env.path("TENSORFOLD_CHECKPOINT_SHA256", (env.Process{}).get("TENSORFOLD_CHECKPOINT_SHA256")) catch null) != null) 60_000 else 30 * 60_000;
        }

        pub fn sameIdentity(a: Identity, b: Identity) bool {
            return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
        }

        test "rank identity binds checkpoint, config, index, program and execution settings" {
            const base: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 4096, .chunk = 64 };
            try std.testing.expect(sameIdentity(base, base));
            inline for (.{ "config", "index", "program", "checkpoint" }) |name| {
                var other = base;
                @field(other, name)[0] ^= 1;
                try std.testing.expect(!sameIdentity(base, other));
            }
            inline for (.{ "context", "chunk", "decode_graph", "mtp", "head_sharded", "image_tokens", "max_images" }) |name| {
                var other = base;
                @field(other, name) += 1;
                try std.testing.expect(!sameIdentity(base, other));
            }
        }

        test "rank identity: the cached full digest by default, a given digest when set, and the wait each allows" {
            const t = std.testing;
            const env = @import("sys").env;
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
            var shard: [8 + header.len + 4]u8 = undefined;
            std.mem.writeInt(u64, shard[0..8], header.len, .little);
            @memcpy(shard[8..][0..header.len], header);
            @memcpy(shard[8 + header.len ..], "abcd");
            try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &shard });
            try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"hidden_size\":8}" });
            try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model.safetensors\"}}" });
            const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
            defer t.allocator.free(dir);
            _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
            try t.expectEqual(@as(u64, 30 * 60_000), linkWait());
            const computed = try identity(t.allocator, t.io, dir, 4096, 64);
            try t.expectEqual(try @import("core").checkpoint_identity.fullIdentity(t.allocator, t.io, dir), computed.checkpoint);
            _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "abababababababababababababababababababababababababababababababab", 1);
            defer _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
            try t.expectEqual(@as(u64, 60_000), linkWait());
            try t.expectEqual(@as([32]u8, @splat(0xab)), (try identity(t.allocator, t.io, dir, 4096, 64)).checkpoint);
            _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "ab", 1);
            try t.expectError(error.NoCheckpointIdentity, identity(t.allocator, t.io, dir, 4096, 64));
        }

        test "rank identity: fileHash streams multi-chunk and empty files matching Sha256" {
            const t = std.testing;
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
            defer t.allocator.free(dir);
            const payload = try t.allocator.alloc(u8, 100_000);
            defer t.allocator.free(payload);
            for (payload, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 7));
            try tmp.dir.writeFile(t.io, .{ .sub_path = "large.bin", .data = payload });
            try tmp.dir.writeFile(t.io, .{ .sub_path = "empty.bin", .data = "" });
            const large_path = try std.fs.path.join(t.allocator, &.{ dir, "large.bin" });
            defer t.allocator.free(large_path);
            const empty_path = try std.fs.path.join(t.allocator, &.{ dir, "empty.bin" });
            defer t.allocator.free(empty_path);
            var want_large: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(payload, &want_large, .{});
            var want_empty: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash("", &want_empty, .{});
            try t.expectEqual(want_large, try fileHash(t.io, large_path));
            try t.expectEqual(want_empty, try fileHash(t.io, empty_path));
        }
    };
}
