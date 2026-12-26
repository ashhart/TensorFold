//! Owned no-copy chunk/mapping storage and deferred reclamation for Qwen4 Metal EXL3 streaming LRU.
const std = @import("std");
const st = @import("core").safetensors;

pub const ChunkMap = []align(std.heap.page_size_min) u8;

pub const DeferredStats = struct {
    owners: usize = 0,
    buffers: usize = 0,
    maps: usize = 0,
};

pub fn Store(comptime M: type) type {
    return struct {
        const has_m4 = @hasDecl(M, "metal4") and M.metal4.enabled;

        pub const Owner = struct {
            allocator: std.mem.Allocator,
            chunks: []?M.Buffer,
            chunk_maps: []?ChunkMap,
            next: ?*Owner = null,

            pub fn create(a: std.mem.Allocator, num_chunks: usize) !*Owner {
                const o = try a.create(Owner);
                errdefer a.destroy(o);
                const chunks = try a.alloc(?M.Buffer, num_chunks);
                errdefer a.free(chunks);
                @memset(chunks, null);
                const chunk_maps = try a.alloc(?ChunkMap, num_chunks);
                errdefer a.free(chunk_maps);
                @memset(chunk_maps, null);
                o.* = .{ .allocator = a, .chunks = chunks, .chunk_maps = chunk_maps };
                return o;
            }

            pub fn destroy(o: *Owner) void {
                const a = o.allocator;
                a.free(o.chunks);
                a.free(o.chunk_maps);
                a.destroy(o);
            }

            pub fn hasLiveChunks(o: *const Owner) bool {
                for (o.chunks) |b| if (b != null) return true;
                return false;
            }

            pub fn hasLiveMaps(o: *const Owner) bool {
                for (o.chunk_maps) |m| if (m != null) return true;
                return false;
            }
        };

        var deferred_lock: std.atomic.Mutex = .unlocked;
        var deferred_head: ?*Owner = null;

        fn enterDeferred() void {
            while (!deferred_lock.tryLock()) std.Thread.yield() catch {};
        }

        pub fn deferOwner(head: *Owner) void {
            var tail = head;
            while (tail.next) |n| tail = n;
            enterDeferred();
            defer deferred_lock.unlock();
            tail.next = deferred_head;
            deferred_head = head;
        }

        pub fn deferredStats() DeferredStats {
            enterDeferred();
            defer deferred_lock.unlock();
            var out: DeferredStats = .{};
            var cur = deferred_head;
            while (cur) |o| : (cur = o.next) {
                out.owners += 1;
                for (o.chunks) |b| if (b != null) {
                    out.buffers += 1;
                };
                for (o.chunk_maps) |m| if (m != null) {
                    out.maps += 1;
                };
            }
            return out;
        }

        pub fn releasePartialSlice(chunks: []?M.Buffer, chunk_maps: []?ChunkMap, b: anytype) void {
            for (chunks) |*slot_buf| {
                if (slot_buf.*) |cb| {
                    b.release(cb);
                    slot_buf.* = null;
                }
            }
            var any_map = false;
            for (chunk_maps) |cm| if (cm != null) {
                any_map = true;
                break;
            };
            if (!any_map) return;
            const purged = if (comptime has_m4) blk: {
                M.metal4.purgeDropped() catch break :blk false;
                break :blk true;
            } else true;
            if (purged) {
                if (comptime st.File.Lazy.supported) {
                    for (chunk_maps) |*slot_map| {
                        if (slot_map.*) |cm| {
                            std.posix.munmap(cm);
                            slot_map.* = null;
                        }
                    }
                }
            }
        }

        pub fn finishPartial(owner: *Owner, b: anytype) void {
            releasePartialSlice(owner.chunks, owner.chunk_maps, b);
            if (owner.hasLiveChunks() or owner.hasLiveMaps()) {
                std.log.warn("qwen4 exl3 lru: deferring partial-init backing maps after purge failure", .{});
                deferOwner(owner);
            } else {
                owner.destroy();
            }
        }

        fn reclaimOwner(owner: *Owner, b: anytype) !void {
            if (!owner.hasLiveChunks() and !owner.hasLiveMaps()) {
                owner.destroy();
                return;
            }
            if (comptime @hasDecl(@TypeOf(b.*), "drain")) try b.drain();
            if (comptime has_m4) try M.metal4.ensureIdle();
            for (owner.chunks) |*slot_buf| {
                if (slot_buf.*) |buf| {
                    b.release(buf);
                    slot_buf.* = null;
                }
            }
            if (owner.hasLiveMaps()) {
                if (comptime has_m4) try M.metal4.purgeDropped();
                if (comptime st.File.Lazy.supported) {
                    for (owner.chunk_maps) |*slot_map| {
                        if (slot_map.*) |map| {
                            std.posix.munmap(map);
                            slot_map.* = null;
                        }
                    }
                }
            }
            owner.destroy();
        }

        pub fn reclaimDeferred(b: anytype) !void {
            enterDeferred();
            var cur = deferred_head;
            deferred_head = null;
            deferred_lock.unlock();
            while (cur) |node| {
                const next = node.next;
                node.next = null;
                reclaimOwner(node, b) catch |err| {
                    node.next = next;
                    deferOwner(node);
                    return err;
                };
                cur = next;
            }
        }
    };
}
