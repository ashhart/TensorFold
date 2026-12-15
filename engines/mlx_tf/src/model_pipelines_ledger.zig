//! What Pipelines.compile has acquired so far, released newest first when a later step fails.
const std = @import("std");

/// Resources a context hands out; `ctx.release(r)` when the context defines it, otherwise `r.deinit()`.
pub fn Ledger(comptime Ctx: type, comptime Library: type, comptime Pipeline: type) type {
    return struct {
        const Self = @This();
        const Held = union(enum) { library: Library, pipeline: Pipeline };
        pub const capacity = 256;

        ctx: Ctx,
        held: [capacity]Held = undefined,
        len: usize = 0,

        fn keep(l: *Self, h: Held) void {
            std.debug.assert(l.len < capacity);
            l.held[l.len] = h;
            l.len += 1;
        }

        pub fn library(l: *Self, lib: Library) Library {
            l.keep(.{ .library = lib });
            return lib;
        }

        pub fn pipeline(l: *Self, p: Pipeline) Pipeline {
            l.keep(.{ .pipeline = p });
            return p;
        }

        /// A pipeline that may be absent (an optional kernel): kept only when made.
        pub fn optional(l: *Self, p: ?Pipeline) ?Pipeline {
            if (p) |made| _ = l.pipeline(made);
            return p;
        }

        /// A mandatory library compiled through the context and kept.
        pub fn compile(l: *Self, source: []const u8, precision: anytype) !Library {
            return l.library(try l.ctx.compileSource(source, precision));
        }

        /// A mandatory pipeline made through the context and kept.
        pub fn make(l: *Self, lib: Library, name: []const u8) !Pipeline {
            return l.pipeline(try l.ctx.makePipeline(lib, name));
        }

        /// An optional pipeline: null when the context cannot make it, kept when it can.
        pub fn maybe(l: *Self, lib: Library, name: []const u8) ?Pipeline {
            return l.optional(l.ctx.makePipeline(lib, name) catch null);
        }

        /// Releases one resource that was never kept (a group abandoned before it was complete).
        pub fn drop(l: *Self, r: anytype) void {
            if (comptime @hasDecl(@typeInfo(Ctx).pointer.child, "release")) l.ctx.release(r) else r.deinit();
        }

        /// Releases everything kept, newest first, exactly once.
        pub fn release(l: *Self) void {
            while (l.len > 0) {
                l.len -= 1;
                switch (l.held[l.len]) {
                    inline else => |r| l.drop(r),
                }
            }
        }
    };
}
