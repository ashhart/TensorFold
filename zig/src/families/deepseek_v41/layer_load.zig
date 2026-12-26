//! Layer host construction overlaps the previous image's upload; cache access has one producer.
const std = @import("std");
const named = @import("named.zig");
const quiet = @import("builtin").is_test;
const pipeline = @import("load_pipeline.zig");
pub const Timing = struct { build_ns: i96 = 0, upload_ns: i96 = 0 };

pub fn run(m: anytype, gpa: std.mem.Allocator, io: std.Io, cache: anytype, ssd_state: anytype, stage_readers: usize, prefetch_readers: usize, world: u32) !Timing {
    const C = struct {
        m: @TypeOf(m),
        gpa: std.mem.Allocator,
        io: std.Io,
        cache: @TypeOf(cache),
        ssd_state: @TypeOf(ssd_state),
        stage_readers: usize,
        prefetch_readers: usize,
        world: u32,
        timing: Timing = .{},
        pub fn build(c: *@This(), i: usize) !named.Builder {
            const gpa_ = c.gpa;
            const io_ = c.io;
            const world_ = c.world;
            const l = &c.m.pl.layers[i];
            const t0 = std.Io.Clock.awake.now(c.io).toNanoseconds();
            defer c.timing.build_ns += std.Io.Clock.awake.now(c.io).toNanoseconds() - t0;
            var reading: @import("core").checkpoint_read_ahead.Scope = .{};
            defer reading.deinit();
            var b: named.Builder = .{ .gpa = gpa_, .io = io_, .pack = &c.m.pack, .skip_routed_trellis = c.ssd_state != null and c.ssd_state.?.hasLayer(l.index), .readers = c.stage_readers };
            errdefer b.deinit();
            var tag_buf: [16]u8 = undefined;
            const tag = try std.fmt.bufPrint(&tag_buf, "L{d}", .{i});
            if (c.cache.*) |*cache_| @import("prepared_read.zig").warmStep(cache_, i, c.m.pl.layers.len);

            var schema: named.Builder = .{ .gpa = gpa_, .io = io_, .pack = &c.m.pack, .metadata_only = true };
            defer schema.deinit();
            if (c.cache.* != null) try schema.layer(l, c.m.cfg.o_groups, c.m.tcfg.rank, world_);
            if (c.cache.* == null or !try c.cache.*.?.get(&b, tag, schema.out.items)) {
                reading = try @import("cuda_load_prefetch.zig").begin(gpa_, io_, &c.m.pack, &c.m.cfg, l.index, c.prefetch_readers);
                try b.layer(l, c.m.cfg.o_groups, c.m.tcfg.rank, world_);
                _ = try reading.check();
                if (c.cache.*) |*cache_| cache_.put(&b, tag) catch |e| if (!quiet) std.log.warn("dsv41 prepared: {s} not written ({t})", .{ tag, e });
            }
            return b;
        }
        pub fn upload(c: *@This(), _: usize, b: *const named.Builder) !void {
            const t0 = std.Io.Clock.awake.now(c.io).toNanoseconds();
            try c.m.weights.upload(&c.m.driver, b);
            c.timing.upload_ns += std.Io.Clock.awake.now(c.io).toNanoseconds() - t0;
        }
    };
    var context: C = .{ .m = m, .gpa = gpa, .io = io, .cache = cache, .ssd_state = ssd_state, .stage_readers = stage_readers, .prefetch_readers = prefetch_readers, .world = world };
    try pipeline.run(named.Builder, &context, m.pl.layers.len, true);
    return context.timing;
}
