const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const lanes = @import("lanes");
        const be = lanes.backend;
        /// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
        pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
        pub const Loaded = struct {
            vision: ?*@import("cuda_images.zig").NS(S).Vision = null,
            backend: be.Backend,
            facts: lanes.Model,
            rows: u32,
            prompt_rows: u32,
            /// Device bytes a stream allocates: its caches (and the head's cache, window); TF_KV_SHARE: a lane's fixed.
            stream_bytes: usize,
            /// Every stream allocates its own sequence; none rides on the engine's.
            free_streams: u32 = 0,
            /// Kept prompt states in pinned host memory (cuda_snap.on_host): the native host budgets them there.
            host_snaps: bool = false,
            snap_grid: u32 = 0, // EXL3 states keep on prefill chunk starts; other formats keep at any token.
            ctx: *anyopaque,
            deinit: *const fn (*anyopaque) void,
            lone: ?LoneRun = null,
            learns: ?*anyopaque = null,
            learn_bytes: usize = 0,
            /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
            target: *anyopaque,
            /// Whether our own glue runs (no captured set given, or one without this family's entry points).
            own_glue: bool = true,
            follow: ?*const fn (*anyopaque) anyerror!void = null,
            /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
            layout: ?@import("core").kv_pool.Layout = null,
            carved_bytes: u64 = 0, // TF_CUDA_CARVEOUT: the first window's bytes the carveout's planes hold
            draft_kind: ?[]const u8 = null, // published drafter kind ("DFlash2" when loaded with --drafter)
            engine_paged: bool = false, // TF_KV_SHARE: the engine's own stream a pool lane, its window as pages
            kv_share: @import("cuda_lanes_share.zig").NS(S).Decision = .cannot, // on: the host keeps prompts here
        };
    };
}
