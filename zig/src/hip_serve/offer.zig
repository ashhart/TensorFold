//! What a HIP family offers the host past its lanes: its routes, images, prompt cache and host settings, all defaulted.
const api = @import("engine_api");
const lanes = @import("lanes");

/// A family's `Loaded.offer`; a family without one serves text with the host's defaults.
pub const Offer = struct {
    /// False: no chat or completions; the server refuses the generation routes.
    text_generation: bool = true,
    /// The embedding route's shape; null: no embeddings.
    embeddings: ?api.EmbeddingInfo = null,
    /// A reranker: the engine scores labels (its backend's score hook).
    decides: bool = false,
    /// The reranker's label tokens.
    rerank: ?api.Rerank = null,
    /// The readouts the engine answers; set: it answers them and generates no text (hip_families.generates).
    readouts: ?lanes.readout.Info = null,
    /// The window the engine was sized to; null: the window asked.
    window: ?usize = null,
    /// Built by the family; null: text only.
    vision: ?api.Vision = null,
    /// The family's OCR reader (/v1/ocr and /ocr); null: no OCR routes.
    ocr: ?api.ocr.Ocr = null,
    /// The family's own store; null whenever its cache is off (no budget or no slots).
    cache: ?*api.prompt_cache.Store = null,
    /// True when the family runs an internal prefix cache (radix/paged) without exposing `LaneHost.cache`.
    prompt_cache: bool = false,
    cache_capacity: ?api.PromptCacheCapacity = null,
    /// --prompt-cache-disk: the cache's states as images on disk (null: the RAM tier alone).
    kept: ?Kept = null,
    warm_turns: bool = false,
    /// The family's frame word for an image prompt, in its cache key (LaneHost.frame_key).
    frame_key: ?*const fn (images: []const api.Image) u32 = null,
    /// Null: the host's default (true).
    thinking_budget: ?bool = null,
    /// Runs first on the lane thread; a failure closes admission (lane_thread.zig).
    on_thread: ?api.LaneHost.ThreadInit = null,
    /// The family's effective policy line when it runs other settings than the host's defaults.
    policy: ?[]const u8 = null,
    /// A paged family's test before a request starts beside running ones (its free pages); null: a free lane is enough.
    admit: ?api.Admit = null,
};

/// What the disk tier asks of a family: its states' image (also its store's `rows`), their form, a save and drop.
pub const Kept = struct {
    ctx: *anyopaque,
    image: *const api.prompt_cache.rows.Image,
    /// The KV form past what the probe shows, bound into the disk identity.
    facts: []const u64,
    /// The served window: a whole state at it is what the store's permit takes.
    longest: u32,
    save: *const fn (ctx: *anyopaque, s: *lanes.Stream, at: u32) anyerror!api.prompt_cache.Saved,
    drop: *const fn (ctx: *anyopaque, saved: api.prompt_cache.Saved) void,
};

test "an empty offer is text only with the host's defaults" {
    const std = @import("std");
    const o: Offer = .{};
    try std.testing.expect(o.text_generation and o.embeddings == null and !o.decides and o.rerank == null and o.readouts == null and o.window == null);
    try std.testing.expect(o.vision == null and o.cache == null and !o.prompt_cache and o.cache_capacity == null and !o.warm_turns);
    try std.testing.expect(o.frame_key == null and o.thinking_budget == null and o.on_thread == null and o.policy == null);
    try std.testing.expect(o.ocr == null and o.kept == null and o.admit == null);
}
