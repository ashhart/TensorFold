//! What the HIP host reads from a family's namespace and its Loaded: names, refusals and its offer.
const std = @import("std");
const api = @import("engine_api");
const Offer = @import("hip_serve").Offer;

/// Whether `F` reads `model_type`: its own, or one of its `also_model_types`.
pub fn reads(comptime F: type, model_type: []const u8) bool {
    if (std.mem.eql(u8, model_type, F.model_type)) return true;
    if (comptime @hasDecl(F, "also_model_types")) for (F.also_model_types) |alias| {
        if (std.mem.eql(u8, model_type, alias)) return true;
    };
    return false;
}

/// Why a family without mapped-embedding support refuses an explicit --embedding-residency.
fn embeddingResidencyRefusal(comptime F: type, o: api.Open) ?[]const u8 {
    if (o.embedding_residency == null) return null;
    if (comptime @hasDecl(F, "supports_embedding_residency") and F.supports_embedding_residency) return null;
    return "--embedding-residency: this HIP family does not support embedding residency selection; serve without it";
}

/// One capability entry per model_type a family reads, aliases after its own, with `raw_text` and `decision_formats`.
pub fn list(comptime registry: anytype) []const api.Family {
    comptime {
        var count: usize = 0;
        for (registry) |F| count += 1 + if (@hasDecl(F, "also_model_types")) F.also_model_types.len else 0;
        var out: [count]api.Family = undefined;
        var i: usize = 0;
        for (registry) |F| {
            const raw = if (@hasDecl(F, "raw_text")) F.raw_text else true;
            const decide: []const []const u8 = if (@hasDecl(F, "decision_formats")) F.decision_formats else &.{};
            out[i] = .{ .model_type = F.model_type, .formats = F.formats, .raw_text = raw, .decision_formats = decide };
            i += 1;
            if (@hasDecl(F, "also_model_types")) for (F.also_model_types) |alias| {
                out[i] = .{ .model_type = alias, .formats = F.formats, .raw_text = raw, .decision_formats = decide };
                i += 1;
            };
        }
        const final = out;
        return &final;
    }
}

/// Why `F` cannot take these flags, before any load or group join: its own `refusal(o)` first, then the shared ones.
pub fn refused(comptime F: type, o: api.Open) ?[]const u8 {
    if (comptime @hasDecl(F, "refusal")) if (F.refusal(o)) |why| return why;
    if (o.rope_yarn != null) return "--rope-yarn: the native HIP engine has no YaRN rope; serve without --rope-yarn, or on CUDA";
    if (o.slide and @hasDecl(F, "slide_refusal")) return F.slide_refusal;
    if (o.mtp_confidence != null and @hasDecl(F, "confidence_refusal")) return F.confidence_refusal;
    if (embeddingResidencyRefusal(F, o)) |why| return why;
    return null;
}

/// A run's MTP floor: the flag, else the family's `mtp_confidence_rdna3_5` on one RDNA 3.5 GPU, else `fallback`.
pub fn confidenceFloor(comptime F: type, o: api.Open, rdna3_5_alone: bool, fallback: f64) f64 {
    if (o.mtp_confidence) |c| return c;
    if (comptime !@hasDecl(F, "mtp_confidence_rdna3_5")) return fallback;
    return if (rdna3_5_alone) F.mtp_confidence_rdna3_5 else fallback;
}

/// Most `--mtp-drafts` the family's head takes at `tp` ranks: its `mtp_max_drafts` on one rank, else three.
pub fn mtpMost(comptime F: type, tp: u32) u32 {
    return if (@hasDecl(F, "mtp_max_drafts") and tp == 1) F.mtp_max_drafts else 3;
}

/// Why `policy.kv == .host` is refused on `F` at `tp` ranks, or null when allowed (`kv=device` is always allowed).
pub fn kvRefused(comptime F: type, policy: @import("hip").Policy, tp: u32) ?[]const u8 {
    if (policy.kv != .host) return null;
    if (!(@hasDecl(F, "supports_kv_host") and F.supports_kv_host))
        return "kv=host is currently supported only for Flash Next on HIP; serve with kv=device";
    if (tp != 1) return "kv=host on HIP serves on one GPU (--tp 1); serve with kv=device or --tp 1";
    return null;
}

/// Why `matrix=on` cannot run on a GPU of `caps`, or null when its matrix-core tiles exist (gfx11's WMMA).
pub fn matrixRefused(comptime F: type, policy: @import("hip").Policy, caps: @import("hip").Caps) ?[]const u8 {
    if (policy.matrix != .on) return null;
    return switch (caps.matrix) {
        .wmma11 => null,
        // a family whose products are all BF16 dense ones has gfx12 tiles; the MLX affine tiles have none yet
        .wmma12 => if (@hasDecl(F, "matrix_wmma12") and F.matrix_wmma12) null else "the gfx12 matrix-core tiles (RDNA4's WMMA layout) are not implemented yet for this family",
        .none => if (caps.generation == .cdna3) "CDNA3 matrix kernels are not implemented" else "this GPU has no matrix cores",
    };
}

/// The family's offer, or the empty one (text, the host's defaults) when its Loaded carries none.
pub fn offerOf(loaded: anytype) Offer {
    return if (comptime @hasField(@TypeOf(loaded), "offer")) loaded.offer else .{};
}

/// Whether the family generates text: its offer says so and it answers no readouts.
pub fn generates(offer: Offer) bool {
    return offer.text_generation and offer.readouts == null;
}

/// Whether the family keeps prompt states (via LaneHost's store or an internal paged radix cache).
pub fn keepsPrompts(offer: Offer) bool {
    return offer.cache != null or offer.prompt_cache;
}

/// --vision asked of a model this family serves without images: it starts text-only and logs so.
pub fn textOnly(o: api.Open, offer: Offer) bool {
    return o.vision != null and offer.vision == null;
}

const Plain = struct {
    pub const model_type = "plain";
    pub const formats: []const []const u8 = &.{"mlx"};
};
const Aliased = struct {
    pub const model_type = "first";
    pub const also_model_types: []const []const u8 = &.{"second"};
    pub const formats: []const []const u8 = &.{"bf16"};
    pub const decision_formats: []const []const u8 = &.{"fp8"};
    pub const raw_text = false;
    pub fn refusal(o: api.Open) ?[]const u8 {
        return if (o.tp > 1) "--tp: this family serves one rank" else null;
    }
};

test "a family reads its own model_type and its aliases; the list has one entry each, with raw_text and decisions" {
    try std.testing.expect(reads(Plain, "plain") and !reads(Plain, "first"));
    try std.testing.expect(reads(Aliased, "first") and reads(Aliased, "second") and !reads(Aliased, "plain"));
    const families = comptime list(.{ Plain, Aliased });
    try std.testing.expectEqual(@as(usize, 3), families.len);
    try std.testing.expectEqualStrings("plain", families[0].model_type);
    try std.testing.expect(families[0].raw_text);
    try std.testing.expectEqualStrings("second", families[2].model_type);
    try std.testing.expectEqualStrings("bf16", families[2].formats[0]);
    try std.testing.expect(!families[1].raw_text and !families[2].raw_text);
    try std.testing.expectEqual(@as(usize, 0), families[0].decision_formats.len);
    try std.testing.expectEqualStrings("fp8", families[2].decision_formats[0]);
}

test "a family's own refusal comes first; --vision alone refuses nothing" {
    const many: api.Open = .{ .dir = "d", .model_type = "first", .tp = 2, .rope_yarn = 2.0 };
    try std.testing.expectEqualStrings("--tp: this family serves one rank", refused(Aliased, many).?);
    try std.testing.expect(std.mem.startsWith(u8, refused(Plain, many).?, "--rope-yarn"));
    const seen: api.Open = .{ .dir = "d", .model_type = "plain", .vision = .{} };
    try std.testing.expect(refused(Plain, seen) == null and refused(Aliased, seen) == null);
}

test "a family that answers readouts generates no text" {
    try std.testing.expect(generates(.{}) and !generates(.{ .text_generation = false }));
    try std.testing.expect(!generates(.{ .readouts = .{ .max_rows = 16384, .max_questions = 64, .max_options = 1024 } }));
}

test "explicit embedding residency is accepted only by supporting HIP families" {
    const Unsupported = struct {
        pub const model_type = "unsupported";
        pub const formats: []const []const u8 = &.{};
    };
    const Supported = struct {
        pub const model_type = "supported";
        pub const formats: []const []const u8 = &.{};
        pub const supports_embedding_residency = true;
    };
    const plain: api.Open = .{ .dir = "d", .model_type = "unsupported" };
    try std.testing.expect(refused(Unsupported, plain) == null);
    var asked = plain;
    asked.embedding_residency = .host;
    try std.testing.expectEqualStrings("--embedding-residency: this HIP family does not support embedding residency selection; serve without it", refused(Unsupported, asked).?);
    asked.model_type = "supported";
    try std.testing.expect(refused(Supported, asked) == null);
}

test "a Loaded without an offer gives the empty one; --vision with no offered images is text-only" {
    const Bare = struct { streams: usize = 1 };
    const Offering = struct { offer: Offer };
    const empty = offerOf(Bare{});
    try std.testing.expect(empty.vision == null and empty.cache == null and empty.policy == null);
    const warm = offerOf(Offering{ .offer = .{ .warm_turns = true, .policy = "fixed" } });
    try std.testing.expect(warm.warm_turns);
    try std.testing.expectEqualStrings("fixed", warm.policy.?);
    const seen: api.Open = .{ .dir = "d", .model_type = "plain", .vision = .{} };
    try std.testing.expect(textOnly(seen, empty));
    try std.testing.expect(!textOnly(.{ .dir = "d", .model_type = "plain" }, empty));
}

test "a family takes three MTP drafts unless it declares `mtp_max_drafts`, and three past one rank" {
    const Deep = struct {
        pub const mtp_max_drafts: u32 = 7;
    };
    try std.testing.expectEqual(@as(u32, 3), mtpMost(Plain, 1));
    try std.testing.expectEqual(@as(u32, 7), mtpMost(Deep, 1));
    try std.testing.expectEqual(@as(u32, 3), mtpMost(Deep, 2));
    try std.testing.expectEqual(@as(u32, 3), mtpMost(Plain, 2));
}

test "kv=host is allowed only on single-GPU families that declare supports_kv_host; kv=device stays allowed" {
    const HostKv = struct {
        pub const supports_kv_host = true;
    };
    var host_p: @import("hip").Policy = .{};
    try host_p.apply("kv=host");
    try std.testing.expect(kvRefused(Plain, .{}, 1) == null);
    try std.testing.expect(kvRefused(Plain, .{}, 2) == null);
    try std.testing.expect(kvRefused(HostKv, host_p, 1) == null);
    try std.testing.expect(std.mem.indexOf(u8, kvRefused(HostKv, host_p, 2).?, "--tp 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, kvRefused(Plain, host_p, 1).?, "kv=device") != null);
}

test "keepsPrompts is true for both LaneHost stores and internal paged prefix caches" {
    try std.testing.expect(!keepsPrompts(.{}));
    try std.testing.expect(keepsPrompts(.{ .prompt_cache = true }));
}
