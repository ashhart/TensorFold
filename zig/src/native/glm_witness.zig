//! The execution witness's GLM-5.3-Flash path on Metal: one Mac, MLX 4-bit/64, no drafting.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const glm = @import("tensorfold").glm;
const disk_identity = @import("disk_identity.zig");
const weights_witness = @import("weights_witness.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const field = weights_witness.field;

/// The single-Mac BF16 affine 4-bit/64 GLM-5.3-Flash path (`glm5_next`, 45 backbone layers, no TFQ).
pub const flash_path = "glm5_3-flash/metal/tp1/mlx-q4g64/text";

/// After the load: the path GLM-5.3-Flash's whole backbone takes on Metal, or null (unsupported_path).
pub fn pathOf(c: glm.config.Config, native_q4g64: bool, has_tfq3: bool) ?[]const u8 {
    if (!native_q4g64 or has_tfq3 or c.dsa or c.exl3 or c.fitq or c.activation != .bf16) return null;
    if (c.loop.body != 0 or c.tp != 1 or c.own[0] != 0 or c.own[1] != c.experts) return null;
    if (c.inter[0] != 0 or c.inter[1] != c.moe_inter) return null;
    if (c.run != c.layers or c.layers != 45 or c.hidden != 4096 or c.vocab != 154880) return null;
    if (c.dense_layers != 3 or c.dense_inter != 12288 or c.experts != 288 or c.topk != 8) return null;
    if (c.moe_inter != 2048 or c.shared_inter != 2048 or c.kda_heads != 64 or c.kda_dim != 128 or c.conv != 4) return null;
    if (c.mla_heads != 64 or c.nope != 256 or c.v_dim != 256 or c.q_lora != 1536 or c.kv_lora != 512 or c.rope != 0) return null;
    if (c.i_heads != 32 or c.i_dim != 128 or c.i_topk != 2048 or c.kpool != 4 or c.hc != 4 or c.sinkhorn != 20) return null;
    return flash_path;
}

/// What the Metal GLM path binds beside the weights: the libraries the load built, this Mac and its serving facts.
pub const Glm = struct {
    pub const domain = "tensorfold metal glm engine witness v1";
    built: ?mtl.built.Built = null,
    kernels: [32]u8 = @splat(0),
    device: []const u8 = "",
    tensor_units: bool = false,
    profile: disk_identity.Profile = .{ .family = "glm5_next", .backend = "metal" },
    /// context window, lanes, chunk rows, paged pool flag, pool cap, fused route, mtp, dflash, draft head, srpt.
    words: [10]u64 = @splat(0),

    pub fn stamp(_: *Glm, _: Allocator, _: std.Io, _: *std.ArrayList([]const u8)) !void {}

    pub fn keep(b: *const Glm, h: *Sha256, _: Allocator, _: std.Io) !void {
        field(h, &b.kernels);
        field(h, b.device);
        const flags = [_]u8{@intFromBool(b.tensor_units)};
        field(h, &flags);
        disk_identity.profile(h, b.profile);
    }

    pub fn tail(b: *const Glm) []const u8 {
        return std.mem.sliceAsBytes(&b.words);
    }
};

pub const Witness = weights_witness.Witness(Glm);

/// Before load: opt-in flag, one Mac, text, no speed-up, no external drafter, vision, learning or steering.
pub fn wanted(o: api.Open) bool {
    return weights_witness.wanted(o) and o.speed_up == null;
}

/// Before load: stamps every weight file and watches the libraries the load builds; null when `o` is off the path.
pub fn begin(gpa: Allocator, io: std.Io, o: api.Open) error{OutOfMemory}!?*Witness {
    if (!wanted(o)) return null;
    const w = try Witness.openOrFailed(gpa, io, o.dir, .{ .profile = .{ .family = o.model_type, .backend = "metal" } });
    if (w.stamps.len == 0) return w; // hash_failed already: nothing to watch
    w.backend.built = .init(w.arena.allocator());
    _ = w.backend.built.?.watch(); // refused while another load is watched: then void, and `bind` leaves the path
    return w;
}

/// Stops watching builds, after any report in flight; null when the record is not whole or the watch was lost.
fn stopWatching(w: *Witness) ?[32]u8 {
    const b = if (w.backend.built) |*b| b else return null;
    return b.stop();
}

/// The facts the host gives once loaded, given directly for the undrafted GLM-5.3-Flash path.
pub fn set(w: *Witness, path: []const u8, kernel_digest: [32]u8, device: []const u8, tensor_units: bool, words: [10]u64) void {
    w.path = path;
    w.backend.kernels = kernel_digest;
    w.backend.device = device;
    w.backend.tensor_units = tensor_units;
    w.backend.words = words;
}

/// Backbone-only 4-bit/64 nativeness check, independent of loaded MTP/drafting weights.
fn nativeBackbone(w: *const glm.weights.Weights, c: *const glm.config.Config) bool {
    var base = w.*;
    base.mtp = null;
    return glm.weights.native(&base, c);
}

/// Post-load binding: refuses pair/vision/learned/off-geometry, and marks loaded MTP/DFlash as feature_excluded.
pub fn bind(w: *Witness, h: anytype) bool {
    const watched = if (w.backend.built != null) stopWatching(w) else null;
    const e = h.eng;
    if (e.ep != null or e.vision != null or h.learned != null) return false;
    const drafted = e.hasMtp() or e.w.mtp != null or e.w.draft_head != null or e.dflash != null;
    const native_q4g64 = if (drafted) nativeBackbone(e.w, &e.c) else glm.weights.native(e.w, &e.c);
    const path = pathOf(e.c, native_q4g64, e.w.has_tfq3) orelse return false;
    if (drafted) {
        w.path = path;
        w.state = .{ .unknown = .feature_excluded };
        w.begun = true;
        std.log.warn("execution witness: this engine loaded its MTP head or a drafter; the witness reads feature_excluded (serve with --no-drafts)", .{});
        return true;
    }
    const kernels: [32]u8 = if (w.backend.built == null) @splat(0) else watched orelse return false;
    const name = w.arena.allocator().dupe(u8, std.mem.span(e.device.name())) catch return false;
    const words = [10]u64{
        h.host.info_.context_window,
        h.host.info_.lanes,
        e.chunk_rows,
        @intFromBool(h.slots.pool != null),
        if (h.slots.pool != null) glm.pool.capacity(&h.slots) else e.s.cap,
        @intFromBool(e.fused_route),
        @intFromBool(e.hasMtp()),
        @intFromBool(e.dflash != null),
        @intFromBool(e.w.draft_head != null),
        @intFromBool(h.host.srpt.on),
    };
    set(w, path, kernels, name, e.device.tensorUnits(), words);
    return true;
}

/// A loaded host and the witness it took onto the path, closed together.
const Served = struct {
    gpa: Allocator,
    host: *anyopaque,
    closeHost: *const fn (*anyopaque) void,
    witness: *Witness,

    fn close(ctx: *anyopaque) void {
        const s: *Served = @ptrCast(@alignCast(ctx));
        s.witness.close();
        s.closeHost(s.host);
        s.gpa.destroy(s);
    }
};

/// The engine to serve: with the witness's facts when it is on the path, else `h` alone (`unsupported_path`).
pub fn serve(gpa: Allocator, h: anytype, closeHost: *const fn (*anyopaque) void, witness: ?*Witness) error{OutOfMemory}!api.Opened {
    const plain: api.Opened = .{ .engine = h.engine(), .close = closeHost, .ctx = h };
    const w = witness orelse return plain;
    if (!bind(w, h)) return plain;
    const s = try gpa.create(Served);
    s.* = .{ .gpa = gpa, .host = h, .closeHost = closeHost, .witness = w };
    h.host.info_.witness = w.source();
    w.adopted = true;
    return .{ .engine = h.engine(), .close = Served.close, .ctx = s };
}

/// A witness the host did not adopt (a refusal, a failure or another path), its watch stopped and freed.
pub fn release(w: ?*Witness) void {
    const x = w orelse return;
    if (x.adopted) return;
    _ = stopWatching(x);
    x.close();
}

test {
    _ = @import("glm_witness_test.zig");
}
