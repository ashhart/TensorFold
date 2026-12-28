//! Audio cache descriptors use reserved geometry; engines receive only the original media.
const std = @import("std");
const lanes = @import("lanes");
const images = @import("cache_images.zig");
pub const vision_embed = @import("cache_vision_embed.zig");
const Image = lanes.stream.Image;
const Audio = lanes.stream.Audio;

fn descriptor(clip: Audio) Image {
    return .{ .pixels = &.{}, .at = clip.at, .tokens = clip.tokens, .gh = std.math.maxInt(u32), .gw = std.math.maxInt(u32), .hash = if (clip.hash != 0) clip.hash else samplesIdentity(clip.samples) };
}

/// A clip with no identity of its own: SHA-256 of its samples, in the 62 bits an image identity keeps.
fn samplesIdentity(samples: []const f32) u64 {
    var d: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(samples), &d, .{});
    return std.mem.readInt(u64, d[0..8], .little) & ((1 << 62) - 1);
}

/// Borrow the image-only query; allocate one scoped metadata query when audio is present.
pub fn query(a: std.mem.Allocator, pictures: []const Image, clips: []const Audio) ![]const Image {
    if (clips.len == 0) return pictures;
    const out = try a.alloc(Image, pictures.len + clips.len);
    @memcpy(out[0..pictures.len], pictures);
    for (clips, out[pictures.len..]) |clip, *slot| slot.* = descriptor(clip);
    return out;
}

pub fn release(a: std.mem.Allocator, media: []const Image, clips: []const Audio) void {
    if (clips.len > 0) a.free(media);
}

/// Match the same descriptor order as query without allocating during queue protection.
pub fn equal(kept: []const images.Identity, pictures: []const Image, clips: []const Audio, at: u32) bool {
    var n: usize = 0;
    for (pictures) |i| if (i.at < at) {
        n += 1;
    };
    if (n > kept.len or !images.equal(kept[0..n], pictures, at)) return false;
    for (clips) |clip| if (clip.at < at) {
        if (n == kept.len or !images.equal(kept[n .. n + 1], &.{descriptor(clip)}, at)) return false;
        n += 1;
    };
    return n == kept.len;
}
