//! What a served model takes as input, decided once at startup: /v1/models' input_types and the refusals read it.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");

/// Images with --vision; videos when the model offers them and this server can decode them; audio with an encoder.
pub const Inputs = struct {
    image: bool = false,
    video: bool = false,
    audio: bool = false,

    pub fn of(vision: ?api.Vision, video_decoder: bool, audio: bool) Inputs {
        const v = vision orelse return .{ .audio = audio };
        return .{ .image = true, .video = v.video != null and video_decoder, .audio = audio };
    }

    /// `["text"]`, then "image", "video" and "audio" when taken, in that order.
    pub fn value(i: Inputs, a: std.mem.Allocator) std.mem.Allocator.Error!json.Value {
        const out = try a.alloc(json.Value, 1 + @as(usize, @intFromBool(i.image)) + @intFromBool(i.video) + @intFromBool(i.audio));
        out[0] = .{ .string = "text" };
        var n: usize = 1;
        inline for (.{ "image", "video", "audio" }) |name| if (@field(i, name)) {
            out[n] = .{ .string = name };
            n += 1;
        };
        return .{ .array = out };
    }
};

pub fn videoAsImages(vision: ?api.Vision) bool {
    return if (vision) |v| if (v.video) |o| o.as_images else false else false;
}

const bounded_missing = @import("videos.zig").bounded_missing;

/// At startup: whether libtfvideo loads for `vision`'s videos, by the loader each video uses, which keeps its answer.
pub fn decodes(vision: ?api.Vision) bool {
    const offer = (vision orelse return false).video orelse return false;
    const quiet = @import("sys").optional_libraries.atBoundary();
    defer quiet.deinit();
    if (offer.as_images) {
        if (api.tfvideo.boundedAvailable()) return true;
        @import("log.zig").line("--vision: {s}", .{bounded_missing});
        return false;
    }
    if (api.tfvideo.version() != null) return true;
    const message = @import("sys").optional_libraries.spec(.video).message;
    @import("log.zig").line("--vision: {s}; video_url parts are refused and /v1/models lists no video", .{message});
    return false;
}

/// At startup: the video decoder (none: video parts are a 400, never a 500) and the audio locator's token (audio.zig).
pub fn start(srv: anytype) !void {
    srv.video_decoder = (!videoAsImages(srv.info.vision) or srv.text.native_deepseek) and decodes(srv.info.vision);
    try @import("audio.zig").bindLocator(&srv.info, srv.text);
}

/// The media a request may carry: the template's vision and PDF, and the inputs /v1/models publishes.
pub fn media(srv: anytype) @import("messages.zig").Media {
    var result = @import("messages.zig").Media.ofVision(srv.info.vision, srv.config.vision_pdf);
    const taken = Inputs.of(srv.info.vision, srv.video_decoder, srv.info.audio != null);
    result.images = taken.image;
    result.videos = taken.video;
    if (videoAsImages(srv.info.vision) and !taken.video)
        result.video_unavailable = if (srv.text.native_deepseek) bounded_missing else "DeepSeek video input requires the native chat template";
    result.audio = taken.audio;
    result.native_deepseek = srv.text.native_deepseek;
    result.image_bytes = srv.config.vision_limits.byteLimits();
    return result;
}
