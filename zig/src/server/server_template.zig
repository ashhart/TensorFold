//! Template facts a server reads once at startup: markers, effort levels, late system role, think close.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const log = @import("log.zig");
const live = @import("live.zig");
const chunk_plan = @import("chunk_plan.zig");
const reply_text = @import("reply_text.zig");
const recipient_reply = @import("recipient_reply.zig");
const model_text = @import("model_text.zig");
const late_system_fn = @import("late_system.zig").lateSystem;
const Server = @import("server.zig").Server;

pub fn finish(srv: *Server, gpa: std.mem.Allocator, io: std.Io, text: model_text.Text) !void {
    const a = srv.arena.allocator();
    srv.eos = try a.dupe(u32, text.eosIds());
    if (text.tokenId(reply_text.channel_markers.close) != null) srv.markers = reply_text.channel_markers;
    const minimax = text.tokenId(reply_text.mm_markers.close) != null;
    const mistral_think = text.tokenId(reply_text.mistral_markers.close) != null;
    if (minimax) srv.markers = reply_text.mm_markers else if (mistral_think) srv.markers = reply_text.mistral_markers else if (srv.info.reasoning_optional and std.mem.eql(u8, srv.markers.close, reply_text.think_markers.close)) srv.markers.optional = true;
    srv.close_id = text.tokenId(srv.markers.close);
    srv.think_open_id = text.tokenId(reply_text.openMarker(srv.markers));
    srv.recipients = recipient_reply.detect(text);
    const source = text.templateSource();
    srv.effort_levels = try fields.effortLevels(a, source);
    if (srv.recipients and srv.effort_levels.len > 0) srv.off_effort = fields.coerceEffort("minimal", srv.effort_levels);
    // Inkling 2's template has no enable_thinking: its off is reasoning_effort "none" (effort level 0)
    if (@import("chat_inkling2.zig").enabled(srv)) srv.off_effort = "none";
    // MiniMax-M3's template decides on its own; thinking off closes the block in the prompt (prompt.zig)
    srv.thinking_switch = minimax or std.mem.indexOf(u8, source, "enable_thinking") != null or
        std.mem.indexOf(u8, source, "thinking_mode") != null;
    srv.late_system = try late_system_fn(a, text);
    srv.needs_user_after_tool = needsUserAfterTool(source);
    if (srv.info.vision != null) {
        const template_images = templateImages(srv);
        if (!template_images) log.line("warning: --vision: the chat template writes no image placeholder for an image part, so image requests will fail; serve with --chat-template naming a template that has an image path", .{});
    }
    // Inkling 2's forced budget close ends the thought message and opens the model's text channel.
    if (@import("chat_inkling2.zig").enabled(srv)) {
        const end = text.tokenId("<|end_message|>");
        const message = text.tokenId("<|message_model|>");
        const content = text.tokenId("<|content_text|>");
        if (end != null and message != null and content != null) {
            srv.think_close = try a.dupe(u32, &.{ end.?, message.?, content.? });
            srv.think_close_end = end;
        } else srv.info.thinking_budget = false;
    } else if (text.tokenId(if (minimax) reply_text.mm_markers.close else if (mistral_think) reply_text.mistral_markers.close else "</think>")) |end| {
        const lead = try text.encode(a, "\n", false);
        const trail = try text.encode(a, "\n\n", false);
        srv.think_close = try std.mem.concat(a, u32, &.{ lead, &.{end}, trail });
        srv.think_close_end = end;
    }
    // the header a memory prompt strips, encoded only where the engine serves learning
    if (srv.info.folded_memory) srv.empty_system_prefix = text.encode(a, "<|im_start|>system\n<|im_end|>\n", false) catch &.{};
    srv.info.thinking_applicable = srv.close_id != null;
    srv.info.thinking_switch = try @import("prompt.zig").thinkingSwitch(srv);
    if (srv.info.prefill_step > 0) {
        srv.chunks = try chunk_plan.markers(srv, a, srv.info.prefill_step);
        srv.chunks.min_chunk = srv.info.prefill_min_chunk;
        srv.chunks.anchor = srv.info.prefill_anchor;
        var step: [32]u8 = undefined;
        log.line("prompt chunks of up to {s} tokens, cut at replies {d}+ tokens apart", .{ live.commas(&step, srv.info.prefill_step), srv.chunks.min_chunk });
    }
    if (srv.info.folded_memory) srv.inflight.start(gpa, io, srv);
}

/// With image input: whether a user turn holding an image part renders an image placeholder (else a startup warning).
fn templateImages(srv: *Server) bool {
    const v = srv.info.vision orelse return true;
    var arena: std.heap.ArenaAllocator = .init(srv.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: errors.Cx = .{ .a = a };
    const probe = (json.parse(a, "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,AA==\"}}, {\"type\": \"text\", \"text\": \"x\"}]}]") catch return true).ok;
    const ids = @import("prompt.zig").renderIds(srv, &cx, probe, &.{}, false, null, true) catch return true; // a render failure is the request's to report
    for (ids) |t| if (t == v.image_token) return true;
    return false;
}

/// Templates requiring a user query gain a user turn after trailing tool results replace their last user turn.
fn needsUserAfterTool(source: []const u8) bool {
    return std.mem.indexOf(u8, source, "No user query found") != null;
}
