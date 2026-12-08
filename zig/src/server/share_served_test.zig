//! TF_KV_SHARE on the served path: a host whose family keeps prompts as pool pages offers its store to the server.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const chat = @import("chat.zig");
const openai = @import("openai.zig");
const t = std.testing;

const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

const turns =
    \\[{"role":"system","content":"You are a careful agent."},{"role":"user","content":"Read the log."},
    \\{"role":"assistant","content":"It says eleven."},{"role":"user","content":"And the next one?"}]
;

/// What a server over `e` renders for the chat: its message starts, or the refusal of a salted request.
fn render(alloc: std.mem.Allocator, e: api.Engine, salted: bool) ![]const u32 {
    const family = @import("thinking_family_fixture.zig");
    var files = try family.init(t.allocator, t.io, @embedFile("fixtures/control_tokens/chatml.jinja"), "{}", "qwen3_5");
    defer files.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    const srv = try Server.init(alloc, t.io, e, hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    var cx: errors.Cx = .{ .a = alloc };
    const body = try json.newObject(alloc);
    try body.put(alloc, "messages", (try json.parse(alloc, turns)).ok);
    try body.put(alloc, "max_tokens", try json.intValue(alloc, 1));
    if (salted) try body.put(alloc, "cache_salt", .{ .string = "tenant" });
    const input = try openai.chatInput(srv, &cx, .{ .object = body });
    const prepared = try chat.prepare(srv, &cx, input, Never{});
    defer srv.release(prepared.preparing, prepared.request);
    try t.expectEqual(salted, prepared.request.salted);
    return alloc.dupe(u32, prepared.request.message_starts);
}

test "share served: a share store's host offers a prompt cache, so chats render message starts; salts where it keys by them" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var cfg = try lanes.Config.init(t.allocator, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(t.allocator);
    var target: lanes.fake.Fake = .{ .gpa = t.allocator };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(t.allocator, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 1, .context_window = 4096 });
    try host.start();
    defer host.stop();
    try t.expect(!host.engine().info().prompt_cache and !host.engine().info().cache_salt); // no store: none offered
    try t.expectEqual(@as(usize, 0), (try render(alloc, host.engine(), false)).len);
    host.share_store = .{ .salted = false }; // a family keying by its words alone
    try t.expect(host.engine().info().prompt_cache and !host.engine().info().cache_salt);
    try t.expectError(error.Refused, render(alloc, host.engine(), true));
    host.share_store = .{ .salted = true };
    try t.expect(host.engine().info().prompt_cache and host.engine().info().cache_salt);
    const starts = try render(alloc, host.engine(), true);
    try t.expect(starts.len >= 3); // the user's, the reply's and the next user's
    try t.expect(std.sort.isSorted(u32, starts, {}, std.sort.asc(u32)) and starts[0] > 0);
}
