//! The startup generation's own text identity (#4816): `--allow-switch` on a server whose text was not pre-resolved.
const std = @import("std");
const api = @import("engine_api");
const model_text = @import("model_text.zig");
const model_switch = @import("model_switch.zig");
const install_mod = @import("model_switch_install.zig");
const cli_args = @import("cli_args.zig");
const drain_test = @import("drain_test.zig");
const Harness = @import("idle_unload_test.zig").Harness;
const t = std.testing;

/// A served text with a real template and EOS: the fixture's bytes-as-tokens engine, over these two answers.
const Text = struct {
    fn templateSource(_: *anyopaque) []const u8 {
        return "start {{ messages }} end";
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{0};
    }
    /// `base`'s text with this template and EOS: the two values `capture` copies out of it.
    fn of(base: model_text.Text, vtable: *model_text.Text.VTable) model_text.Text {
        vtable.* = base.vtable.*;
        vtable.template_source = templateSource;
        vtable.eos_ids = eosIds;
        var out = base;
        out.vtable = vtable;
        return out;
    }
};

test "switch: install copies the captured startup text before its scratch dies" {
    var h: Harness = .{};
    defer h.deinit();
    try h.setup(3600);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // a Clef checkpoint: its pretokenize regex is identity that only `capture` reads from the folder
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"stub\",\"eos_token_id\":0}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "joint_head_config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer_config.json", .data = "{\"pretokenize_regex\":\"a+b\"}" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var text_stub: drain_test.TestText = .{};
    var vtable: model_text.Text.VTable = undefined;
    const text = Text.of(text_stub.text(), &vtable);
    var args: cli_args.Args = .{ .allow_switch = &.{"model-a"} };
    args.no_drafts = true;
    const srv = h.srv.?;
    // no pre-resolved identity: the real `switch_text.capture` path, and its scratch must outlive `gen.adopt`
    install_mod.install(srv, null, args, h.reopen(), .{ .served = "model-a", .dir = dir, .model_type = "stub", .text = text });
    const sw = srv.switch_state orelse return error.SwitchNotInstalled;
    defer install_mod.detach(srv);
    // the captured values arrive whole: template, EOS and the regex that only lives in the folder's config
    try t.expectEqualStrings("start {{ messages }} end", sw.live.template);
    try t.expectEqualSlices(u32, &.{0}, sw.live.eos);
    try t.expectEqualStrings("a+b", sw.live.extra);
    // and the generation owns its own copies of them, made while that scratch was still alive
    try t.expectEqualStrings("start {{ messages }} end", sw.gen.?.text.template);
    try t.expectEqualSlices(u32, &.{0}, sw.gen.?.text.eos);
    try t.expectEqualStrings("a+b", sw.gen.?.text.extra);
    try t.expect(!std.mem.eql(u8, &sw.live.structure, &@as([32]u8, @splat(0))));
    try t.expectEqual(@as(u64, 0), sw.live.tokenizer[0]); // no tokenizer identity was named
    // the status surfaces answer from that generation
    try t.expectEqual(@as(usize, 1), model_switch.modelIds(sw).len);
    try t.expectEqualStrings("model-a", model_switch.modelIds(sw)[0]);
    const obj = try model_switch.object(a, sw);
    try t.expectEqualStrings("ready", obj.strField("state").?);
    try t.expectEqualStrings("model-a", obj.strField("model").?);
    try t.expect(obj.get("problem") == null);
}
