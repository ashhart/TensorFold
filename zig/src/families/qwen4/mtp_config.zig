//! Whether a Qwen4 config's MTP head is the one the native drafter runs; plain decoding never asks.
const std = @import("std");
const cfg = @import("config.zig");
const f = @import("fields.zig");

/// Null: exactly one full-attention MTP layer on the model's own embeddings, RoPE and final hidden rows.
pub fn refusal(c: *const cfg.Config) ?[]const u8 {
    if (c.mtp_layers == 0) return "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)";
    if (c.experts == 0) return "MTP drafting needs a routed Qwen4 checkpoint";
    if (c.mtp_layers != 1) return "mtp_num_hidden_layers must be 1";
    if (c.text.get("mtp_use_dedicated_embeddings")) |v| if (!(v == .null or (v == .bool and !v.bool)))
        return "mtp_use_dedicated_embeddings must be false";
    const m = c.text.get("mtp") orelse return null;
    if (m == .null) return null;
    if (m != .object) return "mtp must be an object";
    if (m.object.get("num_hidden_layers")) |v| if (!(v == .integer and v.integer == 1)) return "mtp.num_hidden_layers must be 1";
    if (m.object.get("layer_types")) |v| if (v != .array or v.array.items.len != 1 or !f.word(v.array.items[0], "full_attention"))
        return "mtp.layer_types must be [full_attention]";
    if (m.object.get("rope_theta")) |v| {
        var p: cfg.Problem = .{};
        const theta = f.number(v, "mtp.rope_theta", &p) catch return "mtp.rope_theta must be a number";
        if (theta != c.theta) return "mtp.rope_theta must equal the model's rope_theta";
    }
    if (m.object.get("mtp_use_hidden_state_from_layer")) |v| if (v != .null) return "mtp.mtp_use_hidden_state_from_layer must be null";
    return null;
}

test "Qwen4 MTP config: the published head is admitted; any other shape names its field" {
    const a = std.testing.allocator;
    const Case = struct { mtp: []const u8, want: ?[]const u8 };
    const cases = [_]Case{
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"hybrid\": true, \"layer_types\": [\"full_attention\"], \"num_hidden_layers\": 1, \"rope_theta\": 10000, \"mtp_use_hidden_state_from_layer\": null}, \"mtp_use_dedicated_embeddings\": false", .want = null },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1", .want = null },
        .{ .mtp = "\"mtp_num_hidden_layers\": 0", .want = "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 2", .want = "mtp_num_hidden_layers must be 1" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp_use_dedicated_embeddings\": true", .want = "mtp_use_dedicated_embeddings must be false" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}", .want = "mtp.layer_types must be [full_attention]" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"rope_theta\": 1}", .want = "mtp.rope_theta must equal the model's rope_theta" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"num_hidden_layers\": 2}", .want = "mtp.num_hidden_layers must be 1" },
        .{ .mtp = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"mtp_use_hidden_state_from_layer\": 3}", .want = "mtp.mtp_use_hidden_state_from_layer must be null" },
    };
    for (cases) |case| {
        const text = try @import("mtp_fixture.zig").config(a, case.mtp);
        defer a.free(text);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        const got = refusal(&c);
        if (case.want) |want| try std.testing.expectEqualStrings(want, got.?) else try std.testing.expect(got == null);
    }
}
