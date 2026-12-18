//! Which checkpoint a config.json names, read without refusing: Cohere ASR v2, its v1, or a model of another family.
const std = @import("std");
const cfg = @import("config.zig");

/// `other` is every model this family does not claim, malformed JSON included, so no other family's path changes.
pub const Kind = enum { v2, v1, conflicting, other };

pub const v1_model_type = "cohere_asr";
pub const v1_architecture = "CohereAsrForConditionalGeneration";
pub const encoder_model_type = "cohere_asr_v2_encoder";

/// The markers config.json can carry; each is null when absent or not a string.
pub const Marks = struct {
    model_type: ?[]const u8 = null,
    architecture: ?[]const u8 = null,
    encoder_model_type: ?[]const u8 = null,

    /// v2 when every present marker names v2, v1 when every one names v1, conflicting when they disagree.
    pub fn kind(m: Marks) Kind {
        var v2 = false;
        var v1 = false;
        var foreign = false;
        if (m.model_type) |s| {
            if (eql(s, cfg.model_type)) v2 = true else if (eql(s, v1_model_type)) v1 = true else foreign = true;
        }
        if (m.architecture) |s| {
            if (eql(s, cfg.architecture)) v2 = true else if (eql(s, v1_architecture)) v1 = true else foreign = true;
        }
        if (m.encoder_model_type) |s| {
            if (eql(s, encoder_model_type)) v2 = true else foreign = true;
        }
        if (!v2 and !v1) return .other;
        if (v2 and v1) return .conflicting;
        return if (foreign) .conflicting else if (v2) .v2 else .v1;
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn string(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// The markers of a parsed config.json object; one listed architecture is read, a list of several reads as foreign.
pub fn marks(root: std.json.Value) Marks {
    if (root != .object) return .{};
    const o = root.object;
    var m: Marks = .{ .model_type = string(o, "model_type") };
    if (o.get("architectures")) |v| if (v == .array and v.array.items.len > 0) {
        const first = v.array.items[0];
        m.architecture = if (v.array.items.len == 1 and first == .string) first.string else "(several)";
    };
    if (o.get("encoder_config")) |v| if (v == .object) {
        m.encoder_model_type = string(v.object, "model_type");
    };
    return m;
}

/// The kind config.json names; text that does not parse is `other`, left for the families that read it to refuse.
pub fn detect(gpa: std.mem.Allocator, json: []const u8) error{OutOfMemory}!Kind {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .other,
    };
    defer parsed.deinit();
    return marks(parsed.value).kind();
}

/// The one-line refusal a serving path gives a claimed kind; null for `other`, which this family leaves alone.
pub fn refusal(k: Kind) ?[]const u8 {
    return switch (k) {
        .v2 => "cohere_asr_v2: config, tensor and front-end admission run on the host only; no engine serves it yet",
        .v1 => "cohere_asr: Cohere ASR v1 is not implemented; its layout differs from cohere_asr_v2",
        .conflicting => "config.json names Cohere ASR and another model at once; model_type, architectures and " ++
            "encoder_config.model_type must agree",
        .other => null,
    };
}
