//! The image most tests start from, with two shards, four kernels and one chip's schedule and golden suite.
const std = @import("std");
const tfimage = @import("root.zig");
const Ed25519 = tfimage.signature.Ed25519;

pub const m5: tfimage.ChipTarget = .{ .family = .apple, .variant = 5 };

pub fn cuda(sm: u16) tfimage.ChipTarget {
    return .{ .family = .cuda, .variant = sm };
}

/// SHA-256 of `1,23,456,4294967295`, kept out of the JSON because gitleaks flags a digest beside its field name.
const reply_sha256 = "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c";

pub const suite =
    \\{"schema":"tensorfold.golden.v1","cases":[{"name":"count","prompt_ids":[1,2,3],"tokens":4,"token_sha256":"
++ reply_sha256 ++ "\"}]}";

/// Out of order on purpose, because sorting them is the builder's job.
pub const parts = [_]tfimage.Part{
    .{ .kind = .weights, .name = "model-00002-of-00002.safetensors", .source = .{ .bytes = "shard two, stored byte for byte\n" } },
    .{ .kind = .kernel, .target = cuda(121), .name = "qmm.fatbin", .source = .{ .bytes = "sm121 fatbin" } },
    .{ .kind = .tokenizer, .name = "tokenizer.json", .source = .{ .bytes = "{\"model\":{\"type\":\"BPE\"}}" } },
    .{ .kind = .kernel, .target = m5, .name = "core.metallib", .source = .{ .bytes = "m5 metallib" } },
    .{ .kind = .weights, .name = "model-00001-of-00002.safetensors", .source = .{ .bytes = "shard one, stored byte for byte\n" } },
    .{ .kind = .schedule, .target = m5, .name = "qmm.schedule", .source = .{ .bytes = "tuned for one chip" } },
    .{ .kind = .config, .name = "config.json", .source = .{ .bytes = "{\"model_type\":\"example\"}" } },
    .{ .kind = .kernel, .target = cuda(86), .name = "qmm.fatbin", .source = .{ .bytes = "sm86 fatbin" } },
    .{ .kind = .kernel, .target = cuda(80), .name = "qmm.fatbin", .source = .{ .bytes = "sm80 fatbin" } },
    .{ .kind = .golden, .target = m5, .name = "golden.json", .source = .{ .bytes = suite } },
};

pub const unsigned: tfimage.Input = .{
    .engine = "0.0.0-test",
    .model = .{ .name = "example/tiny", .revision = "0123456789abcdef0123456789abcdef01234567", .family = "example" },
    .parts = &parts,
};

pub fn signedBy(key: Ed25519.KeyPair) tfimage.Input {
    var input = unsigned;
    input.key = key;
    return input;
}

pub fn keyPair(seed: u8) !Ed25519.KeyPair {
    return Ed25519.KeyPair.generateDeterministic(@splat(seed));
}

/// Builds in a folder of its own and returns the file's bytes.
pub fn build(gpa: std.mem.Allocator, input: tfimage.Input) ![]u8 {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    _ = try tfimage.build(gpa, io, tmp.dir, "model.tfimage", input);
    return tmp.dir.readFileAlloc(io, "model.tfimage", gpa, .limited(1 << 23));
}
