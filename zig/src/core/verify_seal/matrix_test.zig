const std = @import("std");
const t = std.testing;
const a = t.allocator;
const seal = @import("seal.zig");
const matrix = @import("matrix.zig");
const tokens = [_]u32{ 7, std.math.maxInt(u32), 0 };
const bits = [_]u32{ 0, 1, 0xbf800000 };
const schema_tokens = [_]u32{ 4, 5, 6 };
const schema_bits = [_]u32{ 0x80000000, 0x80000001, 0xc0000000 };

const Fixture = struct {
    prompt: []u32,
    checkpoints: [matrix.checkpoint_count]matrix.Checkpoint,
    cells: [matrix.checkpoint_count][matrix.requirements.len]matrix.Cell,
    payload: matrix.Payload,

    fn init(self: *Fixture) !void {
        self.prompt = try a.alloc(u32, matrix.max_window_tokens);
        errdefer a.free(self.prompt);
        @memset(self.prompt, 1);
        self.payload = .{
            .scope_digest = @splat(0x23),
            .model_sha256 = @splat(0x42),
            .weight_format = .TFQ,
            .backend_id = .cpu,
            .checkpoints = &self.checkpoints,
        };
        for (&self.checkpoints, 0..) |*checkpoint, index| {
            const window = matrix.windows[index / matrix.fills.len];
            const fill = matrix.fills[index % matrix.fills.len];
            checkpoint.* = .{
                .context_window_tokens = window,
                .fill_percent = fill,
                .prompt_tokens = self.prompt[0 .. @as(usize, window) * fill / 100 - tokens.len],
                .serial = undefined,
                .schema_serial = undefined,
                .json_schema_sha256 = @splat(0x19),
                .cells = &self.cells[index],
            };
            const base: seal.Payload = .{
                .model_sha256 = self.payload.model_sha256,
                .weight_format = self.payload.weight_format,
                .backend_id = self.payload.backend_id,
                .prompt_tokens = checkpoint.prompt_tokens,
                .generated_tokens = &tokens,
                .top_logprob_bits = &bits,
            };
            checkpoint.serial = .fromSeal(try seal.build(a, base));
            var constrained = base;
            constrained.generated_tokens = &schema_tokens;
            constrained.top_logprob_bits = &schema_bits;
            checkpoint.schema_serial = .fromSeal(try seal.build(a, constrained));
            for (&self.cells[index], matrix.requirements) |*cell, required| {
                const combined = required.assertion == .schema_draft_cache_vs_serial;
                var candidate = if (combined) constrained else base;
                if (required.assertion == .drafted_vs_serial or combined) candidate.speculative_mode = .enabled;
                if (required.assertion == .cached_vs_cold or combined) candidate.kv_mode = .prefix_cache_resume;
                cell.* = .{
                    .assertion = required.assertion,
                    .chunk_tokens = required.chunk_tokens,
                    .candidate = if (required.assertion == .chunked_vs_whole)
                        checkpoint.serial
                    else
                        .fromSeal(try seal.build(a, candidate)),
                };
            }
        }
    }

    fn deinit(self: *Fixture) void {
        a.free(self.prompt);
    }

    fn reseal(self: *Fixture, checkpoint_index: usize, cell_index: usize) !void {
        const evidence = &self.cells[checkpoint_index][cell_index].candidate;
        const original = matrix.referencedSeal(self.payload, self.checkpoints[checkpoint_index], evidence.*);
        evidence.seal_sha256 = (try seal.build(a, original.payload)).digest;
    }
};

fn uncheckedReceipt(payload: matrix.Payload) !matrix.Receipt {
    const json = try std.json.Stringify.valueAlloc(a, payload, .{});
    defer a.free(json);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(json, &digest, .{});
    return .{ .payload = payload, .digest = digest };
}

fn uncheckedJson(receipt: matrix.Receipt) ![]u8 {
    const hex = std.fmt.bytesToHex(receipt.digest, .lower);
    return std.json.Stringify.valueAlloc(a, .{ .payload = receipt.payload, .sha256 = &hex }, .{});
}

fn expectRejected(json: []const u8) !void {
    if (matrix.fromJson(a, json)) |parsed| {
        parsed.deinit();
        return error.ExpectedRejection;
    } else |_| {}
}

test "complete full-window matrix has exact canonical seals and carryable owned JSON" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    try t.expectEqual(@as(usize, 36), matrix.cell_count);
    const receipt = try matrix.build(a, fixture.payload);
    const hex = std.fmt.bytesToHex(receipt.digest, .lower);
    try t.expectEqualStrings("099b38e814c141d5c0cdd63f13b356d49448169f561d4e96b212d52c42026943", &hex);
    try matrix.verify(a, receipt);
    try t.expect(matrix.canCarryReceipt(receipt, fixture.payload.scope_digest));
    var other_scope = fixture.payload.scope_digest;
    other_scope[31] ^= 1;
    try t.expect(!matrix.canCarryReceipt(receipt, other_scope));
    var tampered = receipt;
    tampered.digest[0] ^= 1;
    try t.expect(!matrix.canCarryReceipt(tampered, fixture.payload.scope_digest));
    try t.expectError(error.DigestMismatch, matrix.toJson(a, tampered));
    const json = try matrix.toJson(a, receipt);
    defer a.free(json);
    const owned = try a.dupe(u8, json);
    const parsed = matrix.fromJson(a, owned) catch |err| {
        a.free(owned);
        return err;
    };
    a.free(owned);
    defer parsed.deinit();
    const repeated = try matrix.toJson(a, parsed.receipt);
    defer a.free(repeated);
    try t.expectEqualStrings(json, repeated);
    try t.expectEqualSlices(u8, &receipt.digest, &parsed.receipt.digest);
    try t.expect(matrix.canCarryReceipt(parsed.receipt, fixture.payload.scope_digest));
    for (parsed.receipt.payload.checkpoints) |checkpoint| {
        const occupied = checkpoint.prompt_tokens.len + checkpoint.serial.generated_tokens.len;
        try t.expectEqual(@as(usize, checkpoint.context_window_tokens) * checkpoint.fill_percent / 100, occupied);
        for (checkpoint.cells) |cell| {
            const expected = if (cell.assertion == .schema_draft_cache_vs_serial)
                checkpoint.schema_serial
            else
                checkpoint.serial;
            try t.expect(try seal.compareSeals(a, matrix.referencedSeal(parsed.receipt.payload, checkpoint, expected), matrix.referencedSeal(parsed.receipt.payload, checkpoint, cell.candidate)) == .equal);
        }
    }
}

test "valid inner seals with any token or logprob drift cannot qualify or carry" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    const saved = fixture.cells[0][0];
    var changed_tokens = tokens;
    for (0..tokens.len) |index| {
        changed_tokens[index] ^= 1;
        fixture.cells[0][0].candidate.generated_tokens = &changed_tokens;
        try fixture.reseal(0, 0);
        try t.expectError(error.GeneratedTokensMismatch, matrix.build(a, fixture.payload));
        changed_tokens[index] ^= 1;
    }
    fixture.cells[0][0] = saved;
    var changed_bits = bits;
    for ([_]u32{ 1, 0x80000000, 0x00800000 }) |mask| {
        changed_bits[0] = bits[0] ^ mask;
        fixture.cells[0][0].candidate.top_logprob_bits = &changed_bits;
        try fixture.reseal(0, 0);
        try t.expectError(error.LogprobBitsMismatch, matrix.build(a, fixture.payload));
    }
    const forged = try uncheckedReceipt(fixture.payload);
    try t.expectError(error.LogprobBitsMismatch, matrix.verify(a, forged));
    try t.expect(!matrix.canCarryReceipt(forged, fixture.payload.scope_digest));
    const json = try uncheckedJson(forged);
    defer a.free(json);
    try t.expectError(error.LogprobBitsMismatch, matrix.fromJson(a, json));
    fixture.cells[0][0] = saved;
    const combined = &fixture.cells[0][matrix.requirements.len - 1].candidate;
    combined.generated_tokens = &tokens;
    combined.top_logprob_bits = &bits;
    try fixture.reseal(0, matrix.requirements.len - 1);
    try t.expectError(error.GeneratedTokensMismatch, matrix.build(a, fixture.payload));
}

test "missing duplicate reordered and mislabeled checkpoints or cells always fail closed" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    for (0..matrix.checkpoint_count) |index| {
        var payload = fixture.payload;
        payload.checkpoints = fixture.checkpoints[0..index];
        try t.expectError(error.MissingCheckpoint, matrix.build(a, payload));
        const saved = fixture.checkpoints[index];
        fixture.checkpoints[index] = fixture.checkpoints[(index + 1) % matrix.checkpoint_count];
        try t.expectError(error.InvalidCheckpoint, matrix.build(a, fixture.payload));
        fixture.checkpoints[index] = saved;
        for (0..matrix.requirements.len) |cell_index| {
            fixture.checkpoints[index].cells = fixture.cells[index][0..cell_index];
            try t.expectError(error.MissingCell, matrix.build(a, fixture.payload));
        }
        fixture.checkpoints[index] = saved;
        for (&fixture.cells[index], 0..) |*cell, cell_index| {
            const original = cell.*;
            cell.* = fixture.cells[index][(cell_index + 1) % matrix.requirements.len];
            try t.expectError(error.InvalidCell, matrix.build(a, fixture.payload));
            cell.* = original;
        }
    }
    fixture.checkpoints[0].cells = &.{};
    const forged = try uncheckedReceipt(fixture.payload);
    try t.expect(!matrix.canCarryReceipt(forged, fixture.payload.scope_digest));
    const json = try uncheckedJson(forged);
    defer a.free(json);
    try t.expectError(error.MissingCell, matrix.fromJson(a, json));
}

test "window bounds fill arithmetic empty decode and mismatched step arrays are checked before access" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    const saved = fixture.checkpoints[0];
    const candidate = &fixture.cells[0][0].candidate;
    const original = candidate.*;
    candidate.generated_tokens = &.{};
    candidate.top_logprob_bits = &.{};
    try t.expectError(error.EmptyDecode, matrix.build(a, fixture.payload));
    candidate.* = original;
    candidate.top_logprob_bits = bits[0..2];
    try t.expectError(error.InvalidStepCount, matrix.build(a, fixture.payload));
    candidate.* = original;
    candidate.generated_tokens.len = std.math.maxInt(usize);
    candidate.top_logprob_bits.len = std.math.maxInt(usize);
    try t.expectError(error.WindowOverflow, matrix.build(a, fixture.payload));
    candidate.* = original;
    candidate.generated_tokens = fixture.prompt;
    candidate.top_logprob_bits = fixture.prompt;
    try t.expectError(error.WindowOverflow, matrix.build(a, fixture.payload));
    candidate.* = original;
    fixture.checkpoints[0].prompt_tokens = saved.prompt_tokens[0 .. saved.prompt_tokens.len - 1];
    try t.expectError(error.InvalidFill, matrix.build(a, fixture.payload));
    fixture.checkpoints[0].prompt_tokens = &.{};
    try t.expectError(error.InvalidPromptLength, matrix.build(a, fixture.payload));
    fixture.checkpoints[0].prompt_tokens = fixture.prompt;
    try t.expectError(error.InvalidPromptLength, matrix.build(a, fixture.payload));
    fixture.checkpoints[0] = saved;
    for ([_]u32{ 0, 262_143, matrix.max_window_tokens + 1, std.math.maxInt(u32) }) |window| {
        fixture.checkpoints[0].context_window_tokens = window;
        try t.expectError(error.InvalidCheckpoint, matrix.build(a, fixture.payload));
    }
    fixture.checkpoints[0] = saved;
    for ([_]u8{ 0, 49, 51, 99, 101, 255 }) |fill| {
        fixture.checkpoints[0].fill_percent = fill;
        try t.expectError(error.InvalidCheckpoint, matrix.build(a, fixture.payload));
    }
    fixture.checkpoints[0] = saved;
    fixture.payload.schema = 1;
    try t.expectError(error.UnsupportedSchema, matrix.build(a, fixture.payload));
}

test "canonical seals bind shared identity prompts provenance and every evidence digest" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    var payload = fixture.payload;
    payload.model_sha256[0] ^= 1;
    try t.expectError(error.DigestMismatch, matrix.build(a, payload));
    payload = fixture.payload;
    payload.weight_format = .bf16;
    try t.expectError(error.DigestMismatch, matrix.build(a, payload));
    payload = fixture.payload;
    payload.backend_id = .cuda;
    try t.expectError(error.DigestMismatch, matrix.build(a, payload));
    fixture.prompt[0] ^= 1;
    try t.expectError(error.DigestMismatch, matrix.build(a, fixture.payload));
    fixture.prompt[0] ^= 1;
    for (0..matrix.requirements.len) |index| {
        const evidence = &fixture.cells[0][index].candidate;
        evidence.seal_sha256[0] ^= 1;
        try t.expectError(error.DigestMismatch, matrix.build(a, fixture.payload));
        evidence.seal_sha256[0] ^= 1;
    }
    fixture.checkpoints[0].serial.seal_sha256[0] ^= 1;
    try t.expectError(error.DigestMismatch, matrix.build(a, fixture.payload));
    fixture.checkpoints[0].serial.seal_sha256[0] ^= 1;
    fixture.checkpoints[0].schema_serial.seal_sha256[0] ^= 1;
    try t.expectError(error.DigestMismatch, matrix.build(a, fixture.payload));
}

test "wrong execution modes nonfinite logprobs and nonstandard chunks are refused" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    for (0..matrix.requirements.len) |index| {
        const saved = fixture.cells[0][index];
        fixture.cells[0][index].candidate.kv_mode = if (saved.candidate.kv_mode == .fresh) .prefix_cache_resume else .fresh;
        try fixture.reseal(0, index);
        try t.expectError(error.InvalidMode, matrix.build(a, fixture.payload));
        fixture.cells[0][index] = saved;
        fixture.cells[0][index].candidate.speculative_mode = if (saved.candidate.speculative_mode == .enabled) .disabled else .enabled;
        try fixture.reseal(0, index);
        try t.expectError(error.InvalidMode, matrix.build(a, fixture.payload));
        fixture.cells[0][index] = saved;
        fixture.cells[0][index].chunk_tokens += 1;
        try t.expectError(error.InvalidCell, matrix.build(a, fixture.payload));
        fixture.cells[0][index] = saved;
    }
    fixture.checkpoints[0].serial.kv_mode = .prefix_cache_resume;
    try t.expectError(error.InvalidMode, matrix.build(a, fixture.payload));
    fixture.checkpoints[0].serial.kv_mode = .fresh;
    fixture.checkpoints[0].schema_serial.speculative_mode = .enabled;
    try t.expectError(error.InvalidMode, matrix.build(a, fixture.payload));
    fixture.checkpoints[0].schema_serial.speculative_mode = .disabled;
    for ([_]u32{ 0x7f800000, 0xff800000, 0x7fc00000 }) |nonfinite| {
        var invalid = bits;
        invalid[0] = nonfinite;
        fixture.cells[0][0].candidate.top_logprob_bits = &invalid;
        try t.expectError(error.NonFiniteLogprob, matrix.build(a, fixture.payload));
    }
}

test "archive parser rejects truncation tampering alternative encodings and unknown or duplicate fields" {
    var fixture: Fixture = undefined;
    try fixture.init();
    defer fixture.deinit();
    const receipt = try matrix.build(a, fixture.payload);
    const json = try matrix.toJson(a, receipt);
    defer a.free(json);
    try expectRejected(json[0 .. json.len - 1]);
    const changed = try a.dupe(u8, json);
    defer a.free(changed);
    changed[changed.len - 3] = if (changed[changed.len - 3] == '0') '1' else '0';
    try t.expectError(error.DigestMismatch, matrix.fromJson(a, changed));
    @memcpy(changed, json);
    const scope_at = std.mem.indexOf(u8, changed, "\"scope_digest\":[35").? + "\"scope_digest\":[".len;
    changed[scope_at + 1] = '6';
    try t.expectError(error.DigestMismatch, matrix.fromJson(a, changed));
    const reordered = try std.fmt.allocPrint(a, "{{\"sha256\":\"{s}\",\"payload\":{s}}}", .{
        std.fmt.bytesToHex(receipt.digest, .lower), json["{\"payload\":".len..std.mem.lastIndexOf(u8, json, ",\"sha256\":").?],
    });
    defer a.free(reordered);
    try t.expectError(error.NonCanonicalJson, matrix.fromJson(a, reordered));
    const padded = try std.fmt.allocPrint(a, " {s}", .{json});
    defer a.free(padded);
    try t.expectError(error.NonCanonicalJson, matrix.fromJson(a, padded));
    @memcpy(changed, json);
    for (changed[changed.len - 66 .. changed.len - 2]) |*char| char.* = std.ascii.toUpper(char.*);
    try t.expectError(error.NonCanonicalJson, matrix.fromJson(a, changed));
    const prefix = "{\"payload\":{";
    for ([_][]const u8{ "\"schema\":2,", "\"unexpected\":0," }) |insert| {
        const invalid = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ prefix, insert, json[prefix.len..] });
        defer a.free(invalid);
        try expectRejected(invalid);
    }
    for ([_][]const u8{ "{}", "null", "{", "[]" }) |invalid| try expectRejected(invalid);
}

fn rejectionTrial(allocator: std.mem.Allocator, json: []const u8) !void {
    if (matrix.fromJson(allocator, json)) |parsed| {
        parsed.deinit();
        return error.ExpectedRejection;
    } else |err| switch (err) {
        error.MissingCheckpoint => {},
        else => return err,
    }
}

test "allocation failures release partially parsed archive storage" {
    const payload: matrix.Payload = .{
        .scope_digest = @splat(0),
        .model_sha256 = @splat(0),
        .weight_format = .TFQ,
        .backend_id = .cpu,
        .checkpoints = &.{},
    };
    const json = try uncheckedJson(try uncheckedReceipt(payload));
    defer a.free(json);
    try t.checkAllAllocationFailures(a, rejectionTrial, .{json});
}
