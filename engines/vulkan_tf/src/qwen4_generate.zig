//! Standalone Qwen4's short generation check uses the standalone tokenizer and Vulkan graph.
const std = @import("std");
const ultra = @import("root").qwen4_ultra;
const os = @import("os.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

const Print = struct {
    tokenizer: *const Tokenizer,

    pub fn token(p: Print, id: u32) !bool {
        if (id == p.tokenizer.eos_id or id == p.tokenizer.piece_to_id.get(p.tokenizer.turnEndToken())) return false;
        os.writeStdout(p.tokenizer.decodeToken(id));
        return true;
    }
};

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    var prompt: []const u8 = "The capital of France is";
    var tokenizer_flag: ?[]const u8 = null;
    var options: ultra.Options = .{ .context = 8192, .max_tokens = 16, .device = null, .budget = null };
    var i: usize = 0;
    while (i < flags.len) : (i += 1) {
        const flag = flags[i];
        if (std.mem.eql(u8, flag, "--no-chat")) continue;
        if (i + 1 == flags.len) return error.Qwen4VulkanFlagValue;
        i += 1;
        const value = flags[i];
        if (std.mem.eql(u8, flag, "--prompt") or std.mem.eql(u8, flag, "-p")) prompt = value else if (std.mem.eql(u8, flag, "--qwen4-tokenizer")) {
            tokenizer_flag = value;
        } else if (std.mem.eql(u8, flag, "--max-context")) {
            options.context = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-m")) {
            options.max_tokens = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            options.device = try std.fmt.parseInt(u32, value, 10);
        } else if (std.mem.eql(u8, flag, "--budget-gib")) {
            options.budget = try std.math.mul(u64, 1 << 30, try std.fmt.parseInt(u64, value, 10));
        } else if (std.mem.eql(u8, flag, "--temp") or std.mem.eql(u8, flag, "--temperature")) {
            if (try std.fmt.parseFloat(f32, value) != 0) return error.Qwen4VulkanGreedyOnly;
        } else return error.Qwen4VulkanUnsupportedFlag;
    }
    // the checkpoint's own tokenizer (or its tokenizer/ folder) first; --qwen4-tokenizer only where it has none
    const tokenizer_dir = try ultra.Text.tokenizerPath(a, io, dir, tokenizer_flag);
    defer a.free(tokenizer_dir);
    var tokenizer = try Tokenizer.load(a, tokenizer_dir);
    defer tokenizer.deinit();
    const prompt_ids = try tokenizer.encode(a, prompt);
    defer a.free(prompt_ids);
    var problem: ultra.Problem = .{};
    ultra.generate(a, io, dir, prompt_ids, options, &problem, Print{ .tokenizer = &tokenizer }) catch |err| {
        if (problem.len != 0) std.log.err("{s}", .{problem.name()});
        return err;
    };
    os.writeStdout("\n");
    return 0;
}
