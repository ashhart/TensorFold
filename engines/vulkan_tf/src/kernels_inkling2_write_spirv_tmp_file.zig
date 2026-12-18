//! kernels inkling2 implementation.
const builtin = @import("builtin");
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const spirv_val_c_io = module_owner.spirv_val_c_io;
var tmp_serial = std.atomic.Value(u32).init(0);

/// Numeric process ID across POSIX (`pid_t`) and Windows (`DWORD`), avoiding pointer-typed handle formatting.
pub fn processId() u64 {
    if (builtin.os.tag == .windows) return @intCast(std.os.windows.GetCurrentProcessId());
    return @intCast(std.c.getpid());
}

/// A fresh `/tmp/vktf_ink2_<tag>_<pid>_<n>.spv` for this process and call; `tag` is limited to `[A-Za-z0-9_]`.
pub fn tmpPath(a: std.mem.Allocator, tag: []const u8) ![:0]u8 {
    if (tag.len == 0) return error.TempFileNameInvalid;
    for (tag) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '_') return error.TempFileNameInvalid;
    const n = tmp_serial.fetchAdd(1, .monotonic);
    return std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_{s}_{d}_{d}.spv", .{ tag, processId(), n }, 0);
}

/// `s` as one POSIX shell word: single-quoted, each embedded quote closed, escaped and reopened.
pub fn shellWord(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '\'');
    for (s) |ch| if (ch == '\'') try out.appendSlice(a, "'\\''") else try out.append(a, ch);
    try out.append(a, '\'');
    return out.toOwnedSlice(a);
}

/// Writes `words` and closes `fp`: a short write or a close whose flush fails is a write failure.
fn writeOpened(fp: *anyopaque, words: []const u32) !void {
    const raw = std.mem.sliceAsBytes(words);
    const written = spirv_val_c_io.fwrite(raw.ptr, 1, raw.len, fp);
    const closed = spirv_val_c_io.fclose(fp) == 0;
    if (written != raw.len or !closed) return error.TempFileWriteFailed;
}

/// Creates `path` exclusively (an existing file or link there is refused) and writes `words`; the caller removes it.
pub fn writeSpirvTmpFile(path: [*:0]const u8, words: []const u32) !void {
    try writeOpened(spirv_val_c_io.fopen(path, "wbx") orelse return error.TempFileOpenFailed, words);
}

/// Writes `words` to a fresh temp file and runs `tool` on it with `args`; the file this call created is always removed.
pub fn runOnTmpFile(a: std.mem.Allocator, tool: []const u8, tag: []const u8, words: []const u32, args: []const u8, tail: []const u8) !c_int {
    const path = try tmpPath(a, tag);
    defer a.free(path);
    const tool_word = try shellWord(a, tool);
    defer a.free(tool_word);
    const path_word = try shellWord(a, path);
    defer a.free(path_word);
    const cmd = try std.fmt.allocPrintSentinel(a, "{s} {s} {s}{s}", .{ tool_word, args, path_word, tail }, 0);
    defer a.free(cmd);
    const fp = spirv_val_c_io.fopen(path.ptr, "wbx") orelse return error.TempFileOpenFailed;
    defer _ = spirv_val_c_io.remove(path.ptr);
    try writeOpened(fp, words);
    return spirv_val_c_io.system(cmd.ptr);
}

pub fn spirvValSupportsCoopMatKhr(a: std.mem.Allocator, tool: []const u8) !bool {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    _ = b.typeCoopMat(b.typeF16(), spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const probe_words = try b.finish();
    defer a.free(probe_words);
    return try runOnTmpFile(a, tool, "coop_probe", probe_words, "--target-env vulkan1.2 --scalar-block-layout", " >/dev/null 2>&1") == 0;
}

pub fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const envs = [_][]const u8{ "--target-env vulkan1.2 --scalar-block-layout", "--target-env vulkan1.3 --scalar-block-layout" };
    for (envs) |env| if (try runOnTmpFile(a, tool, name, words, env, "") != 0) return error.SpirvValFailed;
}

/// Validates `words` using a prefixed temp-file tag so callers keep distinct file prefixes.
pub fn validateWithKhronosSpirvValPrefixed(a: std.mem.Allocator, tool: []const u8, prefix: []const u8, name: []const u8, words: []const u32) !void {
    if (prefix.len == 0 or name.len == 0) return error.TempFileNameInvalid;
    const tag = try std.fmt.allocPrint(a, "{s}_{s}", .{ prefix, name });
    defer a.free(tag);
    try validateWithKhronosSpirvVal(a, tool, tag, words);
}

const t = std.testing;
const words_fixture = [_]u32{ 0x07230203, 0x00010300, 0, 1, 0 };
const posix = struct {
    extern "c" fn symlink(target: [*:0]const u8, link: [*:0]const u8) c_int;
    extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
    extern "c" fn rmdir(path: [*:0]const u8) c_int;
    extern "c" fn readlink(path: [*:0]const u8, buf: [*]u8, size: usize) isize;
};

fn exists(path: [*:0]const u8) bool {
    return spirv_val_c_io.access(path, 0) == 0;
}

/// One test invocation's own 0700 directory from mkdtemp; its random suffix is the nonce in every tag and name it uses.
const Owned = struct {
    const template = "/tmp/vktf_ink2_test_XXXXXX";
    dir: [template.len:0]u8 = template.*,

    fn init(o: *Owned) !void {
        o.* = .{};
        _ = posix.mkdtemp(&o.dir) orelse return error.SkipZigTest;
    }

    fn nonce(o: *const Owned) []const u8 {
        return o.dir[template.len - 6 ..];
    }

    /// `name` inside this invocation's directory, where no other invocation creates entries.
    fn path(o: *const Owned, buf: []u8, name: []const u8) ![:0]u8 {
        return std.fmt.bufPrintSentinel(buf, "{s}/{s}", .{ &o.dir, name }, 0);
    }

    /// A helper tag carrying this invocation's nonce, so every /tmp path formed from it is this invocation's alone.
    fn tag(o: *const Owned, buf: []u8, base: []const u8) ![]u8 {
        return std.fmt.bufPrint(buf, "{s}_{s}", .{ base, o.nonce() });
    }

    /// rmdir succeeds only on an empty directory, so an entry this invocation did not create is never deleted.
    fn deinit(o: *Owned) void {
        _ = posix.rmdir(&o.dir);
    }
};

/// Plants a link to `target` at `link` only if nothing is there; the caller removes `link` only after this succeeds.
fn plantLink(target: [*:0]const u8, link: [*:0]const u8) !void {
    if (posix.symlink(target, link) != 0) return error.SkipZigTest;
}

fn expectKept(path: [*:0]const u8) !void {
    const kept = try std.Io.Dir.cwd().readFileAlloc(t.io, std.mem.span(path), t.allocator, .limited(64));
    defer t.allocator.free(kept);
    try t.expectEqualStrings("keep", kept);
}

fn expectLinksTo(link: [*:0]const u8, target: []const u8) !void {
    var buf: [128]u8 = undefined;
    const n = posix.readlink(link, &buf, buf.len);
    try t.expect(n > 0);
    try t.expectEqualStrings(target, buf[0..@intCast(n)]);
}

test "SPIR-V temp file: a write whose buffered bytes fail at close is refused, not handed to spirv-val" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const full = spirv_val_c_io.fopen("/dev/full", "wb") orelse return error.SkipZigTest;
    try t.expectError(error.TempFileWriteFailed, writeOpened(full, &words_fixture));
    try t.expectError(error.TempFileOpenFailed, writeSpirvTmpFile("/nonexistent-vktf-dir/x.spv", &words_fixture));
    try t.expectError(error.TempFileOpenFailed, writeSpirvTmpFile("/dev/full", &words_fixture));
}

test "SPIR-V temp file: a link planted at the old fixed path or the next fresh path is neither followed nor removed" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var own: Owned = undefined;
    try own.init();
    defer own.deinit();
    var victim_buf: [64]u8 = undefined;
    const victim = try own.path(&victim_buf, "victim");
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = victim, .data = "keep" });
    defer _ = spirv_val_c_io.remove(victim);
    var owner_buf: [48]u8 = undefined;
    const owner_tag = try own.tag(&owner_buf, "owner_probe");
    var planted_buf: [96]u8 = undefined;
    const planted = try std.fmt.bufPrintSentinel(&planted_buf, "/tmp/vktf_ink2_{s}.spv", .{owner_tag}, 0);
    try plantLink(victim, planted);
    defer _ = spirv_val_c_io.remove(planted);
    try validateWithKhronosSpirvVal(t.allocator, "true", owner_tag, &words_fixture);
    try expectKept(victim);
    try expectLinksTo(planted, victim);
    var next_tag_buf: [48]u8 = undefined;
    const next_tag = try own.tag(&next_tag_buf, "next_probe");
    var next_buf: [96]u8 = undefined;
    const next = try std.fmt.bufPrintSentinel(&next_buf, "/tmp/vktf_ink2_{s}_{d}_{d}.spv", .{ next_tag, processId(), tmp_serial.load(.monotonic) }, 0);
    try plantLink(victim, next);
    defer _ = spirv_val_c_io.remove(next);
    try t.expectError(error.TempFileOpenFailed, validateWithKhronosSpirvVal(t.allocator, "true", next_tag, &words_fixture));
    try expectKept(victim);
    try expectLinksTo(next, victim);
}

test "SPIR-V temp file: dspark, m4 and prefill validators keep planted legacy links intact and quote tool paths" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const dspark = @import("kernels_dspark.zig");
    const m4 = @import("kernels_inkling2_m4.zig");
    const prefill_15 = @import("kernels_inkling2_prefill_15.zig");
    var own: Owned = undefined;
    try own.init();
    defer own.deinit();
    var victim_buf: [64]u8 = undefined;
    const victim = try own.path(&victim_buf, "victim");
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = victim, .data = "keep" });
    defer _ = spirv_val_c_io.remove(victim);
    var tag_buf: [48]u8 = undefined;
    const case_tag = try own.tag(&tag_buf, "legacy_case");

    var p_ds_buf: [96]u8 = undefined;
    const p_ds = try std.fmt.bufPrintSentinel(&p_ds_buf, "/tmp/vktf_dspark_{s}.spv", .{case_tag}, 0);
    try plantLink(victim, p_ds);
    defer _ = spirv_val_c_io.remove(p_ds);
    try dspark.validateWithKhronosSpirvVal(t.allocator, "true", case_tag, &words_fixture);
    try expectKept(victim);
    try expectLinksTo(p_ds, victim);

    var p_m4_buf: [96]u8 = undefined;
    const p_m4 = try std.fmt.bufPrintSentinel(&p_m4_buf, "/tmp/vktf_ink2_m4_{s}.spv", .{case_tag}, 0);
    try plantLink(victim, p_m4);
    defer _ = spirv_val_c_io.remove(p_m4);
    try m4.validateWithKhronosSpirvVal(t.allocator, "true", case_tag, &words_fixture);
    try expectKept(victim);
    try expectLinksTo(p_m4, victim);

    var p_pf_buf: [96]u8 = undefined;
    const p_pf = try std.fmt.bufPrintSentinel(&p_pf_buf, "/tmp/vktf_ink2_prefill_{s}.spv", .{case_tag}, 0);
    try plantLink(victim, p_pf);
    defer _ = spirv_val_c_io.remove(p_pf);
    try prefill_15.validateWithKhronosSpirvVal(t.allocator, "true", case_tag, &words_fixture);
    try expectKept(victim);
    try expectLinksTo(p_pf, victim);

    const probe_planted = posix.symlink(victim, "/tmp/vktf_ink2_prefill_probe_cm.spv") == 0;
    defer if (probe_planted) {
        _ = spirv_val_c_io.remove("/tmp/vktf_ink2_prefill_probe_cm.spv");
    };
    try t.expect(try prefill_15.spirvValSupportsCoopMatKhr(t.allocator, "true"));
    try expectKept(victim);
    if (probe_planted) try expectLinksTo("/tmp/vktf_ink2_prefill_probe_cm.spv", victim);

    var marker_buf: [64]u8 = undefined;
    const marker = try own.path(&marker_buf, "inj");
    defer _ = spirv_val_c_io.remove(marker);
    var tool_buf: [128]u8 = undefined;
    const bad_tool = try std.fmt.bufPrint(&tool_buf, "touch {s};true", .{marker});
    try t.expectError(error.SpirvValFailed, dspark.validateWithKhronosSpirvVal(t.allocator, bad_tool, case_tag, &words_fixture));
    try t.expectError(error.SpirvValFailed, m4.validateWithKhronosSpirvVal(t.allocator, bad_tool, case_tag, &words_fixture));
    try t.expectError(error.SpirvValFailed, prefill_15.validateWithKhronosSpirvVal(t.allocator, bad_tool, case_tag, &words_fixture));
    try t.expect(!(try prefill_15.spirvValSupportsCoopMatKhr(t.allocator, bad_tool)));
    try t.expect(!exists(marker));
}

test "SPIR-V temp file: the tool path reaches the shell as one word, so its text never runs as commands" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var own: Owned = undefined;
    try own.init();
    defer own.deinit();
    var marker_buf: [64]u8 = undefined;
    const marker = try own.path(&marker_buf, "injected");
    defer _ = spirv_val_c_io.remove(marker);
    var tool_buf: [128]u8 = undefined;
    const tool = try std.fmt.bufPrint(&tool_buf, "touch {s};true", .{marker});
    var tag_buf: [48]u8 = undefined;
    try t.expectError(error.SpirvValFailed, validateWithKhronosSpirvVal(t.allocator, tool, try own.tag(&tag_buf, "inject_probe"), &words_fixture));
    try t.expect(!exists(marker));
}

test "SPIR-V temp file: each call owns a fresh path and removes exactly that file" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var own: Owned = undefined;
    try own.init();
    defer own.deinit();
    var tag_buf: [48]u8 = undefined;
    const fresh_tag = try own.tag(&tag_buf, "fresh_probe");
    const one = try tmpPath(t.allocator, fresh_tag);
    defer t.allocator.free(one);
    const two = try tmpPath(t.allocator, fresh_tag);
    defer t.allocator.free(two);
    try t.expect(!std.mem.eql(u8, one, two));
    for ([_][]const u8{ "", "a/b", "x;y", "a b", "..", "q'" }) |bad| try t.expectError(error.TempFileNameInvalid, tmpPath(t.allocator, bad));
    const next = tmp_serial.load(.monotonic);
    try validateWithKhronosSpirvVal(t.allocator, "true", fresh_tag, &words_fixture);
    var buf: [96]u8 = undefined;
    for ([_]u32{ next, next + 1 }) |n| try t.expect(!exists(try std.fmt.bufPrintSentinel(&buf, "/tmp/vktf_ink2_{s}_{d}_{d}.spv", .{ fresh_tag, processId(), n }, 0)));
    try t.expectEqual(next + 2, tmp_serial.load(.monotonic));
    const word = try shellWord(t.allocator, "a'b c");
    defer t.allocator.free(word);
    try t.expectEqualStrings("'a'\\''b c'", word);
}

test "SPIR-V temp file: the fixtures name only paths carrying their own mkdtemp nonce" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var one: Owned = undefined;
    try one.init();
    defer one.deinit();
    var two: Owned = undefined;
    try two.init();
    defer two.deinit();
    try t.expect(!std.mem.eql(u8, one.nonce(), two.nonce()));
    var a_buf: [48]u8 = undefined;
    var b_buf: [48]u8 = undefined;
    try t.expect(!std.mem.eql(u8, try one.tag(&a_buf, "owner_probe"), try two.tag(&b_buf, "owner_probe")));
    var foreign_buf: [64]u8 = undefined;
    const foreign = try one.path(&foreign_buf, "foreign");
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = foreign, .data = "keep" });
    defer _ = spirv_val_c_io.remove(foreign);
    try t.expectError(error.SkipZigTest, plantLink(foreign, foreign));
    try expectKept(foreign);
    one.deinit();
    try t.expect(exists(&one.dir));
    try expectKept(foreign);
}

test "SPIR-V temp file: processId and tmpPath format cleanly across POSIX and Windows" {
    const pid = processId();
    try t.expect(pid > 0);
    const serial_before = tmp_serial.load(.monotonic);
    const first = try tmpPath(t.allocator, "cross_tag");
    defer t.allocator.free(first);
    const second = try tmpPath(t.allocator, "cross_tag");
    defer t.allocator.free(second);
    var expected_buf: [96]u8 = undefined;
    const expected_first = try std.fmt.bufPrint(&expected_buf, "/tmp/vktf_ink2_cross_tag_{d}_{d}.spv", .{ pid, serial_before });
    try t.expectEqualStrings(expected_first, first);
    try t.expect(!std.mem.eql(u8, first, second));
    try t.expectError(error.TempFileNameInvalid, tmpPath(t.allocator, "bad/tag"));
    const word = try shellWord(t.allocator, "a'b");
    defer t.allocator.free(word);
    try t.expectEqualStrings("'a'\\''b'", word);
}
