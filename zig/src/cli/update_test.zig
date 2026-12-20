//! Unit tests for `zig/src/cli/update.zig` (SemVer, install detection, assets, verification, formatting).
const std = @import("std");
const update = @import("update.zig");
const t = std.testing;

test "SemVer parsing, canonical formatting, overflow, and strict validation" {
    const v1 = try update.SemVer.parse("v1.4.4");
    try t.expectEqual(@as(u32, 1), v1.major);
    try t.expectEqual(@as(u32, 4), v1.minor);
    try t.expectEqual(@as(u32, 4), v1.patch);
    try t.expect(!v1.isPrerelease());

    const v2 = try update.SemVer.parse("1.4.5-rc.2+git.abc");
    try t.expect(v2.isPrerelease());
    try t.expectEqualStrings("rc.2", v2.pre.?);
    try t.expectEqualStrings("git.abc", v2.build.?);

    var wbuf: std.Io.Writer.Allocating = .init(t.allocator);
    defer wbuf.deinit();
    try v2.writeCanonical(&wbuf.writer);
    try t.expectEqualStrings("1.4.5-rc.2", wbuf.written());

    try t.expectError(error.Overflow, update.SemVer.parse("4294967296.0.0"));

    const bad = [_][]const u8{
        "",
        "v",
        "vv1.4.4",
        "1.4",
        "1.4.4.300",
        "01.4.4",
        "1.04.4",
        "1.4.04",
        "1.4.4-",
        "1.4.4-rc..1",
        "1.4.4-01",
        "1.4.4+",
        "1.4.4+bad!",
        "../1.4.4",
    };
    for (bad) |item| {
        try t.expectError(if (std.mem.indexOf(u8, item, "01") != null or std.mem.indexOf(u8, item, "04") != null)
            error.LeadingZero
        else
            error.InvalidVersion, update.SemVer.parse(item));
    }
}

test "SemVer 2.0.0 ordering handles releases, long numeric pre-releases, and build metadata" {
    const ordered = [_][]const u8{
        "1.4.4",
        "v1.4.5-1",
        "v1.4.5-999999999999999999999999",
        "v1.4.5-1000000000000000000000000",
        "v1.4.5-alpha",
        "v1.4.5-alpha.1",
        "v1.4.5-alpha.2",
        "v1.4.5-alpha.10",
        "v1.4.5-beta.1",
        "v1.4.5-rc.1",
        "v1.4.5",
        "1.5.0",
        "2.0.0",
    };
    for (0..ordered.len) |i| {
        const a = try update.SemVer.parse(ordered[i]);
        for (i + 1..ordered.len) |j| {
            const b = try update.SemVer.parse(ordered[j]);
            try t.expectEqual(std.math.Order.lt, a.order(b));
            try t.expectEqual(std.math.Order.gt, b.order(a));
        }
    }
    const meta_a = try update.SemVer.parse("1.4.5+build.1");
    const meta_b = try update.SemVer.parse("v1.4.5+build.99");
    try t.expectEqual(std.math.Order.eq, meta_a.order(meta_b));
}

test "detectInstallMethod distinguishes Homebrew, standalone archives, source builds, and unknown paths" {
    try t.expectEqual(update.InstallMethod.homebrew, update.detectInstallMethod(.{
        .exe_path = "/opt/homebrew/bin/tensorfold",
    }));
    try t.expectEqual(update.InstallMethod.homebrew, update.detectInstallMethod(.{
        .exe_path = "/usr/local/bin/tensorfold",
        .resolved_path = "/usr/local/Cellar/tensorfold/1.4.4/libexec/bin/tensorfold-native",
    }));
    try t.expectEqual(update.InstallMethod.homebrew, update.detectInstallMethod(.{
        .exe_path = "/opt/linuxbrew/.linuxbrew/Cellar/tensorfold/1.4.4/bin/tensorfold",
    }));
    try t.expectEqual(update.InstallMethod.source_build, update.detectInstallMethod(.{
        .exe_path = "/srv/work/tensorfold/zig-out/native/bin/tensorfold-native",
    }));
    try t.expectEqual(update.InstallMethod.source_build, update.detectInstallMethod(.{
        .exe_path = "D:\\work\\tensorfold\\zig-out\\native\\bin\\tensorfold-native.exe",
    }));
    try t.expectEqual(update.InstallMethod.standalone_archive, update.detectInstallMethod(.{
        .exe_path = "/srv/tester/.local/bin/tensorfold",
    }));
    try t.expectEqual(update.InstallMethod.standalone_archive, update.detectInstallMethod(.{
        .exe_path = "D:\\AppData\\Local\\TensorFold\\bin\\vulkan_tf.exe",
    }));
    try t.expectEqual(update.InstallMethod.standalone_archive, update.detectInstallMethod(.{
        .exe_path = "/opt/custom/tensorfold",
        .has_archive_markers = true,
    }));
    try t.expectEqual(update.InstallMethod.unknown, update.detectInstallMethod(.{
        .exe_path = "/usr/bin/tensorfold",
    }));
}

test "detectInstallMethod preserves interior build directories across path separators and case" {
    for ([_][]const u8{
        "/path/.zig-cache/bin/tensorfold-native",
        "/path/zig-out/bin/tensorfold-native",
        "C:\\path\\.zig-cache\\bin\\tensorfold-native.exe",
        "C:\\path\\zig-out\\bin\\tensorfold-native.exe",
        "/path/.ZiG-CaChE/bin/tensorfold-native",
        "C:\\path\\ZiG-OuT/bin\\tensorfold-native.exe",
    }) |path| {
        try t.expectEqual(update.InstallMethod.source_build, update.detectInstallMethod(.{ .exe_path = path }));
        try t.expectEqual(update.InstallMethod.source_build, update.detectInstallMethod(.{
            .exe_path = "/usr/local/bin/tensorfold",
            .resolved_path = path,
            .has_archive_markers = true,
        }));
    }
    for ([_][]const u8{ ".zig-cache/bin/tensorfold", "zig-out/bin/tensorfold", "/path/.zig-cache", "/path/zig-out", "/path/.zig-cache-extra/bin", "/path/prefix-zig-out/bin" }) |path| {
        try t.expectEqual(update.InstallMethod.unknown, update.detectInstallMethod(.{ .exe_path = path }));
    }
    try t.expectEqual(update.InstallMethod.homebrew, update.detectInstallMethod(.{
        .exe_path = "/path/.zig-cache/bin/tensorfold",
        .resolved_path = "/opt/homebrew/bin/tensorfold",
    }));
}

test "selectAsset strictly matches produced release matrix and refuses unproduced targets" {
    const ver = try update.SemVer.parse("1.4.5");
    const supported = [_]struct { target: update.Target, asset: []const u8, bin: []const u8, lib: ?[]const u8 }{
        .{ .target = .{ .os = .macos, .arch = .arm64, .backend = .metal }, .asset = "tensorfold-1.4.5-macos-arm64.tar.gz", .bin = "tensorfold", .lib = "libtfgrammar.dylib" },
        .{ .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda }, .asset = "tensorfold-1.4.5-linux-x86_64.tar.gz", .bin = "tensorfold", .lib = "libtfgrammar.so" },
        .{ .target = .{ .os = .linux, .arch = .arm64, .backend = .cuda }, .asset = "tensorfold-1.4.5-linux-aarch64.tar.gz", .bin = "tensorfold", .lib = "libtfgrammar.so" },
        .{ .target = .{ .os = .windows, .arch = .x86_64, .backend = .vulkan }, .asset = "tensorfold-1.4.5-windows-x86_64-vulkan.zip", .bin = "vulkan_tf.exe", .lib = null },
    };
    for (supported) |c| {
        const sel = try update.selectAsset(t.allocator, c.target, ver);
        defer sel.deinit(t.allocator);
        try t.expectEqualStrings(c.asset, sel.asset.asset_name);
        try t.expectEqualStrings(c.bin, sel.asset.installed_binary);
        if (c.lib) |want_lib| {
            try t.expectEqualStrings(want_lib, sel.asset.grammar_library.?);
        } else {
            try t.expect(sel.asset.grammar_library == null);
        }
    }

    const unproduced = [_]update.Target{
        .{ .os = .macos, .arch = .x86_64, .backend = .cpu },
        .{ .os = .macos, .arch = .arm64, .backend = .cpu },
        .{ .os = .linux, .arch = .x86_64, .backend = .cpu },
        .{ .os = .linux, .arch = .arm64, .backend = .cpu },
        .{ .os = .linux, .arch = .x86_64, .backend = .rocm, .rocm_gfx = "gfx1151" },
        .{ .os = .windows, .arch = .x86_64, .backend = .cuda },
        .{ .os = .windows, .arch = .arm64, .backend = .cuda },
        .{ .os = .windows, .arch = .arm64, .backend = .vulkan },
        .{ .os = .windows, .arch = .x86_64, .backend = .cpu },
    };
    for (unproduced) |target| {
        const sel = try update.selectAsset(t.allocator, target, ver);
        defer sel.deinit(t.allocator);
        try t.expect(sel == .unsupported);
    }

    const win_cuda = try update.selectAsset(t.allocator, .{ .os = .windows, .arch = .x86_64, .backend = .cuda }, ver);
    defer win_cuda.deinit(t.allocator);
    try t.expect(std.mem.indexOf(u8, win_cuda.unsupported.command_hint.?, "zig build native install -Dsm=89") != null);

    const win_arm64 = try update.selectAsset(t.allocator, .{ .os = .windows, .arch = .arm64, .backend = .vulkan }, ver);
    defer win_arm64.deinit(t.allocator);
    try t.expect(std.mem.indexOf(u8, win_arm64.unsupported.command_hint.?, "-Dsm=121") != null);

    const linux_rocm = try update.selectAsset(t.allocator, .{ .os = .linux, .arch = .x86_64, .backend = .rocm, .rocm_gfx = "gfx1151" }, ver);
    defer linux_rocm.deinit(t.allocator);
    try t.expect(std.mem.indexOf(u8, linux_rocm.unsupported.command_hint.?, "-Dgpu=gfx1151") != null);
}

test "validateBaseUrl enforces HTTPS and guards loopback HTTP" {
    try t.expectEqualStrings(
        "https://github.com/ashhart/TensorFold/releases/download",
        try update.validateBaseUrl("https://github.com/ashhart/TensorFold/releases/download/", false),
    );
    try t.expectError(error.InsecureScheme, update.validateBaseUrl("http://127.0.0.1:8080", false));
    try t.expectEqualStrings("http://127.0.0.1:8080/dl", try update.validateBaseUrl("http://127.0.0.1:8080/dl/", true));
    try t.expectError(error.InsecureScheme, update.validateBaseUrl("http://example.com/dl", true));
    try t.expectError(error.InsecureScheme, update.validateBaseUrl("http://127.0.0.1.example.test:8080", true));
    try t.expectError(error.EmbeddedCredentials, update.validateBaseUrl("https://user@example.com/dl", false));
    try t.expectError(error.UnsafeCharacter, update.validateBaseUrl("https://example.com/$(id)", false));
    try t.expectError(error.InvalidPort, update.validateBaseUrl("http://127.0.0.1:99999", true));
    try t.expectError(error.EmptyHost, update.validateBaseUrl("https:///path", false));
}

test "parseSha256Document and verifySha256Bytes check digests and filenames" {
    const payload = "synthetic tensorfold release bytes\n";
    var raw_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &raw_digest, .{});
    const hex_upper = std.fmt.bytesToHex(raw_digest, .upper);
    const doc = try std.fmt.allocPrint(t.allocator, "{s}  tensorfold-1.4.5-linux-x86_64.tar.gz\n", .{hex_upper});
    defer t.allocator.free(doc);

    const parsed = try update.parseSha256Document(doc, "tensorfold-1.4.5-linux-x86_64.tar.gz");
    try t.expect(try update.verifySha256Bytes(payload, &parsed));
    try t.expect(!try update.verifySha256Bytes("tampered bytes\n", &parsed));

    try t.expectError(error.FilenameMismatch, update.parseSha256Document(doc, "other.tar.gz"));
    try t.expectError(error.MalformedDigest, update.parseSha256Document("deadbeef  tensorfold.tar.gz\n", null));
    try t.expectError(error.EmptyChecksum, update.parseSha256Document("   \n", null));
}

test "planUpdate refuses to clobber Homebrew, source builds, and unknown paths" {
    var brew_plan = try update.planUpdate(t.allocator, .{
        .current_version = "v1.4.4",
        .latest_version = "v1.4.5",
        .probe = .{
            .exe_path = "/usr/local/bin/tensorfold",
            .resolved_path = "/opt/homebrew/Cellar/tensorfold/1.4.4/libexec/bin/tensorfold-native",
        },
        .target = .{ .os = .macos, .arch = .arm64, .backend = .metal },
    });
    defer brew_plan.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.managed_by_homebrew, brew_plan.action);
    try t.expect(!brew_plan.can_self_update);
    try t.expectEqual(@as(u8, 1), brew_plan.exitCode());
    try t.expectEqualStrings("brew upgrade tensorfold", brew_plan.command_hint.?);

    var brew_check = try update.planUpdate(t.allocator, .{
        .current_version = "v1.4.4",
        .latest_version = "v1.4.5",
        .probe = .{ .exe_path = "/opt/homebrew/bin/tensorfold" },
        .target = .{ .os = .macos, .arch = .arm64, .backend = .metal },
        .check_only = true,
    });
    defer brew_check.deinit(t.allocator);
    try t.expectEqual(@as(u8, 0), brew_check.exitCode());

    var src_plan = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "/srv/work/tf/zig-out/native/bin/tensorfold-native" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
    });
    defer src_plan.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.source_build, src_plan.action);
    try t.expectEqualStrings("git pull && zig build", src_plan.command_hint.?);

    var unk_plan = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "/usr/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
    });
    defer unk_plan.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.unknown_install_method, unk_plan.action);

    var json_out: std.Io.Writer.Allocating = .init(t.allocator);
    defer json_out.deinit();
    try update.writeJson(brew_plan, &json_out.writer);
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, json_out.written(), .{});
    defer parsed.deinit();
    try t.expectEqualStrings("managed_by_homebrew", parsed.value.object.get("action").?.string);
    try t.expectEqualStrings("brew upgrade tensorfold", parsed.value.object.get("command_hint").?.string);
}

test "planUpdate builds verified standalone plans and refuses unsupported Linux CPU and Windows CUDA" {
    var plan = try update.planUpdate(t.allocator, .{
        .current_version = "v1.4.4",
        .latest_version = "v1.4.5",
        .probe = .{ .exe_path = "/srv/tester/.local/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
    });
    defer plan.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.update_available, plan.action);
    try t.expect(plan.can_self_update);
    try t.expect(plan.verification.?.enforce_https);
    try t.expect(plan.verification.?.verify_ed25519_signature);
    try t.expect(plan.verification.?.preserve_grammar_library);
    try t.expectEqualStrings(
        "https://github.com/ashhart/TensorFold/releases/download/v1.4.5/tensorfold-1.4.5-linux-x86_64.tar.gz",
        plan.verification.?.archive_url,
    );
    try t.expectEqualStrings(
        "https://github.com/ashhart/TensorFold/releases/download/v1.4.5/tensorfold-1.4.5-linux-x86_64.tar.gz.sha256.sig",
        plan.verification.?.signature_url,
    );
    try t.expectEqualStrings("tensorfold-1.4.5-linux-x86_64.tar.gz.sha256.sig", plan.asset.?.signature_name);

    var win_vk = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "D:\\AppData\\Local\\TensorFold\\bin\\vulkan_tf.exe" },
        .target = .{ .os = .windows, .arch = .x86_64, .backend = .vulkan },
    });
    defer win_vk.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.update_available, win_vk.action);
    try t.expect(!win_vk.verification.?.preserve_grammar_library);
    var vk_json: std.Io.Writer.Allocating = .init(t.allocator);
    defer vk_json.deinit();
    try update.writeJson(win_vk, &vk_json.writer);
    const vk_parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, vk_json.written(), .{});
    defer vk_parsed.deinit();
    try t.expect(vk_parsed.value.object.get("asset").?.object.get("grammar_library").? == .null);

    var linux_cpu = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "/srv/tester/.local/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cpu },
    });
    defer linux_cpu.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.unsupported_platform, linux_cpu.action);
    try t.expect(!linux_cpu.can_self_update);
    try t.expectEqual(@as(u8, 1), linux_cpu.exitCode());

    var win_cuda = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "D:\\AppData\\Local\\TensorFold\\bin\\tensorfold.exe" },
        .target = .{ .os = .windows, .arch = .x86_64, .backend = .cuda },
    });
    defer win_cuda.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.unsupported_platform, win_cuda.action);
    try t.expect(!win_cuda.can_self_update);

    var same = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.5",
        .latest_version = "v1.4.4",
        .probe = .{ .exe_path = "/srv/tester/.local/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
    });
    defer same.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.up_to_date, same.action);

    var pre_skip = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5-rc.1",
        .probe = .{ .exe_path = "/srv/tester/.local/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
        .allow_prerelease = false,
    });
    defer pre_skip.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.prerelease_skipped, pre_skip.action);

    var bad_url = try update.planUpdate(t.allocator, .{
        .current_version = "1.4.4",
        .latest_version = "1.4.5",
        .probe = .{ .exe_path = "/srv/tester/.local/bin/tensorfold" },
        .target = .{ .os = .linux, .arch = .x86_64, .backend = .cuda },
        .base_url = "http://example.com/releases",
    });
    defer bad_url.deinit(t.allocator);
    try t.expectEqual(update.UpdateAction.invalid_url, bad_url.action);
    try t.expectEqual(@as(u8, 1), bad_url.exitCode());
}

test "parseArgs validates flags and rejects control characters" {
    const ok = update.parseArgs(&.{ "--check", "--version", "1.4.5", "--allow-prerelease", "--json" }).?;
    try t.expect(ok.check_only);
    try t.expect(ok.allow_prerelease);
    try t.expect(ok.json);
    try t.expectEqualStrings("1.4.5", ok.version.?);

    try t.expect(update.parseArgs(&.{"--unknown"}) == null);
    try t.expect(update.parseArgs(&.{"--version"}) == null);
    try t.expect(update.parseArgs(&.{ "--base-url", "https://example.com\n" }) == null);
}

test {
    _ = @import("update_sig.zig");
}
