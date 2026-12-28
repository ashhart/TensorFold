//! Pure-Zig self-update planner (`tensorfold update`): SemVer, install method, asset selection, and verification.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const sig = @import("update_sig.zig");

pub const default_base_url = "https://github.com/ashhart/TensorFold/releases/download";

pub const usage =
    \\usage: tensorfold update [--check] [--version VER] [--base-url URL] [--allow-prerelease] [--json]
    \\
    \\Options:
    \\  --check             Plan the update to --version VER without applying it
    \\  --version VER       Target a specific SemVer version (e.g. 1.4.5 or v1.4.5)
    \\  --base-url URL      Override release base URL (HTTPS required)
    \\  --allow-prerelease  Consider pre-release tags when planning updates
    \\  --json              Emit a machine-readable JSON report
    \\  --help, -h          Show this help text
    \\
;

pub const SemVerError = error{ InvalidVersion, LeadingZero, Overflow };
pub const UrlError = error{ EmptyUrl, UnsafeCharacter, EmbeddedCredentials, InsecureScheme, EmptyHost, InvalidPort };
pub const Sha256Error = error{ EmptyChecksum, MalformedDigest, FilenameMismatch };

pub const SemVer = struct {
    major: u32,
    minor: u32,
    patch: u32,
    pre: ?[]const u8 = null,
    build: ?[]const u8 = null,

    pub fn parse(raw: []const u8) SemVerError!SemVer {
        if (raw.len == 0) return error.InvalidVersion;
        const stripped = if (raw[0] == 'v' or raw[0] == 'V') raw[1..] else raw;
        if (stripped.len == 0) return error.InvalidVersion;
        var main_and_pre = stripped;
        var build: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, stripped, '+')) |plus| {
            try validateDotIdentifiers(stripped[plus + 1 ..], false);
            build = stripped[plus + 1 ..];
            main_and_pre = stripped[0..plus];
        }
        var core = main_and_pre;
        var pre: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, main_and_pre, '-')) |dash| {
            try validateDotIdentifiers(main_and_pre[dash + 1 ..], true);
            pre = main_and_pre[dash + 1 ..];
            core = main_and_pre[0..dash];
        }
        var it = std.mem.splitScalar(u8, core, '.');
        const major_s = it.next() orelse return error.InvalidVersion;
        const minor_s = it.next() orelse return error.InvalidVersion;
        const patch_s = it.next() orelse return error.InvalidVersion;
        if (it.next() != null) return error.InvalidVersion;
        return .{
            .major = try parseCoreNumber(major_s),
            .minor = try parseCoreNumber(minor_s),
            .patch = try parseCoreNumber(patch_s),
            .pre = pre,
            .build = build,
        };
    }

    pub fn isPrerelease(self: SemVer) bool {
        return self.pre != null;
    }

    /// SemVer 2.0.0 Section 11 precedence: release outranks prerelease; build metadata is ignored.
    pub fn order(a: SemVer, b: SemVer) std.math.Order {
        if (a.major != b.major) return std.math.order(a.major, b.major);
        if (a.minor != b.minor) return std.math.order(a.minor, b.minor);
        if (a.patch != b.patch) return std.math.order(a.patch, b.patch);
        if (a.pre == null and b.pre == null) return .eq;
        if (a.pre == null) return .gt;
        if (b.pre == null) return .lt;
        return orderPrerelease(a.pre.?, b.pre.?);
    }

    pub fn writeCanonical(self: SemVer, w: *std.Io.Writer) !void {
        try w.print("{d}.{d}.{d}", .{ self.major, self.minor, self.patch });
        if (self.pre) |p| try w.print("-{s}", .{p});
    }

    pub fn allocCanonical(self: SemVer, a: Allocator) ![]u8 {
        return if (self.pre) |p|
            std.fmt.allocPrint(a, "{d}.{d}.{d}-{s}", .{ self.major, self.minor, self.patch, p })
        else
            std.fmt.allocPrint(a, "{d}.{d}.{d}", .{ self.major, self.minor, self.patch });
    }
};

fn parseCoreNumber(text: []const u8) SemVerError!u32 {
    if (text.len == 0) return error.InvalidVersion;
    if (text.len > 1 and text[0] == '0') return error.LeadingZero;
    for (text) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidVersion;
    return std.fmt.parseInt(u32, text, 10) catch error.Overflow;
}

fn validateDotIdentifiers(text: []const u8, reject_numeric_leading_zero: bool) SemVerError!void {
    if (text.len == 0) return error.InvalidVersion;
    var it = std.mem.splitScalar(u8, text, '.');
    while (it.next()) |part| {
        if (part.len == 0) return error.InvalidVersion;
        var all_digits = true;
        for (part) |ch| {
            if (!(std.ascii.isAlphanumeric(ch) or ch == '-')) return error.InvalidVersion;
            if (!std.ascii.isDigit(ch)) all_digits = false;
        }
        if (reject_numeric_leading_zero and all_digits and part.len > 1 and part[0] == '0') return error.LeadingZero;
    }
}

fn isAllDigits(text: []const u8) bool {
    if (text.len == 0) return false;
    for (text) |ch| if (!std.ascii.isDigit(ch)) return false;
    return true;
}

fn orderPrerelease(a: []const u8, b: []const u8) std.math.Order {
    var ita = std.mem.splitScalar(u8, a, '.');
    var itb = std.mem.splitScalar(u8, b, '.');
    while (true) {
        const pa = ita.next();
        const pb = itb.next();
        if (pa == null and pb == null) return .eq;
        if (pa == null) return .lt;
        if (pb == null) return .gt;
        const sa = pa.?;
        const sb = pb.?;
        const da = isAllDigits(sa);
        const db = isAllDigits(sb);
        if (da and db) {
            if (sa.len != sb.len) return std.math.order(sa.len, sb.len);
        } else if (da != db) {
            return if (da) .lt else .gt;
        }
        const cmp = std.mem.order(u8, sa, sb);
        if (cmp != .eq) return cmp;
    }
}

pub const InstallMethod = enum { homebrew, standalone_archive, source_build, unknown };
pub const InstallProbe = struct { exe_path: []const u8, resolved_path: ?[]const u8 = null, has_archive_markers: bool = false };

fn containsPath(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        for (needle, 0..) |nc, j| {
            const hc = if (haystack[i + j] == '\\') '/' else haystack[i + j];
            if (std.ascii.toLower(hc) != std.ascii.toLower(nc)) break;
        } else return true;
    }
    return false;
}

fn anyPathMatch(path: []const u8, patterns: []const []const u8) bool {
    for (patterns) |p| if (containsPath(path, p)) return true;
    return false;
}

fn matchEither(probe: InstallProbe, patterns: []const []const u8) bool {
    if (anyPathMatch(probe.exe_path, patterns)) return true;
    return if (probe.resolved_path) |rp| anyPathMatch(rp, patterns) else false;
}

fn hasInteriorDir(path: []const u8, seg: []const u8) bool {
    var start: usize = 0;
    for (path, 0..) |ch, end| {
        if (ch != '/' and ch != '\\') continue;
        if (start > 0 and std.ascii.eqlIgnoreCase(path[start..end], seg)) return true;
        start = end + 1;
    }
    return false;
}

/// Classify how TensorFold was installed so Homebrew and source builds are never overwritten.
pub fn detectInstallMethod(probe: InstallProbe) InstallMethod {
    if (matchEither(probe, &.{ "/opt/homebrew/", "/cellar/tensorfold/", "/.linuxbrew/", "/homebrew/cellar/" })) return .homebrew;
    for ([_][]const u8{ probe.exe_path, probe.resolved_path orelse "" }) |path| {
        if (hasInteriorDir(path, "zig-out") or hasInteriorDir(path, ".zig-cache")) return .source_build;
    }
    if (probe.has_archive_markers) return .standalone_archive;
    if (matchEither(probe, &.{ "/.local/bin/", "/usr/local/bin/", "/tensorfold/bin/" })) return .standalone_archive;
    if (containsPath(probe.exe_path, "/tensorfold-") and containsPath(probe.exe_path, "/bin/")) return .standalone_archive;
    return .unknown;
}

pub const Os = enum { macos, linux, windows };
pub const Arch = enum { arm64, x86_64 };
pub const Backend = enum { metal, cuda, rocm, vulkan, cpu };
pub const Edition = enum { standard, myelin };
pub const Target = struct { os: Os, arch: Arch, backend: Backend, rocm_gfx: ?[]const u8 = null, edition: Edition = .standard };
pub const ArchiveFormat = enum { tar_gz, zip };

pub const AssetSpec = struct {
    platform_slug: []const u8,
    format: ArchiveFormat,
    asset_name: []u8,
    checksum_name: []u8,
    signature_name: []u8,
    archive_binary: []const u8,
    installed_binary: []const u8,
    grammar_library: ?[]const u8,

    pub fn deinit(self: AssetSpec, a: Allocator) void {
        a.free(self.asset_name);
        a.free(self.checksum_name);
        a.free(self.signature_name);
    }
};

pub const UnsupportedTarget = struct {
    message: []const u8,
    command_hint: ?[]u8 = null,
    pub fn deinit(self: UnsupportedTarget, a: Allocator) void {
        if (self.command_hint) |h| a.free(h);
    }
};

pub const AssetSelection = union(enum) {
    asset: AssetSpec,
    unsupported: UnsupportedTarget,
    pub fn deinit(self: AssetSelection, a: Allocator) void {
        switch (self) {
            .asset => |spec| spec.deinit(a),
            .unsupported => |u| u.deinit(a),
        }
    }
};

/// Map target OS, CPU architecture, and GPU backend strictly to produced release archives.
pub fn selectAsset(a: Allocator, target: Target, version: SemVer) !AssetSelection {
    const ver = try version.allocCanonical(a);
    defer a.free(ver);
    return switch (target.os) {
        .macos => {
            if (target.arch != .arm64) return .{ .unsupported = .{ .message = "Prebuilt macOS releases require Apple Silicon (arm64); Intel x86_64 is unsupported." } };
            if (target.backend != .metal) return .{ .unsupported = .{ .message = "Prebuilt macOS arm64 archives target Apple Silicon Metal only." } };
            const slug = if (target.edition == .myelin) "macos-arm64-myelin" else "macos-arm64";
            return try makeAsset(a, ver, slug, .tar_gz, "bin/tensorfold-native", "tensorfold", "libtfgrammar.dylib");
        },
        .linux => switch (target.backend) {
            .cuda => {
                const slug = if (target.arch == .arm64)
                    (if (target.edition == .myelin) "linux-aarch64-myelin" else "linux-aarch64")
                else
                    (if (target.edition == .myelin) "linux-x86_64-myelin" else "linux-x86_64");
                return try makeAsset(a, ver, slug, .tar_gz, "bin/tensorfold-native", "tensorfold", "libtfgrammar.so");
            },
            .rocm => .{ .unsupported = .{
                .message = "Prebuilt Linux archives target NVIDIA CUDA only; build AMD ROCm/HIP from source.",
                .command_hint = try std.fmt.allocPrint(a, "zig build -Dgpu={s} -Dhipcc=/opt/rocm/bin/hipcc", .{target.rocm_gfx orelse "gfx1201"}),
            } },
            else => .{ .unsupported = .{
                .message = "Prebuilt Linux archives require NVIDIA CUDA (driver R580+, CUDA 13.0); no prebuilt CPU inference archive is published.",
            } },
        },
        .windows => {
            if (target.arch == .arm64) return .{ .unsupported = .{
                .message = "No prebuilt Windows ARM64 release archive is published; build from source per docs/WINDOWS.md.",
                .command_hint = try a.dupe(u8, "zig build native install -Dsm=121 -Dstrip=true -Dnvcc=\"%CUDA_PATH%\\bin\\nvcc.exe\""),
            } };
            return switch (target.backend) {
                .vulkan => try makeAsset(a, ver, "windows-x86_64-vulkan", .zip, "bin/vulkan_tf.exe", "vulkan_tf.exe", null),
                .cuda => .{ .unsupported = .{
                    .message = "No prebuilt Windows CUDA archive is published; build native CUDA from source or use the windows-x86_64-vulkan standalone archive.",
                    .command_hint = try a.dupe(u8, "zig build native install -Dsm=89 -Dstrip=true -Dnvcc=\"%CUDA_PATH%\\bin\\nvcc.exe\""),
                } },
                else => .{ .unsupported = .{
                    .message = "Prebuilt Windows releases support x86_64 Vulkan (windows-x86_64-vulkan) only.",
                } },
            };
        },
    };
}

fn makeAsset(a: Allocator, ver: []const u8, slug: []const u8, format: ArchiveFormat, archive_bin: []const u8, installed_bin: []const u8, grammar_lib: ?[]const u8) !AssetSelection {
    const ext = if (format == .tar_gz) ".tar.gz" else ".zip";
    const asset_name = try std.fmt.allocPrint(a, "tensorfold-{s}-{s}{s}", .{ ver, slug, ext });
    errdefer a.free(asset_name);
    const checksum_name = try std.fmt.allocPrint(a, "{s}.sha256", .{asset_name});
    errdefer a.free(checksum_name);
    const signature_name = try std.fmt.allocPrint(a, "{s}.sig", .{checksum_name});
    return .{ .asset = .{ .platform_slug = slug, .format = format, .asset_name = asset_name, .checksum_name = checksum_name, .signature_name = signature_name, .archive_binary = archive_bin, .installed_binary = installed_bin, .grammar_library = grammar_lib } };
}

/// Enforce strict HTTPS release base URLs; optional loopback HTTP is restricted to 127.0.0.1.
pub fn validateBaseUrl(raw: []const u8, allow_loopback_http: bool) UrlError![]const u8 {
    const trimmed = std.mem.trimEnd(u8, raw, "/");
    if (trimmed.len == 0) return error.EmptyUrl;
    for (trimmed) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or std.mem.indexOfScalar(u8, "._~:/%-", ch) != null))
            return if (ch == '@') error.EmbeddedCredentials else error.UnsafeCharacter;
    }
    if (std.mem.startsWith(u8, trimmed, "https://")) {
        const rest = trimmed["https://".len..];
        const authority = rest[0 .. std.mem.indexOfScalar(u8, rest, '/') orelse rest.len];
        if (authority.len == 0) return error.EmptyHost;
        if (std.mem.indexOfScalar(u8, authority, ':')) |colon| {
            if (colon == 0) return error.EmptyHost;
            try validatePort(authority[colon + 1 ..]);
        }
        return trimmed;
    }
    if (allow_loopback_http and std.mem.startsWith(u8, trimmed, "http://127.0.0.1")) {
        const rest = trimmed["http://127.0.0.1".len..];
        if (rest.len == 0 or rest[0] == '/') return trimmed;
        if (rest[0] == ':') {
            const slash = std.mem.indexOfScalar(u8, rest[1..], '/') orelse rest[1..].len;
            try validatePort(rest[1 .. 1 + slash]);
            return trimmed;
        }
    }
    return error.InsecureScheme;
}

fn validatePort(port_str: []const u8) UrlError!void {
    if (port_str.len == 0) return error.InvalidPort;
    for (port_str) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidPort;
    const port = std.fmt.parseInt(u32, port_str, 10) catch return error.InvalidPort;
    if (port < 1 or port > 65535) return error.InvalidPort;
}

/// Parse a `<64-hex>  <filename>` checksum file and verify its filename when supplied.
pub fn parseSha256Document(text: []const u8, expected_filename: ?[]const u8) Sha256Error![64]u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    const first = std.mem.trim(u8, lines.next() orelse return error.EmptyChecksum, " \t\r");
    if (first.len == 0) return error.EmptyChecksum;
    var tokens = std.mem.tokenizeAny(u8, first, " \t");
    const hex = tokens.next() orelse return error.EmptyChecksum;
    if (hex.len != 64) return error.MalformedDigest;
    var digest: [64]u8 = undefined;
    for (hex, 0..) |ch, i| {
        if (!std.ascii.isHex(ch)) return error.MalformedDigest;
        digest[i] = std.ascii.toLower(ch);
    }
    if (tokens.next()) |raw_name| if (expected_filename) |want| {
        const cleaned = if (raw_name.len > 0 and raw_name[0] == '*') raw_name[1..] else raw_name;
        if (!std.mem.eql(u8, pathBasename(cleaned), want)) return error.FilenameMismatch;
    };
    return digest;
}

fn pathBasename(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 0 and (path[end - 1] == '/' or path[end - 1] == '\\')) end -= 1;
    var i = end;
    while (i > 0) : (i -= 1) {
        if (path[i - 1] == '/' or path[i - 1] == '\\') return path[i..end];
    }
    return path[0..end];
}

/// Verify raw bytes against a 64-char hex SHA-256 digest in constant time.
pub fn verifySha256Bytes(data: []const u8, expected_hex: *const [64]u8) Sha256Error!bool {
    var expected_bytes: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&expected_bytes, expected_hex) catch return error.MalformedDigest;
    var actual_bytes: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &actual_bytes, .{});
    return std.crypto.timing_safe.eql([32]u8, actual_bytes, expected_bytes);
}

pub const UpdateAction = enum {
    up_to_date,
    update_available,
    managed_by_homebrew,
    source_build,
    unsupported_platform,
    prerelease_skipped,
    unknown_install_method,
    invalid_url,
};

pub const VerificationPlan = struct {
    enforce_https: bool,
    verify_ed25519_signature: bool = true,
    verify_sha256_before_extract: bool = true,
    verify_archive_paths: bool = true,
    atomic_binary_replace: bool = true,
    preserve_grammar_library: bool = true,
    archive_url: []u8,
    checksum_url: []u8,
    signature_url: []u8,
    pub fn deinit(self: VerificationPlan, a: Allocator) void {
        a.free(self.archive_url);
        a.free(self.checksum_url);
        a.free(self.signature_url);
    }
};

pub const PlanInput = struct {
    current_version: []const u8,
    latest_version: []const u8,
    probe: InstallProbe,
    target: Target,
    base_url: []const u8 = default_base_url,
    allow_prerelease: bool = false,
    allow_loopback_http: bool = false,
    check_only: bool = false,
};

pub const UpdatePlan = struct {
    action: UpdateAction,
    current_version: []u8,
    target_version: []u8,
    install_method: InstallMethod,
    target: Target,
    can_self_update: bool,
    check_only: bool,
    asset: ?AssetSpec = null,
    verification: ?VerificationPlan = null,
    command_hint: ?[]u8 = null,
    message: []const u8,

    pub fn deinit(self: *UpdatePlan, a: Allocator) void {
        a.free(self.current_version);
        a.free(self.target_version);
        if (self.asset) |spec| spec.deinit(a);
        if (self.verification) |v| v.deinit(a);
        if (self.command_hint) |h| a.free(h);
    }

    pub fn exitCode(self: UpdatePlan) u8 {
        return switch (self.action) {
            .up_to_date, .update_available, .prerelease_skipped => 0,
            .invalid_url => 1,
            .managed_by_homebrew, .source_build, .unsupported_platform, .unknown_install_method => if (self.check_only) 0 else 1,
        };
    }
};

fn stoppedPlan(action: UpdateAction, cur: []u8, lat: []u8, method: InstallMethod, input: PlanInput, hint: ?[]u8, message: []const u8) UpdatePlan {
    return .{ .action = action, .current_version = cur, .target_version = lat, .install_method = method, .target = input.target, .can_self_update = false, .check_only = input.check_only, .command_hint = hint, .message = message };
}

/// Produce a self-update plan for a requested version without modifying disk or performing network I/O.
pub fn planUpdate(a: Allocator, input: PlanInput) !UpdatePlan {
    const cur = try SemVer.parse(input.current_version);
    const lat = try SemVer.parse(input.latest_version);
    const cur_str = try cur.allocCanonical(a);
    errdefer a.free(cur_str);
    const lat_str = try lat.allocCanonical(a);
    errdefer a.free(lat_str);
    const method = detectInstallMethod(input.probe);

    if (lat.order(cur) != .gt) return stoppedPlan(.up_to_date, cur_str, lat_str, method, input, null, "The requested version is not newer than this build.");
    if (lat.isPrerelease() and !input.allow_prerelease) {
        return stoppedPlan(.prerelease_skipped, cur_str, lat_str, method, input, try a.dupe(u8, "tensorfold update --allow-prerelease"), "Skipping pre-release version because --allow-prerelease is not enabled.");
    }
    switch (method) {
        .homebrew => return stoppedPlan(.managed_by_homebrew, cur_str, lat_str, method, input, try a.dupe(u8, "brew upgrade tensorfold"), "Refusing to overwrite a Homebrew-managed installation; upgrade with Homebrew instead."),
        .source_build => return stoppedPlan(.source_build, cur_str, lat_str, method, input, try a.dupe(u8, "git pull && zig build"), "Refusing to overwrite a local source build; pull and rebuild with Zig instead."),
        .unknown => return stoppedPlan(.unknown_install_method, cur_str, lat_str, method, input, null, "Refusing to overwrite an installation at an unrecognized location."),
        .standalone_archive => {},
    }
    const clean_url = validateBaseUrl(input.base_url, input.allow_loopback_http) catch {
        return stoppedPlan(.invalid_url, cur_str, lat_str, method, input, null, "Refusing insecure or malformed release base URL (HTTPS is required).");
    };
    switch (try selectAsset(a, input.target, lat)) {
        .unsupported => |u| return stoppedPlan(.unsupported_platform, cur_str, lat_str, method, input, u.command_hint, u.message),
        .asset => |spec| {
            errdefer spec.deinit(a);
            const archive_url = try std.fmt.allocPrint(a, "{s}/v{s}/{s}", .{ clean_url, lat_str, spec.asset_name });
            errdefer a.free(archive_url);
            const checksum_url = try std.fmt.allocPrint(a, "{s}/v{s}/{s}", .{ clean_url, lat_str, spec.checksum_name });
            errdefer a.free(checksum_url);
            const signature_url = try std.fmt.allocPrint(a, "{s}/v{s}/{s}", .{ clean_url, lat_str, spec.signature_name });
            return .{
                .action = .update_available,
                .current_version = cur_str,
                .target_version = lat_str,
                .install_method = method,
                .target = input.target,
                .can_self_update = true,
                .check_only = input.check_only,
                .asset = spec,
                .verification = .{ .enforce_https = std.mem.startsWith(u8, clean_url, "https://"), .preserve_grammar_library = spec.grammar_library != null, .archive_url = archive_url, .checksum_url = checksum_url, .signature_url = signature_url },
                .message = "Standalone archive update planned for the requested version; nothing was downloaded or verified.",
            };
        },
    }
}

pub const CliOptions = struct {
    check_only: bool = false,
    version: ?[]const u8 = null,
    base_url: []const u8 = default_base_url,
    allow_prerelease: bool = false,
    json: bool = false,
    help: bool = false,
};

pub fn parseArgs(args: []const []const u8) ?CliOptions {
    var opts: CliOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            opts.help = true;
        } else if (std.mem.eql(u8, arg, "--check")) {
            opts.check_only = true;
        } else if (std.mem.eql(u8, arg, "--allow-prerelease")) {
            opts.allow_prerelease = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else if (std.mem.eql(u8, arg, "--version")) {
            if (i + 1 >= args.len or !isSafeArg(args[i + 1])) return null;
            i += 1;
            opts.version = args[i];
        } else if (std.mem.eql(u8, arg, "--base-url")) {
            if (i + 1 >= args.len or !isSafeArg(args[i + 1])) return null;
            i += 1;
            opts.base_url = args[i];
        } else return null;
    }
    return opts;
}

fn isSafeArg(value: []const u8) bool {
    if (value.len == 0) return false;
    for (value) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

/// Format an update plan as concise human-readable text.
pub fn writeHuman(plan: UpdatePlan, w: *std.Io.Writer) !void {
    try w.print("Current:  v{s}\nTarget:   v{s}\nMethod:   {s}\nPlatform: {s}-{s} ({s})\nStatus:   {s}\nDetail:   {s}\n", .{
        plan.current_version,     plan.target_version,        @tagName(plan.install_method),
        @tagName(plan.target.os), @tagName(plan.target.arch), @tagName(plan.target.backend),
        @tagName(plan.action),    plan.message,
    });
    if (plan.asset) |spec| {
        if (spec.grammar_library) |lib| try w.print("Asset:    {s} -> {s} (+ {s})\n", .{ spec.asset_name, spec.installed_binary, lib }) else try w.print("Asset:    {s} -> {s}\n", .{ spec.asset_name, spec.installed_binary });
    }
    if (plan.verification) |v| try w.print("Archive:   {s}\nChecksum:  {s} (SHA-256 to check before extraction)\nSignature: {s} (Ed25519 release signature to check before trusting SHA-256)\n", .{ v.archive_url, v.checksum_url, v.signature_url });
    if (plan.command_hint) |cmd| try w.print("Run:      {s}\n", .{cmd});
}

/// Format an update plan as canonical single-object JSON.
pub fn writeJson(plan: UpdatePlan, w: *std.Io.Writer) !void {
    try w.writeByte('{');
    try jsonField(w, "", "action", @tagName(plan.action));
    try jsonField(w, ",", "current_version", plan.current_version);
    try jsonField(w, ",", "target_version", plan.target_version);
    try jsonField(w, ",", "install_method", @tagName(plan.install_method));
    try w.writeAll(",\"platform\":{");
    try jsonField(w, "", "os", @tagName(plan.target.os));
    try jsonField(w, ",", "arch", @tagName(plan.target.arch));
    try jsonField(w, ",", "backend", @tagName(plan.target.backend));
    try w.print("}},\"can_self_update\":{s},\"check_only\":{s}", .{ jsonBool(plan.can_self_update), jsonBool(plan.check_only) });
    try jsonField(w, ",", "message", plan.message);
    try w.writeAll(",\"command_hint\":");
    try writeJsonOpt(w, plan.command_hint);
    try w.writeAll(",\"asset\":");
    if (plan.asset) |spec| {
        try w.writeByte('{');
        try jsonField(w, "", "name", spec.asset_name);
        try jsonField(w, ",", "checksum_name", spec.checksum_name);
        try jsonField(w, ",", "signature_name", spec.signature_name);
        try jsonField(w, ",", "platform_slug", spec.platform_slug);
        try jsonField(w, ",", "installed_binary", spec.installed_binary);
        try w.writeAll(",\"grammar_library\":");
        try writeJsonOpt(w, spec.grammar_library);
        try w.writeByte('}');
    } else try w.writeAll("null");
    try w.writeAll(",\"verification\":");
    if (plan.verification) |v| {
        try w.print("{{\"enforce_https\":{s},\"verify_ed25519_signature\":{s},\"verify_sha256_before_extract\":{s},\"verify_archive_paths\":{s},\"atomic_binary_replace\":{s},\"preserve_grammar_library\":{s}", .{ jsonBool(v.enforce_https), jsonBool(v.verify_ed25519_signature), jsonBool(v.verify_sha256_before_extract), jsonBool(v.verify_archive_paths), jsonBool(v.atomic_binary_replace), jsonBool(v.preserve_grammar_library) });
        try jsonField(w, ",", "archive_url", v.archive_url);
        try jsonField(w, ",", "checksum_url", v.checksum_url);
        try jsonField(w, ",", "signature_url", v.signature_url);
        try w.writeByte('}');
    } else try w.writeAll("null");
    try w.writeAll("}\n");
}
fn jsonBool(v: bool) []const u8 {
    return if (v) "true" else "false";
}
fn jsonField(w: *std.Io.Writer, sep: []const u8, key: []const u8, val: []const u8) !void {
    try w.print("{s}\"{s}\":", .{ sep, key });
    try writeJsonString(w, val);
}
fn writeJsonOpt(w: *std.Io.Writer, text: ?[]const u8) !void {
    if (text) |s| try writeJsonString(w, s) else try w.writeAll("null");
}
fn writeJsonString(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u00{x:0>2}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}
