//! Read-only multi-GPU tensor-parallel preflight over text the caller already read: no file or driver access.
const std = @import("std");

pub const Severity = enum(u8) {
    ok = 0,
    warn = 1,
    critical = 2,

    pub fn worse(a: Severity, b: Severity) Severity {
        return if (@backingInt(b) > @backingInt(a)) b else a;
    }
};

pub const Check = enum { relaxed_ordering, iommu, memlock, nofile };

/// One check's verdict; `message` and `remediation` are static text, empty remediation when nothing is to be done.
pub const Finding = struct {
    check: Check,
    severity: Severity,
    skipped: bool = false,
    observed: ?u64 = null,
    message: []const u8,
    remediation: []const u8 = "",
};

/// Exact remediation strings, kept public so a doctor screen and its tests quote the same bytes.
pub const remedy = struct {
    pub const relaxed_ordering = "add `options nvidia NVreg_EnablePCIERelaxedOrderingMode=1` to " ++
        "/etc/modprobe.d/nvidia.conf, rebuild the initramfs and reboot";
    pub const iommu = "add `iommu=pt` to the kernel command line (or turn the IOMMU off in firmware) and reboot";
    pub const memlock = "raise RLIMIT_MEMLOCK to unlimited: `ulimit -l unlimited`, " ++
        "systemd `LimitMEMLOCK=infinity`, " ++
        "or a container's `--ulimit memlock=-1:-1`";
    pub const nofile = "raise RLIMIT_NOFILE to at least 65536: `ulimit -n 65536`, systemd `LimitNOFILE=65536`, " ++
        "or a container's `--ulimit nofile=65536:65536`";
};

pub const Policy = struct {
    memlock_critical_below: u64 = 64 << 20,
    nofile_critical_below: u64 = 1024,
    nofile_warn_below: u64 = 65536,
};

/// Everything the checks read: `null` text means the source was unreadable, and `null` limits are unlimited.
pub const Input = struct {
    cmdline: ?[]const u8,
    nvidia_params: ?[]const u8,
    memlock_bytes: ?u64,
    nofile_soft: ?u64,
    tp_world_size: u32,
    has_nvlink: bool,
    /// Applicable IOMMU driver family, supplied by the caller; null keeps vendor conflicts uncertain.
    active_iommu_vendor: ?IommuVendor = null,
};

pub const Report = struct {
    findings: [4]Finding,

    pub fn worst(self: *const Report) Severity {
        var s: Severity = .ok;
        for (self.findings) |f| s = s.worse(f.severity);
        return s;
    }

    pub fn get(self: *const Report, check: Check) Finding {
        return self.findings[@backingInt(check)];
    }
};

pub const Param = struct { key: []const u8, value: ?[]const u8 };

/// Kernel command-line parameters in boot order; a no-value `--` ends parsing after quotes are stripped.
pub const CmdlineIterator = struct {
    text: []const u8,
    at: usize = 0,

    pub fn next(self: *CmdlineIterator) ?Param {
        const t = self.text;
        while (self.at < t.len and std.ascii.isWhitespace(t[self.at])) self.at += 1;
        if (self.at >= t.len) return null;
        const start = self.at;
        var quoted = false;
        var equals: ?usize = null;
        while (self.at < t.len) : (self.at += 1) {
            const c = t[self.at];
            if (std.ascii.isWhitespace(c) and !quoted) break;
            if (c == '=' and equals == null) equals = self.at;
            if (c == '"') quoted = !quoted;
        }
        const token = t[start..self.at];
        if (equals == null and std.mem.eql(u8, unquote(token), "--")) {
            self.at = t.len;
            return null;
        }
        if (equals) |e| return .{ .key = unquote(t[start..e]), .value = unquote(t[e + 1 .. self.at]) };
        return .{ .key = unquote(token), .value = null };
    }
};

fn unquote(s: []const u8) []const u8 {
    var r = s;
    if (r.len > 0 and r[0] == '"') r = r[1..];
    if (r.len > 0 and r[r.len - 1] == '"') r = r[0 .. r.len - 1];
    return r;
}

/// Parameter names match with `-` and `_` treated alike, as the kernel's own comparison does.
pub fn keyEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        const xn: u8 = if (x == '-') '_' else x;
        const yn: u8 = if (y == '-') '_' else y;
        if (xn != yn) return false;
    }
    return true;
}

/// The last value given for `key`, as later parameters override earlier ones; a bare key reads as "".
pub fn cmdlineValue(cmdline: []const u8, key: []const u8) ?[]const u8 {
    var it: CmdlineIterator = .{ .text = cmdline };
    var found: ?[]const u8 = null;
    while (it.next()) |p| {
        if (keyEql(p.key, key)) found = p.value orelse "";
    }
    return found;
}

pub const IommuMode = enum { unspecified, off, passthrough, translated, uncertain };
pub const IommuVendor = enum { intel, amd };

const VendorOptions = struct {
    disabled: ?bool = null,
    force_isolation: bool = false,

    fn apply(self: *VendorOptions, value: []const u8, vendor: IommuVendor) void {
        var items = std.mem.splitScalar(u8, value, ',');
        while (items.next()) |item| {
            if (std.mem.eql(u8, item, "off")) {
                self.disabled = true;
            } else if (std.mem.eql(u8, item, "on")) {
                if (vendor == .intel or self.disabled == null) self.disabled = false;
            } else if (vendor == .amd and std.mem.eql(u8, item, "force_enable")) {
                if (self.disabled == null) self.disabled = false;
            } else if (vendor == .amd and std.mem.eql(u8, item, "force_isolation")) {
                self.force_isolation = true;
            }
        }
    }

    fn mode(self: VendorOptions, domain: IommuMode, enabled: bool) IommuMode {
        if (self.disabled == true) return .off;
        if (self.force_isolation) return .translated;
        if (domain != .unspecified) return domain;
        return if (enabled or self.disabled == false) .translated else .unspecified;
    }
};

/// With no active vendor, a vendor-specific disable alone cannot establish that the host IOMMU is off.
pub fn iommuMode(cmdline: []const u8) IommuMode {
    return iommuModeForVendor(cmdline, null);
}

/// Domain setters are processed in boot order; global off and the applicable vendor's disable remain separate.
pub fn iommuModeForVendor(cmdline: []const u8, active_vendor: ?IommuVendor) IommuMode {
    var it: CmdlineIterator = .{ .text = cmdline };
    var domain: IommuMode = .unspecified;
    var global_off = false;
    var enabled = false;
    var intel: VendorOptions = .{};
    var amd: VendorOptions = .{};
    while (it.next()) |p| {
        const value = p.value orelse continue;
        if (keyEql(p.key, "iommu")) {
            var items = std.mem.splitScalar(u8, value, ',');
            while (items.next()) |item| {
                if (std.mem.eql(u8, item, "off")) global_off = true;
                if (std.mem.eql(u8, item, "pt")) domain = .passthrough;
                if (std.mem.eql(u8, item, "nopt")) domain = .translated;
                if (std.mem.eql(u8, item, "on") or std.mem.eql(u8, item, "force")) enabled = true;
            }
        } else if (keyEql(p.key, "iommu.passthrough")) {
            if (std.mem.eql(u8, value, "1") or std.mem.eql(u8, value, "on") or std.mem.eql(u8, value, "y"))
                domain = .passthrough;
            if (std.mem.eql(u8, value, "0") or std.mem.eql(u8, value, "off") or std.mem.eql(u8, value, "n"))
                domain = .translated;
        } else if (keyEql(p.key, "intel_iommu")) {
            intel.apply(value, .intel);
        } else if (keyEql(p.key, "amd_iommu")) {
            amd.apply(value, .amd);
        }
    }
    if (global_off) return .off;
    const intel_mode = intel.mode(domain, enabled);
    const amd_mode = amd.mode(domain, enabled);
    if (active_vendor) |vendor| return if (vendor == .intel) intel_mode else amd_mode;
    if (intel_mode == amd_mode) return intel_mode;
    if (intel_mode == .off or amd_mode == .off) return .uncertain;
    if (intel_mode == .passthrough or amd_mode == .passthrough) return .uncertain;
    return .translated;
}

/// Value of `Key: value` in `/proc/driver/nvidia/params` text, surrounding blanks and quotes removed.
pub fn paramValue(params: []const u8, key: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, params, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.mem.eql(u8, std.mem.trimEnd(u8, line[0..colon], " \t"), key)) continue;
        return unquote(std.mem.trim(u8, line[colon + 1 ..], " \t"));
    }
    return null;
}

pub const relaxed_ordering_param = "EnablePCIERelaxedOrderingMode";
pub const relaxed_ordering_cmdline = "nvidia.NVreg_EnablePCIERelaxedOrderingMode";

/// Relaxed-ordering mode: the driver's live value wins; the module option on the command line is the fallback.
pub fn relaxedOrderingValue(params: ?[]const u8, cmdline: ?[]const u8) ?[]const u8 {
    if (params) |p| if (paramValue(p, relaxed_ordering_param)) |v| return v;
    if (cmdline) |c| return cmdlineValue(c, relaxed_ordering_cmdline);
    return null;
}

pub const Limits = struct { memlock_bytes: ?u64, nofile_soft: ?u64 };

/// Soft limits from `/proc/<pid>/limits` text; `null` is unlimited, and a missing or unparseable row is an error.
pub fn parseLimits(text: []const u8) error{BadLimits}!Limits {
    return .{
        .memlock_bytes = try softLimit(text, "Max locked memory"),
        .nofile_soft = try softLimit(text, "Max open files"),
    };
}

fn softLimit(text: []const u8, name: []const u8) error{BadLimits}!?u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, name)) continue;
        const rest = line[name.len..];
        if (rest.len == 0 or rest[0] != ' ') continue;
        var words = std.mem.tokenizeAny(u8, rest, " \t\r");
        const soft = words.next() orelse return error.BadLimits;
        if (std.mem.eql(u8, soft, "unlimited")) return null;
        for (soft) |c| if (!std.ascii.isDigit(c)) return error.BadLimits;
        return std.fmt.parseInt(u64, soft, 10) catch error.BadLimits;
    }
    return error.BadLimits;
}

fn digits(value: []const u8) ?u64 {
    if (value.len == 0) return null;
    for (value) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(u64, value, 10) catch null;
}

fn relaxedOrdering(input: Input) Finding {
    const value = relaxedOrderingValue(input.nvidia_params, input.cmdline) orelse return .{
        .check = .relaxed_ordering,
        .severity = .warn,
        .message = "PCIe relaxed ordering is unknown: the NVIDIA driver parameters could not be read",
        .remediation = remedy.relaxed_ordering,
    };
    const n = digits(value);
    if (n != null and n.? == 1) return .{
        .check = .relaxed_ordering,
        .severity = .ok,
        .observed = 1,
        .message = "PCIe relaxed ordering is on",
    };
    return .{
        .check = .relaxed_ordering,
        .severity = .warn,
        .observed = n,
        .message = "PCIe relaxed ordering is off: peer all-reduce over PCIe can run 2-3x slower",
        .remediation = remedy.relaxed_ordering,
    };
}

fn iommu(input: Input) Finding {
    const cmdline = input.cmdline orelse return .{
        .check = .iommu,
        .severity = .warn,
        .message = "IOMMU mode is unknown: the kernel command line could not be read",
        .remediation = remedy.iommu,
    };
    const mode = iommuModeForVendor(cmdline, input.active_iommu_vendor);
    return switch (mode) {
        .off => .{ .check = .iommu, .severity = .ok, .message = "IOMMU is off" },
        .passthrough => .{ .check = .iommu, .severity = .ok, .message = "IOMMU is in passthrough mode" },
        .translated => .{
            .check = .iommu,
            .severity = .critical,
            .message = "IOMMU translation is on: peer copies between GPUs are remapped and can stall or fail",
            .remediation = remedy.iommu,
        },
        .unspecified => .{
            .check = .iommu,
            .severity = .warn,
            .message = "IOMMU mode is not on the kernel command line: the default may translate peer copies",
            .remediation = remedy.iommu,
        },
        .uncertain => .{
            .check = .iommu,
            .severity = .warn,
            .message = "IOMMU vendor options disagree: the active vendor is unknown and peer copies may translate",
            .remediation = remedy.iommu,
        },
    };
}

fn memlock(input: Input, policy: Policy) Finding {
    const bytes = input.memlock_bytes orelse
        return .{ .check = .memlock, .severity = .ok, .message = "RLIMIT_MEMLOCK is unlimited" };
    const critical = bytes < policy.memlock_critical_below;
    return .{
        .check = .memlock,
        .severity = if (critical) .critical else .warn,
        .observed = bytes,
        .message = if (critical)
            "RLIMIT_MEMLOCK is too low for pinned staging, io_uring and RDMA buffers"
        else
            "RLIMIT_MEMLOCK is finite: large pinned staging, io_uring or RDMA buffers can fail to lock",
        .remediation = remedy.memlock,
    };
}

fn nofile(input: Input, policy: Policy) Finding {
    const soft = input.nofile_soft orelse
        return .{ .check = .nofile, .severity = .ok, .message = "RLIMIT_NOFILE is unlimited" };
    const critical = soft < policy.nofile_critical_below;
    if (!critical and soft >= policy.nofile_warn_below)
        return .{ .check = .nofile, .severity = .ok, .observed = soft, .message = "RLIMIT_NOFILE is high enough" };
    return .{
        .check = .nofile,
        .severity = if (critical) .critical else .warn,
        .observed = soft,
        .message = if (critical)
            "RLIMIT_NOFILE is too low: checkpoint shards, sockets and peer handles will run out"
        else
            "RLIMIT_NOFILE is low: many checkpoint shards, sockets and peer handles can run out",
        .remediation = remedy.nofile,
    };
}

fn skipped(check: Check, single: bool) Finding {
    return .{
        .check = check,
        .severity = .ok,
        .skipped = true,
        .message = if (single) "skipped: one GPU, no PCIe peer traffic" else "skipped: GPUs talk over NVLink",
    };
}

/// Runs every check in `Check` order. PCIe-only checks are skipped for one GPU or an NVLink group.
pub fn evaluate(input: Input, policy: Policy) error{BadWorldSize}!Report {
    if (input.tp_world_size == 0) return error.BadWorldSize;
    const pcie = input.tp_world_size > 1 and !input.has_nvlink;
    const single = input.tp_world_size == 1;
    return .{ .findings = .{
        if (pcie) relaxedOrdering(input) else skipped(.relaxed_ordering, single),
        if (pcie) iommu(input) else skipped(.iommu, single),
        memlock(input, policy),
        nofile(input, policy),
    } };
}

test "severity order and Check index line up with Report.findings" {
    try std.testing.expectEqual(Severity.critical, Severity.warn.worse(.critical));
    try std.testing.expectEqual(Severity.warn, Severity.warn.worse(.ok));
    const r = try evaluate(.{
        .cmdline = "",
        .nvidia_params = null,
        .memlock_bytes = null,
        .nofile_soft = null,
        .tp_world_size = 1,
        .has_nvlink = false,
    }, .{});
    for (r.findings, 0..) |f, i| try std.testing.expectEqual(i, @backingInt(f.check));
}
