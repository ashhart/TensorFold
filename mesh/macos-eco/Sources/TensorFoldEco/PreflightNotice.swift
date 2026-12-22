// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

/// Defense-in-depth operator preflight checklist for running TensorFold shards on macOS.
/// Intentionally omits all host-identifying metadata (hostnames, serials, UUIDs, IPs, or users).
public struct PreflightNotice: Codable, Hashable, Sendable, Equatable {
    public static let defaultPrivacyBoundary: String =
        "A hardened macOS host protects against disk logging and IP leakage via VPN/VLAN isolation, zero-log configuration, and mode-0600 Unix sockets, NOT hardware memory encryption like Confidential Computing TEEs."

    public let vpnRecommended: Bool
    public let dedicatedVlanRecommended: Bool
    public let noPersonalDataOnHost: Bool
    public let unixSocketMode0600: Bool
    public let zeroLogVerified: Bool
    public let exactPrivacyBoundary: String

    public static let standard = PreflightNotice()

    public init(
        vpnRecommended: Bool = true,
        dedicatedVlanRecommended: Bool = true,
        noPersonalDataOnHost: Bool = true,
        unixSocketMode0600: Bool = true,
        zeroLogVerified: Bool = true,
        exactPrivacyBoundary: String = PreflightNotice.defaultPrivacyBoundary
    ) {
        self.vpnRecommended = vpnRecommended
        self.dedicatedVlanRecommended = dedicatedVlanRecommended
        self.noPersonalDataOnHost = noPersonalDataOnHost
        self.unixSocketMode0600 = unixSocketMode0600
        self.zeroLogVerified = zeroLogVerified
        self.exactPrivacyBoundary = exactPrivacyBoundary
    }

    /// Formats the preflight notice as deterministic, sorted-key JSON.
    public func formattedJSON(prettyPrinted: Bool = true) throws -> String {
        let encoder = JSONEncoder()
        var formatting: JSONEncoder.OutputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        if prettyPrinted {
            formatting.insert(.prettyPrinted)
        }
        encoder.outputFormatting = formatting
        let data = try encoder.encode(self)
        return String(decoding: data, as: UTF8.self)
    }

    /// Formats the preflight notice as a human-readable operator checklist.
    public func formattedText() -> String {
        func mark(_ value: Bool) -> String {
            value ? "[x]" : "[ ]"
        }

        let lines: [String] = [
            "TensorFold macOS Eco Mode — Operator Preflight Checklist",
            "--------------------------------------------------------",
            "\(mark(vpnRecommended)) VPN recommended: route shard traffic through a dedicated VPN tunnel to mask residential IP.",
            "\(mark(dedicatedVlanRecommended)) Dedicated VLAN recommended: isolate the inference host from personal LAN devices.",
            "\(mark(noPersonalDataOnHost)) No personal data on host: avoid storing personal files, credentials, or Apple ID data on dedicated hosts.",
            "\(mark(unixSocketMode0600)) Unix socket mode 0600: restrict local mlx_tf IPC socket permissions to the runner account only.",
            "\(mark(zeroLogVerified)) Zero-log verified: confirm prompt/token payload logging is disabled on disk.",
            "",
            "Privacy Boundary:",
            exactPrivacyBoundary,
        ]
        return lines.joined(separator: "\n")
    }
}
