// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Darwin
import Foundation
import IOKit
import IOKit.ps

/// Reads anonymous macOS host telemetry using `ProcessInfo`, Mach VM counters,
/// `sysctlbyname`, and non-identifying IOKit power/HID idle properties.
/// Never collects hardware serial numbers, platform UUIDs, hostnames, or usernames.
public struct SystemTelemetryReader: TelemetryReading, Sendable {
    public init() {}

    public func read() -> HostTelemetry {
        let info = ProcessInfo.processInfo
        let thermalState = Self.mapThermalState(info.thermalState)
        let totalMemoryMib = info.physicalMemory / (1024 * 1024)
        let freeMemoryMib = min(Self.readAvailableMemoryMib(), totalMemoryMib)
        let memoryPressure = Self.readMemoryPressure(
            freeMib: freeMemoryMib,
            totalMib: totalMemoryMib
        )
        let power = Self.readPowerState()
        let ownerIdleSeconds = Self.readHIDIdleSeconds()

        return HostTelemetry(
            thermalState: thermalState,
            onACPower: power.onACPower,
            batteryPercent: power.batteryPercent,
            ownerActiveSecondsAgo: ownerIdleSeconds,
            freeMemoryMib: freeMemoryMib,
            totalMemoryMib: totalMemoryMib,
            memoryPressure: memoryPressure
        )
    }

    private static func mapThermalState(_ state: ProcessInfo.ThermalState) -> ThermalLevel {
        switch state {
        case .nominal:
            return .nominal
        case .fair:
            return .fair
        case .serious:
            return .serious
        case .critical:
            return .critical
        @unknown default:
            return .serious
        }
    }

    private static func readAvailableMemoryMib() -> UInt64 {
        let pageSizeLong = sysconf(_SC_PAGESIZE)
        guard pageSizeLong > 0 else { return 0 }
        let pageSize = UInt64(pageSizeLong)

        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride
        )
        let hostPort = mach_host_self()
        defer {
            mach_port_deallocate(mach_task_self_, hostPort)
        }

        let status: kern_return_t = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rebound in
                host_statistics64(hostPort, HOST_VM_INFO64, rebound, &count)
            }
        }
        guard status == KERN_SUCCESS else {
            return 0
        }

        let reclaimablePages = UInt64(stats.free_count)
            + UInt64(stats.inactive_count)
            + UInt64(stats.speculative_count)
            + UInt64(stats.purgeable_count)
        let (partialBytes, overflow) = reclaimablePages.multipliedReportingOverflow(by: pageSize)
        let availableBytes = overflow ? UInt64.max : partialBytes
        return availableBytes / (1024 * 1024)
    }

    private static func readMemoryPressure(freeMib: UInt64, totalMib: UInt64) -> MemoryPressure {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        let rc = sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0)
        if rc == 0 {
            switch level {
            case 4:
                return .critical
            case 2:
                return .warn
            case 1:
                return .normal
            default:
                break
            }
        }

        // Conservative ratio fallback if sysctl is unavailable.
        guard totalMib > 0 else { return .critical }
        let freeRatio = Double(freeMib) / Double(totalMib)
        if freeRatio < 0.05 {
            return .critical
        } else if freeRatio < 0.15 {
            return .warn
        }
        return .normal
    }

    private static func readPowerState() -> (onACPower: Bool, batteryPercent: Int?) {
        guard let snapshot = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let sources = IOPSCopyPowerSourcesList(snapshot)?.takeRetainedValue() as? [CFTypeRef] else {
            // Desktop Macs without battery power sources run on AC power.
            return (true, nil)
        }
        if sources.isEmpty {
            return (true, nil)
        }

        for source in sources {
            guard let description = IOPSGetPowerSourceDescription(snapshot, source)?
                .takeUnretainedValue() as? [String: Any] else {
                continue
            }
            if let sourceType = description[kIOPSTypeKey] as? String,
               sourceType != kIOPSInternalBatteryType {
                continue
            }

            let state = description[kIOPSPowerSourceStateKey] as? String
            let onAC = (state == kIOPSACPowerValue)

            var batteryPercent: Int?
            if let current = description[kIOPSCurrentCapacityKey] as? Int,
               let maximum = description[kIOPSMaxCapacityKey] as? Int,
               maximum > 0 {
                let rawPct = (Double(current) / Double(maximum) * 100.0).rounded()
                if rawPct.isFinite {
                    batteryPercent = Int(max(0.0, min(100.0, rawPct)))
                }
            }
            return (onAC, batteryPercent)
        }

        return (true, nil)
    }

    private static func readHIDIdleSeconds() -> TimeInterval {
        guard let matching = IOServiceMatching("IOHIDSystem") else {
            return 0
        }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != 0 else {
            return 0
        }
        defer {
            IOObjectRelease(service)
        }

        guard let rawProperty = IORegistryEntryCreateCFProperty(
            service,
            "HIDIdleTime" as CFString,
            kCFAllocatorDefault,
            0
        )?.takeRetainedValue() else {
            return 0
        }

        if let number = rawProperty as? NSNumber {
            let nanoseconds = number.uint64Value
            return TimeInterval(nanoseconds) / 1_000_000_000.0
        }

        if let data = rawProperty as? Data, data.count == MemoryLayout<UInt64>.size {
            var nanoseconds: UInt64 = 0
            _ = withUnsafeMutableBytes(of: &nanoseconds) { dst in
                data.copyBytes(to: dst)
            }
            return TimeInterval(nanoseconds) / 1_000_000_000.0
        }

        return 0
    }
}
