import CoreMedia
import Foundation
import IOKit

enum CaptureTransportKind: Sendable, Equatable {
    case usb
    case nonUSB
    case unknown
}

struct USBHostDeviceSnapshot: Sendable, Equatable {
    let vendorID: Int
    let productID: Int
    let locationID: UInt32
    let linkSpeedBps: UInt64?
}

struct CaptureUSBLinkInfo: Sendable, Equatable {
    let transport: CaptureTransportKind
    let linkSpeedBps: UInt64?
    let vendorID: Int?
    let productID: Int?
    let locationID: UInt32?

    var isUSB2Bottleneck: Bool {
        guard transport == .usb, let bps = linkSpeedBps else { return false }
        return bps <= 480_000_000
    }
}

struct UVCUniqueIDComponents: Sendable, Equatable {
    let locationID: UInt32
    let vendorID: Int
    let productID: Int
}

struct CaptureLinkAdvisory: Sendable, Equatable, Identifiable {
    enum Kind: String, Sendable, Equatable {
        case usb2Link
        case compressedFormat
        case prefer5994Transport
    }

    let kind: Kind
    let message: AppText
    var id: Kind { kind }
}

struct CaptureLinkReport: Sendable, Equatable {
    let usbLinkLabel: AppText
    let captureFormatLabel: AppText
    let transportRateLabel: AppText
    let contentRateLabel: AppText
    let advisories: [CaptureLinkAdvisory]
}

enum CaptureLinkDiagnostics {
    /// Cached once per process; set `PLAYGLIDE_SIGNAL_DIAGNOSTICS=0` for exact baseline rollback.
    static let isEnabled = ProcessInfo.processInfo.environment["PLAYGLIDE_SIGNAL_DIAGNOSTICS"] != "0"

    /// `kIOAudioDeviceTransportTypeUSB` (`'usb '`, `IOKit/audio/IOAudioTypes.h:476`).
    static let usbTransportType: UInt32 = 0x7573_6220

    static func parseUVCUniqueID(_ uniqueID: String) -> UVCUniqueIDComponents? {
        let lower = uniqueID.lowercased()
        guard lower.hasPrefix("0x") else { return nil }
        let hex = lower.dropFirst(2)
        // macOS strips leading zeros from `locationID` (e.g. `0x12000000fd9009b` has 15 hex chars),
        // so parse right-to-left: pid (4) + vid (4) + locationID (1..8).
        guard hex.count >= 9, hex.count <= 16 else { return nil }
        let pidHex = hex.suffix(4)
        let vidHex = hex.dropLast(4).suffix(4)
        let locHex = hex.dropLast(8)
        guard let locationID = UInt32(locHex, radix: 16),
            let vendorID = Int(vidHex, radix: 16),
            let productID = Int(pidHex, radix: 16)
        else { return nil }
        return UVCUniqueIDComponents(locationID: locationID, vendorID: vendorID, productID: productID)
    }

    static func matchUSBLink(
        uniqueID: String, transportType: Int32, usbDevices: [USBHostDeviceSnapshot]
    ) -> CaptureUSBLinkInfo {
        let raw = UInt32(bitPattern: transportType)
        guard raw != 0 else {
            return CaptureUSBLinkInfo(
                transport: .unknown, linkSpeedBps: nil, vendorID: nil, productID: nil, locationID: nil)
        }
        guard raw == usbTransportType else {
            return CaptureUSBLinkInfo(
                transport: .nonUSB, linkSpeedBps: nil, vendorID: nil, productID: nil, locationID: nil)
        }
        guard let parsed = parseUVCUniqueID(uniqueID) else {
            return CaptureUSBLinkInfo(
                transport: .usb, linkSpeedBps: nil, vendorID: nil, productID: nil, locationID: nil)
        }
        let matches = usbDevices.filter {
            $0.locationID == parsed.locationID && $0.vendorID == parsed.vendorID && $0.productID == parsed.productID
        }
        guard matches.count == 1, let match = matches.first else {
            return CaptureUSBLinkInfo(
                transport: .usb, linkSpeedBps: nil, vendorID: parsed.vendorID,
                productID: parsed.productID, locationID: parsed.locationID)
        }
        let validBps = match.linkSpeedBps.flatMap { $0 > 0 ? $0 : nil }
        return CaptureUSBLinkInfo(
            transport: .usb, linkSpeedBps: validBps, vendorID: parsed.vendorID,
            productID: parsed.productID, locationID: parsed.locationID)
    }

    static func formatLinkSpeed(bps: UInt64?) -> AppText? {
        guard let bps, bps > 0 else { return nil }
        if bps >= 1_000_000_000 {
            if bps % 1_000_000_000 == 0 {
                return AppText(verbatim: "\(bps / 1_000_000_000) Gbps")
            }
            return AppText(verbatim: String(format: "%.1f Gbps", Double(bps) / 1e9))
        }
        if bps == 480_000_000 {
            return AppText(verbatim: "480 Mbps (USB 2.0)")
        }
        if bps >= 1_000_000, bps % 1_000_000 == 0 {
            return AppText(verbatim: "\(bps / 1_000_000) Mbps")
        }
        return AppText(verbatim: String(format: "%.1f Mbps", Double(bps) / 1e6))
    }

    static func isSixtyIntegerRate(_ duration: CMTime) -> Bool {
        guard duration.isNumeric, duration.seconds > 0 else { return false }
        return abs((1.0 / duration.seconds) - 60.0) < 0.01
    }

    static func isNTSC5994Rate(_ duration: CMTime) -> Bool {
        guard duration.isNumeric, duration.seconds > 0 else { return false }
        return abs((1.0 / duration.seconds) - (60_000.0 / 1001.0)) < 0.01
    }

    static func formatTransportRate(duration: CMTime) -> AppText {
        guard duration.isNumeric, duration.seconds > 0 else { return AppText(verbatim: "—") }
        let fps = 1.0 / duration.seconds
        if duration.timescale <= 120_000 {
            return AppText(verbatim: "\(String(format: "%.2f", fps)) fps (\(duration.value)/\(duration.timescale))")
        }
        return AppText(verbatim: "\(String(format: "%.2f", fps)) fps")
    }

    static func hasMatching5994Format(
        for selected: CaptureFormatDescriptor, in formats: [CaptureFormatDescriptor]
    ) -> Bool {
        guard isSixtyIntegerRate(selected.duration) else { return false }
        return formats.contains {
            $0.size == selected.size && $0.subtype == selected.subtype && isNTSC5994Rate($0.duration)
        }
    }

    static func report(
        device: CaptureDeviceDescriptor, selectedFormat: CaptureFormatDescriptor?,
        isActive: Bool, contentFPS: Double
    ) -> CaptureLinkReport {
        let usbLinkLabel: AppText
        if let formatted = formatLinkSpeed(bps: device.usbLink?.linkSpeedBps) {
            usbLinkLabel = formatted
        } else if device.usbLink?.transport == .nonUSB {
            usbLinkLabel = AppText("非 USB", "Non-USB")
        } else {
            usbLinkLabel = AppText("未知", "Unknown")
        }

        let captureFormatLabel: AppText
        if let format = selectedFormat {
            let base = "\(format.size) · \(fourCC(format.subtype))"
            captureFormatLabel =
                format.isCompressed
                ? AppText("\(base)（压缩）", "\(base) (Compressed)")
                : AppText(verbatim: base)
        } else {
            captureFormatLabel = AppText(verbatim: "—")
        }

        let transportRateLabel =
            selectedFormat.map { formatTransportRate(duration: $0.duration) }
            ?? AppText(verbatim: "—")

        let contentRateLabel: AppText
        if isActive && contentFPS > 0.5 {
            contentRateLabel = AppText(verbatim: String(format: "%.2f fps", contentFPS))
        } else if isActive {
            contentRateLabel = AppText("检测中…", "Measuring…")
        } else {
            contentRateLabel = AppText("未检测", "Idle")
        }

        var advisories: [CaptureLinkAdvisory] = []
        if device.usbLink?.isUSB2Bottleneck == true {
            advisories.append(
                CaptureLinkAdvisory(
                    kind: .usb2Link,
                    message: AppText(
                        "当前为 USB 2.0 链路（480 Mbps），建议改插 USB 3.x 5/10 Gbps 接口与线缆以支持高分辨率无压缩采集。",
                        "Connected over USB 2.0 (480 Mbps). Use a USB 3.x 5/10 Gbps port and cable for high-resolution uncompressed capture."
                    )))
        }
        if let format = selectedFormat, format.isCompressed {
            advisories.append(
                CaptureLinkAdvisory(
                    kind: .compressedFormat,
                    message: AppText(
                        "当前为压缩采集格式（\(fourCC(format.subtype))），存在压缩损耗与解码开销；建议优先选择无压缩格式（如 420v）。",
                        "Compressed capture format (\(fourCC(format.subtype))) adds compression loss and decode overhead. Prefer an uncompressed format such as 420v."
                    )))
        }
        if let format = selectedFormat, hasMatching5994Format(for: format, in: device.formats) {
            advisories.append(
                CaptureLinkAdvisory(
                    kind: .prefer5994Transport,
                    message: AppText(
                        "当前传输帧率为 60.00 fps，同规格可选 59.94 fps（1001/60000）；主机 59.94 Hz 信号建议选 59.94 以避免周期性格点漂移。",
                        "Transport rate is 60.00 fps while 59.94 fps (1001/60000) is available at the same size and format. Prefer 59.94 fps for 59.94 Hz consoles to avoid periodic cadence drift."
                    )))
        }

        return CaptureLinkReport(
            usbLinkLabel: usbLinkLabel,
            captureFormatLabel: captureFormatLabel,
            transportRateLabel: transportRateLabel,
            contentRateLabel: contentRateLabel,
            advisories: advisories)
    }

    static func snapshotUSBHostDevices() -> [USBHostDeviceSnapshot] {
        var iterator: io_iterator_t = 0
        let kr = IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUSBHostDevice"), &iterator)
        guard kr == KERN_SUCCESS else { return [] }
        defer { IOObjectRelease(iterator) }
        var snapshots: [USBHostDeviceSnapshot] = []
        while case let service = IOIteratorNext(iterator), service != 0 {
            defer { IOObjectRelease(service) }
            guard let vendorID = intProperty(service, "idVendor"),
                let productID = intProperty(service, "idProduct"),
                let rawLocation = intProperty(service, "locationID")
            else { continue }
            // Read only `UsbLinkSpeed` (actual negotiated bps); never fall back to `USBSpeed`.
            let linkSpeedBps = uint64Property(service, "UsbLinkSpeed").flatMap { $0 > 0 ? $0 : nil }
            snapshots.append(
                USBHostDeviceSnapshot(
                    vendorID: vendorID,
                    productID: productID,
                    locationID: UInt32(truncatingIfNeeded: rawLocation),
                    linkSpeedBps: linkSpeedBps))
        }
        return snapshots
    }

    private static func intProperty(_ service: io_service_t, _ key: String) -> Int? {
        guard
            let cf = IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0)?
                .takeRetainedValue()
        else { return nil }
        return (cf as? NSNumber)?.intValue
    }

    private static func uint64Property(_ service: io_service_t, _ key: String) -> UInt64? {
        guard
            let cf = IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0)?
                .takeRetainedValue()
        else { return nil }
        return (cf as? NSNumber)?.uint64Value
    }
}
