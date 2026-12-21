import CoreMedia
import Foundation
import Testing

@testable import PlayGlide

struct CaptureLinkDiagnosticsTests {
    @Test func parsesUVCUniqueIDWithoutLeadingZeroAndRejectsInvalidInputs() {
        let elgato = CaptureLinkDiagnostics.parseUVCUniqueID("0x12000000fd9009b")
        #expect(elgato == UVCUniqueIDComponents(locationID: 0x0120_0000, vendorID: 0x0fd9, productID: 0x009b))

        let padded = CaptureLinkDiagnostics.parseUVCUniqueID("0X012000000FD9009B")
        #expect(padded == UVCUniqueIDComponents(locationID: 0x0120_0000, vendorID: 0x0fd9, productID: 0x009b))

        #expect(CaptureLinkDiagnostics.parseUVCUniqueID("12000000fd9009b") == nil)
        #expect(CaptureLinkDiagnostics.parseUVCUniqueID("0x12345678") == nil)
        #expect(CaptureLinkDiagnostics.parseUVCUniqueID("0x0123456789abcdef0") == nil)
        #expect(CaptureLinkDiagnostics.parseUVCUniqueID("0xzzzz0fd9009b") == nil)
        #expect(CaptureLinkDiagnostics.parseUVCUniqueID("BuiltInCamera") == nil)
    }

    @Test func matchesUniqueUSBDeviceSeparatesIdenticalCardsAndNeverGuesses() {
        let usb = Int32(bitPattern: CaptureLinkDiagnostics.usbTransportType)
        let cardA = USBHostDeviceSnapshot(
            vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0120_0000, linkSpeedBps: 10_000_000_000)
        let cardB = USBHostDeviceSnapshot(
            vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0220_0000, linkSpeedBps: 480_000_000)

        let matchedA = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x12000000fd9009b", transportType: usb, usbDevices: [cardA, cardB])
        #expect(matchedA.transport == .usb)
        #expect(matchedA.linkSpeedBps == 10_000_000_000)
        #expect(!matchedA.isUSB2Bottleneck)

        let matchedB = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x22000000fd9009b", transportType: usb, usbDevices: [cardA, cardB])
        #expect(matchedB.linkSpeedBps == 480_000_000)
        #expect(matchedB.isUSB2Bottleneck)

        // Missing match -> nil speed
        let missing = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x32000000fd9009b", transportType: usb, usbDevices: [cardA, cardB])
        #expect(missing.transport == .usb)
        #expect(missing.linkSpeedBps == nil)

        // Ambiguous duplicate (matchCount > 1) -> nil speed
        let ambiguous = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x12000000fd9009b", transportType: usb, usbDevices: [cardA, cardA])
        #expect(ambiguous.transport == .usb)
        #expect(ambiguous.linkSpeedBps == nil)

        // Missing UsbLinkSpeed -> nil (never falls back to USBSpeed)
        let noSpeed = USBHostDeviceSnapshot(
            vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0120_0000, linkSpeedBps: nil)
        let unknownSpeed = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x12000000fd9009b", transportType: usb, usbDevices: [noSpeed])
        #expect(unknownSpeed.linkSpeedBps == nil)
        #expect(!unknownSpeed.isUSB2Bottleneck)

        // Zero speed treated as unknown
        let zeroSpeed = USBHostDeviceSnapshot(
            vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0120_0000, linkSpeedBps: 0)
        #expect(
            CaptureLinkDiagnostics.matchUSBLink(
                uniqueID: "0x12000000fd9009b", transportType: usb, usbDevices: [zeroSpeed]
            ).linkSpeedBps == nil)

        // Non-USB and unknown transports
        let pci = Int32(bitPattern: 0x7063_6920)  // 'pci '
        let nonUSB = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x12000000fd9009b", transportType: pci, usbDevices: [cardA])
        #expect(nonUSB.transport == .nonUSB)
        #expect(nonUSB.linkSpeedBps == nil)

        let unknown = CaptureLinkDiagnostics.matchUSBLink(
            uniqueID: "0x12000000fd9009b", transportType: 0, usbDevices: [cardA])
        #expect(unknown.transport == .unknown)
        #expect(unknown.linkSpeedBps == nil)
    }

    @Test func formatsLinkSpeedAccurately() {
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 10_000_000_000)?.english == "10 Gbps")
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 5_000_000_000)?.english == "5 Gbps")
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 2_500_000_000)?.english == "2.5 Gbps")
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 480_000_000)?.english == "480 Mbps (USB 2.0)")
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 12_000_000)?.english == "12 Mbps")
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: 0) == nil)
        #expect(CaptureLinkDiagnostics.formatLinkSpeed(bps: nil) == nil)
    }

    @Test func reportsFourDimensionsAndActionableAdvisories() {
        let size4K = VideoSize(width: 3840, height: 2160)
        let nv12: UInt32 = 0x3432_3076  // 420v
        let mjpg: UInt32 = 0x4d4a_5047  // MJPG
        let fmt5994 = CaptureFormatDescriptor(
            id: "0:1001:60000", index: 0, size: size4K, subtype: nv12,
            duration: CMTime(value: 1001, timescale: 60_000))
        let fmt6000 = CaptureFormatDescriptor(
            id: "0:1:60", index: 0, size: size4K, subtype: nv12,
            duration: CMTime(value: 1, timescale: 60))
        let fmtMJPG = CaptureFormatDescriptor(
            id: "1:1:60", index: 1, size: VideoSize(width: 1920, height: 1080), subtype: mjpg,
            duration: CMTime(value: 1, timescale: 60))

        let usb3Link = CaptureUSBLinkInfo(
            transport: .usb, linkSpeedBps: 10_000_000_000, vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0120_0000)
        let device3 = CaptureDeviceDescriptor(
            id: "0x12000000fd9009b", name: "Elgato 4K X", formats: [fmt5994, fmt6000, fmtMJPG], usbLink: usb3Link)

        // Clean 4K 420v 59.94 while idle
        let clean = CaptureLinkDiagnostics.report(
            device: device3, selectedFormat: fmt5994, isActive: false, contentFPS: 0)
        #expect(clean.usbLinkLabel.english == "10 Gbps")
        #expect(clean.captureFormatLabel.english == "3840 × 2160 · 420v")
        #expect(clean.transportRateLabel.english == "59.94 fps (1001/60000)")
        #expect(clean.contentRateLabel.english == "Idle")
        #expect(clean.advisories.isEmpty)

        // Active measuring state
        let measuring = CaptureLinkDiagnostics.report(
            device: device3, selectedFormat: fmt5994, isActive: true, contentFPS: 0)
        #expect(measuring.contentRateLabel.english == "Measuring…")

        // Active 30 fps content inside 59.94 fps transport
        let active30 = CaptureLinkDiagnostics.report(
            device: device3, selectedFormat: fmt5994, isActive: true, contentFPS: 29.97)
        #expect(active30.transportRateLabel.english == "59.94 fps (1001/60000)")
        #expect(active30.contentRateLabel.english == "29.97 fps")

        // 60.00 selected when 59.94 sibling exists -> prefer5994Transport
        let prefer5994 = CaptureLinkDiagnostics.report(
            device: device3, selectedFormat: fmt6000, isActive: false, contentFPS: 0)
        #expect(prefer5994.advisories.map(\.kind) == [.prefer5994Transport])

        // Real Elgato 4K X UVC 100 ns quantized 60.00 fps (`1000000/60000240`)
        let quantized60 = CMTime(value: 1_000_000, timescale: 60_000_240)
        let fmtQuantized60 = CaptureFormatDescriptor(
            id: "17:1000000:60000240", index: 17, size: size4K, subtype: nv12, duration: quantized60)
        #expect(CaptureLinkDiagnostics.isSixtyIntegerRate(quantized60))
        #expect(!CaptureLinkDiagnostics.isNTSC5994Rate(quantized60))
        #expect(CaptureLinkDiagnostics.formatTransportRate(duration: quantized60).english == "60.00 fps")
        let quantizedDevice = CaptureDeviceDescriptor(
            id: "0x12000000fd9009b", name: "Elgato 4K X", formats: [fmt5994, fmtQuantized60], usbLink: usb3Link)
        let quantizedReport = CaptureLinkDiagnostics.report(
            device: quantizedDevice, selectedFormat: fmtQuantized60, isActive: false, contentFPS: 0)
        #expect(quantizedReport.transportRateLabel.english == "60.00 fps")
        #expect(quantizedReport.advisories.map(\.kind) == [.prefer5994Transport])

        // 60.00 MJPG without 59.94 sibling on USB 2.0 -> usb2Link + compressedFormat only
        let usb2Link = CaptureUSBLinkInfo(
            transport: .usb, linkSpeedBps: 480_000_000, vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0210_0000)
        let device2 = CaptureDeviceDescriptor(
            id: "0x21000000fd9009b", name: "USB 2 Card", formats: [fmtMJPG], usbLink: usb2Link)
        let badReport = CaptureLinkDiagnostics.report(
            device: device2, selectedFormat: fmtMJPG, isActive: false, contentFPS: 0)
        #expect(badReport.usbLinkLabel.english == "480 Mbps (USB 2.0)")
        #expect(badReport.captureFormatLabel.english == "1920 × 1080 · MJPG (Compressed)")
        #expect(badReport.advisories.map(\.kind) == [.usb2Link, .compressedFormat])

        // Missing UsbLinkSpeed -> Unknown, no USB 2.0 warning
        let unknownDevice = CaptureDeviceDescriptor(
            id: "0x12000000fd9009b", name: "Unknown Link", formats: [fmt5994],
            usbLink: CaptureUSBLinkInfo(
                transport: .usb, linkSpeedBps: nil, vendorID: 0x0fd9, productID: 0x009b, locationID: 0x0120_0000))
        let unknownReport = CaptureLinkDiagnostics.report(
            device: unknownDevice, selectedFormat: fmt5994, isActive: false, contentFPS: 0)
        #expect(unknownReport.usbLinkLabel.english == "Unknown")
        #expect(unknownReport.displayHDRLabel == nil)
        #expect(unknownReport.advisories.isEmpty)

        // Optional DisplayHDRStatus populates displayHDRLabel only when passed
        let withHDR = CaptureLinkDiagnostics.report(
            device: device3, selectedFormat: fmt5994, isActive: false, contentFPS: 0,
            displayHDRStatus: .systemHDROff)
        #expect(withHDR.displayHDRLabel?.english == "HDR Ready (Off)")
        #expect(withHDR.displayHDRLabel?.chinese == "支持 HDR（当前未开）")
    }

    @Test func classifiesDisplayHDRStatusesAndColorModeHints() {
        // Real-hardware matrix observed on MPG321UX OLED + Built-in Retina Display
        let oledOff = DisplayHDRStatus.classify(
            currentEDR: 1.0, potentialEDR: 1.0, hasHDRModes: true, preferHDRModes: false)
        #expect(oledOff == .systemHDROff)
        #expect(oledOff.label.english == "HDR Ready (Off)")
        #expect(oledOff.label.chinese == "支持 HDR（当前未开）")

        let oledActiveWithHeadroom = DisplayHDRStatus.classify(
            currentEDR: 4.0, potentialEDR: 4.0, hasHDRModes: true, preferHDRModes: true)
        #expect(oledActiveWithHeadroom == .activeHDR(headroom: 4.0))
        #expect(oledActiveWithHeadroom.label.english == "Active (4.0×)")
        #expect(oledActiveWithHeadroom.label.chinese == "已开启 (4.0×)")

        let oledActiveNoHeadroom = DisplayHDRStatus.classify(
            currentEDR: 1.0, potentialEDR: 1.0, hasHDRModes: true, preferHDRModes: true)
        #expect(oledActiveNoHeadroom == .activeHDR(headroom: nil))
        #expect(oledActiveNoHeadroom.label.english == "Active")
        #expect(oledActiveNoHeadroom.label.chinese == "已开启")

        let builtInEDR = DisplayHDRStatus.classify(
            currentEDR: 1.0, potentialEDR: 16.0, hasHDRModes: false, preferHDRModes: false)
        #expect(builtInEDR == .edrReady)
        #expect(builtInEDR.label.english == "EDR Ready")

        let sdrOnly = DisplayHDRStatus.classify(
            currentEDR: 1.0, potentialEDR: 1.0, hasHDRModes: false, preferHDRModes: false)
        #expect(sdrOnly == .sdrOnly)
        #expect(sdrOnly.label.english == "SDR Only")

        // Color mode guidance hints
        let fmt420v = CaptureFormatDescriptor(
            id: "0:1001:60000", index: 0, size: VideoSize(width: 3840, height: 2160), subtype: 0x3432_3076,
            duration: CMTime(value: 1001, timescale: 60_000))
        let fmt10Bit = CaptureFormatDescriptor(
            id: "1:1001:60000", index: 1, size: VideoSize(width: 3840, height: 2160), subtype: 0x7834_3230,  // x420
            duration: CMTime(value: 1001, timescale: 60_000))

        let hdrHint = CaptureLinkDiagnostics.colorModeHint(colorMode: .hdr10PQ, selectedFormat: fmt420v)
        #expect(hdrHint?.chinese.contains("HDR 自动映射") == true)
        #expect(hdrHint?.english.contains("HDR tone mapping") == true)

        let auto8BitHint = CaptureLinkDiagnostics.colorModeHint(colorMode: .automatic, selectedFormat: fmt420v)
        #expect(auto8BitHint?.chinese.contains("420v") == true)
        #expect(auto8BitHint?.chinese.contains("HDR 自动映射") == true)
        #expect(auto8BitHint?.english.contains("420v") == true)
        #expect(auto8BitHint?.english.contains("HDR tone mapping") == true)

        #expect(CaptureLinkDiagnostics.colorModeHint(colorMode: .automatic, selectedFormat: fmt10Bit) == nil)
        #expect(CaptureLinkDiagnostics.colorModeHint(colorMode: .automatic, selectedFormat: nil) == nil)
        #expect(CaptureLinkDiagnostics.colorModeHint(colorMode: .sdrRec709, selectedFormat: fmt420v) == nil)
    }
}
