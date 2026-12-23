import AppKit
import CoreFoundation
import CoreGraphics
import Darwin
import Dispatch
import Foundation
import Metal
import Synchronization

enum PreviewSurfaceSizing {
    static func drawableSize(
        backing: VideoSize, nativePhysical: VideoSize?, immersive: Bool,
        prefersNative: Bool = true
    ) -> VideoSize {
        guard prefersNative, immersive, let native = nativePhysical,
            backing.width > 0, backing.height > 0, native.width > 0, native.height > 0
        else { return backing }
        guard backing.width > native.width || backing.height > native.height else { return backing }
        let backingAspect = Double(backing.width) / Double(backing.height)
        let nativeAspect = Double(native.width) / Double(native.height)
        guard abs(backingAspect - nativeAspect) / max(backingAspect, nativeAspect) <= 0.02 else {
            return backing
        }
        return native
    }
}

enum PreviewContainerPolicy {
    static let defaultPreviewPixelFormat: MTLPixelFormat = .bgr10a2Unorm
    /// Aligns `.enhanced` HDR10 peak luminance & `contentsHeadroom` to quantized display potential EDR
    /// (`500..1000 nits`, locking `MPG321UX OLED` at `500 nits`) and tightens SDR-in-PQ/EDR headroom to `1.0`
    /// (`PLAYGLIDE_DYNAMIC_EDR_HEADROOM=0` restores legacy `500 / 1000 nits` and `5.0 / 10.0` headroom).
    static let dynamicEDRHeadroomEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_DYNAMIC_EDR_HEADROOM"] != "0"

    static func quantizedHeadroomHalfSteps(_ potentialEDRHeadroom: CGFloat) -> Int {
        guard potentialEDRHeadroom.isFinite, potentialEDRHeadroom > 1.0 else { return 0 }
        return max(2, Int((potentialEDRHeadroom * 2.0).rounded()))
    }

    static func resolvedEDRPeakLuminance(
        hdr10Content: Bool,
        referencePQ: Bool,
        potentialHeadroomHalfSteps: Int,
        dynamicEnabled: Bool = dynamicEDRHeadroomEnabled
    ) -> Float {
        guard dynamicEnabled else { return referencePQ ? 1000.0 : 500.0 }
        guard hdr10Content else { return 100.0 }
        if referencePQ { return 1000.0 }
        let candidate = Float(potentialHeadroomHalfSteps) * 50.0
        return min(1000.0, max(500.0, candidate))
    }

    static func resolvedContentsHeadroom(
        wantsEDR: Bool,
        hdr10Content: Bool,
        referencePQ: Bool,
        potentialHeadroomHalfSteps: Int,
        dynamicEnabled: Bool = dynamicEDRHeadroomEnabled
    ) -> CGFloat {
        guard wantsEDR else { return 0 }
        guard dynamicEnabled else { return referencePQ ? 10.0 : 5.0 }
        guard hdr10Content else { return 1.0 }
        return CGFloat(
            resolvedEDRPeakLuminance(
                hdr10Content: true, referencePQ: referencePQ,
                potentialHeadroomHalfSteps: potentialHeadroomHalfSteps, dynamicEnabled: true) / 100.0)
    }

    static func prefersPQContainer(
        hdr10Input: Bool,
        displayEDRHeadroom: CGFloat,
        unifiedEnabled: Bool = true
    ) -> Bool {
        if hdr10Input { return true }
        guard unifiedEnabled, displayEDRHeadroom.isFinite else { return false }
        return displayEDRHeadroom > 1.001
    }

    /// Selects Apple's documented `.rgba16Float` + `extendedLinearITUR_2020` EDR container for windowed
    /// HDR/EDR compositing and `ScreenCaptureKit` window-capture fullscreen (where the system sharing
    /// indicator keeps WindowServer compositing active and triggers the macOS 27 blackout of `.bgr10a2Unorm`
    /// `itur_2100_PQ` layers on external HDR displays), while keeping `.bgr10a2Unorm` + `itur_2100_PQ` for
    /// capture-card fullscreen to preserve 1-refresh (8.33 ms @ 120 Hz) Direct-to-Display scanout.
    static func containerState(
        hdr10Input: Bool,
        displayEDRHeadroom: CGFloat,
        immersive: Bool,
        referencePQ: Bool,
        unifiedEnabled: Bool = true,
        compositedFullscreen: Bool = false,
        potentialEDRHeadroom: CGFloat? = nil,
        dynamicEDRHeadroom: Bool = dynamicEDRHeadroomEnabled
    ) -> PreviewLayerContainerState {
        let wantsEDR = prefersPQContainer(
            hdr10Input: hdr10Input, displayEDRHeadroom: displayEDRHeadroom, unifiedEnabled: unifiedEnabled)
        guard wantsEDR else {
            return PreviewLayerContainerState(pqActive: false, linearEDR: false, referencePQ: referencePQ)
        }
        return PreviewLayerContainerState(
            pqActive: true,
            linearEDR: !immersive || compositedFullscreen,
            referencePQ: referencePQ,
            hdr10Content: dynamicEDRHeadroom ? hdr10Input : false,
            potentialHeadroomHalfSteps: dynamicEDRHeadroom
                ? quantizedHeadroomHalfSteps(potentialEDRHeadroom ?? displayEDRHeadroom) : 0)
    }
}

struct SystemDisplayHDRDescriptor: Equatable, Sendable {
    let displayID: Int
    let hasHDRModes: Bool
    let preferHDRModes: Bool
    let canToggleHDR: Bool
}

@MainActor
final class SystemDisplayHDRController {
    static let shared = SystemDisplayHDRController()

    static let persistedManagedDisplayIDsKey = "com.eliosxie.PlayGlide.managedHDRDisplayIDs.v1"

    private(set) var managedDisplayIDs: Set<Int> = []
    private var bundleLoaded = false
    private let strictDisplayMatching: Bool
    private let persistence: UserDefaults?
    private var hasRestoredOrphanedDisplays = false
    private var terminationSignalSources: [any DispatchSourceSignal] = []
    private var listDisplays: (@MainActor () -> [SystemDisplayHDRDescriptor])?
    private var setPreferHDRModes: (@MainActor (Int, Bool) -> Void)?
    private var fallbackDisplayID: (@MainActor () -> Int?)?

    private init() {
        self.strictDisplayMatching = true
        self.persistence = .standard
        restoreOrphanedManagedDisplays()
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                SystemDisplayHDRController.shared.restoreManagedDisplays()
            }
        }
        installTerminationSignalSources()
    }

    init(
        strictDisplayMatching: Bool = true,
        persistence: UserDefaults? = nil,
        listDisplays: @escaping @MainActor () -> [SystemDisplayHDRDescriptor],
        setPreferHDRModes: @escaping @MainActor (Int, Bool) -> Void,
        fallbackDisplayID: @escaping @MainActor () -> Int? = { nil }
    ) {
        self.strictDisplayMatching = strictDisplayMatching
        self.persistence = persistence
        self.listDisplays = listDisplays
        self.setPreferHDRModes = setPreferHDRModes
        self.fallbackDisplayID = fallbackDisplayID
        restoreOrphanedManagedDisplays()
    }

    func restoreOrphanedManagedDisplays() {
        guard !hasRestoredOrphanedDisplays else { return }
        hasRestoredOrphanedDisplays = true
        guard let persistence,
            let stored = persistence.array(forKey: Self.persistedManagedDisplayIDsKey) as? [Int],
            !stored.isEmpty
        else { return }
        managedDisplayIDs.formUnion(stored)
        restoreManagedDisplays()
    }

    private func installTerminationSignalSources() {
        // Dispatch signal sources observe delivery without overriding the default signal
        // disposition, so SIG_IGN is required before attaching the source
        // (`man 3 dispatch_source_create`, `MacOSX.sdk/usr/include/dispatch/source.h`).
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler {
                MainActor.assumeIsolated {
                    SystemDisplayHDRController.shared.cancelTerminationSignalSources()
                    SystemDisplayHDRController.shared.restoreManagedDisplays()
                    NSApplication.shared.terminate(nil)
                }
                signal(sig, SIG_DFL)
                raise(sig)
            }
            source.resume()
            terminationSignalSources.append(source)
        }
    }

    private func cancelTerminationSignalSources() {
        for source in terminationSignalSources {
            source.cancel()
        }
        terminationSignalSources.removeAll()
    }

    private func persistManagedDisplayIDs() {
        guard let persistence else { return }
        if managedDisplayIDs.isEmpty {
            persistence.removeObject(forKey: Self.persistedManagedDisplayIDsKey)
        } else {
            persistence.set(managedDisplayIDs.sorted(), forKey: Self.persistedManagedDisplayIDsKey)
        }
    }

    func update(hdrSessionActive: Bool, policy: SystemHDRPolicy, immersive: Bool, displayID: Int? = nil) {
        guard policy != .manual else {
            restoreManagedDisplays()
            return
        }
        let shouldEnable = hdrSessionActive && (policy == .session || (policy == .fullscreen && immersive))
        if shouldEnable {
            enableHDR(on: displayID)
        } else {
            restoreManagedDisplays()
        }
    }

    private static func safeValue<T>(forKey key: String, on object: NSObject) -> T? {
        guard object.responds(to: NSSelectorFromString(key)) else { return nil }
        return object.value(forKey: key) as? T
    }

    private func loadMonitorPanel() -> [NSObject] {
        if !bundleLoaded {
            bundleLoaded =
                Bundle(path: "/System/Library/PrivateFrameworks/MonitorPanel.framework")?.load() ?? false
        }
        guard bundleLoaded,
            let cls = NSClassFromString("MPDisplayMgr") as? NSObject.Type
        else { return [] }
        let manager = cls.init()
        return Self.safeValue(forKey: "displays", on: manager) ?? []
    }

    func descriptor(for displayID: Int?) -> SystemDisplayHDRDescriptor? {
        guard let displayID else { return nil }
        return currentDisplays().first(where: { $0.displayID == displayID })
    }

    private func currentDisplays() -> [SystemDisplayHDRDescriptor] {
        if let listDisplays { return listDisplays() }
        let setSelector = NSSelectorFromString("setPreferHDRModes:")
        return loadMonitorPanel().compactMap { display in
            guard let id: Int = Self.safeValue(forKey: "displayID", on: display) else { return nil }
            let hasHDRModes: Bool = Self.safeValue(forKey: "hasHDRModes", on: display) ?? false
            let preferHDRModes: Bool = Self.safeValue(forKey: "preferHDRModes", on: display) ?? false
            return SystemDisplayHDRDescriptor(
                displayID: id,
                hasHDRModes: hasHDRModes,
                preferHDRModes: preferHDRModes,
                canToggleHDR: display.responds(to: setSelector)
            )
        }
    }

    private func applyPreferHDRModes(_ enabled: Bool, to displayID: Int) {
        if let setPreferHDRModes {
            setPreferHDRModes(displayID, enabled)
            return
        }
        let setSelector = NSSelectorFromString("setPreferHDRModes:")
        guard
            let target = loadMonitorPanel().first(where: {
                (Self.safeValue(forKey: "displayID", on: $0) as Int?) == displayID
                    && (Self.safeValue(forKey: "hasHDRModes", on: $0) as Bool?) == true
                    && $0.responds(to: setSelector)
            })
        else { return }
        target.setValue(enabled, forKey: "preferHDRModes")
    }

    private func activeScreenDisplayID() -> Int? {
        if let fallbackDisplayID { return fallbackDisplayID() }
        let window =
            NSApp.keyWindow ?? NSApp.mainWindow ?? NSApp.windows.first(where: { $0.isVisible })
        let screen = window?.screen ?? NSScreen.main
        return (screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.intValue
    }

    private func enableHDR(on previewDisplayID: Int?) {
        if strictDisplayMatching, let previewDisplayID, managedDisplayIDs == [previewDisplayID] {
            return
        }
        let displays = currentDisplays()
        let target: SystemDisplayHDRDescriptor?
        if strictDisplayMatching {
            guard let previewDisplayID else {
                restoreManagedDisplays(excluding: nil, using: displays)
                return
            }
            restoreManagedDisplays(excluding: previewDisplayID, using: displays)
            target = displays.first(where: {
                $0.displayID == previewDisplayID && $0.hasHDRModes && $0.canToggleHDR
            })
        } else {
            let preferredID = previewDisplayID ?? activeScreenDisplayID()
            let candidate =
                displays.first(where: {
                    $0.displayID == preferredID && $0.hasHDRModes && $0.canToggleHDR
                })
                ?? displays.first(where: { $0.hasHDRModes && $0.canToggleHDR })
            restoreManagedDisplays(excluding: candidate?.displayID, using: displays)
            target = candidate
        }
        guard let target else { return }
        if !target.preferHDRModes {
            managedDisplayIDs.insert(target.displayID)
            persistManagedDisplayIDs()
            applyPreferHDRModes(true, to: target.displayID)
        }
    }

    func restoreManagedDisplays() {
        restoreManagedDisplays(excluding: nil, using: nil)
    }

    private func restoreManagedDisplays(excluding keepID: Int?, using cachedDisplays: [SystemDisplayHDRDescriptor]?) {
        guard !managedDisplayIDs.isEmpty else { return }
        let toRestore = keepID.map { managedDisplayIDs.subtracting([$0]) } ?? managedDisplayIDs
        guard !toRestore.isEmpty else { return }
        let displays = cachedDisplays ?? currentDisplays()
        for display in displays where toRestore.contains(display.displayID) {
            if display.hasHDRModes && display.canToggleHDR && display.preferHDRModes {
                applyPreferHDRModes(false, to: display.displayID)
            }
        }
        managedDisplayIDs.subtract(toRestore)
        persistManagedDisplayIDs()
    }
}

struct PreviewLayerContainerState: Sendable, Equatable {
    var pqActive = false
    var linearEDR = false
    var referencePQ = PreviewImageRenderer.hdr10ReferencePQEnabled
    var hdr10Content = false
    var potentialHeadroomHalfSteps = 0

    static func needsLayerUpdate(from current: Self, to target: Self) -> Bool {
        let targetWantsEDR = target.pqActive || target.linearEDR
        return current.pqActive != target.pqActive
            || current.linearEDR != target.linearEDR
            || (target.pqActive && current.referencePQ != target.referencePQ)
            || (targetWantsEDR
                && (current.hdr10Content != target.hdr10Content
                    || current.potentialHeadroomHalfSteps != target.potentialHeadroomHalfSteps))
    }
}

/// Single thread-safe source of truth for `CAMetalLayer` HDR/SDR color-container properties.
/// Main-thread `CATransaction` mutations update `applied`, while the background presentation thread
/// always encodes the already-allocated `CAMetalDrawable` against `applied` and schedules main-thread
/// transitions asynchronously so container and drawable encoding never mismatch on a transition frame.
final class PreviewLayerContainerController: Sendable {
    private struct State: Sendable {
        var applied: PreviewLayerContainerState
        var pending: PreviewLayerContainerState?
    }

    private let state: Mutex<State>

    init(initial: PreviewLayerContainerState = PreviewLayerContainerState()) {
        state = Mutex(State(applied: initial, pending: nil))
    }

    var appliedState: PreviewLayerContainerState { state.withLock(\.applied) }

    @MainActor
    func applyOnMainThread(
        _ target: PreviewLayerContainerState, to layer: CAMetalLayer, authoritative: Bool = true,
        dynamicEDRHeadroom: Bool = PreviewContainerPolicy.dynamicEDRHeadroomEnabled
    ) {
        let resolvedTarget = state.withLock { state -> PreviewLayerContainerState? in
            // Authoritative main-thread UI/view switches (e.g. fullscreen toggle) override any stale
            // background `pending` state; background coalesced dispatches converge to `pending ?? target`.
            let desired = authoritative ? target : (state.pending ?? target)
            let changed = PreviewLayerContainerState.needsLayerUpdate(from: state.applied, to: desired)
            state.pending = nil
            if !changed { state.applied = desired }
            return changed ? desired : nil
        }
        guard let desired = resolvedTarget else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let defaultPixelFormat = PreviewContainerPolicy.defaultPreviewPixelFormat
        let targetPixelFormat: MTLPixelFormat = desired.linearEDR ? .rgba16Float : defaultPixelFormat
        if layer.pixelFormat != targetPixelFormat {
            layer.pixelFormat = targetPixelFormat
        }
        let wantsEDR = desired.pqActive || desired.linearEDR
        let peakLuminance = PreviewContainerPolicy.resolvedEDRPeakLuminance(
            hdr10Content: desired.hdr10Content, referencePQ: desired.referencePQ,
            potentialHeadroomHalfSteps: desired.potentialHeadroomHalfSteps,
            dynamicEnabled: dynamicEDRHeadroom)
        layer.wantsExtendedDynamicRangeContent = wantsEDR
        if #available(macOS 26.0, *) {
            layer.preferredDynamicRange = wantsEDR ? .high : .standard
            layer.contentsHeadroom = PreviewContainerPolicy.resolvedContentsHeadroom(
                wantsEDR: wantsEDR, hdr10Content: desired.hdr10Content,
                referencePQ: desired.referencePQ,
                potentialHeadroomHalfSteps: desired.potentialHeadroomHalfSteps,
                dynamicEnabled: dynamicEDRHeadroom)
        }
        if desired.linearEDR {
            layer.colorspace = PixelConverter.extendedLinearITUR2020
            layer.edrMetadata = MetalPreviewView.makeHDR10EDRMetadata(
                referencePQ: desired.referencePQ, maxLuminance: peakLuminance)
        } else if desired.pqActive {
            layer.colorspace = PixelConverter.itur2100PQ
            layer.edrMetadata = MetalPreviewView.makeHDR10EDRMetadata(
                referencePQ: desired.referencePQ, maxLuminance: peakLuminance)
        } else {
            layer.colorspace = PixelConverter.sRGB
            layer.edrMetadata = nil
        }
        CATransaction.commit()
        state.withLock { $0.applied = desired }
    }

    func resolveDrawableEncoding(
        desired: PreviewLayerContainerState,
        scheduleMainApply: (PreviewLayerContainerState) -> Void
    ) -> PreviewLayerContainerState {
        let (activeForDrawable, toSchedule) = state.withLock {
            state -> (PreviewLayerContainerState, PreviewLayerContainerState?) in
            let applied = state.applied
            let effectiveTarget = state.pending ?? applied
            if PreviewLayerContainerState.needsLayerUpdate(from: effectiveTarget, to: desired) {
                state.pending = desired
                return (applied, desired)
            }
            return (applied, nil)
        }
        if let toSchedule {
            scheduleMainApply(toSchedule)
        }
        return activeForDrawable
    }

    /// Commits a scheduled container transition in deterministic unit tests without requiring a live `CAMetalLayer`.
    func commitPendingForTesting(_ target: PreviewLayerContainerState, authoritative: Bool = false) {
        state.withLock { state in
            let desired = authoritative ? target : (state.pending ?? target)
            state.applied = desired
            state.pending = nil
        }
    }
}
