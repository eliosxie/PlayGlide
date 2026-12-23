import AppKit
import CoreFoundation
import CoreGraphics
import CoreImage
import CoreVideo
import Darwin
import Dispatch
import Metal
import MetalFX
import QuartzCore
import SwiftUI
import Synchronization
import os

struct MetalPreviewSurface: NSViewRepresentable {
    let mailbox: FrameMailbox
    let active: Bool
    let outputFrameDuration: Double
    let presentationMode: PresentationMode
    let prefersLateSelection: Bool
    var immersive = false
    var roundedCorners = false
    var hdr10Active = false
    var hdrDisplayStyle: HDRDisplayStyle = .defaultStyle
    var compositedFullscreen = false
    var rcasSharpness: Float = 0
    var onPointerMove: (@MainActor (Bool, Bool) -> Void)?
    var onDisplayIDChange: (@MainActor (Int?) -> Void)?
    var onDisplayEDRHeadroomChange: (@MainActor (Double) -> Void)?
    var onDisplayMaximumFPSChange: (@MainActor (Double) -> Void)?
    func makeCoordinator() -> PreviewCoordinator { PreviewCoordinator(mailbox: mailbox) }
    func makeNSView(context: Context) -> MetalPreviewView {
        let view = MetalPreviewView(frame: .zero)
        view.onDrawableSizeChange = { [mailbox, weak coordinator = context.coordinator] size in
            mailbox.setPreviewPixelSize(size)
            coordinator?.setDrawableSize(size)
        }
        view.onScreenChange = {
            [weak view, weak coordinator = context.coordinator, onDisplayMaximumFPSChange] maximumFPS in
            coordinator?.setScreenCapabilities(
                maximumFPS: maximumFPS, supportsVariableRefreshRate: view?.supportsVariableRefreshRate ?? false)
            onDisplayMaximumFPSChange?(Double(maximumFPS))
        }
        view.onDisplayEDRChange = {
            [weak view, weak coordinator = context.coordinator, onDisplayEDRHeadroomChange]
            containerHeadroom, uiHeadroom in
            coordinator?.setDisplayEDRHeadroom(
                containerHeadroom, potential: view?.potentialDisplayEDRHeadroom ?? containerHeadroom)
            onDisplayEDRHeadroomChange?(Double(uiHeadroom))
        }
        view.onDisplayIDChange = onDisplayIDChange
        view.reportDisplayIDIfNeeded()
        view.reportEDRHeadroomIfNeeded()
        onDisplayMaximumFPSChange?(Double(view.maximumFPS))
        updateNSView(view, context: context)
        return view
    }
    func updateNSView(_ view: MetalPreviewView, context: Context) {
        if !context.coordinator.attached, let layer = view.layer as? CAMetalLayer {
            context.coordinator.attach(layer, containerController: view.containerController)
        }
        view.onPointerMove = onPointerMove
        view.onDisplayIDChange = onDisplayIDChange
        view.onScreenChange = {
            [weak view, weak coordinator = context.coordinator, onDisplayMaximumFPSChange] maximumFPS in
            coordinator?.setScreenCapabilities(
                maximumFPS: maximumFPS, supportsVariableRefreshRate: view?.supportsVariableRefreshRate ?? false)
            onDisplayMaximumFPSChange?(Double(maximumFPS))
        }
        view.onDisplayEDRChange = {
            [weak view, weak coordinator = context.coordinator, onDisplayEDRHeadroomChange]
            containerHeadroom, uiHeadroom in
            coordinator?.setDisplayEDRHeadroom(
                containerHeadroom, potential: view?.potentialDisplayEDRHeadroom ?? containerHeadroom)
            onDisplayEDRHeadroomChange?(Double(uiHeadroom))
        }
        view.setRoundedCorners(roundedCorners)
        view.setHDRDisplayStyle(hdrDisplayStyle)
        view.setHDR10Active(hdr10Active)
        view.setCompositedFullscreen(compositedFullscreen)
        view.setImmersive(immersive)
        context.coordinator.update(
            active: active, interval: outputFrameDuration,
            maximumFPS: view.maximumFPS, supportsVariableRefreshRate: view.supportsVariableRefreshRate,
            presentationMode: presentationMode,
            prefersLateSelection: prefersLateSelection, immersive: immersive,
            displayEDRHeadroom: view.displayEDRHeadroom,
            potentialDisplayEDRHeadroom: view.potentialDisplayEDRHeadroom,
            hdrDisplayStyle: hdrDisplayStyle,
            compositedFullscreen: compositedFullscreen, rcasSharpness: rcasSharpness)
    }
    static func dismantleNSView(_ nsView: MetalPreviewView, coordinator: PreviewCoordinator) {
        nsView.onScreenChange = nil
        nsView.onDisplayEDRChange = nil
        let displayChange = nsView.onDisplayIDChange
        nsView.onDisplayIDChange = nil
        displayChange?(nil)
        nsView.stopObservingWindow()
        coordinator.stop()
    }
}

@MainActor
final class MetalPreviewView: NSView {
    static let windowedCornerRadius: CGFloat = 14

    /// HDR10 mastering peak luminance aligned to display style: 1000-nit SMPTE ST 2086 reference peak
    /// in `.reference` mode and 500-nit enhanced mapping in `.enhanced` mode.
    nonisolated static func hdr10EDRPeakLuminance(referencePQ: Bool) -> Float {
        referencePQ ? 1000.0 : 500.0
    }

    /// HDR10 mastering metadata with 100-nit reference diffuse white.
    /// Required by macOS WindowServer for `itur_2100_PQ` layers so values > 100 nits (PQ > 0.508)
    /// tone-map smoothly into active EDR headroom instead of hard-clipping at 100 nits.
    nonisolated static func makeHDR10EDRMetadata(
        referencePQ: Bool = PreviewImageRenderer.hdr10ReferencePQEnabled,
        maxLuminance: Float? = nil
    ) -> CAEDRMetadata {
        CAEDRMetadata.hdr10(
            minLuminance: referencePQ ? 0.0001 : 0.0005,
            maxLuminance: maxLuminance ?? hdr10EDRPeakLuminance(referencePQ: referencePQ),
            opticalOutputScale: 100.0)
    }

    var onDrawableSizeChange: ((VideoSize) -> Void)?
    var onScreenChange: (@MainActor (Float) -> Void)?
    var onDisplayEDRChange: (@MainActor (CGFloat, CGFloat) -> Void)?
    var onDisplayIDChange: (@MainActor (Int?) -> Void)?
    var onPointerMove: (@MainActor (Bool, Bool) -> Void)?
    var displayID: Int? {
        (window?.screen?.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.intValue
    }
    var maximumFPS: Float {
        let rate = window?.screen?.maximumFramesPerSecond ?? 120
        return rate > 0 ? Float(rate) : 60
    }
    var supportsVariableRefreshRate: Bool {
        guard let screen = window?.screen else { return false }
        return (screen.maximumRefreshInterval - screen.minimumRefreshInterval) > 0.0005
    }
    var displayEDRHeadroom: CGFloat {
        window?.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1.0
    }
    var potentialDisplayEDRHeadroom: CGFloat {
        window?.screen?.maximumPotentialExtendedDynamicRangeColorComponentValue ?? 1.0
    }
    /// Reports active or display-mode-enabled EDR headroom so windowed HDR on external monitors
    /// (where `maximumExtendedDynamicRangeColorComponentValue` can report `1.0` while
    /// `maximumPotentialExtendedDynamicRangeColorComponentValue` is `> 1.0`) is recognized as HDR.
    var effectiveDisplayEDRHeadroom: CGFloat {
        guard let screen = window?.screen else { return 1.0 }
        return max(
            screen.maximumExtendedDynamicRangeColorComponentValue,
            screen.maximumPotentialExtendedDynamicRangeColorComponentValue)
    }
    let containerController = PreviewLayerContainerController()
    private var pointerTrackingArea: NSTrackingArea?
    private var lastPointerLocation: NSPoint?
    private var hasReportedDisplayID = false
    private var lastReportedDisplayID: Int?
    private var lastReportedContainerEDRHeadroom: CGFloat?
    private var lastReportedUIEDRHeadroom: CGFloat?
    private var immersive = false
    private var hdr10Active = false
    private var hdrDisplayStyle: HDRDisplayStyle = .defaultStyle
    private var compositedFullscreen = false
    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
    }
    required init?(coder: NSCoder) { nil }
    override var isOpaque: Bool { true }
    override func makeBackingLayer() -> CALayer {
        let layer = CAMetalLayer()
        layer.device = MTLCreateSystemDefaultDevice()
        layer.pixelFormat = PreviewContainerPolicy.defaultPreviewPixelFormat
        // All preview outputs write via MTLRenderCommandEncoder, allowing lossless TBDR
        // framebuffer compression and Apple Silicon fullscreen Direct-to-Display scanout.
        layer.framebufferOnly = true
        layer.colorspace = PixelConverter.sRGB
        layer.displaySyncEnabled = true
        // Windowed macOS can retain a drawable across several display intervals.
        // Keep the native triple-buffer pool; bound app queueing separately.
        layer.maximumDrawableCount = 3
        layer.isOpaque = true
        return layer
    }
    func setRoundedCorners(_ rounded: Bool) {
        guard let layer else { return }
        let radius = rounded ? Self.windowedCornerRadius : 0
        guard layer.cornerRadius != radius || layer.masksToBounds != rounded else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        layer.cornerRadius = radius
        layer.masksToBounds = rounded
        CATransaction.commit()
    }
    func setImmersive(_ value: Bool) {
        guard immersive != value else { return }
        immersive = value
        lastPointerLocation = value ? window?.mouseLocationOutsideOfEventStream : nil
        syncLayerColorContainer()
        resizeSurface()
    }
    func setHDRDisplayStyle(_ style: HDRDisplayStyle) {
        guard hdrDisplayStyle != style else { return }
        hdrDisplayStyle = style
        syncLayerColorContainer()
    }
    func setHDR10Active(_ value: Bool) {
        guard hdr10Active != value else { return }
        hdr10Active = value
        syncLayerColorContainer()
    }
    func setCompositedFullscreen(_ value: Bool) {
        guard compositedFullscreen != value else { return }
        compositedFullscreen = value
        syncLayerColorContainer()
    }
    func reportDisplayIDIfNeeded() {
        let current = displayID
        guard !hasReportedDisplayID || lastReportedDisplayID != current else { return }
        hasReportedDisplayID = true
        lastReportedDisplayID = current
        onDisplayIDChange?(current)
    }
    func reportEDRHeadroomIfNeeded() {
        let container = displayEDRHeadroom
        let ui = effectiveDisplayEDRHeadroom
        if let lastContainer = lastReportedContainerEDRHeadroom,
            let lastUI = lastReportedUIEDRHeadroom,
            abs(lastContainer - container) <= 0.005,
            abs(lastUI - ui) <= 0.005
        {
            return
        }
        lastReportedContainerEDRHeadroom = container
        lastReportedUIEDRHeadroom = ui
        onDisplayEDRChange?(container, ui)
    }
    private func syncLayerColorContainer() {
        guard let layer = layer as? CAMetalLayer else { return }
        let headroom = displayEDRHeadroom
        let refPQ = hdrDisplayStyle == .reference
        let desired = PreviewContainerPolicy.containerState(
            hdr10Input: hdr10Active, displayEDRHeadroom: headroom, immersive: immersive, referencePQ: refPQ,
            compositedFullscreen: compositedFullscreen, potentialEDRHeadroom: potentialDisplayEDRHeadroom)
        containerController.applyOnMainThread(desired, to: layer, authoritative: true)
        reportEDRHeadroomIfNeeded()
    }
    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let pointerTrackingArea { removeTrackingArea(pointerTrackingArea) }
        let area = NSTrackingArea(
            rect: .zero, options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect], owner: self, userInfo: nil)
        addTrackingArea(area)
        pointerTrackingArea = area
    }
    override func mouseMoved(with event: NSEvent) {
        super.mouseMoved(with: event)
        guard immersive else { return }
        let location = event.locationInWindow
        if let last = lastPointerLocation, hypot(location.x - last.x, location.y - last.y) < 3.0 {
            // macOS unhides the cursor on any micro-movement; reschedule auto-hide without flashing chrome.
            onPointerMove?(false, false)
            return
        }
        lastPointerLocation = location
        let localPoint = convert(location, from: nil)
        let nearTopChrome = localPoint.y >= bounds.height - 88
        onPointerMove?(nearTopChrome, true)
    }
    override func mouseDown(with event: NSEvent) {
        super.mouseDown(with: event)
        guard immersive else { return }
        let localPoint = convert(event.locationInWindow, from: nil)
        let nearTopChrome = localPoint.y >= bounds.height - 88
        onPointerMove?(nearTopChrome, true)
    }
    override func layout() {
        super.layout()
        resizeSurface()
    }
    override func viewWillMove(toWindow newWindow: NSWindow?) {
        stopObservingWindow()
        if newWindow == nil {
            hasReportedDisplayID = false
            lastReportedDisplayID = nil
            onDisplayIDChange?(nil)
        }
        super.viewWillMove(toWindow: newWindow)
    }
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if let window {
            // AppKit's 15-second NSPersistentUIManager state-restoration flush snapshots restorable
            // windows, which forces macOS WindowServer out of fullscreen Direct-to-Display scanout
            // (+1 refresh / +8.33 ms permanent latency on external 120 Hz displays).
            if window.isRestorable { window.isRestorable = false }
            NotificationCenter.default.addObserver(
                self, selector: #selector(windowDidChangeScreen(_:)), name: NSWindow.didChangeScreenNotification,
                object: window)
            NotificationCenter.default.addObserver(
                self, selector: #selector(screenParametersDidChange(_:)),
                name: NSApplication.didChangeScreenParametersNotification, object: nil)
            NotificationCenter.default.addObserver(
                self, selector: #selector(screenParametersDidChange(_:)),
                name: NSScreen.colorSpaceDidChangeNotification, object: nil)
        }
        reportDisplayIDIfNeeded()
        onScreenChange?(maximumFPS)
        syncLayerColorContainer()
        resizeSurface()
    }
    fileprivate func stopObservingWindow() {
        NotificationCenter.default.removeObserver(
            self, name: NSApplication.didChangeScreenParametersNotification, object: nil)
        NotificationCenter.default.removeObserver(
            self, name: NSScreen.colorSpaceDidChangeNotification, object: nil)
        guard let window else { return }
        NotificationCenter.default.removeObserver(self, name: NSWindow.didChangeScreenNotification, object: window)
    }
    @objc private func windowDidChangeScreen(_ notification: Notification) {
        reportDisplayIDIfNeeded()
        onScreenChange?(maximumFPS)
        syncLayerColorContainer()
        resizeSurface()
    }
    @objc private func screenParametersDidChange(_ notification: Notification) {
        reportDisplayIDIfNeeded()
        onScreenChange?(maximumFPS)
        syncLayerColorContainer()
        resizeSurface()
    }
    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        onScreenChange?(maximumFPS)
        syncLayerColorContainer()
        resizeSurface()
    }
    private static func nativePhysicalSize(of screen: NSScreen?) -> VideoSize? {
        guard let screen,
            let number = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber
        else { return nil }
        let displayID = CGDirectDisplayID(number.uint32Value)
        let options = [kCGDisplayShowDuplicateLowResolutionModes: true] as CFDictionary
        guard let modes = CGDisplayCopyAllDisplayModes(displayID, options) as? [CGDisplayMode], !modes.isEmpty else {
            return nil
        }
        let nativeFlag: UInt32 = 0x0200_0000  // kDisplayModeNativeFlag
        if let native = modes.filter({ ($0.ioFlags & nativeFlag) != 0 })
            .max(by: { $0.pixelWidth * $0.pixelHeight < $1.pixelWidth * $1.pixelHeight }),
            native.pixelWidth > 0, native.pixelHeight > 0
        {
            return VideoSize(width: native.pixelWidth, height: native.pixelHeight)
        }
        if let oneX = modes.filter({ $0.pixelWidth == $0.width && $0.pixelHeight == $0.height })
            .max(by: { $0.pixelWidth * $0.pixelHeight < $1.pixelWidth * $1.pixelHeight }),
            oneX.pixelWidth > 0, oneX.pixelHeight > 0
        {
            return VideoSize(width: oneX.pixelWidth, height: oneX.pixelHeight)
        }
        return nil
    }
    private func resizeSurface() {
        guard let layer = layer as? CAMetalLayer else { return }
        let scale = window?.backingScaleFactor ?? 1
        if layer.contentsScale != scale { layer.contentsScale = scale }
        let backing = convertToBacking(bounds).size
        let backingSize = VideoSize(width: Int(backing.width.rounded()), height: Int(backing.height.rounded()))
        let size = PreviewSurfaceSizing.drawableSize(
            backing: backingSize, nativePhysical: Self.nativePhysicalSize(of: window?.screen), immersive: immersive)
        let targetSize = CGSize(width: size.width, height: size.height)
        if layer.drawableSize != targetSize { layer.drawableSize = targetSize }
        onDrawableSizeChange?(size)
    }
}

@MainActor
final class PreviewCoordinator {
    private let mailbox: FrameMailbox
    private var worker: PreviewWorker?
    var attached: Bool { worker != nil }
    init(mailbox: FrameMailbox) { self.mailbox = mailbox }
    func attach(
        _ layer: CAMetalLayer, containerController: PreviewLayerContainerController = PreviewLayerContainerController()
    ) {
        worker = PreviewWorker(layer: layer, mailbox: mailbox, containerController: containerController)
    }
    func setDrawableSize(_ size: VideoSize) { worker?.setDrawableSize(size) }
    func setMaximumFPS(_ rate: Float) { worker?.setMaximumFPS(rate) }
    func setScreenCapabilities(maximumFPS: Float, supportsVariableRefreshRate: Bool) {
        worker?.setScreenCapabilities(
            maximumFPS: maximumFPS, supportsVariableRefreshRate: supportsVariableRefreshRate)
    }
    func setDisplayEDRHeadroom(_ headroom: CGFloat, potential: CGFloat? = nil) {
        worker?.setDisplayEDRHeadroom(headroom, potential: potential ?? headroom)
    }
    func update(
        active: Bool, interval: Double, maximumFPS: Float, supportsVariableRefreshRate: Bool = true,
        presentationMode: PresentationMode,
        prefersLateSelection: Bool, immersive: Bool = false, displayEDRHeadroom: CGFloat = 1.0,
        potentialDisplayEDRHeadroom: CGFloat? = nil,
        hdrDisplayStyle: HDRDisplayStyle = .defaultStyle, compositedFullscreen: Bool = false,
        rcasSharpness: Float = 0
    ) {
        worker?.update(
            active: active, interval: interval, maximumFPS: maximumFPS,
            supportsVariableRefreshRate: supportsVariableRefreshRate, presentationMode: presentationMode,
            prefersLateSelection: prefersLateSelection, immersive: immersive,
            displayEDRHeadroom: displayEDRHeadroom,
            potentialDisplayEDRHeadroom: potentialDisplayEDRHeadroom ?? displayEDRHeadroom,
            hdrDisplayStyle: hdrDisplayStyle,
            compositedFullscreen: compositedFullscreen, rcasSharpness: rcasSharpness)
    }
    func stop() {
        worker?.stop()
        worker = nil
    }
    deinit { worker?.stop() }
}

/// Core Animation's Metal surface is shared with the view for sizing, while drawable
/// acquisition/rendering belongs to one worker run loop. No pixel buffer uses unchecked Sendable.
private final class DisplaySurface: @unchecked Sendable {
    let layer: CAMetalLayer
    let link: CAMetalDisplayLink

    @MainActor init(_ layer: CAMetalLayer) {
        self.layer = layer
        link = CAMetalDisplayLink(metalLayer: layer)
    }
}

/// Zero-polling version-0 `CFRunLoopSource` wakeup bridge for `PreviewWorker`, replacing 50 ms timer polling
/// so control/display-link updates apply in sub-millisecond latency with zero idle wakeups.
final class PreviewRunLoopSignal: Sendable {
    private final class Target: @unchecked Sendable {
        let runLoop: CFRunLoop
        let source: CFRunLoopSource
        init(runLoop: CFRunLoop, source: CFRunLoopSource) {
            self.runLoop = runLoop
            self.source = source
        }
    }
    private struct State: Sendable {
        var target: Target?
        var pendingWake = false
    }

    private let state = Mutex(State())

    func attachToCurrentRunLoop() {
        let runLoop = CFRunLoopGetCurrent()!
        var context = CFRunLoopSourceContext()
        context.version = 0
        context.perform = { _ in
            CFRunLoopStop(CFRunLoopGetCurrent())
        }
        guard let source = CFRunLoopSourceCreate(kCFAllocatorDefault, 0, &context) else { return }
        CFRunLoopAddSource(runLoop, source, .defaultMode)
        let shouldSignal = state.withLock { state -> Bool in
            state.target = Target(runLoop: runLoop, source: source)
            let pending = state.pendingWake
            state.pendingWake = false
            return pending
        }
        if shouldSignal {
            CFRunLoopSourceSignal(source)
            CFRunLoopWakeUp(runLoop)
        }
    }

    func detachFromCurrentRunLoop() {
        let detached = state.withLock { state -> Target? in
            let current = state.target
            state.target = nil
            state.pendingWake = false
            return current
        }
        if let detached {
            CFRunLoopRemoveSource(detached.runLoop, detached.source, .defaultMode)
            CFRunLoopSourceInvalidate(detached.source)
        }
    }

    func wake() {
        let target = state.withLock { state -> Target? in
            guard let target = state.target else {
                state.pendingWake = true
                return nil
            }
            return target
        }
        if let target {
            CFRunLoopSourceSignal(target.source)
            CFRunLoopWakeUp(target.runLoop)
        }
    }

    func wait(timeout seconds: CFTimeInterval = 3600) {
        _ = CFRunLoopRunInMode(.defaultMode, seconds, false)
    }
}

private final class PreviewWorker: Sendable {
    private struct Control: Sendable {
        var active = false
        var immersive = false
        var displayEDRHeadroom: CGFloat = 1.0
        var potentialDisplayEDRHeadroom: CGFloat = 1.0
        var hdrDisplayStyle: HDRDisplayStyle = .defaultStyle
        var compositedFullscreen = false
        var rcasSharpness: Float = -1
        var timing = PreviewDisplayTiming()
        var drawableSize = VideoSize(width: 0, height: 0)
        var revision: UInt64 = 1
        var stopped = false
    }
    private final class ControlBox: Sendable {
        let state = Mutex(Control())
    }
    private let control = ControlBox()
    private let signal = PreviewRunLoopSignal()
    @MainActor init(
        layer: CAMetalLayer, mailbox: FrameMailbox,
        containerController: PreviewLayerContainerController = PreviewLayerContainerController()
    ) {
        let surface = DisplaySurface(layer)
        let control = control
        let signal = signal
        let size = layer.drawableSize
        control.state.withLock {
            $0.drawableSize = VideoSize(width: Int(size.width.rounded()), height: Int(size.height.rounded()))
        }
        let thread = Thread {
            let renderer = PreviewRenderer(
                surface: surface, mailbox: mailbox, containerController: containerController
            ) {
                control.state.withLock(\.drawableSize)
            }
            signal.attachToCurrentRunLoop()
            renderer.install()
            var appliedRevision: UInt64 = 0
            while true {
                let settings = control.state.withLock { $0 }
                if settings.stopped { break }
                if settings.revision != appliedRevision {
                    appliedRevision = settings.revision
                    renderer.configure(
                        active: settings.active, frameRateRange: settings.timing.frameRateRange,
                        maximumFPS: settings.timing.maximumFPS, lateSelection: settings.timing.lateSelection,
                        immersive: settings.immersive, displayEDRHeadroom: settings.displayEDRHeadroom,
                        potentialDisplayEDRHeadroom: settings.potentialDisplayEDRHeadroom,
                        hdrDisplayStyle: settings.hdrDisplayStyle,
                        compositedFullscreen: settings.compositedFullscreen,
                        rcasSharpness: settings.rcasSharpness)
                }
                signal.wait()
            }
            renderer.shutdown()
            signal.detachFromCurrentRunLoop()
        }
        thread.name = "PlayGlide.video.presentation"
        thread.qualityOfService = .userInteractive
        thread.start()
    }
    func update(
        active: Bool, interval: Double, maximumFPS: Float, supportsVariableRefreshRate: Bool = true,
        presentationMode: PresentationMode,
        prefersLateSelection: Bool, immersive: Bool = false, displayEDRHeadroom: CGFloat = 1.0,
        potentialDisplayEDRHeadroom: CGFloat = 1.0,
        hdrDisplayStyle: HDRDisplayStyle = .defaultStyle, compositedFullscreen: Bool = false,
        rcasSharpness: Float = 0
    ) {
        let clampedRCAS = rcasSharpness.isFinite ? min(1, max(0, rcasSharpness)) : 0
        let nextTiming = PreviewDisplayTiming(
            outputInterval: interval, mode: presentationMode, prefersLateSelection: prefersLateSelection,
            maximumFPS: maximumFPS, supportsVariableRefreshRate: supportsVariableRefreshRate)
        let changed = control.state.withLock { state -> Bool in
            let sameEffectiveTiming =
                state.timing.frameRateRange == nextTiming.frameRateRange
                && state.timing.lateSelection == nextTiming.lateSelection
                && state.timing.maximumFPS == nextTiming.maximumFPS
                && state.timing.supportsVariableRefreshRate == nextTiming.supportsVariableRefreshRate
            guard
                state.active != active || state.immersive != immersive
                    || abs(state.displayEDRHeadroom - displayEDRHeadroom) > 0.001
                    || abs(state.potentialDisplayEDRHeadroom - potentialDisplayEDRHeadroom) > 0.001
                    || state.hdrDisplayStyle != hdrDisplayStyle
                    || state.compositedFullscreen != compositedFullscreen
                    || abs(state.rcasSharpness - clampedRCAS) > 0.0005
                    || !sameEffectiveTiming
            else { return false }
            state.active = active
            state.immersive = immersive
            state.displayEDRHeadroom = displayEDRHeadroom
            state.potentialDisplayEDRHeadroom = potentialDisplayEDRHeadroom
            state.hdrDisplayStyle = hdrDisplayStyle
            state.compositedFullscreen = compositedFullscreen
            state.rcasSharpness = clampedRCAS
            state.timing = nextTiming
            state.revision &+= 1
            return true
        }
        if changed { signal.wake() }
    }
    func setMaximumFPS(_ rate: Float) {
        let changed = control.state.withLock { state -> Bool in
            guard state.timing.maximumFPS != rate else { return false }
            state.timing.maximumFPS = rate
            state.revision &+= 1
            return true
        }
        if changed { signal.wake() }
    }
    func setScreenCapabilities(maximumFPS rate: Float, supportsVariableRefreshRate vrr: Bool) {
        let changed = control.state.withLock { state -> Bool in
            guard state.timing.maximumFPS != rate || state.timing.supportsVariableRefreshRate != vrr else {
                return false
            }
            state.timing.maximumFPS = rate
            state.timing.supportsVariableRefreshRate = vrr
            state.revision &+= 1
            return true
        }
        if changed { signal.wake() }
    }
    func setDisplayEDRHeadroom(_ headroom: CGFloat, potential: CGFloat = 1.0) {
        let changed = control.state.withLock { state -> Bool in
            guard
                abs(state.displayEDRHeadroom - headroom) > 0.001
                    || abs(state.potentialDisplayEDRHeadroom - potential) > 0.001
            else { return false }
            state.displayEDRHeadroom = headroom
            state.potentialDisplayEDRHeadroom = potential
            state.revision &+= 1
            return true
        }
        if changed { signal.wake() }
    }
    func setDrawableSize(_ size: VideoSize) { control.state.withLock { $0.drawableSize = size } }
    func stop() {
        control.state.withLock {
            $0.stopped = true
            $0.revision &+= 1
        }
        signal.wake()
    }
}

/// Constructed, configured, called and destroyed on the presentation thread's run loop.
private final class PreviewRenderer: NSObject, CAMetalDisplayLinkDelegate {
    private let queue: (any MTLCommandQueue)?
    private let mailbox: FrameMailbox
    private let surface: DisplaySurface
    private let containerController: PreviewLayerContainerController
    private let currentDrawableSize: @Sendable () -> VideoSize
    private var displayClock = DisplayClock()
    private var selectionBudget = DrawableSelectionBudget()
    private var scanoutRecovery = ScanoutLatencyRecovery()
    private let wakesOnFrameReadiness = ProcessInfo.processInfo.environment["PLAYGLIDE_PREVIEW_READY_WAKE"] != "0"
    private let logsDisplayLeadTransitions = ProcessInfo.processInfo.environment["PLAYGLIDE_DISPLAY_LEAD_LOG"] == "1"
    private struct RenderedPresentationState: Equatable {
        let frameID: UUID
        let compare: Bool
        let drawableSize: VideoSize
        let hdr10: Bool
        let pqOutput: Bool
        let linearEDR: Bool
        let referencePQ: Bool
        let rcasMilli: Int
    }
    private var lastRenderedState: RenderedPresentationState?
    private var recentCallbacks: [String] = []
    private var lastLoggedLead: Double?
    private var lateSelection = false
    private var immersive = false
    private var compositedFullscreen = false
    private var displayEDRHeadroom: CGFloat = 1.0
    private var potentialDisplayEDRHeadroom: CGFloat = 1.0
    private var referencePQ = PreviewImageRenderer.hdr10ReferencePQEnabled
    private var rcasSharpness: Float = -1
    private let imageRenderer: PreviewImageRenderer?
    private var requestedFrameRateRange: PreviewFrameRateRange?
    private var maximumFPS: Float = 0
    private var active = false

    init(
        surface: DisplaySurface, mailbox: FrameMailbox, containerController: PreviewLayerContainerController,
        currentDrawableSize: @escaping @Sendable () -> VideoSize
    ) {
        self.surface = surface
        self.mailbox = mailbox
        self.containerController = containerController
        self.currentDrawableSize = currentDrawableSize
        let device = surface.layer.device
        let queue = device?.makeCommandQueue()
        self.queue = queue
        // Share the presentation command queue so Core Image and Metal encode on one serial timeline.
        let context = queue.map { CIContext(mtlCommandQueue: $0, options: [.cacheIntermediates: false]) }
        imageRenderer = device.flatMap { device in context.map { PreviewImageRenderer(device: device, context: $0) } }
        super.init()
    }
    func install() {
        imageRenderer?.prewarmPipelines(pixelFormats: [surface.layer.pixelFormat, .rgba16Float, .bgra8Unorm])
        let link = surface.link
        link.delegate = self
        link.preferredFrameLatency = 1
        link.isPaused = true
        link.add(to: .current, forMode: .common)
    }
    func configure(
        active: Bool, frameRateRange: PreviewFrameRateRange, maximumFPS: Float, lateSelection: Bool, immersive: Bool,
        displayEDRHeadroom: CGFloat = 1.0, potentialDisplayEDRHeadroom: CGFloat = 1.0,
        hdrDisplayStyle: HDRDisplayStyle = .defaultStyle,
        compositedFullscreen: Bool = false, rcasSharpness: Float = 0
    ) {
        self.lateSelection = lateSelection
        self.displayEDRHeadroom = displayEDRHeadroom
        self.potentialDisplayEDRHeadroom = potentialDisplayEDRHeadroom
        self.compositedFullscreen = compositedFullscreen
        let clampedRCAS = rcasSharpness.isFinite ? min(1, max(0, rcasSharpness)) : 0
        if abs(self.rcasSharpness - clampedRCAS) > 0.0005 {
            self.rcasSharpness = clampedRCAS
            imageRenderer?.globalRCASOverride = clampedRCAS
            lastRenderedState = nil
        }
        let wantsRefPQ = hdrDisplayStyle == .reference
        if self.referencePQ != wantsRefPQ {
            self.referencePQ = wantsRefPQ
            imageRenderer?.hdr10ReferencePQOverride = wantsRefPQ
            lastRenderedState = nil
        }
        if self.immersive != immersive {
            self.immersive = immersive
            scanoutRecovery.reset()
        }
        if self.maximumFPS != maximumFPS {
            displayClock = DisplayClock()
            selectionBudget = DrawableSelectionBudget()
            scanoutRecovery.reset()
        }
        if requestedFrameRateRange != frameRateRange || self.maximumFPS != maximumFPS {
            surface.link.preferredFrameRateRange = CAFrameRateRange(
                minimum: frameRateRange.minimum, maximum: frameRateRange.maximum,
                preferred: frameRateRange.preferred)
            requestedFrameRateRange = frameRateRange
            self.maximumFPS = maximumFPS
        }
        if self.active != active {
            self.active = active
            surface.link.isPaused = !active
            if !active {
                displayClock = DisplayClock()
                selectionBudget = DrawableSelectionBudget()
                scanoutRecovery.reset()
                lastRenderedState = nil
                imageRenderer?.reset()
                let idleContainer = PreviewContainerPolicy.containerState(
                    hdr10Input: false, displayEDRHeadroom: displayEDRHeadroom, immersive: immersive,
                    referencePQ: referencePQ, compositedFullscreen: compositedFullscreen,
                    potentialEDRHeadroom: potentialDisplayEDRHeadroom)
                _ = containerController.resolveDrawableEncoding(desired: idleContainer) { target in
                    let surface = self.surface
                    let controller = self.containerController
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            controller.applyOnMainThread(target, to: surface.layer)
                        }
                    }
                }
            }
        }
    }
    func shutdown() {
        surface.link.invalidate()
        imageRenderer?.reset()
    }
    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        autoreleasepool { render(at: update.targetPresentationTimestamp, displayUpdate: update) }
    }

    private func render(at targetTime: Double, displayUpdate: CAMetalDisplayLink.Update) {
        let started = mediaHostTime()
        let rawLead = (targetTime - started) * 1000
        let rawSlack = (displayUpdate.targetTimestamp - started) * 1000
        let scanoutLag = targetTime - displayUpdate.targetTimestamp
        let scanoutLagMs = scanoutLag * 1000
        if logsDisplayLeadTransitions {
            if let prev = lastLoggedLead, abs(rawLead - prev) > 3.5 {
                let history = recentCallbacks.joined(separator: "\n  ")
                print(
                    String(
                        format:
                            "PLAYGLIDE_LEAD_JUMP t=%.4f prevLead=%.2fms newLead=%.2fms slack=%.2fms scanLag=%.2fms\n  %@",
                        started, prev, rawLead, rawSlack, scanoutLagMs, history))
                fflush(stdout)
            }
            lastLoggedLead = rawLead
        }
        func logCB(_ tag: String, extra: String = "") {
            guard logsDisplayLeadTransitions else { return }
            let entry = String(
                format: "t=%.4f lead=%.2f slack=%.2f end-dl=%.2f %@ %@",
                started, rawLead, rawSlack, (mediaHostTime() - displayUpdate.targetTimestamp) * 1000, tag, extra)
            recentCallbacks.append(entry)
            if recentCallbacks.count > 8 { recentCallbacks.removeFirst() }
        }
        guard
            displayClock.isFreshScanoutSlot(
                target: targetTime, now: started, submissionDeadline: displayUpdate.targetTimestamp)
        else {
            logCB("stale")
            return
        }
        // Even a busy renderer received this refresh; its next callback still spans one period.
        let refresh = displayClock.observeRefresh(target: targetTime)
        if scanoutRecovery.observe(
            immersive: immersive, refreshInterval: refresh, scanoutLag: scanoutLag, now: started)
        {
            if logsDisplayLeadTransitions {
                print(String(format: "PLAYGLIDE_LEAD_RECOVER t=%.4f scanLag=%.2fms", started, scanoutLagMs))
                fflush(stdout)
            }
            surface.link.isPaused = true
            surface.link.preferredFrameLatency = 1
            surface.link.isPaused = false
            displayClock = DisplayClock()
            return
        }
        let unsignaledGuardSlack =
            lateSelection ? selectionBudget.unsignaledEventGuardSlack(refreshInterval: refresh) : 0
        let selection: (sourceTime: Double, generation: UUID?)?
        if lateSelection {
            let submissionDeadline = displayUpdate.targetTimestamp
            let delay = selectionBudget.selectionDelay(
                now: started, deadline: submissionDeadline, refreshInterval: refresh)
            let advance = selectionBudget.nominalSelectionAdvance(refreshInterval: refresh, fallbackDelay: delay)
            let sourceTime = displayClock.sourceTime(target: targetTime, now: started) + advance
            let remaining = max(0, started + delay - mediaHostTime())
            if wakesOnFrameReadiness {
                guard
                    let generation = mailbox.waitForReadyPreviewFrame(
                        at: sourceTime, refreshInterval: refresh, until: .now() + remaining,
                        submissionDeadline: submissionDeadline, unsignaledGuardSlack: unsignaledGuardSlack)
                else {
                    logCB("inactiveWait")
                    return
                }
                selection = (sourceTime, generation)
            } else {
                guard mailbox.isActive else { return }
                if remaining > 0 { Thread.sleep(forTimeInterval: remaining) }
                selection = (sourceTime, nil)
            }
        } else {
            selection = nil
        }
        let callbackTime = selection == nil ? started : mediaHostTime()
        guard let queue, let imageRenderer else { return }
        let expectedSize = currentDrawableSize()
        guard expectedSize.width > 0, expectedSize.height > 0 else { return }
        // Live pairs use capture host-time anchors. Account for the system's scanout
        // lead before comparing deadlines, or a future timestamp discards valid frames.
        let now = mediaHostTime()
        let clockSample = selection == nil ? now : started
        let sourceTime = selection?.sourceTime ?? displayClock.sourceTime(target: targetTime, now: clockSample)
        let allowRedundantRedraw = selection == nil || now + 0.0007 < displayUpdate.targetTimestamp
        let frame: PresentationFrame
        let compare: Bool
        switch mailbox.acquireAndSelectPreviewFrame(
            at: callbackTime, target: targetTime, now: sourceTime,
            refreshInterval: refresh, displayLead: max(0, targetTime - clockSample),
            allowRedundantRedraw: allowRedundantRedraw, generation: selection?.generation,
            submissionDeadline: lateSelection ? displayUpdate.targetTimestamp : nil,
            unsignaledGuardSlack: unsignaledGuardSlack)
        {
        case .gpuBusy:
            logCB("gpuBusy")
            return
        case .noFrame:
            logCB(
                "noFrame",
                extra:
                    "allowRedraw=\(allowRedundantRedraw) waitMs=\(String(format: "%.2f", (callbackTime - started) * 1000))"
            )
            return
        case .selected(let selectedFrame, let showOriginal):
            frame = selectedFrame
            compare = showOriginal
        }
        let wantsHDR10 =
            frame.hybridRecipe?.isHDR10PQ ?? frame.video.pixelBuffer.withUnsafeBuffer { PixelConverter.isHDR10PQ($0) }
        let desiredContainer = PreviewContainerPolicy.containerState(
            hdr10Input: wantsHDR10, displayEDRHeadroom: displayEDRHeadroom,
            immersive: immersive, referencePQ: referencePQ, compositedFullscreen: compositedFullscreen,
            potentialEDRHeadroom: potentialDisplayEDRHeadroom)
        // Encode this already-allocated drawable against the currently applied layer container and
        // dispatch any container transition asynchronously onto the main thread in a non-animated CATransaction.
        let drawableContainer = containerController.resolveDrawableEncoding(desired: desiredContainer) { target in
            let surface = self.surface
            let controller = self.containerController
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    controller.applyOnMainThread(target, to: surface.layer, authoritative: false)
                }
            }
        }
        let expectedRenderState = RenderedPresentationState(
            frameID: frame.id, compare: compare, drawableSize: expectedSize, hdr10: wantsHDR10,
            pqOutput: drawableContainer.pqActive, linearEDR: drawableContainer.linearEDR,
            referencePQ: drawableContainer.referencePQ,
            rcasMilli: Int((max(0, rcasSharpness) * 1000).rounded()))
        if !frame.presentation.needsSubmission, lastRenderedState == expectedRenderState,
            !PreviewLayerContainerState.needsLayerUpdate(from: drawableContainer, to: desiredContainer)
        {
            logCB("skipRedundant")
            mailbox.releaseGPU()
            return
        }
        let drawable = displayUpdate.drawable
        let texture = drawable.texture
        let actualSize = VideoSize(width: texture.width, height: texture.height)
        guard actualSize.width > 0, actualSize.height > 0 else {
            mailbox.releaseGPU()
            return
        }
        // Match the actual allocated drawable pixel format so pre-transition .rgba16Float or UNORM drawables
        // are always encoded in their exact backing color space without clipping or washed-out gamma.
        let effectiveLinearEDR = texture.pixelFormat == .rgba16Float
        let effectivePQ = effectiveLinearEDR ? false : drawableContainer.pqActive
        let actualRenderState = RenderedPresentationState(
            frameID: frame.id, compare: compare, drawableSize: actualSize, hdr10: wantsHDR10,
            pqOutput: effectivePQ, linearEDR: effectiveLinearEDR, referencePQ: drawableContainer.referencePQ,
            rcasMilli: Int((max(0, rcasSharpness) * 1000).rounded()))
        let encodingStarted = mediaHostTime()
        guard let command = queue.makeCommandBuffer() else {
            mailbox.releaseGPU()
            return
        }
        do {
            imageRenderer.hdr10ReferencePQOverride = drawableContainer.referencePQ
            let fallbacksBefore = imageRenderer.deferredHybridFallbacks
            let reused = try imageRenderer.encode(
                frame, compare: compare, pqOutput: effectivePQ, linearEDROutput: effectiveLinearEDR, to: texture,
                command: command)
            let fallbackDelta = imageRenderer.deferredHybridFallbacks - fallbacksBefore
            if fallbackDelta > 0 {
                mailbox.mutate(frame.generation) { $0.deferredHybridFallbacks += fallbackDelta }
            }
            let mailbox = mailbox
            let submittedAt = mediaHostTime()
            guard
                let submission = mailbox.preparePreviewSubmission(
                    frame, at: submittedAt, encodingStarted: encodingStarted, reused: reused)
            else {
                // Core Image attaches completion work to the command buffer; commit without presenting so it drains.
                command.addCompletedHandler { _ in
                    withExtendedLifetime(frame) {}
                    mailbox.releaseGPU()
                }
                command.commit()
                return
            }
            let attempt = submission.attempt
            if let attempt {
                let frameMetadata = frame.metadata
                drawable.addPresentedHandler { presented in
                    mailbox.recordPresentation(
                        frameMetadata, at: presented.presentedTime, submittedAt: submittedAt, attempt: attempt,
                        drawable: actualSize, target: targetTime, targetPresentation: targetTime)
                }
            }
            let completedFrameID = frame.id
            command.addCompletedHandler { completed in
                withExtendedLifetime(frame) {}
                let gpuDuration =
                    completed.gpuEndTime > completed.gpuStartTime
                    ? completed.gpuEndTime - completed.gpuStartTime : 0
                mailbox.completeGPU(
                    generation: frame.generation, submittedAt: submittedAt, completedAt: mediaHostTime(),
                    gpuDuration: gpuDuration, error: completed.error, frameID: completedFrameID,
                    gpuStartTime: completed.gpuStartTime > 0 ? completed.gpuStartTime : nil,
                    gpuEndTime: completed.gpuEndTime > 0 ? completed.gpuEndTime : nil)
            }
            // Schedule presentation through the command buffer so WindowServer never races ahead of GPU scheduling.
            command.present(drawable)
            command.commit()
            imageRenderer.flushTextureCacheIfDue()
            lastRenderedState = actualRenderState
            logCB(
                "commit",
                extra: String(
                    format: "wait=%.2f enc=%.2f sz=%dx%d gen=%@",
                    (callbackTime - started) * 1000, (mediaHostTime() - callbackTime) * 1000,
                    actualSize.width, actualSize.height, frame.generated ? "1" : "0"))
            if lateSelection {
                selectionBudget.recordEncoding(seconds: mediaHostTime() - callbackTime)
            }
        } catch is DeferredHybridUnavailableError {
            lastRenderedState = nil
            mailbox.mutate(frame.generation) {
                $0.deferredHybridFallbackFailures += 1
                $0.unpresented += 1
            }
            mailbox.releaseGPU()
        } catch {
            let mailbox = mailbox
            lastRenderedState = nil
            imageRenderer.reset()
            if command.status == .notEnqueued {
                command.addCompletedHandler { _ in
                    withExtendedLifetime(frame) {}
                    mailbox.releaseGPU()
                }
                command.commit()
            } else {
                mailbox.releaseGPU()
            }
            mailbox.mutate(frame.generation) { $0.error = AppText(error: error) }
        }
    }
}
