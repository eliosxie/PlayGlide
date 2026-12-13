import CoreVideo
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import VideoToolbox

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!

func loadNV12Data(path: String, w: Int, h: Int) -> (y: [UInt8], uv: [UInt8]) {
    let data = try! Data(contentsOf: URL(fileURLWithPath: path))
    let ySize = w * h
    let uvSize = (w / 2) * (h / 2) * 2
    precondition(data.count == ySize + uvSize, path)
    let y = Array(data[0..<ySize])
    let uv = Array(data[ySize..<(ySize + uvSize)])
    return (y, uv)
}

func makeNV12CVBuffer(y: [UInt8], uv: [UInt8], w: Int, h: Int) -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        kCVPixelBufferMetalCompatibilityKey as String: true,
    ]
    CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, attrs as CFDictionary, &pb)
    let buf = pb!
    CVPixelBufferLockBaseAddress(buf, [])
    let yDst = CVPixelBufferGetBaseAddressOfPlane(buf, 0)!.assumingMemoryBound(to: UInt8.self)
    let yStride = CVPixelBufferGetBytesPerRowOfPlane(buf, 0)
    let uvDst = CVPixelBufferGetBaseAddressOfPlane(buf, 1)!.assumingMemoryBound(to: UInt8.self)
    let uvStride = CVPixelBufferGetBytesPerRowOfPlane(buf, 1)
    y.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: UInt8.self).baseAddress!
        for row in 0..<h { memcpy(yDst.advanced(by: row * yStride), src.advanced(by: row * w), w) }
    }
    uv.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: UInt8.self).baseAddress!
        for row in 0..<(h / 2) { memcpy(uvDst.advanced(by: row * uvStride), src.advanced(by: row * w), w) }
    }
    CVPixelBufferUnlockBaseAddress(buf, [])
    return buf
}

func downscale2xNV12(y: [UInt8], uv: [UInt8], w: Int, h: Int) -> (y: [UInt8], uv: [UInt8]) {
    let nw = w / 2
    let nh = h / 2
    var ny = [UInt8](repeating: 0, count: nw * nh)
    for row in 0..<nh {
        let r0 = (row * 2) * w
        let r1 = r0 + w
        for col in 0..<nw {
            let c0 = col * 2
            let sum = Int(y[r0 + c0]) + Int(y[r0 + c0 + 1]) + Int(y[r1 + c0]) + Int(y[r1 + c0 + 1]) + 2
            ny[row * nw + col] = UInt8(sum >> 2)
        }
    }
    let cw = nw / 2
    let ch = nh / 2
    var nuv = [UInt8](repeating: 128, count: cw * ch * 2)
    let ow = w / 2
    for row in 0..<ch {
        let r0 = (row * 2) * ow * 2
        let r1 = r0 + ow * 2
        for col in 0..<cw {
            let c0 = (col * 2) * 2
            for k in 0..<2 {
                let sum =
                    Int(uv[r0 + c0 + k]) + Int(uv[r0 + c0 + 2 + k]) + Int(uv[r1 + c0 + k]) + Int(uv[r1 + c0 + 2 + k])
                    + 2
                nuv[(row * cw + col) * 2 + k] = UInt8(sum >> 2)
            }
        }
    }
    return (ny, nuv)
}

func uploadTex(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int, bytes: [UInt8], bpr: Int) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderRead
    let src = device.makeTexture(descriptor: d)!
    src.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: bytes, bytesPerRow: bpr)
    let p = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
    p.storageMode = .private
    p.usage = [.shaderRead, .shaderWrite]
    let dst = device.makeTexture(descriptor: p)!
    let cmd = queue.makeCommandBuffer()!
    let blit = cmd.makeBlitCommandEncoder()!
    blit.copy(from: src, to: dst)
    blit.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed, String(describing: cmd.error))
    return dst
}

func makePriv(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int) -> MTLTexture {
    let p = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: false)
    p.storageMode = .private
    p.usage = [.shaderRead, .shaderWrite]
    return device.makeTexture(descriptor: p)!
}

func downloadTex(_ tex: MTLTexture, bpp: Int) -> [UInt8] {
    let d = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: tex.pixelFormat, width: tex.width, height: tex.height, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderRead
    let dst = device.makeTexture(descriptor: d)!
    let cmd = queue.makeCommandBuffer()!
    let blit = cmd.makeBlitCommandEncoder()!
    blit.copy(from: tex, to: dst)
    blit.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed, String(describing: cmd.error))
    var out = [UInt8](repeating: 0, count: tex.width * tex.height * bpp)
    out.withUnsafeMutableBytes { raw in
        dst.getBytes(
            raw.baseAddress!, bytesPerRow: tex.width * bpp, from: MTLRegionMake2D(0, 0, tex.width, tex.height),
            mipmapLevel: 0)
    }
    return out
}

func runMETex(ref: CVPixelBuffer, curr: CVPixelBuffer, w: Int, h: Int) async -> MTLTexture {
    let sess = try! VTMotionEstimationSession(
        width: UInt32(w), height: UInt32(h), motionVectorSize: .blockSize16x16, useMultiPassSearch: true)
    let mvRO = try! await sess.motion(
        of: CVReadOnlyPixelBuffer(unsafeBuffer: curr), comparedTo: CVReadOnlyPixelBuffer(unsafeBuffer: ref), flags: []
    ).motionVector
    var tex: MTLTexture!
    mvRO.withUnsafeBuffer { pb in
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let mw = CVPixelBufferGetWidth(pb)
        let mh = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let d = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float, width: mw, height: mh, mipmapped: false)
        d.storageMode = .shared
        d.usage = .shaderRead
        let t = device.makeTexture(descriptor: d)!
        t.replace(
            region: MTLRegionMake2D(0, 0, mw, mh), mipmapLevel: 0, withBytes: CVPixelBufferGetBaseAddress(pb)!,
            bytesPerRow: bpr)
        tex = t
    }
    return tex
}

func nv12ToRGB(_ y: [UInt8], _ uv: [UInt8], w: Int, h: Int) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: w * h * 3)
    let cw = w / 2
    for row in 0..<h {
        let yr = row * w
        let uvr = (row / 2) * cw * 2
        for col in 0..<w {
            let yn = max(0.0, min(1.0, (Float(y[yr + col]) - 16.0) / 219.0))
            let ci = uvr + (col / 2) * 2
            let cbn = (Float(uv[ci]) - 128.0) / 224.0
            let crn = (Float(uv[ci + 1]) - 128.0) / 224.0
            let r = max(0.0, min(1.0, yn + 1.4746 * crn))
            let g = max(0.0, min(1.0, yn - 0.16455 * cbn - 0.57135 * crn))
            let b = max(0.0, min(1.0, yn + 1.8814 * cbn))
            let di = (yr + col) * 3
            out[di] = UInt8(r * 255.0 + 0.5)
            out[di + 1] = UInt8(g * 255.0 + 0.5)
            out[di + 2] = UInt8(b * 255.0 + 0.5)
        }
    }
    return out
}

func savePNG(_ rgb: [UInt8], w: Int, h: Int, to path: String) {
    var rgba = [UInt8](repeating: 255, count: w * h * 4)
    for i in 0..<(w * h) {
        rgba[i * 4] = rgb[i * 3]
        rgba[i * 4 + 1] = rgb[i * 3 + 1]
        rgba[i * 4 + 2] = rgb[i * 3 + 2]
    }
    let cs = CGColorSpaceCreateDeviceRGB()
    rgba.withUnsafeMutableBytes { raw in
        let ctx = CGContext(
            data: raw.baseAddress!, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let dest = CGImageDestinationCreateWithURL(
            URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        CGImageDestinationFinalize(dest)
    }
}

func cropRGB(_ src: [UInt8], sw: Int, x0: Int, y0: Int, cw: Int, ch: Int) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: cw * ch * 3)
    for y in 0..<ch {
        let si = ((y0 + y) * sw + x0) * 3
        let di = y * cw * 3
        out.replaceSubrange(di..<(di + cw * 3), with: src[si..<(si + cw * 3)])
    }
    return out
}

func boxHalf(_ src: [UInt8], w: Int, h: Int) -> [UInt8] {
    let hw = w / 2
    let hh = h / 2
    var out = [UInt8](repeating: 0, count: hw * hh * 3)
    for y in 0..<hh {
        for x in 0..<hw {
            var r = 0
            var g = 0
            var b = 0
            for dy in 0..<2 {
                for dx in 0..<2 {
                    let i = ((y * 2 + dy) * w + (x * 2 + dx)) * 3
                    r += Int(src[i])
                    g += Int(src[i + 1])
                    b += Int(src[i + 2])
                }
            }
            let di = (y * hw + x) * 3
            out[di] = UInt8((r + 2) >> 2)
            out[di + 1] = UInt8((g + 2) >> 2)
            out[di + 2] = UInt8((b + 2) >> 2)
        }
    }
    return out
}

func diffHeatmap(_ a: [UInt8], _ b: [UInt8], w: Int, h: Int, gain: Int = 10) -> (
    heat: [UInt8], changed: Int, strong: Int, maxD: Int
) {
    var heat = [UInt8](repeating: 0, count: w * h * 3)
    var changed = 0
    var strong = 0
    var maxD = 0
    for i in 0..<(w * h) {
        let k = i * 3
        let dr = abs(Int(a[k]) - Int(b[k]))
        let dg = abs(Int(a[k + 1]) - Int(b[k + 1]))
        let db = abs(Int(a[k + 2]) - Int(b[k + 2]))
        let m = max(dr, max(dg, db))
        if m >= 3 { changed += 1 }
        if m >= 12 { strong += 1 }
        if m > maxD { maxD = m }
        heat[k] = UInt8(min(255, dr * gain))
        heat[k + 1] = UInt8(min(255, dg * gain))
        heat[k + 2] = UInt8(min(255, db * gain))
    }
    return (heat, changed, strong, maxD)
}

func concatHoriz(_ panels: [[UInt8]], pw: Int, ph: Int) -> [UInt8] {
    let n = panels.count
    var out = [UInt8](repeating: 0, count: pw * n * ph * 3)
    for y in 0..<ph {
        for p in 0..<n {
            let si = y * pw * 3
            let di = (y * pw * n + p * pw) * 3
            out.replaceSubrange(di..<(di + pw * 3), with: panels[p][si..<(si + pw * 3)])
        }
    }
    return out
}

// Invoked by replay.py in an isolated scratch directory.
precondition(CommandLine.arguments.count == 4, "Expected fixture root, output directory and mode")
let root = CommandLine.arguments[1]
let outDir = CommandLine.arguments[2]
let mode = CommandLine.arguments[3]
let regional = ["slow", "fast", "clean"].contains(mode)
let chromatic = ["slow", "chroma"].contains(mode)
let origMetal = try String(contentsOfFile: "base.metal", encoding: .utf8)
let candMetal = try String(contentsOfFile: "candidate.metal", encoding: .utf8)

func compileLib(_ src: String) -> MTLLibrary {
    do { return try device.makeLibrary(source: src, options: nil) } catch {
        fatalError("Metal compile failed: \(error)")
    }
}
let origLib = compileLib(origMetal)
let candLib = compileLib(candMetal)
print("Compiled OK")
fflush(stdout)

func makeSelectPSO(_ lib: MTLLibrary, motionFlags: UInt32, enabled: Bool = false) -> MTLComputePipelineState {
    let c = MTLFunctionConstantValues()
    var nv12 = true
    var hasM = true
    var hasF = true
    var ex2 = false
    var sMid = true
    var useSpec = true
    var flags = motionFlags
    var rest = true
    var useAnc = true
    c.setConstantValue(&nv12, type: .bool, index: 0)
    c.setConstantValue(&hasM, type: .bool, index: 1)
    c.setConstantValue(&hasF, type: .bool, index: 2)
    c.setConstantValue(&ex2, type: .bool, index: 3)
    c.setConstantValue(&sMid, type: .bool, index: 4)
    c.setConstantValue(&useSpec, type: .bool, index: 5)
    c.setConstantValue(&flags, type: .uint, index: 6)
    c.setConstantValue(&rest, type: .bool, index: 7)
    c.setConstantValue(&useAnc, type: .bool, index: 8)
    if enabled {
        var flag = true
        c.setConstantValue(&flag, type: .bool, index: 10)
    }
    let fn = try! lib.makeFunction(name: "selectMotion", constantValues: c)
    return try! device.makeComputePipelineState(function: fn)
}

func makeMergePSO(_ lib: MTLLibrary) -> MTLComputePipelineState {
    let c = MTLFunctionConstantValues()
    var nv12 = true
    var hasM = true
    var hasF = false
    var ex2 = false
    var sMid = false
    var useSpec = false
    var flags: UInt32 = 0
    var rest = true
    var useAnc = false
    c.setConstantValue(&nv12, type: .bool, index: 0)
    c.setConstantValue(&hasM, type: .bool, index: 1)
    c.setConstantValue(&hasF, type: .bool, index: 2)
    c.setConstantValue(&ex2, type: .bool, index: 3)
    c.setConstantValue(&sMid, type: .bool, index: 4)
    c.setConstantValue(&useSpec, type: .bool, index: 5)
    c.setConstantValue(&flags, type: .uint, index: 6)
    c.setConstantValue(&rest, type: .bool, index: 7)
    c.setConstantValue(&useAnc, type: .bool, index: 8)
    let fn = try! lib.makeFunction(name: "mergeNV12Out", constantValues: c)
    return try! device.makeComputePipelineState(function: fn)
}

let motionFlags: UInt32 = 1 | 8 | 16 | 32 | 64 | 256 | 512 | 1024 | 2048 | 16384 | 32768
let qualityFlags: UInt32 = 1 | 4 | 8 | 16 | 32 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 32768
let pSelectOrig = makeSelectPSO(origLib, motionFlags: motionFlags)
let pSelectCand = makeSelectPSO(candLib, motionFlags: motionFlags, enabled: chromatic)
let pMergeOrig = makeMergePSO(origLib)

let mdOrigTex = makePriv(.rgba16Float, 1920, 1056)
let mdCandTex = makePriv(.rgba16Float, 1920, 1056)
let outYOrig = makePriv(.r8Unorm, 3840, 2160)
let outUVOrig = makePriv(.rg8Unorm, 1920, 1080)
let outYCand = makePriv(.r8Unorm, 3840, 2160)
let outUVCand = makePriv(.rg8Unorm, 1920, 1080)
let tg = MTLSize(width: 16, height: 16, depth: 1)

struct ReplayCase {
    let tag: String
    let dir: String
    let pfx: String
    let cropX: Int, cropY: Int, cropW: Int, cropH: Int
}

let cases: [ReplayCase] = [
    ReplayCase(
        tag: "road_s1", dir: "overhead-icon-diag-fast/frames", pfx: "snap1_p150", cropX: 0, cropY: 1100, cropW: 720,
        cropH: 640),
    ReplayCase(
        tag: "road_s2", dir: "overhead-icon-diag-fast/frames", pfx: "snap2_p151", cropX: 0, cropY: 1100, cropW: 720,
        cropH: 640),
    ReplayCase(
        tag: "road_s3", dir: "overhead-icon-diag-fast/frames", pfx: "snap3_p152", cropX: 0, cropY: 1100, cropW: 720,
        cropH: 640),
    ReplayCase(
        tag: "pole_s4", dir: "overhead-icon-diag/frames", pfx: "snap4_p270", cropX: 0, cropY: 620, cropW: 360,
        cropH: 500),
    ReplayCase(
        tag: "pole_s5", dir: "overhead-icon-diag/frames", pfx: "snap5_p271", cropX: 0, cropY: 620, cropW: 360,
        cropH: 500),
    ReplayCase(
        tag: "pole_s6", dir: "overhead-icon-diag/frames", pfx: "snap6_p272", cropX: 0, cropY: 620, cropW: 360,
        cropH: 500),
    ReplayCase(
        tag: "char_s4", dir: "overhead-icon-diag-fast/frames", pfx: "snap4_p270", cropX: 680, cropY: 540, cropW: 1040,
        cropH: 800),
    ReplayCase(
        tag: "char_s5", dir: "overhead-icon-diag-fast/frames", pfx: "snap5_p271", cropX: 680, cropY: 540, cropW: 1040,
        cropH: 800),
    ReplayCase(
        tag: "char_s6", dir: "overhead-icon-diag-fast/frames", pfx: "snap6_p272", cropX: 680, cropY: 540, cropW: 1040,
        cropH: 800),
]

try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

func runVT(prev: CVPixelBuffer, curr: CVPixelBuffer, w: Int, h: Int) -> CVPixelBuffer {
    let cfg = VTLowLatencyFrameInterpolationConfiguration(frameWidth: w, frameHeight: h, numberOfInterpolatedFrames: 1)!
    let proc = VTFrameProcessor()
    try! proc.startSession(configuration: cfg)
    var dstPB: CVPixelBuffer?
    CVPixelBufferCreate(
        nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        cfg.destinationPixelBufferAttributes as CFDictionary, &dstPB)
    let dst = dstPB!
    let pF = VTFrameProcessorFrame(buffer: prev, presentationTimeStamp: CMTime(value: 0, timescale: 60))!
    let cF = VTFrameProcessorFrame(buffer: curr, presentationTimeStamp: CMTime(value: 2, timescale: 60))!
    let dF = VTFrameProcessorFrame(buffer: dst, presentationTimeStamp: CMTime(value: 1, timescale: 60))!
    let params = VTLowLatencyFrameInterpolationParameters(
        sourceFrame: cF, previousFrame: pF, interpolationPhase: [0.5], destinationFrames: [dF])!
    let sem = DispatchSemaphore(value: 0)
    proc.process(parameters: params) { _, err in
        if let err { fatalError("VT error: \(err)") }
        sem.signal()
    }
    sem.wait()
    proc.endSession()
    return dst
}

func middle(_ a: ([UInt8], [UInt8]), _ b: ([UInt8], [UInt8])) -> (y: [UInt8], uv: [UInt8]) {
    let out = runVT(
        prev: makeNV12CVBuffer(y: a.0, uv: a.1, w: 1280, h: 720),
        curr: makeNV12CVBuffer(y: b.0, uv: b.1, w: 1280, h: 720), w: 1280, h: 720)
    CVPixelBufferLockBaseAddress(out, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(out, .readOnly) }
    func plane(_ i: Int) -> [UInt8] {
        let addr = CVPixelBufferGetBaseAddressOfPlane(out, i)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(out, i)
        var result = [UInt8]()
        for j in 0..<CVPixelBufferGetHeightOfPlane(out, i) {
            result.append(contentsOf: UnsafeBufferPointer(start: addr.advanced(by: j * stride), count: 1280))
        }
        return result
    }
    return (plane(0), plane(1))
}
for c in cases {
    var boxes = Data()
    if regional {
        boxes = try Data(contentsOf: URL(fileURLWithPath: c.tag + ".boxes"))
        precondition((16...4096).contains(boxes.count))
        let count = boxes.withUnsafeBytes { $0.loadUnaligned(as: Float.self) }
        let stride = mode == "slow" ? 16 : 32
        precondition(count >= 0 && count * Float(stride) == Float(boxes.count - 16))
    }
    let base = "\(root)/\(c.dir)"
    let prev4 = loadNV12Data(path: "\(base)/\(c.pfx)_prev.nv12", w: 3840, h: 2160)
    let curr4 = loadNV12Data(path: "\(base)/\(c.pfx)_curr.nv12", w: 3840, h: 2160)
    let selA = loadNV12Data(path: "\(base)/\(c.pfx)_selA.nv12", w: 1920, h: 1056)
    let selB = loadNV12Data(path: "\(base)/\(c.pfx)_selB.nv12", w: 1920, h: 1056)
    let lowA = loadNV12Data(path: "\(base)/\(c.pfx)_lowA.nv12", w: 1280, h: 720)
    let lowB = loadNV12Data(path: "\(base)/\(c.pfx)_lowB.nv12", w: 1280, h: 720)
    let mid = middle(lowA, lowB)
    let clean =
        mode == "clean"
        ? middle(
            loadNV12Data(path: c.tag + "A.nv12", w: 1280, h: 720), loadNV12Data(path: c.tag + "B.nv12", w: 1280, h: 720)
        ) : mid
    let cleanY = uploadTex(.r8Unorm, 1280, 720, bytes: clean.y, bpr: 1280)
    let cleanC = uploadTex(.rg8Unorm, 640, 360, bytes: clean.uv, bpr: 1280)
    let ancBytes = Array(try! Data(contentsOf: URL(fileURLWithPath: "\(base)/\(c.pfx)_liveAnc.rgba8")))

    precondition(ancBytes.count == 1920 * 1056 * 4)
    let selAPB = makeNV12CVBuffer(y: selA.y, uv: selA.uv, w: 1920, h: 1056)
    let selBPB = makeNV12CVBuffer(y: selB.y, uv: selB.uv, w: 1920, h: 1056)
    let fwdA = downscale2xNV12(y: selA.y, uv: selA.uv, w: 1920, h: 1056)
    let fwdB = downscale2xNV12(y: selB.y, uv: selB.uv, w: 1920, h: 1056)
    let fwdAPB = makeNV12CVBuffer(y: fwdA.y, uv: fwdA.uv, w: 960, h: 528)
    let fwdBPB = makeNV12CVBuffer(y: fwdB.y, uv: fwdB.uv, w: 960, h: 528)
    let bwdTex = await runMETex(ref: selAPB, curr: selBPB, w: 1920, h: 1056)
    let fwdTex = await runMETex(ref: fwdBPB, curr: fwdAPB, w: 960, h: 528)

    let tPrevY = uploadTex(.r8Unorm, 3840, 2160, bytes: prev4.y, bpr: 3840)
    let tPrevC = uploadTex(.rg8Unorm, 1920, 1080, bytes: prev4.uv, bpr: 3840)
    let tCurrY = uploadTex(.r8Unorm, 3840, 2160, bytes: curr4.y, bpr: 3840)
    let tCurrC = uploadTex(.rg8Unorm, 1920, 1080, bytes: curr4.uv, bpr: 3840)
    let tSelAY = uploadTex(.r8Unorm, 1920, 1056, bytes: selA.y, bpr: 1920)
    let tSelAC = uploadTex(.rg8Unorm, 960, 528, bytes: selA.uv, bpr: 1920)
    let tSelBY = uploadTex(.r8Unorm, 1920, 1056, bytes: selB.y, bpr: 1920)
    let tSelBC = uploadTex(.rg8Unorm, 960, 528, bytes: selB.uv, bpr: 1920)
    let tLowAY = uploadTex(.r8Unorm, 1280, 720, bytes: lowA.y, bpr: 1280)
    let tLowAC = uploadTex(.rg8Unorm, 640, 360, bytes: lowA.uv, bpr: 1280)
    let tLowBY = uploadTex(.r8Unorm, 1280, 720, bytes: lowB.y, bpr: 1280)
    let tLowBC = uploadTex(.rg8Unorm, 640, 360, bytes: lowB.uv, bpr: 1280)
    let tMidY = uploadTex(.r8Unorm, 1280, 720, bytes: mid.y, bpr: 1280)
    let tMidC = uploadTex(.rg8Unorm, 640, 360, bytes: mid.uv, bpr: 1280)
    let tAnc = uploadTex(.rgba8Unorm, 1920, 1056, bytes: ancBytes, bpr: 1920 * 4)

    var sWeights = SIMD4<Float>(0.5, 1.0, 0.10, 1920.0)
    var sParams = SIMD4<Float>(1.0 / 1920.0, 1.0 / 1056.0, 2.0, Float(motionFlags))
    var mOffsets = SIMD4<Float>(0, 0, 0, 0)
    var mWeights = SIMD4<Float>(0.5, 1.0, 0.10, Float(qualityFlags))

    func runSelectAndMerge(
        _ pSelect: MTLComputePipelineState, candidate: Bool, mdTex: MTLTexture, oY: MTLTexture, oUV: MTLTexture
    ) -> Double {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pSelect)
        enc.setTexture(tSelAY, index: 0)
        enc.setTexture(tSelAC, index: 1)
        enc.setTexture(tSelBY, index: 2)
        enc.setTexture(tSelBC, index: 3)
        enc.setTexture(candidate ? cleanY : tMidY, index: 4)
        enc.setTexture(bwdTex, index: 5)
        enc.setTexture(mdTex, index: 6)
        enc.setTexture(fwdTex, index: 7)
        enc.setTexture(tPrevY, index: 8)
        enc.setTexture(tCurrY, index: 9)
        enc.setTexture(tAnc, index: 10)
        if candidate && chromatic { enc.setTexture(cleanC, index: 11) }
        if candidate && regional {
            boxes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: boxes.count, index: 2) }
        }
        enc.setBytes(&sWeights, length: 16, index: 0)
        enc.setBytes(&sParams, length: 16, index: 1)
        enc.dispatchThreads(MTLSize(width: 1920, height: 1056, depth: 1), threadsPerThreadgroup: tg)
        enc.setComputePipelineState(pMergeOrig)
        enc.setTexture(tPrevY, index: 0)
        enc.setTexture(tCurrY, index: 1)
        enc.setTexture(tPrevC, index: 2)
        enc.setTexture(tCurrC, index: 3)
        enc.setTexture(tLowAY, index: 4)
        enc.setTexture(tLowAC, index: 5)
        enc.setTexture(tLowBY, index: 6)
        enc.setTexture(tLowBC, index: 7)
        enc.setTexture(candidate ? cleanY : tMidY, index: 8)
        enc.setTexture(candidate ? cleanC : tMidC, index: 9)
        enc.setTexture(oY, index: 10)
        enc.setTexture(oUV, index: 11)
        enc.setTexture(mdTex, index: 12)
        enc.setBytes(&mOffsets, length: 16, index: 0)
        enc.setBytes(&mWeights, length: 16, index: 1)
        enc.dispatchThreads(MTLSize(width: 1920, height: 1080, depth: 1), threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        precondition(cmd.status == .completed, String(describing: cmd.error))
        return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
    }

    // Warmup + 5-run median GPU time for select+merge only, excluding VT and CPU preparation
    _ = runSelectAndMerge(pSelectOrig, candidate: false, mdTex: mdOrigTex, oY: outYOrig, oUV: outUVOrig)
    _ = runSelectAndMerge(pSelectCand, candidate: true, mdTex: mdCandTex, oY: outYCand, oUV: outUVCand)
    var offTimes: [Double] = []
    var onTimes: [Double] = []
    for _ in 0..<5 {
        offTimes.append(
            runSelectAndMerge(pSelectOrig, candidate: false, mdTex: mdOrigTex, oY: outYOrig, oUV: outUVOrig))
        onTimes.append(runSelectAndMerge(pSelectCand, candidate: true, mdTex: mdCandTex, oY: outYCand, oUV: outUVCand))
    }
    let offMs = offTimes.sorted()[2]
    let onMs = onTimes.sorted()[2]

    let rgbPrev = nv12ToRGB(prev4.y, prev4.uv, w: 3840, h: 2160)
    let rgbCurr = nv12ToRGB(curr4.y, curr4.uv, w: 3840, h: 2160)
    let yOff = downloadTex(outYOrig, bpp: 1)
    let uvOff = downloadTex(outUVOrig, bpp: 2)
    let yOn = downloadTex(outYCand, bpp: 1)
    let uvOn = downloadTex(outUVCand, bpp: 2)
    if mode == "parity" {
        precondition(yOff == yOn && uvOff == uvOn, "NV12 mismatch in \(c.tag)")
        print(c.tag, "NV12 identical", offMs, onMs)
        continue
    }
    let rgbOff = nv12ToRGB(yOff, uvOff, w: 3840, h: 2160)
    let rgbOn = nv12ToRGB(yOn, uvOn, w: 3840, h: 2160)
    let (heat, changed, strong, maxD) = diffHeatmap(rgbOn, rgbOff, w: 3840, h: 2160, gain: 10)
    let cHeat = cropRGB(heat, sw: 3840, x0: c.cropX, y0: c.cropY, cw: c.cropW, ch: c.cropH)
    var inCropStrong = 0
    for i in 0..<(c.cropW * c.cropH) {
        let k = i * 3
        if max(cHeat[k], max(cHeat[k + 1], cHeat[k + 2])) >= 120 { inCropStrong += 1 }
    }
    print(
        String(
            format: "  %@ gpu_med=%.2f->%.2f ms | total changed=%6d strong=%5d (inCrop=%5d outCrop=%5d) maxDiff=%3d",
            c.tag.padding(toLength: 8, withPad: " ", startingAt: 0), offMs, onMs, changed, strong, inCropStrong,
            strong - inCropStrong, maxD))

    let vehicle = cropRGB(heat, sw: 3840, x0: 1888, y0: 1440, cw: 256, ch: 256)
    print(
        "    vehicleStrong",
        stride(from: 0, to: vehicle.count, by: 3).filter { max(vehicle[$0], vehicle[$0 + 1], vehicle[$0 + 2]) >= 120 }
            .count)
    var cells: [Int: Int] = [:]
    for yy in 0..<2160 {
        for xx in 0..<3840 {
            let k = (yy * 3840 + xx) * 3
            if max(heat[k], max(heat[k + 1], heat[k + 2])) >= 120 {
                let inC = xx >= c.cropX && xx < c.cropX + c.cropW && yy >= c.cropY && yy < c.cropY + c.cropH
                if !inC { cells[(yy / 64) * 60 + (xx / 64), default: 0] += 1 }
            }
        }
    }
    let top = cells.sorted { $0.value > $1.value }.prefix(5)
    print(
        "    outCrop top cells (x,y @4K: count): "
            + top.map { "(\(($0.key % 60) * 64),\(($0.key / 60) * 64)):\($0.value)" }.joined(separator: " "))
    for (ci, cell) in top.prefix(2).enumerated() {
        let cx = max(0, min(3840 - 256, (cell.key % 60) * 64 - 96))
        let cy = max(0, min(2160 - 256, (cell.key / 60) * 64 - 96))
        let cs = concatHoriz(
            [
                cropRGB(rgbPrev, sw: 3840, x0: cx, y0: cy, cw: 256, ch: 256),
                cropRGB(rgbCurr, sw: 3840, x0: cx, y0: cy, cw: 256, ch: 256),
                cropRGB(rgbOff, sw: 3840, x0: cx, y0: cy, cw: 256, ch: 256),
                cropRGB(rgbOn, sw: 3840, x0: cx, y0: cy, cw: 256, ch: 256),
                cropRGB(heat, sw: 3840, x0: cx, y0: cy, cw: 256, ch: 256),
            ], pw: 256, ph: 256)
        savePNG(cs, w: 256 * 5, h: 256, to: "\(outDir)/\(c.tag)_cluster\(ci)_\(cx)_\(cy).png")
    }
    let strip = concatHoriz(
        [
            cropRGB(rgbPrev, sw: 3840, x0: c.cropX, y0: c.cropY, cw: c.cropW, ch: c.cropH),
            cropRGB(rgbCurr, sw: 3840, x0: c.cropX, y0: c.cropY, cw: c.cropW, ch: c.cropH),
            cropRGB(rgbOff, sw: 3840, x0: c.cropX, y0: c.cropY, cw: c.cropW, ch: c.cropH),
            cropRGB(rgbOn, sw: 3840, x0: c.cropX, y0: c.cropY, cw: c.cropW, ch: c.cropH),
            cHeat,
        ], pw: c.cropW, ph: c.cropH)
    savePNG(strip, w: c.cropW * 5, h: c.cropH, to: "\(outDir)/\(c.tag)_strip.png")
    savePNG(boxHalf(heat, w: 3840, h: 2160), w: 1920, h: 1080, to: "\(outDir)/\(c.tag)_full_diff.png")
}
