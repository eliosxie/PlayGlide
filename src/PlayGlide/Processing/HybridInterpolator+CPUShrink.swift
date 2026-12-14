import CoreVideo
import Foundation

extension HybridInterpolator {
    static func shrinkNV12HalfOnCPU(
        from source: CVReadOnlyPixelBuffer, sourceSize: VideoSize,
        to destination: borrowing CVMutablePixelBuffer, targetSize: VideoSize
    ) -> Bool {
        source.withUnsafeBuffer { src in
            guard CVPixelBufferGetPixelFormatType(src) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                CVPixelBufferGetPlaneCount(src) == 2,
                CVPixelBufferGetWidthOfPlane(src, 0) == sourceSize.width,
                CVPixelBufferGetHeightOfPlane(src, 0) == sourceSize.height,
                sourceSize.width == targetSize.width * 2, sourceSize.height == targetSize.height * 2,
                targetSize.width % 16 == 0, targetSize.width > 0, targetSize.height > 0,
                (targetSize.width / 2) * 2 % 16 == 0, targetSize.height % 2 == 0,
                let siting = PixelConverter.chromaSitingOffset(of: src),
                siting.x == 0 || siting.x == 0.5,
                siting.y == 0 || siting.y == 0.5 || siting.y == -0.5
            else { return false }
            return destination.withUnsafeBuffer { dst in
                guard CVPixelBufferLockBaseAddress(src, .readOnly) == kCVReturnSuccess else { return false }
                defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
                guard CVPixelBufferLockBaseAddress(dst, []) == kCVReturnSuccess else { return false }
                defer { CVPixelBufferUnlockBaseAddress(dst, []) }
                guard let srcY = CVPixelBufferGetBaseAddressOfPlane(src, 0),
                    let dstY = CVPixelBufferGetBaseAddressOfPlane(dst, 0),
                    let srcUV = CVPixelBufferGetBaseAddressOfPlane(src, 1),
                    let dstUV = CVPixelBufferGetBaseAddressOfPlane(dst, 1)
                else { return false }
                let srcYRow = CVPixelBufferGetBytesPerRowOfPlane(src, 0)
                let dstYRow = CVPixelBufferGetBytesPerRowOfPlane(dst, 0)
                let srcUVRow = CVPixelBufferGetBytesPerRowOfPlane(src, 1)
                let dstUVRow = CVPixelBufferGetBytesPerRowOfPlane(dst, 1)
                let lowChromaBytes = targetSize.width
                let lowChromaHeight = targetSize.height / 2
                let srcChromaHeight = sourceSize.height / 2
                guard srcYRow >= sourceSize.width, dstYRow >= targetSize.width,
                    srcUVRow >= sourceSize.width, dstUVRow >= lowChromaBytes
                else { return false }

                Self.shrinkLumaHalf(
                    from: srcY, sourceRow: srcYRow, to: dstY, destinationRow: dstYRow,
                    width: targetSize.width, height: targetSize.height)
                Self.shrinkChromaHalf(
                    from: srcUV, sourceRow: srcUVRow, sourceHeight: srcChromaHeight,
                    to: dstUV, destinationRow: dstUVRow,
                    rowBytes: lowChromaBytes, height: lowChromaHeight, siting: siting)
                CVPixelBufferFillExtendedPixels(dst)
                PixelConverter.attach709(to: dst)
                return true
            }
        }
    }

    @inline(__always)
    private static func urhadd(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> SIMD16<UInt8> {
        (a | b) &- ((a ^ b) &>> 1)
    }

    @inline(__always)
    private static func uhadd(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>) -> SIMD16<UInt8> {
        (a & b) &+ ((a ^ b) &>> 1)
    }

    /// (3*a + 4*b + c) / 8 without widening, matching the +0.25 texel shift of left/top siting.
    @inline(__always)
    private static func weighted341(_ a: SIMD16<UInt8>, _ b: SIMD16<UInt8>, _ c: SIMD16<UInt8>) -> SIMD16<UInt8> {
        uhadd(b, urhadd(a, urhadd(a, c)))
    }

    private static func shrinkLumaRows(
        from srcBase: UnsafeRawPointer, sourceRow: Int, to dstBase: UnsafeMutableRawPointer, destinationRow: Int,
        width: Int, startY: Int, endY: Int
    ) {
        for y in startY..<endY {
            let r0 = srcBase.advanced(by: (y * 2) * sourceRow)
            let r1 = srcBase.advanced(by: (y * 2 + 1) * sourceRow)
            let out = dstBase.advanced(by: y * destinationRow)
            var x = 0
            while x < width {
                let sx = x * 2
                let v0 = urhadd(
                    r0.loadUnaligned(fromByteOffset: sx, as: SIMD16<UInt8>.self),
                    r1.loadUnaligned(fromByteOffset: sx, as: SIMD16<UInt8>.self))
                let v1 = urhadd(
                    r0.loadUnaligned(fromByteOffset: sx + 16, as: SIMD16<UInt8>.self),
                    r1.loadUnaligned(fromByteOffset: sx + 16, as: SIMD16<UInt8>.self))
                let even = SIMD16<UInt8>(lowHalf: v0.evenHalf, highHalf: v1.evenHalf)
                let odd = SIMD16<UInt8>(lowHalf: v0.oddHalf, highHalf: v1.oddHalf)
                out.storeBytes(of: uhadd(even, odd), toByteOffset: x, as: SIMD16<UInt8>.self)
                x += 16
            }
        }
    }

    private static func shrinkLumaHalf(
        from src: UnsafeRawPointer, sourceRow: Int, to dst: UnsafeMutableRawPointer, destinationRow: Int,
        width: Int, height: Int
    ) {
        let srcAddr = Int(bitPattern: src)
        let dstAddr = Int(bitPattern: dst)
        let strips = width * height >= 1_000_000 ? 4 : 1
        let work: @Sendable (Int) -> Void = { strip in
            let startY = strip * height / strips
            let endY = (strip + 1) * height / strips
            guard endY > startY,
                let srcBase = UnsafeRawPointer(bitPattern: srcAddr),
                let dstBase = UnsafeMutableRawPointer(bitPattern: dstAddr)
            else { return }
            Self.shrinkLumaRows(
                from: srcBase, sourceRow: sourceRow, to: dstBase, destinationRow: destinationRow,
                width: width, startY: startY, endY: endY)
        }
        if strips > 1 {
            DispatchQueue.concurrentPerform(iterations: strips, execute: work)
        } else {
            work(0)
        }
    }

    private static func shrinkChromaRows(
        from srcBase: UnsafeRawPointer, sourceRow: Int, sourceHeight: Int,
        to dstBase: UnsafeMutableRawPointer, destinationRow: Int,
        rowBytes: Int, startY: Int, endY: Int, siting: SIMD2<Float>
    ) {
        let shiftRight = siting.x > 0
        let shiftDown = siting.y > 0
        let shiftUp = siting.y < 0
        for y in startY..<endY {
            let y0 = y * 2
            let y1 = y0 + 1
            let r0 = srcBase.advanced(by: y0 * sourceRow)
            let r1 = srcBase.advanced(by: y1 * sourceRow)
            let rExtra: UnsafeRawPointer?
            if shiftDown {
                rExtra = srcBase.advanced(by: min(y0 + 2, sourceHeight - 1) * sourceRow)
            } else if shiftUp {
                rExtra = srcBase.advanced(by: max(y0 - 1, 0) * sourceRow)
            } else {
                rExtra = nil
            }
            let out = dstBase.advanced(by: y * destinationRow)
            @inline(__always)
            func vertical(_ byteOffset: Int) -> SIMD16<UInt8> {
                let a = r0.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                let b = r1.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                guard let rExtra else { return urhadd(a, b) }
                let extra = rExtra.loadUnaligned(fromByteOffset: byteOffset, as: SIMD16<UInt8>.self)
                return shiftDown ? weighted341(a, b, extra) : weighted341(b, a, extra)
            }
            @inline(__always)
            func verticalPair(_ byteOffset: Int) -> UInt16 {
                let a = r0.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                let b = r1.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                let result: SIMD2<UInt8>
                if let rExtra {
                    let extra = rExtra.loadUnaligned(fromByteOffset: byteOffset, as: SIMD2<UInt8>.self)
                    let p0 = shiftDown ? a : b
                    let p1 = shiftDown ? b : a
                    let avg02 = (p0 | extra) &- ((p0 ^ extra) &>> 1)
                    let avg0 = (p0 | avg02) &- ((p0 ^ avg02) &>> 1)
                    result = (p1 & avg0) &+ ((p1 ^ avg0) &>> 1)
                } else {
                    result = (a | b) &- ((a ^ b) &>> 1)
                }
                return unsafeBitCast(result, to: UInt16.self)
            }
            var x = 0
            while x < rowBytes {
                let sx = x * 2
                let u0 = unsafeBitCast(vertical(sx), to: SIMD8<UInt16>.self)
                let u1 = unsafeBitCast(vertical(sx + 16), to: SIMD8<UInt16>.self)
                let p0Pairs = SIMD8<UInt16>(lowHalf: u0.evenHalf, highHalf: u1.evenHalf)
                let p1Pairs = SIMD8<UInt16>(lowHalf: u0.oddHalf, highHalf: u1.oddHalf)
                let p0 = unsafeBitCast(p0Pairs, to: SIMD16<UInt8>.self)
                let p1 = unsafeBitCast(p1Pairs, to: SIMD16<UInt8>.self)
                if !shiftRight {
                    out.storeBytes(of: uhadd(p0, p1), toByteOffset: x, as: SIMD16<UInt8>.self)
                } else {
                    let nextPair = x + 16 < rowBytes ? verticalPair(sx + 32) : p1Pairs[7]
                    let p2Pairs = SIMD8<UInt16>(
                        p0Pairs[1], p0Pairs[2], p0Pairs[3], p0Pairs[4],
                        p0Pairs[5], p0Pairs[6], p0Pairs[7], nextPair)
                    let p2 = unsafeBitCast(p2Pairs, to: SIMD16<UInt8>.self)
                    out.storeBytes(of: weighted341(p0, p1, p2), toByteOffset: x, as: SIMD16<UInt8>.self)
                }
                x += 16
            }
        }
    }

    private static func shrinkChromaHalf(
        from src: UnsafeRawPointer, sourceRow: Int, sourceHeight: Int,
        to dst: UnsafeMutableRawPointer, destinationRow: Int,
        rowBytes: Int, height: Int, siting: SIMD2<Float>
    ) {
        let srcAddr = Int(bitPattern: src)
        let dstAddr = Int(bitPattern: dst)
        let strips = rowBytes * height >= 500_000 ? 4 : 1
        let work: @Sendable (Int) -> Void = { strip in
            let startY = strip * height / strips
            let endY = (strip + 1) * height / strips
            guard endY > startY,
                let srcBase = UnsafeRawPointer(bitPattern: srcAddr),
                let dstBase = UnsafeMutableRawPointer(bitPattern: dstAddr)
            else { return }
            Self.shrinkChromaRows(
                from: srcBase, sourceRow: sourceRow, sourceHeight: sourceHeight,
                to: dstBase, destinationRow: destinationRow,
                rowBytes: rowBytes, startY: startY, endY: endY, siting: siting)
        }
        if strips > 1 {
            DispatchQueue.concurrentPerform(iterations: strips, execute: work)
        } else {
            work(0)
        }
    }
}
