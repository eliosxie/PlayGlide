import Foundation
import Metal
import Synchronization

/// Loads a precompiled `default.metallib` when bundled and enabled (`PLAYGLIDE_PRECOMPILED_METALLIB=0` forces
/// runtime MSL source compilation for A/B comparison), validating that every required shader entry point is present
/// before falling back cleanly to the bundled `.metal` shader resource.
enum MetalLibraryLoader {
    static let precompiledMetallibEnabled =
        ProcessInfo.processInfo.environment["PLAYGLIDE_PRECOMPILED_METALLIB"] != "0"

    private final class LibraryBox: @unchecked Sendable {
        let library: any MTLLibrary
        init(_ library: any MTLLibrary) { self.library = library }
    }

    private static let cachedDefaultLibraries = Mutex<[UInt64: LibraryBox]>([:])
    #if DEBUG || PLAYGLIDE_DEVELOPMENT
        static let testMetallibOverrideURL = Mutex<URL?>(nil)
    #endif

    static func loadLibrary(
        device: any MTLDevice,
        requiredFunctions: [String],
        shaderFile: String,
        fallbackSource: String? = nil,
        usePrecompiled: Bool = precompiledMetallibEnabled,
        bundle: Bundle = .main,
        metallibURL: URL? = nil
    ) throws -> (library: any MTLLibrary, precompiled: Bool) {
        if usePrecompiled,
            let library = resolvePrecompiledLibrary(device: device, bundle: bundle, metallibURL: metallibURL),
            hasRequiredFunctions(library, names: requiredFunctions)
        {
            return (library, true)
        }
        let source = try fallbackSource ?? loadShaderSource(named: shaderFile, bundle: bundle)
        return (try device.makeLibrary(source: source, options: nil), false)
    }

    static func loadShaderSource(named fileName: String, bundle: Bundle = .main) throws -> String {
        var onceIncluded: Set<String> = []
        return try loadExpandedSource(
            named: fileName, activeStack: [], onceIncluded: &onceIncluded
        ) { target in
            let url = try resolveShaderFileURL(named: target, bundle: bundle)
            return try String(contentsOf: url, encoding: .utf8)
        }
    }

    /// Expands local `#include "..."` directives recursively for `MTLDevice.makeLibrary(source:options:)`,
    /// which lacks a header search-path option on `MTLCompileOptions`. Honors `#pragma once` and rejects cycles.
    static func expandShaderIncludes(
        in source: String,
        fileName: String,
        resolve: (String) throws -> String
    ) throws -> String {
        var onceIncluded: Set<String> = []
        return try expandLines(
            of: source, fileName: fileName, activeStack: [fileName],
            onceIncluded: &onceIncluded, resolve: resolve)
    }

    private static func loadExpandedSource(
        named fileName: String,
        activeStack: [String],
        onceIncluded: inout Set<String>,
        resolve: (String) throws -> String
    ) throws -> String {
        if onceIncluded.contains(fileName) {
            return ""
        }
        guard activeStack.count < 16, !activeStack.contains(fileName) else {
            throw PipelineError(
                AppText(
                    "Metal 着色器头文件循环引用：\(fileName)",
                    "Circular Metal shader include detected: \(fileName)"))
        }
        let raw = try resolve(fileName)
        return try expandLines(
            of: raw, fileName: fileName, activeStack: activeStack + [fileName],
            onceIncluded: &onceIncluded, resolve: resolve)
    }

    private static func expandLines(
        of source: String,
        fileName: String,
        activeStack: [String],
        onceIncluded: inout Set<String>,
        resolve: (String) throws -> String
    ) throws -> String {
        var output: [String] = []
        let lines = source.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        output.reserveCapacity(lines.count)
        for rawLine in lines {
            let line = String(rawLine)
            let trimmed = line.drop(while: { $0 == " " || $0 == "\t" })
            if trimmed == "#pragma once" || trimmed.hasPrefix("#pragma once ") || trimmed.hasPrefix("#pragma once\t")
                || trimmed.hasPrefix("#pragma once//")
            {
                onceIncluded.insert(fileName)
                continue
            }
            if let includeName = parseLocalInclude(trimmed) {
                let expanded = try loadExpandedSource(
                    named: includeName, activeStack: activeStack,
                    onceIncluded: &onceIncluded, resolve: resolve)
                if !expanded.isEmpty {
                    output.append("// BEGIN INCLUDE: \(includeName)")
                    output.append(expanded)
                    output.append("// END INCLUDE: \(includeName)")
                }
                continue
            }
            output.append(line)
        }
        return output.joined(separator: "\n")
    }

    private static func parseLocalInclude(_ trimmedLine: Substring) -> String? {
        guard trimmedLine.hasPrefix("#include") else { return nil }
        let rest = trimmedLine.dropFirst("#include".count).drop(while: { $0 == " " || $0 == "\t" })
        guard rest.first == "\"" else { return nil }
        let afterOpen = rest.dropFirst()
        guard let closeIndex = afterOpen.firstIndex(of: "\"") else { return nil }
        let name = String(afterOpen[..<closeIndex])
        return name.isEmpty ? nil : name
    }

    private static func resolveShaderFileURL(named fileName: String, bundle: Bundle) throws -> URL {
        let fileURL = URL(fileURLWithPath: fileName)
        let stem = fileURL.deletingPathExtension().lastPathComponent
        let ext = fileURL.pathExtension.isEmpty ? "metal" : fileURL.pathExtension

        func find(in candidate: Bundle) -> URL? {
            if let nested = candidate.url(forResource: stem, withExtension: ext, subdirectory: "Shaders") {
                return nested
            }
            return candidate.url(forResource: stem, withExtension: ext)
        }

        if let found = find(in: bundle) { return found }
        #if SWIFT_PACKAGE
            if let found = find(in: Bundle.module) { return found }
        #endif
        for loadedBundle in Bundle.allBundles {
            if let found = find(in: loadedBundle) { return found }
        }
        #if DEBUG || PLAYGLIDE_DEVELOPMENT
            let devURL = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("Shaders")
                .appendingPathComponent("\(stem).\(ext)")
            if FileManager.default.fileExists(atPath: devURL.path) {
                return devURL
            }
        #endif
        throw PipelineError(
            AppText("缺少 Metal 着色器资源：\(fileName)", "Missing Metal shader resource: \(fileName)"))
    }

    private static func resolvePrecompiledLibrary(
        device: any MTLDevice, bundle: Bundle, metallibURL: URL?
    ) -> (any MTLLibrary)? {
        if let metallibURL {
            return try? device.makeLibrary(URL: metallibURL)
        }
        #if DEBUG || PLAYGLIDE_DEVELOPMENT
            if let overrideURL = testMetallibOverrideURL.withLock({ $0 }) {
                return try? device.makeLibrary(URL: overrideURL)
            }
        #endif
        if bundle === Bundle.main,
            let cached = cachedDefaultLibraries.withLock({ $0[device.registryID] })
        {
            return cached.library
        }
        let candidate: (any MTLLibrary)?
        if let url = bundle.url(forResource: "default", withExtension: "metallib"),
            let loaded = try? device.makeLibrary(URL: url)
        {
            candidate = loaded
        } else if let loaded = try? device.makeDefaultLibrary(bundle: bundle) {
            candidate = loaded
        } else {
            candidate = nil
        }
        if let candidate, bundle === Bundle.main {
            let box = LibraryBox(candidate)
            cachedDefaultLibraries.withLock { $0[device.registryID] = box }
        }
        return candidate
    }

    private static func hasRequiredFunctions(_ library: any MTLLibrary, names: [String]) -> Bool {
        let available = Set(library.functionNames)
        return names.allSatisfy { available.contains($0) }
    }
}
