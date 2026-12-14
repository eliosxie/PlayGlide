import Foundation
import Testing

@testable import PlayGlide

/// Runtime shader `#include` expansion; text-only, so no Metal device is needed.
struct ShaderIncludeLoaderTests {
    private static let shaderDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("src/PlayGlide/Shaders")

    @Test func pragmaOnceHeadersAreExpandedExactlyOnce() throws {
        let files = [
            "A.h": "#pragma once\nint a;",
            "B.h": "#pragma once\n#include \"A.h\"\nint b;",
        ]
        let expanded = try MetalLibraryLoader.expandShaderIncludes(
            in: "#include \"A.h\"\n#include \"B.h\"\n#include <metal_stdlib>\nkernel", fileName: "Main.metal"
        ) { name in
            try #require(files[name])
        }
        #expect(expanded.components(separatedBy: "int a;").count == 2)
        #expect(expanded.contains("int b;"))
        #expect(expanded.contains("#include <metal_stdlib>"))
        #expect(!expanded.contains("#pragma once"))
    }

    @Test func circularIncludesAreRejected() {
        let files = ["A.h": "#include \"B.h\"", "B.h": "#include \"A.h\""]
        #expect(throws: (any Error).self) {
            _ = try MetalLibraryLoader.expandShaderIncludes(in: "#include \"A.h\"", fileName: "Main.metal") { name in
                try #require(files[name])
            }
        }
    }

    @Test(arguments: ["HybridShaders.metal", "PreviewShaders.metal", "FlowShaders.metal"])
    func shippedShadersExpandWithoutUnresolvedLocalIncludes(_ fileName: String) throws {
        let directory = Self.shaderDirectory
        let source = try String(contentsOf: directory.appendingPathComponent(fileName), encoding: .utf8)
        let expanded = try MetalLibraryLoader.expandShaderIncludes(in: source, fileName: fileName) { name in
            try String(contentsOf: directory.appendingPathComponent(name), encoding: .utf8)
        }
        let unresolved = expanded.split(whereSeparator: \.isNewline).filter {
            $0.trimmingCharacters(in: .whitespaces).hasPrefix("#include \"")
        }
        #expect(unresolved.isEmpty)
        #expect(expanded.contains("kernel void"))
    }
}
