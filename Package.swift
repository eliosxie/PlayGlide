// swift-tools-version: 6.0
// Public, hardware-independent core unit tests for CI (`swift test`).
// The shipping app is still built from `PlayGlide.xcodeproj` (generated from `project.yml`).
import PackageDescription

let package = Package(
    name: "PlayGlide",
    defaultLocalization: "en",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(
            name: "PlayGlide",
            path: "src/PlayGlide",
            resources: [.process("Resources"), .copy("Shaders")]
        ),
        .testTarget(name: "PlayGlideCoreTests", dependencies: ["PlayGlide"], path: "Tests/PlayGlideCoreTests"),
    ]
)
