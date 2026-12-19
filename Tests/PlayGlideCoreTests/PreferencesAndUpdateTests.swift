import Foundation
import Testing

@testable import PlayGlide

/// Settings decoding, window sizing, and update-check validation; no network access is performed.
struct PreferencesAndUpdateTests {
    @Test func semanticVersionOrdersPrereleasesAndRejectsInvalidTags() throws {
        let v151 = try #require(SemanticVersion(parsing: "v1.5.1"))
        let v160Beta1 = try #require(SemanticVersion(parsing: "1.6.0-beta.1"))
        let v160Beta2 = try #require(SemanticVersion(parsing: "1.6.0-beta.2"))
        let v160 = try #require(SemanticVersion(parsing: "v1.6.0"))
        #expect(v151 < v160Beta1 && v160Beta1 < v160Beta2 && v160Beta2 < v160)
        #expect(SemanticVersion(parsing: "invalid") == nil)
    }

    @Test func releaseParserSkipsPrereleasesAndSanitizesUntrustedURLs() throws {
        let current = try #require(SemanticVersion(parsing: "v1.5.1"))
        let stable = """
            {"tag_name":"v1.6.0","html_url":"https://github.com/eliosxie/PlayGlide/releases/tag/v1.6.0","draft":false,"prerelease":false}
            """
        let update = try #require(
            try ReleaseUpdateChecker.parseRelease(data: Data(stable.utf8), currentVersion: current))
        #expect(update.tagName == "v1.6.0")
        #expect(update.releaseURL.absoluteString == "https://github.com/eliosxie/PlayGlide/releases/tag/v1.6.0")

        let prerelease = #"{"tag_name":"v1.7.0-beta.1","draft":false,"prerelease":true}"#
        #expect(try ReleaseUpdateChecker.parseRelease(data: Data(prerelease.utf8), currentVersion: current) == nil)
        let same = #"{"tag_name":"v1.5.1","draft":false,"prerelease":false}"#
        #expect(try ReleaseUpdateChecker.parseRelease(data: Data(same.utf8), currentVersion: current) == nil)
        let untrusted =
            #"{"tag_name":"v1.6.1","html_url":"https://evil.example.com/download","draft":false,"prerelease":false}"#
        let sanitized = try #require(
            try ReleaseUpdateChecker.parseRelease(data: Data(untrusted.utf8), currentVersion: current))
        #expect(sanitized.releaseURL == ReleaseUpdateChecker.releasesPageURL)

        let now = Date()
        #expect(ReleaseUpdateChecker.shouldRunAutomaticCheck(lastCheckedAt: nil, now: now))
        #expect(!ReleaseUpdateChecker.shouldRunAutomaticCheck(lastCheckedAt: now.addingTimeInterval(-3600), now: now))
        #expect(
            ReleaseUpdateChecker.shouldRunAutomaticCheck(lastCheckedAt: now.addingTimeInterval(-25 * 3600), now: now))
    }

    @Test func releaseURLValidationRejectsPathTraversalAndForeignHosts() {
        let base = "https://github.com/eliosxie/PlayGlide/releases"
        #expect(ReleaseUpdateChecker.validatedReleaseURL(base) != nil)
        #expect(ReleaseUpdateChecker.validatedReleaseURL("\(base)/tag/v1.7.0") != nil)
        #expect(ReleaseUpdateChecker.validatedReleaseURL("\(base)/../evil") == nil)
        #expect(ReleaseUpdateChecker.validatedReleaseURL("\(base)/%2e%2e/evil") == nil)
        #expect(ReleaseUpdateChecker.validatedReleaseURL("\(base)-evil/tag/v1.7.0") == nil)
        #expect(
            ReleaseUpdateChecker.validatedReleaseURL("https://user@github.com/eliosxie/PlayGlide/releases/tag/v1.7.0")
                == nil)
        #expect(
            ReleaseUpdateChecker.validatedReleaseURL("http://github.com/eliosxie/PlayGlide/releases/tag/v1.7.0") == nil)
    }

    @Test func appVersionInfoKeepsPrereleaseSemanticVersion() {
        let info = AppVersionInfo.from(infoDictionary: [
            "CFBundleShortVersionString": "1.7.0",
            AppVersionInfo.semanticVersionInfoKey: "1.7.0-beta.1",
            "CFBundleVersion": "42",
        ])
        #expect(info.marketingVersion == "1.7.0")
        #expect(info.semanticVersion == SemanticVersion(parsing: "1.7.0-beta.1"))
        #expect(info.displayLabel.contains("v1.7.0-beta.1"))
    }

    @Test func sessionPreferencesFallBackPerFieldOnUnknownValues() throws {
        let json = """
            {
              "deviceID": "elgato-4kx",
              "formatID": "fmt-4k60",
              "colorMode": "future_dolby_vision",
              "audioEnabled": true,
              "interpolation": "future_8x",
              "upscaling": "metalFXSpatial",
              "fastPanGuardEnabled": "not-a-bool",
              "audioControls": {"volume": 0.42, "muted": true, "offsetMilliseconds": 25}
            }
            """
        let decoded = try JSONDecoder().decode(SessionPreferences.self, from: Data(json.utf8))
        #expect(decoded.deviceID == "elgato-4kx")
        #expect(decoded.preferredFormatByDeviceID["elgato-4kx"] == "fmt-4k60")
        #expect(decoded.audioEnabled)
        #expect(decoded.upscaling == .metalFXSpatial)
        #expect(abs(decoded.audioControls.volume - 0.42) < 1e-5)
        #expect(decoded.audioControls.muted)
        #expect(decoded.audioControls.offsetMilliseconds == 25)
        #expect(decoded.colorMode == .sdrRec709)
        #expect(decoded.interpolation == .double)
        #expect(!decoded.fastPanGuardEnabled)
    }

    @Test func windowCaptureSizingClampsToEvenMinimumDimensions() {
        let tiny = WindowCaptureSizing.target(
            preview: VideoSize(width: 20, height: 20), native: VideoSize(width: 10, height: 12),
            fallback: InputPreset.hd1080.size, preserveNativePixels: true)
        #expect(tiny.width >= 64 && tiny.height >= 64)
        #expect(tiny.width.isMultiple(of: 2) && tiny.height.isMultiple(of: 2))
    }

    @Test func m8aPoliciesPreferencesAndHotReconfigureSemantics() throws {
        // RCAS clamping & env override precedence.
        #expect(RCASSharpnessPolicy.clamped(-0.5) == 0)
        #expect(RCASSharpnessPolicy.clamped(1.5) == 1)
        #expect(RCASSharpnessPolicy.clamped(.nan) == 0)
        #expect(RCASSharpnessPolicy.clamped(.infinity) == 0)
        #expect(RCASSharpnessPolicy.clamped(0.35) == 0.35)

        var draft = SessionDraft()
        draft.rcasSharpness = 0.5
        draft.allowSixtyToOneTwenty = true
        #expect(RCASSharpnessPolicy.effectiveStrength(for: draft, envOverride: 0) == 0)
        #expect(RCASSharpnessPolicy.effectiveStrength(for: draft, envOverride: nil) == 0.5)
        draft.rcasSharpness = 0
        #expect(RCASSharpnessPolicy.effectiveStrength(for: draft, envOverride: 0.4) == 0.4)

        // 60->120 env override precedence.
        #expect(!SixtyToOneTwentyPolicy.isEnabled(for: draft, envOverride: false))
        #expect(SixtyToOneTwentyPolicy.isEnabled(for: draft, envOverride: nil))
        draft.allowSixtyToOneTwenty = false
        #expect(SixtyToOneTwentyPolicy.isEnabled(for: draft, envOverride: true))

        // HDR10 PQ RCAS textGuard switch defaults ON and disables strictly on "0".
        #expect(RCASSharpnessPolicy.hdrTextGuardIsEnabled(envValue: nil))
        #expect(RCASSharpnessPolicy.hdrTextGuardIsEnabled(envValue: ""))
        #expect(RCASSharpnessPolicy.hdrTextGuardIsEnabled(envValue: "1"))
        #expect(!RCASSharpnessPolicy.hdrTextGuardIsEnabled(envValue: "0"))
        #expect(!RCASSharpnessPolicy.hdrTextGuardIsEnabled(envValue: " 0 "))

        // RCAS changes must NEVER trigger FrameProcessor reconfigure or flag stale config;
        // 60->120 changes DO flag relevant change and support live hot-reconfigure.
        let base = SessionDraft()
        var rcasOnly = base
        rcasOnly.rcasSharpness = 0.75
        #expect(!base.hasRelevantChanges(comparedTo: rcasOnly))
        #expect(!base.canHotReconfigure(to: rcasOnly, enabled: true))

        var sixtyChanged = base
        sixtyChanged.allowSixtyToOneTwenty = true
        #expect(base.hasRelevantChanges(comparedTo: sixtyChanged))
        #expect(base.canHotReconfigure(to: sixtyChanged, enabled: true))

        // SessionPreferences round-trip & resilient legacy fallback.
        var savedDraft = SessionDraft()
        savedDraft.rcasSharpness = 0.65
        savedDraft.allowSixtyToOneTwenty = true
        let encoded = try JSONEncoder().encode(
            SessionPreferences(draft: savedDraft, audioControls: AudioPlaybackControls()))
        let roundTripped = try JSONDecoder().decode(SessionPreferences.self, from: encoded)
        #expect(abs(roundTripped.rcasSharpness - 0.65) < 1e-6)
        #expect(roundTripped.allowSixtyToOneTwenty)

        let legacyJSON = #"{"rcasSharpness":"bad","allowSixtyToOneTwenty":"bad"}"#
        let fallback = try JSONDecoder().decode(SessionPreferences.self, from: Data(legacyJSON.utf8))
        #expect(fallback.rcasSharpness == 0)
        #expect(!fallback.allowSixtyToOneTwenty)

        // Consumer 4x mode is gated cleanly by highRefreshPacing.
        #expect(
            InterpolationStrategy.availableModes(
                developmentTools: false, allow120Hz: true, highRefreshPacing: false) == [.off, .double, .triple])
        #expect(
            InterpolationStrategy.availableModes(
                developmentTools: false, allow120Hz: true, highRefreshPacing: true)
                == [.off, .double, .triple, .quadruple])
        #expect(
            InterpolationStrategy.availableModes(
                developmentTools: false, allow120Hz: false, highRefreshPacing: true) == [.off, .double])
    }
}
