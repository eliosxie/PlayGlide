import Testing

@testable import PlayGlide

struct MotionWaitTests {
    @Test(arguments: [0.0, 0.001])
    func timeoutSurvivesWorkerCompletion(budget: Double) async {
        let gate = AsyncStream<Void>.makeStream()
        let handle = HybridInterpolator.MotionEstimationHandle { _ in
            for await _ in gate.stream {}
        }
        let snapshot = await handle.wait(budget: budget)
        gate.continuation.finish()
        _ = await handle.value

        // Both snapshots have no field, but only the first wait ran out of budget.
        #expect(handle.isFinished)
        #expect(snapshot.timedOut)
        #expect(snapshot.fields == nil)
        let completed = await handle.wait(budget: budget)
        #expect(!completed.timedOut)
        #expect(completed.fields == nil)
    }
}
