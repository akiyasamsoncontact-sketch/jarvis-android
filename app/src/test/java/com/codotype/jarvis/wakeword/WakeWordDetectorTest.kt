package com.codotype.jarvis.wakeword

import kotlin.math.PI
import kotlin.math.sin
import org.junit.Test
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue

class WakeWordDetectorTest {

    /** Synthetic voice-like "jeeves": harmonics of a random fundamental with an envelope. */
    private fun phrase(durationMs: Int, seed: Long, sampleRate: Int = WakeWordDetector.SAMPLE_RATE): FloatArray {
        val rnd = java.util.Random(seed)
        val n = sampleRate * durationMs / 1000
        val f0 = 110f + rnd.nextFloat() * 60f
        return FloatArray(n) { i ->
            val t = i / sampleRate.toFloat()
            val env = when {
                i < n * 0.1f -> i / (n * 0.1f)
                i > n * 0.8f -> (n - i) / (n * 0.2f)
                else -> 1f
            }
            var s = 0f
            for (h in 1..6) s += sin(2.0 * PI * f0.toDouble() * h * t.toDouble() + rnd.nextDouble()).toFloat() / h
            env * s * 0.5f
        }
    }

    private fun tone(durationMs: Int, freq: Float, sampleRate: Int = WakeWordDetector.SAMPLE_RATE): FloatArray {
        val n = sampleRate * durationMs / 1000
        return FloatArray(n) { i -> sin(2.0 * PI * freq.toDouble() * i / sampleRate).toFloat() * 0.5f }
    }

    @Test
    fun `enrolled phrase is detected when spoken again`() {
        val detector = WakeWordDetector()
        val jeeves = phrase(700, 1)
        assertTrue(detector.enroll(jeeves))
        assertTrue(detector.isTrained)
        assertTrue(detector.detect(jeeves))
    }

    @Test
    fun `unrelated audio is not detected`() {
        val detector = WakeWordDetector()
        detector.enroll(phrase(700, 1))
        assertFalse(detector.detect(tone(700, 300f)))
        assertFalse(detector.detect(tone(700, 900f)))
    }

    @Test
    fun `empty audio is safe`() {
        val detector = WakeWordDetector()
        detector.enroll(phrase(700, 1))
        assertFalse(detector.detect(FloatArray(0)))
    }

    @Test
    fun `untrained detector never fires`() {
        val detector = WakeWordDetector()
        assertFalse(detector.isTrained)
        assertFalse(detector.detect(phrase(700, 2)))
    }
}
