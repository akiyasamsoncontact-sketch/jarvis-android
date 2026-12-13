package com.codotype.jarvis.wakeword

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Wake-word detector for "jeeves".
 *
 * Pure Kotlin — no Android APIs — so the scoring logic can be unit-tested on the JVM.
 * Audio is mono 16-bit PCM at 16 kHz, the same format [com.codotype.jarvis.audio.AudioRecorder] produces.
 *
 * How it works
 * -------------
 *   1. Audio is framed (25 ms Hann window, 10 ms hop) into log-mel energies (25 bins).
 *   2. [enroll] reduces each utterance to a fixed-length template (60 frames ≈ 0.6 s;
 *      shorter audio is padded by repeating the last frame, longer audio takes the
 *      centre frames), per-bin z-normalised across time.
 *   3. [detect] appends audio to a rolling buffer, normalises the last template-length
 *      window the same way, and scores it against every enrolled template as the mean
 *      absolute per-sample difference. A score below [threshold] ⇒ "jeeves".
 *
 * The threshold is empirical: enrol a few of your own "jeeves" recordings, then tune
 * [threshold] so your samples score below it and background noise scores above it.
 *
 * Example training (called from the UI after recording 1-2 s of "jeeves"):
 *   detector.enroll(samples)   // repeat for several utterances
 *
 * [WakeWordEngine] owns the microphone and calls [detect] on every captured chunk.
 */
class WakeWordDetector internal constructor(
    private val sampleRate: Int = SAMPLE_RATE,
    private val frameMs: Int = 25,
    private val hopMs: Int = 10,
    val nMels: Int = 25,
    private val nFft: Int = 512,
    private val lowFreq: Float = 40f,
    private val highFreq: Float = 7600f,
    val templateFrames: Int = 60,
    threshold: Float = DEFAULT_THRESHOLD
) {
    companion object {
        const val SAMPLE_RATE = 16_000
        const val DEFAULT_THRESHOLD: Float = 0.5f
    }

    val threshold: Float = threshold

    /** Enrolled templates, row-major FloatArrays of size templateFrames * nMels. */
    private val templates = mutableListOf<FloatArray>()

    /** Last time a wake word was detected (epoch ms), for cooldown gating. */
    private var lastDetectMs: Long = 0L
    var cooldownMs: Long = 1_500

    private val frameSize = (sampleRate * frameMs / 1000).coerceAtLeast(1)
    private val hop = (sampleRate * hopMs / 1000).coerceAtLeast(1)
    private val hann = FloatArray(frameSize) { i -> 0.5f - 0.5f * cos(2f * PI.toFloat() * i.toFloat() / max(frameSize - 1, 1)) }
    private val filters = buildMelFilterbank()

    /** Ring buffer of captured audio; [detect] scores the end of it. */
    private val ring = FloatArray(sampleRate * 2)
    private var ringSize = 0
    private var ringStart = 0

    /** Templates enrolled so far. */
    val templatesList: List<FloatArray> get() = templates

    /** Replace all templates (used to restore persisted training). */
    fun replaceTemplates(list: List<FloatArray>) {
        templates.clear()
        templates.addAll(list)
    }

    val isTrained: Boolean get() = templates.isNotEmpty()

    /** Enrol an utterance as a new "jeeves" template. Returns false on unusable audio. */
    fun enroll(samples: FloatArray, sampleRate: Int = SAMPLE_RATE): Boolean {
        val frs = frames(samples, sampleRate)
        if (frs.isEmpty()) return false
        val fixed = if (frs.size >= templateFrames) {
            val from = (frs.size - templateFrames) / 2
            frs.subList(from, from + templateFrames)
        } else {
            val padded = frs.toMutableList()
            while (padded.size < templateFrames) padded.add(padded.last())
            padded
        }
        templates += normalize(fixed)
        return true
    }

    /**
     * Feed captured audio and return true when "jeeves" is detected.
     * Call once per capture chunk (e.g. every 100-250 ms).
     */
    fun detect(samples: FloatArray, sampleRate: Int = SAMPLE_RATE): Boolean {
        push(samples)
        val needed = frameSize + (templateFrames - 1) * hop
        if (ringSize < needed) return false
        val start = ringSize - needed
        val window = FloatArray(needed) { i -> ring[(ringStart + start + i) % ring.size] }
        val frs = mutableListOf<FloatArray>()
        var s = 0
        while (s + frameSize <= needed) {
            frs += logMel(window.sliceArray(s until s + frameSize))
            s += hop
        }
        if (frs.size < templateFrames) return false
        val query = normalize(frs.takeLast(templateFrames))

        var best = Float.MAX_VALUE
        for (t in templates) {
            var d = 0f
            for (i in query.indices) d += abs(query[i] - t[i])
            best = min(best, d / query.size)
        }

        val hit = best < threshold
        if (hit) {
            val now = System.currentTimeMillis()
            if (now - lastDetectMs < cooldownMs) return false
            lastDetectMs = now
        }
        return hit
    }

    /** Clear audio buffer and cooldown; useful in tests. */
    fun reset() {
        ringSize = 0
        ringStart = 0
        lastDetectMs = 0
    }

    // ---- internals ----------------------------------------------------------

    private fun push(samples: FloatArray) {
        val cap = ring.size
        for (s in samples) {
            ring[(ringStart + ringSize) % cap] = s
            if (ringSize == cap) ringStart = (ringStart + 1) % cap else ringSize++
        }
    }

    private fun frames(samples: FloatArray, sampleRate: Int): List<FloatArray> {
        val fs = (sampleRate * frameMs / 1000).coerceAtLeast(1)
        val hp = (sampleRate * hopMs / 1000).coerceAtLeast(1)
        val out = mutableListOf<FloatArray>()
        var s = 0
        while (s + fs <= samples.size) {
            val frame = FloatArray(fs) { i -> samples[s + i] * hann[i % hann.size] }
            out += logMel(powerSpectrum(frame))
            s += hp
        }
        return out
    }

    /** Hann-windowed power spectrum of one frame, zero-padded to nFft. */
    private fun powerSpectrum(frame: FloatArray): FloatArray {
        val n = nFft
        val re = FloatArray(n)
        val im = FloatArray(n)
        for (i in frame.indices) re[i] = frame[i]

        // bit-reversal permutation
        var j = 0
        for (i in 1 until n) {
            var bit = n ushr 1
            while (j >= bit) {
                j -= bit
                bit = bit ushr 1
            }
            j += bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }

        var len = 2
        while (len <= n) {
            val half = len / 2
            val ang = -2.0 * PI / len.toDouble()
            val wlenRe = cos(ang).toFloat()
            val wlenIm = sin(ang).toFloat()
            var i = 0
            while (i < n) {
                var wRe = 1f
                var wIm = 0f
                var k = i
                while (k < i + half) {
                    val uRe = re[k]
                    val uIm = im[k]
                    val vRe = re[k + half] * wRe - im[k + half] * wIm
                    val vIm = re[k + half] * wIm + im[k + half] * wRe
                    re[k] = uRe + vRe
                    im[k] = uIm + vIm
                    re[k + half] = uRe - vRe
                    im[k + half] = uIm - vIm
                    val nwRe = wRe * wlenRe - wIm * wlenIm
                    wIm = wRe * wlenIm + wIm * wlenRe
                    wRe = nwRe
                    k += 1
                }
                i += len
            }
            len *= 2
        }

        val bins = n / 2 + 1
        val power = FloatArray(bins)
        for (k in 0 until bins) power[k] = re[k] * re[k] + im[k] * im[k]
        return power
    }

    private fun buildMelFilterbank(): Array<FloatArray> {
        val nFreqs = nFft / 2 + 1
        val fftFreqs = FloatArray(nFreqs) { k -> k * sampleRate.toFloat() / nFft }
        fun hzToMel(f: Float) = (2595.0 * Math.log10(1.0 + f.toDouble() / 700.0)).toFloat()
        fun melToHz(m: Float) = (700.0 * (Math.pow(10.0, m.toDouble() / 2595.0) - 1.0)).toFloat()
        val melLow = hzToMel(lowFreq)
        val melHigh = hzToMel(highFreq)
        val points = FloatArray(nMels + 2) { i ->
            melToHz(melLow + (melHigh - melLow) * i.toFloat() / (nMels + 1))
        }
        return Array(nMels) { m ->
            val fMinus = points[m]
            val fM = points[m + 1]
            val fPlus = points[m + 2]
            FloatArray(nFreqs) { k ->
                val f = fftFreqs[k]
                when {
                    f >= fMinus && f < fM -> (f - fMinus) / (fM - fMinus)
                    f >= fM && f <= fPlus -> (fPlus - f) / (fPlus - fM)
                    else -> 0f
                }
            }
        }
    }

    private fun logMel(frame: FloatArray): FloatArray {
        val spectrum = powerSpectrum(frame)
        return FloatArray(nMels) { m ->
            var e = 0f
            val w = filters[m]
            for (k in spectrum.indices) e += spectrum[k] * w[k]
            Math.log(max(e.toDouble(), 1e-7)).toFloat()
        }
    }

    /** Per-bin z-normalise a frame sequence, flattened row-major. */
    private fun normalize(frames: List<FloatArray>): FloatArray {
        val t = frames.size
        val b = nMels
        val means = FloatArray(b)
        val stds = FloatArray(b)
        for (j in 0 until b) {
            var s = 0f
            for (i in 0 until t) s += frames[i][j]
            means[j] = s / t
        }
        for (j in 0 until b) {
            var s = 0f
            for (i in 0 until t) {
                val d = frames[i][j] - means[j]
                s += d * d
            }
            stds[j] = sqrt(s / t)
        }
        val out = FloatArray(t * b)
        for (i in 0 until t) {
            for (j in 0 until b) {
                out[i * b + j] = (frames[i][j] - means[j]) / (stds[j] + 1e-5f)
            }
        }
        return out
    }
}
