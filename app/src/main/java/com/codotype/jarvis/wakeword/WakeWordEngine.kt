package com.codotype.jarvis.wakeword

import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Owns the microphone and runs [WakeWordDetector] continuously on the captured audio.
 *
 * When [detector][WakeWordDetector.isTrained] and [enable] has been called, [onWake]
 * fires (on the main thread) whenever "jeeves" is heard.
 *
 * The engine is opt-in: it only holds the microphone while enabled, and it releases it
 * as soon as [disable] is called so manual tap-to-transcribe keeps working.
 */
class WakeWordEngine(
    private val context: Context,
    threshold: Float = WakeWordDetector.DEFAULT_THRESHOLD,
    private val onWake: () -> Unit
) {

    private val TAG = "WakeWordEngine"
    private val sampleRate = WakeWordDetector.SAMPLE_RATE
    private val detector = WakeWordDetector(threshold = threshold)
    private val store = WakeWordStore(File(context.filesDir, "wakeword"))
    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    private var record: AudioRecord? = null
    private var job: Job? = null

    val isEnabled: Boolean get() = job != null
    val isTrained: Boolean get() = detector.isTrained

    /** Start listening for "jeeves". Loads any previously enrolled templates. */
    fun enable() {
        if (job != null) return
        if (ContextCompat.checkSelfPermission(
                context,
                android.Manifest.permission.RECORD_AUDIO
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            Log.w(TAG, "Wake word not enabled: RECORD_AUDIO not granted")
            return
        }
        detector.reset()
        val templates = store.load()
        if (templates.isNotEmpty()) detector.replaceTemplates(templates)

        val minBuf = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(sampleRate / 5) // >= 200 ms of headroom

        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return
        }
        record = rec
        rec.startRecording()

        job = scope.launch {
            val buf = ShortArray(minBuf)
            while (isActive) {
                val n = rec.read(buf, 0, buf.size)
                if (n > 0) {
                    val samples = FloatArray(n) { buf[it] / 32768f }
                    if (detector.detect(samples)) {
                        withContext(Dispatchers.Main) { onWake() }
                    }
                }
            }
        }
    }

    /** Stop listening and release the microphone. */
    fun disable() {
        job?.cancel()
        job = null
        runCatching { record?.stop() }
        runCatching { record?.release() }
        record = null
    }

    /**
     * Enrol audio as a new "jeeves" template and persist it.
     * Call this with 1-2 s recordings of "jeeves" (repeat for several utterances).
     */
    fun enroll(samples: FloatArray): Boolean = detector.enroll(samples).also { success ->
        if (success) {
            store.save(detector.templatesList, detector.nMels, detector.templateFrames)
        }
    }

    /** Release everything. Call from ViewModel.onCleared. */
    fun close() = disable()
}
