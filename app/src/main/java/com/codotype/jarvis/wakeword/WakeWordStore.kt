package com.codotype.jarvis.wakeword

import java.io.File

/**
 * Persists enrolled "jeeves" templates as JSON in [dir].
 *
 * Format: {"v":1,"nMels":25,"templateFrames":60,"templates":[[f,...],...]}
 * Corrupt or missing files degrade to "not trained" rather than crashing.
 */
class WakeWordStore(private val dir: File) {

    private companion object {
        const val VERSION = 1
    }

    fun save(templates: List<FloatArray>, nMels: Int, templateFrames: Int): Boolean {
        dir.mkdirs()
        val file = File(dir, "jeeves.json")
        val sb = StringBuilder()
        sb.append("{\"v\":$VERSION,\"nMels\":$nMels,\"templateFrames\":$templateFrames,\"templates\":[")
        sb.append(templates.joinToString(",") { "[" + it.joinToString(",") { it.toString() } + "]" })
        sb.append("]}")
        return runCatching { file.writeText(sb.toString()) }.isSuccess
    }

    fun load(): List<FloatArray> {
        val file = File(dir, "jeeves.json")
        if (!file.exists()) return emptyList()
        return runCatching {
            val json = file.readText().trim()
            if (!json.startsWith("{") || !json.endsWith("}")) return@runCatching emptyList()
            val templatesStart = json.indexOf("\"templates\":") + "\"templates\":".length
            val arr = json.substring(templatesStart).trim()
            if (!arr.startsWith("[")) return@runCatching emptyList()
            val inner = arr.substring(1, arr.lastIndexOf(']'))
            if (inner.isBlank()) return@runCatching emptyList()
            inner.split("],[").map { part ->
                part.trimStart('[').trimEnd(']').split(",").map { it.trim().toFloat() }.toFloatArray()
            }
        }.getOrDefault(emptyList())
    }
}
