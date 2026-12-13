package app.murmur.data.dataset

import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.time.Instant

/** One PUT of an object; throws [S3Exception] on a non-2xx answer and [IOException] on a network failure. */
fun interface ObjectPut {
    suspend fun put(key: String, body: ByteArray, contentType: String): String?
}

class S3Exception(val status: Int, val s3Code: String?) : IOException("s3 $status ${s3Code.orEmpty()}") {
    val retryable: Boolean get() = status >= 500 || status == 429 || status == 408
}

/** Path-style S3 PutObject with SigV4 (single PUT, UNSIGNED nothing: the payload hash is always sent). */
class S3Client(
    endpoint: String,
    private val region: String,
    private val bucket: String,
    private val accessKeyId: String,
    private val secret: String,
    private val now: () -> Instant = Instant::now,
    private val timeoutMs: Int = 60_000,
) : ObjectPut {
    private val base = URL(endpoint.trimEnd('/'))
    private val host = if (base.port == -1 || base.port == base.defaultPort) base.host else "${base.host}:${base.port}"
    private val basePath = base.path.trimEnd('/')

    fun path(key: String): String = "$basePath/${SigV4.encode(bucket)}/${SigV4.encode(key, keepSlash = true)}"

    override suspend fun put(key: String, body: ByteArray, contentType: String): String? = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
        val path = path(key)
        val payloadHash = SigV4.hex(SigV4.sha256(body))
        val signed = SigV4(accessKeyId, secret, region, "s3").sign(
            method = "PUT",
            host = host,
            path = path,
            headers = mapOf("content-type" to contentType, "x-amz-content-sha256" to payloadHash),
            payloadHash = payloadHash,
            at = now(),
        )
        val conn = URL(base.protocol, base.host, base.port, path).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "PUT"
            conn.doOutput = true
            conn.connectTimeout = timeoutMs
            conn.readTimeout = timeoutMs
            conn.setFixedLengthStreamingMode(body.size)
            for ((k, v) in signed.headers) conn.setRequestProperty(k, v)
            conn.outputStream.use { it.write(body) }
            val status = conn.responseCode
            if (status !in 200..299) {
                val text = runCatching { conn.errorStream?.bufferedReader()?.use { it.readText() } }.getOrNull()
                throw S3Exception(status, text?.let { CODE.find(it)?.groupValues?.get(1) })
            }
            runCatching { conn.inputStream.use { it.readBytes() } }
            conn.getHeaderField("ETag")?.takeIf { it.isNotBlank() } ?: throw IOException("s3 $status missing ETag")
        } finally {
            conn.disconnect()
        }
    }

    private companion object {
        val CODE = Regex("<Code>([^<]+)</Code>")
    }
}
