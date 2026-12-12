package app.murmur.data.dataset

import java.security.MessageDigest
import java.time.Instant
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/** AWS Signature Version 4 for one request (header-based, payload hash given by the caller). */
class SigV4(private val accessKeyId: String, private val secret: String, private val region: String, private val service: String) {

    class Signed(val headers: Map<String, String>, val authorization: String)

    /**
     * Signs [method] [path] (already URI-encoded) with [query] (raw names and values) and [headers]. Returns the headers
     * to send: [headers] plus x-amz-date and Authorization.
     */
    fun sign(
        method: String,
        host: String,
        path: String,
        query: List<Pair<String, String>> = emptyList(),
        headers: Map<String, String> = emptyMap(),
        payloadHash: String,
        at: Instant,
    ): Signed {
        val amzDate = AMZ_DATE.format(at)
        val day = amzDate.substring(0, 8)
        val all = sortedMapOf<String, String>()
        for ((k, v) in headers) all[k.lowercase()] = v.trim().replace(SPACES, " ")
        all["host"] = host
        all["x-amz-date"] = amzDate
        val signedHeaders = all.keys.joinToString(";")
        val canonical = listOf(
            method,
            path.ifEmpty { "/" },
            query.map { (k, v) -> encode(k) to encode(v) }.sortedWith(compareBy({ it.first }, { it.second }))
                .joinToString("&") { "${it.first}=${it.second}" },
            all.entries.joinToString("") { "${it.key}:${it.value}\n" },
            signedHeaders,
            payloadHash,
        ).joinToString("\n")
        val scope = "$day/$region/$service/aws4_request"
        val toSign = "AWS4-HMAC-SHA256\n$amzDate\n$scope\n${hex(sha256(canonical.toByteArray()))}"
        var key = hmac("AWS4$secret".toByteArray(), day)
        key = hmac(key, region)
        key = hmac(key, service)
        key = hmac(key, "aws4_request")
        val signature = hex(hmac(key, toSign))
        val authorization = "AWS4-HMAC-SHA256 Credential=$accessKeyId/$scope, SignedHeaders=$signedHeaders, Signature=$signature"
        val out = LinkedHashMap(headers)
        out["x-amz-date"] = amzDate
        out["Authorization"] = authorization
        return Signed(out, authorization)
    }

    companion object {
        private val AMZ_DATE = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss'Z'").withZone(ZoneOffset.UTC)
        private val SPACES = Regex(" +")

        fun sha256(bytes: ByteArray): ByteArray = MessageDigest.getInstance("SHA-256").digest(bytes)

        fun hex(bytes: ByteArray): String = buildString(bytes.size * 2) { for (b in bytes) append(HEX[(b.toInt() shr 4) and 15]).append(HEX[b.toInt() and 15]) }

        /** RFC 3986 unreserved characters stay; everything else is %XX of its UTF-8 bytes. */
        fun encode(s: String, keepSlash: Boolean = false): String = buildString {
            for (b in s.toByteArray(Charsets.UTF_8)) {
                val c = b.toInt().toChar()
                if (c in 'A'..'Z' || c in 'a'..'z' || c in '0'..'9' || c == '-' || c == '_' || c == '.' || c == '~' || (keepSlash && c == '/')) {
                    append(c)
                } else {
                    append('%').append(HEX[(b.toInt() shr 4) and 15].uppercaseChar()).append(HEX[b.toInt() and 15].uppercaseChar())
                }
            }
        }

        private fun hmac(key: ByteArray, data: String): ByteArray =
            Mac.getInstance("HmacSHA256").apply { init(SecretKeySpec(key, "HmacSHA256")) }.doFinal(data.toByteArray(Charsets.UTF_8))

        private const val HEX = "0123456789abcdef"
    }
}
