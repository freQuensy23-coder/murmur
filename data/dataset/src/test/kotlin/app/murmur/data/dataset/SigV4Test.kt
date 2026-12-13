package app.murmur.data.dataset

import org.junit.Assert.assertEquals
import org.junit.Test
import java.time.Instant

class SigV4Test {
    private val emptyHash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    private val suiteTime = Instant.parse("2015-08-30T12:36:00Z")
    private val s3Time = Instant.parse("2013-05-24T00:00:00Z")
    private val suite = SigV4("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "us-east-1", "service")
    private val s3 = SigV4("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "us-east-1", "s3")

    private fun signature(auth: String) = auth.substringAfter("Signature=")

    @Test
    fun getVanilla() {
        val s = suite.sign("GET", "example.amazonaws.com", "/", payloadHash = emptyHash, at = suiteTime)
        assertEquals(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, " +
                "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
            s.authorization,
        )
        assertEquals("20150830T123600Z", s.headers["x-amz-date"])
    }

    @Test
    fun getUtf8Path() {
        val s = suite.sign("GET", "example.amazonaws.com", "/" + SigV4.encode("ሴ"), payloadHash = emptyHash, at = suiteTime)
        assertEquals("8318018e0b0f223aa2bbf98705b62bb787dc9c0e678f255a891fd03141be5d85", signature(s.authorization))
    }

    @Test
    fun getUnreservedQuery() {
        val u = "-._~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        val s = suite.sign("GET", "example.amazonaws.com", "/", query = listOf(u to u), payloadHash = emptyHash, at = suiteTime)
        assertEquals("9c3e54bfcdf0b19771a7f523ee5669cdf59bc7cc0884027167c21bb143a40197", signature(s.authorization))
    }

    @Test
    fun getQueryOrderKeyCase() {
        val s = suite.sign(
            "GET", "example.amazonaws.com", "/",
            query = listOf("Param2" to "value2", "Param1" to "value1"), payloadHash = emptyHash, at = suiteTime,
        )
        assertEquals("b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500", signature(s.authorization))
    }

    @Test
    fun postFormWithContentHash() {
        val body = "Param1=value1".toByteArray()
        val hash = SigV4.hex(SigV4.sha256(body))
        val s = suite.sign(
            "POST", "example.amazonaws.com", "/",
            headers = mapOf("Content-Type" to "application/x-www-form-urlencoded", "Content-Length" to "13", "x-amz-content-sha256" to hash),
            payloadHash = hash, at = suiteTime,
        )
        assertEquals("9095672bbd1f56dfc5b65f3e153adc8731a4a654192329106275f4c7b24d0b6e", hash)
        assertEquals(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, " +
                "SignedHeaders=content-length;content-type;host;x-amz-content-sha256;x-amz-date, " +
                "Signature=d3875051da38690788ef43de4db0d8f280229d82040bfac253562e56c3f20e0b",
            s.authorization,
        )
    }

    @Test
    fun s3PutObjectExample() {
        val hash = "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072"
        val s = s3.sign(
            "PUT", "examplebucket.s3.amazonaws.com", "/" + SigV4.encode("test\$file.text", keepSlash = true),
            headers = mapOf("Date" to "Fri, 24 May 2013 00:00:00 GMT", "x-amz-storage-class" to "REDUCED_REDUNDANCY", "x-amz-content-sha256" to hash),
            payloadHash = hash, at = s3Time,
        )
        assertEquals("98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd", signature(s.authorization))
    }

    @Test
    fun s3GetObjectExample() {
        val s = s3.sign(
            "GET", "examplebucket.s3.amazonaws.com", "/test.txt",
            headers = mapOf("Range" to "bytes=0-9", "x-amz-content-sha256" to emptyHash), payloadHash = emptyHash, at = s3Time,
        )
        assertEquals(
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, " +
                "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
            s.authorization,
        )
    }

    @Test
    fun s3ListObjectsExample() {
        val s = s3.sign(
            "GET", "examplebucket.s3.amazonaws.com", "/",
            query = listOf("max-keys" to "2", "prefix" to "J"), headers = mapOf("x-amz-content-sha256" to emptyHash),
            payloadHash = emptyHash, at = s3Time,
        )
        assertEquals("34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7", signature(s.authorization))
    }

    @Test
    fun pathStyleKeysKeepSlashesAndEncodeTheRest() {
        val c = S3Client("https://s3.yane.gay", "garage", "murmur-dataset", "id", "secret")
        assertEquals("/murmur-dataset/v1/inst/uuid/record.json", c.path("v1/inst/uuid/record.json"))
        assertEquals("/murmur-dataset/a%20b/%D1%8F%2B", c.path("a b/я+"))
    }
}
