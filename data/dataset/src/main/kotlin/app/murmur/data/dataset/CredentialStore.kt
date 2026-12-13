package app.murmur.data.dataset

import android.content.Context
import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Upload credentials encrypted with an AES-GCM key that never leaves the Android Keystore, plus the install id. */
class CredentialStore(context: Context) {
    private val prefs: SharedPreferences = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    @Synchronized
    fun read(): Credentials? {
        val id = decrypt(prefs.getString(KEY_ID, null)) ?: return null
        val secret = decrypt(prefs.getString(KEY_SECRET, null)) ?: return null
        return Credentials(id, secret).takeIf { id.isNotBlank() && secret.isNotBlank() }
    }

    @Synchronized
    fun write(c: Credentials) {
        prefs.edit().putString(KEY_ID, encrypt(c.accessKeyId.trim())).putString(KEY_SECRET, encrypt(c.secret.trim())).commit()
    }

    @Synchronized
    fun clear() {
        prefs.edit().remove(KEY_ID).remove(KEY_SECRET).commit()
    }

    @Synchronized
    fun installId(): String = prefs.getString(KEY_INSTALL, null) ?: UUID.randomUUID().toString().also {
        prefs.edit().putString(KEY_INSTALL, it).commit()
    }

    @Synchronized
    fun lastUploadMs(): Long? = prefs.getLong(KEY_LAST, 0L).takeIf { it > 0 }

    @Synchronized
    fun setLastUploadMs(ms: Long) {
        prefs.edit().putLong(KEY_LAST, ms).commit()
    }

    private fun encrypt(plain: String): String {
        val cipher = Cipher.getInstance(TRANSFORM)
        cipher.init(Cipher.ENCRYPT_MODE, key())
        val out = cipher.iv + cipher.doFinal(plain.toByteArray(Charsets.UTF_8))
        return Base64.encodeToString(out, Base64.NO_WRAP)
    }

    private fun decrypt(stored: String?): String? {
        stored ?: return null
        return runCatching {
            val bytes = Base64.decode(stored, Base64.NO_WRAP)
            val cipher = Cipher.getInstance(TRANSFORM)
            cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(TAG_BITS, bytes, 0, IV_BYTES))
            String(cipher.doFinal(bytes, IV_BYTES, bytes.size - IV_BYTES), Charsets.UTF_8)
        }.getOrNull()
    }

    private fun key(): SecretKey {
        val ks = KeyStore.getInstance(KEYSTORE).apply { load(null) }
        (ks.getKey(ALIAS, null) as? SecretKey)?.let { return it }
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE)
        gen.init(
            KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build(),
        )
        return gen.generateKey()
    }

    private companion object {
        const val PREFS = "dataset"
        const val KEY_ID = "access_key_id"
        const val KEY_SECRET = "secret"
        const val KEY_INSTALL = "install_id"
        const val KEY_LAST = "last_upload_ms"
        const val KEYSTORE = "AndroidKeyStore"
        const val ALIAS = "murmur_dataset_credentials"
        const val TRANSFORM = "AES/GCM/NoPadding"
        const val IV_BYTES = 12
        const val TAG_BITS = 128
    }
}
