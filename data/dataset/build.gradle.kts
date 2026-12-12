plugins {
    alias(libs.plugins.murmur.android.library)
}

dependencies {
    api(project(":core:store"))
    implementation(project(":core:model"))
    implementation(libs.androidx.work.runtime)
    testImplementation(project(":testing"))
}
