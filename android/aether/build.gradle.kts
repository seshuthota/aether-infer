// The Android library (AAR): the Kotlin `dev.aether.Aether` class, the JNI
// shim, and libaether.so (the engine's C ABI). An app depends on this module
// or on the AAR it builds (build/outputs/aar/aether-release.aar).
plugins {
    id("com.android.library")
}

android {
    namespace = "dev.aether"
    compileSdk = 36

    defaultConfig {
        // Matches the NDK target the engine is built for (android31).
        minSdk = 31
        ndk { abiFilters += "arm64-v8a" }
        consumerProguardFiles("consumer-rules.pro")
    }

    // libaether.so and libaether_jni.so are built by scripts/android-native.sh
    // into src/main/jniLibs/arm64-v8a/.
    packaging {
        jniLibs {
            // Already stripped by the script.
            keepDebugSymbols += "**/*.so"
        }
    }
}
