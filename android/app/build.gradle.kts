plugins {
    id("com.android.application")
}

android {
    namespace = "dev.aether.chat"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.aether.chat"
        // Matches the NDK target the engine is built for (android31).
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    // The native libraries come from the :aether library (its jniLibs).
    packaging {
        jniLibs {
            useLegacyPackaging = false
            // Already stripped by the script.
            keepDebugSymbols += "**/*.so"
        }
    }
}

dependencies {
    // The engine as an Android library. To build against the AAR file alone
    // instead: implementation(files("../aether/build/outputs/aar/aether-release.aar")).
    implementation(project(":aether"))
}
