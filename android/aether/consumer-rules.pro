# The JNI shim finds these by name: keep them in apps that minify.
-keep class dev.aether.Aether { native <methods>; }
-keep class dev.aether.Aether$OnText { *; }
