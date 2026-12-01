# The JNI shim finds these by name: keep them in apps that minify.
-keep class dev.aether.Aether { native <methods>; }
-keep class dev.aether.Aether$OnText { *; }
-keep class dev.aether.Aether$OnPrompt { *; }
# Thrown from the JNI shim, which finds its (int, String) constructor by name.
-keep class dev.aether.AetherException { <init>(int, java.lang.String); }
# The full-duplex shim finds the callback by name, and the class's native methods.
-keep class dev.aether.Duplex { <methods>; }
-keep class dev.aether.Duplex$Listener { *; }
