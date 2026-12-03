package dev.aether

import android.app.Activity

/**
 * A visible activity for [DuplexTest] to keep the test process in the foreground: the
 * iQOO 13's vendor freezer freezes an instrumentation process (`cgroup.freeze=1`) about
 * 10 s after it starts, and a resumed activity's process is exempt (the chat app stays
 * at 0). Nothing is drawn; the test only needs the process to be visible while it pushes
 * the clip.
 */
class DuplexTestActivity : Activity()
