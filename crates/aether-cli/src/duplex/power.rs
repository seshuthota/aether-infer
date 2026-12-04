//! The phone's battery power while the duplex bench runs: Android's
//! `/sys/class/power_supply/battery` `current_now` (µA) times `voltage_now`
//! (µV), sampled every 20 ms on a thread of its own and summed into the
//! window that is open (the bench's phases name them). Only meaningful on
//! battery: while the phone charges the battery's current is the charger's
//! surplus, not what the SoC draws, so [`Meter::start`] refuses then.
//! Elsewhere (a PC) there is no such battery and no meter.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const BATTERY: &str = "/sys/class/power_supply/battery";

/// Sums of one window's samples.
#[derive(Default, Clone, Copy)]
pub struct Window {
    pub samples: usize,
    pub watts: f64,
}

impl Window {
    /// The window's average power in watts, if it has samples.
    pub fn mean(self) -> Option<f64> {
        (self.samples > 0).then(|| self.watts / self.samples as f64)
    }
}

/// The open window's name and every window's sums, by name.
type Windows = (Option<String>, Vec<(String, Window)>);

pub struct Meter {
    windows: Arc<Mutex<Windows>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn read(name: &str) -> Option<f64> {
    std::fs::read_to_string(format!("{BATTERY}/{name}")).ok()?.trim().parse().ok()
}

/// The battery's draw now, in watts.
fn watts() -> Option<f64> {
    Some((read("current_now")? * 1e-6).abs() * read("voltage_now")? * 1e-6)
}

impl Meter {
    /// A meter, or why there is none (no battery here; the phone charging).
    pub fn start() -> Result<Meter, String> {
        let status = std::fs::read_to_string(format!("{BATTERY}/status")).map_err(|_| format!("no {BATTERY}: no power figures"))?;
        let status = status.trim();
        if status != "Discharging" && status != "Not charging" {
            return Err(format!("the battery is {status}: no power figures (they need the phone on battery, e.g. adb over Wi-Fi)"));
        }
        watts().ok_or_else(|| format!("{BATTERY}: no current_now / voltage_now: no power figures"))?;
        let windows: Arc<Mutex<Windows>> = Arc::default();
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (windows, stop) = (Arc::clone(&windows), Arc::clone(&stop));
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Some(w) = watts() {
                        let mut g = windows.lock().unwrap();
                        let (open, all) = &mut *g;
                        if let Some(name) = open.clone() {
                            match all.iter_mut().find(|(n, _)| *n == name) {
                                Some((_, s)) => {
                                    s.samples += 1;
                                    s.watts += w;
                                }
                                None => all.push((name, Window { samples: 1, watts: w })),
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            })
        };
        Ok(Meter { windows, stop, thread: Some(thread) })
    }

    /// Samples go to window `name` from now on (`None`: to none).
    pub fn open(&self, name: Option<String>) {
        self.windows.lock().unwrap().0 = name;
    }

    /// Window `name`'s sums so far.
    pub fn window(&self, name: &str) -> Window {
        self.windows.lock().unwrap().1.iter().find(|(n, _)| n == name).map_or_else(Window::default, |(_, w)| *w)
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
