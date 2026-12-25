//! The phone's battery power while the duplex bench runs, summed into the
//! window that is open (the bench's phases name them). Two readings per
//! window:
//!
//! - samples of current × voltage, averaged;
//! - the battery's charge counter (µAh) at the window's ends, times the
//!   voltage, over the window's time: slow-moving but independent of how
//!   often the current is refreshed.
//!
//! Sources, the first that works: `/sys/class/power_supply/battery`
//! (`current_now` µA, `voltage_now` µV, `charge_counter` µAh; sampled every
//! 20 ms), else, where SELinux keeps the shell out of it (the iQOO 13), the
//! battery HAL through the `batteryproperties` binder service, as an app's
//! `BatteryManager.getIntProperty` reads it: `service call
//! batteryproperties 1 i32 ID` (2: current µA, 1: charge counter µAh), a
//! fresh reading each call (the iQOO 13's gauge moves about every 300 ms),
//! every 100 ms, with `dumpsys battery`'s `voltage` (mV) every few seconds.
//! Last, Android's battery service: `cmd battery get current_now` /
//! `counter` / `status`, every 250 ms; it only refreshes its values when the
//! battery reports a change (1–3 times a minute on the iQOO 13), so its
//! samples are coarse. Each window counts how many distinct currents it saw.
//!
//! Only meaningful on battery: while the phone charges the battery's
//! current is the charger's surplus, not what the SoC draws, so
//! [`Meter::start`] refuses then. Elsewhere (a PC) there is no battery and
//! no meter.

use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BATTERY: &str = "/sys/class/power_supply/battery";

/// Sums of one window's samples.
#[derive(Default, Clone, Copy)]
pub struct Window {
    pub samples: usize,
    pub watts: f64,
    /// Distinct current readings seen (1: the source did not refresh).
    pub distinct: usize,
    last_ma: Option<f64>,
    /// Charge counter drop (µAh), voltage-weighted (µAh × V), and time.
    charge_uah: f64,
    charge_uah_v: f64,
    secs: f64,
}

impl Window {
    /// The samples' average power in watts, if there are samples.
    pub fn mean(self) -> Option<f64> {
        (self.samples > 0).then_some(self.watts / self.samples as f64)
    }

    /// Average power from the charge counter's drop over the window's time,
    /// if it moved.
    pub fn counter_watts(self) -> Option<f64> {
        (self.secs > 0.0 && self.charge_uah > 0.0).then_some(self.charge_uah_v * 1e-6 * 3600.0 / self.secs)
    }

    /// The counter's drop in µAh.
    pub fn counter_drop(self) -> f64 {
        self.charge_uah
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Sysfs,
    Hal,
    Service,
}

/// A battery reading: current (mA, positive = drawn from the battery) and
/// voltage (V).
#[derive(Clone, Copy)]
struct Reading {
    ma: f64,
    volts: f64,
}

fn sysfs(name: &str) -> Option<f64> {
    std::fs::read_to_string(format!("{BATTERY}/{name}")).ok()?.trim().parse().ok()
}

fn cmd_battery(what: &str) -> Option<f64> {
    let out = Command::new("cmd").args(["battery", "get", what]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// `IBatteryPropertiesRegistrar.getProperty(id)` (transaction 1): the
/// reply parcel is the exception code, the status, the property's non-null
/// marker, then its 64-bit value, low word first.
fn hal_property(id: u32) -> Option<f64> {
    let out = Command::new("service").args(["call", "batteryproperties", "1", "i32", &id.to_string()]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let words: Vec<u32> = text
        .lines()
        .filter_map(|l| l.trim().split_once(": "))
        .flat_map(|(_, rest)| rest.split_whitespace().take_while(|w| w.len() == 8))
        .filter_map(|w| u32::from_str_radix(w, 16).ok())
        .collect();
    match words.as_slice() {
        [0, 0, 1, lo, hi, ..] => Some((((*hi as u64) << 32) | *lo as u64) as i64 as f64),
        _ => None,
    }
}

fn dumpsys_volts() -> Option<f64> {
    let out = Command::new("dumpsys").arg("battery").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mv: f64 = text.lines().find_map(|l| l.trim().strip_prefix("voltage:"))?.trim().parse().ok()?;
    Some(mv * 1e-3)
}

/// The service's `current_now` is in mA on the iQOO 13 (the HAL's field is
/// µA): no phone running a model draws under 100 mA, so magnitudes under
/// 100 000 are mA. Android's sign: negative = discharging.
fn service_ma(raw: f64) -> f64 {
    let ma = if raw.abs() < 1e5 { raw } else { raw * 1e-3 };
    -ma
}

impl Source {
    fn status(self) -> Option<String> {
        match self {
            Source::Sysfs => Some(std::fs::read_to_string(format!("{BATTERY}/status")).ok()?.trim().to_string()),
            Source::Hal | Source::Service => {
                // BatteryManager.BATTERY_STATUS_*: 2 charging, 3 discharging, 4 not charging, 5 full.
                Some(
                    match cmd_battery("status")? as i64 {
                        2 => "Charging",
                        3 => "Discharging",
                        4 => "Not charging",
                        5 => "Full",
                        _ => "Unknown",
                    }
                    .to_string(),
                )
            }
        }
    }

    fn read(self, volts: Option<f64>) -> Option<Reading> {
        match self {
            Source::Sysfs => Some(Reading {
                // sysfs: µA, positive = discharging on Qualcomm's gauge; the
                // magnitude is what is used.
                ma: sysfs("current_now")?.abs() * 1e-3,
                volts: sysfs("voltage_now")? * 1e-6,
            }),
            // µA, Android's sign (negative = discharging).
            Source::Hal => Some(Reading { ma: -hal_property(2)? * 1e-3, volts: volts.or_else(dumpsys_volts)? }),
            Source::Service => Some(Reading { ma: service_ma(cmd_battery("current_now")?), volts: volts.or_else(dumpsys_volts)? }),
        }
    }

    fn counter(self) -> Option<f64> {
        match self {
            Source::Sysfs => sysfs("charge_counter"),
            Source::Hal => hal_property(1),
            Source::Service => cmd_battery("counter"),
        }
    }

    fn period(self) -> Duration {
        match self {
            Source::Sysfs => Duration::from_millis(20),
            Source::Hal => Duration::from_millis(100),
            Source::Service => Duration::from_millis(250),
        }
    }
}

struct State {
    open: Option<(String, Instant, Option<f64>)>,
    all: Vec<(String, Window)>,
    volts: f64,
}

impl State {
    fn window(&mut self, name: &str) -> &mut Window {
        match self.all.iter().position(|(n, _)| n == name) {
            Some(i) => &mut self.all[i].1,
            None => {
                self.all.push((name.to_string(), Window::default()));
                &mut self.all.last_mut().unwrap().1
            }
        }
    }
}

pub struct Meter {
    source: Source,
    state: Arc<Mutex<State>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Meter {
    /// A meter, or why there is none (no battery here; the phone charging).
    pub fn start() -> Result<Meter, String> {
        let source = if sysfs("current_now").is_some() && sysfs("voltage_now").is_some() {
            Source::Sysfs
        } else if hal_property(2).is_some() {
            Source::Hal
        } else if cmd_battery("current_now").is_some() {
            Source::Service
        } else {
            return Err(format!("no readable {BATTERY} and no `cmd battery`: no power figures"));
        };
        let status = source.status().unwrap_or_else(|| "unknown".into());
        if status != "Discharging" && status != "Not charging" {
            return Err(format!("the battery is {status}: no power figures (they need the phone on battery, e.g. adb over Wi-Fi)"));
        }
        let first = source.read(None).ok_or("the battery gives no current / voltage: no power figures")?;
        eprintln!(
            "bench: power from {}",
            match source {
                Source::Sysfs => BATTERY,
                Source::Hal => "the battery HAL (service call batteryproperties, dumpsys battery)",
                Source::Service => "the battery service (cmd battery, dumpsys battery)",
            }
        );
        let state = Arc::new(Mutex::new(State { open: None, all: Vec::new(), volts: first.volts }));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (state, stop) = (Arc::clone(&state), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut n = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    // The voltage costs a dumpsys: every 4 s.
                    let every = match source {
                        Source::Sysfs => 1,
                        Source::Hal => 40,
                        Source::Service => 16,
                    };
                    let volts = if !n.is_multiple_of(every) { Some(state.lock().unwrap().volts) } else { None };
                    n += 1;
                    if let Some(r) = source.read(volts) {
                        let mut g = state.lock().unwrap();
                        g.volts = r.volts;
                        if let Some(name) = g.open.as_ref().map(|o| o.0.clone()) {
                            let w = g.window(&name);
                            w.samples += 1;
                            w.watts += r.ma.abs() * 1e-3 * r.volts;
                            if w.last_ma != Some(r.ma) {
                                w.distinct += 1;
                                w.last_ma = Some(r.ma);
                            }
                        }
                    }
                    std::thread::sleep(source.period());
                }
            })
        };
        Ok(Meter { source, state, stop, thread: Some(thread) })
    }

    /// Samples go to window `name` from now on (`None`: to none). Closes
    /// the open window's counter reading and starts the new one's.
    pub fn open(&self, name: Option<String>) {
        let counter = self.source.counter();
        let mut g = self.state.lock().unwrap();
        let volts = g.volts;
        if let Some((old, since, start)) = g.open.take() {
            let w = g.window(&old);
            w.secs += since.elapsed().as_secs_f64();
            if let (Some(a), Some(b)) = (start, counter) {
                w.charge_uah += a - b;
                w.charge_uah_v += (a - b) * volts;
            }
        }
        g.open = name.map(|n| (n, Instant::now(), counter));
    }

    /// Window `name`'s sums so far.
    pub fn window(&self, name: &str) -> Window {
        self.state.lock().unwrap().all.iter().find(|(n, _)| n == name).map_or_else(Window::default, |(_, w)| *w)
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
