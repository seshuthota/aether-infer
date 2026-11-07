//! `aether decide`: one decision request to a decision model
//! (Intern-Decision), its answers printed as JSON.
//!
//!   aether decide -m Intern-Decision-0.8B-Q8_0.gguf -f request.json
//!   echo '{"state": "...", "questions": {...}}' | aether decide -m model.gguf

use crate::args::{Args, Device, Kind};
use aether::{LoadOptions, Model};
use std::io::Read;
use std::path::PathBuf;

const HELP: &str = "usage: aether decide -m MODEL [-f REQUEST.json | -r JSON] [flags]

Answers a decision request with a decision model (Intern-Decision): one
forward pass, a calibrated probability for every option, no generated text.
The request is JSON, read from -f, -r or standard input:

  {\"state\": \"The customer was charged twice.\",
   \"questions\": {
     \"team\": {\"type\": \"choice\", \"instructions\": \"Which team?\",
              \"criteria\": {\"billing\": \"Payments\", \"delivery\": \"Shipping\"}},
     \"urgency\": {\"type\": \"score\", \"criteria\": [\"Low\", \"Medium\", \"High\"]},
     \"refund\": {\"type\": \"noul\", \"instructions\": \"Is it a refund request?\"}}}

The answers go to standard output as JSON (docs/decision.md).

  -m, --model PATH        the decision model's GGUF
  -f, --file FILE         the request (- for standard input, the default)
  -r, --request JSON      the request itself
  -c, --ctx-size N        the longest prompt in tokens (default 4096)
  --repeat N              answer N times and print the timing of each (default 1)
  -t, --threads N         CPU threads, one per core
  -C, --cpu-mask M        the cores, as a hex mask
  --cores LIST            the cores as a list (2-7)

The CPU runs this command.";

pub fn main(items: Vec<String>) {
    let mut args = Args::new("decide", items);
    let mut dev = Device::default();
    let (mut model, mut file, mut request) = (None::<PathBuf>, None::<String>, None::<String>);
    let (mut ctx, mut repeat) = (4096usize, 1usize);
    while let Some(flag) = args.next() {
        if dev.take(&flag, &mut args) {
            continue;
        }
        match flag.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-m" | "--model" => model = Some(args.value(&flag).into()),
            "-f" | "--file" => file = Some(args.value(&flag)),
            "-r" | "--request" => request = Some(args.value(&flag)),
            "-c" | "--ctx-size" => ctx = args.parse(&flag),
            "--repeat" => repeat = args.parse(&flag),
            _ => args.unknown(&flag),
        }
    }
    if dev.kind != Kind::Cpu {
        args.fail("the CPU runs decision requests for now");
    }
    let model = model.unwrap_or_else(|| args.fail("-m MODEL is required"));
    if request.is_some() && file.is_some() {
        args.fail("give the request with -f or -r, not both");
    }
    if repeat == 0 || ctx == 0 {
        args.fail("--repeat and -c must be at least 1");
    }
    let request = match (request, file.as_deref()) {
        (Some(r), _) => r,
        (None, None | Some("-")) => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).unwrap_or_else(|e| args.fail(&format!("standard input: {e}")));
            s
        }
        (None, Some(f)) => std::fs::read_to_string(f).unwrap_or_else(|e| args.fail(&format!("{f}: {e}"))),
    };
    let load = LoadOptions { backend: dev.backend(), context: ctx, ..Default::default() };
    let model = Model::load(&model, &load).unwrap_or_else(|e| crate::die(e));
    eprintln!("{}", model.summary());
    let mut session = model.session().unwrap_or_else(|e| crate::die(e));
    if !session.is_decision_model() {
        args.fail("this model is not a decision model (Intern-Decision)");
    }
    let mut last = None;
    for _ in 0..repeat {
        let d = session.decide(&request).unwrap_or_else(|e| crate::die(e));
        eprintln!("decide: {} prompt tokens, {} answers in {:.1} ms", d.input_tokens, d.answers.len(), d.elapsed.as_secs_f64() * 1e3);
        last = Some(d);
    }
    println!("{}", last.unwrap().to_json());
}
