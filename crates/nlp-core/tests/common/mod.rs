//! Loading the golden corpus recorded from the live MOO (`fixtures/golden`, see its README).
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use nlp_core::json::{from_val, to_val};
use nlp_core::matcher::Scoped;
use nlp_core::{Config, Matcher, Val, VMap};
use serde_json::Value as J;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

pub fn golden() -> PathBuf {
    root().join("golden")
}

pub fn config_json() -> J {
    serde_json::from_str(&std::fs::read_to_string(root().join("config.json")).unwrap()).unwrap()
}

pub fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| Config::from_json(&config_json()).expect("config"))
}

pub fn matcher() -> &'static Matcher {
    static M: OnceLock<Matcher> = OnceLock::new();
    M.get_or_init(|| Matcher::new(config().clone()))
}

fn read_json(p: &Path) -> J {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{p:?}: {e}"))).unwrap()
}

pub fn profiles(key: &str) -> Val {
    static P: OnceLock<parking_lot::Mutex<HashMap<String, Val>>> = OnceLock::new();
    let m = P.get_or_init(Default::default);
    m.lock()
        .entry(key.to_string())
        .or_insert_with(|| to_val(&read_json(&golden().join(format!("profiles/{key}.json")))))
        .clone()
}

pub fn menu(key: &str) -> Val {
    static P: OnceLock<parking_lot::Mutex<HashMap<String, Val>>> = OnceLock::new();
    let m = P.get_or_init(Default::default);
    m.lock()
        .entry(key.to_string())
        .or_insert_with(|| to_val(&read_json(&golden().join(format!("menus/{key}.json")))))
        .clone()
}

pub fn lines(file: &str) -> Vec<J> {
    let p = golden().join(file);
    std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("{p:?}: {e}"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

pub fn scoped(j: &J) -> Vec<Scoped> {
    j.as_array()
        .unwrap()
        .iter()
        .map(|s| Scoped {
            obj: to_val(&s["obj"]),
            valid: s["valid"].as_i64().unwrap_or(0) != 0,
            name: s["name"].as_str().map(str::to_string),
            labels: s["labels"].as_array().map(|l| l.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()),
        })
        .collect()
}

/// Rebuild the options map of a case.
pub fn options(o: &J) -> Val {
    let mut m = VMap::new();
    for (k, v) in o.as_object().unwrap() {
        if v.is_null() {
            continue;
        }
        if k == "menu" {
            m.set("menu", menu(v.as_str().unwrap()));
        } else {
            m.set(k, to_val(v));
        }
    }
    Val::Map(m)
}

/// Compare two JSON trees: floats to a relative 1e-9, `ms` ignored. Returns the first
/// difference as a path.
pub fn diff(path: &str, want: &J, got: &J) -> Option<String> {
    match (want, got) {
        (J::Object(a), J::Object(b)) => {
            for (k, av) in a {
                if k == "ms" {
                    continue;
                }
                match b.get(k) {
                    None => return Some(format!("{path}.{k}: missing (want {av})")),
                    Some(bv) => {
                        if let Some(d) = diff(&format!("{path}.{k}"), av, bv) {
                            return Some(d);
                        }
                    }
                }
            }
            for k in b.keys() {
                if k != "ms" && !a.contains_key(k) {
                    return Some(format!("{path}.{k}: unexpected {}", b[k]));
                }
            }
            None
        }
        (J::Array(a), J::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: length {} != {} (want {want}, got {got})", a.len(), b.len()));
            }
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if let Some(d) = diff(&format!("{path}[{i}]"), x, y) {
                    return Some(d);
                }
            }
            None
        }
        (J::Number(a), J::Number(b)) => {
            if a.is_f64() != b.is_f64() {
                return Some(format!("{path}: int/float {a} vs {b}"));
            }
            let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            if (x - y).abs() > 1e-9 * x.abs().max(1.0) {
                Some(format!("{path}: {x} != {y}"))
            } else {
                None
            }
        }
        _ => (want != got).then(|| format!("{path}: want {want}, got {got}")),
    }
}

pub fn j(v: &Val) -> J {
    from_val(v)
}

pub fn strs(j: &J) -> Vec<String> {
    j.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

/// Collect mismatches, print the first few, and fail if any.
pub struct Tally {
    pub name: String,
    pub n: usize,
    pub bad: Vec<String>,
}

impl Tally {
    pub fn new(name: &str) -> Tally {
        Tally { name: name.into(), n: 0, bad: Vec::new() }
    }
    pub fn check(&mut self, label: impl FnOnce() -> String, want: &J, got: &J) {
        self.n += 1;
        if let Some(d) = diff("", want, got) {
            self.bad.push(format!("{}: {d}", label()));
        }
    }
    pub fn finish(self) {
        eprintln!("{}: {}/{} match", self.name, self.n - self.bad.len(), self.n);
        for b in self.bad.iter().take(25) {
            eprintln!("  {b}");
        }
        assert!(self.n > 0, "{}: no cases", self.name);
        assert!(self.bad.is_empty(), "{}: {} of {} differ", self.name, self.bad.len(), self.n);
    }
}
