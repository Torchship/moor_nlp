//! Every recorded `match()` call (`fixtures/golden/cases.jsonl`, 14,245 cases in five groups)
//! must give the MOO's result, field for field (`ms` aside).

mod common;

use common::*;
use nlp_core::matcher::{Env, Outcome};
use nlp_core::Val;
use serde_json::json;

fn run(c: &serde_json::Value) -> serde_json::Value {
    let env = Env { nothing: Val::Opaque(0) };
    let scoped = scoped(&c["scoped"]);
    let out = matcher()
        .match_speech(
            &env,
            &Val::str(c["line"].as_str().unwrap()),
            &profiles(c["profiles"].as_str().unwrap()),
            Some(&scoped),
            &options(&c["options"]),
        )
        .unwrap_or_else(|e| panic!("{}: {e}", c["id"]));
    match out {
        Outcome::Done(m) => j(&Val::Map(m)),
        Outcome::NeedLabels => panic!("{}: labels were recorded but NeedLabels came back", c["id"]),
    }
}

#[test]
fn golden_cases() {
    let cases = lines("cases.jsonl");
    assert_eq!(cases.len(), 14245);
    let mut by_group: std::collections::BTreeMap<String, Tally> = Default::default();
    for c in &cases {
        let g = c["group"].as_str().unwrap().to_string();
        let t = by_group.entry(g.clone()).or_insert_with(|| Tally::new(&g));
        let got = run(c);
        t.check(|| format!("{} {:?}", c["id"], c["line"].as_str().unwrap()), &c["expect"], &got);
    }
    let mut failed = 0;
    for (_, t) in by_group {
        failed += t.bad.len();
        eprintln!("{}: {}/{} match", t.name, t.n - t.bad.len(), t.n);
        for b in t.bad.iter().take(15) {
            eprintln!("  {b}");
        }
    }
    assert_eq!(failed, 0, "{failed} cases differ");
}

/// The probe set: every line gives the answer `.probe_set` wants (run_probe's 88/88).
#[test]
fn probe_set() {
    let mut ok = 0;
    let cases: Vec<_> = lines("cases.jsonl").into_iter().filter(|c| c["group"] == "probe").collect();
    for c in &cases {
        let got = run(c);
        let want = &c["meta"]["want"];
        // run_probe: 'a|b' accepts any, '?' is dropped, AMBIGUOUS/NONE compare to the status
        let status = got["status"].as_str().unwrap();
        let g = if status == "MATCH" { got["intent"].as_str().unwrap() } else { status };
        let hit = want
            .as_str()
            .unwrap()
            .split('|')
            .map(|w| w.replace('?', ""))
            .any(|w| w.eq_ignore_ascii_case(g) || (w.eq_ignore_ascii_case("NONE") && status == "NONE"));
        if hit {
            ok += 1;
        } else {
            eprintln!("probe {}: want {want}, got {} {}", c["line"], got["status"], got["intent"]);
        }
    }
    assert_eq!(cases.len(), 88);
    assert_eq!(ok, 88);
}

/// The comparison really fails on a difference (guards against a vacuous golden test).
#[test]
fn diff_is_not_vacuous() {
    let a = json!({"x": [1, 2.5, {"y": "z"}], "ms": 3});
    assert!(diff("", &a, &json!({"x": [1, 2.5, {"y": "z"}], "ms": 99})).is_none());
    assert!(diff("", &a, &json!({"x": [1, 2.5000001, {"y": "z"}]})).is_some());
    assert!(diff("", &a, &json!({"x": [1, 2.5, {"y": "Z"}]})).is_some());
    assert!(diff("", &a, &json!({"x": [1.0, 2.5, {"y": "z"}]})).is_some());
    assert!(diff("", &a, &json!({"x": [1, 2.5, {"y": "z"}], "extra": 0})).is_some());
    assert!(diff("", &a, &json!({"x": [1, 2.5]})).is_some());
}
