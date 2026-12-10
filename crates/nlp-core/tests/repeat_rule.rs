//! The "repeat my last order" rule with pronoun objects ("another one of those", "more of
//! them", "same as before"), added in matcher rev 17. Expectations in `fixtures/repeat17.json`
//! were recorded from the live MOO matcher; each line runs with run_probe's last order and
//! again with no last order, against the profile set and menu the golden probe cases recorded
//! for Phlox and Artem.

mod common;

use common::*;
use nlp_core::matcher::{Env, Outcome};
use nlp_core::Val;
use serde_json::{json, Value as J};

fn probe_case(npc: &str) -> J {
    lines("cases.jsonl")
        .into_iter()
        .find(|c| c["group"] == "probe" && c["npc_name"] == npc)
        .unwrap_or_else(|| panic!("no probe case for {npc}"))
}

fn run(base: &J, line: &str, with_last: bool) -> J {
    let mut o = base["options"].clone();
    if !with_last {
        o["last_order"] = J::Null;
    }
    let env = Env { nothing: Val::Opaque(0) };
    let out = matcher()
        .match_speech(&env, &Val::str(line), &profiles(base["profiles"].as_str().unwrap()), Some(&[]), &options(&o))
        .unwrap_or_else(|e| panic!("{line}: {e}"));
    match out {
        Outcome::Done(m) => j(&Val::Map(m)),
        Outcome::NeedLabels => panic!("{line}: NeedLabels with an empty scope"),
    }
}

#[test]
fn pronoun_repeats_match_the_moo() {
    let fx: J = serde_json::from_str(&std::fs::read_to_string(root().join("repeat17.json")).unwrap()).unwrap();
    let cases = fx["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 80);
    let phlox = probe_case("Phlox");
    let artem = probe_case("Artem");
    let mut bad = vec![];
    for c in cases {
        let base = if c["npc"] == "Phlox" { &phlox } else { &artem };
        let with_last = c["last"] == 1;
        let line = c["line"].as_str().unwrap();
        let got = run(base, line, with_last);
        let q = got.get("quantity").cloned().unwrap_or(json!(0));
        let want = (&c["status"], &c["intent"], &c["reason"], &c["quantity"]);
        if (&got["status"], &got["intent"], &got["reason"], &q) != want {
            bad.push(format!(
                "{} last={} {line:?}: want {want:?}, got ({}, {}, {}, {q})",
                c["npc"], with_last, got["status"], got["intent"], got["reason"]
            ));
            continue;
        }
        if c["intent"] == "repeat" {
            // the order is the last order, at the asked quantity
            let last = &base["options"]["last_order"][0];
            let item = &got["items"][0];
            if got["items"].as_array().unwrap().len() != 1
                || item[1] != last[1]
                || item[2] != last[2]
                || item[3] != c["quantity"]
            {
                bad.push(format!("{} {line:?}: items {}", c["npc"], got["items"]));
            }
        }
    }
    assert!(bad.is_empty(), "{} differ:\n{}", bad.len(), bad.join("\n"));
}

/// The rule is driven by the `repeat_vocab` table, not hard-coded: without the pronouns
/// the line falls through to an empty buy, as it did at rev 16.
#[test]
fn pronouns_come_from_repeat_vocab() {
    let mut cfg = config_json();
    let v: Vec<J> = cfg["repeat_vocab"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|w| !["those", "these", "them", "as", "before"].contains(&w.as_str().unwrap()))
        .cloned()
        .collect();
    cfg["repeat_vocab"] = J::Array(v);
    let m = nlp_core::matcher::Matcher::new(nlp_core::Config::from_json(&cfg).unwrap());
    let base = probe_case("Artem");
    let env = Env { nothing: Val::Opaque(0) };
    let out = m
        .match_speech(
            &env,
            &Val::str("another one of those, please"),
            &profiles(base["profiles"].as_str().unwrap()),
            Some(&[]),
            &options(&base["options"]),
        )
        .unwrap();
    let Outcome::Done(r) = out else { panic!() };
    let r = j(&Val::Map(r));
    assert_eq!(r["intent"], "buy");
    assert_eq!(r["items"], json!([]));
}
