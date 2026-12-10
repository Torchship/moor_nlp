//! What a staff review (`@nearmiss/confirm`, `@nearmiss/none`) does: it adds the line to
//! `.extra_phrases[intent]` (or `["NONE"]`) and bumps `.rev`. `fixtures/reviewed19.json` was
//! recorded from the live MOO matcher: five lines to Harry and Artem before and after three such
//! additions (a work phrase, a NONE phrase, a buy phrase). The port, with the same additions
//! made to its config, must hear them the same way.

mod common;

use common::*;
use nlp_core::json::to_val;
use nlp_core::matcher::{Env, Matcher, Outcome};
use nlp_core::{Config, Val};
use serde_json::{json, Value as J};

fn hear(m: &Matcher, set: &J, line: &str) -> J {
    let env = Env { nothing: Val::Opaque(0) };
    match m
        .match_speech(&env, &Val::str(line), &to_val(&set["profiles"]), Some(&[]), &to_val(&set["options"]))
        .unwrap_or_else(|e| panic!("{line}: {e}"))
    {
        Outcome::Done(r) => j(&Val::Map(r)),
        Outcome::NeedLabels => panic!("{line}: NeedLabels with an empty scope"),
    }
}

#[test]
fn reviewed_phrases_match_the_moo() {
    let fx: J = serde_json::from_str(&std::fs::read_to_string(root().join("reviewed19.json")).unwrap()).unwrap();
    let mut cj = config_json();
    for (k, v) in fx["adds"].as_object().unwrap() {
        let list = cj["extra_phrases"][k].as_array().cloned().unwrap_or_default();
        cj["extra_phrases"][k] = J::Array([list, v.as_array().unwrap().clone()].concat());
    }
    cj["rev"] = json!(cj["rev"].as_i64().unwrap() + 1);
    let before = Matcher::new(config().clone());
    let after = Matcher::new(Config::from_json(&cj).unwrap());
    let mut t = Tally::new("reviewed phrases");
    for c in fx["cases"].as_array().unwrap() {
        let m = if c["added"] == 1 { &after } else { &before };
        let line = c["line"].as_str().unwrap();
        let got = hear(m, &fx["npcs"][c["npc"].as_str().unwrap()], line);
        let pick = |m: &J| json!([m["status"], m["intent"], m["reason"], m["clarify"]]);
        t.check(|| format!("{} added={} {line:?}", c["npc"], c["added"]), &pick(c), &pick(&got));
    }
    assert_eq!(t.n, 10);
    t.finish();
}
