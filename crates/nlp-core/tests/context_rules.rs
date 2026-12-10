//! The conversation-context rules of matcher rev 18. `fixtures/context18.json` was recorded from
//! the live MOO matcher: for Harry, Phlox and Artem (their live profile sets and options), 48
//! short replies and, for Artem, 17 price questions, each run four ways: with and without
//! `options.context` (the NPC answered this speaker a moment ago) and with and without a last
//! order. Every case must give the MOO's status, intent, reason, clarify flag and items.

mod common;

use common::*;
use nlp_core::json::to_val;
use nlp_core::matcher::{Env, Outcome};
use nlp_core::{Val, VMap};
use serde_json::{json, Value as J};

fn run(set: &J, line: &str, ctx: Option<&J>, last: Option<&J>) -> J {
    let mut o = match to_val(&set["options"]) {
        Val::Map(m) => m,
        _ => VMap::new(),
    };
    if let Some(c) = ctx {
        o.set("context", to_val(c));
    }
    if let Some(l) = last {
        o.set("last_order", to_val(l));
    }
    let env = Env { nothing: Val::Opaque(0) };
    match matcher()
        .match_speech(&env, &Val::str(line), &to_val(&set["profiles"]), Some(&[]), &Val::Map(o))
        .unwrap_or_else(|e| panic!("{line}: {e}"))
    {
        Outcome::Done(m) => j(&Val::Map(m)),
        Outcome::NeedLabels => panic!("{line}: NeedLabels with an empty scope"),
    }
}

#[test]
fn context_rules_match_the_moo() {
    let fx: J = serde_json::from_str(&std::fs::read_to_string(root().join("context18.json")).unwrap()).unwrap();
    assert_eq!(fx["rev"], 18);
    assert_eq!(config().rev, 18);
    let cases = fx["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 644);
    let (mut bad, mut acks, mut prices) = (vec![], 0, 0);
    for c in cases {
        let set = &fx["npcs"][c["npc"].as_str().unwrap()];
        let line = c["line"].as_str().unwrap();
        let ctx = (c["context"] == 1).then_some(&fx["context"]);
        let last = (c["last"] == 1).then_some(&fx["last_order"]);
        let got = run(set, line, ctx, last);
        let pick = |m: &J| json!([m["status"], m["intent"], m["reason"], m["clarify"], m["items"]]);
        let (w, g) = (pick(c), pick(&got));
        if diff("", &w, &g).is_some() {
            bad.push(format!("{} ctx={} last={} {line:?}: want {w}, got {g}", c["npc"], c["context"], c["last"]));
        }
        acks += usize::from(c["reason"] == "acknowledgement");
        prices += usize::from(c["reason"] == "price of the last order");
    }
    for b in bad.iter().take(20) {
        eprintln!("{b}");
    }
    eprintln!("{} cases: {acks} acknowledgements, {prices} prices of the last order", cases.len());
    assert!(bad.is_empty(), "{} of {} differ", bad.len(), cases.len());
    assert!(acks > 100 && prices > 10, "the rules fire in the recording");
}

/// Without context the rules never fire: every no-context, no-last-order case gives the same
/// answer as rev 17 would (no acknowledgement, no last-order price).
#[test]
fn no_context_no_change() {
    let fx: J = serde_json::from_str(&std::fs::read_to_string(root().join("context18.json")).unwrap()).unwrap();
    for c in fx["cases"].as_array().unwrap() {
        if c["context"] == 0 {
            assert_ne!(c["reason"], "acknowledgement", "{}", c["line"]);
        }
        if c["last"] == 0 {
            assert_ne!(c["reason"], "price of the last order", "{}", c["line"]);
        }
    }
}
