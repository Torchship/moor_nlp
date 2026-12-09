//! Every helper verb against its recorded MOO answers (`fixtures/golden/units`).

mod common;

use common::*;
use nlp_core::config::WordSet;
use nlp_core::index::{Index, Lexicon};
use nlp_core::json::to_val;
use nlp_core::matcher::{Env, resolve_entity, slots_for};
use nlp_core::stages::{self, Score, Scores};
use nlp_core::text;
use nlp_core::{Val, VMap};
use serde_json::{Value as J, json};
use std::collections::HashMap;
use std::sync::Arc;

fn index(full: &str) -> Arc<Index> {
    let Val::Map(m) = profiles(full) else { panic!("profiles {full}") };
    matcher().index_for(&m).unwrap()
}

fn lexicon(menu_key: &J) -> Option<Arc<Lexicon>> {
    let k = menu_key.as_str()?;
    Some(matcher().lexicon_for(&menu(k)).unwrap())
}

fn scores_from(j: &J) -> Scores {
    let mut s = Scores::default();
    for (id, v) in j.as_object().unwrap() {
        let a = v.as_array().unwrap();
        s.set(
            id,
            Score {
                score: a[0].as_f64().unwrap(),
                phrase: a[1].as_str().unwrap().into(),
                recall: a[2].as_f64().unwrap(),
                pidx: a[3].as_u64().unwrap() as usize,
            },
        );
    }
    s
}

fn scores_json(s: &Scores) -> J {
    let mut o = serde_json::Map::new();
    for (id, v) in s.iter() {
        o.insert(id.clone(), json!([v.score, v.phrase, v.recall, v.pidx]));
    }
    J::Object(o)
}

fn wordset(j: &J) -> WordSet {
    j.as_object().unwrap().keys().collect()
}

#[test]
fn tokens() {
    let mut t = Tally::new("tokens");
    for c in lines("units/tokens.jsonl") {
        let got = match c["args"][0].as_str() {
            Some(s) => text::tokens(config(), s),
            None => vec![],
        };
        t.check(|| format!("{}", c["args"]), &c["expect"], &json!(got));
    }
    t.finish();
}

#[test]
fn lev() {
    let mut t = Tally::new("lev");
    for c in lines("units/lev.jsonl") {
        let a = &c["args"];
        let got = text::lev(a[0].as_str().unwrap(), a[1].as_str().unwrap(), a[2].as_i64().unwrap());
        t.check(|| format!("{a}"), &c["expect"], &json!(got));
    }
    t.finish();
}

#[test]
fn negated() {
    let mut t = Tally::new("negated");
    for c in lines("units/negated.jsonl") {
        let got = stages::negated(config(), &strs(&c["args"][0]));
        t.check(|| format!("{}", c["args"]), &c["expect"], &json!(i64::from(got)));
    }
    t.finish();
}

#[test]
fn entity_words() {
    let mut t = Tally::new("entity_words");
    for c in lines("units/entity_words.jsonl") {
        let got = match c["args"][0].as_str() {
            Some(s) => text::entity_words(config(), s),
            None => vec![],
        };
        t.check(|| format!("{}", c["args"]), &c["expect"], &json!(got));
    }
    t.finish();
}

#[test]
fn same_family() {
    let mut t = Tally::new("same_family");
    for c in lines("units/same_family.jsonl") {
        let a = &c["args"];
        let got = config().same_family(a[0].as_str().unwrap(), a[1].as_str().unwrap());
        t.check(|| format!("{a}"), &c["expect"], &json!(i64::from(got)));
    }
    t.finish();
}

fn lex_json(l: &Lexicon) -> J {
    let mut entries = serde_json::Map::new();
    let mut ent: Vec<(&String, &Val)> = l.entries.iter().collect();
    ent.sort_by(|a, b| nlp_core::val::cmp_ci(a.0, b.0));
    for (_, e) in ent {
        let key = match e.index(2) {
            Some(Val::Str(s)) => s.clone(),
            Some(v) => j(v).as_str().map(str::to_string).unwrap_or_else(|| v.literal()),
            None => j(e).as_str().unwrap_or_default().to_string(),
        };
        entries.insert(key, j(e));
    }
    let heads: serde_json::Map<String, J> =
        l.heads.iter().map(|(h, ks)| (h.clone(), J::Array(ks.iter().map(j).collect()))).collect();
    let terms: Vec<J> = l.terms.iter().map(|t| json!([t.toks, j(&t.key), j(&t.entry)])).collect();
    let words: serde_json::Map<String, J> = l.word_list.iter().map(|w| (w.clone(), json!(1))).collect();
    json!({"entries": entries, "heads": heads, "terms": terms, "words": words})
}

#[test]
fn lexicon_units() {
    let mut t = Tally::new("lexicon");
    for c in lines("units/lexicon.jsonl") {
        let pool = match c["ref"]["menu"].as_str() {
            Some(k) => menu(k),
            None => to_val(&c["args"][0]),
        };
        let l = Lexicon::build(config(), &pool).unwrap();
        let mut want = c["expect"].clone();
        let mut got = lex_json(&l);
        // MOO map key order is what matters for heads/words; entries are keyed by toliteral
        // (compared as a set of values, since a string key "x" and an object key differ only
        // in how JSON spells them)
        let ev: Vec<J> = want["entries"].as_object().unwrap().values().cloned().collect();
        let gv: Vec<J> = got["entries"].as_object().unwrap().values().cloned().collect();
        let mut ev_s: Vec<String> = ev.iter().map(|v| v.to_string()).collect();
        let mut gv_s: Vec<String> = gv.iter().map(|v| v.to_string()).collect();
        ev_s.sort();
        gv_s.sort();
        want["entries"] = json!(ev_s);
        got["entries"] = json!(gv_s);
        t.check(|| format!("{}", c["ref"]), &want, &got);
    }
    t.finish();
}

#[test]
fn build_index() {
    let mut t = Tally::new("build_index");
    for c in lines("units/build_index.jsonl") {
        let full = c["full"].as_str().unwrap();
        let idx = index(full);
        t.check(|| format!("{full} n"), &c["n"], &json!(idx.n));
        let mut idf = serde_json::Map::new();
        for v in &idx.vocab {
            idf.insert(v.clone(), json!(idx.idf[v]));
        }
        t.check(|| format!("{full} idf"), &c["idf"], &J::Object(idf));
        t.check(|| format!("{full} vocab"), &c["vocab"], &json!(idx.vocab));
        let mut ph = serde_json::Map::new();
        let mut prior = serde_json::Map::new();
        let mut act = serde_json::Map::new();
        for it in &idx.intents {
            ph.insert(
                it.id.clone(),
                J::Array(
                    it.phrases
                        .iter()
                        .map(|p| {
                            json!({"text": p.text, "tokens": p.toks.iter().collect::<Vec<_>>(), "wsum": p.wsum, "wh": p.wh})
                        })
                        .collect(),
                ),
            );
            prior.insert(it.id.clone(), json!(it.prior));
            act.insert(it.id.clone(), j(&it.act));
        }
        t.check(|| format!("{full} ph"), &c["ph"], &J::Object(ph));
        t.check(|| format!("{full} prior"), &c["prior"], &J::Object(prior));
        t.check(|| format!("{full} act"), &c["act"], &J::Object(act));
        let mut post = serde_json::Map::new();
        for v in &idx.vocab {
            if let Some(ps) = idx.post.get(v) {
                post.insert(
                    v.clone(),
                    J::Array(ps.iter().map(|&(ii, pi)| json!([idx.intents[ii].id, pi + 1])).collect()),
                );
            }
        }
        t.check(|| format!("{full} post"), &c["post"], &J::Object(post));
        let mut bl = serde_json::Map::new();
        let mut letters: Vec<&char> = idx.by_letter.keys().collect();
        letters.sort();
        for l in letters {
            bl.insert(l.to_string(), json!(idx.by_letter[l]));
        }
        t.check(|| format!("{full} by_letter"), &c["by_letter"], &J::Object(bl));
        let mut known: Vec<String> = idx.known.iter().cloned().collect();
        known.sort_by(|a, b| nlp_core::val::cmp_ci(a, b));
        let mut want_known = strs(&c["known_keys"]);
        want_known.sort_by(|a, b| nlp_core::val::cmp_ci(a, b));
        t.check(|| format!("{full} known"), &json!(want_known), &json!(known));
    }
    t.finish();
}

#[test]
fn word_like() {
    let mut t = Tally::new("word_like");
    let mut cache: HashMap<String, (Arc<Index>, Option<Arc<Lexicon>>)> = HashMap::new();
    for c in lines("units/word_like.jsonl") {
        let key = format!("{}", c["ref"]);
        let (idx, lex) = cache
            .entry(key)
            .or_insert_with(|| (index(c["ref"]["full"].as_str().unwrap()), lexicon(&c["ref"]["menu"])))
            .clone();
        let a = &c["args"];
        let got = stages::word_like(a[0].as_str().unwrap(), a[1].as_str().unwrap(), &idx.known, lex.as_ref().map(|l| &l.words));
        t.check(|| format!("{a} {}", c["ref"]), &c["expect"], &json!(i64::from(got)));
    }
    t.finish();
}

type Ctx = (Arc<Index>, Option<Arc<Lexicon>>);

fn ctx(cache: &mut HashMap<String, Ctx>, c: &J) -> Ctx {
    let key = format!("{}", c["ref"]);
    cache
        .entry(key)
        .or_insert_with(|| (index(c["ref"]["full"].as_str().unwrap()), lexicon(&c["ref"]["menu"])))
        .clone()
}

#[test]
fn find_items() {
    let mut t = Tally::new("find_items");
    let mut cache = HashMap::new();
    for c in lines("units/find_items.jsonl") {
        let (idx, lex) = ctx(&mut cache, &c);
        let lex = lex.expect("find_items needs a menu");
        let (items, tk) = stages::find_items(config(), &strs(&c["args"][0]), &lex, &idx.known, Some(&lex.words));
        let items: Vec<J> = items.iter().map(|i| json!([j(&i.key), j(&i.entry), i.qty, i.first, i.last])).collect();
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &json!([items, tk]));
    }
    t.finish();
}

#[test]
fn correct() {
    let mut t = Tally::new("correct");
    let mut cache = HashMap::new();
    for c in lines("units/correct.jsonl") {
        let (idx, lex) = ctx(&mut cache, &c);
        let (tk, fixes) =
            stages::correct(config(), &strs(&c["args"][0]), &idx, &idx.known, lex.as_ref().map(|l| &l.words));
        let fx: serde_json::Map<String, J> = fixes.into_iter().map(|(a, b)| (a, json!(b))).collect();
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &json!([tk, fx]));
    }
    t.finish();
}

#[test]
fn score_tokens() {
    let mut t = Tally::new("score_tokens");
    let mut cache = HashMap::new();
    for c in lines("units/score_tokens.jsonl") {
        let (idx, _) = ctx(&mut cache, &c);
        let got = stages::score_tokens(config(), &strs(&c["args"][0]), &idx);
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &scores_json(&got));
    }
    t.finish();
}

#[test]
fn content_guard() {
    let mut t = Tally::new("content_guard");
    let mut cache = HashMap::new();
    for c in lines("units/content_guard.jsonl") {
        let (idx, _) = ctx(&mut cache, &c);
        let a = &c["args"];
        let absorb = wordset(&a[2]);
        let open = a[3].as_i64().unwrap_or(0) != 0;
        let got = stages::content_guard(config(), &strs(&a[0]), scores_from(&a[1]), &idx, &absorb, open);
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &scores_json(&got));
    }
    t.finish();
}

#[test]
fn strip_greeting() {
    let mut t = Tally::new("strip_greeting");
    let mut cache = HashMap::new();
    for c in lines("units/strip_greeting.jsonl") {
        let (idx, lex) = ctx(&mut cache, &c);
        let a = &c["args"];
        let absorb = wordset(&a[1]);
        let got = stages::strip_greeting(config(), &strs(&a[0]), &idx, &absorb, &idx.known, lex.as_ref().map(|l| &l.words));
        let got = match got {
            None => json!([]),
            Some((rest, sc)) => json!([rest, scores_json(&sc)]),
        };
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &got);
    }
    t.finish();
}

#[test]
fn polarity_guard() {
    let mut t = Tally::new("polarity_guard");
    for c in lines("units/polarity_guard.jsonl") {
        let a = &c["args"];
        let got = stages::polarity_guard(config(), &strs(&a[0]), scores_from(&a[1]));
        t.check(|| format!("{}", c["ctx"]), &c["expect"], &scores_json(&got));
    }
    t.finish();
}

#[test]
fn slots() {
    let mut t = Tally::new("slots_for");
    for c in lines("units/slots_for.jsonl") {
        let a = &c["args"];
        let phrase = a.get(2).map(to_val).unwrap_or(Val::Int(0));
        let got = slots_for(config(), a[0].as_str().unwrap_or(""), &to_val(&a[1]), &phrase).unwrap();
        t.check(|| format!("{}", a[0]), &c["expect"], &j(&Val::Map(got)));
    }
    t.finish();
}

#[test]
fn resolve() {
    let mut t = Tally::new("resolve_entity");
    let env = Env { nothing: Val::Opaque(0) };
    for c in lines("units/resolve_entity.jsonl") {
        let a = &c["args"];
        let got = resolve_entity(config(), &env, a[0].as_str().unwrap(), &scoped(&a[1]));
        t.check(|| format!("{} list {}", a[0], c["list_no"]), &c["expect"], &j(&Val::Map(got)));
    }
    t.finish();
}

#[allow(dead_code)]
fn _unused(_: VMap) {}
