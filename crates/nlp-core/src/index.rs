//! `:build_index` / `:index_for` (the phrase index of one profile set) and `:lexicon` (the item
//! lexicon of one menu pool).

use std::collections::HashMap;

use crate::config::{Config, WordSet};
use crate::text::{lc, tokens};
use crate::val::{Val, VMap, cmp_ci, eq_ci};
use crate::{Error, Result};

/// A sorted, de-duplicated token set in MOO map-key order.
#[derive(Debug, Clone, Default)]
pub struct TokSet(Vec<String>);

impl TokSet {
    pub fn insert(&mut self, t: &str) {
        match self.0.binary_search_by(|x| cmp_ci(x, t)) {
            Ok(_) => {}
            Err(i) => self.0.insert(i, t.to_string()),
        }
    }
    pub fn contains(&self, t: &str) -> bool {
        self.0.binary_search_by(|x| cmp_ci(x, t)).is_ok()
    }
    pub fn iter(&self) -> impl Iterator<Item = &String> {
        self.0.iter()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct Phrase {
    /// the phrase's tokens less filler (a set: `tm`)
    pub toks: TokSet,
    /// the sum of the tokens' weights
    pub wsum: f64,
    /// the authored text
    pub text: String,
    /// the opening question word, or ""
    pub wh: String,
}

#[derive(Debug, Clone)]
pub struct IntentEntry {
    pub id: String,
    pub phrases: Vec<Phrase>,
    pub prior: f64,
    /// `prof["speech_act"] ! ANY => ""`
    pub act: Val,
}

/// The index of one merged ("full") profile set.
#[derive(Debug, Clone)]
pub struct Index {
    pub n: usize,
    /// token -> weight (keys lower-case)
    pub idf: HashMap<String, f64>,
    /// idf keys in MOO order
    pub vocab: Vec<String>,
    /// intents that have at least one usable phrase, in MOO key order
    pub intents: Vec<IntentEntry>,
    by_id: HashMap<String, usize>,
    /// token -> (intent index, phrase index from 0)
    pub post: HashMap<String, Vec<(usize, usize)>>,
    /// first letter -> vocabulary words of four letters or more, in vocab order
    pub by_letter: HashMap<char, Vec<String>>,
    /// idf keys + common words + filler + cardinals + pos/neg words
    pub known: WordSet,
    /// the merged profile set itself (for topics, slot placeholders and `maphaskey(full, ...)`)
    pub full: VMap,
}

const WH: [&str; 6] = ["who", "where", "what", "how", "when", "why"];

/// MOO `for x in (v)`: a list's elements or a map's values; anything else is E_TYPE.
pub fn moo_iter(v: &Val) -> Result<Vec<&Val>> {
    match v {
        Val::List(l) => Ok(l.iter().collect()),
        Val::Map(m) => Ok(m.iter().map(|(_, v)| v).collect()),
        Val::Str(_) => Err(Error::Type("strings are not iterable; convert to list first".into())),
        _ => Err(Error::Type("value is not iterable".into())),
    }
}

impl Index {
    pub fn intent(&self, id: &str) -> Option<usize> {
        self.by_id.get(&lc(id)).copied()
    }
    pub fn has_profile(&self, id: &str) -> bool {
        self.full.has_str(id)
    }
    pub fn weight(&self, t: &str) -> Option<f64> {
        self.idf.get(t).or_else(|| self.idf.get(&lc(t))).copied()
    }

    /// `:build_index(profiles)` followed by the `by_letter`/`known` steps of `:index_for`.
    pub fn build(cfg: &Config, full: VMap) -> Result<Index> {
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut intents = Vec::new();
        for (id, prof) in full.iter() {
            let (Some(id), Val::Map(prof)) = (id.as_str(), prof) else { continue };
            let mut list = Vec::new();
            let mut seen = TokSet::default();
            let phrases = match prof.get_str("phrases") {
                Some(p) => moo_iter(p)?,
                None => Vec::new(),
            };
            for phrase in phrases {
                let Some(phrase) = phrase.as_str() else { continue };
                if cfg.drop_phrases.contains(phrase) {
                    continue;
                }
                let ptk = tokens(cfg, phrase);
                let mut tm = TokSet::default();
                for t in &ptk {
                    if !cfg.filler.contains(t) {
                        tm.insert(t);
                    }
                }
                if tm.is_empty() {
                    continue;
                }
                let wh = match ptk.first() {
                    Some(f) if WH.iter().any(|w| eq_ci(w, f)) => f.clone(),
                    _ => String::new(),
                };
                for t in tm.iter() {
                    seen.insert(t);
                }
                list.push(Phrase { toks: tm, wsum: 0.0, text: phrase.to_string(), wh });
            }
            if list.is_empty() {
                continue;
            }
            let prior = match prof.get_str("prior") {
                Some(p) => p.as_num().map(|p| p.min(0.1).max(-0.1)).unwrap_or(0.0),
                None => 0.0,
            };
            let act = prof.get_str("speech_act").cloned().unwrap_or_else(|| Val::str(""));
            for t in seen.iter() {
                *df.entry(lc(t)).or_insert(0) += 1;
            }
            intents.push(IntentEntry { id: id.to_string(), phrases: list, prior, act });
        }
        let n = intents.len();
        let mut idf: HashMap<String, f64> = HashMap::new();
        for (t, k) in &df {
            idf.insert(t.clone(), (1.0 + n as f64 / *k as f64).ln());
        }
        idf.insert("xslotx".into(), cfg.slot_weight);
        let mut post: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (ii, it) in intents.iter_mut().enumerate() {
            for (pi, e) in it.phrases.iter_mut().enumerate() {
                let mut w = 0.0;
                for t in e.toks.iter() {
                    w += idf[&lc(t)];
                    post.entry(lc(t)).or_default().push((ii, pi));
                }
                e.wsum = w;
            }
        }
        let mut vocab: Vec<String> = idf.keys().cloned().collect();
        vocab.sort_by(|a, b| cmp_ci(a, b));
        let mut by_letter: HashMap<char, Vec<String>> = HashMap::new();
        for t in &vocab {
            if t.chars().count() >= 4 && t != "xslotx" {
                let c = t.chars().next().unwrap();
                let c = c.to_lowercase().next().unwrap_or(c);
                by_letter.entry(c).or_default().push(t.clone());
            }
        }
        let mut known: WordSet = vocab.iter().collect();
        for s in [&cfg.common_words, &cfg.filler, &cfg.pos_words, &cfg.neg_words] {
            for w in s.iter() {
                known.insert(w);
            }
        }
        for w in cfg.cardinals.keys() {
            known.insert(w);
        }
        let by_id = intents.iter().enumerate().map(|(i, e)| (lc(&e.id), i)).collect();
        Ok(Index { n, idf, vocab, intents, by_id, post, by_letter, known, full })
    }
}

/// `match()`'s profile set: the NPC's own, plus `.extra_phrases` for intents it already has,
/// plus `.move_profiles` when there is a menu and it has `buy`.
pub fn merge_profiles(cfg: &Config, profiles: &VMap, has_menu: bool) -> Result<VMap> {
    let mut full = profiles.clone();
    for (id, extra) in &cfg.extra_phrases {
        if let Some(p) = full.get_str(id) {
            let Val::Map(p) = p else {
                return Err(Error::Type(format!("profile {id} is not a map")));
            };
            let mut p = p.clone();
            let mut phrases: Vec<Val> = match p.get_str("phrases") {
                Some(Val::List(l)) => l.clone(),
                Some(_) => return Err(Error::Type(format!("phrases of {id} is not a list"))),
                None => Vec::new(),
            };
            phrases.extend(extra.iter().cloned());
            p.set("phrases", Val::List(phrases));
            full.set(id, Val::Map(p));
        }
    }
    if has_menu && full.has_str("buy") {
        for (id, p) in cfg.move_profiles.iter() {
            if let Some(ids) = id.as_str() {
                if !full.has_str(ids) {
                    full.insert(id.clone(), p.clone());
                }
            }
        }
    }
    Ok(full)
}

/// One lexicon term: its tokens, its key and its pool entry.
#[derive(Debug, Clone)]
pub struct Term {
    pub toks: Vec<String>,
    pub key: Val,
    pub entry: Val,
}

/// `:lexicon(pool)`.
#[derive(Debug, Clone, Default)]
pub struct Lexicon {
    /// longest first; equal lengths in pool order
    pub terms: Vec<Term>,
    /// significant word -> keys, in MOO key order of the words
    pub heads: Vec<(String, Vec<Val>)>,
    /// toliteral(key) -> the last entry with that key
    pub entries: HashMap<String, Val>,
    /// every token of every surface
    pub words: WordSet,
    /// `words` in MOO key order (for absorb/known iteration and the units)
    pub word_list: Vec<String>,
}

impl Lexicon {
    pub fn build(cfg: &Config, pool: &Val) -> Result<Lexicon> {
        let mut terms: Vec<Term> = Vec::new();
        let mut heads: Vec<(String, Vec<Val>)> = Vec::new();
        let mut entries = HashMap::new();
        let mut words = TokSet::default();
        for e in moo_iter(pool)? {
            let (surface, key, entry) = match e {
                Val::Str(s) => (
                    s.clone(),
                    e.clone(),
                    Val::List(vec![e.clone(), e.clone(), Val::Int(0), e.clone()]),
                ),
                Val::List(l) if l.len() >= 4 && matches!(l[0], Val::Str(_)) => {
                    (l[0].as_str().unwrap().to_string(), l[1].clone(), e.clone())
                }
                _ => continue,
            };
            let tk = tokens(cfg, &surface);
            let mut sig: Vec<String> = Vec::new();
            for t in &tk {
                words.insert(t);
                if !(cfg.item_stopwords.contains(t) || cfg.measure_words.contains(t))
                    && !sig.iter().any(|s| eq_ci(s, t))
                {
                    sig.push(t.clone());
                }
            }
            if sig.is_empty() {
                continue;
            }
            entries.insert(key.literal_ci(), entry.clone());
            let mut i = 0;
            while i < terms.len() && terms[i].toks.len() >= tk.len() {
                i += 1;
            }
            terms.insert(i, Term { toks: tk, key: key.clone(), entry });
            for t in sig {
                match heads.binary_search_by(|(h, _)| cmp_ci(h, &t)) {
                    Ok(p) => {
                        if !heads[p].1.iter().any(|k| k.moo_eq(&key)) {
                            heads[p].1.push(key.clone());
                        }
                    }
                    Err(p) => heads.insert(p, (t, vec![key.clone()])),
                }
            }
        }
        let word_list: Vec<String> = words.iter().cloned().collect();
        Ok(Lexicon { terms, heads, entries, words: word_list.iter().collect(), word_list })
    }

    pub fn entry_for(&self, key: &Val) -> Option<&Val> {
        self.entries.get(&key.literal_ci())
    }
}

impl Val {
    /// A map key for `toliteral(key)` that collides exactly when MOO's would (MOO map keys are
    /// case-insensitive strings, so the literal is folded).
    pub fn literal_ci(&self) -> String {
        lc(&self.literal())
    }
}
