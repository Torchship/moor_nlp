//! The matcher's tables and dials: the properties of `$intent_matcher` other than its caches
//! and logs. Built from the MOO map of those properties (the native layer reads them from the
//! object) or from the JSON export in `fixtures/config.json`.

use std::collections::{HashMap, HashSet};

use crate::text::lc;
use crate::val::{Val, VMap};
use crate::{Error, Result};

/// A case-insensitive word set (MOO `maphaskey` / `in` on strings).
#[derive(Debug, Clone, Default)]
pub struct WordSet(HashSet<String>);

impl WordSet {
    pub fn contains(&self, w: &str) -> bool {
        if self.0.is_empty() {
            return false;
        }
        if w.bytes().any(|b| b.is_ascii_uppercase()) || !w.is_ascii() {
            self.0.contains(&lc(w))
        } else {
            self.0.contains(w)
        }
    }
    pub fn insert(&mut self, w: &str) {
        self.0.insert(lc(w));
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = &String> {
        self.0.iter()
    }
}

impl<S: AsRef<str>> FromIterator<S> for WordSet {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        let mut s = WordSet::default();
        for w in iter {
            s.insert(w.as_ref());
        }
        s
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub version: String,
    pub rev: i64,
    /// word -> replacement words (`dont` -> `do not`)
    pub slang: HashMap<String, Vec<String>>,
    pub canon: HashMap<String, String>,
    pub stem_exceptions: WordSet,
    pub filler: WordSet,
    pub function_words: WordSet,
    pub common_words: WordSet,
    pub social_intents: Vec<String>,
    pub side_effect_intents: Vec<String>,
    pub act_verbs: WordSet,
    pub polite_words: WordSet,
    pub pos_words: WordSet,
    pub neg_words: WordSet,
    pub repeat_vocab: WordSet,
    pub repeat_cues: WordSet,
    /// intent -> profile map, added when a menu is present and the set has `buy`
    pub move_profiles: VMap,
    /// (phrase tokens, item word) in the map's key order
    pub item_slang: Vec<(Vec<String>, String)>,
    pub item_stopwords: WordSet,
    pub measure_words: WordSet,
    pub drop_phrases: WordSet,
    /// word -> value, in key order (values are MOO ints)
    pub cardinals: HashMap<String, i64>,
    /// intent -> extra phrases (key order), appended to intents the set already has
    pub extra_phrases: Vec<(String, Vec<Val>)>,
    pub transaction_verbs: Vec<(String, String)>,
    pub transaction_verb_set: WordSet,
    pub intent_families: Vec<Vec<String>>,
    pub exact_lines: HashMap<String, String>,
    pub one_word_ok: WordSet,
    pub guard_intents: Vec<String>,
    pub threshold: f64,
    pub beta: f64,
    pub slot_weight: f64,
    pub ambiguity_ratio: f64,
    pub clarify_floor: f64,
    pub unknown_weight: f64,
    pub max_fixes: i64,
    pub cache_max: usize,
    /// rev 18 context rules: word -> marked (a line of these words, one marked, is an
    /// acknowledgement just after the NPC answered)
    pub ack_words: HashMap<String, bool>,
    /// word -> marked: a price question of these words alone asks about the last order
    pub back_ref_words: HashMap<String, bool>,
}

/// `[word -> truthy]` (a MOO map); a missing property is an empty map, so the rule never fires.
fn marked_words(m: &VMap, k: &str) -> HashMap<String, bool> {
    let mut out = HashMap::new();
    if let Some(Val::Map(s)) = m.get_str(k) {
        for (w, v) in s.iter() {
            if let Some(w) = w.as_str() {
                out.insert(lc(w), v.truthy());
            }
        }
    }
    out
}

fn need<'a>(m: &'a VMap, k: &str) -> Result<&'a Val> {
    m.get_str(k).ok_or_else(|| Error::Config(format!("missing property {k}")))
}

fn num(m: &VMap, k: &str) -> Result<f64> {
    need(m, k)?
        .as_num()
        .ok_or_else(|| Error::Config(format!("{k} is not a number")))
}

fn int(m: &VMap, k: &str) -> Result<i64> {
    match need(m, k)? {
        Val::Int(i) => Ok(*i),
        Val::Float(f) => Ok(*f as i64),
        _ => Err(Error::Config(format!("{k} is not an integer"))),
    }
}

fn str_list(v: &Val) -> Vec<String> {
    match v {
        Val::List(l) => l.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        Val::Map(m) => m.keys().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        Val::Str(s) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// A set from a MOO map (its keys) or list (its elements).
fn word_set(m: &VMap, k: &str) -> WordSet {
    m.get_str(k).map(|v| str_list(v).into_iter().collect()).unwrap_or_default()
}

fn opt_str_list(m: &VMap, k: &str) -> Vec<String> {
    m.get_str(k).map(str_list).unwrap_or_default()
}

impl Config {
    /// From the MOO map `[prop -> value]` of `$intent_matcher`'s properties.
    pub fn from_map(m: &VMap) -> Result<Config> {
        let mut slang = HashMap::new();
        if let Some(Val::Map(s)) = m.get_str("slang") {
            for (k, v) in s.iter() {
                if let Some(k) = k.as_str() {
                    let words = match v {
                        Val::List(l) => l.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
                        Val::Str(s) => vec![s.clone()],
                        _ => continue,
                    };
                    slang.insert(lc(k), words);
                }
            }
        }
        let mut canon = HashMap::new();
        if let Some(Val::Map(s)) = m.get_str("canon") {
            for (k, v) in s.iter() {
                if let (Some(k), Some(v)) = (k.as_str(), v.as_str()) {
                    canon.insert(lc(k), v.to_string());
                }
            }
        }
        let mut cardinals = HashMap::new();
        if let Some(Val::Map(s)) = m.get_str("cardinals") {
            for (k, v) in s.iter() {
                if let (Some(k), Some(v)) = (k.as_str(), v.as_int()) {
                    cardinals.insert(lc(k), v);
                }
            }
        }
        let mut item_slang = Vec::new();
        if let Some(Val::Map(s)) = m.get_str("item_slang") {
            for (phrase, word) in s.iter() {
                if let (Some(p), Some(w)) = (phrase.as_str(), word.as_str()) {
                    // explode(phrase, " "): split on spaces, empty pieces dropped
                    let pt: Vec<String> =
                        p.split(' ').filter(|x| !x.is_empty()).map(str::to_string).collect();
                    item_slang.push((pt, w.to_string()));
                }
            }
        }
        let mut extra_phrases = Vec::new();
        if let Some(Val::Map(s)) = m.get_str("extra_phrases") {
            for (id, ph) in s.iter() {
                if let (Some(id), Some(l)) = (id.as_str(), ph.as_list()) {
                    extra_phrases.push((id.to_string(), l.to_vec()));
                }
            }
        }
        let mut transaction_verbs = Vec::new();
        if let Some(Val::Map(s)) = m.get_str("transaction_verbs") {
            for (k, v) in s.iter() {
                if let (Some(k), Some(v)) = (k.as_str(), v.as_str()) {
                    transaction_verbs.push((k.to_string(), v.to_string()));
                }
            }
        }
        let transaction_verb_set = transaction_verbs.iter().map(|(k, _)| k.as_str()).collect();
        let mut intent_families = Vec::new();
        if let Some(Val::List(f)) = m.get_str("intent_families") {
            for fam in f {
                intent_families.push(str_list(fam));
            }
        }
        let mut exact_lines = HashMap::new();
        if let Some(Val::Map(s)) = m.get_str("exact_lines") {
            for (k, v) in s.iter() {
                if let (Some(k), Some(v)) = (k.as_str(), v.as_str()) {
                    exact_lines.insert(lc(k), v.to_string());
                }
            }
        }
        let move_profiles = match m.get_str("move_profiles") {
            Some(Val::Map(p)) => p.clone(),
            _ => VMap::new(),
        };
        Ok(Config {
            version: m.get_str("version").and_then(Val::as_str).unwrap_or("").to_string(),
            rev: m.get_str("rev").and_then(Val::as_int).unwrap_or(0),
            slang,
            canon,
            stem_exceptions: word_set(m, "stem_exceptions"),
            filler: word_set(m, "filler"),
            function_words: word_set(m, "function_words"),
            common_words: word_set(m, "common_words"),
            social_intents: opt_str_list(m, "social_intents"),
            side_effect_intents: opt_str_list(m, "side_effect_intents"),
            act_verbs: word_set(m, "act_verbs"),
            polite_words: word_set(m, "polite_words"),
            pos_words: word_set(m, "pos_words"),
            neg_words: word_set(m, "neg_words"),
            repeat_vocab: word_set(m, "repeat_vocab"),
            repeat_cues: word_set(m, "repeat_cues"),
            move_profiles,
            item_slang,
            item_stopwords: word_set(m, "item_stopwords"),
            measure_words: word_set(m, "measure_words"),
            drop_phrases: word_set(m, "drop_phrases"),
            cardinals,
            extra_phrases,
            transaction_verbs,
            transaction_verb_set,
            intent_families,
            exact_lines,
            one_word_ok: word_set(m, "one_word_ok"),
            guard_intents: opt_str_list(m, "guard_intents"),
            threshold: num(m, "threshold")?,
            beta: num(m, "beta")?,
            slot_weight: num(m, "slot_weight")?,
            ambiguity_ratio: num(m, "ambiguity_ratio")?,
            clarify_floor: num(m, "clarify_floor")?,
            unknown_weight: num(m, "unknown_weight")?,
            max_fixes: int(m, "max_fixes")?,
            cache_max: m.get_str("cache_max").and_then(Val::as_int).unwrap_or(40).max(1) as usize,
            ack_words: marked_words(m, "ack_words"),
            back_ref_words: marked_words(m, "back_ref_words"),
        })
    }

    /// From the JSON export (`fixtures/config.json`).
    pub fn from_json(j: &serde_json::Value) -> Result<Config> {
        match crate::json::to_val(j) {
            Val::Map(m) => Config::from_map(&m),
            _ => Err(Error::Config("config JSON is not an object".into())),
        }
    }

    /// The names of the `$intent_matcher` properties this reads.
    pub const PROPERTIES: &'static [&'static str] = &[
        "version", "rev", "slang", "canon", "stem_exceptions", "filler", "function_words",
        "common_words", "social_intents", "side_effect_intents", "act_verbs", "polite_words",
        "pos_words", "neg_words", "repeat_vocab", "repeat_cues", "move_profiles", "item_slang",
        "item_stopwords", "measure_words", "drop_phrases", "cardinals", "extra_phrases",
        "transaction_verbs", "intent_families", "exact_lines", "one_word_ok", "guard_intents",
        "threshold", "beta", "slot_weight", "ambiguity_ratio", "clarify_floor", "unknown_weight",
        "max_fixes", "cache_max", "ack_words", "back_ref_words",
    ];

    /// `:words_only(words, set)`: every word is in <set> and at least one is marked.
    pub fn words_only<S: AsRef<str>>(words: &[S], set: &HashMap<String, bool>) -> bool {
        let mut marked = false;
        for w in words {
            match set.get(&lc(w.as_ref())) {
                None => return false,
                Some(m) => marked |= *m,
            }
        }
        marked
    }

    pub fn is_cardinal(&self, w: &str) -> bool {
        self.cardinals.contains_key(&lc(w))
    }
    pub fn cardinal(&self, w: &str) -> Option<i64> {
        self.cardinals.get(&lc(w)).copied()
    }
    pub fn is_social(&self, id: &str) -> bool {
        crate::val::in_strs(id, &self.social_intents) > 0
    }
    pub fn is_side_effect(&self, id: &str) -> bool {
        crate::val::in_strs(id, &self.side_effect_intents) > 0
    }
    pub fn exact_line(&self, whole: &str) -> Option<&String> {
        self.exact_lines.get(&lc(whole))
    }

    /// `:same_family(a, b)`.
    pub fn same_family(&self, a: &str, b: &str) -> bool {
        self.intent_families
            .iter()
            .any(|f| crate::val::in_strs(a, f) > 0 && crate::val::in_strs(b, f) > 0)
    }
}
