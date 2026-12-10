//! `:match`, `:slots_for`, `:resolve_entity`: the matcher's entry points, with the index and
//! lexicon caches of `:index_for` / `:lexicon_for`.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use crate::config::{Config, WordSet};
use crate::index::{Index, Lexicon, merge_profiles, moo_iter};
use crate::stages::{
    Absorb, Item, content_guard, correct, find_items, negated, polarity_guard, score_tokens,
    strip_greeting,
};
use crate::text::{entity_words, lowercase_ascii, strip_chars, tokens, words};
use crate::val::{Val, VMap, all_digits, eq_ci, in_strs, index_ci, moo_toint};
use crate::{Error, Result};

/// One element of the `scoped` list, as the boundary layer saw it.
#[derive(Debug, Clone)]
pub struct Scoped {
    /// the element itself (an object, or whatever the caller put in the list)
    pub obj: Val,
    /// `$recycler:valid(o)`
    pub valid: bool,
    /// `o.name ! ANY => ""`, when it is a string
    pub name: Option<String>,
    /// `this:entity_labels(o)`; None until the caller has fetched them
    pub labels: Option<Vec<String>>,
}

/// What a match needs from the world, beyond its arguments.
pub struct Env {
    /// `$nothing`, as a value
    pub nothing: Val,
}

/// A match that finished, or one that needs the scoped objects' labels to finish.
#[derive(Debug)]
pub enum Outcome {
    Done(VMap),
    NeedLabels,
}

/// A bounded cache of built indexes and lexicons, keyed by a content hash.
struct Lru<T> {
    map: HashMap<u64, (Arc<T>, u64)>,
    tick: u64,
    max: usize,
}

impl<T> Lru<T> {
    fn new(max: usize) -> Self {
        Lru { map: HashMap::new(), tick: 0, max: max.max(1) }
    }
    fn get(&mut self, k: u64) -> Option<Arc<T>> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&k).map(|(v, at)| {
            *at = t;
            v.clone()
        })
    }
    fn put(&mut self, k: u64, v: Arc<T>) {
        self.tick += 1;
        self.map.insert(k, (v, self.tick));
        while self.map.len() > self.max {
            let oldest = *self.map.iter().min_by_key(|(_, (_, at))| *at).unwrap().0;
            self.map.remove(&oldest);
        }
    }
}

/// The answer of a semantic rescuer for one line.
#[derive(Debug, Clone)]
pub struct Rescue {
    /// the nearest intent (or "NONE" when the out-of-scope sink won)
    pub intent: String,
    /// its cosine, and the runner-up's
    pub score: f64,
    pub second: f64,
    /// the authored phrase that was nearest
    pub phrase: String,
    /// whether it passed the thresholds (and the side-effect rules)
    pub accepted: bool,
    /// why not, when it did not
    pub reason: String,
    pub ms: f64,
}

/// A second opinion for lines the lexical matcher could not place (implemented by
/// `nlp-embed`). It must never block for long: return None to stay lexical.
pub trait Rescuer: Send + Sync {
    fn rescue(&self, line: &str, full: &VMap, negated: bool, cfg: &Config) -> Option<Rescue>;
}

/// The matcher: a config and its caches. Cheap to share between threads.
pub struct Matcher {
    pub cfg: Arc<Config>,
    indexes: Mutex<Lru<Index>>,
    lexicons: Mutex<Lru<Lexicon>>,
    /// the semantic stage; None gives the MOO matcher's answers exactly
    pub rescuer: Option<Arc<dyn Rescuer>>,
}

pub fn hash_val(v: &Val) -> u64 {
    let mut h = DefaultHasher::new();
    v.moo_hash(&mut h);
    h.finish()
}

struct AbsorbSet<'a> {
    lex: Option<&'a WordSet>,
    names: WordSet,
}
impl Absorb for AbsorbSet<'_> {
    fn absorbs(&self, t: &str) -> bool {
        self.lex.is_some_and(|l| l.contains(t)) || self.names.contains(t)
    }
}

fn row(intent: &str, score: f64, phrase: &str, act: Val, topic: Val) -> VMap {
    let mut m = VMap::new();
    m.set("intent", intent);
    m.set("score", score);
    m.set("phrase", phrase);
    m.set("speech_act", act);
    m.set("topic", topic);
    m
}

impl Matcher {
    pub fn new(cfg: Config) -> Matcher {
        let max = cfg.cache_max;
        Matcher {
            cfg: Arc::new(cfg),
            indexes: Mutex::new(Lru::new(max)),
            lexicons: Mutex::new(Lru::new(max)),
            rescuer: None,
        }
    }

    /// The same matcher with a semantic stage after the lexical one.
    pub fn with_rescuer(mut self, r: Arc<dyn Rescuer>) -> Matcher {
        self.rescuer = Some(r);
        self
    }

    /// `:index_for(full)`.
    pub fn index_for(&self, full: &VMap) -> Result<Arc<Index>> {
        let k = hash_val(&Val::Map(full.clone()));
        if let Some(i) = self.indexes.lock().get(k) {
            return Ok(i);
        }
        let idx = Arc::new(Index::build(&self.cfg, full.clone())?);
        self.indexes.lock().put(k, idx.clone());
        Ok(idx)
    }

    /// `:lexicon_for(pool)`.
    pub fn lexicon_for(&self, pool: &Val) -> Result<Arc<Lexicon>> {
        let k = hash_val(pool);
        if let Some(l) = self.lexicons.lock().get(k) {
            return Ok(l);
        }
        let lex = Arc::new(Lexicon::build(&self.cfg, pool)?);
        self.lexicons.lock().put(k, lex.clone());
        Ok(lex)
    }

    /// `:match(speech, profiles, scoped, options)`.
    pub fn match_speech(
        &self,
        env: &Env,
        speech: &Val,
        profiles: &Val,
        scoped: Option<&[Scoped]>,
        options: &Val,
    ) -> Result<Outcome> {
        let cfg = &*self.cfg;
        let t0 = Instant::now();
        let empty = VMap::new();
        let options = match options {
            Val::Map(m) => m,
            _ => &empty,
        };
        let Val::Map(profiles) = profiles else {
            return Err(Error::Type("profiles must be a map".into()));
        };
        let mut menu: Val = options.get_str("menu").cloned().unwrap_or(Val::List(vec![]));
        if !menu.truthy() {
            if let Some(Val::Map(st)) = options.get_str("slot_terms") {
                let mut acc = match &menu {
                    Val::List(l) => l.clone(),
                    _ => Vec::new(),
                };
                for (_, terms) in st.iter() {
                    if let Val::List(t) = terms {
                        acc.extend(t.iter().cloned());
                    }
                }
                menu = Val::List(acc);
            }
        }
        let has_menu = menu.truthy();
        let full = merge_profiles(cfg, profiles, has_menu)?;
        let idx = self.index_for(&full)?;
        let lex = if has_menu { Some(self.lexicon_for(&menu)?) } else { None };
        let known = &idx.known;
        let known2 = lex.as_ref().map(|l| &l.words);
        let speech_str = speech.as_str();
        let mut tk = speech_str.map(|s| tokens(cfg, s)).unwrap_or_default();
        let mut drop: Vec<String> = Vec::new();
        if let Some(d) = options.get_str("drop") {
            for d in moo_iter(d)? {
                if let Some(s) = d.as_str() {
                    drop.extend(tokens(cfg, s));
                }
            }
        }
        if !drop.is_empty() {
            tk.retain(|t| in_strs(t, &drop) == 0);
        }
        let (items, tk2): (Vec<Item>, Vec<String>) = match &lex {
            Some(l) => find_items(cfg, &tk, l, known, known2),
            None => (Vec::new(), tk),
        };
        let (mut tk, fixes) = correct(cfg, &tk2, &idx, known, known2);
        let mut sc = score_tokens(cfg, &tk, &idx);
        let mut absorb = AbsorbSet { lex: known2, names: WordSet::default() };
        if let Some(scoped) = scoped {
            for o in scoped {
                if let Some(n) = &o.name {
                    for t in tokens(cfg, n) {
                        absorb.names.insert(&t);
                    }
                }
            }
        }
        sc = content_guard(cfg, &tk, sc, &idx, &absorb, false);
        if let Some((rest, s2)) = strip_greeting(cfg, &tk, &idx, &absorb, known, known2) {
            tk = rest;
            sc = s2;
        }
        sc = polarity_guard(cfg, &tk, sc);
        let content: Vec<&String> = tk.iter().filter(|t| !cfg.filler.contains(t)).collect();
        let threshold = cfg.threshold;
        let mut reason = String::new();
        let mut forced = String::new();
        // exact lines
        let nf = &content;
        let mut whole = nf.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ");
        if nf.len() > 3
            && eq_ci(nf[nf.len() - 3], "and")
            && eq_ci(nf[nf.len() - 2], "you")
            && eq_ci(nf[nf.len() - 1], "are")
        {
            whole = "and you are".into();
        }
        if let Some(target) = cfg.exact_line(&whole) {
            if full.has_str(target) {
                forced = target.clone();
                reason = "set phrase".into();
            }
        }
        let negated = negated(cfg, &tk);
        let pos = tk.iter().filter(|t| cfg.pos_words.contains(t)).count();
        let neg = tk.iter().filter(|t| cfg.neg_words.contains(t)).count();
        let has_you = ["you", "your", "yours"].iter().any(|w| in_strs(w, &tk) > 0);
        let how = in_strs("how", &tk);
        let price_cue = ["price", "cost", "charge"].iter().any(|w| in_strs(w, &tk) > 0)
            || (how > 0 && how < tk.len() && eq_ci(&tk[how], "much"));
        let rep_cue = tk.iter().any(|t| cfg.repeat_cues.contains(t));
        let rep_only = rep_cue
            && content
                .iter()
                .all(|t| cfg.repeat_vocab.contains(t) || cfg.is_cardinal(t) || all_digits(t));
        let mut order: Option<Vec<Val>> = None;
        if items.is_empty() && rep_only && !negated && has_menu && full.has_str("buy") {
            let last = options.get_str("last_order").cloned().unwrap_or(Val::List(vec![]));
            if last.truthy() {
                let mut qty: i64 = 0;
                for t in &tk {
                    if all_digits(t) {
                        qty = moo_toint(t);
                    } else if !eq_ci(t, "another") && !eq_ci(t, "one") {
                        if let Some(c) = cfg.cardinal(t) {
                            qty = c;
                        }
                    }
                }
                if qty == 0
                    && (in_strs("another", &tk) > 0 || in_strs("one", &tk) > 0)
                    && !(in_strs("same", &tk) > 0 || in_strs("round", &tk) > 0)
                {
                    qty = 1;
                }
                let mut o = Vec::new();
                for e in moo_iter(&last)? {
                    let at = |i: usize| -> Result<Val> {
                        match e {
                            Val::List(l) => l.get(i - 1).cloned().ok_or(Error::Range("last_order entry".into())),
                            _ => Err(Error::Type("last_order entry is not a list".into())),
                        }
                    };
                    let q = if qty != 0 { Val::Int(qty.clamp(1, 20)) } else { at(4)? };
                    o.push(Val::List(vec![at(1)?, at(2)?, at(3)?, q]));
                }
                order = Some(o);
                forced = "repeat".into();
                reason = "repeat of the last order".into();
            } else {
                forced = "-buy".into();
                reason = "nothing to repeat".into();
            }
        } else if items.is_empty()
            && !negated
            && has_menu
            && full.has_str("price_query")
            && (price_cue || in_strs("owe", &tk) > 0)
            && options.get_str("last_order").is_some_and(Val::truthy)
            && Config::words_only(&content, &cfg.back_ref_words)
        {
            // rev 18: "how much was that?" names nothing but the last order
            order = Some(moo_iter(options.get_str("last_order").unwrap())?.into_iter().cloned().collect());
            forced = "price_query".into();
            reason = "price of the last order".into();
        } else if !items.is_empty() && price_cue && full.has_str("price_query") {
            forced = "price_query".into();
            reason = "price of a named item".into();
        } else if !items.is_empty() && !negated && full.has_str("buy") {
            let (top, tops) = sc.top().map(|(a, b)| (a.to_string(), b)).unwrap_or((String::new(), -1.0));
            let rest: Vec<&&String> = content
                .iter()
                .filter(|t| {
                    !eq_ci(t, "xslotx") && !cfg.is_cardinal(t) && !all_digits(t) && !cfg.measure_words.contains(t)
                })
                .collect();
            let top_is = |xs: &[&str]| xs.iter().any(|x| eq_ci(x, &top));
            if rest.is_empty()
                || top_is(&["buy", "repeat", ""])
                || (!top_is(&["price_query", "menu_query", "sell", "fence_sell", "gift_prefs"])
                    && tops < threshold + 0.15)
            {
                forced = "buy".into();
                reason = if rest.is_empty() { "bare menu item" } else { "menu item with a request" }.into();
            }
        }
        // rev 18: just after the NPC answered (options.context), a line of acknowledgement
        // words is an acknowledgement, unless the word scores already found a request
        if forced.is_empty()
            && items.is_empty()
            && matches!(options.get_str("context"), Some(Val::Map(c)) if !c.is_empty())
            && !tk.is_empty()
            && !has_you
            && (if content.is_empty() { Config::words_only(&tk, &cfg.ack_words) } else { Config::words_only(&content, &cfg.ack_words) })
        {
            let (top, tops) = sc.top().map(|(a, b)| (a.to_string(), b)).unwrap_or((String::new(), -1.0));
            if !(tops >= threshold && !eq_ci(&top, "NONE") && !cfg.is_social(&top)) {
                forced = "-ack".into();
                reason = "acknowledgement".into();
            }
        }
        if forced.is_empty() && full.has_str("insult") && full.has_str("compliment") && (pos > 0 || neg > 0) {
            let (top, tops) = sc.top().map(|(a, b)| (a.to_string(), b)).unwrap_or((String::new(), -1.0));
            let short = content.len() <= 5;
            if neg > pos
                && ((eq_ci(&top, "compliment") || eq_ci(&top, "NONE"))
                    || (tops < threshold + 0.1 && (has_you || short)))
            {
                forced = "insult".into();
                reason = "negative words".into();
            } else if pos > neg && !negated && tops < threshold && (has_you || content.len() <= 3) {
                forced = "compliment".into();
                reason = "positive words".into();
            }
        }
        // rank
        let act_of = |id: &str| -> Option<Val> { idx.intent(id).map(|i| idx.intents[i].act.clone()) };
        let topic_of = |id: &str| -> Val {
            match full.get_str(id) {
                Some(Val::Map(p)) => p.get_str("topic").cloned().unwrap_or(Val::str("")),
                _ => Val::str(""),
            }
        };
        let mut rows: Vec<VMap> = Vec::new();
        let mut row_scores: Vec<(String, f64)> = Vec::new();
        for (id, v) in sc.iter() {
            let mut i = 0;
            while i < rows.len()
                && (row_scores[i].1 > v.score
                    || (row_scores[i].1 == v.score && crate::val::cmp_ci(&row_scores[i].0, id).is_lt()))
            {
                i += 1;
            }
            rows.insert(i, row(id, v.score, &v.phrase, act_of(id).unwrap_or(Val::str("")), topic_of(id)));
            row_scores.insert(i, (id.clone(), v.score));
        }
        if !forced.is_empty() && !forced.starts_with('-') {
            let fs = (threshold + 0.2).max(sc.get(&forced).map_or(0.0, |s| s.score));
            let mut keep = Vec::new();
            let mut keep_s = Vec::new();
            for (r, s) in rows.into_iter().zip(row_scores.into_iter()) {
                if !eq_ci(&s.0, &forced) {
                    keep.push(r);
                    keep_s.push(s);
                }
            }
            rows = keep;
            row_scores = keep_s;
            rows.insert(
                0,
                row(
                    &forced,
                    fs,
                    &format!("(rule) {reason}"),
                    act_of(&forced).unwrap_or(Val::str("request")),
                    topic_of(&forced),
                ),
            );
            row_scores.insert(0, (forced.clone(), fs));
        }
        let none_row = || {
            let mut m = VMap::new();
            m.set("intent", "NONE");
            m.set("score", 0.0);
            m
        };
        let mut best: VMap = rows.first().cloned().unwrap_or_else(none_row);
        let second: VMap = rows.get(1).cloned().unwrap_or_default();
        let get_s = |m: &VMap, k: &str| m.get_str(k).and_then(Val::as_str).unwrap_or("").to_string();
        let get_f = |m: &VMap| m.get_str("score").and_then(Val::as_num).unwrap_or(0.0);
        let mut status = "MATCH";
        let mut clarify: i64 = 1;
        if forced == "-buy" {
            status = "NONE";
            rows.insert(
                0,
                row("buy", threshold - 0.01, &format!("(rule) {reason}"), Val::str("request"), Val::str("commerce")),
            );
            best = rows[0].clone();
        } else if forced == "-ack" {
            status = "NONE";
            clarify = 0;
        } else if rows.is_empty() || eq_ci(&get_s(&best, "intent"), "NONE") {
            status = "NONE";
            if reason.is_empty() {
                reason = "junk class".into();
            }
            clarify = 0;
        } else if !forced.is_empty() {
        } else if get_f(&best) < threshold {
            status = "NONE";
            reason = "below threshold".into();
            clarify = i64::from(get_f(&best) >= cfg.clarify_floor);
        } else if !second.is_empty()
            && get_f(&second) >= get_f(&best) * cfg.ambiguity_ratio
            && !eq_ci(&get_s(&second, "intent"), "NONE")
            && !cfg.same_family(&get_s(&best, "intent"), &get_s(&second, "intent"))
        {
            status = "AMBIGUOUS";
            reason = "top candidates too close".into();
        } else {
            reason = "matched".into();
        }
        let best_intent = get_s(&best, "intent");
        if negated && status != "NONE" && cfg.is_side_effect(&best_intent) {
            status = "NONE";
            reason = "request turned down".into();
            clarify = 0;
        }
        // Semantic rescue: only a lexical NONE/AMBIGUOUS that no rule decided, never over a MATCH.
        let mut semantic: Option<Rescue> = None;
        if status != "MATCH" && forced.is_empty() && reason != "request turned down" && !content.is_empty() {
            if let (Some(r), Some(line)) = (&self.rescuer, speech_str) {
                semantic = r.rescue(line, &full, negated, cfg);
            }
        }
        if let Some(s) = &semantic {
            if s.accepted {
                status = "MATCH";
                reason = "semantic".into();
                clarify = 1;
                let mut r = row(
                    &s.intent,
                    s.score,
                    &s.phrase,
                    act_of(&s.intent).unwrap_or(Val::str("")),
                    topic_of(&s.intent),
                );
                r.set("semantic", 1i64);
                rows.retain(|x| !eq_ci(x.get_str("intent").and_then(Val::as_str).unwrap_or(""), &s.intent));
                rows.insert(0, r.clone());
                best = r;
            }
        }
        let best_intent = get_s(&best, "intent");
        let mut result = VMap::new();
        result.set("status", status);
        result.set("intent", if status == "MATCH" { best_intent.as_str() } else { "NONE" });
        result.set("score", best.get_str("score").cloned().unwrap_or(Val::Float(0.0)));
        result.set("ranked", Val::List(rows.iter().take(5).cloned().map(Val::Map).collect()));
        result.set("runner_up", Val::Map(second));
        result.set("reason", reason.as_str());
        let mut item_vals = Vec::new();
        for it in &items {
            let e = |i: usize| -> Result<Val> {
                it.entry.index(i).cloned().ok_or_else(|| Error::Range("menu entry".into()))
            };
            item_vals.push(Val::List(vec![e(2)?, e(3)?, e(4)?, Val::Int(it.qty)]));
        }
        result.set("items", Val::List(item_vals));
        result.set("negated", Val::Int(i64::from(negated)));
        result.set("clarify", Val::Int(clarify));
        result.set("matcher", if semantic.as_ref().is_some_and(|s| s.accepted) { "v2+semantic" } else { "v2" });
        if let Some(s) = &semantic {
            let mut m = VMap::new();
            m.set("intent", s.intent.as_str());
            m.set("score", s.score);
            m.set("second", s.second);
            m.set("phrase", s.phrase.as_str());
            m.set("accepted", i64::from(s.accepted));
            m.set("reason", s.reason.as_str());
            m.set("ms", s.ms);
            result.set("semantic", Val::Map(m));
        }
        result.set("version", cfg.version.as_str());
        if forced == "repeat" || reason == "price of the last order" {
            result.set("items", Val::List(order.unwrap_or_default()));
        }
        if !fixes.is_empty() {
            result.set(
                "fixes",
                Val::Map(VMap::from_pairs(fixes.iter().map(|(a, b)| (Val::str(a.as_str()), Val::str(b.as_str()))))),
            );
        }
        if status == "MATCH" {
            let profile = full.get_str(&best_intent).cloned().unwrap_or(Val::Map(VMap::new()));
            let phrase = best.get_str("phrase").cloned().unwrap_or(Val::str(""));
            let mut slots = slots_for(cfg, speech_str.unwrap_or(""), &profile, &phrase)?;
            let mut entities = VMap::new();
            let result_items = result.get_str("items").cloned().unwrap_or(Val::List(vec![]));
            let phrase_s = phrase.as_str().unwrap_or("");
            if let Some(scoped) = scoped {
                if !scoped.is_empty()
                    && !result_items.truthy()
                    && index_ci(phrase_s, "<") > 0
                    && in_strs(&best_intent, &["repeat", "price_query", "menu_query"]) == 0
                {
                    for (slotname, v) in slots.iter() {
                        let sn = slotname.as_str().unwrap_or("");
                        if in_strs(sn, &["quantity", "raw"]) == 0 {
                            if let Some(q) = v.as_str().filter(|q| !q.is_empty()) {
                                if scoped.iter().any(|o| o.valid && o.labels.is_none()) {
                                    return Ok(Outcome::NeedLabels);
                                }
                                entities.insert(slotname.clone(), Val::Map(resolve_entity(cfg, env, q, scoped)));
                            }
                        }
                    }
                }
            }
            if let Some(first) = result_items.index(1) {
                slots.set("item", first.index(3).cloned().ok_or(Error::Range("item".into()))?);
                slots.set("quantity", first.index(4).cloned().ok_or(Error::Range("item".into()))?);
            }
            let q = slots.get_str("quantity").cloned().unwrap_or(Val::Int(1));
            result.set("slots", Val::Map(slots));
            result.set("entities", Val::Map(entities));
            result.set("quantity", q);
        }
        result.set("ms", Val::Int(t0.elapsed().as_millis() as i64));
        if options.get_str("debug").is_some_and(Val::truthy) {
            result.set("tokens", Val::strs(&tk));
        }
        Ok(Outcome::Done(result))
    }
}

const ARTICLES: [&str; 11] = ["me", "my", "the", "a", "an", "some", "of", "this", "that", "these", "those"];

/// `:slots_for(text, profile, phrase)`.
pub fn slots_for(cfg: &Config, text: &str, profile: &Val, phrase: &Val) -> Result<VMap> {
    const DROP: [&str; 13] =
        ["hey", "hi", "hello", "please", "nexa", "friend", "buddy", "mate", "pal", "sir", "maam", "boss", "chief"];
    const TRADE: [&str; 12] =
        ["buy", "purchase", "acquire", "order", "get", "serve", "give", "sell", "take", "grab", "want", "gimme"];
    let mut ws: Vec<String> = Vec::new();
    for w in words(&lowercase_ascii(text)) {
        let w = strip_chars(&w, "?!.,;:\"");
        if !w.is_empty() && in_strs(&w, &DROP) == 0 {
            ws.push(w);
        }
    }
    let mut anchor: Option<String> = None;
    if let Some(p) = phrase.as_str() {
        let at = index_ci(p, "<");
        if at > 0 {
            let prefix: String = p.chars().take(at - 1).collect();
            for w in words(&prefix) {
                if in_strs(&w, &["me", "my", "the", "a", "an", "some", "of", "this", "that", "you", "i", "these", "those"]) == 0 {
                    anchor = Some(w);
                }
            }
        }
    }
    let n = ws.len();
    let mut start = 1usize;
    let mut found = false;
    if let Some(a) = &anchor {
        for j in 1..=n {
            if eq_ci(&ws[j - 1], a) {
                start = j + 1;
                found = true;
            }
        }
    }
    if !found {
        for j in 1..=n {
            if in_strs(&ws[j - 1], &TRADE) > 0 {
                start = j + 1;
            }
        }
    }
    while start <= n && in_strs(&ws[start - 1], &ARTICLES) > 0 {
        start += 1;
    }
    let mut quantity: i64 = 1;
    if start <= n {
        if let Some(c) = cfg.cardinal(&ws[start - 1]) {
            quantity = c;
            start += 1;
        } else if all_digits(&ws[start - 1]) {
            quantity = moo_toint(&ws[start - 1]);
            start += 1;
        }
    }
    let mut placeholder: Option<String> = None;
    let phrases = match profile {
        Val::Map(p) => p.get_str("phrases").cloned(),
        _ => None,
    };
    if let Some(ph) = phrases {
        for p in moo_iter(&ph)? {
            let Some(p) = p.as_str() else {
                return Err(Error::Type("match() needs a string".into()));
            };
            if let Some(name) = first_placeholder(p) {
                placeholder = Some(name);
                break;
            }
        }
    }
    let mut slots = VMap::new();
    if let Some(ph) = placeholder {
        if start <= n {
            slots.set(&ph, ws[start - 1..].join(" "));
        }
    }
    slots.set("quantity", Val::Int(quantity.clamp(1, 20)));
    slots.set("raw", text);
    Ok(slots)
}

/// The name in the first `<name>` of a phrase (MOO `match(phrase, "<%([a-z_]+%)>")`, which is
/// case-insensitive).
pub fn first_placeholder(p: &str) -> Option<String> {
    let b = p.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphabetic() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 1 && j < b.len() && b[j] == b'>' {
                return Some(p[i + 1..j].to_string());
            }
        }
        i += 1;
    }
    None
}

/// `:resolve_entity(query, scoped)` (labels must be present for valid objects).
pub fn resolve_entity(cfg: &Config, env: &Env, query: &str, scoped: &[Scoped]) -> VMap {
    let q = entity_words(cfg, query);
    let qs = q.join(" ");
    let mut rows: Vec<(Val, f64)> = Vec::new();
    let mut exact = 0usize;
    for o in scoped {
        if !o.valid {
            continue;
        }
        let mut best = 0.0f64;
        for label in o.labels.as_deref().unwrap_or(&[]) {
            let keys = entity_words(cfg, label);
            let ks = keys.join(" ");
            let mut hits = 0usize;
            let mut rare = false;
            for t in &q {
                if in_strs(t, &keys) > 0 {
                    hits += 1;
                    if t.chars().count() >= 4 {
                        rare = true;
                    }
                }
            }
            if hits > 0 {
                let mut s = hits as f64 / (q.len().min(keys.len()).max(1)) as f64;
                if index_ci(&ks, &qs) == 1 || index_ci(&qs, &ks) == 1 {
                    s = s.max(0.8);
                }
                if rare {
                    s = s.max(0.75);
                }
                if s > best {
                    best = s;
                }
            }
        }
        if best > 0.0 {
            let mut i = 0;
            while i < rows.len() && rows[i].1 >= best {
                i += 1;
            }
            rows.insert(i, (o.obj.clone(), best));
            if best >= 0.99 {
                exact += 1;
            }
        }
    }
    let ranked = Val::List(
        rows.iter()
            .map(|(o, s)| {
                let mut m = VMap::new();
                m.set("entity", o.clone());
                m.set("score", *s);
                Val::Map(m)
            })
            .collect(),
    );
    let mut m = VMap::new();
    m.set("query", query);
    m.set("ranked", ranked);
    if exact > 1 {
        m.set("status", "AMBIGUOUS");
        m.set("entity", env.nothing.clone());
        m.set("score", 1.0);
        m.set("reason", "duplicate exact labels");
    } else if rows.is_empty() || rows[0].1 < 0.5 {
        m.set("status", "NONE");
        m.set("entity", env.nothing.clone());
        m.set("score", rows.first().map_or(0.0, |r| r.1));
        m.set("reason", "no scoped entity");
    } else if rows.len() > 1 && rows[1].1 >= rows[0].1 * 0.92 {
        m.set("status", "AMBIGUOUS");
        m.set("entity", env.nothing.clone());
        m.set("score", rows[0].1);
        m.set("reason", "near tied entities");
    } else {
        m.set("status", "MATCH");
        m.set("entity", rows[0].0.clone());
        m.set("score", rows[0].1);
        m.set("reason", "matched scoped entity");
    }
    m
}
