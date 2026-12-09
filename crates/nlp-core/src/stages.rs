//! The pure stages of `match()`, one function per `$intent_matcher` verb:
//! `:word_like`, `:find_items`, `:correct`, `:score_tokens`, `:negated`, `:content_guard`,
//! `:strip_greeting`, `:polarity_guard`.

use crate::config::{Config, WordSet};
use crate::index::{Index, Lexicon};
use crate::text::{lc, lev_chars, tokens};
use crate::val::{Val, all_digits, cmp_ci, eq_ci, in_strs, moo_toint};

/// An intent's best phrase score: `{score, phrase text, recall, phrase#}` (phrase# from 1).
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub score: f64,
    pub phrase: String,
    pub recall: f64,
    pub pidx: usize,
}

/// `intent -> Score`, in MOO key order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scores(pub Vec<(String, Score)>);

impl Scores {
    pub fn get(&self, id: &str) -> Option<&Score> {
        self.0.binary_search_by(|(k, _)| cmp_ci(k, id)).ok().map(|i| &self.0[i].1)
    }
    pub fn get_mut(&mut self, id: &str) -> Option<&mut Score> {
        match self.0.binary_search_by(|(k, _)| cmp_ci(k, id)) {
            Ok(i) => Some(&mut self.0[i].1),
            Err(_) => None,
        }
    }
    pub fn set(&mut self, id: &str, s: Score) {
        match self.0.binary_search_by(|(k, _)| cmp_ci(k, id)) {
            Ok(i) => self.0[i].1 = s,
            Err(i) => self.0.insert(i, (id.to_string(), s)),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = &(String, Score)> {
        self.0.iter()
    }
    /// The first strict maximum in key order: `v[1] > tops && (top = id) ...` from -1.0.
    pub fn top(&self) -> Option<(&str, f64)> {
        let mut top: Option<(&str, f64)> = None;
        let mut tops = -1.0;
        for (id, v) in &self.0 {
            if v.score > tops {
                tops = v.score;
                top = Some((id, v.score));
            }
        }
        top
    }
}

/// A found item: `{key, entry, qty, first, last}` (positions from 1).
#[derive(Debug, Clone)]
pub struct Item {
    pub key: Val,
    pub entry: Val,
    pub qty: i64,
    pub first: usize,
    pub last: usize,
}

fn nchars(s: &str) -> usize {
    if s.is_ascii() { s.len() } else { s.chars().count() }
}

fn folded(s: &str) -> Vec<char> {
    s.chars().map(|c| c.to_lowercase().next().unwrap_or(c)).collect()
}

/// `:word_like(typed, word, known)`.
pub fn word_like(a: &str, b: &str, known: &WordSet, known2: Option<&WordSet>) -> bool {
    if eq_ci(a, b) {
        return true;
    }
    let la = nchars(a);
    if la < 4 || nchars(b) < 4 || known.contains(a) || known2.is_some_and(|k| k.contains(a)) {
        return false;
    }
    let maxd = if la >= 8 { 2 } else { 1 };
    let (fa, fb) = (folded(a), folded(b));
    if lev_chars(&fa, &fb, maxd) > maxd {
        return false;
    }
    la >= 5 || fb.len() != la || (fa[0] == fb[0] && fa[la - 1] == fb[fb.len() - 1])
}

/// `:find_items(tokens, lex, known)` => (items, tokens with each item span as `xslotx`).
pub fn find_items(
    cfg: &Config,
    tokens_in: &[String],
    lex: &Lexicon,
    known: &WordSet,
    known2: Option<&WordSet>,
) -> (Vec<Item>, Vec<String>) {
    if lex.terms.is_empty() {
        return (Vec::new(), tokens_in.to_vec());
    }
    let mut tokens: Vec<String> = tokens_in.to_vec();
    // item slang, in key order
    for (pt, word) in &cfg.item_slang {
        let k = pt.len();
        if k == 0 {
            continue; // MOO would loop for ever on an empty slang phrase
        }
        let mut i = 1usize;
        while i + k - 1 <= tokens.len() {
            if tokens[i - 1..i - 1 + k].iter().zip(pt.iter()).all(|(a, b)| eq_ci(a, b)) {
                tokens.splice(i - 1..i - 1 + k, std::iter::once(word.clone()));
            }
            i += 1;
        }
    }
    let n = tokens.len();
    let mut items: Vec<Item> = Vec::new();
    let mut out: Vec<String> = Vec::new();
    let mut i = 1usize;
    while i <= n {
        let mut hit: Option<(Val, Val, usize, usize)> = None;
        for term in &lex.terms {
            let k = term.toks.len();
            if i + k - 1 > n {
                continue;
            }
            if (0..k).all(|j| word_like(&tokens[i + j - 1], &term.toks[j], known, known2)) {
                hit = Some((term.key.clone(), term.entry.clone(), i, i + k - 1));
                break;
            }
        }
        if hit.is_none() {
            let t = &tokens[i - 1];
            for (h, keys) in &lex.heads {
                if keys.len() == 1 && word_like(t, h, known, known2) {
                    let entry = lex.entry_for(&keys[0]).cloned().unwrap_or(Val::Int(0));
                    hit = Some((keys[0].clone(), entry, i, i));
                    break;
                }
            }
        }
        let Some((key, entry, first, last)) = hit else {
            out.push(tokens[i - 1].clone());
            i += 1;
            continue;
        };
        let mut qty: i64 = 1;
        let mut j = first as i64 - 1;
        while j >= 1 && cfg.measure_words.contains(&tokens[j as usize - 1]) {
            j -= 1;
        }
        if j >= 1 {
            let q = &tokens[j as usize - 1];
            if all_digits(q) {
                qty = moo_toint(q);
            } else if let Some(c) = cfg.cardinal(q) {
                qty = c;
            }
        }
        qty = qty.clamp(1, 20);
        let mut found = false;
        for it in items.iter_mut() {
            if it.key.moo_eq(&key) {
                it.qty += qty;
                found = true;
            }
        }
        if !found {
            items.push(Item { key, entry, qty, first, last });
        }
        out.push("xslotx".into());
        i = last + 1;
    }
    (items, out)
}

/// `:correct(tokens, idx, known)` => (tokens, fixes in key order).
pub fn correct(
    cfg: &Config,
    tk_in: &[String],
    idx: &Index,
    known: &WordSet,
    known2: Option<&WordSet>,
) -> (Vec<String>, Vec<(String, String)>) {
    let mut tk = tk_in.to_vec();
    let mut fixes: Vec<(String, String)> = Vec::new();
    let mut tried = 0i64;
    for (i, t) in tk_in.iter().enumerate() {
        let lt = nchars(t);
        if lt < 4 || known.contains(t) || known2.is_some_and(|k| k.contains(t)) || t.bytes().any(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Some((_, f)) = fixes.iter().find(|(k, _)| eq_ci(k, t)) {
            tk[i] = f.clone();
            continue;
        }
        tried += 1;
        if tried > cfg.max_fixes {
            break;
        }
        let maxd: i64 = if lt >= 7 { 2 } else { 1 };
        let mut best: Option<&String> = None;
        let mut bd = maxd + 1;
        let ft = folded(t);
        let first = ft[0];
        if let Some(ws) = idx.by_letter.get(&first) {
            for w in ws {
                let fw = folded(w);
                if (fw.len() as i64 - lt as i64).abs() <= maxd {
                    let d = lev_chars(&ft, &fw, maxd);
                    if d < bd {
                        let anagram = || {
                            let mut a = fw.clone();
                            let mut b = ft.clone();
                            a.sort_unstable();
                            b.sort_unstable();
                            a == b
                        };
                        if lt >= 6 || fw.len() != lt || anagram() {
                            bd = d;
                            best = Some(w);
                        }
                    }
                }
            }
        }
        if let Some(b) = best {
            match fixes.binary_search_by(|(k, _)| cmp_ci(k, t)) {
                Ok(p) => fixes[p].1 = b.clone(),
                Err(p) => fixes.insert(p, (t.clone(), b.clone())),
            }
            tk[i] = b.clone();
        }
    }
    (tk, fixes)
}

/// `:score_tokens(tokens, idx)`.
pub fn score_tokens(cfg: &Config, tokens: &[String], idx: &Index) -> Scores {
    // q: the distinct non-filler tokens, in key order
    let mut q: Vec<&String> = Vec::new();
    for t in tokens {
        if !cfg.filler.contains(t) {
            if let Err(p) = q.binary_search_by(|x| cmp_ci(x, t)) {
                q.insert(p, t);
            }
        }
    }
    if q.is_empty() {
        return Scores::default();
    }
    let uw = cfg.unknown_weight;
    let mut qw = 0.0;
    // acc: toliteral({id, i}) -> matched weight; iterated in that literal's key order
    let mut acc: std::collections::HashMap<(usize, usize), f64> = std::collections::HashMap::new();
    for t in &q {
        match idx.weight(t) {
            Some(w) => {
                qw += w;
                if let Some(ps) = idx.post.get(&lc(t)) {
                    for &p in ps {
                        *acc.entry(p).or_insert(0.0) += w;
                    }
                }
            }
            None => qw += uw,
        }
    }
    let mut keys: Vec<((usize, usize), String)> = acc
        .keys()
        .map(|&(ii, pi)| {
            let id = &idx.intents[ii].id;
            ((ii, pi), format!("{{{}, {}}}", Val::str(id.as_str()).literal(), pi + 1))
        })
        .collect();
    keys.sort_by(|a, b| cmp_ci(&a.1, &b.1));
    let b2 = cfg.beta * cfg.beta;
    let mut best: Vec<Option<Score>> = vec![None; idx.intents.len()];
    for ((ii, pi), _) in keys {
        let m = acc[&(ii, pi)];
        let e = &idx.intents[ii].phrases[pi];
        let r = m / e.wsum;
        let p = m / qw;
        let f = (1.0 + b2) * p * r / (b2 * p + r);
        let cur = best[ii].as_ref().map_or(-1.0, |s| s.score);
        if f > cur {
            best[ii] = Some(Score { score: f, phrase: e.text.clone(), recall: r, pidx: pi + 1 });
        }
    }
    let mut out = Scores::default();
    for (ii, s) in best.into_iter().enumerate() {
        if let Some(mut s) = s {
            s.score += idx.intents[ii].prior;
            out.set(&idx.intents[ii].id, s);
        }
    }
    out
}

/// `:negated(tokens)`.
pub fn negated(cfg: &Config, tk: &[String]) -> bool {
    let n = tk.len();
    let is = |i: usize, w: &str| i < n && eq_ci(&tk[i], w);
    for i in 0..n {
        if is(i, "nevermind") || is(i, "cancel") || (is(i, "never") && is(i + 1, "mind")) {
            return true;
        }
    }
    if tk.iter().any(|t| cfg.polite_words.contains(t)) {
        return false;
    }
    const AUX: [&str; 8] = ["do", "does", "can", "will", "would", "could", "is", "are"];
    const SKIP: [&str; 7] = ["really", "even", "actually", "the", "a", "any", "just"];
    for i in 0..n {
        let t = &tk[i];
        if eq_ci(t, "not") || eq_ci(t, "no") || eq_ci(t, "never") {
            if i >= 2 && in_strs(&tk[i - 1], &AUX) > 0 && (eq_ci(&tk[i - 2], "you") || eq_ci(&tk[i - 2], "ya")) {
                continue;
            }
            let mut j = i + 1;
            while j < n && in_strs(&tk[j], &SKIP) > 0 {
                j += 1;
            }
            if j < n && eq_ci(&tk[j], "you") {
                continue;
            }
            if j < n && (cfg.act_verbs.contains(&tk[j]) || eq_ci(&tk[j], "more")) {
                return true;
            }
        }
    }
    false
}

const WH: [&str; 6] = ["who", "where", "what", "how", "when", "why"];

/// The absorb set for `:content_guard`: menu words plus the tokens of scoped names.
pub trait Absorb {
    fn absorbs(&self, t: &str) -> bool;
}
impl Absorb for WordSet {
    fn absorbs(&self, t: &str) -> bool {
        self.contains(t)
    }
}

/// `:content_guard(tokens, scores, idx, absorb, open_slot)`.
pub fn content_guard(
    cfg: &Config,
    tk: &[String],
    mut sc: Scores,
    idx: &Index,
    absorb: &dyn Absorb,
    open_slot: bool,
) -> Scores {
    let mut content: Vec<&String> = Vec::new();
    for t in tk {
        if !cfg.function_words.contains(t)
            && !cfg.filler.contains(t)
            && !eq_ci(t, "xslotx")
            && !all_digits(t)
            && !cfg.is_cardinal(t)
            && !content.iter().any(|c| eq_ci(c, t))
        {
            content.push(t);
        }
    }
    let mut lwh = "";
    for t in tk {
        if !cfg.filler.contains(t) {
            if in_strs(t, &WH) > 0 {
                lwh = t;
            }
            break;
        }
    }
    let n = tk.len();
    let mut offer = (0..n.saturating_sub(1)).any(|i| eq_ci(&tk[i], "for") && eq_ci(&tk[i + 1], "you"));
    offer = offer && in_strs("me", tk) == 0;
    let mut istate = false;
    for i in 0..n.saturating_sub(1) {
        if eq_ci(&tk[i], "i")
            && (eq_ci(&tk[i + 1], "not")
                || (i + 2 < n && in_strs(&tk[i + 1], &["do", "am", "have", "did"]) > 0 && eq_ci(&tk[i + 2], "not")))
        {
            istate = true;
        }
    }
    if tk.iter().any(|t| cfg.polite_words.contains(t)) {
        istate = false;
    }
    let tv = &cfg.transaction_verbs;
    let mut ltv: Vec<&String> = Vec::new();
    for t in tk {
        if let Some((_, g)) = tv.iter().find(|(k, _)| eq_ci(k, t)) {
            if !ltv.iter().any(|x| eq_ci(x, g)) {
                ltv.push(g);
            }
        }
    }
    let uw = cfg.unknown_weight;
    for (id, v) in sc.0.iter_mut() {
        let Some(ii) = idx.intent(id) else { continue };
        let Some(e) = idx.intents[ii].phrases.get(v.pidx.wrapping_sub(1)) else { continue };
        let pt = &e.toks;
        let mut factor = 1.0f64;
        if !ltv.is_empty() {
            let mut ptv: Vec<&String> = Vec::new();
            for (t, g) in tv {
                if pt.contains(t) && !ptv.iter().any(|x| eq_ci(x, g)) {
                    ptv.push(g);
                }
            }
            let same = ptv.iter().any(|g| ltv.iter().any(|l| eq_ci(l, g)));
            if !ptv.is_empty() && !same {
                factor = 0.4;
            }
        }
        if !content.is_empty() {
            let (mut we, mut wu) = (0.0f64, 0.0f64);
            let slot = pt.contains("xslotx");
            let mut taken = 0;
            for t in &content {
                let w = idx.weight(t).unwrap_or(uw);
                if pt.contains(t) {
                    we += w;
                } else if slot && (absorb.absorbs(t) || (open_slot && taken < 3)) {
                    we += w;
                    taken += 1;
                } else {
                    wu += w;
                }
            }
            factor *= if we == 0.0 { 0.5 } else { 0.5 + 0.5 * we / (we + wu) };
            if v.recall >= 0.99 && (we > 0.0 || pt.len() >= 4) {
                factor = factor.max(0.8);
            }
            if cfg.is_social(id) && we > 0.0 {
                factor = factor.max(0.75);
            }
        }
        if !lwh.is_empty() && !e.wh.is_empty() && !eq_ci(lwh, &e.wh) {
            factor *= 0.6;
        }
        if istate {
            let act = &idx.intents[ii].act;
            let is_qr = act.as_str().is_some_and(|a| eq_ci(a, "query") || eq_ci(a, "request"));
            if is_qr && !eq_ci(id, "buy") && !eq_ci(id, "job_quit") {
                factor *= 0.6;
            }
        }
        if offer && pt.contains("me") && pt.contains("for") {
            factor *= 0.5;
        }
        if factor < 1.0 {
            v.score *= factor;
        }
    }
    sc
}

/// `:strip_greeting(tokens, idx, absorb, known)` => the rest and its scores, or None.
pub fn strip_greeting(
    cfg: &Config,
    tk: &[String],
    idx: &Index,
    absorb: &dyn Absorb,
    known: &WordSet,
    known2: Option<&WordSet>,
) -> Option<(Vec<String>, Scores)> {
    let n = tk.len();
    // 1-based i as in MOO
    let at = |i: usize| -> &str { &tk[i - 1] };
    let mut i = 1usize;
    while i <= n && cfg.filler.contains(at(i)) {
        i += 1;
    }
    if i <= n && eq_ci(at(i), "hello") {
        i = i + 1 + usize::from(i < n && eq_ci(at(i + 1), "there"));
    } else if i < n && eq_ci(at(i), "good") && in_strs(at(i + 1), &["morning", "afternoon", "evening", "day"]) > 0 {
        i += 2;
    } else if i <= n && in_strs(at(i), &["morning", "afternoon", "evening"]) > 0 {
        i += 1;
    } else {
        return None;
    }
    while i <= n && cfg.filler.contains(at(i)) {
        i += 1;
    }
    if i < n && !eq_ci(at(i), "xslotx") && !known.contains(at(i)) && !known2.is_some_and(|k| k.contains(at(i))) {
        i += 1;
    }
    let rest: Vec<String> = if i <= n { tk[i - 1..].to_vec() } else { Vec::new() };
    if rest.is_empty() || negated(cfg, &rest) {
        return None;
    }
    let sc = content_guard(cfg, &rest, score_tokens(cfg, &rest, idx), idx, absorb, false);
    let (top, tops) = sc.top().map(|(a, b)| (a.to_string(), b)).unwrap_or(("NONE".into(), -1.0));
    if tops >= cfg.threshold && !eq_ci(&top, "NONE") && !cfg.is_social(&top) {
        Some((rest, sc))
    } else {
        None
    }
}

/// `:polarity_guard(tokens, scores)`.
pub fn polarity_guard(cfg: &Config, tk: &[String], mut sc: Scores) -> Scores {
    for id in ["compliment", "insult"] {
        let words = if id == "compliment" { &cfg.pos_words } else { &cfg.neg_words };
        let Some(v) = sc.get(id) else { continue };
        if !tk.iter().any(|t| words.contains(t)) && tokens(cfg, &v.phrase).iter().any(|t| words.contains(t)) {
            sc.get_mut(id).unwrap().score *= 0.5;
        }
    }
    sc
}
