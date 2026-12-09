//! Text primitives: `:tokens`, `:lev`, `:entity_words`, and the `$string_utils` pieces the
//! matcher leans on (`words`, `lowercase`, `strip_chars`).

use crate::config::Config;
use crate::val::eq_ci;

/// Fold one char the way MOO compares strings (lower-case; a char whose lower case is several
/// chars compares by its first).
#[inline]
fn fold(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

/// `$string_utils:lowercase`: ASCII letters only (it is `strtr` over A-Z).
pub fn lowercase_ascii(s: &str) -> String {
    s.chars().map(|c| c.to_ascii_lowercase()).collect()
}

/// `:tokens(STR text)`. A non-string gives `{}` (the caller passes `None`).
pub fn tokens(cfg: &Config, text: &str) -> Vec<String> {
    // lower-case (ASCII), drop curly single quotes
    let mut low = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if c == '\u{2019}' || c == '\u{2018}' {
            continue;
        }
        low.push(c.to_ascii_lowercase());
    }
    // <slot> -> " xslotx " (pcre on the lowered text: [a-z_]+ between angle brackets)
    let low = replace_slots(&low);
    // drop ' and `, then split on runs of anything not a-z0-9
    let mut out = Vec::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut Vec<String>| {
        if word.is_empty() {
            return;
        }
        let w = std::mem::take(word);
        expand(cfg, &w, out);
    };
    for c in low.chars() {
        if c == '\'' || c == '`' {
            continue;
        }
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
        }
    }
    flush(&mut word, &mut out);
    out
}

fn replace_slots(s: &str) -> String {
    if !s.contains('<') {
        return s.to_string();
    }
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0;
    let mut last = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_lowercase() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 1 && j < b.len() && b[j] == b'>' {
                out.push_str(&s[last..i]);
                out.push_str(" xslotx ");
                i = j + 1;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[last..]);
    out
}

/// One word through .slang, the plural stemmer and .canon.
fn expand(cfg: &Config, w: &str, out: &mut Vec<String>) {
    match cfg.slang.get(w) {
        Some(xs) => {
            for x in xs {
                out.push(stem_canon(cfg, x));
            }
        }
        None => out.push(stem_canon(cfg, w)),
    }
}

/// The light plural stemmer, then .canon.
pub fn stem_canon(cfg: &Config, x: &str) -> String {
    let mut x: String = x.to_string();
    let c: Vec<char> = x.chars().collect();
    let n = c.len();
    if n > 3
        && fold(c[n - 1]) == 's'
        && !cfg.stem_exceptions.contains(&lc(&x))
        && !matches!(fold(c[n - 2]), 's' | 'u' | 'i')
    {
        let tail = |k: usize| -> String { c[n - k..].iter().map(|&ch| fold(ch)).collect() };
        if n > 4 && tail(3) == "ies" {
            x = c[..n - 3].iter().collect::<String>() + "y";
        } else if n > 4 && (matches!(tail(4).as_str(), "ches" | "shes" | "sses") || tail(3) == "xes") {
            x = c[..n - 2].iter().collect();
        } else {
            x = c[..n - 1].iter().collect();
        }
    }
    if let Some(v) = cfg.canon.get(&lc(&x)) {
        return v.clone();
    }
    x
}

#[inline]
pub fn lc(s: &str) -> String {
    if s.bytes().all(|b| !b.is_ascii_uppercase()) && s.is_ascii() {
        s.to_string()
    } else {
        s.chars().flat_map(|c| c.to_lowercase()).collect()
    }
}

/// `:lev(a, b, maxd)`: edit distance with adjacent transposition, or maxd + 1 once it is
/// certain to exceed maxd. Chars compare case-insensitively, as MOO strings do.
pub fn lev(a: &str, b: &str, maxd: i64) -> i64 {
    let a: Vec<char> = a.chars().map(fold).collect();
    let b: Vec<char> = b.chars().map(fold).collect();
    lev_chars(&a, &b, maxd)
}

pub fn lev_chars(a: &[char], b: &[char], maxd: i64) -> i64 {
    let (la, lb) = (a.len() as i64, b.len() as i64);
    if (la - lb).abs() > maxd {
        return maxd + 1;
    } else if a == b {
        return 0;
    }
    let lbu = b.len();
    let mut prev2: Vec<i64> = Vec::new();
    let mut prev: Vec<i64> = (0..=lb).collect();
    let mut cur: Vec<i64> = Vec::with_capacity(lbu + 1);
    for i in 1..=a.len() {
        cur.clear();
        cur.push(i as i64);
        let mut rowmin = i as i64;
        let ai = a[i - 1];
        for j in 1..=lbu {
            let cost = if ai == b[j - 1] { 0 } else { 1 };
            let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && ai == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(prev2[j - 2] + 1);
            }
            cur.push(v);
            if v < rowmin {
                rowmin = v;
            }
        }
        if rowmin > maxd {
            return maxd + 1;
        }
        prev2 = std::mem::replace(&mut prev, cur.clone());
    }
    prev[lbu]
}

/// `:entity_words(text)`: distinct tokens, less articles and one-letter words.
pub fn entity_words(cfg: &Config, text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in tokens(cfg, text) {
        if t.chars().count() > 1
            && !matches!(t.as_str(), "the" | "an" | "some" | "my" | "this" | "that" | "xslotx")
            && !out.iter().any(|o| eq_ci(o, &t))
        {
            out.push(t);
        }
    }
    out
}

/// `$string_utils:words(string)`: split like the command parser builds `args` from `argstr`:
/// runs of spaces separate words, double quotes group, a backslash takes the next char as is.
pub fn words(s: &str) -> Vec<String> {
    let rest: Vec<char> = s.chars().skip_while(|&c| c == ' ').collect();
    if rest.is_empty() {
        return Vec::new();
    }
    let mut toks = Vec::new();
    let mut token = String::new();
    let mut quote = false;
    let mut i = 0;
    let n = rest.len();
    let mut last_char: Option<char> = None;
    loop {
        // find the next special char from i: ' ' (only outside quotes), '\\' or '"'
        let mut k = i;
        while k < n {
            let c = rest[k];
            if (c == ' ' && !quote) || c == '\\' || c == '"' {
                break;
            }
            k += 1;
        }
        if k >= n {
            break;
        }
        let c = rest[k];
        token.extend(&rest[i..k]);
        last_char = Some(c);
        let mut end = k; // last char consumed (inclusive)
        if c == ' ' {
            toks.push(std::mem::take(&mut token));
            while end + 1 < n && rest[end + 1] == ' ' {
                end += 1;
            }
        } else if c == '"' {
            quote = !quote;
        } else {
            // backslash: take the next char literally, if there is one
            if k + 1 < n {
                end = k + 1;
                token.push(rest[end]);
            }
        }
        i = end + 1;
    }
    let remainder: String = rest[i.min(n)..].iter().collect();
    if !remainder.is_empty() || last_char != Some(' ') {
        token.push_str(&remainder);
        toks.push(token);
    }
    toks
}

/// `$string_utils:strip_chars(s, chars)`: remove every occurrence of each char (strsub is
/// case-insensitive, which for punctuation is the identity).
pub fn strip_chars(s: &str, chars: &str) -> String {
    s.chars().filter(|c| !chars.contains(*c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_like_string_utils() {
        assert_eq!(words("  hello,  there\tfriend!  "), ["hello,", "there\tfriend!"]);
        assert_eq!(words("a \"b c\" d\\ e \\"), ["a", "b c", "d e", ""]);
        assert_eq!(words("  x  y  "), ["x", "y"]);
        assert_eq!(words("\"\""), [""]);
        assert_eq!(words("ab\"cd"), ["abcd"]);
        assert!(words("").is_empty());
        assert!(words("    ").is_empty());
    }

    #[test]
    fn lev_basics() {
        assert_eq!(lev("coffee", "cofee", 1), 1);
        assert_eq!(lev("wrok", "work", 1), 1);
        assert_eq!(lev("menu", "enup", 1), 2);
        assert_eq!(lev("work", "orkw", 2), 2);
        assert_eq!(lev("wristpad", "gig", 3), 4);
        assert_eq!(lev("not", "not", 3), 0);
        assert_eq!(lev("ABC", "abc", 1), 0);
        assert_eq!(lev("", "", 1), 0);
        assert_eq!(lev("", "ab", 1), 2);
    }

    #[test]
    fn slot_replacement() {
        assert_eq!(replace_slots("how much is the <item>"), "how much is the  xslotx ");
        assert_eq!(replace_slots("<>"), "<>");
        assert_eq!(replace_slots("<a_b><c>"), " xslotx  xslotx ");
        assert_eq!(replace_slots("a<b"), "a<b");
    }
}
