# $intent_matcher MOO verbs at rev 26 (2026-12-10), the last MOO matcher before the cutover to the native library.
# Verified byte-identical to the live verbs before :match and :tokens were made native and the pipeline verbs deleted.
=== verb tokens {"this", "none", "this"}
":tokens(STR text) => LIST of normalized tokens.";
"  Lower-cased; curly quotes and apostrophes folded (don't -> dont); <slot> placeholders become the token xslotx; anything not a-z/0-9 splits words. Each word then goes through .slang (gimme -> give me, dont -> do not), a light plural stemmer (:stem) and .canon (hiya -> hello, cheers -> thank). Phrases and speech are tokenized the same way, so both sides always agree.";
{text} = args;
if (typeof(text) != TYPE_STR)
  return {};
endif
low = $su:lowercase(text);
low = strsub(strsub(low, "’", ""), "‘", "");
low = pcre_replace(low, "s/<[a-z_]+>/ xslotx /g");
low = pcre_replace(low, "s/['`]//g");
low = pcre_replace(low, "s/[^a-z0-9]+/ /g");
slang = this.slang;
canon = this.canon;
ex = this.stem_exceptions;
out = {};
for w in (explode(low, " "))
  ticks_left() < 20000 && suspend(0);
  for x in (maphaskey(slang, w) ? slang[w] | {w})
    n = length(x);
    if (n > 3 && x[n] == "s" && !maphaskey(ex, x) && !(x[n - 1] in {"s", "u", "i"}))
      if (n > 4 && x[n - 2..n] == "ies")
        x = x[1..n - 3] + "y";
      elseif (n > 4 && (x[n - 3..n] in {"ches", "shes", "sses"} || x[n - 2..n] == "xes"))
        x = x[1..n - 2];
      else
        x = x[1..n - 1];
      endif
    endif
    maphaskey(canon, x) && (x = canon[x]);
    out = {@out, x};
  endfor
endfor
return out;
=== verb lev {"this", "none", "this"}
":lev(STR a, STR b, INT maxd) => INT edit distance (insert, delete, substitute, swap of two neighbours), or maxd + 1 once it is certain to exceed maxd.";
{a, b, maxd} = args;
la = length(a);
lb = length(b);
if (abs(la - lb) > maxd)
  return maxd + 1;
elseif (a == b)
  return 0;
endif
prev2 = {};
prev = {};
for j in [0..lb]
  prev = {@prev, j};
endfor
for i in [1..la]
  cur = {i};
  rowmin = i;
  ai = a[i];
  for j in [1..lb]
    cost = ai == b[j] ? 0 | 1;
    v = min(prev[j + 1] + 1, cur[j] + 1, prev[j] + cost);
    if (i > 1 && j > 1 && ai == b[j - 1] && a[i - 1] == b[j])
      v = min(v, prev2[j - 1] + 1);
    endif
    cur = {@cur, v};
    v < rowmin && (rowmin = v);
  endfor
  if (rowmin > maxd)
    return maxd + 1;
  endif
  prev2 = prev;
  prev = cur;
endfor
return prev[lb + 1];
=== verb build_index {"this", "none", "this"}
":build_index(MAP profiles) => MAP index. Pure: reads only this object's tables.";
"  profiles: intent id -> [\"phrases\" -> LIST, ?\"prior\", \"speech_act\", \"topic\"] (the $npc:intent_profiles_for shape).";
"  Each phrase becomes a token SET (filler dropped, <slot> -> xslotx). A token's weight is its inverse frequency over the intents of THIS set, ln(1 + N/k), so words many intents share ('can i get') count for little and the rare word that tells them apart counts for a lot. xslotx has a fixed weight.";
"  Result: n, idf (token -> weight), post (token -> LIST of {id, phrase#}), ph (id -> LIST of {tokmap, wsum, text}), prior (id -> FLOAT), act (id -> speech_act).";
{profiles} = args;
filler = this.filler;
drop = this.drop_phrases;
df = [];
ph = [];
prior = [];
act = [];
for prof, id in (profiles)
  if (typeof(prof) != TYPE_MAP || typeof(id) != TYPE_STR)
    continue;
  endif
  list = {};
  seen = [];
  for phrase in (`prof["phrases"] ! ANY => {}')
    ticks_left() < 20000 && suspend(0);
    if (typeof(phrase) != TYPE_STR || phrase in drop)
      continue;
    endif
    tm = [];
    ptk = this:tokens(phrase);
    for t in (ptk)
      maphaskey(filler, t) || (tm[t] = 1);
    endfor
    if (!tm)
      continue;
    endif
    wh = ptk && ptk[1] in {"who", "where", "what", "how", "when", "why"} ? ptk[1] | "";
    list = {@list, {tm, 0.0, phrase, wh}};
    for t in (mapkeys(tm))
      seen[t] = 1;
    endfor
  endfor
  if (!list)
    continue;
  endif
  ph[id] = list;
  p = `prof["prior"] ! ANY => 0.0';
  prior[id] = typeof(p) in {TYPE_INT, TYPE_FLOAT} ? max(-0.1, min(0.1, tofloat(p))) | 0.0;
  act[id] = `prof["speech_act"] ! ANY => ""';
  for t in (mapkeys(seen))
    df[t] = `df[t] ! ANY => 0' + 1;
  endfor
endfor
n = length(ph);
idf = [];
for k, t in (df)
  idf[t] = log(1.0 + tofloat(n) / tofloat(k));
endfor
idf["xslotx"] = this.slot_weight;
post = [];
for list, id in (ph)
  for e, i in (list)
    w = 0.0;
    for t in (mapkeys(e[1]))
      w = w + idf[t];
      post[t] = {@`post[t] ! ANY => {}', {id, i}};
    endfor
    list[i][2] = w;
  endfor
  ph[id] = list;
endfor
return ["n" -> n, "idf" -> idf, "post" -> post, "ph" -> ph, "prior" -> prior, "act" -> act, "vocab" -> mapkeys(idf)];
=== verb index_for {"this", "none", "this"}
":index_for(MAP profiles) => MAP index from :build_index, cached by a hash of <profiles> and .rev.";
"  NPCs of one generic share a profile set (109 speaking NPCs, 17 distinct sets in 2026-12), so after the first line per set every match is a cache read. Bump .rev after editing .slang/.canon/.filler/.extra_phrases/.move_profiles so stale indexes are rebuilt. The cache keeps the .cache_max most recent sets.";
{profiles} = args;
key = tostr(this.rev, ":", value_hash(profiles));
cache = this.index_cache;
if (typeof(cache) == TYPE_MAP && maphaskey(cache, key))
  return cache[key];
endif
idx = this:build_index(profiles);
by = [];
for t in (idx["vocab"])
  if (length(t) >= 4 && t != "xslotx")
    c = t[1];
    by[c] = {@`by[c] ! ANY => {}', t};
  endif
endfor
idx["by_letter"] = by;
known = idx["idf"];
for w, k in (this.common_words)
  known[k] = 1;
endfor
for w, k in (this.filler)
  known[k] = 1;
endfor
for w, k in (this.cardinals)
  known[k] = 1;
endfor
for w, k in (this.pos_words)
  known[k] = 1;
endfor
for w, k in (this.neg_words)
  known[k] = 1;
endfor
idx["known"] = known;
cache = typeof(this.index_cache) == TYPE_MAP ? this.index_cache | [];
order = setremove(this.cache_order, key);
order = {@order, key};
while (length(order) > this.cache_max)
  cache = `mapdelete(cache, order[1]) ! ANY => cache';
  order = listdelete(order, 1);
endwhile
cache[key] = idx;
this.index_cache = cache;
this.cache_order = order;
return idx;
=== verb lexicon {"this", "none", "this"}
":lexicon(LIST pool) => MAP item lexicon for :find_items. Pure.";
"  <pool> is a shop's :menu_match_pool() ({match_text, generic, price, display_name} entries) or a plain LIST of strings (slot terms; each string is its own key).";
"  terms: LIST of {LIST tokens, key, entry}, longest first. A term whose words are all .item_stopwords or .measure_words ('generic limited use object', the junk aliases 'system'/'v2') is dropped.";
"  heads: significant word -> LIST of keys whose terms use it ('beer' -> {bottle of beer}); a word shared by several items ('burger') lists them all and is only used when it names one.";
{pool} = args;
stop = this.item_stopwords;
meas = this.measure_words;
terms = {};
heads = [];
entries = [];
words = [];
for e in (pool)
  ticks_left() < 20000 && suspend(0);
  if (typeof(e) == TYPE_STR)
    surface = e;
    key = e;
    entry = {e, e, 0, e};
  elseif (typeof(e) == TYPE_LIST && length(e) >= 4 && typeof(e[1]) == TYPE_STR)
    surface = e[1];
    key = e[2];
    entry = e;
  else
    continue;
  endif
  tk = this:tokens(surface);
  sig = {};
  for t in (tk)
    words[t] = 1;
    t in stop || t in meas || (sig = setadd(sig, t));
  endfor
  if (!sig)
    continue;
  endif
  entries[toliteral(key)] = entry;
  i = 1;
  while (i <= length(terms) && length(terms[i][1]) >= length(tk))
    i = i + 1;
  endwhile
  terms = listinsert(terms, {tk, key, entry}, i);
  for t in (sig)
    heads[t] = setadd(`heads[t] ! ANY => {}', key);
  endfor
endfor
return ["terms" -> terms, "heads" -> heads, "entries" -> entries, "words" -> words];
=== verb find_items {"this", "none", "this"}
":find_items(LIST tokens, MAP lexicon, MAP known) => {LIST items, LIST tokens}. Pure.";
"  Finds the lexicon's items in a token list: a whole term ('bottle of beer'), else one significant head word that names exactly one item ('beer', 'pyrosec', 'slice'). Words match exactly, or within one typo (two for words of seven letters or more) when the typed word is not itself a known word (<known>: the intent vocabulary and this object's word tables), so 'cofee' finds coffee and 'bear' finds beer but 'cold' never finds cola. .item_slang phrases ('cold one', 'cuppa') are read as their item word first.";
"  The quantity is the word just before the item, skipping measure words (a PINT of, two BOTTLES of): a digit, or a .cardinals word. Capped 1..20.";
"  items: LIST of {key, entry, qty, first, last}; tokens: the input with each item span replaced by one 'xslotx'.";
{tokens, lex, known} = args;
if (!lex || !lex["terms"])
  return {{}, tokens};
endif
"item slang, longest first";
for word, phrase in (this.item_slang)
  pt = explode(phrase, " ");
  k = length(pt);
  i = 1;
  while (i + k - 1 <= length(tokens))
    if (tokens[i..i + k - 1] == pt)
      tokens = {@tokens[1..i - 1], word, @tokens[i + k..$]};
    endif
    i = i + 1;
  endwhile
endfor
terms = lex["terms"];
heads = lex["heads"];
items = {};
out = {};
n = length(tokens);
i = 1;
while (i <= n)
  ticks_left() < 20000 && suspend(0);
  hit = 0;
  for term in (terms)
    tk = term[1];
    k = length(tk);
    if (i + k - 1 > n)
      continue;
    endif
    ok = 1;
    for j in [1..k]
      if (!this:word_like(tokens[i + j - 1], tk[j], known))
        ok = 0;
        break;
      endif
    endfor
    if (ok)
      hit = {term[2], term[3], i, i + k - 1};
      break;
    endif
  endfor
  if (!hit)
    t = tokens[i];
    for keys, h in (heads)
      if (length(keys) == 1 && this:word_like(t, h, known))
        hit = {keys[1], lex["entries"][toliteral(keys[1])], i, i};
        break;
      endif
    endfor
  endif
  if (!hit)
    out = {@out, tokens[i]};
    i = i + 1;
    continue;
  endif
  {key, entry, first, last} = hit;
  qty = 1;
  j = first - 1;
  while (j >= 1 && tokens[j] in this.measure_words)
    j = j - 1;
  endwhile
  if (j >= 1)
    q = tokens[j];
    if (match(q, "^[0-9]+$"))
      qty = toint(q);
    elseif (maphaskey(this.cardinals, q))
      qty = this.cardinals[q];
    endif
  endif
  qty = max(1, min(20, qty));
  found = 0;
  for it, x in (items)
    if (it[1] == key)
      items[x][3] = it[3] + qty;
      found = 1;
    endif
  endfor
  found || (items = {@items, {key, entry, qty, first, last}});
  out = {@out, "xslotx"};
  i = last + 1;
endwhile
return {items, out};
=== verb word_like {"this", "none", "this"}
":word_like(STR typed, STR word, MAP known) => BOOL typed is word, or a typo of it.";
"  A typo is one edit (two for words of seven letters or more), only for typed words of four letters or more that are not themselves in <known>.";
{a, b, known} = args;
if (a == b)
  return 1;
endif
la = length(a);
if (la < 4 || length(b) < 4 || maphaskey(known, a))
  return 0;
endif
maxd = la >= 8 ? 2 | 1;
if (this:lev(a, b, maxd) > maxd)
  return 0;
endif
"Short words (beer/bear) need the same first and last letter for a changed letter: 'bear' is beer, 'cola' is not 'cold'. && and || bind equally in MOO, hence the parentheses.";
return la >= 5 || length(b) != la || (a[1] == b[1] && a[$] == b[$]);
=== verb score_tokens {"this", "none", "this"}
":score_tokens(LIST tokens, MAP index) => MAP intent -> {FLOAT score, STR phrase, FLOAT recall, INT phrase#}. Pure.";
"  Filler is dropped and each remaining word counted once. For every authored phrase sharing a word with the line: R = the weighted share of the PHRASE that the line contains, P = the weighted share of the LINE that the phrase explains (unknown words weigh .unknown_weight). score = F-beta(P, R) with beta = .beta, so a phrase fully present scores high even with a little extra chatter around it, and extra chatter lowers it gradually rather than at once. The intent's .prior is added.";
{tokens, idx} = args;
filler = this.filler;
idf = idx["idf"];
post = idx["post"];
uw = this.unknown_weight;
q = [];
for t in (tokens)
  maphaskey(filler, t) || (q[t] = 1);
endfor
if (!q)
  return [];
endif
qw = 0.0;
acc = [];
for t in (mapkeys(q))
  if (maphaskey(idf, t))
    w = idf[t];
    qw = qw + w;
    for p in (`post[t] ! ANY => {}')
      k = toliteral(p);
      acc[k] = `acc[k] ! ANY => 0.0' + w;
    endfor
  else
    qw = qw + uw;
  endif
endfor
b2 = this.beta * this.beta;
ph = idx["ph"];
prior = idx["prior"];
best = [];
for m, k in (acc)
  {id, i} = fromliteral(k);
  e = ph[id][i];
  r = m / e[2];
  p = m / qw;
  f = (1.0 + b2) * p * r / (b2 * p + r);
  if (f > `best[id][1] ! ANY => -1.0')
    best[id] = {f, e[3], r, i};
  endif
endfor
for v, id in (best)
  best[id] = {v[1] + `prior[id] ! ANY => 0.0', v[2], v[3], v[4]};
endfor
return best;
=== verb negated {"this", "none", "this"}
":negated(LIST tokens) => BOOL the clause turns a request down ('i dont want a coffee', 'no more beer', 'never mind the coffee').";
"  A cue (not, no, never, nevermind, cancel) counts only when the next word (skipping really/even/actually/the) is a request verb (.act_verbs) or 'more'. 'dont you have any work', 'you dont happen to know a fence' and 'i dont suppose...' are questions, not refusals: a cue followed by 'you', or any .polite_words in the clause, clears it. 'chili burger, no onions' is not a refusal either (onions is no verb).";
{tk} = args;
polite = this.polite_words;
for i in [1..length(tk)]
  if (tk[i] in {"nevermind", "cancel"} || (tk[i] == "never" && i < length(tk) && tk[i + 1] == "mind"))
    return 1;
  endif
endfor
for t in (tk)
  if (t in polite)
    return 0;
  endif
endfor
acts = this.act_verbs;
n = length(tk);
for i in [1..n]
  t = tk[i];
  if (t in {"nevermind", "cancel"})
    return 1;
  elseif (t == "never" && i < n && tk[i + 1] == "mind")
    return 1;
  elseif (t in {"not", "no", "never"})
    "'you dont have any work' / 'you cant get me in?' are about the NPC, not a refusal.";
    if (i >= 3 && tk[i - 1] in {"do", "does", "can", "will", "would", "could", "is", "are"} && tk[i - 2] in {"you", "ya"})
      continue;
    endif
    j = i + 1;
    while (j <= n && tk[j] in {"really", "even", "actually", "the", "a", "any", "just"})
      j = j + 1;
    endwhile
    if (j <= n && tk[j] == "you")
      continue;
    endif
    if (j <= n && (tk[j] in acts || tk[j] == "more"))
      return 1;
    endif
  endif
endfor
return 0;
=== verb correct {"this", "none", "this"}
":correct(LIST tokens, MAP index, MAP known) => {LIST tokens, MAP fixes}. Pure.";
"  Typo repair against the intent vocabulary. A word of four letters or more that is not in <known> (intent vocabulary, menu words, .common_words, .filler) is replaced by the closest intent word with the same first letter within one edit (two for words of seven letters or more): 'gosip' -> gossip, 'wrok' -> work. At most .max_fixes words per line are tried, so a long line stays cheap. Item names are repaired separately by :find_items.";
{tk, idx, known} = args;
by = idx["by_letter"];
fixes = [];
tried = 0;
for t, i in (tk)
  if (length(t) < 4 || maphaskey(known, t) || match(t, "[0-9]"))
    continue;
  endif
  if (maphaskey(fixes, t))
    tk[i] = fixes[t];
    continue;
  endif
  tried = tried + 1;
  if (tried > this.max_fixes)
    break;
  endif
  maxd = length(t) >= 7 ? 2 | 1;
  best = "";
  bd = maxd + 1;
  for w in (`by[t[1]] ! ANY => {}')
    if (abs(length(w) - length(t)) <= maxd && (d = this:lev(t, w, maxd)) < bd)
      "A short word is only repaired for a dropped/doubled letter or two swapped letters ('wrok'), never a changed letter: 'bank' is not 'back', 'lager' is not 'later'.";
      if (length(t) >= 6 || length(w) != length(t) || sort($su:char_list(w)) == sort($su:char_list(t)))
        bd = d;
        best = w;
      endif
    endif
  endfor
  if (best)
    fixes[t] = best;
    tk[i] = best;
  endif
endfor
return {tk, fixes};
=== verb match {"this", "none", "this"}
":match(STR speech, MAP profiles[, LIST scoped[, MAP options]]) => MAP result. Read-only: the only write is the index cache.";
"  The NPC speech matcher, called by $npc:handle_spoken_intent and the employer service. Result: status MATCH/AMBIGUOUS/NONE, intent, score, ranked, runner_up, reason; on MATCH slots (:slots_for), entities (:resolve_entity), quantity; plus:";
"    items    LIST of {generic, price, display_name, qty} found in the line (menu entries; slot terms give {term, term, 0, term});";
"    negated  1 when the line turns the request down; such a line is never a MATCH on a side-effect intent;";
"    clarify  0 when no clarify question should be asked; matcher \"v2\"; version.";
"  options: menu (a :menu_match_pool LIST), slot_terms (MAP slot -> LIST of extra words for that slot), drop (LIST of words to ignore, e.g. the NPC's names), last_order (LIST of item entries this speaker last got from this NPC, for 'another' and 'how much was that'), context (MAP, given only while this speaker's last exchange with the NPC is fresh: intent = what the NPC last answered), debug.";
"  Conversation context (rev 18): with a context, a line made only of .ack_words and filler, with at least one marked word and no 'you' ('no problem', 'sure, just let me know'), is an acknowledgement unless the word scores already found a request: status NONE, reason 'acknowledgement', clarify 0. With a last order and a menu, a price question made only of .back_ref_words with a marked word ('how much was that', 'what do i owe you') asks the price of that order.";
"  Pipeline: :tokens -> drop names -> :find_items (menu items, typos, quantities; each becomes xslotx) -> :correct (typos against the intent words) -> :score_tokens (IDF-weighted phrase F-score over the cached index) -> rules: polarity (compliment/insult), negation guard, price and menu questions, repeat, bare item order.";
{speech, profiles, ?scoped = {}, ?options = []} = args;
typeof(options) == TYPE_MAP || (options = []);
t0 = ftime();
menu = `options["menu"] ! ANY => {}';
if (!menu && typeof(st = `options["slot_terms"] ! ANY => 0') == TYPE_MAP)
  for terms in (st)
    typeof(terms) == TYPE_LIST && (menu = {@menu, @terms});
  endfor
endif
"Profile set: the NPC's own, plus engine phrases for intents it already has, plus the commerce moves when it has a menu.";
full = profiles;
for extra, id in (this.extra_phrases)
  if (maphaskey(full, id))
    p = full[id];
    p["phrases"] = {@`p["phrases"] ! ANY => {}', @extra};
    full[id] = p;
  endif
endfor
if (menu && maphaskey(full, "buy"))
  for p, id in (this.move_profiles)
    maphaskey(full, id) || (full[id] = p);
  endfor
endif
idx = this:index_for(full);
lex = menu ? this:lexicon_for(menu) | [];
known = idx["known"];
for k, w in (`lex["words"] ! ANY => []')
  known[w] = 1;
endfor
tk = this:tokens(speech);
drop = {};
for d in (`options["drop"] ! ANY => {}')
  typeof(d) == TYPE_STR && (drop = {@drop, @this:tokens(d)});
endfor
drop && (tk = { t for t in (tk) if !(t in drop) });
{items, tk} = lex ? this:find_items(tk, lex, known) | {{}, tk};
{tk, fixes} = this:correct(tk, idx, known);
sc = this:score_tokens(tk, idx);
absorb = `lex["words"] ! ANY => []';
for o in (typeof(scoped) == TYPE_LIST ? scoped | {})
  for t in (this:tokens(`o.name ! ANY => ""'))
    absorb[t] = 1;
  endfor
endfor
sc = this:content_guard(tk, sc, idx, absorb, 0);
"A greeting in front of a request ('Hey, got any work?') does not outvote it: score the rest of the line (:strip_greeting). Then the polarity check (:polarity_guard).";
if (g = this:strip_greeting(tk, idx, absorb, known))
  {tk, sc} = g;
endif
sc = this:polarity_guard(tk, sc);
content = { t for t in (tk) if !maphaskey(this.filler, t) };
threshold = this.threshold;
reason = "";
"Rules, in order. Each may set a forced intent.";
forced = "";
"A few short lines mean one thing whatever the scores say ('And you are?', 'Name?'): .exact_lines, on the whole line after filler.";
nf = { t for t in (tk) if !maphaskey(this.filler, t) };
whole = $su:from_list(nf, " ");
length(nf) > 3 && nf[$ - 2..$] == {"and", "you", "are"} && (whole = "and you are");
maphaskey(this.exact_lines, whole) && maphaskey(full, this.exact_lines[whole]) && ((forced = this.exact_lines[whole]) || 1) && (reason = "set phrase");
negated = this:negated(tk);
pos = 0;
neg = 0;
for t in (tk)
  maphaskey(this.pos_words, t) && (pos = pos + 1);
  maphaskey(this.neg_words, t) && (neg = neg + 1);
endfor
has_you = "you" in tk || "your" in tk || "yours" in tk;
price_cue = "price" in tk || "cost" in tk || "charge" in tk || ((i = "how" in tk) && i < length(tk) && tk[i + 1] == "much");
"Repeat: 'another', 'same again', 'two more', 'another round'.";
rep_cue = 0;
for t in (tk)
  t in this.repeat_cues && (rep_cue = 1);
endfor
rep_only = rep_cue;
for t in (content)
  t in this.repeat_vocab || maphaskey(this.cardinals, t) || match(t, "^[0-9]+$") || (rep_only = 0);
endfor
if (!items && rep_only && !negated && menu && maphaskey(full, "buy"))
  last = `options["last_order"] ! ANY => {}';
  if (last)
    qty = 0;
    for t in (tk)
      if (match(t, "^[0-9]+$"))
        qty = toint(t);
      elseif (t != "another" && t != "one" && maphaskey(this.cardinals, t))
        qty = this.cardinals[t];
      endif
    endfor
    "'Another' / 'one more' is one of each; 'same again' and 'another round' repeat the order as it was.";
    !qty && ("another" in tk || "one" in tk) && !("same" in tk || "round" in tk) && (qty = 1);
    order = { {e[1], e[2], e[3], qty ? max(1, min(20, qty)) | e[4]} for e in (last) };
    forced = "repeat";
    reason = "repeat of the last order";
  else
    forced = "-buy";
    reason = "nothing to repeat";
  endif
elseif (!items && !negated && menu && maphaskey(full, "price_query") && (price_cue || "owe" in tk) && (last = `options["last_order"] ! ANY => {}') && this:words_only(content, this.back_ref_words))
  "'How much was that?': a price question that names nothing but the last order (.back_ref_words, one marked word) asks what that order cost.";
  order = last;
  forced = "price_query";
  reason = "price of the last order";
elseif (items && price_cue && maphaskey(full, "price_query"))
  forced = "price_query";
  reason = "price of a named item";
elseif (items && !negated && maphaskey(full, "buy"))
  "Entity first: a menu item plus a request, or a bare item ('beer', 'two coffees please').";
  top = "";
  tops = -1.0;
  for v, id in (sc)
    v[1] > tops && ((top = id) || 1) && (tops = v[1]);
  endfor
  rest = { t for t in (content) if t != "xslotx" && !maphaskey(this.cardinals, t) && !match(t, "^[0-9]+$") && !(t in this.measure_words) };
  if (!rest || top in {"buy", "repeat", ""} || (!(top in {"price_query", "menu_query", "sell", "fence_sell", "gift_prefs"}) && tops < threshold + 0.15))
    forced = "buy";
    reason = rest ? "menu item with a request" | "bare menu item";
  endif
endif
"Acknowledgement: just after this NPC answered the speaker (options context), 'no problem', 'sure, just let me know' or 'yes' with nothing pending is the speaker acknowledging the answer, not a compliment or a new request. Not when the word scores already found a request (top intent over the threshold and not a pleasantry).";
ctx = `options["context"] ! ANY => []';
if (!forced && !items && typeof(ctx) == TYPE_MAP && ctx && tk && !has_you && this:words_only(content || tk, this.ack_words))
  top = "";
  tops = -1.0;
  for v, id in (sc)
    v[1] > tops && ((top = id) || 1) && (tops = v[1]);
  endfor
  if (!(tops >= threshold && top != "NONE" && !(top in this.social_intents)))
    forced = "-ack";
    reason = "acknowledgement";
  endif
endif
"Polarity: 'you look like shit' is no compliment; 'nice jacket' is one.";
if (!forced && maphaskey(full, "insult") && maphaskey(full, "compliment") && (pos || neg))
  top = "";
  tops = -1.0;
  for v, id in (sc)
    v[1] > tops && ((top = id) || 1) && (tops = v[1]);
  endfor
  short = length(content) <= 5;
  if (neg > pos && (top in {"compliment", "NONE"} || (tops < threshold + 0.1 && (has_you || short))))
    forced = "insult";
    reason = "negative words";
  elseif (pos > neg && !negated && tops < threshold && (has_you || length(content) <= 3))
    forced = "compliment";
    reason = "positive words";
  endif
endif
"Rank.";
rows = {};
for v, id in (sc)
  row = ["intent" -> id, "score" -> v[1], "phrase" -> v[2], "speech_act" -> `idx["act"][id] ! ANY => ""', "topic" -> `full[id]["topic"] ! ANY => ""'];
  i = 1;
  while (i <= length(rows) && (rows[i]["score"] > v[1] || (rows[i]["score"] == v[1] && rows[i]["intent"] < id)))
    i = i + 1;
  endwhile
  rows = listinsert(rows, row, i);
endfor
if (forced && forced[1] != "-")
  fs = max(threshold + 0.2, `sc[forced][1] ! ANY => 0.0');
  rows = { r for r in (rows) if r["intent"] != forced };
  rows = {["intent" -> forced, "score" -> fs, "phrase" -> "(rule) " + reason, "speech_act" -> `idx["act"][forced] ! ANY => "request"', "topic" -> `full[forced]["topic"] ! ANY => ""'], @rows};
endif
best = rows ? rows[1] | ["intent" -> "NONE", "score" -> 0.0];
second = length(rows) > 1 ? rows[2] | [];
status = "MATCH";
clarify = 1;
if (forced == "-buy")
  status = "NONE";
  rows = {["intent" -> "buy", "score" -> threshold - 0.01, "phrase" -> "(rule) " + reason, "speech_act" -> "request", "topic" -> "commerce"], @rows};
  best = rows[1];
elseif (forced == "-ack")
  status = "NONE";
  clarify = 0;
elseif (!rows || best["intent"] == "NONE")
  status = "NONE";
  reason = reason || "junk class";
  clarify = 0;
elseif (forced)
  reason = reason;
elseif (best["score"] < threshold)
  status = "NONE";
  reason = "below threshold";
  clarify = best["score"] >= this.clarify_floor;
elseif (second && second["score"] >= best["score"] * this.ambiguity_ratio && second["intent"] != "NONE" && !this:same_family(best["intent"], second["intent"]))
  status = "AMBIGUOUS";
  reason = "top candidates too close";
else
  reason = "matched";
endif
if (negated && status != "NONE" && best["intent"] in this.side_effect_intents)
  status = "NONE";
  reason = "request turned down";
  clarify = 0;
endif
result = ["status" -> status, "intent" -> status == "MATCH" ? best["intent"] | "NONE", "score" -> best["score"], "ranked" -> rows[1..min(5, $)], "runner_up" -> second, "reason" -> reason, "items" -> { {it[2][2], it[2][3], it[2][4], it[3]} for it in (items) }, "negated" -> negated, "clarify" -> clarify, "matcher" -> "v2", "version" -> this.version];
forced == "repeat" || reason == "price of the last order" && (result["items"] = order);
fixes && (result["fixes"] = fixes);
if (status == "MATCH")
  slots = this:slots_for(speech, `full[best["intent"]] ! ANY => []', best["phrase"]);
  entities = [];
  "Entities only for a phrase with a <slot> that is not a menu order; answer_opinion_query and the services read names from raw.";
  if (typeof(scoped) == TYPE_LIST && scoped && !result["items"] && index(best["phrase"], "<") && !(best["intent"] in {"repeat", "price_query", "menu_query"}))
    for v, slotname in (slots)
      if (!(slotname in {"quantity", "raw"}) && typeof(v) == TYPE_STR && v)
        entities[slotname] = `this:resolve_entity(v, scoped) ! ANY => []';
      endif
    endfor
  endif
  if (result["items"])
    slots["item"] = result["items"][1][3];
    slots["quantity"] = result["items"][1][4];
  endif
  result["slots"] = slots;
  result["entities"] = entities;
  result["quantity"] = slots["quantity"];
endif
result["ms"] = toint((ftime() - t0) * 1000.0);
`options["debug"] ! ANY => 0' && (result["tokens"] = tk);
return result;
=== verb lexicon_for {"this", "none", "this"}
":lexicon_for(LIST pool) => MAP :lexicon(pool), cached like :index_for (a menu changes rarely; its hash changes with it).";
{pool} = args;
key = tostr("lex:", this.rev, ":", value_hash(pool));
cache = typeof(this.index_cache) == TYPE_MAP ? this.index_cache | [];
if (maphaskey(cache, key))
  return cache[key];
endif
lex = this:lexicon(pool);
order = setremove(this.cache_order, key);
order = {@order, key};
while (length(order) > this.cache_max)
  cache = `mapdelete(cache, order[1]) ! ANY => cache';
  order = listdelete(order, 1);
endwhile
cache[key] = lex;
this.index_cache = cache;
this.cache_order = order;
return lex;
=== verb run_probe {"this", "none", "this"}
":run_probe([INT verbose]) => {INT right, INT total, LIST rows}. Staff regression: classify every .probe_set line {npc name, line, expected[, context intent]} with this matcher, as the NPC would for Vesper's character, and compare. Expected 'a|b' accepts any; AMBIGUOUS/NONE compare to status. Vesper's live conversation never leaks in: context is set only by a row's 4th element. Read-only (no handler runs). Rows: {ok, npc, line, status, intent, score, items, reason, ms}.";
{?verbose = 0} = args;
npcs = ["Phlox" -> toobj("#00C468-9FAB0F542B"), "Artem" -> toobj("#01DEAC-A002E6BAD6"), "Ava" -> toobj("#0EB857-A1C5F6E820"), "Charlotte" -> toobj("#02E43E-A1957F1B84"), "Harry" -> toobj("#0044DF-A18E575CAD")];
who = toobj("#0000FC-A18ADDBF18");
right = 0;
rows = {};
last = ["Phlox" -> {{#-1, 182, "bottle of beer", 1}}, "Artem" -> {{#-1, 103, "coffee", 1}}];
for c in (this.probe_set)
  ticks_left() < 200000 && suspend(0);
  {name, line, want, ?ctx = ""} = c;
  n = npcs[name];
  opts = n:intent_options(who);
  maphaskey(opts, "context") && (opts = mapdelete(opts, "context"));
  ctx && (opts["context"] = ["intent" -> ctx]);
  maphaskey(last, name) && (opts["last_order"] = last[name]);
  r = this:match(line, n:intent_profiles_for(), {}, opts);
  got = r["status"] == "MATCH" ? r["intent"] | r["status"];
  ok = 0;
  for w in (explode(want, "|"))
    w = strsub(w, "?", "");
    w == got || (w == "NONE" && r["status"] == "NONE") && (ok = 1);
  endfor
  right = right + ok;
  verbose || !ok && (rows = {@rows, {ok, name, line, r["status"], r["intent"], floatstr(r["score"], 2), r["items"], r["reason"], `r["ranked"][1]["intent"] ! ANY => ""', `r["ranked"][1]["phrase"] ! ANY => ""', `r["ranked"][2]["intent"] ! ANY => ""', floatstr(`r["ranked"][2]["score"] ! ANY => 0.0', 2), r["ms"]}});
endfor
return {right, length(this.probe_set), rows};
=== verb content_guard {"this", "none", "this"}
":content_guard(LIST tokens, MAP scores, MAP index, MAP absorb, INT open_slot) => MAP scores, adjusted. Pure.";
"  Function words ('what is', 'i want a', 'can i get') make many phrases look alike. This checks the words that carry meaning: the line's content words (not .function_words, .filler, numbers or xslotx).";
"  For each intent's best phrase: explained = content words the phrase has; absorbed = content words its <slot> can take (words in <absorb>: the menu's words and the names of things in scope; with <open_slot> any three words, so a diner can answer 'not on the menu'); unexplained = the rest.";
"  No content word explained or absorbed while the line has some: score halved ('whats my balance' is no 'what is up'). Otherwise score x (0.5 + 0.5 x explained share by weight). A phrase asking 'for me' against a line offering 'for you' is halved too ('i got a job for you').";
"  Softer: a phrase the line contains whole keeps at least 0.8 ('do you know anyone who can help me out'), a pleasantry at least 0.75 ('sorry, wrong person'). A line opening on one question word and a phrase on another (who/where) is cut to 0.7.";
"  Transactions: the line's own trade verb (.transaction_verbs: buy, borrow, sell...) decides. A phrase built on a different one is cut to 0.4 ('i want to BUY the hand tool kit' is not 'LEND me a tool kit'); its words still count, so a phrase with the line's verb gets the credit for the item.";
{tk, sc, idx, absorb, open_slot} = args;
fw = this.function_words;
filler = this.filler;
idf = idx["idf"];
uw = this.unknown_weight;
content = {};
for t in (tk)
  if (!maphaskey(fw, t) && !maphaskey(filler, t) && t != "xslotx" && !match(t, "^[0-9]+$") && !maphaskey(this.cardinals, t))
    content = setadd(content, t);
  endif
endfor
lwh = "";
for t in (tk)
  if (!maphaskey(filler, t))
    t in {"who", "where", "what", "how", "when", "why"} && (lwh = t);
    break;
  endif
endfor
offer = 0;
for i in [1..length(tk) - 1]
  tk[i] == "for" && tk[i + 1] == "you" && (offer = 1);
endfor
offer = offer && !("me" in tk);
"'I don't know anyone here' tells; it does not ask. A line where I is the subject of a negated verb lowers the query intents.";
istate = 0;
for i in [1..length(tk) - 1]
  if (tk[i] == "i" && (tk[i + 1] == "not" || (i < length(tk) - 1 && tk[i + 1] in {"do", "am", "have", "did"} && tk[i + 2] == "not")))
    istate = 1;
  endif
endfor
for t in (tk)
  t in this.polite_words && (istate = 0);
endfor
tv = this.transaction_verbs;
ltv = {};
for t in (tk)
  maphaskey(tv, t) && (ltv = setadd(ltv, tv[t]));
endfor
acts = idx["act"];
ph = idx["ph"];
social = this.social_intents;
for v, id in (sc)
  e = ph[id][v[4]];
  pt = e[1];
  factor = 1.0;
  if (ltv)
    ptv = {};
    for g, t in (tv)
      maphaskey(pt, t) && (ptv = setadd(ptv, g));
    endfor
    same = 0;
    for t in (ptv)
      t in ltv && (same = 1);
    endfor
    ptv && !same && (factor = 0.4);
  endif
  if (content)
    we = 0.0;
    wu = 0.0;
    slot = maphaskey(pt, "xslotx");
    taken = 0;
    for t in (content)
      w = `idf[t] ! ANY => uw';
      if (maphaskey(pt, t))
        we = we + w;
      elseif (slot && (maphaskey(absorb, t) || (open_slot && taken < 3)))
        we = we + w;
        taken = taken + 1;
      else
        wu = wu + w;
      endif
    endfor
    factor = factor * (we == 0.0 ? 0.5 | 0.5 + 0.5 * we / (we + wu));
    v[3] >= 0.99 && (we > 0.0 || length(pt) >= 4) && (factor = max(factor, 0.8));
    id in social && we > 0.0 && (factor = max(factor, 0.75));
  endif
  pwh = `e[4] ! ANY => ""';
  lwh && pwh && lwh != pwh && (factor = factor * 0.6);
  istate && `acts[id] ! ANY => ""' in {"query", "request"} && !(id in {"buy", "job_quit"}) && (factor = factor * 0.6);
  if (offer && maphaskey(pt, "me") && maphaskey(pt, "for"))
    factor = factor * 0.5;
  endif
  factor < 1.0 && (sc[id] = {v[1] * factor, v[2], v[3], v[4]});
endfor
return sc;
=== verb record {"this", "none", "this"}
":record(OBJ npc, OBJ who, STR text, MAP result) => NONE. Appends one heard line to .log (staff only, unreadable to players; capped at .log_max, oldest dropped).";
"  Entry: {time, speaker character_id, npc, text, matcher, status, intent, score, reason, items, ms}. Speakers are kept by .character_id, never object number.";
isa(caller, #383) || caller == this || caller_perms().wizard || raise(E_PERM);
{npc, who, text, result} = args;
typeof(result) == TYPE_MAP || return;
e = {time(), `who.character_id ! ANY => 0', npc, text[1..min(400, $)], `result["matcher"] ! ANY => "v1"', `result["status"] ! ANY => ""', `result["intent"] ! ANY => ""', `result["score"] ! ANY => 0.0', `result["reason"] ! ANY => ""', `result["items"] ! ANY => {}', `result["ms"] ! ANY => 0'};
log = this.log;
log = {@log, e};
length(log) > this.log_max && (log = log[$ - this.log_max + 1..$]);
this.log = log;
`this:note_near_miss(npc, who, text, result) ! ANY';
=== verb note_failure {"this", "none", "this"}
":note_failure(OBJ npc, OBJ who, STR text, LIST error) => NONE. The v2 matcher raised and the old one answered: keep the last 50 failures in .failures (staff only) as {time, speaker character_id, npc, text, error code, message, first traceback lines}.";
isa(caller, #383) || caller == this || caller_perms().wizard || raise(E_PERM);
{npc, who, text, e} = args;
f = {time(), `who.character_id ! ANY => 0', npc, text[1..min(200, $)], e[1], e[2], `e[4][1..min(4, $)] ! ANY => {}'};
this.failures = {@this.failures, f}[max(1, $ - 49)..$];
=== verb same_family {"this", "none", "this"}
":same_family(STR a, STR b) => BOOL: the two intents are answered alike (.intent_families), so a near tie between them is no ambiguity.";
{a, b} = args;
for f in (this.intent_families)
  if (a in f && b in f)
    return 1;
  endif
endfor
return 0;
=== verb slots_for {"this", "none", "this"}
":slots_for(STR text, MAP profile [, STR phrase]) => MAP slots: the profile's placeholder (item, drink, person... from the first <slot> in its phrases; none when no phrase has one) holding the words after the anchor (the last word before <slot> in the matched <phrase>, when the line has it; else the line's last trade word: buy, get, want, sell...), with leading articles, a quantity and filler dropped; quantity (1..20); raw = <text>. Pure.";
"  'would you buy my rusty bolts' -> item 'rusty bolts'; 'gimme 2 beers' -> item 'beers', quantity 2; 'do you have a pistol' on 'do you have a <item>' -> item 'pistol'.";
{text, profile, ?phrase = ""} = args;
words = {};
for w in ($su:words($su:lowercase(text)))
  w = $su:strip_chars(w, "?!.,;:\"");
  w && !(w in {"hey", "hi", "hello", "please", "nexa", "friend", "buddy", "mate", "pal", "sir", "maam", "boss", "chief"}) && (words = {@words, w});
endfor
anchor = 0;
if (typeof(phrase) == TYPE_STR && (at = index(phrase, "<")))
  for w in ($su:words(phrase[1..at - 1]))
    w in {"me", "my", "the", "a", "an", "some", "of", "this", "that", "these", "those", "you", "i"} || (anchor = w);
  endfor
endif
start = 1;
found = 0;
if (anchor)
  for j in [1..length(words)]
    words[j] == anchor && (start = j + 1) && (found = 1);
  endfor
endif
if (!found)
  for j in [1..length(words)]
    words[j] in {"buy", "purchase", "acquire", "order", "get", "serve", "give", "sell", "take", "grab", "want", "gimme"} && (start = j + 1);
  endfor
endif
while (start <= length(words) && words[start] in {"me", "my", "the", "a", "an", "some", "of", "this", "that", "these", "those"})
  start = start + 1;
endwhile
quantity = 1;
if (start <= length(words) && maphaskey(this.cardinals, words[start]))
  quantity = this.cardinals[words[start]];
  start = start + 1;
elseif (start <= length(words) && match(words[start], "^[0-9]+$"))
  quantity = toint(words[start]);
  start = start + 1;
endif
placeholder = 0;
for phrase in (`profile["phrases"] ! ANY => {}')
  if (m = match(phrase, "<%([a-z_]+%)>"))
    placeholder = substitute("%1", m);
    break;
  endif
endfor
slots = [];
placeholder && start <= length(words) && (slots[placeholder] = $su:from_list(words[start..$], " "));
slots["quantity"] = max(1, min(20, quantity));
slots["raw"] = text;
return slots;
=== verb resolve_entity {"this", "none", "this"}
":resolve_entity(STR query, LIST scoped) => MAP {status MATCH/AMBIGUOUS/NONE, entity, query, score, ranked, reason}: which of the objects in scope <query> names, by the words of their names and aliases (and .spawn_name). Read-only.";
"  Score per object: share of the query's words found in its best label (0..1); 0.8 when a label starts the query or the query starts a label; 0.75 when a word of four letters or more hits. Below 0.5 is NONE; two exact labels, or a runner-up within 0.92 of the best, is AMBIGUOUS.";
{query, scoped} = args;
typeof(scoped) == TYPE_LIST || (scoped = {});
q = this:entity_words(query);
qs = $su:from_list(q, " ");
rows = {};
exact = {};
for o in (scoped)
  if (!$recycler:valid(o))
    continue;
  endif
  best = 0.0;
  for label in (this:entity_labels(o))
    keys = this:entity_words(label);
    ks = $su:from_list(keys, " ");
    hits = 0;
    rare = 0;
    for t in (q)
      if (t in keys)
        hits = hits + 1;
        length(t) >= 4 && (rare = 1);
      endif
    endfor
    if (hits)
      s = tofloat(hits) / tofloat(max(1, min(length(q), length(keys))));
      index(ks, qs) == 1 || index(qs, ks) == 1 && (s = max(s, 0.8));
      rare && (s = max(s, 0.75));
      s > best && (best = s);
    endif
  endfor
  if (best > 0.0)
    i = 1;
    while (i <= length(rows) && rows[i]["score"] >= best)
      i = i + 1;
    endwhile
    rows = listinsert(rows, ["entity" -> o, "score" -> best], i);
    best >= 0.99 && (exact = {@exact, o});
  endif
endfor
if (length(exact) > 1)
  return ["status" -> "AMBIGUOUS", "entity" -> $nothing, "query" -> query, "score" -> 1.0, "ranked" -> rows, "reason" -> "duplicate exact labels"];
elseif (!rows || rows[1]["score"] < 0.5)
  return ["status" -> "NONE", "entity" -> $nothing, "query" -> query, "score" -> rows ? rows[1]["score"] | 0.0, "ranked" -> rows, "reason" -> "no scoped entity"];
elseif (length(rows) > 1 && rows[2]["score"] >= rows[1]["score"] * 0.92)
  return ["status" -> "AMBIGUOUS", "entity" -> $nothing, "query" -> query, "score" -> rows[1]["score"], "ranked" -> rows, "reason" -> "near tied entities"];
endif
return ["status" -> "MATCH", "entity" -> rows[1]["entity"], "query" -> query, "score" -> rows[1]["score"], "ranked" -> rows, "reason" -> "matched scoped entity"];
=== verb entity_labels {"this", "none", "this"}
":entity_labels(OBJ o) => LIST of STR: o:name(), o:aliases() and o.spawn_name, the words an object in scope can be called by.";
{o} = args;
labels = {};
for vn in ({"name", "aliases"})
  if ($ou:has_callable_verb(o, vn))
    v = `o:(vn)() ! ANY => {}';
    typeof(v) == TYPE_STR && (v = {v});
    if (typeof(v) == TYPE_LIST)
      for l in (v)
        typeof(l) == TYPE_STR && l && (labels = setadd(labels, l));
      endfor
    endif
  endif
endfor
s = `o.spawn_name ! ANY => ""';
typeof(s) == TYPE_STR && s && (labels = setadd(labels, s));
return labels;
=== verb entity_words {"this", "none", "this"}
":entity_words(STR text) => LIST of the distinct words of <text> through :tokens (so plurals and spellings agree with the matcher), less articles and one-letter words.";
{text} = args;
out = {};
for t in (this:tokens(text))
  length(t) > 1 && !(t in {"the", "an", "some", "my", "this", "that", "xslotx"}) && (out = setadd(out, t));
endfor
return out;
=== verb strip_greeting {"this", "none", "this"}
":strip_greeting(LIST tokens, MAP index, MAP absorb, MAP known) => {LIST rest, MAP scores}, or {} to keep the whole line. Pure.";
"  'Hey, got any work?': a leading greeting (hello and its slang, 'hello there', 'good morning', 'morning') and then one name the matcher does not know ('Hi, Roy.') are cut off, and the rest is scored on its own (:score_tokens, :content_guard).";
"  The rest is used only when its best intent is no pleasantry (.social_intents), reaches .threshold and is not turned down (:negated). So the request after a greeting is answered, while 'hey, how are you' or 'hi, I'm Teabag' stay as they were.";
{tk, idx, absorb, known} = args;
filler = this.filler;
n = length(tk);
i = 1;
while (i <= n && maphaskey(filler, tk[i]))
  i = i + 1;
endwhile
if (i <= n && tk[i] == "hello")
  i = i + 1 + (i < n && tk[i + 1] == "there");
elseif (i < n && tk[i] == "good" && tk[i + 1] in {"morning", "afternoon", "evening", "day"})
  i = i + 2;
elseif (i <= n && tk[i] in {"morning", "afternoon", "evening"})
  i = i + 1;
else
  return {};
endif
while (i <= n && maphaskey(filler, tk[i]))
  i = i + 1;
endwhile
i < n && tk[i] != "xslotx" && !maphaskey(known, tk[i]) && (i = i + 1);
rest = tk[i..n];
if (!rest || this:negated(rest))
  return {};
endif
sc = this:content_guard(rest, this:score_tokens(rest, idx), idx, absorb, 0);
top = "NONE";
tops = -1.0;
for v, id in (sc)
  v[1] > tops && ((top = id) || 1) && (tops = v[1]);
endfor
return tops >= this.threshold && !(top in {"NONE", @this.social_intents}) ? {rest, sc} | {};
=== verb polarity_guard {"this", "none", "this"}
":polarity_guard(LIST tokens, MAP scores) => MAP scores, adjusted. Pure.";
"  'do you have work' is no 'you do good work': when the best compliment phrase leans on a positive word (.pos_words), or the best insult phrase on a negative one (.neg_words), and the line has no word of that kind, that intent scores half.";
{tk, sc} = args;
for id in ({"compliment", "insult"})
  words = id == "compliment" ? this.pos_words | this.neg_words;
  if (maphaskey(sc, id) && !{ t for t in (tk) if maphaskey(words, t) } && { t for t in (this:tokens(sc[id][2])) if maphaskey(words, t) })
    v = sc[id];
    v[1] = v[1] * 0.5;
    sc[id] = v;
  endif
endfor
return sc;
=== verb entity_labels_all {"this", "none", "this"}
":entity_labels_all(LIST objs) => LIST of LIST of STR, one :entity_labels list per object, in order. The native matcher (moor_nlp) calls this once per line instead of :entity_labels once per object.";
{objs} = args;
out = {};
for o in (objs)
  ticks_left() < 20000 && suspend(0);
  out = {@out, this:entity_labels(o)};
endfor
return out;
=== verb words_only {"this", "none", "this"}
":words_only(LIST words, MAP set) => BOOL: every word is a key of <set> and at least one has a true value (a marked word). Used by :match's context rules with .ack_words and .back_ref_words.";
{words, set} = args;
marked = 0;
for t in (words)
  if (!maphaskey(set, t))
    return 0;
  endif
  set[t] && (marked = 1);
endfor
return marked;
=== verb note_near_miss {"this", "none", "this"}
":note_near_miss(OBJ npc, OBJ who, STR text, MAP result) => INT entry id, or 0. Called by :record for every heard line; keeps the lines the matcher nearly understood in .near_misses (staff only) for review with @nearmiss.";
"  A near miss: AMBIGUOUS; NONE 'below threshold' with a best score of at least .clarify_floor; or a semantic guess (native library) that was not accepted. Lines are kept once each, by lower-cased text: a repeat raises count and adds the speaker. Speakers are kept by .character_id. Lines staff dropped (.near_miss_dropped) are not kept again. Capped at .near_miss_max, oldest first out.";
caller == this || caller_perms().wizard || raise(E_PERM);
{npc, who, text, result} = args;
typeof(result) == TYPE_MAP || return 0;
status = `result["status"] ! ANY => ""';
reason = `result["reason"] ! ANY => ""';
score = `result["score"] ! ANY => 0.0';
sem = `result["semantic"] ! ANY => []';
typeof(sem) == TYPE_MAP || (sem = []);
semi = sem && !(`sem["accepted"] ! ANY => 0') && `sem["intent"] ! ANY => "NONE"' != "NONE";
if (!(status == "AMBIGUOUS" || (status == "NONE" && reason == "below threshold" && score >= this.clarify_floor) || (status != "MATCH" && semi)))
  return 0;
endif
key = $su:trim($su:lowercase(text));
key = key[1..min(200, $)];
!key || maphaskey(this.near_miss_dropped, key) && return 0;
ranked = `result["ranked"] ! ANY => {}';
top = ranked ? ranked[1] | [];
two = length(ranked) > 1 ? ranked[2] | `result["runner_up"] ! ANY => []';
cid = `who.character_id ! ANY => 0';
list = this.near_misses;
for i in [1..length(list)]
  e = list[i];
  if (e["key"] == key)
    e["count"] = e["count"] + 1;
    e["last"] = time();
    e["npc"] = npc;
    cid in e["cids"] || (e["cids"] = {@e["cids"], cid}[max(1, $ - 9)..$]);
    this.near_misses = {@listdelete(list, i), e};
    return e["id"];
  endif
endfor
this.near_miss_next = this.near_miss_next + 1;
e = ["id" -> this.near_miss_next, "key" -> key, "text" -> text[1..min(200, $)], "first" -> time(), "last" -> time(), "count" -> 1, "cids" -> {cid}, "npc" -> npc, "status" -> status, "reason" -> reason, "score" -> score, "guess" -> `top["intent"] ! ANY => "NONE"', "phrase" -> `top["phrase"] ! ANY => ""', "second" -> `two["intent"] ! ANY => ""', "second_score" -> `two["score"] ! ANY => 0.0', "sem" -> sem ? ["intent" -> `sem["intent"] ! ANY => ""', "score" -> `sem["score"] ! ANY => 0.0', "phrase" -> `sem["phrase"] ! ANY => ""', "reason" -> `sem["reason"] ! ANY => ""'] | []];
list = {@list, e};
length(list) > this.near_miss_max && (list = list[$ - this.near_miss_max + 1..$]);
this.near_misses = list;
return e["id"];
=== verb review_near_miss {"this", "none", "this"}
":review_near_miss(STR action, INT id, STR intent, STR phrase, OBJ staff) => MAP outcome. The staff side of @nearmiss. Wizard callers only.";
"  action confirm: add <phrase> (default: the line as heard) to .extra_phrases[<intent>] (default: the matcher's guess), so every NPC whose profile set has that intent hears it. action none: add it to .extra_phrases[\"NONE\"], the junk class every NPC set has and the semantic NONE sink reads. action drop: discard it and never keep that line again. action undo: <id> is a review number; take that review's phrase back out.";
"  confirm/none/undo bump .rev (cached indexes rebuild; the native library's phrase tables are keyed by content) and re-run :run_probe. If the probe gets worse the change is reverted and the outcome says so.";
"  Each review is kept in .near_miss_reviews as [n, time, by (character_id), action, text, intent, phrase]. Outcome keys: ok, msg, and for confirm/none: probe {right, total}, check (how the NPC now hears the phrase).";
caller_perms().wizard || caller_perms() == this.owner || raise(E_PERM);
{action, id, ?intent = "", ?phrase = "", ?staff = player} = args;
by = `staff.character_id ! ANY => 0';
if (action == "undo")
  revs = this.near_miss_reviews;
  r = 0;
  for x in (revs)
    x["n"] == id && (r = x);
  endfor
  if (!r || !(r["action"] in {"confirm", "none"}) || `r["undone"] ! ANY => 0')
    return ["ok" -> 0, "msg" -> tostr("No review ", id, " to undo.")];
  endif
  ep = this.extra_phrases;
  list = `ep[r["intent"]] ! ANY => {}';
  if (!(r["phrase"] in list))
    return ["ok" -> 0, "msg" -> tostr("\"", r["phrase"], "\" is no longer in ", r["intent"], ".")];
  endif
  list = setremove(list, r["phrase"]);
  list ? (ep[r["intent"]] = list) | (ep = mapdelete(ep, r["intent"]));
  this.extra_phrases = ep;
  this.rev = this.rev + 1;
  for i in [1..length(revs)]
    revs[i]["n"] == id && (revs[i]["undone"] = time());
  endfor
  this.near_miss_reviews = revs;
  p = this:run_probe();
  return ["ok" -> 1, "msg" -> tostr("Took \"", r["phrase"], "\" back out of ", r["intent"], "."), "probe" -> {p[1], p[2]}];
endif
e = 0;
at = 0;
for i in [1..length(this.near_misses)]
  this.near_misses[i]["id"] == id && ((e = this.near_misses[i]) || 1) && (at = i);
endfor
e || return ["ok" -> 0, "msg" -> tostr("No near miss ", id, ".")];
if (!(action in {"confirm", "none", "drop"}))
  return ["ok" -> 0, "msg" -> "Unknown action."];
endif
npc = e["npc"];
if (action == "drop")
  d = this.near_miss_dropped;
  d[e["key"]] = time();
  this.near_miss_dropped = d;
  intent = "";
  phrase = "";
else
  intent = action == "none" ? "NONE" | intent || e["guess"];
  phrase = $su:trim($su:lowercase(phrase || e["text"]));
  while (phrase && phrase[$] in {".", "!", "?", ","})
    phrase = phrase[1..$ - 1];
  endwhile
  phrase || return ["ok" -> 0, "msg" -> "Nothing left of that line to add."];
  action == "confirm" && (!intent || intent == "NONE") && return ["ok" -> 0, "msg" -> "Name the intent: @nearmiss/confirm <n> = <intent>. To keep it unmatched use @nearmiss/none."];
  known = {"NONE", @mapkeys(this.extra_phrases), @mapkeys(this.move_profiles)};
  if ($recycler:valid(npc))
    known = {@known, @mapkeys(`npc:intent_profiles_for() ! ANY => []')};
  endif
  intent in known || return ["ok" -> 0, "msg" -> tostr("\"", intent, "\" is not an intent ", $recycler:valid(npc) ? npc.name + " has" | "anyone has", ".")];
  ep = this.extra_phrases;
  list = `ep[intent] ! ANY => {}';
  phrase in list && return ["ok" -> 0, "msg" -> tostr("\"", phrase, "\" is already a phrase of ", intent, ".")];
  before = this:run_probe();
  old_rev = this.rev;
  ep[intent] = {@list, phrase};
  this.extra_phrases = ep;
  this.rev = old_rev + 1;
  after = this:run_probe();
  if (after[1] < before[1])
    list ? (ep[intent] = list) | (ep = mapdelete(ep, intent));
    this.extra_phrases = ep;
    this.rev = old_rev + 2;
    bad = { tostr(r[2], ": \"", r[3], "\" -> ", r[4] == "MATCH" ? r[5] | r[4]) for r in (after[3]) };
    return ["ok" -> 0, "msg" -> tostr("Not added: the probe set got worse (", after[1], "/", after[2], " against ", before[1], "/", before[2], "). Edit the phrase and try again."), "fails" -> bad[1..min(5, $)]];
  endif
endif
nm = this.near_misses;
this.near_misses = listdelete(nm, at);
n = length(this.near_miss_reviews) ? this.near_miss_reviews[$]["n"] + 1 | 1;
this.near_miss_reviews = {@this.near_miss_reviews, ["n" -> n, "time" -> time(), "by" -> by, "action" -> action, "text" -> e["text"], "intent" -> intent, "phrase" -> phrase]}[max(1, $ - 199)..$];
action == "drop" && return ["ok" -> 1, "n" -> n, "msg" -> tostr("Dropped \"", e["text"], "\". That line will not be kept again.")];
out = ["ok" -> 1, "n" -> n, "probe" -> {after[1], after[2]}, "msg" -> tostr("Added \"", phrase, "\" to ", intent, " (review ", n, ").")];
if ($recycler:valid(npc))
  r = `this:match(e["text"], npc:intent_profiles_for(), {}, npc:intent_options($nothing)) ! ANY => []';
  r && (out["check"] = tostr(npc.name, " now hears \"", e["text"], "\" as ", r["status"] == "MATCH" ? r["intent"] | r["status"], " (", r["reason"], ", ", floatstr(r["score"], 2), ")."));
endif
return out;