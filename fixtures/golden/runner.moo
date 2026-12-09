fork (0)
 OUT = "zero-tmp/golden/cases/@OUT@.jsonl";
 try
  m = $intent_matcher;
  who = toobj("#0000FC-A18ADDBF18");
  specs = parse_json(worker_request("file", {"read", "zero-tmp/golden/cases/@SPECS@.json"}));
  A = @A@;
  B = min(@B@, length(specs));
  worker_request("file", {"write", OUT, ""});
  lab = [];
  pk = [];
  mk = [];
  nc = [];
  buf = {};
  cnt = 0;
  for si in [A..B]
    suspend(0);
    sp = specs[si];
    grp = sp[1];
    n = toobj(sp[2]);
    line = sp[3];
    extra = sp[4];
    sco = length(sp) >= 5 ? sp[5] | 0;
    omod = length(sp) >= 6 ? sp[6] | [];
    rec = ["group" -> grp, "spec_no" -> si, "npc" -> n, "npc_name" -> `n.name ! ANY => ""', "line" -> line, "meta" -> extra];
    try
      if (!maphaskey(nc, n))
        p = n:intent_profiles_for();
        o = n:intent_options(who);
        s = n:intent_scope(who);
        nc[n] = {p, o, s};
      endif
      {p, opts, scoped} = nc[n];
      pkey = value_hash(p)[1..12];
      if (!maphaskey(pk, pkey))
        pk[pkey] = 1;
        worker_request("file", {"write", "zero-tmp/golden/profiles/" + pkey + ".json", generate_json(p)});
      endif
      for v, k in (typeof(omod) == TYPE_MAP ? omod | [])
        if (v == "__del__")
          opts = `mapdelete(opts, k) ! ANY => opts';
        elseif (k == "last_order")
          opts[k] = { {toobj(e[1]), e[2], e[3], e[4]} for e in (v) };
        else
          opts[k] = v;
        endif
      endfor
      if (typeof(sco) == TYPE_LIST)
        scoped = { toobj(x) for x in (sco) };
      endif
      srec = {};
      for o in (scoped)
        if (!maphaskey(lab, o))
          suspend(0);
          lab[o] = ["obj" -> o, "valid" -> $recycler:valid(o), "name" -> `o.name ! ANY => ""', "labels" -> `m:entity_labels(o) ! ANY => {}'];
        endif
        srec = {@srec, lab[o]};
      endfor
      menu = `opts["menu"] ! ANY => {}';
      mkey = 0;
      if (menu)
        mkey = value_hash(menu)[1..12];
        if (!maphaskey(mk, mkey))
          mk[mkey] = 1;
          worker_request("file", {"write", "zero-tmp/golden/menus/" + mkey + ".json", generate_json(menu)});
        endif
      endif
      full = p;
      for x, id in (m.extra_phrases)
        if (maphaskey(full, id))
          pp = full[id];
          pp["phrases"] = {@`pp["phrases"] ! ANY => {}', @x};
          full[id] = pp;
        endif
      endfor
      if (menu && maphaskey(full, "buy"))
        for pp, id in (m.move_profiles)
          maphaskey(full, id) || (full[id] = pp);
        endfor
      endif
      fkey = value_hash(full)[1..12];
      if (!maphaskey(pk, fkey))
        pk[fkey] = 1;
        worker_request("file", {"write", "zero-tmp/golden/profiles/" + fkey + ".json", generate_json(full)});
      endif
      opts["debug"] = 1;
      rec["profiles"] = pkey;
      rec["full_profiles"] = fkey;
      rec["scoped"] = srec;
      rec["options"] = ["menu" -> mkey, "drop" -> `opts["drop"] ! ANY => {}', "last_order" -> `opts["last_order"] ! ANY => 0', "slot_terms" -> `opts["slot_terms"] ! ANY => 0', "debug" -> 1];
      try
        rec["expect"] = m:match(line, p, scoped, opts);
      except err (ANY)
        rec["expect_error"] = toliteral(err[1]);
        rec["error_msg"] = err[2];
      endtry
    except err (ANY)
      rec["setup_error"] = toliteral(err[1]);
      rec["error_msg"] = err[2];
    endtry
    buf = {@buf, generate_json(rec)};
    cnt = cnt + 1;
    if (length(buf) >= 100)
      worker_request("file", {"append", OUT, {@buf, ""}});
      buf = {};
    endif
  endfor
  buf && worker_request("file", {"append", OUT, {@buf, ""}});
  worker_request("file", {"write", "zero-tmp/golden/cases/@OUT@.done", tostr(cnt)});
 except e (ANY)
  worker_request("file", {"write", "zero-tmp/golden/cases/@OUT@.err", toliteral(e)});
 endtry
endfork
return "forked @OUT@";
