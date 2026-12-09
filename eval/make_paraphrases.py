#!/usr/bin/env python3
"""Build fixtures/semantic/paraphrases.jsonl.

Hand-written paraphrase pools per intent (worded away from the authored
phrases), NPC-specific where the intent depends on a menu, plus a pool of
out-of-scope lines that must be NONE for every NPC.

Split: dev/test by a stable hash of the normalised line, 30% test, so a line
string sits in one split for every NPC (no leakage across NPCs).
"""
import hashlib, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROF = os.path.join(ROOT, "fixtures/semantic/profiles")
OUT = os.path.join(ROOT, "fixtures/semantic/paraphrases.jsonl")
NPCS = ["phlox", "artem", "ava", "charlotte", "harry", "sato"]
PER_NPC = 8

POOLS = {
"apology": [
    "my bad", "whoops, didnt mean it like that", "ah crap, my mistake", "soz",
    "pardon me, that came out wrong", "i take it back", "that was out of line, sorry about that",
    "excuse me, that was rude of me", "didnt mean to offend ya", "ugh, i messed up, sorry",
    "apologies mate", "my fault entirely", "i shouldnt have said that", "srry",
],
"compliment": [
    "you're alright, you know that", "love the look you got going", "you run a tight ship",
    "respect, seriously", "you've got style", "nice threads", "damn youre good",
    "best service on the deck", "you're a legend", "i dig your vibe", "solid work there",
    "you clean up nice", "great hair", "you've always been sound to me",
],
"contacts": [
    "who you connected to round here", "got friends in useful places?", "whos in your network",
    "anybody you could point me to", "who are the people you deal with", "you got connections?",
    "who runs with you", "know any useful folks", "who should i be talking to",
    "who you got in your phone", "any names you can give me", "you know ppl?",
    "who do you do business with", "which faces do you know round here",
],
"enemy_query": [
    "who pisses you off", "anyone you got beef with", "who's on your bad side",
    "got any enemies", "who do you stay away from", "who you feuding with",
    "anyone round here you can't stand", "who wronged ya", "who would you like to see gone",
    "who's your nemesis", "who you got a problem with", "any rivals?",
    "who gets on your nerves", "who do you hold a grudge on",
],
"farewell": [
    "im out", "gotta run", "laterz", "peace", "time i was off", "catch ya", "ok im heading out",
    "ttyl", "so long", "i'll be going now", "be seeing ya", "cya round", "gotta bounce", "nite",
],
"friend_query": [
    "who are your mates", "who you tight with", "who's your best friend", "got any pals around",
    "who do you chill with", "who you roll with", "who watches out for you",
    "who's in your corner", "who do you like hanging with", "anyone you'd call a friend",
    "who would you go to in a pinch", "who are your people", "whos ur bestie",
    "who do you kick it with",
],
"gift_prefs": [
    "what are you into", "what kind of present would you want", "what's your fav snack",
    "if i bought you something what would it be", "what do you enjoy", "what makes you smile",
    "what's your poison", "what treats do you like", "whats ur fave thing",
    "any gift ideas for you", "what would you want for your birthday", "flowers or chocolate?",
    "what do you fancy most", "what are your favorite things",
],
"gig_accept": [
    "yeah i'll take that gig", "deal, i'll do the set", "alright i'm up for it", "book me",
    "i'll perform tonight", "you got yourself a musician", "fine, i'll do the show",
    "sure, i'll jam for ya", "ok let's do it", "consider it done, i'll play",
],
"gig_pickup": [
    "got a package for me?", "came to grab a delivery", "i'm the runner", "courier here",
    "picking up an order", "need to collect a drop", "you got a parcel waiting",
    "sent here for a package", "is the delivery ready", "where's the package i'm meant to take",
    "i'm doing the delivery run", "here for the drop", "the courier job, i'm here for it",
    "pkg ready?",
],
"greeting": [
    "sup", "hey hey", "oi there", "evenin", "yo yo", "g'day", "whats up", "heyo", "mornin all",
    "ello", "hullo", "salutations", "wassup", "hey you",
],
"identity_query": [
    "and who might you be", "what do people call you", "whats your handle", "name?",
    "who's this then", "you got a name or what", "what do they call ya", "who am i dealing with",
    "your name is?", "u are?", "remind me your name", "what's ur name again", "who're you",
    "and you'd be?",
],
"identity_request": [
    "go on, introduce yourself", "say who you are", "give me an intro", "intro yourself pls",
    "tell me who i'm talking to", "do the introductions", "let's get acquainted, who are you",
    "present yourself", "introductions?", "give us your name and what you do",
],
"insult": [
    "screw you", "you're a joke", "get bent", "what a clown", "drop dead", "bugger off",
    "you're trash", "go to hell", "nobody likes you", "you're dumb as rocks", "eat dirt",
    "your face is ugly", "buzz off loser", "you smell like a sewer",
],
"job_loan": [
    "need some gear for the shift", "lend us a toolbox", "can i have the tools for today",
    "i'll need equipment to do the job", "mind if i grab a kit", "hand me some gear",
    "gimme a toolkit to work with", "can i take a set of tools", "any spare kit for me",
    "i forgot my tools, can you loan some", "equipment please", "need a toolbox to start",
    "tools?", "can i check out a kit",
],
"job_pay": [
    "where's my money", "time to settle up", "cash me out", "i'd like what i'm owed",
    "pay up boss", "gimme my earnings", "settle my wages", "show me the money",
    "i'm owed for the week", "can i collect what i earned", "salary please", "what i'm owed?",
    "i want my cut for the week", "i've earned my pay, hand it over",
],
"job_quit": [
    "i'm done, find someone else", "this job's not for me, i'm out", "im outta here for good",
    "i'm leaving the company", "i want out of this job", "i'm hanging up my apron",
    "count me out from now on, i'm done working for you", "terminate my employment",
    "i'm stepping down", "no more shifts for me", "i'm through with this gig",
    "i'm calling it quits", "this is my last day", "i wanna stop working here",
],
"job_report": [
    "i'm the new guy", "first day, where do you want me", "clocking in", "ready for my shift",
    "the new employee is here", "you took me on, so here i am", "here to work my first day",
    "reporting in", "showed up for the job you gave me", "new starter here",
    "i was told to come in today", "i'm on the schedule today", "start me up boss",
    "here for my shift",
],
"job_status": [
    "how's my performance been", "am i doing ok here", "any feedback on my work",
    "how am i shaping up", "you happy with me", "am i pulling my weight",
    "any chance of moving up", "when's my raise", "do i get promoted soon",
    "am i on track", "how are my shifts going", "rate my work",
    "is the boss pleased with me", "am i doing alright on the job",
],
"opinion_query": [
    "what do you make of harry", "thoughts on charlotte?", "how do you rate phlox",
    "your view on ava?", "is artem any good", "what's your read on sato",
    "you rate that guy?", "is she trustworthy in your view", "what's the deal with him, you like him?",
    "would you vouch for his character", "what's your gut say about her", "do you trust harry",
    "how's charlotte strike you", "opinion on the cook?",
],
"place_query": [
    "where do you hang out", "where do you go after work", "what's your fav spot",
    "where can i catch you off shift", "where do you chill", "where's your local",
    "where do you unwind", "any spot you like", "where do you spend your evenings",
    "where you usually at", "best hangout round here?", "where would i find you on your day off",
    "where do you go for fun", "where's your go-to place",
],
"rumor_query": [
    "what's the buzz", "any dirt", "what's new around here", "spill the tea", "heard anything?",
    "what are folks whispering about", "any news?", "anything juicy", "whats the latest",
    "what's goin on round here", "any scuttlebutt", "fill me in on what's happening",
    "hear anything good lately", "what's the chatter",
],
"self_query": [
    "what's your background", "how'd you end up here", "tell me ur story",
    "who are you really, like, deep down", "what's your history", "what's your thing",
    "so what's your job", "what do you do for a living", "where are you from",
    "how long you been here", "what's your life like", "what makes you tick",
    "share a bit about you", "how did you get into this line of work",
],
"sell": [
    "wanna buy my old jacket", "i got a knife to offload", "will you pay for this lighter",
    "interested in some scrap", "how much would you give me for this watch",
    "i'm looking to get rid of this pistol", "can i pawn this ring with you", "buy this off me?",
    "i'll part with my boots for cash", "you buying?", "got a coat i could trade you for cash",
    "want my spare datapad",
],
"thanks": [
    "appreciate ya", "you're a star", "much obliged", "nice one", "big thanks", "ty",
    "grateful", "owe you one", "legend, thanks", "thx a bunch", "props", "cheers mate",
    "that's real kind, thank ya", "thankee",
],
"vouch": [
    "put in a good word for me", "can you hook me up with a fixer", "get me in with your people",
    "will you recommend me to someone", "can you set me up with a johnson",
    "i need someone to back me", "can you connect me with someone who has work",
    "know a fixer you could send me to", "can you make an introduction for me",
    "say i'm good to your contacts", "get me a meeting with a fixer", "speak up for me?",
    "can you link me with a johnson", "be my reference",
],
"wellbeing_query": [
    "how's life", "you good?", "how ya holding up", "hows things", "everything ok with you",
    "how's your night going", "what's new with you", "u ok?", "doing alright?",
    "how you been keeping", "hows tricks", "all good with ya", "how's the day treating you",
    "how you feeling",
],
"work": [
    "any openings", "lookin for employment", "can i earn some cash here", "u got jobs?",
    "i could use a paying gig", "need a hand with anything paid", "any shifts free",
    "taking on staff?", "i want a job", "got anything that pays", "is there work for me",
    "need workers?", "how do i get hired", "any odd jobs",
],
"need": [
    "anything i can do for you", "what are you after", "you short on anything",
    "what would help you out", "can i get you anything", "you missing something",
    "what are you looking for", "how can i help you", "do you lack anything",
    "anything you're hunting for",
],
}

# Menu-specific pools.
BUY = {
"phlox": [
    "crack me open a brewski", "lemme grab a pizza slice", "slide a bottle of pyrosec my way",
    "beer me", "i'll have a soda", "a water for me", "set me up with a pyrosec",
    "hit me with a beer", "one slice of pizza", "gonna need a beer", "pizza pls",
    "could i trouble you for a cola", "pass me a cold beer", "grab me a bottle",
],
"artem": [
    "hook me up with a coffee", "lemme get the pancakes", "i'll go with the omelette",
    "patty melt for me", "set me up with the chili burger", "gonna have the meatloaf",
    "chicken strips pls", "coffee black", "a bowl of chili", "breakfast burger, extra crispy",
    "i'll grab a coffee", "stack of pancakes", "coffe pls", "one omlette",
],
"other": [
    "lemme purchase that lighter off ya", "how about you sell me a smoke",
    "i'll pay for one of those stims", "name your price for the knife", "i wanna buy a jacket",
    "can i pick up a datapad from you", "take my cash for a medkit", "i'm buying, got any ammo",
    "sell me a smoke", "what'll you take for the jacket you got",
],
}
MENU = {
"common": [
    "whatcha got", "what's on offer", "what kinda stuff you got", "whats available",
    "read me the specials", "got a list of what you do", "what can i order", "wat u got",
    "what are my options", "let's see what you've got", "what's cooking",
],
"phlox": ["what's on tap", "got a drinks list", "what you pouring tonight"],
"artem": ["anything to nibble on", "what grub you got", "whats for breakfast", "what kinda food you do"],
}
PRICE = {
"phlox": ["what's a slice run me", "how many cats for a beer", "beer price?", "what's pyrosec go for",
          "how pricey is the soda", "cost of a water?", "what do i owe for a pizza slice",
          "beer, how much?", "what are you asking for the pyrosec"],
"artem": ["what'll the coffee set me back", "how pricey is the omelette", "patty melt price?",
          "how many cats for pancakes", "what are you asking for the chili burger",
          "meatloaf, how much?", "what's the damage for a coffee", "cost of the chicken strips?",
          "whats a chili bowl go for"],
}

NONE = [
    # weather / environment
    "whats the weather like up top", "is it raining outside", "cold today huh", "think it'll storm",
    "the air recyclers stink today", "kinda hot in here", "it's freezing", "lights are flickering again",
    "is the sun out", "smells like ozone in here", "hear that thunder?", "this place is dusty",
    # lore / world questions
    "when was the torch built", "who founded the welles collective", "what year is it",
    "how far is earth from here", "what's the population of the station", "who runs the government",
    "is the war over", "what is pyrosec made of", "how do the engines work", "why is it called the torch",
    "what's the history of this deck", "are there aliens", "where does the maglev go",
    "whats the quickest way to the maglev", "how do i get to the docks", "which way to the clinic",
    "where is the nearest bathroom", "where's the elevator", "is the market open",
    # directions / meta
    "where can i buy a gun", "where can i get my hair cut", "where can i find a doctor",
    # roleplay statements
    "i just got off a long shift", "my feet are killing me", "i lost my keys somewhere",
    "my sister lives on deck nine", "i used to fly freighters", "i'm waiting for a friend",
    "i had the weirdest dream last night", "i think someone's following me", "i'm new in town",
    "i was born on mars", "my cat is sick", "i just moved into an apartment upstairs",
    "i got mugged on the way here", "the foreman yelled at me again", "i'm saving up for a ship",
    "i hate mondays", "i can't sleep lately", "my wristpad is broken", "i like this song",
    "this chair is wobbly", "i'm just looking around", "i'm killing time", "i don't know anyone here",
    "i dont want work, just looking around", "i got a job for you actually", "i'll be right back",
    "my boss is a nightmare", "i forgot what i came here for", "i'm a pilot",
    "someone left their bag here", "that guy over there is staring at me", "i need to call my mom",
    # emotes as text / stage directions
    "*waves*", "*nods*", "*sits down at the counter*", "*shrugs*", "*sighs heavily*",
    "*looks around nervously*", "*taps fingers on the bar*", ":smiles", "/me yawns", "lol", "lmao",
    "haha", "hmm", "...", "?", "!!!", "ugh", "meh", "huh", "o.o", ":)", "xD", "*coughs*",
    "*cracks knuckles*", "*stretches*", "*checks wristpad*", "*leans on the counter*",
    # mistyped commands
    "l", "inv", "i", "look", "n", "s", "e", "w", "u", "d", "get all", "score", "who", "@who",
    "help", "exits", "drop jacket", "wear coat", "take beer", "examine bar", "l at bartender",
    "inventory", "say hi", "emote waves", "@quit", "quit", "count", "stand", "sit", "west",
    "open door", "read sign", "ooc brb", "pose waves", "hp", "stats", "skills", "sleep",
    # nonsense
    "asdf", "jkl;", "qwerty", "blarg", "fnord", "the purple elephant sings at dawn",
    "banana phone", "zzz", "aaaaaa", "potato", "glorp zib", "the quick brown fox",
    "ham sandwich theory", "flibbertigibbet", "1234", "test", "testing testing",
    "sdfkjh sdf", "ok ok ok ok", "blah blah blah", "wat", "hrrm", "eh", "wobble",
    # banking (no banking intents)
    "i want to open an account", "can i take out a loan", "whats my balance",
    "i need to deposit 500 cats", "how do i withdraw money", "who runs this bank",
    "what's the interest rate", "transfer 100 cats to my friend", "can i get a credit line",
    "close my account", "i need a mortgage", "how much is in my savings", "is my money safe here",
    "wire some money for me", "can i cash a cheque",
    # other-NPC requests / services nobody here offers
    "can you fix my wristpad", "can you cut my hair", "dye my hair blue", "patch up my arm",
    "i need a doctor", "can you repair my gun", "rent me a room", "can you tattoo me",
    "fly me to the docks", "teach me to shoot", "can you hack this terminal", "unlock this door for me",
    "call the police", "read my fortune", "give me a ride", "sell me a ship",
    "can i rent a locker", "fix my implant", "can you heal me", "train me in combat",
    # misc questions without an intent
    "what time is it", "is that real wood", "what's that smell",
    "did you see the game last night", "are you open", "is this seat taken", "can i sit here",
    "do you have wifi", "where's the restroom", "can i smoke in here", "is it always this busy",
    "do you speak spanish", "are you a robot", "what's two plus two", "can you keep a secret", "do you believe in god",
    "what's the meaning of life", "is the food here safe", "what's the wifi password",
    "how late is it", "who won the election",
    # negated / declined requests (side-effect must stay NONE)
    "i dont want a beer", "no thanks, i'm good", "never mind the beer", "cancel that coffee",
    "i won't be needing anything", "not hungry", "nah im fine", "i don't need a job",
    "i'm not quitting", "don't pay me yet",
    # statements about third parties
    "harry owes me money", "charlotte is pretty", "the cook burned my toast once", "ava works too much",
    "phlox waters down the drinks", "sato scares me", "my friend says hi", "tell harry i said hi",
    "have you seen my friend", "did a guy in a red coat come by",
    # short replies / fragments with no intent
    "yes", "no", "maybe", "ok", "sure", "whatever", "fine", "right", "hm ok", "i see",
    "interesting", "really?", "no way", "for real?", "good to know",
    "if you say so", "fair enough",
]

def norm(s):
    return " ".join(s.lower().split())

def split_of(line):
    h = int(hashlib.sha1(norm(line).encode()).hexdigest(), 16) % 100
    return "test" if h < 30 else "dev"

def main():
    profiles = {n: json.load(open(os.path.join(PROF, n + ".json")))["profiles"] for n in NPCS}
    rows = []
    seen_none = set()
    for n in NONE:
        assert norm(n) not in seen_none, n
        seen_none.add(norm(n))
    for i, npc in enumerate(NPCS):
        intents = [k for k in profiles[npc] if k != "NONE"]
        for intent in sorted(intents):
            if intent == "buy":
                pool = BUY[npc] if npc in BUY else BUY["other"]
            elif intent == "menu_query":
                pool = MENU["common"] + MENU.get(npc, [])
            elif intent == "price_query":
                pool = PRICE[npc]
            else:
                pool = POOLS[intent]
            # rotate so NPCs get overlapping but different windows
            k = min(PER_NPC, len(pool))
            start = (i * 3) % len(pool)
            pick = [pool[(start + j) % len(pool)] for j in range(k)]
            for line in pick:
                rows.append({"npc": npc, "line": line, "expect": intent, "split": split_of(line)})
        for line in NONE:
            rows.append({"npc": npc, "line": line, "expect": "NONE", "split": split_of(line)})
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ins = [r for r in rows if r["expect"] != "NONE"]
    print(len(rows), "rows;", len(ins), "in-scope;", len(rows) - len(ins), "NONE rows;",
          len(NONE), "unique NONE lines;", len({norm(r['line']) for r in ins}), "unique in-scope lines;",
          "test frac", round(sum(r["split"] == "test" for r in rows) / len(rows), 3))

if __name__ == "__main__":
    main()
