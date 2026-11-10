"""Synthetic training / test data for the user-act head: change | correction | hedge | firm.

Honest design: templates are split, not just domains. The test split uses domains AND sentence templates the
training split never saw, so a good score cannot come from memorising either. It is still templated text, so
the natural-language check in eval/verifier_cases.json (hand-written, not templated) is the one to quote."""
from __future__ import annotations

import random

from eval.scenarios import DOMAINS

# {s}=subject {a}=attribute {v}=new value {o}=old value {u}=unit
TEMPLATES = {
    "change": [
        "Now the {s} {a} is {v} {u}.", "Let's go with {v} {u} for the {s} {a} instead.", "Change the {a} of the {s} to {v} {u}.",
        "We've decided the {s}'s {a} will be {v} {u} from here on.", "Make the {s} {a} {v} {u}.", "Update the {a} of the {s}: {v} {u}.",
        "Switch the {s} {a} to {v} {u}.", "I've thought it over and the {s} {a} should go to {v} {u}.", "Bump the {s}'s {a} up to {v} {u}.",
        "On reflection, we'll set the {s} {a} at {v} {u}.", "The {s} {a} is now {v} {u}, not {o}.", "Let's move the {s} {a} to {v} {u}.",
        "After the review the {s} {a} becomes {v} {u}.", "Go ahead and raise the {s} {a} to {v} {u}.",
    ],
    "correction": [
        "Sorry, I misspoke: the {s} {a} is {v} {u}.", "That was wrong, the {a} of the {s} is {v} {u}.", "Actually no, {v} {u} is the right {s} {a}.",
        "I got that backwards: the {s}'s {a} is {v} {u}.", "My mistake, I meant {v} {u} for the {s} {a}.", "Scratch that, the {s} {a} is {v} {u}.",
        "I gave you the wrong number earlier; the {s} {a} is {v} {u}.", "Correction: the {a} of the {s} should read {v} {u}.",
        "Oops, typo. The {s} {a} is {v} {u}.", "I mixed it up, it's {v} {u} for the {s} {a}.", "No wait, I said {o} but the {s} {a} is {v} {u}.",
        "That figure was incorrect; the {s} {a} is really {v} {u}.", "I was mistaken about the {s} {a}, it is {v} {u}.",
    ],
    "hedge": [
        "Maybe the {s} {a} could be {v} {u}?", "I'm not sure, perhaps {v} {u} for the {s} {a}.", "I was wondering whether the {s}'s {a} might be {v} {u}.",
        "Possibly {v} {u} for the {a} of the {s}, but I haven't decided.", "Hmm, what about {v} {u} for the {s} {a}?", "I'm leaning towards {v} {u} for the {s} {a}, not certain.",
        "Could we think about {v} {u} for the {s} {a}?", "I think it might be around {v} {u} for the {s} {a}, but don't quote me.", "Something like {v} {u}, perhaps, for the {s} {a}.",
        "I'm torn, the {s} {a} might be {v} {u} or it might not.", "Just thinking aloud: {v} {u} for the {s} {a}?", "Not sure yet, maybe {v} {u} for the {s} {a}.",
        "It could be {v} {u}, I really can't say, for the {s} {a}.",
    ],
    "firm": [
        "The {s} {a} is {v} {u}.", "The {a} of the {s} is {v} {u}.", "It is definitely {v} {u} for the {s} {a}.", "The {s}'s {a} equals {v} {u}.",
        "We require {v} {u} for the {s} {a}.", "The {s} {a} stands at {v} {u}.", "For certain, the {a} of the {s} is {v} {u}.", "The {s} has a {a} of {v} {u}.",
        "Our {s} {a} is {v} {u}.", "The {s} {a} measures {v} {u}.", "I can confirm the {s} {a} is {v} {u}.", "The record shows the {s} {a} at {v} {u}.",
        "The {s} {a} is exactly {v} {u}.", "Its {a} is {v} {u}; that is the {s}.",
    ],
}
LABELS = ["change", "correction", "hedge", "firm"]


def build(seed: int = 7, n_per_class_train: int = 600, n_per_class_test: int = 150, holdout_domains: int = 6):
    rng = random.Random(seed)
    doms = list(DOMAINS)
    rng.shuffle(doms)
    test_doms, train_doms = doms[:holdout_domains], doms[holdout_domains:]
    tr_t, te_t = {}, {}
    for lab, tpls in TEMPLATES.items():
        tpls = list(tpls)
        rng.shuffle(tpls)
        k = max(2, int(len(tpls) * 0.3))
        te_t[lab], tr_t[lab] = tpls[:k], tpls[k:]

    def make(domains, templates, n):
        rows = []
        for lab in LABELS:
            for _ in range(n):
                s, a, u, _t, _o = rng.choice(domains)
                v, o = rng.randint(2, 900), rng.randint(2, 900)
                while o == v:
                    o = rng.randint(2, 900)
                text = rng.choice(templates[lab]).format(s=s, a=a, v=v, o=o, u=u)
                earlier = f"The {s} {a} is {o} {u}."
                rows.append({"text": text, "earlier": earlier, "label": lab})
        rng.shuffle(rows)
        return rows

    return make(train_doms, tr_t, n_per_class_train), make(test_doms, te_t, n_per_class_test), \
        {"train_domains": [d[0] for d in train_doms], "test_domains": [d[0] for d in test_doms]}
