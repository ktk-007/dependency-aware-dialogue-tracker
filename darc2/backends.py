"""Language backends. All implement:

    propose(user_text, state_text, recent_chat) -> str | list   # raw operations
    reply(user_text, state_text, change_summary, recent_chat) -> str   (optional)

- HeuristicBackend: offline, deterministic, zero dependencies. Linguistic cues only
  (no domain vocabulary). It exists so the live demo can never fail because of a
  GPU, a download or a network; it is NOT the research claim. Use HFBackend or
  OllamaBackend for free-form language.
- HFBackend: local Hugging Face model (default Qwen2.5-1.5B-Instruct, fits 6 GB).
- OllamaBackend: any model served by a local Ollama (default qwen2.5:3b).
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Optional

from .types import Kind, SELECTED_STAGES, Status, norm, to_number

# --------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = """You maintain the dialogue state of a conversation as structured operations.
Read the latest user message and the current state, then output ONLY a JSON object:
{"operations": [ ... ]}

Each operation has:
  op: ADD | REVISE | CORRECT | CONTRADICT | RETRACT | CONFIRM | DECIDE | HYPOTHESIZE | LINK
  kind: FACT | ASSUMPTION | CONSTRAINT | DECISION
  subject: the entity the statement is about (omit if none)
  attribute: the property, or the topic of a decision
  value: the value (numbers as numbers), or the chosen option for a decision
  unit: optional
  target: id of an existing state item, e.g. "F2", when you are changing something already in state
  depends_on: list of ids or "subject.attribute" this item depends on (ONLY real dependencies the user expressed)
  For CONSTRAINT: comparator (<=, <, >=, >, ==), bound (number), aggregate ("sum" for a combined limit, else "none")
  For DECISION: stage (CONSIDERED, PROPOSED, SELECTED, CONFIRMED, WITHDRAWN) and group (shared by alternatives)

  For PREFER (a like, dislike or priority; NOT a fact and NOT a requirement): value, polarity (positive|negative),
  preference_type (explicit|inferred), priority (low|medium|high), condition (when it applies, e.g. "for <context>"),
  confidence (0-1; below 1 for inferred), tradeoff_with (ids of preferences it trades off against)
  Optional on any operation: scope (a temporary value, e.g. "for <period>"), certainty (0-1; use <0.6 for "maybe", "I think"),
  conflicts_with (ids this item cannot coexist with: you judge the meaning, the engine tracks it)

Rules:
- PREFER: "I prefer <thing>", "I don't like <thing>", "for <context> I want <thing>". Preferences never become facts or constraints.
- Hedged language ("maybe", "I think", "around") -> certainty below 0.6; the engine will ask instead of overwriting.
- REVISE: the user changes a value on purpose. CORRECT: the user says the earlier value was wrong.
- CONTRADICT: two incompatible claims were made and neither is retracted.
- HYPOTHETICAL language ("what if", "suppose") -> HYPOTHESIZE; never change committed state.
- Options being compared are separate DECISION items with stage CONSIDERED, not selections.
- Use target ids from the current state when updating. Do not re-add unchanged state.
- If nothing changes, output {"operations": []}.
- Never invent a target: "the cheaper one" or "that one" are copied as the value; the engine resolves or asks.
- No commentary, JSON only.

Definitions that matter:
- Use a unit ONLY if the user said one in this conversation. Otherwise leave "unit" out. Never guess a currency.
- "I like / love / prefer X" and "I don't like / hate / avoid X" are PREFER (polarity positive / negative), never a FACT
  about a named item. Do not invent facts the user did not state.
- Asking for suggestions or information ("suggest some", "tell me about X") changes no state: output {"operations": []}.
- A LIMIT the user sets on what they are buying or doing ("my budget is N", "under N", "at most N") is a CONSTRAINT.
  Only change a limit when the user is talking about the limit itself ("my budget", "make it N").
- The price or size of one specific named item ("the X costs N", "I want X for N") is a FACT about that item
  (subject = the item). It is NOT a change to the limit.
- A need or requirement ("I want one with Y", "it is for Z") is a FACT whose attribute names the need; give each
  need its own attribute (e.g. "needs Y", value "yes"). It is NOT a DECISION.
- A DECISION is only a choice between named options: option = value, group = what is being chosen.
  "how about X" -> CONSIDERED. "I want to buy X" or "let's get X" -> SELECTED, plus a FACT for any price stated.
  "I prefer X" for a named option -> PROPOSED.

Examples (placeholders only; apply the same pattern to any subject):
State: (empty)
User: I need a widget under 500 dollars for use at home.
{"operations": [{"op": "ADD", "kind": "CONSTRAINT", "subject": "widget", "attribute": "price", "comparator": "<", "bound": 500, "unit": "dollars", "alias": "budget"}, {"op": "ADD", "kind": "FACT", "subject": "widget", "attribute": "needs use at home", "value": "yes"}]}
State: [C1] budget < 500 dollars
User: I also want one with Y.
{"operations": [{"op": "ADD", "kind": "FACT", "subject": "widget", "attribute": "needs Y", "value": "yes"}]}
User: how about the Alpha model?
{"operations": [{"op": "ADD", "kind": "DECISION", "attribute": "widget", "value": "Alpha", "stage": "CONSIDERED", "group": "widget"}]}
User: I want to buy the Alpha for 800 dollars.
{"operations": [{"op": "DECIDE", "kind": "DECISION", "attribute": "widget", "value": "Alpha", "stage": "SELECTED", "group": "widget"}, {"op": "ADD", "kind": "FACT", "subject": "Alpha", "attribute": "price", "value": 800, "unit": "dollars"}]}
User: I prefer buying the Beta, around 700.
{"operations": [{"op": "ADD", "kind": "DECISION", "attribute": "widget", "value": "Beta", "stage": "PROPOSED", "group": "widget"}, {"op": "ADD", "kind": "FACT", "subject": "Beta", "attribute": "price", "value": 700, "certainty": 0.7}]}
User: Actually my budget is 900.
{"operations": [{"op": "REVISE", "kind": "CONSTRAINT", "target": "C1", "attribute": "price", "comparator": "<", "bound": 900, "unit": "dollars"}]}
User: Maybe 600?
{"operations": [{"op": "REVISE", "kind": "CONSTRAINT", "target": "C1", "attribute": "price", "comparator": "<", "bound": 600, "unit": "dollars", "certainty": 0.4}]}
User: I like light ones.
{"operations": [{"op": "PREFER", "value": "light weight", "polarity": "positive", "preference_type": "explicit", "priority": "medium"}]}
User: I don't like Z.
{"operations": [{"op": "PREFER", "value": "Z", "polarity": "negative", "preference_type": "explicit", "priority": "medium"}]}
User: Thanks, that helps.
{"operations": []}
"""

REPLY_PROMPT = """You are the assistant in a conversation. Reply naturally and briefly to the user.
You are given the committed state (authoritative) and what just changed. Rules:
- Only state values that appear in the committed state or in the user's message.
- Mention any constraint violation, stale item or open question listed under 'what changed'.
- Never present a hypothetical as committed."""


def _build_messages(user_text: str, state_text: str, chat) -> list[dict]:
    hist = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in (chat or [])[-2:])
    content = f"Current state:\n{state_text}\n\n" + (f"Recent turns:\n{hist}\n\n" if hist else "") + \
              f"Latest user message:\n{user_text}\n\nJSON:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


# --------------------------------------------------------------------------- Ollama
class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:3b", host: str = "http://localhost:11434", timeout: int = 120):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def _chat(self, messages, json_mode: bool, max_tokens: int = 500) -> str:
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens}}
        if json_mode:
            body["format"] = "json"
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"]

    def propose(self, user_text, state_text, chat=None):
        return self._chat(_build_messages(user_text, state_text, chat), True)

    def reply(self, user_text, state_text, change_summary, chat=None):
        msgs = [{"role": "system", "content": REPLY_PROMPT},
                {"role": "user", "content": f"Committed state:\n{state_text}\n\nWhat changed:\n{change_summary}\n\nUser said: {user_text}"}]
        return self._chat(msgs, False, 200)

    def chat(self, messages, json_mode: bool = False, max_tokens: int = 400, temperature: float = 0.3) -> str:
        if json_mode:
            return self._chat(messages, True, max_tokens)
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens}}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"]

    def models(self) -> list:
        with urllib.request.urlopen(self.host + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]


# --------------------------------------------------------------------------- Hugging Face
class HFBackend:
    name = "hf"

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", device: Optional[str] = None,
                 max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def _gen(self, messages, max_new_tokens: int) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    def propose(self, user_text, state_text, chat=None):
        return self._gen(_build_messages(user_text, state_text, chat), self.max_new_tokens)

    def reply(self, user_text, state_text, change_summary, chat=None):
        msgs = [{"role": "system", "content": REPLY_PROMPT},
                {"role": "user", "content": f"Committed state:\n{state_text}\n\nWhat changed:\n{change_summary}\n\nUser said: {user_text}"}]
        return self._gen(msgs, 160)

    def chat(self, messages, json_mode: bool = False, max_tokens: int = 400, temperature: float = 0.3) -> str:
        return self._gen(messages, max_tokens)


class FnLLM:
    """Wrap ANY chat function `fn(messages: list[dict]) -> str` (OpenAI/Anthropic client, a local model, a rule bot)
    so DARC can sit in front of it. This is the plugin seam."""
    name = "function"

    def __init__(self, fn, label: str = "custom bot"):
        self.fn, self.label = fn, label

    def chat(self, messages, json_mode: bool = False, max_tokens: int = 400, temperature: float = 0.3) -> str:
        return self.fn(messages)


class LLMExtractor:
    """State extraction with any chat-capable model: asks it for operations as JSON."""
    name = "llm-extractor"

    def __init__(self, llm):
        self.llm = llm

    def propose(self, user_text, state_text, chat=None):
        return self.llm.chat(_build_messages(user_text, state_text, chat), json_mode=True, max_tokens=500)


def broken_flag(raw: str) -> bool:
    """True when a proposal string carries no operations."""
    try:
        return not json.loads(raw).get("operations")
    except Exception:
        return True


class HybridExtractor:
    """Model first; if its output cannot be parsed at all (small models do this), fall back to the offline cue
    extractor for that turn. The fallback is recorded in the trace, never hidden."""
    name = "hybrid-extractor"

    def __init__(self, primary, fallback):
        self.primary, self.fallback = primary, fallback
        self.last = "primary"

    def bind(self, engine):
        if hasattr(self.fallback, "bind"):
            self.fallback.bind(engine)

    @staticmethod
    def _worth_a_second_look(text: str) -> bool:
        """An empty answer is suspicious when the message carries a number or a preference cue."""
        return bool(re.search(r"\d|\b(?:like|love|prefer|hate|dislike|avoid|want|need|maybe|actually|instead)\b", text, re.I))

    def propose(self, user_text, state_text, chat=None):
        from .schema import parse_operations
        try:
            raw = self.primary.propose(user_text, state_text, chat)
            props, diags = parse_operations(raw)
            broken = any(d.code in ("unparseable_output", "no_operations_key", "bad_shape") for d in diags)
            if props or (not broken and not self._worth_a_second_look(user_text)):
                self.last = "primary"
                return raw
        except Exception:
            pass
        alt = self.fallback.propose(user_text, state_text, chat)
        if not broken_flag(alt):
            self.last = "fallback"
            return alt
        self.last = "primary"
        return raw if "raw" in locals() else alt


# --------------------------------------------------------------------------- offline heuristic
_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_STOP_UNIT = {"for", "on", "in", "of", "to", "at", "and", "but", "so", "because", "since", "by", "as", "the", "a",
              "an", "is", "are", "will", "with", "from", "that", "which", "if", "when", "per", "then", "or",
              "instead", "now", "total", "please", "it", "we", "i", "be", "not", "no"}
_FILLER = re.compile(r"^(?:(?:ok(?:ay)?|well|so|also|and|then|please|hmm|yes|yeah|right|now|but|btw|oh|um|actually|sorry|"
                     r"correction|my bad|my mistake|i meant|i mean|scratch that|wait|hold on|no|on second thought|"
                     r"i(?:'ve| have)? (?:changed|change) my mind(?: about (?:it|that))?|"
                     r"let'?s assume|assum(?:e|ing)(?: that)?)\b[,:\s]*)+", re.I)
_CHANGE_VERBS = r"(?:set|change|make|move|update|switch|bump|raise|lower|increase|decrease|adjust|modify|revise|correct|fix)"
_CMP = [("at most", "<="), ("no more than", "<="), ("not more than", "<="), ("up to", "<="), ("maximum of", "<="),
        ("max of", "<="), ("not exceed", "<="), ("cannot exceed", "<="), ("can't exceed", "<="), ("within", "<="),
        ("under", "<"), ("below", "<"), ("less than", "<"), ("at least", ">="), ("no less than", ">="),
        ("not less than", ">="), ("minimum of", ">="), ("min of", ">="), ("over", ">"), ("above", ">"),
        ("more than", ">"), ("exactly", "==")]
_AGG = re.compile(r"\b(total|combined|altogether|overall|in all|in total|sum|together|budget|cap)\b", re.I)
_NUM = r"[$€₹]?\s?\d[\d,]*(?:\.\d+)?"
_HYP = re.compile(r"\b(what if|suppose|supposing|imagine|hypothetically|say if|what would happen if|if we (?:were|had|used|made|went|switched|changed))\b", re.I)
_RETRACT = re.compile(r"\b(forget|cancel|drop|scrap|never ?mind|remove|withdraw|disregard|rule out|ruled out|no longer (?:want|need|doing)|not going to)\b", re.I)
_CORRECT = re.compile(r"\b(actually|i meant|i mean|sorry|my bad|my mistake|wrong|mistake|typo|scratch that|should have been|should be)\b", re.I)
_CHANGE = re.compile(r"\b(change|changed|switch|switching|instead|now|update|make it|move (?:it )?to|raise|lower|increase|decrease|bump)\b", re.I)
_DECIDE = re.compile(r"\b(?:let'?s (?:go with|use|pick|choose|take)|i'?ll (?:go with|take|choose|pick|use)|we'?ll (?:go with|take|use|choose|pick)|go(?:ing)? with|decided on|i choose|we choose|i pick|select|book|buy|order)\s+(?P<opt>.+?)(?:\s+(?:for|as|to be)\s+(?P<topic>.+))?$", re.I)
_CONSIDER = re.compile(r"\b(?:considering|thinking (?:about|of)|options? (?:are|is|include)|comparing|choose between|either|between)\s+(?P<opts>.+?)(?:\s+for\s+(?P<topic>.+))?$", re.I)
_CONFIRM_ONLY = re.compile(r"^(?:yes|yeah|yep|ok(?:ay)?|sure|confirmed?|that'?s right|exactly|sounds good|go ahead|correct|right|"
                           r"(?:go|going) with (?:that|it|this)|let'?s do (?:that|it)|do (?:that|it)|that works|make it so)[\s,.!]*$", re.I)
_KEEP = re.compile(r"\b(keep|stick with|still (?:good|fine|valid|works)|stays|leave it|anyway|re-?checked|reviewed)\b", re.I)
_DEP_CUE = re.compile(r"\b(because|based on|since|given|depends? on|due to|according to|within|using|as per)\b", re.I)


_ONE_AFTER = re.compile(r"(?:\b(?:that|this|the|other|either|which|whichever|any|no|each|every)|\w(?:er|est))\s+$", re.I)


def _wordnum(s: str) -> str:
    def sub(m):
        w = m.group(1).lower()
        if w == "one" and _ONE_AFTER.search(s[:m.start()]):
            return m.group(1)                  # "that one", "the cheaper one": a pronoun, not the number 1
        return str(_NUMWORDS[w])
    return re.sub(r"\b(" + "|".join(_NUMWORDS) + r")\b", sub, s, flags=re.I)


def _grab_value(rest: str):
    rest = rest.strip().rstrip(".!?, ")
    m = re.match(r"(" + _NUM + r")(?:\s*(%|[A-Za-z°/]+))?", rest)
    if m:
        raw = m.group(1)
        unit = m.group(2)
        sym = re.match(r"[$€₹]", raw.strip())
        num = to_number(re.sub(r"[^\d.\-]", "", raw.replace(",", "")))
        if unit and unit.lower() in _STOP_UNIT:
            unit = None
        if sym and not unit:
            unit = sym.group(0)
        return (int(num) if num is not None and float(num).is_integer() else num), unit
    m = re.match(r"(?:(?:a|an|the)\s+)?(.+?)(?=\s+(?:and|but|because|since|so|which|that|for|to|at|with)\b|[,;]|$)", rest, re.I)
    return (m.group(1).strip() if m else rest), None


_PREF_STRONG = (r"prefer(?:s|red)?|favou?r|(?:really |absolutely |truly )?(?:like|love|enjoy|adore)|would rather|'d rather|would prefer|'d prefer|"
                r"dislike|hate|detest|can'?t stand|cannot stand|(?:do not|don'?t|do n't) (?:really )?(?:like|enjoy|love)|not (?:a )?(?:big )?fan of|avoid")
_PREF_WEAK = r"want|(?:would|'d) like|(?:do not|don'?t|do n't|never) want|need"
_PREF_NEG = re.compile(r"^(?:dislike|hate|detest|can'?t stand|cannot stand|(?:do not|don'?t|do n't)\b.*|not (?:a )?(?:big )?fan of|avoid|never want)$", re.I)
_PREF_RE = re.compile(
    r"^(?:(?P<pre>(?:for|on|in|during|while|when|if)\s+[^,]+?)\s*,\s*)?(?:i|we)\s*(?P<adv>(?:(?:really|strongly|definitely|absolutely|always|usually|generally|mostly|typically|often|tend to|slightly|kind of|a bit|somewhat|truly)\s+)*)"
    r"(?P<verb>" + _PREF_STRONG + "|" + _PREF_WEAK + r")\s+(?P<rest>.+)$", re.I)
_PREF_COND = re.compile(r"\s+(?P<c>(?:when|if|while|during|whenever)\s+.+|for\s+(?:this|that|the|my|our)\s+\w+(?:\s+\w+)?)$", re.I)


def _prefer_ops(c: str, evidence: str):
    m = _PREF_RE.match(c.strip())
    if not m:
        return None
    verb = re.sub(r"\s+", " ", m.group("verb").lower())
    adv = (m.group("adv") or "").lower()
    rest = m.group("rest").strip().rstrip(".!?, ")
    pre = (m.group("pre") or "").strip() or None
    weak = bool(re.fullmatch(_PREF_WEAK, verb, re.I))
    if weak and not pre and not re.match(r"^(?:do not|don'?t|do n't|never)\b", verb):
        return None                                   # "I want a table for two" is a request, not a preference
    if re.fullmatch(r"(?:it|that|this|them|those|these|one)", rest, re.I) or not rest:
        return None
    if re.search(_NUM, rest) and any(re.search(r"(?<![a-z0-9])" + re.escape(ph) + r"(?![a-z0-9])", rest.lower()) for ph, _ in _CMP):
        return None                                   # "I want it under 500": a constraint, handled elsewhere
    cond = pre
    cm = _PREF_COND.search(rest)
    if cm:
        cond = cm.group("c").strip()
        rest = rest[: cm.start()].strip()
    rest = re.sub(r"^(?:to\s+(?:use|have|get|see|work with|go with|do)\s+|to\s+|using\s+)", "", rest, flags=re.I)
    rest = re.sub(r"^(?:a|an|the|my|our)\s+", "", rest, flags=re.I).strip()
    rest = re.sub(r"\s+(?:instead|now|anymore|any more|these days|from now on)$", "", rest, flags=re.I).strip()
    if not rest:
        return None
    neg = bool(_PREF_NEG.match(verb)) or bool(re.match(r"^(?:do not|don'?t|do n't|never)\b", verb))
    prio = "high" if re.search(r"really|strongly|definitely|absolutely|always|truly", adv) else \
           "low" if re.search(r"slightly|kind of|a bit|somewhat", adv) else "medium"
    inferred = bool(re.search(r"usually|generally|mostly|typically|often|tend to", adv))
    op = {"op": "PREFER", "attribute": "preference", "value": rest, "polarity": "negative" if neg else "positive",
          "priority": prio, "preference_type": "inferred" if inferred else "explicit", "evidence": evidence}
    if inferred:
        op["confidence"] = 0.6
    if cond:
        op["condition"] = cond
    return [op]


class HeuristicBackend:
    """Domain-neutral cue-based extractor used for offline demos and tests."""
    name = "offline-heuristic"

    def __init__(self) -> None:
        self.engine = None

    def bind(self, engine) -> None:
        self.engine = engine

    # ------------------------------------------------ vocabulary from live state
    def _vocab(self):
        g = self.engine.g if self.engine else None
        attrs, subs = {}, {}
        if g:
            for n in g.nodes.values():
                if n.status == Status.RETRACTED:
                    continue
                attrs[norm(n.attribute)] = n.attribute
                if norm(n.subject) not in ("", "_"):
                    subs[norm(n.subject)] = n.subject
                if n.kind == Kind.DECISION:
                    subs[norm(n.value)] = str(n.value)
        return attrs, subs

    def _split_sa(self, left: str):
        left = _FILLER.sub("", left.strip()).strip(" ,")
        left = re.sub(r"^(?:the|our|my|your|their|its)\s+", "", left, flags=re.I)
        attrs, subs = self._vocab()
        if re.fullmatch(r"(?:it|this|that|they|them)", left, re.I):
            return "_", ""
        if " of " in left:
            a, s = left.split(" of ", 1)
            return re.sub(r"^(?:the|our|my)\s+", "", s.strip(), flags=re.I), a.strip()
        m = re.match(r"(.+?)'s\s+(.+)$", left)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        words = left.split()
        if not words:
            return "_", ""
        ln = norm(left)
        for k in sorted(attrs, key=len, reverse=True):
            if ln == k:
                return "_", attrs[k]
            if ln.endswith(" " + k):
                return left[: len(left) - len(k)].strip() or "_", attrs[k]
        if len(words) == 1:
            return "_", words[0]
        return " ".join(words[:-1]), words[-1]

    def _mentions(self, text: str, exclude=()):
        attrs, subs = self._vocab()
        t = norm(text)
        out = []
        for k in sorted(set(attrs) | set(subs), key=len, reverse=True):
            if k and k not in exclude and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", t):
                out.append(attrs.get(k) or subs.get(k))
        return out

    def _dep_refs(self, text: str, exclude=()) -> list[str]:
        """Node ids the sentence actually refers to (attribute mentioned, and subject too when there is one)."""
        g = self.engine.g if self.engine else None
        if not g:
            return []
        t = norm(text)
        hit = lambda k: bool(k) and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", t)
        live = [n for n in g.nodes.values() if n.kind in (Kind.FACT, Kind.ASSUMPTION) and n.status == Status.ACTIVE]
        out = []
        for n in live:
            a, s = norm(n.attribute), norm(n.subject)
            if a in exclude or not hit(a):
                continue
            same_attr = [m for m in live if norm(m.attribute) == a]
            if s in ("", "_"):
                ok = len(same_attr) == 1 or True
            else:
                ok = bool(hit(s)) or len(same_attr) == 1
            if ok:
                out.append(n.id)
        return out

    def _find_target(self, phrase: str):
        g = self.engine.g
        p = norm(re.sub(r"^(?:forget|cancel|drop|scrap|never ?mind|remove|withdraw|disregard|rule out|keep|confirm)\s+(?:about\s+|that\s+)?", "", phrase.strip(), flags=re.I))
        hit = lambda k: bool(k) and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", p)
        best, best_score = None, 0
        for n in g.nodes.values():
            if n.status in (Status.RETRACTED, Status.HYPOTHETICAL):
                continue
            score = 0
            if hit(norm(n.attribute)):
                score = 3
            if n.kind == Kind.DECISION and hit(norm(n.value)):
                score = max(score, 3)
            if norm(n.subject) not in ("", "_") and hit(norm(n.subject)):
                score = max(score, 1)
            if n.kind == Kind.DECISION and n.stage in SELECTED_STAGES:
                score += 0.5                      # prefer the live choice over a mere candidate
            if score >= 1 and (score, n.created_turn) > (best_score, best.created_turn if best else -1):
                best, best_score = n, score
        return best

    def _reconcile(self, subj: str, attr: str, unit):
        """Map loosely-phrased references onto the key already on record (same unit only)."""
        g = self.engine.g if self.engine else None
        if not g or not attr:
            return subj, attr
        live = [n for n in g.nodes.values() if n.kind in (Kind.FACT, Kind.ASSUMPTION) and n.status in (Status.ACTIVE, Status.DISPUTED)]
        if any(norm(n.attribute) == norm(attr) and (norm(n.subject) or "_") == (norm(subj) or "_") for n in live):
            return subj, attr
        if subj not in ("", "_"):   # "trip duration" vs earlier "trip is 5 days"
            m = [n for n in live if norm(n.attribute) == norm(subj) and norm(n.subject) in ("", "_")
                 and (not unit or not n.unit or norm(unit) == norm(n.unit))]
            if len(m) == 1:
                return "_", m[0].attribute
        else:                        # bare "trip is 7 days" vs earlier "trip duration is 5 days"
            m = [n for n in live if norm(n.subject) == norm(attr) and (not unit or not n.unit or norm(unit) == norm(n.unit))]
            if len(m) == 1:
                return m[0].subject, m[0].attribute
        return subj, attr

    # ------------------------------------------------ main entry
    def propose(self, user_text: str, state_text: str = "", chat=None):
        ops = []
        text = _wordnum(user_text.replace("’", "'"))
        for sent in re.split(r"(?<=[.!?;])\s+|\n+", text):
            sent = sent.strip()
            if not sent:
                continue
            for clause in self._clauses(sent):
                ops.extend(self._clause(clause, sent))
        return {"operations": ops}

    def _clauses(self, sent: str):
        parts = re.split(r"\s+(?:and|but|while)\s+(?=(?:the|our|my|it|its|\w+'s|\w+\s+(?:is|are|costs?|will))\b)", sent, flags=re.I)
        if len(parts) > 1 and all(re.search(r"\b(is|are|was|will|costs?|should|must|to|at)\b|\d", p) for p in parts):
            return parts
        return [sent]

    def _clause(self, c: str, whole: str):
        c = _FILLER.sub("", c.strip().rstrip(".!?")).strip()
        if not c:
            return []
        evidence = c
        g = self.engine.g if self.engine else None

        if _CONFIRM_ONLY.match(c) and g and g.events:
            last = next((e for e in reversed(g.events) if e.node_id and e.op not in ("DISCARD",)), None)
            return [{"op": "CONFIRM", "target": last.node_id, "evidence": evidence}] if last else []

        if _RETRACT.search(c) and g:
            n = self._find_target(c)
            if n:
                return [{"op": "RETRACT", "target": n.id, "evidence": evidence}]

        if _KEEP.search(c) and g and not re.search(_NUM, c):
            n = self._find_target(c)
            if n:
                return [{"op": "CONFIRM", "target": n.id, "evidence": evidence}]

        hyp = bool(_HYP.search(c))
        if hyp:
            c = re.sub(r".*?\b(?:what if|suppose|supposing|imagine|hypothetically|say if|what would happen if|if we (?:were|had|used|made|went|switched|changed))\s+", "", c, flags=re.I)

        # preferences (Preference State: never facts, never constraints)
        if not hyp:
            pops = _prefer_ops(c, evidence)
            if pops:
                return pops

        # decisions
        m = _CONSIDER.search(c)
        if m and not hyp:
            topic = (m.group("topic") or "choice").strip()
            topic = re.sub(r"^(?:the|a|an|our|my)\s+", "", topic, flags=re.I)
            opts = [o.strip(" ,") for o in re.split(r",\s*|\s+or\s+|\s+and\s+", m.group("opts")) if o.strip(" ,")]
            return [{"op": "ADD", "kind": "DECISION", "attribute": topic, "value": re.sub(r"^(?:the|a|an)\s+", "", o, flags=re.I),
                     "group": topic, "stage": "CONSIDERED", "evidence": evidence} for o in opts]
        m = _DECIDE.search(c)
        if m:
            opt = re.sub(r"^(?:the|a|an)\s+", "", m.group("opt").strip(" ,"), flags=re.I)
            topic = (m.group("topic") or "").strip()
            topic = re.sub(r"^(?:the|a|an|our|my)\s+", "", topic, flags=re.I)
            existing = None
            if g:
                for n in g.nodes.values():
                    if n.kind == Kind.DECISION and n.status != Status.RETRACTED and norm(n.value) == norm(opt):
                        existing = n
            if existing and not topic:
                topic = existing.attribute
            topic = topic or "choice"
            deps = self._dep_refs(c, exclude={norm(opt), norm(topic)}) if _DEP_CUE.search(c) else []
            op = {"op": "DECIDE", "kind": "DECISION", "attribute": topic, "value": opt, "stage": "SELECTED",
                  "group": existing.group if existing else topic, "evidence": evidence}
            if deps:
                op["depends_on"] = deps
            if hyp:
                op["op"] = "HYPOTHESIZE"
            return [op]

        # constraints
        cl = c.lower()
        for phrase, comp in sorted(_CMP, key=lambda x: -len(x[0])):
            mm0 = re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", cl)   # whole words only ("rover" != "over")
            idx = mm0.start() if mm0 else -1
            if idx >= 0 and re.search(_NUM, cl[idx + len(phrase):]):
                left = re.sub(r"\b(?:is|are|should be|must be|needs? to be|has to be|can'?t|cannot|must not|should not|will be|keep (?:it|them)|spend|costs?)\s*$", "", c[:idx].strip(), flags=re.I).strip(" ,")
                val, unit = _grab_value(c[idx + len(phrase):])
                rest = c[idx + len(phrase):]
                mm = re.search(r"(?:of|for|on|in|per)\s+(?:the\s+)?(.+)$", re.sub(r"^" + _NUM + r"\s*\S*", "", rest.strip()).strip(), re.I)
                attr_phrase = left or (mm.group(1) if mm else "")
                agg = "sum" if (_AGG.search(c) or _AGG.search(attr_phrase)) else "none"
                phrase = re.sub(r"\b(total|combined|altogether|overall|in all|in total|sum|together|must|should|be|keep|spend|spending)\b", " ", attr_phrase, flags=re.I)
                subj, attr = self._split_sa(phrase) if phrase.strip() else ("_", "")
                attrs, _ = self._vocab()
                if agg == "sum" and unit and norm(attr) not in attrs:
                    subj, attr = "_", "*"      # combined limit over every amount in this unit
                elif not attr:
                    attr = unit or "value"
                op = {"op": "HYPOTHESIZE" if hyp else ("REVISE" if _CHANGE.search(c) else "ADD"), "kind": "CONSTRAINT",
                      "subject": subj, "attribute": attr, "comparator": comp, "bound": val, "unit": unit,
                      "aggregate": agg, "evidence": evidence}
                if attr == "*":
                    nm = re.sub(r"^(?:the|our|my)\s+", "", attr_phrase.strip(), flags=re.I).strip()
                    nm = re.sub(r"\b(total|combined|altogether|overall|in all|in total|sum|together|must|should|be|keep|spend|spending)\b", " ", nm, flags=re.I).strip()
                    if nm and len(nm.split()) <= 2:
                        op["alias"] = nm
                return [op]

        # elliptical value-only reply ("sorry, I meant 14 days"): applies to the thing last discussed
        em = re.fullmatch(r"(?:(?:make\s+)?(?:it|that)(?:'s|\s+is|\s+should be|\s+was)?\s+|to\s+|should be\s+|be\s+)?(" + _NUM + r"(?:\s*[A-Za-z°/%]+)?)", c, re.I)
        if em and g:
            last = None
            for ev in reversed(g.events):
                nd = g.nodes.get(ev.node_id) if ev.node_id else None
                if nd and nd.status == Status.HYPOTHETICAL:
                    return [{"op": "CONFIRM", "target": nd.id, "evidence": evidence}]      # "yes, make it 100" after a what-if
                if nd and nd.kind in (Kind.FACT, Kind.ASSUMPTION) and nd.status in (Status.ACTIVE, Status.DISPUTED):
                    last = nd
                    break
            if last:
                val, unit = _grab_value(em.group(1))
                same = [n for n in g.nodes.values() if n.kind == last.kind and n.status == Status.DISPUTED
                        and n.key() == last.key()]
                opname = "CORRECT" if (_CORRECT.search(whole) or same) else "REVISE"
                return [{"op": opname, "kind": last.kind.value, "subject": last.subject, "attribute": last.attribute,
                         "value": val, "unit": unit or last.unit, "evidence": evidence}]

        # a number-only change to a named limit: "make the budget 100 dollars", "the budget is now 100"
        cm = re.match(r"^(?:maybe\s+|perhaps\s+)?(?:" + _CHANGE_VERBS + r"\s+)?(?:the\s+|our\s+|my\s+)?(?P<left>[A-Za-z][\w' ]*?)\s+(?:is\s+(?:now\s+)?|to\s+|be\s+)?(?P<right>" + _NUM + r"(?:\s*[A-Za-z°/%]+)?)$", c, re.I) if g else None
        if cm:
            lname = norm(cm.group("left"))
            hit = [n for n in g.nodes.values() if n.kind == Kind.CONSTRAINT and n.status in (Status.ACTIVE, Status.DISPUTED)
                   and lname and lname in (norm(n.alias or ""), norm(n.attribute))]
            if len(hit) == 1:
                val, unit = _grab_value(cm.group("right"))
                n = hit[0]
                op = {"op": "HYPOTHESIZE" if hyp else ("CORRECT" if _CORRECT.search(whole) else "REVISE"), "kind": "CONSTRAINT",
                      "subject": n.subject, "attribute": n.attribute, "comparator": n.comparator, "bound": val,
                      "unit": unit or n.unit, "aggregate": n.aggregate, "evidence": evidence}
                if n.alias:
                    op["alias"] = n.alias
                return [op]

        # direct change form without a copula: "make the budget 100 dollars", "set the price 700"
        dm = re.match(r"^(?:maybe\s+|perhaps\s+)?" + _CHANGE_VERBS + r"\s+(?:the\s+|our\s+|my\s+)?(?P<left>[A-Za-z][\w' ]*?)\s+(?:to\s+)?(?P<right>" + _NUM + r"(?:\s*[A-Za-z°/%]+)?)$", c, re.I)
        if dm and not re.fullmatch(r"(?:it|that|this)", dm.group("left").strip(), re.I):
            c = f"{dm.group('left').strip()} is {dm.group('right')}"
            changed_direct = True
        else:
            changed_direct = False
        # assignments
        c2 = re.sub(r"^" + _CHANGE_VERBS + r"\s+", "", c, flags=re.I)
        changed = c2 != c
        m = re.match(r"^(?P<left>.+?)\s+(?P<vb>costs?|takes?|lasts?|needs?|requires?|weighs?|holds?|has|have|is|are|was|were|will be|should be|shall be|becomes?|to be|=|:|at|to)\s+(?P<right>.+)$", c2, re.I)
        if not m:
            return []
        left, vb, right = m.group("left"), m.group("vb").lower(), m.group("right")
        if re.match(r"^(?:from)\b", right, re.I):
            return []
        fm = re.match(r"^from\s+.+?\s+to\s+(.+)$", right, re.I)
        right = fm.group(1) if fm else right
        subj, attr = self._split_sa(left)
        if vb.startswith("cost"):
            attr = attr or "cost"
            if attr.lower() != "cost":
                subj, attr = (left.strip(), "cost")
        val, unit = _grab_value(right)
        if not attr or val in ("", None):
            return []
        subj, attr = self._reconcile(subj, attr, unit)
        # dependency grounding
        deps = []
        if _DEP_CUE.search(whole):
            # only the part of the sentence after the cue can be a dependency of this claim
            tail = _DEP_CUE.split(whole, maxsplit=1)[-1]
            deps = [d for d in self._dep_refs(tail, exclude={norm(attr)})]
        is_assume = bool(re.search(r"\b(assum\w+|expect\w*|probably|i think|roughly|about|around|estimated?)\b", whole, re.I))
        if hyp:
            opname = "HYPOTHESIZE"
        elif _CORRECT.search(whole) or _CORRECT.search(c):
            opname = "CORRECT"
        elif changed or changed_direct or _CHANGE.search(c):
            opname = "REVISE"
        else:
            opname = "ADD"
        op = {"op": opname, "kind": "ASSUMPTION" if is_assume else "FACT", "subject": subj if subj != "_" else None,
              "attribute": attr, "value": val, "unit": unit, "evidence": evidence}
        if deps:
            op["depends_on"] = deps
        return [{k: v for k, v in op.items() if v is not None}]


# --------------------------------------------------------------------------- scripted (tests)
class ScriptedBackend:
    """Replays prepared raw outputs; lets tests exercise the pipeline with exact model strings."""
    name = "scripted"

    def __init__(self, outputs):
        self.outputs, self.i = list(outputs), 0

    def propose(self, user_text, state_text="", chat=None):
        out = self.outputs[self.i] if self.i < len(self.outputs) else ""
        self.i += 1
        return out
