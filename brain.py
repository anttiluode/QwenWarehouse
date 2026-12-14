"""Every prompt a warehouse worker's Qwen sees.

Felt:   the ring gives each thing's angle relative to the body, snapped to 45
        degrees; the sensation token makes Qwen say "The red car is behind me."
        Cached per (name, angle), since greedy decoding repeats itself.
Decide: the order board, what it carries, what it feels -> THOUGHT and ACTION.
Aisle:  a product it has not seen yet: Qwen guesses which aisle it belongs in.
Talk:   two workers who meet say a line each. A product the speaker names that
        it knows the place of passes to the listener.
"""
import math
import re

import qwen
import sense as S


def snap(angle):
    deg = int(round(math.degrees(angle) / 45.0)) * 45
    deg = ((deg + 180) % 360) - 180
    return 180 if deg == -180 else deg


def distance_word(d):
    return 'very close' if d < 2.0 else 'nearby' if d < 6.0 else 'far away'


def first_sentences(text, n=2, limit=180):
    text = text.replace('*', '').replace('\n', ' ').strip()
    parts = re.split(r'(?<=[.!?])\s+', text)
    return ' '.join(parts[:n]).strip()[:limit]


def match_option(text, options):
    t = text.lower()
    best, score = None, 0
    for o in options:
        words = [w for w in re.findall(r'[a-z-]+', o.lower()) if w not in ('the', 'for', 'to', 'a', 'car')]
        s = sum(1 for w in words if re.search(r'\b' + re.escape(w) + r'\b', t))
        if o.lower() in t:
            s += 5
        if s > score:
            best, score = o, s
    return best


SHIFT = ('You are {name}, a worker on shift in a busy warehouse. Customers wait in their cars at the '
         'loading dock. You fetch what they ordered from the shelves and carry it to their car. '
         'You can carry three things at a time. The shelves are in six aisles: {aisles}.')


class Brain:
    def __init__(self, model, tok, proj, batch=16):
        self.model, self.tok, self.proj, self.batch = model, tok, proj, batch
        self.cache = {}

    def reply(self, prompts, max_new_tokens=60):
        if not prompts:
            return []
        return [r.strip() for r in qwen.reply(self.model, self.tok, prompts,
                                              max_new_tokens=max_new_tokens, batch=self.batch)]

    def felt(self, queries):
        keys = [(n, snap(a)) for n, a in queries]
        todo = sorted({k for k in keys if k not in self.cache})
        if todo:
            items = [(S.QUESTIONS['where'].format(obj=n), math.radians(d)) for n, d in todo]
            outs = S.answer(self.model, self.tok, self.proj, items, batch=self.batch, max_new_tokens=20)
            for k, o in zip(todo, outs):
                self.cache[k] = first_sentences(o, 1, 90) or f'I cannot feel the {k[0]}.'
        return [self.cache[k] for k in keys]

    def names(self, n):
        prompts = [f'You are starting your first shift as a warehouse worker, worker number {i + 1}. '
                   f'Choose a short, friendly first name for yourself. Reply with only the name.' for i in range(n)]
        out, seen = [], set()
        for i, r in enumerate(self.reply(prompts, 8)):
            w = re.findall(r"[A-Za-z][A-Za-z'-]{1,12}", r)
            name = w[0].capitalize() if w else f'Worker{i + 1}'
            if name.lower() in seen or name.lower() in ('name', 'my', 'i', 'the', 'worker', 'hello', 'hi'):
                name = f'{name}{i + 1}'
            seen.add(name.lower())
            out.append(name)
        return out

    def decide(self, jobs, aisles):
        """jobs: dicts with worker, board, carrying, senses, options. Returns (thought, option)."""
        prompts = []
        for j in jobs:
            w = j['worker']
            senses = '\n'.join(f'- {s}' for s in j['senses']) or '- Nothing in particular.'
            news = (' ' + ' '.join(w.news[-3:])) if w.news else ''
            whisper = f' Your shift manager says over the radio: "{w.whispers[-1]}"' if w.whispers else ''
            prompts.append(
                SHIFT.format(name=w.name, aisles=aisles) + f'{news}{whisper}\n'
                f'You carry: {j["carrying"]}.\nOrders waiting at the dock:\n{j["board"]}\n'
                f'What your body senses right now:\n{senses}\n'
                f'Choose one of these: {", ".join(j["options"])}.\n'
                f'Reply with exactly two lines:\nTHOUGHT: <one short sentence>\nACTION: <one of the choices>')
        out = []
        for j, r in zip(jobs, self.reply(prompts, 56)):
            m = re.search(r'thought\s*:\s*(.+)', r, re.I)
            thought = first_sentences(m.group(1), 1, 140) if m else first_sentences(r, 1, 140)
            m = re.search(r'action\s*:\s*(.+)', r, re.I)
            out.append((thought, match_option(m.group(1) if m else r, j['options'])))
        return out

    def guess_aisles(self, jobs, aisle_names):
        """jobs: (worker, product name, aisles still possible). Returns aisle names (or None)."""
        prompts = [f'You are {w.name}, a warehouse worker. You need to find the {p}. '
                   f'The aisles are: {", ".join(left)}. Which aisle would the {p} be in? '
                   f'Reply with only the aisle name.' for w, p, left in jobs]
        out = []
        for (w, p, left), r in zip(jobs, self.reply(prompts, 8)):
            pick = None
            for a in left:
                if re.search(r'\b' + a.lower() + r'\b', r.lower()):
                    pick = a
                    break
            out.append(pick)
        return out

    def line(self, w, o, history, known, ending=False):
        hist = '\n'.join(f'{n}: {t}' for n, t in history[-4:]) or '(nothing yet)'
        met = 'You have worked together before.' if o.id in w.talked else 'You have not met yet, so say hello.'
        know = (' You know where these are on the shelves: ' + ', '.join(known[:6]) + '.') if known else ''
        carry = (' You are carrying: ' + ', '.join(c['name'] for c in w.carrying) + '.') if w.carrying else ''
        end = ' Keep it short, you are both busy.' if ending else ''
        prompt = (f'You are {w.name}, a warehouse worker on a busy shift.{carry}{know} You pass your coworker '
                  f'{o.name} in the warehouse. {met}{end}\nConversation so far:\n{hist}\n'
                  f'Say one short line to {o.name}.')
        return first_sentences(self.reply([prompt], 40)[0], 2, 180)
