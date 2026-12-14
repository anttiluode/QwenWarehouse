"""Offline checks. A stand-in brain drives the rules; a tiny random Qwen3 checks the plumbing.
Neither says anything about what real Qwen does."""
import json
import unittest

import brain as B
import game
from warehouse import CATALOG, Floor


class Standin(B.Brain):
    def __init__(self, shift=None):
        self.cache, self.shift = {}, shift

    def felt(self, q):
        return [f'The {n} is ahead of me.' for n, a in q]

    def names(self, n):
        return [f'W{i}' for i in range(n)]

    def decide(self, jobs, aisles):
        return [('ok', j['options'][0]) for j in jobs]

    def guess_aisles(self, jobs, _):
        f = self.shift.floor
        return [f.by_name[p]['category'] if f.by_name[p]['category'] in left else None for w, p, left in jobs]

    def line(self, w, o, h, known, ending=False):
        return f'The {known[0]} is in my aisle.' if known else 'Hello.'


class FloorTests(unittest.TestCase):
    def test_every_product_reachable_from_the_dock(self):
        f = Floor(7)
        self.assertEqual(len(f.products), sum(len(v) for v in CATALOG.values()))
        for p in f.products:
            self.assertTrue(f.floor(*p['pick']), p['name'])
            self.assertTrue(f.path((20.5, 21.5), p['pick']), p['name'])
        for b in f.bays:
            self.assertTrue(f.path((20.5, 21.5), b['drop']))


class ShiftTests(unittest.TestCase):
    def run_shift(self, seconds, **kw):
        brain = Standin()
        s = game.Shift(brain, **kw)
        brain.shift = s
        for step in range(int(seconds / 0.2)):
            for _ in range(4):
                s.tick(0.05)
            s.think()
        return s

    def test_orders_get_delivered(self):
        s = self.run_shift(240, seed=7, n=4, car_every=15)
        st = s.state()['stats']
        self.assertGreater(st['orders_done'], 5)
        self.assertGreater(st['items'], 10)
        self.assertTrue(all(w.items_delivered > 0 for w in s.workers))

    def test_talk_passes_on_where_things_are(self):
        s = self.run_shift(240, seed=3, n=4, car_every=15)
        self.assertTrue(any(e['kind'] == 'learn' for e in s.log) or not any(e['kind'] == 'talk' for e in s.log))

    def test_viewer_order(self):
        s = self.run_shift(1, seed=1, n=2)
        r = s.command({'cmd': 'order', 'text': 'A guitar and a teddy bear please'})
        self.assertEqual(r['items'], ['teddy bear', 'guitar'] if r['items'][0] == 'teddy bear' else ['guitar', 'teddy bear'])
        self.assertFalse(s.command({'cmd': 'order', 'text': 'a spaceship'})['ok'])
        json.dumps(s.state())
        json.dumps(s.layout())


class TinyQwenTests(unittest.TestCase):
    def test_tiny_model_plumbing(self):
        import server
        from types import SimpleNamespace
        args = SimpleNamespace(tiny=True, seed=7, workers=3, car_every=10, patience=300, max_items=3,
                               batch=16, sense='', model='', revision='', device='cpu')
        s = server.build(args)
        for step in range(60):
            for _ in range(4):
                s.tick(0.05)
            s.think()
        self.assertEqual(len(s.state()['workers']), 3)


if __name__ == '__main__':
    unittest.main()
