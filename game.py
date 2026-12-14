"""The shift: cars arrive with orders, workers fetch and deliver, minds think between ticks."""
import math
import random
import re
import threading
import time

from warehouse import CAR_COLORS, CUSTOMERS, VESTS, Floor, Worker
from brain import distance_word


class Shift:
    def __init__(self, brain, seed=0, n=4, car_every=30.0, patience=300.0, max_items=3):
        self.brain = brain
        self.floor = Floor(seed)
        self.rng = random.Random(seed + 1)
        self.lock = threading.RLock()
        self.t = 0.0
        self.paused = False
        self.speed = 1.0
        self.car_every = car_every
        self.patience = patience
        self.max_items = max_items
        self.next_car = 4.0
        self.cars = []
        self.custom = []
        self.log = []
        self.pops = []
        self.pending = None
        self.stats = {'orders_done': 0, 'orders_missed': 0, 'items': 0, 'order_times': []}
        self.workers = []
        for i in range(n):
            x = 6 + i * (30 / max(1, n - 1)) if n > 1 else 20
            self.workers.append(Worker(i, x + 0.5, 20.5, 0.0, VESTS[i % len(VESTS)]))
        for w, name in zip(self.workers, brain.names(n)):
            w.name = name
            self.event(f'{name} clocks in.', w)
        self.aisle_names = ', '.join(a['name'] for a in self.floor.aisles)

    # ------------------------------------------------------------ helpers
    def event(self, text, w=None, kind='info'):
        self.log.append({'t': round(self.t, 1), 'text': text, 'who': w.id if w else None, 'kind': kind})
        self.log = self.log[-90:]

    def say(self, w, text, secs=6.0):
        w.speech, w.speech_until = text, self.t + secs

    def car(self, cid):
        return next((c for c in self.cars if c['id'] == cid), None)

    def open_cars(self):
        return [c for c in self.cars if c['state'] in ('arriving', 'waiting')]

    def spawn_car(self, names=None, customer=None):
        free = [b for b in self.floor.bays if b['car'] is None]
        if not free:
            return None
        bay = self.rng.choice(free)
        used = {c['color'] for c in self.cars if c['state'] != 'gone'}
        color, hexc = self.rng.choice([c for c in CAR_COLORS if c[0] not in used] or CAR_COLORS)
        if names is None:
            k = min(self.rng.choice([1, 1, 2, 2, 3]), self.max_items)
            names = self.rng.sample([p['name'] for p in self.floor.products], k)
        cid = len(self.cars)
        car = {'id': cid, 'color': color, 'hex': hexc, 'customer': customer or self.rng.choice(CUSTOMERS),
               'bay': bay['id'], 'state': 'arriving', 't_state': self.t, 't_arrive': self.t,
               'items': [{'name': n, 'emoji': self.floor.by_name[n]['emoji'], 'done': False, 'by': None,
                          'claimed': None} for n in names], 'missed': False}
        bay['car'] = cid
        self.cars.append(car)
        self.event(f'{car["customer"]} pulls into the dock in a {color} car: '
                   + ', '.join(f'{i["emoji"]} {i["name"]}' for i in car['items']), kind='car')
        return car

    # ------------------------------------------------------------ bodies and rules
    def tick(self, dt):
        with self.lock:
            if self.paused:
                return
            dt *= self.speed
            self.t += dt
            self.update_cars()
            for w in self.workers:
                if w.busy and self.pending:
                    o = self.pending[1] if self.pending[0] is w else self.pending[0]
                    w.face(o.x, o.y, dt)
                else:
                    w.step(self.floor, dt)
                self.look(w)
                self.work(w)
            self.meet()
            self.pops = [p for p in self.pops if self.t - p['t'] < 4]

    def update_cars(self):
        if self.t >= self.next_car:
            if self.custom:
                names, who = self.custom[0]
                if self.spawn_car(names, who):
                    self.custom.pop(0)
            elif self.spawn_car():
                pass
            self.next_car = self.t + self.car_every * self.rng.uniform(0.7, 1.3)
        for c in self.cars:
            if c['state'] == 'arriving' and self.t - c['t_state'] > 2.5:
                c['state'], c['t_state'] = 'waiting', self.t
            elif c['state'] == 'waiting' and self.t - c['t_arrive'] > self.patience:
                c['state'], c['t_state'], c['missed'] = 'leaving', self.t, True
                self.stats['orders_missed'] += 1
                self.event(f'{c["customer"]} gave up waiting and drives off.', kind='missed')
                for w in self.workers:
                    if any(x['car'] == c['id'] for x in w.carrying):
                        w.carrying = [x for x in w.carrying if x['car'] != c['id']]
                        w.news.append(f'The {c["color"]} car left before you got there. You put its things back.')
                    if w.goal and w.goal.get('car') == c['id']:
                        w.goal, w.waypoints = None, []
            elif c['state'] == 'leaving' and self.t - c['t_state'] > 3.0:
                c['state'] = 'gone'
                self.floor.bays[c['bay']]['car'] = None

    def look(self, w):
        for p in self.floor.products:
            if p['name'] in w.known:
                continue
            if w.sees(self.floor, *p['pick']):
                w.known[p['name']] = {'pick': p['pick'], 'told_by': None}
                g = w.goal
                if g and g.get('type') == 'search' and g['product'] == p['name']:
                    w.goal = dict(g, type='pick')
                    w.waypoints = self.floor.path((w.x, w.y), p['pick'])
                    w.state_text = f'spotted the {p["name"]}'

    def work(self, w):
        g = w.goal
        if g and g['type'] == 'pick' and w.dist(*self.floor.by_name[g['product']]['pick']) < 0.8:
            car = self.car(g['car'])
            item = next((i for i in car['items'] if i['name'] == g['product'] and not i['done']
                         and i['claimed'] == w.id), None) if car else None
            if item and car['state'] in ('arriving', 'waiting'):
                p = self.floor.by_name[g['product']]
                w.carrying.append({'name': p['name'], 'emoji': p['emoji'], 'car': car['id']})
                w.news.append(f'You picked the {p["name"]} for the {car["color"]} car.')
                self.event(f'{w.name} picks {p["emoji"]} {p["name"]} for {car["customer"]}.', w)
            w.goal, w.waypoints = None, []
        elif g and g['type'] in ('pick', 'deliver') and not w.waypoints:
            dest = (self.floor.by_name[g['product']]['pick'] if g['type'] == 'pick'
                    else self.floor.bays[self.car(g['car'])['bay']]['drop'])
            g['replans'] = g.get('replans', 0) + 1
            if w.dist(*dest) > 0.8 and g['replans'] <= 3:
                w.waypoints = self.floor.path((w.x, w.y), dest)
            elif g['type'] == 'deliver' or g['replans'] > 3:
                w.goal = None
        elif g and g['type'] == 'search' and not w.waypoints:
            a = self.floor.aisles[g['aisle']]
            w.ruled_out.setdefault(g['product'], set()).add(a['id'])
            w.news.append(f'The {g["product"]} was not in the {a["name"]} aisle.')
            self.event(f'{w.name}: no {g["product"]} in {a["name"]}.', w)
            w.goal = None
        elif g and g['type'] == 'wait' and self.t > g['until']:
            w.goal = None
        for c in self.open_cars():
            if w.dist(*self.floor.bays[c['bay']]['drop']) < 1.1:
                self.hand_over(w, c)

    def hand_over(self, w, c):
        for x in [x for x in w.carrying if x['car'] == c['id']]:
            item = next((i for i in c['items'] if i['name'] == x['name'] and not i['done']), None)
            w.carrying.remove(x)
            if not item:
                continue
            item['done'], item['by'] = True, w.id
            secs = self.t - c['t_arrive']
            w.items_delivered += 1
            w.delivery_times.append(secs)
            self.stats['items'] += 1
            w.news.append(f'You delivered the {x["name"]} to the {c["color"]} car.')
            self.event(f'{w.name} hands {x["emoji"]} {x["name"]} to {c["customer"]}.', w, kind='deliver')
            self.pops.append({'t': self.t, 'bay': c['bay'], 'text': f'{x["emoji"]} delivered'})
        if all(i['done'] for i in c['items']) and c['state'] in ('arriving', 'waiting'):
            secs = self.t - c['t_arrive']
            c['state'], c['t_state'] = 'leaving', self.t
            self.stats['orders_done'] += 1
            self.stats['order_times'].append(secs)
            self.event(f'{c["customer"]}\'s order is complete in {secs:.0f} s.', w, kind='done')
            self.pops.append({'t': self.t, 'bay': c['bay'], 'text': f'Order complete in {secs:.0f} s', 'big': True})

    def meet(self):
        if self.pending:
            return
        for a in self.workers:
            for b in self.workers:
                if a.id >= b.id or a.busy or b.busy or a.dist(b.x, b.y) > 1.6:
                    continue
                if not self.floor.clear((a.x, a.y), (b.x, b.y)):
                    continue
                last = max(a.talked.get(b.id, -1e9), b.talked.get(a.id, -1e9))
                if b.id not in a.talked or (self.t - last > 150 and self.rng.random() < 0.01):
                    a.busy = b.busy = True
                    self.pending = (a, b)
                    return

    # ------------------------------------------------------------ minds
    def think(self):
        if self.pending:
            self.converse(*self.pending)
            return 'talk'
        with self.lock:
            idle = [w for w in self.workers if not w.busy and w.goal is None]
            if not idle:
                return 'idle'
            jobs = [self.perceive(w) for w in idle]
        felt = self.brain.felt([q for j in jobs for q in j['queries']])
        k = 0
        for j in jobs:
            n = len(j['queries'])
            j['senses'] = [f'{f} ({tag})' for f, tag in zip(felt[k:k + n], j['tags'])]
            k += n
        decisions = self.brain.decide(jobs, self.aisle_names)
        guesses = []
        for j, (thought, choice) in zip(jobs, decisions):
            j['thought'], j['choice'] = thought, choice
            p = j['picks'].get(choice)
            if p and p['name'] not in j['worker'].known:
                left = [a['name'] for a in self.floor.aisles
                        if a['id'] not in j['worker'].ruled_out.get(p['name'], set())]
                guesses.append((j, p['name'], left))
        answers = self.brain.guess_aisles([(j['worker'], p, left) for j, p, left in guesses], None) if guesses else []
        for (j, p, left), a in zip(guesses, answers):
            j['aisle_guess'] = a
        with self.lock:
            for j in jobs:
                self.apply(j)
        return 'decide'

    def perceive(self, w):
        board, options, picks = [], [], {}
        for c in self.open_cars():
            wait = int(self.t - c['t_arrive'])
            parts = []
            for i in c['items']:
                if i['done']:
                    parts.append(f'{i["name"]} (delivered)')
                elif i['claimed'] is not None and i['claimed'] != w.id:
                    parts.append(f'{i["name"]} ({self.workers[i["claimed"]].name} is getting it)')
                elif any(x['car'] == c['id'] and x['name'] == i['name'] for x in w.carrying):
                    parts.append(f'{i["name"]} (you carry it)')
                else:
                    parts.append(i['name'])
                    if len(w.carrying) < w.CARRY:
                        opt = f'pick the {i["name"]} for the {c["color"]} car'
                        options.append(opt)
                        picks[opt] = {'name': i['name'], 'car': c['id']}
            board.append(f'- {c["color"]} car ({c["customer"]}), waiting {wait} seconds: ' + ', '.join(parts))
        for cid in sorted({x['car'] for x in w.carrying}):
            c = self.car(cid)
            if c and c['state'] in ('arriving', 'waiting'):
                options.insert(0, f'deliver to the {c["color"]} car')
        options.append('wait')
        # what the body feels: the cars it could serve, and the nearest aisles
        things = [(f'{c["color"]} car', self.floor.bays[c['bay']]['drop']) for c in self.open_cars()][:4]
        aisles = sorted(self.floor.aisles, key=lambda a: w.dist(*a['sign']))[:2]
        things += [(f'{a["name"]} aisle', a['sign']) for a in aisles]
        queries = [(n, w.ego(*xy)) for n, xy in things]
        tags = [distance_word(w.dist(*xy)) for _, xy in things]
        carrying = ', '.join(f'the {x["name"]} for the {self.car(x["car"])["color"]} car' for x in w.carrying) or 'nothing'
        return {'worker': w, 'board': '\n'.join(board) or '- No cars are waiting right now.',
                'options': options, 'picks': picks, 'queries': queries, 'tags': tags, 'carrying': carrying}

    def apply(self, j):
        w = j['worker']
        w.felt, w.thought, w.news, w.whispers = j['senses'], j['thought'], [], []
        choice = j['choice'] or 'wait'
        # let go of anything it had promised to fetch but is not carrying
        for c in self.open_cars():
            for i in c['items']:
                if i['claimed'] == w.id and not i['done'] and not any(
                        x['car'] == c['id'] and x['name'] == i['name'] for x in w.carrying):
                    i['claimed'] = None
        if j['thought']:
            self.say(w, j['thought'], 5.0)
        if choice.startswith('deliver'):
            color = choice.split('the ')[-1].replace(' car', '')
            c = next((c for c in self.open_cars() if c['color'] == color), None)
            if c:
                w.goal = {'type': 'deliver', 'car': c['id']}
                w.waypoints = self.floor.path((w.x, w.y), self.floor.bays[c['bay']]['drop'])
                w.state_text = f'bringing goods to the {color} car'
                return
        p = j['picks'].get(choice)
        if p:
            c = self.car(p['car'])
            item = next((i for i in c['items'] if i['name'] == p['name'] and not i['done']), None) if c else None
            if not item or c['state'] not in ('arriving', 'waiting') or (item['claimed'] not in (None, w.id)):
                w.news.append(f'Someone else is already getting the {p["name"]}.')
                return
            item['claimed'] = w.id
            if p['name'] in w.known:
                w.goal = {'type': 'pick', 'product': p['name'], 'car': c['id']}
                w.waypoints = self.floor.path((w.x, w.y), w.known[p['name']]['pick'])
                w.state_text = f'fetching the {p["name"]} (knows where it is)'
                return
            guess = j.get('aisle_guess')
            left = [a for a in self.floor.aisles if a['id'] not in w.ruled_out.get(p['name'], set())]
            aisle = next((a for a in left if a['name'] == guess), None)
            if aisle is None:
                aisle = self.rng.choice(left)
                self.event(f'{w.name} is not sure where the {p["name"]} is and tries {aisle["name"]}.', w)
            else:
                self.event(f'{w.name} thinks the {p["name"]} is in {aisle["name"]}.', w, kind='guess')
            w.goal = {'type': 'search', 'product': p['name'], 'car': c['id'], 'aisle': aisle['id']}
            w.waypoints = self.floor.path((w.x, w.y), aisle['mouth']) + [aisle['top']]
            w.state_text = f'looking for the {p["name"]} in {aisle["name"]}'
            return
        w.goal = {'type': 'wait', 'until': self.t + 3.0}
        w.state_text = 'waiting for work'

    def converse(self, a, b):
        history = []
        for k, (sp, ls) in enumerate(((a, b), (b, a))):
            known = sorted(sp.known)
            text = self.brain.line(sp, ls, history, known, ending=(k == 1))
            history.append((sp.name, text))
            with self.lock:
                self.say(sp, text, 6.5)
                self.event(f'{sp.name} to {ls.name}: {text}', sp, kind='talk')
                low = text.lower()
                for name, info in sp.known.items():
                    if name not in ls.known and re.search(r'\b' + re.escape(name) + r's?\b', low):
                        ls.known[name] = {'pick': info['pick'], 'told_by': sp.name}
                        self.event(f'{ls.name} learns where the {name} is from {sp.name}.', ls, kind='learn')
            time.sleep(0.3)
        with self.lock:
            for x, y in ((a, b), (b, a)):
                x.talked[y.id] = self.t
                x.busy = False
            self.pending = None

    # ------------------------------------------------------------ view and commands
    def state(self):
        with self.lock:
            done = self.stats['order_times']
            mins = max(self.t / 60.0, 1e-6)
            return {
                't': round(self.t, 2), 'paused': self.paused, 'speed': self.speed,
                'stats': {'orders_done': self.stats['orders_done'], 'orders_missed': self.stats['orders_missed'],
                          'items': self.stats['items'],
                          'avg_order': round(sum(done) / len(done), 1) if done else None,
                          'best_order': round(min(done), 1) if done else None,
                          'items_per_min': round(self.stats['items'] / mins, 2) if self.t > 30 else None,
                          'waiting': len(self.open_cars())},
                'workers': [{
                    'id': w.id, 'name': w.name, 'vest': w.vest, 'x': w.x, 'y': w.y, 'heading': w.heading,
                    'speech': w.speech if w.speech_until > self.t else '', 'thought': w.thought,
                    'felt': w.felt, 'carrying': w.carrying, 'doing': 'talking' if w.busy else w.state_text,
                    'items': w.items_delivered,
                    'avg': round(sum(w.delivery_times) / len(w.delivery_times), 1) if w.delivery_times else None,
                    'known': len(w.known),
                    'ring': [round(float(v), 4) for v in w.ring.activity[::2]]} for w in self.workers],
                'cars': [dict(c, waited=round((c['t_state'] if c['state'] == 'leaving' else self.t) - c['t_arrive'], 1),
                              patience=self.patience) for c in self.cars if c['state'] != 'gone'],
                'pops': [dict(p, age=round(self.t - p['t'], 2)) for p in self.pops],
                'log': self.log[-50:],
            }

    def layout(self):
        f = self.floor
        return {'grid': f.grid.tolist(), 'aisles': f.aisles, 'products': f.products, 'bays': f.bays,
                'w': f.grid.shape[1], 'h': f.grid.shape[0]}

    def command(self, cmd):
        with self.lock:
            k = cmd.get('cmd')
            if k == 'pause':
                self.paused = not self.paused
            elif k == 'speed':
                self.speed = max(0.25, min(3.0, float(cmd.get('value', 1))))
            elif k == 'radio':
                w = self.workers[int(cmd['who'])]
                text = str(cmd.get('text', ''))[:160]
                if text:
                    w.whispers.append(text)
                    self.event(f'Radio to {w.name}: "{text}"', w, kind='radio')
            elif k == 'order':
                text = str(cmd.get('text', '')).lower()
                names = [p['name'] for p in self.floor.products if re.search(r'\b' + re.escape(p['name']), text)]
                names = list(dict.fromkeys(names))[:self.max_items]
                if not names:
                    return {'ok': False, 'error': 'None of those are in the catalog.'}
                who = str(cmd.get('customer') or 'A viewer')[:24]
                self.custom.append((names, who))
                self.next_car = min(self.next_car, self.t + 1.0)
                self.event(f'New order from {who}: ' + ', '.join(names), kind='car')
                return {'ok': True, 'items': names}
        return {'ok': True}
