"""The warehouse floor, its goods, the dock, and the workers' bodies.

Coordinates: x is the column (east is +x), y is the row (south is +y).
Compass angles are clockwise from north, as in ring.py.

  y 0      outer wall
  y 1-2    top cross aisle
  y 3-15   racks (columns) with five-wide aisles between them
  y 16-18  main corridor, aisle signs hang at the aisle mouths (y 16)
  y 19-23  dock floor; drop points on the dock edge (y 23)
  y 24-28  road with four parking bays (cars park at y 26)
"""
import math
import random
from collections import deque
import numpy as np

from ring import HeadingRing, egocentric

W, H = 42, 30
RACKS = [3, 9, 15, 21, 27, 33, 39]
RACK_Y = (3, 15)
SLOTS = [4, 7, 10, 13]
CORRIDOR_Y = 16.5
DOCK_Y = 23
BAYS = [8, 17, 26, 35]

# Emoji chosen from Unicode 11 or older, so they show on Windows 10 as well.
CATALOG = {
    'Kitchen': [('teacup', '🍵'), ('frying pan', '🍳'), ('coffee mug', '☕'), ('kitchen knife', '🔪'),
                ('spoon', '🥄'), ('cereal bowl', '🥣'), ('chopsticks', '🥢'), ('wine glasses', '🍷')],
    'Toys': [('teddy bear', '🧸'), ('toy duck', '🦆'), ('video game', '🎮'), ('jigsaw puzzle', '🧩'),
             ('toy robot', '🤖'), ('dice', '🎲'), ('balloon', '🎈'), ('toy train', '🚂')],
    'Tools': [('hammer', '🔨'), ('wrench', '🔧'), ('flashlight', '🔦'), ('chain', '⛓️'),
              ('toolbox', '🧰'), ('magnet', '🧲'), ('nuts and bolts', '🔩'), ('pickaxe', '⛏️')],
    'Music': [('guitar', '🎸'), ('violin', '🎻'), ('drum', '🥁'), ('trumpet', '🎺'),
              ('saxophone', '🎷'), ('headphones', '🎧'), ('microphone', '🎤'), ('keyboard', '🎹')],
    'Garden': [('palm tree', '🌴'), ('cactus', '🌵'), ('tulips', '🌷'), ('sunflower', '🌻'),
               ('seedlings', '🌱'), ('pine sapling', '🌲'), ('roses', '🌹'), ('herbs', '🌿')],
    'Sports': [('football', '⚽'), ('basketball', '🏀'), ('tennis ball', '🎾'), ('skateboard', '🛹'),
               ('boxing gloves', '🥊'), ('frisbee', '🥏'), ('skis', '🎿'), ('bowling ball', '🎳')],
}
CAR_COLORS = [('red', '#d8453c'), ('blue', '#3d7bd9'), ('green', '#3fa463'), ('yellow', '#e8bf2c'),
              ('purple', '#8a5ad6'), ('orange', '#e8812c'), ('white', '#e9e7e1'), ('pink', '#e27aa6')]
CUSTOMERS = ['Maija', 'Pekka', 'Aino', 'Jussi', 'Liisa', 'Kalle', 'Sanna', 'Ville', 'Helmi', 'Otto',
             'Ella', 'Eero', 'Noora', 'Teemu', 'Iida', 'Lauri', 'Venla', 'Matti', 'Kerttu', 'Onni']
VESTS = ['#ff8a1f', '#3fd18c', '#5fa8ff', '#f25fa0', '#d6e636', '#b48cff']


def bearing(src, dst):
    """Compass bearing from src to dst, clockwise from north (north is -y)."""
    return math.atan2(dst[0] - src[0], -(dst[1] - src[1])) % (2 * math.pi)


class Floor:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        g = np.ones((H, W), dtype=int)
        g[0, :] = g[-1, :] = 0
        g[:, 0] = g[:, -1] = 0
        for x in RACKS:
            g[RACK_Y[0]:RACK_Y[1] + 1, x] = 0
        g[DOCK_Y + 1:H - 1, 1:W - 1] = 2   # road: cars only
        self.grid = g
        cats = list(CATALOG)
        self.rng.shuffle(cats)
        self.aisles = []
        for i, cat in enumerate(cats):
            x0, x1 = RACKS[i] + 1, RACKS[i + 1] - 1
            cx = (x0 + x1 + 1) / 2
            self.aisles.append({'id': i, 'name': cat, 'x0': x0, 'x1': x1, 'cx': cx,
                                'sign': (cx, RACK_Y[1] + 1.4), 'mouth': (cx, CORRIDOR_Y),
                                'top': (cx, RACK_Y[0] + 0.5)})
        self.products = []
        for a in self.aisles:
            goods = CATALOG[a['name']][:]
            self.rng.shuffle(goods)
            k = 0
            for side, (rack_x, pick_x) in enumerate(((a['x0'] - 1, a['x0']), (a['x1'] + 1, a['x1']))):
                for y in SLOTS:
                    name, emoji = goods[k]
                    k += 1
                    self.products.append({'id': len(self.products), 'name': name, 'emoji': emoji,
                                          'aisle': a['id'], 'category': a['name'],
                                          'rack': (rack_x + 0.5, y + 0.5), 'side': side,
                                          'pick': (pick_x + 0.5, y + 0.5)})
        self.by_name = {p['name']: p for p in self.products}
        self.bays = [{'id': i, 'x': bx + 0.5, 'drop': (bx + 0.5, DOCK_Y + 0.5), 'park': (bx + 0.5, 26.5),
                      'car': None} for i, bx in enumerate(BAYS)]

    def floor(self, x, y):
        cx, cy = int(math.floor(x)), int(math.floor(y))
        return 0 <= cx < W and 0 <= cy < H and self.grid[cy, cx] == 1

    def clear(self, a, b, step=0.2):
        d = math.dist(a, b)
        n = max(1, int(d / step))
        return all(self.floor(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1))

    def path(self, a, b):
        """Breadth-first cell path from a to b, then shortcuts where the line is clear."""
        sa, sb = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
        prev = {sa: None}
        q = deque([sa])
        while q:
            c = q.popleft()
            if c == sb:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + dx, c[1] + dy)
                if n not in prev and 0 <= n[0] < W and 0 <= n[1] < H and self.grid[n[1], n[0]] == 1:
                    prev[n] = c
                    q.append(n)
        if sb not in prev:
            return []
        cells, c = [], sb
        while c is not None:
            cells.append((c[0] + 0.5, c[1] + 0.5))
            c = prev[c]
        cells.reverse()
        cells[-1] = (b[0], b[1])
        out, i, cur = [], 0, (a[0], a[1])
        while i < len(cells):
            j = len(cells) - 1
            while j > i and not self.clear(cur, cells[j]):
                j -= 1
            out.append(cells[j])
            cur = cells[j]
            i = j + 1
        return out

    def aisle_at(self, x, y):
        if not (RACK_Y[0] <= y <= RACK_Y[1] + 1):
            return None
        for a in self.aisles:
            if a['x0'] <= x < a['x1'] + 1:
                return a['id']
        return None


class Worker:
    SPEED = 2.6
    TURN = math.radians(240)
    SIGHT = 9.0
    FOV = math.radians(100)
    CARRY = 3

    def __init__(self, wid, x, y, heading, vest):
        self.id = wid
        self.name = f'Worker {wid + 1}'
        self.vest = vest
        self.x, self.y = x, y
        self.ring = HeadingRing(heading=heading)   # the body's only sense of where it faces
        self.carrying = []      # [{'name', 'emoji', 'car'}]
        self.known = {}         # product name -> {'pick': (x, y), 'told_by': str or None}
        self.ruled_out = {}     # product name -> set of aisle ids already searched
        self.goal = None
        self.waypoints = []
        self.thought = ''
        self.speech = ''
        self.speech_until = 0.0
        self.felt = []
        self.busy = False
        self.talked = {}
        self.whispers = []
        self.news = []
        self.items_delivered = 0
        self.delivery_times = []
        self.walked = 0.0
        self.state_text = 'starting the shift'

    @property
    def heading(self):
        return self.ring.heading

    def ego(self, x, y):
        return egocentric(bearing((self.x, self.y), (x, y)), self.ring.z)

    def dist(self, x, y):
        return math.hypot(x - self.x, y - self.y)

    def step(self, floor, dt):
        if self.busy or not self.waypoints:
            return
        wx, wy = self.waypoints[0]
        if self.dist(wx, wy) < 0.25:
            self.waypoints.pop(0)
            return
        e = self.ego(wx, wy)
        self.ring.turn(max(-self.TURN * dt, min(self.TURN * dt, e)))
        if abs(e) < math.radians(35):
            h = self.heading
            nx = self.x + math.sin(h) * self.SPEED * dt
            ny = self.y - math.cos(h) * self.SPEED * dt
            # slide along a wall corner rather than stopping
            for px, py in ((nx, ny), (nx, self.y), (self.x, ny)):
                if floor.floor(px, py):
                    self.walked += math.hypot(px - self.x, py - self.y)
                    self.x, self.y = px, py
                    break
            else:
                self.waypoints.pop(0)

    def face(self, x, y, dt):
        self.ring.turn(max(-self.TURN * dt, min(self.TURN * dt, self.ego(x, y))))

    def sees(self, floor, x, y):
        return (self.dist(x, y) <= self.SIGHT and abs(self.ego(x, y)) <= self.FOV
                and floor.clear((self.x, self.y), (x, y)))
