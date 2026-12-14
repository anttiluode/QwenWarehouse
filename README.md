# QwenWarehouse

![pic](pic.png)

A warehouse shift run by frozen Qwen3-1.7B. Customers pull into the loading dock with orders. Four workers read the order board, decide what to fetch, guess which aisle it is in, walk there, pick it off the shelf and carry it to the right car. A dock board counts orders delivered, average time to delivery, the fastest order, items per minute, and customers who gave up waiting.

Nothing is scripted. Every choice and every line a worker says comes from Qwen. You can place orders and radio workers from the page while it runs.

## Run on Windows

The workers feel where things are through the sensation projector trained in [MotorCircuitLLM2Claude](https://github.com/anttiluode/MotorCircuitLLM2Claude) (`results_sense/sense.pt`). With both repos side by side in `D:\anttiluode` it is found automatically.

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/QwenWarehouse
cd QwenWarehouse
python3.13 -m pip install -r requirements.txt
python3.13 server.py
```

The browser opens at http://127.0.0.1:8000. The page loads three.js and its fonts from the internet. Use the CUDA Python from the motor-circuit repos.

Options: `--workers 3`, `--car-every 20` (average seconds between cars; lower is a busier dock), `--patience 240` (seconds before a customer gives up), `--max-items 2`, `--seed 3` (shuffles which aisle holds what), `--sense <path>`, `--port`.

## On the page

* **Camera:** Overview, Top-down, Follow a worker, or Camera tour, which follows each worker for 12 seconds and then shows the whole floor. Drag to orbit and scroll to zoom in the overview.
* **Place an order:** type things from the catalog in plain words, such as "a guitar and a teddy bear". A car pulls in with your order within a second or two when a bay is free.
* **Radio a worker:** it hears your message as its shift manager on its next decision. What it does with it is up to Qwen.
* Each car carries an order card: the customer, the goods (faded with a tick once delivered, underlined while someone is fetching them), and a patience bar that runs from green to red.
* The crew panel ranks workers by items delivered and shows what each is doing, its last thought, what it feels right now, and its heading ring.

## What a worker does, and who does it

| Step | Done by |
|---|---|
| Choosing a name at clock-in | Qwen |
| Reading the order board and choosing: fetch something for a car, deliver, or wait | Qwen. The board lists each car, its wait time, its goods, and who is already fetching what |
| Deciding which aisle a product it has never seen is in ("teddy bear… Toys") | Qwen, from what it knows about the world. The six aisle names hang over the aisle mouths; which aisle holds what changes with `--seed` |
| Felt sense: "The red car is behind me and to my left." | The heading ring computes each thing's direction relative to the body; the sensation token turns it into Qwen's own sentence |
| Saying hello to a coworker it passes, and passing on where things are | Qwen says the lines. A product the speaker names whose shelf it knows is added to the listener's knowledge |
| Every turn of the body | The heading ring. Nothing else knows where a worker faces |
| Walking between two points | Breadth-first search on the floor plan, like legs following a decision |
| Seeing a product on a shelf, picking it, handing it over at the car | The game: within sight and in reach |

Qwen never sees coordinates, compass words or its own heading. If a worker guesses the wrong aisle, it walks it, does not find the product, and that aisle is ruled out for the next guess. A worker that has seen a shelf remembers it, so it gets faster during the shift.

## Why the body does the geometry

In MotorCircuitLLM2Claude, Qwen told its heading and a direction in words chose the right turn on only 90 of 288 right turns, and could not track a single spoken turn. Given its direction as a felt sensation instead, it reported where things were 376 times out of 384, and 94 of 96 after secret spins. So the ring turns the body, and Qwen does what it is good at: reading the board, knowing that a teddy bear belongs with the toys, and talking.

## Honest limits

* A 1.7B model gets things wrong on the board too: it sometimes picks something already being fetched, waits when there is work, or repeats itself in conversation. That is on screen as it happens.
* Directions are felt in eight steps of 45 degrees, because the sensation token was trained there.
* There is no vision. A worker sees a product when its shelf slot is within sight of its body; it does not look at pixels.

## Files

`server.py` threads and web server · `game.py` the shift: cars, orders, picking, delivery, conversations, the brain loop · `brain.py` every prompt to Qwen · `warehouse.py` floor plan, catalog, worker bodies · `ring.py` the heading ring · `sense.py` the sensation token · `qwen.py` loading and replies · `static/index.html` the 3D view · `test_warehouse.py` offline tests (`python3.13 -m unittest -v test_warehouse`; a stand-in brain checks the rules and a tiny random model checks the plumbing)
