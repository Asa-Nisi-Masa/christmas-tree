from collections import deque
import math
import time

import numpy as np

from christmas_tree.common.utils import analyze_tree_geometry, effect


@effect(name="Tree Snake")
def tree_snake(pixels, coords):
    """Autonomous 3D AI Snake slithering across the tree's spatial neighbor graph."""
    g = analyze_tree_geometry(coords)

    # Filter to main tree LEDs so the snake stays on the tree surface
    valid_ids = [i for i in coords if g.y_min - 1e-6 <= coords[i][1] <= g.y_max + 1e-6]
    if len(valid_ids) < 10:
        valid_ids = list(coords.keys())

    pts = np.array([coords[i] for i in valid_ids], dtype=np.float64)
    n = len(valid_ids)

    # Build a 3D spatial k-NN graph on the tree surface
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    k_neighbors = min(7, n - 1)
    max_edge = 0.28 * g.y_span

    adj = {}
    glow_adj = {}
    for idx, led_id in enumerate(valid_ids):
        order = np.argsort(dists[idx])
        nbrs = [valid_ids[int(j)] for j in order[:k_neighbors] if dists[idx, j] <= max_edge]
        if not nbrs:
            nbrs = [valid_ids[int(order[0])]]
        adj[led_id] = nbrs
        # Immediate close neighbors (<= 0.11 * y_span) for bold body/head/apple halo
        glow_adj[led_id] = [valid_ids[int(j)] for j in order[:5] if dists[idx, j] <= 0.11 * g.y_span]

    def _bfs_next_step(head, target, blocked):
        if head == target:
            return None
        q = deque([(head, None)])
        visited = {head}
        while q:
            node, first_step = q.popleft()
            for nb in adj[node]:
                if nb in visited:
                    continue
                if nb in blocked and nb != target:
                    continue
                step = nb if first_step is None else first_step
                if nb == target:
                    return step
                visited.add(nb)
                q.append((nb, step))
        return None

    def _spawn_apple(body_set):
        candidates = [i for i in valid_ids if i not in body_set]
        if not candidates:
            return valid_ids[0]
        return candidates[int(np.random.randint(len(candidates)))]

    def _new_game():
        start_id = valid_ids[int(np.random.randint(n))]
        body = deque([start_id])
        curr = start_id
        for _ in range(8):
            opts = [nb for nb in adj[curr] if nb not in body]
            if not opts:
                break
            curr = opts[int(np.random.randint(len(opts)))]
            body.append(curr)
        body_set = set(body)
        apple = _spawn_apple(body_set)
        return body, apple

    body, apple = _new_game()
    max_length = min(44, max(16, n // 10))
    step_interval = 0.095
    accum = 0.0
    start = time.time()
    last = start

    while True:
        now = time.time()
        dt = min(now - last, 0.1)
        last = now
        accum += dt

        if accum >= step_interval:
            accum -= step_interval
            head = body[0]
            tail = body[-1]
            # Tail vacates its cell unless we just ate, so allow stepping onto tail
            blocked = set(body)
            blocked.discard(tail)

            nxt = _bfs_next_step(head, apple, blocked)
            if nxt is None:
                # Fallback: pick open neighbor with the most onward exits
                open_nbs = [nb for nb in adj[head] if nb not in blocked]
                if open_nbs:
                    nxt = max(open_nbs, key=lambda nb: sum(1 for x in adj[nb] if x not in blocked))

            if nxt is None:
                body, apple = _new_game()
            else:
                body.appendleft(nxt)
                if nxt == apple:
                    if len(body) >= max_length:
                        body, apple = _new_game()
                    else:
                        apple = _spawn_apple(set(body))
                else:
                    body.pop()

        # Render frame cleanly
        for i in coords:
            pixels[i] = (0, 0, 0)

        t = now - start
        # Pulsing crimson apple + bold warm-red halo so it stands out immediately
        pulse = 0.72 + 0.28 * math.sin(7.0 * t)
        ar = int(255 * pulse)
        ag = int(22 * pulse)
        for nb in glow_adj.get(apple, ()):
            pixels[nb] = (int(165 * pulse), int(12 * pulse), 0)
        pixels[apple] = (ar, ag, 0)

        # Snake body: bold glowing ribbon (soft halo on adjacent LEDs + vivid core)
        body_list = list(body)
        blen = max(len(body_list) - 1, 1)
        body_set = set(body_list)
        for idx, led_id in enumerate(body_list):
            u = idx / blen
            halo_g = int(115 * (1.0 - 0.55 * u))
            halo_r = int(25 * (1.0 - u)) if idx == 0 else 0
            for nb in glow_adj.get(led_id, ())[:3]:
                if nb != apple and nb not in body_set:
                    pr, pg, pb = pixels[nb]
                    if halo_g > pg:
                        pixels[nb] = (max(pr, halo_r), halo_g, pb)

        for idx in range(len(body_list) - 1, -1, -1):
            led_id = body_list[idx]
            u = idx / blen  # 0 at head, 1 at tail
            if idx == 0:
                pixels[led_id] = (255, 255, 30)
            else:
                r = int(35 * (1.0 - u))
                gr_c = int(255 * (1.0 - 0.45 * u))
                b = int(10 + 55 * u)
                pixels[led_id] = (r, gr_c, b)

        pixels.show()
        time.sleep(0.015)
