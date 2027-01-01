import multiprocessing
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from christmas_tree.common import effect_registry
from christmas_tree.common.settings import EFFECT_DURATION_SECONDS, TOTAL_LEDS
from christmas_tree.common.utils import kill_child_processes


class LightShow:
    def __init__(self, pixels, coords):
        self._pixels = pixels
        self._coords = coords
        self._current_process = None
        self._selected_effects: List[str] = []
        self._current_index = multiprocessing.Value("i", -1)
        self._is_drawing = False
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        return len(self._selected_effects) > 0

    def stop(self, clear_pixels: bool = True):
        with self._lock:
            self._stop_unlocked(clear_pixels=clear_pixels)

    def update_coords(self, coords):
        with self._lock:
            self._stop_unlocked(clear_pixels=True)
            self._coords = dict(coords)

    def _stop_unlocked(self, clear_pixels: bool = True):
        kill_child_processes()
        self._selected_effects = []
        self._current_index.value = -1
        self._is_drawing = False
        if clear_pixels:
            self._pixels.fill((0, 0, 0))
            self._pixels.show()

    def show_effects(self, effect_names: List[str]):
        with self._lock:
            self._stop_unlocked(clear_pixels=True)

            self._selected_effects = list(effect_names)

            if len(effect_names) == 0:
                return
            elif len(effect_names) == 1:
                duration = None
            else:
                duration = EFFECT_DURATION_SECONDS

            parent_process = multiprocessing.Process(
                target=self._run_in_separate_proc, args=(effect_names, duration)
            )
            parent_process.start()

    def draw_pixels(self, updates: List):
        with self._lock:
            if self.is_running():
                self._stop_unlocked(clear_pixels=True)

            for entry in updates:
                if not isinstance(entry, list) or len(entry) != 4:
                    continue
                led_id, r, g, b = entry
                if not isinstance(led_id, int) or isinstance(led_id, bool) or not (0 <= led_id < TOTAL_LEDS):
                    continue
                self._pixels[led_id] = (
                    max(0, min(255, int(r))),
                    max(0, min(255, int(g))),
                    max(0, min(255, int(b))),
                )

            self._pixels.show()
            self._is_drawing = True

    def get_status(self) -> Dict:
        idx = self._current_index.value
        current_effect = self._selected_effects[idx] if 0 <= idx < len(self._selected_effects) else None
        return {
            "selected_effects": list(self._selected_effects),
            "current_effect": current_effect,
            "drawing": self._is_drawing,
        }

    def _show_single_effect(self, effect_name: str):
        effect = effect_registry.get_effect(effect_name)
        effect(self._pixels, self._coords)

    def _run_in_separate_proc(self, effect_names: List[str], duration: Optional[float]):
        index = 0
        num_effects = len(effect_names)

        while True:
            # this propagates to the effects, otherwise all repeated runs of an effect will have the same internal seed
            np.random.seed(int(time.time()))

            idx = index % num_effects
            ename = effect_names[idx]
            if self._current_process is not None and self._current_process.is_alive():
                self._current_process.terminate()
                self._current_process.join()

            self._current_index.value = idx
            self._current_process = multiprocessing.Process(target=self._show_single_effect, args=(ename,))
            self._current_process.start()

            self._current_process.join(timeout=duration)
            if self._current_process.is_alive():
                self._current_process.terminate()
                self._current_process.join()

            index += 1
