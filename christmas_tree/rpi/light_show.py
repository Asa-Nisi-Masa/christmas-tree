import multiprocessing
import time
from typing import Dict, List, Optional

import numpy as np

from christmas_tree.common import effect_registry
from christmas_tree.common.settings import EFFECT_DURATION_SECONDS
from christmas_tree.common.utils import kill_child_processes


class LightShow:
    def __init__(self, pixels, coords):
        self._pixels = pixels
        self._coords = coords
        self._current_process = None
        self._selected_effects: List[str] = []
        self._current_index = multiprocessing.Value("i", -1)

    def show_effects(self, effect_names: List[str]):
        kill_child_processes()

        self._pixels.fill((0, 0, 0))
        self._pixels.show()

        self._selected_effects = list(effect_names)
        self._current_index.value = -1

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

    def set_brightness(self, brightness: float):
        self._pixels.brightness = max(0.0, min(1.0, float(brightness)))
        if self._selected_effects:
            self.show_effects(self._selected_effects)

    def get_status(self) -> Dict:
        idx = self._current_index.value
        current_effect = self._selected_effects[idx] if 0 <= idx < len(self._selected_effects) else None
        return {
            "selected_effects": list(self._selected_effects),
            "current_effect": current_effect,
            "brightness": float(self._pixels.brightness),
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
