from unittest.mock import patch

from christmas_tree.rpi.light_show import LightShow


class FakePixels:
    def __init__(self):
        self.values = {}
        self.filled = []
        self.show_count = 0

    def __setitem__(self, index, color):
        self.values[index] = color

    def fill(self, color):
        self.filled.append(color)

    def show(self):
        self.show_count += 1


def test_initial_status():
    pixels = FakePixels()
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    assert show.get_status() == {
        "selected_effects": [],
        "current_effect": None,
        "drawing": False,
    }


def test_show_effects_and_clear():
    pixels = FakePixels()
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    with (
        patch("christmas_tree.rpi.light_show.kill_child_processes") as mock_kill,
        patch("christmas_tree.rpi.light_show.multiprocessing.Process") as mock_proc,
    ):
        show.show_effects(["Snow", "Rain"])

        mock_kill.assert_called_once()
        mock_proc.assert_called_once()
        mock_proc.return_value.start.assert_called_once()
        assert show.is_running() is True
        assert show.get_status()["selected_effects"] == ["Snow", "Rain"]
        assert show.get_status()["current_effect"] is None
        assert show.get_status()["drawing"] is False

        # Simulate manager process marking index 1 active
        show._current_index.value = 1
        assert show.get_status()["current_effect"] == "Rain"

        # Stopping clears selection and LEDs
        show.stop(clear_pixels=True)
        assert show.is_running() is False
        assert show.get_status() == {
            "selected_effects": [],
            "current_effect": None,
            "drawing": False,
        }

        # Turning off via show_effects([]) does not spawn a new process
        mock_proc.reset_mock()
        show.show_effects([])
        mock_proc.assert_not_called()
        assert show.is_running() is False
        assert show.get_status() == {
            "selected_effects": [],
            "current_effect": None,
            "drawing": False,
        }


def test_draw_pixels_stops_running_effect_and_clamps():
    pixels = FakePixels()
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    with (
        patch("christmas_tree.rpi.light_show.kill_child_processes") as mock_kill,
        patch("christmas_tree.rpi.light_show.multiprocessing.Process"),
    ):
        show.show_effects(["Snow"])
        mock_kill.reset_mock()

        show.draw_pixels([[0, 300, -5, 128], [99999, 10, 20, 30], ["bad", 1, 2, 3]])

        mock_kill.assert_called_once()
        assert pixels.values == {0: (255, 0, 128)}
        assert show.is_running() is False
        assert show.get_status()["drawing"] is True

        # Subsequent draw calls do not kill/clear again
        mock_kill.reset_mock()
        show.draw_pixels([[1, 10, 20, 30]])
        mock_kill.assert_not_called()
        assert pixels.values[1] == (10, 20, 30)

        # Stopping resets drawing flag
        show.stop(clear_pixels=True)
        assert show.get_status()["drawing"] is False
