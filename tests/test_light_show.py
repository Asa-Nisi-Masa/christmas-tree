from unittest.mock import patch

from christmas_tree.rpi.light_show import LightShow


class FakePixels:
    def __init__(self):
        self.filled = []
        self.show_count = 0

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

        # Simulate manager process marking index 1 active
        show._current_index.value = 1
        assert show.get_status()["current_effect"] == "Rain"

        # Stopping clears selection and LEDs
        show.stop(clear_pixels=True)
        assert show.is_running() is False
        assert show.get_status() == {
            "selected_effects": [],
            "current_effect": None,
        }

        # Turning off via show_effects([]) does not spawn a new process
        mock_proc.reset_mock()
        show.show_effects([])
        mock_proc.assert_not_called()
        assert show.is_running() is False
        assert show.get_status() == {
            "selected_effects": [],
            "current_effect": None,
        }
