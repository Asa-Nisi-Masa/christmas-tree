from unittest.mock import MagicMock, patch

from christmas_tree.rpi.light_show import LightShow


class FakePixels:
    def __init__(self, brightness=0.5):
        self.brightness = brightness
        self.filled = []
        self.show_count = 0

    def fill(self, color):
        self.filled.append(color)

    def show(self):
        self.show_count += 1


def test_initial_status():
    pixels = FakePixels(brightness=0.5)
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    assert show.get_status() == {
        "selected_effects": [],
        "current_effect": None,
        "brightness": 0.5,
    }


def test_show_effects_and_clear():
    pixels = FakePixels(brightness=0.5)
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    with (
        patch("christmas_tree.rpi.light_show.kill_child_processes") as mock_kill,
        patch("christmas_tree.rpi.light_show.multiprocessing.Process") as mock_proc,
    ):
        show.show_effects(["Snow", "Rain"])

        mock_kill.assert_called_once()
        mock_proc.assert_called_once()
        mock_proc.return_value.start.assert_called_once()
        assert show.get_status()["selected_effects"] == ["Snow", "Rain"]
        assert show.get_status()["current_effect"] is None

        # Simulate manager process marking index 1 active
        show._current_index.value = 1
        assert show.get_status()["current_effect"] == "Rain"

        # Turning off clears selection and does not spawn a new process
        mock_proc.reset_mock()
        show.show_effects([])
        mock_proc.assert_not_called()
        assert show.get_status() == {
            "selected_effects": [],
            "current_effect": None,
            "brightness": 0.5,
        }


def test_set_brightness_clamps_and_restarts_only_when_active():
    pixels = FakePixels(brightness=0.5)
    show = LightShow(pixels, coords={0: (0.0, 0.0, 0.0)})

    with (
        patch("christmas_tree.rpi.light_show.kill_child_processes") as mock_kill,
        patch("christmas_tree.rpi.light_show.multiprocessing.Process") as mock_proc,
    ):
        # When off, changing brightness updates pixels without restarting
        show.set_brightness(0.8)
        assert pixels.brightness == 0.8
        mock_kill.assert_not_called()
        mock_proc.assert_not_called()

        # Clamping out-of-range values
        show.set_brightness(1.5)
        assert pixels.brightness == 1.0
        show.set_brightness(-0.2)
        assert pixels.brightness == 0.0

        # When effects are active, changing brightness restarts them
        show.show_effects(["Snow"])
        mock_kill.reset_mock()
        mock_proc.reset_mock()

        show.set_brightness(0.35)
        assert pixels.brightness == 0.35
        mock_kill.assert_called_once()
        mock_proc.assert_called_once()
