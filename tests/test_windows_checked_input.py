"""Test the Windows delivery contract without calling the OS input function."""
import sys
import unittest
from unittest.mock import call, patch


@unittest.skipUnless(sys.platform == "win32", "Requires the Windows API declarations")
class TestCheckedInput(unittest.TestCase):
    def test_equals_uses_main_row_and_aliases_release_the_same_key(self):
        from src.input import windows

        controller = windows.WindowsDirectInput()
        with patch.object(controller, "_send_key_event", return_value=True) as send:
            self.assertTrue(controller.try_key_down("equals"))
            self.assertTrue(controller.is_key_held("="))
            self.assertTrue(controller.try_key_up("＝"))
            self.assertFalse(controller.is_key_held("equal"))
        self.assertEqual(send.mock_calls, [
            call(0x0D, False, is_up=False), call(0x0D, False, is_up=True),
        ])

    def test_queued_not_assumed(self):
        from src.input import windows

        with patch.object(windows, "SendInput", side_effect=[0, 1, 0, 1]) as send:
            controller = windows.WindowsDirectInput()
            controller.set_input_blocker(lambda: True)
            self.assertFalse(controller.try_key_down("ctrl"))
            self.assertEqual(send.call_count, 0)
            controller.set_input_blocker(None)
            self.assertFalse(controller.try_key_down("ctrl"))
            self.assertFalse(controller.is_key_held("ctrl"))
            self.assertTrue(controller.try_key_down("ctrl"))
            self.assertFalse(controller.try_key_up("ctrl"))
            self.assertTrue(controller.is_key_held("ctrl"))
            controller.release_all()
            self.assertFalse(controller.is_key_held("ctrl"))
            self.assertEqual(send.call_count, 4)


if __name__ == "__main__":
    unittest.main()
