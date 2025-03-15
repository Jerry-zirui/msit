
import unittest
from unittest.mock import MagicMock
from msit.base.component.manager import BaseComponent


class TestBaseComponent:
    def test_initialization(self):
        component = BaseComponent(priority=200)
        assert component.priority == 200
        assert component.is_activated is False

    def test_do_activate(self):
        component = BaseComponent()
        component.activate = MagicMock()
        assert component.is_activated is False

        component.do_activate()
        assert component.is_activated is True
        component.activate.assert_called_once()

        component.do_activate()
        component.activate.assert_called_once()

    def test_do_deactivate(self):
        component = BaseComponent()
        component.deactivate = MagicMock()
        component.activated = True
        assert component.is_activated is True

        component.do_deactivate()
        assert component.is_activated is False
        component.deactivate.assert_called_once()

        component.do_deactivate()
        component.deactivate.assert_called_once()

    def test_activate_does_not_change_state_directly(self):
        component = BaseComponent()
        component.activate()
        assert component.is_activated is False

    def test_deactivate_does_not_change_state_directly(self):
        component = BaseComponent()
        component.activated = True
        component.deactivate()
        assert component.is_activated is True


# if __name__ == "__main__":
#     unittest.main()
