"""Settings persistence, validation and defaults."""
from __future__ import annotations

import json

from config.settings import (GESTURE_DEFAULTS, KEY_DEFAULTS, Settings, SettingsStore,
                             sanitize_settings)


def test_defaults_round_trip_through_disk(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(Settings())
    loaded = store.load()
    assert loaded.to_dict() == Settings().to_dict()


def test_changed_values_persist(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    s = Settings()
    s.show_virtual_wheel = False
    s.camera_preview = False
    s.steering_sensitivity = 1.7
    s.steering_smoothing = 0.35
    s.dead_zone = 0.12
    s.gesture_sensitivity = 1.4
    s.camera_width, s.camera_height = 1280, 720
    s.camera_index = 2
    s.key_mapping["accelerate"] = "up"
    s.gestures["pause"]["delay"] = 1.1
    s.gestures["brake"]["enabled"] = False
    store.save(s)

    loaded = SettingsStore(tmp_path / "settings.json").load()
    assert loaded.show_virtual_wheel is False
    assert loaded.camera_preview is False
    assert loaded.steering_sensitivity == 1.7
    assert loaded.steering_smoothing == 0.35
    assert loaded.dead_zone == 0.12
    assert loaded.gesture_sensitivity == 1.4
    assert (loaded.camera_width, loaded.camera_height) == (1280, 720)
    assert loaded.camera_index == 2
    assert loaded.key_mapping["accelerate"] == "up"
    assert loaded.gestures["pause"]["delay"] == 1.1
    assert loaded.gestures["brake"]["enabled"] is False


def test_missing_file_gives_defaults(tmp_path):
    loaded = SettingsStore(tmp_path / "none.json").load()
    assert loaded.to_dict() == Settings().to_dict()


def test_corrupt_file_gives_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{{{ not json", encoding="utf-8")
    assert SettingsStore(path).load().to_dict() == Settings().to_dict()


def test_out_of_range_values_are_clamped():
    s = sanitize_settings({"steering_sensitivity": 99, "dead_zone": -4,
                           "gesture_sensitivity": 0.0, "camera_width": 50000})
    assert s.steering_sensitivity == 3.0
    assert s.dead_zone == 0.0
    assert s.gesture_sensitivity == 0.5
    assert s.camera_width == 1920


def test_wrong_types_fall_back_to_defaults():
    s = sanitize_settings({"steering_smoothing": "lots", "camera_index": None,
                           "show_virtual_wheel": "yes"})
    assert s.steering_smoothing == Settings().steering_smoothing
    assert s.camera_index == Settings().camera_index
    assert s.show_virtual_wheel is True


def test_unknown_keys_are_ignored():
    s = sanitize_settings({"not_a_setting": 1, "camera_index": 1})
    assert not hasattr(s, "not_a_setting")
    assert s.camera_index == 1


def test_invalid_enum_values_are_replaced():
    s = sanitize_settings({"camera_source": "satellite", "control_mode": "telepathy"})
    assert s.camera_source == "camera"
    assert s.control_mode == "builtin"


def test_duplicate_key_bindings_restore_defaults():
    s = sanitize_settings({"key_mapping": {"brake": "w"}})   # clashes with accelerate
    assert s.key_mapping == KEY_DEFAULTS


def test_gesture_delay_clamped_and_missing_gestures_defaulted():
    s = sanitize_settings({"gestures": {"pause": {"delay": 999}}})
    assert s.gestures["pause"]["delay"] == 5.0
    assert set(s.gestures) == set(GESTURE_DEFAULTS)


def test_saved_file_is_valid_json(tmp_path):
    path = tmp_path / "settings.json"
    SettingsStore(path).save(Settings())
    assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)


def test_copy_is_independent():
    original = Settings()
    clone = original.copy()
    clone.gestures["pause"]["enabled"] = False
    assert original.gestures["pause"]["enabled"] is True
