# config.py
import os
import configparser

def load_config(base_dir: str) -> configparser.ConfigParser:
    config_path = os.path.join(base_dir, "settings.cfg")
    config = configparser.ConfigParser()

    with open(config_path, "r", encoding="utf-8-sig") as f:
        config.read_file(f)

    return config


def get_drone_target(config: configparser.ConfigParser) -> tuple[float, float, float]:
    if not config.has_section("drone"):
        raise KeyError("'drone' section not found in config")

    tx = float(config["drone"]["target_x"])
    ty = float(config["drone"]["target_y"])
    tz = float(config["drone"]["target_z"])
    return tx, ty, tz

def get_rover_config(config: configparser.ConfigParser) -> tuple[float, float]:
    if not config.has_section("rover"):
        raise KeyError("'rover' section not found in config")

    speed = float(config["rover"].get("speed", 1.0))
    start_delay = float(config["rover"].get("start_delay", 3.0))
    return speed, start_delay