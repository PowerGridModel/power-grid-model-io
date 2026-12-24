# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0
"""
IEEE Test Networks loader
"""

from pathlib import Path

from power_grid_model.data_types import Dataset
from power_grid_model.utils import json_deserialize_from_file

from power_grid_model_io.networks.enum import Ieee4NodeVariant, Ieee14BusVariant, Ieee30BusVariant

NETWORK_DATA_DIR = Path(__file__).parent / "_data" / "ieee"


def ieee_four_node(variant: str | Ieee4NodeVariant = Ieee4NodeVariant.step_down_dyn_balanced_loading) -> Dataset:
    """
    Load pre-built IEEE 4-node standard 2-winding test feeder.

    Args:
        variant: (str | Ieee4NodeVariant): IEEE 4 node network variant,
        defaults to step_down_dyn_balanced_loading.
    """

    if variant in Ieee4NodeVariant:
        return json_deserialize_from_file(file_path=NETWORK_DATA_DIR / "ieee_4_node" / str(variant) / "input.json")

    raise ValueError(f"Invalid variant: {variant!r}. Not a recognized Ieee4NodeVariant.")


def ieee_fourteen_bus(variant: str | Ieee14BusVariant = Ieee14BusVariant.individual_components) -> Dataset:
    """
    Load pre-built IEEE 14-bus standard network.
    Construct ``PowerGridModel(input_data, system_frequency=60)`` to reproduce
    the reference results; the network's line capacitances assume 60 Hz.

    Args:
        variant: (str | Ieee14BusVariant): IEEE 14-bus network variant,
        defaults to network based on individual components.
    """

    if variant in Ieee14BusVariant:
        return json_deserialize_from_file(file_path=NETWORK_DATA_DIR / "ieee_14_bus" / str(variant) / "input.json")

    raise ValueError(f"Invalid variant: {variant!r}. Not a recognized Ieee14BusVariant.")


def ieee_thirty_bus(variant: str | Ieee30BusVariant = Ieee30BusVariant.individual_components) -> Dataset:
    """
    Load pre-built IEEE 30-bus standard network.
    Construct ``PowerGridModel(input_data, system_frequency=60)`` to reproduce
    the reference results; the network's line capacitances assume 60 Hz.

    Args:
        variant: (str | Ieee30BusVariant): IEEE 30-bus network variant,
        defaults to network based on individual components.
    """

    if variant in Ieee30BusVariant:
        return json_deserialize_from_file(file_path=NETWORK_DATA_DIR / "ieee_30_bus" / str(variant) / "input.json")

    raise ValueError(f"Invalid variant: {variant!r}. Not a recognized Ieee30BusVariant.")
