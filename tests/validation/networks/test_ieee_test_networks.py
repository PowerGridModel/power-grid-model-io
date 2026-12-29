# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import pytest
from power_grid_model import CalculationType
from power_grid_model.validation import assert_valid_input_data

from power_grid_model_io.networks import (
    Ieee4NodeVariant,
    IeeeBusSystemVariant,
    ieee_57_bus,
    ieee_118_bus,
    ieee_four_node,
    ieee_fourteen_bus,
    ieee_thirty_bus,
)


@pytest.mark.parametrize("variant", list(Ieee4NodeVariant))
def test_ieee_four_node_data_validation(variant):
    """Load input data by calling ieee_four_node and validate the input data."""

    # Act
    input_data = ieee_four_node(variant=variant)

    # Assert
    assert_valid_input_data(input_data=input_data, calculation_type=CalculationType.power_flow, symmetric=False)


@pytest.mark.parametrize(
    ("method", "variant"),
    [
        *[(ieee_fourteen_bus, var) for var in list(IeeeBusSystemVariant)],
        *[(ieee_thirty_bus, var) for var in list(IeeeBusSystemVariant)],
        *[(ieee_57_bus, var) for var in list(IeeeBusSystemVariant)],
        *[(ieee_118_bus, var) for var in list(IeeeBusSystemVariant)],
    ],
)
def test_ieee_system_data_validation(method, variant):
    """Load input data by calling IEEE system loader method and validate the input data."""

    # Act
    input_data = method(variant=variant)

    # Assert
    assert_valid_input_data(input_data=input_data, calculation_type=CalculationType.power_flow, symmetric=True)
