# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from unittest.mock import MagicMock, patch

import pytest
from power_grid_model import AttributeType, ComponentType

from power_grid_model_io.networks import (
    Ieee4NodeVariant,
    IeeeBusSystemVariant,
    ieee_57_bus,
    ieee_118_bus,
    ieee_four_node,
    ieee_fourteen_bus,
    ieee_thirty_bus,
)


@pytest.fixture
def mock_json_deserialize():
    """Mock the json_deserialize_from_file utility."""
    with patch("power_grid_model_io.networks.ieee_test_networks.json_deserialize_from_file") as mock_func:
        mock_func.return_value = MagicMock()
        yield mock_func


@pytest.mark.parametrize(
    ("method", "default_argument"),
    [
        (ieee_four_node, Ieee4NodeVariant.step_down_dyn_balanced_loading),
        (ieee_fourteen_bus, IeeeBusSystemVariant.individual_components),
        (ieee_thirty_bus, IeeeBusSystemVariant.individual_components),
        (ieee_57_bus, IeeeBusSystemVariant.individual_components),
        (ieee_118_bus, IeeeBusSystemVariant.individual_components),
    ],
)
def test_ieee_systems_default(mock_json_deserialize, method, default_argument):
    """Test calling ieee_thirty_bus with default parameters."""

    # Act
    result = method()

    # Assert
    assert result == mock_json_deserialize.return_value
    mock_json_deserialize.assert_called_once()

    # Verify input path points to the default variant input.json file
    call_path = mock_json_deserialize.call_args.kwargs["file_path"]
    assert call_path.name == "input.json"
    assert str(default_argument) in str(call_path)


@pytest.mark.parametrize(
    ("method", "variant"),
    [
        *[(ieee_four_node, var) for var in list(Ieee4NodeVariant) + [s.value for s in Ieee4NodeVariant]],
        *[(ieee_fourteen_bus, var) for var in list(IeeeBusSystemVariant) + [s.value for s in IeeeBusSystemVariant]],
        *[(ieee_thirty_bus, var) for var in list(IeeeBusSystemVariant) + [s.value for s in IeeeBusSystemVariant]],
        *[(ieee_57_bus, var) for var in list(IeeeBusSystemVariant) + [s.value for s in IeeeBusSystemVariant]],
        *[(ieee_118_bus, var) for var in list(IeeeBusSystemVariant) + [s.value for s in IeeeBusSystemVariant]],
    ],
)
def test_ieee_systems_valid_enum(mock_json_deserialize, method, variant):
    """Test calling ieee_four_node with a valid Ieee4NodeVariant enum member."""

    # Act
    result = method(variant=variant)

    # Assert
    assert result == mock_json_deserialize.return_value
    mock_json_deserialize.assert_called_once()

    call_path = mock_json_deserialize.call_args.kwargs["file_path"]
    assert call_path.name == "input.json"
    assert str(variant) in str(call_path)


@pytest.mark.parametrize("method", [ieee_four_node, ieee_fourteen_bus, ieee_thirty_bus])
@pytest.mark.parametrize(
    "invalid_variant",
    [
        "invalid_variant_name",
        "",
        12345,
        None,
    ],
)
def test_ieee_system_invalid_variant_raises_value_error(mock_json_deserialize, method, invalid_variant):
    """Test that invalid variant raise a ValueError and skip deserialization."""
    # Act
    with pytest.raises(ValueError, match=f"Invalid variant: {invalid_variant!r}"):
        method(variant=invalid_variant)

    # Assert
    mock_json_deserialize.assert_not_called()


@pytest.mark.parametrize("variant", list(Ieee4NodeVariant))
def test_ieee_four_node_network_structure(variant):
    """Test that each variant exposes the IEEE 4-node network (real data, no mock)."""
    # Arrange
    step_up = variant.startswith("step_up")
    delta_load = variant.split("_")[2] in {"yd", "ynd", "dd"}
    low_voltage = 24900.0 if step_up else 4160.0

    # Act
    data = ieee_four_node(variant=variant)

    # Assert: 4 real nodes, plus virtual node 10 only for delta-connected loads
    node = data[ComponentType.node]
    expected_nodes = [1, 2, 3, 4, 10] if delta_load else [1, 2, 3, 4]
    assert node[AttributeType.id].tolist() == expected_nodes
    assert node[AttributeType.u_rated][:4].tolist() == [12470.0, 12470.0, low_voltage, low_voltage]

    # Assert: line 5 (1 -> 2) and line 6 (3 -> 4)
    line = data[ComponentType.asym_line]
    assert line[AttributeType.id].tolist() == [5, 6]
    assert line[AttributeType.from_node].tolist() == [1, 3]
    assert line[AttributeType.to_node].tolist() == [2, 4]

    # Assert: transformer 7 (2 -> 3), plus virtual transformer 11 (4 -> 10) only for delta-connected loads
    transformer = data[ComponentType.transformer]
    assert transformer[AttributeType.id].tolist() == ([7, 11] if delta_load else [7])
    assert transformer[AttributeType.from_node].tolist() == ([2, 4] if delta_load else [2])
    assert transformer[AttributeType.to_node].tolist() == ([3, 10] if delta_load else [3])

    # Assert: source on node 1, load on node 4 (or on virtual node 10)
    assert data[ComponentType.source][AttributeType.node].tolist() == [1]
    assert data[ComponentType.asym_load][AttributeType.node].tolist() == ([10] if delta_load else [4])


@pytest.mark.parametrize("variant", list(IeeeBusSystemVariant))
def test_ieee_fourteen_bus_network_structure(variant):
    """Check that each variant loads the expected IEEE 14-bus nodes."""
    data = ieee_fourteen_bus(variant=variant)
    expected_nodes = set(range(1, 15))
    if variant == IeeeBusSystemVariant.individual_components:
        expected_nodes.remove(7)
    node_ids = data[ComponentType.node][AttributeType.id].tolist()
    assert len(node_ids) == len(expected_nodes)
    assert set(node_ids) == expected_nodes


@pytest.mark.parametrize("variant", list(IeeeBusSystemVariant))
def test_ieee_thirty_bus_network_structure(variant):
    """Check that each variant loads the expected IEEE 30-bus nodes."""
    data = ieee_thirty_bus(variant=variant)
    expected_nodes = set(range(1, 31))
    if variant == IeeeBusSystemVariant.individual_components:
        expected_nodes.remove(9)
    node_ids = data[ComponentType.node][AttributeType.id].tolist()
    assert len(node_ids) == len(expected_nodes)
    assert set(node_ids) == expected_nodes


@pytest.mark.parametrize("variant", list(IeeeBusSystemVariant))
def test_ieee_57_bus_network_structure(variant):
    """Check that each variant loads the expected IEEE 57-bus nodes."""
    data = ieee_57_bus(variant=variant)
    expected_nodes = set(range(1, 58))
    node_ids = data[ComponentType.node][AttributeType.id].tolist()
    assert len(node_ids) == len(expected_nodes)
    assert set(node_ids) == expected_nodes


@pytest.mark.parametrize("variant", list(IeeeBusSystemVariant))
def test_ieee_118_bus_network_structure(variant):
    """Check that each variant loads the expected IEEE 118-bus nodes."""
    data = ieee_118_bus(variant=variant)
    expected_nodes = set(range(1, 119))
    node_ids = data[ComponentType.node][AttributeType.id].tolist()
    assert len(node_ids) == len(expected_nodes)
    assert set(node_ids) == expected_nodes
