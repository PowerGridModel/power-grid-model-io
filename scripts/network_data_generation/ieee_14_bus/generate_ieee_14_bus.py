# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from pathlib import Path

import numpy as np
from power_grid_model import (
    AttributeType,
    Branch3Side,
    BranchSide,
    CalculationMethod,
    CalculationType,
    ComponentType,
    DatasetType,
    PowerGridModel,
    WindingType,
    initialize_array,
)
from power_grid_model.data_types import Dataset
from power_grid_model.utils import json_serialize_to_file
from power_grid_model.validation import assert_valid_input_data

root = Path(__file__).parent.parent.parent.parent
DATA_DIR = root / "src" / "power_grid_model_io" / "networks" / "_data" / "ieee" / "ieee_14_bus"
COMPONENTS_DIR = DATA_DIR / "individual_components"
GENERIC_DIR = DATA_DIR / "generic_branch"

curr_directory = Path(__file__).parent


BUS_DATA_FILE = curr_directory / "ieee_14_bus_bus_data.csv"
BRANCH_DATA_FILE = curr_directory / "ieee_14_bus_branch_data.csv"

U_NOM = 100_000.0  # 100 kV
S_BASE = 100_000_000.0  # 100 MVA
Z_BASE = U_NOM * U_NOM / S_BASE

SLACK_BUS = 3

F_HZ = 60  # Hz


def create_nodes(keep_node_7: bool = False) -> np.ndarray:
    node_ids = [i + 1 for i in range(14)]
    if not keep_node_7:
        node_ids.remove(7)

    node_len = len(node_ids)
    node = initialize_array(DatasetType.input, ComponentType.node, node_len)
    node[AttributeType.id] = node_ids
    node[AttributeType.u_rated] = [U_NOM] * node_len

    return node


def create_lines(branch_data: np.ndarray) -> np.ndarray:
    line = initialize_array(DatasetType.input, ComponentType.line, 15)
    line[AttributeType.id] = [i + 101 for i in range(15)]
    line[AttributeType.from_node] = list(branch_data["Tap_bus"])
    line[AttributeType.to_node] = list(branch_data["Z_bus"])
    line[AttributeType.from_status] = [1] * 15
    line[AttributeType.to_status] = [1] * 15
    line[AttributeType.r1] = list(branch_data["R"] * Z_BASE)
    line[AttributeType.x1] = list(branch_data["X"] * Z_BASE)
    line[AttributeType.c1] = list((branch_data["B"] / Z_BASE) / (2 * np.pi * F_HZ))
    line[AttributeType.tan1] = [0.0] * 15
    line[AttributeType.i_n] = [np.nan] * 15

    return line


def create_transformers(branch_data: np.ndarray) -> np.ndarray:
    transformer = initialize_array(DatasetType.input, ComponentType.transformer, 2)
    transformer[AttributeType.id] = [501, 502]
    transformer[AttributeType.from_node] = list(branch_data["Tap_bus"])
    transformer[AttributeType.to_node] = list(branch_data["Z_bus"])
    transformer[AttributeType.from_status] = [1, 1]
    transformer[AttributeType.to_status] = [1, 1]
    transformer[AttributeType.u1] = [U_NOM, U_NOM]
    transformer[AttributeType.u2] = [U_NOM, U_NOM]
    transformer[AttributeType.sn] = [S_BASE, S_BASE]
    transformer[AttributeType.uk] = list(branch_data["X"])
    transformer[AttributeType.pk] = list(branch_data["R"] * S_BASE)
    transformer[AttributeType.i0] = [0.0, 0.0]
    transformer[AttributeType.p0] = [0.0, 0.0]
    transformer[AttributeType.winding_from] = [WindingType.wye_n, WindingType.wye_n]
    transformer[AttributeType.winding_to] = [WindingType.wye_n, WindingType.wye_n]
    transformer[AttributeType.clock] = [0, 0]
    transformer[AttributeType.tap_side] = [BranchSide.from_side, BranchSide.from_side]
    transformer[AttributeType.tap_pos] = [-1, -1]
    transformer[AttributeType.tap_min] = [-1, -1]
    transformer[AttributeType.tap_max] = [0, 0]
    transformer[AttributeType.tap_size] = list(U_NOM * (1 - branch_data["TF_ratio"]))

    return transformer


def create_transformers_3w(branch_data: np.ndarray) -> np.ndarray:
    uk_1 = branch_data["X"][0]
    uk_2 = branch_data["X"][1]
    uk_3 = branch_data["X"][2]

    transformer = initialize_array(DatasetType.input, ComponentType.three_winding_transformer, 1)
    transformer[AttributeType.id] = [503]
    transformer[AttributeType.node_1] = [4]
    transformer[AttributeType.node_2] = [8]
    transformer[AttributeType.node_3] = [9]
    transformer[AttributeType.status_1] = [1]
    transformer[AttributeType.status_2] = [1]
    transformer[AttributeType.status_3] = [1]
    transformer[AttributeType.u1] = [U_NOM]
    transformer[AttributeType.u2] = [U_NOM]
    transformer[AttributeType.u3] = [U_NOM]
    transformer[AttributeType.sn_1] = [S_BASE]
    transformer[AttributeType.sn_2] = [S_BASE]
    transformer[AttributeType.sn_3] = [S_BASE]
    transformer[AttributeType.uk_12] = [uk_1 + uk_2]
    transformer[AttributeType.uk_13] = [uk_1 + uk_3]
    transformer[AttributeType.uk_23] = [uk_2 + uk_3]
    transformer[AttributeType.pk_12] = [0]
    transformer[AttributeType.pk_13] = [0]
    transformer[AttributeType.pk_23] = [0]
    transformer[AttributeType.i0] = [0.0]
    transformer[AttributeType.p0] = [0.0]
    transformer[AttributeType.winding_1] = [WindingType.wye_n]
    transformer[AttributeType.winding_2] = [WindingType.wye_n]
    transformer[AttributeType.winding_3] = [WindingType.wye_n]
    transformer[AttributeType.clock_12] = [0]
    transformer[AttributeType.clock_13] = [0]
    transformer[AttributeType.tap_side] = [Branch3Side.side_1]
    transformer[AttributeType.tap_pos] = [-1]
    transformer[AttributeType.tap_min] = [-1]
    transformer[AttributeType.tap_max] = [0]
    transformer[AttributeType.tap_size] = [U_NOM * (1 - branch_data["TF_ratio"][0])]

    return transformer


def create_generic_branch(branch_data: np.ndarray) -> np.ndarray:
    brnch_len = len(branch_data)
    generic_branch = initialize_array(DatasetType.input, ComponentType.generic_branch, brnch_len)
    generic_branch[AttributeType.id] = [i + 801 for i in range(brnch_len)]
    generic_branch[AttributeType.from_node] = list(branch_data["Tap_bus"])
    generic_branch[AttributeType.to_node] = list(branch_data["Z_bus"])
    generic_branch[AttributeType.from_status] = [1] * brnch_len
    generic_branch[AttributeType.to_status] = [1] * brnch_len
    generic_branch[AttributeType.r1] = list(branch_data["R"] * Z_BASE)
    generic_branch[AttributeType.x1] = list(branch_data["X"] * Z_BASE)
    generic_branch[AttributeType.g1] = [0.0] * brnch_len
    generic_branch[AttributeType.b1] = list(branch_data["B"] / Z_BASE)
    generic_branch[AttributeType.k] = list(branch_data["TF_ratio"])
    generic_branch[AttributeType.theta] = [0.0] * brnch_len

    generic_branch[AttributeType.k][generic_branch[AttributeType.k] == 0] = 1.0

    return generic_branch


def create_loads(bus_data: np.ndarray) -> np.ndarray:
    load = initialize_array(DatasetType.input, ComponentType.sym_load, 11)
    load[AttributeType.id] = [i + 201 for i in range(11)]
    load[AttributeType.node] = list(bus_data["Bus_Number"])
    load[AttributeType.status] = [1] * 11
    load[AttributeType.type] = [0] * 11
    load[AttributeType.p_specified] = list(bus_data["Load_mw"] * 1e6)
    load[AttributeType.q_specified] = list(bus_data["Load_mvar"] * 1e6)

    return load


def create_gens(bus_data: np.ndarray) -> np.ndarray:
    sym_gen = initialize_array(DatasetType.input, ComponentType.sym_gen, 4)
    sym_gen[AttributeType.id] = [i + 301 for i in range(4)]
    sym_gen[AttributeType.node] = list(bus_data["Bus_Number"])
    sym_gen[AttributeType.status] = [1] * 4
    sym_gen[AttributeType.type] = [0] * 4
    sym_gen[AttributeType.p_specified] = list(bus_data["Gen_mw"] * 1e6)
    sym_gen[AttributeType.q_specified] = list(bus_data["Gen_mvar"] * 1e6)

    return sym_gen


def create_voltage_regulator(bus_data: np.ndarray) -> np.ndarray:
    voltage_regulator = initialize_array(DatasetType.input, ComponentType.voltage_regulator, 4)
    voltage_regulator[AttributeType.id] = [401, 402, 403, 404]
    voltage_regulator[AttributeType.regulated_object] = [301, 302, 303, 304]
    voltage_regulator[AttributeType.status] = [1] * 4
    voltage_regulator[AttributeType.u_ref] = list(bus_data["V_ref"])
    voltage_regulator[AttributeType.q_min] = list(bus_data["V_Q_min"] * 1e6)
    voltage_regulator[AttributeType.q_max] = list(bus_data["V_Q_max"] * 1e6)

    return voltage_regulator


def create_shunt(bus_data: np.ndarray) -> np.ndarray:
    shunt = initialize_array(DatasetType.input, ComponentType.shunt, 1)
    shunt[AttributeType.id] = [601]
    shunt[AttributeType.node] = list(bus_data["Bus_Number"])
    shunt[AttributeType.status] = [1]
    shunt[AttributeType.g1] = [0]
    shunt[AttributeType.b1] = list(bus_data["Shunt_B"] / Z_BASE)

    return shunt


def create_source() -> np.ndarray:
    source = initialize_array(DatasetType.input, ComponentType.source, 1)
    source[AttributeType.id] = [701]
    source[AttributeType.node] = [1]
    source[AttributeType.status] = [1]
    source[AttributeType.u_ref] = [1.06]
    source[AttributeType.sk] = [1.0e50]
    return source


def load_14_bus_data(bus_data: np.ndarray, branch_data: np.ndarray) -> tuple[Dataset, Dataset]:

    input_data_components = {
        ComponentType.node: create_nodes(),
        ComponentType.line: create_lines(branch_data[branch_data["R"] != 0]),
        ComponentType.transformer: create_transformers(branch_data[[8, 9]]),
        ComponentType.three_winding_transformer: create_transformers_3w(branch_data[[7, 13, 14]]),
        ComponentType.sym_load: create_loads(bus_data[bus_data["Load_mw"] != 0]),
        ComponentType.sym_gen: create_gens(bus_data[(bus_data["Gen_mvar"] != 0) & (bus_data["Bus_Type"] != SLACK_BUS)]),
        ComponentType.voltage_regulator: create_voltage_regulator(
            bus_data[(bus_data["Gen_mvar"] != 0) & (bus_data["Bus_Type"] != SLACK_BUS)]
        ),
        ComponentType.shunt: create_shunt(bus_data[bus_data["Shunt_B"] != 0]),
        ComponentType.source: create_source(),
    }

    input_data_generic = {
        ComponentType.node: create_nodes(keep_node_7=True),
        ComponentType.generic_branch: create_generic_branch(branch_data),
        ComponentType.sym_load: create_loads(bus_data[bus_data["Load_mw"] != 0]),
        ComponentType.sym_gen: create_gens(bus_data[(bus_data["Gen_mvar"] != 0) & (bus_data["Bus_Type"] != SLACK_BUS)]),
        ComponentType.voltage_regulator: create_voltage_regulator(
            bus_data[(bus_data["Gen_mvar"] != 0) & (bus_data["Bus_Type"] != SLACK_BUS)]
        ),
        ComponentType.shunt: create_shunt(bus_data[bus_data["Shunt_B"] != 0]),
        ComponentType.source: create_source(),
    }

    return input_data_components, input_data_generic


def main() -> None:
    COMPONENTS_DIR.mkdir(parents=True, exist_ok=True)
    GENERIC_DIR.mkdir(parents=True, exist_ok=True)

    bus_data = np.genfromtxt(BUS_DATA_FILE, delimiter=",", names=True, dtype=None, encoding="utf-8")

    branch_data = np.genfromtxt(BRANCH_DATA_FILE, delimiter=",", names=True, dtype=None, encoding="utf-8")

    input_data_components, input_data_generic = load_14_bus_data(bus_data, branch_data)

    assert_valid_input_data(input_data=input_data_components, calculation_type=CalculationType.power_flow)

    json_serialize_to_file(
        file_path=COMPONENTS_DIR / "input.json", data=input_data_components, dataset_type=DatasetType.input
    )

    model = PowerGridModel(input_data=input_data_components, system_frequency=F_HZ)

    sym_output_components = model.calculate_power_flow(
        symmetric=True,
        error_tolerance=1e-8,
        max_iterations=200,
        calculation_method=CalculationMethod.newton_raphson,
    )

    json_serialize_to_file(
        file_path=COMPONENTS_DIR / "sym_output.json", data=sym_output_components, dataset_type=DatasetType.sym_output
    )

    assert_valid_input_data(input_data=input_data_generic, calculation_type=CalculationType.power_flow)

    json_serialize_to_file(
        file_path=GENERIC_DIR / "input.json", data=input_data_generic, dataset_type=DatasetType.input
    )

    model = PowerGridModel(input_data=input_data_generic, system_frequency=F_HZ)

    sym_output_generic = model.calculate_power_flow(
        symmetric=True,
        error_tolerance=1e-8,
        max_iterations=200,
        calculation_method=CalculationMethod.newton_raphson,
    )

    json_serialize_to_file(
        file_path=GENERIC_DIR / "sym_output.json", data=sym_output_generic, dataset_type=DatasetType.sym_output
    )

    u_pu_expected = bus_data["V_pu"]
    u_angle_expected = bus_data["Va_deg"]

    # Components
    u_pu_actual = sym_output_components[ComponentType.node][AttributeType.u_pu]
    u_angle_actual = np.rad2deg(sym_output_components[ComponentType.node][AttributeType.u_angle])

    u_mask = np.ones(14, dtype=bool)
    u_mask[6] = False
    diff_u_max = np.max(np.abs(u_pu_expected[u_mask] - u_pu_actual))
    diff_u_ang_max = np.max(np.abs(u_angle_expected[u_mask] - u_angle_actual))

    print(f"Maximum Diff (Components): u_pu: {diff_u_max:.4f}, u_angle: {diff_u_ang_max:.3f}")

    # Generic
    u_pu_actual = sym_output_generic[ComponentType.node][AttributeType.u_pu]
    u_angle_actual = np.rad2deg(sym_output_generic[ComponentType.node][AttributeType.u_angle])

    diff_u_max = np.max(np.abs(u_pu_expected - u_pu_actual))
    diff_u_ang_max = np.max(np.abs(u_angle_expected - u_angle_actual))

    print(f"Maximum Diff (Generic): u_pu: {diff_u_max:.4f}, u_angle: {diff_u_ang_max:.3f}")


if __name__ == "__main__":
    main()
