# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import sys
from pathlib import Path

import numpy as np
from power_grid_model import (
    AttributeType,
    CalculationInitialization,
    CalculationMethod,
    CalculationType,
    ComponentType,
    DatasetType,
    PowerGridModel,
)
from power_grid_model.utils import json_serialize_to_file
from power_grid_model.validation import assert_valid_input_data

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.network_data_generation.ieee_cdf_converter import IeeeCdfConverter

root = Path(__file__).parent.parent.parent.parent
DATA_DIR = root / "src" / "power_grid_model_io" / "networks" / "_data" / "ieee" / "ieee_118_bus"
COMPONENTS_DIR = DATA_DIR / "individual_components"
GENERIC_DIR = DATA_DIR / "generic_branch"

curr_directory = Path(__file__).parent

BUS_DATA_FILE = curr_directory / "ieee_118_bus_bus_data.csv"
BRANCH_DATA_FILE = curr_directory / "ieee_118_bus_branch_data.csv"

U_NOM = 100.0  # 100 kV

F_HZ = 60  # Hz


def convert_118_bus_data() -> None:

    component_variant_converter = IeeeCdfConverter(BUS_DATA_FILE, BRANCH_DATA_FILE)
    branch_data = component_variant_converter.branch_data
    component_variant_converter.set_bus_u(U_NOM)

    component_variant_converter.create_nodes()
    component_variant_converter.create_lines(line_indices=list(np.flatnonzero(branch_data["R"] != 0)))
    component_variant_converter.create_transformers(transformer_indices=[7, 31, 35, 50, 92, 94, 101, 106, 126])
    component_variant_converter.create_loads()
    component_variant_converter.create_gens()
    (component_variant_converter.create_shunt(),)
    (component_variant_converter.create_source(),)
    input_data_components = component_variant_converter.pgm_data
    # Does not converge with q-limits active
    input_data_components[ComponentType.voltage_regulator][AttributeType.q_min] = np.nan
    input_data_components[ComponentType.voltage_regulator][AttributeType.q_max] = np.nan

    generic_variant_converter = IeeeCdfConverter(BUS_DATA_FILE, BRANCH_DATA_FILE)
    generic_variant_converter.set_bus_u(U_NOM)

    generic_variant_converter.create_nodes()
    generic_variant_converter.create_generic_branch()
    generic_variant_converter.create_loads()
    generic_variant_converter.create_gens()
    generic_variant_converter.create_shunt()
    generic_variant_converter.create_source()
    input_data_generic = generic_variant_converter.pgm_data
    # Does not converge with q-limits active
    input_data_generic[ComponentType.voltage_regulator][AttributeType.q_min] = np.nan
    input_data_generic[ComponentType.voltage_regulator][AttributeType.q_max] = np.nan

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
        calculation_initialization=CalculationInitialization.flat,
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

    u_pu_expected = generic_variant_converter.bus_data["V_pu"]
    u_angle_expected = generic_variant_converter.bus_data["Va_deg"]

    # Components
    u_pu_actual = sym_output_components[ComponentType.node][AttributeType.u_pu]
    u_angle_actual = np.rad2deg(sym_output_components[ComponentType.node][AttributeType.u_angle])

    diff_u_max = np.max(np.abs(u_pu_expected - u_pu_actual))
    diff_u_ang_max = np.max(np.abs(u_angle_expected - u_angle_actual))

    print(f"Maximum Diff (Components): u_pu: {diff_u_max:.4f}, u_angle: {diff_u_ang_max:.3f}")

    # Generic
    u_pu_actual = sym_output_generic[ComponentType.node][AttributeType.u_pu]
    u_angle_actual = np.rad2deg(sym_output_generic[ComponentType.node][AttributeType.u_angle])

    diff_u_max = np.max(np.abs(u_pu_expected - u_pu_actual))
    diff_u_ang_max = np.max(np.abs(u_angle_expected - u_angle_actual))

    print(f"Maximum Diff (Generic): u_pu: {diff_u_max:.4f}, u_angle: {diff_u_ang_max:.3f}")


if __name__ == "__main__":
    COMPONENTS_DIR.mkdir(parents=True, exist_ok=True)
    GENERIC_DIR.mkdir(parents=True, exist_ok=True)

    convert_118_bus_data()
