# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

from pathlib import Path

import numpy as np
from power_grid_model import (
    AttributeType,
    Branch3Side,
    BranchSide,
    ComponentType,
    DatasetType,
    LoadGenType,
    WindingType,
    initialize_array,
)
from power_grid_model.data_types import Dataset

S_BASE = 100_000_000.0  # 100 MVA

SLACK_BUS = 3

PV_BUS = 2

F_HZ = 60  # Hz

ZERO_LEG_UK = 1e-8

TRAFO_3W_2_LEG = 2

BUS_DTYPE = np.dtype(
    [
        ("Bus_Number", np.int64),
        ("Name", "U50"),
        ("Area", np.int64),
        ("Zone", np.int64),
        ("Bus_Type", np.int64),
        ("V_pu", np.float64),
        ("Va_deg", np.float64),
        ("Load_mw", np.float64),
        ("Load_mvar", np.float64),
        ("Gen_mw", np.float64),
        ("Gen_mvar", np.float64),
        ("Base_kv", np.float64),
        ("V_ref", np.float64),
        ("V_Q_max", np.float64),
        ("V_Q_min", np.float64),
        ("Shunt_G", np.float64),
        ("Shunt_B", np.float64),
        ("Remote_bus", np.int64),
    ]
)

BRANCH_DTYPE = np.dtype(
    [
        ("Tap_bus", np.int64),
        ("Z_bus", np.int64),
        ("Area", np.int64),
        ("Zone", np.int64),
        ("Circuit", np.int64),
        ("R", np.float64),
        ("X", np.float64),
        ("B", np.float64),
        ("Rate_1", np.float64),
        ("Rate_2", np.float64),
        ("Rate_3", np.float64),
        ("Cntrl_bus", np.int64),
        ("Side", np.int64),
        ("TF_ratio", np.float64),
        ("TF_shift", np.float64),
        ("Tap_phase_min", np.float64),
        ("Tap_phase_max", np.float64),
        ("Step", np.float64),
        ("V_p_q_min", np.float64),
        ("V_p_q_max", np.float64),
    ]
)


class IeeeCdfConverter:
    """Builds a Power Grid Model input dataset from IEEE CDF format."""

    def __init__(self, bus_data_file: Path, branch_data_file: Path):
        self.bus_data = np.genfromtxt(
            bus_data_file,
            delimiter=",",
            names=True,
            dtype=BUS_DTYPE,
            encoding="utf-8",
        )

        self.branch_data = np.genfromtxt(
            branch_data_file,
            delimiter=",",
            names=True,
            dtype=BRANCH_DTYPE,
            encoding="utf-8",
        )
        self.pgm_data: Dataset = {}

        self._next_id = int(self.bus_data["Bus_Number"].max()) + 1

    def set_bus_u(self, u: float) -> None:
        self.bus_data["Base_kv"] = u

    def create_nodes(self, exclude_buses: list[int] | None = None):
        """Add pgm nodes."""
        mask = ~np.isin(self.bus_data["Bus_Number"], exclude_buses if exclude_buses is not None else [])
        node_ids = self.bus_data["Bus_Number"][mask]

        node = initialize_array(DatasetType.input, ComponentType.node, len(node_ids))
        node[AttributeType.id] = node_ids
        node[AttributeType.u_rated] = self.bus_data["Base_kv"][mask] * 1e3

        self.pgm_data[ComponentType.node] = node

    def create_lines(self, line_indices: list[int]):
        """Create lines from the selected branch rows"""

        branches = self.branch_data[line_indices]
        len_lines = len(branches)

        line = initialize_array(DatasetType.input, ComponentType.line, len_lines)
        line[AttributeType.id] = self._generate_ids(len_lines)
        line[AttributeType.from_node] = branches["Tap_bus"]
        line[AttributeType.to_node] = branches["Z_bus"]
        line[AttributeType.from_status] = 1
        line[AttributeType.to_status] = 1
        u_base = self.bus_data["Base_kv"][line[AttributeType.from_node] - 1] * 1e3
        z_base = np.multiply(u_base, u_base) / S_BASE
        line[AttributeType.r1] = np.multiply(branches["R"], z_base)
        line[AttributeType.x1] = np.multiply(branches["X"], z_base)
        line[AttributeType.c1] = (np.divide(branches["B"], z_base)) / (2 * np.pi * F_HZ)
        line[AttributeType.tan1] = 0.0
        line[AttributeType.i_n] = np.nan

        self.pgm_data[ComponentType.line] = line

    def create_transformers(self, transformer_indices: list[int]):
        """Create two-winding transformers from the selected branch rows"""

        branches = self.branch_data[transformer_indices]
        len_trafos = len(branches)

        uk_gt_1_mask = branches["X"] >= 1.0
        trafo_s = np.ones(len_trafos) * S_BASE
        trafo_s[uk_gt_1_mask] = 40_000_000  # 40 MVA
        branches["X"][uk_gt_1_mask] = np.multiply(branches["X"][uk_gt_1_mask], trafo_s[uk_gt_1_mask]) / S_BASE

        from_bus = branches["Tap_bus"]
        to_bus = branches["Z_bus"]

        ratio = np.where(branches["TF_ratio"] == 0, 1.0, branches["TF_ratio"])
        u1 = self.bus_data["Base_kv"][from_bus - 1] * 1e3
        u2 = self.bus_data["Base_kv"][to_bus - 1] * 1e3
        tap_pos = np.sign(ratio - 1.0).astype(np.int8)

        transformer = initialize_array(DatasetType.input, ComponentType.transformer, len_trafos)
        transformer[AttributeType.id] = self._generate_ids(len_trafos)
        transformer[AttributeType.from_node] = from_bus
        transformer[AttributeType.to_node] = to_bus
        transformer[AttributeType.from_status] = 1
        transformer[AttributeType.to_status] = 1
        transformer[AttributeType.u1] = u1
        transformer[AttributeType.u2] = u2
        transformer[AttributeType.sn] = trafo_s
        transformer[AttributeType.uk] = branches["X"]
        transformer[AttributeType.pk] = branches["R"] * S_BASE
        transformer[AttributeType.i0] = 0.0
        transformer[AttributeType.p0] = 0.0
        transformer[AttributeType.winding_from] = WindingType.wye_n
        transformer[AttributeType.winding_to] = WindingType.wye_n
        transformer[AttributeType.clock] = 0
        transformer[AttributeType.tap_side] = BranchSide.from_side
        transformer[AttributeType.tap_pos] = tap_pos
        transformer[AttributeType.tap_min] = np.minimum(tap_pos, 0)
        transformer[AttributeType.tap_max] = np.maximum(tap_pos, 0)
        transformer[AttributeType.tap_size] = u1 * np.abs(1.0 - ratio)

        self.pgm_data[ComponentType.transformer] = transformer

    def create_transformers_3w(self, groups: list[list[int]], zero_leg_uk: float = ZERO_LEG_UK):
        """Create three-winding transformers.

        Each group holds the positional branch rows of one transformer:
        - 3 branches meeting at a virtual star bus (which must NOT be a node), or
        - 2 branches meeting at a real bus (which is then winding side, with a ~zero-impedance leg).
        """
        trafo_len = len(groups)
        buses = np.zeros((trafo_len, 3), dtype=np.int64)  # winding 1..3 bus numbers
        z_leg = np.zeros((trafo_len, 3), dtype=complex)  # per-unit leg impedances
        ratio = np.ones(trafo_len)  # tap ratio on winding 1

        for k, group in enumerate(groups):
            rows = self.branch_data[list(group)]

            common = set.intersection(*({int(f), int(t)} for f, t in zip(rows["Tap_bus"], rows["Z_bus"])))
            star = common.pop()

            legs = []  # (bus, impedance, tap ratio)
            for f, t, r, x, tap in zip(rows["Tap_bus"], rows["Z_bus"], rows["R"], rows["X"], rows["TF_ratio"]):
                other = int(t) if int(f) == star else int(f)
                legs.append((other, complex(r, x), tap if tap != 0 else 1.0))

            if len(rows) == TRAFO_3W_2_LEG:
                legs.append((star, complex(0.0, zero_leg_uk), 1.0))  # the omitted leg

            legs.sort(key=lambda leg: leg[2] == 1.0)  # tapped winding first (stable sort)

            buses[k] = [leg[0] for leg in legs]
            z_leg[k] = [leg[1] for leg in legs]
            ratio[k] = legs[0][2]

        z12 = z_leg[:, 0] + z_leg[:, 1]
        z13 = z_leg[:, 0] + z_leg[:, 2]
        z23 = z_leg[:, 1] + z_leg[:, 2]

        kv_of = dict(zip(self.bus_data["Bus_Number"], self.bus_data["Base_kv"]))
        u = [np.array([kv_of[b] for b in buses[:, i]]) * 1e3 for i in range(3)]
        tap_pos = np.sign(ratio - 1.0).astype(np.int8)

        transformer = initialize_array(DatasetType.input, ComponentType.three_winding_transformer, trafo_len)
        transformer[AttributeType.id] = self._generate_ids(trafo_len)
        for i in range(3):
            transformer[f"node_{i + 1}"] = buses[:, i]
            transformer[f"status_{i + 1}"] = 1
            transformer[f"u{i + 1}"] = u[i]
            transformer[f"sn_{i + 1}"] = S_BASE
            transformer[f"winding_{i + 1}"] = WindingType.wye_n
        transformer[AttributeType.uk_12] = np.abs(z12)
        transformer[AttributeType.uk_13] = np.abs(z13)
        transformer[AttributeType.uk_23] = np.abs(z23)
        transformer[AttributeType.pk_12] = z12.real * S_BASE
        transformer[AttributeType.pk_13] = z13.real * S_BASE
        transformer[AttributeType.pk_23] = z23.real * S_BASE
        transformer[AttributeType.i0] = 0.0
        transformer[AttributeType.p0] = 0.0
        transformer[AttributeType.clock_12] = 0
        transformer[AttributeType.clock_13] = 0
        transformer[AttributeType.tap_side] = Branch3Side.side_1
        transformer[AttributeType.tap_nom] = 0
        transformer[AttributeType.tap_pos] = tap_pos
        transformer[AttributeType.tap_min] = np.minimum(tap_pos, 0)
        transformer[AttributeType.tap_max] = np.maximum(tap_pos, 0)
        transformer[AttributeType.tap_size] = u[0] * np.abs(1.0 - ratio)

        self.pgm_data[ComponentType.three_winding_transformer] = transformer

    def create_loads(self):
        """Create one constant-power load per bus that has non-zero active or reactive load."""

        buses = self.bus_data[(self.bus_data["Load_mw"] != 0) | (self.bus_data["Load_mvar"] != 0)]
        len_load = len(buses)

        load = initialize_array(DatasetType.input, ComponentType.sym_load, len_load)
        load[AttributeType.id] = self._generate_ids(len_load)
        load[AttributeType.node] = buses["Bus_Number"]
        load[AttributeType.status] = 1
        load[AttributeType.type] = LoadGenType.const_power
        load[AttributeType.p_specified] = buses["Load_mw"] * 1e6
        load[AttributeType.q_specified] = buses["Load_mvar"] * 1e6

        self.pgm_data[ComponentType.sym_load] = load

    def create_gens(self):
        """Create one constant-power gen per bus that has non-zero active or reactive generator power."""

        sym_gens = self.bus_data[
            ((self.bus_data["Gen_mw"] != 0) | (self.bus_data["Gen_mvar"] != 0) | (self.bus_data["Bus_Type"] == PV_BUS))
            & (self.bus_data["Bus_Type"] != SLACK_BUS)
        ]
        len_gens = len(sym_gens)

        sym_gen = initialize_array(DatasetType.input, ComponentType.sym_gen, len_gens)
        sym_gen[AttributeType.id] = self._generate_ids(len_gens)
        sym_gen[AttributeType.node] = sym_gens["Bus_Number"]
        sym_gen[AttributeType.status] = 1
        sym_gen[AttributeType.type] = LoadGenType.const_power
        sym_gen[AttributeType.p_specified] = sym_gens["Gen_mw"] * 1e6
        sym_gen[AttributeType.q_specified] = sym_gens["Gen_mvar"] * 1e6

        self.pgm_data[ComponentType.sym_gen] = sym_gen

        voltage_regulator = initialize_array(DatasetType.input, ComponentType.voltage_regulator, len_gens)
        voltage_regulator[AttributeType.id] = self._generate_ids(len_gens)
        voltage_regulator[AttributeType.regulated_object] = sym_gen[AttributeType.id]
        voltage_regulator[AttributeType.status] = 1
        voltage_regulator[AttributeType.u_ref] = sym_gens["V_ref"]
        voltage_regulator[AttributeType.q_min] = sym_gens["V_Q_min"] * 1e6
        voltage_regulator[AttributeType.q_max] = sym_gens["V_Q_max"] * 1e6

        self.pgm_data[ComponentType.voltage_regulator] = voltage_regulator

    def create_shunt(self):
        """Create shunts"""

        shunts = self.bus_data[(self.bus_data["Shunt_B"] != 0)]
        len_shunts = len(shunts)

        shunt = initialize_array(DatasetType.input, ComponentType.shunt, len_shunts)
        shunt[AttributeType.id] = self._generate_ids(len_shunts)
        shunt[AttributeType.node] = shunts["Bus_Number"]
        shunt[AttributeType.status] = 1
        shunt[AttributeType.g1] = 0.0
        u_base = self.bus_data["Base_kv"][shunt[AttributeType.node] - 1] * 1e3
        z_base = np.multiply(u_base, u_base) / S_BASE
        shunt[AttributeType.b1] = np.divide(shunts["Shunt_B"], z_base)

        self.pgm_data[ComponentType.shunt] = shunt

    def create_source(self):
        """Create source"""

        sources = self.bus_data[self.bus_data["Bus_Type"] == SLACK_BUS]

        source = initialize_array(DatasetType.input, ComponentType.source, 1)
        source[AttributeType.id] = self._generate_ids(1)
        source[AttributeType.node] = sources["Bus_Number"][0]
        source[AttributeType.status] = 1
        source[AttributeType.u_ref] = sources["V_pu"][0]
        source[AttributeType.u_ref_angle] = np.deg2rad(sources["Va_deg"][0])
        source[AttributeType.sk] = 1.0e50

        self.pgm_data[ComponentType.source] = source

    def create_generic_branch(self):
        """Convert every branch to a generic branch."""
        branches = self.branch_data
        len_branches = len(branches)

        kv_of = dict(zip(self.bus_data["Bus_Number"], self.bus_data["Base_kv"]))
        u_to = np.array([kv_of[b] for b in branches["Z_bus"]]) * 1e3
        z_base = u_to**2 / S_BASE  # PGM refers generic-branch parameters to the to-side

        generic_branch = initialize_array(DatasetType.input, ComponentType.generic_branch, len_branches)
        generic_branch[AttributeType.id] = self._generate_ids(len_branches)
        generic_branch[AttributeType.from_node] = branches["Tap_bus"]
        generic_branch[AttributeType.to_node] = branches["Z_bus"]
        generic_branch[AttributeType.from_status] = 1
        generic_branch[AttributeType.to_status] = 1
        generic_branch[AttributeType.r1] = branches["R"] * z_base
        generic_branch[AttributeType.x1] = branches["X"] * z_base
        generic_branch[AttributeType.g1] = 0.0
        generic_branch[AttributeType.b1] = branches["B"] / z_base
        generic_branch[AttributeType.k] = np.where(branches["TF_ratio"] == 0, 1.0, branches["TF_ratio"])
        generic_branch[AttributeType.theta] = 0.0

        self.pgm_data[ComponentType.generic_branch] = generic_branch

    def _generate_ids(self, count: int) -> np.ndarray:
        """Return `count` unique IDs and advance the counter."""
        ids = np.arange(self._next_id, self._next_id + count, dtype=np.int32)
        self._next_id += count
        return ids
