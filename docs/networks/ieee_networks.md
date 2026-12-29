<!--
SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>

SPDX-License-Identifier: MPL-2.0
-->

# IEEE Networks

## IEEE PES Test Feeders

### IEEE 4-Node Networks

The IEEE 4-Node Test Feeder provides a simple system for testing three-phase two-winding transformer connections. The network consists of 4 nodes, 2 line segments and a three-phase transformer bank connected between the two segments.
The variants of this network comprise transformer step-up/ step-down configuration, balanced/ un-balanced loading and transformer winding connections/ vector groups.
Following transformer connection variant are available in step-up and step-down configuration, balanced and unbalanced loading.

- Grounded Wye - Grounded Wye
- Grounded Wye - Delta
- Ungrounded Wye - Delta
- Delta - Grounded Wye
- Delta - Delta

```{note}
Open Winding transformers are currently not supported by `power-grid-model`, therefore, these variants are currently not available for loading.
```

All available variants are included in the `Ieee4NodeVariant` enum. See [API Documentation](../power_grid_model_io) for more details.

```{warning}
As `power-grid-model` does not directly support delta-connected load, an additional ideal `dy` transformer is added to model the delta-connected loads. Accordingly, the additional `node` with id 10 and `transformer` with id 11, included in `ynd`, `yd`, `dd` transformers are virtual node and transformer, and are not relevant in the context of original IEEE 4-Node Networks.
```

#### Data Source

The network data, wire data and standard results are all obtained from the publicly available datasets of IEEE at [IEEE PES Test Feeders](https://cmte.ieee.org/pes-testfeeders/).
The converted network models are loaded to `power-grid-model` and power flow results are validated against the results published by the IEEE.

## IEEE 14-Bus Test System

The source data is the IEEE 14-bus test case from the University of Washington Power Systems Test Case Archive, distributed in IEEE Common Data Format (CDF).

The original data in IEEE CDF is available at [IEEE 14-Bus Test System](https://labs.ece.uw.edu/pstca/pf14/ieee14cdf.txt).
The diagram of the IEEE 14-bus test system is available at [IEEE 14-Bus diagram](https://labs.ece.uw.edu/pstca/pf14/pg_tca14fig.htm). The source data in CDF does not provide physical nominal bus voltages (`BASE_KV` is zero). A common nominal voltage of 100 kV is therefore used for all PGM nodes. This does not change the per-unit power-flow solution when all per-unit network quantities are converted consistently.

The IEEE 14-Bus Test system is created in two variants:

- `individual_components`: Utilizes `power-grid-model` components `line`, `transformer` and `three_widning_transforemr`.
- `generic_branch`: Utilizes `power-grid-model` `generic_branch` instead of specific components.

```{note}
The `individual_components` variant is based on a system frequency of 60 Hz.
```

```{note}
In the `individual_components` variant, virtual bus 7 and its three incident branches are represented by a `three_winding_transformer` between buses 4, 8, and 9, so the returned dataset contains 13 nodes and no bus-7 voltage. The `generic_branch` variant retains all 14 buses.
```

## IEEE 30-Bus Test System

The source data is the IEEE 30-bus test case from the University of Washington Power Systems Test Case Archive, distributed in IEEE Common Data Format (CDF).

The original data in IEEE CDF is available at [IEEE 30-Bus Test System](https://labs.ece.uw.edu/pstca/pf30/ieee30cdf.txt).
The diagram of the IEEE 30-bus test system is available at [IEEE 30-Bus diagram](https://labs.ece.uw.edu/pstca/pf30/pg_tca30fig.htm).

The IEEE 30-Bus Test system is created in two variants:

- `individual_components`: Utilizes `power-grid-model` components `line`, `transformer` and `three_widning_transforemr`.
- `generic_branch`: Utilizes `power-grid-model` `generic_branch` instead of specific components.

```{note}
The `individual_components` variant is based on a system frequency of 60 Hz.
```

```{note}
In the `individual_components` variant models the three-winding transformers identified in the system diagram as `three_winding_transformer`. Accordingly, virtual bus 9 of ROANOKE is not included in the returned dataset. For 3-w transformer at HANCOCK, the given dataset already excludes the virtual bus, as the virtual impedance between bus 12 and the start point is negligible.

The `generic_branch` variant retains all 30 buses.
```

## IEEE 57-Bus Test System

The source data is the IEEE 57-bus test case from the University of Washington Power Systems Test Case Archive, distributed in IEEE Common Data Format (CDF).

The original data in IEEE CDF is available at [IEEE 57-Bus Test System](https://labs.ece.uw.edu/pstca/pf57/ieee57cdf.txt).
The diagram of the IEEE 57-bus test system is available at [IEEE 57-Bus diagram](https://labs.ece.uw.edu/pstca/pf57/pg_tca57fig.htm).

The IEEE 57-Bus Test system is created in two variants:

- `individual_components`: Utilizes `power-grid-model` components `line`, `transformer` and `three_widning_transforemr`.
- `generic_branch`: Utilizes `power-grid-model` `generic_branch` instead of specific components.

```{note}
The `individual_components` variant is based on a system frequency of 60 Hz.
```

```{note}
In the `individual_components` variant models the three-winding transformers identified in the system diagram as `three_winding_transformer`. For 3-w transformer at Tazewell, the given dataset already includes the virtual bus, as the virtual impedance between bus 12 and the start point is negligible.
```

## IEEE 118-Bus Test System

The source data is the IEEE 118-bus test case from the University of Washington Power Systems Test Case Archive, distributed in IEEE Common Data Format (CDF).

The original data in IEEE CDF is available at [IEEE 118-Bus Test System](https://labs.ece.uw.edu/pstca/pf118/ieee118cdf.txt).
The diagram of the IEEE 118-bus test system is available at [IEEE 118-Bus diagram](https://labs.ece.uw.edu/pstca/pf118/pg_tca118fig.htm).

The IEEE 118-Bus Test system is created in two variants

- `individual_components`: Utilizes `power-grid-model` components `line`, `transformer` and `three_widning_transforemr`.
- `generic_branch`: Utilizes `power-grid-model` `generic_branch` instead of specific components.

```{note}
The `individual_components` variant is based on a system frequency of 60 Hz.
```
