<!--
SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>

SPDX-License-Identifier: MPL-2.0
-->

# Networks

The `networks` module provides access to pre-built, standardized test networks from public power system benchmarks (such as IEEE test feeders) in `power-grid-model` format. These pre-built networks can be loaded as `Dataset`.

---

## Available Networks

Following pre-built test/ standard networks are available for loading:

- **IEEE 4-Node Test Feeder:** Refer to the [IEEE PES Test Feeders](https://cmte.ieee.org/pes-testfeeders/)
- **IEEE 14-Bus Network:** Public IEEE 14-Bus test system
- **IEEE 30-Bus Network:** Public IEEE 30-Bus test system
- **IEEE 57-Bus Network:** Public IEEE 57-Bus test system
- **IEEE 118-Bus Network:** Public IEEE 118-Bus test system

---

## Example Usage

```python
from power_grid_model import CalculationMethod, PowerGridModel
from power_grid_model_io.networks import Ieee4NodeVariant, ieee_four_node

# Load network input data for a target variant
input_data = ieee_four_node(variant=Ieee4NodeVariant.step_down_dyn_balanced_loading)

model = PowerGridModel(input_data)

asym_output = model.calculate_power_flow(symmetric=False, calculation_method=CalculationMethod.newton_raphson)
```
