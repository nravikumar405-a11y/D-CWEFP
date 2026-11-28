"""
Unit tests for physics engines: RO transport, renewables, storage, and economics.
"""

import unittest
import numpy as np
from dcwefp.physics.ro_model import ReverseOsmosisPhysicsModel
from dcwefp.physics.renewable_models import RenewableEnergySystem
from dcwefp.physics.storage_models import BatteryStorageSystem, WaterStorageTank
from dcwefp.physics.economic_model import TechnoEconomicEvaluator

class TestPhysicsEngines(unittest.TestCase):
    def test_ro_physics_simulation(self):
        model = ReverseOsmosisPhysicsModel()
        res = model.simulate(
            delta_P_bar=60.0,
            Q_feed_m3_h=80.0,
            salinity_ppt=35.0,
            temp_c=28.0,
            fouling_factor=1.0
        )
        self.assertGreater(res["Q_permeate_m3_h"], 10.0)
        self.assertTrue(0.20 <= res["recovery_ratio"] <= 0.55)
        self.assertTrue(2.0 <= res["SEC_kwh_m3"] <= 5.5)
        self.assertLess(res["permeate_tds_ppm"], 500.0)
        self.assertGreater(res["power_net_kw"], 0.0)

    def test_renewable_models(self):
        sys = RenewableEnergySystem()
        # Solar PV
        pv_power = sys.calculate_pv_power(solar_irradiance_kw_m2=0.9, ambient_temp_c=30.0)
        self.assertGreater(pv_power, 500.0)
        
        # Wind Turbine
        wind_calm = sys.calculate_wind_power(2.0)
        wind_rated = sys.calculate_wind_power(12.0)
        wind_storm = sys.calculate_wind_power(26.0)
        
        self.assertEqual(wind_calm, 0.0)
        self.assertGreater(wind_rated, 700.0)
        self.assertEqual(wind_storm, 0.0)

    def test_storage_systems(self):
        battery = BatteryStorageSystem()
        res_charge = battery.step(power_demand_kw=500.0, dt_hours=1.0)
        self.assertGreater(res_charge["battery_soc"], 0.65)
        
        res_disch = battery.step(power_demand_kw=-800.0, dt_hours=1.0)
        self.assertLess(res_disch["battery_soc"], res_charge["battery_soc"])
        
        tank = WaterStorageTank()
        res_tank = tank.step(production_m3=100.0, demand_m3=80.0, dt_hours=1.0)
        self.assertEqual(res_tank["water_deficit_m3"], 0.0)
        self.assertGreater(res_tank["storage_volume_m3"], tank.capacity_m3 * 0.60)

    def test_economic_model(self):
        econ = TechnoEconomicEvaluator()
        opex = econ.calculate_operating_cost(grid_energy_import_kwh=100.0, water_produced_m3=50.0)
        self.assertGreater(opex["total_opex_usd"], 0.0)
        
        lcow = econ.calculate_lcow(total_annual_opex_usd=100000.0, total_annual_water_m3=500000.0)
        self.assertTrue(0.40 <= lcow <= 2.00)

if __name__ == "__main__":
    unittest.main()
