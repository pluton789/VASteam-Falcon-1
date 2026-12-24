"""Автономные проверки без запуска KSP. python test_flight.py"""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent / 'ksp'))
import model
from compare import interpolate, transverse
import falcon1_autopilot_experimental as pilot


class FlightTests(unittest.TestCase):
    def test_normal(self):
        flight, phases = model.run()
        self.assertAlmostEqual(phases.iloc[-2].periapsis_m, 145000, places=2)
        self.assertAlmostEqual(phases.iloc[-2].time_s, 2466.887, delta=.1)
        self.assertGreater(flight.time_s.max(),2511.982)
        self.assertGreater(flight.fuel_kg.min(), 0)
        t = phases.time_s.iloc[0]
        np.testing.assert_allclose(interpolate(flight,[t-1e-6,t],'mass_kg'),
                                   [6046.09668,3466.09668],atol=.001)

    def test_unreachable(self):
        with self.assertRaisesRegex(RuntimeError,'событие не достигнуто'):
            model.run(fair_height=1e8)

    def test_no_fuel(self):
        with self.assertRaisesRegex(RuntimeError,'топливо'):
            model.run(upper_fuel=0)

    def test_empty_tank_during_ascent(self):
        with self.assertRaisesRegex(RuntimeError,'топливо'):
            model.run(upper_fuel=20)

    def test_impact(self):
        with patch.dict(model.T_VAC,{1:0}), patch.dict(model.T_SL,{1:0}):
            with self.assertRaisesRegex(RuntimeError,'поверхност'):
                model.run()

    def test_duplicate_met(self):
        m=pd.DataFrame({'time_s':[0,1,1,2], 'mass':[5,4,2,1], 'phase':list('aabb')})
        np.testing.assert_allclose(interpolate(m,[.5,1,1,1.5],'mass'),[4.5,2,2,1.5])
        with self.assertRaises(ValueError):
            interpolate(m,[3],'mass')

    def test_invalid_speed(self):
        with self.assertRaises(ValueError):
            transverse(1.,2.)

    def test_frozen_ut(self):
        with patch.object(pilot.time, 'monotonic',return_value=0):
            timer=pilot.Deadline(10,100)
        with patch.object(pilot.time, 'monotonic',return_value=11):
            with self.assertRaisesRegex(RuntimeError,'остановилось'):
                timer.check(10)

    def test_stage(self):
        ctrl=SimpleNamespace(current_stage=3)
        pilot.check_stage(ctrl,2)
        with self.assertRaises(RuntimeError):
            pilot.check_stage(ctrl,1)

    def test_orbit(self):
        pilot.check_orbit(145236,150444,145000)
        for pe,ap in [(144600,150000),(145000,152000),(float('nan'),150000)]:
            with self.assertRaises(RuntimeError):
                pilot.check_orbit(pe,ap,145000)

    def test_telemetry_failure(self):
        rec = pilot.Telemetry('unused')
        rec.error=OSError('Ошибка записи')
        with self.assertRaises(RuntimeError):
            rec.check()

if __name__ == '__main__':
    unittest.main(verbosity=2)
