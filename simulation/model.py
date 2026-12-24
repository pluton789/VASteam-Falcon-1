"""Плоская модель полёта VASteam Falcon 1 в KSP.
Параметры аппарата и Кербина взяты из JSON. Начальная высота и масса
оболочки обтекателя определены по телеметрии от 9 декабря 2026 года.
"""
from pathlib import Path
import argparse
import re
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
OUT = Path(__file__).resolve().parent
STAMP = '20261209_183913'


def load(stamp=STAMP):
    """Параметры выбранного полёта той же конструкции VASteam."""
    global R, MU, M0, DROP, M1, M2, MF, EN, T_VAC, ISP, T_SL, FLOW
    if not re.fullmatch(r'[0-9]{8}_[0-9]{6}', stamp):
        raise ValueError('Ожидается метка ГГГГММДД_ЧЧММСС')
    P = json.loads((OUT / f'rocket_params_{stamp}.json').read_text(encoding='utf-8'))
    if P['body']['name'] != 'Kerbin' or len(P['parts']) != 16:
        raise ValueError('Нужна исходная конструкция VASteam на Кербине')
    R = P['body']['equatorial_radius_m']
    MU = P['body']['mu']
    M0 = P['mass_total_kg']
    DROP = sum((p['dry_mass_kg'] for p in P['parts'] if p['decouple_stage'] == 2))
    M1 = M0 - 8000.0
    M2 = M1 - DROP
    MF = M2 - 2000.0
    EN = {1: next((e for e in P['engines'] if e['stage'] == 3)), 2: next((e for e in P['engines'] if e['stage'] == 1))}
    T_VAC = {i: e['max_vacuum_thrust_N'] for i, e in EN.items()}
    ISP = {i: e['isp_vacuum_s'] for i, e in EN.items()}
    T_SL = {i: T_VAC[i] * e['isp_sea_level_s'] / ISP[i] for i, e in EN.items()}
    FLOW = {i: T_VAC[i] / (G0 * ISP[i]) for i in EN}
    if abs(M0 - P['mass_dry_kg'] - 10000) > 0.1:
        raise ValueError('Проверьте начальную заправку')

G0 = 9.80665
OMEGA = 2 * np.pi / 21549.425
H = 5600.0
RHO0 = 1.225
CDA = 0.25
FAIR = 141.1
if (OUT / f'rocket_params_{STAMP}.json').exists():
    load()


def orbit(z):
    """Возвращает высоты Ap и Pe, эксцентриситет и большую полуось."""
    p = z[:2]
    v = z[2:4]
    r = np.linalg.norm(p)
    vv = v @ v
    e = np.linalg.norm(((vv - MU / r) * p - p @ v * v) / MU)
    a = 1 / (2 / r - vv / MU)
    return (a * (1 + e) - R if a > 0 else np.inf, a * (1 - e) - R, e, a)


def local(z):
    """Локальный базис и скорость относительно атмосферы."""
    p = z[:2]
    r = np.linalg.norm(p)
    er = p / r
    et = np.array([-er[1], er[0]])
    w = z[2:4] - OMEGA * r * et
    return (r, er, et, w)

def guidance(z):
    r, er, et, w = local(z)
    h = r - R
    if h < 50000:
        return 90 * (1 - np.clip((h - 250) / (50000 - 250), 0, 1) ** 0.6)
    return np.rad2deg(np.arctan2(w @ er, w @ et))

def prograde(z):
    r, er, et, w = local(z)
    v = z[2:4]
    return np.rad2deg(np.arctan2(v @ er, v @ et))

def rhs(stage, throttle, pitch):

    def f(t, z):
        r, er, et, w = local(z)
        h = r - R
        factor = np.exp(-max(h, 0) / H) if h < 70000 else 0.0
        drag = -0.5 * RHO0 * factor * CDA * np.linalg.norm(w) * w
        u = throttle(t, z)
        ang = np.deg2rad(pitch(t, z))
        T = u * (T_VAC[stage] - (T_VAC[stage] - T_SL[stage]) * factor)
        direction = np.sin(ang) * er + np.cos(ang) * et
        gravity = -MU * z[:2] / r ** 3
        acc = gravity + (T * direction + drag) / z[4]
        return np.r_[z[2:4], acc, -u * FLOW[stage]]
    return f


def ev(fn, direction=0):
    """Останавливает интегрирование при пересечении заданной границы."""
    fn.terminal = True
    fn.direction = direction
    return fn


def guard(sol, name, event, stop, tolerance=1e-4):
    if not sol.success:
        raise RuntimeError(sol.message)
    if len(sol.t_events[0]):
        raise RuntimeError(name + ': пересечение поверхности')
    if len(sol.t_events[1]):
        raise RuntimeError(name + ': топливо исчерпано')
    if event is not None:
        if sol.status != 1 or not len(sol.t_events[2]):
            raise RuntimeError(name + ': событие не достигнуто')
        residual = event(sol.t[-1], sol.y[:, -1])
        if not np.isfinite(residual) or abs(residual) > tolerance:
            raise RuntimeError(name + ': неверная граница')
    elif abs(sol.t[-1] - stop) > 1e-6:
        raise RuntimeError(name + ': участок прерван')


def run(max_step=1.0, coast=50.0, fair_height=60000, upper_fuel=2000.0):
    """Интегрирует участки полёта и сохраняет состояния на их границах."""
    if not 0 <= upper_fuel <= 2000 or coast <= 0:
        raise ValueError('Неверные параметры полёта')
    z = np.array([R + 78.83, 0.0, 0.0, OMEGA * (R + 78.83), M0 - (2000 - upper_fuel)])
    t = 0.0
    rows = []
    marks = []
    fair = False

    def seg(name, stage, u, pitch, duration, event=None):
        nonlocal t, z
        dry = MF - (FAIR if fair else 0)
        limit = (M1 - 2000 + upper_fuel) if stage == 1 else dry
        if stage == 2 and z[4] <= limit + 1e-7:
            raise RuntimeError(name + ': топливо исчерпано')
        if np.linalg.norm(z[:2]) <= R:
            raise RuntimeError(name + ': пересечение поверхности')
        ground = ev(lambda t, y: np.linalg.norm(y[:2]) - R, -1)
        # На первой ступени штатная отсечка совпадает с выработкой.
        reserve = ev(lambda t, y: y[4] - limit + (1e-7 if stage == 1 else 0), -1)
        events = [ground, reserve]
        if event is not None:
            events.append(event)
        stop = t + duration
        sol = solve_ivp(rhs(stage, u, pitch), (t, stop), z,
                        events=events, rtol=1e-8, atol=1e-7,
                        max_step=max_step, dense_output=True)
        guard(sol, name, event, stop)
        times = np.r_[np.arange(t, sol.t[-1], 1.0), sol.t[-1]]
        for tt, zz in zip(times, sol.sol(times).T):
            r, er, et, w = local(zz)
            ap, pe, *_ = orbit(zz)
            fuel = zz[4] - (M1 - 2000 if stage == 1 else MF - (FAIR if fair else 0))
            rows.append([tt, r - R, np.linalg.norm(zz[2:4]), zz[2:4] @ er, zz[2:4] @ et, zz[4], fuel, ap, pe, name])
        t = sol.t[-1]
        z = sol.y[:, -1]
        marks.append([name, t, *orbit(z)[:2], z[4]])
        if np.linalg.norm(z[:2]) - R < 0:
            raise RuntimeError('Модель столкнулась с поверхностью')
        return sol
    one = lambda t, z: 1.0
    zero = lambda t, z: 0.0
    g = lambda t, z: guidance(z)
    pg = lambda t, z: prograde(z)
    seg('MECO', 1, one, g, 8000 / FLOW[1])
    z[4] -= DROP
    seg('Разделение', 2, zero, g, 1.0)

    def thr(t, z):
        a = np.clip((150000 - orbit(z)[0]) / 4000, 0, 1)
        return a if a > 0.02 else 0.0

    seg('До сброса обтекателя', 2, thr, g, 300, ev(lambda t, z: np.linalg.norm(z[:2]) - R - fair_height, 1))
    z[4] -= FAIR
    fair = True
    seg('До выхода из атмосферы', 2, thr, g, 100, ev(lambda t, z: np.linalg.norm(z[:2]) - R - 70000, 1))
    if orbit(z)[0] < 149000:
        seg('Доведение Ap', 2, thr, g, 100, ev(lambda t, z: orbit(z)[0] - 149000, 1))

    def burn(target, label):
        """Оценивает момент включения двигателя и интегрирует разгон."""
        ap, pe, e, a = orbit(z)
        ra = R + ap
        v1 = np.sqrt(MU * (2 / ra - 1 / a))
        an = (ra + R + target) / 2
        v2 = np.sqrt(MU * (2 / ra - 1 / an))
        dv = max(0, v2 - v1)
        r = np.linalg.norm(z[:2])
        cosE = np.clip((1 - r / a) / e, -1, 1)
        ee = np.arccos(cosE)
        if z[:2] @ z[2:4] < 0:
            ee = 2 * np.pi - ee
        mean = ee - e * np.sin(ee)
        tapo = (np.pi - mean) % (2 * np.pi) * np.sqrt(a ** 3 / MU)
        wait = max(0, tapo - dv / (T_VAC[2] * 0.3 / z[4]) / 2)
        if wait > 0:
            seg('Пассивный участок ' + label, 2, zero, pg, wait)
        u = lambda t, z: np.clip((target - orbit(z)[1]) / 3000, 0.05, 0.3)
        seg(label, 2, u, pg, 180, ev(lambda t, z: orbit(z)[1] - target, 1))
        if orbit(z)[1] < target - 1:
            raise RuntimeError('Не достигнут Pe ' + label)
    burn(80000, 'Начальная орбита')
    if z[:2] @ z[2:4] > 0:
        seg('Проход апоапсиса', 2, zero, pg, 120, ev(lambda t, z: z[:2] @ z[2:4], -1))
    seg('Пассивный полёт после выведения', 2, zero, pg, 2.0)
    burn(145000, 'Конечная орбита')
    seg('Контрольный участок', 2, zero, pg, coast)
    return (pd.DataFrame(rows, columns=['time_s', 'height_m', 'speed_m_s', 'radial_m_s', 'tangential_m_s', 'mass_kg', 'fuel_kg', 'apoapsis_m', 'periapsis_m', 'phase']), pd.DataFrame(marks, columns=['phase', 'time_s', 'apoapsis_m', 'periapsis_m', 'mass_kg']))


def calculate(stamp=STAMP, checks=True):
    global H, CDA
    load(stamp)
    dst = OUT if stamp == STAMP else OUT / 'runs' / stamp
    dst.mkdir(parents=True, exist_ok=True)
    data, phases = run()
    data.to_csv(dst / 'model_telemetry.csv', index=False)
    phases.to_csv(dst / 'phases.csv', index=False)
    print(phases.to_string(index=False))
    if checks:
        tests = []
        try:
            for step, H, CDA in [(1, 5600, .25), (.5, 5600, .25), (.25, 5600, .25),
                                 (1, 5600, .5), (1, 6500, .25)]:
                marks = phases if not tests else run(step)[1]
                end = marks.loc[marks.phase == 'Конечная орбита'].iloc[0]
                tests.append([step, H, CDA, marks.iloc[0].apoapsis_m,
                              marks.iloc[3].mass_kg, end.apoapsis_m,
                              end.time_s, end.mass_kg])
        finally:
            H, CDA = 5600., .25
        pd.DataFrame(tests, columns=['step_s','H_m','CdS_m2','MECO_Ap_m',
                     'mass_70km_kg','Ap_m','cutoff_s','mass_kg']).to_csv(
                     dst / 'sensitivity.csv', index=False)
    return dst


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp', default=STAMP)
    parser.add_argument('--quick', action='store_true', help='Пропустить проверку чувствительности')
    args = parser.parse_args()
    calculate(args.stamp, not args.quick)
