#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Автопилот VASteam Falcon 1 для KSP 1.12.5 и kRPC 0.8.0.

После старта программа выполняет разворот и разделение ступеней,
сбрасывает обтекатель и выводит аппарат на орбиту 80 × 150 км.
На следующем витке периапсис поднимается до 145 км.

В текущую папку записываются параметры аппарата (JSON), журнал событий
и телеметрия (CSV). Заданный период записи равен одной секунде UT.
Фактические интервалы проверяются по временным меткам.
"""

import csv
import json
import math
import sys
import threading
import time
import traceback

import krpc

# Параметры
HEADING = 90                 # курс, 90 = строго на восток

TARGET_AP = 150_000          # целевой апоапсис, м
PE_INSERTION = 80_000        # периапсис начальной орбиты, м
PE_FINAL = 145_000           # периапсис конечной орбиты, м

# Гравитационный разворот (по высоте): pitch = 90 * (1 - frac ** TURN_EXPONENT)
TURN_START_ALT = 250         # начало разворота, м
TURN_END_ALT = 50_000        # здесь питч = 0, дальше держим прогрейд, м
TURN_EXPONENT = 0.6          # меньше = круче разворот раньше, больше = позже

ATMOSPHERE_ALT = 70_000      # граница атмосферы Кербина, м
FAIRING_ALT = 60_000         # выше этой высоты сбрасываем обтекатель, м
SEPARATION_DELAY = 1.0       # пауза между отделением и запуском Terrier, с

BURN_MAX_THROTTLE = 0.3      # дроссель при коротких импульсах на апоапсисе

# Ускорение времени на пассивных участках.
# 3 соответствует ускорению в 50 раз, 0 отключает ускорение.
WARP_FACTOR = 3
WARP_MIN_ALT = 71_000        # в атмосфере ускорять нельзя, м
WARP_LEAD = 45               # за сколько игровых секунд до импульса снижаем ускорение до 1x

POST_FLIGHT_RECORD = 20      # сколько секунд писать телеметрию после конечного импульса

# Номера ступеней из staging (как в списке в KSP)
STAGE_LAUNCH = 3             # запуск Swivel
STAGE_SEPARATION = 2         # отделение 1 ступени
STAGE_UPPER = 1              # запуск Terrier
STAGE_FAIRING = 0            # сброс обтекателя

FUEL_KG_PER_UNIT = 5.0       # LiquidFuel и Oxidizer: 1 ед = 5 кг (720 ед = 3600 кг)

STAMP = time.strftime('%Y%m%d_%H%M%S')
TELEMETRY_FILE = f'telemetry_{STAMP}.csv'
EVENTS_FILE = f'events_{STAMP}.csv'
PARAMS_FILE = f'rocket_params_{STAMP}.json'

TELEMETRY_COLUMNS = [
    'ut_s', 'met_s', 'altitude_m', 'speed_surface_ms', 'speed_orbital_ms',
    'vertical_speed_ms', 'mass_kg', 'fuel_kg', 'thrust_N',
    'apoapsis_m', 'periapsis_m', 'throttle', 'pitch_deg',
    'dynamic_pressure_Pa', 'phase',
]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


# Телеметрия
class Telemetry:
    """Записывает телеметрию по времени UT через отдельное подключение kRPC."""

    PERIOD = 1.0

    def __init__(self, filename):
        self.filename = filename
        self.phase = 'init'
        self.rows = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self):
        try:
            conn = krpc.connect(name='VARKT Telemetry')
            sc = conn.space_center
            v = sc.active_vessel
            orb = v.orbit
            body_frame = orb.body.reference_frame
            fl = v.flight(body_frame)   # скорость относительно поверхности
            res = v.resources
            ctrl = v.control

            s = {
                'ut': conn.add_stream(getattr, sc, 'ut'),
                'met': conn.add_stream(getattr, v, 'met'),
                'alt': conn.add_stream(getattr, fl, 'mean_altitude'),
                'v_srf': conn.add_stream(getattr, fl, 'speed'),
                'v_orb': conn.add_stream(getattr, orb, 'speed'),
                'v_vert': conn.add_stream(getattr, fl, 'vertical_speed'),
                'mass': conn.add_stream(getattr, v, 'mass'),
                'thrust': conn.add_stream(getattr, v, 'thrust'),
                'ap': conn.add_stream(getattr, orb, 'apoapsis_altitude'),
                'pe': conn.add_stream(getattr, orb, 'periapsis_altitude'),
                'thr': conn.add_stream(getattr, ctrl, 'throttle'),
                'pitch': conn.add_stream(getattr, fl, 'pitch'),
                'q': conn.add_stream(getattr, fl, 'dynamic_pressure'),
                'lf': conn.add_stream(res.amount, 'LiquidFuel'),
                'ox': conn.add_stream(res.amount, 'Oxidizer'),
            }

            with open(self.filename, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(TELEMETRY_COLUMNS)
                next_ut = s['ut']()
                while not self._stop.is_set():
                    ut = s['ut']()
                    if ut + 1e-9 >= next_ut:
                        fuel_kg = (s['lf']() + s['ox']()) * FUEL_KG_PER_UNIT
                        w.writerow([
                            f"{ut:.3f}", f"{s['met']():.3f}", f"{s['alt']():.2f}",
                            f"{s['v_srf']():.3f}", f"{s['v_orb']():.3f}",
                            f"{s['v_vert']():.3f}", f"{s['mass']():.2f}",
                            f"{fuel_kg:.2f}", f"{s['thrust']():.1f}",
                            f"{s['ap']():.1f}", f"{s['pe']():.1f}",
                            f"{s['thr']():.3f}", f"{s['pitch']():.2f}",
                            f"{s['q']():.2f}", self.phase,
                        ])
                        f.flush()
                        self.rows += 1
                        next_ut += self.PERIOD
                        if ut >= next_ut:          # пропуск (пауза/лаг) - не догоняем
                            next_ut = ut + self.PERIOD
                    time.sleep(0.005)
        except Exception:
            print('Ошибка потока телеметрии:')
            traceback.print_exc()


# Вспомогательное
def program_pitch(alt):
    """Программа гравитационного разворота по высоте."""
    if alt < TURN_START_ALT:
        return 90.0
    frac = clamp((alt - TURN_START_ALT) / (TURN_END_ALT - TURN_START_ALT), 0.0, 1.0)
    return 90.0 * (1.0 - frac ** TURN_EXPONENT)


def dump_rocket_params(vessel, body, path):
    """Сохраняет параметры аппарата и планеты для расчёта."""
    data = {
        'vessel': vessel.name,
        'mass_total_kg': vessel.mass,
        'mass_dry_kg': vessel.dry_mass,
        'body': {
            'name': body.name,
            'mu': body.gravitational_parameter,
            'equatorial_radius_m': body.equatorial_radius,
            'surface_gravity': body.surface_gravity,
            'atmosphere_depth_m': body.atmosphere_depth,
        },
        'parts': [],
        'engines': [],
    }
    for p in vessel.parts.all:
        data['parts'].append({
            'title': p.title, 'stage': p.stage, 'decouple_stage': p.decouple_stage,
            'mass_kg': p.mass, 'dry_mass_kg': p.dry_mass,
        })
    for e in vessel.parts.engines:
        data['engines'].append({
            'title': e.part.title, 'stage': e.part.stage,
            'max_thrust_N': e.max_thrust,
            'max_vacuum_thrust_N': e.max_vacuum_thrust,
            'isp_sea_level_s': e.kerbin_sea_level_specific_impulse,
            'isp_vacuum_s': e.vacuum_specific_impulse,
        })
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


# Основной код
def main():
    print('Подключение к kRPC...')
    conn = krpc.connect(name='VARKT Falcon 1 autopilot')
    sc = conn.space_center
    vessel = sc.active_vessel
    ctrl = vessel.control
    ap = vessel.auto_pilot
    orbit = vessel.orbit
    body = orbit.body
    mu = body.gravitational_parameter

    # Данные для управления полётом
    ut = conn.add_stream(getattr, sc, 'ut')
    met = conn.add_stream(getattr, vessel, 'met')
    alt = conn.add_stream(getattr, vessel.flight(), 'mean_altitude')
    spd = conn.add_stream(getattr, vessel.flight(body.reference_frame), 'speed')
    apo = conn.add_stream(getattr, orbit, 'apoapsis_altitude')
    per = conn.add_stream(getattr, orbit, 'periapsis_altitude')
    t_apo = conn.add_stream(getattr, orbit, 'time_to_apoapsis')
    mass = conn.add_stream(getattr, vessel, 'mass')
    avail = conn.add_stream(getattr, vessel, 'available_thrust')

    # Двигатели по ступеням
    engines = vessel.parts.engines
    swivel_list = [e for e in engines if e.part.stage == STAGE_LAUNCH]
    terrier_list = [e for e in engines if e.part.stage == STAGE_UPPER]
    if not swivel_list or not terrier_list:
        print('Двигатели в заданных группах не найдены. Список двигателей аппарата:')
        for e in engines:
            print(f'  {e.part.title}: stage={e.part.stage}, decouple_stage={e.part.decouple_stage}')
        print('Проверьте группы запуска в KSP. Для Swivel задана группа 3, для Terrier — группа 1.')
        sys.exit(1)
    swivel, terrier = swivel_list[0], terrier_list[0]
    swivel_has_fuel = conn.add_stream(getattr, swivel, 'has_fuel')
    swivel_thrust = conn.add_stream(getattr, swivel, 'thrust')
    terrier_has_fuel = conn.add_stream(getattr, terrier, 'has_fuel')

    # Параметры аппарата для расчёта
    params = dump_rocket_params(vessel, body, PARAMS_FILE)
    fuel0 = (vessel.resources.amount('LiquidFuel') + vessel.resources.amount('Oxidizer')) * FUEL_KG_PER_UNIT
    print(f'Старт: масса {params["mass_total_kg"]:.1f} кг, сухая {params["mass_dry_kg"]:.1f} кг, '
          f'топливо {fuel0:.0f} кг (ожидается 10000), двигателей: {len(params["engines"])}')
    print(f'Параметры ракеты сохранены: {PARAMS_FILE}')

    # Журнал событий
    events_f = open(EVENTS_FILE, 'w', newline='', encoding='utf-8')
    events_w = csv.writer(events_f)
    events_w.writerow(['ut_s', 'met_s', 'event', 'altitude_m', 'speed_surface_ms',
                       'mass_kg', 'apoapsis_m', 'periapsis_m'])

    telemetry = Telemetry(TELEMETRY_FILE)

    def event(name):
        row = [f'{ut():.3f}', f'{met():.3f}', name, f'{alt():.1f}', f'{spd():.2f}',
               f'{mass():.1f}', f'{apo():.0f}', f'{per():.0f}']
        events_w.writerow(row)
        events_f.flush()
        print(f'[T+{met():7.1f} c] {name} | h={alt()/1000:6.1f} км, v={spd():7.1f} м/с, '
              f'орбита {per()/1000:7.1f} x {apo()/1000:7.1f} км')

    def phase(name):
        telemetry.phase = name

    mode = {'prograde': False, 'fairing': False}

    def steer(a):
        """Рулим: программа разворота до TURN_END_ALT, дальше - прогрейд по поверхности."""
        if mode['prograde']:
            return
        if a < TURN_END_ALT:
            ap.target_pitch_and_heading(program_pitch(a), HEADING)
        else:
            ap.reference_frame = vessel.surface_velocity_reference_frame
            ap.target_direction = (0, 1, 0)
            mode['prograde'] = True
            event('Переход на удержание прогрейда')

    def maybe_fairing():
        if not mode['fairing'] and alt() >= FAIRING_ALT:
            ctrl.activate_next_stage()      # stage 0 - обтекатель
            mode['fairing'] = True
            event('Сброс обтекателя')

    def dv_raise_pe(target_pe_alt):
        """Нужный dV в апоапсисе, чтобы периапсис стал target_pe_alt (vis-viva)."""
        r_ap = orbit.apoapsis
        a_now = orbit.semi_major_axis
        v_ap = math.sqrt(mu * (2.0 / r_ap - 1.0 / a_now))
        r_pe = body.equatorial_radius + target_pe_alt
        a_new = (r_ap + r_pe) / 2.0
        v_new = math.sqrt(mu * (2.0 / r_ap - 1.0 / a_new))
        return max(0.0, v_new - v_ap)

    def set_warp(factor):
        if sc.rails_warp_factor != factor:
            sc.rails_warp_factor = factor

    def apoapsis_burn(target_pe, name):
        """Ждём апоапсис и поднимаем периапсис до target_pe коротким импульсом."""
        if per() >= target_pe - 500:
            event(f'{name}: периапсис уже достигнут, импульс не нужен')
            return
        phase(f'coast_to_{name}')
        event(f'Ожидание апоапсиса ({name})')
        ap.reference_frame = vessel.orbital_reference_frame
        ap.target_direction = (0, 1, 0)         # прогрейд по орбите
        mode['prograde'] = True
        ctrl.throttle = 0.0

        while True:
            maybe_fairing()
            dv = dv_raise_pe(target_pe)
            accel = max(avail(), 1.0) * BURN_MAX_THROTTLE / mass()
            burn_time = dv / accel
            remaining = t_apo() - burn_time / 2.0
            if remaining <= 0:
                break
            if WARP_FACTOR > 0 and remaining > WARP_LEAD and alt() > WARP_MIN_ALT:
                set_warp(WARP_FACTOR)
            else:
                set_warp(0)
            time.sleep(0.1)
        set_warp(0)

        phase(name)
        event(f'Начало импульса ({name}), dV~{dv:.1f} м/с')
        t_start = ut()
        while True:
            pe_now = per()
            if pe_now >= target_pe:
                break
            if not terrier_has_fuel():
                ctrl.throttle = 0.0
                raise RuntimeError('Закончилось топливо Terrier')
            if ut() - t_start > 180:
                ctrl.throttle = 0.0
                raise RuntimeError('Импульс слишком долгий, прерываю')
            ctrl.throttle = clamp((target_pe - pe_now) / 3000.0, 0.05, BURN_MAX_THROTTLE)
            time.sleep(0.02)
        ctrl.throttle = 0.0
        event(f'Конец импульса ({name})')

    try:
        telemetry.start()
        phase('prelaunch')

        # Подготовка и старт
        ctrl.sas = False
        ctrl.rcs = False
        ctrl.throttle = 1.0
        ap.reference_frame = vessel.surface_reference_frame
        ap.target_pitch_and_heading(90, HEADING)
        ap.engaged = True

        for i in (3, 2, 1):
            print(f'{i}...')
            time.sleep(1.0)

        phase('ascent_stage1')
        ctrl.activate_next_stage()              # stage 3 - Swivel
        event('Старт (запуск Swivel)')
        t_launch = ut()

        # 1 ступень
        while True:
            a = alt()
            steer(a)
            if apo() >= TARGET_AP:
                event('Апоапсис достигнут на 1 ступени, отсечка')
                break
            if not swivel_has_fuel():
                break
            if ut() - t_launch > 5 and swivel_thrust() < 1000:
                break
            time.sleep(0.02)

        ctrl.throttle = 0.0
        event('MECO: отсечка 1 ступени')

        # Разделение
        phase('separation')
        ctrl.activate_next_stage()              # stage 2 - отделение
        event('Отделение 1 ступени')
        if sc.active_vessel != vessel:
            print('После разделения активный корабль сменился. '
                  'Данные могут относиться к другому аппарату. Проверьте выбранный аппарат в KSP.')
        t0 = ut()
        while ut() - t0 < SEPARATION_DELAY:
            steer(alt())
            time.sleep(0.02)

        phase('ascent_stage2')
        ctrl.throttle = 1.0 if apo() < TARGET_AP else 0.0
        ctrl.activate_next_stage()              # stage 1 - Terrier
        event('Запуск Terrier (2 ступень)')

        # 2 ступень: до апоапсиса 150 км
        # Дроссель по апоапсису: пока ниже цели - полный газ, у цели плавно сбрасываем.
        # В атмосфере компенсируем снижение апоапсиса из-за сопротивления.
        while True:
            a = alt()
            ap_now = apo()
            steer(a)
            maybe_fairing()
            thr = clamp((TARGET_AP - ap_now) / 4000.0, 0.0, 1.0)
            ctrl.throttle = thr if thr > 0.02 else 0.0
            if a >= ATMOSPHERE_ALT and ap_now >= TARGET_AP - 1000:
                break
            if thr > 0 and not terrier_has_fuel():
                raise RuntimeError('Закончилось топливо Terrier до выхода на апоапсис')
            time.sleep(0.02)
        ctrl.throttle = 0.0
        event('Выход из атмосферы, апоапсис достигнут')

        # Начальная орбита 80 x 150
        apoapsis_burn(PE_INSERTION, 'insertion_80x150')
        event('Начальная орбита достигнута')

        # Убедимся, что апоапсис уже позади, иначе второй импульс сольётся с первым
        phase('coast_after_insertion')
        half_period = orbit.period / 2.0
        while t_apo() < half_period:
            time.sleep(0.1)

        # Конечная орбита 145 x 150
        apoapsis_burn(PE_FINAL, 'final_145x150')
        t_end = ut()
        phase('final_orbit')
        event('Конечная орбита достигнута')

        # Контрольная запись после выключения двигателя
        while ut() - t_end < POST_FLIGHT_RECORD:
            time.sleep(0.2)

        fuel_left = (vessel.resources.amount('LiquidFuel') + vessel.resources.amount('Oxidizer')) * FUEL_KG_PER_UNIT
        print('\nПолёт завершён.')
        print(f'Орбита: {per()/1000:.3f} x {apo()/1000:.3f} км')
        print(f'Остаток топлива: {fuel_left:.1f} кг, масса {mass():.1f} кг')
        print(f'Строк телеметрии: {telemetry.rows} -> {TELEMETRY_FILE}')
        ap.engaged = False
        ctrl.sas = True

    except KeyboardInterrupt:
        print('\nПрервано пользователем.')
    except Exception:
        print('\nОшибка автопилота:')
        traceback.print_exc()
    finally:
        try:
            ctrl.throttle = 0.0
            sc.rails_warp_factor = 0
        except Exception:
            pass
        telemetry.stop()
        events_f.close()
        print(f'Телеметрия: {TELEMETRY_FILE} ({telemetry.rows} строк)')
        print(f'События: {EVENTS_FILE}')


if __name__ == '__main__':
    main()
