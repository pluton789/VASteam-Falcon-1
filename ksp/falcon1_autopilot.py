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

from pathlib import Path
from shutil import copyfile
from importlib.metadata import version

PE_TOL = 300  # м, допуск этой версии для повторного полёта
AP_TOL = 1000
REVISION = '2026-12-20'


def check_orbit(pe, apo, target):
    if not (abs(pe-target) <= PE_TOL and abs(apo-TARGET_AP) <= AP_TOL):
        raise RuntimeError(f'Вне допуска: Pe={pe:.1f}, Ap={apo:.1f} м')


def check_stage(ctrl, expected):
    if ctrl.current_stage != expected + 1:
        raise RuntimeError(f'Следующей должна быть группа {expected}')


class Deadline:
    def __init__(self, ut, seconds):
        self.end = time.monotonic() + seconds
        self.last = time.monotonic()
        self.ut = ut

    def check(self, ut):
        now = time.monotonic()
        if not math.isfinite(ut) or ut < self.ut or now >= self.end:
            raise RuntimeError('Сбой UT или превышено время этапа')
        if ut > self.ut:
            self.ut, self.last = ut, now
        if now-self.last > 10:
            raise RuntimeError('Время UT остановилось')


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
    'dynamic_pressure_Pa', 'phase', 'sample','pitch_local_deg',
    'pitch_cmd_deg','pitch_error_deg','delta_ut_s','delta_met_s',
    'ut_minus_met_s','ut_end_s','met_end_s','clock_flag',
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
        self.error = None
        self.ready = threading.Event()
        self.target = 90.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        if not self.ready.wait(10):
            raise RuntimeError('Нет данных телеметрии')
        self.check()

    def check(self):
        if self.error is not None:
            raise RuntimeError('Ошибка записи телеметрии') from self.error
        if not self._thread.is_alive() and not self._stop.is_set():
            raise RuntimeError('Запись завершилась досрочно')

    def stop(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError('Поток записи не остановился')
        self.check()

    def _run(self):
        import krpc
        conn = None
        try:
            conn = krpc.connect(name='VARKT Telemetry')
            sc = conn.space_center
            v = sc.active_vessel
            orb = v.orbit
            body_frame = orb.body.reference_frame
            fl = v.flight(body_frame)   # скорость относительно поверхности
            attitude = v.flight(v.surface_reference_frame)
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
                'pitch': conn.add_stream(getattr, attitude, 'pitch'),
                'q': conn.add_stream(getattr, fl, 'dynamic_pressure'),
                'lf': conn.add_stream(res.amount, 'LiquidFuel'),
                'ox': conn.add_stream(res.amount, 'Oxidizer'),
            }

            with open(self.filename, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(TELEMETRY_COLUMNS)
                next_ut = s['ut']()
                prev = None
                while not self._stop.is_set():
                    ut = s['ut']()
                    if ut + 1e-9 >= next_ut:
                        fuel_kg = (s['lf']() + s['ox']()) * FUEL_KG_PER_UNIT
                        met = s['met']()
                        actual = s['pitch']()
                        cmd = self.target
                        if cmd in ('surface', 'orbit'):
                            frame = body_frame if cmd == 'surface' else orb.body.non_rotating_reference_frame
                            up, north, east = sc.transform_direction(
                                v.velocity(frame), frame, v.surface_reference_frame)
                            cmd = math.degrees(math.atan2(up, math.hypot(north, east)))
                        dut, dmet = (ut-prev[0], met-prev[1]) if prev else (0.,0.)
                        prev = (ut,met)
                        row = [
                            f"{ut:.3f}", f"{met:.3f}", f"{s['alt']():.2f}",
                            f"{s['v_srf']():.3f}", f"{s['v_orb']():.3f}",
                            f"{s['v_vert']():.3f}", f"{s['mass']():.2f}",
                            f"{fuel_kg:.2f}", f"{s['thrust']():.1f}",
                            f"{s['ap']():.1f}", f"{s['pe']():.1f}",
                            f"{s['thr']():.3f}", f"{actual:.2f}",
                            f"{s['q']():.2f}", self.phase,
                        ]
                        end_ut, end_met = s['ut'](), s['met']()
                        flag = 'ok'
                        if end_ut != ut or end_met != met:
                            flag = 'changed_during_read'
                        elif self.rows and met > 0 and (dut <= 0 or dmet <= 0 or abs(dut-dmet) > .05):
                            flag = 'check_clocks'
                        w.writerow(row+[self.rows+1,actual,cmd,actual-cmd,
                                        dut,dmet,ut-met,end_ut,end_met,flag])
                        f.flush()
                        self.ready.set()
                        self.rows += 1
                        next_ut += self.PERIOD
                        if ut >= next_ut:          # пропуск (пауза/лаг) - не догоняем
                            next_ut = ut + self.PERIOD
                    time.sleep(0.005)
        except Exception as exc:
            self.error = exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as exc:
                    self.error = self.error or exc
            self.ready.set()


# Вспомогательное
def program_pitch(alt):
    """Программа гравитационного разворота по высоте."""
    if alt < TURN_START_ALT:
        return 90.0
    span = TURN_END_ALT - TURN_START_ALT
    frac = clamp((alt - TURN_START_ALT) / span, 0.0, 1.0)
    return 90.0 * (1.0 - frac ** TURN_EXPONENT)


def dump_rocket_params(vessel, body, path):
    """Сохраняет параметры аппарата и планеты для расчёта."""
    data = {
        'revision': REVISION, 'krpc': version('krpc'), 'python': sys.version,
        'pe_tolerance_m': PE_TOL, 'ap_tolerance_m': AP_TOL,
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
    import krpc
    print('Подключение к kRPC...')
    conn = krpc.connect(name='VARKT Falcon 1 autopilot')
    try:
        fly(conn)
    finally:
        conn.close()


def fly(conn):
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
    if any(Path(p).exists() for p in (PARAMS_FILE, EVENTS_FILE, TELEMETRY_FILE, f'autopilot_{STAMP}.py')):
        raise FileExistsError('Такая запись уже существует')
    check_stage(ctrl, STAGE_LAUNCH)
    copyfile(__file__,f'autopilot_{STAMP}.py')
    params = dump_rocket_params(vessel, body, PARAMS_FILE)
    fuel0 = (vessel.resources.amount('LiquidFuel') + vessel.resources.amount('Oxidizer')) * FUEL_KG_PER_UNIT
    print(f'Старт: масса {params["mass_total_kg"]:.1f} кг, сухая {params["mass_dry_kg"]:.1f} кг, '
          f'топливо {fuel0:.0f} кг (ожидается 10000), двигателей: {len(params["engines"])}')
    print(f'Параметры ракеты сохранены: {PARAMS_FILE}')

    # Журнал событий
    events_f = open(EVENTS_FILE, 'w', newline='', encoding='utf-8')
    events_w = csv.writer(events_f)
    events_w.writerow(['ut_s', 'met_s', 'event', 'altitude_m', 'speed_surface_ms',
                       'mass_kg', 'apoapsis_m', 'periapsis_m', 'sample', 'kind', 'command_ut_s', 'command_met_s'])

    telemetry = Telemetry(TELEMETRY_FILE)

    def event(name, kind='record', command=('', '')):
        row = [f'{ut():.3f}', f'{met():.3f}', name, f'{alt():.1f}', f'{spd():.2f}',
               f'{mass():.1f}', f'{apo():.0f}', f'{per():.0f}']
        events_w.writerow(row+[telemetry.rows,kind,*command])
        events_f.flush()
        print(f'[T+{met():7.1f} c] {name} | h={alt()/1000:6.1f} км, v={spd():7.1f} м/с, '
              f'орбита {per()/1000:7.1f} x {apo()/1000:7.1f} км')

    def phase(name):
        telemetry.phase = name

    mode = {'prograde': False, 'fairing': False}

    def health(timer):
        timer.check(ut())
        telemetry.check()
        if sc.active_vessel != vessel:
            raise RuntimeError('Сменился активный аппарат')

    def confirm(name, condition, command):
        timer = Deadline(ut(), 8)
        while True:
            health(timer)
            if condition():
                event(name, 'confirmed', command)
                return
            time.sleep(.02)

    def stage(number, name, condition):
        health(Deadline(ut(), 8))
        check_stage(ctrl, number)
        command = (ut(), met())
        ctrl.activate_next_stage()
        confirm(name, lambda: ctrl.current_stage == number and condition(), command)

    def verify(target, label):
        timer = Deadline(ut(), 20)
        start = ut()
        last = None
        stable = 0
        while stable < 3:
            health(timer)
            now = ut()
            if now-start >= 1 and (last is None or now-last[0] >= .2):
                pe, high = per(), apo()
                if last and max(abs(last[1]-pe), abs(last[2]-high)) > 10:
                    stable = 0
                stable += 1
                last = now,pe,high
            time.sleep(.05)
        event(label + ': проверка орбиты', 'settled')
        check_orbit(pe, high, target)
        event(label + ' достигнута', 'verified')


    def steer(a):
        """Рулим: программа разворота до TURN_END_ALT, дальше - прогрейд по поверхности."""
        if mode['prograde']:
            return
        if a < TURN_END_ALT:
            telemetry.target = program_pitch(a)
            ap.target_pitch_and_heading(telemetry.target, HEADING)
        else:
            telemetry.target = 'surface'
            ap.reference_frame = vessel.surface_velocity_reference_frame
            ap.target_direction = (0, 1, 0)
            mode['prograde'] = True
            event('Переход на удержание прогрейда')

    def maybe_fairing():
        if not mode['fairing'] and alt() >= FAIRING_ALT:
            before = mass()
            stage(STAGE_FAIRING, 'Сброс обтекателя', lambda: mass() < before - 100)
            mode['fairing'] = True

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
        if per() >= target_pe:
            check_orbit(per(), apo(), target_pe)
            event(f'{name}: периапсис уже достигнут, импульс не нужен')
            return
        phase(f'coast_to_{name}')
        event(f'Ожидание апоапсиса ({name})')
        telemetry.target = 'orbit'
        ap.reference_frame = vessel.orbital_reference_frame
        ap.target_direction = (0, 1, 0)         # прогрейд по орбите
        mode['prograde'] = True
        ctrl.throttle = 0.0

        timer = Deadline(ut(), 4000)
        while True:
            health(timer)
            maybe_fairing()
            dv = dv_raise_pe(target_pe)
            if avail() <= 0:
                raise RuntimeError('Нет доступной тяги')
            accel = avail() * BURN_MAX_THROTTLE / mass()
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
        t_start = ut()
        timer = Deadline(t_start, 240)
        command = None
        confirmed = False
        while True:
            health(timer)
            pe_now = per()
            if command and not confirmed and vessel.thrust > 1:
                event(f'Начало импульса ({name})', 'confirmed', command)
                confirmed = True
            if not confirmed and ut()-t_start > 3:
                raise RuntimeError('Нет подтверждения тяги')
            if pe_now >= target_pe:
                break
            if not terrier_has_fuel():
                ctrl.throttle = 0.0
                raise RuntimeError('Закончилось топливо Terrier')
            if ut() - t_start > 180:
                ctrl.throttle = 0.0
                raise RuntimeError('Импульс слишком долгий, прерываю')
            if command is None:
                command = (ut(), met())
            ctrl.throttle = clamp((target_pe - pe_now) / 3000.0, 0.05, BURN_MAX_THROTTLE)
            time.sleep(0.02)
        off = (ut(), met())
        ctrl.throttle = 0.0
        if not confirmed:
            raise RuntimeError('Импульс не подтверждён')
        confirm(f'Конец импульса ({name})', lambda: vessel.thrust < 1, off)

    try:
        telemetry.start()
        phase('prelaunch')

        # Подготовка и старт
        ctrl.sas = False
        ctrl.rcs = False
        ctrl.throttle = 1.0
        ap.reference_frame = vessel.surface_reference_frame
        ap.target_pitch_and_heading(90, HEADING)
        if hasattr(ap, 'engage'):
            ap.engage()
        else:
            ap.engaged = True

        for i in (3, 2, 1):
            print(f'{i}...')
            time.sleep(1.0)

        phase('ascent_stage1')
        stage(STAGE_LAUNCH, 'Старт (запуск Swivel)', lambda: swivel_thrust() > 1000)
        t_launch = ut()

        timer = Deadline(ut(), 240)
        while True:
            health(timer)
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

        off = ut(), met()
        ctrl.throttle = 0.0
        confirm('MECO: отсечка 1 ступени', lambda: swivel_thrust() < 1000, off)

        # Разделение
        phase('separation')
        before = mass()
        stage(STAGE_SEPARATION, 'Отделение 1 ступени', lambda: mass() < before-2000)
        t0 = ut()
        timer = Deadline(t0, 10)
        while ut() - t0 < SEPARATION_DELAY:
            health(timer)
            steer(alt())
            time.sleep(0.02)

        phase('ascent_stage2')
        ctrl.throttle = 1.0 if apo() < TARGET_AP else 0.0
        stage(STAGE_UPPER, 'Запуск Terrier (2 ступень)',
              lambda: terrier.active and (ctrl.throttle == 0 or terrier.thrust > 1))
        timer = Deadline(ut(), 400)
        while True:
            health(timer)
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
        verify(PE_INSERTION, 'Начальная орбита')

        # Убедимся, что апоапсис уже позади, иначе второй импульс сольётся с первым
        phase('coast_after_insertion')
        half_period = orbit.period / 2.0
        timer = Deadline(ut(), 300)
        while t_apo() < half_period:
            health(timer)
            time.sleep(0.1)

        # Конечная орбита 145 x 150
        apoapsis_burn(PE_FINAL, 'final_145x150')
        t_end = ut()
        phase('final_orbit')
        verify(PE_FINAL, 'Конечная орбита')

        # Контрольная запись после выключения двигателя
        timer = Deadline(ut(), 60)
        while ut() - t_end < POST_FLIGHT_RECORD:
            health(timer)
            time.sleep(0.2)

        fuel_left = (vessel.resources.amount('LiquidFuel') + vessel.resources.amount('Oxidizer')) * FUEL_KG_PER_UNIT
        print('\nПолёт завершён.')
        print(f'Орбита: {per()/1000:.3f} x {apo()/1000:.3f} км')
        print(f'Остаток топлива: {fuel_left:.1f} кг, масса {mass():.1f} кг')
        print(f'Строк телеметрии: {telemetry.rows} -> {TELEMETRY_FILE}')
    finally:
        def disengage():
            if hasattr(ap, 'disengage'):
                ap.disengage()
            else:
                ap.engaged = False
        errors = []
        for action in (lambda: setattr(ctrl, 'throttle', 0.0),
                       lambda: setattr(sc, 'rails_warp_factor', 0),
                       disengage, telemetry.stop, events_f.close):
            try:
                action()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError('Завершение полёта: ' + ', '.join(errors))


if __name__ == '__main__':
    main()
