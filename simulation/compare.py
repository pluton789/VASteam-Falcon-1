"""Сопоставление по MET. В CSV отклонения даны в единицах СИ."""
from pathlib import Path
import argparse
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
STAMP = '20261209_183913'


def interpolate(m, t, column):
    """Замкнутые слева интервалы. В точке сброса берём правый предел."""
    t = np.asarray(t, float)
    values = np.full(t.shape, np.nan)
    if not m.time_s.is_monotonic_increasing:
        raise ValueError('Нарушена хронология модели')
    for _, part in m.groupby('phase', sort=False):
        x = part.time_s.to_numpy()
        if np.any(np.diff(x) <= 0):
            raise ValueError('Повтор времени внутри этапа')
        use = (t >= x[0]) & (t <= x[-1])
        values[use] = np.interp(t[use], x, part[column])
    if not np.all(np.isfinite(values)):
        raise ValueError('Запрос вне расчётных участков')
    return values


def transverse(v, vr):
    sq = v ** 2 - vr ** 2
    # Скорости округлены до 0,001 м/с.
    if np.any(sq < -0.00101 * (abs(v) + abs(vr) + .001)):
        raise ValueError('Проверьте радиальную скорость и шкалу времени')
    return np.sqrt(np.maximum(0, sq))


def summary(q, diff):
    # Прямое среднее по строкам и интеграл квадрата ошибки по MET.
    # При совпадении MET берём среднее квадратов этой группы.
    d = pd.DataFrame({'t': q.met_s, 'sq': np.asarray(diff)**2})
    s = d.groupby('t').sq.mean()
    w = np.sqrt(np.trapezoid(s, s.index) / (s.index[-1]-s.index[0])) if len(s)>1 else np.nan
    return [len(q), len(s), abs(diff).mean(), np.sqrt(d.sq.mean()), abs(diff).max(), w]


def compare(stamp=STAMP):
    if not re.fullmatch(r'[0-9]{8}_[0-9]{6}', stamp):
        raise ValueError('Неверная метка полёта')
    P = ROOT if stamp == STAMP else ROOT / 'runs' / stamp
    G = P / 'graphs'
    G.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(ROOT / f'telemetry_{stamp}.csv')
    k = raw.loc[raw.met_s > 0].copy()
    if not k.met_s.is_monotonic_increasing or not (k.ut_s.diff().dropna() > 0).all():
        raise ValueError('Время UT или MET нарушает порядок измерений')
    m = pd.read_csv(P / 'model_telemetry.csv')
    b = pd.read_csv(P / 'phases.csv')
    e = pd.read_csv(ROOT / f'events_{stamp}.csv')
    k['tangential_ms'] = transverse(k.speed_orbital_ms, k.vertical_speed_ms)
    if m.tangential_m_s.min() < 0:
        raise ValueError('Нужно учесть направление поперечной скорости')
    clock = k[['ut_s','met_s','altitude_m']].copy()
    clock['delta_ut'] = k.ut_s.diff()
    clock['delta_met'] = k.met_s.diff()
    clock['ut_minus_met'] = k.ut_s-k.met_s
    clock['repeat'] = k.met_s.duplicated(keep=False)
    clock.to_csv(P / 'clock.csv', index=False)
    q = k[k.met_s <= m.time_s.max()].copy()
    if q.empty:
        raise ValueError('Нет общих отсчётов')
    print('Строк, общих, уникальных MET, вне окна:',len(raw),len(q),q.met_s.nunique(),len(k)-len(q))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False})
    spec = [
        ('height_m', 'altitude_m', 1000, 'Высота, км', 'height'),
        ('speed_m_s', 'speed_orbital_ms', 1, 'Орбитальная скорость, м/с', 'speed'),
        ('mass_kg', 'mass_kg', 1000, 'Масса, т', 'mass'),
        ('fuel_kg', 'fuel_kg', 1000, 'Остаток топлива, т', 'fuel'),
        ('radial_m_s', 'vertical_speed_ms', 1, 'Радиальная скорость, м/с', 'radial_speed'),
        ('tangential_m_s', 'tangential_ms', 1, 'Касательная скорость, м/с', 'tangential_speed')]
    def logrow(prefix):
        return e[e.event.str.startswith(prefix)].iloc[0]
    def mark(name):
        return b[b.phase==name].iloc[0]
    initial = logrow('Конец импульса (insertion')
    final = logrow('Конец импульса (final')
    meco = logrow('MECO')
    space = logrow('Выход из атмосферы')
    first = logrow('Начало импульса (insertion')
    last = logrow('Начало импульса (final')
    mi, mf = mark('Начальная орбита'), mark('Конечная орбита')
    start = mark('Пассивный участок Конечная орбита')
    old = q.met_s <= mf.time_s + 20
    unique = ~q.met_s.duplicated(keep='last')
    limits = [0, meco.met_s, space.met_s, first.met_s, initial.met_s, start.time_s, mf.time_s+20, np.inf]
    windows = {'full': q.met_s>0, 'original':old, 'original_last':old & unique,'full_last':unique}
    for lo,hi in zip(limits,limits[1:]):
        windows[f'{lo:.3f}..{hi:.3f}'] = (q.met_s>=lo) & (q.met_s<hi)
    vals, errors = [], []
    def save(fig,name):
        fig.tight_layout(pad=.7)
        fig.savefig(G/(name+'.png'), dpi=200)
        plt.close(fig)
    blue,orange = '#185995','#bf5418'
    for a,c,scale,label,name in spec:
        diff = interpolate(m,q.met_s,a)-q[c]
        errors.append(diff)
        for group,mask in windows.items():
            if mask.any():
                vals.append([group,name,*summary(q[mask],diff[mask]),(diff[mask]**2).sum()/(diff**2).sum()])
        fig,ax=plt.subplots(figsize=(7.4,3.55))
        ax.plot(m.time_s/60,m[a]/scale,lw=2,color=blue,label='Расчёт')
        ax.plot(k.met_s/60,k[c]/scale,lw=1.6,color=orange,ls='--',label='KSP')
        ax.set(xlabel='MET, мин',ylabel=label)
        ax.grid(alpha=.22)
        ax.legend()
        save(fig,name)
    table=pd.DataFrame(vals,columns=['window','quantity','n','unique_MET','mae_SI','rmse_SI','max_abs_SI','time_rmse_SI','share_squared'])
    table.to_csv(P/'interval_metrics.csv',index=False)
    table[table.window=='full'].drop(columns=['window','share_squared']).to_csv(P/'comparison_metrics.csv',index=False)
    labels=['Нач. Pe','Нач. Ap','Кон. Pe','Кон. Ap']
    cal=np.array([mi.periapsis_m, mi.apoapsis_m, mf.periapsis_m, mf.apoapsis_m])
    fact=np.array([initial.periapsis_m,initial.apoapsis_m,final.periapsis_m,final.apoapsis_m])
    plan=np.array([80000,150000,145000,150000])
    pd.DataFrame({'parameter':labels,'plan_m':plan,'model_m':cal,'KSP_event_m':fact,
                  'KSP_minus_plan_m':fact-plan,'model_minus_KSP_m':cal-fact}).to_csv(P/'orbit_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.4,3.8))
    x=np.arange(4)
    for off,y,color,lab in [(-.19,cal-fact,blue,'Модель − KSP'),(.19,fact-plan,orange,'KSP − план')]:
        bars=ax.bar(x+off,y,.36,color=color,label=lab)
        ax.bar_label(bars,labels=[f'{i:+.0f}' for i in y],padding=3)
    ax.axhline(0,color='#334455',lw=.8)
    ax.set_xticks(x,labels)
    ax.set(ylabel='Отклонение, м',ylim=(-250,590))
    ax.legend(ncol=2,loc='upper center')
    save(fig,'orbit_comparison')
    names=['Высота','Орбитальная скорость','Масса','Топливо','Радиальная','Касательная']
    for name,ids,unit in [('error_height',[0],'км'),('error_speed',[1,4,5],'м/с'),
                          ('error_mass',[2,3],'кг'),('relative_error',[0,1,2,3],'%')]:
        fig,ax=plt.subplots(figsize=(7.4,3.65))
        for j,i in enumerate(ids):
            err=abs(errors[i])
            if unit=='%':
                data=q[spec[i][1]]
                err=100*err/abs(data).replace(0,np.nan)
                if i==0:err=err.where(data>=1000)
            elif i==0:err=err/1000
            ax.plot(q.met_s/60,err,label=names[i],lw=1.6,ls=['-','--',':','-.'][j])
        ax.set(xlabel='MET, мин',ylabel='Отклонение, '+unit)
        ax.grid(alpha=.22)
        if len(ids)>1:ax.legend(fontsize=9)
        save(fig,name)
    for name,lo,hi in [('ascent_detail',0,230),('burn_detail',2453,2498)]:
        fig,axes=plt.subplots(2,1,figsize=(7.5,4.35),sharex=True)
        for ax,i in zip(axes, [1,0] if lo==0 else [1,3]):
            window=q.met_s.between(lo,hi)
            ax.plot(q.met_s[window],errors[i][window]/(1000 if i==0 else 1),color=blue,lw=1.8,marker='.' if lo else None)
            ax.set(ylabel=['Δh, км','Δv, м/с','','Δm топлива, кг'][i],xlim=(lo,hi))
            ax.grid(alpha=.22)
            if lo==0:
                for t,ls,lab in [(meco.met_s,'--','MECO в KSP'),(space.met_s,':','70 км в KSP')]:
                    ax.axvline(t,ls=ls,color=orange,lw=1.6,label=lab)
            else:
                ax.axvspan(start.time_s,mf.time_s,color=blue,alpha=.14,label='Тяга в модели')
                ax.axvspan(last.met_s,final.met_s,color=orange,alpha=.22,label='Тяга в KSP по журналу')
        axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=10,frameon=False)
        axes[-1].set_xlabel('MET, с')
        save(fig,name)
    # Не подменяем локальный угол историческим pitch_deg в системе планеты.
    if {'pitch_local_deg','pitch_cmd_deg'} <= set(k.columns):
        cut=k[k.met_s.between(logrow('Переход на удержание').met_s-15,logrow('Переход на удержание').met_s+15)]
        fig,ax=plt.subplots(figsize=(7.4,3.8))
        ax.plot(cut.met_s,cut.pitch_local_deg,label='Измерение')
        ax.plot(cut.met_s,cut.pitch_cmd_deg,label='Команда')
        ax.set(xlabel='MET, с',ylabel='Тангаж, °')
        ax.legend()
        save(fig,'pitch')
    peak=k.loc[k.dynamic_pressure_Pa.idxmax()]
    pressure=.5*1.225*np.exp(-peak.altitude_m/5600)*peak.speed_surface_ms**2
    print('Скоростной напор в KSP и по модели, Па:',peak.dynamic_pressure_Pa,pressure)
    print('Измерения с тягой в последнем разгоне:',len(q[q.met_s.between(last.met_s,final.met_s)&(q.thrust_N>0)]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stamp',default=STAMP)
    compare(parser.parse_args().stamp)
