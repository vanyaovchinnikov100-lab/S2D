from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm

Ztot=96
Atot=244
k=11
narrowValley = 0  # True — полоса, False — полная область, None — последний расчёт
commonDest = Path(__file__).resolve().parents[1]


def resultPath(root, Ztot, Atot, name, narrow):
    folder = commonDest / root / f"Atot_{Atot}_Ztot_{Ztot}"
    if narrow:
        return folder / "valley" / f"{name}_narrow.txt"
    return folder / f"{name}.txt"


def selectRun(Ztot, Atot, k, narrow):
    modes = (False, True) if narrow is None else (narrow,)
    logs = {mode: resultPath("logs", Ztot, Atot, f"log_k{k}", mode) for mode in modes}
    available = [mode for mode in modes if logs[mode].is_file()]
    if not available:
        raise FileNotFoundError("Не найден лог расчёта: " + " или ".join(map(str, logs.values())))
    mode = max(available, key=lambda m: logs[m].stat().st_mtime_ns)
    with logs[mode].open() as f:
        for line in f:
            if line.startswith("id0:"):
                return mode, int(line.split(":")[1])
    raise ValueError(f"В {logs[mode]} отсутствует id0")


def plotNarrow(x, y, data, title, label):
    # Логарифмируем только активные ячейки, без контуров на стенках полосы.
    field = np.ma.log10(np.ma.masked_less_equal(data, 0))
    fig, ax = plt.subplots(figsize=(9, 7))
    mesh = ax.pcolormesh(x, y, field, shading="nearest", cmap="jet")

    # Поле уже логарифмировано. Не соединяем точки через неактивные углы.
    if min(field.shape) >= 2 and field.count() and field.min() < field.max():
        levels = np.linspace(field.min(), field.max(), 72)[1:-1]
        ax.contour(x, y, field, levels=levels, corner_mask=False,
                   colors="black", linewidths=0.4, linestyles="solid", alpha=0.7)
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set(xlabel="A", ylabel="Z", title=title)
    fig.tight_layout()
    return fig


def plotWF(Ztot, Atot, id, narrow=False):
    path = resultPath("res/spectra", Ztot, Atot, f"psiSq{id}", narrow)
    print(path)
    data = np.loadtxt(path)
    grid = resultPath("res/spectra", Ztot, Atot, "grid", narrow)
    if grid.is_file():
        with grid.open() as f:
            y = np.fromstring(f.readline(), sep=" ")
            x = np.fromstring(f.readline(), sep=" ")
        expected = (len(y), len(x))
    else:
        expected = (k * (Ztot // 2) + 1, k * (Atot // 2 + 20) + 1)
        y = np.arange(expected[0]) / k
        x = np.arange(expected[1]) / k
    if data.shape != expected:
        raise ValueError(f"{path}: размер {data.shape}, для k={k} ожидается {expected}")
    if narrow:
        return plotNarrow(x, y,
                          data, f"Узкая долина · Z = {Ztot}, A = {Atot}, k = {k}, id = {id}",
                          r"$\log_{10}|\psi|^2$")

    Z = data
    bottomLimit=-90
    Z[Z <= 0] = 10.0**bottomLimit
    
    # Построение координат
    X, Y = np.meshgrid(x, y)

    # Контурный график
    plt.figure(figsize=(9, 7))

    levels = np.logspace(bottomLimit, np.log10(np.max(Z)),70)

    # Заливка
    contour = plt.contourf(
        X, Y, Z,
        levels=levels,
        norm=LogNorm(vmin=10.0**bottomLimit , vmax=np.max(Z)),
        cmap='jet'
    )

    # Обводка контуров
    plt.contour(
        X, Y, Z,
        levels=levels,
        colors='black',
        linewidths=0.4,
        alpha=0.7
    )
    # Цветовая шкала
    cbar = plt.colorbar(contour)
    cbar.set_label('Z')

    cbar.set_ticks([1e-32,1e-27, 1e-22, 1e-17, 1e-12, 1e-7, 1e-2, 1000])
    cbar.set_ticklabels([
        r'$10^{-32}$',
        r'$10^{-27}$',
        r'$10^{-22}$',
        r'$10^{-17}$',
        r'$10^{-12}$',
        r'$10^{-7}$',
        r'$10^{-2}$',
        r'$10^3$'
    ])
    plt.xlabel('A')
    plt.ylabel('Z')
    plt.tight_layout()
    # plt.show()

def plotFissArea(Ztot, Atot, narrow=False):
    data = np.loadtxt(resultPath("res/reduced", Ztot, Atot, "psiSq0", narrow))

    # Находим первую ненулевую область
    indices = np.argwhere(data > 0)
    i_min, j_min = indices.min(axis=0)

    # Обрезаем матрицу от найденной угловой точки
    Z = data[i_min:, j_min:]

    # Маскируем нулевые значения
    Z = np.ma.masked_less_equal(Z, 0)
    # Максимальное значение и его индекс в обрезанной матрице
    max_idx = np.unravel_index(np.ma.argmax(Z), Z.shape)
    max_value = Z[max_idx]

    # Координаты в исходной матрице
    i_max = i_min + max_idx[0]
    j_max = j_min + max_idx[1]

    print(f"Max rel. probability: {max_value}")
    print(f"Maximum position: Z = {i_max + 1}, A = {j_max + 1}")
    # Построение координат с учетом смещения
    x = np.arange(j_min, data.shape[1]) + 1
    y = np.arange(i_min, data.shape[0]) + 1
    if narrow:
        return plotNarrow(x, y, Z, "Узкая долина · забарьерная область", r"$\log_{10} P_{rel}$")
    X, Y = np.meshgrid(x, y)

    # Контурный график
    plt.figure(figsize=(9, 7))

    vmin = Z.min()
    vmax = Z.max()

    levels = np.logspace(np.log10(vmin), np.log10(vmax), 40)

    # Заливка
    contour = plt.contourf(
        X, Y, Z,
        levels=levels,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        cmap='jet'
    )

    # Обводка контуров
    plt.contour(
        X, Y, Z,
        levels=levels,
        colors='black',
        linewidths=0.4,
        alpha=0.7
    )

    ticks = np.linspace(np.max(Z), np.min(Z),10)


    # Цветовая шкала
    cbar = plt.colorbar(contour)
    ticks = np.logspace(
        np.log10(vmin),
        np.log10(vmax),
        10
    )

    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f'{e:.2e}' for e in ticks])
    # cbar.set_label('Z')
    plt.xlabel('A')
    plt.ylabel('Z')
    plt.tight_layout()
    # plt.show()

def valleyPath(potential):
    # Индексы таблицы с нуля. Переход между строками как в UseConnectedValley.
    valid = ~np.ma.getmaskarray(potential)
    opt = potential.argmin(axis=1)
    path = []
    for i, a in enumerate(opt):
        if not valid[i, a]:
            path.append((np.nan, np.nan))
            continue
        if i and valid[i - 1, opt[i - 1]]:
            b = opt[i - 1]
            bridges = [
                j for j in range(min(a, b), max(a, b) + 1)
                if valid[i - 1, min(b, j):max(b, j) + 1].all()
                and valid[i, min(a, j):max(a, j) + 1].all()
            ]
            if bridges:
                j = min(bridges, key=lambda j: (
                    abs(2 * j - a - b), potential[i - 1, j] + potential[i, j]
                ))
                path.extend([(j + 1, i), (j + 1, i + 1)])
            else:
                path.append((np.nan, np.nan))
        path.append((a + 1, i + 1))
    return np.asarray(path).T


def barrierSegments(potential, ratio, narrow, path):
    opt = potential.argmin(axis=1) + 1
    exits = np.flatnonzero((potential.min(axis=1) < 0).filled(False) & (np.arange(len(opt)) >= 10))
    if not exits.size:
        return []
    i = exits[0]
    c = np.clip(i, 2, len(opt) - 3)
    slope = np.dot(np.arange(-2, 3), opt[c-2:c+3]) / 10 * ratio**2
    z0, a0 = i + 0.5, (opt[i-1] + opt[i]) / 2

    active = ~np.ma.getmaskarray(potential)
    if narrow:
        for z in range(1, len(opt) + 1):
            masses = path[0, path[1] == z]
            if masses.size:
                active[z-1, :int(masses.min())-1] = False
                active[z-1, int(masses.max()):] = False

    # Clip Z = z0 - slope * (A - a0) to each active cell.
    segments = []
    for z, a in np.argwhere(active) + 1:
        lo, hi = a - 0.5, a + 0.5
        if slope:
            mid = a0 + (z0 - z) / slope
            half = 0.5 / abs(slope)
            lo, hi = max(lo, mid - half), min(hi, mid + half)
        elif abs(z - z0) > 0.5:
            continue
        if lo < hi:
            segments.append([(x, z0 - slope * (x - a0)) for x in (lo, hi)])
    return segments


def plotPotential(Ztot, Atot, vfit=None, *, k=k, narrow=narrowValley):
    data = np.loadtxt(
        f"{commonDest}/srs/Atot_{Atot}_Ztot_{Ztot}/V_J_0.0_C_0.850.txt"
    )
    potential = np.ma.masked_invalid(data)
    potential = np.ma.masked_greater_equal(potential, potential.max() - 1e-9)
    nz, na = potential.shape

    # Центры ячеек имеют целые координаты A и Z, грани проходят на половине шага.
    fig, ax = plt.subplots(figsize=(9, 7))
    vmin = potential.min() if vfit is None else min(vfit, potential.min())
    mesh = ax.pcolormesh(
        np.arange(na + 1) + 0.5, np.arange(nz + 1) + 0.5, potential,
        shading='flat', cmap='jet', vmin=vmin, vmax=potential.max()
    )

    # В таблице нет подогнанного Vfit. Обозначаем эту область отдельно.
    color = 'lightgray' if vfit is None else mesh.cmap(mesh.norm(vfit))
    if not np.ma.is_masked(potential[1, 2]):
        ax.add_patch(plt.Rectangle((2, 1.5), 0.5, 0.5, facecolor=color,
                                   edgecolor='none', zorder=2))
    for j in np.flatnonzero(~np.ma.getmaskarray(potential[0])):
        ax.add_patch(plt.Rectangle((j + 0.5, 0.5), 1, 1, facecolor=color,
                                   edgecolor='none', zorder=2))
    ax.add_patch(plt.Rectangle(
        (0, 0), 2, 2, facecolor=color, linewidth=0.6,
        label=r'$V_{\mathrm{fit}}$' if vfit is None else r'$V_{\mathrm{fit}}$' + f' = {vfit:g} МэВ',
        zorder=2
    ))

    a_path, z_path = valleyPath(potential)
    ax.plot(a_path, z_path, color='black', linewidth=2, solid_joinstyle='miter',
            path_effects=[pe.withStroke(linewidth=4, foreground="white")], zorder=3)
    rows = np.flatnonzero(potential.count(axis=1))
    ax.scatter(potential.argmin(axis=1)[rows] + 1, rows + 1, s=16,
               color='black', edgecolors='white', linewidths=0.6,
               label=r'$A_{\mathrm{opt}}(Z)$', zorder=4)
    
    segments = barrierSegments(potential, Ztot / Atot, narrow, np.array([a_path, z_path]))
    if segments:
        ax.add_collection(LineCollection(
            segments,
            colors='black', linewidths=2, zorder=5, label='Конец барьера',
            path_effects=[pe.withStroke(linewidth=4, foreground="white")]
        ))
    fig.colorbar(mesh, ax=ax, label='V, МэВ')
    ax.set(xlabel='A', ylabel='Z', xlim=(0, na + 0.5), ylim=(0, nz + 0.5))
    ax.legend(loc='upper left')
    fig.tight_layout()
    return fig


def plotSF_MAP(Ztot, Atot, narrow=False):
    data = np.loadtxt(resultPath("res/reduced", Ztot, Atot, "SF_MAP_0", narrow))

    Z = data

    Z = np.ma.masked_less_equal(Z, 0)

    x = np.arange(3, 3 + Z.shape[1])  # A
    y = np.arange(2, 2 + Z.shape[0])  # Z
    if narrow:
        return plotNarrow(x, y, Z, "Узкая долина · спектрофакторы", r"$\log_{10} S$")
    X, Y = np.meshgrid(x, y)

    # Контурный график
    plt.figure(figsize=(9, 7))

    levels = np.logspace(-35, np.log10(np.max(Z)), 50)
    

    # Заливка
    contour = plt.contourf(
        X, Y, Z,
        levels=levels,
        norm=LogNorm(vmin=1e-35, vmax=np.max(Z)),
        cmap='jet'
    )

    # Обводка контуров
    plt.contour(
        X, Y, Z,
        levels=levels,
        colors='black',
        linewidths=0.4,
        alpha=0.7
    )
    # Цветовая шкала
    cbar = plt.colorbar(contour)
    cbar.set_label('Z')

    max_exp = int(np.floor(np.log10(np.max(Z))))

    tick_exponents = np.arange(max_exp, max_exp - 30, -5)
    ticks = 10.0 ** tick_exponents

    cbar.set_ticks(ticks)
    cbar.set_ticklabels([rf'$10^{{{e}}}$' for e in tick_exponents])
    plt.xlabel('A')
    plt.ylabel('Z')
    plt.tight_layout()
    # plt.show()


if __name__ == "__main__":
    narrow, id0 = selectRun(Ztot, Atot, k, narrowValley)
    plotWF(Ztot, Atot, id0, narrow)
    plotPotential(Ztot, Atot, k=k, narrow=narrow)
    plotFissArea(Ztot, Atot, narrow)
    # plotSF_MAP(Ztot, Atot, narrow)
    plt.show()
