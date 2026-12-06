"""Leitura e pre-processamento dos dados do NCLT.

Estrutura esperada (uma pasta por sessao):
    dados/nclt/<data>/wheels.csv, kvh.csv, odometry_mu_100hz.csv,
                      groundtruth_<data>.csv, cov_<data>.csv

Todos os tempos sao devolvidos em segundos, relativos ao primeiro instante
valido da pose de referencia (ground truth).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent       # raiz do repositorio
DADOS = RAIZ / "dados" / "nclt"
FIGS = RAIZ / "artigo" / "figs"
LARG = 8.4 / 2.54                   # largura de uma coluna do CBA (polegadas)


def estilo_figuras():
    """Estilo das figuras do artigo"""
    import locale
    import matplotlib.pyplot as plt
    for nome in ("pt_BR.UTF-8", "pt-BR", "Portuguese_Brazil.1252"):
        try:
            locale.setlocale(locale.LC_NUMERIC, nome)
            break
        except locale.Error:
            continue
    plt.rcParams.update({"font.size": 8, "figure.dpi": 150,
                         "savefig.bbox": "tight", "axes.grid": True,
                         "grid.alpha": 0.3, "axes.formatter.use_locale": True})
    FIGS.mkdir(parents=True, exist_ok=True)


def pct(x):
    """Formata porcentagem com virgula decimal: 63.04 -> '63,0%'."""
    return f"{x:.1f}%".replace(".", ",")


def _ler_csv(caminho, ncols):
    """Le as primeiras `ncols` colunas de um CSV sem cabecalho como float."""
    df = pd.read_csv(caminho, header=None, usecols=range(ncols),
                     low_memory=False)
    return df.apply(pd.to_numeric, errors="coerce").to_numpy(float)


def carregar_sessao(data="2012-01-08", usar_cache=True):
    """Carrega uma sessao do NCLT.

    Retorna um dicionario com:
        wheels : (N,3)  t, v_esq, v_dir                [s, m/s, m/s]
        kvh    : (N,2)  t, heading do giroscopio FOG   [s, rad]
        odom   : (N,7)  t, x, y, z, roll, pitch, yaw   (odometria do dataset)
        gt     : (N,7)  t, x, y, z, roll, pitch, yaw   (referencia, ~150 Hz)
        nos    : (M,)   instantes dos nos do grafo de SLAM (linhas do cov_*.csv)
        t0_us  : instante zero em microssegundos (timestamp original)
    """
    pasta = DADOS / data
    cache = pasta / "cache.npz"
    if usar_cache and cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}

    wheels = _ler_csv(pasta / "wheels.csv", 3)
    kvh = _ler_csv(pasta / "kvh.csv", 2)
    odom = _ler_csv(pasta / "odometry_mu_100hz.csv", 7)
    gt = _ler_csv(pasta / f"groundtruth_{data}.csv", 7)
    nos = _ler_csv(pasta / f"cov_{data}.csv", 1)[:, 0]

    gt = gt[~np.isnan(gt).any(axis=1)]
    t0 = gt[0, 0]
    for a in (wheels, kvh, odom, gt):
        a[:, 0] = (a[:, 0] - t0) * 1e-6
    nos = (nos - t0) * 1e-6

    s = dict(wheels=wheels, kvh=kvh, odom=odom, gt=gt, nos=nos,
             t0_us=np.array(t0))
    np.savez(cache, **s)
    return s


def grade_uniforme(fs, *tempos, margem=1.0):
    """Grade de tempo uniforme a `fs` Hz cobrindo o trecho comum aos sinais."""
    ini = max(t[0] for t in tempos) + margem
    fim = min(t[-1] for t in tempos) - margem
    return np.arange(ini, fim, 1.0 / fs)


def media_no_intervalo(t, x, grade):
    """Media de x(t) em cada intervalo [grade[k], grade[k+1]].

    Usa a integral acumulada (trapezios), o que funciona para amostragem
    irregular, como a do wheels.csv. Devolve len(grade)-1 valores.
    """
    integral = np.concatenate(
        [[0.0], np.cumsum(np.diff(t) * (x[1:] + x[:-1]) / 2)])
    
    return np.diff(np.interp(grade, t, integral)) / np.diff(grade)


def velocidade_corpo(t, x, y, yaw, grade):
    """Velocidade de avanco v e taxa de guinada w a partir de uma pose.

    A pose e interpolada na grade; v e o deslocamento projetado na direcao
    do heading medio do intervalo. Devolve len(grade)-1 valores de cada.
    """
    
    yaw = np.unwrap(yaw)
    X, Y, H = (np.interp(grade, t, s) for s in (x, y, yaw))
    dt = np.diff(grade)
    hm = (H[1:] + H[:-1]) / 2
    v = (np.diff(X) * np.cos(hm) + np.diff(Y) * np.sin(hm)) / dt
    w = np.diff(H) / dt
    return v, w


def rodas_para_v_dw(wheels, grade):
    """Velocidade media (v_esq+v_dir)/2 e diferenca (v_dir-v_esq) por intervalo."""
    t = wheels[:, 0]
    ve = media_no_intervalo(t, wheels[:, 1], grade)
    vd = media_no_intervalo(t, wheels[:, 2], grade)
    return (ve + vd) / 2, vd - ve


def guinada_giroscopio(kvh, grade):
    """Taxa de guinada media por intervalo medida pelo giroscopio FOG (rad/s).

    O heading do kvh.csv tem sinal oposto ao yaw da referencia; o sinal e
    trocado aqui para que tudo fique na convencao da referencia.
    """
    h = np.interp(grade, kvh[:, 0], np.unwrap(kvh[:, 1]))
    return -np.diff(h) / np.diff(grade)


def fac(x, nlags=40):
    """Funcao de autocorrelacao amostral de x para os lags 0..nlags."""
    x = x - x.mean()
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + nlags]
    return r / r[0]
