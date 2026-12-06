"""01 - Exploracao dos dados do NCLT (sessao 2012-01-08).

1. Com que taxa a referencia e realmente independente das rodas?
2. Ate que frequencia ha excitacao e coerencia entrada-saida para identificar?

Rodar:  python 01_explorar.py
As figuras sao salvas em artigo/figs/.
"""

# %% Imports e carga
import sys

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import coherence, correlate, welch

import nclt_io as io

io.estilo_figuras()
LARG = io.LARG

S = io.carregar_sessao("2012-01-08")
wheels, kvh, odom, gt, nos = (S[k] for k in
                              ("wheels", "kvh", "odom", "gt", "nos"))

# %% 1. Taxas de amostragem
print("Sinal       N        duracao   taxa media   dt mediano")
for nome, t in [("wheels", wheels[:, 0]), ("kvh", kvh[:, 0]),
                ("odom100", odom[:, 0]), ("gt", gt[:, 0]), ("nos SLAM", nos)]:
    dur = t[-1] - t[0]
    print(f"{nome:9s} {len(t):8d} {dur:9.1f} s {len(t) / dur:8.2f} Hz"
          f" {np.median(np.diff(t)) * 1e3:9.1f} ms")

dt_nos = np.diff(nos)
fs_nos = 1 / np.median(dt_nos)
print(f"\nIntervalo entre nos do SLAM: mediana {np.median(dt_nos):.2f} s, "
      f"p5-p95 {np.percentile(dt_nos, 5):.2f}-{np.percentile(dt_nos, 95):.2f}"
      f" s, max {dt_nos.max():.1f} s  ->  ~{fs_nos:.2f} Hz")

fig, ax = plt.subplots(figsize=(LARG, 1.8))
ax.hist(dt_nos[dt_nos < 10], bins=60)
ax.set_xlabel("Intervalo entre nós do SLAM (s)")
ax.set_ylabel("Contagem")
fig.savefig(io.FIGS / "explorar_nos.pdf")

# %% 2. Sinais numa grade uniforme de 20 Hz
FS = 20
grade = io.grade_uniforme(FS, wheels[:, 0], kvh[:, 0], gt[:, 0])
v_w, dw_w = io.rodas_para_v_dw(wheels, grade)                 # entrada
v_gt, w_gt = io.velocidade_corpo(gt[:, 0], gt[:, 1], gt[:, 2],
                                 gt[:, 6], grade)              # saida
h_kvh = np.interp(grade, kvh[:, 0], np.unwrap(kvh[:, 1]))
w_kvh = np.diff(h_kvh) * FS                                    # giroscopio


def atraso(a, b, fs):
    """Atraso (s) que maximiza |correlacao cruzada| entre a e b."""
    a, b = a - a.mean(), b - b.mean()
    c = correlate(a, b, "full")
    return (np.argmax(np.abs(c)) - (len(b) - 1)) / fs


print(f"\nVelocidade media {v_gt.mean():.2f} m/s, desvio {v_gt.std():.2f} m/s")
print(f"corr(v_rodas, v_ref)      = {np.corrcoef(v_w, v_gt)[0, 1]:+.4f}, "
      f"atraso {atraso(v_gt, v_w, FS):+.2f} s")
print(f"corr(dv_rodas, w_ref)     = {np.corrcoef(dw_w, w_gt)[0, 1]:+.4f}, "
      f"atraso {atraso(w_gt, dw_w, FS):+.2f} s")
print(f"corr(w_giroscopio, w_ref) = {np.corrcoef(w_kvh, w_gt)[0, 1]:+.4f}, "
      f"atraso {atraso(w_gt, w_kvh, FS):+.2f} s")

# %% 3. Coerencia entrada-saida: ate onde a referencia carrega informacao?
fig, ax = plt.subplots(figsize=(LARG, 2.2))
for x, y, rot in [(v_w, v_gt, "vel. rodas → vel. referência"),
                  (dw_w, w_gt, "dif. rodas → guinada referência"),
                  (w_kvh, w_gt, "giroscópio → guinada referência")]:
    f, C = coherence(x, y, fs=FS, nperseg=1024)
    ax.semilogx(f[1:], C[1:], label=rot)
ax.axvline(fs_nos, color="k", ls="--", lw=0.8)
ax.text(fs_nos * 1.1, 0.72, "nós do\nSLAM", fontsize=7)
ax.set_xlabel("Frequência (Hz)")
ax.set_ylabel("Coerência")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=6, loc="lower left")
fig.savefig(io.FIGS / "explorar_coerencia.pdf")

# %% 4. Espectro da excitacao (dados de operacao, sem PRBS)
fig, ax = plt.subplots(figsize=(LARG, 2.0))
for x, rot in [(v_w - v_w.mean(), "velocidade das rodas"),
               (dw_w - dw_w.mean(), "diferença entre as rodas")]:
    f, P = welch(x, fs=FS, nperseg=4096)
    ax.loglog(f[1:], P[1:], label=rot)
    cum = np.cumsum(P) / P.sum()
    print(f"Espectro de {rot}: 90% da potencia abaixo de "
          f"{f[np.searchsorted(cum, 0.9)]:.2f} Hz, 99% abaixo de "
          f"{f[np.searchsorted(cum, 0.99)]:.2f} Hz")
ax.axvline(fs_nos, color="k", ls="--", lw=0.8)
ax.set_xlabel("Frequência (Hz)")
ax.set_ylabel("DEP")
ax.legend(fontsize=6)
fig.savefig(io.FIGS / "explorar_espectro.pdf")

# %% 5. Primeira estimativa por MQ usando so os nos do SLAM (parte independente)
# Guinada: delta_theta_ref = c * integral(v_dir - v_esq) dt, com c = -1/b
# (o sinal negativo vem da convencao de eixos do NCLT, z para baixo).
yaw_nos = np.interp(nos, gt[:, 0], np.unwrap(gt[:, 6]))
dT = np.diff(nos)
_, dw_nos = io.rodas_para_v_dw(wheels, nos)
phi = dw_nos * dT                       # integral da diferenca das rodas
y = np.diff(yaw_nos)
c = (phi @ y) / (phi @ phi)
res_th = y - c * phi
print(f"\n[nos] bitola efetiva b = {-1 / c:.3f} m  "
      f"(R2 = {1 - res_th.var() / y.var():.4f}, "
      f"desvio do residuo = {np.degrees(res_th.std()):.2f} graus por intervalo)")

# Translacao: deslocamento previsto com v das rodas e heading da referencia
# (entre os nos o heading da referencia segue o giroscopio, independente
# das rodas), comparado ao deslocamento entre nos. d_ref = k_v * d_prev.
fina = np.arange(nos[0], nos[-1], 1 / 50)
v_f, _ = io.rodas_para_v_dw(wheels, fina)
h_f = np.interp((fina[1:] + fina[:-1]) / 2, gt[:, 0], np.unwrap(gt[:, 6]))
px = np.concatenate([[0], np.cumsum(v_f * np.cos(h_f) / 50)])
py = np.concatenate([[0], np.cumsum(v_f * np.sin(h_f) / 50)])
d_prev = np.c_[np.diff(np.interp(nos, fina, px)),
               np.diff(np.interp(nos, fina, py))].ravel()
d_ref = np.c_[np.diff(np.interp(nos, gt[:, 0], gt[:, 1])),
              np.diff(np.interp(nos, gt[:, 0], gt[:, 2]))].ravel()
k_v = (d_prev @ d_ref) / (d_prev @ d_prev)
res_d = d_ref - k_v * d_prev
print(f"[nos] fator de escala da velocidade k_v = {k_v:.4f}  "
      f"(desvio do residuo = {res_d.std() * 100:.1f} cm por eixo e intervalo)")