"""02 - Identificacao do modelo de movimento por minimos quadrados.

Dois modelos, ambos estimados nos primeiros 2/3 da sessao e validados no 1/3 final:
  1. Guinada: ARX da diferenca de velocidade das rodas (entrada) para a taxa
     de guinada medida pelo giroscopio FOG (saida), a 20 Hz.
  2. Velocidade: fator de escala k_v (v_real = k_v * v_rodas), estimado com
     os deslocamentos entre nos do SLAM.
Tambem calcula, a partir dos residuos, as variancias que o EKF usa como Q,
e o R a partir da covariancia dos nos do SLAM.

Saida: codigo/modelos.npz (lido pelo 03_ekf.py) + figuras.
"""

# %% Imports e carga
import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nclt_io as io

io.estilo_figuras()
LARG = io.LARG

S = io.carregar_sessao("2012-01-08")
wheels, kvh, gt, nos = S["wheels"], S["kvh"], S["gt"], S["nos"]

FS = 20                                   # Hz
TS = 1 / FS
grade = io.grade_uniforme(FS, wheels[:, 0], kvh[:, 0], gt[:, 0])
t = grade[:-1]                            # inicio de cada intervalo
v_w, u = io.rodas_para_v_dw(wheels, grade)    # u: v_dir - v_esq (m/s)
y = io.guinada_giroscopio(kvh, grade)         # taxa de guinada (rad/s)

T_CORTE = t[0] + 2 * (t[-1] - t[0]) / 3   # estimacao (2/3) | validacao (1/3)
est, val = t < T_CORTE, t >= T_CORTE
print(f"Estimacao: {est.sum()} amostras ({est.sum() * TS / 60:.0f} min), "
      f"validacao: {val.sum()} amostras")

# %% Funcoes do ARX
# y[k] = -a1 y[k-1] - ... - a_na y[k-na]
#        + b1 u[k-nk] + ... + b_nb u[k-nk-nb+1] + d v[k] + e[k]
# O termo d*v[k] (velocidade de avanco) modela o vies de rodas com diametros
# diferentes: o robo "acha" que esta virando proporcionalmente a velocidade
# (Borenstein e Feng, 1996). Sem ele o rumo deriva ~0,07 rad a cada 3,6 s.
# Na simulacao livre o regressor de y usa a propria saida simulada.


def regressores(y, u, v, na, nb, nk):
    n0 = max(na, nk + nb - 1)
    cols = [-y[n0 - i:len(y) - i] for i in range(1, na + 1)]
    cols += [u[n0 - nk - j:len(u) - nk - j] for j in range(nb)]
    cols += [v[n0:]]
    return np.column_stack(cols), y[n0:], n0


def estimar_arx(y, u, v, na, nb, nk):
    Phi, Y, _ = regressores(y, u, v, na, nb, nk)
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)       # MQ
    return theta


def simular_arx(theta, u, v, na, nb, nk):
    """Simulacao livre: usa as proprias saidas passadas (nao usa o giroscopio)."""
    a, b, d = theta[:na], theta[na:na + nb], theta[-1]
    ys = np.zeros(len(u))
    n0 = max(na, nk + nb - 1)
    for k in range(n0, len(u)):
        ys[k] = (-a @ ys[k - na:k][::-1] if na else 0.0) + \
                b @ u[k - nk - nb + 1:k - nk + 1][::-1] + d * v[k]
    return ys


def predizer_arx(theta, y, u, v, na, nb, nk):
    """Predicao um passo a frente (usa as saidas medidas)."""
    Phi, Y, n0 = regressores(y, u, v, na, nb, nk)
    return Phi @ theta, Y


def fit(y, yh):
    """Indice de ajuste NRMSE em % (100 = perfeito)."""
    return 100 * (1 - np.linalg.norm(y - yh) / np.linalg.norm(y - y.mean()))


# %% Selecao de ordem
print("\n na nb nk  p   AIC(est)   fit 1-passo(val)  fit simulacao(val)")
resultados = []
for na in range(0, 4):
    for nb in range(1, 4):
        for nk in (0, 1):
            th = estimar_arx(y[est], u[est], v_w[est], na, nb, nk)
            yp, Y = predizer_arx(th, y[est], u[est], v_w[est], na, nb, nk)
            p = na + nb + 1
            aic = len(Y) * np.log(np.mean((Y - yp) ** 2)) + 2 * p
            yp_v, Y_v = predizer_arx(th, y[val], u[val], v_w[val], na, nb, nk)
            ys_v = simular_arx(th, u[val], v_w[val], na, nb, nk)
            f1, fs = fit(Y_v, yp_v), fit(y[val], ys_v)
            resultados.append((na, nb, nk, p, aic, f1, fs, th))
            print(f" {na}  {nb}  {nk}  {p}  {aic:10.0f}   {f1:8.2f}%"
                  f"          {fs:8.2f}%")

# Criterio: o EKF usa o ARX em simulacao livre (nao tem o giroscopio),
# entao escolhe-se pelo fit de simulacao na validacao; entre os modelos a
# menos de 0,5 ponto percentual do melhor, fica o de menos parametros.
melhor_fs = max(r[6] for r in resultados)
cand = [r for r in resultados if r[6] >= melhor_fs - 0.5]
na, nb, nk, p, _, f1, fs_sel, theta = min(cand, key=lambda r: (r[3], -r[6]))
print(f"\nEscolhido: ARX(na={na}, nb={nb}, nk={nk}), fit simulacao {fs_sel:.2f}%")
print("theta =", np.array2string(theta, precision=5))

# Modelo cinematico nominal: uniciclo w = -(v_dir - v_esq)/b, sem dinamica
# e sem o termo de vies (so b ajustado por MQ). E o modelo do EKF nominal.
b_estatico = -(u[est] @ u[est]) / (u[est] @ y[est])
y_nom_v = -u[val] / b_estatico
fs_est = fit(y[val], y_nom_v)
print(f"Modelo nominal (uniciclo): b = {b_estatico:.3f} m, fit {fs_est:.2f}%")
print(f"Termo de vies: d = {theta[-1]:.4f} (rad/s)/(m/s)")

# Polos e ganho estatico do escolhido
if na:
    polos = np.roots(np.r_[1, theta[:na]])
    print("polos:", np.round(polos, 4))
print("ganho estatico u->y:",
      round(theta[na:na + nb].sum() / (1 + theta[:na].sum()), 4),
      f"(bitola equivalente {-(1 + theta[:na].sum()) / theta[na:na + nb].sum():.3f} m)")

# %% Analise de residuos (validacao, predicao um passo a frente)
yp_v, Y_v = predizer_arx(theta, y[val], u[val], v_w[val], na, nb, nk)
e = Y_v - yp_v
NL = 40
r_ee = io.fac(e, NL)
uu = u[val][len(u[val]) - len(e):]
r_eu = np.array([np.corrcoef(e[k:], uu[:len(e) - k])[0, 1] for k in range(NL + 1)])
banda = 1.96 / np.sqrt(len(e))
fora = np.sum(np.abs(r_ee[1:]) > banda)
print(f"\nResiduos: {fora}/{NL} lags da FAC fora da banda de 95% (+-{banda:.3f}); "
      f"r_ee(1) = {r_ee[1]:.3f}")

lags = np.arange(NL + 1) * TS
fig, axs = plt.subplots(2, 1, figsize=(LARG, 3.0), sharex=True)
axs[0].stem(lags[1:], r_ee[1:], basefmt=" ", markerfmt=".")
axs[0].set_ylabel(r"$r_{ee}$")
axs[1].stem(lags, r_eu, basefmt=" ", markerfmt=".")
axs[1].set_ylabel(r"$r_{eu}$")
axs[1].set_xlabel("Atraso (s)")
for ax in axs:
    ax.axhspan(-banda, banda, color="C1", alpha=0.3)
fig.savefig(io.FIGS / "arx_residuos.pdf")

# Trecho de 60 s da validacao: giroscopio x ARX x estatico
ys_v = simular_arx(theta, u[val], v_w[val], na, nb, nk)
yst_v = y_nom_v
tv = t[val] - t[val][0]
j = (tv > 600) & (tv < 660)
fig, ax = plt.subplots(figsize=(LARG, 2.0))
ax.plot(tv[j], y[val][j], "k", lw=1.0, label="giroscópio (medido)")
ax.plot(tv[j], yst_v[j], "C1", lw=0.8, label=f"uniciclo nominal ({io.pct(fs_est)})")
ax.plot(tv[j], ys_v[j], "C0", lw=0.8,
        label=f"ARX({na},{nb},{nk}) ({io.pct(fs_sel)})")
ax.set_xlabel("Tempo (s)")
ax.set_ylabel("Taxa de guinada (rad/s)")
ax.legend(fontsize=6)
fig.savefig(io.FIGS / "arx_validacao.pdf")

# %% Fator de escala da velocidade, com os nos do SLAM
# Deslocamento previsto com v das rodas e heading da referencia (entre nos o
# heading segue o giroscopio), comparado ao deslocamento entre nos.
def deslocamentos(nos_sel):
    fina = np.arange(nos_sel[0], nos_sel[-1], 1 / 50)
    v_f, _ = io.rodas_para_v_dw(wheels, fina)
    h_f = np.interp((fina[1:] + fina[:-1]) / 2, gt[:, 0], np.unwrap(gt[:, 6]))
    px = np.r_[0, np.cumsum(v_f * np.cos(h_f) / 50)]
    py = np.r_[0, np.cumsum(v_f * np.sin(h_f) / 50)]
    d_prev = np.c_[np.diff(np.interp(nos_sel, fina, px)),
                   np.diff(np.interp(nos_sel, fina, py))]
    d_ref = np.c_[np.diff(np.interp(nos_sel, gt[:, 0], gt[:, 1])),
                  np.diff(np.interp(nos_sel, gt[:, 0], gt[:, 2]))]
    return d_prev, d_ref


nos_est = nos[(nos > t[0]) & (nos < T_CORTE)]
d_prev, d_ref = deslocamentos(nos_est)
k_v = np.sum(d_prev * d_ref) / np.sum(d_prev ** 2)                 # MQ
res_d = d_ref - k_v * d_prev
print(f"\nk_v = {k_v:.4f}")

# %% Covariancias do EKF a partir dos dados
# Ruido branco de variancia s2 a cada passo TS, acumulado num intervalo dT,
# gera um erro acumulado de variancia s2 * TS * dT (vale para a velocidade
# e para a guinada). Inverte-se essa relacao com os residuos entre nos.
dT = np.diff(nos_est)
s2_v = np.mean(np.sum(res_d ** 2, axis=1) / 2 / (TS * dT))

# Guinada: integra o ARX simulado entre nos e compara com a variacao de yaw
ys_est = simular_arx(theta, u[est], v_w[est], na, nb, nk)
th_int = np.r_[0, np.cumsum(ys_est * TS)]
dth_arx = np.diff(np.interp(nos_est, grade[:est.sum() + 1], th_int))
dth_ref = np.diff(np.interp(nos_est, gt[:, 0], np.unwrap(gt[:, 6])))
res_th = dth_ref - dth_arx
s2_w = np.mean(res_th ** 2 / (TS * dT))

cov = np.loadtxt(io.DADOS / "2012-01-08" / "cov_2012-01-08.csv",
                 delimiter=",", usecols=(1, 7))           # var(x), var(y)
R = np.diag(cov.mean(axis=0))
print(f"Q: sigma_v = {np.sqrt(s2_v):.3f} m/s, sigma_w = {np.sqrt(s2_w):.3f} rad/s "
      f"(por passo de {TS * 1e3:.0f} ms)")
print(f"R: sigma_x = {np.sqrt(R[0, 0]):.3f} m, sigma_y = {np.sqrt(R[1, 1]):.3f} m")

# %% Salvar
np.savez(Path(__file__).with_name("modelos.npz"),
         FS=FS, T_CORTE=T_CORTE, na=na, nb=nb, nk=nk, theta=theta,
         b_estatico=b_estatico, k_v=k_v, s2_v=s2_v, s2_w=s2_w, R=R)
print("\nModelos salvos em codigo/modelos.npz")
