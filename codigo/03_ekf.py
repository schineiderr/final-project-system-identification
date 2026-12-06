"""03 - EKF com modelo nominal x modelos identificados.

Estado [x, y, theta], passo de 50 ms, no trecho de VALIDACAO da sessao (1/3 final).
Predicao: uniciclo com v e w dados pelo modelo (nominal ou identificado).
Correcao: posicao (x, y) de 1 a cada N_CORR nos do SLAM.
Avaliacao: erro de posicao nos demais nos do SLAM.

Quatro casos:
  odometria nominal     uniciclo, k_v = 1, w = -(v_dir - v_esq)/b, sem correcao
  odometria identificada ARX + k_v do 02_identificacao.py, sem correcao
  EKF nominal           modelo nominal, Q arbitrado
  EKF identificado      modelos identificados, Q obtido dos residuos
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
wheels, gt, nos = S["wheels"], S["gt"], S["nos"]
M = np.load(Path(__file__).with_name("modelos.npz"))
FS, TS = int(M["FS"]), 1 / float(M["FS"])
na, nb, nk, theta = int(M["na"]), int(M["nb"]), int(M["nk"]), M["theta"]

N_CORR = 5                                 # corrige com 1 a cada 5 nos (~18 s)
Q_NOMINAL = np.diag([0.10 ** 2, 0.05 ** 2])  # arbitrado: (m/s)^2, (rad/s)^2
Q_IDENT = np.diag([float(M["s2_v"]), float(M["s2_w"])])
R = M["R"]

# Trecho de validacao, comecando num no do SLAM (pose inicial conhecida)
nos_val = nos[(nos > float(M["T_CORTE"])) & (nos < wheels[-1, 0] - 1)]
grade = np.arange(nos_val[0], nos_val[-1], TS)
v_w, u = io.rodas_para_v_dw(wheels, grade)
yaw_ref = np.unwrap(gt[:, 6])
pose_nos = np.c_[np.interp(nos_val, gt[:, 0], gt[:, 1]),
                 np.interp(nos_val, gt[:, 0], gt[:, 2]),
                 np.interp(nos_val, gt[:, 0], yaw_ref)]

# Passo da grade em que cada no cai
k_nos = np.minimum(((nos_val - grade[0]) / TS).astype(int), len(u) - 1)
corr = np.zeros(len(nos_val), bool)
corr[::N_CORR] = True
teste = ~corr

# %% Entradas (v, w) de cada modelo


def entradas_nominal():
    return v_w, -u / float(M["b_estatico"])


def entradas_identificado():
    w = np.zeros(len(u))
    b = theta[na:na + nb]
    for k in range(max(na, nk + nb - 1), len(u)):
        w[k] = (-theta[:na] @ w[k - na:k][::-1] if na else 0.0) + \
               b @ u[k - nk - nb + 1:k - nk + 1][::-1] + theta[-1] * v_w[k]
    return float(M["k_v"]) * v_w, w


# %% EKF


def ekf(v, w, Q, corrigir=True):
    x = pose_nos[0].copy()
    P = np.diag([R[0, 0], R[1, 1], 1e-4])
    H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    est = np.zeros((len(v), 3))
    inov = []                                 # inovacao normalizada
    i_no = 1
    for k in range(len(v)):
        # Predicao (unica parte nao linear: o cos/sen do rumo)
        c, s = np.cos(x[2]), np.sin(x[2])
        F = np.array([[1, 0, -TS * v[k] * s],
                      [0, 1, TS * v[k] * c],
                      [0, 0, 1]])
        G = np.array([[TS * c, 0], [TS * s, 0], [0, TS]])
        x = x + np.array([TS * v[k] * c, TS * v[k] * s, TS * w[k]])
        P = F @ P @ F.T + G @ Q @ G.T
        est[k] = x
        # Correcao nos nos selecionados
        while i_no < len(nos_val) and k_nos[i_no] == k:
            if corrigir and corr[i_no]:
                nu = pose_nos[i_no, :2] - H @ x
                Sk = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(Sk)
                x = x + K @ nu
                P = (np.eye(3) - K @ H) @ P
                inov.append(nu / np.sqrt(np.diag(Sk)))
            i_no += 1
    return est, np.array(inov)


def erro_nos(est):
    """Erro de posicao (m) nos nos de teste."""
    e = est[k_nos, :2] - pose_nos[:, :2]
    return np.hypot(e[:, 0], e[:, 1])[teste]


# %% Rodar os quatro casos
casos = {}
for nome, (vv, ww), Q, cor in [
        ("Odometria nominal", entradas_nominal(), Q_NOMINAL, False),
        ("Odometria identificada", entradas_identificado(), Q_IDENT, False),
        ("EKF nominal", entradas_nominal(), Q_NOMINAL, True),
        ("EKF identificado", entradas_identificado(), Q_IDENT, True)]:
    est, inov = ekf(vv, ww, Q, cor)
    casos[nome] = (est, inov, erro_nos(est))

dur = (grade[-1] - grade[0]) / 60
print(f"Validacao: {dur:.0f} min, {len(nos_val)} nos "
      f"({corr.sum()} de correcao, {teste.sum()} de teste), "
      f"correcao a cada ~{N_CORR * np.median(np.diff(nos_val)):.0f} s\n")
print(f"{'Caso':22s} {'RMSE (m)':>9s} {'mediana':>8s} {'max':>8s}")
for nome, (_, _, e) in casos.items():
    print(f"{nome:22s} {np.sqrt(np.mean(e ** 2)):9.2f} {np.median(e):8.2f}"
          f" {e.max():8.2f}")

# %% Tabela 2x2: o que vem do modelo e o que vem do Q
# RMSE mede precisao; NIS medio (ideal = 2, dimensao da medida) mede se o
# filtro conhece o proprio erro, isto e, se Q e R sao coerentes com os dados.
print(f"\n{'Modelo':12s} {'Q':12s} {'RMSE (m)':>9s} {'NIS medio':>10s}")
for nm, f in (("nominal", entradas_nominal),
              ("identificado", entradas_identificado)):
    for nq, Q in (("arbitrado", Q_NOMINAL), ("identificado", Q_IDENT)):
        est, inov = ekf(*f(), Q)
        print(f"{nm:12s} {nq:12s} {np.sqrt(np.mean(erro_nos(est) ** 2)):9.2f}"
              f" {np.mean(np.sum(inov ** 2, axis=1)):10.2f}")

# %% Sensibilidade ao intervalo entre correcoes (so os EKF)
print(f"\n{'N (intervalo)':16s} {'EKF nominal':>12s} {'EKF identificado':>17s}")
for n in (2, 5, 10, 20):
    corr[:] = False
    corr[::n] = True
    teste = ~corr
    r = [np.sqrt(np.mean(erro_nos(ekf(*f(), Q)[0]) ** 2))
         for f, Q in ((entradas_nominal, Q_NOMINAL),
                      (entradas_identificado, Q_IDENT))]
    print(f"{n:3d} (~{n * 3.6:4.0f} s)    {r[0]:10.2f} m {r[1]:14.2f} m")
corr[:] = False
corr[::N_CORR] = True
teste = ~corr

# %% Consistencia: inovacao normalizada do EKF identificado
inov = casos["EKF identificado"][1]
nis = np.mean(np.sum(inov ** 2, axis=1))
NL = 15
r_x, r_y = io.fac(inov[:, 0], NL), io.fac(inov[:, 1], NL)
banda = 1.96 / np.sqrt(len(inov))
print(f"\nInovacao (EKF identificado): {len(inov)} amostras, NIS medio = {nis:.2f}"
      f" (ideal 2), r(1) = {r_x[1]:.2f} / {r_y[1]:.2f} (banda +-{banda:.2f})")
inov_n = casos["EKF nominal"][1]
print(f"Inovacao (EKF nominal):      NIS medio = "
      f"{np.mean(np.sum(inov_n ** 2, axis=1)):.2f}")

fig, ax = plt.subplots(figsize=(LARG, 1.8))
ax.stem(np.arange(1, NL + 1) - 0.1, r_x[1:], basefmt=" ", markerfmt="C0.",
        linefmt="C0-", label="x")
ax.stem(np.arange(1, NL + 1) + 0.1, r_y[1:], basefmt=" ", markerfmt="C1.",
        linefmt="C1-", label="y")
ax.axhspan(-banda, banda, color="gray", alpha=0.3)
ax.set_xlabel("Atraso (correções)")
ax.set_ylabel("FAC da inovação")
ax.legend(fontsize=6)
fig.savefig(io.FIGS / "ekf_inovacao.pdf")

# %% Figuras: trajetoria e erro ao longo do tempo
# Trajetoria alta e estreita: figura baixa com a legenda ao lado do mapa,
# para caber numa coluna sem precisar ser ampliada no LaTeX.
fig, ax = plt.subplots(figsize=(LARG, 2.4))
j = (gt[:, 0] >= grade[0]) & (gt[:, 0] <= grade[-1])
ax.plot(gt[j, 1], gt[j, 2], color="0.6", lw=1.5, label="Referência")
for nome, cor in [("EKF nominal", "C1"), ("EKF identificado", "C0")]:
    est = casos[nome][0]
    ax.plot(est[:, 0], est[:, 1], cor, lw=0.7, label=nome)
ax.plot(*pose_nos[corr, :2].T, "k.", ms=2, label="correções do SLAM")
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.savefig(io.FIGS / "ekf_trajetoria.pdf")

fig, ax = plt.subplots(figsize=(LARG, 2.0))
tt = (nos_val[teste] - nos_val[0]) / 60
for nome, (_, _, e) in casos.items():
    ax.semilogy(tt, e, lw=0.8, label=nome)
ax.set_xlabel("Tempo (min)")
ax.set_ylabel("Erro de posição (m)")
ax.legend(fontsize=6)
fig.savefig(io.FIGS / "ekf_erro.pdf")
print(f"\nFiguras salvas em {io.FIGS}")