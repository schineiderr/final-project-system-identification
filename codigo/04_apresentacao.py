"""04 - Numeros e figuras da apresentacao (apresentacao/slides.html).

Gera, a partir dos mesmos dados e modelos do 02 e do 03:
  - apresentacao/support_files/exemplos.json: valores reais usados nos
    exemplos de calculo dos slides (MQ da bitola, uma predicao do ARX, k_v,
    sigma_v e um ciclo completo do EKF);
  - apresentacao/support_files/figs/*_slide.svg: figuras com fonte maior,
    para projetar, nas cores da identidade visual da UFES.
A figura explorar_coerencia.svg dos slides vem do 01_explorar.py (versao em
PDF do artigo convertida para SVG), e nao e gerada aqui.
"""

# %% Imports e carga
import json
import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

import nclt_io as io

APRES = io.RAIZ / "apresentacao" / "support_files"
FIGS = APRES / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
# Paleta da identidade visual da UFES: azul da logo; laranja e verde institucionais
AZUL, LARANJA, CINZA, VERDE = "#234379", "#d53d18", "#9aa0a6", "#00702a"

io.estilo_figuras()                       # locale pt_BR (virgula decimal)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "legend.fontsize": 11,
                     "svg.fonttype": "none", "font.family": "sans-serif"})

S = io.carregar_sessao("2012-01-08")
wheels, kvh, gt, nos = S["wheels"], S["kvh"], S["gt"], S["nos"]
M = np.load(Path(__file__).with_name("modelos.npz"))
FS, TS = int(M["FS"]), 1 / float(M["FS"])
na, nb, nk, theta = int(M["na"]), int(M["nb"]), int(M["nk"]), M["theta"]
b_nom, k_v, R = float(M["b_estatico"]), float(M["k_v"]), M["R"]
T_CORTE = float(M["T_CORTE"])

grade = io.grade_uniforme(FS, wheels[:, 0], kvh[:, 0], gt[:, 0])
t = grade[:-1]
v_w, u = io.rodas_para_v_dw(wheels, grade)
y = io.guinada_giroscopio(kvh, grade)
est = t < T_CORTE
ex = {}                                   # exemplos para os slides


def salvar(fig, nome):
    fig.savefig(FIGS / f"{nome}.svg")
    plt.close(fig)


# %% Exemplo 1: MQ da bitola (um parametro)
ue, ye = u[est], y[est]
k_curva = int(np.argmax(np.abs(ue)))                  # instante de curva forte
linhas = [k_curva - 40, k_curva, k_curva + 40]
ex["bitola"] = {
    "N": int(est.sum()),
    "soma_u2": float(ue @ ue), "soma_uy": float(ue @ ye), "b": b_nom,
    "amostras": [{"du": float(ue[k]), "w": float(ye[k]),
                  "du_w": float(ue[k] * ye[k]), "du2": float(ue[k] ** 2)} for k in linhas],
}

# %% Exemplo 2: uma predicao do ARX (FIR com vies), numa curva da validacao
val = ~est
uv, vv, yv = u[val], v_w[val], y[val]
andando = np.flatnonzero((vv > 1.0) & (np.arange(len(vv)) > 100))
k2 = int(andando[np.argmax(np.abs(uv[andando]))])        # curva com o robo andando
b1, b2, b3, d = theta
ex["arx"] = {
    "theta": [float(x) for x in theta],
    "du": [float(uv[k2]), float(uv[k2 - 1]), float(uv[k2 - 2])],
    "v": float(vv[k2]),
    "termos": [float(b1 * uv[k2]), float(b2 * uv[k2 - 1]), float(b3 * uv[k2 - 2]),
               float(d * vv[k2])],
    "w_arx": float(b1 * uv[k2] + b2 * uv[k2 - 1] + b3 * uv[k2 - 2] + d * vv[k2]),
    "w_nom": float(-uv[k2] / b_nom),
    "w_gyro": float(yv[k2]),
}

# %% Exemplos 3 e 4: k_v e sigma_v com os nos do SLAM (mesmo calculo do 02)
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
res_d = d_ref - k_v * d_prev
dT = np.diff(nos_est)
i3 = int(np.argmin(np.abs(np.linalg.norm(d_prev, axis=1) - 4.5)))   # intervalo tipico
contrib = np.sum(res_d ** 2, axis=1) / 2 / (TS * dT)
ex["kv"] = {
    "M": int(len(d_prev)),
    "soma_dw_dr": float(np.sum(d_prev * d_ref)), "soma_dw_dw": float(np.sum(d_prev ** 2)),
    "k_v": k_v,
    "dw": [float(x) for x in d_prev[i3]], "dr": [float(x) for x in d_ref[i3]],
    "r": [float(x) for x in res_d[i3]], "dT": float(dT[i3]),
    "contrib": float(contrib[i3]), "s2_v": float(np.mean(contrib)),
    "sigma_v": float(np.sqrt(np.mean(contrib))),
}

# %% Vies de rumo: residuo de rumo por intervalo, ARX com e sem o termo d*v
def simular_fir(th, u_, v_=None):
    ys = np.convolve(u_, th[:nb])[:len(u_)]
    return ys + (th[-1] * v_ if v_ is not None else 0)


n0 = nb - 1
Phi = np.column_stack([ue[n0 - j:len(ue) - j] for j in range(nb)])
th_sem = np.linalg.lstsq(Phi, ye[n0:], rcond=None)[0]                # ARX sem d


def residuo_rumo(ys):
    th_int = np.r_[0, np.cumsum(ys * TS)]
    dth = np.diff(np.interp(nos_est, grade[:est.sum() + 1], th_int))
    return np.diff(np.interp(nos_est, gt[:, 0], np.unwrap(gt[:, 6]))) - dth


res_com = residuo_rumo(simular_fir(theta, ue, v_w[est]))
res_sem = residuo_rumo(simular_fir(th_sem, ue))
ex["vies"] = {"media_sem": float(res_sem.mean()), "media_com": float(res_com.mean()),
              "d": float(d), "graus_por_metro": float(np.degrees(abs(d))),
              "dif_raio_pct": float(abs(d) * b_nom * 100)}

fig, ax = plt.subplots(figsize=(7.2, 3.6))
bins = np.linspace(-0.25, 0.18, 44)
ax.hist(res_sem, bins, color=LARANJA, alpha=0.75, label="ARX sem o termo de viés")
ax.hist(res_com, bins, color=AZUL, alpha=0.75, label="ARX com o termo de viés")
for m, c in ((res_sem.mean(), LARANJA), (res_com.mean(), AZUL)):
    ax.axvline(m, color=c, lw=2.5, ls="--")
ax.set_xlabel("Erro de rumo acumulado entre dois nós do SLAM (rad)")
ax.set_ylabel("Nº de intervalos")
ax.legend(loc="upper left")
salvar(fig, "vies_rumo_slide")

# %% EKF (mesmo do 03), guardando um ciclo completo
nos_val = nos[(nos > T_CORTE) & (nos < wheels[-1, 0] - 1)]
gv = np.arange(nos_val[0], nos_val[-1], TS)
vw_v, u_v = io.rodas_para_v_dw(wheels, gv)
yaw_ref = np.unwrap(gt[:, 6])
pose = np.c_[np.interp(nos_val, gt[:, 0], gt[:, 1]), np.interp(nos_val, gt[:, 0], gt[:, 2]),
             np.interp(nos_val, gt[:, 0], yaw_ref)]
k_nos = np.minimum(((nos_val - gv[0]) / TS).astype(int), len(u_v) - 1)
corr = np.zeros(len(nos_val), bool); corr[::5] = True
Q_NOM = np.diag([0.10 ** 2, 0.05 ** 2])
Q_ID = np.diag([float(M["s2_v"]), float(M["s2_w"])])


def entradas(nominal):
    if nominal:
        return vw_v, -u_v / b_nom
    w = np.convolve(u_v, theta[:nb])[:len(u_v)] + d * vw_v
    w[:nb - 1] = 0
    return k_v * vw_v, w


def ekf(v, w, Q, corrigir=True, registrar=None):
    x = pose[0].copy()
    P = np.diag([R[0, 0], R[1, 1], 1e-4])
    H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    est_, Ps, log = np.zeros((len(v), 3)), np.zeros((len(v), 3, 3)), {}
    i_no = 1
    for k in range(len(v)):
        c, s = np.cos(x[2]), np.sin(x[2])
        F = np.array([[1, 0, -TS * v[k] * s], [0, 1, TS * v[k] * c], [0, 0, 1]])
        G = np.array([[TS * c, 0], [TS * s, 0], [0, TS]])
        x_ant, P_ant = x.copy(), P.copy()
        x = x + np.array([TS * v[k] * c, TS * v[k] * s, TS * w[k]])
        P = F @ P @ F.T + G @ Q @ G.T
        if registrar is not None and k == registrar[0]:          # 1o passo apos a correcao
            log["passo"] = dict(x0=x_ant, P0=P_ant, v=v[k], w=w[k], F=F, x1=x.copy(), P1=P.copy())
        while i_no < len(nos_val) and k_nos[i_no] == k:
            if corrigir and corr[i_no]:
                if registrar is not None and i_no == registrar[1]:
                    log["antes"] = dict(x=x.copy(), P=P.copy(), z=pose[i_no, :2].copy(),
                                        passos=int(k - registrar[0] + 1))
                nu = pose[i_no, :2] - H @ x
                Sk = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(Sk)
                x = x + K @ nu
                P = (np.eye(3) - K @ H) @ P
                if registrar is not None and i_no == registrar[1]:
                    log["depois"] = dict(nu=nu, S=Sk, K=K, x=x.copy(), P=P.copy(),
                                         nis=float(nu @ np.linalg.solve(Sk, nu)))
            i_no += 1
        est_[k], Ps[k] = x, P
    return est_, Ps, log


# ciclo registrado: da 3a para a 4a correcao, depois do transitorio inicial
i_corr = np.flatnonzero(corr)
i_a, i_b = i_corr[10], i_corr[11]
reg = (k_nos[i_a] + 1, i_b)
casos = {}
for nome, nominal, Q in (("nominal", True, Q_NOM), ("identificado", False, Q_ID)):
    casos[nome] = ekf(*entradas(nominal), Q, registrar=reg)
odo = {nome: ekf(*entradas(nominal), Q, corrigir=False)[0]
       for nome, nominal, Q in (("nominal", True, Q_NOM), ("identificado", False, Q_ID))}


def lista(a):
    return np.asarray(a, float).round(6).tolist()


ex["ekf"] = {}
for nome, (_, _, log) in casos.items():
    p, a, dp = log["passo"], log["antes"], log["depois"]
    ex["ekf"][nome] = {
        "Ts": TS, "x0": lista(p["x0"]), "v": float(p["v"]), "w": float(p["w"]),
        "x1": lista(p["x1"]), "P0_diag": lista(np.diag(p["P0"])), "P1_diag": lista(np.diag(p["P1"])),
        "passos": a["passos"], "dt": a["passos"] * TS,
        "x_pred": lista(a["x"]), "P_pred_diag": lista(np.diag(a["P"])), "z": lista(a["z"]),
        "nu": lista(dp["nu"]), "S": lista(dp["S"]), "K": lista(dp["K"]),
        "x_corr": lista(dp["x"]), "P_corr_diag": lista(np.diag(dp["P"])), "nis": dp["nis"],
    }
ex["ekf"]["R_diag"] = lista(np.diag(R))
ex["ekf"]["Q_id_diag"] = lista(np.diag(Q_ID))
ex["ekf"]["Q_nom_diag"] = lista(np.diag(Q_NOM))

# %% Figura: um ciclo do EKF (mapa ampliado entre duas correcoes)
fig, ax = plt.subplots(figsize=(6.4, 4.6))
k_ini, k_fim = k_nos[i_a] - 5, k_nos[i_b] + 60
jj = (gt[:, 0] >= gv[k_ini]) & (gt[:, 0] <= gv[k_fim])
ax.plot(gt[jj, 1], gt[jj, 2], color=CINZA, lw=5, alpha=0.6, label="Referência")
for nome, cor in (("nominal", LARANJA), ("identificado", AZUL)):
    e_ = casos[nome][0]
    ax.plot(e_[k_ini:k_fim, 0], e_[k_ini:k_fim, 1], color=cor, lw=2,
            label=f"EKF {nome}")
    a_ = casos[nome][2]["antes"]
    ax.plot(*a_["x"][:2], "o", color=cor, ms=8, mfc="white", mew=2)
    ax.annotate("", xy=casos[nome][2]["depois"]["x"][:2], xytext=a_["x"][:2],
                arrowprops=dict(arrowstyle="->", color=cor, lw=2))
    w_, v_ = np.linalg.eigh(a_["P"][:2, :2])
    ang = np.degrees(np.arctan2(v_[1, 1], v_[0, 1]))
    ax.add_patch(Ellipse(a_["x"][:2], 2 * 2 * np.sqrt(w_[1]), 2 * 2 * np.sqrt(w_[0]),
                         angle=ang, fill=False, ec=cor, lw=1.5, ls="--"))
ax.plot(*pose[[i_a, i_b], :2].T, "ks", ms=8, label="Correções do SLAM")
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="best", fontsize=10)
salvar(fig, "ciclo_ekf_slide")

# %% Figura: mapa da sessao inteira (estimacao x validacao)
fig, ax = plt.subplots(figsize=(6.6, 5.2))
je = gt[:, 0] < T_CORTE
ax.plot(gt[je, 1], gt[je, 2], color=AZUL, lw=1.4, label="Estimação (62 min)")
ax.plot(gt[~je, 1], gt[~je, 2], color=LARANJA, lw=1.4, label="Validação (31 min)")
ax.plot(gt[0, 1], gt[0, 2], "k^", ms=10, label="Partida")
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="lower left", fontsize=10)
salvar(fig, "sessao_mapa_slide")

# %% Figura: fusao de duas gaussianas (exemplo 1D do filtro de Kalman)
xs = np.linspace(4, 18, 400)
g = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
mp, sp, mz, sz = 10.0, 2.0, 12.0, 1.0
K1 = sp ** 2 / (sp ** 2 + sz ** 2)
mf, sf = mp + K1 * (mz - mp), np.sqrt((1 - K1) * sp ** 2)
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.fill_between(xs, g(mp, sp), color=LARANJA, alpha=0.35, label="Predição: 10 m ± 2 m")
ax.fill_between(xs, g(mz, sz), color=VERDE, alpha=0.35, label="Medida: 12 m ± 1 m")
ax.plot(xs, g(mf, sf), color=AZUL, lw=3, label=f"Fusão: {mf:.1f} m ± {sf:.2f} m".replace(".", ","))
ax.set_xlabel("Posição (m)"); ax.set_yticks([])
ax.legend(loc="upper left", fontsize=10)
salvar(fig, "kalman_1d_slide")

# %% Figuras de resultado com fonte de slide
# Validacao do ARX (60 s)
yv_arx = simular_fir(theta, uv, vv)
tv = t[val] - t[val][0]
jw = (tv > 600) & (tv < 640)
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.plot(tv[jw], yv[jw], "k", lw=1.6, label="Giroscópio (medido)")
ax.plot(tv[jw], -uv[jw] / b_nom, color=LARANJA, lw=1.3, label="Uniciclo nominal (63,3%)")
ax.plot(tv[jw], yv_arx[jw], color=AZUL, lw=1.3, label="ARX + viés (68,1%)")
ax.set_xlabel("Tempo (s)"); ax.set_ylabel("Taxa de guinada (rad/s)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10, ncol=3, frameon=False)
salvar(fig, "arx_validacao_slide")

# Erro de posicao ao longo do tempo
teste = ~corr
tt = (nos_val[teste] - nos_val[0]) / 60
fig, ax = plt.subplots(figsize=(7.4, 3.6))
for rot, e_, cor, ls in (("Só odometria, nominal", odo["nominal"], LARANJA, ":"),
                         ("Só odometria, identificado", odo["identificado"], AZUL, ":"),
                         ("EKF nominal", casos["nominal"][0], LARANJA, "-"),
                         ("EKF identificado", casos["identificado"][0], AZUL, "-")):
    err = np.hypot(*(e_[k_nos, :2] - pose[:, :2]).T)[teste]
    ax.semilogy(tt, err, color=cor, ls=ls, lw=1.6 if ls == "-" else 2.2, label=rot)
ax.set_xlabel("Tempo (min)"); ax.set_ylabel("Erro de posição (m)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10, ncol=2, frameon=False)
salvar(fig, "ekf_erro_slide")

# Trajetoria completa com os dois EKF
jv = (gt[:, 0] >= gv[0]) & (gt[:, 0] <= gv[-1])     # trecho de validacao da referencia
fig, ax = plt.subplots(figsize=(4.6, 6.4))
ax.plot(gt[jv, 1], gt[jv, 2], color=CINZA, lw=4, alpha=0.7, label="Referência")
ax.plot(casos["nominal"][0][:, 0], casos["nominal"][0][:, 1], color=LARANJA, lw=1.2,
        label="EKF nominal")
ax.plot(casos["identificado"][0][:, 0], casos["identificado"][0][:, 1], color=AZUL, lw=1.4,
        label="EKF identificado")
ax.plot(*pose[corr, :2].T, "k.", ms=4, label="Correções do SLAM")
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="lower right", fontsize=9)
salvar(fig, "ekf_trajetoria_slide")

# FAC da inovacao normalizada (EKF identificado): so os numeros, para as limitacoes
_, _, _ = casos["identificado"]
inov = []
v_, w_ = entradas(False)


def inovacoes(v, w, Q):
    x = pose[0].copy(); P = np.diag([R[0, 0], R[1, 1], 1e-4]); H = np.eye(2, 3)
    out, i_no = [], 1
    for k in range(len(v)):
        c, s = np.cos(x[2]), np.sin(x[2])
        F = np.array([[1, 0, -TS * v[k] * s], [0, 1, TS * v[k] * c], [0, 0, 1]])
        G = np.array([[TS * c, 0], [TS * s, 0], [0, TS]])
        x = x + np.array([TS * v[k] * c, TS * v[k] * s, TS * w[k]])
        P = F @ P @ F.T + G @ Q @ G.T
        while i_no < len(nos_val) and k_nos[i_no] == k:
            if corr[i_no]:
                nu = pose[i_no, :2] - H @ x; Sk = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(Sk); x = x + K @ nu; P = (np.eye(3) - K @ H) @ P
                out.append(nu / np.sqrt(np.diag(Sk)))
            i_no += 1
    return np.array(out)


inov = inovacoes(v_, w_, Q_ID)
NL = 15
rx, ry = io.fac(inov[:, 0], NL), io.fac(inov[:, 1], NL)
banda = 1.96 / np.sqrt(len(inov))
ex["inovacao"] = {"n": int(len(inov)), "banda": float(banda),
                  "rx1": float(rx[1]), "ry1": float(ry[1])}

# %% Salvar exemplos
with open(APRES / "exemplos.json", "w", encoding="utf-8") as f:
    json.dump(ex, f, indent=1, ensure_ascii=False)
print(json.dumps(ex, indent=1, ensure_ascii=False))
print(f"\nFiguras em {FIGS}")
