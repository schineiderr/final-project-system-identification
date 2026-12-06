# Identificação de modelos de movimento e de ruído para fusão de odometria por filtro de Kalman

Projeto final da disciplina Identificação de Sistemas (PPGEE/UFES, 2026/02), de Samuel Schineider Bucher. O repositório tem o código em Python, o artigo no formato do CBA e a apresentação em HTML.

## Estrutura

```
.
├── README.md
├── requirements.txt          bibliotecas Python usadas
├── .gitignore
├── codigo/
│   ├── nclt_io.py            leitura e pré-processamento dos dados do NCLT
│   ├── 01_explorar.py        exploração: taxa da referência independente e coerência
│   ├── 02_identificacao.py   bitola, ARX com viés, fator de escala, Q e R
│   ├── 03_ekf.py             EKF nominal x identificado, RMSE e NIS
│   └── 04_apresentacao.py    figuras e números de exemplo dos slides
├── artigo/
│   ├── main.tex              artigo em português (classe ifacconf, template do CBA)
│   ├── main.pdf              artigo compilado
│   ├── refs.bib
│   ├── ifacconf.cls
│   ├── ifacconf.bst
│   └── figs/                 figuras geradas pelos scripts 01 a 03
├── apresentacao/
│   ├── slides.pdf            apresentação
│   ├── slides.html           apresentação (arquivo fonte)
│   └── support_files/        figuras, fontes, KaTeX, logo, mapa do trabalho e exemplos.json
└── dados/
    └── LEIA-ME.md            onde colocar os dados do NCLT (não versionados)
```

## Requisitos

O código usa Python 3 com numpy, pandas, matplotlib e scipy:

```
pip install -r requirements.txt
```

Ele foi testado com Python 3.14.7, numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2 e scipy 1.18.1.

Para compilar o artigo, é preciso uma distribuição LaTeX com pdflatex e bibtex.

A apresentação abre em qualquer navegador, porque as fontes e o KaTeX estão no repositório.

## Dados de entrada

Os dados do NCLT ficam fora do repositório. Baixe três arquivos da sessão 2012-01-08 na página da base, https://robots.engin.umich.edu/nclt/:

| Conteúdo | Arquivo | Tamanho |
|---|---|---|
| Sensores (rodas, giroscópio, odometria) | https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/sensor_data/2012-01-08_sen.tar.gz | 114 MB |
| Pose de referência | https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ground_truth/groundtruth_2012-01-08.csv | 111 MB |
| Covariância dos nós do SLAM | https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/covariance/cov_2012-01-08.csv | 448 KB |

Extraia o `.tar.gz` e organize os arquivos:

```
dados/nclt/2012-01-08/wheels.csv
dados/nclt/2012-01-08/kvh.csv
dados/nclt/2012-01-08/odometry_mu_100hz.csv
dados/nclt/2012-01-08/groundtruth_2012-01-08.csv
dados/nclt/2012-01-08/cov_2012-01-08.csv
```

O código lê só esses cinco arquivos, e os outros arquivos do pacote de sensores podem ficar na pasta. Na primeira execução, `nclt_io.py` lê os CSVs e grava `dados/nclt/2012-01-08/cache.npz`. As execuções seguintes leem esse cache, que também fica fora do repositório.

## Como executar

Rode os scripts dentro da pasta `codigo/`, nesta ordem:

```
cd codigo
python 01_explorar.py
python 02_identificacao.py
python 03_ekf.py
python 04_apresentacao.py
```

O `02_identificacao.py` grava os modelos identificados em `codigo/modelos.npz`, que o 03 e o 04 leem. O 01 não depende dos outros.

| Script | Saídas | Print |
|---|---|---|
| `01_explorar.py` | `artigo/figs/explorar_coerencia.pdf`, `explorar_nos.pdf`, `explorar_espectro.pdf` | taxa dos nós do SLAM e coerência entre rodas, giroscópio e referência |
| `02_identificacao.py` | `codigo/modelos.npz`, `artigo/figs/arx_validacao.pdf`, `arx_residuos.pdf` | tabela das estruturas ARX (AIC, ajuste um passo à frente e em simulação), bitola, viés, `k_v`, Q e R |
| `03_ekf.py` | `artigo/figs/ekf_erro.pdf`, `ekf_trajetoria.pdf`, `ekf_inovacao.pdf` | RMSE dos quatro casos (odometria e EKF, nominal e identificado) e NIS de cada combinação de modelo e Q |
| `04_apresentacao.py` | `apresentacao/support_files/figs/*_slide.svg`, `apresentacao/support_files/exemplos.json` | os números usados nos exemplos de cálculo dos slides |

## Base de dados

N. Carlevaris-Bianco, A. K. Ushani e R. M. Eustice, "University of Michigan North Campus Long-Term Vision and Lidar Dataset", *International Journal of Robotics Research*, 2016. Os dados do NCLT são distribuídos sob a Open Database License.
