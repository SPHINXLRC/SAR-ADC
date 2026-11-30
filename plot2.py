import os
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# 1. CONFIGURAÇÕES
# =============================================================================
ARQUIVO = "Sample_hold.txt"    # Arquivo exportado do LTspice (time, V(vin), V(v_dac2))
fs = 2000.0                    # Mesmo .param fs usado no LTspice (Hz)
Ts = 1.0 / fs
T_ctrl = (Ts / 9.0) / 8.0      # Fim da janela de amostragem do Sample & Hold

Vref = 2.0                     # Tensão de referência do DAC (V)
N_BITS = 8
N_CODES = 2 ** N_BITS          # 256 códigos (0 a 255)
LSB = Vref / N_CODES           # 7.8125 mV

# Faixa de códigos para os painéis de zoom (ex.: (0, 16) ou (120, 136))
ZOOM_CODIGOS = (120, 136)

# Se True, ignora códigos vazios nas extremidades (ex.: rampa com offset inicial)
DESCARTAR_EXTREMOS_VAZIOS = False

# Opções de saída
SALVAR_FIGURAS = True
MOSTRAR_JANELAS = True
PASTA_SAIDA = "graficos_adc"
FORMATO = "png"                # "png", "pdf" ou "svg"
DPI = 300

# =============================================================================
# 2. LEITURA DO ARQUIVO E DETECÇÃO AUTOMÁTICA DAS COLUNAS
# =============================================================================
with open(ARQUIVO, "r", encoding="utf-8", errors="ignore") as f:
    header = f.readline().strip().split()

def encontrar_coluna(nomes, palavras_chave, fallback):
    for i, nome in enumerate(nomes):
        n_low = nome.lower()
        if any(p in n_low for p in palavras_chave):
            return i
    return fallback

col_vin = encontrar_coluna(header, ["vin"], 1)
col_dac = encontrar_coluna(header, ["v_dac2", "dac2", "code"], 2)
if col_vin == col_dac:
    col_vin, col_dac = 1, 2

print("Colunas detectadas:", header)
print(f" -> Entrada (Vin): coluna {col_vin} ({header[col_vin]})")
print(f" -> Saída (ADC):   coluna {col_dac} ({header[col_dac]})")

data = np.loadtxt(ARQUIVO, skiprows=1)
t = data[:, 0]
vin_raw = data[:, col_vin]
vdac2_raw = data[:, col_dac]

# =============================================================================
# 3. REAMOSTRAGEM SINCRONIZADA (1 AMOSTRA POR CICLO Ts, COMPENSANDO LATÊNCIA)
# =============================================================================
n_ciclos = int(t[-1] / Ts) - 1
n = np.arange(0, n_ciclos)

# Vin amostrado no fim de ctrl do ciclo n -> código lido no meio do ciclo n+1
# (Se a curva de transferência aparecer deslocada em 1 ciclo, troque 1.5 por 0.5 ou 2.5)
t_vin = n * Ts + T_ctrl
t_code = (n + 1.5) * Ts

idx_vin = np.clip(np.searchsorted(t, t_vin, side="right") - 1, 0, len(t) - 1)
idx_code = np.clip(np.searchsorted(t, t_code, side="right") - 1, 0, len(t) - 1)

vin_samp = vin_raw[idx_vin]
vout_raw = vdac2_raw[idx_code]

# Código digital medido e saída analógica reconstruída
codes = np.clip(np.rint(vout_raw * (N_CODES / Vref)).astype(int), 0, N_CODES - 1)
vout_medido = codes * LSB

# Referência ideal de um SAR ADC de 8 bits (transições em k * LSB)
codes_ideal = np.clip(np.floor(vin_samp / LSB).astype(int), 0, N_CODES - 1)
vout_ideal = codes_ideal * LSB

# =============================================================================
# 4. CÁLCULO DE HISTOGRAMA, DNL, INL, OFFSET, GANHO E ERRO DE QUANTIZAÇÃO
# =============================================================================
H = np.bincount(codes, minlength=N_CODES)

if DESCARTAR_EXTREMOS_VAZIOS:
    nz = np.where(H > 0)[0]
    k_min = max(1, int(nz[0]) + 1)
    k_max = min(N_CODES - 2, int(nz[-1]) - 1)
else:
    k_min, k_max = 1, N_CODES - 2

k_int = np.arange(k_min, k_max + 1)
H_int = H[k_min:k_max + 1]
H_avg = np.mean(H_int)

dnl = (H_int / H_avg) - 1.0
inl = np.cumsum(dnl)
missing = k_int[H_int == 0]

# Tensões de transição T[k] para erro de offset e ganho
T_meas = np.full(N_CODES, np.nan)
for k in range(1, N_CODES):
    pos = np.where(codes >= k)[0]
    if len(pos) > 0 and pos[0] > 0:
        T_meas[k] = 0.5 * (vin_samp[pos[0] - 1] + vin_samp[pos[0]])

offset_lsb = (T_meas[1] - LSB) / LSB
gain_err_lsb = ((T_meas[N_CODES - 1] - T_meas[1]) - (N_CODES - 2) * LSB) / LSB

# Erro de quantização em LSB: e_q = (V_out - V_in) / LSB
erro_medido_full = (vout_medido - vin_samp) / LSB
erro_ideal_full = (vout_ideal - vin_samp) / LSB

# Avalia estatísticas apenas dentro da faixa nominal [0, Vref]
mask_nom = (vin_samp >= 0.0) & (vin_samp <= Vref)
erro_medido_nom = erro_medido_full[mask_nom]
erro_ideal_nom = erro_ideal_full[mask_nom]
desvio_codigo_nom = codes[mask_nom] - codes_ideal[mask_nom]

sigma_teorico = 1.0 / np.sqrt(12.0)   # ~0.2887 LSB

print("\n--- Resumo de Desempenho Estático ---")
print(f"Amostras totais: {len(codes)} | Média por código (H_avg): {H_avg:.2f}")
print(f"Código 0: {H[0]} amostras | Código 255: {H[255]} amostras")
print(f"Faixa DNL/INL: códigos {k_min} a {k_max}")
print(f"DNL: min = {dnl.min():+.3f} LSB | max = {dnl.max():+.3f} LSB")
print(f"INL: min = {inl.min():+.3f} LSB | max = {inl.max():+.3f} LSB")
print(f"Erro de Offset (vs 1 LSB): {offset_lsb:+.3f} LSB")
print(f"Erro de Ganho:             {gain_err_lsb:+.3f} LSB")
print(f"Missing codes ({len(missing)}): {missing.tolist() if len(missing) > 0 else 'Nenhum'}")
print("\n--- Erro de Quantização (faixa 0 a Vref) ---")
print(f"Medido -> média: {np.mean(erro_medido_nom):+.3f} LSB | std (RMS AC): {np.std(erro_medido_nom):.3f} LSB | min/max: [{erro_medido_nom.min():+.3f}, {erro_medido_nom.max():+.3f}] LSB")
print(f"Ideal  -> média: {np.mean(erro_ideal_nom):+.3f} LSB | std (RMS AC): {np.std(erro_ideal_nom):.3f} LSB (teórico: {sigma_teorico:.3f} LSB)")
print(f"Desvio máximo de código (Medido - Ideal): {np.max(np.abs(desvio_codigo_nom))} LSB")

# =============================================================================
# 5. GERAÇÃO DOS GRÁFICOS SEPARADOS
# =============================================================================
if SALVAR_FIGURAS:
    os.makedirs(PASTA_SAIDA, exist_ok=True)

def salvar(fig, nome):
    if SALVAR_FIGURAS:
        caminho = os.path.join(PASTA_SAIDA, f"{nome}.{FORMATO}")
        fig.savefig(caminho, dpi=DPI, bbox_inches="tight")
        print(f"Salvo: {caminho}")

c_ini, c_fim = ZOOM_CODIGOS
v_ini, v_fim = c_ini * LSB, (c_fim + 1) * LSB
mask_z = (vin_samp >= v_ini) & (vin_samp <= v_fim)
t_ms = t_vin * 1e3

# -----------------------------------------------------------------------------
# FIGURA 1: DNL
# -----------------------------------------------------------------------------
fig1, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(k_int, dnl, linewidth=1.2, color="tab:blue", label="DNL medida")
ax.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax.axhline(0.5, color="r", linestyle=":", linewidth=0.9, label="Limite ±0,5 LSB")
ax.axhline(-0.5, color="r", linestyle=":", linewidth=0.9)
if len(missing) > 0:
    ax.scatter(
        missing, np.full_like(missing, -1.0, dtype=float),
        color="red", s=20, zorder=5, label=f"Missing codes ({len(missing)})"
    )
ax.set_title(f"Não Linearidade Diferencial (DNL) — min: {dnl.min():+.3f} LSB | max: {dnl.max():+.3f} LSB")
ax.set_xlabel("Código Digital (k)")
ax.set_ylabel("DNL (LSB)")
ax.set_xlim(0, N_CODES - 1)
ax.grid(True, alpha=0.3)
ax.legend()
fig1.tight_layout()
salvar(fig1, "01_dnl")

# -----------------------------------------------------------------------------
# FIGURA 2: INL
# -----------------------------------------------------------------------------
fig2, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(k_int, inl, linewidth=1.2, color="tab:orange", label="INL medida (endpoint)")
ax.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax.axhline(0.5, color="r", linestyle=":", linewidth=0.9, label="Limite ±0,5 LSB")
ax.axhline(-0.5, color="r", linestyle=":", linewidth=0.9)
ax.set_title(f"Não Linearidade Integral (INL) — min: {inl.min():+.3f} LSB | max: {inl.max():+.3f} LSB")
ax.set_xlabel("Código Digital (k)")
ax.set_ylabel("INL (LSB)")
ax.set_xlim(0, N_CODES - 1)
ax.grid(True, alpha=0.3)
ax.legend()
fig2.tight_layout()
salvar(fig2, "02_inl")

# -----------------------------------------------------------------------------
# FIGURA 3: Entrada vs. Saída no Tempo (Medido vs. Ideal)
# -----------------------------------------------------------------------------
fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

ax1.plot(t_ms, vin_samp, color="black", linewidth=1.3, label="Entrada analógica ($V_{in}$)")
ax1.step(t_ms, vout_ideal, where="post", color="tab:green", linestyle="--", linewidth=1.1, label="Saída ADC ideal (8 bits)")
ax1.step(t_ms, vout_medido, where="post", color="tab:blue", linewidth=1.1, alpha=0.85, label="Saída ADC medido ($V_{out}$)")
ax1.set_title("Comparação Temporal: Entrada vs. Saída Medida e Ideal (Escala Completa)")
ax1.set_xlabel("Tempo (ms)")
ax1.set_ylabel("Tensão (V)")
ax1.grid(True, alpha=0.3)
ax1.legend()

if np.any(mask_z):
    ax2.plot(t_ms[mask_z], vin_samp[mask_z], color="black", linewidth=1.3, label="Entrada analógica ($V_{in}$)")
    ax2.step(t_ms[mask_z], vout_ideal[mask_z], where="post", color="tab:green", linestyle="--", linewidth=1.4, label="Saída ADC ideal (8 bits)")
    ax2.step(t_ms[mask_z], vout_medido[mask_z], where="post", color="tab:blue", linewidth=1.4, label="Saída ADC medido ($V_{out}$)")
    ax2.set_title(f"Zoom Temporal (Códigos {c_ini} a {c_fim})")
    ax2.set_xlabel("Tempo (ms)")
    ax2.set_ylabel("Tensão (V)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

fig3.tight_layout()
salvar(fig3, "03_entrada_vs_saida_tempo")

# -----------------------------------------------------------------------------
# FIGURA 4: Curva de Transferência (Completa + Zoom) — Medido vs. Ideal
# -----------------------------------------------------------------------------
fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot([0, Vref], [0, N_CODES], color="black", linestyle="--", linewidth=1.0, label="Reta ideal ($V_{in}/\\mathrm{LSB}$)")
ax1.step(vin_samp, codes_ideal, where="post", color="tab:green", linestyle=":", linewidth=1.1, label="ADC ideal (8 bits)")
ax1.step(vin_samp, codes, where="post", color="tab:blue", linewidth=1.2, label="SAR ADC medido")
ax1.set_title("Curva de Transferência Completa")
ax1.set_xlabel("$V_{in}$ amostrado (V)")
ax1.set_ylabel("Código Digital")
ax1.set_xlim(0, max(Vref, vin_samp.max()))
ax1.set_ylim(-2, N_CODES + 2)
ax1.grid(True, alpha=0.3)
ax1.legend()

if np.any(mask_z):
    ax2.plot([v_ini, v_fim], [c_ini, c_fim + 1], color="black", linestyle="--", linewidth=1.0, label="Reta ideal")
    ax2.step(vin_samp[mask_z], codes_ideal[mask_z], where="post", color="tab:green", linestyle=":", linewidth=1.5, label="ADC ideal (8 bits)")
    ax2.step(vin_samp[mask_z], codes[mask_z], where="post", color="tab:blue", linewidth=1.5, label="SAR ADC medido")
    ax2.set_title(f"Zoom na Curva de Transferência (Códigos {c_ini} a {c_fim})")
    ax2.set_xlabel("$V_{in}$ amostrado (V)")
    ax2.set_ylabel("Código Digital")
    ax2.set_yticks(np.arange(c_ini, c_fim + 2, 1))
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend()

fig4.tight_layout()
salvar(fig4, "04_curva_transferencia")

# -----------------------------------------------------------------------------
# FIGURA 5: Erro de Quantização — Medido vs. Ideal
# -----------------------------------------------------------------------------
fig5, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 9))

ax1.axhspan(-1.0, 0.0, color="tab:green", alpha=0.12, label="Faixa ideal de quantização [-1, 0] LSB")
ax1.plot(vin_samp[mask_nom], erro_medido_nom, color="tab:red", linewidth=0.9, label="Erro medido ($V_{out} - V_{in}$)")
ax1.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
ax1.axhline(-1.0, color="k", linestyle="--", linewidth=0.8)
ax1.set_title("Erro de Quantização em Toda a Faixa Nominal ($0$ a $V_{ref}$)")
ax1.set_xlabel("$V_{in}$ amostrado (V)")
ax1.set_ylabel("Erro (LSB)")
ax1.set_xlim(0, Vref)
ax1.grid(True, alpha=0.3)
ax1.legend()

if np.any(mask_z):
    ax2.plot(vin_samp[mask_z], erro_ideal_full[mask_z], color="tab:green", linestyle="--", linewidth=1.3, label="Erro de quantização ideal")
    ax2.plot(vin_samp[mask_z], erro_medido_full[mask_z], color="tab:red", linewidth=1.3, label="Erro de quantização medido")
    ax2.axhline(0.0, color="k", linestyle=":", linewidth=0.8)
    ax2.axhline(-1.0, color="k", linestyle=":", linewidth=0.8)
    ax2.set_title(f"Zoom do Erro de Quantização (Códigos {c_ini} a {c_fim})")
    ax2.set_xlabel("$V_{in}$ amostrado (V)")
    ax2.set_ylabel("Erro (LSB)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

lim_min = min(-1.2, np.percentile(erro_medido_nom, 0.5) - 0.1)
lim_max = max(0.2, np.percentile(erro_medido_nom, 99.5) + 0.1)
bins = np.linspace(lim_min, lim_max, 45)

ax3.hist(
    erro_medido_nom, bins=bins, density=True, alpha=0.65, color="tab:red",
    label=f"Medido (média={np.mean(erro_medido_nom):+.2f}, σ={np.std(erro_medido_nom):.3f} LSB)"
)
ax3.plot(
    [-1.0, -1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0],
    color="tab:green", linestyle="--", linewidth=1.8,
    label=f"Ideal uniforme [-1, 0] (média=-0,50, σ={sigma_teorico:.3f} LSB)"
)
ax3.set_title("Distribuição do Erro de Quantização (Faixa $0$ a $V_{ref}$)")
ax3.set_xlabel("Erro de Quantização (LSB)")
ax3.set_ylabel("Densidade")
ax3.grid(True, alpha=0.3)
ax3.legend()

fig5.tight_layout()
salvar(fig5, "05_erro_quantizacao")

if MOSTRAR_JANELAS:
    plt.show()
else:
    plt.close("all")
