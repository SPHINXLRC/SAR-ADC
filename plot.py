import numpy as np
import matplotlib.pyplot as plt

# --- Parâmetros da simulação (mesmos do LTspice) ---
fs = 2000      # ~694.444 Hz
Ts = 1.0 / fs
T_ctrl = (Ts / 9.0) / 8.0   # 20 us (fim da janela de amostragem do S&H)
Vref = 2.0
LSB = Vref / 256.0          # 7.8125 mV
arquivo = "Sample_hold.txt"

# 1. Carrega cabeçalho e dados (time, V(Vin), V(v_dac2))
with open(arquivo, "r") as f:
    header = f.readline().strip().split("\t")
print("Colunas exportadas:", header)

data = np.loadtxt(arquivo, skiprows=1)
t = data[:, 0]
vin_raw = data[:, 2]
vdac2_raw = data[:, 1]

# 2. Alinha cada amostra: Vin no fim de ctrl do ciclo n -> código lido no meio do ciclo n+1
n_ciclos = int(t[-1] / Ts) - 1
n = np.arange(0, n_ciclos)

t_vin = n * Ts + T_ctrl
t_code = (n + 1.5) * Ts

idx_vin = np.clip(np.searchsorted(t, t_vin, side="right") - 1, 0, len(t) - 1)
idx_code = np.clip(np.searchsorted(t, t_code, side="right") - 1, 0, len(t) - 1)

vin_samp = vin_raw[idx_vin]
codes = np.clip(np.rint(vdac2_raw[idx_code] * (256.0 / Vref)).astype(int), 0, 255)

# 3. DNL e INL pelo histograma (códigos internos 1..254, método endpoint)
H = np.bincount(codes, minlength=256)
k_int = np.arange(1, 255)
H_int = H[1:255]
H_avg = np.mean(H_int)

dnl = (H_int / H_avg) - 1.0
inl = np.cumsum(dnl)
missing = k_int[H_int == 0]

# 4. Erro de Offset e Ganho usando V(Vin) (tensões de transição T[1] e T[255])
T_meas = np.full(256, np.nan)
for k in range(1, 256):
    pos = np.where(codes >= k)[0]
    if len(pos) > 0 and pos[0] > 0:
        T_meas[k] = 0.5 * (vin_samp[pos[0] - 1] + vin_samp[pos[0]])

# No SAR sem deslocamento de 0.5 LSB, a transição ideal 0->1 ocorre em 1*LSB (7.8125 mV)
offset_lsb = (T_meas[1] - LSB) / LSB
gain_err_lsb = ((T_meas[255] - T_meas[1]) - 254.0 * LSB) / LSB

print(f"Amostras no código 0: {H[0]} | código 255: {H[255]}")
print(f"DNL: min = {dnl.min():+.3f} LSB | max = {dnl.max():+.3f} LSB")
print(f"INL: min = {inl.min():+.3f} LSB | max = {inl.max():+.3f} LSB")
print(f"Offset (vs 1 LSB): {offset_lsb:+.3f} LSB | Erro de Ganho: {gain_err_lsb:+.3f} LSB")
print(f"Missing codes ({len(missing)}): {missing if len(missing) > 0 else 'Nenhum'}")

# 5. Gráficos: Transferência, DNL e INL
fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8))

ax0.plot(vin_samp, codes, ".", markersize=1.5, label="SAR ADC medido")
ax0.plot([0, Vref], [0, 256], "--", linewidth=0.9, label="Ideal")
ax0.set_xlabel("Vin amostrado (V)")
ax0.set_ylabel("Código")
ax0.set_title("Curva de Transferência e Linearidade Estática (8 bits)")
ax0.grid(True, alpha=0.3)
ax0.legend()

ax1.plot(k_int, dnl, linewidth=1.2)
ax1.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax1.axhline(0.5, color="r", linestyle=":", linewidth=0.8, label="±0.5 LSB")
ax1.axhline(-0.5, color="r", linestyle=":", linewidth=0.8)
ax1.set_ylabel("DNL (LSB)")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(k_int, inl, linewidth=1.2, color="tab:orange")
ax2.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax2.axhline(0.5, color="r", linestyle=":", linewidth=0.8, label="±0.5 LSB")
ax2.axhline(-0.5, color="r", linestyle=":", linewidth=0.8)
ax2.set_xlabel("Código Digital (k)")
ax2.set_ylabel("INL (LSB)")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()

# 1. Imprime a contagem exata de amostras entre os códigos 120 e 139
print("Código : Amostras (H[k])")
for k in range(120, 140):
    print(f"  {k:3d}  : {H[k]:2d} {'<-- MISSING CODE' if H[k] == 0 else ''}")

# 2. Zoom da curva de transferência (códigos 120 a 138)
mask = (codes >= 118) & (codes <= 140)
plt.figure(figsize=(9, 4))
plt.step(vin_samp[mask], codes[mask], where="post", label="Medido")
plt.plot(vin_samp[mask], vin_samp[mask] * (256.0 / Vref), "--", label="Ideal")
plt.yticks(np.arange(118, 141, 1))
plt.grid(True, which="both", alpha=0.4)
plt.xlabel("Vin amostrado (V)")
plt.ylabel("Código")
plt.title("Zoom na Curva de Transferência (1 linha horizontal = 1 LSB)")
plt.legend()
plt.tight_layout()
plt.show()
