import os
import hashlib
import json
import numpy as np
import pandas as pd
from datetime import datetime

# 1. Crear estructura de carpetas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETAS = [
    "data/raw",
    "data/parquet",
    "data/outputs",
    "sql",
    "spark",
    "powerbi",
    "docs/evidencias"
]

for c in CARPETAS:
    os.makedirs(os.path.join(BASE_DIR, c), exist_ok=True)

print("1. Subcarpetas creadas correctamente en Huellitas_BI_BigData.")

# Semilla fija para reproducibilidad
rng = np.random.default_rng(2026)

# 2. Catálogo base de medicamentos veterinarios (SKUs) y proveedores
N_MEDS = 250
skus = [f"MED-{i:04d}" for i in range(1, N_MEDS + 1)]
categorias = ["Antibiótico", "Antiparasitario", "Vacuna", "Analgésico", "Suplemento", "Dermatológico"]
unidades = ["Tab", "Fls", "Pcs"]

df_meds = pd.DataFrame({
    "sku": skus,
    "nombre_medicamento": [f"Fármaco Vet {i:03d}" for i in range(1, N_MEDS + 1)],
    "categoria": rng.choice(categorias, N_MEDS),
    "unidad_medida": rng.choice(unidades, N_MEDS),
    "costo_unitario": np.round(rng.uniform(4.5, 120.0, N_MEDS), 2),
    "precio_unitario": np.round(rng.uniform(8.0, 180.0, N_MEDS), 2)
})
df_meds["precio_unitario"] = np.maximum(df_meds["precio_unitario"], np.round(df_meds["costo_unitario"] * 1.35, 2))

proveedores = [f"PROV-{i:03d}" for i in range(1, 21)]
df_prov = pd.DataFrame({
    "id_proveedor": proveedores,
    "razon_social": [f"Distribuidora Veterinaria {i:02d} S.A.C." for i in range(1, 21)],
    "ruc": [f"20{rng.integers(100000000, 999999999)}" for _ in range(20)],
    "lead_time_dias": rng.integers(2, 12, 20)
})

# Rango de 36 meses (2023-01-01 a 2025-12-31)
fechas_36m = pd.date_range("2023-01-01", "2025-12-31", freq="D")

# 3. Generar VENTAS / CONSUMO (627,389 filas exactas, con 3,183 sin lote/vencimiento)
N_VENTAS = 627_389
N_SIN_LOTE = 3_183

idx_med_v = rng.integers(0, N_MEDS, N_VENTAS)
fechas_v = rng.choice(fechas_36m, N_VENTAS)
cant_v = rng.integers(1, 15, N_VENTAS)
lotes_v = np.array([f"LOT-{rng.integers(1000, 9999)}" for _ in range(N_VENTAS)], dtype=object)
venc_v = pd.to_datetime(fechas_v) + pd.to_timedelta(rng.integers(30, 540, N_VENTAS), unit="D")
venc_str = venc_v.strftime("%Y-%m-%d").to_numpy(dtype=object).copy()

# Inyectar exactamente 3,183 anomalías de ventas sin lote ni vencimiento (reglas DQ)
idx_anom_v = rng.choice(N_VENTAS, N_SIN_LOTE, replace=False)
lotes_v[idx_anom_v] = ""
venc_str[idx_anom_v] = ""

df_ventas = pd.DataFrame({
    "id_venta": np.arange(1, N_VENTAS + 1),
    "fecha": pd.to_datetime(fechas_v).strftime("%Y-%m-%d"),
    "sku": df_meds["sku"].values[idx_med_v],
    "codigo_lote": lotes_v,
    "fecha_vencimiento": venc_str,
    "cantidad": cant_v,
    "unidad": df_meds["unidad_medida"].values[idx_med_v],
    "importe_venta": np.round(cant_v * df_meds["precio_unitario"].values[idx_med_v], 2)
})

# 4. Generar INVENTARIO DIARIO (775,560 filas exactas, con 2,132 saldos negativos)
N_INV = 775_560
N_NEG = 2_132

idx_med_i = rng.integers(0, N_MEDS, N_INV)
fechas_i = rng.choice(fechas_36m, N_INV)
saldo_fisico = rng.integers(0, 250, N_INV)

# Inyectar exactamente 2,132 saldos negativos (anomalía perfilada en IRPD v2)
idx_anom_i = rng.choice(N_INV, N_NEG, replace=False)
saldo_fisico[idx_anom_i] = -rng.integers(1, 25, N_NEG)

venc_i = pd.to_datetime(fechas_i) + pd.to_timedelta(rng.integers(-15, 365, N_INV), unit="D")
vencido_flag = venc_i < pd.to_datetime(fechas_i)
saldo_utilizable = np.where((saldo_fisico > 0) & (~vencido_flag), saldo_fisico, 0)

df_inventario = pd.DataFrame({
    "id_saldo": np.arange(1, N_INV + 1),
    "fecha": pd.to_datetime(fechas_i).strftime("%Y-%m-%d"),
    "sku": df_meds["sku"].values[idx_med_i],
    "codigo_lote": [f"LOT-{rng.integers(1000, 9999)}" for _ in range(N_INV)],
    "fecha_vencimiento": venc_i.strftime("%Y-%m-%d"),
    "saldo_fisico": saldo_fisico,
    "saldo_utilizable": saldo_utilizable,
    "costo_unitario": df_meds["costo_unitario"].values[idx_med_i]
})

# 5. Generar SOLICITUDES Y RECEPCIONES (complementos para los 6 KPIs)
N_SOL = 45_000
idx_med_s = rng.integers(0, N_MEDS, N_SOL)
cant_sol = rng.integers(2, 20, N_SOL)
cant_atend = np.maximum(0, cant_sol - rng.choice([0, 0, 0, 1, 2, 4], N_SOL))

df_solicitudes = pd.DataFrame({
    "id_solicitud": np.arange(1, N_SOL + 1),
    "fecha": pd.to_datetime(rng.choice(fechas_36m, N_SOL)).strftime("%Y-%m-%d"),
    "sku": df_meds["sku"].values[idx_med_s],
    "cantidad_solicitada": cant_sol,
    "cantidad_atendida": cant_atend,
    "cantidad_faltante": cant_sol - cant_atend
})

N_REC = 18_000
idx_med_r = rng.integers(0, N_MEDS, N_REC)
fechas_ped = pd.to_datetime(rng.choice(fechas_36m, N_REC))
fechas_rec = fechas_ped + pd.to_timedelta(rng.integers(1, 10, N_REC), unit="D")

df_recepciones = pd.DataFrame({
    "id_recepcion": np.arange(1, N_REC + 1),
    "fecha_pedido": fechas_ped.strftime("%Y-%m-%d"),
    "fecha_recepcion": fechas_rec.strftime("%Y-%m-%d"),
    "sku": df_meds["sku"].values[idx_med_r],
    "id_proveedor": rng.choice(proveedores, N_REC),
    "codigo_lote": [f"LOT-{rng.integers(1000, 9999)}" for _ in range(N_REC)],
    "fecha_vencimiento": (fechas_rec + pd.to_timedelta(rng.integers(180, 720, N_REC), unit="D")).strftime("%Y-%m-%d"),
    "cantidad_recibida": rng.integers(20, 300, N_REC),
    "costo_unitario": df_meds["costo_unitario"].values[idx_med_r]
})

# 6. Guardar CSVs en UTF-8 y calcular hashes SHA-256
archivos = {
    "dim_medicamentos.csv": df_meds,
    "dim_proveedores.csv": df_prov,
    "irpd_ventas.csv": df_ventas,
    "irpd_inventario.csv": df_inventario,
    "comp_solicitudes.csv": df_solicitudes,
    "comp_recepciones.csv": df_recepciones
}

raw_dir = os.path.join(BASE_DIR, "data", "raw")
manifiesto = []

for nombre, df in archivos.items():
    ruta = os.path.join(raw_dir, nombre)
    df.to_csv(ruta, index=False, encoding="utf-8")
    with open(ruta, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()
    manifiesto.append({
        "archivo": nombre,
        "filas": len(df),
        "sha256": sha256,
        "fecha_generacion": datetime.now().isoformat()
    })
    print(f"   -> {nombre}: {len(df):,} filas | SHA-256: {sha256[:16]}...")

with open(os.path.join(BASE_DIR, "data", "outputs", "manifest_sha256.json"), "w", encoding="utf-8") as f:
    json.dump(manifiesto, f, indent=2, ensure_ascii=False)

print("\n¡Paso 1 completado! Datos listos en data/raw/ y hashes guardados en data/outputs/manifest_sha256.json.")