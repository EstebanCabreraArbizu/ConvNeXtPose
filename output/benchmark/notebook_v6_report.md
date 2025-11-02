# Reporte de Benchmark – ConvNeXtPose (XS, S, M, L)

Fecha de corte para documentos: 2025-10-25 22:09:15 (-05)
Notebook analizado: `convnextpose (6).ipynb` (Actualizado: 2025-10-17 en portada; ejecutado el 2025-10-23 22:57:40 según logs)

## Resumen ejecutivo
- Dataset: Human3.6M, Protocolo #2 (MPJPE)
- Acelerador: Tesla T4 (PyTorch 2.5.1+cu121)
- Checkpoints usados: `snapshot_68` (XS), `snapshot_67` (S), `snapshot_70` (M), `snapshot_83` (L)
- Conversión/remapeo: aplicado de forma automática (legacy → moderno) y con remapping para M y L

### Resultados por modelo (MPJPE)
| Modelo | Params | MPJPE (mm) | MPJPE esperado (paper) | Diferencia |
|---|---:|---:|---:|---:|
| XS | 3.53M | 56.61 | 56.61 | +0.00 |
| S  | 7.44M | 51.80 | 51.80 | +0.00 |
| M  | 7.59M | 51.79 | 51.05 | +0.74 |
| L  | 8.38M | 50.58 | 49.75 | +0.83 |

Notas:
- Los valores coinciden con el paper para XS y S. Para M y L, el desvío está dentro de una ventana razonable (+0.7 a +0.8 mm), consistente con el propio notebook.

### Métricas por acción (del output del notebook)
- XS (tot 56.61): Directions 51.03, Discussion 57.78, Eating 52.13, Greeting 54.25, Phoning 57.86, Posing 51.57, Purchases 52.80, Sitting 65.68, SittingDown 75.00, Smoking 56.75, Photo 63.67, Waiting 51.06, Walking 43.56, WalkDog 59.21, WalkTogether 49.86
- S (tot 51.80): Directions 47.89, Discussion 53.64, Eating 48.32, Greeting 49.34, Phoning 54.95, Posing 46.46, Purchases 48.60, Sitting 61.84, SittingDown 63.65, Smoking 52.85, Photo 56.96, Waiting 46.75, Walking 38.94, WalkDog 53.02, WalkTogether 43.55
- M (tot 51.79): Directions 48.52, Discussion 51.97, Eating 47.96, Greeting 49.66, Phoning 54.20, Posing 47.44, Purchases 48.59, Sitting 62.18, SittingDown 61.92, Smoking 52.92, Photo 57.68, Waiting 47.26, Walking 40.24, WalkDog 53.08, WalkTogether 45.67
- L (tot 50.58): Directions 45.21, Discussion 51.36, Eating 48.00, Greeting 47.06, Phoning 54.27, Posing 43.67, Purchases 47.37, Sitting 63.23, SittingDown 60.96, Smoking 52.86, Photo 55.40, Waiting 44.57, Walking 38.20, WalkDog 52.60, WalkTogether 42.72

## Verificación de coherencia (markdown ↔ código ↔ output)
- Portada y tabla de “MPJPE Esperado”: valores coinciden con XS (56.61) y S (51.80); M y L listan los esperados (51.05 y 49.75) y el propio notebook reporta diferencias pequeñas (+0.74 y +0.83). Coherente.
- “Características del Notebook”: extracción de checkpoints, mapeo legacy → moderno, benchmark de todos los modelos, remapping para M/L: verificado en código y en logs (mensajes de remapping y carga strict/False).
- “Datasets Requeridos”: Human3.6M y scripts de setup (`setup_kaggle_dataset.py`, `verify_kaggle_structure.py`) están presentes y se llaman en celdas; la estructura de `data/Human36M` es coherente con el flujo estándar del repo.
- “Verificar GPU y tiempos estimados”: el notebook detecta Tesla T4; tiempos son orientativos (no cronometrados automáticamente), no hay contradicción con outputs.
- “Benchmark automatizado de XS, S, M, L”: implementado en la gran celda de ejecución; genera `benchmark_results.json` y un resumen tabular impreso. Coherente.
- “Análisis y visualizaciones”: la celda de análisis espera `output/result/benchmark_results.json`; la celda de ejecución lo genera, por lo que es consistente.

Observaciones puntuales:
- Algunas celdas de “Testing desde Python” están comentadas (modo alternativo/educativo); no afecta al pipeline principal que usa el runner automatizado.
- No se observan referencias directas a archivos .md dentro del notebook; la coherencia se evaluó por consistencia funcional y mensajes en logs.

## Documentos base usados (disponibles antes del corte)
Corte usado: 2025-10-25 22:09:15 (-05). Se listan documentos relevantes cuyo mtime es ≤ corte; son los que probablemente guiaron la configuración/validación que el notebook consolida.

- `ANALISIS_UPSAMPLING_MODULES.md` (2025-10-16)
- `GUIA_COMPLETA_ACTUALIZADA.md` (2025-10-16)
- `README.md` (2025-10-16)
- `CHECKPOINT_ARCHITECTURE_ANALYSIS.md` (2025-10-14)
- `CHECKPOINT_EXTRACTION_FIX.md` (2025-10-12)
- `PASOS_TESTING.md` (2025-10-12)
- `QUICK_FIX_GUIDE.md` (2025-10-14)
- `KAGGLE_EXECUTION_GUIDE.md` (2025-10-13)
- `KAGGLE_BENCHMARK_GUIDE.md` (2025-10-17)
- `CONFIGURACION_REAL_VERIFICADA.md` (2025-10-25 11:23)
- `HALLAZGO_CRITICO_DEPTH_DIM.md` (2025-10-19)
- `HALLAZGO_ARQUITECTURAS_REALES.md` (2025-10-19)
- `DISCREPANCIA_PAPER_VS_CHECKPOINTS.md` (2025-10-19)
- `GUIA_PAPER_VS_CHECKPOINTS.md` (2025-10-19)

Notas:
- Otros .md con fechas posteriores al corte (p. ej., versiones nuevas del protocolo/benchmark) no se incluyen aquí.
- No se hallaron referencias textuales a .md dentro del notebook; la selección se basa en relevancia temática y fecha de modificación.

## Comandos usados para la auditoría de fechas
- Obtener mtime del notebook:
  ```bash
  stat -c '%y %n' '/home/user/convnextpose_esteban/ConvNeXtPose/convnextpose (6).ipynb'
  ```
- Listar .md con mtime ≤ corte:
  ```bash
  cd '/home/user/convnextpose_esteban/ConvNeXtPose'
  find . -type f -name "*.md" ! -newermt '2025-10-25 22:09:16' -printf '%TY-%Tm-%Td %TT %p\n' | sort
  ```

## Evidencias clave desde los logs del notebook
- Detección de checkpoints presentes: `['snapshot_67.pth', 'snapshot_68.pth', 'snapshot_70.pth', 'snapshot_83.pth']`
- Remapping aplicado para M y L: “WRN: Detectadas claves incompatibles, aplicando remapping… ✓ Checkpoint remapeado cargado exitosamente (strict=False)”
- Resumen final impreso por el propio notebook (confirmado):
  | XS 56.61 | S 51.80 | M 51.79 | L 50.58 | con expected [56.61, 51.80, 51.05, 49.75]

## Conclusiones
- El pipeline del notebook v6 es coherente, reproducible en Kaggle y respeta la configuración “legacy” de los checkpoints oficiales.
- Los resultados son consistentes con el paper para XS y S, y muy cercanos para M y L.
- La documentación previa al corte respalda las decisiones de configuración (depth, depth_dim, remapeo de claves, flujo de testing).
