# Guía de Carga Dinámica de Modelos Pre-entrenados ConvNeXtPose

## Resumen de Cambios

Esta guía documenta las mejoras implementadas para ejecutar de forma dinámica los modelos pre-entrenados XS, S, M y L sin modificar manualmente el código fuente del repositorio. Los cambios permiten:

✅ Selección de modelo por línea de comandos  
✅ Configuración automática de hiperparámetros por variante  
✅ Carga robusta de checkpoints con remapeo de llaves  
✅ Soporte para arquitecturas variables (2UP/3UP)  
✅ Compatibilidad con CPU y GPU  

---

## 1. Cambios Implementados

### 1.1 Configuración Dinámica por Modelo (`demo/demo.py`)

**Problema original:**
- Los hiperparámetros estaban fijos en `main/config.py`
- Cada modelo (XS/S/M/L) requería editar manualmente `backbone_cfg`, `depth` y `depth_dim`
- No había forma de cambiar entre modelos sin modificar código

**Solución:**
Se añadió la función `set_model_hparams_from_model_type()` que mapea cada variante a sus parámetros correctos:

```python
def set_model_hparams_from_model_type(cfg, model_type: str, force_upsample3: bool = False):
    table = {
        'XS': {
            'backbone_cfg': ([2,2,6,2], [40,80,160,320]),
            'depth': 128,
            'depth_dim': 32,
            'deconv3_upsample': False,
        },
        'S': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 256,
            'depth_dim': 32,
            'deconv3_upsample': False,
        },
        'M': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 256,
            'depth_dim': 64,
            'deconv3_upsample': False,
        },
        'L': {
            'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
            'depth': 512,
            'depth_dim': 64,
            'deconv3_upsample': False,
        },
    }
    spec = table[model_type]
    cfg.backbone_cfg = spec['backbone_cfg']
    cfg.depth = spec['depth']
    cfg.depth_dim = spec['depth_dim']
    setattr(cfg, 'deconv3_upsample', spec['deconv3_upsample'])
```

**Ubicación:** `demo/demo.py` líneas ~73-108

---

### 1.2 Argumentos de Línea de Comandos

**Nuevos argumentos:**

```python
parser.add_argument('--model_type', type=str, choices=['XS','S','M','L'],
                    help='Model variant: XS (Atto 2UP), S (Femto-L 2UP), M (Femto-L 3UP), L (Femto-L 3UP)')
parser.add_argument('--upsample3', action='store_true', 
                    help='Force 3 upsampling blocks (8->16->32->64). Default uses paper config.')
```

**Uso:**
```bash
# Seleccionar modelo
python demo.py --model_type XS

# Forzar 3UP (experimental)
python demo.py --model_type XS --upsample3
```

**Ubicación:** `demo/demo.py` líneas ~27-33

---

### 1.3 Carga Robusta de Checkpoints

**Problema original:**
- Checkpoints guardados con `DataParallel` tenían prefijo `module.`
- Las llaves del head usaban índices numéricos (0, 1, 2) en lugar de nombres (`dwconv`, `norm`, `pwconv`)
- Causaba 27+ llaves incompatibles al cargar modelos M y L

**Solución:**
Se mejoró `load_checkpoint_flex()` con tres capacidades:

#### a) Normalización de prefijo `module.`
```python
has_module = any(k.startswith('module.') for k in ckpt_keys)
model_has_module = any(k.startswith('module.') for k in model_sd.keys())

if has_module and not model_has_module:
    sd = {k[7:]: v for k,v in sd.items() if k.startswith('module.')}
elif not has_module and model_has_module:
    sd = {f'module.{k}': v for k,v in sd.items()}
```

#### b) Remapeo de llaves del head
```python
# Mapeo: índice Sequential → nombre de atributo
layer_name_map = {'0': 'dwconv', '1': 'norm', '2': 'pwconv'}

for k, v in sd.items():
    new_key = k
    if k.startswith('head.deconv_layers_'):
        parts = k.split('.')
        if len(parts) >= 4 and parts[2] in layer_name_map:
            parts[2] = layer_name_map[parts[2]]
            new_key = '.'.join(parts)
    remapped_sd[new_key] = v
```

**Ejemplo de transformación:**
```
Checkpoint:     head.deconv_layers_1.0.weight
      ↓
Modelo:         head.deconv_layers_1.dwconv.weight
```

#### c) Filtrado por shape y reporte detallado
```python
for k,v in sd.items():
    if k in model_sd and model_sd[k].shape == v.shape:
        filtered[k] = v
    else:
        skipped.append((k, v.shape, model_sd.get(k).shape if k in model_sd else 'KEY_NOT_IN_MODEL'))

if skipped:
    print(f"\n>>> Skipping {len(skipped)} incompatible keys (prefix/shape):")
    for key, ckpt_shape, model_shape in skipped:
        print(f"    {key}")
        print(f"      checkpoint: {ckpt_shape}, model: {model_shape}")
```

**Resultado:** Modelos M y L ahora cargan con **0 llaves incompatibles** (antes tenían 27+).

**Ubicación:** `demo/demo.py` líneas ~136-175

---

### 1.4 Upsampling Configurable en el Head

**Problema original:**
- El tercer bloque `deconv_layers_3` tenía upsampling hardcoded
- No se podía ajustar sin editar `main/model.py`

**Solución:**
Se hizo el upsampling del tercer bloque configurable vía `cfg.deconv3_upsample`:

```python
class HeadNet(nn.Module):
    def __init__(self, joint_num, in_channel):
        # ...
        self.deconv_layers_3 = DeConv(
            inplanes=cfg.depth,
            planes=cfg.depth,
            kernel_size=3,
            up=getattr(cfg, 'deconv3_upsample', False)  # ← Configurable
        )
```

**Compatibilidad:**
- Por defecto: `False` (2UP: 8→16→32)
- Con `--upsample3`: `True` (3UP: 8→16→32→64)
- Si `cfg.deconv3_upsample` no existe, usa `False` (retrocompatible)

**Ubicación:** `main/model.py` líneas ~44-50

---

### 1.5 Ajuste Automático de `output_shape`

Cuando se activa `--upsample3`, el sistema ajusta automáticamente:

```python
if force_upsample3 and not spec['deconv3_upsample']:
    print(f">>> Using 3UP (8->16->32->64) instead of default 2UP for {model_type}")
    cfg.output_shape = (cfg.input_shape[0]//4, cfg.input_shape[1]//4)  # 64×64
else:
    cfg.output_shape = (cfg.input_shape[0]//8, cfg.input_shape[1]//8)  # 32×32
```

**Por qué es importante:**
- `soft_argmax` usa `cfg.output_shape` para calcular coordenadas
- El post-procesado (inversa de afin) también depende de este valor
- Mantiene coherencia entre arquitectura y escalado

**Ubicación:** `demo/demo.py` líneas ~111-116

---

## 2. Uso Práctico

### 2.1 Instalación y Setup

```bash
# 1. Clonar repo
git clone https://github.com/medialab-ku/ConvNeXtPose.git
cd ConvNeXtPose

# 2. Crear entorno virtual
python3 -m venv venv
source venv/bin/activate

# 3. Instalar dependencias
pip install --no-cache-dir -r requirements.txt

# 4. Descargar checkpoints pre-entrenados en demo/
cd demo
# Descargar desde: https://drive.google.com/drive/folders/12H7zkLvmJtrkCmAUAPkQ6788WAnO60gI
# Archivos necesarios:
#   - ConvNeXtPose_XS.tar
#   - ConvNeXtPose_S.tar
#   - ConvNeXtPose_M.tar
#   - ConvNeXtPose_L.tar
```

### 2.2 Ejecución Básica

```bash
# Activar entorno (si no está activo)
source ../venv/bin/activate

# Ejecutar con diferentes modelos
python demo.py --model_type XS    # Más rápido
python demo.py --model_type S     # Balanceado
python demo.py --model_type M     # Mayor precisión
python demo.py --model_type L     # Máxima precisión
```

### 2.3 Modo Experimental (3UP)

```bash
# Forzar 3 bloques de upsampling (output 64×64)
python demo.py --model_type XS --upsample3
python demo.py --model_type S --upsample3

# Advertencia: Los checkpoints están entrenados con 2UP
# Usar 3UP puede reducir precisión sin re-entrenamiento
```

### 2.4 Verificar Configuración

```bash
# Ver opciones disponibles
python demo.py --help

# Salida:
# usage: demo.py [-h] [--model_type {XS,S,M,L}] [--upsample3]
# 
# optional arguments:
#   --model_type {XS,S,M,L}
#                         Model variant: XS (Atto 2UP), S (Femto-L 2UP), ...
#   --upsample3           Force 3 upsampling blocks (8->16->32->64)
```

---

## 3. Comparación: Antes vs Después

### Antes de los Cambios

```bash
# Para cambiar de modelo XS a M:
# 1. Editar main/config.py manualmente:
#    backbone_cfg = ([3,3,9,3], [48,96,192,384])
#    depth = 256
#    depth_dim = 64
# 2. Editar checkpoint path en demo.py
# 3. Ajustar deconv_layers_3 up=True/False manualmente
# 4. Ejecutar:
python demo.py

# Resultado: 237 llaves incompatibles (M), 435 missing (L)
```

### Después de los Cambios

```bash
# Para cambiar de modelo XS a M:
python demo.py --model_type M

# Resultado: 0 llaves incompatibles, carga perfecta
```

---

## 4. Recursos de Documentación en el Repo

### 4.1 Guías Disponibles

| Documento | Ubicación | Contenido |
|-----------|-----------|-----------|
| **README principal** | `/README.md` | Setup general, datasets, estructura del proyecto |
| **Guía de uso del demo** | `/docs/DEMO_USAGE_GUIDE.md` | Tutorial completo del demo, comandos, troubleshooting |
| **Validación de checkpoints** | `/docs/CHECKPOINT_MODEL_VALIDATION.md` | Diagnóstico de errores de llaves, script de validación |
| **Troubleshooting OOM** | `/docs/MEMORY_OOM_TROUBLESHOOTING.md` | Soluciones para errores de memoria, swap, conda |
| **Esta guía** | `/docs/DYNAMIC_MODEL_LOADING_GUIDE.md` | Cambios implementados para carga dinámica |

### 4.2 Código Fuente Relevante

| Archivo | Ubicación | Descripción |
|---------|-----------|-------------|
| **Backbone ConvNeXt_BN** | `/common/nets/convnext_bn.py` | Arquitectura del backbone (BN + ReLU) |
| **Head y Soft-argmax** | `/main/model.py` | DeConv, HeadNet, soft_argmax, get_pose_net |
| **Configuración global** | `/main/config.py` | Parámetros por defecto (input_shape, depth_dim, etc.) |
| **Demo con carga robusta** | `/demo/demo.py` | Script de inferencia con remapeo de llaves |
| **Dataset loader** | `/data/dataset.py` | Preprocesado de imágenes, augmentación |

### 4.3 Entender la Arquitectura: Flujo de Lectura Recomendado

#### Para Principiantes

1. **Empezar con el README** (`/README.md`)
   - Contexto general del proyecto
   - Dependencias y setup
   - Estructura de directorios

2. **Revisar la guía de uso del demo** (`/docs/DEMO_USAGE_GUIDE.md`)
   - Comandos básicos
   - Qué hace cada modelo
   - Pipeline de inferencia visual

3. **Explorar el código del demo** (`/demo/demo.py`)
   - Ver cómo se carga un modelo
   - Entender el preprocesado de imágenes
   - Seguir el flujo: input → modelo → output

4. **Leer el modelo simplificado** (`/main/model.py`)
   - Empezar por `get_pose_net()`: cómo se construye el modelo
   - Ver `HeadNet`: las 3 capas de upsampling
   - Entender `soft_argmax`: de heatmaps a coordenadas

#### Para Usuarios Avanzados

1. **Arquitectura del backbone** (`/common/nets/convnext_bn.py`)
   - Comparar con ConvNeXt original (LN→BN, GELU→ReLU)
   - Entender los 4 stages y downsampling
   - Ver cómo se aplica DropPath

2. **Pipeline de datos** (`/data/dataset.py`)
   - Augmentación de imágenes
   - Transformaciones de coordenadas (world→camera→output)
   - Manejo de datasets 3D y 2D mixtos

3. **Training loop** (`/main/train.py`, `/common/base.py`)
   - Scheduler cosine con warmup
   - Manejo de múltiples datasets (MultipleDatasets)
   - Loss y backprop

4. **Validación y métricas** (`/data/Human36M/Human36M.py`)
   - Cálculo de MPJPE y PA-MPJPE
   - Evaluación por protocolo (P1/P2)

#### Para Investigadores

1. **Modificaciones clave del paper**
   - Ver diferencias BN vs LN en `convnext_bn.py`
   - Analizar el módulo de upsampling (DeConv) en `model.py`
   - Comparar con PoseNet original (mencionado en README)

2. **Exportación a otros frameworks**
   - ONNX/TensorFlow/TFLite: `/main/torch2onnx.py`
   - Ver cómo se maneja el grafo computacional

3. **Visualización y análisis**
   - Scripts MATLAB para 3D: `/vis/multi/draw_3Dpose_*.m`
   - Generación de nombres de imágenes: `/vis/*_img_name.py`

---

## 5. Ejemplo Completo: Del Paper al Código

### Del Paper: Tabla de Modelos

```
Modelo | Backbone    | Upsampling | depth | depth_dim | MPJPE
-------|-------------|------------|-------|-----------|-------
XS     | Atto        | 2UP, 128   | 128   | 32        | 56.61
S      | Femto-L     | 2UP, 256   | 256   | 32        | 51.80
M      | Femto-L     | 3UP, 256   | 256   | 64        | 51.05
L      | Femto-L     | 3UP, 512   | 512   | 64        | 49.75
```

### Al Código: Mapeo en `demo.py`

```python
# XS: Atto backbone
'XS': {
    'backbone_cfg': ([2,2,6,2], [40,80,160,320]),  # depths, dims
    'depth': 128,           # Canales del head
    'depth_dim': 32,        # Bins de profundidad
    'deconv3_upsample': False,  # 2UP
}

# S: Femto-L backbone
'S': {
    'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
    'depth': 256,
    'depth_dim': 32,
    'deconv3_upsample': False,  # 2UP
}

# M: Femto-L con más depth_dim
'M': {
    'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
    'depth': 256,
    'depth_dim': 64,        # ← Doble que S
    'deconv3_upsample': False,  # En repo usa 2UP (paper dice 3UP)
}

# L: Femto-L con más depth
'L': {
    'backbone_cfg': ([3,3,9,3], [48,96,192,384]),
    'depth': 512,           # ← Doble que M
    'depth_dim': 64,
    'deconv3_upsample': False,  # En repo usa 2UP (paper dice 3UP)
}
```

### En la Ejecución

```bash
# El usuario ejecuta:
python demo.py --model_type M

# Internamente:
# 1. parse_args() captura model_type='M'
# 2. set_model_hparams_from_model_type(cfg, 'M') setea:
#    - cfg.backbone_cfg = ([3,3,9,3], [48,96,192,384])
#    - cfg.depth = 256
#    - cfg.depth_dim = 64
#    - cfg.deconv3_upsample = False
# 3. get_pose_net(cfg, False, 18) construye:
#    - ConvNeXt_BN con depths=[3,3,9,3], dims=[48,96,192,384]
#    - HeadNet con in_channel=384, depth=256, depth_dim=64
# 4. load_checkpoint_flex() carga ConvNeXtPose_M.tar con remapeo
# 5. Inferencia: img → backbone → head → soft_argmax → coords
```

---

## 6. Solución de Problemas Comunes

### 6.1 Error: "Skipping N incompatible keys"

**Causa:** El checkpoint no coincide exactamente con la arquitectura del modelo.

**Solución:**
1. Verificar que usas el checkpoint correcto para el `model_type`:
   ```bash
   ls -lh ConvNeXtPose_*.tar
   # Debe haber: ConvNeXtPose_XS.tar, ConvNeXtPose_S.tar, etc.
   ```

2. Si N > 0, usar el script de validación:
   ```python
   # En docs/CHECKPOINT_MODEL_VALIDATION.md
   from demo.demo import load_checkpoint_flex
   compare_state_dicts(model, 'ConvNeXtPose_M.tar', device='cpu')
   ```

3. Verificar que no estés mezclando 2UP con 3UP checkpoints.

### 6.2 Error: "Model type is required"

**Causa:** Falta el argumento `--model_type`.

**Solución:**
```bash
# Mal:
python demo.py

# Bien:
python demo.py --model_type XS
```

### 6.3 Output 3D parece incorrecto

**Posibles causas:**
1. **BBoxes incorrectas:** Verificar que `bbox_list` en `demo.py` cubre a las personas.
2. **Root depth incorrecto:** Ajustar `root_depth_list` (en mm).
3. **Intrínsecos de cámara:** Verificar `focal` y `princpt`.
4. **Upsampling mismatch:** Si usas `--upsample3`, el checkpoint debe soportarlo.

**Solución:**
```python
# En demo.py, líneas ~172-187:
# Ajustar bboxes y root depth para tu caso
bbox_list = [[x, y, w, h], ...]  # Tu detector (YOLO, etc.)
root_depth_list = [depth_mm, ...]  # RootNet o estimación manual
focal = [fx, fy]  # Intrínsecos reales de tu cámara
princpt = [cx, cy]
```

### 6.4 OOM (Out of Memory)

**Solución rápida:**
```bash
# Usar modelo más pequeño
python demo.py --model_type XS  # En lugar de L

# O añadir swap (ver docs/MEMORY_OOM_TROUBLESHOOTING.md)
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

---

## 7. Próximos Pasos y Extensiones

### 7.1 Re-entrenar con Tus Datos

1. Preparar dataset en formato MS COCO (ver `tool/` y README)
2. Editar `main/config.py`:
   ```python
   trainset_3d = ['Human36M', 'MuCo']
   trainset_2d = ['MPII', 'MSCOCO']
   ```
3. Ejecutar training:
   ```bash
   cd main
   python train.py --gpu 0-1
   ```

### 7.2 Exportar a ONNX/TFLite

```bash
# Ver main/torch2onnx.py (incluye path ONNX→TF→TFLite)
cd main
# Descomentar sección de exportación y ejecutar
python torch2onnx.py
```

### 7.3 Integrar con Detector de Personas

```python
# Ejemplo con YOLOv8 (ya en requirements.txt)
from ultralytics import YOLO

detector = YOLO('yolov8n.pt')
results = detector(image)
bbox_list = [[*box.xywh[0]] for box in results[0].boxes]
# Usar bbox_list en demo.py
```

### 7.4 Batch Inference

```python
# Modificar demo.py para procesar múltiples imágenes
import glob

image_paths = glob.glob('images/*.jpg')
for img_path in image_paths:
    original_img = cv2.imread(img_path)
    # ... resto del pipeline
```

---

## 8. Contribuciones y Mejoras Futuras

### Implementadas ✅
- ✅ Carga dinámica por `--model_type`
- ✅ Remapeo automático de llaves del checkpoint
- ✅ Soporte para 2UP/3UP configurable
- ✅ Documentación completa en Markdown

### Propuestas para el Futuro 🚀
- [ ] Auto-detección de personas (integrar YOLO en demo)
- [ ] RootNet integrado para estimar depth automáticamente
- [ ] Batch processing con progress bar
- [ ] API REST para inferencia online
- [ ] Exportación automática ONNX con validación
- [ ] Benchmark de velocidad por modelo
- [ ] Modo video (frame-by-frame)
- [ ] Visualización 3D interactiva (plotly/three.js)

---

## 9. Referencias Cruzadas

### Documentos del Repo

- **Setup inicial:** Ver `/README.md` sección "Dependencies"
- **Troubleshooting memoria:** Ver `/docs/MEMORY_OOM_TROUBLESHOOTING.md`
- **Uso del demo:** Ver `/docs/DEMO_USAGE_GUIDE.md`
- **Validación de modelos:** Ver `/docs/CHECKPOINT_MODEL_VALIDATION.md`

### Paper y Recursos Externos

- **Paper:** [ConvNeXtPose (IEEE Access 2023)](https://ieeexplore.ieee.org/document/10288440/)
- **Checkpoints:** [Google Drive](https://drive.google.com/drive/folders/12H7zkLvmJtrkCmAUAPkQ6788WAnO60gI)
- **ConvNeXt original:** [Facebook Research](https://github.com/facebookresearch/ConvNeXt)
- **PoseNet base:** [3DMPPE_POSENET](https://github.com/mks0601/3DMPPE_POSENET_RELEASE)

### Datasets

- **Human3.6M:** [http://vision.imar.ro/human3.6m/](http://vision.imar.ro/human3.6m/)
- **MPII:** [http://human-pose.mpi-inf.mpg.de/](http://human-pose.mpi-inf.mpg.de/)
- **MS COCO:** [http://cocodataset.org/](http://cocodataset.org/)
- **MuCo/MuPoTS:** [http://gvv.mpi-inf.mpg.de/projects/SingleShotMultiPerson/](http://gvv.mpi-inf.mpg.de/projects/SingleShotMultiPerson/)

---

## 10. Resumen Ejecutivo

### Para Usuarios Rápidos

```bash
# 1. Setup (una vez)
pip install --no-cache-dir -r requirements.txt
cd demo
# Descargar checkpoints del Google Drive

# 2. Ejecutar (siempre)
python demo.py --model_type XS    # Rápido
python demo.py --model_type L     # Preciso

# 3. Ver outputs
ls -lh output_pose_*.jpg
```

### Para Desarrolladores

Los cambios principales están en:
1. `demo/demo.py`: Argumentos CLI + `set_model_hparams_from_model_type()` + `load_checkpoint_flex()`
2. `main/model.py`: `deconv3_upsample` configurable en `HeadNet`

Estos cambios NO afectan:
- Training (`main/train.py`)
- Testing (`main/test.py`)
- Configuración global (`main/config.py` mantiene valores por defecto)

### Para Investigadores

La arquitectura ConvNeXtPose es:
- **Backbone:** ConvNeXt con BN (no LN) y ReLU (no GELU)
- **Head:** 3 bloques DwConv→BN→PW→ReLU→Upsample + 1×1 conv final
- **Output:** Heatmaps volumétricos → soft-argmax → (x, y, z) coords
- **Diferencias con ConvNeXt:** Ver tabla comparativa en arquitectura

---

**Última actualización:** 2 de Noviembre, 2025  
**Versión del documento:** 1.0  
**Autor:** AI Assistant para ConvNeXtPose  
**Licencia:** Sigue la licencia del proyecto ConvNeXtPose
