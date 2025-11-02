# Guía de Uso del Demo ConvNeXtPose

## Configuración Rápida

El demo carga checkpoints pre-entrenados y ejecuta inferencia 3D de pose en imágenes. Los modelos disponibles son:

| Modelo | Backbone | Upsampling | depth | depth_dim | MPJPE | GFLOPs | Parámetros |
|--------|----------|------------|-------|-----------|-------|--------|------------|
| **XS** | Atto ([2,2,6,2], [40,80,160,320]) | 2UP (128) | 128 | 32 | 56.61 | 0.82 | 3.53M |
| **S**  | Femto-L ([3,3,9,3], [48,96,192,384]) | 2UP (256) | 256 | 32 | 51.80 | 1.76 | 7.44M |
| **M**  | Femto-L ([3,3,9,3], [48,96,192,384]) | 3UP (256) | 256 | 64 | 51.05 | 2.82 | 7.59M |
| **L**  | Femto-L ([3,3,9,3], [48,96,192,384]) | 3UP (512) | 512 | 64 | 49.75 | 4.30 | 8.38M |

## Uso Básico

### 1. Preparar el Entorno

```bash
# Activar el entorno virtual
source ../venv/bin/activate
# Instalar dependencias
pip install --upgrade pip
pip install torch==1.13.1 torchvision==0.14.1 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
# Navegar al directorio demo
cd demo
# Descargar checkpoints si no están presentes
# wget -P . https://drive.google.com/uc?id=1H7zkLvmJtrkCmAUAPkQ6788WAnO60gI


# Verificar checkpoints en demo/
ls -lh ConvNeXtPose_*.tar
```

### 2. Ejecutar Inferencia

**Modelos estándar (configuración del paper):**

```bash
# Modelo XS (más rápido, 2UP)
python demo.py --model_type XS

# Modelo S (2UP)
python demo.py --model_type S

# Modelo M (3UP según paper, pero repo usa 2UP por defecto)
python demo.py --model_type M

# Modelo L (más preciso, 3UP según paper, pero repo usa 2UP por defecto)
python demo.py --model_type L
```

**Forzar 3 bloques de upsampling (experimental):**

```bash
# XS con 3UP (output 64x64 en lugar de 32x32)
python demo.py --model_type XS --upsample3

# S con 3UP
python demo.py --model_type S --upsample3
```

### 3. Outputs Generados

- `output_pose_2d.jpg`: Imagen con esqueletos 2D superpuestos
- Visualización 3D (mostrada en matplotlib, backend no-GUI guarda automáticamente)

## Opciones de Línea de Comandos

```bash
python demo.py --help
```

### `--model_type {XS,S,M,L}` (requerido)
Selecciona el modelo pre-entrenado a cargar. Cada modelo ajusta automáticamente:
- Arquitectura del backbone (`backbone_cfg`)
- Canales del head (`depth`)
- Bins de profundidad (`depth_dim`)
- Upsampling por defecto según paper

### `--upsample3` (opcional)
Fuerza 3 bloques de upsampling (8→16→32→64) en lugar de la configuración por defecto del modelo.

**Cuándo usar:**
- Experimentar con mayor resolución espacial del head
- Comparar 2UP vs 3UP en el mismo modelo

**Efectos:**
- Cambia `cfg.output_shape` de 32×32 a 64×64 (para input 256×256)
- Puede requerir ajustes en post-procesado si el checkpoint fue entrenado con 2UP

**Nota:** Los checkpoints actuales están entrenados con 2UP para todos los modelos en este repo. Usar `--upsample3` puede degradar la precisión si el checkpoint no coincide.

## Arquitectura y Flujo de Datos

### Pipeline de Inferencia

```
Input Image (640×400) 
    ↓
Crop & Resize → (256×256)
    ↓
ConvNeXt Backbone (4 stages, 2×2×2×2 downsampling) → (B, C, 8, 8)
    ↓
HeadNet (3 DeConv blocks)
  • 2UP: 8→16→32 (output 32×32)
  • 3UP: 8→16→32→64 (output 64×64, con --upsample3)
    ↓
Final Conv 1×1 → (B, J×D, H, W)
    ↓
Reshape → (B, J, D, H, W)
    ↓
Soft-Argmax → (B, J, 3)  # x,y,z coords
    ↓
Inverse Affine Transform → píxeles en imagen original
    ↓
pixel2cam → coordenadas 3D (mm) en espacio de cámara
```

### Escalas y Coordenadas

- **x, y**: Normalizadas a `[0, output_shape)` (32 o 64 según upsampling)
- **z**: Normalizada a `[0, depth_dim)` (32 o 64 según modelo)
- **Post-procesado**: Reescala x,y a píxeles y z a mm usando:
  - `cfg.bbox_3d_shape = (2000, 2000, 2000)` mm
  - Intrínsecos de cámara `focal = (1500, 1500)` px

## Estructura de Archivos

```
demo/
├── demo.py                    # Script principal
├── input.jpg                  # Imagen de entrada (default)
├── ConvNeXtPose_XS.tar       # Checkpoint XS
├── ConvNeXtPose_S.tar        # Checkpoint S
├── ConvNeXtPose_M.tar        # Checkpoint M
├── ConvNeXtPose_L.tar        # Checkpoint L
├── output_pose_2d.jpg        # Output 2D (generado)
└── output_pose_3d (...)      # Visualización 3D (generado)
```

## Solución de Problemas

### Error: "Model type is required"
```bash
# Mal:
python demo.py

# Bien:
python demo.py --model_type XS
```

### Error: Checkpoint no encontrado
```bash
# Verificar que el checkpoint esté en demo/
ls -lh ConvNeXtPose_XS.tar

# Si no está, descargarlo del Google Drive (ver README)
```

### Warning: "Skipping N incompatible keys"
- **Si N=0**: Carga perfecta, todos los pesos coinciden.
- **Si N>0**: Algunas capas no cargaron (probablemente head). El modelo funciona pero puede tener menor precisión.
- **Solución**: Verificar que el checkpoint sea compatible con el modelo seleccionado.

### Output 3D no se muestra
- El backend matplotlib es no-GUI (`agg`). Las figuras se guardan pero no se muestran en pantalla.
- Para mostrar en pantalla, cambiar backend o usar script de visualización en `vis/`.

## Comparación de Modelos

| Característica | XS | S | M | L |
|----------------|-----|-----|-----|-----|
| Velocidad | ⚡⚡⚡⚡ | ⚡⚡⚡ | ⚡⚡ | ⚡ |
| Precisión (MPJPE) | 56.61 | 51.80 | 51.05 | 49.75 |
| Memoria | Baja | Media | Media | Alta |
| Uso recomendado | Mobile, edge devices | Balanced | Server, GPU | High accuracy |

## Personalización Avanzada

### Cambiar Imagen de Entrada
Editar en `demo.py` línea ~170:
```python
img_path = 'input.jpg'  # Cambiar a tu imagen
```

### Cambiar BBoxes y Root Depth
Editar en `demo.py` líneas ~172-180:
```python
bbox_list = [[x, y, w, h], ...]  # Coordenadas de personas
root_depth_list = [depth_mm, ...]  # Profundidad raíz por persona
```

Para obtener bboxes y root depth automáticamente, usar:
- Detector: YOLOv8, Faster R-CNN, etc.
- RootNet: [3DMPPE_ROOTNET](https://github.com/mks0601/3DMPPE_ROOTNET_RELEASE)

### Cambiar Intrínsecos de Cámara
Editar en `demo.py` líneas ~185-187:
```python
focal = [fx, fy]  # Focal length en píxeles
princpt = [cx, cy]  # Principal point en píxeles
```

## Referencias

- **Paper**: [ConvNeXtPose (IEEE Access 2023)](https://ieeexplore.ieee.org/document/10288440/)
- **Checkpoints**: [Google Drive](https://drive.google.com/drive/folders/12H7zkLvmJtrkCmAUAPkQ6788WAnO60gI)
- **Datasets**: Human3.6M, MPII, MS COCO, MuCo, MuPoTS (ver README.md)

## Tips y Mejores Prácticas

1. **Empezar con XS**: Es el más rápido, ideal para probar el pipeline.
2. **Usar L para producción**: Mayor precisión cuando la velocidad no es crítica.
3. **Mantener 2UP por defecto**: Los checkpoints están entrenados con 2UP.
4. **Experimentar con `--upsample3`**: Solo para explorar, puede no mejorar precisión sin re-entrenar.
5. **Monitorear memoria**: L requiere ~8 GiB RAM durante inferencia en CPU.

---

**Última actualización**: 1 de Noviembre, 2025
