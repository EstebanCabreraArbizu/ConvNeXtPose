# 🔬 Checkpoint Architecture Mismatch - Modelos M y L

## 📋 Resumen Ejecutivo

Los checkpoints M y L tienen **arquitectura 3-UP** (3 capas deconv con upsampling) pero el notebook v6 los carga con configuración **2-UP + 1 sin upsampling** (legacy mode). Esto causa ~0.7-0.8mm de degradación en MPJPE.

## 🔍 Análisis de Arquitectura

### Estructura Real de los Checkpoints

#### Modelo M (snapshot_70.pth)
```
✅ Tiene 3 capas deconv → Arquitectura 3-UP
📊 Upsampling total: 2^3 = 8x

deconv_layers_1:
   dwconv.weight:  torch.Size([384, 1, 3, 3])
   pwconv.weight:  torch.Size([256, 384, 1, 1])

deconv_layers_2:
   dwconv.weight:  torch.Size([256, 1, 3, 3])
   pwconv.weight:  torch.Size([256, 256, 1, 1])

deconv_layers_3:
   dwconv.weight:  torch.Size([256, 1, 3, 3])
   pwconv.weight:  torch.Size([256, 256, 1, 1])

final_layer.weight: torch.Size([1152, 256, 1, 1])
```

#### Modelo L (snapshot_83.pth)
```
✅ Tiene 3 capas deconv → Arquitectura 3-UP
📊 Upsampling total: 2^3 = 8x

deconv_layers_1:
   dwconv.weight:  torch.Size([384, 1, 3, 3])
   pwconv.weight:  torch.Size([512, 384, 1, 1])

deconv_layers_2:
   dwconv.weight:  torch.Size([512, 1, 3, 3])
   pwconv.weight:  torch.Size([512, 512, 1, 1])

deconv_layers_3:
   dwconv.weight:  torch.Size([512, 1, 3, 3])
   pwconv.weight:  torch.Size([512, 512, 1, 1])

final_layer.weight: torch.Size([1152, 512, 1, 1])
```

### Configuración Actual en Notebook v6 (INCORRECTA)

```python
MODEL_CONFIGS = {
    'M': {
        'depth': 256,
        'depth_dim': 64,
        'expected_mpjpe': 51.05,
    },
    'L': {
        'depth': 512,
        'depth_dim': 64,
        'expected_mpjpe': 49.75,
    },
}

# En el código de testing:
cfg.head_cfg = None  # ❌ Legacy (2-UP + 1 sin upsampling)
uso_legacy = True    # ❌ Activa remapping incompatible
```

Esta configuración crea un HeadNet con:
- **2 capas deconv con upsampling 2x** = 4x total
- **1 capa final sin upsampling**

Pero los checkpoints tienen:
- **3 capas deconv con upsampling 2x** = 8x total
- **1 capa final sin upsampling**

## 🎯 Problema Identificado

| Aspecto | Checkpoint Real | Configuración Actual | Consecuencia |
|---------|----------------|----------------------|--------------|
| Num deconvs | 3 capas | 2 capas | Pérdida de información de tercera capa |
| Upsampling | 8x (2^3) | 4x (2^2) | Incompatibilidad dimensional |
| Uso legacy | False | True | Remapping forzado incorrecto |
| Formato keys | `.dwconv/.norm/.pwconv` | Espera `.0/.1/.2` | Confusión de formato |
| MPJPE M | Expected 51.05 | Actual 51.79 | +0.74mm degradación |
| MPJPE L | Expected 49.75 | Actual 50.58 | +0.83mm degradación |

## ✅ Solución Requerida

### Configuración Correcta para M y L

```python
MODEL_CONFIGS = {
    'M': {
        'variant': 'M',
        'backbone_cfg': ([3, 3, 9, 3], [48, 96, 192, 384]),
        'depth': 256,
        'depth_dim': 64,
        'num_deconv_layers': 3,          # ✅ 3-UP
        'head_cfg': [[256]*3, [3]*3],    # ✅ Arquitectura 3-UP explícita
        'uso_legacy': False,             # ✅ SIN remapping
        'expected_mpjpe': 51.05,
        'params': '7.60M',
        'checkpoint_epoch': 70
    },
    'L': {
        'variant': 'L',
        'backbone_cfg': ([3, 3, 9, 3], [48, 96, 192, 384]),
        'depth': 512,
        'depth_dim': 64,
        'num_deconv_layers': 3,          # ✅ 3-UP
        'head_cfg': [[512]*3, [3]*3],    # ✅ Arquitectura 3-UP explícita
        'uso_legacy': False,             # ✅ SIN remapping
        'expected_mpjpe': 49.75,
        'params': '8.39M',
        'checkpoint_epoch': 83
    },
}
```

### Cambios en el Código de Testing

```python
# ❌ INCORRECTO (Actual):
cfg.head_cfg = None  # Legacy (2-UP + 1 sin upsampling)
uso_legacy = True

# ✅ CORRECTO (Para M y L):
if model_name in ['M', 'L']:
    # Arquitectura 3-UP (Paper)
    num_channels = config['depth']
    cfg.head_cfg = [[num_channels]*3, [3]*3]
    uso_legacy = False
else:
    # XS y S usan legacy (2-UP + 1)
    cfg.head_cfg = None
    uso_legacy = True
```

## 📊 Resultados Esperados

### Antes (Configuración Incorrecta)
```
| Model | Params | MPJPE | Expected | Diff |
|-------|--------|-------|----------|------|
| M     | 7.59M  | 51.79 | 51.05    | +0.74 ❌ |
| L     | 8.38M  | 50.58 | 49.75    | +0.83 ❌ |
```

### Después (Configuración Correcta)
```
| Model | Params | MPJPE | Expected | Diff |
|-------|--------|-------|----------|------|
| M     | 7.60M  | ~51.05 | 51.05   | ±0.00 ✅ |
| L     | 8.39M  | ~49.75 | 49.75   | ±0.00 ✅ |
```

## 🔗 Referencias

- **Análisis de estructura:** Verificación por introspección de `state_dict` keys
- **Paper:** ConvNeXtPose especifica 3-UP para M y L
- **Código original:** `common/nets/module.py` - HeadNet con `head_cfg` para 3-UP
- **Notebook v6:** Celda 45 (líneas 918-1425) - Configuración de modelos y testing

## 🎬 Próximos Pasos

1. ✅ Documentar problema (este archivo)
2. ⏳ Modificar notebook v6 para detectar arquitectura automáticamente
3. ⏳ Actualizar configuración de M y L a 3-UP
4. ⏳ Ejecutar benchmark con configuración correcta
5. ⏳ Validar recuperación de performance (~0.7-0.8mm)

---

**Fecha:** 2025-10-30  
**Autor:** Análisis basado en introspección de checkpoints  
**Status:** Problema identificado, solución pendiente de implementación
