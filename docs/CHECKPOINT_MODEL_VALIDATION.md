# Diagnóstico de Errores de Llaves Incompatibles en Checkpoints PyTorch

## Resumen del Problema

Al cargar checkpoints en PyTorch, incluso con la arquitectura y parámetros corregidos (backbone, depth, depth_dim, upsampling), pueden aparecer errores de llaves incompatibles (`incompatible keys`, `missing keys`).

## Causas Técnicas

1. **Módulos Secuenciales y Nombres de Llaves**
   - PyTorch nombra los parámetros según la jerarquía de clases y el orden de registro.
   - Cambios en la estructura (número, tipo, orden de capas) alteran los nombres de las llaves.

2. **Cambios en Arquitectura**
   - Si el checkpoint fue entrenado con diferente `depth`, `depth_dim` o configuración de upsampling, los shapes de los pesos no coincidirán.
   - Cambios en el número de capas, tipo de capa, o argumentos (ej. `up=True/False` en DeConv) generan incompatibilidades.

3. **DataParallel y Prefijos**
   - El prefijo `module.` ya está correctamente manejado en tu loader flexible.

4. **Checkpoint y Modelo Deben Ser Idénticos**
   - Para evitar cualquier error, la definición del modelo debe ser **idéntica** a la usada al guardar el checkpoint.

## Ejemplo de Conflicto

Si el checkpoint fue guardado con:
```python
self.deconv_layers_3 = DeConv(..., up=False)
```
y ahora cargas con:
```python
self.deconv_layers_3 = DeConv(..., up=True)
```
los pesos de `self.deconv_layers_3.upsample1` serán diferentes y PyTorch marcará esa llave como incompatible.

## Recomendaciones

- **Replica exactamente la arquitectura y argumentos usados al entrenar el checkpoint.**
- **Si necesitas flexibilidad, mantén el loader flexible, pero espera siempre algunos warnings.**
- **Documenta la arquitectura exacta usada para cada checkpoint.**
- **Si tienes acceso al script de entrenamiento original, revisa y replica la definición del modelo.**

---

# Validador Automático de Estructura de Modelo vs Checkpoint

El siguiente script compara la estructura del modelo actual con la del checkpoint y reporta diferencias de arquitectura y shape:

```python
import torch
from collections import OrderedDict

def compare_state_dicts(model, checkpoint_path, device='cpu'):
    state = torch.load(checkpoint_path, map_location=device)
    sd = state['network'] if isinstance(state, dict) and 'network' in state else state
    model_sd = model.state_dict()
    print(f"\n=== Keys in model but missing in checkpoint ===")
    for k in model_sd:
        if k not in sd:
            print(f"[MODEL ONLY] {k} : {model_sd[k].shape}")
    print(f"\n=== Keys in checkpoint but missing in model ===")
    for k in sd:
        if k not in model_sd:
            print(f"[CHECKPOINT ONLY] {k} : {sd[k].shape}")
    print(f"\n=== Keys with shape mismatch ===")
    for k in model_sd:
        if k in sd and model_sd[k].shape != sd[k].shape:
            print(f"[SHAPE MISMATCH] {k} : model {model_sd[k].shape} vs checkpoint {sd[k].shape}")

# Uso:
# model = get_pose_net(cfg, False, joint_num)
# compare_state_dicts(model, 'ConvNeXtPose_L.tar', device='cpu')
```

---

**Conclusión:**
- Los errores de llaves incompatibles son normales si la arquitectura no es idéntica.
- El script anterior te ayudará a depurar y documentar diferencias exactas.
