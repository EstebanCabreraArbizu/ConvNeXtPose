# Guía de Resolución de Problemas OOM (Out of Memory)

## Resumen del Problema

Durante la instalación de paquetes grandes como PyTorch, puede ocurrir un error **Out of Memory (OOM)** que resulta en que el kernel de Linux mate el proceso con exit code 137 (SIGKILL).

### Síntomas
- El comando `pip install` falla abruptamente sin mensaje claro
- Exit code 137 en el terminal
- Mensajes en `dmesg` indicando "Out of memory: Killed process"

### Diagnóstico Confirmado
```bash
# Revisar logs del kernel para confirmar OOM
dmesg -T | grep -i -E 'killed process|out of memory|oom' | tail -n 50

# Ejemplo de output que confirma OOM:
# [Thu Oct 30 21:37:05 2025] Out of memory: Killed process 14114 (pip) 
# total-vm:5846260kB, anon-rss:5741892kB, file-rss:0kB, shmem-rss:0kB
```

---

## Soluciones

### 1. Añadir Swap Temporal (Recomendado - Solución Rápida)

El swap permite al sistema usar espacio en disco cuando se queda sin RAM física, evitando que el OOM killer mate procesos.

#### Pasos para Crear y Activar Swap (8 GiB)

```bash
# 1. Crear archivo de swap de 8 GiB
sudo fallocate -l 8G /swapfile

# Si fallocate falla, usar dd (más lento):
# sudo dd if=/dev/zero of=/swapfile bs=1M count=8000

# 2. Establecer permisos correctos (seguridad)
sudo chmod 600 /swapfile

# 3. Formatear como swap
sudo mkswap /swapfile

# 4. Activar el swap inmediatamente
sudo swapon /swapfile

# 5. Verificar que está activo
free -h
swapon --show
```

#### Hacer el Swap Persistente (Sobrevive Reinicio)

```bash
# Agregar entrada a /etc/fstab
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Verificar que se agregó correctamente
cat /etc/fstab | grep swapfile
```

#### Desactivar y Eliminar Swap (Si ya no lo necesitas)

```bash
# Desactivar
sudo swapoff /swapfile

# Eliminar archivo
sudo rm -f /swapfile

# Remover de fstab
sudo sed -i '\|/swapfile none swap sw 0 0|d' /etc/fstab
```

#### Ajustar Tamaño de Swap

```bash
# Para 4 GiB:
sudo fallocate -l 4G /swapfile

# Para 16 GiB:
sudo fallocate -l 16G /swapfile
```

---

### 2. Reinstalar con pip (Después de Añadir Swap)

Una vez que tengas swap activo, reintenta la instalación con estas opciones optimizadas:

```bash
# Activar entorno virtual (si usas uno)
source venv/bin/activate

# Instalar con --no-cache-dir para reducir uso de disco/memoria
python3 -m pip install --no-cache-dir \
  "torch==1.13.1+cu116" "torchvision==0.14.1+cu116" \
  -f https://download.pytorch.org/whl/cu116/torch_stable.html
```

#### Variantes Según Tu Hardware

**Solo CPU (sin GPU):**
```bash
python3 -m pip install --no-cache-dir \
  "torch==1.13.1+cpu" "torchvision==0.14.1+cpu" \
  -f https://download.pytorch.org/whl/cpu/torch_stable.html
```

**CUDA 11.8:**
```bash
python3 -m pip install --no-cache-dir \
  "torch==1.13.1+cu118" "torchvision==0.14.1+cu118" \
  -f https://download.pytorch.org/whl/cu118/torch_stable.html
```

---

### 3. Usar Conda (Alternativa Más Robusta)

Conda maneja binarios grandes de forma más eficiente y consume menos memoria durante la instalación.

#### Instalación Inicial de Miniconda (si no la tienes)

```bash
# Descargar instalador
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Ejecutar instalador
bash Miniconda3-latest-Linux-x86_64.sh

# Reiniciar shell o ejecutar:
source ~/.bashrc
```

#### Crear Entorno e Instalar PyTorch

```bash
# Crear entorno con Python 3.8
conda create -n convnextpose -y python=3.8

# Activar entorno
conda activate convnextpose

# Instalar PyTorch con CUDA 11.6
conda install -c pytorch pytorch==1.13.1 torchvision==0.14.1 cudatoolkit=11.6 -y
```

**Variante CPU-only:**
```bash
conda install -c pytorch pytorch==1.13.1 torchvision==0.14.1 cpuonly -y
```

#### Verificar Instalación

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

### 4. Monitorizar Recursos Durante la Instalación

Para ver en tiempo real el uso de RAM, swap y procesos:

#### Opción A: watch + free (Ligero)

```bash
# En una terminal separada, ejecutar:
watch -n 1 'free -h; echo; swapon --show; echo; df -h .'
```

#### Opción B: htop (Interactivo)

```bash
# Instalar si no lo tienes
sudo apt-get install htop

# Ejecutar
htop
```

**Uso de htop:**
- `F6`: Ordenar por uso de memoria
- `F9`: Matar procesos pesados si es necesario
- `q`: Salir

#### Script de Monitoreo Automatizado

Guarda esto como `monitor_install.sh`:

```bash
#!/usr/bin/env bash
# monitor_install.sh

LOG_FILE="install_monitor_$(date +%Y%m%d_%H%M%S).log"

echo "Monitoring system resources. Log: $LOG_FILE"
echo "Press Ctrl+C to stop"

while true; do
    echo "=== $(date) ===" >> "$LOG_FILE"
    free -h >> "$LOG_FILE"
    echo "" >> "$LOG_FILE"
    swapon --show >> "$LOG_FILE"
    echo "" >> "$LOG_FILE"
    ps aux --sort=-%mem | head -n 10 >> "$LOG_FILE"
    echo "" >> "$LOG_FILE"
    sleep 5
done
```

Ejecútalo en segundo plano:
```bash
bash monitor_install.sh &
# Nota el PID, luego instala el paquete en otra terminal
# Para detenerlo: kill <PID>
```

---

## Medidas Preventivas Adicionales

### 1. Liberar Memoria Antes de Instalar

```bash
# Cerrar aplicaciones pesadas (navegadores, IDEs, etc.)

# Limpiar cache de sistema
sudo sync
sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'

# Limpiar cache de pip
python3 -m pip cache purge
```

### 2. Ajustar Swappiness (Opcional)

Swappiness controla qué tan agresivamente el sistema usa swap (0-100).

```bash
# Ver valor actual (default ~60)
cat /proc/sys/vm/swappiness

# Temporal (hasta reinicio): usar swap más agresivamente
sudo sysctl vm.swappiness=80

# Permanente: editar /etc/sysctl.conf
echo "vm.swappiness=80" | sudo tee -a /etc/sysctl.conf
```

### 3. Verificar Límites de cgroup (Contenedores/VMs)

Si estás en Docker/LXC/VM:

```bash
# Ver límite de memoria cgroup v1
cat /sys/fs/cgroup/memory/memory.limit_in_bytes

# Ver límite cgroup v2
cat /sys/fs/cgroup/memory.max

# Si ves un número pequeño (ej. 2 GiB), pide al administrador aumentarlo
```

---

## Checklist Rápido para Resolver OOM

- [ ] Confirmar OOM con `dmesg | grep -i oom`
- [ ] Verificar memoria/swap disponible: `free -h`
- [ ] Crear swap de 8 GiB: `sudo fallocate -l 8G /swapfile && ...`
- [ ] Activar swap: `sudo swapon /swapfile`
- [ ] Verificar: `swapon --show`
- [ ] Reintentar instalación con `--no-cache-dir`
- [ ] (Opcional) Hacer swap persistente en `/etc/fstab`
- [ ] (Alternativa) Instalar vía conda si pip sigue fallando

---

## Recursos Adicionales

- **PyTorch Installation Guide:** https://pytorch.org/get-started/locally/
- **Linux Memory Management:** `man 8 mkswap`, `man 8 swapon`
- **Conda Docs:** https://docs.conda.io/

---

## Historial de Problemas Resueltos

### Caso: ConvNeXtPose Demo (Oct 2025)
- **Síntoma:** `pip install torch==1.13.1+cu116` matado con exit 137
- **Diagnóstico:** OOM kill confirmado en dmesg (~5.7 GiB RSS usado)
- **Solución:** 
  1. Añadido swap de 8 GiB
  2. Reintentado con `--no-cache-dir`
  3. Instalación exitosa
- **Prevención:** Mantener swap activo permanentemente

---

**Última actualización:** 31 de Octubre, 2025
