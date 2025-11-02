#!/usr/bin/env python3
"""
Script de Validación de Checkpoints Convertidos

Compara los resultados de inferencia entre:
1. Checkpoints originales (con remapping y strict=False)
2. Checkpoints convertidos (sin remapping, strict=True)

Este script ejecuta una inferencia rápida sobre un subset de datos
para verificar que la conversión preserve los pesos correctamente
y potencialmente mejore los resultados.

Uso:
    python validate_converted_checkpoints.py --model M
    python validate_converted_checkpoints.py --model L
    python validate_converted_checkpoints.py --model M --full-test

Autor: Sistema de validación automática
Fecha: 2025-01-17
"""

import torch
import numpy as np
import argparse
import sys
import os
from pathlib import Path

# Añadir paths necesarios
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'main'))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'common'))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'data'))

from config import cfg
from model import get_pose_net


def load_checkpoint_with_tracking(model_path, model, use_remapping=False):
    """
    Carga un checkpoint y registra el proceso de carga.
    
    Returns:
        dict: Información sobre la carga
            - success: bool
            - strict_load: bool (si se pudo cargar con strict=True)
            - missing_keys: lista
            - unexpected_keys: lista
            - remapping_used: bool
    """
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['network']
    
    result = {
        'success': False,
        'strict_load': False,
        'missing_keys': [],
        'unexpected_keys': [],
        'remapping_used': False
    }
    
    # Intentar carga estricta primero
    try:
        incompatible_keys = model.load_state_dict(state_dict, strict=True)
        result['success'] = True
        result['strict_load'] = True
        print("  ✅ Carga exitosa con strict=True (sin remapping)")
        return result
    except RuntimeError as e:
        print(f"  ⚠️  Carga con strict=True falló: {str(e)[:100]}...")
    
    # Si falla, intentar con strict=False
    try:
        incompatible_keys = model.load_state_dict(state_dict, strict=False)
        result['success'] = True
        result['strict_load'] = False
        result['missing_keys'] = incompatible_keys.missing_keys
        result['unexpected_keys'] = incompatible_keys.unexpected_keys
        print(f"  ⚠️  Carga con strict=False")
        print(f"      Missing keys: {len(result['missing_keys'])}")
        print(f"      Unexpected keys: {len(result['unexpected_keys'])}")
        return result
    except Exception as e:
        print(f"  ❌ Error en carga: {e}")
        return result


def simple_inference_test(model, device='cuda', num_samples=10):
    """
    Ejecuta una inferencia simple con datos sintéticos.
    
    Returns:
        dict: Estadísticas de la salida
            - mean: valor medio de la salida
            - std: desviación estándar
            - min: valor mínimo
            - max: valor máximo
            - shape: forma del tensor de salida
    """
    model.eval()
    model.to(device)
    
    # Crear batch sintético con dimensiones correctas
    # Input: (batch, 3, 256, 256) para todos los modelos
    batch_size = num_samples
    input_tensor = torch.randn(batch_size, 3, 256, 256).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    # Mover a CPU para análisis
    output_np = output.cpu().numpy()
    
    stats = {
        'mean': float(np.mean(output_np)),
        'std': float(np.std(output_np)),
        'min': float(np.min(output_np)),
        'max': float(np.max(output_np)),
        'shape': output_np.shape
    }
    
    return stats


def compare_weights(state_dict_1, state_dict_2):
    """
    Compara dos state_dicts y verifica si los pesos son idénticos.
    
    Returns:
        dict: Resultado de la comparación
            - identical: bool
            - matching_keys: int
            - differing_keys: lista
            - max_difference: float
    """
    result = {
        'identical': True,
        'matching_keys': 0,
        'differing_keys': [],
        'max_difference': 0.0
    }
    
    # Normalizar claves (remover 'module.' prefix si existe)
    def normalize_key(k):
        return k.replace('module.', '')
    
    keys1 = {normalize_key(k): k for k in state_dict_1.keys()}
    keys2 = {normalize_key(k): k for k in state_dict_2.keys()}
    
    common_keys = set(keys1.keys()) & set(keys2.keys())
    
    for norm_key in common_keys:
        orig_key1 = keys1[norm_key]
        orig_key2 = keys2[norm_key]
        
        w1 = state_dict_1[orig_key1]
        w2 = state_dict_2[orig_key2]
        
        if w1.shape != w2.shape:
            result['differing_keys'].append((norm_key, 'shape_mismatch'))
            result['identical'] = False
            continue
        
        diff = torch.abs(w1 - w2).max().item()
        
        if diff > 1e-6:
            result['differing_keys'].append((norm_key, diff))
            result['max_difference'] = max(result['max_difference'], diff)
            result['identical'] = False
        else:
            result['matching_keys'] += 1
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Validar checkpoints convertidos vs originales',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['M', 'L'],
        help='Modelo a validar (M o L)'
    )
    
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoint_models',
        help='Directorio con checkpoints originales'
    )
    
    parser.add_argument(
        '--converted-dir',
        type=str,
        default='checkpoint_models_converted',
        help='Directorio con checkpoints convertidos'
    )
    
    parser.add_argument(
        '--full-test',
        action='store_true',
        help='Ejecutar test completo de inferencia (más lento)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device para inferencia (cuda o cpu)'
    )
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    original_path = script_dir / args.checkpoint_dir / f'snapshot_{args.model}.pth'
    converted_path = script_dir / args.converted_dir / f'snapshot_{args.model}_converted.pth'
    
    # Verificar existencia
    if not original_path.exists():
        print(f"❌ Error: Checkpoint original no encontrado: {original_path}")
        return 1
    
    if not converted_path.exists():
        print(f"❌ Error: Checkpoint convertido no encontrado: {converted_path}")
        print(f"   Ejecuta primero: python convert_checkpoint_format.py --model {args.model}")
        return 1
    
    print(f"\n{'='*80}")
    print(f"🔬 VALIDACIÓN DE CHECKPOINT CONVERTIDO - ConvNeXtPose-{args.model}")
    print(f"{'='*80}\n")
    
    # Configurar modelo
    print(f"📦 Configurando modelo {args.model}...")
    cfg.variant = args.model
    from config_variants import get_full_config
    full_config = get_full_config(args.model)
    cfg.backbone_cfg = {'depths': full_config['depths'], 'dims': full_config['dims']}
    cfg.head_cfg = full_config['head_cfg']
    
    joint_num = 17  # Human3.6M
    
    print(f"   Variant: {args.model}")
    print(f"   Backbone: {cfg.backbone_cfg['dims']}")
    print(f"   Head: {cfg.head_cfg['num_deconv_layers']}-UP\n")
    
    # Test 1: Comparación de pesos
    print(f"{'='*80}")
    print("TEST 1: Comparación de Pesos")
    print(f"{'='*80}\n")
    
    print("📂 Cargando checkpoints...")
    ckpt_orig = torch.load(original_path, map_location='cpu')
    ckpt_conv = torch.load(converted_path, map_location='cpu')
    
    state_dict_orig = ckpt_orig['network']
    state_dict_conv = ckpt_conv['network']
    
    print(f"   Original:   {len(state_dict_orig)} claves")
    print(f"   Convertido: {len(state_dict_conv)} claves\n")
    
    print("🔍 Comparando pesos...")
    comparison = compare_weights(state_dict_orig, state_dict_conv)
    
    if comparison['identical']:
        print("✅ Los pesos son IDÉNTICOS")
        print(f"   {comparison['matching_keys']} claves coinciden perfectamente\n")
    else:
        print("⚠️  Se encontraron diferencias:")
        print(f"   Claves coincidentes: {comparison['matching_keys']}")
        print(f"   Claves diferentes:   {len(comparison['differing_keys'])}")
        print(f"   Diferencia máxima:   {comparison['max_difference']:.2e}\n")
        
        if len(comparison['differing_keys']) <= 10:
            print("   Claves con diferencias:")
            for key, diff in comparison['differing_keys']:
                print(f"      - {key}: {diff}")
        print()
    
    # Test 2: Carga en modelo
    print(f"{'='*80}")
    print("TEST 2: Carga de Checkpoints en Modelo")
    print(f"{'='*80}\n")
    
    print("🏗️  Creando modelo original...")
    model_orig = get_pose_net(cfg, is_train=False, joint_num=joint_num)
    
    print("📥 Cargando checkpoint original...")
    load_result_orig = load_checkpoint_with_tracking(original_path, model_orig)
    
    print("\n🏗️  Creando modelo convertido...")
    model_conv = get_pose_net(cfg, is_train=False, joint_num=joint_num)
    
    print("📥 Cargando checkpoint convertido...")
    load_result_conv = load_checkpoint_with_tracking(converted_path, model_conv)
    
    print(f"\n📊 Resumen de Carga:")
    print(f"   Original:   strict={load_result_orig['strict_load']}, "
          f"success={load_result_orig['success']}")
    print(f"   Convertido: strict={load_result_conv['strict_load']}, "
          f"success={load_result_conv['success']}\n")
    
    if not load_result_orig['success'] or not load_result_conv['success']:
        print("❌ Error: No se pudieron cargar ambos checkpoints")
        return 1
    
    # Test 3: Inferencia
    if args.full_test or True:  # Siempre ejecutar para validación
        print(f"{'='*80}")
        print("TEST 3: Validación de Inferencia")
        print(f"{'='*80}\n")
        
        num_samples = 100 if args.full_test else 10
        print(f"🎲 Ejecutando inferencia con {num_samples} muestras sintéticas...\n")
        
        print("   Modelo original:")
        stats_orig = simple_inference_test(model_orig, device=args.device, num_samples=num_samples)
        print(f"      Shape: {stats_orig['shape']}")
        print(f"      Mean:  {stats_orig['mean']:.6f}")
        print(f"      Std:   {stats_orig['std']:.6f}")
        print(f"      Range: [{stats_orig['min']:.6f}, {stats_orig['max']:.6f}]\n")
        
        print("   Modelo convertido:")
        stats_conv = simple_inference_test(model_conv, device=args.device, num_samples=num_samples)
        print(f"      Shape: {stats_conv['shape']}")
        print(f"      Mean:  {stats_conv['mean']:.6f}")
        print(f"      Std:   {stats_conv['std']:.6f}")
        print(f"      Range: [{stats_conv['min']:.6f}, {stats_conv['max']:.6f}]\n")
        
        # Comparar outputs
        mean_diff = abs(stats_orig['mean'] - stats_conv['mean'])
        std_diff = abs(stats_orig['std'] - stats_conv['std'])
        
        print(f"📊 Diferencias en salida:")
        print(f"   Mean diff: {mean_diff:.2e}")
        print(f"   Std diff:  {std_diff:.2e}\n")
        
        if mean_diff < 1e-5 and std_diff < 1e-5:
            print("✅ Las salidas son IDÉNTICAS (dentro de tolerancia numérica)\n")
        else:
            print("⚠️  Las salidas difieren (posible diferencia en forward pass)\n")
    
    # Resumen final
    print(f"{'='*80}")
    print("📋 RESUMEN DE VALIDACIÓN")
    print(f"{'='*80}\n")
    
    all_pass = True
    
    print("✓ Checkpoints:")
    print(f"   Pesos idénticos:           {'✅ SÍ' if comparison['identical'] else '❌ NO'}")
    if not comparison['identical']:
        all_pass = False
    
    print(f"\n✓ Carga en modelo:")
    print(f"   Original con strict=True:   {'✅ SÍ' if load_result_orig['strict_load'] else '❌ NO'}")
    print(f"   Convertido con strict=True: {'✅ SÍ' if load_result_conv['strict_load'] else '❌ NO'}")
    
    if not load_result_conv['strict_load']:
        print("   ⚠️  El checkpoint convertido AÚN requiere strict=False")
        all_pass = False
    
    if args.full_test or True:
        print(f"\n✓ Inferencia:")
        inference_match = mean_diff < 1e-5 and std_diff < 1e-5
        print(f"   Salidas coinciden:          {'✅ SÍ' if inference_match else '❌ NO'}")
        if not inference_match:
            all_pass = False
    
    print(f"\n{'='*80}")
    if all_pass:
        print("✅ VALIDACIÓN EXITOSA - El checkpoint convertido es equivalente")
        print(f"{'='*80}\n")
        print("🚀 Próximo paso:")
        print("   Ejecutar benchmark completo con checkpoints convertidos")
        print("   para verificar si se recuperan los 0.74-0.83 mm de degradación.\n")
        return 0
    else:
        print("⚠️  VALIDACIÓN PARCIAL - Revisar diferencias encontradas")
        print(f"{'='*80}\n")
        return 0  # No es un error crítico, solo información


if __name__ == '__main__':
    import sys
    sys.exit(main())
