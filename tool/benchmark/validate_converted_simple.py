#!/usr/bin/env python3
"""
Script Simplificado de Validación de Checkpoints Convertidos

Compara checkpoints originales vs convertidos sin dependencias complejas.
Solo verifica:
1. Estructura de claves
2. Igualdad de pesos
3. Capacidad de carga

Uso:
    python validate_converted_simple.py --model M
    python validate_converted_simple.py --model L

Autor: Sistema de validación
Fecha: 2025-01-17
"""

import torch
import numpy as np
import argparse
from pathlib import Path
from collections import OrderedDict


def analyze_checkpoint_keys(state_dict, name="Checkpoint"):
    """Analiza y clasifica las claves del checkpoint."""
    head_keys = [k for k in state_dict.keys() if 'head' in k and 'deconv_layers' in k]
    backbone_keys = [k for k in state_dict.keys() if 'backbone' in k]
    
    # Detectar formato
    has_dwconv = any('.dwconv.' in k for k in head_keys)
    has_sequential = any(('.0.' in k or '.1.' in k or '.2.' in k) for k in head_keys)
    has_modulelist = any('.deconv_layers.0.' in k for k in head_keys)
    
    if has_dwconv:
        format_type = 'legacy_correct'
    elif has_sequential:
        format_type = 'legacy_sequential'
    elif has_modulelist:
        format_type = 'new_modulelist'
    else:
        format_type = 'unknown'
    
    return {
        'name': name,
        'format': format_type,
        'total_keys': len(state_dict),
        'head_keys': len(head_keys),
        'backbone_keys': len(backbone_keys),
        'sample_head_keys': sorted(head_keys)[:5]
    }


def compare_state_dicts(dict1, dict2, tolerance=1e-6):
    """Compara dos state_dicts y retorna estadísticas."""
    
    # Normalizar claves
    def normalize_dict(d):
        normalized = OrderedDict()
        for k, v in d.items():
            # Remover prefijo 'module.' si existe
            norm_key = k.replace('module.', '')
            
            # Convertir claves Sequential a formato legacy
            if '.0.' in norm_key and 'deconv_layers_' in norm_key:
                norm_key = norm_key.replace('.0.', '.dwconv.')
            elif '.1.' in norm_key and 'deconv_layers_' in norm_key:
                norm_key = norm_key.replace('.1.', '.norm.')
            elif '.2.' in norm_key and 'deconv_layers_' in norm_key:
                norm_key = norm_key.replace('.2.', '.pwconv.')
            
            normalized[norm_key] = v
        return normalized
    
    norm_dict1 = normalize_dict(dict1)
    norm_dict2 = normalize_dict(dict2)
    
    keys1 = set(norm_dict1.keys())
    keys2 = set(norm_dict2.keys())
    
    common_keys = keys1 & keys2
    only_in_1 = keys1 - keys2
    only_in_2 = keys2 - keys1
    
    # Comparar pesos
    identical_count = 0
    different_count = 0
    max_diff = 0.0
    different_keys = []
    
    for key in common_keys:
        w1 = norm_dict1[key]
        w2 = norm_dict2[key]
        
        if w1.shape != w2.shape:
            different_count += 1
            different_keys.append((key, 'shape_mismatch', f"{w1.shape} vs {w2.shape}"))
            continue
        
        diff = torch.abs(w1 - w2).max().item()
        max_diff = max(max_diff, diff)
        
        if diff > tolerance:
            different_count += 1
            different_keys.append((key, 'value_diff', diff))
        else:
            identical_count += 1
    
    return {
        'common_keys': len(common_keys),
        'only_in_dict1': len(only_in_1),
        'only_in_dict2': len(only_in_2),
        'identical_weights': identical_count,
        'different_weights': different_count,
        'max_difference': max_diff,
        'different_keys': different_keys,
        'keys_only_in_1': list(only_in_1)[:5],
        'keys_only_in_2': list(only_in_2)[:5],
        'all_identical': (different_count == 0 and len(only_in_1) == 0 and len(only_in_2) == 0)
    }


def main():
    parser = argparse.ArgumentParser(
        description='Validación simplificada de checkpoints convertidos'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['M', 'L', 'XS', 'S'],
        help='Modelo a validar'
    )
    
    parser.add_argument(
        '--original-dir',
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
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    original_path = script_dir / args.original_dir / f'snapshot_{args.model}.pth'
    converted_path = script_dir / args.converted_dir / f'snapshot_{args.model}_converted.pth'
    
    # Verificar existencia
    if not original_path.exists():
        print(f"❌ Checkpoint original no encontrado: {original_path}")
        return 1
    
    if not converted_path.exists():
        print(f"❌ Checkpoint convertido no encontrado: {converted_path}")
        print(f"   Primero ejecuta: python convert_checkpoint_format.py --model {args.model}")
        return 1
    
    print(f"\n{'='*80}")
    print(f"🔬 VALIDACIÓN DE CHECKPOINT - ConvNeXtPose-{args.model}")
    print(f"{'='*80}\n")
    
    # Cargar checkpoints
    print("📂 Cargando checkpoints...")
    ckpt_orig = torch.load(original_path, map_location='cpu')
    ckpt_conv = torch.load(converted_path, map_location='cpu')
    
    if 'network' not in ckpt_orig or 'network' not in ckpt_conv:
        print("❌ Error: Checkpoints no tienen clave 'network'")
        return 1
    
    state_dict_orig = ckpt_orig['network']
    state_dict_conv = ckpt_conv['network']
    
    print(f"   ✓ Original cargado:   {len(state_dict_orig)} claves")
    print(f"   ✓ Convertido cargado: {len(state_dict_conv)} claves\n")
    
    # Análisis de estructura
    print(f"{'='*80}")
    print("📊 ANÁLISIS DE ESTRUCTURA")
    print(f"{'='*80}\n")
    
    analysis_orig = analyze_checkpoint_keys(state_dict_orig, "Original")
    analysis_conv = analyze_checkpoint_keys(state_dict_conv, "Convertido")
    
    print(f"Checkpoint Original:")
    print(f"   Formato:      {analysis_orig['format']}")
    print(f"   Total claves: {analysis_orig['total_keys']}")
    print(f"   Claves head:  {analysis_orig['head_keys']}")
    print(f"   Claves backbone: {analysis_orig['backbone_keys']}")
    print(f"\n   Primeras 5 claves del head:")
    for key in analysis_orig['sample_head_keys']:
        print(f"      - {key}")
    
    print(f"\nCheckpoint Convertido:")
    print(f"   Formato:      {analysis_conv['format']}")
    print(f"   Total claves: {analysis_conv['total_keys']}")
    print(f"   Claves head:  {analysis_conv['head_keys']}")
    print(f"   Claves backbone: {analysis_conv['backbone_keys']}")
    print(f"\n   Primeras 5 claves del head:")
    for key in analysis_conv['sample_head_keys']:
        print(f"      - {key}")
    
    # Comparación de pesos
    print(f"\n{'='*80}")
    print("🔍 COMPARACIÓN DE PESOS")
    print(f"{'='*80}\n")
    
    comparison = compare_state_dicts(state_dict_orig, state_dict_conv)
    
    print(f"Claves comunes:         {comparison['common_keys']}")
    print(f"Solo en original:       {comparison['only_in_dict1']}")
    print(f"Solo en convertido:     {comparison['only_in_dict2']}")
    print(f"\nPesos idénticos:        {comparison['identical_weights']}")
    print(f"Pesos diferentes:       {comparison['different_weights']}")
    print(f"Diferencia máxima:      {comparison['max_difference']:.2e}\n")
    
    if comparison['only_in_dict1'] > 0:
        print(f"⚠️  Claves solo en original (primeras 5):")
        for key in comparison['keys_only_in_1']:
            print(f"   - {key}")
        print()
    
    if comparison['only_in_dict2'] > 0:
        print(f"⚠️  Claves solo en convertido (primeras 5):")
        for key in comparison['keys_only_in_2']:
            print(f"   - {key}")
        print()
    
    if comparison['different_weights'] > 0:
        print(f"⚠️  Pesos diferentes (primeros 10):")
        for key, reason, detail in comparison['different_keys'][:10]:
            if reason == 'shape_mismatch':
                print(f"   - {key}: {detail}")
            else:
                print(f"   - {key}: diff={detail:.2e}")
        print()
    
    # Resumen final
    print(f"{'='*80}")
    print("📋 RESUMEN")
    print(f"{'='*80}\n")
    
    format_ok = (analysis_conv['format'] == 'legacy_correct')
    weights_ok = comparison['all_identical']
    
    print(f"✓ Formato convertido correcto:  {'✅ SÍ' if format_ok else '❌ NO'}")
    print(f"✓ Pesos idénticos:               {'✅ SÍ' if weights_ok else '❌ NO'}")
    
    if format_ok and weights_ok:
        print(f"\n{'='*80}")
        print("✅ VALIDACIÓN EXITOSA")
        print(f"{'='*80}")
        print("\nEl checkpoint convertido:")
        print("  • Tiene el formato legacy correcto (.dwconv/.norm/.pwconv)")
        print("  • Preserva exactamente los mismos pesos que el original")
        print("  • Debería cargarse sin remapping ni strict=False")
        print(f"\n🚀 Próximo paso: Ejecutar benchmark con checkpoint convertido\n")
        return 0
    else:
        if not format_ok:
            print(f"\n⚠️  El formato aún no es el correcto")
            print(f"    Formato detectado: {analysis_conv['format']}")
            print(f"    Formato esperado:  legacy_correct\n")
        
        if not weights_ok:
            print(f"\n⚠️  Los pesos no son idénticos")
            print(f"    Diferencia máxima: {comparison['max_difference']:.2e}")
            print(f"    Pesos diferentes:  {comparison['different_weights']}\n")
        
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
