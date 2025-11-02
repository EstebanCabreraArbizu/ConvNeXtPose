#!/usr/bin/env python3
"""
Script de Conversión de Formato de Checkpoints M/L

Este script convierte los checkpoints de ConvNeXtPose-M y ConvNeXtPose-L
del formato Sequential incorrecto al formato legacy correcto esperado por
la arquitectura actual.

Conversión aplicada:
    deconv_layers_N.0.* → deconv_layers_N.dwconv.*  (Depthwise convolution)
    deconv_layers_N.1.* → deconv_layers_N.norm.*    (Batch normalization)
    deconv_layers_N.2.* → deconv_layers_N.pwconv.*  (Pointwise convolution)

Uso:
    python convert_checkpoint_format.py --model M
    python convert_checkpoint_format.py --model L
    python convert_checkpoint_format.py --model M --dry-run  # Solo verificar

Autor: Sistema de corrección automática
Fecha: 2025-01-17
"""

import torch
import argparse
import os
from collections import OrderedDict
from pathlib import Path


def analyze_checkpoint_structure(checkpoint_path):
    """
    Analiza la estructura de un checkpoint y detecta el formato.
    
    Returns:
        dict: Información sobre el checkpoint
            - format: 'legacy_correct', 'legacy_sequential', 'new', 'unknown'
            - head_keys: Lista de claves del head
            - needs_conversion: bool
            - statistics: Diccionario con estadísticas
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'network' in checkpoint:
        state_dict = checkpoint['network']
    else:
        state_dict = checkpoint
    
    head_keys = [k for k in state_dict.keys() if 'head' in k and 'deconv_layers' in k]
    
    # Detectar formato
    has_dwconv = any('.dwconv.' in k for k in head_keys)
    has_sequential = any(('.0.' in k or '.1.' in k or '.2.' in k) for k in head_keys)
    has_modulelist = any('.deconv_layers.0.' in k for k in head_keys)
    
    if has_dwconv:
        format_type = 'legacy_correct'
        needs_conversion = False
    elif has_sequential:
        format_type = 'legacy_sequential'
        needs_conversion = True
    elif has_modulelist:
        format_type = 'new'
        needs_conversion = False
    else:
        format_type = 'unknown'
        needs_conversion = False
    
    # Estadísticas
    layer_counts = {}
    for i in [1, 2, 3]:
        layer_keys = [k for k in head_keys if f'deconv_layers_{i}' in k]
        layer_counts[f'layer_{i}'] = len(layer_keys)
    
    stats = {
        'total_head_keys': len(head_keys),
        'layer_counts': layer_counts,
        'backbone_keys': len([k for k in state_dict.keys() if 'backbone' in k]),
        'other_keys': len([k for k in state_dict.keys() if 'head' not in k and 'backbone' not in k])
    }
    
    return {
        'format': format_type,
        'head_keys': head_keys[:10],  # Primeras 10 para inspección
        'needs_conversion': needs_conversion,
        'statistics': stats,
        'checkpoint_keys': list(checkpoint.keys())
    }


def convert_checkpoint_format(input_path, output_path, verify=True):
    """
    Convierte un checkpoint del formato Sequential al formato legacy correcto.
    
    Args:
        input_path: Ruta al checkpoint original
        output_path: Ruta donde guardar el checkpoint convertido
        verify: Si True, verifica la conversión después de guardar
    
    Returns:
        dict: Resultados de la conversión
            - success: bool
            - converted_keys: int
            - skipped_keys: int
            - errors: lista de errores
    """
    print(f"\n{'='*80}")
    print(f"🔄 Convirtiendo checkpoint: {os.path.basename(input_path)}")
    print(f"{'='*80}\n")
    
    # Cargar checkpoint original
    checkpoint = torch.load(input_path, map_location='cpu')
    
    if 'network' not in checkpoint:
        return {
            'success': False,
            'converted_keys': 0,
            'skipped_keys': 0,
            'errors': ['Checkpoint no tiene clave "network"']
        }
    
    state_dict = checkpoint['network']
    new_state_dict = OrderedDict()
    
    converted_keys = 0
    skipped_keys = 0
    conversion_map = {}
    errors = []
    
    print("📋 Procesando claves...\n")
    
    for key, value in state_dict.items():
        original_key = key
        converted = False
        
        # Conversión de deconv_layers_N.0/1/2 → deconv_layers_N.dwconv/norm/pwconv
        if 'deconv_layers' in key:
            # Extraer el número de capa
            for layer_num in [1, 2, 3]:
                layer_prefix = f'deconv_layers_{layer_num}.'
                
                if layer_prefix in key:
                    # Convertir según el índice Sequential
                    if f'{layer_prefix}0.' in key:
                        # .0. es dwconv (depthwise convolution)
                        key = key.replace(f'{layer_prefix}0.', f'{layer_prefix}dwconv.')
                        converted = True
                        break
                    elif f'{layer_prefix}1.' in key:
                        # .1. es norm (batch normalization)
                        key = key.replace(f'{layer_prefix}1.', f'{layer_prefix}norm.')
                        converted = True
                        break
                    elif f'{layer_prefix}2.' in key:
                        # .2. es pwconv (pointwise convolution)
                        key = key.replace(f'{layer_prefix}2.', f'{layer_prefix}pwconv.')
                        converted = True
                        break
        
        new_state_dict[key] = value
        
        if converted:
            converted_keys += 1
            conversion_map[original_key] = key
            if converted_keys <= 5:  # Mostrar primeras 5 conversiones
                print(f"  ✓ {original_key}")
                print(f"    → {key}\n")
        else:
            skipped_keys += 1
    
    # Actualizar checkpoint
    checkpoint['network'] = new_state_dict
    
    print(f"{'='*80}")
    print(f"📊 Resumen de Conversión:")
    print(f"{'='*80}")
    print(f"  Claves convertidas:  {converted_keys}")
    print(f"  Claves sin cambios:  {skipped_keys}")
    print(f"  Total de claves:     {len(state_dict)}")
    print(f"{'='*80}\n")
    
    # Guardar checkpoint convertido
    print(f"💾 Guardando checkpoint convertido en:")
    print(f"   {output_path}\n")
    
    try:
        torch.save(checkpoint, output_path)
        print("✅ Checkpoint guardado exitosamente\n")
    except Exception as e:
        errors.append(f"Error al guardar checkpoint: {e}")
        return {
            'success': False,
            'converted_keys': converted_keys,
            'skipped_keys': skipped_keys,
            'errors': errors
        }
    
    # Verificación
    if verify:
        print(f"{'='*80}")
        print("🔍 Verificando checkpoint convertido...")
        print(f"{'='*80}\n")
        
        try:
            verify_checkpoint = torch.load(output_path, map_location='cpu')
            verify_state_dict = verify_checkpoint['network']
            
            # Verificar que todas las claves convertidas existen
            missing_keys = []
            for new_key in conversion_map.values():
                if new_key not in verify_state_dict:
                    missing_keys.append(new_key)
            
            if missing_keys:
                errors.append(f"Claves faltantes después de conversión: {missing_keys}")
            
            # Verificar estructura
            head_keys = [k for k in verify_state_dict.keys() if 'head' in k and 'deconv_layers' in k]
            has_dwconv = any('.dwconv.' in k for k in head_keys)
            has_sequential = any('.0.' in k or '.1.' in k or '.2.' in k for k in head_keys)
            
            print(f"  Formato legacy correcto (.dwconv/.norm/.pwconv): {'✅ SÍ' if has_dwconv else '❌ NO'}")
            print(f"  Formato Sequential (.0/.1/.2):                   {'❌ DETECTADO' if has_sequential else '✅ NO DETECTADO'}")
            
            if has_dwconv and not has_sequential:
                print("\n✅ Verificación exitosa: Checkpoint tiene formato correcto\n")
            else:
                errors.append("Formato incorrecto después de conversión")
                print("\n❌ Verificación fallida: El formato no es el esperado\n")
            
        except Exception as e:
            errors.append(f"Error durante verificación: {e}")
    
    return {
        'success': len(errors) == 0,
        'converted_keys': converted_keys,
        'skipped_keys': skipped_keys,
        'errors': errors,
        'conversion_map': conversion_map
    }


def main():
    parser = argparse.ArgumentParser(
        description='Convertir checkpoints M/L al formato legacy correcto',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
    # Convertir modelo M
    python convert_checkpoint_format.py --model M
    
    # Convertir modelo L con inspección previa
    python convert_checkpoint_format.py --model L --dry-run
    
    # Convertir con output personalizado
    python convert_checkpoint_format.py --model M --output snapshot_M_converted.pth
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['M', 'L'],
        help='Modelo a convertir (M o L)'
    )
    
    parser.add_argument(
        '--input-dir',
        type=str,
        default='checkpoint_models',
        help='Directorio con checkpoints originales (default: checkpoint_models)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='checkpoint_models_converted',
        help='Directorio para checkpoints convertidos (default: checkpoint_models_converted)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Nombre del archivo de salida (default: snapshot_{MODEL}_converted.pth)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Solo analizar estructura sin realizar conversión'
    )
    
    parser.add_argument(
        '--no-verify',
        action='store_true',
        help='No verificar checkpoint después de conversión'
    )
    
    args = parser.parse_args()
    
    # Construir rutas
    script_dir = Path(__file__).parent
    input_path = script_dir / args.input_dir / f'snapshot_{args.model}.pth'
    
    if not input_path.exists():
        print(f"❌ Error: Checkpoint no encontrado en {input_path}")
        return 1
    
    print(f"\n{'='*80}")
    print(f"🔍 Análisis de Checkpoint ConvNeXtPose-{args.model}")
    print(f"{'='*80}\n")
    print(f"📂 Input:  {input_path}")
    
    # Analizar estructura
    analysis = analyze_checkpoint_structure(input_path)
    
    print(f"\n📊 Formato detectado: {analysis['format']}")
    print(f"🔧 Necesita conversión: {'✅ SÍ' if analysis['needs_conversion'] else '❌ NO'}")
    
    print(f"\n📈 Estadísticas:")
    print(f"  Total claves head:    {analysis['statistics']['total_head_keys']}")
    for layer, count in analysis['statistics']['layer_counts'].items():
        print(f"  {layer}:              {count} claves")
    print(f"  Claves backbone:      {analysis['statistics']['backbone_keys']}")
    print(f"  Otras claves:         {analysis['statistics']['other_keys']}")
    
    print(f"\n📋 Primeras claves del head:")
    for i, key in enumerate(analysis['head_keys'], 1):
        print(f"  {i}. {key}")
    
    # Si es dry-run, terminar aquí
    if args.dry_run:
        print(f"\n{'='*80}")
        print("ℹ️  Modo dry-run: No se realizará conversión")
        print(f"{'='*80}\n")
        return 0
    
    # Si no necesita conversión, informar y salir
    if not analysis['needs_conversion']:
        print(f"\n{'='*80}")
        print(f"✅ El checkpoint ya tiene el formato correcto")
        print(f"{'='*80}\n")
        return 0
    
    # Preparar output
    output_dir = script_dir / args.output_dir
    output_dir.mkdir(exist_ok=True)
    
    if args.output:
        output_filename = args.output
    else:
        output_filename = f'snapshot_{args.model}_converted.pth'
    
    output_path = output_dir / output_filename
    
    print(f"📂 Output: {output_path}\n")
    
    # Realizar conversión
    result = convert_checkpoint_format(
        input_path,
        output_path,
        verify=not args.no_verify
    )
    
    # Mostrar resultado final
    print(f"{'='*80}")
    if result['success']:
        print(f"✅ CONVERSIÓN EXITOSA")
        print(f"{'='*80}")
        print(f"\n📦 Checkpoint convertido guardado en:")
        print(f"   {output_path}")
        print(f"\n📊 Resumen:")
        print(f"   Claves convertidas: {result['converted_keys']}")
        print(f"   Claves sin cambios: {result['skipped_keys']}")
        print(f"\n🚀 Próximos pasos:")
        print(f"   1. Copiar checkpoint convertido al directorio de benchmarks")
        print(f"   2. Ejecutar inference con el checkpoint convertido")
        print(f"   3. Comparar resultados con checkpoint original\n")
        return 0
    else:
        print(f"❌ CONVERSIÓN FALLIDA")
        print(f"{'='*80}")
        print(f"\n⚠️  Errores encontrados:")
        for error in result['errors']:
            print(f"   - {error}")
        print()
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
