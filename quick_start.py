#!/usr/bin/env python3
"""
Script de início rápido para testar o sistema de reconhecimento facial
"""

import os
import sys

def check_environment():
    """Verifica se o ambiente está configurado corretamente"""
    print("🔍 Verificando ambiente...")
    
    # Verifica se os diretórios existem
    required_dirs = ['models', 'faces', 'logs', 'results']
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/")
        else:
            print(f"❌ {dir_name}/ - não encontrado")
            return False
    
    # Verifica se os arquivos principais existem
    required_files = [
        'face_detector.py',
        'face_recognizer.py', 
        'main.py',
        'utils.py'
    ]
    
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"✅ {file_name}")
        else:
            print(f"❌ {file_name} - não encontrado")
            return False
    
    return True

def test_imports():
    """Testa se as importações básicas funcionam"""
    print("\n🧪 Testando importações...")
    
    try:
        import cv2
        print("✅ OpenCV")
    except ImportError:
        print("❌ OpenCV - não instalado")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy")
    except ImportError:
        print("❌ NumPy - não instalado")
        return False
    
    try:
        import torch
        print("✅ PyTorch")
    except ImportError:
        print("❌ PyTorch - não instalado")
        return False
    
    try:
        from transformers import AutoImageProcessor
        print("✅ Transformers")
    except ImportError:
        print("❌ Transformers - não instalado")
        return False
    
    return True

def create_sample_structure():
    """Cria estrutura de exemplo"""
    print("\n📁 Criando estrutura de exemplo...")
    
    try:
        from utils import create_sample_faces
        create_sample_faces()
        print("✅ Estrutura de diretórios criada")
        return True
    except Exception as e:
        print(f"❌ Erro ao criar estrutura: {e}")
        return False

def main():
    """Função principal"""
    print("🚀 INÍCIO RÁPIDO - SISTEMA DE RECONHECIMENTO FACIAL")
    print("="*60)
    
    # Verifica ambiente
    if not check_environment():
        print("\n❌ Ambiente não configurado corretamente!")
        print("Execute: python install.py")
        return
    
    # Testa importações
    if not test_imports():
        print("\n❌ Dependências não instaladas!")
        print("Execute: pip install -r requirements.txt")
        return
    
    # Cria estrutura de exemplo
    if not create_sample_structure():
        print("\n❌ Erro ao criar estrutura de exemplo!")
        return
    
    print("\n" + "="*60)
    print("✅ AMBIENTE CONFIGURADO COM SUCESSO!")
    print("="*60)
    
    print("\n📋 PRÓXIMOS PASSOS:")
    print("1. Para treinar faces:")
    print("   python train_faces.py --interactive")
    
    print("\n2. Para executar o sistema:")
    print("   python main.py")
    
    print("\n3. Para demonstrações:")
    print("   python demo.py")
    
    print("\n4. Para testar com imagens:")
    print("   python test_image.py --image foto.jpg")
    
    print("\n5. Para ver exemplos de uso:")
    print("   python example_usage.py")
    
    print("\n🎯 RECOMENDAÇÃO:")
    print("Comece executando: python train_faces.py --interactive")
    print("para adicionar algumas pessoas ao sistema!")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Interrompido pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        print("Verifique se todas as dependências estão instaladas")
