#!/usr/bin/env python3
"""
Script de instalação e configuração do sistema de reconhecimento facial
"""

import os
import sys
import subprocess
import importlib.util

def check_python_version():
    """Verifica se a versão do Python é compatível"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 ou superior é necessário!")
        print(f"Versão atual: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detectado")
    return True

def check_dependencies():
    """Verifica dependências instaladas"""
    print("\n🔍 Verificando dependências...")
    
    required_packages = [
        'tensorflow',
        'torch',
        'torchvision',
        'transformers',
        'opencv-python',
        'numpy',
        'Pillow',
        'scikit-learn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
            elif package == 'Pillow':
                import PIL
            else:
                importlib.import_module(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - NÃO INSTALADO")
            missing_packages.append(package)
    
    return missing_packages

def install_dependencies(packages):
    """Instala dependências ausentes"""
    if not packages:
        print("\n✅ Todas as dependências estão instaladas!")
        return True
    
    print(f"\n📦 Instalando {len(packages)} dependências...")
    
    for package in packages:
        print(f"\nInstalando {package}...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✅ {package} instalado com sucesso!")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erro ao instalar {package}: {e}")
            return False
    
    return True

def create_directories():
    """Cria diretórios necessários"""
    print("\n📁 Criando diretórios...")
    
    directories = ['models', 'faces', 'logs', 'results']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Diretório criado: {directory}")
        else:
            print(f"✅ Diretório já existe: {directory}")

def download_models():
    """Baixa modelos pré-treinados"""
    print("\n🤖 Baixando modelos pré-treinados...")
    
    try:
        # Testa importação dos modelos
        from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoModel
        
        print("Baixando modelo de detecção...")
        processor = AutoImageProcessor.from_pretrained("facebook/detr-resnet-50")
        model = AutoModelForObjectDetection.from_pretrained("facebook/detr-resnet-50")
        
        print("Baixando modelo de reconhecimento...")
        processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
        model = AutoModel.from_pretrained("google/vit-base-patch16-224")
        
        print("✅ Modelos baixados com sucesso!")
        return True
        
    except Exception as e:
        print(f"❌ Erro ao baixar modelos: {e}")
        return False

def test_system():
    """Testa se o sistema está funcionando"""
    print("\n🧪 Testando sistema...")
    
    try:
        # Testa importações básicas
        from face_detector import FaceDetector
        from face_recognizer import FaceRecognizer
        from utils import create_sample_faces
        
        print("✅ Importações funcionando")
        
        # Testa criação de diretórios de exemplo
        create_sample_faces()
        print("✅ Utilitários funcionando")
        
        print("✅ Sistema funcionando corretamente!")
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste: {e}")
        return False

def create_sample_data():
    """Cria dados de exemplo"""
    print("\n📸 Criando dados de exemplo...")
    
    try:
        from utils import create_sample_faces
        create_sample_faces()
        
        print("✅ Dados de exemplo criados!")
        return True
        
    except Exception as e:
        print(f"❌ Erro ao criar dados de exemplo: {e}")
        return False

def print_usage_instructions():
    """Imprime instruções de uso"""
    print("\n" + "="*60)
    print("🎉 INSTALAÇÃO CONCLUÍDA COM SUCESSO!")
    print("="*60)
    
    print("\n📋 COMO USAR:")
    print("1. Sistema principal:")
    print("   python main.py")
    
    print("\n2. Treinamento de faces:")
    print("   python train_faces.py --interactive")
    
    print("\n3. Teste com imagens:")
    print("   python test_image.py --image foto.jpg")
    
    print("\n4. Demonstrações:")
    print("   python demo.py")
    
    print("\n5. Verificar configurações:")
    print("   python config.py")
    
    print("\n📚 DOCUMENTAÇÃO:")
    print("   - README.md: Documentação completa")
    print("   - config.py: Configurações do sistema")
    
    print("\n🔧 TROUBLESHOOTING:")
    print("   - Se houver problemas com CUDA, use: python main.py --no-huggingface")
    print("   - Para problemas de câmera, verifique se a webcam está funcionando")
    print("   - Para problemas de memória, reduza a resolução da câmera em config.py")
    
    print("\n" + "="*60)

def main():
    """Função principal de instalação"""
    print("🚀 INSTALADOR DO SISTEMA DE RECONHECIMENTO FACIAL")
    print("="*60)
    
    # Verifica versão do Python
    if not check_python_version():
        sys.exit(1)
    
    # Verifica dependências
    missing_packages = check_dependencies()
    
    # Instala dependências se necessário
    if missing_packages:
        install_choice = input(f"\nDeseja instalar as {len(missing_packages)} dependências ausentes? (s/n): ").lower()
        if install_choice == 's':
            if not install_dependencies(missing_packages):
                print("❌ Falha na instalação das dependências!")
                sys.exit(1)
        else:
            print("❌ Instalação cancelada pelo usuário!")
            sys.exit(1)
    
    # Cria diretórios
    create_directories()
    
    # Baixa modelos
    if not download_models():
        print("⚠️  Aviso: Modelos não puderam ser baixados automaticamente")
        print("   Eles serão baixados na primeira execução")
    
    # Testa sistema
    if not test_system():
        print("❌ Falha no teste do sistema!")
        sys.exit(1)
    
    # Cria dados de exemplo
    create_sample_data()
    
    # Instruções de uso
    print_usage_instructions()
    
    print("\n🎯 Próximos passos:")
    print("1. Execute 'python train_faces.py --interactive' para adicionar pessoas")
    print("2. Execute 'python main.py' para iniciar o sistema")
    print("3. Divirta-se com o reconhecimento facial!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Instalação interrompida pelo usuário!")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Erro durante a instalação: {e}")
        sys.exit(1)
