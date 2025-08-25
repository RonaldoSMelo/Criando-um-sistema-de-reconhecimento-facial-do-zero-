#!/usr/bin/env python3
"""
Exemplo de uso do sistema de reconhecimento facial
"""

import cv2
import numpy as np
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
from utils import create_sample_faces, save_detection_results
import time

def example_basic_detection():
    """
    Exemplo básico de detecção de faces
    """
    print("=== Exemplo: Detecção Básica de Faces ===")
    
    # Inicializa detector
    detector = FaceDetector()
    
    # Carrega uma imagem de exemplo (substitua pelo caminho da sua imagem)
    image_path = "faces/example.jpg"  # Você pode usar qualquer imagem
    
    try:
        # Tenta carregar imagem
        image = cv2.imread(image_path)
        if image is None:
            print(f"Imagem não encontrada: {image_path}")
            print("Criando imagem de exemplo...")
            # Cria uma imagem de exemplo
            image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            # Adiciona um retângulo para simular uma face
            cv2.rectangle(image, (200, 150), (400, 350), (255, 255, 255), -1)
            cv2.imwrite("faces/example.jpg", image)
            print("Imagem de exemplo criada em faces/example.jpg")
        
        print(f"Processando imagem: {image_path}")
        
        # Detecta faces
        faces = detector.detect_faces(image)
        
        print(f"Faces detectadas: {len(faces)}")
        
        # Desenha resultados
        result_image = detector.draw_faces(image, faces)
        
        # Salva resultado
        cv2.imwrite("results/detection_example.jpg", result_image)
        print("Resultado salvo em results/detection_example.jpg")
        
        # Salva resultados em JSON
        save_detection_results(faces, "results/detection_results.json")
        
        return faces
        
    except Exception as e:
        print(f"Erro no exemplo: {e}")
        return []

def example_face_recognition():
    """
    Exemplo de reconhecimento facial
    """
    print("\n=== Exemplo: Reconhecimento Facial ===")
    
    # Inicializa componentes
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    
    # Verifica se há faces conhecidas
    known_count = recognizer.get_known_faces_count()
    print(f"Pessoas conhecidas no sistema: {known_count}")
    
    if known_count == 0:
        print("Nenhuma face conhecida! Execute o treinamento primeiro.")
        print("Use: python train_faces.py --interactive")
        return
    
    # Lista pessoas conhecidas
    known_faces = recognizer.list_known_faces()
    print(f"Pessoas: {', '.join(known_faces)}")
    
    # Simula reconhecimento de uma face
    print("\nSimulando reconhecimento...")
    
    # Cria uma imagem de teste
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Tenta reconhecer
    name, confidence = recognizer.recognize_face(test_image)
    
    if name:
        print(f"✓ Face reconhecida como: {name}")
        print(f"✓ Confiança: {confidence:.3f}")
    else:
        print(f"✗ Face não reconhecida")
        print(f"✗ Melhor similaridade: {confidence:.3f}")

def example_batch_processing():
    """
    Exemplo de processamento em lote
    """
    print("\n=== Exemplo: Processamento em Lote ===")
    
    # Inicializa detector
    detector = FaceDetector()
    
    # Simula múltiplas imagens
    num_images = 5
    results_list = []
    
    print(f"Processando {num_images} imagens simuladas...")
    
    for i in range(num_images):
        # Cria imagem simulada
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Simula detecção (resultado aleatório para demonstração)
        if np.random.random() > 0.3:  # 70% de chance de detectar face
            faces = [{
                'bbox': [100, 100, 300, 300],
                'confidence': np.random.uniform(0.7, 0.95)
            }]
        else:
            faces = []
        
        results_list.append(faces)
        print(f"  Imagem {i+1}: {len(faces)} faces detectadas")
    
    # Calcula métricas
    from utils import calculate_detection_metrics, print_detection_metrics
    
    metrics = calculate_detection_metrics(results_list)
    print_detection_metrics(metrics)

def example_configuration():
    """
    Exemplo de uso das configurações
    """
    print("\n=== Exemplo: Configurações do Sistema ===")
    
    try:
        from config import get_config, update_config, print_config_summary
        
        # Mostra configurações atuais
        print_config_summary()
        
        # Obtém configuração específica
        threshold = get_config('detection', 'confidence_threshold')
        print(f"\nThreshold de detecção atual: {threshold}")
        
        # Atualiza configuração
        new_threshold = 0.8
        update_config('detection', 'confidence_threshold', new_threshold)
        print(f"Threshold atualizado para: {new_threshold}")
        
        # Valida configurações
        from config import validate_config
        validate_config()
        
    except ImportError:
        print("Módulo de configuração não disponível")

def example_utilities():
    """
    Exemplo de uso dos utilitários
    """
    print("\n=== Exemplo: Utilitários ===")
    
    # Cria estrutura de diretórios de exemplo
    create_sample_faces()
    
    # Mostra resumo do banco de dados
    from utils import create_face_database_summary
    create_face_database_summary()
    
    # Valida arquivo de imagem
    from utils import validate_image_file, get_image_info
    
    test_file = "faces/example.jpg"
    if validate_image_file(test_file):
        print(f"\nArquivo válido: {test_file}")
        info = get_image_info(test_file)
        if info:
            print(f"Dimensões: {info['width']}x{info['height']}")
            print(f"Tamanho: {info['file_size']} bytes")
    else:
        print(f"Arquivo inválido: {test_file}")

def main():
    """
    Executa todos os exemplos
    """
    print("🚀 EXEMPLOS DE USO DO SISTEMA DE RECONHECIMENTO FACIAL")
    print("="*70)
    
    try:
        # Exemplo 1: Detecção básica
        example_basic_detection()
        
        # Exemplo 2: Reconhecimento facial
        example_face_recognition()
        
        # Exemplo 3: Processamento em lote
        example_batch_processing()
        
        # Exemplo 4: Configurações
        example_configuration()
        
        # Exemplo 5: Utilitários
        example_utilities()
        
        print("\n" + "="*70)
        print("✅ TODOS OS EXEMPLOS EXECUTADOS COM SUCESSO!")
        print("="*70)
        
        print("\n📚 PRÓXIMOS PASSOS:")
        print("1. Execute 'python install.py' para instalação completa")
        print("2. Execute 'python train_faces.py --interactive' para treinar faces")
        print("3. Execute 'python main.py' para usar o sistema completo")
        print("4. Execute 'python demo.py' para demonstrações interativas")
        
    except Exception as e:
        print(f"\n❌ Erro durante execução dos exemplos: {e}")
        print("Verifique se todas as dependências estão instaladas")

if __name__ == "__main__":
    main()
