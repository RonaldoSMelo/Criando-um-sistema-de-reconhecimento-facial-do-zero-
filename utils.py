import cv2
import numpy as np
import os
import json
from datetime import datetime

def create_sample_faces():
    """
    Cria estrutura de diretórios de exemplo para faces
    """
    if not os.path.exists('faces'):
        os.makedirs('faces')
    
    # Cria diretórios de exemplo
    sample_names = ['Joao', 'Maria', 'Pedro']
    
    for name in sample_names:
        person_dir = os.path.join('faces', name)
        if not os.path.exists(person_dir):
            os.makedirs(person_dir)
            print(f"Diretório criado: {person_dir}")
    
    print("Estrutura de diretórios de exemplo criada!")
    print("Adicione fotos das pessoas nos respectivos diretórios")

def save_detection_results(results, output_file):
    """
    Salva resultados de detecção em arquivo JSON
    
    Args:
        results (list): Lista de resultados de detecção
        output_file (str): Caminho para arquivo de saída
    """
    timestamp = datetime.now().isoformat()
    
    data = {
        'timestamp': timestamp,
        'total_faces': len(results),
        'detections': []
    }
    
    for i, face in enumerate(results):
        detection = {
            'face_id': i + 1,
            'bbox': face['bbox'],
            'confidence': face['confidence']
        }
        data['detections'].append(detection)
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Resultados salvos em: {output_file}")
    except Exception as e:
        print(f"Erro ao salvar resultados: {e}")

def load_detection_results(input_file):
    """
    Carrega resultados de detecção de arquivo JSON
    
    Args:
        input_file (str): Caminho para arquivo de entrada
        
    Returns:
        dict: Dados carregados
    """
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Resultados carregados de: {input_file}")
        return data
    except Exception as e:
        print(f"Erro ao carregar resultados: {e}")
        return None

def draw_detection_grid(image, faces, grid_size=(3, 3)):
    """
    Desenha faces detectadas em uma grade
    
    Args:
        image: Imagem original
        faces (list): Lista de faces detectadas
        grid_size (tuple): Tamanho da grade (linhas, colunas)
        
    Returns:
        numpy.ndarray: Imagem com grade de faces
    """
    if not faces:
        return image
    
    # Calcula tamanho da grade
    rows, cols = grid_size
    cell_width = image.shape[1] // cols
    cell_height = image.shape[0] // rows
    
    result_image = image.copy()
    
    # Desenha linhas da grade
    for i in range(1, rows):
        y = i * cell_height
        cv2.line(result_image, (0, y), (image.shape[1], y), (128, 128, 128), 1)
    
    for i in range(1, cols):
        x = i * cell_width
        cv2.line(result_image, (x, 0), (x, image.shape[0]), (128, 128, 128), 1)
    
    # Distribui faces na grade
    for i, face in enumerate(faces):
        if i >= rows * cols:
            break
        
        row = i // cols
        col = i % cols
        
        x1, y1, x2, y2 = face['bbox']
        
        # Calcula posição na grade
        grid_x = col * cell_width + 10
        grid_y = row * cell_height + 30
        
        # Desenha face na grade
        cv2.rectangle(result_image, (grid_x, grid_y), 
                     (grid_x + 100, grid_y + 100), (0, 255, 0), 2)
        
        # Adiciona texto
        cv2.putText(result_image, f"Face {i+1}", (grid_x, grid_y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return result_image

def calculate_detection_metrics(results_list):
    """
    Calcula métricas de detecção
    
    Args:
        results_list (list): Lista de listas de resultados
        
    Returns:
        dict: Métricas calculadas
    """
    if not results_list:
        return {}
    
    total_detections = sum(len(results) for results in results_list)
    avg_detections = total_detections / len(results_list)
    
    # Calcula confiança média
    all_confidences = []
    for results in results_list:
        for face in results:
            all_confidences.append(face['confidence'])
    
    avg_confidence = np.mean(all_confidences) if all_confidences else 0
    
    # Calcula variação no número de detecções
    detection_counts = [len(results) for results in results_list]
    detection_variance = np.var(detection_counts) if len(detection_counts) > 1 else 0
    
    metrics = {
        'total_frames': len(results_list),
        'total_detections': total_detections,
        'average_detections_per_frame': avg_detections,
        'average_confidence': avg_confidence,
        'detection_variance': detection_variance,
        'min_detections': min(detection_counts) if detection_counts else 0,
        'max_detections': max(detection_counts) if detection_counts else 0
    }
    
    return metrics

def print_detection_metrics(metrics):
    """
    Imprime métricas de detecção de forma formatada
    
    Args:
        metrics (dict): Métricas calculadas
    """
    if not metrics:
        print("Nenhuma métrica disponível")
        return
    
    print("\n" + "="*50)
    print("MÉTRICAS DE DETECÇÃO")
    print("="*50)
    
    print(f"Total de frames processados: {metrics['total_frames']}")
    print(f"Total de faces detectadas: {metrics['total_detections']}")
    print(f"Média de detecções por frame: {metrics['average_detections_per_frame']:.2f}")
    print(f"Confiança média: {metrics['average_confidence']:.3f}")
    print(f"Variação nas detecções: {metrics['detection_variance']:.2f}")
    print(f"Detecções mínimas por frame: {metrics['min_detections']}")
    print(f"Detecções máximas por frame: {metrics['max_detections']}")
    
    print("="*50)

def create_face_database_summary():
    """
    Cria um resumo do banco de dados de faces
    """
    try:
        import pickle
        
        if os.path.exists('models/face_database.pkl'):
            with open('models/face_database.pkl', 'rb') as f:
                data = pickle.load(f)
            
            known_faces = data.get('known_faces', {})
            
            print("\n" + "="*50)
            print("RESUMO DO BANCO DE DADOS DE FACES")
            print("="*50)
            
            if known_faces:
                for name, faces in known_faces.items():
                    print(f"{name}: {len(faces)} amostras")
                print(f"\nTotal de pessoas: {len(known_faces)}")
                print(f"Total de amostras: {sum(len(faces) for faces in known_faces.values())}")
            else:
                print("Nenhuma face conhecida no banco de dados")
            
            print("="*50)
            
        else:
            print("Banco de dados de faces não encontrado")
            
    except Exception as e:
        print(f"Erro ao carregar banco de dados: {e}")

def validate_image_file(file_path):
    """
    Valida se um arquivo é uma imagem válida
    
    Args:
        file_path (str): Caminho para o arquivo
        
    Returns:
        bool: True se for uma imagem válida
    """
    if not os.path.exists(file_path):
        return False
    
    # Verifica extensão
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    if not file_path.lower().endswith(valid_extensions):
        return False
    
    # Tenta carregar a imagem
    try:
        image = cv2.imread(file_path)
        return image is not None
    except:
        return False

def get_image_info(file_path):
    """
    Obtém informações básicas de uma imagem
    
    Args:
        file_path (str): Caminho para a imagem
        
    Returns:
        dict: Informações da imagem
    """
    if not validate_image_file(file_path):
        return None
    
    try:
        image = cv2.imread(file_path)
        
        info = {
            'file_path': file_path,
            'file_size': os.path.getsize(file_path),
            'dimensions': image.shape,
            'width': image.shape[1],
            'height': image.shape[0],
            'channels': image.shape[2] if len(image.shape) > 2 else 1,
            'data_type': str(image.dtype)
        }
        
        return info
        
    except Exception as e:
        print(f"Erro ao obter informações da imagem: {e}")
        return None
