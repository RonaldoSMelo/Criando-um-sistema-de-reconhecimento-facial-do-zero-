"""
Configurações do sistema de reconhecimento facial
"""

# Configurações de detecção
DETECTION_CONFIG = {
    'confidence_threshold': 0.7,  # Threshold de confiança para detecção
    'nms_threshold': 0.5,        # Threshold para Non-Maximum Suppression
    'min_face_size': 30,         # Tamanho mínimo da face em pixels
    'max_face_size': 1000,       # Tamanho máximo da face em pixels
}

# Configurações de reconhecimento
RECOGNITION_CONFIG = {
    'similarity_threshold': 0.85,  # Threshold de similaridade para reconhecimento
    'embedding_size': 768,         # Tamanho do embedding (ViT base)
    'max_faces_per_person': 10,   # Máximo de amostras por pessoa
}

# Configurações de câmera
CAMERA_CONFIG = {
    'width': 640,
    'height': 480,
    'fps': 30,
    'camera_id': 0,
}

# Configurações de modelos
MODEL_CONFIG = {
    'detection_model': 'facebook/detr-resnet-50',      # Modelo de detecção
    'recognition_model': 'google/vit-base-patch16-224', # Modelo de reconhecimento
    'device': 'auto',  # 'auto', 'cpu', 'cuda'
    'use_fp16': False,  # Usar precisão reduzida para acelerar
}

# Configurações de interface
UI_CONFIG = {
    'show_fps': True,
    'show_confidence': True,
    'show_bounding_boxes': True,
    'box_color_known': (0, 255, 0),      # Verde para faces conhecidas
    'box_color_unknown': (0, 0, 255),    # Vermelho para faces desconhecidas
    'text_color': (255, 255, 255),       # Branco para texto
    'font_scale': 0.6,
    'line_thickness': 2,
}

# Configurações de processamento
PROCESSING_CONFIG = {
    'batch_size': 1,              # Tamanho do batch para processamento
    'enable_augmentation': False, # Habilitar aumento de dados
    'normalize_images': True,     # Normalizar imagens
    'resize_method': 'bilinear',  # Método de redimensionamento
}

# Configurações de armazenamento
STORAGE_CONFIG = {
    'database_path': 'models/face_database.pkl',
    'models_dir': 'models/',
    'faces_dir': 'faces/',
    'backup_interval': 100,       # Fazer backup a cada N operações
    'max_database_size': 1000,    # Máximo de faces no banco de dados
}

# Configurações de logging
LOGGING_CONFIG = {
    'level': 'INFO',              # Nível de log
    'log_file': 'facial_recognition.log',
    'max_log_size': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
}

# Configurações de performance
PERFORMANCE_CONFIG = {
    'enable_caching': True,       # Habilitar cache de embeddings
    'cache_size': 1000,           # Tamanho do cache
    'enable_parallel': False,     # Processamento paralelo
    'max_workers': 4,             # Máximo de workers paralelos
}

# Configurações de segurança
SECURITY_CONFIG = {
    'encrypt_database': False,    # Criptografar banco de dados
    'max_login_attempts': 3,      # Máximo de tentativas de login
    'session_timeout': 3600,      # Timeout da sessão em segundos
}

def get_config(section, key=None):
    """
    Obtém configuração específica
    
    Args:
        section (str): Nome da seção de configuração
        key (str): Chave específica (opcional)
        
    Returns:
        Configuração solicitada
    """
    config_sections = {
        'detection': DETECTION_CONFIG,
        'recognition': RECOGNITION_CONFIG,
        'camera': CAMERA_CONFIG,
        'model': MODEL_CONFIG,
        'ui': UI_CONFIG,
        'processing': PROCESSING_CONFIG,
        'storage': STORAGE_CONFIG,
        'logging': LOGGING_CONFIG,
        'performance': PERFORMANCE_CONFIG,
        'security': SECURITY_CONFIG,
    }
    
    if section not in config_sections:
        raise ValueError(f"Seção de configuração '{section}' não encontrada")
    
    section_config = config_sections[section]
    
    if key is None:
        return section_config
    
    if key not in section_config:
        raise ValueError(f"Chave '{key}' não encontrada na seção '{section}'")
    
    return section_config[key]

def update_config(section, key, value):
    """
    Atualiza uma configuração específica
    
    Args:
        section (str): Nome da seção
        key (str): Chave a ser atualizada
        value: Novo valor
    """
    config_sections = {
        'detection': DETECTION_CONFIG,
        'recognition': RECOGNITION_CONFIG,
        'camera': CAMERA_CONFIG,
        'model': MODEL_CONFIG,
        'ui': UI_CONFIG,
        'processing': PROCESSING_CONFIG,
        'storage': STORAGE_CONFIG,
        'logging': LOGGING_CONFIG,
        'performance': PERFORMANCE_CONFIG,
        'security': SECURITY_CONFIG,
    }
    
    if section not in config_sections:
        raise ValueError(f"Seção de configuração '{section}' não encontrada")
    
    section_config = config_sections[section]
    
    if key not in section_config:
        raise ValueError(f"Chave '{key}' não encontrada na seção '{section}'")
    
    section_config[key] = value

def print_config_summary():
    """
    Imprime um resumo das configurações principais
    """
    print("\n" + "="*60)
    print("CONFIGURAÇÕES DO SISTEMA")
    print("="*60)
    
    print(f"Modelo de Detecção: {get_config('model', 'detection_model')}")
    print(f"Modelo de Reconhecimento: {get_config('model', 'recognition_model')}")
    print(f"Threshold de Detecção: {get_config('detection', 'confidence_threshold')}")
    print(f"Threshold de Reconhecimento: {get_config('recognition', 'similarity_threshold')}")
    print(f"Resolução da Câmera: {get_config('camera', 'width')}x{get_config('camera', 'height')}")
    print(f"Dispositivo: {get_config('model', 'device')}")
    
    print("="*60)

def validate_config():
    """
    Valida as configurações do sistema
    
    Returns:
        bool: True se todas as configurações são válidas
    """
    try:
        # Valida thresholds
        if not (0 <= get_config('detection', 'confidence_threshold') <= 1):
            raise ValueError("Threshold de detecção deve estar entre 0 e 1")
        
        if not (0 <= get_config('recognition', 'similarity_threshold') <= 1):
            raise ValueError("Threshold de reconhecimento deve estar entre 0 e 1")
        
        # Valida dimensões da câmera
        if get_config('camera', 'width') <= 0 or get_config('camera', 'height') <= 0:
            raise ValueError("Dimensões da câmera devem ser positivas")
        
        # Valida tamanhos de face
        if get_config('detection', 'min_face_size') >= get_config('detection', 'max_face_size'):
            raise ValueError("Tamanho mínimo da face deve ser menor que o máximo")
        
        print("✓ Todas as configurações são válidas!")
        return True
        
    except Exception as e:
        print(f"✗ Erro na validação: {e}")
        return False

if __name__ == "__main__":
    # Testa as configurações
    print_config_summary()
    validate_config()
