# Sistema de Reconhecimento Facial com TensorFlow e Hugging Face

Este projeto implementa um sistema completo de detecção e reconhecimento facial utilizando TensorFlow em conjunto com modelos pré-treinados do Hugging Face.

## Funcionalidades

- **Detecção de faces em tempo real** usando webcam
- **Reconhecimento facial** com identificação de pessoas conhecidas
- **Detecção múltipla** de faces simultaneamente
- **Interface visual** com bounding boxes e nomes das pessoas
- **Sistema de treinamento** para adicionar novas faces

## Arquitetura

### 1. Detecção de Faces
- Utiliza modelo pré-treinado do Hugging Face para detecção
- Suporte a múltiplas faces simultaneamente
- Bounding boxes precisos

### 2. Reconhecimento Facial
- Extração de embeddings usando modelo de feature extraction
- Sistema de classificação baseado em similaridade
- Suporte a banco de dados de faces conhecidas

### 3. Tecnologias Utilizadas
- **TensorFlow**: Framework principal para inferência
- **Hugging Face Transformers**: Modelos pré-treinados
- **OpenCV**: Processamento de imagem e captura de vídeo
- **PyTorch**: Compatibilidade com modelos Hugging Face

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

### Execução Principal
```bash
python main.py
```

### Treinamento de Novas Faces
```bash
python train_faces.py
```

### Teste com Imagem
```bash
python test_image.py --image path/to/image.jpg
```

## Estrutura do Projeto

```
├── main.py                 # Arquivo principal
├── face_detector.py        # Detecção de faces
├── face_recognizer.py      # Reconhecimento facial
├── face_database.py        # Gerenciamento de banco de dados
├── utils.py                # Utilitários
├── models/                 # Diretório para modelos salvos
├── faces/                  # Diretório para faces conhecidas
└── requirements.txt        # Dependências
```

## Modelos Utilizados

- **Detecção**: `microsoft/DialoGPT-medium` (adaptado para detecção)
- **Reconhecimento**: `google/vit-base-patch16-224` (extração de features)

## Contribuição

Este projeto foi desenvolvido como parte de estudos sobre TensorFlow e reconhecimento facial, demonstrando a integração eficiente entre diferentes frameworks e bibliotecas.
