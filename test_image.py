import cv2
import numpy as np
import argparse
import os
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer

class ImageTester:
    """
    Testa o sistema de reconhecimento facial com imagens estáticas
    """
    
    def __init__(self):
        """Inicializa o testador de imagens"""
        self.face_detector = FaceDetector()
        self.face_recognizer = FaceRecognizer()
    
    def test_single_image(self, image_path, output_path=None):
        """
        Testa uma única imagem
        
        Args:
            image_path (str): Caminho para a imagem
            output_path (str): Caminho para salvar resultado (opcional)
        """
        if not os.path.exists(image_path):
            print(f"Imagem não encontrada: {image_path}")
            return
        
        print(f"Testando imagem: {image_path}")
        
        # Carrega a imagem
        image = cv2.imread(image_path)
        if image is None:
            print(f"Erro ao carregar imagem: {image_path}")
            return
        
        # Detecta faces
        print("Detectando faces...")
        faces = self.face_detector.detect_faces(image)
        
        if not faces:
            print("Nenhuma face detectada na imagem!")
            return
        
        print(f"Detectadas {len(faces)} faces")
        
        # Processa cada face
        result_image = image.copy()
        
        for i, face in enumerate(faces):
            x1, y1, x2, y2 = face['bbox']
            confidence = face['confidence']
            
            print(f"\nFace {i + 1}:")
            print(f"  Bounding Box: ({x1}, {y1}) - ({x2}, {y2})")
            print(f"  Confiança de Detecção: {confidence:.3f}")
            
            # Extrai região da face
            face_region = image[y1:y2, x1:x2]
            
            if face_region.size > 0:
                # Reconhece a face
                print("  Reconhecendo face...")
                name, rec_confidence = self.face_recognizer.recognize_face(face_region)
                
                if name:
                    print(f"  ✓ Reconhecida como: {name}")
                    print(f"  ✓ Confiança de Reconhecimento: {rec_confidence:.3f}")
                    color = (0, 255, 0)  # Verde
                    text = f"{name} ({rec_confidence:.2f})"
                else:
                    print(f"  ✗ Não reconhecida")
                    print(f"  ✗ Melhor similaridade: {rec_confidence:.3f}")
                    color = (0, 0, 255)  # Vermelho
                    text = f"Desconhecido ({rec_confidence:.2f})"
                
                # Desenha bounding box e texto
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(result_image, text, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Adiciona número da face
                cv2.putText(result_image, f"Face {i + 1}", (x1, y2+20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            else:
                print(f"  ✗ Região de face inválida")
        
        # Salva resultado se especificado
        if output_path:
            cv2.imwrite(output_path, result_image)
            print(f"\nResultado salvo em: {output_path}")
        
        # Mostra resultado
        print("\n=== Resultado ===")
        print(f"Total de faces detectadas: {len(faces)}")
        print(f"Pessoas conhecidas no sistema: {self.face_recognizer.get_known_faces_count()}")
        
        # Mostra imagem com resultados
        cv2.imshow('Teste de Imagem', result_image)
        print("\nPressione qualquer tecla para fechar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def test_directory(self, directory_path, output_directory=None):
        """
        Testa múltiplas imagens em um diretório
        
        Args:
            directory_path (str): Caminho para o diretório
            output_directory (str): Diretório para salvar resultados (opcional)
        """
        if not os.path.exists(directory_path):
            print(f"Diretório não encontrado: {directory_path}")
            return
        
        # Cria diretório de saída se especificado
        if output_directory and not os.path.exists(output_directory):
            os.makedirs(output_directory)
        
        # Lista arquivos de imagem
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        image_files = [f for f in os.listdir(directory_path) 
                      if f.lower().endswith(image_extensions)]
        
        if not image_files:
            print(f"Nenhuma imagem encontrada em: {directory_path}")
            return
        
        print(f"Encontradas {len(image_files)} imagens para teste")
        
        # Processa cada imagem
        for i, image_file in enumerate(image_files, 1):
            image_path = os.path.join(directory_path, image_file)
            print(f"\n{'='*50}")
            print(f"Processando {i}/{len(image_files)}: {image_file}")
            
            if output_directory:
                output_path = os.path.join(output_directory, f"result_{image_file}")
            else:
                output_path = None
            
            try:
                self.test_single_image(image_path, output_path)
            except Exception as e:
                print(f"Erro ao processar {image_file}: {e}")
        
        print(f"\n{'='*50}")
        print("Processamento de diretório concluído!")
    
    def compare_detection_methods(self, image_path):
        """
        Compara diferentes métodos de detecção
        
        Args:
            image_path (str): Caminho para a imagem
        """
        if not os.path.exists(image_path):
            print(f"Imagem não encontrada: {image_path}")
            return
        
        print(f"Comparando métodos de detecção para: {image_path}")
        
        # Carrega imagem
        image = cv2.imread(image_path)
        if image is None:
            print(f"Erro ao carregar imagem: {image_path}")
            return
        
        # Testa detecção Hugging Face
        print("\n1. Detecção Hugging Face:")
        faces_hf = self.face_detector.detect_faces(image)
        print(f"   Faces detectadas: {len(faces_hf)}")
        for i, face in enumerate(faces_hf):
            print(f"   Face {i+1}: {face['bbox']} (conf: {face['confidence']:.3f})")
        
        # Testa detecção OpenCV
        print("\n2. Detecção OpenCV:")
        faces_cv = self.face_detector.detect_faces_opencv(image)
        print(f"   Faces detectadas: {len(faces_cv)}")
        for i, face in enumerate(faces_cv):
            print(f"   Face {i+1}: {face['bbox']} (conf: {face['confidence']:.3f})")
        
        # Compara resultados
        print(f"\n{'='*50}")
        print("RESUMO DA COMPARAÇÃO:")
        print(f"Hugging Face: {len(faces_hf)} faces")
        print(f"OpenCV: {len(faces_cv)} faces")
        
        if len(faces_hf) > len(faces_cv):
            print("✓ Hugging Face detectou mais faces")
        elif len(faces_cv) > len(faces_hf):
            print("✓ OpenCV detectou mais faces")
        else:
            print("✓ Ambos detectaram o mesmo número de faces")
        
        # Mostra imagem com ambas as detecções
        result_image = image.copy()
        
        # Desenha detecções Hugging Face em verde
        for face in faces_hf:
            x1, y1, x2, y2 = face['bbox']
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(result_image, "HF", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Desenha detecções OpenCV em azul
        for face in faces_cv:
            x1, y1, x2, y2 = face['bbox']
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(result_image, "CV", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Adiciona legenda
        cv2.putText(result_image, "Verde: Hugging Face", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(result_image, "Azul: OpenCV", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow('Comparacao de Metodos', result_image)
        print("\nPressione qualquer tecla para fechar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    """Função principal"""
    parser = argparse.ArgumentParser(description='Teste de Reconhecimento Facial com Imagens')
    parser.add_argument('--image', type=str, help='Caminho para imagem única')
    parser.add_argument('--directory', type=str, help='Caminho para diretório de imagens')
    parser.add_argument('--output', type=str, help='Caminho para salvar resultado')
    parser.add_argument('--compare', action='store_true', help='Comparar métodos de detecção')
    
    args = parser.parse_args()
    
    tester = ImageTester()
    
    try:
        if args.compare and args.image:
            tester.compare_detection_methods(args.image)
        elif args.image:
            tester.test_single_image(args.image, args.output)
        elif args.directory:
            tester.test_directory(args.directory, args.output)
        else:
            print("Use --help para ver as opções disponíveis")
            print("Exemplos:")
            print("  python test_image.py --image foto.jpg")
            print("  python test_image.py --directory fotos/ --output resultados/")
            print("  python test_image.py --image foto.jpg --compare")
            
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
    except Exception as e:
        print(f"Erro: {e}")

if __name__ == "__main__":
    main()
