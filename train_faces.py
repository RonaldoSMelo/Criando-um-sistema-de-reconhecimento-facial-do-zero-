import cv2
import os
import numpy as np
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer
import argparse

class FaceTrainer:
    """
    Sistema de treinamento para adicionar novas faces ao banco de dados
    """
    
    def __init__(self):
        """Inicializa o treinador de faces"""
        self.face_detector = FaceDetector()
        self.face_recognizer = FaceRecognizer()
        self.cap = None
        
    def start_camera(self, camera_id=0):
        """Inicia a câmera para captura"""
        self.cap = cv2.VideoCapture(camera_id)
        
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir a câmera")
            return False
        
        # Configura resolução
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("Câmera iniciada com sucesso!")
        return True
    
    def capture_multiple_faces(self, name, num_samples=5):
        """
        Captura múltiplas amostras de uma face para melhor treinamento
        
        Args:
            name (str): Nome da pessoa
            num_samples (int): Número de amostras a capturar
        """
        print(f"\n=== Capturando {num_samples} amostras para {name} ===")
        print("Posicione a face na câmera e pressione 'c' para capturar")
        print("Pressione 'q' para cancelar")
        
        captured_faces = []
        sample_count = 0
        
        while sample_count < num_samples:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            # Mostra frame com instruções
            cv2.putText(frame, f"Capturando {name} - Amostra {sample_count + 1}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Pressione 'c' para capturar, 'q' para cancelar", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Detecta faces no frame
            faces = self.face_detector.detect_faces(frame)
            
            # Desenha faces detectadas
            for face in faces:
                x1, y1, x2, y2 = face['bbox']
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.imshow('Captura de Faces', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('c'):
                if faces:
                    # Captura a primeira face detectada
                    x1, y1, x2, y2 = faces[0]['bbox']
                    face_region = frame[y1:y2, x1:x2]
                    
                    if face_region.size > 0:
                        captured_faces.append(face_region)
                        sample_count += 1
                        print(f"Amostra {sample_count} capturada!")
                        
                        # Pequena pausa para próxima captura
                        cv2.waitKey(500)
                else:
                    print("Nenhuma face detectada! Posicione a face na câmera.")
            
            elif key == ord('q'):
                print("Captura cancelada!")
                break
        
        cv2.destroyWindow('Captura de Faces')
        
        if captured_faces:
            print(f"\n{len(captured_faces)} amostras capturadas para {name}")
            return captured_faces
        else:
            print("Nenhuma amostra capturada!")
            return []
    
    def add_person(self, name, num_samples=5):
        """
        Adiciona uma nova pessoa ao sistema
        
        Args:
            name (str): Nome da pessoa
            num_samples (int): Número de amostras a capturar
        """
        if not self.start_camera():
            return False
        
        try:
            # Captura múltiplas amostras
            faces = self.capture_multiple_faces(name, num_samples)
            
            if faces:
                # Adiciona cada amostra ao banco de dados
                for i, face in enumerate(faces):
                    print(f"Processando amostra {i + 1}...")
                    self.face_recognizer.add_face(name, face)
                
                print(f"\n{name} adicionado com sucesso ao sistema!")
                print(f"Total de pessoas conhecidas: {self.face_recognizer.get_known_faces_count()}")
                return True
            else:
                print("Falha ao capturar amostras!")
                return False
                
        except Exception as e:
            print(f"Erro ao adicionar pessoa: {e}")
            return False
        finally:
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
    
    def batch_add_from_directory(self, directory_path):
        """
        Adiciona múltiplas pessoas a partir de um diretório
        
        Args:
            directory_path (str): Caminho para o diretório com subdiretórios de pessoas
        """
        if not os.path.exists(directory_path):
            print(f"Diretório não encontrado: {directory_path}")
            return
        
        print(f"\n=== Adicionando pessoas do diretório: {directory_path} ===")
        
        # Lista subdiretórios (cada um representa uma pessoa)
        person_dirs = [d for d in os.listdir(directory_path) 
                      if os.path.isdir(os.path.join(directory_path, d))]
        
        if not person_dirs:
            print("Nenhum subdiretório encontrado!")
            return
        
        print(f"Pessoas encontradas: {person_dirs}")
        
        for person_name in person_dirs:
            person_dir = os.path.join(directory_path, person_name)
            print(f"\nProcessando {person_name}...")
            
            # Lista arquivos de imagem
            image_files = [f for f in os.listdir(person_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            if not image_files:
                print(f"Nenhuma imagem encontrada para {person_name}")
                continue
            
            print(f"Encontradas {len(image_files)} imagens para {person_name}")
            
            # Adiciona cada imagem
            for image_file in image_files:
                image_path = os.path.join(person_dir, image_file)
                try:
                    # Carrega imagem
                    image = cv2.imread(image_path)
                    if image is not None:
                        # Detecta faces na imagem
                        faces = self.face_detector.detect_faces(image)
                        
                        if faces:
                            # Usa a primeira face detectada
                            x1, y1, x2, y2 = faces[0]['bbox']
                            face_region = image[y1:y2, x1:x2]
                            
                            if face_region.size > 0:
                                self.face_recognizer.add_face(person_name, face_region)
                                print(f"  ✓ {image_file} processado")
                            else:
                                print(f"  ✗ {image_file} - região de face inválida")
                        else:
                            print(f"  ✗ {image_file} - nenhuma face detectada")
                    else:
                        print(f"  ✗ {image_file} - erro ao carregar imagem")
                        
                except Exception as e:
                    print(f"  ✗ {image_file} - erro: {e}")
        
        print(f"\nProcessamento concluído!")
        print(f"Total de pessoas conhecidas: {self.face_recognizer.get_known_faces_count()}")
    
    def interactive_mode(self):
        """Modo interativo para adicionar pessoas"""
        print("=== Modo Interativo de Treinamento ===")
        
        while True:
            print("\nOpções:")
            print("1. Adicionar nova pessoa")
            print("2. Adicionar múltiplas pessoas de diretório")
            print("3. Listar pessoas conhecidas")
            print("4. Sair")
            
            choice = input("\nEscolha uma opção: ").strip()
            
            if choice == '1':
                name = input("Digite o nome da pessoa: ").strip()
                if name:
                    num_samples = input("Número de amostras (padrão: 5): ").strip()
                    try:
                        num_samples = int(num_samples) if num_samples else 5
                    except ValueError:
                        num_samples = 5
                    
                    self.add_person(name, num_samples)
                else:
                    print("Nome inválido!")
            
            elif choice == '2':
                directory = input("Digite o caminho do diretório: ").strip()
                if directory:
                    self.batch_add_from_directory(directory)
                else:
                    print("Caminho inválido!")
            
            elif choice == '3':
                faces = self.face_recognizer.list_known_faces()
                if faces:
                    print("\n=== Pessoas Conhecidas ===")
                    for i, name in enumerate(faces, 1):
                        print(f"{i}. {name}")
                else:
                    print("\nNenhuma pessoa conhecida no banco de dados.")
            
            elif choice == '4':
                print("Saindo...")
                break
            
            else:
                print("Opção inválida!")

def main():
    """Função principal"""
    parser = argparse.ArgumentParser(description='Sistema de Treinamento de Faces')
    parser.add_argument('--name', type=str, help='Nome da pessoa a adicionar')
    parser.add_argument('--samples', type=int, default=5, help='Número de amostras')
    parser.add_argument('--directory', type=str, help='Diretório com imagens de pessoas')
    parser.add_argument('--interactive', action='store_true', help='Modo interativo')
    
    args = parser.parse_args()
    
    trainer = FaceTrainer()
    
    try:
        if args.interactive:
            trainer.interactive_mode()
        elif args.directory:
            trainer.batch_add_from_directory(args.directory)
        elif args.name:
            trainer.add_person(args.name, args.samples)
        else:
            print("Use --help para ver as opções disponíveis")
            print("Ou use --interactive para modo interativo")
            
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
    except Exception as e:
        print(f"Erro: {e}")

if __name__ == "__main__":
    main()
