import subprocess
import sys
from pathlib import Path

# Os programas do projeto, na ordem do tutorial
PROGRAMAS = [
    "passo0.py",
    "etapa1.py",
    "etapa2.py",
    "etapa3.py",
    "etapa4.py",
    "etapa5.py",
    "etapa6.py",
    "etapa7.py",
]


def main():  
    pasta_das_etapas = Path(__file__).resolve().parent / "etapas"
    python = Path(sys.executable)   # o mesmo Python deste ambiente (.venv)

    for nome in PROGRAMAS:
        print()
        print("#" * 70)
        print(f"# Rodando {nome}...")
        print("#" * 70)
        resultado = subprocess.run([str(python), str(pasta_das_etapas / nome)])
        if resultado.returncode != 0:
            print(f"\nERRO: {nome} falhou com o código {resultado.returncode}. Parando aqui.")
            sys.exit(resultado.returncode)

    print()
    print("#" * 70)
    print("# As tabelas estão em resultados/tabelas e as figuras em resultados/imagens.")
    print("#" * 70)


if __name__ == "__main__":
    main()
