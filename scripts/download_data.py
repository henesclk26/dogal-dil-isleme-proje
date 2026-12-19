"""
FEVER Veri Kümesi ve Wikipedia Dökümü İndirme Betiği.

Bu betik, FEVER yarışması için gerekli olan resmi dosyaları belirtilen veri dizinine
indirir ve wiki-pages.zip arşivini açar.

Kullanım:
    python scripts/download_data.py --data_dir C:\\fever_data
"""

import os
import sys
import argparse
import urllib.request
import zipfile
from pathlib import Path


DOWNLOAD_TARGETS = [
    {
        "name": "train.jsonl",
        "url": "https://fever.ai/download/fever/train.jsonl",
        "description": "Eğitim verisi (Train set)"
    },
    {
        "name": "paper_dev.jsonl",
        "url": "https://fever.ai/download/fever/paper_dev.jsonl",
        "description": "Geliştirme / Doğrulama verisi (Paper Dev set)"
    },
    {
        "name": "paper_test.jsonl",
        "url": "https://fever.ai/download/fever/paper_test.jsonl",
        "description": "Test verisi (Paper Test set)"
    },
    {
        "name": "wiki-pages.zip",
        "url": "https://fever.ai/download/fever/wiki-pages.zip",
        "description": "Ön işlemden geçirilmiş Haziran 2017 Wikipedia dökümü"
    }
]


def format_bytes(num_bytes: int) -> str:
    """Bayt miktarını okunabilir MB/GB biçimine dönüştürür."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def download_file(url: str, dest_path: Path) -> None:
    """Dosyayı ilerleme çubuğu ile indirir."""
    print(f"İndiriliyor: {url} -> {dest_path}")
    
    def reporthook(count, block_size, total_size):
        downloaded = count * block_size
        if total_size > 0:
            percent = min(100.0, (downloaded / total_size) * 100)
            sys.stdout.write(
                f"\r  İlerleme: %{percent:5.1f} [{format_bytes(downloaded)} / {format_bytes(total_size)}]"
            )
        else:
            sys.stdout.write(f"\r  İndirilen: {format_bytes(downloaded)}")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, str(dest_path), reporthook=reporthook)
    print()


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Zip arşivini hedef dizine açar."""
    print(f"Arşiv açılıyor: {zip_path.name} -> {extract_dir}")
    with zipfile.ZipFile(str(zip_path), 'r') as zip_ref:
        members = zip_ref.infolist()
        total_files = len(members)
        for i, member in enumerate(members, 1):
            zip_ref.extract(member, str(extract_dir))
            if i % 10 == 0 or i == total_files:
                sys.stdout.write(f"\r  Dosyalar açılıyor: {i}/{total_files} (%{i/total_files*100:4.1f})")
                sys.stdout.flush()
    print("\nArşiv çıkarma işlemi tamamlandı.")


def main():
    parser = argparse.ArgumentParser(
        description="FEVER veri kümesini ve Wikipedia dökümünü indirme betiği."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=r"C:\fever_data",
        help="Verilerin indirileceği ve saklanacağı dizin yolu (Ör: C:\\fever_data)"
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Hedef veri dizini: {data_dir}")

    for target in DOWNLOAD_TARGETS:
        file_path = data_dir / target["name"]
        print("-" * 60)
        print(f"Dosya: {target['name']} ({target['description']})")

        if file_path.exists() and file_path.stat().st_size > 0:
            file_size = file_path.stat().st_size
            print(f"  [ATLANDI] Dosya zaten mevcut: {format_bytes(file_size)}")
        else:
            download_file(target["url"], file_path)
            file_size = file_path.stat().st_size
            print(f"  [TAMAMLANDI] İndirildi: {format_bytes(file_size)}")

    # wiki-pages.zip arşivini açma adımı
    zip_path = data_dir / "wiki-pages.zip"
    extracted_marker = data_dir / "wiki-pages"
    if zip_path.exists():
        if extracted_marker.exists() and any(extracted_marker.iterdir()):
            file_count = len(list(extracted_marker.glob("*.jsonl")))
            print("-" * 60)
            print(f"  [ATLANDI] 'wiki-pages' dizini zaten açılmış ({file_count} adet jsonl dosyası mevcut).")
        else:
            print("-" * 60)
            extract_zip(zip_path, data_dir)
            file_count = len(list(extracted_marker.glob("*.jsonl")))
            print(f"  Toplam {file_count} adet sayfa dosyası doğrulandı.")

    print("=" * 60)
    print("Veri indirme ve arşiv açma işlemi başarıyla tamamlandı.")
    print(f"Dizin içeriği: {data_dir}")


if __name__ == "__main__":
    main()
