
from pathlib import Path
from zipfile import ZipFile
from tqdm import tqdm

# مسیر اصلی پروژه
PROJECT_DIR = Path(__file__).resolve().parent.parent

# فایل ZIP موجود
ZIP_PATH = PROJECT_DIR / "data" / "cats_dogs_light.zip"

# مسیر استخراج
OUTPUT_DIR = PROJECT_DIR / "data" / "raw"

def extract_dataset():

    if not ZIP_PATH.exists():
        print("Dataset ZIP file not found!")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Checking ZIP file...")

    with ZipFile(ZIP_PATH, "r") as zip_file:

        files = zip_file.infolist()
        total_size = sum(f.file_size for f in files)

        print(f"Files found: {len(files)}")
        print(f"Total extracted size: {total_size / (1024**2):.2f} MB")

        print("\nExtracting dataset...")

        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            desc="Extracting",
            colour="green"
        ) as progress:

            for file in files:

                zip_file.extract(file, OUTPUT_DIR)
                progress.update(file.file_size)

    print("\nDataset extracted successfully!")
    print("Location:", OUTPUT_DIR)


if __name__ == "__main__":
    extract_dataset()
