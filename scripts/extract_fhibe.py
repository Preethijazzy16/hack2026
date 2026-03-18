import tarfile
import os

# Use absolute path to avoid path issues
archive_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'fhibe.20250716.u.gT5_rFTA_downsampled_public.tar.gz')
archive_path = os.path.abspath(archive_path)
extract_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
extract_dir = os.path.abspath(extract_dir)

print(f"Archive path: {archive_path}")
print(f"Extracting to: {extract_dir}")

with tarfile.open(archive_path, 'r:gz') as tar:
    tar.extractall(path=extract_dir)
    print(f"Extracted FHIBE dataset to {extract_dir}")
