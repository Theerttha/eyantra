import os
import shutil
from pathlib import Path
import random


SOURCE_DATA_PATH = "agri_data/data"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1


RANDOM_SEED = 42

def organize_dataset(source_path, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    
    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError("Train, val, and test ratios must sum to 1.0")
    
    # Set random seed
    random.seed(seed)
    
    # Convert to Path object
    source_path = Path(source_path)
    
    if not source_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")
    
    # Create dataset folder next to the script
    script_dir = Path(__file__).parent
    dataset_dir = script_dir / "dataset"
    
    # Create directory structure
    for split in ['train', 'val', 'test']:
        (dataset_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    print(f"Created dataset structure at: {dataset_dir}")
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(source_path.glob(f"*{ext}"))
        image_files.extend(source_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        raise ValueError(f"No image files found in {source_path}")
    
    print(f"Found {len(image_files)} images")
    
    # Filter images that have corresponding label files
    valid_pairs = []
    for img_path in image_files:
        label_path = img_path.with_suffix('.txt')
        if label_path.exists():
            valid_pairs.append((img_path, label_path))
        else:
            print(f"Warning: No label file found for {img_path.name}")
    
    if not valid_pairs:
        raise ValueError("No valid image-label pairs found")
    
    print(f"Found {len(valid_pairs)} valid image-label pairs")
    
    # Shuffle the pairs
    random.shuffle(valid_pairs)
    
    # Calculate split indices
    total = len(valid_pairs)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    # Split the data
    train_pairs = valid_pairs[:train_end]
    val_pairs = valid_pairs[train_end:val_end]
    test_pairs = valid_pairs[val_end:]
    
    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_pairs)} ({len(train_pairs)/total*100:.1f}%)")
    print(f"  Val:   {len(val_pairs)} ({len(val_pairs)/total*100:.1f}%)")
    print(f"  Test:  {len(test_pairs)} ({len(test_pairs)/total*100:.1f}%)")
    
    # Copy files to respective directories
    def copy_split(pairs, split_name):
        print(f"\nCopying {split_name} files...")
        for img_path, label_path in pairs:
            # Copy image
            shutil.copy2(img_path, dataset_dir / split_name / 'images' / img_path.name)
            # Copy label
            shutil.copy2(label_path, dataset_dir / split_name / 'labels' / label_path.name)
        print(f"  ✓ Copied {len(pairs)} files")
    
    copy_split(train_pairs, 'train')
    copy_split(val_pairs, 'val')
    copy_split(test_pairs, 'test')
    
    print(f"\n✓ Dataset organization complete!")
    print(f"Dataset location: {dataset_dir.absolute()}")
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    for split in ['train', 'val', 'test']:
        img_count = len(list((dataset_dir / split / 'images').iterdir()))
        label_count = len(list((dataset_dir / split / 'labels').iterdir()))
        print(f"{split.upper():5s}: {img_count} images, {label_count} labels")
    print("="*50)

if __name__ == "__main__":
    try:
        organize_dataset(
            source_path=SOURCE_DATA_PATH,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
            seed=RANDOM_SEED
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()