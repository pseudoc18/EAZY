import os
from torch.utils.data import Dataset, DataLoader

class ObjectCountingDataset(Dataset):
    def __init__(self, image_dir):
        """
        Args:
            image_dir (str): Path to the folder containing the images.
        """
        self.image_dir = image_dir
        self.image_files = [
            f for f in os.listdir(image_dir) if f.endswith(".png")
        ]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        path = os.path.join(self.image_dir, filename)

        try:
            # Filename format: {class}_{count}_{seed}.png
            parts = filename[:-4].split("_")  # remove .png, split by '_'
            label = int(parts[1])
        except Exception as e:
            raise ValueError(f"Filename format invalid: {filename}") from e

        return path, label

# Example usage
if __name__ == "__main__":
    image_dir = "/path/to/syn_real_object/bird"
    dataset = ObjectCountingImageDataset(image_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    for image_path, count_label in dataloader:
        print(f"Image Path: {image_path[0]}, Object Count: {count_label.item()}")
        break
