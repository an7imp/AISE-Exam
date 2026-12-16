"""Full-width panorama input used by the TransGeo experiment."""

from PIL import Image

from .config import to_tensor
from .dataset import RoverDataset


def load_transgeo_panorama(path, cfg):
    with Image.open(path) as source:
        image = source.convert("RGB")
    size = (cfg["ground_width"], cfg["ground_height"])
    return to_tensor(image.resize(size, Image.Resampling.BILINEAR))


class TransGeoDataset(RoverDataset):
    def __getitem__(self, index):
        row = self.rows[index]
        return load_transgeo_panorama(self.lookup[row["panorama_id"]], self.cfg)
